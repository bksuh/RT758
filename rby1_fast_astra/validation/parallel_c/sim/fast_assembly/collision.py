"""Fast OBB collision checking (sphere broad-phase + 15-axis SAT) for single & dual arms."""
from functools import lru_cache
import json
import numpy as np

from .config import (
    BIN_CENTER, BIN_FLOOR, BIN_SIZE, BIN_TOP, BIN_WALLS,
    COLLISION_BOXES_PATH, FINGER_BOTTOM_IN_TCP, FINGER_THICK, FINGER_WIDTH,
    PALM_BOTTOM_IN_TCP, PEG_BASE_H, PEG_D, PEG_PIN_H, PEG_W, PKG_DIR,
    SOCK_D, SOCK_H, SOCK_W, TABLE_BOUNDS, TABLE_Z,
)
from .kinematics import ARM, TCP, forward_all, physical

ARM_LINKS = {
    "left": (
        "link_left_arm_2", "link_left_arm_3", "link_left_arm_4",
        "link_left_arm_5", "link_left_arm_6", "FT_sensor_L",
        "ee_left", "ee_finger_l1", "ee_finger_l2",
    ),
    "right": (
        "link_right_arm_2", "link_right_arm_3", "link_right_arm_4",
        "link_right_arm_5", "link_right_arm_6", "FT_sensor_R",
        "ee_right", "ee_finger_r1", "ee_finger_r2",
    ),
}
TORSO_LINKS = ("link_torso_1", "link_torso_2", "link_torso_3", "link_torso_4", "link_torso_5", "link_head_2")
WRIST_AND_FINGER_LINKS = {
    "left": ("ee_left", "FT_sensor_L", "ee_finger_l1", "ee_finger_l2"),
    "right": ("ee_right", "FT_sensor_R", "ee_finger_r1", "ee_finger_r2"),
}


@lru_cache(maxsize=1)
def _link_local_boxes():
    """External USD collider boxes (accurate PhysX contact hulls)."""
    raw = json.loads(COLLISION_BOXES_PATH.read_text())["boxes"]
    out = {}
    for name, b in raw.items():
        lo = np.asarray(b["lo"], dtype=np.float64)
        hi = np.asarray(b["hi"], dtype=np.float64)
        c = 0.5 * (lo + hi)
        h = 0.5 * (hi - lo)
        # Cylinder colliders on arm_5 have circular radius 0.075; use tighter XY half-extent
        # (0.064 vs 0.075 corner-inflated square AABB) to avoid 31mm phantom corner drops at 45 deg pitch.
        if name.endswith("_arm_5"):
            h = np.array([min(h[0], 0.064), min(h[1], 0.064), h[2]], dtype=np.float64)
        out[name] = (c, h, float(np.linalg.norm(h)))
    return out


@lru_cache(maxsize=1)
def _self_capsules():
    """Tight 95th-percentile capsules from robot_points.npz for fast accurate self-collision."""
    pts = np.load(PKG_DIR / "robot_points.npz")
    out = {}
    for name in pts.files:
        P = pts[name]
        c = P.mean(0)
        _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
        a = Vt[0]
        t = (P - c) @ a
        perp = np.linalg.norm((P - c) - np.outer(t, a), axis=1)
        r = float(np.percentile(perp, 95))
        lo, hi = float(np.percentile(t, 2)), float(np.percentile(t, 98))
        lo2, hi2 = min(lo + r, 0.5 * (lo + hi)), max(hi - r, 0.5 * (lo + hi))
        out[name] = (c + a * lo2, c + a * hi2, r)
    return out


def _seg_dist(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    if a < 1e-12 and e < 1e-12:
        return float(np.linalg.norm(r))
    if a < 1e-12:
        s, t = 0.0, float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(d1 @ r)
        if e < 1e-12:
            t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(d1 @ d2)
            den = a * e - b * b
            s = float(np.clip((b * f - c * e) / den, 0.0, 1.0)) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t, s = 1.0, float(np.clip((b - c) / a, 0.0, 1.0))
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def _world_capsules(links, names):
    caps = _self_capsules()
    out = {}
    for n in names:
        if n in links and n in caps:
            a, b, r = caps[n]
            T = links[n]
            out[n] = (T[:3, :3] @ a + T[:3, 3], T[:3, :3] @ b + T[:3, 3], r)
    return out


@lru_cache(maxsize=1)
def static_world_boxes():
    """Table + bin floor + 4 bin walls as OBB tuples (center, R, half_ext, radius)."""
    xmin, xmax, ymin, ymax = TABLE_BOUNDS
    I3 = np.eye(3, dtype=np.float64)
    boxes = {}
    h_tab = np.array([0.5 * (xmax - xmin), 0.5 * (ymax - ymin), 0.022])
    boxes["table"] = (np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax), TABLE_Z - 0.022]), I3, h_tab, float(np.linalg.norm(h_tab)))
    bx, by = BIN_CENTER
    bdx, bdy = BIN_SIZE
    h_fl = np.array([0.5 * bdx, 0.5 * bdy, 0.003])
    boxes["bin_floor"] = (np.array([bx, by, TABLE_Z + 0.003]), I3, h_fl, float(np.linalg.norm(h_fl)))
    for i, ((wx0, wx1), (wy0, wy1)) in enumerate(BIN_WALLS):
        hw = np.array([0.5 * (wx1 - wx0), 0.5 * (wy1 - wy0), 0.5 * (BIN_TOP - TABLE_Z)])
        cw = np.array([0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1), 0.5 * (BIN_TOP + TABLE_Z)])
        boxes[f"bin_wall_{i}"] = (cw, I3, hw, float(np.linalg.norm(hw)))
    return boxes


def make_obb(center, R, half_ext):
    h = np.asarray(half_ext, dtype=np.float64)
    return (np.asarray(center, dtype=np.float64), np.asarray(R, dtype=np.float64), h, float(np.linalg.norm(h)))


def obb_hit(a, b, margin=0.0):
    """Exact 15-axis SAT test between two OBBs (c, R, h, r) with fast sphere early-out."""
    ca, Ra, ha, ra = a
    cb, Rb, hb, rb = b
    d = cb - ca
    max_r = ra + rb + margin
    if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) > max_r * max_r:
        return False
    ha_m = ha + margin
    C = Ra.T @ Rb
    absC = np.abs(C) + 1e-9
    t = Ra.T @ d

    # 3 axes of A
    for i in range(3):
        if abs(t[i]) > ha_m[i] + hb[0] * absC[i, 0] + hb[1] * absC[i, 1] + hb[2] * absC[i, 2]:
            return False
    # 3 axes of B
    tB = Rb.T @ d
    for j in range(3):
        if abs(tB[j]) > ha_m[0] * absC[0, j] + ha_m[1] * absC[1, j] + ha_m[2] * absC[2, j] + hb[j]:
            return False
    # 9 cross-product axes
    for i in range(3):
        i1 = (i + 1) % 3
        i2 = (i + 2) % 3
        for j in range(3):
            j1 = (j + 1) % 3
            j2 = (j + 2) % 3
            lhs = abs(t[i2] * C[i1, j] - t[i1] * C[i2, j])
            rA = ha_m[i1] * absC[i2, j] + ha_m[i2] * absC[i1, j]
            rB = hb[j1] * absC[i, j2] + hb[j2] * absC[i, j1]
            if lhs > rA + rB:
                return False
    return True


def part_obbs(T, role):
    """Conservative OBB list for a peg (base + pin envelope) or socket (outer block)."""
    T = np.asarray(T, dtype=np.float64)
    R, o = T[:3, :3], T[:3, 3]
    if role == "socket":
        c = o + R @ np.array([0.0, 0.0, 0.5 * SOCK_H])
        return (make_obb(c, R, (0.5 * SOCK_W, 0.5 * SOCK_D, 0.5 * SOCK_H)),)
    # Peg: base box + conservative union of all 5 pin geometries
    c_base = o + R @ np.array([0.0, 0.0, 0.5 * PEG_BASE_H])
    c_pin = o + R @ np.array([0.0005, 0.0, PEG_BASE_H + 0.5 * PEG_PIN_H])
    return (
        make_obb(c_base, R, (0.5 * PEG_W, 0.5 * PEG_D, 0.5 * PEG_BASE_H)),
        make_obb(c_pin, R, (0.0225, 0.0170, 0.5 * PEG_PIN_H)),
    )


def hand_obbs_at_tcp(frame, gap):
    """3 OBBs (finger+, finger-, palm) in world frame for a TCP pose `frame` and jaw `gap`."""
    R = frame[:3, :3]
    o = frame[:3, 3]
    hg = 0.5 * gap
    # Fingers span z in [-0.0155, +0.0465] in TCP frame (62 mm length), thickness 16 mm, width 32 mm
    fz_mid = 0.5 * (FINGER_BOTTOM_IN_TCP + (PALM_BOTTOM_IN_TCP + 0.0015))
    fz_half = 0.5 * ((PALM_BOTTOM_IN_TCP + 0.0015) - FINGER_BOTTOM_IN_TCP)
    f_half = np.array([0.5 * FINGER_THICK, 0.5 * FINGER_WIDTH, fz_half])
    f1 = make_obb(o + R @ np.array([hg + 0.5 * FINGER_THICK, 0.0, fz_mid]), R, f_half)
    f2 = make_obb(o + R @ np.array([-(hg + 0.5 * FINGER_THICK), 0.0, fz_mid]), R, f_half)
    # Palm spans x in [-0.063, 0.063], y in [-0.0325, 0.0325], z in [0.045, 0.118] in TCP frame
    p_half = np.array([0.063, 0.0325, 0.0365])
    palm = make_obb(o + R @ np.array([0.0, 0.0, 0.0815]), R, p_half)
    return (f1, f2, palm)


def obb_min_z(box):
    c, R, h, _ = box
    return float(c[2] - (abs(R[2, 0]) * h[0] + abs(R[2, 1]) * h[1] + abs(R[2, 2]) * h[2]))


def gripper_clear_3d(frame, gap, part_boxes_list, skip_fingers_for=(), table_margin=0.002,
                     part_margin=0.003, check_bin=True):
    """Fast hand-only clearance test against table, bin walls, and part OBBs."""
    f1, f2, palm = hand_obbs_at_tcp(frame, gap)
    if obb_min_z(f1) < TABLE_Z + table_margin or obb_min_z(f2) < TABLE_Z + table_margin:
        return False
    if obb_min_z(palm) < TABLE_Z + 0.008:
        return False
    if check_bin:
        wb = static_world_boxes()
        for k, b in wb.items():
            if k == "table":
                continue
            m = 0.004 if k == "bin_floor" else 0.006
            if obb_hit(f1, b, m) or obb_hit(f2, b, m) or obb_hit(palm, b, m + 0.002):
                return False
    for idx, pboxes in enumerate(part_boxes_list):
        skip_f = idx in skip_fingers_for
        for pb in pboxes:
            if obb_hit(palm, pb, part_margin):
                return False
            if not skip_f and (obb_hit(f1, pb, part_margin) or obb_hit(f2, pb, part_margin)):
                return False
    return True


def _world_link_obbs(links, names):
    local = _link_local_boxes()
    out = {}
    for n in names:
        if n in links and n in local:
            c_loc, h, r = local[n]
            T = links[n]
            out[n] = (T[:3, :3] @ c_loc + T[:3, 3], T[:3, :3], h, r)
    return out


_GRIPPER_LINK_SET = frozenset({"ee_left", "ee_finger_l1", "ee_finger_l2", "ee_right", "ee_finger_r1", "ee_finger_r2"})


def config_hit(q, bias, sides=("left", "right"), parts=None, ignore_target=None,
               held=None, margin=0.004, check_bin=True, check_self=True):
    """Whole-robot collision check (OBBs vs world/parts, tight capsules for torso/arm-to-arm)."""
    links = forward_all(physical(q, bias))
    wb = static_world_boxes()
    ignore_target = ignore_target or {}
    held = held or {}
    parts = parts or {}

    arm_boxes = {s: _world_link_obbs(links, ARM_LINKS[s]) for s in sides}
    arm_caps = {s: _world_capsules(links, ARM_LINKS[s]) for s in sides} if check_self else {}
    torso_caps = _world_capsules(links, TORSO_LINKS) if check_self else {}

    # Precompute static part OBBs
    held_ids = {h[0] for h in held.values() if h is not None}
    static_part_obbs = {pid: part_obbs(T, role) for pid, (T, role) in parts.items() if pid not in held_ids}

    # Precompute held part OBBs
    held_obbs = {}
    for s, h in held.items():
        if h is not None:
            pid, role, rel = h
            T_part = links["ee_" + s] @ TCP @ rel
            held_obbs[s] = (pid, part_obbs(T_part, role))

    for s in sides:
        for lname, box in arm_boxes[s].items():
            is_finger = "finger" in lname
            # Table
            if obb_hit(box, wb["table"], 0.001 if is_finger else 0.005):
                return f"{lname}:table"
            # Bin
            if check_bin:
                for bk, bbox in wb.items():
                    if bk == "table":
                        continue
                    bm = 0.002 if is_finger else 0.005
                    if obb_hit(box, bbox, bm):
                        return f"{lname}:{bk}"
            # Torso capsule clearance (skip upper shoulder link_arm_2 adjacent to torso_5)
            if check_self and lname in arm_caps[s]:
                ca, cb, cr = arm_caps[s][lname]
                for tname, (ta, tb, tr) in torso_caps.items():
                    if lname == f"link_{s}_arm_2" and tname == "link_torso_5":
                        continue
                    if _seg_dist(ca, cb, ta, tb) < cr + tr + 0.004:
                        return f"{lname}:{tname}"
            # Static parts
            tid = ignore_target.get(s)
            for pid, pboxes in static_part_obbs.items():
                if is_finger and pid == tid:
                    continue
                pm = 0.001 if (pid == tid and lname in WRIST_AND_FINGER_LINKS[s]) else margin
                for pb in pboxes:
                    if obb_hit(box, pb, pm):
                        return f"{lname}:{pid}"

        # Held part vs world & static parts
        if s in held_obbs:
            pid, hboxes = held_obbs[s]
            for hb in hboxes:
                if obb_hit(hb, wb["table"], -0.002):
                    return f"held_{s}:table"
                if check_bin:
                    for bk, bbox in wb.items():
                        if bk == "table":
                            continue
                        if obb_hit(hb, bbox, 0.001):
                            return f"held_{s}:{bk}"
                for spid, pboxes in static_part_obbs.items():
                    for pb in pboxes:
                        if obb_hit(hb, pb, 0.004):
                            return f"held_{s}:{spid}"

    # Arm-to-arm and held-to-other-arm collision when checking both arms
    # Use tight capsules for arm links and exact OBBs for gripper-vs-gripper!
    if check_self and "left" in arm_caps and "right" in arm_caps:
        for ln, (la, lb, lr) in arm_caps["left"].items():
            for rn, (ra, rb, rr) in arm_caps["right"].items():
                if ln in _GRIPPER_LINK_SET and rn in _GRIPPER_LINK_SET:
                    if obb_hit(arm_boxes["left"][ln], arm_boxes["right"][rn], 0.004):
                        return f"{ln}:{rn}"
                else:
                    if _seg_dist(la, lb, ra, rb) < lr + rr + 0.006:
                        return f"{ln}:{rn}"
        for ln, lbox in arm_boxes["left"].items():
            if "right" in held_obbs:
                for hb in held_obbs["right"][1]:
                    if obb_hit(lbox, hb, 0.006):
                        return f"{ln}:held_right"
        if "left" in held_obbs:
            for hb in held_obbs["left"][1]:
                for rn, rbox in arm_boxes["right"].items():
                    if obb_hit(hb, rbox, 0.006):
                        return f"held_left:{rn}"
                if "right" in held_obbs:
                    for rhb in held_obbs["right"][1]:
                        if obb_hit(hb, rhb, 0.004):
                            return "held_left:held_right"
    return None


def path_hit(q0, goals, bias, sides=("left", "right"), parts=None, ignore_target=None,
             held=None, step=0.055, skip_first=False, check_bin=True, check_self=True):
    """Check interpolated joint polyline q0 -> goals[0] -> ... for collisions."""
    prev = dict(q0)
    for gi, g in enumerate(goals):
        names = [n for n in g if "_arm_" in n]
        if not names:
            prev.update(g)
            continue
        delta = np.array([g[n] - prev[n] for n in names], dtype=np.float64)
        count = max(2, int(np.ceil(float(np.abs(delta).max(initial=0.0)) / step)) + 1)
        for k in range(count):
            if k == 0 and (gi > 0 or skip_first):
                continue
            t = k / (count - 1)
            q = dict(prev)
            for n, d in zip(names, delta):
                q[n] = float(prev[n] + t * d)
            why = config_hit(q, bias, sides=sides, parts=parts, ignore_target=ignore_target,
                             held=held, check_bin=check_bin, check_self=check_self)
            if why:
                return f"seg{gi}@{t:.2f}:{why}"
        prev.update(g)
    return None


def independent_pick_clearance(q0, left_plan, right_plan, bias, step=0.04, margin=0.08):
    """Conservative Y separation of entire independent pick sweeps (metres).

    Unlike matching waypoint indices, disjoint swept intervals remain separate
    when one arm stalls at contact or closes its fingers earlier than the other.
    Existing planners still check each arm against the table/parts/torso. This
    additional guard includes both open hands and the carried CAD envelopes,
    with 80 mm clearance for sampling, sag correction and tracker corrections.
    None rejects shared-joint plans; a clearance below margin uses serial picks.
    """
    intervals = {}
    for side, plan in (("left", left_plan), ("right", right_plan)):
        if plan.get('side') != side:
            return None
        prev = dict(q0)
        # Use the widest jaws throughout; fingers close during the real grasp.
        from .kinematics import finger_goal
        prev.update(finger_goal(side, plan['gap_open'], bias))
        low, high = float('inf'), -float('inf')
        for key in ('pre', 'hover', 'grasp', 'lift'):
            goal = plan['goals'][key]
            if any(not name.startswith(side + '_arm_') for name in goal):
                return None
            delta = {name: float(value - prev[name]) for name, value in goal.items()}
            count = max(2, int(np.ceil(max(map(abs, delta.values()), default=0.) / step)) + 1)
            for f in np.linspace(0., 1., count):
                q = {**prev, **{name: prev[name] + f * d for name, d in delta.items()}}
                links = forward_all(physical(q, bias))
                boxes = list(_world_link_obbs(links, ARM_LINKS[side]).values())
                T_part = links['ee_' + side] @ TCP @ plan['T_tcp_part']
                boxes.extend(part_obbs(T_part, 'socket' if side == 'left' else 'peg'))
                for centre, R, half, _ in boxes:
                    extent = float(np.abs(R[1]) @ half)
                    low = min(low, float(centre[1]) - extent)
                    high = max(high, float(centre[1]) + extent)
            prev.update(goal)
        intervals[side] = (low, high)
    gap = intervals['left'][0] - intervals['right'][1]
    return {'clear': bool(gap >= margin), 'gap_m': float(gap), 'margin_m': float(margin)}


def hand_clear_of_bin(side, q, bias, gap, margin=0.008):
    """Verify gripper (fingers + palm) and wrist clear bin walls and stay above bin floor."""
    links = forward_all(physical(q, bias))
    T_tcp = links["ee_" + side] @ TCP
    f1, f2, palm = hand_obbs_at_tcp(T_tcp, gap)
    if min(obb_min_z(f1), obb_min_z(f2), obb_min_z(palm)) < BIN_FLOOR + 0.003:
        return False
    wb = static_world_boxes()
    for bk, bbox in wb.items():
        if not bk.startswith("bin_wall"):
            continue
        if obb_hit(f1, bbox, margin) or obb_hit(f2, bbox, margin) or obb_hit(palm, bbox, margin):
            return False
    # Check wrist & forearm joints against bin top
    for lname in (f"link_{side}_arm_5", f"link_{side}_arm_6", f"FT_sensor_{side[0].upper()}", "ee_" + side):
        if lname in links:
            p = links[lname][:3, 3]
            if 0.56 < p[0] < 0.85 and abs(p[1]) < 0.21 and p[2] < BIN_TOP + 0.025:
                return False
    return True
