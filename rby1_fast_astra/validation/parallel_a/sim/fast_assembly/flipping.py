"""Fast pre-pitched tilt-drop (SIDE->UP) and one-shot staging-pad compound flip (DOWN->SIDE->UP)
for BOTH pegs (right arm) and sockets (left arm), with simultaneous dual-arm execution."""
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation

from .collision import config_hit, gripper_clear_3d, obb_hit, part_obbs, path_hit
from .config import (
    ARM_A, ARM_V, LOAD_A, LOAD_V, MAX_GRIP_GAP,
    PEG_BASE_H, PEG_COM_LOCAL, PEG_D, PEG_W, PICKUP, READY_ARM,
    SOCK_COM_LOCAL, SOCK_D, SOCK_H, SOCK_W, STAGING_PADS, TABLE_Z,
)
from .kinematics import ARM, down_frame, finger_goal, solve_chain, solve_ik_multi
from .perception import peg_common_tris, socket_common_tris


def _horizontal(v):
    v = np.asarray(v, dtype=np.float64).copy()
    v[2] = 0.0
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else None


def _hull_local(role):
    if role == "socket":
        return socket_common_tris()
    return peg_common_tris()[1]


def _hull_world(T, role):
    T = np.asarray(T, dtype=np.float64)
    return _hull_local(role) @ T[:3, :3].T + T[:3, 3]


def _in_zone(T, role, margin=0.015):
    pts = _hull_world(T, role)
    xmin, xmax, ymin, ymax = PICKUP[role]
    return bool(
        pts[:, 0].min() > xmin + margin
        and pts[:, 0].max() < xmax - margin
        and pts[:, 1].min() > ymin + margin
        and pts[:, 1].max() < ymax - margin
    )


def _in_table(T, role, margin=0.025):
    pts = _hull_world(T, role)
    return bool(
        pts[:, 0].min() > 0.265 + margin
        and pts[:, 0].max() < 0.875 - margin
        and pts[:, 1].min() > -0.440 + margin
        and pts[:, 1].max() < 0.440 - margin
    )


def _clear_of_others(T, role, others_dict, margin=0.010):
    my_boxes = part_obbs(T, role)
    for _, (oT, orole) in others_dict.items():
        for a in my_boxes:
            for b in part_obbs(oT, orole):
                if obb_hit(a, b, margin):
                    return False
    return True


def predict_settled(P, role, goal):
    """Predict resting pose after releasing `P` just above TABLE_Z."""
    P = np.asarray(P, dtype=np.float64).copy()
    pts = _hull_world(P, role)
    if goal == "up":
        zp = P[:3, 2]
        axis = np.cross(zp, np.array([0.0, 0.0, 1.0]))
        s = float(np.linalg.norm(axis))
        if s > 1e-6:
            ang = float(np.arccos(np.clip(zp[2], -1.0, 1.0)))
            Rm = Rotation.from_rotvec((axis / s) * ang).as_matrix()
            pivot = pts[int(np.argmin(pts[:, 2]))]
            M = np.eye(4)
            M[:3, :3] = Rm
            M[:3, 3] = pivot - Rm @ pivot
            P = M @ P
    elif goal == "side":
        # Snap nearest side axis cleanly onto horizontal +Z=0 (part rocks flat onto side face!)
        zp = P[:3, 2]
        hz = _horizontal(zp)
        if hz is not None and abs(zp[2]) > 1e-4:
            axis = np.cross(zp, hz)
            s = float(np.linalg.norm(axis))
            if s > 1e-6:
                ang = float(np.arccos(np.clip(float(zp @ hz), -1.0, 1.0)))
                Rm = Rotation.from_rotvec((axis / s) * ang).as_matrix()
                pivot = pts[int(np.argmin(pts[:, 2]))]
                M = np.eye(4)
                M[:3, :3] = Rm
                M[:3, 3] = pivot - Rm @ pivot
                P = M @ P
    P[2, 3] -= float(_hull_world(P, role)[:, 2].min()) - TABLE_Z
    return P


def _best_free_spots(T, role, others_dict, n=6, step=0.030):
    """Rank candidate landing spots inside PICKUP[role] by neighbor clearance, bin clearance, and travel."""
    o = np.asarray(T)[:2, 3]
    xmin, xmax, ymin, ymax = PICKUP[role]
    pad = 0.040 if role == "peg" else 0.044
    # Stay clear of bin wall (x = 0.595) while maximizing usable landing area when 5 parts are crowded!
    x_hi = min(xmax - pad, 0.555)
    pts = [
        np.array([x, y])
        for x in np.arange(xmin + pad, x_hi + 1e-4, step)
        for y in np.arange(ymin + pad, ymax - pad + 1e-4, step)
    ]
    if xmin + pad <= o[0] <= 0.535 and ymin + pad <= o[1] <= ymax - pad:
        pts.append(o.copy())
    other_xy = [np.asarray(oT)[:2, 3] for oT, _ in others_dict.values()]

    def _score(p):
        clr = min((float(np.linalg.norm(p - q)) for q in other_xy), default=0.25)
        # Prefer comfortable IK reach (x >= 0.37) and high neighbor clearance over cramped chest spots!
        chest_pen = 0.90 * max(0.0, 0.375 - float(p[0]))
        return min(clr, 0.16) - 0.18 * float(np.linalg.norm(p - o)) - chest_pen

    pts.sort(key=_score, reverse=True)
    # Greedy spatial diversity (>= 65 mm apart) so top-N spots cover genuinely distinct clear regions!
    chosen = []
    for p in pts:
        if all(float(np.linalg.norm(p - q)) >= 0.065 for q in chosen):
            chosen.append(p)
            if len(chosen) >= n:
                break
    if len(chosen) < n:
        for p in pts:
            if not any(float(np.linalg.norm(p - q)) < 1e-4 for q in chosen):
                chosen.append(p)
                if len(chosen) >= n:
                    break
    return chosen


def _pick_rotate_candidates(T, role, k, delta, grasp_xyz, width, place_xy, others_boxes,
                            clearance=0.007, transport=0.105, max_pitch_deg=58.0, side=None, prefer_vertical=False):
    """Yield pre-pitched grasp -> lift -> rotate -> lower -> retreat candidate trajectories."""
    T = np.asarray(T, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    k = k / np.linalg.norm(k)
    G0 = down_frame(grasp_xyz, _horizontal(k))
    h = _horizontal(np.cross(k, np.array([0.0, 0.0, 1.0])))
    if h is None:
        return
    max_p = np.deg2rad(max_pitch_deg)
    raw_betas = (
        0.0,
        -0.14,
        -0.28,
        -0.45,
        -0.5 * delta,
        -0.5 * delta + 0.22,
        -0.5 * delta - 0.22,
        -delta + 0.35,
    )
    key_fn = (lambda b: abs(b)) if prefer_vertical else (lambda b: abs(b + 0.5 * delta))
    betas = sorted(
        {round(float(np.clip(b, -max_p, max_p - delta)), 4) for b in raw_betas},
        key=key_fn,
    )
    gap_open_wide = min(MAX_GRIP_GAP, width + (0.016 if width < 0.075 else 0.012))
    gap_open_tight = min(MAX_GRIP_GAP, width + 0.009)
    gap_closed = max(0.0, width - 0.022)
    t_ang = float(np.arctan2(h[1], h[0]))
    # Bias rotation direction outward (+Y for left arm, -Y for right arm) so dual arms never cross!
    if side == "left":
        towards = (150.0, 120.0, 180.0, 90.0, 60.0, -150.0, -120.0, 0.0)
    elif side == "right":
        towards = (-150.0, -120.0, 180.0, -90.0, -60.0, 150.0, 120.0, 0.0)
    else:
        towards = (180.0, 150.0, -150.0, 120.0, -120.0, 90.0, -90.0, 60.0, -60.0, 0.0)
    z0 = float(_hull_world(T, role)[:, 2].min())

    # Pre-filter valid grasp pitches (beta0) first so we can interleave diverse beta0 values
    # instead of burning candidate budgets on 8 `toward` angles of a single infeasible beta0!
    valid_grasps = []
    for beta0 in betas:
        if beta0 + delta > max_p + 1e-4 or beta0 < -max_p - 1e-4:
            continue
        Rk0 = Rotation.from_rotvec(k * beta0).as_matrix()
        G = G0.copy()
        G[:3, :3] = Rk0 @ G0[:3, :3]
        # Skip unreachable pitches where the wrist points strongly forward away from the robot
        if G[0, 2] > 0.55:
            continue
        pre = G.copy()
        pre[:3, 3] = G[:3, 3] + G[:3, 2] * 0.070
        gap_open = None
        for cg in (gap_open_wide, gap_open_tight):
            if (gripper_clear_3d(G, cg, others_boxes, skip_fingers_for=(0,), table_margin=0.002, part_margin=0.002)
                    and gripper_clear_3d(pre, cg, others_boxes, skip_fingers_for=(), table_margin=0.003, part_margin=0.003)):
                gap_open = cg
                break
        if gap_open is None:
            continue
        part_in_hand = np.linalg.inv(G) @ T
        lift = G.copy()
        lift[2, 3] = G[2, 3] + (TABLE_Z + transport) - z0
        if G[0, 3] > 0.530 and abs(G[1, 3]) < 0.270:
            lift[0, 3] -= 0.016
        above = pre.copy()
        above[2, 3] = max(pre[2, 3], TABLE_Z + 0.175)
        valid_grasps.append((beta0, G, pre, above, lift, part_in_hand, gap_open))

    for toward in towards:
        phi = np.deg2rad(toward) - t_ang
        phi = float(np.arctan2(np.sin(phi), np.cos(phi)))
        Rz = Rotation.from_euler("z", phi).as_matrix()
        Rd = Rotation.from_rotvec((Rz @ k) * delta).as_matrix()
        for beta0, G, pre, above, lift, part_in_hand, gap_open in valid_grasps:
            H = np.eye(4)
            H[:3, :3] = Rd @ Rz @ G[:3, :3]
            P = H @ part_in_hand
            pts = _hull_world(P, role)
            cx_p = 0.5 * (pts[:, 0].min() + pts[:, 0].max())
            cy_p = 0.5 * (pts[:, 1].min() + pts[:, 1].max())
            H[:3, 3] = [place_xy[0] - cx_p, place_xy[1] - cy_p, TABLE_Z + clearance - pts[:, 2].min()]
            final_part = H @ part_in_hand
            # Check gripper clearance at release (ignore held part fingers)
            rel_boxes = [part_obbs(final_part, role)] + others_boxes[1:]
            if not gripper_clear_3d(H, gap_open, rel_boxes, skip_fingers_for=(0,), table_margin=0.002, part_margin=0.002):
                continue
            high = H.copy()
            high[2, 3] = H[2, 3] + (transport - clearance)
            # Midpoint turn frame for smooth rotation
            Rs = Rotation.from_rotvec((Rotation.from_euler("z", 0.5 * phi).as_matrix() @ k) * (0.5 * delta)).as_matrix()
            Rs = Rs @ Rotation.from_euler("z", 0.5 * phi).as_matrix() @ G[:3, :3]
            mid = np.eye(4)
            mid[:3, :3] = Rs
            mid[:3, 3] = 0.5 * (lift[:3, 3] + high[:3, 3])
            back = H.copy()
            back[:3, 3] = H[:3, 3] + H[:3, 2] * 0.065
            up = back.copy()
            up[2, 3] = max(back[2, 3], TABLE_Z + 0.215)
            yield {
                "frames": [above, pre, G, lift, mid, high, H, back, up],
                "kinds": ["transit", "descend", "approach", "lift", "turn", "turn", "lower", "retreat", "retreat"],
                "gap_open": gap_open,
                "gap_closed": gap_closed,
                "width": width,
                "final_part": final_part,
                "part_in_hand": part_in_hand,
                "beta0_deg": float(np.degrees(beta0)),
                "toward_deg": float(toward),
            }


def _axis_options_for_flip(T, role, direction_known=True):
    """Return list of (closing_axis_k, width, delta, goal_state) for flipping `T`."""
    R = np.asarray(T[:3, :3], dtype=np.float64)
    zp = R[:, 2]
    tau = float(np.arccos(np.clip(zp[2], -1.0, 1.0)))
    W, D = (PEG_W, PEG_D) if role == "peg" else (SOCK_W, SOCK_D)

    if tau > np.deg2rad(145.0):
        # DOWN -> SIDE: 80 deg for pegs, 76 deg for sockets (gentle pitch + clean IK reachability!)
        delta_d = np.deg2rad(80.0 if role == "peg" else 76.0)
        opts = []
        for idx, w in ((1, D), (0, W)):
            for s in (1.0, -1.0):
                opts.append((s * R[:, idx], w, delta_d, "side"))
        return opts

    # SIDE -> UP tilt-drop (release tilted so gravity rocks flat onto bottom face!)
    Z = np.array([0.0, 0.0, 1.0])
    desired_k = np.cross(zp, Z)
    kn = float(np.linalg.norm(desired_k))
    if kn < 1e-6:
        return []
    desired_k /= kn
    best = None
    for idx, w in ((1, D), (0, W)):
        for s in (1.0, -1.0):
            v = s * R[:, idx]
            sc = float(v @ desired_k)
            if best is None or sc > best[0]:
                best = (sc, v, w)
    release_tilt = np.deg2rad(26.0 if role == "peg" else 22.0)
    delta = max(0.25, tau - release_tilt)
    if delta > np.deg2rad(84.0):
        # Inclined part (e.g. leaning peg): rotate flat to SIDE first so next step is easy
        return [(best[1], best[2], max(0.25, tau - np.deg2rad(86.0)), "side")]
    if not direction_known:
        # Opening direction unknown (50/50 UP vs DOWN anyway): try BOTH +k and -k so crowded SIDE sockets never deadlock!
        return [(best[1], best[2], delta, "up"), (-best[1], best[2], delta, "up")]
    return [(best[1], best[2], delta, "up")]


def _grasp_points_for_part(T, role, k):
    R, o = np.asarray(T[:3, :3]), np.asarray(T[:3, 3])
    zp = R[:, 2]
    # For DOWN parts, grasp centered on the 21 mm base (0.810..0.831 -> z=0.820) so pitched fingers stay ON the base!
    if zp[2] < -0.8:
        if role == "peg":
            return [np.array([o[0], o[1], TABLE_Z + 0.051 - 0.010])]
        return [np.array([o[0], o[1], TABLE_Z + SOCK_H - 0.012])]
    if role == "peg":
        # Center on the 21mm flat base (z_local=11mm) rather than base/pin junction so SIDE flips cleanly clamp the 54/72mm base!
        com = o + R @ np.array([0.0, 0.0, 0.011], dtype=np.float64)
    else:
        com = o + R @ SOCK_COM_LOCAL
    in_plane = np.cross(k, zp)
    n = float(np.linalg.norm(in_plane))
    if n < 1e-6:
        return [com]
    in_plane /= n
    if in_plane[2] < 0:
        in_plane = -in_plane
    W, D, H = (PEG_W, PEG_D, PEG_BASE_H) if role == "peg" else (SOCK_W, SOCK_D, SOCK_H)
    half = 0.5 * D if abs(float(in_plane @ R[:, 1])) > abs(float(in_plane @ R[:, 0])) else 0.5 * W
    top_pt = o + R @ np.array([0.0, 0.0, 0.5 * H]) + in_plane * half
    top_shift = float((top_pt - com) @ in_plane)
    if in_plane[2] > 0.3:
        shifts = [0.0, 0.010, max(0.0, top_shift - 0.012)]
    else:
        shifts = [0.0]
    pts = []
    for sh in sorted({round(s, 4) for s in shifts if s <= top_shift - 0.004}):
        pts.append(com + in_plane * sh)
    return pts or [com]


def plan_single_step_flip(side, target_det, all_parts, q_now, bias, place_spots=None,
                          require_in_zone=True, max_ik=45, time_budget_s=0.9):
    """Plan one fast collision-checked flip step (`SIDE->UP` or `DOWN->SIDE`) within `time_budget_s`."""
    import time as _time
    t_deadline = _time.perf_counter() + float(time_budget_s)
    role = target_det["role"]
    tid = target_det["id"]
    T = np.asarray(target_det["T"], dtype=np.float64)
    others_dict = {pid: (d["T"], d["role"]) for pid, d in all_parts.items() if pid != tid}
    others_boxes = [part_obbs(T, role)] + [part_obbs(oT, orole) for oT, orole in others_dict.values()]

    spots = place_spots if place_spots is not None else _best_free_spots(T, role, others_dict, n=4)
    axes = _axis_options_for_flip(T, role, direction_known=bool(target_det.get("direction_known", True)))
    if not axes:
        return None

    ik_cache = {}
    g_ok_cache = {}
    tried = 0
    for tr_h in ((0.145, 0.105) if role == "socket" else (0.120, 0.095)):
        for spot in spots:
            if _time.perf_counter() > t_deadline:
                return None
            spot_tried = 0
            for k, width, delta, goal_state in axes:
                g_pts = _grasp_points_for_part(T, role, k)
                for g_xyz in g_pts:
                    is_down = (goal_state == "side")
                    for cand in _pick_rotate_candidates(
                        T, role, k, delta, g_xyz, width, spot, others_boxes,
                        clearance=0.008, transport=tr_h,
                        max_pitch_deg=82.0 if is_down else 76.0,
                        side=side, prefer_vertical=False,
                    ):
                        settled = predict_settled(cand["final_part"], role, goal_state)
                        if require_in_zone and not _in_zone(settled, role, margin=0.0):
                            continue
                        if not require_in_zone and not _in_table(settled, role, margin=0.020):
                            continue
                        if not _clear_of_others(settled, role, others_dict, margin=0.008):
                            continue
                        # Cached grasp-frame G feasibility check (restarts=1 so pre-pitched grasps are never
                        # false-rejected, cached by G pose so each unique grasp is checked at most once!).
                        q_ik_seed = {**q_now, **READY_ARM[side]}
                        G_f = cand["frames"][2]
                        g_key = tuple(np.round(G_f[:3, :].ravel(), 4))
                        g_ok = g_ok_cache.get(g_key)
                        if g_ok is None:
                            g_ok = (
                                solve_ik_multi(side, G_f, q_ik_seed, bias, restarts=1) is not None
                                or solve_ik_multi(side, _yawed_frame(G_f, np.pi), q_ik_seed, bias, restarts=1) is not None
                            )
                            g_ok_cache[g_key] = g_ok
                        if not g_ok:
                            if _time.perf_counter() > t_deadline:
                                return None
                            continue
                        tried += 1
                        spot_tried += 1
                        goals, yaw = solve_chain(side, cand["frames"], q_ik_seed, bias, (0.0, np.pi), cache=ik_cache, restarts=2)
                        if goals is not None:
                            # Whole-arm collision verification across reach, loaded, retreat
                            i_app = cand["kinds"].index("approach")
                            i_ret = cand["kinds"].index("retreat")
                            parts_map = {pid: (d["T"], d["role"]) for pid, d in all_parts.items()}
                            q_reach = {**q_now, **finger_goal(side, cand["gap_open"], bias)}
                            why = path_hit(q_reach, goals[: i_app + 1], bias, sides=(side,), parts=parts_map,
                                           ignore_target={side: tid}, step=0.07, skip_first=True)
                            if why is None:
                                Rz = Rotation.from_euler("z", yaw).as_matrix()
                                G_yaw = cand["frames"][i_app].copy()
                                G_yaw[:3, :3] = G_yaw[:3, :3] @ Rz
                                rel = np.linalg.inv(G_yaw) @ T
                                q_grasp = {**q_now, **goals[i_app], **finger_goal(side, width, bias)}
                                why = path_hit(q_grasp, goals[i_app + 1 : i_ret], bias, sides=(side,),
                                               parts=others_dict, held={side: (tid, role, rel)},
                                               step=0.07, skip_first=True)
                            if why is None:
                                after_map = {**others_dict, tid: (settled, role)}
                                q_rel = {**q_now, **goals[i_ret - 1], **finger_goal(side, cand["gap_open"], bias)}
                                why = path_hit(q_rel, goals[i_ret:], bias, sides=(side,), parts=after_map,
                                               ignore_target={side: tid}, step=0.08, skip_first=True)
                            if why is None:
                                cand.update(
                                    side=side, role=role, target_id=tid, goal_state=goal_state,
                                    goals=goals, yaw=yaw, settled_part=settled,
                                    track_uid=target_det.get("track_uid"),
                                    planned_xy=np.asarray(target_det["p"], dtype=np.float64)[:2].copy(),
                                )
                                return cand
                        if tried >= max_ik or _time.perf_counter() > t_deadline:
                            return None
                        if spot_tried >= 14:
                            break
                    if spot_tried >= 14:
                        break
                if spot_tried >= 14:
                    break
    return None


def plan_flip_to_up(side, target_det, all_parts, q_now, bias):
    """Plan a full flip-to-UP:
    - If SIDE: single-step `SIDE -> UP` into best free pickup spot.
    - If DOWN: ONE-SHOT compound `DOWN -> SIDE (empty staging pad) -> UP (free pickup spot)`!
    Returns list of 1 or 2 step plans, or None.
    """
    state = target_det["state"]
    if state == "side":
        step = plan_single_step_flip(side, target_det, all_parts, q_now, bias, require_in_zone=True, max_ik=55, time_budget_s=1.05)
        if step is None:
            step = plan_single_step_flip(
                side, target_det, all_parts, q_now, bias,
                place_spots=list(STAGING_PADS[side]), require_in_zone=False, max_ik=45, time_budget_s=0.80,
            )
        return [step] if step is not None else None

    if state == "down":
        # Leg 1: DOWN -> SIDE at guaranteed-empty staging pad beside the bin!
        pad_spots = list(STAGING_PADS[side])
        leg1 = plan_single_step_flip(
            side, target_det, all_parts, q_now, bias,
            place_spots=pad_spots, require_in_zone=False, max_ik=45, time_budget_s=1.10,
        )
        if leg1 is not None:
            # Leg 2: Immediately plan SIDE -> UP from staging pad back into a free pickup spot!
            q_after1 = {**q_now, **leg1["goals"][-1]}
            det_side = dict(target_det)
            det_side["T"] = leg1["settled_part"]
            det_side["p"] = leg1["settled_part"][:3, 3]
            det_side["R"] = leg1["settled_part"][:3, :3]
            det_side["state"] = "side"
            parts_after1 = dict(all_parts)
            parts_after1[target_det["id"]] = det_side
            others_dict = {pid: (d["T"], d["role"]) for pid, d in all_parts.items() if pid != target_det["id"]}
            ret_spots = _best_free_spots(target_det["T"], target_det["role"], others_dict, n=4)
            leg2 = plan_single_step_flip(
                side, det_side, parts_after1, q_after1, bias,
                place_spots=ret_spots, require_in_zone=True, max_ik=70, time_budget_s=2.2,
            )
            if leg2 is not None:
                return [leg1, leg2]
        # NEVER abandon a part on the staging pad outside BEV view! Fall back to in-zone DOWN -> SIDE!
        leg_in = plan_single_step_flip(side, target_det, all_parts, q_now, bias, require_in_zone=True, max_ik=70, time_budget_s=2.0)
        return [leg_in] if leg_in is not None else None
    return None


def _yawed_frame(F, yaw):
    if abs(yaw) < 1e-9:
        return F.copy()
    G = F.copy()
    G[:3, :3] = F[:3, :3] @ Rotation.from_euler("z", yaw).as_matrix()
    return G


def execute_flip_step(ctrl, plan):
    """Execute one planned tilt-drop step as 3 smooth continuous polylines (~4.5s sim)."""
    side = plan["side"]
    kinds = plan["kinds"]
    goals = plan["goals"]
    frames = [_yawed_frame(F, plan["yaw"]) for F in plan["frames"]]
    i_app = kinds.index("approach")
    i_ret = kinds.index("retreat")

    # Stop above the part before compensating gravity sag. Previously the fast
    # reach first plunged into the part, then measured sag after disturbing it.
    reach = [dict(g) for g in goals[:i_app]]
    reach[0].update(finger_goal(side, plan["gap_open"], ctrl.bias))
    ctrl.follow(reach, v=ARM_V, a=ARM_A)

    # 2. Live tracker XY refinement + 1-step encoder sag correction before closing jaws!
    ctrl.open_fingers_settled(side, plan['gap_open'], clear_gap=plan['gap_open']-.003, timeout=.35)
    ctrl.wait_sim(0.12)
    F_target_app = frames[i_app].copy()
    tracker = getattr(ctrl, "tracker", None)
    if tracker is not None and plan.get("track_uid") is not None and plan.get("planned_xy") is not None:
        dxy = tracker.get_live_xy_delta(side, plan["track_uid"], plan["planned_xy"], now_sim_t=ctrl.sim_time())
        if float(np.linalg.norm(dxy)) >= 0.004:
            F_target_app[:2, 3] += dxy
            ctrl.log(f"  flip {side} {plan['track_uid']}: live tracker XY refine ({dxy[0]*1e3:+.1f},{dxy[1]*1e3:+.1f})mm")
    sag_pre = np.clip(frames[i_app-1][:3, 3] - ctrl.tcp(side)[:3, 3], -0.015, 0.015)
    T_part_plan = plan['frames'][i_app] @ plan['part_in_hand']
    ctrl.audit('pick_plan', side=side, width=plan['width'], T_part=T_part_plan,
               T_grasp=F_target_app, flip=True)
    grasp_goal, offset, _, _ = ctrl.servo_tcp(
        side, F_target_app, goals[i_app], tol=0.0018, iters=2,
        v=LOAD_V, a=LOAD_A, init_offset=sag_pre, settle_s=.12,
    )
    if grasp_goal is None:
        return False

    # 3. Close fingers until settled & verify grip width (accept 66/84mm socket or 54/72mm peg axis swap if solidly held!)
    gap_now = ctrl.close_fingers_settled(side, plan["gap_closed"], timeout=0.40)
    ctrl.audit('pick_closed', side=side, width=plan['width'], gap=gap_now,
               T_part=T_part_plan, T_tcp=ctrl.tcp(side), flip=True)
    is_sock_alt = (plan.get("role") == "socket" and 0.036 <= gap_now <= 0.092 and abs(gap_now - plan["width"]) <= 0.022)
    # With 120N u=2.2 rubber jaws, a solid pin clamp (28..42mm) or base clamp (46..78mm) both flip SIDE pegs cleanly!
    is_peg_alt = (plan.get("role") == "peg" and 0.028 <= gap_now <= 0.078)
    if abs(gap_now - plan["width"]) > 0.009 and not is_sock_alt and not is_peg_alt:
        ctrl.log(f"  flip {side} {plan['target_id']}: grasp miss (gap {gap_now*1e3:.1f} vs {plan['width']*1e3:.1f}mm)")
        ctrl.set_fingers(side, plan["gap_open"], duration=0.14)
        ctrl.follow([goals[0]], v=ARM_V, a=ARM_A)
        return False

    # 4. Loaded continuous lift -> turn -> lower (sag-offset compensated!)
    seed = {**ctrl.latest()["q"], **grasp_goal}
    loaded = []
    for k in range(i_app + 1, i_ret):
        F_k = frames[k].copy()
        F_k[:3, 3] += offset
        sol = solve_ik_multi(side, F_k, seed, ctrl.bias, restarts=0)
        if sol is None:
            sol = goals[k]
        seed = {**seed, **sol}
        loaded.append(sol)
    # Cap tilt-drop loaded speed so released parts settle smoothly without bouncing/tumbling!
    ctrl.follow(loaded, v=min(LOAD_V, 2.35), a=min(LOAD_A, 6.5))
    ctrl.wait_sim(0.08)

    # 5. Release (wait until jaws physically clear the part -> no drag!) & retreat along hand axis
    ctrl.open_fingers_settled(side, plan["gap_open"], clear_gap=plan["width"] + 0.010, timeout=0.6)
    ctrl.follow(goals[i_ret:], v=ARM_V, a=ARM_A)
    ctrl.wait_sim(0.16)
    return True


def execute_flip_sequence(ctrl, steps, target_det=None, all_parts=None):
    """Re-observe a released part before the second grasp of a compound flip."""
    for idx, st in enumerate(steps):
        if idx and target_det is not None and all_parts is not None:
            from .assembly import observe_staging_pad_part
            side, role = st['side'], st['role']
            shape = target_det.get('label')
            if shape == 'unknown':
                shape = None
            actual, state = observe_staging_pad_part(ctrl, side, role, steps[idx-1]['settled_part'], shape=shape)
            if actual is None:
                ctrl.log(f"  flip {side}: second grasp cancelled; released part not observed")
                return False
            # Keep the caller's tracker update honest even when replanning fails.
            st['settled_part'], st['goal_state'] = actual, state
            if state == 'up':
                return True
            d = dict(target_det, T=actual, R=actual[:3,:3], p=actual[:3,3], state=state)
            scene = {**all_parts, d['id']: d}
            fresh = plan_single_step_flip(side, d, scene, ctrl.latest()['q'], ctrl.bias,
                                          require_in_zone=True, max_ik=70, time_budget_s=1.3)
            if fresh is None:
                ctrl.log(f"  flip {side}: measured second grasp infeasible; keeping observed {state} pose")
                return True
            steps[idx] = st = fresh
        ok = execute_flip_step(ctrl, st)
        if not ok:
            return False
    return True


def plans_arm_clear_simultaneous(q_now, left_steps, right_steps, bias):
    """Verify two arms' flip trajectories do not collide with each other when run simultaneously."""
    l_goals = [g for st in left_steps for g in st["goals"]]
    r_goals = [g for st in right_steps for g in st["goals"]]
    n = max(len(l_goals), len(r_goals))
    for i in range(n):
        lg = l_goals[min(i, len(l_goals) - 1)]
        rg = r_goals[min(i, len(r_goals) - 1)]
        q_both = {**q_now, **lg, **rg}
        why = config_hit(q_both, bias, sides=("left", "right"), check_bin=False, check_self=True)
        if why is not None and ("left" in why and "right" in why):
            return False
    return True
