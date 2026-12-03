"""Fast NumPy FK, analytic-Jacobian damped-LS IK (~0.4 ms/solve), and camera transforms."""
from functools import lru_cache
import numpy as np

from rig import FRAMES as _BASE_FRAMES, HOME, JOINTS, MOUNTS as _BASE_MOUNTS, ROBOT
from .config import STEREO_BASELINES, STEREO_PAIRS

FRAMES = dict(_BASE_FRAMES)
MOUNTS = {k: np.asarray(v, dtype=np.float64).copy() for k, v in _BASE_MOUNTS.items()}
for _base, _b_m in STEREO_BASELINES.items():
    _rn = STEREO_PAIRS[_base]
    FRAMES[_rn] = _BASE_FRAMES[_base]
    _sh = np.eye(4, dtype=np.float64)
    _sh[0, 3] = float(_b_m)
    MOUNTS[_rn] = MOUNTS[_base] @ _sh

TORSO = tuple(f"torso_{i}" for i in range(6))
HEAD = ("head_0", "head_1")
ARM = {s: tuple(f"{s}_arm_{i}" for i in range(7)) for s in ("left", "right")}
FINGERS = {
    "left": ("gripper_finger_l1", "gripper_finger_l2"),
    "right": ("gripper_finger_r1", "gripper_finger_r2"),
}
ROTARY = TORSO + HEAD + ARM["left"] + ARM["right"]

TCP = np.eye(4)
TCP[2, 3] = -0.118
TCP_INV = np.eye(4)
TCP_INV[2, 3] = 0.118

_BY_CHILD = {
    child: (name, typ, parent, np.asarray(fixed, dtype=np.float64), np.asarray(axis, dtype=np.float64))
    for name, typ, parent, child, fixed, axis in JOINTS
}

def _load_limits():
    out = {}
    for j in ROBOT.findall("joint"):
        lim = j.find("limit")
        if lim is not None and lim.get("lower") is not None:
            out[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
    return out

LIMITS = _load_limits()

# Preferred mid-range elbow-out posture for 7-DOF nullspace regularization
ARM_PREF = {
    "left": np.array([0.05, 0.30, 0.10, -1.65, 0.0, 1.05, 0.0], dtype=np.float64),
    "right": np.array([0.05, -0.30, -0.10, -1.65, 0.0, 1.05, 0.0], dtype=np.float64),
}


def _rot(axis, q):
    """Fast Rodrigues rotation for unit axis (no scipy overhead)."""
    x, y, z = axis[0], axis[1], axis[2]
    c = np.cos(q)
    s = np.sin(q)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)


def _rot_err(R_target, R_cur):
    """Fast exact SO(3) log-map rotation error vector (rad) from R_cur to R_target."""
    dR = R_target @ R_cur.T
    tr = dR[0, 0] + dR[1, 1] + dR[2, 2]
    cos_a = min(1.0, max(-1.0, 0.5 * (tr - 1.0)))
    vee = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]], dtype=np.float64)
    if cos_a > 0.999999:
        return 0.5 * vee
    if cos_a < -0.9999:
        # Near pi: extract axis from symmetric part (dR + I)/2
        diag = np.array([dR[0, 0], dR[1, 1], dR[2, 2]]) + 1.0
        idx = int(np.argmax(diag))
        axis = dR[:, idx].copy()
        axis[idx] += 1.0
        n = np.linalg.norm(axis)
        if n < 1e-9:
            return np.array([np.pi, 0.0, 0.0])
        return (axis / n) * np.pi
    ang = np.arccos(cos_a)
    s = 2.0 * np.sin(ang)
    return (ang / s) * vee


@lru_cache(maxsize=None)
def chain(link):
    out = []
    while link in _BY_CHILD:
        name, typ, parent, fixed, axis = _BY_CHILD[link]
        out.append((name, typ, fixed, axis))
        link = parent
    return tuple(out[::-1])


@lru_cache(maxsize=None)
def _compiled_arm(side):
    """Collapse fixed transforms along link_torso_5 -> ee_{side} -> TCP for fast IK."""
    full = chain("ee_" + side)
    # Find index right after torso_5
    start = 0
    for i, (name, typ, _, _) in enumerate(full):
        if name == "torso_5":
            start = i + 1
            break
    sub = full[start:]
    fixeds = []
    axes = []
    names = []
    acc = np.eye(4)
    for name, typ, fixed, axis in sub:
        acc = acc @ fixed
        if typ == "fixed":
            continue
        fixeds.append(acc.copy())
        axes.append(axis.copy())
        names.append(name)
        acc = np.eye(4)
    tail = acc @ TCP
    lo = np.array([LIMITS[n][0] for n in names], dtype=np.float64) + 2e-3
    hi = np.array([LIMITS[n][1] for n in names], dtype=np.float64) - 2e-3
    return tuple(names), tuple(fixeds), tuple(axes), tail, lo, hi


def physical(q, bias=None):
    if not bias:
        return dict(q)
    return {n: float(v) - float(bias.get(n, 0.0)) for n, v in q.items()}


def link_frames(link, phys):
    T = np.eye(4)
    joints = []
    for name, typ, fixed, axis in chain(link):
        T = T @ fixed
        if typ == "fixed":
            continue
        joints.append((name, typ, T[:3, 3].copy(), T[:3, :3] @ axis))
        q = phys.get(name, 0.0)
        if q:
            if typ in ("revolute", "continuous"):
                T = T.copy()
                T[:3, :3] = T[:3, :3] @ _rot(axis, q)
            elif typ == "prismatic":
                T = T.copy()
                T[:3, 3] = T[:3, 3] + T[:3, :3] @ (axis * q)
    return T, joints


def link_pose(link, phys):
    T = np.eye(4)
    for name, typ, fixed, axis in chain(link):
        T = T @ fixed
        if typ == "fixed":
            continue
        q = phys.get(name, 0.0)
        if q:
            if typ in ("revolute", "continuous"):
                T = T.copy()
                T[:3, :3] = T[:3, :3] @ _rot(axis, q)
            elif typ == "prismatic":
                T = T.copy()
                T[:3, 3] = T[:3, 3] + T[:3, :3] @ (axis * q)
    return T


def forward_all(phys):
    """Fast forward kinematics for all URDF links (no scipy)."""
    links = {"base": np.eye(4)}
    for name, typ, parent, child, fixed, axis in JOINTS:
        T = links[parent] @ fixed
        q = phys.get(name, 0.0)
        if q:
            if typ in ("revolute", "continuous"):
                T = T.copy()
                T[:3, :3] = T[:3, :3] @ _rot(axis, q)
            elif typ == "prismatic":
                T = T.copy()
                T[:3, 3] = T[:3, 3] + T[:3, :3] @ (axis * q)
        links[child] = T
    return links


def camera_pose(key, q, bias=None):
    return link_pose(FRAMES[key], physical(q, bias)) @ MOUNTS[key]


def camera_frames(key, q, bias=None):
    T, joints = link_frames(FRAMES[key], physical(q, bias))
    return T @ MOUNTS[key], joints


def chain_joints(key):
    return [name for name, typ, _, _ in chain(FRAMES[key]) if typ != "fixed"]


def tcp_pose(side, q, bias=None):
    return link_pose("ee_" + side, physical(q, bias)) @ TCP


def project(K, T_base_cam, pts):
    """Project Nx3 base-frame points -> (Nx2 pixels, N depths)."""
    R = T_base_cam[:3, :3]
    t = T_base_cam[:3, 3]
    p = (pts - t) @ R
    z = p[:, 2]
    z_safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    K = np.asarray(K, dtype=np.float64)
    uv = (p[:, :2] / z_safe[:, None]) @ K[:2, :2].T + K[:2, 2]
    return uv, z


def backproject(K, T_base_cam, uv, plane_z):
    """Backproject Nx2 pixels onto horizontal plane Z = plane_z in base frame."""
    K_inv = np.linalg.inv(np.asarray(K, dtype=np.float64))
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    rays_cam = np.column_stack((uv, np.ones(len(uv)))) @ K_inv.T
    rays_w = rays_cam @ T_base_cam[:3, :3].T
    s = (plane_z - T_base_cam[2, 3]) / np.where(np.abs(rays_w[:, 2]) < 1e-9, 1e-9, rays_w[:, 2])
    return T_base_cam[:3, 3] + rays_w * s[:, None]


def down_frame(position, x_axis):
    """TCP pointing straight down (-Z toward table, +Z to palm), closing axis along horizontal x_axis."""
    x = np.asarray(x_axis, dtype=np.float64).copy()
    x[2] = 0.0
    n = np.linalg.norm(x)
    x = x / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
    y = np.array([-x[1], x[0], 0.0])
    T = np.eye(4)
    T[:3, 0] = x
    T[:3, 1] = y
    T[:3, 2] = (0.0, 0.0, 1.0)
    T[:3, 3] = position
    return T


def grasp_frame(position, yaw, tilt=0.0):
    """Top-down TCP frame with closing axis at `yaw`, optionally pitched by `tilt` about closing axis."""
    c, s = np.cos(yaw), np.sin(yaw)
    x = np.array([c, s, 0.0])
    T = down_frame(position, x)
    if abs(tilt) > 1e-9:
        T[:3, :3] = _rot(x, tilt) @ T[:3, :3]
    return T


def _arm_fk_jac(T_base, x, fixeds, axes, tail):
    """Fast 7-DOF arm TCP pose and 6x7 geometric Jacobian."""
    T = T_base
    origins = np.empty((7, 3), dtype=np.float64)
    w_axes = np.empty((7, 3), dtype=np.float64)
    for i in range(7):
        T = T @ fixeds[i]
        origins[i] = T[:3, 3]
        w_axes[i] = T[:3, :3] @ axes[i]
        q = x[i]
        if q:
            R_new = T[:3, :3] @ _rot(axes[i], q)
            T = T.copy()
            T[:3, :3] = R_new
    T_tcp = T @ tail
    p_tcp = T_tcp[:3, 3]
    J = np.empty((6, 7), dtype=np.float64)
    J[:3, :] = np.cross(w_axes, p_tcp - origins).T
    J[3:, :] = w_axes.T
    return T_tcp, J


def ik(side, target, q, bias=None, iters=65, tol=(5e-4, 2e-3), weight_rot=0.35, null_w=0.0):
    """Ultra-fast damped least-squares 7-DOF IK (~0.4 ms/call) with torso pre-collapsed.

    Returns (encoder_dict, success_bool, pos_err_m, rot_err_rad).
    """
    bias = bias or {}
    phys = physical(q, bias)
    T_torso = link_pose("link_torso_5", phys)
    names, fixeds, axes, tail, lo, hi = _compiled_arm(side)
    x = np.array([phys.get(n, 0.0) for n in names], dtype=np.float64)
    x = np.clip(x, lo, hi)
    pref = ARM_PREF[side]
    target = np.asarray(target, dtype=np.float64)
    Rt = target[:3, :3]
    pt = target[:3, 3]
    w_vec = np.array([1.0, 1.0, 1.0, weight_rot, weight_rot, weight_rot], dtype=np.float64)
    I6 = np.eye(6, dtype=np.float64)

    ep = 1.0
    er = 1.0
    for _ in range(iters):
        T_cur, J = _arm_fk_jac(T_torso, x, fixeds, axes, tail)
        dp = pt - T_cur[:3, 3]
        dr = _rot_err(Rt, T_cur[:3, :3])
        ep = float(np.linalg.norm(dp))
        er = float(np.linalg.norm(dr))
        if ep < tol[0] and er < tol[1]:
            break
        err = np.empty(6, dtype=np.float64)
        err[:3] = dp
        err[3:] = dr * weight_rot
        Jw = J * w_vec[:, None]
        enorm = float(np.linalg.norm(err))
        lam = 2e-4 + 4e-3 * enorm
        A = Jw @ Jw.T + lam * I6
        y = np.linalg.solve(A, err)
        dx = Jw.T @ y
        if null_w > 0.0 and enorm < 0.025:
            dq_null = null_w * (pref - x)
            dx = dx + dq_null - Jw.T @ np.linalg.solve(A, Jw @ dq_null)
        step_max = float(np.max(np.abs(dx)))
        if step_max > 0.50:
            dx *= 0.50 / step_max
        x = np.clip(x + dx, lo, hi)

    T_cur, _ = _arm_fk_jac(T_torso, x, fixeds, axes, tail)
    ep = float(np.linalg.norm(pt - T_cur[:3, 3]))
    er = float(np.linalg.norm(_rot_err(Rt, T_cur[:3, :3])))
    ok = (ep < 2e-3 and er < 1e-2)
    enc = {names[i]: float(x[i] + bias.get(names[i], 0.0)) for i in range(7)}
    return enc, ok, ep, er


def solve_ik_multi(side, target, q, bias=None, restarts=4, accept_fn=None):
    """Try warm seed then elbow/wrist-flip restarts; returns encoder dict or None.

    If `accept_fn(enc)` is given, keeps searching seeds until an IK solution passes `accept_fn`.
    """
    enc, ok, _, _ = ik(side, target, q, bias, iters=60)
    if ok and (accept_fn is None or accept_fn(enc)):
        return enc
    names = ARM[side]
    sgn = 1.0 if side == "left" else -1.0
    seeds = (
        ARM_PREF[side],
        np.array([-0.25, sgn * 0.55, sgn * 0.25, -1.65, -sgn * 0.5, 1.15, 0.0]),
        np.array([0.0, sgn * 0.45, sgn * 0.70, -1.55, -sgn * 0.9, 1.20, 0.0]),
        np.array([0.0, sgn * 0.45, -sgn * 0.55, -1.55, sgn * 1.4, 1.10, 1.5]),
        np.array([-0.35, sgn * 0.65, sgn * 0.15, -1.35, -sgn * 1.5, 1.25, -1.5]),
        np.array([0.15, sgn * 0.35, sgn * 1.10, -1.75, -sgn * 1.2, 0.85, 0.8]),
    )
    for r in range(min(restarts, len(seeds))):
        alt_q = dict(q)
        s_vec = seeds[r]
        for i, n in enumerate(names):
            alt_q[n] = float(s_vec[i] + (bias.get(n, 0.0) if bias else 0.0))
        enc, ok, _, _ = ik(side, target, alt_q, bias, iters=70)
        if ok and (accept_fn is None or accept_fn(enc)):
            return enc
    return None


def solve_chain(side, frames, q, bias=None, yaw_options=(0.0, np.pi), cache=None, restarts=2):
    """Solve a sequence of TCP frames keeping one continuous IK branch and minimal travel."""
    best = None
    names = ARM[side]
    for yaw in yaw_options:
        if abs(yaw) > 1e-9:
            Rz = _rot(np.array([0.0, 0.0, 1.0]), yaw)
        else:
            Rz = None
        seed = dict(q)
        goals = []
        key = (round(float(yaw), 4),)
        for idx, F in enumerate(frames):
            if Rz is not None:
                G = F.copy()
                G[:3, :3] = F[:3, :3] @ Rz
            else:
                G = F
            key = key + (G[:3, :].round(4).tobytes(),)
            if cache is not None and key in cache:
                sol = cache[key]
            else:
                sol = solve_ik_multi(side, G, seed, bias, restarts=restarts if idx == 0 else 0)
                if cache is not None:
                    cache[key] = sol
            if sol is None:
                break
            goals.append(sol)
            seed = {**seed, **sol}
        else:
            travel = sum(abs(goals[0][n] - q[n]) for n in names)
            travel += sum(abs(b[n] - a[n]) for a, b in zip(goals, goals[1:]) for n in names)
            if best is None or travel < best[0]:
                best = (travel, goals, yaw)
    if best is None:
        return None, None
    return best[1], best[2]


def finger_goal(side, gap, bias=None):
    bias = bias or {}
    a, b = FINGERS[side]
    g = float(np.clip(gap, 0.0, 0.10))
    return {a: -0.5 * g + float(bias.get(a, 0.0)), b: 0.5 * g + float(bias.get(b, 0.0))}


def measured_gap(side, q, bias=None):
    bias = bias or {}
    a, b = FINGERS[side]
    return float((q[b] - bias.get(b, 0.0)) - (q[a] - bias.get(a, 0.0)))
