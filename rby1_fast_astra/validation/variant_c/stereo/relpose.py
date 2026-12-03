"""Peg-in-socket relative pose at the insertion hover, from stereo depth + CAD ICP.

Constraints used (all policy-legal knowledge):
  - socket rests upright on the bin floor        -> only x, y, yaw free   (PLANAR_DOF)
  - peg is clamped by parallel jaws (closing = y) -> rot about y, slide in x/z (JAW_DOF)
  - shape and nominal grasp are known             -> priors for both parts
Variants (evaluated by tools/eval_fa_icp_offline.py):
  new      single start, left + head views
  new_ms   multi-hypothesis starts (peg axial/lateral slide, socket yaw), scored by inlier ratio
  new_msl  like new_ms but left wrist only (head not used)
`estimate` also returns a quality flag meant to gate the descent (do not insert on a bad fit).
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .inhand_icp import JAW_DOF, PLANAR_DOF, backproject, colour_mask, edge_free, gate_mask, icp_point_to_plane

PEG_SLIDES = [(0.0, 0.0)] + [(dx, dz) for dz in (-0.010, 0.010) for dx in (0.0,)] + [(dx, 0.0) for dx in (-0.007, 0.007)]
SOCK_YAWS = (0.0, np.radians(-6.0), np.radians(6.0))
COARSE = ((0.014, 6), (0.007, 6))
HALF_TURN_MARGIN = 0.10
FINE = ((0.012, 8), (0.006, 10), (0.003, 14))


def _cloud(views, part, role, T_prior, margin=0.012, stride=1, erode=1):
    import cv2
    obs, cen = [], []
    for v in views:
        m = gate_mask(v["depth"], v["K"], v["T_world_cam"], part, T_prior, margin)
        m &= (v["depth"] > 0.08) & (v["depth"] < 1.2)
        cm = colour_mask(v["rgb"], role)
        if erode:
            cm = cv2.erode(cm.astype(np.uint8), np.ones((2 * erode + 1,) * 2, np.uint8)).astype(bool)
        m &= cm & edge_free(v["depth"])
        pw, _ = backproject(v["depth"], v["K"], v["T_world_cam"], m, stride)
        obs.append(pw)
        cen.append(np.repeat(v["T_world_cam"][None, :3, 3], len(pw), 0))
    if not obs:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.concatenate(obs), np.concatenate(cen)


def jaw_basis(R_part, closing_world):
    """6x3 basis (part frame): rotation about the closing axis, translation perpendicular to it."""
    a = R_part.T @ (np.asarray(closing_world, float) / np.linalg.norm(closing_world))
    b = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    b /= np.linalg.norm(b)
    c = np.cross(a, b)
    B = np.zeros((6, 3))
    B[:3, 0], B[3:, 1], B[3:, 2] = a, b, c
    return B, a, b, c


def _icp(obs, cen, part, T0, stages, dof):
    if isinstance(dof, np.ndarray) and dof.ndim == 2:
        return icp_point_to_plane(obs, cen, part, T0, stages=stages, dof_basis=dof)
    return icp_point_to_plane(obs, cen, part, T0, stages=stages, dof_mask=dof)


def _fit_best(obs, cen, part, inits, dof, max_pts=None):
    """Short ICP from each start on a subsample, full ICP from the best (by 2 mm inlier ratio, then rms)."""
    if max_pts and len(obs) > max_pts:
        k = max(1, len(obs) // max_pts)
        obs, cen = obs[::k], cen[::k]
    if len(obs) < 40:
        T, info = _icp(obs, cen, part, inits[0], FINE, dof)
        return T, info
    sub = slice(None, None, max(1, len(obs) // 700))
    best = None
    for T0 in inits:
        T, info = _icp(obs[sub], cen[sub], part, T0, COARSE, dof)
        if not info.get("ok"):
            continue
        key = (round(info["inlier_frac"], 2), -info["rms_mm"])
        if best is None or key > best[0]:
            best = (key, T)
    T_start = best[1] if best else inits[0]
    T, info = _icp(obs, cen, part, T_start, FINE, dof)
    info["n_starts"] = len(inits)
    return T, info


def _local(T, dxyz=(0.0, 0.0, 0.0), rot=None):
    D = np.eye(4)
    if rot is not None:
        D[:3, :3] = Rotation.from_euler(*rot).as_matrix()
    D[:3, 3] = dxyz
    return T @ D


def _peg_inits(Tp, multi, wide=False, axes=None):
    """axes = (a, b, c) part-frame closing axis and two slide directions; default = legacy y-closing grasp."""
    if not multi:
        return [Tp]
    a, b, c = axes if axes is not None else (np.array([0.0, 1, 0]), np.array([1.0, 0, 0]), np.array([0.0, 0, 1]))
    out = [_local(Tp, db * b + dc * c) for db, dc in PEG_SLIDES]
    if wide:
        for ang in (np.radians(-4.0), np.radians(4.0)):
            D = np.eye(4)
            D[:3, :3] = Rotation.from_rotvec(a * ang).as_matrix()
            out.append(Tp @ D)
    return out


def _sock_inits(Ts, multi, wide=False):
    if not multi:
        return [Ts]
    out = [_local(Ts, rot=("z", a)) for a in SOCK_YAWS]
    if wide:
        out += [_local(Ts, (dx, dy, 0.0)) for dx, dy in ((0.006, 0), (-0.006, 0), (0, 0.006), (0, -0.006))]
    return out


def estimate(views, shape, T_sock_prior, T_peg_prior, variant="new_ms", closing_world=None, max_pts=None):
    """views: {'left': {...}, 'head': {...}} with depth, rgb, K, T_world_cam. Returns (T_sock, T_peg, info).

    closing_world: gripper closing axis (world) of the hand holding the peg. Without it the legacy assumption
    (closing axis = peg part y) is used, which is wrong for grasps that clamp the peg's x faces.
    """
    multi = variant in ("new_ms", "new_msl", "new_ms2", "new_jaw", "new_jaw180", "new_jaw_l")
    wide = variant in ("new_ms2", "new_jaw", "new_jaw180", "new_jaw_l")
    use = ["left"] if variant in ("new_msl", "new_jaw_l") else ["left", "head"]
    vv = [views[c] for c in use if c in views]
    peg, sock = f"{shape}_peg", f"{shape}_socket"
    obs_s, cen_s = _cloud(vv, sock, "socket", T_sock_prior)
    obs_p, cen_p = _cloud(vv, peg, "peg", T_peg_prior)
    T_s, i_s = _fit_best(obs_s, cen_s, sock, _sock_inits(T_sock_prior, multi, wide), PLANAR_DOF, max_pts)
    if closing_world is not None:
        B, a, b, c = jaw_basis(T_peg_prior[:3, :3], closing_world)
        peg_dof, axes = B, (a, b, c)
    else:
        peg_dof, axes = JAW_DOF, None
    T_p, i_p = _fit_best(obs_p, cen_p, peg, _peg_inits(T_peg_prior, multi, wide, axes), peg_dof, max_pts)
    if variant == "new_jaw180" and shape != "round":
        # accept the half-turn only with a clear margin: most shapes fit almost as well turned 180 deg
        H = np.diag([-1.0, -1.0, 1.0, 1.0])
        T_h, i_h = _fit_best(obs_p, cen_p, peg, _peg_inits(T_peg_prior @ H, multi, wide, axes), peg_dof, max_pts)
        if (i_h.get("ok") and i_h.get("inlier_frac", 0) >= i_p.get("inlier_frac", 0) + HALF_TURN_MARGIN
                and i_h.get("rms_mm", 99) <= i_p.get("rms_mm", 99) - 0.3):
            T_p, i_p = T_h, dict(i_h, half_turn=True)
    slip = np.linalg.inv(T_peg_prior) @ T_p
    slip_mm = float(np.linalg.norm(slip[:3, 3]) * 1e3)
    # gate against broken fits (too few points / no surface agreement / implausible slip), not fine accuracy:
    # on the offline set, inlier/rms do not separate 2 mm from 10 mm errors (wrong minima still fit well)
    ok = bool(i_s.get("ok") and i_p.get("ok") and len(obs_p) >= 150 and len(obs_s) >= 150
              and i_p.get("rms_mm", 99) <= 3.5 and i_s.get("rms_mm", 99) <= 3.5 and slip_mm <= 25.0)
    info = {"ok": ok, "n_sock": int(len(obs_s)), "n_peg": int(len(obs_p)),
            "rms_sock": float(i_s.get("rms_mm", 99)), "rms_peg": float(i_p.get("rms_mm", 99)),
            "inl_sock": float(i_s.get("inlier_frac", 0)), "inl_peg": float(i_p.get("inlier_frac", 0)),
            "slip_mm": slip_mm, "cams": "+".join(use), "half_turn": bool(i_p.get("half_turn", False))}
    return T_s, T_p, info
