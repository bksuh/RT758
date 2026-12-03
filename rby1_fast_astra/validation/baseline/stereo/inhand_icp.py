"""Insertion-stage part pose from stereo depth + CAD ICP.

At insertion time we already know WHICH shape is in each hand and roughly HOW it is held
(grasp plan + encoders), and roughly where the socket is. So we do not search: we take that prior,
cut the stereo point cloud around it (3D gate + part colour), and refine with robust point-to-plane ICP
against the exact CAD surface. Peg and socket are measured in the same camera frame, so the relative
pose (what insertion needs) does not depend on the camera extrinsic error.

Inputs are policy-legal: RGB stereo -> depth (FFS), K, camera pose (FK or calibrated), CAD, priors.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

BLOCKS = Path(__file__).resolve().parents[1] / "sim" / "blocks"
# URDF display colours (linear RGB 0..1) -> rendered sRGB-ish; we use hue-based tests instead of exact values.
ROLE_HUE = {"peg": "blue", "socket": "orange"}


# ----------------------------------------------------------------------------------------------- CAD
def _read_stl(path):
    data = Path(path).read_bytes()
    n = int.from_bytes(data[80:84], "little")
    dt = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    return np.frombuffer(data, dt, n, offset=84)["v"].astype(np.float64)


@lru_cache(maxsize=None)
def cad_cloud(part, spacing=0.0012, seed=0):
    """Area-weighted surface samples (part frame) with outward normals, ~`spacing` m apart."""
    tri = _read_stl(BLOCKS / part / "body.stl")
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cr = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    keep = area > 1e-12
    tri, e1, e2, cr, area = tri[keep], e1[keep], e2[keep], cr[keep], area[keep]
    nrm = cr / (2 * area[:, None])
    n_pts = int(np.ceil(area.sum() / spacing ** 2))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tri), n_pts, p=area / area.sum())
    u, v = rng.random(n_pts), rng.random(n_pts)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = tri[idx, 0] + u[:, None] * e1[idx] + v[:, None] * e2[idx]
    # make normals outward: STL winding is trusted, but verify against centroid on average
    if np.mean(np.einsum("ij,ij->i", pts - pts.mean(0), nrm[idx])) < 0:
        nrm = -nrm
    return pts, nrm[idx], cKDTree(pts)


@lru_cache(maxsize=None)
def cad_bounds(part):
    tri = _read_stl(BLOCKS / part / "body.stl").reshape(-1, 3)
    return tri.min(0), tri.max(0)


# ------------------------------------------------------------------------------------- point clouds
def backproject(depth, K, T_world_cam, mask=None, stride=1):
    H, W = depth.shape
    vv, uu = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[::stride, ::stride]
    ok = z > 0
    if mask is not None:
        ok &= mask[::stride, ::stride]
    u, v, z = uu[ok].astype(np.float64), vv[ok].astype(np.float64), z[ok].astype(np.float64)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pc = np.column_stack([x, y, z])
    return pc @ T_world_cam[:3, :3].T + T_world_cam[:3, 3], (vv[ok], uu[ok])


def colour_mask(rgb, role):
    """Hue test for the two part colours (peg = blue, socket = orange/tan). Robust to shading."""
    import cv2
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1], hsv[..., 2]
    if ROLE_HUE[role] == "blue":
        return (h >= 88) & (h <= 115) & (s >= 40) & (v >= 40)
    return (h >= 8) & (h <= 30) & (s >= 40) & (v >= 30)


def gate_mask(depth, K, T_world_cam, part, T_prior, margin):
    """Pixels whose back-projected point lies inside the prior-posed CAD box inflated by `margin`."""
    H, W = depth.shape
    lo, hi = cad_bounds(part)
    vv, uu = np.mgrid[0:H, 0:W]
    z = depth
    ok = z > 0
    pc = np.stack([(uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z], -1).reshape(-1, 3)
    T_part_cam = np.linalg.inv(T_prior) @ T_world_cam
    pp = pc @ T_part_cam[:3, :3].T + T_part_cam[:3, 3]
    inside = np.all((pp >= lo - margin) & (pp <= hi + margin), axis=1).reshape(H, W)
    return inside & ok


# ---------------------------------------------------------------------------------------------- ICP
def _se3(xi):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix()
    T[:3, 3] = xi[3:]
    return T


def icp_point_to_plane(obs_world, cam_centres, part, T_init, stages=((0.012, 12), (0.006, 12), (0.003, 16)),
                       huber=0.0015, dof_mask=None, min_pts=40, dof_basis=None):
    """Robust point-to-plane ICP of observed world points onto the CAD surface.

    obs_world: Nx3 observed points; cam_centres: Nx3 camera centre that saw each point (for normal
    visibility: a point may only match CAD samples whose normal faces its camera).
    dof_mask: optional 6-vector (rx, ry, rz, tx, ty, tz in PART frame), 0 = frozen (e.g. symmetric axis).
    Returns T_world_part, info.
    """
    pts, nrm, tree = cad_cloud(part)
    T = np.asarray(T_init, float).copy()
    info = {"n_obs": int(len(obs_world)), "iters": 0}
    if len(obs_world) < min_pts:
        info["ok"] = False
        info["reason"] = "too few points"
        return T, info
    dm = np.ones(6) if dof_mask is None else np.asarray(dof_mask, float)
    for max_d, iters in stages:
        for _ in range(iters):
            Ti = np.linalg.inv(T)
            p = obs_world @ Ti[:3, :3].T + Ti[:3, 3]  # observed in part frame
            c = cam_centres @ Ti[:3, :3].T + Ti[:3, 3]
            d, j = tree.query(p, k=6, distance_upper_bound=max_d)
            # choose nearest CAD sample whose normal faces the viewing camera
            sel = np.full(len(p), -1)
            for k in range(j.shape[1]):
                jk = j[:, k]
                valid = (sel < 0) & np.isfinite(d[:, k])
                if not valid.any():
                    continue
                jj = np.where(valid, jk, 0)
                facing = np.einsum("ij,ij->i", nrm[jj], c - p) > 0
                take = valid & facing
                sel[take] = jk[take]
            m = sel >= 0
            if m.sum() < min_pts:
                break
            pm, q, n = p[m], pts[sel[m]], nrm[sel[m]]
            r = np.einsum("ij,ij->i", n, pm - q)
            w = np.where(np.abs(r) <= huber, 1.0, huber / np.maximum(np.abs(r), 1e-12))
            J = np.column_stack([np.cross(pm, n), n]) * dm  # d r / d xi  (xi applied to observed points)
            if dof_basis is not None:  # general constraint: xi = B @ s (B: 6 x k, part frame)
                B = np.asarray(dof_basis, float)
                Jr = J @ B
                A = (Jr * w[:, None]).T @ Jr + 1e-9 * np.eye(B.shape[1])
                xi = B @ np.linalg.solve(A, -(Jr * w[:, None]).T @ r)
            else:
                A = (J * w[:, None]).T @ J + 1e-9 * np.eye(6)
                b = -(J * w[:, None]).T @ r
                xi = np.linalg.solve(A, b) * dm
            # observed points move by exp(xi): T_part_world <- exp(xi) T_part_world
            T = T @ np.linalg.inv(_se3(xi))
            info["iters"] += 1
            if np.linalg.norm(xi[3:]) < 2e-5 and np.linalg.norm(xi[:3]) < 2e-4:
                break
    Ti = np.linalg.inv(T)
    p = obs_world @ Ti[:3, :3].T + Ti[:3, 3]
    d, _ = tree.query(p)
    info.update(ok=True, rms_mm=float(np.sqrt(np.mean(np.minimum(d, 0.01) ** 2)) * 1e3),
                inlier_frac=float(np.mean(d < 0.002)), n_used=int(np.sum(d < stages[-1][0])))
    return T, info


# -------------------------------------------------------------------------------------- full step
def edge_free(depth, rel=0.008, abs_min=0.002, k=5):
    """False on stereo 'flying pixels': points far from their local median depth. Unlike a min/max range
    test this keeps smooth surfaces seen at grazing angles (a linear ramp equals its median)."""
    import cv2
    z = depth.astype(np.float32)
    med = cv2.medianBlur(z, k)
    return np.abs(z - med) < np.maximum(abs_min, rel * z)


# Socket resting upright on a known plane (table / bin floor): only x, y, yaw are free (part frame).
PLANAR_DOF = (0, 0, 1, 1, 1, 0)
# Peg clamped by parallel jaws on its 54 mm faces (normals = peg +-y = closing axis): jaws self-centre it along y
# and keep y parallel to the closing axis, so in-hand slip is rotation about y + translation in x/z (part frame).
JAW_DOF = (0, 1, 0, 1, 0, 1)


def measure_part(views, part, role, T_prior, margin=0.012, stride=1, dof_mask=None, use_colour=True,
                 min_dist=0.08, max_dist=1.2, drop_edges=True, erode_px=1):
    """views: list of dicts {depth, rgb, K, T_world_cam}. Returns (T_world_part, info)."""
    import cv2
    obs, cen = [], []
    for v in views:
        m = gate_mask(v["depth"], v["K"], v["T_world_cam"], part, T_prior, margin)
        m &= (v["depth"] > min_dist) & (v["depth"] < max_dist)
        if use_colour:
            cm = colour_mask(v["rgb"], role)
            if erode_px:
                cm = cv2.erode(cm.astype(np.uint8), np.ones((2 * erode_px + 1,) * 2, np.uint8)).astype(bool)
            m &= cm
        if drop_edges:
            m &= edge_free(v["depth"])
        pw, _ = backproject(v["depth"], v["K"], v["T_world_cam"], m, stride)
        obs.append(pw)
        cen.append(np.repeat(v["T_world_cam"][None, :3, 3], len(pw), 0))
    obs = np.concatenate(obs) if obs else np.zeros((0, 3))
    cen = np.concatenate(cen) if cen else np.zeros((0, 3))
    T, info = icp_point_to_plane(obs, cen, part, T_prior, dof_mask=dof_mask)
    info["n_px"] = int(len(obs))
    return T, info


def relative_error(T_sock_est, T_peg_est, T_sock_true, T_peg_true, sym_z=False):
    """Peg pose in the socket frame: estimated vs true. Returns mm / deg components."""
    Re = np.linalg.inv(T_sock_est) @ T_peg_est
    Rt = np.linalg.inv(T_sock_true) @ T_peg_true
    dp = (Re[:3, 3] - Rt[:3, 3]) * 1e3
    dR = Rt[:3, :3].T @ Re[:3, :3]
    zt, ze = Rt[:3, 2], Re[:3, 2]
    tilt = np.degrees(np.arccos(np.clip(zt @ ze, -1, 1)))
    yaw = np.degrees(Rotation.from_matrix(dR).as_rotvec()[2]) if not sym_z else 0.0
    return {"dx": dp[0], "dy": dp[1], "dz": dp[2], "lat": float(np.hypot(dp[0], dp[1])), "tilt": float(tilt),
            "yaw": float(abs(yaw))}


def pose_error(T_est, T_true, sym_z=False):
    dp = (T_est[:3, 3] - T_true[:3, 3]) * 1e3
    dR = T_true[:3, :3].T @ T_est[:3, :3]
    ang = np.degrees(np.linalg.norm(Rotation.from_matrix(dR).as_rotvec()))
    tilt = np.degrees(np.arccos(np.clip(T_true[:3, 2] @ T_est[:3, 2], -1, 1)))
    return {"pos": float(np.linalg.norm(dp)), "rot": float(tilt if sym_z else ang)}
