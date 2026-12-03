"""Fast ArUco multi-camera joint calibration (~8s total) and vertical BEV overview pose."""
from dataclasses import dataclass
import json
import threading
import time
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from rig import MARKS, corners
from .config import (
    ARM_A, ARM_V, CALIB_POSES_PATH, HEAD_WORK, PICKUP, READY_ARM, STEREO_PAIRS, TABLE_Z, WORK_TORSO,
)
from .kinematics import (
    ARM, MOUNTS, TCP, camera_frames, camera_pose, chain_joints, ik, project, solve_ik_multi, tcp_pose,
)

CAMS = ("head", "left", "right")
ALL_CAMS = ("head", "head_r", "left", "left_r", "right", "right_r")
TOP_DOWN = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

_ARUCO_DETECTORS = threading.local()


def _detector():
    if not hasattr(_ARUCO_DETECTORS, 'value'):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _ARUCO_DETECTORS.value = cv2.aruco.ArucoDetector(dictionary, params)
    return _ARUCO_DETECTORS.value


def detect_aruco(rgb):
    """Detect permitted 4x4 ArUco fixture corners -> (Nx3 world_xyz, Nx2 image_uv)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    pts, ids, _ = _detector().detectMarkers(gray)
    if ids is None:
        return np.empty((0, 3)), np.empty((0, 2))
    matches = [
        (corners(int(i)), p.reshape(4, 2))
        for p, i in zip(pts, ids.ravel())
        if int(i) in MARKS
    ]
    if not matches:
        return np.empty((0, 3)), np.empty((0, 2))
    return np.vstack([m[0] for m in matches]), np.vstack([m[1] for m in matches])


@dataclass
class CalibSample:
    key: str
    q: dict
    K: np.ndarray
    marker_xyz: np.ndarray
    marker_uv: np.ndarray

    @classmethod
    def from_obs(cls, key, obs):
        xyz, uv = detect_aruco(obs["rgb"][key])
        return cls(key, dict(obs["q"]), np.asarray(obs["K"][key], dtype=np.float64), xyz, uv)


def solve_markers(samples):
    """Analytic-Jacobian nonlinear least-squares for all 22 rotary joint biases (~0.25s)."""
    samples = [s for s in samples if len(s.marker_xyz)]
    coverage = {key: sum(s.key == key for s in samples) for key in CAMS}
    if min(coverage.values()) < 2:
        raise ValueError(f"Insufficient ArUco coverage: {coverage}")
    joints = sorted({j for s in samples for j in chain_joints(s.key)})
    ix = {j: i for i, j in enumerate(joints)}

    def evaluate(x, prior=True):
        bias = dict(zip(joints, x))
        residuals, jacobians = [], []
        for s in samples:
            T, frames = camera_frames(s.key, s.q, bias)
            pc = (s.marker_xyz - T[:3, 3]) @ T[:3, :3]
            z = np.maximum(pc[:, 2], 0.01)
            fx, fy = s.K[0, 0], s.K[1, 1]
            uv = pc[:, :2] / z[:, None] * [fx, fy] + s.K[:2, 2]
            residuals.append((uv - s.marker_uv).ravel())
            du = np.stack([fx / z, np.zeros_like(z), -fx * pc[:, 0] / (z * z)], axis=1)
            dv = np.stack([np.zeros_like(z), fy / z, -fy * pc[:, 1] / (z * z)], axis=1)
            J = np.zeros((len(pc), 2, len(joints)))
            for name, typ, origin, axis in frames:
                if name not in ix or typ == "prismatic":
                    continue
                dp = np.cross(axis, s.marker_xyz - origin) @ T[:3, :3]
                J[:, 0, ix[name]] = (du * dp).sum(1)
                J[:, 1, ix[name]] = (dv * dp).sum(1)
            jacobians.append(J.reshape(-1, len(joints)))
        if prior:
            scale = 0.05 / np.deg2rad(1.0)
            residuals.append(x * scale)
            jacobians.append(np.eye(len(joints)) * scale)
        return np.concatenate(residuals), np.vstack(jacobians)

    x0 = np.zeros(len(joints))
    res = least_squares(
        lambda x: evaluate(x)[0],
        x0,
        jac=lambda x: evaluate(x)[1],
        bounds=(-np.deg2rad(2.0), np.deg2rad(2.0)),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=80,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
    )
    err0 = evaluate(x0, False)[0].reshape(-1, 2)
    err1 = evaluate(res.x, False)[0].reshape(-1, 2)
    report = {
        "views": coverage,
        "corners": len(err1),
        "before_px": float(np.linalg.norm(err0, axis=1).mean()),
        "after_px": float(np.linalg.norm(err1, axis=1).mean()),
        "median_px": float(np.median(np.linalg.norm(err1, axis=1))),
    }
    return {j: float(v) for j, v in zip(joints, res.x)}, report


def observed_camera(side, obs, bias, corrections=None):
    """Live camera pose via ArUco PnP when >= 8 corners visible, else calibrated FK."""
    from .config import STEREO_BASELINES
    nominal = camera_pose(side, obs["q"], bias)
    if corrections and side in corrections:
        fallback = nominal @ np.asarray(corrections[side], dtype=np.float64)
    elif side.endswith("_r") and corrections and side[:-2] in corrections:
        base = side[:-2]
        sh = np.eye(4, dtype=np.float64)
        sh[0, 3] = float(STEREO_BASELINES[base])
        fallback = camera_pose(base, obs["q"], bias) @ np.asarray(corrections[base], dtype=np.float64) @ sh
    else:
        fallback = nominal
    if "rgb" not in obs or side not in obs["rgb"] or "K" not in obs or side not in obs["K"]:
        return fallback, "fk"
    xyz, uv = detect_aruco(obs["rgb"][side])
    if len(xyz) < 8:
        return fallback, "fk"
    T_inv = np.linalg.inv(nominal)
    rvec = cv2.Rodrigues(T_inv[:3, :3])[0]
    tvec = T_inv[:3, 3].reshape(3, 1).copy()
    K = np.asarray(obs["K"][side], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        xyz.astype(np.float64), uv.astype(np.float64), K, None,
        rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return fallback, "fk"
    rvec, tvec = cv2.solvePnPRefineLM(xyz.astype(np.float64), uv.astype(np.float64), K, None, rvec, tvec)
    T_cam_w = np.eye(4)
    T_cam_w[:3, :3] = cv2.Rodrigues(rvec)[0]
    T_cam_w[:3, 3] = tvec.ravel()
    est = np.linalg.inv(T_cam_w)
    pixels, depths = project(K, est, xyz)
    rms = float(np.sqrt(np.mean(np.sum((pixels - uv) ** 2, axis=1))))
    ang = Rotation.from_matrix(est[:3, :3] @ nominal[:3, :3].T).magnitude()
    if rms > 2.5 or np.any(depths <= 0) or ang > 0.2 or np.linalg.norm(est[:3, 3] - nominal[:3, 3]) > 0.05:
        return fallback, "fk"
    if corrections is not None:
        corrections[side] = np.linalg.inv(nominal) @ est
    return est, "pnp"


def compute_bev_overview_goals(q, bias, K_dict, height_m=0.285):
    """Solve vertical top-down wrist-camera overview joint goals for both arms at current torso."""
    goals = {}
    for side in ("left", "right"):
        role = "socket" if side == "left" else "peg"
        xmin, xmax, ymin, ymax = PICKUP[role]
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        border = np.array([
            [xmin, ymin, TABLE_Z], [xmax, ymin, TABLE_Z],
            [xmax, ymax, TABLE_Z], [xmin, ymax, TABLE_Z],
        ])
        best = None
        K = np.asarray(K_dict[side], dtype=np.float64)
        for roll_deg in (90.0, 270.0, 0.0, 180.0):
            R = TOP_DOWN @ Rotation.from_euler("z", roll_deg, degrees=True).as_matrix()
            C = np.eye(4)
            C[:3, :3] = R
            C[:3, 3] = [cx, cy, TABLE_Z + height_m]
            uv, depth = project(K, C, border)
            if np.any(depth <= 0):
                continue
            margin = float(min(uv[:, 0].min(), uv[:, 1].min(), 639.0 - uv[:, 0].max(), 479.0 - uv[:, 1].max()))
            if margin < 8.0:
                continue
            target_tcp = C @ np.linalg.inv(MOUNTS[side]) @ TCP
            from .collision import config_hit
            sol = solve_ik_multi(
                side, target_tcp, q, bias, restarts=4,
                accept_fn=lambda e, _s=side, _q=q: config_hit({**_q, **e}, bias, sides=(_s,), check_self=True) is None,
            )
            if sol is None:
                continue
            travel = sum(abs(sol[j] - q[j]) for j in ARM[side])
            if best is None or travel < best[0]:
                best = (travel, sol)
        if best is None:
            # Fallback to slightly higher height (31.5-34 cm), still strictly self-collision-free!
            from .collision import config_hit
            for h_fb in (0.315, 0.340, 0.285):
                for roll_deg in (90.0, 270.0, 0.0, 180.0):
                    R = TOP_DOWN @ Rotation.from_euler("z", roll_deg, degrees=True).as_matrix()
                    C = np.eye(4)
                    C[:3, :3] = R
                    C[:3, 3] = [cx, cy, TABLE_Z + h_fb]
                    target_tcp = C @ np.linalg.inv(MOUNTS[side]) @ TCP
                    sol = solve_ik_multi(
                        side, target_tcp, q, bias, restarts=4,
                        accept_fn=lambda e, _s=side, _q=q: config_hit({**_q, **e}, bias, sides=(_s,), check_self=True) is None,
                    )
                    if sol is not None:
                        best = (0.0, sol)
                        break
                if best is not None:
                    break
        if best is not None:
            goals[side] = best[1]
    return goals


def run_fast_calibration(ctrl):
    """Fast 6-view ArUco calibration overlapped with moving into work posture + BEV overview.

    Returns dict {'left': bev_goal_left, 'right': bev_goal_right} in encoder coordinates.
    """
    ctrl.phase = "calibration"
    t0_sim = ctrl.sim_time()
    t0_wall = time.perf_counter()

    arm_offsets = json.loads(CALIB_POSES_PATH.read_text())
    # 4 maximally diverse sweep poses + initial view = 5 views x 3 cams (~160 ArUco corners -> <1.3 px in ~4.2s!)
    grid = [(-0.30, 0.25), (0.30, 0.25), (0.0, 0.55), (-0.30, 0.55)]

    # 1. Quick 100 mm vertical lift clear of standing/edge-spawned parts
    obs = ctrl.latest()
    lift_goal = {}
    for side in ("left", "right"):
        T = tcp_pose(side, obs["q"])
        T[2, 3] += 0.100
        enc, ok, _, _ = ik(side, T, obs["q"], iters=50)
        if ok:
            lift_goal.update(enc)
    if lift_goal:
        ctrl.move(lift_goal, duration=0.28)

    first = ctrl.settled_obs(timeout=0.30, vel_tol=0.03, min_frames=1)
    q0 = dict(first["q"])
    avail_cams = tuple(c for c in ALL_CAMS if c in first["rgb"])
    # Immutable camera/encoder snapshots can be processed during the next
    # posture move. Each worker owns its detector; consume results in capture
    # order so scheduling cannot change the nonlinear solve's input ordering.
    import os
    from concurrent.futures import ThreadPoolExecutor
    async_calib = os.environ.get('ASTRA_ASYNC_CALIB', '1') == '1'
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='Aruco') if async_calib else None
    pending = []
    samples = []

    def capture(snapshot):
        if pool is None:
            samples.extend(CalibSample.from_obs(cam, snapshot) for cam in avail_cams)
        else:
            pending.extend(pool.submit(CalibSample.from_obs, cam, snapshot) for cam in avail_cams)

    capture(first)

    # 2. Fast 4-pose sweep (both arms + head simultaneously) across ALL stereo cameras (~340 ArUco corners -> <0.8 px!)
    for k, (pan, tilt) in enumerate(grid):
        goal = {"head_0": q0["head_0"] + pan, "head_1": q0["head_1"] - 0.36 + tilt}
        for side in ("left", "right"):
            for j, d in arm_offsets[side][k].items():
                goal[j] = q0[j] + d
        ctrl.move(goal, duration=0.42)
        obs = ctrl.settled_obs(timeout=0.28, vel_tol=0.035, min_frames=1)
        capture(obs)

    # 3. Overlap nonlinear ArUco solve with transitioning to work torso + ready arms!
    solve_out = {}

    def _solve():
        try:
            if pool is not None:
                samples.extend(f.result() for f in pending)
            bias, report = solve_markers(samples)
            solve_out["bias"] = bias
            solve_out["report"] = report
        except Exception as exc:
            solve_out["error"] = str(exc)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    th = threading.Thread(target=_solve, daemon=True)
    th.start()

    # Raise arms to high ready pose, then lean torso into work posture + aim head
    ready_both = {**READY_ARM["left"], **READY_ARM["right"]}
    ctrl.move(ready_both, duration=0.36)
    ctrl.move({**WORK_TORSO, **HEAD_WORK}, duration=0.44)
    th.join()

    if "bias" in solve_out:
        ctrl.bias = solve_out["bias"]
        rep = solve_out["report"]
        ctrl.calib_report = dict(rep)
        ctrl.log(
            f"CALIB OK in {ctrl.sim_time() - t0_sim:.2f}s sim ({time.perf_counter() - t0_wall:.2f}s wall): "
            f"{rep['before_px']:.2f}px -> {rep['after_px']:.2f}px ({rep['corners']} corners)"
        )
    else:
        ctrl.bias = {}
        ctrl.log(f"CALIB FALLBACK (zero bias): {solve_out.get('error')}")

    # 4. Compute & move to dual-arm vertical BEV overview pose (31 cm matches ShapeCNN training & prevents clipping!)
    obs = ctrl.latest()
    q_work = dict(obs["q"])
    bev_goals = compute_bev_overview_goals(q_work, ctrl.bias, obs["K"], height_m=0.320)
    if bev_goals:
        both = {}
        for g in bev_goals.values():
            both.update(g)
        ctrl.move(both, v=ARM_V, a=ARM_A, min_time=0.35)
        ctrl.settled_obs(timeout=0.24, vel_tol=0.035, min_frames=1)
    return bev_goals
