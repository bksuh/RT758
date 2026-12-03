"""Insertion-hover peg-in-socket relative pose from stereo depth + constrained CAD ICP (rby1_stereo_precision).

Replaces `stereo_depth.compute_stereo_icp_alignment` when FA_RELPOSE=1 (default):
  - socket: planar ICP (x, y, yaw) on the bin floor; peg: jaw-constrained ICP (rot about closing axis, slide in x/z)
  - multi-hypothesis starts (peg slide/tilt, socket yaw/xy), scored by 2 mm inlier ratio
  - left wrist + head stereo fused in the robot base frame
Offline on 36 captured insertion scenes (tools/eval_fa_icp_offline.py): within 3 mm / 3 deg 26/36
vs 4/36 for the previous ICP (prior alone 2/36).
The result is expressed as a corrected in-hand peg transform with the socket estimate folded in, so the rest
of the insertion loop (which keeps `T_sock_eff` fixed) is unchanged.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_SP_ROOT = Path(__file__).resolve().parents[2]          # independent rby1_fast_astra
if str(_SP_ROOT) not in sys.path:
    sys.path.insert(0, str(_SP_ROOT))

ENABLED = os.environ.get("FA_RELPOSE", "0") != "0"
_CALLS = [0]


def wait_render_stable(ctrl, obs, cams=("left", "left_r", "head", "head_r"), max_s=0.35, tol=0.8, need=2):
    """Return the first observation whose stereo images stopped changing (render lag / temporal-AA ghosting).

    Encoders settle before the rendered frame does: right after a move the wrist/head images can still show the
    previous peg position. Compares consecutive frames (grey, 1/4 res, mean |diff| in grey levels).
    Returns (obs, waited_s, last_diff).
    """
    import cv2

    def _g(o):
        return [cv2.cvtColor(np.ascontiguousarray(o["rgb"][c][::4, ::4, :3]), cv2.COLOR_RGB2GRAY).astype(np.float32)
                for c in cams if c in o.get("rgb", {})]

    t0 = float(obs["time"])
    prev, calm, diff = _g(obs), 0, float("nan")
    seq, cur = ctrl.wait_obs()
    while float(cur["time"]) - t0 < max_s:
        g = _g(cur)
        if len(g) == len(prev) and g:
            diff = max(float(np.mean(np.abs(a - b))) for a, b in zip(g, prev))
            calm = calm + 1 if diff < tol else 0
            if calm >= need:
                break
        prev = g
        seq, cur = ctrl.wait_obs(seq)
    return cur, float(cur["time"]) - t0, diff


def _dump(views, obs, shape, tag, Ts, Tp, T_s, T_p, T_tcp, out):
    """Save inputs (npz) + an overlay image (prior CAD red, estimate green) for offline replay / review."""
    d = os.environ.get("FAST_ASM_RELPOSE_DUMP", "").strip()
    if not d:
        return
    import cv2
    from stereo.inhand_icp import cad_cloud
    dd = Path(d)
    dd.mkdir(parents=True, exist_ok=True)
    k = _CALLS[0]
    _CALLS[0] += 1
    stem = f"{k:03d}_{shape}_{tag}"
    arr = {"shape": shape, "tag": tag, "T_sock_prior": Ts, "T_peg_prior": Tp, "T_sock_est": T_s, "T_peg_est": T_p,
           "T_tcp": np.eye(4) if T_tcp is None else np.asarray(T_tcp, float),
           "q_names": np.array(list(obs["q"].keys())), "q": np.array(list(obs["q"].values()), float),
           "ok": out["ok"], "lat_mm": out["lat_mm"], "tilt_deg": out["tilt_deg"]}
    for c, v in views.items():
        arr[f"rgb_{c}"], arr[f"rgb_{c}_r"] = obs["rgb"][c], obs["rgb"][f"{c}_r"]
        arr[f"K_{c}"], arr[f"Tcam_{c}"], arr[f"depth_{c}"] = v["K"], v["T_world_cam"], v["depth"].astype(np.float16)
    np.savez_compressed(dd / f"{stem}.npz", **arr)
    tiles, zoom = [], None
    for c, v in views.items():
        img = np.ascontiguousarray(obs["rgb"][c][..., :3][..., ::-1]).copy()
        Tci = np.linalg.inv(v["T_world_cam"])
        all_uv = []
        for part, T0, T1 in ((f"{shape}_socket", Ts, T_s), (f"{shape}_peg", Tp, T_p)):
            pts = cad_cloud(part)[0][::20]
            for T, col in ((T0, (40, 40, 230)), (T1, (60, 230, 60))):
                pc = (pts @ T[:3, :3].T + T[:3, 3]) @ Tci[:3, :3].T + Tci[:3, 3]
                okz = pc[:, 2] > 0.05
                uv = (pc[okz, :2] / pc[okz, 2:3]) @ v["K"][:2, :2].T + v["K"][:2, 2]
                all_uv.append(uv)
                for u, w in uv.astype(int):
                    if 0 <= u < img.shape[1] and 0 <= w < img.shape[0]:
                        cv2.circle(img, (int(u), int(w)), 1, col, -1)
        cv2.putText(img, f"{c} {tag} ok={out['ok']} lat={out['lat_mm']:.1f}mm tilt={out['tilt_deg']:.1f}d", (8, 22), 0, .55, (255, 255, 255), 2)
        if zoom is None and all_uv:                      # 2x crop around the parts in the first (left) view
            uv = np.concatenate(all_uv)
            cu, cv_ = np.clip(np.median(uv, 0), [80, 60], [img.shape[1] - 80, img.shape[0] - 60]).astype(int)
            crop = img[max(0, cv_ - 120):cv_ + 120, max(0, cu - 160):cu + 160]
            zoom = cv2.resize(crop, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            cv2.putText(zoom, "zoom  red=prior  green=estimate", (8, 22), 0, .55, (255, 255, 255), 2)
        tiles.append(img)
    if zoom is not None:
        tiles.append(zoom)
    cv2.imwrite(str(dd / f"{stem}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])


def relpose_alignment(stereo_engine, obs, bias, camera_corrections, shape, T_sock_expected, Tp_expected,
                      use_left=True, variant="new_jaw", T_tcp=None, max_pts=3000, tag=""):
    """Returns dict(ok, Tp_rel, lat_mm, dz_mm, tilt_deg, yaw_deg, n_sock, n_peg, rms_sock, rms_peg, ms, cams).

    `Tp_rel` = peg pose such that (T_sock_expected, Tp_rel) has the measured peg-in-socket relative pose.
    """
    from stereo import relpose
    from .calibration import observed_camera
    from .config import STEREO_BASELINES

    t0 = time.perf_counter()
    Ts = np.asarray(T_sock_expected, dtype=np.float64)
    Tp = np.asarray(Tp_expected, dtype=np.float64)
    out = {"ok": False, "Tp_rel": Tp, "lat_mm": 0.0, "dz_mm": 0.0, "tilt_deg": 0.0, "yaw_deg": 0.0,
           "n_sock": 0, "n_peg": 0, "rms_sock": 99.0, "rms_peg": 99.0, "ms": 0.0, "cams": ""}
    views, depth_ms = {}, 0.0
    for c in (("left", "head") if use_left else ("head",)):
        rk = f"{c}_r"
        if c not in obs.get("rgb", {}) or rk not in obs.get("rgb", {}):
            continue
        K = np.asarray(obs["K"][c], dtype=np.float64)
        z, _, ms = stereo_engine.infer_depth(obs["rgb"][c], obs["rgb"][rk], K, STEREO_BASELINES[c], vis_cam=c)
        if z is None:
            continue
        depth_ms += float(ms)
        Tc, _ = observed_camera(c, obs, bias, camera_corrections)
        views[c] = dict(depth=np.asarray(z, dtype=np.float32), rgb=obs["rgb"][c], K=K, T_world_cam=np.asarray(Tc, float))
    if not views:
        return out
    var = variant if "left" in views else "new_jaw"
    closing = None if T_tcp is None else np.asarray(T_tcp, float)[:3, 0]     # TCP x = finger closing axis
    T_s, T_p, info = relpose.estimate(views, shape, Ts, Tp, variant=var, closing_world=closing, max_pts=max_pts)
    ax_part = (Tp[:3, :3].T @ closing) if closing is not None else np.array([0.0, 1.0, 0.0])
    # fold the socket correction into the peg: keep Ts fixed, preserve the measured relative pose
    Tp_rel = Ts @ np.linalg.inv(T_s) @ T_p
    D = np.linalg.inv(Tp) @ Tp_rel
    dw = Tp_rel[:3, 3] - Tp[:3, 3]
    out.update(
        ok=bool(info["ok"]), Tp_rel=Tp_rel, lat_mm=float(np.linalg.norm(dw[:2]) * 1e3), dz_mm=float(dw[2] * 1e3),
        tilt_deg=float(np.degrees(np.arccos(np.clip(Tp[:3, 2] @ Tp_rel[:3, 2], -1, 1)))),
        yaw_deg=float(np.degrees(Rotation.from_matrix(D[:3, :3]).as_rotvec()[2])),
        n_sock=info["n_sock"], n_peg=info["n_peg"], rms_sock=info["rms_sock"], rms_peg=info["rms_peg"],
        inl_sock=info["inl_sock"], inl_peg=info["inl_peg"], slip_mm=info["slip_mm"],
        ms=(time.perf_counter() - t0) * 1e3, depth_ms=depth_ms, cams="+".join(c[0].upper() for c in views),
        close_ax="xyz"[int(np.argmax(np.abs(ax_part)))],
    )
    try:
        _dump(views, obs, shape, tag, Ts, Tp, T_s, T_p, T_tcp, out)
    except Exception as exc:  # visualisation must never break the mission
        out["dump_err"] = repr(exc)
    return out
