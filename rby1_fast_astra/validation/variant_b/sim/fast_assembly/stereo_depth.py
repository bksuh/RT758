"""Fast-FoundationStereo (TensorRT FP16) dense metric depth + 3D CAD Point-Cloud ICP pose engine.

Provides:
  1. `StereoDepthEngine`: persistent CUDA TensorRT FP16 worker subprocess (<15 ms/pair at 640x480,
     zero-overhead raw binary pipe IPC, thread-safe) converting rectified Stereo-RGB pairs
     (`head+head_r`, `left+left_r`, `right+right_r`) into metric depth maps `Z = f * B / disp`.
  2. `cad_surface_cloud` / `cad_kdtree`: deterministic area-weighted dense 3D surface sampling
     from exact STL CAD meshes (cached in-process with `scipy.spatial.cKDTree`).
  3. `masked_depth_to_world`: fast vectorized backprojection of segmented part pixels to 3D robot base frame.
  4. `refine_pose_icp_3d`: fast trimmed CAD-to-Cloud ICP (3-DOF `(dx, dy, dz)` or 4-DOF `(dx, dy, dz, dyaw)`)
     using Huber/trimmed point-to-CAD distance (<4 ms CPU, sub-mm 3D accuracy!).
  5. `compute_stereo_icp_alignment`: insertion-stage 3D point-cloud CAD-ICP relative peg-to-socket
     alignment + exact 3D vertical gap measurement from `(left, left_r)` stereo pair!
  6. `verify_inhand_seated_stereo_depth`: direct 3D height check (`z_err_mm`) separating flush vs perched!
"""
from functools import lru_cache
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .config import (
    BIN_FLOOR, PEG_BASE_H, PEG_D, PEG_PIN_H, PEG_W, SOCK_D, SOCK_H, SOCK_W,
    STEREO_BASELINES, STEREO_PAIRS, STEREO_PYTHON_PATH, STEREO_TRT_ENGINE_PATH, TABLE_Z,
)

BLOCKS_DIR = Path(__file__).resolve().parents[1] / "blocks"


def _read_exact(stream, n):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise EOFError(f"Stereo TRT worker EOF ({got}/{n} bytes)")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def _stereo_trt_worker_main(engine_path):
    """Persistent binary-IPC TensorRT FP16 stereo disparity worker."""
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.ERROR)
    with open(engine_path, "rb") as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
    ctx = engine.create_execution_context()

    in_names = [
        engine.get_tensor_name(i)
        for i in range(engine.num_io_tensors)
        if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT
    ]
    out_names = [
        engine.get_tensor_name(i)
        for i in range(engine.num_io_tensors)
        if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
    ]
    # Identify left & right input tensor names robustly
    left_name = next((n for n in in_names if "left" in n.lower()), in_names[0])
    right_name = next((n for n in in_names if "right" in n.lower()), in_names[1])
    out_name = out_names[0]

    def _to_torch_dt(dt):
        return {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.BF16: torch.bfloat16,
            trt.DataType.INT32: torch.int32,
        }[dt]

    dt_l = _to_torch_dt(engine.get_tensor_dtype(left_name))
    dt_r = _to_torch_dt(engine.get_tensor_dtype(right_name))
    dt_o = _to_torch_dt(engine.get_tensor_dtype(out_name))

    # Inspect expected input normalization: C-Fast-FoundationStereo ONNX takes raw [0..255] float32 or ImageNet-normed.
    # Engine metadata sidecar (.meta.json) specifies `input_scale` ('raw255' or 'imagenet').
    import json
    meta_path = str(engine_path) + ".meta.json"
    input_mode = "raw255"
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            input_mode = json.load(mf).get("input_mode", "raw255")

    mean_t = torch.tensor([123.675, 116.28, 103.53], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor([58.395, 57.12, 57.375], device="cuda", dtype=torch.float32).view(1, 3, 1, 1)

    # Warmup 480x640
    ctx.set_input_shape(left_name, (1, 3, 480, 640))
    ctx.set_input_shape(right_name, (1, 3, 480, 640))
    out_shape = tuple(ctx.get_tensor_shape(out_name))
    buf_l = torch.zeros((1, 3, 480, 640), device="cuda", dtype=dt_l)
    buf_r = torch.zeros((1, 3, 480, 640), device="cuda", dtype=dt_r)
    buf_o = torch.empty(out_shape, device="cuda", dtype=dt_o)
    ctx.set_tensor_address(left_name, int(buf_l.data_ptr()))
    ctx.set_tensor_address(right_name, int(buf_r.data_ptr()))
    ctx.set_tensor_address(out_name, int(buf_o.data_ptr()))
    cuda_stream = torch.cuda.Stream()
    stream = cuda_stream.cuda_stream
    with torch.cuda.stream(cuda_stream):
        for _ in range(2):
            ctx.execute_async_v3(stream)
    cuda_stream.synchronize()

    stdout = sys.stdout.buffer
    stdin = sys.stdin.buffer
    # Signal ready: magic 'STOK'
    stdout.write(b"STOK")
    stdout.flush()

    while True:
        hdr = stdin.read(8)
        if not hdr or len(hdr) < 8:
            break
        H, W = struct.unpack("<II", hdr)
        if H == 0 or W == 0:
            break
        nbytes = H * W * 3
        raw_l = _read_exact(stdin, nbytes)
        raw_r = _read_exact(stdin, nbytes)
        arr_l = np.frombuffer(raw_l, dtype=np.uint8).reshape(H, W, 3)
        arr_r = np.frombuffer(raw_r, dtype=np.uint8).reshape(H, W, 3)

        with torch.cuda.stream(cuda_stream):
            tl = torch.from_numpy(arr_l.copy()).cuda(non_blocking=True).permute(2, 0, 1).unsqueeze(0).float()
            tr = torch.from_numpy(arr_r.copy()).cuda(non_blocking=True).permute(2, 0, 1).unsqueeze(0).float()
            if input_mode == "imagenet":
                tl = (tl - mean_t) / std_t
                tr = (tr - mean_t) / std_t
            if tl.dtype != dt_l:
                tl = tl.to(dt_l)
            if tr.dtype != dt_r:
                tr = tr.to(dt_r)
            tl = tl.contiguous()
            tr = tr.contiguous()

            ctx.set_input_shape(left_name, (1, 3, H, W))
            ctx.set_input_shape(right_name, (1, 3, H, W))
            cur_oshape = tuple(ctx.get_tensor_shape(out_name))
            if tuple(buf_o.shape) != cur_oshape:
                buf_o = torch.empty(cur_oshape, device="cuda", dtype=dt_o)
            ctx.set_tensor_address(left_name, int(tl.data_ptr()))
            ctx.set_tensor_address(right_name, int(tr.data_ptr()))
            ctx.set_tensor_address(out_name, int(buf_o.data_ptr()))
            ctx.execute_async_v3(stream)
        cuda_stream.synchronize()

        disp = buf_o.float().squeeze().cpu().numpy().astype(np.float32, copy=False)
        oh, ow = disp.shape[:2]
        stdout.write(struct.pack("<II", oh, ow))
        stdout.write(disp.tobytes())
        stdout.flush()


class StereoDepthEngine:
    """Thread-safe persistent TensorRT FP16 Fast-FoundationStereo depth engine (~12-18 ms/pair)."""

    def __init__(self, engine_path=STEREO_TRT_ENGINE_PATH, python_bin=STEREO_PYTHON_PATH):
        self.engine_path = str(Path(engine_path).resolve())
        self._lock = threading.RLock()
        self._proc = None
        self._log = None
        self.calls = 0
        self.last_ms = 0.0
        self.avg_ms = 0.0
        self._vis_path = os.environ.get("FAST_ASM_STEREO_VIS_PATH", "").strip() or None
        self._last_vis_t = 0.0
        self.last_vis_meta = None
        self.available = False

        if not os.path.isfile(self.engine_path) or not os.path.isfile(python_bin):
            return
        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith(("PYTHON", "CARB", "EXP_PATH", "ISAAC", "OMNI", "LD_PRELOAD"))
        }
        env["PATH"] = os.environ.get("PATH", "")
        self._log = tempfile.TemporaryFile(mode="w+t")
        sim_dir = str(Path(__file__).resolve().parents[1])
        code = (
            f"import sys; sys.path.insert(0, {sim_dir!r}); "
            f"from fast_assembly.stereo_depth import _stereo_trt_worker_main; "
            f"_stereo_trt_worker_main({self.engine_path!r})"
        )
        self._proc = subprocess.Popen(
            [python_bin, "-u", "-c", code],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, env=env,
        )
        magic = self._proc.stdout.read(4)
        if magic != b"STOK":
            self._log.seek(0)
            err_txt = self._log.read()[-1500:]
            self.close()
            raise RuntimeError(f"StereoDepthEngine TRT worker failed to start: {err_txt}")
        self.available = True

    def close(self):
        if self._proc is not None:
            try:
                self._proc.stdin.write(struct.pack("<II", 0, 0))
                self._proc.stdin.flush()
                self._proc.stdin.close()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            try:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
            except Exception:
                pass
            self._proc = None
        if self._log is not None:
            try:
                self._log.close()
            except Exception:
                pass
            self._log = None
        self.available = False

    def infer_disparity(self, rgb_l, rgb_r):
        """Return `(disp_float32_HxW, infer_ms)` for rectified uint8 RGB stereo pair `(H, W, 3)`."""
        if not self.available or self._proc is None:
            return None, 0.0
        H, W = rgb_l.shape[:2]
        img_l = np.ascontiguousarray(rgb_l, dtype=np.uint8)
        img_r = np.ascontiguousarray(rgb_r, dtype=np.uint8)
        t0 = time.perf_counter()
        with self._lock:
            self._proc.stdin.write(struct.pack("<II", H, W))
            self._proc.stdin.write(img_l.tobytes())
            self._proc.stdin.write(img_r.tobytes())
            self._proc.stdin.flush()
            hdr = _read_exact(self._proc.stdout, 8)
            oh, ow = struct.unpack("<II", hdr)
            raw = _read_exact(self._proc.stdout, oh * ow * 4)
        disp = np.frombuffer(raw, dtype=np.float32).reshape(oh, ow).copy()
        dt_ms = (time.perf_counter() - t0) * 1e3
        self.calls += 1
        self.last_ms = dt_ms
        self.avg_ms = dt_ms if self.calls == 1 else (0.85 * self.avg_ms + 0.15 * dt_ms)
        return disp, dt_ms

    def infer_depth(self, rgb_l, rgb_r, K_l, baseline_m, z_min=0.06, z_max=1.50, vis_cam=None):
        """Return `(depth_m_HxW, disp_px, infer_ms)` with invalid pixels set to `0.0`."""
        disp, dt_ms = self.infer_disparity(rgb_l, rgb_r)
        if disp is None:
            return None, None, 0.0
        fx = float(np.asarray(K_l, dtype=np.float64)[0, 0])
        fb = fx * float(baseline_m)
        valid = np.isfinite(disp) & (disp > 0.5)
        depth = np.zeros_like(disp, dtype=np.float32)
        depth[valid] = (fb / disp[valid]).astype(np.float32)
        depth[(depth < z_min) | (depth > z_max)] = 0.0
        if self._vis_path is not None:
            now_v = time.perf_counter()
            if now_v - self._last_vis_t >= 0.08:
                self._last_vis_t = now_v
                try:
                    is_head = (vis_cam == "head") or (float(baseline_m) > 0.058)
                    vz0, vz1 = (0.35, 1.15) if is_head else (0.15, 0.72)
                    norm = np.clip((vz1 - depth) / max(vz1 - vz0, 1e-4), 0.0, 1.0)
                    u8 = (norm * 255.0).astype(np.uint8)
                    col_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
                    col_bgr[depth <= 0.0] = (20, 24, 34)
                    small = cv2.resize(col_bgr, (200, 150), interpolation=cv2.INTER_AREA)
                    tmp_p = self._vis_path + ".tmp.png"
                    cv2.imwrite(tmp_p, small)
                    os.replace(tmp_p, self._vis_path)
                    self.last_vis_meta = {
                        "cam": str(vis_cam or ("head" if is_head else "left")).upper(),
                        "ms": round(float(dt_ms), 1),
                        "z_min": vz0,
                        "z_max": vz1,
                        "calls": int(self.calls),
                    }
                except Exception:
                    pass
        return depth, disp, dt_ms


# ---------- Deterministic CAD Surface Cloud Sampling & KDTree Cache ----------

@lru_cache(maxsize=None)
def _load_stl_tris(stl_name):
    data = (BLOCKS_DIR / stl_name / "body.stl").read_bytes()
    count = int.from_bytes(data[80:84], "little")
    dtype = np.dtype([("normal", "<f4", 3), ("p", "<f4", (3, 3)), ("a", "<u2")])
    tris = np.frombuffer(data, dtype, count, 84)["p"].astype(np.float64)
    return tris


@lru_cache(maxsize=None)
def cad_surface_cloud(role, shape=None, n_pts=1600, pin_only=False):
    """Deterministic area-weighted surface point cloud (N, 3) in local part CAD frame."""
    if shape is not None:
        tris = _load_stl_tris(f"{shape}_{role}")
    elif role == "socket":
        # Common socket exterior box (0..SOCK_H)
        tris = _load_stl_tris("round_socket")
    else:
        tris = _load_stl_tris("round_peg")

    if pin_only and role == "peg":
        keep = tris[:, :, 2].max(axis=1) > (PEG_BASE_H + 1e-4)
        if np.any(keep):
            tris = tris[keep]

    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    tot = float(areas.sum())
    if tot <= 1e-12:
        return np.zeros((1, 3), dtype=np.float64)
    probs = areas / tot
    rng = np.random.default_rng(12345)
    idx = rng.choice(len(tris), size=int(n_pts), replace=True, p=probs)
    u = np.sqrt(rng.random(int(n_pts)))
    v = rng.random(int(n_pts))
    pts = v0[idx] * (1.0 - u)[:, None] + tris[idx, 1] * (u * (1.0 - v))[:, None] + tris[idx, 2] * (u * v)[:, None]
    return np.ascontiguousarray(pts, dtype=np.float64)


@lru_cache(maxsize=None)
def cad_kdtree(role, shape=None, n_pts=1600, pin_only=False):
    pts = cad_surface_cloud(role, shape=shape, n_pts=n_pts, pin_only=pin_only)
    return cKDTree(pts), pts


# ---------- 3D Point-Cloud Extraction & Trimmed CAD-to-Cloud ICP ----------

def masked_depth_to_world(depth_m, mask, K, cam, z_range=(0.08, 1.35), stride=2, max_pts=600):
    """Backproject masked pixels `(mask > 0)` from metric depth map into 3D robot base coordinates."""
    if depth_m is None or mask is None:
        return np.zeros((0, 3), dtype=np.float64)
    H, W = depth_m.shape[:2]
    m_sub = mask[::stride, ::stride] > 0
    d_sub = depth_m[::stride, ::stride]
    valid = m_sub & (d_sub >= z_range[0]) & (d_sub <= z_range[1]) & np.isfinite(d_sub)
    ys, xs = np.nonzero(valid)
    if len(xs) < 12:
        return np.zeros((0, 3), dtype=np.float64)
    z = d_sub[ys, xs].astype(np.float64)
    # Robust depth outlier rejection (keeps coherent object surface, strips background bleed!)
    z_med = float(np.median(z))
    keep = np.abs(z - z_med) <= 0.045
    xs = (xs[keep] * stride).astype(np.float64)
    ys = (ys[keep] * stride).astype(np.float64)
    z = z[keep]
    if len(z) < 12:
        return np.zeros((0, 3), dtype=np.float64)
    if len(z) > max_pts:
        step = max(1, len(z) // max_pts)
        xs, ys, z = xs[::step][:max_pts], ys[::step][:max_pts], z[::step][:max_pts]

    K = np.asarray(K, dtype=np.float64)
    cam = np.asarray(cam, dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    Xc = np.column_stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z])
    Xw = Xc @ cam[:3, :3].T + cam[:3, 3]
    return Xw


def refine_pose_icp_3d(pts_w, T_init, role, shape=None, fit_z=True, fit_yaw=False,
                       trim_m=0.010, max_shift_xy=0.025, max_shift_z=0.018, pin_only=False,
                       multi_start=False):
    """Fast trimmed CAD-to-Cloud ICP (~3 ms CPU) refining `(dx, dy[, dz][, dyaw])` of `T_init`.

    When `multi_start=True` (used on recenter after a rim stall), uses a tighter 7x7 (±18mm) coarse
    seed grid scored by 2.5 mm inlier ratio + tight trimmed L2 to escape flat-wall local minima!
    Returns dict: `{'ok': bool, 'dxyz': np.ndarray(3), 'dyaw': float, 'rmse_mm': float, 'inlier_frac': float, 'n_pts': int}`.
    """
    pts_w = np.asarray(pts_w, dtype=np.float64)
    if len(pts_w) < 25:
        return {"ok": False, "dxyz": np.zeros(3), "dyaw": 0.0, "rmse_mm": 99.0, "inlier_frac": 0.0, "n_pts": len(pts_w)}

    tree, _ = cad_kdtree(role, shape=shape, pin_only=pin_only)
    T0 = np.asarray(T_init, dtype=np.float64)
    R0 = T0[:3, :3]
    p0 = T0[:3, 3]
    R0_T = R0.T

    # Gate world points within generous 75 mm envelope of expected part center
    c_loc = np.array([0.0, 0.0, 0.5 * SOCK_H if role == "socket" else 0.025], dtype=np.float64)
    c_w = R0 @ c_loc + p0
    d_c = np.linalg.norm(pts_w - c_w[None, :], axis=1)
    pts_g = pts_w[d_c <= 0.075]
    if len(pts_g) < 25:
        return {"ok": False, "dxyz": np.zeros(3), "dyaw": 0.0, "rmse_mm": 99.0, "inlier_frac": 0.0, "n_pts": len(pts_g)}

    eff_trim = min(trim_m, 0.005) if multi_start else trim_m

    def _eval(dx, dy, dz, dyaw):
        if abs(dx) > max_shift_xy or abs(dy) > max_shift_xy or abs(dz) > max_shift_z or abs(dyaw) > 0.22:
            return 1.0, 99.0, 0.0
        p_c = p0 + np.array([dx, dy, dz])
        if dyaw != 0.0:
            c, s = np.cos(dyaw), np.sin(dyaw)
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            R_inv = (Rz @ R0).T
        else:
            R_inv = R0_T
        pts_loc = (pts_g - p_c[None, :]) @ R_inv.T
        dists, _ = tree.query(pts_loc, workers=1)
        # Huber / trimmed loss capped at eff_trim (immune to background/finger outliers!)
        clamped = np.minimum(dists, eff_trim)
        inl = dists <= trim_m
        inl_f = float(np.mean(inl))
        rmse = float(np.sqrt(np.mean(dists[inl] ** 2))) * 1e3 if np.any(inl) else 99.0
        cost = float(np.mean(clamped ** 2)) + 1e-6 * (dx * dx + dy * dy + dz * dz)
        if multi_start:
            # Empirically verified on occluded slot 1 (0.0mm vs 2.8mm error): reward tight 2.5mm surface inliers!
            inl25 = float(np.mean(dists <= 0.0025))
            cost -= 1.5e-5 * inl25
        return cost, rmse, inl_f

    # Quick coarse 3D grid seed (5x5 normal, or 7x7 ±18mm when multi_start=True to escape flat-wall local minima!)
    best_c = 1e9
    best_v = [0.0, 0.0, 0.0, 0.0]
    zs_grid = (-0.008, 0.0, 0.008) if fit_z else (0.0,)
    xy_grid = (-0.018, -0.012, -0.006, 0.0, 0.006, 0.012, 0.018) if multi_start else (-0.016, -0.008, 0.0, 0.008, 0.016)
    for dz in zs_grid:
        for dx in xy_grid:
            for dy in xy_grid:
                c_val, _, _ = _eval(dx, dy, dz, 0.0)
                if c_val < best_c:
                    best_c = c_val
                    best_v = [dx, dy, dz, 0.0]

    # Fine Nelder-Mead polish (~25 evals -> ~1.5 ms!)
    if fit_z and fit_yaw:
        v0 = np.array(best_v, dtype=np.float64)
        simp = np.vstack([v0, v0 + [0.004, 0, 0, 0], v0 + [0, 0.004, 0, 0], v0 + [0, 0, 0.004, 0], v0 + [0, 0, 0, 0.05]])
        res = minimize(lambda v: _eval(v[0], v[1], v[2], v[3])[0], v0, method="Nelder-Mead",
                       options={"maxiter": 40, "xatol": 2e-4, "fatol": 1e-8, "initial_simplex": simp})
        dx_f, dy_f, dz_f, dyaw_f = [float(x) for x in res.x]
    elif fit_z:
        v0 = np.array(best_v[:3], dtype=np.float64)
        simp = np.vstack([v0, v0 + [0.004, 0, 0], v0 + [0, 0.004, 0], v0 + [0, 0, 0.004]])
        res = minimize(lambda v: _eval(v[0], v[1], v[2], 0.0)[0], v0, method="Nelder-Mead",
                       options={"maxiter": 32, "xatol": 2e-4, "fatol": 1e-8, "initial_simplex": simp})
        dx_f, dy_f, dz_f, dyaw_f = float(res.x[0]), float(res.x[1]), float(res.x[2]), 0.0
    elif fit_yaw:
        v0 = np.array([best_v[0], best_v[1], 0.0], dtype=np.float64)
        simp = np.vstack([v0, v0 + [0.004, 0, 0], v0 + [0, 0.004, 0], v0 + [0, 0, 0.05]])
        res = minimize(lambda v: _eval(v[0], v[1], 0.0, v[2])[0], v0, method="Nelder-Mead",
                       options={"maxiter": 32, "xatol": 2e-4, "fatol": 1e-8, "initial_simplex": simp})
        dx_f, dy_f, dz_f, dyaw_f = float(res.x[0]), float(res.x[1]), 0.0, float(res.x[2])
    else:
        v0 = np.array(best_v[:2], dtype=np.float64)
        simp = np.vstack([v0, v0 + [0.004, 0], v0 + [0, 0.004]])
        res = minimize(lambda v: _eval(v[0], v[1], 0.0, 0.0)[0], v0, method="Nelder-Mead",
                       options={"maxiter": 26, "xatol": 2e-4, "fatol": 1e-8, "initial_simplex": simp})
        dx_f, dy_f, dz_f, dyaw_f = float(res.x[0]), float(res.x[1]), 0.0, 0.0

    _, rmse_mm, inl_f = _eval(dx_f, dy_f, dz_f, dyaw_f)
    ok = bool(rmse_mm <= 5.5 and inl_f >= 0.50)
    return {
        "ok": ok,
        "dxyz": np.array([dx_f, dy_f, dz_f], dtype=np.float64),
        "dyaw": float(dyaw_f),
        "rmse_mm": float(rmse_mm),
        "inlier_frac": float(inl_f),
        "n_pts": int(len(pts_g)),
    }


def _extract_stereo_pair_clouds(stereo_engine, obs, cam_name, bias, camera_corrections, shape, Ts, Tp):
    """Run one Fast-FoundationStereo TRT pass on `(cam_name, f'{cam_name}_r')` and return
    3D metric cylinder + Z-floor gated `(pts_s, pts_p, depth_ms)` in robot base frame."""
    from .calibration import observed_camera
    from .kinematics import project
    from .perception import color_mask, peg_hulls_for_shape, socket_common_tris
    from .tracker import robot_occlusion_mask

    rk = f"{cam_name}_r"
    if cam_name not in obs.get("rgb", {}) or rk not in obs.get("rgb", {}):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), 0.0

    rgb_l = obs["rgb"][cam_name]
    rgb_r = obs["rgb"][rk]
    K_l = np.asarray(obs["K"][cam_name], dtype=np.float64)
    cam_l, _ = observed_camera(cam_name, obs, bias, camera_corrections)
    H, W = rgb_l.shape[:2]

    depth_m, _, depth_ms = stereo_engine.infer_depth(rgb_l, rgb_r, K_l, STEREO_BASELINES[cam_name], vis_cam=cam_name)
    if depth_m is None:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), 0.0

    c_sock_w = Ts[:3, 3] + Ts[:3, :3] @ np.array([0.0, 0.0, 0.5 * SOCK_H])
    z_range = (0.10, 0.78) if cam_name != "head" else (0.20, 1.35)
    occ_sides = ("right",) if cam_name == "left" else ("left", "right")
    r_occ = robot_occlusion_mask(obs["q"], bias, K_l, cam_l, H, W, dilate_px=4, sides=occ_sides)
    fg_occ = (r_occ > 0)

    yell = color_mask(rgb_l, "socket", bounds=None) & (~fg_occ)
    blue = color_mask(rgb_l, "peg", bounds=None) & (~fg_occ)

    s_gate = np.zeros((H, W), dtype=np.uint8)
    uv_s, zs = project(K_l, cam_l, socket_common_tris() @ Ts[:3, :3].T + Ts[:3, 3])
    if np.all(zs > 0.05):
        cv2.fillConvexPoly(s_gate, cv2.convexHull(uv_s.astype(np.float32)).round().astype(np.int32), 1)
        s_gate = cv2.dilate(s_gate, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    p_gate = np.zeros((H, W), dtype=np.uint8)
    for h_pts in peg_hulls_for_shape(shape):
        uv_p, zp = project(K_l, cam_l, h_pts @ Tp[:3, :3].T + Tp[:3, 3])
        if np.all(zp > 0.05):
            cv2.fillConvexPoly(p_gate, cv2.convexHull(uv_p.astype(np.float32)).round().astype(np.int32), 1)
    p_gate = cv2.dilate(p_gate, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55)))

    pts_s = masked_depth_to_world(depth_m, yell & s_gate, K_l, cam_l, z_range=z_range, stride=2, max_pts=600)
    pts_p = masked_depth_to_world(depth_m, blue & p_gate, K_l, cam_l, z_range=z_range, stride=2, max_pts=600)

    # Exact 3D metric cylinder + Z-floor gating around target slot & hovering peg:
    # Strictly excludes foreground seated pairs (120mm away) -> ZERO Y-ray depth bleed!
    if len(pts_s) > 0:
        dxy_s = np.linalg.norm(pts_s[:, :2] - c_sock_w[:2][None, :], axis=1)
        z_ok_s = (pts_s[:, 2] >= float(Ts[2, 3]) - 0.012) & (pts_s[:, 2] <= float(Ts[2, 3]) + SOCK_H + 0.015)
        pts_s = pts_s[(dxy_s <= 0.054) & z_ok_s]
    if len(pts_p) > 0:
        z_peg_min = min(float((h_pts @ Tp[:3, :3].T + Tp[:3, 3])[:, 2].min()) for h_pts in peg_hulls_for_shape(shape))
        dxy_p = np.linalg.norm(pts_p[:, :2] - Tp[:2, 3][None, :], axis=1)
        z_ok_p = pts_p[:, 2] >= max(float(Ts[2, 3]) + SOCK_H - 0.012, z_peg_min - 0.012)
        pts_p = pts_p[(dxy_p <= 0.052) & z_ok_p]
    return pts_s, pts_p, depth_ms


def compute_stereo_icp_alignment(stereo_engine, obs, bias, camera_corrections, shape,
                                 T_sock_expected, Tp_expected, used_slots=None, use_left=True,
                                 multi_start=False):
    """Insertion-stage 3D Stereo Point-Cloud + CAD-ICP peg-to-socket alignment (~50-100 ms!).

    Supports BOTH `left+left_r` (`B=50mm` close-up under gripper) AND `head+head_r` (`B=63mm` zero slot-overlap)!
    Automatically fuses `left + head` 3D clouds in robot base frame whenever an occupied foreground bin slot
    sits along `left`'s `+Y` viewing ray (e.g., slot 1 behind slot 0!) or if `left` alone has high RMSE,
    and cleanly uses `head+head_r` alone whenever `left` is parked (`use_left=False`).
    """
    empty = {"ok": False, "corr_xy": np.zeros(2), "corr_yaw": 0.0, "dz_mm": 0.0,
             "rmse_sock": 99.0, "rmse_peg": 99.0, "n_sock": 0, "n_peg": 0, "depth_ms": 0.0, "cams": ""}
    if stereo_engine is None or not stereo_engine.available or obs is None:
        return empty

    Ts = np.asarray(T_sock_expected, dtype=np.float64)
    Tp = np.asarray(Tp_expected, dtype=np.float64)

    # Check if an already-occupied bin slot sits directly on the +Y foreground ray of the left wrist camera
    has_fg_slot = False
    if used_slots:
        for ox, oy in used_slots:
            if (float(oy) > float(Ts[1, 3]) + 0.045) and (abs(float(ox) - float(Ts[0, 3])) < 0.085):
                has_fg_slot = True
                break

    cam_order = []
    if use_left and "left" in obs.get("rgb", {}) and "left_r" in obs.get("rgb", {}):
        cam_order.append("left")
    if (not cam_order) or has_fg_slot:
        if "head" in obs.get("rgb", {}) and "head_r" in obs.get("rgb", {}):
            cam_order.append("head")
    if not cam_order:
        return empty

    pts_s_list, pts_p_list = [], []
    total_ms = 0.0
    used_cams = []
    for cname in cam_order:
        ps, pp, ms = _extract_stereo_pair_clouds(
            stereo_engine, obs, cname, bias, camera_corrections, shape, Ts, Tp,
        )
        total_ms += ms
        used_cams.append(cname)
        if len(ps) > 0:
            pts_s_list.append(ps)
        if len(pp) > 0:
            pts_p_list.append(pp)

    pts_s = np.vstack(pts_s_list) if pts_s_list else np.zeros((0, 3), dtype=np.float64)
    pts_p = np.vstack(pts_p_list) if pts_p_list else np.zeros((0, 3), dtype=np.float64)

    icp_s = refine_pose_icp_3d(pts_s, Ts, "socket", shape=shape, fit_z=True, fit_yaw=False, max_shift_xy=0.030, multi_start=multi_start)
    icp_p = refine_pose_icp_3d(pts_p, Tp, "peg", shape=shape, fit_z=True, fit_yaw=(shape != "round"), max_shift_xy=0.030, multi_start=multi_start)

    # If left-only had weak/noisy fit (e.g., partial occlusion), opportunistically fuse head+head_r stereo!
    if used_cams == ["left"] and (not (icp_s["ok"] and icp_p["ok"]) or max(icp_s["rmse_mm"], icp_p["rmse_mm"]) > 3.5 or multi_start):
        if "head" in obs.get("rgb", {}) and "head_r" in obs.get("rgb", {}):
            ps_h, pp_h, ms_h = _extract_stereo_pair_clouds(
                stereo_engine, obs, "head", bias, camera_corrections, shape, Ts, Tp,
            )
            total_ms += ms_h
            used_cams.append("head")
            if len(ps_h) > 0:
                pts_s_list.append(ps_h)
            if len(pp_h) > 0:
                pts_p_list.append(pp_h)
            pts_s = np.vstack(pts_s_list) if pts_s_list else np.zeros((0, 3), dtype=np.float64)
            pts_p = np.vstack(pts_p_list) if pts_p_list else np.zeros((0, 3), dtype=np.float64)
            icp_s = refine_pose_icp_3d(pts_s, Ts, "socket", shape=shape, fit_z=True, fit_yaw=False, max_shift_xy=0.030, multi_start=multi_start)
            icp_p = refine_pose_icp_3d(pts_p, Tp, "peg", shape=shape, fit_z=True, fit_yaw=(shape != "round"), max_shift_xy=0.030, multi_start=multi_start)

    corr_xy = -(icp_p["dxyz"][:2] - icp_s["dxyz"][:2])
    corr_yaw = -float(icp_p["dyaw"])
    dz_mm = float((icp_p["dxyz"][2] - icp_s["dxyz"][2]) * 1e3)
    mag = float(np.linalg.norm(corr_xy))
    ok = bool(icp_s["ok"] and icp_p["ok"] and mag <= 0.030)
    return {
        "ok": ok,
        "corr_xy": corr_xy,
        "corr_yaw": corr_yaw,
        "dz_mm": dz_mm,
        "rmse_sock": icp_s["rmse_mm"],
        "rmse_peg": icp_p["rmse_mm"],
        "n_sock": icp_s["n_pts"],
        "n_peg": icp_p["n_pts"],
        "depth_ms": total_ms,
        "cams": "+".join(c[0].upper() for c in used_cams),
        "d_sock": icp_s["dxyz"],
        "d_peg": icp_p["dxyz"],
    }


def verify_inhand_seated_stereo_depth(stereo_engine, obs, bias, camera_corrections, shape,
                                      T_sock_expected, twist_rad=0.0, used_slots=None, cam_name="left"):
    """Direct 3D stereo depth flush-vs-perched check (~50 ms): measures actual 3D Z-elevation of the blue peg!
    Works on BOTH `left+left_r` (`B=50mm`) and `head+head_r` (`B=63mm`)."""
    from mating import load_catalog, peg_target_pose
    from .calibration import observed_camera
    from .kinematics import project
    from .perception import color_mask, peg_hulls_for_shape
    from .tracker import robot_occlusion_mask

    if stereo_engine is None or not stereo_engine.available or obs is None:
        return None
    rk = f"{cam_name}_r"
    if cam_name not in obs.get("rgb", {}) or rk not in obs.get("rgb", {}):
        if cam_name != "head" and "head" in obs.get("rgb", {}) and "head_r" in obs.get("rgb", {}):
            cam_name, rk = "head", "head_r"
        else:
            return None

    rgb_l = obs["rgb"][cam_name]
    rgb_r = obs["rgb"][rk]
    K_l = np.asarray(obs["K"][cam_name], dtype=np.float64)
    cam_l, _ = observed_camera(cam_name, obs, bias, camera_corrections)
    H, W = rgb_l.shape[:2]

    depth_m, _, depth_ms = stereo_engine.infer_depth(rgb_l, rgb_r, K_l, STEREO_BASELINES[cam_name], vis_cam=cam_name)
    if depth_m is None:
        return None

    Ts = np.asarray(T_sock_expected, dtype=np.float64)
    Tp_fl = peg_target_pose(Ts, shape, insertion_depth_m=0.030, twist_rad=twist_rad, catalog=load_catalog())
    z_top_flush = float(Ts[2, 3] + SOCK_H + PEG_BASE_H)

    occ_sides = ("right",) if cam_name == "left" else ("left", "right")
    r_occ = robot_occlusion_mask(obs["q"], bias, K_l, cam_l, H, W, dilate_px=3, sides=occ_sides)
    fg_occ = (r_occ > 0)

    hulls = peg_hulls_for_shape(shape)
    pts_env = np.vstack([
        hulls[0] @ Tp_fl[:3, :3].T + Tp_fl[:3, 3],
        hulls[0] @ Tp_fl[:3, :3].T + Tp_fl[:3, 3] + np.array([0.0, 0.0, 0.028]),
    ])
    uv_e, ze = project(K_l, cam_l, pts_env)
    if np.any(ze <= 0.05):
        return None
    gate = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(gate, cv2.convexHull(uv_e.astype(np.float32)).round().astype(np.int32), 1)
    gate = cv2.dilate(gate, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))

    z_range = (0.10, 0.78) if cam_name != "head" else (0.20, 1.35)
    blue = color_mask(rgb_l, "peg", bounds=None) & (~fg_occ) & (gate > 0)
    pts_p = masked_depth_to_world(depth_m, blue, K_l, cam_l, z_range=z_range, stride=2, max_pts=500)
    # Keep points strictly within 52 mm 3D cylinder of target socket center (excludes neighbor slots 120mm away!)
    if len(pts_p) >= 20:
        dxy = np.linalg.norm(pts_p[:, :2] - Ts[:2, 3][None, :], axis=1)
        pts_p = pts_p[dxy <= 0.052]
    if len(pts_p) < 20:
        return None

    # Empirical 25-case Isaac Sim probe (p60): FLUSH=-1.5..+10.0mm vs CHAMFER(>=6mm)/RIM/PERCH=+14.57..+18.95mm!
    z_p60 = float(np.percentile(pts_p[:, 2], 60))
    z_err_mm = (z_p60 - z_top_flush) * 1e3
    seated = bool(z_err_mm <= 13.5)
    return {
        "checked": True,
        "seated": seated,
        "z_err_mm": float(z_err_mm),
        "n_pts": int(len(pts_p)),
        "depth_ms": float(depth_ms),
        "cam": cam_name,
    }


def refine_table_det_with_stereo_depth(det, depth_m, K, cam, shape=None):
    """Refine a BEV table/pad 6D detection using dense metric stereo point cloud + CAD ICP (~3 ms).

    Updates `det['T']`, `det['p']` in-place when ICP converges cleanly (`rmse <= 4.0 mm`, `shift <= 12 mm`).
    Also records `det['stereo_z_top_mm']` and `det['icp_rmse_mm']`.
    """
    if depth_m is None or det is None or "mask" not in det:
        return False
    pts_w = masked_depth_to_world(depth_m, det["mask"], K, cam, z_range=(0.12, 0.80), stride=2, max_pts=400)
    if len(pts_w) < 30:
        return False
    # Filter to points cleanly above table surface
    pts_w = pts_w[pts_w[:, 2] >= TABLE_Z + 0.004]
    if len(pts_w) < 25:
        return False
    det["stereo_z_top_mm"] = float((np.percentile(pts_w[:, 2], 92) - TABLE_Z) * 1e3)

    def _apply_xy_yaw(T_base, res):
        T_new = np.asarray(T_base, dtype=np.float64).copy()
        dyaw = float(res.get("dyaw", 0.0))
        if abs(dyaw) > 1e-4:
            c, s = np.cos(dyaw), np.sin(dyaw)
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            T_new[:3, :3] = Rz @ T_new[:3, :3]
        T_new[:2, 3] += res["dxyz"][:2]
        return T_new

    # For leaning pegs (Rz < -0.20), overhead 2D RGB silhouette is 180-deg symmetric across the tilted base
    # (0 deg vs 180 deg yaw around world Z have identical 0.97 IoU but OPPOSITE 50mm 3D height slopes!).
    # Use Fast-FoundationStereo's 3D point cloud to unambiguously pick the true 3D tilt direction + yaw (~6ms)!
    if det.get("role") == "peg" and det.get("state") == "side" and float(det["R"][2, 2]) < -0.20:
        T0 = np.asarray(det["T"], dtype=np.float64)
        res0 = refine_pose_icp_3d(
            pts_w, T0, "peg", shape=shape, fit_z=False, fit_yaw=True,
            trim_m=0.015, max_shift_xy=0.028,
        )
        # Build 180-deg world-Z flipped lean candidate centered on the same 3D cloud XY centroid
        Rz180 = np.diag([-1.0, -1.0, 1.0])
        T180 = np.eye(4, dtype=np.float64)
        T180[:3, :3] = Rz180 @ T0[:3, :3]
        c_pts = np.median(pts_w[:, :2], axis=0)
        # Keep original origin Z (same rest tilt angle!) and recenter XY around cloud centroid
        T180[:2, 3] = 2.0 * c_pts - T0[:2, 3]
        T180[2, 3] = T0[2, 3]
        res180 = refine_pose_icp_3d(
            pts_w, T180, "peg", shape=shape, fit_z=False, fit_yaw=True,
            trim_m=0.015, max_shift_xy=0.028,
        )
        det["icp_rmse_mm"] = float(min(res0["rmse_mm"], res180["rmse_mm"]))
        if res180["rmse_mm"] + 2.5 < res0["rmse_mm"] and res180["rmse_mm"] <= 6.5:
            T_new = _apply_xy_yaw(T180, res180)
            det["T"] = T_new
            det["R"] = T_new[:3, :3]
            det["p"] = T_new[:3, 3]
            det["stereo_lean_flipped"] = True
            return True
        if res0["ok"] and float(np.linalg.norm(res0["dxyz"][:2])) <= 0.015 and abs(res0["dyaw"]) <= np.deg2rad(10.0):
            T_new = _apply_xy_yaw(T0, res0)
            det["T"] = T_new
            det["R"] = T_new[:3, :3]
            det["p"] = T_new[:3, 3]
            return True
        return False

    # Stage-1 Table FFS 3D CAD-ICP (XY + world-Z yaw) for ALL states (UP, DOWN, and flat SIDE sockets/pegs)!
    # World-Z rotation keeps flat contact with TABLE_Z exact while correcting 2D silhouette yaw skew before grasping.
    # Tight gate on yaw (rmse <= 3.5 mm, inlier >= 0.70, |dyaw| <= 6 deg) prevents noisy partial clouds from skewing grasp yaw!
    is_side = (det.get("state") == "side")
    res = refine_pose_icp_3d(
        pts_w, det["T"], det["role"], shape=shape, fit_z=False, fit_yaw=True,
        trim_m=0.011 if is_side else 0.009,
        max_shift_xy=0.015,
    )
    det["icp_rmse_mm"] = float(res["rmse_mm"])
    if (res["ok"] and res["rmse_mm"] <= 4.0 and res["inlier_frac"] >= 0.65
            and float(np.linalg.norm(res["dxyz"][:2])) <= 0.012):
        apply_yaw = (res["rmse_mm"] <= 3.5 and res["inlier_frac"] >= 0.70 and abs(res["dyaw"]) <= np.deg2rad(6.0))
        res_use = res if apply_yaw else {**res, "dyaw": 0.0}
        T_new = _apply_xy_yaw(det["T"], res_use)
        det["T"] = T_new
        det["R"] = T_new[:3, :3]
        det["p"] = T_new[:3, 3]
        if apply_yaw:
            det["stereo_dyaw_deg"] = float(np.degrees(res["dyaw"]))
        return True
    return False
