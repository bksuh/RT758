"""Evaluation-only: z-buffer rasterisation of a CAD part at a known pose into a pinhole camera.

Used to build exact GT depth / visible mask for the held peg, which Isaac's annotators miss
(runtime-created visual prim). Never used by the policy.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

BLOCKS = Path(__file__).resolve().parents[1] / "sim" / "blocks"


@lru_cache(maxsize=None)
def _tris(part):
    data = (BLOCKS / part / "body.stl").read_bytes()
    n = int.from_bytes(data[80:84], "little")
    dt = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    return np.frombuffer(data, dt, n, offset=84)["v"].astype(np.float64)


def render_depth(part, T_world_part, K, T_world_cam, H=480, W=640):
    """Depth image (metres along optical axis, 0 = empty) of the CAD part."""
    tri = _tris(part)
    T = np.linalg.inv(T_world_cam) @ T_world_part
    pc = tri.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2].reshape(-1, 3)
    uv = (pc[:, :2] / pc[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
    uv = uv.reshape(-1, 3, 2)
    zbuf = np.full((H, W), np.inf)
    for t in range(len(tri)):
        if np.any(z[t] <= 1e-3):
            continue
        p = uv[t]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        if x0 > x1 or y0 > y1:
            continue
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        px, py = xs + .5, ys + .5
        (ax, ay), (bx, by), (cx, cy) = p
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den
        w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        # perspective-correct depth: interpolate 1/z
        iz = w0 / z[t, 0] + w1 / z[t, 1] + w2 / z[t, 2]
        zz = np.where(inside, 1.0 / np.maximum(iz, 1e-9), np.inf)
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        np.minimum(sub, zz, out=sub)
    zbuf[~np.isfinite(zbuf)] = 0
    return zbuf


def merge_part(depth_scene, depth_part, tol=5e-4):
    """Insert a rendered part into a scene depth that lacks it. Returns (merged depth, visible mask)."""
    scene = np.nan_to_num(depth_scene.astype(np.float64))
    vis = (depth_part > 0) & ((scene <= 0) | (depth_part < scene - tol))
    out = scene.copy()
    out[vis] = depth_part[vis]
    return out.astype(np.float32), vis
