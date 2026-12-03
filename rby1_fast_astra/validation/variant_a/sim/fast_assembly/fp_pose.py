"""FoundationPose (TensorRT FP16) for every pose estimate in fa_work (rby1_stereo_precision).

FA_POSE=fp (default) enables it; FA_POSE=legacy keeps fast_assembly's own estimators.
FoundationPose runs in the `foundationpose` conda env as a subprocess (stereo/fp_server.py); depth is always the
C-FFS stereo depth from fast_assembly's own engine. Three uses:
  refine_det(...)        table scan + pad-view: track_one from the silhouette 6-DoF detection (keeps label/state;
                         rejects jumps > 15 mm / 20 deg)
  insertion_relpose(...) hover alignment: socket + peg from their priors, socket projected onto the bin floor
                         (upright, known height, x/y/yaw from FoundationPose), returned as a corrected in-hand
                         peg pose relative to the fixed socket estimate (same contract as relpose_align)
Every call can be dumped as an overlay image (prior red, estimate green, axes) to FAST_ASM_FP_DUMP.
"""
import os
import pickle
import struct
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

ENABLED = os.environ.get("FA_POSE", "fp") == "fp"
SP_ROOT = Path(__file__).resolve().parents[2]                    # independent rby1_fast_astra
FP_PYTHON = os.environ.get("FA_FP_PYTHON", "/home/bksuh/anaconda3/envs/foundationpose/bin/python")
SERVER = SP_ROOT / "stereo" / "fp_server.py"
BLOCKS = SP_ROOT / "sim" / "blocks"
SHAPES = ("round", "square", "d_flat", "keyed", "dual")
MAX_JUMP_M, MAX_JUMP_DEG = 0.015, 20.0
SOCK_TILT_MAX_DEG = 3.0          # the socket stands upright on the bin floor / table: a tilted fit is a bad fit
PEG_TILT_MAX_DEG = 5.0           # in-hand tilt slips are a few degrees; larger "corrections" were wrong (keyed)
STATS = {"calls": 0, "ok": 0, "rejected": 0, "ms": []}


class FPClient:
    def __init__(self, log_path=None):
        err = open(log_path, "ab") if log_path else subprocess.DEVNULL
        # Isaac's python exports PYTHONHOME/PYTHONPATH (3.12) etc.; the conda 3.11 server must not inherit them
        # (same filter as fast_assembly's C-FFS worker in stereo_depth.py)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("PYTHON", "CARB", "EXP_PATH", "ISAAC", "OMNI", "LD_PRELOAD", "LD_LIBRARY_PATH"))}
        env["FP_PRECISION"] = "fp16"
        self.p = subprocess.Popen([FP_PYTHON, "-B", "-u", str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=err, env=env)
        self.lock = threading.Lock()
        self.ready = bool(self._recv().get("ready"))

    def _recv(self):
        hdr = self.p.stdout.read(8)
        if len(hdr) < 8:
            raise RuntimeError("FoundationPose server died")
        return pickle.loads(self.p.stdout.read(struct.unpack("<Q", hdr)[0]))

    def call(self, req):
        with self.lock:
            b = pickle.dumps(req, protocol=4)
            self.p.stdin.write(struct.pack("<Q", len(b)) + b)
            self.p.stdin.flush()
            return self._recv()

    def close(self):
        try:
            self.call({"cmd": "quit"})
        except Exception:
            pass
        self.p.kill()


_CLIENT = {"c": None, "err": None}


_START_LOCK = threading.Lock()


def client():
    """Lazy singleton (start it early with start() so the model/engine load overlaps calibration)."""
    if _CLIENT["c"] is None and _CLIENT["err"] is None:
        start()
    return _CLIENT["c"]


def start(log_path=None):
    with _START_LOCK:                              # a second caller waits for the first start instead of spawning
        if not ENABLED or _CLIENT["c"] is not None or _CLIENT["err"] is not None:
            return _CLIENT["c"]
        try:
            _CLIENT["c"] = FPClient(log_path or os.environ.get("FAST_ASM_FP_LOG"))
        except Exception as exc:
            _CLIENT["err"] = repr(exc)
        return _CLIENT["c"]


# ------------------------------------------------------------------------------------------------ helpers
_TRI = {}


def _tri(part):
    if part not in _TRI:
        data = (BLOCKS / part / "body.stl").read_bytes()
        n = int.from_bytes(data[80:84], "little")
        dt = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        _TRI[part] = np.frombuffer(data, dt, n, offset=84)["v"].astype(np.float64)
    return _TRI[part]


def _project(part, T_world, K, T_world_cam):
    Tci = np.linalg.inv(T_world_cam)
    pc = (_tri(part).reshape(-1, 3) @ T_world[:3, :3].T + T_world[:3, 3]) @ Tci[:3, :3].T + Tci[:3, 3]
    if (pc[:, 2] <= 0.02).any():
        return None
    return (pc[:, :2] / pc[:, 2:3]) @ K[:2, :2].T + K[:2, 2]


def silhouette(part, T_world, K, T_world_cam, hw):
    import cv2
    uv = _project(part, T_world, K, T_world_cam)
    m = np.zeros(hw, np.uint8)
    if uv is not None:
        cv2.fillPoly(m, list(np.round(uv.reshape(-1, 3, 2) * 4).astype(np.int32)), 1, shift=2)
    return m.astype(bool)


def _hue_mask(rgb, role):
    import cv2
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1], hsv[..., 2]
    if role == "peg":
        return (h >= 88) & (h <= 115) & (s >= 40) & (v >= 40)
    return (h >= 8) & (h <= 30) & (s >= 40) & (v >= 30)


def observed_colour(part, role, T_world, rgb, K, T_world_cam):
    import cv2
    m = silhouette(part, T_world, K, T_world_cam, rgb.shape[:2])
    m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & _hue_mask(rgb, role)
    return tuple(np.median(rgb[m][:, :3], 0)) if m.sum() > 30 else ((40, 140, 220) if role == "peg" else (220, 160, 60))


def _rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def track(part, role, T_world_prior, rgb, depth, K, T_world_cam, iteration=2):
    """FoundationPose track_one from a world prior; returns (T_world_est or None, ms)."""
    c = client()
    if c is None:
        return None, 0.0
    STATS["calls"] += 1
    r = c.call({"cmd": "track", "part": part, "colour": observed_colour(part, role, T_world_prior, rgb, K, T_world_cam),
                "rgb": np.ascontiguousarray(rgb[..., :3]), "depth": np.asarray(depth, np.float32), "K": np.asarray(K, float),
                "T_cam_obj": np.linalg.inv(T_world_cam) @ T_world_prior, "iteration": iteration})
    if not r.get("ok"):
        return None, 0.0
    STATS["ok"] += 1
    STATS["ms"].append(r["ms"])
    return T_world_cam @ r["T_cam_obj"], float(r["ms"])


def plane_project(T, z_floor):
    """Upright pose on a known plane: keep x, y, yaw from T, set roll = pitch = 0 and the known height."""
    yaw = float(np.arctan2(T[1, 0], T[0, 0]))
    P = np.eye(4)
    P[:3, :3] = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    P[:3, 3] = (T[0, 3], T[1, 3], z_floor)
    return P


# ------------------------------------------------------------------------------------------- visualisation
_DUMP = {"n": 0}


def dump(tag, rgb, K, T_world_cam, items, text=""):
    """items: list of (part, T_prior, T_est). Overlay: prior silhouette red, estimate green, estimate axes."""
    d = os.environ.get("FAST_ASM_FP_DUMP", "").strip()
    if not d:
        return
    import cv2
    out = Path(d)
    out.mkdir(parents=True, exist_ok=True)
    img = np.ascontiguousarray(rgb[..., :3][..., ::-1]).copy()
    uvs = []
    for part, T0, T1 in items:
        for T, col in ((T0, (40, 40, 230)), (T1, (60, 230, 60))):
            if T is None:
                continue
            m = silhouette(part, T, K, T_world_cam, img.shape[:2]).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, col, 1, cv2.LINE_AA)
        if T1 is not None:
            Tci = np.linalg.inv(T_world_cam)
            P = np.array([[0, 0, 0], [.03, 0, 0], [0, .03, 0], [0, 0, .03]]) @ T1[:3, :3].T + T1[:3, 3]
            pc = P @ Tci[:3, :3].T + Tci[:3, 3]
            if (pc[:, 2] > 0.02).all():
                uv = np.round((pc[:, :2] / pc[:, 2:3]) @ K[:2, :2].T + K[:2, 2]).astype(int)
                uvs.append(uv[0])
                for j, col in ((1, (40, 40, 235)), (2, (40, 200, 40)), (3, (235, 120, 30))):
                    cv2.arrowedLine(img, tuple(uv[0]), tuple(uv[j]), col, 2, cv2.LINE_AA, tipLength=0.2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, f"{tag} {text}", (6, 18), 0, .5, (255, 255, 255), 1, cv2.LINE_AA)
    if uvs:                                       # 2x zoom panel around the parts
        c = np.clip(np.mean(uvs, 0), [80, 60], [img.shape[1] - 80, img.shape[0] - 60]).astype(int)
        z = cv2.resize(img[max(0, c[1] - 120):c[1] + 120, max(0, c[0] - 160):c[0] + 160], (img.shape[1], img.shape[0]))
        img = np.hstack([img, z])
    cv2.imwrite(str(out / f"{_DUMP['n']:04d}_{tag}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    _DUMP["n"] += 1


# ------------------------------------------------------------------------------------------------ uses
def refine_det(det, role, shape, rgb, depth, K, T_world_cam, tag="scan"):
    """Table / pad detection: FoundationPose refinement from the silhouette 6-DoF pose (in place).
    Keeps the silhouette result when FoundationPose is unavailable or jumps implausibly."""
    if not ENABLED or depth is None or shape not in SHAPES:
        return False
    part = f"{shape}_{role}"
    T0 = np.eye(4)
    T0[:3, :3], T0[:3, 3] = np.asarray(det["R"], float), np.asarray(det["p"], float)
    T1, ms = track(part, role, T0, rgb, depth, K, T_world_cam)
    ok = T1 is not None and np.linalg.norm(T1[:3, 3] - T0[:3, 3]) <= MAX_JUMP_M and _rot_deg(T0[:3, :3], T1[:3, :3]) <= MAX_JUMP_DEG
    if T1 is not None and not ok:
        STATS["rejected"] += 1
    dump(tag, rgb, K, T_world_cam, [(part, T0, T1)],
         f"{part} {'ok' if ok else 'REJECT'} d={np.linalg.norm(T1[:3, 3]-T0[:3, 3])*1e3 if T1 is not None else -1:.1f}mm {ms:.0f}ms")
    if ok:
        det["fp_shift_mm"] = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]) * 1e3)
        det["R"], det["p"] = T1[:3, :3].copy(), T1[:3, 3].copy()
        if "T" in det:
            det["T"] = T1.copy()
    return ok


def socket_visibility(shape, T_sock, T_peg, rgb, K, T_world_cam):
    """Fraction of the socket silhouette (minus the held peg) that shows socket colour in this view.
    Low when another part (e.g. an already seated pair in a front slot) hides the socket."""
    sil = silhouette(f"{shape}_socket", T_sock, K, T_world_cam, rgb.shape[:2])
    sil &= ~silhouette(f"{shape}_peg", T_peg, K, T_world_cam, rgb.shape[:2])
    n = int(sil.sum())
    if n < 200:
        return 0.0, n
    return float((sil & _hue_mask(rgb, "socket")).sum() / n), n


def insertion_relpose(shape, rgb, depth, K, T_world_cam, T_sock_prior, T_peg_prior, tag="ins"):
    """Peg-in-socket relative pose for the insertion hover. Returns dict like relpose_align.relpose_alignment."""
    out = {"ok": False, "Tp_rel": T_peg_prior, "lat_mm": 0.0, "dz_mm": 0.0, "tilt_deg": 0.0, "ms": 0.0,
           "sock_tilt_deg": 0.0}
    if not ENABLED or depth is None:
        return out
    Ts_raw, ms_s = track(f"{shape}_socket", "socket", T_sock_prior, rgb, depth, K, T_world_cam)
    Tp, ms_p = track(f"{shape}_peg", "peg", T_peg_prior, rgb, depth, K, T_world_cam)
    if Ts_raw is None or Tp is None:
        return out
    Ts = plane_project(Ts_raw, float(T_sock_prior[2, 3]))
    Tp_rel = T_sock_prior @ np.linalg.inv(Ts) @ Tp
    # Peg height along the insertion axis is NOT taken from FoundationPose: a single oblique view of a peg half
    # hidden by the fingers gets it wrong by up to ~10-17 mm (seed 5: square/keyed were judged "not seated"
    # although fully inserted). The insertion depth comes from the arm (FK) and the nominal grasp height.
    u = T_sock_prior[:3, 2]
    dz_fp = float((Tp_rel[:3, 3] - T_peg_prior[:3, 3]) @ u)
    Tp_rel = Tp_rel.copy()
    Tp_rel[:3, 3] -= u * dz_fp
    dw = Tp_rel[:3, 3] - T_peg_prior[:3, 3]
    sock_tilt = float(np.degrees(np.arccos(np.clip(Ts_raw[2, 2], -1, 1))))
    tilt = float(np.degrees(np.arccos(np.clip(T_peg_prior[:3, 2] @ Tp_rel[:3, 2], -1, 1))))
    reason = ""
    if float(np.linalg.norm(dw)) > 0.025:
        reason = "peg jump > 25 mm"
    elif float(np.linalg.norm(Ts[:3, 3] - T_sock_prior[:3, 3])) > 0.015:
        reason = "socket jump > 15 mm"
    elif sock_tilt > SOCK_TILT_MAX_DEG:
        reason = f"socket fit tilted {sock_tilt:.1f} deg (it stands on the floor)"
    geometry_ok = not reason
    if geometry_ok and tilt > PEG_TILT_MAX_DEG:
        reason = f"peg tilt correction {tilt:.1f} deg too large"
    ok = not reason
    out.update(ok=ok, Tp_rel=Tp_rel, lat_mm=float(np.linalg.norm(dw[:2]) * 1e3), dz_mm=float(dw[2] * 1e3),
               tilt_deg=tilt, ms=ms_s + ms_p, sock_tilt_deg=sock_tilt, dz_fp_ignored_mm=dz_fp * 1e3, reason=reason,
               geometry_ok=geometry_ok, needs_confirmation=bool(geometry_ok and tilt > PEG_TILT_MAX_DEG))
    dump(tag, rgb, K, T_world_cam, [(f"{shape}_socket", T_sock_prior, Ts), (f"{shape}_peg", T_peg_prior, Tp)],
         f"ok={ok} lat={out['lat_mm']:.1f}mm tilt={out['tilt_deg']:.1f}d sock_tilt_raw={sock_tilt:.1f}d "
         f"dz_ignored={dz_fp*1e3:+.1f}mm {out['ms']:.0f}ms {reason}")
    return out


def confirm_large_tilt(first, second, tcp_first, tcp_second):
    """Accept a large slip only when two fresh observations agree in hand frame.

    A fixed 5-degree cutoff threw away repeatedly observed real 28-degree slips.
    This guard retains the socket/translation checks and rejects disagreement.
    """
    if not first.get("geometry_ok") or not second.get("geometry_ok"):
        return False
    if max(first["tilt_deg"], second["tilt_deg"]) > 35.0:
        return False
    a = np.linalg.inv(tcp_first) @ first["Tp_rel"]
    b = np.linalg.inv(tcp_second) @ second["Tp_rel"]
    return bool(_rot_deg(a[:3, :3], b[:3, :3]) <= 2.5 and np.linalg.norm(a[:3, 3] - b[:3, 3]) <= .003)
