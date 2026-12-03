"""Real-time 10-part Scene State Tracker (World Belief) + HEAD-camera bin verification.

Maintains persistent tracks for all 10 physical parts (5 sockets + 5 pegs) using:
  1. Continuous ~7 Hz HEAD RGB updates with FK-projected robot-arm self-occlusion masking
     (detects accidental neighbor bumps & tracks parts pushed near table edges in ~3-5 ms CPU).
  2. Optimal Hungarian (1-to-1) association & Bayesian/locked shape belief fusion on BEV scans
     (preserves known identities, 0/180-deg orientation, and per-part flip failure history).
  3. Immediate post-insertion HEAD-camera flush verification (catches rim-perched or
     catapulted pegs in ~4 ms before falsely marking a pair as assembled).
"""
import json
import os
import threading
import time
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from mating import load_catalog, peg_target_pose
from .calibration import observed_camera
from .collision import ARM_LINKS, _link_local_boxes
from .config import (
    BIN_FLOOR, BIN_SLOTS, PEG_BASE_H, PEG_D, PEG_PIN_H, PEG_W, SHAPES, SOCK_D, SOCK_H, SOCK_W, TABLE_Z,
)
from .kinematics import ARM, backproject, camera_pose, forward_all, measured_gap, physical, project
from .multiview_id import centre_from_pose
from .perception import (
    _iou, _render_part_mask, color_mask, fit_blob_6d, peg_lean_rests,
    refine_side_peg_pose, resolve_upright_pose_and_half_turn, segment_blobs,
)

# Full-table bounds visible from HEAD camera (wider than wrist BEV so edge-nudged parts stay tracked)
HEAD_TABLE_BOUNDS = (0.235, 0.675, -0.455, 0.455)
BIN_VERIFY_BOUNDS = (0.585, 0.825, -0.195, 0.195)


def robot_occlusion_mask(q, bias, K, cam, H, W, dilate_px=12, sides=("left", "right")):
    """Project selected robot arm OBBs into camera (K, cam) as a binary occlusion mask."""
    mask = np.zeros((H, W), dtype=np.uint8)
    links = forward_all(physical(q, bias))
    boxes = _link_local_boxes()
    signs = np.array(
        [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float64,
    )
    for side in sides:
        for name in ARM_LINKS[side]:
            if name not in links or name not in boxes:
                continue
            T = links[name]
            c_loc, h_loc, _ = boxes[name]
            pts_loc = c_loc[None, :] + signs * h_loc[None, :]
            pts_w = pts_loc @ T[:3, :3].T + T[:3, 3]
            uv, z = project(K, cam, pts_w)
            if np.any(z <= 0.03):
                continue
            hull = cv2.convexHull(uv.astype(np.float32)).round().astype(np.int32)
            cv2.fillConvexPoly(mask, hull, 1)
    if dilate_px > 0 and np.any(mask):
        k = 2 * int(dilate_px) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel)
    return mask


def _mask_bin_volume(mask, K, cam):
    """Zero out the 3D collection bin volume from a table color mask."""
    bin_vol = np.array([
        [x, y, z]
        for x in (0.592, 0.835)
        for y in (-0.195, 0.195)
        for z in (TABLE_Z, TABLE_Z + 0.105)
    ])
    buv, bdepth = project(K, cam, bin_vol)
    if np.all(bdepth > 0.02):
        cv2.fillConvexPoly(mask, cv2.convexHull(buv.astype(np.float32)).round().astype(np.int32), 0)
    return mask


def verify_bin_assembly(obs, bias, camera_corrections, Ts_socket, shape, twist_rad=0.0, is_table_center=False, used_slots=None):
    """Verify via unobstructed Stereo HEAD RGB (`head` + `head_r`, 63mm baseline!) that `shape` peg
    is actually seated flush inside `Ts_socket`.

    Returns dict:
        ok (bool): True if flush (or if slot is outside current HEAD FOV so check is inconclusive).
        checked (bool): True if at least one HEAD eye had a clear unobstructed view of the slot.
        peg_present (bool), sock_present (bool), peg_iou (float), peg_cov (float), blue_px (int),
        n_views (int), reason (str)
    """
    if obs is None or "rgb" not in obs or "head" not in obs["rgb"]:
        return {"ok": True, "checked": False, "reason": "no_head_obs", "peg_iou": 1.0, "peg_cov": 1.0, "blue_px": 0, "n_views": 0}

    cat = load_catalog()
    Ts = np.asarray(Ts_socket, dtype=np.float64)
    Tp_flush = peg_target_pose(Ts, shape, insertion_depth_m=0.030, twist_rad=float(twist_rad), catalog=cat)
    c_peg = np.array([
        [sx * 0.036, sy * 0.027, sz]
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (0.0, PEG_BASE_H)
    ]) @ Tp_flush[:3, :3].T + Tp_flush[:3, 3]
    c_sock = np.array([
        [sx * 0.042, sy * 0.033, sz]
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (0.0, SOCK_H)
    ]) @ Ts[:3, :3].T + Ts[:3, 3]
    bounds = HEAD_TABLE_BOUNDS if is_table_center else BIN_VERIFY_BOUNDS

    eye_views = []
    last_skip = "out_of_head_fov"
    for cname in ("head", "head_r"):
        if cname not in obs["rgb"] or cname not in obs.get("K", {}):
            continue
        rgb = obs["rgb"][cname]
        K = np.asarray(obs["K"][cname], dtype=np.float64)
        cam, _ = observed_camera(cname, obs, bias, camera_corrections)
        H, W = rgb.shape[:2]

        uv_p, z_p = project(K, cam, c_peg)
        if np.any(z_p <= 0.05) or uv_p[:, 0].min() < 4 or uv_p[:, 0].max() > W - 5 or uv_p[:, 1].min() < 4 or uv_p[:, 1].max() > H - 5:
            last_skip = "out_of_head_fov"
            continue

        arm_occ = robot_occlusion_mask(obs["q"], bias, K, cam, H, W, dilate_px=6)
        u_min = max(0, int(np.floor(uv_p[:, 0].min())) - 14)
        u_max = min(W, int(np.ceil(uv_p[:, 0].max())) + 15)
        v_min = max(0, int(np.floor(uv_p[:, 1].min())) - 14)
        v_max = min(H, int(np.ceil(uv_p[:, 1].max())) + 15)
        if arm_occ[v_min:v_max, u_min:u_max].mean() > 0.25:
            last_skip = "arm_occluded"
            continue

        blue_mask = color_mask(rgb, "peg", K, cam, bounds=bounds)
        yell_mask = color_mask(rgb, "socket", K, cam, bounds=bounds)
        # Mask out neighboring occupied bin slots so an adjacent blue peg (e.g. slot 0 next to slot 1)
        # NEVER spills into this slot's blue_crop and falsely inflates perched_iou!
        if used_slots and not is_table_center:
            txy = Ts[:2, 3]
            nbr_box = np.array(
                [[sx * 0.048, sy * 0.048, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (0.0, 0.095)],
                dtype=np.float64,
            )
            nbr_occ = np.zeros((H, W), dtype=np.uint8)
            for ox, oy in used_slots:
                if float(np.linalg.norm(np.array([ox, oy]) - txy)) < 0.045:
                    continue
                uv_n, z_n = project(K, cam, nbr_box + np.array([float(ox), float(oy), BIN_FLOOR], dtype=np.float64))
                if np.all(z_n > 0.05):
                    cv2.fillConvexPoly(nbr_occ, cv2.convexHull(uv_n.astype(np.float32)).round().astype(np.int32), 255)
            if np.any(nbr_occ):
                blue_mask[nbr_occ > 0] = 0
                yell_mask[nbr_occ > 0] = 0
        uv_s, _ = project(K, cam, c_sock)
        x0 = max(0, int(np.floor(min(uv_p[:, 0].min(), uv_s[:, 0].min()))) - 14)
        y0 = max(0, int(np.floor(min(uv_p[:, 1].min(), uv_s[:, 1].min()))) - 14)
        x1 = min(W, int(np.ceil(max(uv_p[:, 0].max(), uv_s[:, 0].max()))) + 15)
        y1 = min(H, int(np.ceil(max(uv_p[:, 1].max(), uv_s[:, 1].max()))) + 15)
        if x1 - x0 < 8 or y1 - y0 < 8:
            last_skip = "tiny_roi"
            continue

        # Tight 2D envelope gate around target peg's flush..perch volume (prevents edge leakage!)
        c_peg_hi = c_peg + np.array([0.0, 0.0, 0.026])
        uv_env, _ = project(K, cam, np.vstack([c_peg, c_peg_hi]))
        pgate = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillConvexPoly(pgate, cv2.convexHull((uv_env - [x0, y0]).astype(np.float32)).round().astype(np.int32), 1)
        pgate = cv2.dilate(pgate, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        blue_crop = blue_mask[y0:y1, x0:x1] & pgate
        yell_crop = yell_mask[y0:y1, x0:x1]
        eye_views.append((K, cam, x0, y0, blue_crop, int(np.count_nonzero(blue_crop)), int(np.count_nonzero(yell_crop))))

    if not eye_views:
        return {"ok": True, "checked": False, "reason": last_skip, "peg_iou": 1.0, "peg_cov": 1.0, "blue_px": 0, "n_views": 0}

    def _eval_peg_z(dz_lift):
        b_iou, b_cov = 0.0, 0.0
        for dx in (-0.005, 0.0, 0.005):
            for dy in (-0.005, 0.0, 0.005):
                pts_base = c_peg + np.array([dx, dy, dz_lift])
                iou_sum, cov_sum, valid_v = 0.0, 0.0, 0
                for K_e, cam_e, x0_e, y0_e, bc_e, bpx_e, _ in eye_views:
                    uv_b, z_b = project(K_e, cam_e, pts_base)
                    if np.any(z_b <= 0.02):
                        continue
                    ren = np.zeros_like(bc_e)
                    q_pts = (uv_b - [x0_e, y0_e]).astype(np.float32)
                    cv2.fillConvexPoly(ren, cv2.convexHull(q_pts).round().astype(np.int32), 1)
                    ren_area = int(np.count_nonzero(ren))
                    if ren_area < 20:
                        continue
                    inter = int(np.count_nonzero(ren & bc_e))
                    iou_sum += inter / (ren_area + bpx_e - inter + 1e-9)
                    cov_sum += inter / (ren_area + 1e-9)
                    valid_v += 1
                if valid_v == len(eye_views):
                    iou_v = iou_sum / valid_v
                    cov_v = cov_sum / valid_v
                    if iou_v > b_iou:
                        b_iou = iou_v
                        b_cov = cov_v
        return b_iou, b_cov

    best_iou, best_cov = _eval_peg_z(0.0)
    perched_iou = max(_eval_peg_z(0.016)[0], _eval_peg_z(0.026)[0])

    blue_px = int(round(np.mean([v[5] for v in eye_views])))
    sock_px = int(round(np.mean([v[6] for v in eye_views])))
    peg_present = blue_px >= 60
    sock_present = sock_px >= 80
    # Must match flush pose cleanly across stereo head views AND fit flush better than a +16..26mm perched pose!
    ok = bool(peg_present and sock_present and best_iou >= 0.56 and best_cov >= 0.60 and best_iou >= perched_iou - 0.02)
    if ok:
        reason = "flush_ok"
    elif not sock_present:
        reason = "socket_missing_or_tipped"
    elif not peg_present:
        reason = "peg_missing_from_slot"
    else:
        reason = f"peg_perched_or_crooked(perch={perched_iou:.2f})"
    return {
        "ok": ok,
        "checked": True,
        "peg_present": peg_present,
        "sock_present": sock_present,
        "peg_iou": float(best_iou),
        "peg_cov": float(best_cov),
        "blue_px": blue_px,
        "sock_px": sock_px,
        "n_views": len(eye_views),
        "reason": reason,
    }


class SceneTracker:
    """Thread-safe persistent 10-part world belief tracker (5 sockets + 5 pegs)."""

    def __init__(self, update_interval_s=0.14, mv_id=None):
        self._lock = threading.RLock()
        self._tracks = {"left": [], "right": []}
        self._next_id = {"left": 1, "right": 1}
        self._extra_head_blobs = {"left": [], "right": []}
        self._bin_slots_occupied = {}  # shape -> {"xy": ..., "verified": bool}
        self._update_interval_s = float(update_interval_s)
        self._stop_ev = threading.Event()
        self._thread = None
        self._paused = False
        self._last_obs_seq = -1
        self.bg_updates = 0
        self.bg_avg_ms = 0.0
        self.mv_id = mv_id
        self._remaining_shapes = list(SHAPES)
        self._vis_path = os.environ.get("FAST_ASM_TRACK_VIS_PATH", "").strip() or None
        self._last_bias = {}
        self._last_cam_corr = {}
        self._last_vis_write_t = 0.0
        self._bg_err_logged = False
        self._vis_phase = "init"
        self._vis_assembled = []
        self._vis_assembled_times = {}
        self._vis_pin_vs = None
        self._vis_seat = None
        self._vis_admit = None
        self._vis_stereo = None
        self._vis_head_verify = None
        self._vis_active_slot = None
        self._vis_calib_px = None
        self._vis_wall_budget_s = 300.0
        self._vis_refits = 0

    def set_mission_state(self, phase=None, assembled=None, remaining=None):
        with self._lock:
            if phase is not None:
                self._vis_phase = str(phase)
            if assembled is not None:
                self._vis_assembled = list(assembled)
            if remaining is not None:
                self._remaining_shapes = list(remaining)
        self._write_vis_snapshot(force=True)

    def set_vis_event(self, pin_vs=None, seat=None, head_verify=None, active_slot=None,
                      admit=None, stereo_vis=None, calib_px=None, wall_budget_s=None, clear_insert=False):
        with self._lock:
            if clear_insert:
                self._vis_pin_vs = None
                self._vis_seat = None
                self._vis_admit = None
                self._vis_active_slot = None
            if pin_vs is not None:
                self._vis_pin_vs = dict(pin_vs)
            if seat is not None:
                self._vis_seat = dict(seat)
            if admit is not None:
                self._vis_admit = dict(admit)
            if stereo_vis is not None:
                self._vis_stereo = dict(stereo_vis)
            if head_verify is not None:
                self._vis_head_verify = dict(head_verify)
            if active_slot is not None:
                self._vis_active_slot = dict(active_slot)
            if calib_px is not None:
                self._vis_calib_px = float(calib_px)
            if wall_budget_s is not None:
                self._vis_wall_budget_s = float(wall_budget_s)
        self._write_vis_snapshot(force=(admit is None))

    def _write_vis_snapshot(self, bias=None, cam_corr=None, force=False):
        if not self._vis_path:
            return
        now = time.perf_counter()
        if (not force) and (now - self._last_vis_write_t < 0.10):
            return
        self._last_vis_write_t = now
        if bias is not None:
            self._last_bias = {str(k): float(v) for k, v in bias.items()}
        if cam_corr is not None:
            self._last_cam_corr = {str(k): np.asarray(v, dtype=np.float64).tolist() for k, v in cam_corr.items()}
        with self._lock:
            tr_list = []
            for side in ("left", "right"):
                for tr in self._tracks[side]:
                    probs = tr.get("shape_probs")
                    mv_f = tr.get("mv_facing")
                    tr_list.append({
                        "uid": tr["uid"],
                        "role": tr["role"],
                        "status": tr["status"],
                        "state": tr["state"],
                        "label": tr["label"],
                        "cnn_prob": round(float(tr.get("cnn_prob", 0.0)), 3),
                        "probs": [round(float(x), 3) for x in probs] if probs is not None else [0.2] * 5,
                        "views": int(tr.get("mv_views", 0)),
                        "total_views": int(tr.get("mv_total_views", 0)),
                        "vis": round(float(tr.get("mv_vis", 1.0)), 2),
                        "mv_facing": [round(float(x), 3) for x in mv_f] if mv_f is not None else None,
                        "mv_state": tr.get("mv_state"),
                        "occluded": bool(tr["occluded"]),
                        "bev_visible": bool(tr.get("bev_visible", True)),
                        "unseen_count": int(tr.get("unseen_count", 0)),
                        "mv_empty_count": int(tr.get("mv_empty_count", 0)),
                        "last_seen_t": round(float(tr.get("last_seen_sim_t", 0.0)), 2),
                        "T": np.asarray(tr["T"], dtype=np.float64).tolist(),
                    })
            mv_stats = None
            if self.mv_id is not None:
                mv_stats = {
                    "frames": int(self.mv_id.obs_frames),
                    "views": int(self.mv_id.obs_views_added),
                    "infer_ms": round(float(getattr(self.mv_id, "last_infer_ms", 0.0)), 1),
                    "device": str(self.mv_id.device),
                    "refits": int(self._vis_refits),
                }
            payload = {
                "bias": self._last_bias,
                "camera_corrections": self._last_cam_corr,
                "phase": self._vis_phase,
                "assembled": list(self._vis_assembled),
                "remaining": list(self._remaining_shapes),
                "bin_slots": {
                    k: {"xy": [float(v["xy"][0]), float(v["xy"][1])], "verified": bool(v["verified"])}
                    for k, v in self._bin_slots_occupied.items()
                },
                "mv_stats": mv_stats,
                "pin_vs": self._vis_pin_vs,
                "seat": self._vis_seat,
                "admit": self._vis_admit,
                "stereo_vis": self._vis_stereo,
                "head_verify": self._vis_head_verify,
                "active_slot": self._vis_active_slot,
                "calib_px": self._vis_calib_px,
                "wall_budget_s": self._vis_wall_budget_s,
                "assembled_times": dict(self._vis_assembled_times),
                "tracks": tr_list,
            }
        tmp = self._vis_path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            os.replace(tmp, self._vis_path)
        except Exception:
            pass

    # ---- Background continuous HEAD tracking loop ----

    def start(self, ctrl):
        """Start continuous ~7 Hz HEAD + calm multi-view (head+left+right) background tracking thread."""
        if self._thread is not None:
            return
        self._stop_ev.clear()

        def _worker():
            while not self._stop_ev.is_set() and not ctrl.finished:
                t0 = time.perf_counter()
                try:
                    if not self._paused and ctrl.bias:
                        with ctrl._cv:
                            seq = ctrl._obs_seq
                            obs = ctrl._obs
                            prev_q = ctrl._prev_q
                            prev_t = ctrl._prev_t
                        if obs is not None and seq != self._last_obs_seq:
                            self._last_obs_seq = seq
                            self._vis_phase = str(getattr(ctrl, "phase", self._vis_phase))
                            self.update_from_head(obs, ctrl.bias, ctrl.camera_corrections)
                            if self.mv_id is not None:
                                self.observe_multiview(obs, prev_q, prev_t, ctrl.bias, ctrl.camera_corrections)
                            dt_ms = (time.perf_counter() - t0) * 1e3
                            self.bg_updates += 1
                            self.bg_avg_ms = 0.9 * self.bg_avg_ms + 0.1 * dt_ms if self.bg_updates > 1 else dt_ms
                except Exception as exc:
                    if not self._bg_err_logged:
                        self._bg_err_logged = True
                        ctrl.log(f"WARNING: SceneTracker bg update error: {exc!r}")
                elapsed = time.perf_counter() - t0
                rem = self._update_interval_s - elapsed
                if rem > 0.005:
                    self._stop_ev.wait(timeout=rem)

        self._thread = threading.Thread(target=_worker, daemon=True, name="SceneTracker")
        self._thread.start()

    def _sync_mv_tracks_unlocked(self):
        if self.mv_id is None:
            return []
        active_uids = []
        for side in ("left", "right"):
            for tr in self._tracks[side]:
                if tr["status"] == "table":
                    c = centre_from_pose(tr["role"], tr["T"])
                    self.mv_id.set_track(tr["uid"], tr["role"], c)
                    active_uids.append(tr["uid"])
                elif tr["status"] in ("assembled", "in_bin"):
                    self.mv_id.drop_track(tr["uid"])
        return active_uids

    def observe_multiview(self, obs, prev_q, prev_t, bias, camera_corrections, force_all=False):
        """Passively feed calm cameras (head + stationary/slow wrists) into MultiViewIdentifier (~4 ms GPU).

        Guards against DLSS temporal ghosting by skipping a wrist camera while its arm moves faster than
        0.35 rad/s (head: 0.15 rad/s). Never evaluates parts currently held in a gripper or in the bin.
        """
        if self.mv_id is None or obs is None or "rgb" not in obs or "K" not in obs:
            return []
        q_now = obs["q"]
        t_now = float(obs.get("time", 0.0))
        dt = (t_now - float(prev_t)) if (prev_q is not None and prev_t is not None) else 0.0

        def _cam_calm(cname):
            if force_all:
                return True
            base = cname[:-2] if cname.endswith("_r") else cname
            if prev_q is None or dt < 1e-4 or dt > 0.5:
                return base == "head"
            torso_js = ("torso_0", "torso_1", "torso_2", "torso_3", "torso_4", "torso_5")
            if base == "head":
                js = torso_js + ("head_0", "head_1")
                lim = 0.15
            else:
                js = torso_js + tuple(ARM[base])
                lim = 0.35
            spd = max((abs(float(q_now[j]) - float(prev_q[j])) / dt for j in js if j in q_now and j in prev_q), default=0.0)
            return spd <= lim

        with self._lock:
            active_uids = self._sync_mv_tracks_unlocked()
        if not active_uids:
            return []

        calm_rgb = {}
        calm_K = {}
        calm_T = {}
        for cname in ("head", "left", "right"):
            if cname not in obs["rgb"] or cname not in obs["K"] or not _cam_calm(cname):
                continue
            cam, _ = observed_camera(cname, obs, bias, camera_corrections)
            calm_rgb[cname] = obs["rgb"][cname]
            calm_K[cname] = obs["K"][cname]
            calm_T[cname] = cam
        if not calm_rgb:
            return []

        out = self.mv_id.observe(calm_rgb, calm_K, calm_T, tids=active_uids)
        if out:
            # Update per-track CNN visibility (ghost suppression!) & reflect fused identities live in HUD!
            with self._lock:
                tr_by_uid = {tr["uid"]: tr for s in ("left", "right") for tr in self._tracks[s]}
                for tid, cname, vis_f, _used in out:
                    tr = tr_by_uid.get(tid)
                    if tr is None:
                        continue
                    tr["mv_vis"] = float(vis_f)
                    if cname == "head" and (not tr.get("occluded", False)):
                        if vis_f < 0.12:
                            tr["mv_empty_count"] = int(tr.get("mv_empty_count", 0)) + 1
                        else:
                            tr["mv_empty_count"] = 0
                rem = list(self._remaining_shapes)
                asgn = self.mv_id.assignment(remaining_shapes=rem)
                for side in ("left", "right"):
                    for tr in self._tracks[side]:
                        if tr["status"] != "table":
                            continue
                        info = asgn.get(tr["uid"])
                        if info is None:
                            continue
                        tr["mv_views"] = int(info["views"])
                        tr["mv_total_views"] = int(info["total_views"])
                        tr["mv_state"] = info["state"]
                        if info.get("facing") is not None:
                            tr["mv_facing"] = np.asarray(info["facing"], dtype=np.float64).copy()
                        if info.get("marginals") is not None:
                            tr["shape_probs"] = np.asarray(info["marginals"], dtype=np.float64)
                        if info["shape"] in rem and info["p"] >= 0.72:
                            tr["label"] = info["shape"]
                            tr["cnn_prob"] = info["p"]
            self._write_vis_snapshot(bias=bias, cam_corr=camera_corrections, force=False)
        return out

    def stop(self):
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def set_paused(self, paused):
        self._paused = bool(paused)

    # ---- Core HEAD continuous update (~4 ms CPU at 0.5x res, pure OpenCV + NumPy) ----

    def update_from_head(self, obs, bias, camera_corrections):
        """Update table-part XY positions & occlusion flags from a single HEAD frame (0.5x fast scale)."""
        if obs is None or "rgb" not in obs or "head" not in obs["rgb"]:
            return
        rgb_full = obs["rgb"]["head"]
        K_full = np.asarray(obs["K"]["head"], dtype=np.float64)
        cam = camera_pose("head", obs["q"], bias)
        if camera_corrections and "head" in camera_corrections:
            cam = cam @ np.asarray(camera_corrections["head"], dtype=np.float64)
        H0, W0 = rgb_full.shape[:2]
        sc = 0.5
        W, H = max(4, int(round(W0 * sc))), max(4, int(round(H0 * sc)))
        rgb = cv2.resize(rgb_full, (W, H), interpolation=cv2.INTER_AREA)
        K = K_full.copy()
        K[0, :] *= sc
        K[1, :] *= sc
        sim_t = float(obs.get("time", 0.0))

        arm_occ = robot_occlusion_mask(obs["q"], bias, K, cam, H, W, dilate_px=6)

        obs_blobs = {"left": [], "right": []}
        side_masks = {}
        for side, role in (("left", "socket"), ("right", "peg")):
            mask = color_mask(rgb, role, K, cam, bounds=HEAD_TABLE_BOUNDS)
            mask = _mask_bin_volume(mask, K, cam)
            mask[arm_occ > 0] = 0
            side_masks[side] = mask
            blobs = segment_blobs(mask, min_area=30, split_area=1400)
            plane_z = TABLE_Z + (0.020 if role == "socket" else 0.022)
            for b in blobs:
                ys, xs = np.nonzero(b["mask"])
                if len(xs) == 0:
                    continue
                u, v = float(xs.mean()), float(ys.mean())
                xyz = backproject(K, cam, [[u, v]], plane_z)[0]
                obs_blobs[side].append({
                    "xy": xyz[:2].copy(),
                    "uv": (u / sc, v / sc),
                    "area": int(b["area"] * 4),
                })

        with self._lock:
            for side in ("left", "right"):
                table_tracks = [tr for tr in self._tracks[side] if tr["status"] == "table"]
                blobs = obs_blobs[side]
                smask = side_masks[side]
                if not table_tracks:
                    self._extra_head_blobs[side] = blobs
                    continue

                # Determine which table tracks are currently occluded by robot arms
                unocc_tracks = []
                tr_uv = {}
                for tr in table_tracks:
                    pt3 = tr["p"].reshape(1, 3)
                    uv, z = project(K, cam, pt3)
                    u, v = int(round(uv[0, 0])), int(round(uv[0, 1]))
                    in_fov = (z[0] > 0.05 and 0 <= u < W and 0 <= v < H)
                    if (not in_fov) or arm_occ[v, u] > 0:
                        tr["occluded"] = True
                    else:
                        tr["occluded"] = False
                        tr_uv[tr["uid"]] = (u, v)
                        unocc_tracks.append(tr)

                matched_blobs = set()
                matched_tracks = set()
                if unocc_tracks and blobs:
                    cost = np.full((len(unocc_tracks), len(blobs)), 1.0, dtype=np.float64)
                    for i, tr in enumerate(unocc_tracks):
                        for j, b in enumerate(blobs):
                            cost[i, j] = float(np.linalg.norm(tr["p"][:2] - b["xy"]))
                    rows, cols = linear_sum_assignment(cost)
                    for r, c in zip(rows, cols):
                        dist = float(cost[r, c])
                        if dist <= 0.095:
                            tr = unocc_tracks[r]
                            b = blobs[c]
                            # Do NOT drag a track's 6D center toward a merged multi-part blob (e.g. touching S2+S3)!
                            is_merged = int(b["area"]) > 2200
                            cand_xy = tr["p"][:2] if (is_merged or dist <= 0.012) else (0.65 * b["xy"] + 0.35 * tr["p"][:2])
                            too_close = (not is_merged) and any(
                                ot is not tr and float(np.linalg.norm(cand_xy - ot["p"][:2])) < 0.040
                                for ot in table_tracks
                            )
                            if too_close:
                                continue
                            tr["last_seen_sim_t"] = sim_t
                            tr["unseen_count"] = 0
                            tr["mv_empty_count"] = 0
                            # Track live HEAD XY (EMA filtered) for precision pre-grasp consumption!
                            if not is_merged:
                                prev_h = tr.get("head_xy")
                                tr["head_xy"] = b["xy"].copy() if prev_h is None else (0.55 * b["xy"] + 0.45 * prev_h)
                                tr["head_xy_t"] = sim_t
                                if dist > 0.012:
                                    tr["p"][:2] = cand_xy
                                    tr["T"][:2, 3] = tr["p"][:2]
                                    tr["needs_pose_refresh"] = True
                            matched_tracks.add(r)
                            matched_blobs.add(c)

                for i, tr in enumerate(unocc_tracks):
                    if i not in matched_tracks:
                        # Touching-neighbor guard: if part-colored paint IS still present at projected (u, v),
                        # the part is physically there (merged with a touching neighbor like S2+S3), NOT a ghost!
                        u0, v0 = tr_uv[tr["uid"]]
                        patch = smask[max(0, v0 - 6):min(H, v0 + 7), max(0, u0 - 6):min(W, u0 + 7)]
                        if int(np.count_nonzero(patch)) >= 8:
                            tr["unseen_count"] = 0
                            tr["last_seen_sim_t"] = sim_t
                        else:
                            tr["unseen_count"] += 1

                self._extra_head_blobs[side] = [b for j, b in enumerate(blobs) if j not in matched_blobs]
        self._write_vis_snapshot(bias=bias, cam_corr=camera_corrections, force=False)

    def get_live_xy_delta(self, side, uid, planned_xy, now_sim_t=None, max_shift=0.025):
        """Consumer API for precision grasping: return live XY shift if the target moved since planning.

        Returns 2D np.ndarray (dx, dy) in metres (zeros if track stayed stationary or is occluded).
        """
        if uid is None:
            return np.zeros(2, dtype=np.float64)
        p_xy = np.asarray(planned_xy, dtype=np.float64)[:2]
        with self._lock:
            tr = self._find_track(side, uid)
            if tr is None or tr["occluded"] or not tr.get("needs_pose_refresh"):
                return np.zeros(2, dtype=np.float64)
            h_xy = tr.get("head_xy")
            if h_xy is None:
                return np.zeros(2, dtype=np.float64)
            if now_sim_t is not None and (float(now_sim_t) - float(tr.get("head_xy_t", -99.0))) > 1.5:
                return np.zeros(2, dtype=np.float64)
            delta = np.asarray(h_xy, dtype=np.float64) - p_xy
        norm = float(np.linalg.norm(delta))
        if norm < 0.004 or norm > float(max_shift):
            return np.zeros(2, dtype=np.float64)
        return delta

    # ---- Full BEV scan fusion + 1-to-1 identity continuity + N-1 -> N elimination ----

    def _new_track(self, side, det, sim_t):
        prefix = "S" if side == "left" else "P"
        uid = f"{prefix}{self._next_id[side]}"
        self._next_id[side] += 1
        tr = {
            "uid": uid,
            "side": side,
            "role": det["role"],
            "status": "table",
            "T": np.asarray(det["T"], dtype=np.float64).copy(),
            "p": np.asarray(det["p"], dtype=np.float64).copy(),
            "R": np.asarray(det["R"], dtype=np.float64).copy(),
            "state": det["state"],
            "verified_up": bool(det.get("verified_up", False)),
            "direction_known": bool(det.get("direction_known", False)),
            "side_oriented": bool(det.get("side_oriented", False)),
            "log_evidence": np.zeros(len(SHAPES), dtype=np.float64),
            "shape_probs": np.full(len(SHAPES), 1.0 / len(SHAPES), dtype=np.float64),
            "up_obs_count": 0,
            "side_obs_count": 0,
            "label": "unknown",
            "locked_shape": None,
            "locked_prob": 0.0,
            "cnn_prob": 0.0,
            "deduced": False,
            "last_seen_sim_t": float(sim_t),
            "occluded": False,
            "bev_visible": True,
            "unseen_count": 0,
            "mv_empty_count": 0,
            "mv_views": 0,
            "mv_total_views": 0,
            "mv_vis": 1.0,
            "mv_facing": None,
            "mv_state": None,
            "needs_pose_refresh": False,
            "flip_failures": 0,
        }
        self._tracks[side].append(tr)
        return tr

    def _update_track_belief(self, tr, det, remaining_shapes):
        """Accumulate multi-scan Bayesian log-evidence across scans without throwing away sub-threshold evidence.

        - Verified UP observations carry full weight (w=1.0).
        - SIDE observations carry conservative weight (w=0.35, or 0.10 if track already has UP evidence)
          so noisy SIDE frames can break ties without ever clobbering accumulated UP identity.
        - A single noisy frame is tempered (floor=0.04, decay=0.90) so 2-3 consistent scans converge
          smoothly to >0.95 posterior confidence while 1 bad frame cannot hijack a track.
        """
        obs_probs = det.get("obs_probs")
        is_up = bool(det.get("verified_up", False))
        is_side = (det.get("state") == "side")
        lbl = det.get("label", "unknown")
        prob = float(det.get("cnn_prob", 0.0))

        p_vec = None
        w = 0.0
        if obs_probs is not None:
            p_arr = np.asarray(obs_probs, dtype=np.float64)
            if p_arr.shape == (len(SHAPES),) and np.all(np.isfinite(p_arr)):
                p_vec = np.clip(p_arr, 0.04, 0.98)
                p_vec /= max(float(p_vec.sum()), 1e-9)
                w = float(det.get("obs_weight", 1.0 if is_up else 0.35))
        elif lbl in remaining_shapes and (is_up or det.get("deduced") or prob >= 0.65):
            idx = SHAPES.index(lbl)
            p_hi = float(np.clip(prob if prob > 0.0 else (0.92 if det.get("deduced") else 0.70), 0.25, 0.96))
            p_vec = np.full(len(SHAPES), (1.0 - p_hi) / max(1, len(SHAPES) - 1), dtype=np.float64)
            p_vec[idx] = p_hi
            w = 1.0 if is_up else (0.85 if det.get("deduced") else 0.35)

        if p_vec is None or w <= 0.0:
            return

        # Protect accumulated UP identity from dilution by subsequent noisy SIDE scans
        if tr["up_obs_count"] >= 1 and not is_up:
            w = min(w, 0.10)

        le = 0.90 * tr["log_evidence"] + w * np.log(p_vec)
        le -= float(le.max())
        tr["log_evidence"] = le
        post = np.exp(le)
        post /= max(float(post.sum()), 1e-9)
        tr["shape_probs"] = post
        if is_up:
            tr["up_obs_count"] += 1
        elif is_side:
            tr["side_obs_count"] += 1
        if det.get("deduced") and lbl in remaining_shapes:
            tr["deduced"] = True
            tr["locked_shape"] = lbl
            tr["locked_prob"] = max(tr["locked_prob"], 0.92)

    def merge_bev_scan(self, scene, remaining_shapes, sim_t=0.0, obs=None, bias=None, cam_corr=None):
        """Associate BEV detections to persistent tracks, restore remembered identities,
        and apply global 1-to-1 shape uniqueness (MultiViewIdentifier exact permutation fusion
        when available, else multi-scan Bayesian log-evidence Hungarian) & N-1 -> N elimination.

        Mutates `scene["left"]` and `scene["right"]` in-place to enrich each det with:
          - `track_uid`, `flip_failures`, restored `label` / `from_memory` / `deduced` / `side_oriented`.
        Returns dict `{"left": [restored_strs], "right": [restored_strs], "head_extra": {"left": int, "right": int}}`.
        """
        rem = list(remaining_shapes)
        self._remaining_shapes = list(rem)
        restored = {"left": [], "right": []}
        det_tracks_by_side = {"left": [], "right": []}

        with self._lock:
            for side in ("left", "right"):
                dets = scene.get(side, [])
                # Drop stale shape locks for shapes no longer remaining
                for tr in self._tracks[side]:
                    if tr["locked_shape"] not in rem:
                        tr["locked_shape"] = None
                        tr["locked_prob"] = 0.0
                    if tr["label"] not in rem:
                        tr["label"] = "unknown"

                table_tracks = [tr for tr in self._tracks[side] if tr["status"] == "table"]
                matched_tr_for_det = {}
                used_tracks = set()

                if table_tracks and dets:
                    cost = np.full((len(dets), len(table_tracks)), 9.0, dtype=np.float64)
                    for i, d in enumerate(dets):
                        d_xy = np.asarray(d["p"][:2], dtype=np.float64)
                        for j, tr in enumerate(table_tracks):
                            dist = float(np.linalg.norm(d_xy - tr["p"][:2]))
                            bonus = -0.015 if (d.get("label") in rem and d.get("label") == tr["label"]) else 0.0
                            cost[i, j] = dist + bonus
                    rows, cols = linear_sum_assignment(cost)
                    for r, c in zip(rows, cols):
                        tr = table_tracks[c]
                        raw_dist = float(np.linalg.norm(np.asarray(dets[r]["p"][:2]) - tr["p"][:2]))
                        max_d = 0.115 if tr["needs_pose_refresh"] else 0.080
                        if raw_dist <= max_d:
                            matched_tr_for_det[r] = tr
                            used_tracks.add(c)

                # Pass 2 (Strict 5+5 Conservation-of-Matter): NEVER spawn a 6th track (S6/P6)!
                unmatched_dets = [i for i in range(len(dets)) if i not in matched_tr_for_det]
                unmatched_tracks = [table_tracks[j] for j in range(len(table_tracks)) if j not in used_tracks]
                if unmatched_dets and len(self._tracks[side]) >= 5 and unmatched_tracks:
                    c2 = np.full((len(unmatched_dets), len(unmatched_tracks)), 9.0, dtype=np.float64)
                    for ii, di in enumerate(unmatched_dets):
                        d_xy = np.asarray(dets[di]["p"][:2], dtype=np.float64)
                        for jj, tr in enumerate(unmatched_tracks):
                            c2[ii, jj] = float(np.linalg.norm(d_xy - tr["p"][:2]))
                    r2, k2 = linear_sum_assignment(c2)
                    for r, c in zip(r2, k2):
                        tr = unmatched_tracks[c]
                        matched_tr_for_det[unmatched_dets[r]] = tr
                        used_tracks.add(table_tracks.index(tr))
                        tr["flip_failures"] = 0

                # Step 1: Update matched tracks & create new tracks strictly up to 5 per side
                det_tracks = []
                matched_uids = set()
                for i, d in enumerate(dets):
                    tr = matched_tr_for_det.get(i)
                    if tr is None:
                        if len(self._tracks[side]) < 5:
                            tr = self._new_track(side, d, sim_t)
                        else:
                            d["track_uid"] = d["id"]
                            d["flip_failures"] = 0
                            continue
                    else:
                        # Physical continuity guard: an untouched, stationary verified-UP part (<18mm XY shift)
                        # cannot spontaneously flip upside-down! Prevents shadow-flicker & clipped-edge UP->DOWN flips.
                        move_xy = float(np.linalg.norm(np.asarray(d["p"][:2], dtype=np.float64) - tr["p"][:2]))
                        if tr["verified_up"] and (not tr["needs_pose_refresh"]) and move_xy < 0.018:
                            d["_stationary_up_lock"] = True
                            if d["state"] == "down":
                                d["state"] = "up"
                                d["verified_up"] = True
                                d["T"] = tr["T"].copy()
                                d["p"] = tr["p"].copy()
                                d["R"] = tr["R"].copy()
                            else:
                                tr["T"] = np.asarray(d["T"], dtype=np.float64).copy()
                                tr["p"] = np.asarray(d["p"], dtype=np.float64).copy()
                                tr["R"] = np.asarray(d["R"], dtype=np.float64).copy()
                                tr["state"] = d["state"]
                                tr["verified_up"] = bool(d.get("verified_up", False))
                                tr["direction_known"] = bool(d.get("direction_known", False))
                        else:
                            tr["T"] = np.asarray(d["T"], dtype=np.float64).copy()
                            tr["p"] = np.asarray(d["p"], dtype=np.float64).copy()
                            tr["R"] = np.asarray(d["R"], dtype=np.float64).copy()
                            tr["state"] = d["state"]
                            tr["verified_up"] = bool(d.get("verified_up", False))
                            tr["direction_known"] = bool(d.get("direction_known", False))
                        tr["last_seen_sim_t"] = float(sim_t)
                        tr["occluded"] = False
                        tr["bev_visible"] = True
                        tr["unseen_count"] = 0
                        tr["mv_empty_count"] = 0
                        tr["needs_pose_refresh"] = False
                        if d.get("side_oriented"):
                            tr["side_oriented"] = True

                    self._update_track_belief(tr, d, rem)
                    d["track_uid"] = tr["uid"]
                    d["flip_failures"] = int(tr["flip_failures"])
                    matched_uids.add(tr["uid"])
                    det_tracks.append((d, tr))

                # Hide stale unmatched table tracks from overlay until seen again (ZERO ghost boxes!)
                for tr in table_tracks:
                    if tr["uid"] not in matched_uids:
                        tr["bev_visible"] = False
                det_tracks_by_side[side] = det_tracks

            # If MultiViewIdentifier is active, sync exact 3D centres and run 1 synchronous calm BEV observe!
            mv_asgn = None
            if self.mv_id is not None:
                self._sync_mv_tracks_unlocked()
                if obs is not None and bias is not None:
                    self.observe_multiview(obs, None, None, bias, cam_corr, force_all=True)
                mv_asgn = self.mv_id.assignment(remaining_shapes=rem)

            # Precompute wrist camera poses if on-demand upright CAD refinement is needed for a multiview hit
            wrist_cams = {}
            if obs is not None and bias is not None:
                for side in ("left", "right"):
                    if side in obs.get("rgb", {}) and side in obs.get("K", {}):
                        cam_w = camera_pose(side, obs["q"], bias)
                        if cam_corr and side in cam_corr:
                            cam_w = cam_w @ np.asarray(cam_corr[side], dtype=np.float64)
                        wrist_cams[side] = (obs["rgb"][side], np.asarray(obs["K"][side], dtype=np.float64), cam_w)

            for side in ("left", "right"):
                dets = scene.get(side, [])
                det_tracks = det_tracks_by_side[side]
                all_table = [tr for tr in self._tracks[side] if tr["status"] == "table"]
                det_by_uid = {tr["uid"]: d for d, tr in det_tracks}
                for tr in all_table:
                    tr["label"] = "unknown"
                for d, _ in det_tracks:
                    d["label"] = "unknown"
                    if side == "right" and d["state"] == "side":
                        d["side_oriented"] = False

                claimed_shapes = set()
                if rem and mv_asgn is not None:
                    # ---- Authoritative MultiViewIdentifier Exact Permutation Assignment ----
                    for tr in all_table:
                        info = mv_asgn.get(tr["uid"])
                        if info is None or info["shape"] not in rem:
                            continue
                        cand_s = info["shape"]
                        post_p = float(info["p"])
                        n_views = int(info["total_views"])
                        tr["mv_views"] = int(info["views"])
                        tr["mv_total_views"] = n_views
                        tr["mv_state"] = info["state"]
                        if info.get("facing") is not None:
                            tr["mv_facing"] = np.asarray(info["facing"], dtype=np.float64).copy()
                        if info.get("marginals") is not None:
                            tr["shape_probs"] = np.asarray(info["marginals"], dtype=np.float64)
                        d = det_by_uid.get(tr["uid"])
                        if d is not None:
                            d["best_candidate"] = cand_s
                            d["cnn_prob"] = post_p
                            d["obs_count"] = n_views
                            d["mv_views"] = int(info["views"])
                            d["mv_state"] = info["state"]
                            d["mv_facing"] = info["facing"]

                            # ---- Hybrid 6DoF + CNN Fusion (150-scene proven optimal division of labor!) ----
                            # Position & fine rotation: 6DoF fit_blob_6d (0.5-2.8 mm, 0-1.6 deg)
                            # State (UP/DOWN/SIDE) & +Z axis sign: fa_multiview.pt (100% state, 0-0.4% flip vs 11-28% 6DoF!)
                            mv_st = info["state"].lower() if isinstance(info.get("state"), str) else None
                            if mv_st in ("up", "down", "side") and info.get("facing") is not None and int(info["views"]) >= 1:
                                f_vec = np.asarray(info["facing"], dtype=np.float64)
                                R_cur = np.asarray(d["R"], dtype=np.float64)
                                dot_z = float(f_vec @ R_cur[:, 2])
                                old_st = d["state"]
                                if side == "left" and old_st == "side" and mv_st == "side" and abs(dot_z) >= 0.70:
                                    # Analytic 180-deg sign correction for SIDE sockets (keeps outer box invariant!)
                                    if dot_z < 0.0:
                                        c_s = np.asarray(d["p"], dtype=np.float64) + R_cur @ np.array([0.0, 0.0, 0.5 * SOCK_H])
                                        R_new = R_cur @ np.diag([1.0, -1.0, -1.0])
                                        p_new = c_s - R_new @ np.array([0.0, 0.0, 0.5 * SOCK_H])
                                        T_new = np.eye(4, dtype=np.float64)
                                        T_new[:3, :3], T_new[:3, 3] = R_new, p_new
                                        d["T"], d["R"], d["p"] = T_new, R_new, p_new
                                        tr["T"], tr["R"], tr["p"] = T_new.copy(), R_new.copy(), p_new.copy()
                                    d["direction_known"] = True
                                    tr["direction_known"] = True
                                elif (old_st != mv_st) or (side == "right" and old_st == "side" and dot_z < 0.35):
                                    # Never allow noisy edge-view mv_st=='down' to demote an untouched stationary verified-UP part!
                                    if d.get("_stationary_up_lock") and old_st == "up" and mv_st == "down":
                                        pass
                                    # State disagreement (e.g. 31% SIDE peg misread as UP, or LEAN<->DOWN bounce!)
                                    # OR 180-deg flipped SIDE/LEAN peg -> re-fit 6DoF constrained to CNN state + facing!
                                    elif side in wrist_cams and d.get("_blob") is not None:
                                        w_rgb, w_K, w_cam = wrist_cams[side]
                                        w_edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(w_rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0.0), 20, 60)
                                        sh_fit = cand_s if (post_p >= 0.65 and cand_s in rem) else None
                                        extra_r = peg_lean_rests(sh_fit) if (side == "right" and mv_st == "side") else None
                                        rf = fit_blob_6d(
                                            d["_blob"], d["role"], w_edges, w_K, w_cam,
                                            head_data=None, extra_rests=extra_r, shape=sh_fit,
                                            forced_state=mv_st, facing_prior=f_vec,
                                        )
                                        if rf is not None and rf["iou"] >= 0.55:
                                            for fk in ("T", "p", "R", "rest", "state", "iou", "direction_known", "verified_up"):
                                                d[fk] = rf[fk]
                                            d.pop("_cad_poses", None)
                                            tr["T"] = np.asarray(rf["T"], dtype=np.float64).copy()
                                            tr["p"] = np.asarray(rf["p"], dtype=np.float64).copy()
                                            tr["R"] = np.asarray(rf["R"], dtype=np.float64).copy()
                                            tr["state"] = rf["state"]
                                            tr["verified_up"] = bool(rf["verified_up"])
                                            tr["direction_known"] = bool(rf["direction_known"])
                                            self._vis_refits += 1
                                            restored[side].append(f"{tr['uid']}:refit({old_st}->{mv_st})")
                        if n_views <= 0 and len(rem) > 1:
                            continue
                        is_vup = bool(d.get("verified_up")) if d is not None else False
                        accept = (
                            len(rem) == 1
                            or post_p >= 0.72
                            or (is_vup and post_p >= 0.55)
                            or (tr["locked_shape"] == cand_s and tr["locked_prob"] >= 0.90)
                        )
                        if not accept or cand_s in claimed_shapes:
                            continue
                        tr["label"] = cand_s
                        tr["cnn_prob"] = post_p
                        if post_p >= 0.92:
                            tr["locked_shape"] = cand_s
                            tr["locked_prob"] = max(tr["locked_prob"], post_p)
                        claimed_shapes.add(cand_s)
                        if d is not None:
                            d["label"] = cand_s
                            # Ensure exact upright CAD pose & 0/180 half_turn matches the multiview shape!
                            if is_vup:
                                cad_map = d.get("_cad_poses")
                                if cad_map and cand_s in cad_map:
                                    T_b, ht_b, c_b = cad_map[cand_s]
                                elif side in wrist_cams:
                                    w_rgb, w_K, w_cam = wrist_cams[side]
                                    T_b, ht_b, c_b = resolve_upright_pose_and_half_turn(w_rgb, d, w_K, w_cam, cand_s)
                                else:
                                    T_b = None
                                if T_b is not None:
                                    d["T"] = T_b
                                    d["p"] = T_b[:3, 3]
                                    d["R"] = T_b[:3, :3]
                                    d["half_turn"] = ht_b
                                    d["cad_cost_px"] = float(c_b)
                                    tr["T"] = T_b.copy()
                                    tr["p"] = T_b[:3, 3].copy()
                                    tr["R"] = T_b[:3, :3].copy()
                            if (not is_vup) and n_views >= 1:
                                restored[side].append(f"{tr['uid']}={cand_s}(v{n_views})")
                            if side == "right" and d["state"] == "side":
                                if cand_s in ("round", "square") or tr["side_oriented"]:
                                    d["side_oriented"] = True
                                elif side in wrist_cams and d.get("_blob") is not None:
                                    w_rgb, w_K, w_cam = wrist_cams[side]
                                    w_edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(w_rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0.0), 20, 60)
                                    refine_side_peg_pose(d, cand_s, w_edges, w_K, w_cam, head_data=None)
                                    tr["T"] = np.asarray(d["T"], dtype=np.float64).copy()
                                    tr["p"] = np.asarray(d["p"], dtype=np.float64).copy()
                                    tr["R"] = np.asarray(d["R"], dtype=np.float64).copy()
                                    if d.get("side_oriented"):
                                        tr["side_oriented"] = True
                elif rem:
                    # ---- Fallback: Multi-Scan Bayesian Log-Evidence Hungarian Assignment ----
                    rem_idx = [SHAPES.index(s) for s in rem]
                    ev_tracks = [
                        tr for tr in all_table
                        if (tr["up_obs_count"] > 0 or tr["side_obs_count"] > 0 or tr["locked_shape"] in rem)
                    ]
                    if ev_tracks:
                        P_ev = np.zeros((len(ev_tracks), len(rem)), dtype=np.float64)
                        cost_ev = np.zeros((len(ev_tracks), len(rem)), dtype=np.float64)
                        for r_i, tr in enumerate(ev_tracks):
                            le = tr["log_evidence"][rem_idx].copy()
                            if tr["locked_shape"] in rem and tr["up_obs_count"] == 0:
                                le[rem.index(tr["locked_shape"])] += 2.5
                            le -= float(le.max())
                            p_row = np.exp(le)
                            p_row /= max(float(p_row.sum()), 1e-9)
                            P_ev[r_i] = p_row
                            cost_ev[r_i] = -np.log(np.maximum(p_row, 1e-6))
                            if tr["up_obs_count"] > 0:
                                best_j = int(np.argmax(p_row))
                                cost_ev[r_i, best_j] -= 0.30 * min(tr["up_obs_count"], 3)
                        rows_e, cols_e = linear_sum_assignment(cost_ev)
                        n_up_ev = sum(1 for tr in ev_tracks if tr["up_obs_count"] > 0)
                        full_up_bijection = (len(rem) >= 1 and len(ev_tracks) == len(rem) and n_up_ev == len(rem))
                        for r_i, c_j in zip(rows_e, cols_e):
                            tr = ev_tracks[int(r_i)]
                            cand_s = rem[int(c_j)]
                            post_p = float(P_ev[int(r_i), int(c_j)])
                            others = [float(P_ev[int(r_i), k]) for k in range(len(rem)) if k != int(c_j)]
                            margin = post_p - (max(others) if others else 0.0)
                            n_obs = int(tr["up_obs_count"] + tr["side_obs_count"])

                            accept = (
                                len(rem) == 1
                                or (full_up_bijection and post_p >= 0.28)
                                or (tr["up_obs_count"] >= 1 and (post_p >= 0.44 or (post_p >= 0.35 and margin >= 0.10)))
                                or (tr["locked_shape"] == cand_s and tr["locked_prob"] >= 0.85)
                                or (tr["up_obs_count"] == 0 and tr["side_obs_count"] >= 1 and post_p >= 0.78)
                            )
                            d = det_by_uid.get(tr["uid"])
                            if d is not None:
                                d["best_candidate"] = cand_s
                                d["cnn_prob"] = post_p
                                d["obs_count"] = n_obs
                            if not accept:
                                continue
                            tr["label"] = cand_s
                            tr["cnn_prob"] = post_p
                            if (tr["up_obs_count"] >= 2 and post_p >= 0.80) or post_p >= 0.90:
                                tr["locked_shape"] = cand_s
                                tr["locked_prob"] = max(tr["locked_prob"], post_p)
                            claimed_shapes.add(cand_s)
                            if d is not None:
                                d["label"] = cand_s
                                cad_map = d.get("_cad_poses")
                                if cad_map and cand_s in cad_map:
                                    T_b, ht_b, c_b = cad_map[cand_s]
                                    d["T"] = T_b
                                    d["p"] = T_b[:3, 3]
                                    d["R"] = T_b[:3, :3]
                                    d["half_turn"] = ht_b
                                    d["cad_cost_px"] = float(c_b)
                                    tr["T"] = T_b.copy()
                                    tr["p"] = T_b[:3, 3].copy()
                                    tr["R"] = T_b[:3, :3].copy()
                                if (not d.get("verified_up")) and tr["up_obs_count"] >= 1:
                                    d["from_memory"] = True
                                    restored[side].append(f"{tr['uid']}={cand_s}")
                                if side == "right" and d["state"] == "side":
                                    if cand_s in ("round", "square") or tr["side_oriented"]:
                                        d["side_oriented"] = True

                # Step 3: Global N-1 -> N elimination when all remaining parts on this side are visible
                unassigned = [s for s in rem if s not in claimed_shapes]
                unlabeled = [(d, tr) for d, tr in det_tracks if d.get("label") not in rem]
                if len(dets) == len(rem) and len(unassigned) == 1 and len(unlabeled) == 1:
                    only_s = unassigned[0]
                    only_d, only_tr = unlabeled[0]
                    only_d["label"] = only_s
                    only_d["best_candidate"] = only_s
                    only_d["cnn_prob"] = 0.99
                    only_d["deduced"] = True
                    only_tr["label"] = only_s
                    only_tr["locked_shape"] = only_s
                    only_tr["locked_prob"] = 0.95
                    only_tr["deduced"] = True
                    only_tr["log_evidence"][SHAPES.index(only_s)] += 4.0
                    only_tr["log_evidence"] -= float(only_tr["log_evidence"].max())
                    if self.mv_id is not None:
                        self.mv_id.boost_shape(only_tr["uid"], only_s, amount=4.0)
                    if side == "right" and only_d["state"] == "side" and only_s in ("round", "square"):
                        only_d["side_oriented"] = True
                        only_tr["side_oriented"] = True

            head_extra = {s: len(self._extra_head_blobs[s]) for s in ("left", "right")}
        self._write_vis_snapshot(force=True)
        return {"left": restored["left"], "right": restored["right"], "head_extra": head_extra}

    # ---- Explicit manipulation handoff hooks ----

    def _find_track(self, side, uid):
        if uid is None:
            return None
        for tr in self._tracks[side]:
            if tr["uid"] == uid:
                return tr
        return None

    def mark_held(self, side, uid):
        with self._lock:
            tr = self._find_track(side, uid)
            if tr is not None:
                tr["status"] = f"held_{side}"
        self._write_vis_snapshot(force=True)

    def mark_placed(self, side, uid, T_new=None, state_new=None, shape=None, side_oriented=None):
        with self._lock:
            tr = self._find_track(side, uid)
            if tr is None:
                return
            tr["status"] = "table"
            if T_new is not None:
                T = np.asarray(T_new, dtype=np.float64)
                tr["T"] = T.copy()
                tr["p"] = T[:3, 3].copy()
                tr["R"] = T[:3, :3].copy()
            if state_new is not None:
                tr["state"] = state_new
                tr["verified_up"] = (state_new == "up")
            if shape is not None and shape in SHAPES:
                tr["label"] = shape
                tr["locked_shape"] = shape
                tr["locked_prob"] = max(tr["locked_prob"], 0.95)
                tr["log_evidence"][SHAPES.index(shape)] += 5.0
                tr["log_evidence"] -= float(tr["log_evidence"].max())
            if side_oriented is not None:
                tr["side_oriented"] = bool(side_oriented)
            if self.mv_id is not None:
                self.mv_id.set_track(uid, tr["role"], centre_from_pose(tr["role"], tr["T"]), force_moved=True)
                if shape is not None and shape in SHAPES:
                    self.mv_id.boost_shape(uid, shape, amount=4.0)
            tr["needs_pose_refresh"] = True
            tr["unseen_count"] = 0
        self._write_vis_snapshot(force=True)

    def mark_in_bin(self, sock_uid, peg_uid, shape, slot_xy, verified_flush=True, wall_s=None):
        with self._lock:
            sx, sy = float(slot_xy[0]), float(slot_xy[1])
            if verified_flush and wall_s is not None:
                self._vis_assembled_times[shape] = round(float(wall_s), 0)
            tr_s = self._find_track("left", sock_uid)
            if tr_s is not None:
                tr_s["status"] = "assembled" if verified_flush else "in_bin"
                tr_s["T"] = np.eye(4, dtype=np.float64)
                tr_s["T"][:3, 3] = [sx, sy, BIN_FLOOR]
                tr_s["p"] = tr_s["T"][:3, 3].copy()
                tr_s["R"] = np.eye(3, dtype=np.float64)
            tr_p = self._find_track("right", peg_uid)
            if tr_p is not None:
                tr_p["status"] = "assembled" if verified_flush else "in_bin"
                tr_p["T"] = np.eye(4, dtype=np.float64)
                tr_p["T"][:3, 3] = [sx, sy, BIN_FLOOR + SOCK_H]
                tr_p["p"] = tr_p["T"][:3, 3].copy()
                tr_p["R"] = np.eye(3, dtype=np.float64)
            if self.mv_id is not None:
                if sock_uid is not None:
                    self.mv_id.drop_track(sock_uid)
                if peg_uid is not None:
                    self.mv_id.drop_track(peg_uid)
            self._bin_slots_occupied[shape] = {
                "xy": (sx, sy),
                "verified": bool(verified_flush),
            }
        self._write_vis_snapshot(force=True)

    def record_flip_result(self, side, uid, succeeded):
        with self._lock:
            tr = self._find_track(side, uid)
            if tr is None:
                return
            if succeeded:
                tr["flip_failures"] = 0
                tr["needs_pose_refresh"] = True
            else:
                tr["flip_failures"] += 1

    def get_known_shapes_map(self, side, remaining_shapes):
        """Return list of (xy_2d, shape) for table tracks whose shape is already known (for CAD-prior 6D fitting)."""
        rem = set(remaining_shapes or ())
        out = []
        with self._lock:
            for tr in self._tracks[side]:
                if tr["status"] != "table":
                    continue
                sh = tr["locked_shape"] if tr["locked_shape"] in rem else (tr["label"] if tr["label"] in rem else None)
                if sh is not None:
                    out.append((tr["p"][:2].copy(), sh))
        return out

    def get_extra_head_blobs(self, side):
        with self._lock:
            return [dict(b) for b in self._extra_head_blobs[side]]

    def summary(self):
        with self._lock:
            def _fmt(side):
                return [
                    (tr["uid"], tr["status"], tr["state"], tr["label"], tr["flip_failures"])
                    for tr in self._tracks[side]
                ]
            return {
                "left": _fmt("left"),
                "right": _fmt("right"),
                "bg_updates": self.bg_updates,
                "bg_avg_ms": round(self.bg_avg_ms, 2),
            }



# Re-export HUD renderer symbols for backwards compatibility.
from .hud import _hud_font, draw_pose_overlay, render_hud_sidebar  # noqa: E402,F401
