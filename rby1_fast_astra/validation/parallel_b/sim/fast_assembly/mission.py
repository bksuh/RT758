"""Main interleaved mission:
  (1) Fast ArUco calibration + work posture + dual BEV overview
  (2) Two-view UP/DOWN/SIDE detection + STRICT UP-only ShapeCNN + Dynamic Remaining-Inventory Elimination
      -> If any matching pair exists, immediately assemble in mid-air & deliver to bin!
  (3) If no pair exists, flip non-UP parts (SIMULTANEOUS dual-arm socket + peg flip whenever clear,
      with probabilistic side prioritization when sequential)
  (4) Return to BEV overview & repeat (2)-(3)-(4) until all 5 pairs are delivered or wall budget ends.
"""
import concurrent.futures
import os
import time
import numpy as np

from .assembly import assemble_and_deliver_pair, execute_pick
from .calibration import run_fast_calibration
from .cnn_worker import ShapeClassifier
from .collision import config_hit, gripper_clear_3d, part_obbs, path_hit
from .config import STEREO_BASELINES
from .config import (
    ARM_A, ARM_V, DEFAULT_WALL_BUDGET_S, HEAD_WORK, LOAD_A, LOAD_V,
    MAX_GRIP_GAP, MIN_TIME_FOR_FLIP_S, MIN_TIME_FOR_PAIR_S, MULTIVIEW_MODEL_PATH,
    PEG_D, PEG_W, READY_ARM, SHAPES, SOCK_D, SOCK_H, SOCK_W,
    STEREO_TRT_ENGINE_PATH, TABLE_Z,
)
from .flipping import (
    _best_free_spots, execute_flip_sequence, plan_flip_to_up, plans_arm_clear_simultaneous,
)
from .kinematics import down_frame, finger_goal, solve_ik_multi
from .multiview_id import MultiViewIdentifier
from .perception import scan_scene
from .stereo_depth import StereoDepthEngine
from .tracker import SceneTracker


def _return_to_bev(ctrl, bev_goals):
    """Safely lift any low arm first, then move both arms to dual-arm vertical BEV overview pose
    with strict dual-arm collision verification (sequential if simultaneous sweep would get close!)."""
    lift_jobs = []
    for side in ("left", "right"):
        T = ctrl.tcp(side)
        if T[2, 3] < TABLE_Z + 0.215:
            F_hi = T.copy()
            F_hi[2, 3] = TABLE_Z + 0.250
            g_hi = solve_ik_multi(side, F_hi, ctrl.latest()["q"], ctrl.bias, restarts=1)
            if g_hi is not None:
                lift_jobs.append(lambda g=g_hi: ctrl.follow([g], v=ARM_V, a=ARM_A))
            else:
                lift_jobs.append(lambda s=side: ctrl.follow([READY_ARM[s]], v=ARM_V, a=ARM_A))
    if lift_jobs:
        ctrl.parallel(*lift_jobs)

    both = {
        **HEAD_WORK,
        **finger_goal("left", 0.020, ctrl.bias),
        **finger_goal("right", 0.020, ctrl.bias),
    }
    for g in bev_goals.values():
        both.update(g)
    if both:
        q_now = dict(ctrl.latest()["q"])
        why = path_hit(q_now, [both], ctrl.bias, sides=("left", "right"), check_bin=False, check_self=True, step=0.08, skip_first=True)
        if why is None:
            ctrl.move(both, v=ARM_V, a=ARM_A, min_time=0.28)
        else:
            # Move one arm at a time so arms NEVER cross or penetrate during BEV return!
            ctrl.move({**HEAD_WORK, **bev_goals.get("left", {})}, v=ARM_V, a=ARM_A, min_time=0.24)
            ctrl.move(bev_goals.get("right", {}), v=ARM_V, a=ARM_A, min_time=0.24)
        ctrl.settled_obs(timeout=0.22, vel_tol=0.035, min_frames=1)


def try_declutter_move(ctrl, side, cands, all_parts_map, q_start, recent_uids, visited_xy):
    """Emergency 1-step unpack when ALL flip plans are deadlocked by a tight cluster:
    pick one jammed part straight top-down and carry it to a fresh open pickup spot (anti-ping-pong)."""
    role = "socket" if side == "left" else "peg"
    W, D = (SOCK_W, SOCK_D) if role == "socket" else (PEG_W, PEG_D)
    recent = set(recent_uids[-2:])
    ordered_cands = [d for d in cands if d.get("track_uid", d["id"]) not in recent] + [
        d for d in cands if d.get("track_uid", d["id"]) in recent
    ]
    for det in ordered_cands:
        T = np.asarray(det["T"], dtype=np.float64)
        R, o = T[:3, :3], T[:3, 3]
        tid = det["id"]
        uid = det.get("track_uid", tid)
        others_d = {pid: (d["T"], d["role"]) for pid, d in all_parts_map.items() if pid != tid}
        others_boxes = [part_obbs(oT, orole) for oT, orole in others_d.values()]
        # NEVER drop a decluttered part onto STAGING_PADS outside the BEV wrist camera FOV!
        spots = _best_free_spots(T, role, others_d, n=6)
        valid_dests = [
            s for s in spots
            if float(np.linalg.norm(s - o[:2])) >= 0.095
            and all(float(np.linalg.norm(s - prev)) >= 0.075 for prev in visited_xy[-4:])
        ]
        if not valid_dests:
            valid_dests = [s for s in spots if float(np.linalg.norm(s - o[:2])) >= 0.095]
        if not valid_dests:
            continue
        if role == "socket" and det.get("state") == "side":
            z_g = float(np.clip(o[2], TABLE_Z + 0.024, TABLE_Z + 0.042))
        else:
            z_g = TABLE_Z + (0.028 if role == "socket" else 0.036)
        ax_opts = ((2, SOCK_H), (1, D), (0, W)) if (role == "socket" and det.get("state") == "side") else ((1, D), (0, W))
        for ax, width in ax_opts:
            axis = R[:, ax]
            if abs(axis[2]) > 0.35:
                continue
            for sgn in (1.0, -1.0):
                # CAD socket origin is the centre of its bottom face, not its
                # volume centre. On SIDE this is a 19.5 mm horizontal offset.
                centre = o + R @ np.array([0., 0., SOCK_H/2]) if role == 'socket' else o
                G = down_frame([centre[0], centre[1], z_g], sgn * axis)
                gap_open = None
                for cg in (min(MAX_GRIP_GAP, width + 0.018), min(MAX_GRIP_GAP, width + 0.010)):
                    if gripper_clear_3d(G, cg, others_boxes, table_margin=0.002, part_margin=0.001):
                        gap_open = cg
                        break
                if gap_open is None:
                    continue
                q_sd = {**q_start, **READY_ARM[side]}
                eg = solve_ik_multi(
                    side, G, q_sd, ctrl.bias, restarts=3,
                    accept_fn=lambda e: config_hit({**q_start, **e}, ctrl.bias, sides=(side,), parts=others_d, check_self=True) is None,
                )
                if eg is None:
                    continue
                Hov = G.copy(); Hov[2, 3] += 0.050
                Pre = G.copy(); Pre[2, 3] += 0.115
                Lft = G.copy(); Lft[2, 3] += 0.130
                eh = solve_ik_multi(side, Hov, {**q_start, **eg}, ctrl.bias, restarts=0)
                ep = solve_ik_multi(side, Pre, {**q_start, **(eh or eg)}, ctrl.bias, restarts=0)
                el = solve_ik_multi(side, Lft, {**q_start, **eg}, ctrl.bias, restarts=0)
                if eh is None or ep is None or el is None:
                    continue
                chosen_dst = None
                for dest_xy in valid_dests[:4]:
                    G_dst = G.copy(); G_dst[0, 3], G_dst[1, 3], G_dst[2, 3] = float(dest_xy[0]), float(dest_xy[1]), z_g + 0.008
                    G_dst_ab = G_dst.copy(); G_dst_ab[2, 3] += 0.110
                    e_ab = solve_ik_multi(side, G_dst_ab, q_sd, ctrl.bias, restarts=2)
                    e_dst = solve_ik_multi(side, G_dst, {**q_start, **(e_ab or {})}, ctrl.bias, restarts=1) if e_ab else None
                    if e_ab is not None and e_dst is not None:
                        chosen_dst = (dest_xy, G_dst, e_ab, e_dst)
                        break
                if chosen_dst is None:
                    continue
                dest_xy, G_dst, e_ab, e_dst = chosen_dst
                plan = {
                    "side": side, "width": width, "gap_open": gap_open, "gap_closed": max(0.0, width - 0.024),
                    "frames": {"pre": Pre, "hover": Hov, "grasp": G, "lift": Lft},
                    "goals": {"pre": ep, "hover": eh, "grasp": eg, "lift": el},
                    "T_tcp_part": np.linalg.inv(G) @ T,
                }
                ctrl.log(f"DECLUTTER MOVE ({side}): {tid} -> {np.round(dest_xy, 3).tolist()}")
                ok_p, _ = execute_pick(ctrl, plan)
                if not ok_p:
                    break
                ctrl.follow([e_ab], v=LOAD_V, a=LOAD_A)
                ctrl.servo_tcp(side, G_dst, e_dst, tol=0.003, iters=1, v=LOAD_V, a=LOAD_A, settle_s=0.06)
                ctrl.open_fingers_settled(side, gap_open, clear_gap=width + 0.012)
                ctrl.follow([e_ab, READY_ARM[side]], v=ARM_V, a=ARM_A)
                T_dst = G_dst @ plan['T_tcp_part']
                if getattr(ctrl, "tracker", None) is not None:
                    ctrl.tracker.mark_placed(side, uid, T_new=T_dst, state_new=det.get("state"))
                recent_uids.append(uid)
                visited_xy.append(o[:2].copy())
                return True
    return False


def _rank_non_up(dets, attempts, wanted_shapes=None, skip_ids=None):
    """Prioritize known-match non-UP parts first, then SIDE (1-step ~7s) before DOWN (2-step ~14s), fewest retries, most isolated."""
    wanted = set(wanted_shapes or ())
    skip = set(skip_ids or ())
    other_xy = [np.asarray(d["p"])[:2] for d in dets]

    def _key(d):
        xy = tuple(np.round(d["p"][:2], 2))
        tries = attempts.get((d["side"], xy), 0)
        # Top priority: a deduced or SIDE-classified part whose partner is ALREADY ready on the other side!
        matches_partner = 0 if (d.get("label") in wanted) else 1
        is_down = 1 if d["state"] == "down" else 0
        unknown_dir = 1 if (d["role"] == "socket" and d["state"] == "side" and not d["direction_known"]) else 0
        # Deprioritize heavily clipped BEV-edge detections (mostly off-screen -> inaccurate 6D center!)
        bad_clip = 1 if (d.get("clipped") and int((d.get("_blob") or {}).get("area", 9999)) < 1500) else 0
        clr = min(
            (float(np.linalg.norm(d["p"][:2] - p)) for p in other_xy if float(np.linalg.norm(d["p"][:2] - p)) > 1e-3),
            default=0.3,
        )
        return (bad_clip, int(d.get("flip_failures", 0)), tries, matches_partner, is_down, unknown_dir, -clr)

    return sorted([d for d in dets if not d["verified_up"] and d["id"] not in skip], key=_key)


def direct_peg_ready(det):
    """Inverted pegs already expose their base: do not flip them upright first.

    Asymmetric inverted parts may have a half-turn ambiguity; the insertion
    controller already has an observed rim-stall half-turn recovery.
    """
    if det.get("verified_up"):
        return True
    if det["state"] == "down":
        return det.get("label") in SHAPES
    return det["state"] == "side" and det.get("label") in SHAPES


def run_mission(ctrl):
    """Full 2-minute fast assembly mission."""
    wall_budget = float(os.environ.get("FAST_ASM_BUDGET_S", str(DEFAULT_WALL_BUDGET_S)))
    ctrl.log(f"Starting fast_assembly mission (wall budget={wall_budget:.1f}s)")

    # Pre-warm MultiViewIdentifier (fa_multiview.pt) AND Fast-FoundationStereo TRT engine
    # concurrently in background threads while calibrating (0.0s extra startup latency!).
    use_multiview = MULTIVIEW_MODEL_PATH.exists()
    use_stereo_trt = STEREO_TRT_ENGINE_PATH.exists()
    _cls_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    _cls_fut = _cls_pool.submit(MultiViewIdentifier, MULTIVIEW_MODEL_PATH) if use_multiview else _cls_pool.submit(ShapeClassifier)
    _st_fut = _cls_pool.submit(StereoDepthEngine, STEREO_TRT_ENGINE_PATH) if use_stereo_trt else None
    classifier = None
    mv_id = None
    stereo_engine = None
    try:                                           # rby1_stereo_precision: load FoundationPose while calibrating
        from . import fp_pose as _fp0
        if _fp0.ENABLED:
            import threading as _th
            _th.Thread(target=_fp0.start, daemon=True).start()
    except Exception:
        pass
    tracker = SceneTracker(update_interval_s=0.30)
    ctrl.tracker = tracker
    ctrl.stereo_engine = None
    assembled = []
    placed_shapes = set()  # Shapes whose socket is ALREADY in the bin (never re-scan/deduce as on-table!)
    used_slots = set()     # Exact (sx, sy) BIN_SLOTS already occupied (NEVER stack two pairs in the same slot!)
    attempts = {}
    pair_attempts = {}
    plan_blocked = {}  # shape -> (sd_xy, pd_xy, n_right, n_left) signature; auto-unblocks ONLY when layout changes!
    declutter_count = {"left": 0, "right": 0}
    declutter_recent_uids = {"left": [], "right": []}
    declutter_visited_xy = {"left": [], "right": []}
    last_declutter_side = "right"

    try:
        # (1) Fast ArUco calibration + work torso + BEV overview + start continuous 10-part HEAD + MultiView tracker
        bev_goals = run_fast_calibration(ctrl)
        cal_rep = getattr(ctrl, "calib_report", None)
        tracker.set_vis_event(
            wall_budget_s=float(wall_budget),
            calib_px=(round(float(cal_rep["after_px"]), 2) if cal_rep else None),
        )
        if use_multiview:
            mv_id = _cls_fut.result()
            tracker.mv_id = mv_id
            ctrl.log(f"MultiViewIdentifier READY ({MULTIVIEW_MODEL_PATH.name} on {mv_id.device})")
        else:
            classifier = _cls_fut.result()
        if _st_fut is not None:
            try:
                stereo_engine = _st_fut.result()
                if stereo_engine is not None and stereo_engine.available:
                    ctrl.stereo_engine = stereo_engine
                    ctrl.log(f"Fast-FoundationStereo TRT READY ({STEREO_TRT_ENGINE_PATH.name})")
            except Exception as exc:
                ctrl.log(f"WARNING: StereoDepthEngine unavailable ({exc!r}); continuing with stereo silhouette")
                stereo_engine = None
        _cls_pool.shutdown(wait=False)
        tracker.start(ctrl)
        if not bev_goals or len(bev_goals) < 2:
            ctrl.log("WARNING: BEV overview IK incomplete; continuing with available arms")

        cycle = 0
        while len(assembled) < 5:
            cycle += 1
            rem_wall = wall_budget - ctrl.wall_time()
            if rem_wall < MIN_TIME_FOR_FLIP_S:
                ctrl.log(f"Stopping before cycle {cycle}: only {rem_wall:.1f}s wall remaining")
                break

            remaining_shapes = [s for s in SHAPES if s not in assembled and s not in placed_shapes]
            if not remaining_shapes:
                ctrl.log("All 5 shapes placed in bin; mission complete!")
                break

            # (2) Two-view scene scan + UP ShapeCNN + Known-Shape CAD Prior + Persistent 5+5 SceneTracker
            ctrl.phase = f"cycle {cycle}: scan & classify"
            tracker.set_mission_state(phase=ctrl.phase, assembled=assembled, remaining=remaining_shapes)
            t_scan = time.perf_counter()
            obs = ctrl.settled_obs(timeout=0.35, vel_tol=0.03, min_frames=1)
            from .relpose_align import wait_render_stable
            obs, _, _ = wait_render_stable(ctrl, obs, cams=tuple(obs['rgb']), max_s=0.25)
            known_map = {
                "left": tracker.get_known_shapes_map("left", remaining_shapes),
                "right": tracker.get_known_shapes_map("right", remaining_shapes),
            }
            scene = scan_scene(
                obs, ctrl.bias, ctrl.camera_corrections, classifier, remaining_shapes,
                known_shapes=known_map, stereo_engine=stereo_engine,
            )
            trk_info = tracker.merge_bev_scan(
                scene, remaining_shapes, sim_t=float(obs["time"]),
                obs=obs, bias=ctrl.bias, cam_corr=ctrl.camera_corrections,
            )
            left_dets = scene["left"]
            right_dets = scene["right"]
            # ---- rby1_stereo_precision: FoundationPose TRT-FP16 refinement of every labelled table detection ----
            from . import fp_pose as _fp
            if os.environ.get("ASTRA_TABLE_FP", "0") == "1" and _fp.ENABLED and stereo_engine is not None and getattr(stereo_engine, "available", False):
                _t_fp = time.perf_counter()
                _n_ok = _n_all = 0
                for _side, _role, _dets in (("left", "socket", left_dets), ("right", "peg", right_dets)):
                    _rk = f"{_side}_r"
                    if _side not in obs.get("rgb", {}) or _rk not in obs.get("rgb", {}):
                        continue
                    _K = np.asarray(obs["K"][_side], dtype=np.float64)
                    _cam = np.asarray(scene["cams"][_side], dtype=np.float64)
                    _depth, _, _ = stereo_engine.infer_depth(obs["rgb"][_side], obs["rgb"][_rk], _K, STEREO_BASELINES[_side])
                    for _d in _dets:
                        if _d.get("label") in SHAPES:
                            _n_all += 1
                            _n_ok += bool(_fp.refine_det(_d, _role, _d["label"], obs["rgb"][_side], _depth, _K, _cam,
                                                         tag=f"scan{cycle}_{_d.get('track_uid', _d['id'])}"))
                ctrl.log(f"  FP-TRT16 scan refine: {_n_ok}/{_n_all} labelled parts refined in {(time.perf_counter()-_t_fp)*1e3:.0f}ms")
            mem_restored = trk_info["left"] + trk_info["right"]
            all_parts = {d["id"]: d for d in left_dets + right_dets}
            ctrl.audit("scan", bias=ctrl.bias, detections=[{k: d.get(k) for k in ("id", "track_uid", "role", "label", "state", "T", "cnn_prob", "side_oriented", "direction_known")}
                                          for d in left_dets + right_dets])

            up_socks = {d["label"]: d for d in left_dets if d["verified_up"] and d["label"] in remaining_shapes}
            # Direct-ready pegs:
            # - ANY verified UP peg
            # - ANY rotationally symmetric ('round' or 'square') peg in SIDE or DOWN (zero flip, zero pad-tip!)
            # - ANY asymmetric ('d_flat', 'keyed', 'dual') SIDE peg whose 0° vs 180° CAD silhouette is clearly resolved!
            up_pegs = {
                d["label"]: d for d in right_dets
                if direct_peg_ready(d)
                and d["label"] in remaining_shapes
            }
            def _tag(d):
                if d["label"] in remaining_shapes:
                    s = f"{d['label']}*" if d.get("deduced") else d["label"]
                    if d["state"] == "side" and d.get("side_oriented") and d["label"] not in ("round", "square"):
                        s += "!"
                    return s
                return "-"
            extra_h = trk_info["head_extra"]
            extra_str = f" | HEAD_EXTRA=L:{extra_h['left']},R:{extra_h['right']}" if (extra_h["left"] or extra_h["right"]) else ""
            ctrl.log(
                f"SCAN #{cycle} ({(time.perf_counter() - t_scan)*1e3:.0f}ms): "
                f"rem={remaining_shapes} | "
                f"L={[(d.get('track_uid', d['id']), d['state'], _tag(d)) for d in left_dets]} | "
                f"R={[(d.get('track_uid', d['id']), d['state'], _tag(d)) for d in right_dets]}"
                + (f" | TRK={mem_restored}" if mem_restored else "")
                + extra_str
            )

            # ---- rby1_stereo_precision: dump the first post-calibration scan and stop (FA_DUMP_SCAN=<file.npz>) ----
            _dump_path = os.environ.get("FA_DUMP_SCAN", "").strip()
            if _dump_path and cycle == 1:
                _arr = {"time": float(obs["time"]), "q_names": np.array(list(obs["q"].keys())),
                        "q": np.array(list(obs["q"].values()), float),
                        "bias_names": np.array(list(ctrl.bias.keys())), "bias": np.array(list(ctrl.bias.values()), float)}
                for _c, _img in obs["rgb"].items():
                    _arr[f"rgb_{_c}"] = np.asarray(_img)
                    _arr[f"K_{_c}"] = np.asarray(obs["K"][_c], float)
                for _c, _T in (scene.get("cams") or {}).items():
                    _arr[f"Tcam_obs_{_c}"] = np.asarray(_T, float)
                for _c, _T in (ctrl.camera_corrections or {}).items():
                    _arr[f"camcorr_{_c}"] = np.asarray(_T, float)
                _dets = []
                for _side in ("left", "right"):
                    for _d in scene[_side]:
                        _rec = {"side": _side}
                        for _k, _v in _d.items():
                            if isinstance(_v, (bool, int, float, str, np.bool_)) or _v is None:
                                _rec[_k] = _v.item() if isinstance(_v, np.generic) else _v
                            elif isinstance(_v, np.ndarray) and _v.size <= 16:
                                _rec[_k] = _v.tolist()
                            elif isinstance(_v, np.ndarray) and _v.dtype == bool and _v.ndim == 2:
                                _arr[f"mask_{_side}_{len(_dets)}"] = _v
                                _rec[_k] = f"mask_{_side}_{len(_dets)}"
                        _dets.append(_rec)
                import json as _json
                _arr["dets_json"] = _json.dumps(_dets, default=str)
                np.savez_compressed(_dump_path, **_arr)
                ctrl.log(f"FA_DUMP_SCAN: saved {len(_dets)} detections + stereo obs to {_dump_path}; stopping")
                break
            # General & efficient pair priority (reliability + speed + workspace-opening isolation!):
            #   Tier 0: Rotationally symmetric ('round'/'square') with direct DOWN/SIDE peg (0 flips, 0 pad-tip, ~20s!)
            #   Tier 1: Oriented asymmetric SIDE peg (0 flips, 0 pad-tip!)
            #   Tier 2: Rotationally symmetric UP+UP (1 pad-tip, immune to 180-deg ambiguity!)
            #   Tier 3: Asymmetric UP+UP ('d_flat'/'keyed'/'dual')
            # Within each tier, prefer MOST ISOLATED pairs first (opens table space for crowded neighbors!) + confidence.
            def _block_sig(s):
                return (
                    tuple(np.round(up_socks[s]["p"][:2], 2)),
                    tuple(np.round(up_pegs[s]["p"][:2], 2)),
                    len(right_dets),
                    len(left_dets),
                )

            matched = [
                s for s in remaining_shapes
                if s in up_socks and s in up_pegs
                and pair_attempts.get((s, up_pegs[s]["state"]), 0) < 2
                and plan_blocked.get(s) != _block_sig(s)
            ]
            l_xys = [np.asarray(d["p"])[:2] for d in left_dets]
            r_xys = [np.asarray(d["p"])[:2] for d in right_dets]

            _SHAPE_EASE = {"round": 0, "square": 1, "keyed": 2, "d_flat": 3, "dual": 4}

            def _pair_priority(s):
                sd, pd = up_socks[s], up_pegs[s]
                is_sym = s in ("round", "square")
                is_direct = pd["state"] in ("down", "side")
                if is_direct and is_sym:
                    tier = 0
                elif is_direct:
                    tier = 1
                elif is_sym:
                    tier = 2
                else:
                    tier = 3
                clr_s = min((float(np.linalg.norm(sd["p"][:2] - p)) for p in l_xys if float(np.linalg.norm(sd["p"][:2] - p)) > 1e-3), default=0.35)
                clr_p = min((float(np.linalg.norm(pd["p"][:2] - p)) for p in r_xys if float(np.linalg.norm(pd["p"][:2] - p)) > 1e-3), default=0.35)
                iso = min(clr_s, clr_p) + 0.35 * (clr_s + clr_p)
                iso_bucket = int(round(iso / 0.03))
                conf = float(sd.get("cnn_prob", 0.0)) + float(pd.get("cnn_prob", 0.0))
                return (tier, -iso_bucket, _SHAPE_EASE.get(s, 9), -conf)

            matched.sort(key=_pair_priority)

            # Instant R=1 shortcut: if only 1 shape remains and 1 UP socket + 1 peg are visible, assemble directly!
            shortcut_pair = None
            if not matched and len(remaining_shapes) == 1 and len(left_dets) == 1 and len(right_dets) == 1:
                s_last = remaining_shapes[0]
                sd, pd = left_dets[0], right_dets[0]
                if sd["state"] == "up" and pair_attempts.get((s_last, pd["state"]), 0) < 2 and s_last not in plan_blocked:
                    shortcut_pair = (s_last, sd, pd)

            # Try ALL candidate matched pairs in this cycle WITHOUT redundant full re-scans when pure planning is blocked!
            pair_queue = [(s, up_socks[s], up_pegs[s], False) for s in matched]
            if shortcut_pair is not None:
                pair_queue.append((*shortcut_pair, True))

            acted_on_pair = False
            if pair_queue and rem_wall >= MIN_TIME_FOR_PAIR_S:
                for shape, sd, pd, is_shortcut in pair_queue:
                    if is_shortcut:
                        ctrl.log(f"LAST-PAIR SHORTCUT: {shape} (L={sd['state']}, R={pd['state']}) -> assembling directly!")
                    else:
                        ctrl.log(
                            f"PAIR MATCHED: {shape} (sock={sd['state']} p={sd['cnn_prob']:.2f}(n={sd.get('obs_count', 1)}), "
                            f"peg={pd['state']} p={pd['cnn_prob']:.2f}(n={pd.get('obs_count', 1)})) -> assembling!"
                        )
                    q_before = dict(ctrl.latest()["q"])
                    slot_state = {"placed": False}
                    sock_uid = sd.get("track_uid")
                    peg_uid = pd.get("track_uid")
                    tracker.mark_held("left", sock_uid)
                    tracker.mark_held("right", peg_uid)
                    ok = assemble_and_deliver_pair(
                        ctrl, shape, sd, pd, all_parts,
                        slot_index=len(used_slots), slot_state=slot_state, used_slots=used_slots,
                    )
                    q_after = ctrl.latest()["q"]
                    moved = max((abs(q_after[k] - q_before[k]) for k in q_before if k in q_after), default=0.0) > 0.05
                    if ok:
                        assembled.append(shape)
                        slot_xy = slot_state.get("slot_xy", (0.655, 0.0))
                        used_slots.add((float(slot_xy[0]), float(slot_xy[1])))
                        tracker.mark_in_bin(sock_uid, peg_uid, shape, slot_xy, verified_flush=True, wall_s=ctrl.wall_time())
                        tracker.set_mission_state(phase=f"assembled {shape} ({len(assembled)}/5)", assembled=assembled)
                        plan_blocked.clear()
                        ctrl.log(f"PROGRESS: {len(assembled)}/5 assembled ({assembled}) | used_slots={sorted(used_slots)}")
                        _return_to_bev(ctrl, bev_goals)
                        acted_on_pair = True
                        break
                    elif moved:
                        if slot_state["placed"]:
                            placed_shapes.add(shape)
                            slot_xy = slot_state.get("slot_xy", (0.655, 0.0))
                            used_slots.add((float(slot_xy[0]), float(slot_xy[1])))
                            tracker.mark_in_bin(sock_uid, peg_uid, shape, slot_xy, verified_flush=False)
                        else:
                            tracker.mark_placed("left", sock_uid, T_new=sd["T"], state_new=sd["state"], shape=shape)
                            if "peg_landed_T" in slot_state or "peg_landed_xy" in slot_state:
                                T_pl = slot_state.get("peg_landed_T")
                                if T_pl is None:
                                    T_pl = np.asarray(pd["T"], dtype=np.float64).copy()
                                    T_pl[:2, 3] = np.asarray(slot_state["peg_landed_xy"], dtype=np.float64)
                                tracker.mark_placed(
                                    "right", peg_uid, T_new=T_pl,
                                    state_new=slot_state.get("peg_landed_state", "side"),
                                    shape=shape, side_oriented=(shape in ("round", "square")),
                                )
                            else:
                                tracker.mark_placed("right", peg_uid, T_new=pd["T"], state_new=pd["state"], shape=shape)
                        key_pa = (shape, pd["state"])
                        pair_attempts[key_pa] = pair_attempts.get(key_pa, 0) + 1
                        plan_blocked.clear()
                        ctrl.log(f"Pair {shape} attempt failed after motion (slot_placed={slot_state['placed']}); re-scanning scene")
                        _return_to_bev(ctrl, bev_goals)
                        acted_on_pair = True
                        break
                    else:
                        # Pure planning failure (arms never moved!) -> restore status & try next pair or flip with ZERO rescan!
                        tracker.mark_placed("left", sock_uid, shape=shape)
                        tracker.mark_placed("right", peg_uid, shape=shape)
                        plan_blocked[shape] = _block_sig(shape)
                        ctrl.log(f"Pair {shape} planning blocked on current layout; trying next option immediately")
            if acted_on_pair:
                continue

            # (3) No ready pair -> Plan non-UP flips (simultaneous dual-arm whenever possible!)
            ctrl.phase = f"cycle {cycle}: plan flips"
            t_plan = time.perf_counter()
            q_now = dict(ctrl.latest()["q"])

            # Only skip ready SIDE/DOWN pegs that are STILL eligible for direct assembly!
            # If a shape is plan_blocked OR exhausted its direct pair_attempts, allow flipping it to UP to unblock!
            ready_peg_ids = {
                d["id"] for s, d in up_pegs.items()
                if s not in plan_blocked and pair_attempts.get((s, d["state"]), 0) < 2
            }
            cand_pegs = _rank_non_up(right_dets, attempts, wanted_shapes=up_socks.keys(), skip_ids=ready_peg_ids)
            cand_socks = _rank_non_up(left_dets, attempts, wanted_shapes=up_pegs.keys())
            # Prepare the partner of a direct grasp before a pair that still
            # requires a peg tip/regrasp. Never turn a usable DOWN peg into UP.
            cand_socks.sort(key=lambda d: (
                0 if d.get("label") in up_pegs and up_pegs[d["label"]]["state"] in ("down", "side") else 1,
                0 if d.get("label") in up_pegs else 1,
                1 if d["state"] == "down" else 0,
            ))

            # Probabilistic expected match utility per side
            R = len(remaining_shapes)
            u_s, u_p = len(up_socks), len(up_pegs)
            p_match_peg = u_s / max(1, R - u_p)
            p_match_sock = u_p / max(1, R - u_s)

            # Plan best peg flip (right arm) AND best socket flip (left arm) IN PARALLEL!
            def _plan_side(side, cands):
                for d in cands:
                    steps = plan_flip_to_up(side, d, all_parts, q_now, ctrl.bias)
                    if steps is not None:
                        return steps, d
                return None, None

            tracker.set_paused(True)
            try:
                (right_steps, right_det), (left_steps, left_det) = ctrl.parallel(
                    lambda: _plan_side("right", cand_pegs),
                    lambda: _plan_side("left", cand_socks),
                )
            finally:
                tracker.set_paused(False)

            plan_ms = (time.perf_counter() - t_plan) * 1e3
            direct_partners = [d for d in cand_socks if d.get('label') in up_pegs
                               and up_pegs[d['label']]['state'] in ('down', 'side')]
            # Spending two flips on an unknown socket is poor value when a
            # known pair only needs space around its socket for one flip.
            selected_direct = left_det is not None and left_det.get('label') in {d['label'] for d in direct_partners}
            if direct_partners and not selected_direct and declutter_count['left'] < 1 and rem_wall > 55:
                if try_declutter_move(ctrl, 'left', direct_partners[:1], all_parts, q_now,
                                      declutter_recent_uids['left'], declutter_visited_xy['left']):
                    declutter_count['left'] += 1
                    plan_blocked.clear()
                    _return_to_bev(ctrl, bev_goals)
                    continue
            if left_steps is None and right_steps is None:
                if rem_wall >= MIN_TIME_FOR_FLIP_S + 10.0:
                    # Include blocked UP parts first if any matched pair was planning-blocked, then all other parts!
                    blk_l = [up_socks[s] for s in plan_blocked if s in up_socks]
                    blk_r = [up_pegs[s] for s in plan_blocked if s in up_pegs]
                    def _uniq_dets(seq):
                        seen, out_d = set(), []
                        for d in seq:
                            if d["id"] not in seen:
                                seen.add(d["id"])
                                out_d.append(d)
                        return out_d
                    c_left_d = _uniq_dets(blk_l + cand_socks + left_dets)
                    c_right_d = _uniq_dets(blk_r + cand_pegs + right_dets)
                    order_d = (
                        (("right", c_right_d), ("left", c_left_d))
                        if last_declutter_side == "left"
                        else (("left", c_left_d), ("right", c_right_d))
                    )
                    unpacked = False
                    for d_side, d_cands in order_d:
                        if d_cands and declutter_count[d_side] < 4:
                            if try_declutter_move(
                                ctrl, d_side, d_cands, all_parts, q_now,
                                declutter_recent_uids[d_side], declutter_visited_xy[d_side],
                            ):
                                declutter_count[d_side] += 1
                                last_declutter_side = d_side
                                unpacked = True
                                break
                    if unpacked:
                        plan_blocked.clear()
                        _return_to_bev(ctrl, bev_goals)
                        continue
                ctrl.log(f"No feasible flips found in {plan_ms:.0f}ms; stopping")
                break

            if left_steps is not None and right_steps is not None:
                simul = len(left_steps) == 1 and len(right_steps) == 1 and plans_arm_clear_simultaneous(q_now, left_steps, right_steps, ctrl.bias)
                if simul:
                    ctrl.log(
                        f"DUAL SIMULTANEOUS FLIP ({plan_ms:.0f}ms plan): "
                        f"L={left_det['id']}({left_det['state']}, {len(left_steps)}st) + "
                        f"R={right_det['id']}({right_det['state']}, {len(right_steps)}st)"
                    )
                    attempts[("left", tuple(np.round(left_det["p"][:2], 2)))] = (
                        attempts.get(("left", tuple(np.round(left_det["p"][:2], 2))), 0) + 1
                    )
                    attempts[("right", tuple(np.round(right_det["p"][:2], 2)))] = (
                        attempts.get(("right", tuple(np.round(right_det["p"][:2], 2))), 0) + 1
                    )
                    ok_l_f, ok_r_f = ctrl.parallel(
                        lambda: execute_flip_sequence(ctrl, left_steps, left_det, all_parts),
                        lambda: execute_flip_sequence(ctrl, right_steps, right_det, all_parts),
                    )
                    tracker.record_flip_result("left", left_det.get("track_uid"), bool(ok_l_f))
                    tracker.record_flip_result("right", right_det.get("track_uid"), bool(ok_r_f))
                    if ok_l_f:
                        tracker.mark_placed("left", left_det.get("track_uid"), T_new=left_steps[-1]["settled_part"], state_new=left_steps[-1]["goal_state"])
                    if ok_r_f:
                        tracker.mark_placed("right", right_det.get("track_uid"), T_new=right_steps[-1]["settled_part"], state_new=right_steps[-1]["goal_state"])
                else:
                    # Pick higher expected match probability side first
                    do_peg_first = (p_match_peg >= p_match_sock) and (u_s > 0 or u_p == 0)
                    chosen_side = "right" if do_peg_first else "left"
                    chosen_det = right_det if do_peg_first else left_det
                    chosen_steps = right_steps if do_peg_first else left_steps
                    ctrl.log(
                        f"SINGLE FLIP (arms conflict; p_peg={p_match_peg:.2f}, p_sock={p_match_sock:.2f}): "
                        f"{chosen_side} {chosen_det['id']}({chosen_det['state']}, {len(chosen_steps)}st)"
                    )
                    key = (chosen_side, tuple(np.round(chosen_det["p"][:2], 2)))
                    attempts[key] = attempts.get(key, 0) + 1
                    ok_f = execute_flip_sequence(ctrl, chosen_steps, chosen_det, all_parts)
                    tracker.record_flip_result(chosen_side, chosen_det.get("track_uid"), bool(ok_f))
                    if ok_f:
                        tracker.mark_placed(chosen_side, chosen_det.get("track_uid"), T_new=chosen_steps[-1]["settled_part"], state_new=chosen_steps[-1]["goal_state"])
            elif right_steps is not None:
                ctrl.log(
                    f"PEG FLIP ({plan_ms:.0f}ms plan): {right_det['id']}({right_det['state']}, {len(right_steps)}st)"
                )
                key = ("right", tuple(np.round(right_det["p"][:2], 2)))
                attempts[key] = attempts.get(key, 0) + 1
                ok_f = execute_flip_sequence(ctrl, right_steps, right_det, all_parts)
                tracker.record_flip_result("right", right_det.get("track_uid"), bool(ok_f))
                if ok_f:
                    tracker.mark_placed("right", right_det.get("track_uid"), T_new=right_steps[-1]["settled_part"], state_new=right_steps[-1]["goal_state"])
            else:
                ctrl.log(
                    f"SOCKET FLIP ({plan_ms:.0f}ms plan): {left_det['id']}({left_det['state']}, {len(left_steps)}st)"
                )
                key = ("left", tuple(np.round(left_det["p"][:2], 2)))
                attempts[key] = attempts.get(key, 0) + 1
                ok_f = execute_flip_sequence(ctrl, left_steps, left_det, all_parts)
                tracker.record_flip_result("left", left_det.get("track_uid"), bool(ok_f))
                if ok_f:
                    tracker.mark_placed("left", left_det.get("track_uid"), T_new=left_steps[-1]["settled_part"], state_new=left_steps[-1]["goal_state"])

            # (4) Return smoothly to dual BEV overview (plan_blocked auto-unblocks per-shape when layout signature changes!)
            _return_to_bev(ctrl, bev_goals)

        trk_s = tracker.summary()
        mv_str = f" | mv_id frames={mv_id.obs_frames} views={mv_id.obs_views_added}" if mv_id is not None else ""
        ctrl.log(
            f"MISSION COMPLETE: {len(assembled)}/5 pairs assembled ({assembled}) in {ctrl.wall_time():.2f}s wall / {ctrl.sim_time():.2f}s sim "
            f"| tracker bg={trk_s['bg_updates']} ({trk_s['bg_avg_ms']:.1f}ms/upd){mv_str}"
        )
    finally:
        tracker.stop()
        if stereo_engine is not None:
            stereo_engine.close()
        if mv_id is not None:
            mv_id.close()
        if classifier is not None:
            classifier.close()
