"""Parallel dual-arm pick/prepare, fast head-camera verification, mid-air insertion, and 5-slot bin delivery."""
import numpy as np
from scipy.spatial.transform import Rotation

from mating import load_catalog, peg_target_pose
from .collision import (
    config_hit, gripper_clear_3d, hand_clear_of_bin, hand_obbs_at_tcp, independent_pick_clearance,
    obb_hit, obb_min_z, part_obbs, path_hit,
)
from .config import (
    ARM_A, ARM_V, BIN_FLOOR, BIN_INTERIOR, BIN_SLOTS, BIN_TOP,
    FINGER_BOTTOM_IN_TCP, INSERT_A, INSERT_V, LOAD_A, LOAD_V,
    MATING_TWISTS, MAX_GRIP_GAP, PARK_ARM, PEG_BASE_H, PEG_D, PEG_W,
    READY_ARM, SOCK_D, SOCK_H, SOCK_W, STAGING_PADS, TABLE_Z, TORSO_A, TORSO_V,
)
from .flipping import execute_flip_step, plan_single_step_flip
from .kinematics import ARM, TCP, down_frame, finger_goal, grasp_frame, solve_ik_multi

_MATING_CATALOG = None


def _catalog():
    global _MATING_CATALOG
    if _MATING_CATALOG is None:
        _MATING_CATALOG = load_catalog(verify_assets=False)
    return _MATING_CATALOG


# ---------- 2. Peg Grasp Planner (Direct SIDE/DOWN insert-grasp, OR UP quick-pad-tip!) ----------

def plan_peg_insert_pick(T_peg, others_dict, q_now, bias, sock_T_tcp_part=None, sock_gap=0.066, shape=None, for_inbin=False, return_candidates=False):
    """Plan right-arm grasp of a SIDE, LEAN, or DOWN peg so fingers NEVER pass the z=21 mm shoulder!

    If `sock_T_tcp_part` and `shape` are provided, verifies zero gripper-vs-gripper OBB overlap
    at flush mating (`depth=30 mm`) BEFORE picking!
    """
    T = np.asarray(T_peg, dtype=np.float64)
    R, o = T[:3, :3], T[:3, 3]
    zp = R[:, 2]
    state = "down" if zp[2] < -0.8 else ("up" if zp[2] > 0.8 else "side")
    if state == "up":
        return [] if return_candidates else None

    others_boxes = [part_obbs(oT, orole) for oT, orole in others_dict.values()]
    q_ik_seed = {**q_now, **READY_ARM["right"]}
    candidates = []

    def _hands_clear_at_flush(T_tcp_p, peg_w):
        if sock_T_tcp_part is None or shape is None:
            return True
        cat = _catalog()
        T_l = np.linalg.inv(sock_T_tcp_part)
        l_boxes = hand_obbs_at_tcp(T_l, sock_gap)
        inv_p = np.linalg.inv(T_tcp_p)
        for rot in MATING_TWISTS[shape]:
            Tp_fl = peg_target_pose(np.eye(4), shape, insertion_depth_m=0.030, twist_rad=rot, catalog=cat)
            r_boxes = hand_obbs_at_tcp(Tp_fl @ inv_p, peg_w)
            if not any(obb_hit(a, b, 0.003) for a in l_boxes for b in r_boxes):
                return True
        return False

    if state == "down":
        # Standing on pin: base sits at z = 30..51 mm above table -> grip upper 16.5 mm of 21 mm base
        # so fingertips stop 4.5 mm short of the z=21 mm shoulder (zero rim-clip in bin socket!)
        z_grip = TABLE_Z + 0.051 - 0.001
        for ax, width in ((1, PEG_D), (0, PEG_W)):
            axis = R[:, ax]
            yaw0 = float(np.arctan2(axis[1], axis[0]))
            for yaw in (yaw0, yaw0 + np.pi):
                # ALWAYS prefer dead-vertical tilt=0.0 on flat DOWN pegs so parallel jaws stay 100% flush with
                # the flat base (never snap/cock the peg 20 deg crooked inside the gripper!).
                for tilt in (0.0, 0.14, -0.14, 0.24, -0.24):
                    G = grasp_frame([o[0], o[1], z_grip], yaw, tilt)
                    # Wide jaw opening (+30 mm = ±15 mm capture!) whenever clear -> mechanical self-centering!
                    gap_open = None
                    for cand_gap in (min(MAX_GRIP_GAP, width + 0.030), min(MAX_GRIP_GAP, width + 0.022), min(MAX_GRIP_GAP, width + 0.018)):
                        if gripper_clear_3d(G, cand_gap, others_boxes, table_margin=0.002, part_margin=0.002):
                            gap_open = cand_gap
                            break
                    if gap_open is None:
                        continue
                    enc_g = solve_ik_multi(
                        "right", G, q_ik_seed, bias, restarts=4,
                        accept_fn=lambda e: config_hit({**q_now, **e}, bias, sides=("right",), parts=others_dict, check_self=True) is None,
                    )
                    if enc_g is None:
                        continue
                    q_g = {**q_now, **enc_g}
                    pre = G.copy(); pre[:3, 3] += G[:3, 2] * 0.095
                    hov = G.copy(); hov[:3, 3] += G[:3, 2] * 0.040
                    enc_h = solve_ik_multi("right", hov, q_g, bias, restarts=0)
                    enc_p = solve_ik_multi("right", pre, {**q_g, **(enc_h or {})}, bias, restarts=0)
                    lift = None
                    enc_l = None
                    for dz_l in (0.130, 0.105, 0.085):
                        cand_l = G.copy(); cand_l[2, 3] += dz_l
                        sol_l = solve_ik_multi("right", cand_l, q_g, bias, restarts=0)
                        if sol_l is not None:
                            lift, enc_l = cand_l, sol_l
                            break
                    if enc_h is None or enc_p is None or enc_l is None:
                        continue
                    # Strongly prefer dead-vertical 0 deg grasp on flat DOWN pegs
                    cost = width + 0.25 * abs(tilt)
                    candidates.append({
                        "cost": cost, "side": "right", "width": width,
                        "gap_open": gap_open, "gap_closed": max(0.0, width - 0.034),
                        "frames": {"pre": pre, "hover": hov, "grasp": G, "lift": lift},
                        "goals": {"pre": enc_p, "hover": enc_h, "grasp": enc_g, "lift": enc_l},
                        "T_tcp_part": np.linalg.inv(G) @ T,
                    })
    else:
        # SIDE peg: pin is horizontal -> grip base across horizontal non-Z axis,
        # centred at z_peg = -0.001 m so 32 mm wide fingers stay strictly in [-17, +15] mm (6 mm short of shoulder!).
        for ax, width in ((1, PEG_D), (0, PEG_W)):
            axis = R[:, ax]
            if abs(axis[2]) > 0.3:
                continue
            yaw0 = float(np.arctan2(axis[1], axis[0]))
            other_h = PEG_W if ax == 1 else PEG_D
            is_lean = bool(zp[2] < -0.20)
            if for_inbin:
                # Unified exact OBB-clamped behind-the-base grasp for BOTH 90-deg SIDE AND 110-138 deg LEAN pegs!
                # - For LEAN (110-138 deg), cap tilt at 0.75 rad (~43 deg -> ~15-22 deg wrist tilt so BOTH slot 0 & slot 1
                #   remain reachable!) while clamping the inner flat-pad core (sy in +/-0.5) at z_cap=19.8mm
                #   so flat pads grip 16.7-18.0mm of the 21mm base instead of pinching the beveled back edge!
                # - For flat 90-deg SIDE, steep 37-72 deg behind-the-base grasp aligns wrist with -zp for upright insert!
                tilts = (
                    (0.72, -0.72, 0.65, -0.65, 0.55, -0.55, 0.40, -0.40)
                    if is_lean
                    else (0.95, -0.95, 0.85, -0.85, 0.65, -0.65, 0.40, -0.40, 0.22, -0.22, 0.0)
                )
                z_grip = max(TABLE_Z + other_h - 0.015, TABLE_Z + 0.004 - FINGER_BOTTOM_IN_TCP)
                want_xy = (o - zp * 0.001)[:2]
            elif is_lean:
                g_pt = o + zp * 0.005
                z_grip = max(g_pt[2] + 0.001, TABLE_Z + 0.005 - FINGER_BOTTOM_IN_TCP)
                want_xy = g_pt[:2]
                tilts = (0.40, -0.40, 0.22, -0.22, 0.0)
            else:
                z_grip = max(TABLE_Z + other_h - 0.015, TABLE_Z + 0.004 - FINGER_BOTTOM_IN_TCP)
                want_xy = (o - zp * 0.001)[:2]
                tilts = (0.40, -0.40, 0.22, -0.22, 0.0)
            for yaw in (yaw0, yaw0 + np.pi):
                for tilt in tilts:
                    if for_inbin and (is_lean or abs(tilt) >= 0.60):
                        G = grasp_frame([0.0, 0.0, 0.0], yaw, tilt)
                        back_dot = float(G[:3, 2] @ zp)
                        if back_dot > -0.55:
                            continue
                        G0 = G.copy(); G0[:3, 3] = o
                        sy_pts = (-0.5, 0.5) if is_lean else (-1, 1)
                        mz0 = max(
                            float((ob[0] + ob[1] @ np.array([sx * ob[2][0], sy * ob[2][1], sz * ob[2][2]]) - o) @ zp)
                            for ob in hand_obbs_at_tcp(G0, width)[:2]
                            for sx in (-1, 1) for sy in sy_pts for sz in (-1, 1)
                        )
                        z_cap = 0.0198 if is_lean else 0.0175
                        G[:3, 3] = o + zp * (z_cap - mz0)
                    else:
                        G = grasp_frame([want_xy[0], want_xy[1], z_grip], yaw, tilt)
                        back_dot = float(G[:3, 2] @ zp)
                        if is_lean and back_dot > -0.35:
                            continue
                        if (not is_lean) and tilt != 0.0 and back_dot > 0.15:
                            continue
                    # Wide jaw opening (+30 mm = ±15 mm capture!) whenever clear -> mechanical self-centering!
                    gap_open = None
                    for cand_gap in (min(MAX_GRIP_GAP, width + 0.030), min(MAX_GRIP_GAP, width + 0.022), min(MAX_GRIP_GAP, width + 0.018)):
                        if gripper_clear_3d(G, cand_gap, others_boxes, table_margin=0.002, part_margin=0.002):
                            gap_open = cand_gap
                            break
                    if gap_open is None:
                        continue
                    T_tcp_p = np.linalg.inv(G) @ T
                    if not _hands_clear_at_flush(T_tcp_p, width):
                        continue
                    enc_g = solve_ik_multi(
                        "right", G, q_ik_seed, bias, restarts=4,
                        accept_fn=lambda e: config_hit({**q_now, **e}, bias, sides=("right",), parts=others_dict, check_self=True) is None,
                    )
                    if enc_g is None:
                        continue
                    q_g = {**q_now, **enc_g}
                    pre = G.copy(); pre[:3, 3] += G[:3, 2] * 0.095
                    hov = G.copy(); hov[:3, 3] += G[:3, 2] * 0.040
                    enc_h = solve_ik_multi("right", hov, q_g, bias, restarts=0)
                    enc_p = solve_ik_multi("right", pre, {**q_g, **(enc_h or {})}, bias, restarts=0)
                    lift = None
                    enc_l = None
                    for dz_l in (0.130, 0.105, 0.085):
                        cand_l = G.copy(); cand_l[2, 3] += dz_l
                        sol_l = solve_ik_multi("right", cand_l, q_g, bias, restarts=0)
                        if sol_l is not None:
                            lift, enc_l = cand_l, sol_l
                            break
                    if enc_h is None or enc_p is None or enc_l is None:
                        continue
                    # Strongly reward negative back_dot (wrist aligned behind flat base -> upright vertical in-bin insert!)
                    cost = width + 0.14 * back_dot
                    candidates.append({
                        "cost": cost, "side": "right", "width": width,
                        "gap_open": gap_open, "gap_closed": max(0.0, width - 0.034),
                        "frames": {"pre": pre, "hover": hov, "grasp": G, "lift": lift},
                        "goals": {"pre": enc_p, "hover": enc_h, "grasp": enc_g, "lift": enc_l},
                        "T_tcp_part": np.linalg.inv(G) @ T,
                    })
    from .grasp_library import contact_quality
    for candidate in candidates:
        candidate['contact'] = contact_quality(candidate['T_tcp_part'])
    candidates = [p for p in candidates if p['contact']['area_mm2'] >= 250.
                  and p['contact']['face_angle_deg'] <= 8.]
    candidates.sort(key=lambda p: p['cost'])
    if return_candidates:
        return candidates
    return candidates[0] if candidates else None


def plan_up_peg_tip_to_pad(det, all_parts, q_now, bias, prefer_axis=0, want_up_local=None):
    """Plan quick UP -> SIDE tip of a known UP peg onto an empty right staging pad (or open center-table spot!).

    Defaults to `prefer_axis=0` (rotates around X -> lands stably on its wide 72 mm `lean±y` edge instead of the
    narrow tip-prone 54 mm `lean±x` edge!), falling back to `ax=1` only if needed.
    """
    T = np.asarray(det["T"], dtype=np.float64)
    R, o = T[:3, :3], T[:3, 3]
    tid = det["id"]
    others_dict = {pid: (d["T"], d["role"]) for pid, d in all_parts.items() if pid != tid}
    others_boxes = [part_obbs(T, "peg")] + [part_obbs(oT, orole) for oT, orole in others_dict.values()]

    from .flipping import _best_free_spots, _clear_of_others, _in_table, _pick_rotate_candidates, predict_settled
    from .kinematics import solve_chain

    ik_cache = {}
    ax_order = ((0, PEG_W), (1, PEG_D)) if prefer_axis == 0 else ((1, PEG_D), (0, PEG_W))
    free_spots = _best_free_spots(T, "peg", others_dict, n=4)
    other_xy_p = [np.asarray(oT)[:2, 3] for oT, _ in others_dict.values()]
    clear_pads = [
        sp for sp in STAGING_PADS["right"]
        if all(float(np.linalg.norm(sp - q)) >= 0.095 for q in other_xy_p)
    ]
    center_fallbacks = [
        np.array(xy, dtype=np.float64)
        for xy in ((0.50, -0.04), (0.46, -0.02), (0.53, 0.02), (0.47, 0.05))
        if all(float(np.linalg.norm(np.array(xy) - q)) >= 0.088 for q in other_xy_p)
    ]
    # Try unoccupied right staging pads -> right free spots -> open center-table spots (never deadlock on a full right table!)
    spots = clear_pads[:2] + free_spots + center_fallbacks + clear_pads[2:]
    import time as _time
    t_deadline = _time.perf_counter() + 5.5
    want_vec = np.asarray(want_up_local, dtype=np.float64) if want_up_local is not None else None
    # Seed IK from elbow-out READY_ARM["right"] (never BEV straight-arm singularity!)
    q_ik_seed = {**q_now, **READY_ARM["right"]}
    # Prefer landing with pin pointing forward/right (+X/-Y) so flat base back (-zp) faces the robot shoulder!
    # Cap pass 1 at 1.6s so pass 2 ALWAYS has plenty of budget even under high host CPU load!
    t_pass1_end = _time.perf_counter() + 1.6
    back_passes = (True, False) if want_vec is None else (False,)
    for require_back_to_robot in back_passes:
        pass_deadline = min(t_deadline, t_pass1_end) if require_back_to_robot else t_deadline
        pass_spots = spots
        pass_abort = False
        for pad in pass_spots:
            if pass_abort:
                break
            for dz, max_b0 in ((0.009, 46.0), (0.006, 38.0)):
                if pass_abort:
                    break
                g_xyz = np.array([o[0], o[1], TABLE_Z + dz - FINGER_BOTTOM_IN_TCP])
                for ax, width in ax_order:
                    if pass_abort:
                        break
                    for sgn in (1.0, -1.0):
                        if pass_abort:
                            break
                        if want_vec is not None:
                            local_up = np.array([-sgn, 0.0, 0.0]) if ax == 1 else np.array([0.0, sgn, 0.0])
                            if float(local_up @ want_vec) < 0.7:
                                continue
                        k = sgn * R[:, ax]
                        tried_here = 0
                        for tr_h in (0.165, 0.125, 0.105):
                            for cand in _pick_rotate_candidates(
                                T, "peg", k, np.deg2rad(82.0), g_xyz, width, pad, others_boxes,
                                clearance=0.012, transport=tr_h, max_pitch_deg=82.0, side="right", prefer_vertical=False,
                            ):
                                if _time.perf_counter() > pass_deadline:
                                    if not require_back_to_robot:
                                        return None
                                    pass_abort = True
                                    break
                                if abs(cand["beta0_deg"]) > max_b0:
                                    continue
                                settled = predict_settled(cand["final_part"], "peg", "side")
                                if require_back_to_robot and float(settled[0, 2] - settled[1, 2]) < 0.25:
                                    continue
                                if not _in_table(settled, "peg", margin=0.020):
                                    continue
                                clr_m = 0.022 if require_back_to_robot else 0.014
                                if not _clear_of_others(settled, "peg", others_dict, margin=clr_m):
                                    continue
                                tried_here += 1
                                if tried_here > 10:
                                    break
                                goals, yaw = solve_chain("right", cand["frames"], q_ik_seed, bias, (0.0, np.pi), cache=ik_cache, restarts=2)
                                if goals is None:
                                    continue
                                i_app = cand["kinds"].index("approach")
                                i_ret = cand["kinds"].index("retreat")
                                parts_map = {pid: (d["T"], d["role"]) for pid, d in all_parts.items()}
                                q_reach = {**q_now, **finger_goal("right", cand["gap_open"], bias)}
                                why = path_hit(q_reach, goals[: i_app + 1], bias, sides=("right",), parts=parts_map,
                                               ignore_target={"right": tid}, step=0.08, skip_first=True)
                                if why is not None:
                                    continue
                                Rz = Rotation.from_euler("z", yaw).as_matrix()
                                G_yaw = cand["frames"][i_app].copy()
                                G_yaw[:3, :3] = G_yaw[:3, :3] @ Rz
                                rel = np.linalg.inv(G_yaw) @ T
                                q_grasp = {**q_now, **goals[i_app], **finger_goal("right", width, bias)}
                                why = path_hit(q_grasp, goals[i_app + 1 : i_ret], bias, sides=("right",),
                                               parts=others_dict, held={"right": (tid, "peg", rel)},
                                               step=0.08, skip_first=True)
                                if why is not None:
                                    continue
                                cand.update(
                                    side="right", role="peg", target_id=tid, goal_state="side",
                                    goals=goals, yaw=yaw, settled_part=settled,
                                )
                                return cand
                            if pass_abort or tried_here > 10:
                                break
    return None


def observe_staging_pad_part(ctrl, side, role, prior_T, shape=None, max_dist=0.135):
    """Take a 1-frame closed-loop wrist-camera BEV snapshot above the staging pad (~1.0s)
    to measure the EXACT real post-tip 6D pose (<1.5 mm!) while preserving known half_turn!
    For pegs, also tests the exact CAD leaning (shoulder+pin) resting poses for `shape`!
    """
    import cv2
    from .calibration import TOP_DOWN, observed_camera
    from .kinematics import MOUNTS
    from .perception import color_mask, fit_blob_6d, peg_lean_rests, segment_blobs

    prior_T = np.asarray(prior_T, dtype=np.float64)
    prior_R = prior_T[:3, :3]
    pad_xy = prior_T[:2, 3]
    if role == "socket":
        pad_xy = (prior_T[:3, 3] + prior_R @ np.array([0.0, 0.0, 0.5 * SOCK_H]))[:2]

    # Move wrist camera directly over staging pad (34 cm height -> full ±145mm unclipped FOV even if part rolls 40mm!)
    cam_to_tcp = np.linalg.inv(MOUNTS[side]) @ TCP
    q_now = ctrl.latest()["q"]
    g_cam = None
    for h in (0.34, 0.30, 0.26):
        for roll in (90.0, 270.0, 0.0, 180.0):
            C = np.eye(4)
            C[:3, :3] = TOP_DOWN @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
            C[:3, 3] = [float(pad_xy[0]), float(pad_xy[1]), TABLE_Z + h]
            g_cam = solve_ik_multi(side, C @ cam_to_tcp, q_now, ctrl.bias, restarts=3)
            if g_cam is not None:
                break
        if g_cam is not None:
            break
    if g_cam is None:
        return prior_T, ("side" if abs(prior_R[2, 2]) < 0.8 else ("up" if prior_R[2, 2] > 0 else "down"))

    # For pegs, capture an unoccluded oblique HEAD frame BEFORE moving the wrist over the pad!
    # The 30 mm base-height parallax in HEAD cleanly separates UP vs DOWN on low-edge shapes like 'round'
    # (prevents calling a bounced-back UP round peg 'DOWN' and picking it upside-down!).
    head_data = None
    if role == "peg":
        try:
            obs_pre = ctrl.latest()
            if obs_pre is not None and "rgb" in obs_pre and "head" in obs_pre["rgb"] and "head" in obs_pre["K"]:
                from .kinematics import project as _proj
                from .tracker import robot_occlusion_mask as _arm_occ
                h_rgb = obs_pre["rgb"]["head"]
                K_h = np.asarray(obs_pre["K"]["head"], dtype=np.float64)
                cam_h, _ = observed_camera("head", obs_pre, ctrl.bias, ctrl.camera_corrections)
                Hh, Wh = h_rgb.shape[:2]
                uv_p, z_p = _proj(K_h, cam_h, np.array([[float(pad_xy[0]), float(pad_xy[1]), TABLE_Z + 0.025]]))
                u0, v0 = int(round(uv_p[0, 0])), int(round(uv_p[0, 1]))
                if z_p[0] > 0.05 and 10 <= u0 < Wh - 10 and 10 <= v0 < Hh - 10:
                    occ_h = _arm_occ(obs_pre["q"], ctrl.bias, K_h, cam_h, Hh, Wh, dilate_px=5)
                    if occ_h[v0, u0] == 0:
                        h_bounds = (float(pad_xy[0]) - 0.16, float(pad_xy[0]) + 0.16, float(pad_xy[1]) - 0.16, float(pad_xy[1]) + 0.16)
                        h_mask = color_mask(h_rgb, "peg", K_h, cam_h, bounds=h_bounds)
                        h_mask[occ_h > 0] = 0
                        if int(np.count_nonzero(h_mask)) >= 80:
                            h_edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(h_rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0.0), 20, 60)
                            head_data = (h_mask, h_edges, K_h, cam_h)
        except Exception:
            head_data = None

    ctrl.follow([g_cam], v=ARM_V, a=ARM_A, min_time=0.22)
    obs = ctrl.settled_obs(timeout=0.30, vel_tol=0.04, min_frames=1)
    from .relpose_align import wait_render_stable
    obs, _, _ = wait_render_stable(ctrl, obs, cams=(side, side+'_r'), max_s=0.25)
    cam, _ = observed_camera(side, obs, ctrl.bias, ctrl.camera_corrections)
    rgb = obs["rgb"][side]
    K = np.asarray(obs["K"][side], dtype=np.float64)
    bounds = (float(pad_xy[0]) - 0.145, float(pad_xy[0]) + 0.145, float(pad_xy[1]) - 0.145, float(pad_xy[1]) + 0.145)
    mask = color_mask(rgb, role, K, cam, bounds=bounds)
    blobs = segment_blobs(mask, min_area=180)
    if not blobs:
        ctrl.log(f"  pad-view {side}: no blob seen near {np.round(pad_xy, 3).tolist()}; aborting pick")
        return None, "missing"

    # Build exact per-face CAD leaning resting hypotheses for pegs (110-138 deg shoulder+pin resting pose!)
    extra_rests = peg_lean_rests(shape) if role == "peg" else None

    # Build stereo right-eye wrist data (50mm baseline -> 9 px UP vs DOWN disparity!) when available
    stereo_data = None
    rk = f"{side}_r"
    if rk in obs.get("rgb", {}) and rk in obs.get("K", {}):
        s_rgb = obs["rgb"][rk]
        s_K = np.asarray(obs["K"][rk], dtype=np.float64)
        s_cam, _ = observed_camera(rk, obs, ctrl.bias, ctrl.camera_corrections)
        s_mask = color_mask(s_rgb, role, s_K, s_cam, bounds=bounds)
        s_edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(s_rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0.0), 20, 60)
        stereo_data = (s_mask, s_edges, s_K, s_cam)

    # 3ms Multi-View CNN (fa_multiview.pt) orientation & state check on the staging pad (STEREO WRIST + HEAD)!
    # Directly feeds authoritative forced_state (100% vs 68% 6DoF) & facing_prior (0% flip vs 11-28% 6DoF)!
    mv_forced_st = None
    mv_facing = None
    try:
        trk = getattr(ctrl, "tracker", None)
        mv_id = getattr(trk, "mv_id", None) if trk is not None else None
        if mv_id is not None and role == "peg":
            c_pad = np.array([float(pad_xy[0]), float(pad_xy[1]), TABLE_Z + 0.0255], dtype=np.float64)
            mv_rgb = {side: rgb}
            mv_K = {side: K}
            mv_T = {side: cam}
            if stereo_data is not None:
                mv_rgb[rk] = obs["rgb"][rk]
                mv_K[rk] = stereo_data[2]
                mv_T[rk] = stereo_data[3]
            if head_data is not None and "head" in obs.get("rgb", {}) and "head" in obs.get("K", {}):
                _, _, K_h_pad, cam_h_pad = head_data
                mv_rgb["head"] = obs["rgb"]["head"]
                mv_K["head"] = K_h_pad
                mv_T["head"] = cam_h_pad
                if "head_r" in obs.get("rgb", {}) and "head_r" in obs.get("K", {}):
                    cam_hr, _ = observed_camera("head_r", obs, ctrl.bias, ctrl.camera_corrections)
                    mv_rgb["head_r"] = obs["rgb"]["head_r"]
                    mv_K["head_r"] = np.asarray(obs["K"]["head_r"], dtype=np.float64)
                    mv_T["head_r"] = cam_hr
            pr_mv = mv_id.predict_once(role, c_pad, mv_rgb, mv_K, mv_T)
            if pr_mv is not None and pr_mv["vis"] >= 0.25:
                mv_facing = pr_mv["facing"]
                # Only hard-lock 'down' when CNN facing is near-vertical (fz < -0.92); otherwise pass
                # soft facing_prior so steep lean pegs (dual at 138 deg, fz=-0.74) still test lean+x/y!
                if pr_mv["state"] == "down" and float(mv_facing[2]) > -0.92:
                    mv_forced_st = None
                else:
                    mv_forced_st = pr_mv["state"]
    except Exception:
        mv_forced_st = None
        mv_facing = None

    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0.0), 20, 60)
    # Pick the detected blob CLOSEST to pad_xy (never a pickup-zone neighbor!)
    det = None
    best_dist = 1e9
    for b in blobs[:3]:
        cand_det = fit_blob_6d(
            b, role, edges, K, cam, head_data=head_data, extra_rests=extra_rests, shape=shape,
            prior_R=(prior_R if role == "peg" else None),
            forced_state=(mv_forced_st if role != 'peg' else None), facing_prior=mv_facing,
            stereo_data=stereo_data, keep_hypotheses=(role == 'peg'),
        )
        if cand_det is None or cand_det["iou"] < 0.60:
            continue
        c_xy = (cand_det["p"] + cand_det["R"] @ np.array([0.0, 0.0, 0.5 * SOCK_H]))[:2] if role == "socket" else cand_det["p"][:2]
        dist_p = float(np.linalg.norm(c_xy - pad_xy))
        if dist_p < best_dist:
            best_dist = dist_p
            det = cand_det
    if det is None or best_dist > float(max_dist):
        ctrl.log(f"  pad-view {side}: no valid part within {max_dist*1e3:.0f}mm of {np.round(pad_xy, 3).tolist()} (best={best_dist*1e3:.0f}mm); aborting")
        return None, "missing"

    # Refine staging-pad / bin-slot pose with Fast-FoundationStereo TRT dense 3D point-cloud CAD-ICP (~15ms)!
    st_eng = getattr(ctrl, "stereo_engine", None)
    if st_eng is not None and getattr(st_eng, "available", False) and stereo_data is not None:
        try:
            from .config import STEREO_BASELINES
            from .stereo_depth import refine_table_det_with_stereo_depth
            d_pad, _, _ = st_eng.infer_depth(rgb, obs["rgb"][rk], K, STEREO_BASELINES[side])
            if d_pad is not None:
                from .pose_validation import validate_pad_rest
                if validate_pad_rest(det, d_pad, K, cam, shape):
                    ctrl.log(f"  pad-depth: selected {det['rest']} (surface RMSE {det['rest_depth_rmse_mm']:.1f}mm)")
                refine_table_det_with_stereo_depth(det, d_pad, K, cam, shape=shape)
                from . import fp_pose as _fp
                import os
                if _fp.ENABLED and os.environ.get('ASTRA_TABLE_FP', '0') == '1' and _fp.refine_det(det, role, shape, rgb, d_pad, K, cam, tag=f"pad_{side}_{shape}"):
                    det["state"] = "up" if det["R"][2, 2] > 0.9 else ("down" if det["R"][2, 2] < -0.9 else "side")
        except Exception:
            pass

    R_obs, p_obs = det["R"], det["p"]
    state_obs = det["state"]
    # Snap silhouette-symmetric axes of R_obs to exact quadrant & half_turn of prior_R!
    if role == "socket":
        c_obs = p_obs + R_obs @ np.array([0.0, 0.0, 0.5 * SOCK_H])
        syms = (
            np.diag([1.0, 1.0, 1.0]),
            np.diag([-1.0, -1.0, 1.0]),
            np.diag([1.0, -1.0, -1.0]),
            np.diag([-1.0, 1.0, -1.0]),
        )
        best_R = max((R_obs @ S for S in syms), key=lambda Rc: float(np.trace(Rc.T @ prior_R)))
        p_out = c_obs - best_R @ np.array([0.0, 0.0, 0.5 * SOCK_H])
    else:
        # Peg: +Z_peg (pin) is visually unambiguous from fit_blob_6d.
        # For asymmetric shapes (d_flat, keyed, dual), ONLY override 0° vs 180° from live overhead silhouette
        # when the peg lies flat 90° SIDE (|Rz| < 0.25, pin visible beside base!), using a symmetric 9-point grid
        # on BOTH 0° and 180°. For LEAN/DOWN pegs (Rz <= -0.25), the base hides the pin from overhead, so ALWAYS
        # preserve the exact 0° vs 180° orientation already tracked by prior_R from the UP state!
        best_R = None
        vis_resolved = False
        if shape in ("d_flat", "keyed", "dual") and det["iou"] >= 0.84 and abs(float(R_obs[2, 2])) < 0.25:
            from .perception import _iou, _render_part_mask, load_mesh
            _, hull_s = load_mesh(f"{shape}_peg")
            R_fl = R_obs @ np.diag([-1.0, -1.0, 1.0])
            p_fl = p_obs.copy()
            p_fl[2] = TABLE_Z - float((hull_s @ R_fl.T)[:, 2].min())
            bx, by, bw, bh = det["bbox_xywh"]
            H_img, W_img = mask.shape
            box_c = (max(0, bx - 6), max(0, by - 6), min(W_img, bx + bw + 6), min(H_img, by + bh + 6))
            tgt_c = mask[box_c[1]:box_c[3], box_c[0]:box_c[2]]
            shifts = (-0.004, 0.0, 0.004)
            iou_0 = max(
                _iou(_render_part_mask("peg", p_obs + [dx, dy, 0.0], R_obs, K, cam, box_c, 1.0, shape=shape), tgt_c)
                for dx in shifts for dy in shifts
            )
            iou_180 = max(
                _iou(_render_part_mask("peg", p_fl + [dx, dy, 0.0], R_fl, K, cam, box_c, 1.0, shape=shape), tgt_c)
                for dx in shifts for dy in shifts
            )
            if iou_0 - iou_180 >= 0.025:
                best_R = R_obs.copy()
                vis_resolved = True
            elif iou_180 - iou_0 >= 0.025:
                best_R = R_fl.copy()
                vis_resolved = True
        if best_R is None:
            syms = (np.diag([1.0, 1.0, 1.0]), np.diag([-1.0, -1.0, 1.0]))
            best_R = max((R_obs @ S for S in syms), key=lambda Rc: float(np.trace(Rc.T @ prior_R)))
        p_out = p_obs.copy()

    T_out = np.eye(4, dtype=np.float64)
    T_out[:3, :3] = best_R
    T_out[:3, 3] = p_out
    ctrl.audit('pad_pose', shape=shape, side=side, role=role, T_part=T_out,
               rest=det['rest'], forced_state=mv_forced_st, facing=mv_facing, iou=det['iou'])
    shift_mm = float(np.linalg.norm(p_out[:2] - prior_T[:2, 3])) * 1e3
    if role == "peg" and shape in ("d_flat", "keyed", "dual") and not vis_resolved:
        if shift_mm > 55.0 or (state_obs == "down" and shift_mm > 35.0):
            ctrl.log(
                f"  pad-view {side}: tumbled asymmetric peg ({shape}, state={state_obs}, shift={shift_mm:.1f}mm, "
                f"Rz={best_R[2,2]:+.2f}, 0/180 uncertain) -> aborting blind retry"
            )
            return None, "tumbled"
    fl_tag = " [3D-lean-flip!]" if det.get("stereo_lean_flipped") else ""
    ctrl.log(
        f"  pad-view {side}: observed {state_obs} ({det['rest']}, Rz={best_R[2,2]:+.2f}, "
        f"iou={det['iou']:.2f}, shift={shift_mm:.1f}mm){fl_tag}"
    )
    return T_out, state_obs


def _snap_grasp_to_jaws(T_tcp_part):
    """Apply parallel-jaw mechanical self-centering constraint in TCP frame:
    when flat parallel jaws firmly clamp two opposite faces of a rectangular part,
    the part's closing-axis center sits at x_tcp = 0.0 and its clamped face normal
    is strictly parallel to ±X_tcp (eliminates 100% of closing-axis RGB pose error!).
    """
    T = np.asarray(T_tcp_part, dtype=np.float64).copy()
    R, p = T[:3, :3], T[:3, 3]
    ax = 0 if abs(float(R[0, 0])) >= abs(float(R[0, 1])) else 1
    if abs(float(R[0, ax])) < 0.94 or abs(float(p[0])) > 0.012:
        return T
    sgn = 1.0 if float(R[0, ax]) >= 0.0 else -1.0
    other = 1 - ax
    v_oth = R[:, other].copy()
    v_oth[0] = 0.0
    n_oth = float(np.linalg.norm(v_oth))
    if n_oth < 1e-6:
        return T
    v_oth /= n_oth
    R_new = np.empty((3, 3), dtype=np.float64)
    R_new[:, ax] = [sgn, 0.0, 0.0]
    R_new[:, other] = v_oth
    R_new[:, 2] = np.cross(R_new[:, 0], R_new[:, 1])
    T[:3, :3] = R_new
    T[0, 3] = 0.0
    return T


def execute_pick(ctrl, plan):
    """Execute a planned pick (pre -> hover -> grasp -> sag servo -> close -> verify -> lift).

    Returns (success_bool, T_tcp_part_measured).
    """
    side = plan["side"]
    goals = plan["goals"]
    frames = plan["frames"]
    ctrl.audit("pick_plan", side=side, width=plan["width"], T_part=frames["grasp"] @ plan["T_tcp_part"],
               T_grasp=frames["grasp"], T_tcp_part=plan["T_tcp_part"])

    # High transit -> pre -> hover with jaws open
    g_pre = {**goals["pre"], **finger_goal(side, plan["gap_open"], ctrl.bias)}
    ctrl.follow([g_pre], v=ARM_V, a=ARM_A)
    ctrl.open_fingers_settled(side, plan['gap_open'], clear_gap=plan['gap_open']-.003, timeout=.35)
    ctrl.follow([goals['hover']], v=LOAD_V, a=LOAD_A)
    ctrl.wait_sim(.12)

    # Precision-grasping consumer: apply live background tracker XY delta if target shifted since scan!
    F_grasp = frames["grasp"].copy()
    g_grasp_seed = goals["grasp"]
    tracker = getattr(ctrl, "tracker", None)
    if tracker is not None and plan.get("track_uid") is not None and plan.get("planned_xy") is not None:
        dxy = tracker.get_live_xy_delta(side, plan["track_uid"], plan["planned_xy"], now_sim_t=ctrl.sim_time())
        if float(np.linalg.norm(dxy)) >= 0.004:
            F_grasp[:2, 3] += dxy
            g_adj = solve_ik_multi(side, F_grasp, {**ctrl.latest()["q"], **goals["hover"]}, ctrl.bias, restarts=0)
            if g_adj is not None:
                g_grasp_seed = g_adj
                ctrl.log(f"  pick {side} {plan['track_uid']}: live tracker XY refine ({dxy[0]*1e3:+.1f},{dxy[1]*1e3:+.1f})mm")
            else:
                F_grasp = frames["grasp"].copy()

    # Measure live gravity sag at free-air hover BEFORE descending onto the part!
    # Prevents a -8..10 mm uncompensated plunge on the first move to grasp (critical for tripod-balanced lean pegs!).
    sag_hov = np.clip(frames["hover"][:3, 3] - ctrl.tcp(side)[:3, 3], -0.015, 0.015)

    # Servo cleanly into grasp pose
    g_final, offset, err, _ = ctrl.servo_tcp(
        side, F_grasp, g_grasp_seed, tol=0.0018, iters=2, v=LOAD_V, a=LOAD_A,
        init_offset=sag_hov, settle_s=.12, max_block=.012,
    )
    if g_final is None or float(np.linalg.norm(err)) > .008:
        ctrl.log(f"  pick {side}: approach did not settle ({np.linalg.norm(err)*1e3:.1f}mm); retreating")
        ctrl.follow([goals['pre']], v=LOAD_V, a=LOAD_A)
        return False, None

    # Close fingers until fully settled on part and verify contact width!
    gap_now = ctrl.close_fingers_settled(side, plan["gap_closed"], timeout=0.45)
    ctrl.audit("pick_closed", side=side, gap=gap_now, width=plan["width"],
               T_part=F_grasp @ plan["T_tcp_part"], T_tcp=ctrl.tcp(side))
    sock_ok_alt = (side == "left" and plan["width"] in (SOCK_D, SOCK_W) and 0.056 <= gap_now <= 0.088)
    if abs(gap_now - plan["width"]) > 0.009 and not sock_ok_alt:
        ctrl.log(f"  pick {side} failed width check ({gap_now*1e3:.1f} vs {plan['width']*1e3:.1f}mm)")
        ctrl.set_fingers(side, plan["gap_open"], duration=0.18)
        ctrl.follow([goals["hover"], goals["pre"]], v=ARM_V, a=ARM_A)
        return False, None

    # Compute exact part pose in TCP from measured TCP at grasp instant,
    # then apply parallel-jaw mechanical self-centering snap (0.0mm / 0.0deg along closing axis!)
    T_tcp_now = ctrl.tcp(side)
    T_part_world = F_grasp @ plan["T_tcp_part"]
    T_tcp_part = _snap_grasp_to_jaws(np.linalg.inv(T_tcp_now) @ T_part_world)

    # Lift smoothly straight up (offset-compensated)
    F_lift = frames["lift"].copy()
    F_lift[:3, 3] += offset
    g_lift = solve_ik_multi(side, F_lift, {**ctrl.latest()["q"], **g_final}, ctrl.bias, restarts=0) or goals["lift"]
    ctrl.follow([g_lift], v=LOAD_V, a=LOAD_A)
    ctrl.audit("pick_lifted", side=side, gap=ctrl.gap(side), T_tcp=ctrl.tcp(side), T_tcp_part=T_tcp_part)
    return True, T_tcp_part


# ---------- 3. Mid-Air Insertion Plan & Execution ----------

def _socket_up_pose(centre, yaw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T[:3, 3] = np.asarray(centre, dtype=np.float64) - T[:3, :3] @ np.array([0.0, 0.0, 0.5 * SOCK_H])
    return T


# ---------- 4B. Direct In-Bin Upright Assembly Fast Path (Zero Drop, Zero Bounce!) ----------

def plan_up_socket_topdown_pick(det, all_parts, q_now, bias):
    """Plan straight top-down (0-deg vertical wrist) pick of an UP socket on the table!

    Avoids the left staging-pad tip completely (~10s faster!) and lets the left arm
    place the UP socket directly onto BIN_FLOOR + 5mm (zero bounce!) for direct in-bin insertion!
    """
    T = np.asarray(det["T"], dtype=np.float64)
    R, o = T[:3, :3], T[:3, 3]
    tid = det["id"]
    others_dict = {pid: (d["T"], d["role"]) for pid, d in all_parts.items() if pid != tid}
    others_boxes = [part_obbs(oT, orole) for oT, orole in others_dict.values()]
    from .kinematics import down_frame

    z_grip = TABLE_Z + 0.032  # fingertips at z_sock=16.5mm -> 22.5mm solid rubber grip + clears BIN_TOP on 24mm drop!
    # ALWAYS prefer the 66mm short axis (ax=1 -> ±13mm capture margin!) across tilts BEFORE falling back
    # to the 84mm long axis (ax=0 -> only ±6mm capture margin at MAX_GRIP_GAP=100mm!).
    for ax, width in ((1, SOCK_D), (0, SOCK_W)):
        for tilt in (0.0, 0.14, -0.14, 0.24, -0.24):
            close_dir = R[:, ax]
            yaw0 = float(np.arctan2(close_dir[1], close_dir[0]))
            for sgn, yaw in ((1.0, yaw0), (-1.0, yaw0 + np.pi)):
                G = down_frame([o[0], o[1], z_grip], sgn * close_dir) if tilt == 0.0 else grasp_frame([o[0], o[1], z_grip], yaw, tilt)
                gap_open = None
                for cg in (min(MAX_GRIP_GAP, width + 0.026), min(MAX_GRIP_GAP, width + 0.018), min(MAX_GRIP_GAP, width + 0.012), min(MAX_GRIP_GAP, width + 0.006)):
                    if gripper_clear_3d(G, cg, others_boxes, table_margin=0.002, part_margin=0.001):
                        gap_open = cg
                        break
                if gap_open is None:
                    continue
                enc_g = solve_ik_multi(
                    "left", G, {**q_now, **READY_ARM["left"]}, bias, restarts=4,
                    accept_fn=lambda e: config_hit({**q_now, **e}, bias, sides=("left",), parts=others_dict, check_self=True) is None,
                )
                if enc_g is None:
                    continue
                q_g = {**q_now, **enc_g}
                hov = G.copy(); hov[2, 3] += 0.045
                enc_h = solve_ik_multi("left", hov, q_g, bias, restarts=0)
                if enc_h is None:
                    continue
                pre = enc_p = None
                for pre_dz in (0.110, 0.095, 0.082):
                    cand_pre = G.copy(); cand_pre[2, 3] += pre_dz
                    sol_p = solve_ik_multi("left", cand_pre, {**q_g, **enc_h}, bias, restarts=0)
                    if sol_p is not None:
                        pre, enc_p = cand_pre, sol_p
                        break
                lift = enc_l = None
                for dx_l in (0.0, 0.045, 0.080):
                    for lift_dz in (0.135, 0.115, 0.098, 0.084):
                        cand_lift = G.copy()
                        cand_lift[0, 3] += dx_l
                        cand_lift[2, 3] += lift_dz
                        sol_l = solve_ik_multi(
                            "left", cand_lift, q_g, bias, restarts=1,
                            accept_fn=lambda e: config_hit({**q_now, **e}, bias, sides=("left",), check_self=True) is None,
                        )
                        if sol_l is not None:
                            lift, enc_l = cand_lift, sol_l
                            break
                    if enc_l is not None:
                        break
                if enc_p is None or enc_l is None:
                    continue
                return {
                    "side": "left", "width": width,
                    "gap_open": gap_open, "gap_closed": max(0.0, width - 0.032),
                    "frames": {"pre": pre, "hover": hov, "grasp": G, "lift": lift},
                    "goals": {"pre": enc_p, "hover": enc_h, "grasp": enc_g, "lift": enc_l},
                    "T_tcp_part": np.linalg.inv(G) @ T,
                    "track_uid": det.get("track_uid"),
                    "planned_xy": np.asarray(T[:2, 3], dtype=np.float64).copy(),
                }
    return None


def plan_inbin_assembly(shape, T_tcp_sock, T_tcp_peg, q_now, bias, slot_index=0, sock_gap=0.066, peg_gap=0.054, used_slots=None, time_budget_s=5.0):
    """Plan joint in-bin assembly:
      1) Left arm sets UP socket dead-flat upright on BIN_FLOOR + 5mm (zero bounce!) and retracts.
      2) Right arm inserts peg straight vertically down into the stationary socket on BIN_FLOOR!
    """
    import time as _time
    from .kinematics import tcp_pose
    cat = _catalog()
    twists = MATING_TWISTS[shape]
    inv_sock = np.linalg.inv(T_tcp_sock)
    inv_peg = np.linalg.inv(T_tcp_peg)
    # Restrict direct in-bin assembly strictly to UNUSED front-row slots (x <= 0.68)!
    # Back-row slots (x > 0.68) are handled cleanly by plan_table_center_assembly + single-arm carry!
    used = set(used_slots or ())
    base_slots = [s for s in BIN_SLOTS if s not in used] if used_slots is not None else (list(BIN_SLOTS[slot_index:]) if slot_index < len(BIN_SLOTS) else [])
    slots = [s for s in base_slots if s[0] <= 0.68]
    if not slots:
        return None
    q_lbase = {**q_now, **finger_goal("left", sock_gap, bias)}
    q_rbase = {**q_now, **finger_goal("right", peg_gap, bias)}
    c_local = np.array([
        [sx * 0.5 * SOCK_W, sy * 0.5 * SOCK_D, sz]
        for sx in (-1, 1) for sy in (-1, 1) for sz in (0.0, SOCK_H)
    ])
    xmin, xmax, ymin, ymax = BIN_INTERIOR

    # ALWAYS test the 4 bin-axis-aligned yaws (0, ±90, 180 deg — sorted closest to yaw_now) FIRST!
    # At x=0.655 (54mm from bin wall), diagonal 45-deg yaws have 53mm half-extent and fail wall clearance,
    # whereas axis-aligned yaws have 33-42mm half-extent (12-21mm clearance AND neat parallel packing!).
    Ts_now = tcp_pose("left", q_now, bias) @ T_tcp_sock
    yaw_now = float(np.arctan2(Ts_now[1, 0], Ts_now[0, 0]))
    axis_yaws = sorted(
        (0.0, 0.5 * np.pi, -0.5 * np.pi, np.pi),
        key=lambda a: abs(((a - yaw_now + np.pi) % (2.0 * np.pi)) - np.pi),
    )
    yaw_offs = [0.0]
    for k_y in range(1, 7):
        ang = k_y * (np.pi / 6.0)
        yaw_offs.append(ang)
        if k_y < 6:
            yaw_offs.append(-ang)
    cardinal_yaws = list(axis_yaws)
    extra_yaws = [yaw_now + dy for dy in yaw_offs]
    t_end = _time.perf_counter() + time_budget_s
    peg_is_vert = bool(abs(float(T_tcp_peg[2, 2])) > 0.94)

    # Pass 1: ALWAYS sweep the 4 cardinal axis_yaws across ALL slots & (t0_left, t0_right) waist pairs FIRST (~0.2s!)
    # Because Left places the socket and parks BEFORE Right inserts the peg, Left and Right can use independent
    # waist yaw angles (e.g. t0_l=0.0, t0_r=-0.18 on slot 0 or t0_l=+0.20, t0_r=0.0 on slot 1), unlocking 100%
    # direct in-bin assembly for dead-vertical DOWN pegs with ZERO flips!
    # Pass 2: Fall back to diagonal/offset yaws only if Pass 1 finds no collision-free joint plan.
    waist_pairs = (
        ((0.0, -0.18), (0.20, 0.0), (0.0, 0.0), (-0.18, -0.18), (0.20, 0.20))
        if peg_is_vert
        else ((0.0, 0.0), (0.0, -0.18), (0.20, 0.0), (-0.18, -0.18), (0.20, 0.20))
    )
    for yaw_pass in (cardinal_yaws, extra_yaws):
        for t0_l, t0_r in waist_pairs:
            q_tl = dict(q_now); q_tl["torso_0"] = t0_l
            q_tr = dict(q_now); q_tr["torso_0"] = t0_r
            q_lb = {**q_tl, **finger_goal("left", sock_gap, bias)}
            q_rb = {**q_tr, **finger_goal("right", peg_gap, bias)}
            q_rseed = {**q_rb, **READY_ARM["right"]}
            q_lseed = {**q_lb, **READY_ARM["left"]}
            slot_list = slots[:3] if (t0_l == 0.0 and t0_r == 0.0) else slots
            for sx, sy in slot_list:
                # Skip impossible zero-waist cross-bin vertical combos so timeout NEVER starves reachable slots!
                if peg_is_vert and t0_r == 0.0 and sy > 0.02:
                    continue
                if t0_l == 0.0 and sy < -0.02 and peg_is_vert:
                    continue
                for byaw in yaw_pass:
                    if _time.perf_counter() > t_end:
                        return None
                    Ts_settled = _socket_up_pose((sx, sy, BIN_FLOOR + 0.5 * SOCK_H), byaw)
                    pts_w = c_local @ Ts_settled[:3, :3].T + Ts_settled[:3, 3]
                    if (pts_w[:, 0].min() < xmin + 0.005 or pts_w[:, 0].max() > xmax - 0.005 or
                            pts_w[:, 1].min() < ymin + 0.005 or pts_w[:, 1].max() > ymax - 0.005):
                        continue

                    # 1. Check RIGHT ARM direct vertical in-bin insertion at torso_0 = t0_r
                    r_plan = None
                    q_rb_parked = {**q_rb, **PARK_ARM["left"]}
                    for rot in twists:
                        gr = {}
                        seed = dict(q_rseed)
                        ok = True
                        for name, depth in (("hover", -0.055), ("entry", -0.012), ("touch", 0.024), ("flush", 0.030)):
                            Tp = peg_target_pose(Ts_settled, shape, insertion_depth_m=depth, twist_rad=rot, catalog=cat)
                            T_r = Tp @ inv_peg
                            sol = solve_ik_multi("right", T_r, seed, bias, restarts=2 if name == "hover" else 1)
                            if sol is None or config_hit({**q_rb_parked, **sol}, bias, sides=("left", "right"), check_bin=True, check_self=True) is not None:
                                ok = False
                                break
                            gr[name] = sol
                            seed = {**seed, **sol}
                        if ok and hand_clear_of_bin("right", {**q_rb, **gr["flush"]}, bias, peg_gap, margin=0.004):
                            r_plan = {"rot": rot, "goals": gr}
                            break
                    if r_plan is None:
                        continue

                    # 2. Check LEFT ARM clean high-clearance 42mm flat drop onto BIN_FLOOR at torso_0 = t0_l!
                    #    At z_bottom = BIN_FLOOR + 42mm, fingertips sit at 0.8445m (+18.5mm ABOVE BIN_TOP=0.826m,
                    #    absorbing full arm gravity sag!) -> ZERO bin-wall contact even when opening jaws to 98mm!
                    l_plan = None
                    z_drop_h = 0.042
                    Ts0 = _socket_up_pose((sx, sy, BIN_FLOOR + z_drop_h + 0.5 * SOCK_H), byaw)
                    for p_deg in (0.0, -14.0, 14.0):
                        for pax in ("y", "x"):
                            if p_deg == 0.0 and pax == "x":
                                continue
                            R_s = Rotation.from_euler(pax, p_deg, degrees=True).as_matrix() @ Ts0[:3, :3]
                            if R_s[2, 2] < 0.94:
                                continue
                            pts = c_local @ R_s.T
                            Ts_p = np.eye(4)
                            Ts_p[:3, :3] = R_s
                            Ts_p[:3, 3] = [sx - 0.5 * (pts[:, 0].min() + pts[:, 0].max()), sy - 0.5 * (pts[:, 1].min() + pts[:, 1].max()), BIN_FLOOR + z_drop_h - pts[:, 2].min()]
                            T_place = Ts_p @ inv_sock
                            T_above = T_place.copy(); T_above[2, 3] += 0.085
                            g_above = solve_ik_multi("left", T_above, q_lseed, bias, restarts=2)
                            if g_above is None or config_hit({**q_lb, **g_above}, bias, sides=("left",), check_bin=True, check_self=True) is not None:
                                continue
                            q_ab = {**q_lb, **g_above}
                            g_place = solve_ik_multi("left", T_place, q_ab, bias, restarts=0)
                            if g_place is None:
                                continue
                            q_lp = {**q_lb, **g_place}
                            if config_hit(q_lp, bias, sides=("left",), check_bin=True, check_self=True) is not None:
                                continue
                            if not hand_clear_of_bin("left", q_lp, bias, sock_gap, margin=0.004):
                                continue
                            held_s = {"left": ("held_sock", "socket", T_tcp_sock)}
                            if path_hit(q_lb, [g_above], bias, sides=("left",), held=held_s, step=0.05, skip_first=True) is not None:
                                continue
                            if path_hit(q_ab, [g_place], bias, sides=("left",), held=held_s, step=0.05) is not None:
                                continue
                            l_plan = {"above": g_above, "place": g_place, "T_place": T_place, "pitch_deg": p_deg}
                            break
                        if l_plan is not None:
                            break
                    if l_plan is not None:
                        return {
                            "mode": "inbin_direct", "shape": shape, "slot": (sx, sy), "byaw": byaw,
                            "torso_0": t0_r, "torso_0_left": t0_l, "torso_0_right": t0_r,
                            "rot": r_plan["rot"], "left": l_plan, "right": r_plan["goals"],
                            "peg_gap": float(peg_gap),
                        }
    return None


def plan_table_center_assembly(shape, T_tcp_sock, T_tcp_peg, q_now, bias, remaining_others,
                               slot_index=0, sock_gap=0.066, peg_gap=0.054, used_slots=None, time_budget_s=4.5):
    """Plan upright vertical assembly on an OPEN center-table spot (x~0.48, y~0.00, ZERO bin walls!)
    followed by single-arm carry of ONLY the yellow socket (6mm side clearance + 16.5mm palm clearance
    around the seated blue peg!) into ANY of the 5 bin slots (left arm for +Y, right arm for -Y)!"""
    import time as _time
    from .flipping import _clear_of_others
    from .kinematics import tcp_pose
    cat = _catalog()
    twists = MATING_TWISTS[shape]
    inv_sock = np.linalg.inv(T_tcp_sock)
    inv_peg = np.linalg.inv(T_tcp_peg)
    used = set(used_slots or ())
    if used_slots is not None:
        target_slots = [s for s in BIN_SLOTS if s not in used] or [BIN_SLOTS[-1]]
    else:
        target_slots = list(BIN_SLOTS[slot_index:]) if slot_index < len(BIN_SLOTS) else [BIN_SLOTS[-1]]
    c_local = np.array([
        [sx * 0.5 * SOCK_W, sy * 0.5 * SOCK_D, sz]
        for sx in (-1, 1) for sy in (-1, 1) for sz in (0.0, SOCK_H)
    ])
    xmin, xmax, ymin, ymax = BIN_INTERIOR
    z_carry_grip = TABLE_Z + 0.016 - FINGER_BOTTOM_IN_TCP  # fingertips at +16mm -> 23mm socket grip, palm +16.5mm above 60mm peg!

    Ts_now = tcp_pose("left", q_now, bias) @ T_tcp_sock
    yaw_now = float(np.arctan2(Ts_now[1, 0], Ts_now[0, 0]))
    axis_yaws = sorted(
        (0.0, 0.5 * np.pi, -0.5 * np.pi, np.pi),
        key=lambda a: abs(((a - yaw_now + np.pi) % (2.0 * np.pi)) - np.pi),
    )
    yaw_offs = [0.0]
    for k_y in range(1, 7):
        ang = k_y * (np.pi / 6.0)
        yaw_offs.append(ang)
        if k_y < 6:
            yaw_offs.append(-ang)
    yaws_ordered = list(axis_yaws) + [yaw_now + dy for dy in yaw_offs]

    # Dynamically find the clearest open spots near table center (x in [0.45, 0.56], y in [-0.22, +0.22])!
    # Avoiding x=0.40 prevents chest-proximity right-arm singularities and keeps LEFT WRIST watch poses unobstructed!
    other_xy = [np.asarray(oT)[:2, 3] for oT, _ in remaining_others.values()]
    cand_grid = [
        (float(x), float(y))
        for x in (0.48, 0.45, 0.52, 0.56)
        for y in (0.00, +0.06, -0.06, +0.12, -0.12, +0.18, -0.18, +0.22, -0.22)
    ]
    def _spot_score(xy):
        clr = min((float(np.linalg.norm(np.array(xy) - q)) for q in other_xy), default=0.30)
        return min(clr, 0.14) - 0.14 * float(np.linalg.norm(np.array(xy) - np.array([0.48, 0.00])))
    cand_grid.sort(key=_spot_score, reverse=True)
    asm_spots = []
    for xy in cand_grid:
        if all(float(np.linalg.norm(np.array(xy) - np.array(p))) >= 0.055 for p in asm_spots):
            asm_spots.append(xy)
            if len(asm_spots) >= 18:
                break
    others_boxes = [part_obbs(oT, orole) for oT, orole in remaining_others.values()]

    # Pre-check single-arm bin drop feasibility for the next available bin slot (fast ~5ms!)
    def _plan_carry_for(ax_s, ay_s, byaw_s):
        Ts_asm = _socket_up_pose((ax_s, ay_s, TABLE_Z + 0.5 * SOCK_H), byaw_s)
        for sx, sy in target_slots[:2]:
            carry_side = "left" if sy >= 0.0 else "right"
            other_side = "right" if carry_side == "left" else "left"
            q_base_c = {**q_now, **PARK_ARM[other_side], "torso_0": 0.0}
            q_seed_c = {**q_base_c, **READY_ARM[carry_side]}
            # Prefer SOCK_D=66mm (ax=1) first for maximum bin-wall clearance on back-row slots (x=0.740),
            # then fall back to SOCK_W=84mm (ax=0).
            for ax_c, w_c in ((1, SOCK_D), (0, SOCK_W)):
                axis = Ts_asm[:3, ax_c]
                y0 = float(np.arctan2(axis[1], axis[0]))
                for sgn_c, yaw_c in ((1.0, y0), (-1.0, y0 + np.pi)):
                    G_pick = grasp_frame([ax_s, ay_s, z_carry_grip], yaw_c, 0.0)
                    gap_open = min(MAX_GRIP_GAP, w_c + 0.022)
                    if not gripper_clear_3d(G_pick, gap_open, others_boxes, table_margin=0.002, part_margin=0.002):
                        continue
                    gp = solve_ik_multi(carry_side, G_pick, q_seed_c, bias, restarts=2)
                    if gp is None or config_hit({**q_base_c, **gp}, bias, sides=(carry_side,), parts=remaining_others, check_self=True) is not None:
                        continue
                    G_lift = G_pick.copy(); G_lift[2, 3] += 0.125
                    gl = solve_ik_multi(carry_side, G_lift, {**q_base_c, **gp}, bias, restarts=1)
                    if gl is None:
                        continue
                    T_tcp_s_c = np.linalg.inv(G_pick) @ Ts_asm
                    inv_sc = np.linalg.inv(T_tcp_s_c)
                    # Check bin drop (keep neat 0/90-deg bin alignment so all 5 slots fit with >=101mm clearance!)
                    cand_byaws = (0.0, 0.5 * np.pi, np.pi, -0.5 * np.pi, byaw_s)
                    t0_cands = (0.0, 0.18 if carry_side == "left" else -0.18)
                    for bin_byaw in cand_byaws:
                        # Prefer high-clearance 36mm flat bin drop (fingertips +6mm above BIN_TOP=46mm -> ZERO wall hit!),
                        # gracefully falling back to 22mm / 8mm if far back-row (x=0.740) vertical reach is tight!
                        for z_carry_drop, ab_dz in ((0.036, 0.075), (0.022, 0.088), (0.008, 0.100)):
                            Ts_b0 = _socket_up_pose((sx, sy, BIN_FLOOR + z_carry_drop + 0.5 * SOCK_H), bin_byaw)
                            pw = c_local @ Ts_b0[:3, :3].T + Ts_b0[:3, 3]
                            if (pw[:, 0].min() < xmin + 0.003 or pw[:, 0].max() > xmax - 0.003 or
                                    pw[:, 1].min() < ymin + 0.003 or pw[:, 1].max() > ymax - 0.003):
                                break
                            for t0_c in t0_cands:
                                qt = {**q_base_c, "torso_0": t0_c, **finger_goal(carry_side, w_c, bias)}
                                q_sd = {**qt, **READY_ARM[carry_side]}
                                for p_deg in (0.0, -10.0, -16.0):
                                    R_p = Rotation.from_euler("y", p_deg, degrees=True).as_matrix() @ Ts_b0[:3, :3]
                                    pts_p = c_local @ R_p.T
                                    Ts_p = np.eye(4); Ts_p[:3, :3] = R_p
                                    Ts_p[:3, 3] = [
                                        sx - 0.5 * (pts_p[:, 0].min() + pts_p[:, 0].max()),
                                        sy - 0.5 * (pts_p[:, 1].min() + pts_p[:, 1].max()),
                                        BIN_FLOOR + z_carry_drop - pts_p[:, 2].min(),
                                    ]
                                    G_bin = Ts_p @ inv_sc
                                    G_ab = G_bin.copy(); G_ab[2, 3] += ab_dz
                                    gab = solve_ik_multi(carry_side, G_ab, q_sd, bias, restarts=2)
                                    if gab is None or config_hit({**qt, **gab}, bias, sides=(carry_side,), check_bin=True, check_self=True) is not None:
                                        continue
                                    gbn = solve_ik_multi(carry_side, G_bin, {**qt, **gab}, bias, restarts=1)
                                    if gbn is None:
                                        continue
                                    if config_hit({**qt, **gbn}, bias, sides=(carry_side,), check_bin=True, check_self=True) is not None:
                                        continue
                                    if not hand_clear_of_bin(carry_side, {**qt, **gbn}, bias, w_c, margin=0.003):
                                        continue
                                    return {
                                        "side": carry_side, "ax": ax_c, "width": w_c, "sgn": sgn_c,
                                        "slot": (sx, sy), "bin_byaw": bin_byaw, "pitch_deg": p_deg,
                                        "torso_0": t0_c, "z_drop": z_carry_drop, "ab_dz": ab_dz,
                                    }
        return None

    t_end = _time.perf_counter() + time_budget_s
    q_t = {**q_now, "torso_0": 0.0}
    q_lb = {**q_t, **finger_goal("left", sock_gap, bias)}
    q_rb = {**q_t, **finger_goal("right", peg_gap, bias)}
    q_rseed = {**q_rb, **READY_ARM["right"]}
    q_lseed = {**q_lb, **READY_ARM["left"]}
    q_rb_parked = {**q_rb, **PARK_ARM["left"]}

    for ax_s, ay_s in asm_spots:
        for byaw in yaws_ordered:
            if _time.perf_counter() > t_end:
                return None
            Ts_asm = _socket_up_pose((ax_s, ay_s, TABLE_Z + 0.5 * SOCK_H), byaw)
            if not _clear_of_others(Ts_asm, "socket", remaining_others, margin=0.015):
                continue

            # 1. Right-arm vertical insertion on flat center table (ZERO bin walls!)
            r_plan = None
            for rot in twists:
                gr = {}
                seed = dict(q_rseed)
                ok = True
                for name, depth in (("hover", -0.055), ("entry", -0.012), ("touch", 0.024), ("flush", 0.030)):
                    Tp = peg_target_pose(Ts_asm, shape, insertion_depth_m=depth, twist_rad=rot, catalog=cat)
                    sol = solve_ik_multi("right", Tp @ inv_peg, seed, bias, restarts=2 if name == "hover" else 1)
                    if sol is None or config_hit({**q_rb_parked, **sol}, bias, sides=("left", "right"), parts=remaining_others, check_bin=True, check_self=True) is not None:
                        ok = False
                        break
                    gr[name] = sol
                    seed = {**seed, **sol}
                if ok:
                    r_plan = {"rot": rot, "goals": gr}
                    break
            if r_plan is None:
                continue

            # 2. Left-arm flat table placement at (ax_s, ay_s, TABLE_Z + 0.005)
            Ts_p = _socket_up_pose((ax_s, ay_s, TABLE_Z + 0.005 + 0.5 * SOCK_H), byaw)
            T_place = Ts_p @ inv_sock
            T_above = T_place.copy(); T_above[2, 3] += 0.105
            g_above = solve_ik_multi("left", T_above, q_lseed, bias, restarts=2)
            if g_above is None or config_hit({**q_lb, **g_above}, bias, sides=("left",), parts=remaining_others, check_bin=True, check_self=True) is not None:
                continue
            q_ab = {**q_lb, **g_above}
            g_place = solve_ik_multi("left", T_place, q_ab, bias, restarts=1)
            if g_place is None or config_hit({**q_lb, **g_place}, bias, sides=("left",), parts=remaining_others, check_bin=True, check_self=True) is not None:
                continue
            held_s = {"left": ("held_sock", "socket", T_tcp_sock)}
            if path_hit(q_lb, [g_above], bias, sides=("left",), parts=remaining_others, held=held_s, step=0.06, skip_first=True) is not None:
                continue

            # 3. Single-arm assembled-pair carry to bin slot!
            carry = _plan_carry_for(ax_s, ay_s, byaw)
            if carry is None:
                continue
            return {
                "mode": "table_center", "shape": shape, "slot": (ax_s, ay_s), "bin_slot": carry["slot"],
                "byaw": byaw, "torso_0": 0.0, "rot": r_plan["rot"],
                "left": {"above": g_above, "place": g_place, "T_place": T_place, "pitch_deg": 0.0},
                "right": r_plan["goals"], "peg_gap": float(peg_gap), "carry": carry,
            }
    return None


def execute_assembled_pair_carry(ctrl, carry, Ts_asm_live, slot_state=None):
    """Pick ONLY the yellow socket of a freshly assembled pair on the center table
    (fingertips at +16mm -> 23mm socket grip, +6mm side & +16.5mm palm air gap around blue peg!)
    and carry both mated parts smoothly into the target green bin slot!"""
    from scipy.spatial.transform import Slerp
    side = carry["side"]
    other_side = "right" if side == "left" else "left"
    ax_c, w_c, sgn_c = carry["ax"], carry["width"], carry["sgn"]
    sx, sy = carry["slot"]
    bin_byaw = carry["bin_byaw"]
    p_deg = carry["pitch_deg"]
    t0_c = float(carry.get("torso_0", 0.0))

    # Move non-carrying arm completely out of the way (zero arm-to-arm penetration!)
    ctrl.follow([PARK_ARM[other_side]], v=ARM_V, a=ARM_A)

    Ts = np.asarray(Ts_asm_live, dtype=np.float64)
    c_xy = (Ts[:3, 3] + Ts[:3, :3] @ np.array([0.0, 0.0, 0.5 * SOCK_H]))[:2]
    axis = Ts[:3, ax_c]
    yaw_c = float(np.arctan2(axis[1], axis[0])) + (0.0 if sgn_c > 0 else np.pi)
    z_g = TABLE_Z + 0.016 - FINGER_BOTTOM_IN_TCP
    G_pick = grasp_frame([float(c_xy[0]), float(c_xy[1]), z_g], yaw_c, 0.0)
    G_hov = G_pick.copy(); G_hov[2, 3] += 0.055
    G_pre = G_pick.copy(); G_pre[2, 3] += 0.115
    G_lift = G_pick.copy(); G_lift[2, 3] += 0.130

    q_cur = dict(ctrl.latest()["q"])
    q_sd = {**q_cur, **READY_ARM[side]}
    g_pick = solve_ik_multi(side, G_pick, q_sd, ctrl.bias, restarts=3)
    if g_pick is None:
        ctrl.log(f"  carry {side}: assembled-socket pick IK failed")
        return False
    g_hov = solve_ik_multi(side, G_hov, {**q_cur, **g_pick}, ctrl.bias, restarts=1)
    g_pre = solve_ik_multi(side, G_pre, {**q_cur, **(g_hov or g_pick)}, ctrl.bias, restarts=1)
    g_lift = solve_ik_multi(side, G_lift, {**q_cur, **g_pick}, ctrl.bias, restarts=1)
    if g_hov is None or g_pre is None or g_lift is None:
        ctrl.log(f"  carry {side}: assembled-socket approach/lift IK failed")
        return False

    gap_open = min(MAX_GRIP_GAP, w_c + 0.022)
    gap_closed = max(0.0, w_c - 0.022)
    ctrl.follow([{**g_pre, **finger_goal(side, gap_open, ctrl.bias)}, g_hov], v=ARM_V, a=ARM_A)
    g_fin, sag_off, _, _ = ctrl.servo_tcp(side, G_pick, g_pick, tol=0.0018, iters=1, v=INSERT_V, a=INSERT_A)
    if g_fin is None:
        return False
    gap_now = ctrl.close_fingers_settled(side, gap_closed, timeout=0.45)
    # Accept solidly-clamped socket (w_c ± 12mm) OR slightly-skewed mated pair up to 88mm (never empty jaws!)
    if gap_now < max(0.048, w_c - 0.012) or gap_now > max(w_c + 0.016, 0.088):
        ctrl.log(f"  carry {side}: assembled-socket width check failed ({gap_now*1e3:.1f} vs {w_c*1e3:.1f}mm)")
        ctrl.set_fingers(side, gap_open, duration=0.18)
        ctrl.follow([g_hov, g_pre, READY_ARM[side]], v=ARM_V, a=ARM_A)
        return False

    T_tcp_now = ctrl.tcp(side)
    T_tcp_sock_live = np.linalg.inv(T_tcp_now) @ Ts
    inv_sc = np.linalg.inv(T_tcp_sock_live)

    # Lift smoothly straight up (smooth accel so mated blue peg stays 100% flush!)
    F_lift = G_lift.copy(); F_lift[:3, 3] += sag_off
    g_lift_c = solve_ik_multi(side, F_lift, {**ctrl.latest()["q"], **g_fin}, ctrl.bias, restarts=0) or g_lift
    ctrl.follow([g_lift_c], v=min(LOAD_V, 2.4), a=min(LOAD_A, 6.5))

    if abs(t0_c) > 1e-3:
        ctrl.move({"torso_0": t0_c}, v=TORSO_V, a=TORSO_A, min_time=0.22)

    # Compute exact bin target pose and carry HIGH over bin walls via midpoint (36mm clean drop -> fingertips +6mm above BIN_TOP!)
    c_local = np.array([
        [ax_i * 0.5 * SOCK_W, ay_i * 0.5 * SOCK_D, az_i]
        for ax_i in (-1, 1) for ay_i in (-1, 1) for az_i in (0.0, SOCK_H)
    ])
    z_carry_drop = float(carry.get("z_drop", 0.036))
    ab_dz = float(carry.get("ab_dz", 0.080))
    Ts_b0 = _socket_up_pose((sx, sy, BIN_FLOOR + z_carry_drop + 0.5 * SOCK_H), bin_byaw)
    R_p = Rotation.from_euler("y", p_deg, degrees=True).as_matrix() @ Ts_b0[:3, :3]
    pts_p = c_local @ R_p.T
    Ts_p = np.eye(4); Ts_p[:3, :3] = R_p
    Ts_p[:3, 3] = [
        sx - 0.5 * (pts_p[:, 0].min() + pts_p[:, 0].max()),
        sy - 0.5 * (pts_p[:, 1].min() + pts_p[:, 1].max()),
        BIN_FLOOR + z_carry_drop - pts_p[:, 2].min(),
    ]
    G_bin = Ts_p @ inv_sc
    G_ab = G_bin.copy(); G_ab[2, 3] += ab_dz

    q_l = dict(ctrl.latest()["q"])
    T_cur = ctrl.tcp(side)
    T_mid = np.eye(4, dtype=np.float64)
    T_mid[:2, 3] = 0.5 * (T_cur[:2, 3] + G_ab[:2, 3])
    T_mid[2, 3] = max(float(T_cur[2, 3]), float(G_ab[2, 3])) + 0.020
    T_mid[:3, :3] = Slerp([0.0, 1.0], Rotation.from_matrix([T_cur[:3, :3], G_ab[:3, :3]]))([0.5])[0].as_matrix()
    g_mid = solve_ik_multi(side, T_mid, q_l, ctrl.bias, restarts=2)
    g_ab = solve_ik_multi(side, G_ab, {**q_l, **(g_mid or {})}, ctrl.bias, restarts=3) or solve_ik_multi(side, G_ab, {**q_l, **READY_ARM[side]}, ctrl.bias, restarts=3)
    g_bin = solve_ik_multi(side, G_bin, {**q_l, **(g_ab or {})}, ctrl.bias, restarts=2) if g_ab is not None else None
    if g_ab is None or g_bin is None:
        ctrl.log(f"  carry {side}: bin drop IK failed at ({sx:.3f},{sy:+.3f})")
        if abs(t0_c) > 1e-3:
            ctrl.move({"torso_0": 0.0}, v=TORSO_V, a=TORSO_A, min_time=0.22)
        return False

    transit = [g for g in (g_mid, g_ab) if g is not None]
    ctrl.follow(transit, v=min(LOAD_V, 2.4), a=min(LOAD_A, 6.5))
    ctrl.servo_tcp(side, G_bin, g_bin, tol=0.0025, iters=1, v=INSERT_V, a=INSERT_A, settle_s=0.06)
    ctrl.open_fingers_settled(side, min(MAX_GRIP_GAP, w_c + 0.026), clear_gap=w_c + 0.016)
    if slot_state is not None:
        slot_state["placed"] = True
    ctrl.follow([g_ab, READY_ARM[side]], v=ARM_V, a=ARM_A)
    if abs(t0_c) > 1e-3:
        ctrl.move({"torso_0": 0.0}, v=TORSO_V, a=TORSO_A, min_time=0.22)
    return True


# Re-export visual servo & watching helpers from dedicated visual_servo module.
from .visual_servo import (  # noqa: E402,F401
    _left_watch_goal, _other_bin_slots_mask, compute_pin_only_visual_servo, verify_inhand_seated_left,
)


def execute_inbin_insertion(ctrl, plan, T_sock_settled, T_tcp_peg, left_watching=False, used_slots=None):
    """Delegate insertion to the 4-stage Closed-Loop 3D Stereo-PBVS + 30 Hz Active Admittance controller!"""
    from .insertion import execute_closed_loop_insertion
    return execute_closed_loop_insertion(
        ctrl, plan, T_sock_settled, T_tcp_peg, left_watching=left_watching, used_slots=used_slots,
    )


# ---------- 5. Complete Assemble-and-Deliver Pair Pipeline ----------

def assemble_and_deliver_pair(ctrl, shape, sock_det, peg_det, all_parts, slot_index=0, slot_state=None, used_slots=None):
    """End-to-end fast parallel pick -> mid-air insertion -> bin delivery (~12-15s sim!).

    Handles:
      - Socket: UP (pitched side-grasp) or SIDE (top-down)
      - Peg: UP (quick staging-pad tip + insert-pick in parallel with left arm!) or SIDE/DOWN (direct pick!)
    """
    t0 = ctrl.sim_time()
    q0 = dict(ctrl.latest()["q"])
    ctrl.phase = f"assemble {shape}"

    # Plan left-arm socket pick + right-arm peg pick with MATCHED UP-face sign!
    # In mating.py, R_peg_in_sock = diag(+1, -1, -1) for all 5 shapes, so matching
    # (sock_up, peg_up) in {(+X,+X), (-X,-X), (+Y,-Y), (-Y,+Y)} guarantees BOTH palms
    # point straight UP in a wide-open symmetric V at twist=0 (even for 0-deg dual/d_flat/keyed)!
    sock_others = {pid: (d["T"], d["role"]) for pid, d in all_parts.items() if pid != sock_det["id"]}
    peg_others = {pid: (d["T"], d["role"]) for pid, d in all_parts.items() if pid != peg_det["id"]}

    # ===== FAST PATH: DIRECT IN-BIN UPRIGHT ASSEMBLY (for UP sockets!) =====
    # Zero left staging-pad tip, zero post-assembly drop/bounce, zero hand-vs-hand clash (~18s sim/pair!).
    if sock_det["state"] == "up":
        sock_top_plan, peg_prep_plan = ctrl.parallel(
            lambda: plan_up_socket_topdown_pick(sock_det, all_parts, q0, ctrl.bias),
            lambda: (
                plan_up_peg_tip_to_pad(peg_det, all_parts, q0, ctrl.bias, prefer_axis=0)
                if peg_det["state"] == "up"
                else plan_peg_insert_pick(peg_det["T"], peg_others, q0, ctrl.bias, for_inbin=True, return_candidates=True)
            ),
        )
        peg_candidates = []
        if peg_det['state'] != 'up':
            peg_candidates = peg_prep_plan
            peg_prep_plan = peg_candidates[0] if peg_candidates else None
        if sock_top_plan is not None and peg_prep_plan is not None:
            # Pre-pick feasibility check for direct SIDE/DOWN pegs BEFORE moving either arm!
            # Eliminates 100% of wasted "pick up socket -> plan fails -> put socket back down" cycles!
            if peg_det["state"] != "up":
                q_pre_chk = {**q0, **sock_top_plan["goals"]["lift"]}
                pre_ok = plan_inbin_assembly(
                    shape, sock_top_plan["T_tcp_part"], peg_prep_plan["T_tcp_part"], q_pre_chk, ctrl.bias,
                    slot_index=slot_index, sock_gap=sock_top_plan["width"], peg_gap=peg_prep_plan["width"],
                    used_slots=used_slots, time_budget_s=1.0,
                )
                if pre_ok is None:
                    # A locally cheap grasp can make the final mating pose
                    # unreachable. Try other jaw signs/angles before moving.
                    for candidate in peg_candidates[1:5]:
                        pre_ok = plan_inbin_assembly(
                            shape, sock_top_plan['T_tcp_part'], candidate['T_tcp_part'], q_pre_chk, ctrl.bias,
                            slot_index=slot_index, sock_gap=sock_top_plan['width'], peg_gap=candidate['width'],
                            used_slots=used_slots, time_budget_s=.65,
                        )
                        if pre_ok is not None:
                            peg_prep_plan = candidate
                            ctrl.log(f"  grasp-selection {shape}: chose reachable mating grasp from {len(peg_candidates)} candidates")
                            break
                if pre_ok is None:
                    rem_o0 = {pid: (d["T"], d["role"]) for pid, d in all_parts.items() if pid not in (sock_det["id"], peg_det["id"])}
                    for candidate in peg_candidates[:4]:
                        pre_ok = plan_table_center_assembly(
                            shape, sock_top_plan['T_tcp_part'], candidate['T_tcp_part'], q_pre_chk, ctrl.bias, rem_o0,
                            slot_index=slot_index, sock_gap=sock_top_plan['width'], peg_gap=candidate['width'],
                            used_slots=used_slots, time_budget_s=1.0,
                        )
                        if pre_ok is not None:
                            peg_prep_plan = candidate
                            break
                if pre_ok is None:
                    ctrl.log(f"  assemble {shape}: pre-pick joint plan infeasible (zero wasted motion!)")
                    return False
                ctrl.audit('grasp_selection', shape=shape, candidates=len(peg_candidates),
                           contact=peg_prep_plan.get('contact'), T_tcp_part=peg_prep_plan['T_tcp_part'], mode=pre_ok['mode'])

            # Both pickup sweeps must be independent of relative thread timing.
            # Keep torso motion and retries behind the join barrier.
            import os
            dual_pick = False
            early_peg = {}
            if peg_det['state'] != 'up' and os.environ.get('ASTRA_PARALLEL_PICK', '1') == '1':
                clearance = independent_pick_clearance(q0, sock_top_plan, peg_prep_plan, ctrl.bias)
                dual_pick = bool(clearance and clearance['clear'])
                ctrl.audit('parallel_pick_check', shape=shape, accepted=dual_pick, clearance=clearance)
                ctrl.log(f"  parallel-pick {shape}: {'enabled' if dual_pick else 'serial fallback'} ({clearance})")

            # Phase 1: Left picks socket while right tips OR directly picks peg.
            def _left_top_pick():
                return execute_pick(ctrl, sock_top_plan)

            def _right_prep_peg():
                if peg_det["state"] != "up":
                    if dual_pick:
                        ok, T_tcp = execute_pick(ctrl, peg_prep_plan)
                        # A failed concurrent attempt still counts as an
                        # attempt: re-observe before retrying its old pose.
                        early_peg['result'] = (ok, T_tcp, peg_prep_plan)
                    return True, (peg_prep_plan, np.asarray(peg_det["T"], dtype=np.float64))
                if not execute_flip_step(ctrl, peg_prep_plan):
                    return False, None
                T_obs, st_obs = observe_staging_pad_part(ctrl, "right", "peg", peg_prep_plan["settled_part"], shape=shape)
                if T_obs is None or st_obs == "up":
                    ctrl.log(f"  assemble {shape}: peg not ready on staging pad (state={st_obs})")
                    return False, None
                if slot_state is not None:
                    slot_state["peg_landed_xy"] = T_obs[:2, 3].copy()
                    slot_state["peg_landed_T"] = T_obs.copy()
                    slot_state["peg_landed_state"] = st_obs
                q_r = dict(ctrl.latest()["q"])
                p_plan = plan_peg_insert_pick(T_obs, peg_others, q_r, ctrl.bias, for_inbin=True)
                if p_plan is None:
                    p_plan = plan_peg_insert_pick(T_obs, peg_others, q_r, ctrl.bias, for_inbin=False)
                if p_plan is None:
                    ctrl.log(f"  assemble {shape}: staging-pad peg re-grasp plan failed")
                    return False, None
                return True, (p_plan, T_obs)

            def _pick_peg_with_retry(p_plan, T_prior, retries=2):
                """Pick peg; on a width-check miss, re-observe it with the wrist camera and re-plan (part stays on pad)."""
                prefetched = early_peg.pop('result', None)
                for k in range(retries + 1):
                    if k == 0 and prefetched is not None:
                        ok, T_tcp, p_plan = prefetched
                    else:
                        ok, T_tcp = execute_pick(ctrl, p_plan)
                    if ok:
                        return True, T_tcp, p_plan
                    if k == retries:
                        break
                    # On crowded pickup table (not empty staging pad), enforce tight 48mm match radius so we NEVER grab a neighbor!
                    retry_md = 0.048 if peg_det["state"] != "up" else 0.155
                    T_prior, st = observe_staging_pad_part(ctrl, "right", "peg", T_prior, shape=shape, max_dist=retry_md)
                    if T_prior is None or st == "up":
                        break
                    q_r = dict(ctrl.latest()["q"])
                    nxt = plan_peg_insert_pick(T_prior, peg_others, q_r, ctrl.bias, for_inbin=True)
                    if nxt is None:
                        break
                    ctrl.log(f"  inbin {shape}: peg pick retry {k + 1} after re-observation")
                    p_plan = nxt
                return False, None, p_plan

            def _put_socket_back():
                g = sock_top_plan["goals"]
                F_put = sock_top_plan["frames"]["grasp"].copy()
                F_put[2, 3] += 0.008  # 8mm gentle drop (never slam into table under gravity sag!)
                ctrl.follow([g["lift"], g["hover"]], v=LOAD_V, a=LOAD_A)
                ctrl.servo_tcp("left", F_put, g["hover"], tol=0.003, iters=1, v=INSERT_V, a=INSERT_A, settle_s=0.06)
                ctrl.open_fingers_settled("left", sock_top_plan["gap_open"], clear_gap=sock_top_plan["width"] + 0.012)
                ctrl.follow([g["hover"], g["lift"], READY_ARM["left"]], v=ARM_V, a=ARM_A)

            def _return_unused_peg():
                if not early_peg:
                    return
                ok, _, pp = early_peg.pop('result')
                if not ok:
                    return
                g = pp['goals']
                F = pp['frames']['grasp'].copy(); F[2, 3] += .010
                ctrl.follow([g['lift'], g['hover']], v=LOAD_V, a=LOAD_A)
                ctrl.servo_tcp('right', F, g['hover'], tol=.004, iters=1,
                               v=INSERT_V, a=INSERT_A, settle_s=.05)
                ctrl.open_fingers_settled('right', pp['gap_open'], clear_gap=pp['width']+.012)
                ctrl.follow([g['hover'], g['lift'], READY_ARM['right']], v=ARM_V, a=ARM_A)

            (ok_l, T_tcp_sock), (ok_r_prep, peg_prep) = ctrl.parallel(_left_top_pick, _right_prep_peg)
            if ok_l and ok_r_prep:
                peg_pick_plan, T_peg_prior = peg_prep
                q_mid = dict(ctrl.latest()["q"])
                inbin = plan_inbin_assembly(
                    shape, T_tcp_sock, peg_pick_plan["T_tcp_part"], q_mid, ctrl.bias,
                    slot_index=slot_index, sock_gap=sock_top_plan["width"], peg_gap=peg_pick_plan["width"],
                    used_slots=used_slots,
                )
                if inbin is None:
                    rem_others = {
                        pid: (d["T"], d["role"])
                        for pid, d in all_parts.items()
                        if pid not in (sock_det["id"], peg_det["id"])
                    }
                    inbin = plan_table_center_assembly(
                        shape, T_tcp_sock, peg_pick_plan["T_tcp_part"], q_mid, ctrl.bias, rem_others,
                        slot_index=slot_index, sock_gap=sock_top_plan["width"], peg_gap=peg_pick_plan["width"],
                        used_slots=used_slots,
                    )
                if inbin is not None:
                    is_table_center = (inbin["mode"] == "table_center")
                    base_z = TABLE_Z if is_table_center else BIN_FLOOR
                    t0_l = float(inbin.get("torso_0_left", inbin.get("torso_0", 0.0)))
                    t0_r = float(inbin.get("torso_0_right", inbin.get("torso_0", 0.0)))
                    if is_table_center:
                        ctrl.log(
                            f"  table-asm {shape}: pad={inbin['slot']} -> bin={inbin['bin_slot']} via {inbin['carry']['side']} "
                            f"byaw={np.degrees(inbin['byaw']):.0f}deg rot={np.degrees(inbin['rot']):.0f}deg"
                        )
                    else:
                        ctrl.log(
                            f"  inbin {shape}: slot={inbin['slot']} byaw={np.degrees(inbin['byaw']):.0f}deg "
                            f"rot={np.degrees(inbin['rot']):.0f}deg pitch={inbin['left']['pitch_deg']:.0f}deg "
                            f"torso0=(L{np.degrees(t0_l):+.0f},R{np.degrees(t0_r):+.0f})deg"
                        )
                    if abs(t0_l) > 1e-3 or abs(t0_r) > 1e-3:
                        # Pick peg first at torso_0=0.0, then turn waist smoothly with both parts safely lifted!
                        ok_r, T_tcp_peg, _pp = _pick_peg_with_retry(peg_pick_plan, T_peg_prior)
                        if not ok_r:
                            ctrl.log(f"  inbin {shape}: right peg pick failed before waist turn")
                            _put_socket_back()
                            return False
                        peg_pick_plan = _pp
                        inbin["peg_gap"] = float(_pp["width"])
                        if abs(t0_l) > 1e-3:
                            ctrl.move({"torso_0": t0_l}, v=TORSO_V, a=TORSO_A, min_time=0.22)

                    # Phase 2: Right picks peg WHILE Left stages safely at lp["above"]!
                    # Fly Left over a high Cartesian midpoint so the carried yellow socket NEVER clips the 46mm bin wall!
                    def _left_stage_above():
                        from scipy.spatial.transform import Slerp
                        lp_ab = inbin["left"]["above"]
                        T_cur_l = ctrl.tcp("left")
                        T_ab_l = inbin["left"]["T_place"].copy()
                        T_ab_l[2, 3] += 0.105
                        T_mid_l = np.eye(4, dtype=np.float64)
                        T_mid_l[:2, 3] = 0.5 * (T_cur_l[:2, 3] + T_ab_l[:2, 3])
                        T_mid_l[2, 3] = max(float(T_cur_l[2, 3]), float(T_ab_l[2, 3])) + 0.035
                        T_mid_l[:3, :3] = Slerp(
                            [0.0, 1.0], Rotation.from_matrix([T_cur_l[:3, :3], T_ab_l[:3, :3]])
                        )([0.5])[0].as_matrix()
                        g_mid_l = solve_ik_multi("left", T_mid_l, ctrl.latest()["q"], ctrl.bias, restarts=2)
                        wps = []
                        if g_mid_l is not None:
                            wps.append({**g_mid_l, "head_0": 0.0, "head_1": 0.32})
                        wps.append({**lp_ab, "head_0": 0.0, "head_1": 0.32})
                        ctrl.follow(wps, v=LOAD_V, a=LOAD_A)
                        return True

                    def _left_lower_and_measure():
                        # Verify Left arm STILL holds the socket before lowering into the bin!
                        min_s_gap = sock_top_plan["width"] - 0.014
                        if ctrl.gap("left") < min_s_gap:
                            ctrl.log(f"  {'table-asm' if is_table_center else 'inbin'} {shape}: socket slipped out in transit (gap={ctrl.gap('left')*1e3:.1f}mm); aborting insert!")
                            ctrl.follow([PARK_ARM["left"]], v=ARM_V, a=ARM_A)
                            return None, False
                        lp = inbin["left"]
                        ctrl.servo_tcp("left", lp["T_place"], lp["place"], tol=0.0020, iters=1, v=INSERT_V, a=INSERT_A, settle_s=0.08)
                        Ts_pre = ctrl.tcp("left") @ T_tcp_sock
                        c_pre = Ts_pre[:3, 3] + Ts_pre[:3, :3] @ np.array([0.0, 0.0, 0.5 * SOCK_H])
                        x_proj = Ts_pre[:3, 0].copy(); x_proj[2] = 0.0
                        yaw_s = float(np.arctan2(x_proj[1], x_proj[0])) if np.linalg.norm(x_proj) > 1e-4 else inbin["byaw"]
                        Ts_flat = _socket_up_pose((float(c_pre[0]), float(c_pre[1]), base_z + 0.5 * SOCK_H), yaw_s)
                        ctrl.open_fingers_settled("left", 0.098, clear_gap=sock_top_plan["width"] + 0.016)
                        ctrl.wait_sim(0.08)
                        ctrl.follow([lp["above"]], v=ARM_V, a=ARM_A)
                        Ts_meas = Ts_flat
                        sock_verified = True
                        try:
                            # Relative FP alignment cancels the small common
                            # socket/peg world-frame error. When HEAD already
                            # sees the dropped socket, avoid an extra BEV trip.
                            import os
                            from . import fp_pose as _fp
                            quick_seen = False
                            if not is_table_center and _fp.ENABLED and os.environ.get('ASTRA_FAST_SOCKET_VIEW', '0') == '1':
                                from .calibration import observed_camera
                                obs_q = ctrl.settled_obs(timeout=.18, vel_tol=.05, min_frames=1)
                                cam_q, _ = observed_camera('head', obs_q, ctrl.bias, ctrl.camera_corrections)
                                vis_q, pixels_q = _fp.socket_visibility(
                                    shape, Ts_flat, ctrl.tcp('right') @ T_tcp_peg,
                                    obs_q['rgb']['head'], np.asarray(obs_q['K']['head']), cam_q,
                                )
                                quick_seen = vis_q >= .60 and pixels_q >= 300
                                ctrl.audit('socket_head_check', shape=shape, visible_fraction=vis_q,
                                           accepted=quick_seen, T_socket=Ts_flat)
                            if quick_seen:
                                T_obs, st_obs = Ts_flat, 'up'
                                ctrl.log(f"  socket {shape}: HEAD visible {vis_q:.2f}; relative pose alignment will refine")
                            else:
                                T_obs, st_obs = observe_staging_pad_part(ctrl, "left", "socket", Ts_flat, shape=shape)
                            if T_obs is not None:
                                c_obs = T_obs[:3, 3] + T_obs[:3, :3] @ np.array([0.0, 0.0, 0.5 * SOCK_H])
                                c_flat = Ts_flat[:3, 3] + Ts_flat[:3, :3] @ np.array([0.0, 0.0, 0.5 * SOCK_H])
                                shift = float(np.linalg.norm(c_obs[:2] - c_flat[:2]))
                                # A dead-flat 5mm drop of an already-UP socket can NEVER flip it 180 deg upside down;
                                # 'down' here is purely green-bin shadow hiding the hole edges (Rz=+1.00, shift<35mm)!
                                if st_obs in ("up", "down") and shift < 0.035:
                                    x_o = T_obs[:3, 0].copy(); x_o[2] = 0.0
                                    yaw_o = float(np.arctan2(x_o[1], x_o[0]))
                                    Ts_meas = _socket_up_pose((float(c_obs[0]), float(c_obs[1]), base_z + 0.5 * SOCK_H), yaw_o)
                                    ctrl.log(f"  {'table-asm' if is_table_center else 'inbin'} {shape}: socket measured shift={shift*1e3:.1f}mm (using camera pose)")
                                else:
                                    ctrl.log(f"  {'table-asm' if is_table_center else 'inbin'} {shape}: socket view INVALID (state={st_obs}, shift={shift*1e3:.1f}mm); aborting peg drop!")
                                    sock_verified = False
                            else:
                                ctrl.log(f"  {'table-asm' if is_table_center else 'inbin'} {shape}: socket missing from target slot; aborting peg drop!")
                                sock_verified = False
                        except Exception as exc:  # vision must never crash
                            ctrl.log(f"  {'table-asm' if is_table_center else 'inbin'} {shape}: socket view error {exc!r}; using encoder pose")
                        if sock_verified and (not is_table_center) and slot_state is not None:
                            slot_state["placed"] = True
                        # If Right arm needs a different torso_0 roll than Left arm, lift Left HIGH with slim
                        # closed fingers BEFORE rolling torso_0 (prevents left gripper from dipping into the table
                        # when torso_0=-0.18 drops the left shoulder by 80mm!).
                        high_left = {**READY_ARM["left"], "left_arm_0": -0.45, "left_arm_1": 0.45, "left_arm_3": -1.95, **finger_goal("left", 0.025, ctrl.bias)}
                        if sock_verified and abs(t0_r - t0_l) > 1e-3:
                            ctrl.follow([high_left], v=ARM_V, a=ARM_A)
                            ctrl.move({"torso_0": t0_r}, v=TORSO_V, a=TORSO_A, min_time=0.22)
                        elif sock_verified:
                            ctrl.set_fingers("left", 0.025, duration=0.14)
                        # Position idle LEFT arm at oblique stereo WATCH_LEFT (~24cm +Y of slot) for 4-view Stereo
                        # Pin-Only visual servoing during right-arm insertion (falls back cleanly to PARK_ARM if tight!).
                        left_watch = False
                        if sock_verified:
                            q_wbase = {**ctrl.latest()["q"], "torso_0": t0_r}
                            rem_watch_parts = {
                                pid: (d["T"], d["role"])
                                for pid, d in all_parts.items()
                                if pid not in (sock_det["id"], peg_det["id"])
                            }
                            g_watch = _left_watch_goal(
                                inbin["slot"], base_z, q_wbase, ctrl.bias,
                                right_goals=inbin["right"], table_parts=rem_watch_parts,
                            )
                            if g_watch is not None:
                                ctrl.follow([g_watch], v=ARM_V, a=ARM_A)
                                # Verify live camera pose actually aims at the target slot (never silently wedged!)
                                from .kinematics import camera_pose as _cp_w, project as _pr_w
                                obs_w = ctrl.settled_obs(timeout=0.18, vel_tol=0.05, min_frames=1)
                                cam_w = _cp_w("left", obs_w["q"], ctrl.bias)
                                K_w = np.asarray(obs_w["K"]["left"], dtype=np.float64)
                                tgt_w = np.array([[float(inbin["slot"][0]), float(inbin["slot"][1]), float(base_z) + SOCK_H + 0.020]])
                                uv_w, z_w = _pr_w(K_w, cam_w, tgt_w)
                                in_view = bool(z_w[0] > 0.06 and 40.0 <= uv_w[0, 0] <= 600.0 and 30.0 <= uv_w[0, 1] <= 450.0)
                                ctrl.log(
                                    f"  watch-left {shape}: uv=({uv_w[0,0]:.0f},{uv_w[0,1]:.0f}) z={z_w[0]*1e3:.0f}mm "
                                    f"cam_z={cam_w[2,3]*1e3:.0f}mm ok={in_view}"
                                )
                                left_watch = in_view
                        if not left_watch:
                            ctrl.follow([PARK_ARM["left"]], v=ARM_V, a=ARM_A)
                        return (Ts_meas if sock_verified else None), left_watch

                    if abs(t0_l) > 1e-3 or abs(t0_r) > 1e-3:
                        _left_stage_above()
                        Ts_settled, left_watching = _left_lower_and_measure()
                    else:
                        # Only run left staging & right pick in parallel when assembly spot is strictly on +Y side (zero arm crossing!)
                        if (not is_table_center) and float(inbin["slot"][1]) >= 0.05:
                            _, (ok_r, T_tcp_peg, _pp) = ctrl.parallel(
                                _left_stage_above,
                                lambda: _pick_peg_with_retry(peg_pick_plan, T_peg_prior),
                            )
                        else:
                            ok_r, T_tcp_peg, _pp = _pick_peg_with_retry(peg_pick_plan, T_peg_prior)
                            if ok_r:
                                _left_stage_above()
                        if not ok_r:
                            ctrl.log(f"  inbin {shape}: right peg pick failed; putting socket cleanly back on table")
                            _put_socket_back()
                            return False
                        peg_pick_plan = _pp
                        inbin["peg_gap"] = float(_pp["width"])
                        Ts_settled, left_watching = _left_lower_and_measure()
                    if Ts_settled is None:
                        # Socket failed to land upright in bin -> gently return held blue peg to staging pad (NEVER drop into empty bin!)
                        ctrl.log(f"  inbin {shape}: returning held peg gently to right staging pad")
                        if abs(ctrl.latest()["q"].get("torso_0", 0.0)) > 1e-3:
                            ctrl.move({"torso_0": 0.0}, v=TORSO_V, a=TORSO_A, min_time=0.22)
                        gp_r = peg_pick_plan["goals"]
                        F_ret = peg_pick_plan["frames"]["grasp"].copy(); F_ret[2, 3] += 0.010
                        ctrl.follow([gp_r["lift"], gp_r["hover"]], v=LOAD_V, a=LOAD_A)
                        ctrl.servo_tcp("right", F_ret, gp_r["hover"], tol=0.004, iters=1, v=INSERT_V, a=INSERT_A, settle_s=0.05)
                        ctrl.open_fingers_settled("right", 0.095, clear_gap=peg_pick_plan["width"] + 0.012)
                        ctrl.follow([gp_r["hover"], gp_r["lift"], READY_ARM["right"]], v=ARM_V, a=ARM_A)
                        return False
                    seated = execute_inbin_insertion(
                        ctrl, inbin, Ts_settled, T_tcp_peg, left_watching=left_watching,
                        used_slots=(None if is_table_center else used_slots),
                    )
                    # Real-time HEAD-camera flush verification (head_1=0.32 has unobstructed view of slot!)
                    try:
                        from .tracker import verify_bin_assembly
                        obs_v = ctrl.settled_obs(timeout=0.25, vel_tol=0.05, min_frames=1)
                        v_res = verify_bin_assembly(
                            obs_v, ctrl.bias, ctrl.camera_corrections, Ts_settled, shape,
                            twist_rad=inbin["rot"], is_table_center=is_table_center,
                            used_slots=(None if is_table_center else used_slots),
                        )
                        if v_res["checked"]:
                            ctrl.log(
                                f"  head-verify({v_res.get('n_views',1)}v) {shape}: ok={v_res['ok']} ({v_res['reason']}, "
                                f"iou={v_res['peg_iou']:.2f}, cov={v_res['peg_cov']:.2f}, blue={v_res['blue_px']}px)"
                            )
                            if getattr(ctrl, "tracker", None) is not None:
                                ctrl.tracker.set_vis_event(
                                    head_verify={
                                        "checked": True, "ok": bool(v_res["ok"]),
                                        "iou": round(float(v_res["peg_iou"]), 2),
                                        "cov": round(float(v_res["peg_cov"]), 2),
                                    },
                                    clear_insert=True,
                                )
                            if not v_res["ok"]:
                                # If 3D Stereo Depth + 120N admittance already verified flush seating (seated=True),
                                # only allow HEAD-verify to veto when the peg/socket is actually MISSING (blue<60px),
                                # NOT when the seated pair simply slid 10-15mm across the bin floor during mating!
                                if (not seated) or (not v_res.get("peg_present", True)) or (not v_res.get("sock_present", True)):
                                    seated = False
                            elif v_res["peg_iou"] >= 0.72 and v_res["peg_cov"] >= 0.80:
                                seated = True
                    except Exception as exc:
                        ctrl.log(f"  head-verify {shape}: skipped ({exc!r})")
                    if slot_state is not None:
                        slot_state["verified_flush"] = bool(seated)
                        slot_state["slot_xy"] = inbin["bin_slot"] if is_table_center else inbin["slot"]
                    if is_table_center:
                        delivered = False
                        if seated:
                            delivered = execute_assembled_pair_carry(ctrl, inbin["carry"], Ts_settled, slot_state=slot_state)
                        ctrl.log(
                            f"{'DELIVERED' if seated and delivered else 'FAILED'} {shape} via CENTER-TABLE ASSEMBLY -> {inbin['carry']['side'].upper()} CARRY into slot {slot_index} "
                            f"in {ctrl.sim_time() - t0:.2f}s sim (seated={seated}, carried={delivered})"
                        )
                        return bool(seated and delivered)
                    if abs(t0_l) > 1e-3 or abs(t0_r) > 1e-3:
                        ctrl.move({"torso_0": 0.0}, v=TORSO_V, a=TORSO_A, min_time=0.22)
                    ctrl.log(
                        f"{'DELIVERED' if seated else 'FAILED'} {shape} via DIRECT IN-BIN ASSEMBLY into slot {slot_index} "
                        f"in {ctrl.sim_time() - t0:.2f}s sim (seated={seated})"
                    )
                    return seated
                ctrl.log(f"  inbin {shape}: no joint in-bin slot found; putting socket back down")
            # Put the held socket back gently where it was picked (never slam into table or drop mid-air!)
            if ok_l:
                _put_socket_back()
            _return_unused_peg()
            return False
        # Never fall back to legacy 112mm-drop midair assembly for UP sockets (high bounce risk!)
        ctrl.log(f"  assemble {shape}: UP direct/center-table plan unavailable (sock={sock_top_plan is not None}, peg={peg_prep_plan is not None})")
        return False
    return False
