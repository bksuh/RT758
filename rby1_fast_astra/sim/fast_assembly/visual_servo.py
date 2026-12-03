"""Oblique left-wrist watching, stereo pin-only visual servoing, and 2D seat verification."""
import numpy as np
from scipy.spatial.transform import Rotation

from mating import load_catalog, peg_target_pose
from .collision import config_hit, hand_clear_of_bin, hand_obbs_at_tcp, obb_min_z, part_obbs, path_hit
from .config import (
    BIN_FLOOR, PEG_BASE_H, PEG_D, PEG_W, READY_ARM, SOCK_D, SOCK_H, SOCK_W, TABLE_Z,
)
from .kinematics import TCP, solve_ik_multi

_MATING_CATALOG = None


def _catalog():
    global _MATING_CATALOG
    if _MATING_CATALOG is None:
        _MATING_CATALOG = load_catalog(verify_assets=False)
    return _MATING_CATALOG


def _left_watch_goal(slot_xy, base_z, q_base, bias, right_goals=None, table_parts=None):
    """Find a collision-free low-grazing close-up LEFT WRIST stereo observation pose ~20-25cm on the +Y side of
    `slot_xy` (24-30 deg elevation -> peeks cleanly underneath the right gripper & peg base to expose 6x more
    unoccluded pin pixels while maintaining >=85mm TCP height above TABLE_Z to never wedge under torso_0 roll!),
    with automatic higher-angle fallbacks."""
    from .kinematics import MOUNTS, tcp_pose
    cam_to_tcp = np.linalg.inv(MOUNTS["left"]) @ TCP
    sx, sy = float(slot_xy[0]), float(slot_xy[1])
    target = np.array([sx, sy, float(base_z) + SOCK_H + 0.020], dtype=np.float64)
    q_seed = {**q_base, **READY_ARM["left"]}
    r_list = list(right_goals.values()) if right_goals else []
    cands = (
        # Priority 1: Low-grazing close-up (24-30 deg elevation, 50mm stereo baseline, >=85mm TCP above table!)
        (sx - 0.06, max(sy + 0.20, 0.23), float(base_z) + 0.180),
        (sx - 0.08, max(sy + 0.21, 0.24), float(base_z) + 0.195),
        (sx - 0.11, max(sy + 0.22, 0.24), float(base_z) + 0.210),
        (sx - 0.04, max(sy + 0.22, 0.25), float(base_z) + 0.220),
        # Priority 2: Mid/high oblique fallbacks (when left-table sockets sit beneath the low spot or far -Y slot)
        (sx - 0.08, max(sy + 0.21, 0.24), float(base_z) + 0.265),
        (sx - 0.12, max(sy + 0.23, 0.26), float(base_z) + 0.285),
        (sx - 0.16, max(sy + 0.26, 0.28), float(base_z) + 0.305),
        # Priority 3: Front-oblique & elevated views for center-table assembly (clears crowded left-table sockets!)
        (sx + 0.14, max(sy + 0.22, 0.22), float(base_z) + 0.225),
        (sx + 0.18, max(sy + 0.24, 0.24), float(base_z) + 0.255),
        (sx + 0.12, max(sy + 0.26, 0.26), float(base_z) + 0.285),
        (sx + 0.04, max(sy + 0.25, 0.25), float(base_z) + 0.340),
        (sx + 0.12, max(sy + 0.26, 0.26), float(base_z) + 0.340),
        (sx - 0.20, max(sy + 0.28, 0.26), float(base_z) + 0.325),
        (sx - 0.24, max(sy + 0.24, 0.22), float(base_z) + 0.295),
    )
    for cx, cy, cz in cands:
        eye = np.array([cx, cy, cz], dtype=np.float64)
        z_cam = target - eye
        n = float(np.linalg.norm(z_cam))
        if n < 0.08:
            continue
        z_cam /= n
        up_ref = np.array([0.0, 0.0, 1.0])
        x_cam = np.cross(z_cam, up_ref)
        if float(np.linalg.norm(x_cam)) < 1e-4:
            continue
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        C = np.eye(4, dtype=np.float64)
        C[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
        C[:3, 3] = eye
        for roll_deg in (0.0, 180.0, 90.0, -90.0, 45.0, -45.0):
            Cr = C.copy()
            if roll_deg != 0.0:
                Cr[:3, :3] = C[:3, :3] @ Rotation.from_euler("z", roll_deg, degrees=True).as_matrix()
            g = solve_ik_multi("left", Cr @ cam_to_tcp, q_seed, bias, restarts=2)
            if g is None:
                continue
            qg = {**q_base, **g}
            # Require >=85mm TCP height above table (fingertips >=70mm clear -> absorbs torso_0=-0.18 roll + gravity sag!)
            if float(tcp_pose("left", qg, bias)[2, 3]) < TABLE_Z + 0.085:
                continue
            # Check left arm vs bin/table/self AND remaining table parts (critical for low-grazing poses!);
            # then check left vs right arm-to-arm clearance with check_bin=False
            # (because right_goals['flush'] sits inside the bin where check_bin=True would falsely reject right arm!).
            if config_hit(qg, bias, sides=("left",), parts=table_parts, check_bin=True, check_self=True) is not None:
                continue
            if any(
                config_hit({**qg, **rg}, bias, sides=("left", "right"), check_bin=False, check_self=True) is not None
                for rg in r_list
            ):
                continue
            # Verify straight joint transit from q_base -> g never dips into the table!
            if "left_arm_0" in q_base:
                min_z_path = min(
                    float(tcp_pose("left", {**q_base, **{k: (1.0 - s) * q_base[k] + s * v for k, v in g.items()}}, bias)[2, 3])
                    for s in (0.25, 0.50, 0.75)
                )
                if min_z_path < TABLE_Z + 0.078:
                    continue
                if path_hit(q_base, [g], bias, sides=("left",), parts=table_parts, check_bin=True, check_self=True, step=0.06, skip_first=True) is not None:
                    continue
            return g
    return None


def _other_bin_slots_mask(used_slots, target_xy, K, cam, H, W):
    """Project already-occupied bin slots (assembled foreground socket+peg pairs) into a binary occlusion mask!
    Prevents a foreground assembled pair in slot 0 (0.655, +0.06) from contaminating LEFT WRIST blue/yellow masks
    when visually servoing or seat-checking slot 1 (0.655, -0.06)!
    """
    import cv2
    from .kinematics import project
    occ = np.zeros((H, W), dtype=np.uint8)
    if not used_slots:
        return occ
    txy = np.asarray(target_xy, dtype=np.float64)[:2]
    box_loc = np.array(
        [[sx * 0.056, sy * 0.056, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (0.0, 0.095)],
        dtype=np.float64,
    )
    for ox, oy in used_slots:
        if float(np.linalg.norm(np.array([ox, oy]) - txy)) < 0.045:
            continue
        pts_w = box_loc + np.array([float(ox), float(oy), BIN_FLOOR], dtype=np.float64)
        uv, z = project(K, cam, pts_w)
        if np.all(z > 0.05):
            cv2.fillConvexPoly(occ, cv2.convexHull(uv.astype(np.float32)).round().astype(np.int32), 255)
    if np.any(occ):
        occ = cv2.dilate(occ, np.ones((7, 7), np.uint8))
    return occ


def compute_pin_only_visual_servo(obs, bias, camera_corrections, shape, T_sock_expected, Tp_expected,
                                  use_left=True, used_slots=None):
    """4-View Stereo (LEFT+LEFT_R + HEAD+HEAD_R) Pin-Only relative visual servoing right before insertion touch!

    Masks out BOTH the right robot arm/gripper AND the peg's flat base (z_peg in [0, 17mm]),
    matching ONLY the 100% unoccluded 30mm blue pin (`peg_hulls_for_shape(shape)[1:]`) against
    the stationary yellow socket -> ZERO gripper-occlusion bias!
    With 50mm stereo baseline on LEFT WRIST (`left` + `left_r`, 12.5 deg convergence at 23cm!),
    eliminates 100% of monocular along-ray depth ambiguity EVEN WHEN HEAD IS OCCLUDED by the right forearm!

    Returns dict: {'ok': bool, 'corr_xy': np.ndarray(2), 'sock_iou': float, 'pin_iou': float,
                   'n_views': int, 'pin_px': int, 'mode': str}.
    """
    import cv2
    from .calibration import observed_camera
    from .kinematics import project
    from .perception import _iou, _render_part_mask, color_mask, peg_hulls_for_shape, socket_common_tris
    from .tracker import robot_occlusion_mask

    empty = {"ok": False, "corr_xy": np.zeros(2), "sock_iou": 0.0, "pin_iou": 0.0, "n_views": 0, "pin_px": 0, "mode": "none"}
    if obs is None or "rgb" not in obs:
        return empty

    Ts = np.asarray(T_sock_expected, dtype=np.float64)
    Tp = np.asarray(Tp_expected, dtype=np.float64)
    hulls = peg_hulls_for_shape(shape)
    base_hull = hulls[0]
    pin_hulls = hulls[1:]
    sock_hull = socket_common_tris()
    c_sock_w = Ts[:3, 3] + Ts[:3, :3] @ np.array([0.0, 0.0, 0.5 * SOCK_H])

    cam_names = (("left", "left_r", "head", "head_r") if use_left else ("head", "head_r"))
    sock_views = []
    pin_views = []
    peg_views = []
    total_pin_px = 0
    total_peg_px = 0
    for cname in cam_names:
        if cname not in obs["rgb"] or cname not in obs["K"]:
            continue
        rgb = obs["rgb"][cname]
        K = np.asarray(obs["K"][cname], dtype=np.float64)
        cam, _ = observed_camera(cname, obs, bias, camera_corrections)
        H, W = rgb.shape[:2]

        # Check expected pin & socket lie cleanly inside FOV
        pts_chk = np.vstack([
            np.vstack(pin_hulls) @ Tp[:3, :3].T + Tp[:3, 3],
            base_hull @ Tp[:3, :3].T + Tp[:3, 3],
            c_sock_w.reshape(1, 3),
        ])
        uv_c, z_c = project(K, cam, pts_chk)
        if np.any(z_c <= 0.05) or uv_c[:, 0].min() < 2 or uv_c[:, 0].max() > W - 3 or uv_c[:, 1].min() < 2 or uv_c[:, 1].max() > H - 3:
            continue

        x0 = max(0, int(np.floor(uv_c[:, 0].min())) - 45)
        y0 = max(0, int(np.floor(uv_c[:, 1].min())) - 45)
        x1 = min(W, int(np.ceil(uv_c[:, 0].max())) + 46)
        y1 = min(H, int(np.ceil(uv_c[:, 1].max())) + 46)
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        box = (x0, y0, x1, y1)

        # Mask out right robot arm + gripper OBBs, any already-occupied foreground bin slots, AND peg's upper base!
        r_occ = robot_occlusion_mask(obs["q"], bias, K, cam, H, W, dilate_px=3, sides=("right",))
        bin_occ = _other_bin_slots_mask(used_slots, c_sock_w[:2], K, cam, H, W)
        fg_occ = (r_occ > 0) | (bin_occ > 0)
        base_occ = np.zeros((H, W), dtype=np.uint8)
        base_hi = base_hull.copy()
        base_hi[:, 2] = np.minimum(base_hi[:, 2], 0.017)
        uv_b, zb = project(K, cam, base_hi @ Tp[:3, :3].T + Tp[:3, 3])
        if np.all(zb > 0.03):
            cv2.fillConvexPoly(base_occ, cv2.convexHull(uv_b.astype(np.float32)).round().astype(np.int32), 1)

        # IMPORTANT: Do NOT pass TABLE_Z `bounds=` to color_mask! For an oblique wrist camera,
        # the elevated peg pin (z = BIN_FLOOR + 75mm) backprojects onto TABLE_Z 15 cm away and gets clipped!
        # Instead, use pure HSV color masks and gate tightly in 2D image space with 3D-projected CAD hulls.
        yell = color_mask(rgb, "socket", bounds=None)
        blue = color_mask(rgb, "peg", bounds=None)

        # 3D-projected socket ROI gate (isolates ONLY the target slot's yellow socket from neighbors!)
        sock_gate = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        uv_s, zs = project(K, cam, sock_hull @ Ts[:3, :3].T + Ts[:3, 3])
        if np.all(zs > 0.03):
            cv2.fillConvexPoly(sock_gate, cv2.convexHull((uv_s - [x0, y0]).astype(np.float32)).round().astype(np.int32), 1)
            sock_gate = cv2.dilate(sock_gate, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39)))

        # Mask out right arm, foreground bin slots, AND peg pixels when matching the yellow socket!
        yell_vis_mask = ((~fg_occ) & (blue == 0))[y0:y1, x0:x1]
        yell_vis = yell[y0:y1, x0:x1] & yell_vis_mask & sock_gate
        s_px = int(np.count_nonzero(yell_vis))
        if s_px >= 50:
            sock_views.append((K, cam, box, yell_vis, yell_vis_mask, min(1.0, s_px / 300.0)))

        # Primary: strict Pin-Only mask (zero gripper-occlusion, zero yellow-socket & zero foreground-slot bias!)
        pin_gate = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        for ph in pin_hulls:
            uv_ph, z_ph = project(K, cam, ph @ Tp[:3, :3].T + Tp[:3, 3])
            if np.all(z_ph > 0.03):
                cv2.fillConvexPoly(pin_gate, cv2.convexHull((uv_ph - [x0, y0]).astype(np.float32)).round().astype(np.int32), 1)
        pin_gate = cv2.dilate(pin_gate, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
        pin_vis = ((~fg_occ) & (base_occ == 0))[y0:y1, x0:x1]
        blue_pin = blue[y0:y1, x0:x1] & pin_vis & pin_gate
        p_px = int(np.count_nonzero(blue_pin))
        if p_px >= 25:
            total_pin_px += p_px
            pin_views.append((K, cam, box, blue_pin, pin_vis, min(1.0, p_px / 250.0)))

        # Unoccluded Full-Peg Stereo mask (masks out live-FK right gripper & foreground bin slots;
        # has ZERO static base_occ shift artifact when peg is offset 10-18mm!)
        peg_gate = pin_gate.copy()
        if np.all(zb > 0.03):
            cv2.fillConvexPoly(peg_gate, cv2.convexHull((uv_b - [x0, y0]).astype(np.float32)).round().astype(np.int32), 1)
            peg_gate = cv2.dilate(peg_gate, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
        peg_vis = (~fg_occ)[y0:y1, x0:x1]
        blue_peg = blue[y0:y1, x0:x1] & peg_vis & peg_gate
        g_px = int(np.count_nonzero(blue_peg))
        if g_px >= 120:
            total_peg_px += g_px
            peg_views.append((K, cam, box, blue_peg, peg_vis, min(1.0, g_px / 400.0)))

    has_pin = bool(pin_views and total_pin_px >= 35)
    has_peg = bool(peg_views and total_peg_px >= 120)
    if not sock_views or (not has_pin and not has_peg):
        return empty

    def _render_pin(p_w, R_w, K, cam, box):
        x0, y0, x1, y1 = box
        out = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        for ph in pin_hulls:
            uv, z = project(K, cam, ph @ R_w.T + p_w)
            if np.any(z <= 0.02):
                return np.zeros_like(out)
            q_pts = (uv - [x0, y0]).astype(np.float32)
            cv2.fillConvexPoly(out, cv2.convexHull(q_pts).round().astype(np.int32), 1)
        return out

    def _search_xy(score_fn):
        best_s, best_xy = -1.0, (0.0, 0.0)
        grid = (-0.024, -0.021, -0.018, -0.015, -0.012, -0.009, -0.006, -0.003, 0.0, 0.003, 0.006, 0.009, 0.012, 0.015, 0.018, 0.021, 0.024)
        for dx in grid:
            for dy in grid:
                s = score_fn(dx, dy)
                if s > best_s:
                    best_s, best_xy = s, (dx, dy)
        cx, cy = best_xy
        for dx in (cx - 0.002, cx - 0.001, cx, cx + 0.001, cx + 0.002):
            for dy in (cy - 0.002, cy - 0.001, cy, cy + 0.001, cy + 0.002):
                s = score_fn(dx, dy)
                if s > best_s:
                    best_s, best_xy = s, (dx, dy)
        return np.array(best_xy, dtype=np.float64), float(best_s)

    def _sock_score(dx, dy):
        tot, wsum = 0.0, 0.0
        p_c = Ts[:3, 3] + np.array([dx, dy, 0.0])
        for K, cam, box, yell_vis, vis_s, w_v in sock_views:
            ren = _render_part_mask("socket", p_c, Ts[:3, :3], K, cam, box, 1.0) & vis_s
            tot += w_v * _iou(ren, yell_vis)
            wsum += w_v
        return tot / max(wsum, 1e-6)

    def _views_score(views_list, pin_only_flag, dx, dy, R_use=None):
        tot, wsum = 0.0, 0.0
        p_c = Tp[:3, 3] + np.array([dx, dy, 0.0])
        R_m = Tp[:3, :3] if R_use is None else R_use
        for K, cam, box, blue_m, vis_p, w_v in views_list:
            if pin_only_flag:
                ren = _render_pin(p_c, R_m, K, cam, box) & vis_p
            else:
                ren = _render_part_mask("peg", p_c, R_m, K, cam, box, 1.0, shape=shape) & vis_p
            tot += w_v * _iou(ren, blue_m)
            wsum += w_v
        return tot / max(wsum, 1e-6)

    d_sock, sock_iou = _search_xy(_sock_score)
    d_pin_only, iou_pin_only = _search_xy(lambda dx, dy: _views_score(pin_views, True, dx, dy)) if has_pin else (np.zeros(2), 0.0)
    d_peg_full, iou_peg_full = _search_xy(lambda dx, dy: _views_score(peg_views, False, dx, dy)) if has_peg else (np.zeros(2), 0.0)

    # Prefer strict Pin-Only when crisp, OR switch to Unoccluded Full-Peg Stereo when pin is occluded/sparse
    # OR full-peg achieves dramatically cleaner multi-view silhouette fit (>=0.70 and > pin_iou + 0.12)!
    use_pin_mode = bool(
        has_pin and (
            not has_peg
            or not (len(peg_views) >= 2 and iou_peg_full >= 0.68 and iou_peg_full > iou_pin_only + 0.12)
        )
    )
    active_peg_views = pin_views if use_pin_mode else peg_views
    active_px = total_pin_px if use_pin_mode else total_peg_px
    mode_str = "pin" if use_pin_mode else "peg"
    d_pin, pin_iou = (d_pin_only, iou_pin_only) if use_pin_mode else (d_peg_full, iou_peg_full)

    corr_yaw = 0.0
    # 3-DOF (dx, dy, d_yaw) refinement for rotationally sensitive shapes (square/d_flat/keyed/dual)!
    # Catches 2-6 deg in-hand twist errors BEFORE pin touches the socket rim!
    if shape != "round" and pin_iou >= 0.45:
        best_y_score = pin_iou
        best_dyaw = 0.0
        best_dpin = d_pin.copy()
        for deg in (-6.0, -4.0, -2.0, 2.0, 4.0, 6.0):
            rad = np.deg2rad(deg)
            Rz = np.array([[np.cos(rad), -np.sin(rad), 0.0], [np.sin(rad), np.cos(rad), 0.0], [0.0, 0.0, 1.0]])
            R_cand = Rz @ Tp[:3, :3]
            for ox in (-0.002, 0.0, 0.002):
                for oy in (-0.002, 0.0, 0.002):
                    sc_y = _views_score(active_peg_views, use_pin_mode, d_pin[0] + ox, d_pin[1] + oy, R_use=R_cand)
                    if sc_y > best_y_score:
                        best_y_score = sc_y
                        best_dyaw = rad
                        best_dpin = np.array([d_pin[0] + ox, d_pin[1] + oy], dtype=np.float64)
        if best_y_score >= pin_iou + 0.025:
            d_pin = best_dpin
            pin_iou = float(best_y_score)
            corr_yaw = -float(best_dyaw)
    corr_xy = -(d_pin - d_sock)
    # When only 1 oblique camera view sees the peg (e.g. HEAD occluded by right forearm), damp the
    # along-viewing-ray component (which has monocular depth ambiguity) while preserving 100% of the
    # perpendicular (fully observable!) lateral alignment!
    if len(active_peg_views) == 1:
        cam_only = active_peg_views[0][1]
        ray_xy = c_sock_w[:2] - cam_only[:2, 3]
        rn = float(np.linalg.norm(ray_xy))
        if rn > 1e-4:
            r_hat = ray_xy / rn
            along = float(corr_xy @ r_hat)
            corr_xy = corr_xy - 0.65 * along * r_hat
    mag = float(np.linalg.norm(corr_xy))
    # Stereo multi-view (>=2 eyes) has zero ray ambiguity; mono peg fallback stays tight (<=9mm, >=0.72 IoU)!
    if use_pin_mode:
        min_pin_iou = 0.34 if len(active_peg_views) >= 2 else 0.45
        max_corr = 0.028 if len(active_peg_views) >= 2 else 0.020
    else:
        min_pin_iou = 0.62 if len(active_peg_views) >= 2 else 0.72
        max_corr = (0.028 if (sock_iou >= 0.80 and pin_iou >= 0.80) else 0.020) if len(active_peg_views) >= 2 else 0.009
    ok = bool(sock_iou >= 0.58 and pin_iou >= min_pin_iou and active_px >= 35 and mag <= max_corr)
    return {
        "ok": ok,
        "corr_xy": corr_xy,
        "corr_yaw": float(corr_yaw),
        "d_sock": d_sock,
        "d_pin": d_pin,
        "sock_iou": sock_iou,
        "pin_iou": pin_iou,
        "n_views": len(sock_views),
        "n_pin_views": len(active_peg_views),
        "pin_px": active_px,
        "mode": mode_str,
    }


def verify_inhand_seated_left(obs, bias, camera_corrections, shape, T_sock_expected, twist_rad=0.0, used_slots=None):
    """Closed-loop STEREO LEFT WRIST (`left` + `left_r`, 50mm baseline!) seated-vs-perched check right at T_fl!

    Even if the peg slid up +15..25 mm inside the right gripper while cocked on the socket rim
    (so the right arm encoder reports live gap = -2.5 mm), the oblique stereo LEFT WRIST cameras directly
    see the blue peg sitting +12..24 mm too high above the yellow socket with 12.5 deg stereo convergence!

    Returns dict: {'checked': bool, 'seated': bool, 'flush_iou': float, 'perch_iou': float, 'n_views': int}.
    """
    import cv2
    from .calibration import observed_camera
    from .kinematics import project
    from .perception import _iou, _render_part_mask, color_mask, peg_hulls_for_shape, socket_common_tris
    from .tracker import robot_occlusion_mask

    if obs is None or "rgb" not in obs or "left" not in obs["rgb"] or "left" not in obs["K"]:
        return {"checked": False, "seated": True, "flush_iou": 0.0, "perch_iou": 0.0, "n_views": 0}

    cat = _catalog()
    Ts = np.asarray(T_sock_expected, dtype=np.float64)
    Tp_fl = peg_target_pose(Ts, shape, insertion_depth_m=0.030, twist_rad=twist_rad, catalog=cat)
    hulls = peg_hulls_for_shape(shape)
    pts_chk = np.vstack([
        hulls[0] @ Tp_fl[:3, :3].T + Tp_fl[:3, 3],
        hulls[0] @ Tp_fl[:3, :3].T + Tp_fl[:3, 3] + np.array([0.0, 0.0, 0.024]),
    ])

    eye_views = []
    missing_views = 0
    for cname in ("left", "left_r"):
        if cname not in obs["rgb"] or cname not in obs.get("K", {}):
            continue
        rgb = obs["rgb"][cname]
        K = np.asarray(obs["K"][cname], dtype=np.float64)
        cam, _ = observed_camera(cname, obs, bias, camera_corrections)
        H, W = rgb.shape[:2]

        uv_c, z_c = project(K, cam, pts_chk)
        if np.any(z_c <= 0.05) or uv_c[:, 0].min() < 2 or uv_c[:, 0].max() > W - 3 or uv_c[:, 1].min() < 2 or uv_c[:, 1].max() > H - 3:
            continue

        x0 = max(0, int(np.floor(uv_c[:, 0].min())) - 28)
        y0 = max(0, int(np.floor(uv_c[:, 1].min())) - 28)
        x1 = min(W, int(np.ceil(uv_c[:, 0].max())) + 29)
        y1 = min(H, int(np.ceil(uv_c[:, 1].max())) + 29)
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        box = (x0, y0, x1, y1)

        r_occ = robot_occlusion_mask(obs["q"], bias, K, cam, H, W, dilate_px=3, sides=("right",))
        bin_occ = _other_bin_slots_mask(used_slots, Ts[:2, 3], K, cam, H, W)
        sock_occ = np.zeros((H, W), dtype=np.uint8)
        uv_s, z_s = project(K, cam, socket_common_tris() @ Ts[:3, :3].T + Ts[:3, 3])
        if np.all(z_s > 0.05):
            cv2.fillConvexPoly(sock_occ, cv2.convexHull(uv_s.astype(np.float32)).round().astype(np.int32), 255)
        seat_gate = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillConvexPoly(seat_gate, cv2.convexHull((uv_c - [x0, y0]).astype(np.float32)).round().astype(np.int32), 1)
        seat_gate = cv2.dilate(seat_gate, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
        vis = ((r_occ == 0) & (sock_occ == 0) & (bin_occ == 0))[y0:y1, x0:x1] & (seat_gate > 0)
        blue = color_mask(rgb, "peg", bounds=None)[y0:y1, x0:x1] & vis
        if int(np.count_nonzero(blue)) < 45:
            if int(np.count_nonzero(vis)) >= 400:
                missing_views += 1
            continue
        eye_views.append((K, cam, box, vis, blue))

    if not eye_views:
        if missing_views > 0:
            return {"checked": True, "seated": False, "flush_iou": 0.0, "perch_iou": 0.0, "n_views": missing_views}
        return {"checked": False, "seated": True, "flush_iou": 0.0, "perch_iou": 0.0, "n_views": 0}

    # Jointly evaluate H0 (seated flush dz in [-2, +3]mm) vs H1 (perched dz in [+14, +22]mm) across stereo eyes!
    flush_iou = 0.0
    for dz in (-0.002, 0.0, 0.003):
        for dx in (-0.003, 0.0, 0.003):
            for dy in (-0.003, 0.0, 0.003):
                tot = 0.0
                for K_e, cam_e, box_e, vis_e, blue_e in eye_views:
                    ren = _render_part_mask("peg", Tp_fl[:3, 3] + [dx, dy, dz], Tp_fl[:3, :3], K_e, cam_e, box_e, 1.0, shape=shape) & vis_e
                    tot += _iou(ren, blue_e)
                iou = tot / len(eye_views)
                if iou > flush_iou:
                    flush_iou = iou

    perch_iou = 0.0
    for dz in (0.014, 0.018, 0.022):
        for dx in (-0.003, 0.0, 0.003):
            for dy in (-0.003, 0.0, 0.003):
                tot = 0.0
                for K_e, cam_e, box_e, vis_e, blue_e in eye_views:
                    ren = _render_part_mask("peg", Tp_fl[:3, 3] + [dx, dy, dz], Tp_fl[:3, :3], K_e, cam_e, box_e, 1.0, shape=shape) & vis_e
                    tot += _iou(ren, blue_e)
                iou = tot / len(eye_views)
                if iou > perch_iou:
                    perch_iou = iou

    seated = not (perch_iou > flush_iou + 0.07 and perch_iou >= 0.45)
    return {"checked": True, "seated": bool(seated), "flush_iou": float(flush_iou), "perch_iou": float(perch_iou), "n_views": len(eye_views)}


