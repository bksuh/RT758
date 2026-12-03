"""Publication-grade QHD (2560x1440) HUD sidebar & 6D pose overlay renderer."""
import os
import cv2
import numpy as np

from .config import (
    BIN_FLOOR, BIN_SLOTS, PEG_BASE_H, PEG_D, PEG_PIN_H, PEG_W, SHAPES, SOCK_D, SOCK_H, SOCK_W,
)
from .kinematics import ARM, camera_pose, measured_gap, project
from .multiview_id import centre_from_pose

_BOX_EDGES = (
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
_SHORT_SHAPE = {"round": "rnd", "square": "sqr", "d_flat": "dfl", "keyed": "key", "dual": "dua"}
_SHORT_STATE = {"up": "U", "down": "D", "side": "S"}
_SHAPE_HDR = ("R", "S", "D", "K", "2")
_FONT_CACHE = {}


def _hud_font(kind="sans_bold", size=20):
    """Load and cache crisp TrueType fonts (Go Sans / Go Mono) for QHD 2560x1440 HUD & overlays."""
    key = (kind, int(size))
    f = _FONT_CACHE.get(key)
    if f is not None:
        return f
    from PIL import ImageFont
    candidates = {
        "sans_bold": (
            "/usr/share/fonts/fonts-go/Go-Bold.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ),
        "sans_med": (
            "/usr/share/fonts/fonts-go/Go-Medium.ttf",
            "/usr/share/fonts/fonts-go/Go-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ),
        "mono_bold": (
            "/usr/share/fonts/fonts-go/Go-Mono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/fonts-go/Go-Bold.ttf",
        ),
        "mono": (
            "/usr/share/fonts/fonts-go/Go-Mono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/fonts-go/Go-Regular.ttf",
        ),
    }.get(kind, ("/usr/share/fonts/fonts-go/Go-Bold.ttf",))
    for path in candidates:
        if os.path.exists(path):
            try:
                f = ImageFont.truetype(path, int(max(8, size)))
                _FONT_CACHE[key] = f
                return f
            except Exception:
                continue
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def draw_pose_overlay(rgb_img, tracks, obs, bias, cam_corr, cam_name, snap=None):
    """Project policy-estimated 6D part poses, CNN 3D facing arrows, crisp TrueType confidence/view badges,
    and active 3D Stereo-ICP / target-slot telemetry directly onto an RGB frame (supports native 640x480 OR 960x720 QHD!)."""
    if obs is None or "K" not in obs or cam_name not in obs["K"]:
        return rgb_img
    out = rgb_img.copy()
    H, W = out.shape[:2]
    sx_k = float(W) / 640.0
    sy_k = float(H) / 480.0
    K = np.asarray(obs["K"][cam_name], dtype=np.float64).copy()
    if abs(sx_k - 1.0) > 1e-3 or abs(sy_k - 1.0) > 1e-3:
        K[0, :] *= sx_k
        K[1, :] *= sy_k
    cam = camera_pose(cam_name, obs["q"], bias or {})
    if cam_corr and cam_name in cam_corr:
        cam = cam @ np.asarray(cam_corr[cam_name], dtype=np.float64)

    # Filter out ghosts (unseen>=3 or CNN empty>=2) & deduplicate overlapping same-role table boxes (<38mm)
    active_trks = []
    drawn_xy = {"socket": [], "peg": []}
    ordered = sorted(
        list(tracks or ()),
        key=lambda t: (
            1 if t.get("status") == "assembled" else 0,
            float(t.get("last_seen_t", 0.0)),
            float(t.get("cnn_prob", 0.0)),
            int(t.get("total_views", 0)),
        ),
        reverse=True,
    )
    for tr in ordered:
        status = tr.get("status", "table")
        if status not in ("table", "assembled"):
            continue
        if status == "table":
            if not tr.get("bev_visible", True):
                continue
            if int(tr.get("unseen_count", 0)) >= 3 or int(tr.get("mv_empty_count", 0)) >= 2:
                continue
            T_chk = np.asarray(tr["T"], dtype=np.float64)
            xy = T_chk[:2, 3]
            role = tr.get("role", "peg")
            if any(float(np.linalg.norm(xy - prev)) < 0.038 for prev in drawn_xy[role]):
                continue
            drawn_xy[role].append(xy)
        active_trks.append(tr)

    line_scale = max(1, int(round(sx_k)))
    badges = []
    for tr in active_trks:
        status = tr.get("status", "table")
        T = np.asarray(tr["T"], dtype=np.float64)
        R, p = T[:3, :3], T[:3, 3]
        role = tr.get("role", "peg")
        occluded = bool(tr.get("occluded", False))

        if role == "socket":
            hx, hy, hz = 0.5 * SOCK_W, 0.5 * SOCK_D, SOCK_H
            box_col = (74, 238, 128) if status == "assembled" else ((185, 180, 95) if occluded else (255, 224, 66))
            z_len = SOCK_H + 0.014
        else:
            hx, hy, hz = 0.5 * PEG_W, 0.5 * PEG_D, PEG_BASE_H
            box_col = (74, 238, 128) if status == "assembled" else ((115, 175, 215) if occluded else (56, 228, 255))
            z_len = PEG_BASE_H + PEG_PIN_H

        corners_loc = np.array([
            [sx * hx, sy * hy, sz]
            for sz in (0.0, hz) for sy in (-1.0, 1.0) for sx in (-1.0, 1.0)
        ], dtype=np.float64)
        corners_w = corners_loc @ R.T + p
        uv, z = project(K, cam, corners_w)
        if np.any(z <= 0.04):
            continue
        if uv[:, 0].max() < 0 or uv[:, 0].min() >= W or uv[:, 1].max() < 0 or uv[:, 1].min() >= H:
            continue

        pts = uv.round().astype(np.int32)
        thick = max(1, line_scale) if occluded else max(2, int(round(2.0 * sx_k)))
        for i0, i1 in _BOX_EDGES:
            cv2.line(out, tuple(pts[i0]), tuple(pts[i1]), box_col, thick, cv2.LINE_AA)

        # Draw local XYZ triad from base center: +X (Red), +Y (Green), +Z 6D opening/pin axis
        orig_w = p + R @ np.array([0.0, 0.0, 0.5 * hz])
        ax_pts = np.vstack([
            orig_w,
            orig_w + R[:, 0] * 0.026,
            orig_w + R[:, 1] * 0.022,
            p + R[:, 2] * z_len,
        ])
        auv, az = project(K, cam, ax_pts)
        if np.all(az > 0.04):
            ap = auv.round().astype(np.int32)
            t_ax = max(2, int(round(2.0 * sx_k)))
            cv2.line(out, tuple(ap[0]), tuple(ap[1]), (255, 72, 72), t_ax, cv2.LINE_AA)
            cv2.line(out, tuple(ap[0]), tuple(ap[2]), (72, 245, 110), t_ax, cv2.LINE_AA)
            z_col = (255, 78, 224) if role == "socket" else (255, 130, 48)
            cv2.arrowedLine(out, tuple(ap[0]), tuple(ap[3]), z_col, t_ax, cv2.LINE_AA, tipLength=0.25)

        # Draw CNN mv_facing 3D unit vector arrow (bright Cyan) alongside 6D +Z!
        mv_f = tr.get("mv_facing")
        if status == "table" and mv_f is not None and len(mv_f) == 3:
            fv = np.asarray(mv_f, dtype=np.float64)
            fn = float(np.linalg.norm(fv))
            if fn > 0.5:
                fv /= fn
                f_pts = np.vstack([orig_w, orig_w + fv * 0.036])
                fuv, fz = project(K, cam, f_pts)
                if np.all(fz > 0.04):
                    fp = fuv.round().astype(np.int32)
                    cv2.arrowedLine(out, tuple(fp[0]), tuple(fp[1]), (0, 245, 255), max(2, int(round(2.0 * sx_k))), cv2.LINE_AA, tipLength=0.28)

        # Collect badge for batched crisp TrueType PIL rendering
        sh = _SHORT_SHAPE.get(tr.get("label", "unknown"), "-")
        st = _SHORT_STATE.get(tr.get("state", ""), "?")
        prob = int(round(100.0 * float(tr.get("cnn_prob", 0.0))))
        nv = int(tr.get("total_views", 0))
        if status == "assembled":
            tag = f"{tr.get('uid', '?')}:{sh} [OK]"
        elif prob > 0 and nv > 0:
            tag = f"{tr.get('uid', '?')}:{sh}({st}) {prob}% v{nv}"
        else:
            tag = f"{tr.get('uid', '?')}:{sh}({st})"
        badges.append((int(pts[:, 0].min()), int(pts[:, 1].min()), tag, box_col))

    # Overlay active target slot crosshair & live 3D Stereo-ICP correction arrow during insertion!
    if snap and cam_name in ("head", "left"):
        act = snap.get("active_slot")
        if act and act.get("xyz") is not None:
            c_w = np.asarray(act["xyz"], dtype=np.float64).reshape(1, 3)
            cuv, cz = project(K, cam, c_w)
            if cz[0] > 0.05:
                cx, cy = int(round(cuv[0, 0])), int(round(cuv[0, 1]))
                if 10 <= cx < W - 10 and 10 <= cy < H - 10:
                    rad = int(round(11 * sx_k))
                    t_c = max(2, int(round(2.0 * sx_k)))
                    cv2.circle(out, (cx, cy), rad, (74, 248, 140), t_c, cv2.LINE_AA)
                    cv2.drawMarker(out, (cx, cy), (74, 248, 140), cv2.MARKER_CROSS, int(round(14 * sx_k)), max(1, line_scale), cv2.LINE_AA)
                    pvs = snap.get("pin_vs")
                    if pvs and pvs.get("corr_mm") is not None:
                        dx_m = float(pvs["corr_mm"][0]) * 1e-3
                        dy_m = float(pvs["corr_mm"][1]) * 1e-3
                        tip_w = c_w + np.array([[dx_m * 3.0, dy_m * 3.0, 0.035]])
                        tuv, tz = project(K, cam, tip_w)
                        if tz[0] > 0.05:
                            tx2, ty2 = int(round(tuv[0, 0])), int(round(tuv[0, 1]))
                            cv2.arrowedLine(out, (cx, cy), (tx2, ty2), (0, 255, 190), max(2, int(round(2.2 * sx_k))), cv2.LINE_AA, tipLength=0.30)

    # Render all floating labels in one crisp TrueType PIL pass (anti-aliased rounded dark pills!)
    if badges:
        from PIL import Image, ImageDraw
        pil = Image.fromarray(out).convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        f_tag = _hud_font("mono_bold", max(12, int(round(13 * sx_k))))
        pad_x = max(5, int(round(6 * sx_k)))
        pad_y = max(2, int(round(3 * sx_k)))
        top_safe = int(round(48 * sx_k))  # stay below panel title banner
        for bx_min, by_min, tag, col in badges:
            bb = dr.textbbox((0, 0), tag, font=f_tag)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            rw, rh = tw + 2 * pad_x, th + 2 * pad_y
            x0 = int(np.clip(bx_min, 6, max(6, W - rw - 6)))
            y0 = int(np.clip(by_min - rh - 5, top_safe, max(top_safe, H - rh - 6)))
            dr.rounded_rectangle(
                [x0, y0, x0 + rw, y0 + rh],
                radius=max(4, int(round(5 * sx_k))),
                fill=(12, 16, 24, 212),
                outline=(col[0], col[1], col[2], 220),
                width=max(1, int(round(1.2 * sx_k))),
            )
            dr.text((x0 + pad_x - bb[0], y0 + pad_y - bb[1]), tag, font=f_tag, fill=(col[0], col[1], col[2], 255))
        out = np.asarray(Image.alpha_composite(pil, ov).convert("RGB"))
    return out


def render_hud_sidebar(snap, q_dict, wall_s, sim_s, height=1440, width=640):
    """Render a crisp publication-grade QHD (640x1440, scalable to any 16:9 height) Live Perception &
    Mission HUD sidebar using TrueType anti-aliased typography (zero ground truth)."""
    from PIL import Image, ImageDraw

    snap = snap or {}
    W, H = int(width), int(height)
    s = float(H) / 1440.0
    sx = float(W) / 640.0

    def px(v):
        return int(round(v * sx))

    def py(v):
        return int(round(v * s))

    def fs(v):
        return max(9, int(round(v * min(s, sx))))

    # Crisp dark-slate research UI palette
    C_BG = (13, 17, 24)
    C_CARD = (21, 28, 40)
    C_CARD_HDR = (26, 35, 50)
    C_BORDER = (44, 58, 80)
    C_MUTED = (138, 152, 174)
    C_DIM = (90, 102, 122)
    C_TEXT = (236, 242, 250)
    C_CYAN = (56, 216, 255)
    C_GOLD = (255, 216, 76)
    C_GREEN = (74, 238, 134)
    C_RED = (255, 104, 114)
    C_AMBER = (255, 190, 74)

    img = Image.new("RGB", (W, H), C_BG)
    dr = ImageDraw.Draw(img)

    f_title = _hud_font("sans_bold", fs(25))
    f_score = _hud_font("mono_bold", fs(26))
    f_sub = _hud_font("sans_med", fs(14))
    f_sec = _hud_font("sans_bold", fs(16))
    f_mono_lg = _hud_font("mono_bold", fs(18))
    f_mono = _hud_font("mono_bold", fs(15))
    f_mono_sm = _hud_font("mono", fs(14))
    f_cell = _hud_font("mono_bold", fs(14))
    f_small = _hud_font("sans_med", fs(13))

    def _card(x0, y0, x1, y1, fill=C_CARD, outline=C_BORDER, r=14):
        dr.rounded_rectangle([px(x0), py(y0), px(x1), py(y1)], radius=max(4, py(r)), fill=fill, outline=outline, width=max(1, py(1.5)))

    def _text(x, y, txt, font, fill=C_TEXT, anchor="la"):
        dr.text((px(x), py(y)), str(txt), font=font, fill=fill, anchor=anchor)

    def _bar(x0, y0, w, h, frac, fg, bg=(34, 43, 58)):
        rad = max(3, py(h * 0.48))
        dr.rounded_rectangle([px(x0), py(y0), px(x0 + w), py(y0 + h)], radius=rad, fill=bg)
        fw = max(0.0, min(1.0, float(frac))) * w
        if fw >= 3.0:
            dr.rounded_rectangle([px(x0), py(y0), px(x0 + fw), py(y0 + h)], radius=rad, fill=fg)

    # ── 1. HEADER, BUDGET BAR & 5-SHAPE TIMELINE (y: 14..228) ────────────
    assembled = snap.get("assembled", [])
    asm_times = snap.get("assembled_times") or {}
    score = len(assembled)
    phase = str(snap.get("phase", "starting"))
    budget_s = max(10.0, float(snap.get("wall_budget_s") or 300.0))
    rtf = sim_s / max(wall_s, 1e-3)
    _card(16, 14, 624, 228, fill=C_CARD_HDR, outline=(60, 82, 114), r=16)

    _text(34, 26, "RB-Y1 FAST ASSEMBLY", f_title, C_CYAN)
    _text(34, 56, "6-Cam Stereo-ICP  ·  30Hz Admittance  ·  Zero-GT", f_sub, C_MUTED)

    sc_fg = C_GREEN if score >= 3 else (C_GOLD if score >= 1 else C_TEXT)
    sc_bg = (22, 74, 46) if score >= 3 else ((72, 60, 22) if score >= 1 else (36, 46, 64))
    _card(466, 22, 608, 72, fill=sc_bg, outline=sc_fg, r=12)
    _text(537, 47, f"{score}/5 BIN", f_score, sc_fg, anchor="mm")

    # 3 crisp monospace clock tiles: WALL / SIM / RTF
    for idx_m, (mlbl, mval, mcol) in enumerate((
        ("WALL", f"{wall_s:5.1f}s", C_TEXT),
        ("SIM", f"{sim_s:5.1f}s", C_CYAN),
        ("RTF", f"{rtf:4.2f}x", C_GREEN if rtf >= 0.55 else C_AMBER),
    )):
        mx0 = 34 + idx_m * 194
        _card(mx0, 82, mx0 + 182, 120, fill=(16, 22, 32), outline=(40, 52, 72), r=9)
        _text(mx0 + 12, 101, mlbl, f_small, C_MUTED, anchor="lm")
        _text(mx0 + 170, 101, mval, f_mono_lg, mcol, anchor="rm")

    # Budget progress bar + Phase strip
    frac_b = min(1.0, wall_s / budget_s)
    b_col = C_RED if frac_b > 0.88 else (C_AMBER if frac_b > 0.70 else C_CYAN)
    _bar(34, 128, 574, 8, frac_b, b_col, bg=(18, 25, 36))
    _card(34, 142, 608, 172, fill=(17, 23, 34), outline=(52, 66, 90), r=8)
    _text(46, 157, "PHASE", f_small, C_MUTED, anchor="lm")
    _text(112, 157, phase[:39], f_mono, C_GOLD, anchor="lm")

    # 5-Shape Timeline Chips: [RND] [SQR] [DFL] [KEY] [DUA] with completion timestamps!
    act_shape = (snap.get("active_slot") or {}).get("shape")
    for si, sh_n in enumerate(SHAPES):
        cx0 = 34 + si * 116
        done_s = sh_n in assembled
        is_act = (sh_n == act_shape) and (not done_s)
        c_bg = (22, 84, 48) if done_s else ((78, 58, 20) if is_act else (18, 24, 34))
        c_bd = C_GREEN if done_s else (C_GOLD if is_act else (44, 54, 72))
        c_tx = (185, 255, 205) if done_s else (C_GOLD if is_act else C_DIM)
        _card(cx0, 180, cx0 + 108, 218, fill=c_bg, outline=c_bd, r=8)
        short_u = _SHORT_SHAPE[sh_n].upper()
        if done_s and sh_n in asm_times:
            _text(cx0 + 54, 192, short_u, f_cell, c_tx, anchor="mm")
            _text(cx0 + 54, 208, f"{int(asm_times[sh_n])}s", f_small, C_GREEN, anchor="mm")
        elif done_s:
            _text(cx0 + 54, 199, f"{short_u} OK", f_cell, c_tx, anchor="mm")
        elif is_act:
            _text(cx0 + 54, 199, f"{short_u} ..", f_cell, c_tx, anchor="mm")
        else:
            _text(cx0 + 54, 199, short_u, f_cell, c_tx, anchor="mm")

    # ── 2. GRIPPERS & PERCEPTION ENGINE CARD (y: 238..372) ─────────────────
    _card(16, 238, 624, 372, r=14)
    if q_dict:
        bias_h = snap.get("bias") or {}
        gl = float(measured_gap("left", q_dict, bias_h)) * 1e3
        gr = float(measured_gap("right", q_dict, bias_h)) * 1e3
    else:
        gl, gr = 0.0, 0.0

    for idx_g, (lbl_g, val_g, col_g) in enumerate((("LEFT GRIPPER", gl, C_GOLD), ("RIGHT GRIPPER", gr, C_CYAN))):
        gx = 34 + idx_g * 296
        _text(gx, 250, lbl_g, f_small, C_MUTED)
        _text(gx + 276, 248, f"{val_g:4.1f} mm", f_mono, col_g, anchor="ra")
        _bar(gx, 272, 276, 12, val_g / 100.0, col_g)

    dr.line([px(34), py(296), px(606), py(296)], fill=(38, 50, 68), width=max(1, py(1)))
    mv = snap.get("mv_stats") or {}
    if mv:
        _text(34, 306, f"CNN fa_multiview ({mv.get('device', '?').upper()})", f_sec, C_CYAN)
        _text(606, 306, f"{mv.get('infer_ms', 0):.1f} ms", f_mono, C_GREEN, anchor="ra")
        _text(34, 330, f"frames {mv.get('frames', 0):4d}   ·   views {mv.get('views', 0):4d}   ·   6D-refits {mv.get('refits', 0):2d}", f_mono_sm, C_TEXT)
    else:
        _text(34, 308, "CNN fa_multiview", f_sec, C_MUTED)
        _text(606, 308, "warming up...", f_mono_sm, C_DIM, anchor="ra")
    st_v = snap.get("stereo_vis") or {}
    if st_v:
        _text(34, 350, f"STEREO TRT FP16 ({st_v.get('cam','L')}) · {st_v.get('ms',35):.0f}ms · {st_v.get('calls',0)} frames", f_small, (125, 232, 195))
    else:
        _text(34, 350, "STEREO: Fast-FoundationStereo TRT FP16 (480x640 · L+H Fusion)", f_small, (125, 220, 195))

    # ── 3. 5x5 BAYESIAN POSTERIOR HEATMAP CARDS (Sockets + Pegs) ───────────
    trks = snap.get("tracks") or []
    socks = sorted([t for t in trks if t.get("role") == "socket"], key=lambda t: t.get("uid", ""))
    pegs = sorted([t for t in trks if t.get("role") == "peg"], key=lambda t: t.get("uid", ""))

    def _draw_prob_card(title, rows, y_top, title_col):
        y_bot = y_top + 224
        _card(16, y_top, 624, y_bot, r=14)
        _text(34, y_top + 12, title, f_sec, title_col)
        for ci, hch in enumerate(_SHAPE_HDR):
            _text(198 + ci * 58 + 25, y_top + 20, hch, f_mono, C_MUTED, anchor="mm")
        _text(552, y_top + 20, "STATE / V", f_small, C_MUTED, anchor="mm")
        dr.line([px(34), py(y_top + 36), px(606), py(y_top + 36)], fill=(38, 50, 68), width=max(1, py(1)))

        ry = y_top + 44
        for row_i in range(5):
            cy_mid = ry + 15
            if row_i < len(rows):
                t = rows[row_i]
                uid = t.get("uid", "?")
                status = t.get("status", "table")
                st = _SHORT_STATE.get(t.get("state", ""), "?")
                sh = _SHORT_SHAPE.get(t.get("label", "unknown"), "-")
                nv = int(t.get("total_views", 0))
                probs = t.get("probs") or [0.2] * 5
                is_ghost = (status == "table") and (int(t.get("unseen_count", 0)) >= 3 or int(t.get("mv_empty_count", 0)) >= 2)
                u_col = C_GREEN if status == "assembled" else (C_DIM if is_ghost else C_TEXT)
                _text(34, cy_mid, f"{uid}:{sh}", f_mono, u_col, anchor="lm")

                if status in ("assembled", "in_bin"):
                    _card(198, ry + 2, 484, ry + 28, fill=(24, 92, 52), outline=C_GREEN, r=7)
                    _text(341, cy_mid, "IN BIN" if status == "in_bin" else "ASSEMBLED", f_mono, (185, 255, 205), anchor="mm")
                elif status.startswith("held"):
                    _card(198, ry + 2, 484, ry + 28, fill=(92, 68, 22), outline=C_GOLD, r=7)
                    _text(341, cy_mid, "HELD IN GRIPPER", f_mono, (255, 238, 160), anchor="mm")
                else:
                    best_k = int(np.argmax(probs)) if len(probs) == 5 else -1
                    for ci in range(5):
                        pv = float(probs[ci]) if ci < len(probs) else 0.0
                        x0 = 198 + ci * 58
                        if ci == best_k and pv >= 0.70:
                            c_bg = (26, int(84 + 120 * pv), 62)
                            c_bd = (72, 235, 136)
                        elif pv >= 0.25:
                            c_bg = (34, int(58 + 80 * pv), int(96 + 100 * pv))
                            c_bd = (72, 165, 220)
                        else:
                            c_bg = (28, 35, 48)
                            c_bd = (42, 52, 68)
                        _card(x0, ry + 2, x0 + 50, ry + 28, fill=c_bg, outline=c_bd, r=6)
                        _text(x0 + 25, cy_mid, f"{int(round(pv * 99)):02d}", f_cell, C_TEXT if pv >= 0.20 else C_DIM, anchor="mm")
                st_txt = "GHOST" if is_ghost else f"({st}) v{min(nv, 99):02d}"
                _text(552, cy_mid, st_txt, f_mono_sm, C_DIM if is_ghost else (202, 214, 232), anchor="mm")
            else:
                _text(34, cy_mid, "--", f_mono, C_DIM, anchor="lm")
            ry += 35
        return y_bot

    y_after_s = _draw_prob_card("SOCKETS (L)", socks, 382, C_GOLD)
    y_after_p = _draw_prob_card("PEGS (R)", pegs, y_after_s + 10, C_CYAN)

    # ── 4. CLOSED-LOOP 3D INSERTION & ADMITTANCE CARD (y: 850..1116) ───────
    y_ins = y_after_p + 10
    _card(16, y_ins, 624, y_ins + 264, r=14)
    _text(34, y_ins + 12, "CLOSED-LOOP 3D INSERTION", f_sec, C_GREEN)
    adm = snap.get("admit")
    if adm:
        m_str = str(adm.get("mode", "ACTIVE"))
        m_col = C_GREEN if ("LOCK" in m_str or "INSTANT" in m_str) else (C_AMBER if "ORBIT" in m_str else C_CYAN)
        _card(452, y_ins + 8, 608, y_ins + 32, fill=(22, 42, 54), outline=m_col, r=8)
        _text(530, y_ins + 20, m_str, f_small, m_col, anchor="mm")
    else:
        _text(606, y_ins + 14, "STANDBY", f_small, C_DIM, anchor="ra")
    dr.line([px(34), py(y_ins + 38), px(606), py(y_ins + 38)], fill=(38, 50, 68), width=max(1, py(1)))

    # 4A. Live 30 Hz Admittance Insertion Depth Gauge (-35mm Hover -> 0mm Rim -> +30mm Flush)
    if adm:
        d_mm = float(adm.get("depth_mm", -35.0))
        ez_mm = float(adm.get("e_z_mm", 0.0))
        xy_a = adm.get("xy_mm") or [0.0, 0.0]
        d_frac = float(np.clip((d_mm + 35.0) / 65.0, 0.0, 1.0))
        _text(34, y_ins + 48, f"DEPTH {d_mm:+5.1f} mm  (Fz proxy {ez_mm:+.1f} mm)", f_mono, C_TEXT)
        _text(606, y_ins + 48, f"xy ({xy_a[0]:+.1f},{xy_a[1]:+.1f})", f_mono_sm, C_CYAN, anchor="ra")
        d_col = C_GREEN if d_mm >= 23.0 else (C_AMBER if d_mm >= -2.0 else C_CYAN)
        _bar(34, y_ins + 72, 572, 14, d_frac, d_col)
        # Rim tick marker at depth = 0 mm (35 / 65 = 53.8%)
        rim_x = 34 + (35.0 / 65.0) * 572.0
        dr.line([px(rim_x), py(y_ins + 69), px(rim_x), py(y_ins + 89)], fill=C_GOLD, width=max(2, py(2)))
        _text(34, y_ins + 90, "-35 Hover", f_small, C_DIM)
        _text(rim_x, y_ins + 90, "0 Rim", f_small, C_GOLD, anchor="ma")
        _text(606, y_ins + 90, "+30 Flush", f_small, C_GREEN, anchor="ra")
    else:
        _text(34, y_ins + 48, "30Hz VIRTUAL-RCC ADMITTANCE", f_mono, C_MUTED)
        _text(606, y_ins + 48, "IDLE", f_mono_sm, C_DIM, anchor="ra")
        _bar(34, y_ins + 72, 572, 12, 0.0, C_CYAN)
        _text(34, y_ins + 90, "-35 Hover   ·   0 Chamfer Rim   ·   +30 Flush", f_small, C_DIM)

    dr.line([px(34), py(y_ins + 112), px(606), py(y_ins + 112)], fill=(34, 45, 62), width=max(1, py(1)))

    # 4B. Pin-VS / 3D Stereo-ICP row with REAL 3D RMSE & dz metrics!
    pvs = snap.get("pin_vs")
    if pvs:
        cm = pvs.get("corr_mm", [0.0, 0.0])
        p_col = C_GREEN if pvs.get("ok") else C_RED
        _text(34, y_ins + 120, f"PBVS {pvs.get('mode', '?')} ({pvs.get('n_views', 0)}v)", f_mono, p_col)
        _text(606, y_ins + 120, f"({cm[0]:+.1f}, {cm[1]:+.1f}) mm", f_mono, p_col, anchor="ra")
        if "rmse_s" in pvs and "rmse_p" in pvs:
            _text(34, y_ins + 143, f"RMSE s={pvs['rmse_s']:.1f} / p={pvs['rmse_p']:.1f}mm  ·  dz={pvs.get('dz_mm',0):+.1f}mm  ·  {pvs.get('px',0)}pts", f_mono_sm, C_MUTED)
        else:
            _text(34, y_ins + 143, f"sock {pvs.get('sock_iou', 0):.2f}   ·   peg {pvs.get('pin_iou', 0):.2f}   ·   pts {pvs.get('px', 0)}", f_mono_sm, C_MUTED)
    else:
        _text(34, y_ins + 120, "PBVS 3D-ICP", f_mono, C_MUTED)
        _text(606, y_ins + 120, "STANDBY", f_mono, C_DIM, anchor="ra")
        _text(34, y_ins + 143, "activates at early hover (-35 mm above rim)", f_small, C_DIM)

    # 4C. Live 3D Seating Monitor row with REAL z_err_mm & instant-stop indicator!
    seat = snap.get("seat")
    if seat and seat.get("checked"):
        s_ok = bool(seat.get("seated"))
        s_col = C_GREEN if s_ok else C_RED
        tag_st = "INSTANT-STOP 3D" if seat.get("instant") else ("SEATED 3D" if s_ok else "PERCHED!")
        _text(34, y_ins + 170, f"SEAT-3D: {tag_st}", f_mono, s_col)
        if "z_err_mm" in seat:
            z_e = float(seat["z_err_mm"])
            _text(606, y_ins + 170, f"z_err {z_e:+.1f}mm · {seat.get('cam','L')} ({int(seat.get('ms',50))}ms)", f_mono_sm, C_TEXT, anchor="ra")
            fl = float(np.clip(1.0 - max(0.0, z_e) / 22.0, 0.0, 1.0))
            pe = float(np.clip(max(0.0, z_e) / 22.0, 0.0, 1.0))
        else:
            fl = float(seat.get("flush_iou", 0.0))
            pe = float(seat.get("perch_iou", 0.0))
            _text(606, y_ins + 170, f"flush {fl:.2f}  |  perch {pe:.2f}", f_mono_sm, C_TEXT, anchor="ra")
        _bar(34, y_ins + 194, 276, 11, fl, C_GREEN)
        _bar(330, y_ins + 194, 276, 11, pe, C_RED)
    else:
        _text(34, y_ins + 172, "SEAT-3D MONITOR (15Hz Async)", f_mono, C_MUTED)
        _text(606, y_ins + 172, "STANDBY", f_mono, C_DIM, anchor="ra")
        _bar(34, y_ins + 196, 572, 9, 0.0, C_GREEN)

    # 4D. Head-Verify row
    hv = snap.get("head_verify")
    dr.line([px(34), py(y_ins + 216), px(606), py(y_ins + 216)], fill=(38, 50, 68), width=max(1, py(1)))
    if hv and hv.get("checked"):
        h_ok = bool(hv.get("ok"))
        _text(34, y_ins + 228, f"HEAD VERIFY: {'PASS' if h_ok else 'CHECK'}", f_mono, C_GREEN if h_ok else C_AMBER)
        _text(606, y_ins + 228, f"IoU {hv.get('iou', 0):.2f}   cov {hv.get('cov', 0):.2f}", f_mono_sm, C_TEXT, anchor="ra")
    else:
        _text(34, y_ins + 228, "HEAD VERIFY", f_mono, C_MUTED)
        _text(606, y_ins + 228, "STANDBY", f_mono, C_DIM, anchor="ra")

    # ── 5. TOP-DOWN GREEN BIN OCCUPANCY MAP CARD (y: 1124..1426) ───────────
    y_bin = y_ins + 274
    _card(16, y_bin, 624, 1426, r=14)
    _text(34, y_bin + 12, "GREEN COLLECTION BIN  (TOP-DOWN)", f_sec, C_GREEN)
    _text(606, y_bin + 14, f"{score} / 5", f_mono, sc_fg, anchor="ra")

    bx0, by0, bx1, by1 = 36, y_bin + 44, 604, 1408
    _card(bx0, by0, bx1, by1, fill=(18, 56, 42), outline=(66, 185, 130), r=14)
    dr.line([px((bx0 + bx1) * 0.5), py(by0 + 12), px((bx0 + bx1) * 0.5), py(by1 - 12)], fill=(30, 82, 62), width=max(1, py(1)))
    dr.line([px(bx0 + 12), py((by0 + by1) * 0.5), px(bx1 - 12), py((by0 + by1) * 0.5)], fill=(30, 82, 62), width=max(1, py(1)))

    def _bin_px(sx_w, sy_w):
        u = bx0 + float(np.clip((0.18 - sy_w) / 0.36, 0.11, 0.89)) * (bx1 - bx0)
        v = by0 + float(np.clip((0.80 - sx_w) / 0.20, 0.22, 0.78)) * (by1 - by0)
        return u, v

    for idx_s, (sx_w, sy_w) in enumerate(BIN_SLOTS):
        u, v = _bin_px(sx_w, sy_w)
        r_e = 33
        dr.ellipse([px(u - r_e), py(v - r_e), px(u + r_e), py(v + r_e)], fill=(24, 68, 52), outline=(78, 148, 112), width=max(1, py(2)))
        _text(u, v, f"#{idx_s}", f_mono, (132, 198, 162), anchor="mm")

    occ_map = snap.get("bin_slots") or {}
    for sh_k, info_b in occ_map.items():
        bxy = info_b.get("xy", [0.655, 0.0])
        ver = bool(info_b.get("verified", False))
        u, v = _bin_px(float(bxy[0]), float(bxy[1]))
        r_f = 39
        c_fill = (52, 206, 108) if ver else (218, 168, 56)
        dr.ellipse([px(u - r_f), py(v - r_f), px(u + r_f), py(v + r_f)], fill=c_fill, outline=(235, 255, 242), width=max(2, py(2.5)))
        _text(u, v, _SHORT_SHAPE.get(sh_k, sh_k[:3]).upper(), f_mono_lg, (12, 22, 18), anchor="mm")

    return np.asarray(img, dtype=np.uint8)

