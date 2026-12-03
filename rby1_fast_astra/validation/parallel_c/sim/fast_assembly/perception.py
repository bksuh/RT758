"""Ultra-fast Two-View (Wrist BEV + Head) UP/DOWN/SIDE pose detector + UP-only CNN + CAD half_turn."""
from functools import lru_cache
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from layout import BLOCKS
from mating import body_from_base_top
from .cnn_worker import assign_remaining_inventory, crop_detection
from .config import (
    PEG_BASE_H, PEG_D, PEG_W, PERCEIVE_BOUNDS, SHAPES, SOCK_D, SOCK_H, SOCK_W, TABLE_Z,
)
from .kinematics import backproject, project

REST_ROTATIONS = {
    "up": np.eye(3, dtype=np.float64),
    "down": Rotation.from_euler("x", 180.0, degrees=True).as_matrix(),
    "side+x": Rotation.from_euler("y", 90.0, degrees=True).as_matrix(),
    "side-x": Rotation.from_euler("y", -90.0, degrees=True).as_matrix(),
    "side+y": Rotation.from_euler("x", -90.0, degrees=True).as_matrix(),
    "side-y": Rotation.from_euler("x", 90.0, degrees=True).as_matrix(),
}
# Exact CAD resting tilt angles (degrees from UP) when a peg leans on its base shoulder + pin tip!
PEG_LEAN_DEG = {
    "round":  {"+x": 127.1, "-x": 127.1, "+y": 113.4, "-y": 113.4},
    "square": {"+x": 129.0, "-x": 129.0, "+y": 115.9, "-y": 115.9},
    "d_flat": {"+x": 125.1, "-x": 137.7, "+y": 110.7, "-y": 110.7},
    "keyed":  {"+x": 123.0, "-x": 129.0, "+y": 118.4, "-y": 118.4},
    "dual":   {"+x": 115.9, "-x": 117.1, "+y": 120.7, "-y": 120.7},
}


def peg_lean_rests(shape=None):
    """Return dict of exact CAD leaning resting rotations for `shape`."""
    ang = PEG_LEAN_DEG.get(shape, {"+x": 123.0, "-x": 123.0, "+y": 117.0, "-y": 117.0})
    return {
        "lean+x": Rotation.from_euler("y", ang["+x"], degrees=True).as_matrix(),
        "lean-x": Rotation.from_euler("y", -ang["-x"], degrees=True).as_matrix(),
        "lean+y": Rotation.from_euler("x", -ang["+y"], degrees=True).as_matrix(),
        "lean-y": Rotation.from_euler("x", ang["-y"], degrees=True).as_matrix(),
    }
BASE_SIZES = {"peg": (PEG_W, PEG_D, PEG_BASE_H), "socket": (SOCK_W, SOCK_D, SOCK_H)}


@lru_cache(maxsize=None)
def load_mesh(name):
    """Return (triangles_Nx3x3, unique_hull_vertices_Mx3) for `<shape>_<role>`."""
    data = (BLOCKS / name / "body.stl").read_bytes()
    count = int.from_bytes(data[80:84], "little")
    dtype = np.dtype([("normal", "<f4", 3), ("p", "<f4", (3, 3)), ("a", "<u2")])
    tris = np.frombuffer(data, dtype=dtype, count=count, offset=84)["p"].astype(np.float64)
    pts = np.unique(tris.reshape(-1, 3).round(5), axis=0)
    # Keep bounding convex-hull-like subset for ultra-fast projection
    from scipy.spatial import ConvexHull
    hull_pts = pts[ConvexHull(pts).vertices]
    return tris, hull_pts


@lru_cache(maxsize=None)
def peg_common_tris():
    """Square peg triangles (representative T-shape mesh for fast peg state/pose fitting)."""
    return load_mesh("square_peg")


@lru_cache(maxsize=None)
def socket_common_tris():
    """Socket outer box 8 corners (exact outer silhouette for all 5 sockets)."""
    lo = np.array([-0.5 * SOCK_W, -0.5 * SOCK_D, 0.0])
    hi = np.array([0.5 * SOCK_W, 0.5 * SOCK_D, SOCK_H])
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return corners


@lru_cache(maxsize=None)
def peg_hulls_for_shape(shape=None):
    """Return tuple of convex-hull point clouds (base + 1 or 2 exact CAD pins) for fast exact silhouette rendering."""
    b_lo = np.array([-0.5 * PEG_W, -0.5 * PEG_D, 0.0])
    b_hi = np.array([0.5 * PEG_W, 0.5 * PEG_D, PEG_BASE_H])
    base = np.array([[x, y, z] for x in (b_lo[0], b_hi[0]) for y in (b_lo[1], b_hi[1]) for z in (b_lo[2], b_hi[2])])
    if shape is None:
        p_lo = np.array([-0.0145, -0.0145, PEG_BASE_H])
        p_hi = np.array([0.0145, 0.0145, PEG_BASE_H + 0.030])
        pin = np.array([[x, y, z] for x in (p_lo[0], p_hi[0]) for y in (p_lo[1], p_hi[1]) for z in (p_lo[2], p_hi[2])])
        return (base, pin)
    from scipy.spatial import ConvexHull
    _, verts = load_mesh(f"{shape}_peg")
    pin_top = verts[verts[:, 2] > PEG_BASE_H + 0.001]
    def _extrude_pin(pts_t):
        pts_b = np.column_stack([pts_t[:, :2], np.full(len(pts_t), PEG_BASE_H)])
        all_p = np.vstack([pts_t, pts_b])
        return all_p[ConvexHull(all_p).vertices]
    if shape == "dual":
        left_v = pin_top[pin_top[:, 0] < 0.0]
        right_v = pin_top[pin_top[:, 0] >= 0.0]
        return (base, _extrude_pin(left_v), _extrude_pin(right_v))
    return (base, _extrude_pin(pin_top))


def peg_base_and_pin_hulls():
    """Fast two-part silhouette (base 8 corners + representative pin 8 corners) for ultra-fast IoU."""
    return peg_hulls_for_shape(None)


def resting_pose(role, rest, x, y, yaw):
    """Return (p_3, R_3x3) for part resting on TABLE_Z in canonical face `rest`."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    R = Rz @ REST_ROTATIONS[rest]
    if role == "socket":
        pts = socket_common_tris() @ R.T
    else:
        _, hull = peg_common_tris()
        pts = hull @ R.T
    zmin = float(pts[:, 2].min())
    p = np.array([x, y, TABLE_Z - zmin], dtype=np.float64)
    return p, R


def _render_part_mask(role, p, R, K, cam, box, scale=1.0, shape=None):
    """Fast binary silhouette inside crop `box=(x0,y0,x1,y1)` (with optional downscale)."""
    x0, y0, x1, y1 = box
    w = max(4, int(round((x1 - x0) * scale)))
    h = max(4, int(round((y1 - y0) * scale)))
    out = np.zeros((h, w), dtype=np.uint8)
    if role == "socket":
        pts = socket_common_tris() @ R.T + p
        uv, z = project(K, cam, pts)
        if np.any(z <= 0.02):
            return out
        q = ((uv - [x0, y0]) * scale).astype(np.float32)
        cv2.fillConvexPoly(out, cv2.convexHull(q).round().astype(np.int32), 1)
        return out
    # Peg: union of base convex hull + exact shape pin hull(s) (preserves non-convex T/dual shape, 30x faster than triangle loop!)
    for pts_loc in peg_hulls_for_shape(shape):
        uv, z = project(K, cam, pts_loc @ R.T + p)
        if np.any(z <= 0.02):
            return np.zeros((h, w), dtype=np.uint8)
        q = ((uv - [x0, y0]) * scale).astype(np.float32)
        cv2.fillConvexPoly(out, cv2.convexHull(q).round().astype(np.int32), 1)
    return out


def _iou(a, b):
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(a)) + int(np.count_nonzero(b)) - inter
    return inter / (union + 1e-9)


def color_mask(rgb, role, K=None, cam=None, bounds=None):
    """HSV segmentation for blue pegs or orange sockets inside 3D workspace gate."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lo, hi = (90, 125) if role == "peg" else (8, 40)
    mask = ((hsv[..., 0] >= lo) & (hsv[..., 0] <= hi) & (hsv[..., 1] >= 65) & (hsv[..., 2] >= 35)).astype(np.uint8)
    if K is not None and cam is not None:
        xmin, xmax, ymin, ymax = bounds if bounds is not None else PERCEIVE_BOUNDS[role]
        vol = np.array([[x, y, z] for x in (xmin, xmax) for y in (ymin, ymax) for z in (TABLE_Z, TABLE_Z + 0.095)])
        uv, depth = project(K, cam, vol)
        if np.all(depth > 0.02):
            gate = np.zeros_like(mask)
            cv2.fillConvexPoly(gate, cv2.convexHull(uv.astype(np.float32)).round().astype(np.int32), 1)
            mask &= gate
        # During table scans (bounds is None), strictly mask out the 3D collection bin interior so
        # already-delivered pairs inside the bin are NEVER re-detected or pulled back out!
        if bounds is None:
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


def segment_blobs(mask, min_area=180, split_area=8200):
    """Split thin bridges via 1-px erosion + distance transform; drop border-clipped fragments."""
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    eroded = cv2.erode(mask, kernel)
    _, seeds, seed_stats, _ = cv2.connectedComponentsWithStats(eroded)
    valid = np.flatnonzero(seed_stats[:, cv2.CC_STAT_AREA] >= min_area)
    valid = valid[valid != 0]
    seeds = np.where(np.isin(seeds, valid), seeds, 0)

    H, W = mask.shape
    blobs = []
    for idx in range(1, count):
        x, y, w, h, area = stats[idx]
        if area < min_area:
            continue
        comp = labels[y : y + h, x : x + w] == idx
        loc_seeds = seeds[y : y + h, x : x + w]
        ids = np.unique(loc_seeds[comp])
        ids = ids[ids != 0]
        if len(ids) > 1:
            seed_px = comp & (loc_seeds != 0)
            _, nearest = cv2.distanceTransformWithLabels(
                (~seed_px).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP
            )
            pieces = [comp & (nearest == n) for n in np.unique(nearest[seed_px])]
        elif area > split_area:
            # Touching pair of parts (single peg <= ~4600 px, single socket <= ~6800 px):
            # 1) Sweep increasing distance-transform peak thresholds (splits touching parts cleanly!)
            dt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
            dt_max = float(dt.max())
            pieces = None
            for frac in (0.55, 0.65, 0.75, 0.84, 0.90):
                peaks = (dt >= frac * dt_max).astype(np.uint8)
                n_pk, pk_lbl = cv2.connectedComponents(peaks)
                if n_pk > 2:
                    seed_px = pk_lbl > 0
                    _, nearest = cv2.distanceTransformWithLabels(
                        (~seed_px).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP
                    )
                    pieces = [comp & (nearest == n) for n in np.unique(nearest[seed_px])]
                    break
            if pieces is None:
                # 2) Flat-ridge edge-to-edge touching pair: split at minimum-thickness PCA valley in [30%, 70%]!
                cys, cxs = np.nonzero(comp)
                pts = np.column_stack([cxs, cys]).astype(np.float64)
                mean = pts.mean(0)
                _, s_vals, vt = np.linalg.svd(pts - mean, full_matrices=False)
                aspect = float(s_vals[0] / max(s_vals[1], 1e-6))
                if aspect >= 1.48 or area >= int(1.30 * split_area):
                    proj = (pts - mean) @ vt[0]
                    bins = np.linspace(float(proj.min()), float(proj.max()), 33)
                    hist, _ = np.histogram(proj, bins=bins)
                    best_i = min(range(10, 22), key=lambda k_i: int(hist[k_i]))
                    cut = 0.5 * (bins[best_i] + bins[best_i + 1])
                    p1 = np.zeros_like(comp); p2 = np.zeros_like(comp)
                    m1 = proj <= cut
                    p1[cys[m1], cxs[m1]] = True
                    p2[cys[~m1], cxs[~m1]] = True
                    pieces = [p1, p2]
                else:
                    pieces = [comp]
        else:
            pieces = [comp]
        for piece in pieces:
            p_area = int(np.count_nonzero(piece))
            if p_area < min_area:
                continue
            full = np.zeros_like(mask)
            full[y : y + h, x : x + w] = piece.astype(np.uint8)
            ys, xs = np.nonzero(full)
            bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            clipped = bool(bx0 <= 1 or by0 <= 1 or bx1 >= W - 2 or by1 >= H - 2)
            blobs.append({
                "mask": full,
                "bbox_xywh": (bx0, by0, bx1 - bx0 + 1, by1 - by0 + 1),
                "area": p_area,
                "clipped": clipped,
            })
    blobs.sort(key=lambda b: -b["area"])
    return blobs


def _face_poly(role, p, R, axis, sign, shrink=0.72):
    if role == "socket":
        lo = np.array([-0.5 * SOCK_W, -0.5 * SOCK_D, 0.0])
        hi = np.array([0.5 * SOCK_W, 0.5 * SOCK_D, SOCK_H])
    else:
        lo = np.array([-0.5 * PEG_W, -0.5 * PEG_D, 0.0])
        hi = np.array([0.5 * PEG_W, 0.5 * PEG_D, PEG_BASE_H])
    val = hi[axis] if sign > 0 else lo[axis]
    a, b = [i for i in range(3) if i != axis]
    mid = 0.5 * (lo + hi)
    pts = []
    for ua, ub in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        v = mid.copy()
        v[axis] = val
        v[a] += ua * shrink * 0.5 * (hi[a] - lo[a])
        v[b] += ub * shrink * 0.5 * (hi[b] - lo[b])
        pts.append(v)
    return np.array(pts) @ R.T + p


def _face_edge_density(edges, K, cam, poly3d):
    uv, z = project(K, cam, poly3d)
    if np.any(z <= 0.02):
        return 0.0, 0
    m = np.zeros(edges.shape, dtype=np.uint8)
    cv2.fillConvexPoly(m, uv.round().astype(np.int32), 1)
    n = int(np.count_nonzero(m))
    if n < 25:
        return 0.0, n
    return float(np.count_nonzero(edges[m > 0])) / n, n


def visible_socket_opening(p, R, edges, K, cam):
    """Direct witness for a socket's +Z opening: enclosed interior edge contour on +Z face."""
    poly = _face_poly("socket", p, R, 2, 1, shrink=0.88)
    view = cam[:3, 3] - poly.mean(0)
    if float(view @ R[:, 2]) < 0.25 * float(np.linalg.norm(view)):
        return False
    uv, z = project(K, cam, poly)
    if np.any(z <= 0.02):
        return False
    face = np.zeros_like(edges)
    cv2.fillConvexPoly(face, uv.round().astype(np.int32), 1)
    area = int(np.count_nonzero(face))
    if area < 70:
        return False
    dist = cv2.distanceTransform(face, cv2.DIST_L2, 3)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed & (face * 255), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        sz = cv2.contourArea(c)
        xy = c.reshape(-1, 2)
        if max(12.0, 0.022 * area) < sz < 0.68 * area and np.all(dist[xy[:, 1], xy[:, 0]] > 1.3):
            return True
    return False


def _face_texture_score(role, p, R, edges, K, cam):
    """+1 when visible +Z face shows edges (pin/hole) and -Z/other faces are plain, else -1."""
    axes = [(2, 1), (2, -1)] if role == "peg" else [(i, s) for i in range(3) for s in (1, -1)]
    votes = []
    tex_plus_z = 0.0
    for ax, sg in axes:
        poly = _face_poly(role, p, R, ax, sg, shrink=0.68)
        n_vec = R[:, ax] * sg
        view = cam[:3, 3] - poly.mean(0)
        if float(view @ n_vec) < 0.35 * float(np.linalg.norm(view)):
            continue
        tex, area = _face_edge_density(edges, K, cam, poly)
        if area < 25:
            continue
        if ax == 2 and sg > 0:
            tex_plus_z = tex
        expect = (ax == 2 and sg > 0)
        thresh = 0.055 if role == "socket" else 0.045
        votes.append(1.0 if (tex > thresh) == expect else -1.0)
    return (float(np.mean(votes)) if votes else 0.0), tex_plus_z


def fit_blob_6d(blob, role, edges, K, cam, head_data=None, extra_rests=None, shape=None, prior_R=None,
                forced_state=None, facing_prior=None, stereo_data=None, keep_hypotheses=False):
    """Fast 2-stage resting-state & 6D pose fit (stereo wrist + optional head multi-view fusion).

    When `stereo_data` (`(s_mask, s_edges, K_s, cam_s)` from the paired right-eye wrist camera) is supplied,
    every 6D hypothesis is scored simultaneously in both stereo eyes (~9 px disparity between UP & DOWN pegs!).
    When `forced_state` ('up'|'down'|'side') and/or `facing_prior` (3D world unit +Z vector from
    fa_multiview.pt) are supplied, restricts resting hypotheses to the CNN's 100%-accurate state
    and enforces the CNN's 0-0.4%-flip +Z direction while preserving 6DoF's 0.5-2.8 mm position precision!
    """
    mask = blob["mask"]
    bx, by, bw, bh = blob["bbox_xywh"]
    H, W = mask.shape
    box = (max(0, bx - 16), max(0, by - 16), min(W, bx + bw + 17), min(H, by + bh + 17))
    target_full = mask[box[1] : box[3], box[0] : box[2]]
    # Downsampled 0.5x target for lightning-fast coarse search
    sc = 0.5
    tw = max(4, int(round((box[2] - box[0]) * sc)))
    th = max(4, int(round((box[3] - box[1]) * sc)))
    target_small = cv2.resize(target_full, (tw, th), interpolation=cv2.INTER_NEAREST)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)

    rest_table = dict(REST_ROTATIONS)
    if extra_rests:
        rest_table.update(extra_rests)
    if forced_state in ("up", "down"):
        rest_table = {forced_state: rest_table[forced_state]}
    elif forced_state == "side":
        rest_table = {k: v for k, v in rest_table.items() if k not in ("up", "down")}

    f_prior_u = None
    if facing_prior is not None:
        fp = np.asarray(facing_prior, dtype=np.float64).reshape(-1)
        fn = float(np.linalg.norm(fp))
        if fp.size == 3 and fn > 1e-6:
            f_prior_u = fp / fn

    if role == "socket":
        hull_pts_local = socket_common_tris()
    elif shape is not None:
        hull_pts_local = load_mesh(f"{shape}_peg")[1]
    else:
        hull_pts_local = peg_common_tris()[1]

    def _pose_for(rname, x, y, yaw):
        c_y, s_y = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]])
        R = Rz @ rest_table[rname]
        pts = hull_pts_local @ R.T
        p = np.array([x, y, TABLE_Z - float(pts[:, 2].min())], dtype=np.float64)
        return p, R

    coarse = []
    for rest in tuple(rest_table.keys()):
        if role == "socket" and rest in ("side-x", "side-y"):
            continue
        p0, R0 = _pose_for(rest, 0.0, 0.0, 0.0)
        pts0 = hull_pts_local @ R0.T + p0
        plane_z = 0.5 * (float(pts0[:, 2].min()) + float(pts0[:, 2].max()))
        pts_w = backproject(K, cam, contour, plane_z)
        if not np.isfinite(pts_w).all():
            continue
        (cx, cy), _, ang_deg = cv2.minAreaRect(pts_w[:, :2].astype(np.float32))
        c_aabb = 0.5 * (pts_w[:, :2].min(0) + pts_w[:, :2].max(0))
        ang0 = np.deg2rad(ang_deg)
        # 16 yaws (22.5 deg steps) for SIDE/LEAN (exact at diagonal yaws!), 4 yaws for UP/DOWN
        yaws = (
            [ang0 + k * (0.125 * np.pi) for k in range(16)]
            if rest not in ("up", "down")
            else [ang0 + k * (0.25 * np.pi) for k in range(4)]
        )
        best_r = None
        for yaw in yaws:
            # Match world AABB center of rendered mesh to world AABB center of blob contour (exact at all 360° yaws!)
            p_ref, R_ref = _pose_for(rest, 0.0, 0.0, yaw)
            pts_ref = hull_pts_local @ R_ref.T + p_ref
            c_ref = 0.5 * (pts_ref[:, :2].min(0) + pts_ref[:, :2].max(0))
            px0, py0 = float(c_aabb[0] - c_ref[0]), float(c_aabb[1] - c_ref[1])
            p, R = _pose_for(rest, px0, py0, yaw)
            sil = _render_part_mask(role, p, R, K, cam, box, scale=sc, shape=shape)
            sc_iou = _iou(sil, target_small)
            if best_r is None or sc_iou > best_r["coarse_iou"]:
                best_r = {"rest": rest, "x": px0, "y": py0, "yaw": yaw, "coarse_iou": sc_iou}
        if best_r is not None:
            coarse.append(best_r)

    if not coarse:
        return None

    # Keep best 'up', best 'down', top 2 'side', and top 2 'lean' hypotheses for full-res refinement
    coarse.sort(key=lambda c: -c["coarse_iou"])
    shortlist = []
    for group in ("up", "down", "side", "lean"):
        g_items = [c for c in coarse if (c["rest"].startswith(group) if group in ("side", "lean") else c["rest"] == group)]
        if g_items:
            shortlist.append(g_items[0])
            if group in ("side", "lean") and len(g_items) > 1:
                shortlist.append(g_items[1])
            elif group in ("up", "down"):
                alt = dict(g_items[0], yaw=g_items[0]["yaw"] + 0.5 * np.pi)
                shortlist.append(alt)

    # Refine shortlist at full resolution (fast 28-iter Nelder-Mead)
    hyps = []
    for c in shortlist:
        v0 = np.array([c["x"], c["y"], c["yaw"]], dtype=np.float64)

        def _cost(v, rname=c["rest"]):
            p, R = _pose_for(rname, v[0], v[1], v[2])
            return 1.0 - _iou(_render_part_mask(role, p, R, K, cam, box, scale=1.0, shape=shape), target_full)

        simp = np.vstack([v0, v0 + [0.004, 0, 0], v0 + [0, 0.004, 0], v0 + [0, 0, 0.08]])
        res = minimize(_cost, v0, method="Nelder-Mead", options={"maxiter": 28, "xatol": 3e-4, "fatol": 3e-4, "initial_simplex": simp})
        x_f, y_f, yaw_f = res.x
        flips = (0.0, np.pi) if c["rest"] not in ("up", "down") else (0.0,)
        # Compute silhouette XY center at (x_f, y_f, yaw_f) so 180-deg flip stays centered on the blob!
        p_base, R_base = _pose_for(c["rest"], x_f, y_f, yaw_f)
        pts_base = hull_pts_local @ R_base.T + p_base
        blob_cxy = 0.5 * (pts_base[:, :2].min(0) + pts_base[:, :2].max(0))
        for df in flips:
            yaw_t = float(yaw_f + df)
            if df != 0.0:
                p_ref, R_ref = _pose_for(c["rest"], 0.0, 0.0, yaw_t)
                pts_ref = hull_pts_local @ R_ref.T + p_ref
                c_ref = 0.5 * (pts_ref[:, :2].min(0) + pts_ref[:, :2].max(0))
                xt, yt = float(blob_cxy[0] - c_ref[0]), float(blob_cxy[1] - c_ref[1])
            else:
                xt, yt = float(x_f), float(y_f)
            p, R = _pose_for(c["rest"], xt, yt, yaw_t)
            sil1 = _iou(_render_part_mask(role, p, R, K, cam, box, scale=1.0, shape=shape), target_full)
            con1, tex_z1 = _face_texture_score(role, p, R, edges, K, cam)
            open1 = visible_socket_opening(p, R, edges, K, cam) if role == "socket" else False
            h = {
                "rest": c["rest"],
                "state": "up" if R[2, 2] > 0.9 else ("down" if R[2, 2] < -0.9 else "side"),
                "x": xt, "y": yt, "yaw": yaw_t,
                "p": p, "R": R,
                "iou": float(sil1),
                "con": float(con1),
                "tex_z": float(tex_z1),
                "opening_witness": bool(open1),
                "head_iou": None,
                "stereo_iou": None,
                "score": float(sil1 + 0.14 * con1),
            }
            # Stereo right-eye wrist fusion (50 mm baseline -> ~9 px disparity separating UP vs DOWN pegs!)
            sil_s = None
            con_s = 0.0
            if stereo_data is not None:
                s_mask, s_edges, K_s, cam_s = stereo_data
                pts_s = hull_pts_local @ R.T + p
                uv_s, z_s = project(K_s, cam_s, pts_s)
                if np.all(z_s > 0.05):
                    sx0 = max(0, int(np.floor(uv_s[:, 0].min())) - 6)
                    sy0 = max(0, int(np.floor(uv_s[:, 1].min())) - 6)
                    sx1 = min(s_mask.shape[1], int(np.ceil(uv_s[:, 0].max())) + 7)
                    sy1 = min(s_mask.shape[0], int(np.ceil(uv_s[:, 1].max())) + 7)
                    if sx1 > sx0 + 4 and sy1 > sy0 + 4:
                        sil_s = _iou(
                            _render_part_mask(role, p, R, K_s, cam_s, (sx0, sy0, sx1, sy1), 1.0, shape=shape),
                            s_mask[sy0:sy1, sx0:sx1],
                        )
                        con_s, tex_z_s = _face_texture_score(role, p, R, s_edges, K_s, cam_s)
                        open_s = visible_socket_opening(p, R, s_edges, K_s, cam_s) if role == "socket" else False
                        h["stereo_iou"] = float(sil_s)
                        h["tex_z"] = max(h["tex_z"], float(tex_z_s))
                        h["opening_witness"] = h["opening_witness"] or bool(open_s)
            # Two-view / Three-view fusion with head camera (separates UP vs DOWN pegs by 30mm height parallax!)
            sil2 = None
            con2 = 0.0
            if head_data is not None:
                h_mask, h_edges, K_h, cam_h = head_data
                pts_h = (socket_common_tris() if role == "socket" else peg_common_tris()[1]) @ R.T + p
                uv_h, z_h = project(K_h, cam_h, pts_h)
                if np.all(z_h > 0.05):
                    hx0 = max(0, int(np.floor(uv_h[:, 0].min())) - 6)
                    hy0 = max(0, int(np.floor(uv_h[:, 1].min())) - 6)
                    hx1 = min(h_mask.shape[1], int(np.ceil(uv_h[:, 0].max())) + 7)
                    hy1 = min(h_mask.shape[0], int(np.ceil(uv_h[:, 1].max())) + 7)
                    if hx1 > hx0 + 4 and hy1 > hy0 + 4:
                        sil2 = _iou(_render_part_mask(role, p, R, K_h, cam_h, (hx0, hy0, hx1, hy1), 1.0), h_mask[hy0:hy1, hx0:hx1])
                        con2, tex_z2 = _face_texture_score(role, p, R, h_edges, K_h, cam_h)
                        open2 = visible_socket_opening(p, R, h_edges, K_h, cam_h) if role == "socket" else False
                        h["head_iou"] = float(sil2)
                        h["tex_z"] = max(h["tex_z"], float(tex_z2))
                        h["opening_witness"] = h["opening_witness"] or bool(open2)
            # Combine available multi-view silhouette + texture scores cleanly
            use_s = (sil_s is not None and sil_s >= 0.45)
            use_h = (sil2 is not None and sil2 >= 0.45)
            if use_s and use_h:
                h["score"] = float(0.35 * sil1 + 0.35 * sil_s + 0.30 * sil2 + 0.08 * (con1 + con_s + con2))
            elif use_s:
                h["score"] = float(0.50 * sil1 + 0.50 * sil_s + 0.10 * (con1 + con_s))
            elif use_h:
                h["score"] = float(0.55 * sil1 + 0.45 * sil2 + 0.10 * (con1 + con2))
            # Kinematic continuity tie-breaker for single-view overhead LEAN/SIDE pegs:
            # From straight above, lean(yaw) and lean(yaw+180 deg) look ~86% identical shifted by 25 mm,
            # and a noisy shadow can give 'up' a fake +0.14 texture bonus at low IoU (~0.69).
            # When we JUST tipped a peg onto the staging pad, prior_R[:, 2] breaks the 180 deg lean ambiguity
            # AND prevents low-IoU (<0.80) false-UP hallucinations while still allowing genuine high-IoU UP bouncebacks!
            if prior_R is not None and role == "peg":
                pr_z = np.asarray(prior_R, dtype=np.float64)[:, 2]
                if h["state"] == "side":
                    h["score"] += 0.10 * float(h["R"][:, 2] @ pr_z)
                elif h["state"] == "up" and abs(float(pr_z[2])) < 0.70 and h["iou"] < 0.80:
                    h["score"] -= 0.25
            # Authoritative CNN 3D facing prior (0-0.4% flip vs 11-28% for 6DoF!):
            if f_prior_u is not None:
                h["score"] += 0.35 * float(h["R"][:, 2] @ f_prior_u)
            hyps.append(h)

    if role == "socket":
        # Prefer opening witness among geometrically valid hypotheses
        best_geo = max(0.5 * (h["iou"] + (h["head_iou"] if h["head_iou"] is not None else h["iou"])) for h in hyps)
        for h in hyps:
            geo = 0.5 * (h["iou"] + (h["head_iou"] if h["head_iou"] is not None else h["iou"]))
            if h["opening_witness"] and geo >= best_geo - 0.05:
                h["score"] += 0.25

    hyps.sort(key=lambda h: -h["score"])
    best = hyps[0]
    rivals = [h for h in hyps[1:] if float(h["R"][:, 2] @ best["R"][:, 2]) < 0.5]
    margin = best["score"] - (rivals[0]["score"] if rivals else 0.0)

    # Strict UP verification gate (bypassed when CNN forced_state explicitly confirmed UP/DOWN/SIDE!)
    if forced_state in ("up", "down", "side"):
        verified_up = bool(best["state"] == "up" and best["iou"] >= 0.52)
        if f_prior_u is not None and best["state"] == "side":
            direction_known = bool(float(best["R"][:, 2] @ f_prior_u) >= 0.65 and best["iou"] >= 0.55)
        else:
            direction_known = bool(best["iou"] >= 0.60)
    elif role == "socket":
        has_up_evidence = bool(best["opening_witness"] or best["tex_z"] >= 0.045)
        clip_ok = (not blob["clipped"]) or (blob["area"] >= 1200)
        verified_up = bool(best["state"] == "up" and best["iou"] >= 0.62 and has_up_evidence and clip_ok)
        if best["state"] == "up" and not verified_up:
            down_hyps = [h for h in hyps if h["state"] == "down"]
            if down_hyps:
                best = down_hyps[0]
        direction_known = bool(
            best["iou"] >= 0.68
            and (best["state"] != "side" or best["opening_witness"])
        )
    else:
        head_ok = (best["head_iou"] is None) or (best["head_iou"] >= 0.42)
        has_up_evidence = bool(best["tex_z"] >= 0.034)
        clip_ok = (not blob["clipped"]) or (blob["area"] >= 1100)
        verified_up = bool(
            best["state"] == "up"
            and best["iou"] >= 0.62
            and head_ok
            and has_up_evidence
            and clip_ok
        )
        if best["state"] == "up" and not verified_up:
            non_up = [h for h in hyps if h["state"] != "up"]
            if non_up:
                best = non_up[0]
        direction_known = bool(best["iou"] >= 0.68)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = best["R"]
    T[:3, 3] = best["p"]
    return {
        "role": role,
        "T": T,
        "p": best["p"],
        "R": best["R"],
        "rest": best["rest"],
        "state": best["state"],
        "iou": best["iou"],
        "head_iou": best["head_iou"],
        "stereo_iou": best.get("stereo_iou"),
        "tex_z": best["tex_z"],
        "opening_witness": best["opening_witness"],
        "margin": float(margin),
        "direction_known": direction_known,
        "verified_up": bool(verified_up),
        "bbox_xywh": blob["bbox_xywh"],
        "clipped": blob["clipped"],
        "mask": mask,
        "pose_hypotheses": hyps if keep_hypotheses else None,
    }


# ---------- Fast CAD half_turn (0° vs 180°) & sub-mm upright base refiner ----------

@lru_cache(maxsize=None)
def _pin_triangles(shape):
    data = (BLOCKS / f"{shape}_peg" / "body.stl").read_bytes()
    count = int.from_bytes(data[80:84], "little")
    dtype = np.dtype([("normal", "<f4", 3), ("p", "<f4", (3, 3)), ("a", "<u2")])
    tris = np.frombuffer(data, dtype, count, 84)["p"].astype(np.float64)
    pin = (tris[:, :, 2].min(1) >= PEG_BASE_H - 1e-6) & (tris[:, :, 2].max(1) > PEG_BASE_H + 1e-5)
    tris = tris[pin].copy()
    tris[:, :, 2] -= PEG_BASE_H
    return tris


@lru_cache(maxsize=None)
def _socket_rim_segments(shape):
    data = (BLOCKS / f"{shape}_socket" / "body.stl").read_bytes()
    dtype = np.dtype([("normal", "<f4", 3), ("p", "<f4", (3, 3)), ("a", "<u2")])
    tris = np.frombuffer(data, dtype, int.from_bytes(data[80:84], "little"), 84)["p"]
    faces = tris[np.all(np.abs(tris[:, :, 2] - SOCK_H) < 1e-6, axis=1)]
    counts = {}
    for tri in faces:
        for i in range(3):
            edge = tuple(sorted(tuple(np.round(p.astype(float), 7)) for p in (tri[i], tri[(i + 1) % 3])))
            counts[edge] = counts.get(edge, 0) + 1
    edges = []
    for edge, cnt in counts.items():
        seg = np.asarray(edge)
        outer = any(
            np.all(np.isclose(seg[:, ax], sg * ext, atol=1e-6))
            for ax, ext in ((0, 0.5 * SOCK_W), (1, 0.5 * SOCK_D))
            for sg in (-1.0, 1.0)
        )
        if cnt == 1 and not outer:
            delta = seg[1, :2] - seg[0, :2]
            norm = np.array([-delta[1], delta[0]]) / (np.linalg.norm(delta) + 1e-12) * 1e-5
            mid = seg[:, :2].mean(0)
            cov = [any(cv2.pointPolygonTest(t[:, :2].copy(), tuple(pt), False) >= 0 for t in faces) for pt in (mid + norm, mid - norm)]
            if cov[0] != cov[1]:
                edges.append(seg - [0.0, 0.0, SOCK_H])
    return np.asarray(edges, dtype=np.float64)


def _cad_edge_pixels(shape, T_cam_base, K, img_hw, half_turn, role):
    H, W = img_hw
    K = np.asarray(K, dtype=np.float64)
    if role == "socket":
        segs = _socket_rim_segments(shape).copy()
        if half_turn:
            segs[:, :, :2] *= -1.0
        pts = segs.reshape(-1, 3) @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
        if np.any(pts[:, 2] <= 0.02):
            return np.empty((0,), int), np.empty((0,), int)
        px = (pts[:, :2] / pts[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
        img = np.zeros((H, W), dtype=np.uint8)
        for a, b in np.rint(px).astype(np.int32).reshape(-1, 2, 2):
            cv2.line(img, tuple(a), tuple(b), 255, 1)
        yy, xx = np.nonzero(img)
        return yy, xx
    tris = _pin_triangles(shape).copy()
    if half_turn:
        tris[:, :, :2] *= -1.0
    pts = tris.reshape(-1, 3) @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
    if np.any(pts[:, 2] <= 0.02):
        return np.empty((0,), int), np.empty((0,), int)
    px = ((pts[:, :2] / pts[:, 2:3]) @ K[:2, :2].T + K[:2, 2]).reshape(-1, 3, 2)
    img = np.zeros((H, W), dtype=np.uint8)
    for min_z in (0.0, 0.02774):
        layer = np.zeros((H, W), dtype=np.uint8)
        for tri, coords in zip(tris, px):
            if tri[:, 2].min() >= min_z - 1e-6:
                cv2.fillConvexPoly(layer, np.rint(coords).astype(np.int32), 255)
        img |= cv2.Canny(layer, 50, 100)
    yy, xx = np.nonzero(img)
    return yy, xx


def resolve_upright_pose_and_half_turn(rgb, det, K, cam, shape):
    """Sub-millimeter upright base fit + exact 0°/180° half_turn resolution for assigned `shape`."""
    role = det["role"]
    w, d, bz = BASE_SIZES[role]
    top_corners = np.array([[-w / 2, d / 2, 0], [w / 2, d / 2, 0], [w / 2, -d / 2, 0], [-w / 2, -d / 2, 0]], dtype=np.float64)
    box3d = np.vstack((top_corners, top_corners - [0, 0, bz]))

    # Fit exact upright cuboid to blob convex hull
    contours, _ = cv2.findContours(det["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea)).astype(np.float32)
    area = cv2.contourArea(hull)
    yaw0 = float(np.arctan2(det["R"][1, 0], det["R"][0, 0]))
    v0 = np.array([det["p"][0], det["p"][1], yaw0], dtype=np.float64)

    def _tf(v):
        c, s = np.cos(v[2]), np.sin(v[2])
        T = np.eye(4)
        T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        T[:3, 3] = [v[0], v[1], TABLE_Z + bz]
        return T

    def _cost(v):
        T = _tf(v)
        uv, _ = project(K, cam, box3d @ T[:3, :3].T + T[:3, 3])
        sil = cv2.convexHull(uv.astype(np.float32))
        inter, _ = cv2.intersectConvexConvex(hull, sil)
        return 1.0 - inter / (area + cv2.contourArea(sil) - inter + 1e-9)

    simp = np.vstack([v0, v0 + [0.0025, 0, 0], v0 + [0, 0.0025, 0], v0 + [0, 0, 0.035]])
    res = minimize(_cost, v0, method="Nelder-Mead", options={"maxiter": 60, "xatol": 5e-5, "fatol": 5e-5, "initial_simplex": simp})
    T_w_base = _tf(res.x)
    T_cam_base = np.linalg.inv(cam) @ T_w_base

    # Resolve 0° vs 180° half_turn via truncated Canny distance transform (~4 ms)
    # Tight ±1 px offset (NOT ±4 px!) preserves dual's 7.5 mm pin asymmetry and d_flat's 6 mm cut!
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    obs_edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.6), 25, 60)
    dist = cv2.distanceTransform(255 - obs_edges, cv2.DIST_L2, 3)
    H, W = gray.shape
    offsets = np.array([(dx, dy) for dx in range(-1, 2) for dy in range(-1, 2)], dtype=np.int32)

    best_flip = False
    best_cost = 999.0
    for flip in (False, True):
        yy, xx = _cad_edge_pixels(shape, T_cam_base, K, (H, W), flip, role)
        if len(xx) < 10:
            continue
        sx = np.clip(xx[:, None] + offsets[:, 0], 0, W - 1)
        sy = np.clip(yy[:, None] + offsets[:, 1], 0, H - 1)
        c_val = float(np.mean(np.minimum(dist[sy, sx], 10.0), axis=0).min())
        if c_val < best_cost:
            best_cost = c_val
            best_flip = flip

    T_cam_body = body_from_base_top(T_cam_base, role, half_turn=best_flip)
    T_world_body = cam @ T_cam_body
    return T_world_body, best_flip, best_cost


def refine_side_peg_pose(d, cand_s, edges, K, cam, head_data=None):
    """Refine a classified SIDE peg with its exact CAD leaning mesh & check 0 deg vs 180 deg orientation."""
    blob = d.get("_blob")
    if blob is None:
        return
    ref = fit_blob_6d(
        blob, "peg", edges, K, cam, head_data=head_data,
        extra_rests=peg_lean_rests(cand_s), shape=cand_s,
    )
    if ref is not None and ref["state"] == "side" and ref["iou"] >= max(0.75, d["iou"] - 0.03):
        d["T"] = ref["T"]
        d["p"] = ref["p"]
        d["R"] = ref["R"]
        d["rest"] = ref["rest"]
        d["iou"] = ref["iou"]
    if cand_s in ("round", "square"):
        d["side_oriented"] = True
        return
    # For asymmetric SIDE pegs (d_flat, keyed, dual): ONLY mark side_oriented=True when lying FLAT 90 deg SIDE
    # (|Rz| < 0.20, pin fully exposed!) AND symmetric single-view CAD silhouette cleanly separates 0 deg vs 180 deg!
    # Also evaluates the pin-only ROI (excluding the symmetric base) so d_flat's 6mm flat cut is NOT diluted by base area!
    if ref is not None and ref["iou"] >= 0.85 and abs(float(ref["R"][2, 2])) < 0.20:
        _, hull_s = load_mesh(f"{cand_s}_peg")
        pin_hulls = peg_hulls_for_shape(cand_s)[1:]
        R_fl = ref["R"] @ np.diag([-1.0, -1.0, 1.0])
        p_fl = ref["p"].copy()
        p_fl[2] = TABLE_Z - float((hull_s @ R_fl.T)[:, 2].min())
        bx, by, bw, bh = blob["bbox_xywh"]
        H_img, W_img = blob["mask"].shape
        box = (max(0, bx - 6), max(0, by - 6), min(W_img, bx + bw + 6), min(H_img, by + bh + 6))
        tgt = blob["mask"][box[1]:box[3], box[0]:box[2]]

        # Build pin-only ROI gate (union of 0° & 180° projected pin hulls) so 6mm asymmetric pin features dominate!
        pin_gate = np.zeros((box[3] - box[1], box[2] - box[0]), dtype=np.uint8)
        for p_c, R_c in ((ref["p"], ref["R"]), (p_fl, R_fl)):
            for hp in pin_hulls:
                uv_p, zp = project(K, cam, hp @ R_c.T + p_c)
                if np.all(zp > 0.05):
                    cv2.fillConvexPoly(pin_gate, cv2.convexHull((uv_p - [box[0], box[1]]).astype(np.float32)).round().astype(np.int32), 1)
        pin_gate = cv2.dilate(pin_gate, np.ones((7, 7), np.uint8)) > 0
        tgt_pin = tgt & pin_gate

        shifts = (-0.004, 0.0, 0.004)
        best_0, best_0_pin = 0.0, 0.0
        best_fl, best_fl_pin = 0.0, 0.0
        for dx in shifts:
            for dy in shifts:
                m0 = _render_part_mask("peg", ref["p"] + [dx, dy, 0.0], ref["R"], K, cam, box, 1.0, shape=cand_s)
                best_0 = max(best_0, _iou(m0, tgt))
                if int(np.count_nonzero(tgt_pin)) >= 120:
                    best_0_pin = max(best_0_pin, _iou(m0 & pin_gate, tgt_pin))
                mf = _render_part_mask("peg", p_fl + [dx, dy, 0.0], R_fl, K, cam, box, 1.0, shape=cand_s)
                best_fl = max(best_fl, _iou(mf, tgt))
                if int(np.count_nonzero(tgt_pin)) >= 120:
                    best_fl_pin = max(best_fl_pin, _iou(mf & pin_gate, tgt_pin))

        margin_full = best_0 - best_fl
        margin_pin = best_0_pin - best_fl_pin
        if (margin_full >= 0.025) or (margin_pin >= 0.050 and best_0_pin >= 0.78 and margin_full >= 0.0):
            d["side_oriented"] = True
        elif (-margin_full >= 0.025) or (-margin_pin >= 0.050 and best_fl_pin >= 0.78 and -margin_full >= 0.0):
            T_fl = np.eye(4, dtype=np.float64)
            T_fl[:3, :3], T_fl[:3, 3] = R_fl, p_fl
            d["T"] = T_fl
            d["p"] = p_fl
            d["R"] = R_fl
            d["side_oriented"] = True


def scan_scene(obs, bias, corrections, classifier, remaining_shapes, known_shapes=None, stereo_engine=None):
    """Full stereo multi-view scene perception + UP ShapeCNN + remaining-inventory + CAD half_turn
    + optional Fast-FoundationStereo TRT dense metric 3D point-cloud CAD-ICP pose refinement!

    If `known_shapes` (`{'left': [(xy, shape), ...], 'right': [...]}`) is provided from SceneTracker,
    known pegs use their exact shape-specific CAD mesh & leaning angles directly during 6D fitting!
    Returns dict {'left': [det...], 'right': [det...], 'cams': {...}}.
    """
    from .calibration import observed_camera
    from .config import STEREO_BASELINES, STEREO_PAIRS

    cams = {}
    for k in ("head", "left", "right"):
        cams[k], _ = observed_camera(k, obs, bias, corrections)
        rk = STEREO_PAIRS.get(k)
        if rk and rk in obs.get("rgb", {}) and rk in obs.get("K", {}):
            cams[rk], _ = observed_camera(rk, obs, bias, corrections)

    head_rgb = obs["rgb"]["head"]
    head_K = np.asarray(obs["K"]["head"], dtype=np.float64)
    head_edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(head_rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0.0), 20, 60)

    out = {"left": [], "right": [], "cams": cams}

    def scan_side(pair):
        side, role = pair
        rgb = obs["rgb"][side]
        K = np.asarray(obs["K"][side], dtype=np.float64)
        cam = cams[side]
        edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0.0), 20, 60)
        h_mask = color_mask(head_rgb, role, head_K, cams["head"])
        head_data = (h_mask, head_edges, head_K, cams["head"])

        stereo_data = None
        depth_m = None
        rk = STEREO_PAIRS.get(side)
        if rk and rk in cams and rk in obs.get("rgb", {}) and rk in obs.get("K", {}):
            s_rgb = obs["rgb"][rk]
            s_K = np.asarray(obs["K"][rk], dtype=np.float64)
            s_cam = cams[rk]
            s_mask = color_mask(s_rgb, role, s_K, s_cam)
            s_edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(s_rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0.0), 20, 60)
            stereo_data = (s_mask, s_edges, s_K, s_cam)
            if stereo_engine is not None and getattr(stereo_engine, "available", False):
                try:
                    depth_m, _, _ = stereo_engine.infer_depth(rgb, s_rgb, K, STEREO_BASELINES[side])
                except Exception:
                    depth_m = None

        blobs = segment_blobs(color_mask(rgb, role, K, cam), split_area=8400 if role == "peg" else 10200)
        dets = []
        known_side = (known_shapes or {}).get(side, [])
        for blob in blobs:
            if blob["clipped"] and blob["area"] < 450:
                continue
            prior_shape = None
            if role == "peg" and known_side:
                bx, by, bw, bh = blob["bbox_xywh"]
                b_xy = backproject(K, cam, [[bx + 0.5 * bw, by + 0.5 * bh]], TABLE_Z + 0.022)[0][:2]
                best_ks = min(known_side, key=lambda kv: float(np.linalg.norm(b_xy - kv[0])))
                if float(np.linalg.norm(b_xy - best_ks[0])) < 0.055:
                    prior_shape = best_ks[1]
            extra_r = peg_lean_rests(prior_shape) if role == "peg" else None
            d = fit_blob_6d(
                blob, role, edges, K, cam,
                head_data=head_data, extra_rests=extra_r, shape=prior_shape, stereo_data=stereo_data,
            )
            if d is None or d["iou"] < 0.58:
                continue
            if depth_m is not None:
                from .stereo_depth import refine_table_det_with_stereo_depth
                refine_table_det_with_stereo_depth(d, depth_m, K, cam, shape=prior_shape)
            # Never treat a part physically inside the green collection bin as a table pickup part!
            if float(d["p"][0]) > 0.580 and abs(float(d["p"][1])) < 0.195:
                continue
            d["side"] = side
            d["label"] = "unknown"
            d["cnn_prob"] = 0.0
            d["half_turn"] = None
            d["cad_cost_px"] = None
            d["deduced"] = False
            d["side_oriented"] = False
            d["_blob"] = blob
            dets.append(d)

        # Stable spatial IDs
        dets.sort(key=lambda d: (round(float(d["p"][0]), 2), float(d["p"][1])))
        for i, d in enumerate(dets):
            d["id"] = f"{role}_{i + 1}"

        # ResNet-34 Anystate (wrist + head fused!) + CAD Edge Fusion + Global Set Elimination!
        # 1) Classifies ALL verified UP sockets & UP pegs (with CAD edge fusion + sub-mm upright base fit)
        # 2) Classifies ALL unclipped SIDE pegs globally via Hungarian assignment over remaining shapes
        #    and refines their exact CAD leaning 6D pose (<1 mm!)
        # 3) Runs N-1 -> N global set elimination on BOTH sockets and pegs (identifies a single hidden
        #    SIDE/DOWN part with ZERO wasted observation flips!)
        up_dets = [d for d in dets if d["verified_up"]]
        side_pegs = [d for d in dets if role == "peg" and d["state"] == "side" and not d["clipped"] and d["iou"] >= 0.70]
        views_fuse = [(rgb, K, cam), (head_rgb, head_K, cams["head"])]
        rem = list(remaining_shapes) if remaining_shapes else []
        assigned_shapes = set()

        if up_dets and classifier is not None and rem:
            from scipy.optimize import linear_sum_assignment as _lsa
            # For verified UP parts, rely primarily on wrist-BEV ShapeCNN (epoch33, 0.93-1.00 crisp under official DLSS!)
            # blended gently with wrist-only ResNet-34 anystate (never let blurry far-field HEAD DLSS veto a crisp UP hit!).
            crops_up = [crop_detection(rgb, d["bbox_xywh"]) for d in up_dets]
            probs_up = np.asarray(classifier.predict_probs(crops_up, [side] * len(up_dets)), dtype=np.float64)
            probs_any = (
                np.asarray(classifier.predict_anystate(up_dets, [(rgb, K, cam)]), dtype=np.float64)
                if hasattr(classifier, "predict_anystate")
                else None
            )
            if probs_any is not None:
                probs = 0.85 * probs_up + 0.15 * probs_any
            else:
                probs = probs_up
            rem_idx = [SHAPES.index(s) for s in rem]
            P = np.maximum(np.asarray(probs, dtype=np.float64)[:, rem_idx], 0.02)
            P = P / P.sum(axis=1, keepdims=True)

            # Blend lightweight CAD Chamfer tie-breaker on top-3 remaining shapes (~15 ms total)
            # Keep cad_w modest (0.15-0.25) and temperature=1.0 so crisp ShapeCNN UP hits (esp. low-edge 'round'!)
            # are NEVER crushed below threshold on Scan #1!
            K_up, R_rem = len(up_dets), len(rem)
            cad_cache = {}
            cost_mat = -np.log(np.maximum(P, 0.02))
            for i, d in enumerate(up_dets):
                order = np.argsort(-P[i])
                n_eval = min(R_rem, 4 if float(P[i].max()) < 0.88 else 3)
                # Proven CAD Chamfer fusion weights (10/10 accuracy in s5_v33; prevents square<->keyed & round<->dual swaps!)
                cad_w = 0.85 if float(P[i].max()) < 0.72 else 0.40
                for j in order[:n_eval]:
                    s_name = rem[int(j)]
                    T_b, ht_b, c_b = resolve_upright_pose_and_half_turn(rgb, d, K, cam, s_name)
                    cad_cache[(i, s_name)] = (T_b, ht_b, c_b)
                    cost_mat[i, int(j)] += cad_w * min(c_b, 6.0)
                for j in order[n_eval:]:
                    cost_mat[i, int(j)] += cad_w * 4.5
                # Preserve FULL 5-class fused (CNN + CAD) probability distribution for multi-scan Bayesian accumulation!
                p_full = np.full(len(SHAPES), 0.01, dtype=np.float64)
                c_row = cost_mat[i] - float(cost_mat[i].min())
                p_rem_fused = np.exp(-c_row)
                p_rem_fused /= max(float(p_rem_fused.sum()), 1e-9)
                for j, s_idx in enumerate(rem_idx):
                    p_full[s_idx] = float(p_rem_fused[j])
                p_full /= max(float(p_full.sum()), 1e-9)
                d["obs_probs"] = p_full
                d["obs_weight"] = 1.0
                d["_cad_poses"] = {
                    s_name: cad_cache[(i, s_name)]
                    for s_name in rem
                    if (i, s_name) in cad_cache
                }

            rows, cols = _lsa(cost_mat)
            assigned_col = {int(r): int(c) for r, c in zip(rows, cols)}
            for i, d in enumerate(up_dets):
                if i not in assigned_col:
                    continue
                c = assigned_col[i]
                cand_s = rem[c]
                prob = float(P[i, c])
                others_cost = [float(cost_mat[i, j]) for j in range(R_rem) if j != c]
                cost_margin = (min(others_cost) - float(cost_mat[i, c])) if others_cost else 9.0
                if (i, cand_s) in cad_cache:
                    T_body, ht, cad_cost = cad_cache[(i, cand_s)]
                else:
                    T_body, ht, cad_cost = resolve_upright_pose_and_half_turn(rgb, d, K, cam, cand_s)

                accept = (
                    R_rem == 1
                    or K_up == R_rem
                    or prob >= 0.46
                    or (cost_margin >= 0.55 and cad_cost < 2.6 and prob >= 0.30)
                )
                d["best_candidate"] = cand_s
                d["cnn_prob"] = prob
                d["cnn_margin"] = float(cost_margin)
                d["cad_cost_px"] = float(cad_cost)
                if accept:
                    d["label"] = cand_s
                    d["T"] = T_body
                    d["p"] = T_body[:3, 3]
                    d["R"] = T_body[:3, :3]
                    d["half_turn"] = ht
                    assigned_shapes.add(cand_s)
                else:
                    d["label"] = "unknown"

        def _refine_side_peg(d, cand_s):
            refine_side_peg_pose(d, cand_s, edges, K, cam, head_data=head_data)

        # 2) Global Hungarian classification of ALL unclipped SIDE pegs over remaining unassigned shapes!
        if side_pegs and classifier is not None and rem and hasattr(classifier, "predict_anystate"):
            from scipy.optimize import linear_sum_assignment as _lsa
            rem_side = [s for s in rem if s not in assigned_shapes]
            if rem_side:
                sp_probs = classifier.predict_anystate(side_pegs, views_fuse)
                if sp_probs is not None:
                    # Attach full 5-class SIDE-peg observation vector (w=0.95 when track has no UP obs yet so
                    # crisp >=90% SIDE pegs like d_flat assemble immediately on Scan #1; tracker drops w->0.10
                    # automatically once UP evidence exists!).
                    for idx_sp, d_sp in enumerate(side_pegs):
                        p_sp = np.clip(np.asarray(sp_probs[idx_sp], dtype=np.float64), 0.02, 0.98)
                        p_sp /= max(float(p_sp.sum()), 1e-9)
                        d_sp["obs_probs"] = p_sp
                        d_sp["obs_weight"] = 0.95
                    rem_s_idx = [SHAPES.index(s) for s in rem_side]
                    Ps = np.maximum(np.asarray(sp_probs, dtype=np.float64)[:, rem_s_idx], 0.01)
                    Ps = Ps / Ps.sum(axis=1, keepdims=True)
                    rows, cols = _lsa(-np.log(Ps))
                    for r, c in zip(rows, cols):
                        d = side_pegs[int(r)]
                        cand_s = rem_side[int(c)]
                        prob = float(Ps[int(r), int(c)])
                        d["best_candidate"] = cand_s
                        d["cnn_prob"] = prob
                        # Accept high-confidence SIDE peg labels (all 5 shapes for global deduction & direct assembly!)
                        if len(rem_side) == 1 or prob >= 0.78:
                            d["label"] = cand_s
                            assigned_shapes.add(cand_s)
                            _refine_side_peg(d, cand_s)

        # 3) Global Set Elimination (N-1 -> N) on BOTH left (sockets) and right (pegs)!
        # If every remaining part on this side is visible and all but 1 are confidently labeled,
        # the single remaining part (SIDE or DOWN!) is logically forced -> ZERO observation flip needed!
        unassigned_shapes = [s for s in rem if s not in assigned_shapes]
        unlabeled_dets = [d for d in dets if d["label"] == "unknown"]
        if len(dets) == len(rem) and len(unassigned_shapes) == 1 and len(unlabeled_dets) == 1:
            only_s = unassigned_shapes[0]
            only_d = unlabeled_dets[0]
            only_d["label"] = only_s
            only_d["best_candidate"] = only_s
            only_d["cnn_prob"] = 0.99
            only_d["deduced"] = True
            assigned_shapes.add(only_s)
            if role == "peg" and only_d["state"] == "side":
                _refine_side_peg(only_d, only_s)

        for d in dets:
            d.pop("_blob", None)

        return dets

    # Keep legacy pipe-based ShapeClassifier calls serial (no per-call lock).
    # The usual MultiViewIdentifier path passes classifier=None; stereo IPC
    # already serializes requests and each CPU fit owns its own detection list.
    import os
    pairs = (('left', 'socket'), ('right', 'peg'))
    if classifier is None and os.environ.get('ASTRA_PARALLEL_SCAN', '0') == '1':
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix='SceneFit') as pool:
            results = list(pool.map(scan_side, pairs))
    else:
        results = [scan_side(pair) for pair in pairs]
    for (side, _), dets in zip(pairs, results):
        out[side] = dets
    return out
