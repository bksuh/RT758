"""Resolve silhouette-similar CAD rest poses using measured stereo geometry."""
import numpy as np
from scipy.spatial.transform import Rotation
from .stereo_depth import cad_kdtree, masked_depth_to_world, refine_pose_icp_3d


def fit_base_plane(points, prior_axis):
    """Robust visible base-plane normal, excluding near-perpendicular side faces."""
    points = np.asarray(points, float)
    axis = np.asarray(prior_axis, float)
    if len(points) < 40:
        return None
    rng = np.random.default_rng(271)
    best = None
    for _ in range(100):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b-a, c-a)
        size = np.linalg.norm(n)
        if size < 1e-7:
            continue
        n /= size
        if abs(n@axis) < .64:
            continue
        inside = abs((points-a)@n) < .002
        if best is None or inside.sum() > best.sum():
            best = inside
    if best is None or best.mean() < .55 or best.sum() < 35:
        return None
    p = points[best]
    _, s, vh = np.linalg.svd(p-p.mean(0), full_matrices=False)
    if s[1]/np.sqrt(len(p)) < .006:
        return None  # A narrow visible edge cannot establish a plane.
    n = vh[-1]
    if n@axis < 0:
        n = -n
    return dict(normal=n, angle_deg=float(np.degrees(np.arccos(np.clip(n@axis, -1, 1)))),
                inlier_fraction=float(best.mean()), rmse_mm=float(s[-1]/np.sqrt(len(p))*1000))


def observed_base_plane(shape, rgb, depth, K, cam, T_prior):
    import cv2
    from . import fp_pose
    mask = fp_pose.silhouette(f'{shape}_peg', T_prior, K, cam, rgb.shape[:2]).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((17, 17), np.uint8)).astype(bool) & fp_pose._hue_mask(rgb, 'peg')
    pts = masked_depth_to_world(depth, mask, K, cam, stride=1, max_pts=600)
    centre = T_prior[:3,3] + T_prior[:3,2]*.0105
    pts = pts[np.linalg.norm(pts-centre, axis=1) < .075]
    return fit_base_plane(pts, T_prior[:3,2])


def depth_rest_scores(hypotheses, points, shape):
    """Fit XY/yaw only; preserve each physically valid CAD/table contact pose.

    Score all measured points with capped distances, including outliers. Scoring
    only the trimmed inliers can reward a wrong slope that fits a tiny patch.
    """
    tree, _ = cad_kdtree('peg', shape=shape)
    scored = []
    for h in hypotheses:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = h['R'], h['p']
        res = refine_pose_icp_3d(points, T, 'peg', shape=shape, fit_z=False,
                                 fit_yaw=True, trim_m=.012, max_shift_xy=.018)
        T[:3, :3] = Rotation.from_euler('z', res['dyaw']).as_matrix() @ T[:3, :3]
        T[:2, 3] += res['dxyz'][:2]
        ds, _ = tree.query((points-T[:3, 3]) @ T[:3, :3], workers=1)
        score = float(np.sqrt(np.mean(np.minimum(ds, .015)**2))*1000)
        scored.append((score, h, T))
    return sorted(scored, key=lambda v: v[0])


def validate_pad_rest(det, depth, K, cam, shape):
    if det.get('role') != 'peg' or not det.get('pose_hypotheses'):
        return False
    pts = masked_depth_to_world(depth, det['mask'], K, cam, stride=2, max_pts=350)
    from .config import TABLE_Z
    pts = pts[pts[:, 2] > TABLE_Z+.006]
    if len(pts) < 35:
        return False
    hyps = [h for h in det['pose_hypotheses'] if h['iou'] >= max(.70, det['iou']-.10)]
    if not hyps:
        return False
    scores = depth_rest_scores(hyps, pts, shape)
    current = next((s for s, h, _ in scores if h['rest']==det['rest'] and np.dot(h['R'][:,2], det['R'][:,2])>.98), None)
    score, h, T = scores[0]
    det['rest_depth_rmse_mm'] = score
    if score > 5.0 or (current is not None and current-score < 1.0):
        return False
    det.update(T=T, R=T[:3,:3], p=T[:3,3], rest=h['rest'], state=h['state'], iou=h['iou'])
    det['depth_rest_changed'] = True
    return True
