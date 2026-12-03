"""Resolve silhouette-similar CAD rest poses using measured stereo geometry."""
import numpy as np
from scipy.spatial.transform import Rotation
from .stereo_depth import cad_kdtree, masked_depth_to_world, refine_pose_icp_3d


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
