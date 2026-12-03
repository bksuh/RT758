"""CAD-only parallel-jaw contact geometry, independent of seeds and simulator GT.

The base faces are shared by all five pegs. Candidate contact patches are clipped
against the real 32 x 62 mm finger pads instead of treating a single deepest
finger corner as evidence of a stable grasp.
"""
import numpy as np

from .config import FINGER_BOTTOM_IN_TCP, FINGER_WIDTH, PALM_BOTTOM_IN_TCP, PEG_BASE_H, PEG_D, PEG_W


def _clip(poly, axis, bound, keep_less):
    out = []
    if not len(poly):
        return np.empty((0, 2))
    prev = poly[-1]
    prev_in = prev[axis] <= bound if keep_less else prev[axis] >= bound
    for cur in poly:
        cur_in = cur[axis] <= bound if keep_less else cur[axis] >= bound
        if cur_in != prev_in:
            t = (bound - prev[axis]) / (cur[axis] - prev[axis])
            out.append(prev + t * (cur - prev))
        if cur_in:
            out.append(cur)
        prev, prev_in = cur, cur_in
    return np.asarray(out).reshape(-1, 2)


def contact_quality(T_tcp_part):
    """Minimum flat contact area on the two opposite peg-base faces (mm²)."""
    T = np.asarray(T_tcp_part, float)
    R, p = T[:3, :3], T[:3, 3]
    axis = int(np.argmax(np.abs(R[0, :2])))
    other = 1 - axis
    spans = (PEG_W, PEG_D)
    angle = float(np.degrees(np.arccos(np.clip(abs(R[0, axis]), 0, 1))))
    areas, centroids = [], []
    # Trim the beveled boundary by 1 mm: contact only on the base's flat core.
    for sign in (-1, 1):
        pts = np.zeros((4, 3))
        pts[:, axis] = sign * spans[axis] / 2
        pts[:, other] = [-spans[other]/2 + .001, spans[other]/2 - .001,
                         spans[other]/2 - .001, -spans[other]/2 + .001]
        pts[:, 2] = [.001, .001, PEG_BASE_H-.001, PEG_BASE_H-.001]
        poly = (pts @ R.T + p)[:, 1:]
        for a, b, less in ((0, -FINGER_WIDTH/2, False), (0, FINGER_WIDTH/2, True),
                           (1, FINGER_BOTTOM_IN_TCP, False), (1, PALM_BOTTOM_IN_TCP+.0015, True)):
            poly = _clip(poly, a, b, less)
        if len(poly) < 3:
            areas.append(0.0)
            continue
        cross = poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]
        area = abs(float(cross.sum())) / 2
        areas.append(area * 1e6)
        centroids.append(np.mean(poly, axis=0))
    return {"area_mm2": min(areas), "face_angle_deg": angle,
            "closing_offset_mm": abs(float(p[0]))*1e3, "axis": axis}
