"""Offline pose diagnostics: body orientation and mating-interface equivalence.

Interface symmetry must never hide a bad grasp of the rectangular body. Keep
the full body rotation error alongside this additional assembly-only metric.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=None)
def _interface_rotation(shape):
    path = Path(__file__).resolve().parents[1]/'sim/blocks/mating_frames.json'
    return json.loads(path.read_text())['pairs'][shape]['rotation']


def pose_errors(estimate, truth, shape=None):
    a, b = np.asarray(estimate), np.asarray(truth)
    axis = float(np.degrees(np.arccos(np.clip(a[:3, 2] @ b[:3, 2], -1, 1))))
    full = float(np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))
    result = dict(position_mm=float(np.linalg.norm(a[:3, 3]-b[:3, 3])*1000),
                  rotation_deg=full, axis_deg=axis)
    if shape is not None:
        symmetry = _interface_rotation(shape)
        if symmetry['kind'] == 'continuous':
            # Minimizing over all twists about the local insertion axis leaves
            # precisely the directed axis angle. A 180-degree flip is NOT free.
            equivalent = axis
        else:
            angles = np.asarray(symmetry['equivalent_twists_deg'], dtype=float).reshape(-1, 1)
            twists = Rotation.from_euler('z', angles, degrees=True).as_matrix()
            relative = np.swapaxes(a[:3, :3] @ twists, -1, -2) @ b[:3, :3]
            equivalent = float(np.degrees(Rotation.from_matrix(relative).magnitude()).min())
        result['interface_rotation_deg'] = equivalent
    return result
