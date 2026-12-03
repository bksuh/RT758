"""CAD mating frames and rigid transforms; no simulator or motion commands.

T_A_B maps coordinates in B into A. Input poses refer to the CAD body link
(base bottom), not the RGB estimator's base-top frame. All lengths are metres.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

BLOCKS = Path(__file__).resolve().parent / 'blocks'
CATALOG = BLOCKS / 'mating_frames.json'


def load_catalog(path=CATALOG, *, verify_assets=False):
    """Load local design data, optionally rejecting changed CAD assets."""
    path = Path(path)
    catalog = json.loads(path.read_text())
    if catalog['schema_version'] != 1 or catalog['units'] != 'metres':
        raise ValueError('Unsupported mating catalog')
    if verify_assets:
        for relative, expected in catalog['asset_sha256'].items():
            source = path.parent / relative
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError(f'CAD asset changed or missing: {relative}')
    return catalog


def _spec(shape, catalog):
    catalog = load_catalog() if catalog is None else catalog
    try:
        return catalog['pairs'][shape]
    except KeyError as exc:
        raise ValueError(f'Unknown mating shape: {shape}') from exc


def _pose(value):
    T = np.array(value, dtype=float, copy=True)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError('Pose must be a finite 4x4 rigid transform')
    R = T[:3, :3]
    if (not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8, rtol=0) or
            not np.allclose(R.T @ R, np.eye(3), atol=1e-6, rtol=0) or
            not np.isclose(np.linalg.det(R), 1, atol=1e-6, rtol=0)):
        raise ValueError('Pose must contain a proper rotation, not scale/reflection')
    return T


def body_from_base_top(T_reference_base_top, role, *, half_turn):
    """Convert a resolved RGB base-top pose to the CAD body-link pose.

    The caller MUST resolve the base rectangle's 180-degree ambiguity using
    shape evidence. ``half_turn`` is that decision, not a simulator label.
    This does not lift the classifier's 2D pixel offset into a 3D correction.
    """
    if role not in ('peg', 'socket'):
        raise ValueError('Role must be peg or socket')
    if type(half_turn) not in (bool, np.bool_):
        raise ValueError('An explicit resolved half_turn boolean is required')
    T = _pose(T_reference_base_top)
    # All five families share these measured base-top heights.
    height = load_catalog()['pairs']['round'][role]['base_top_z_m']
    correction = np.eye(4)
    if half_turn:
        correction[:3, :3] = np.diag([-1., -1., 1.])
    correction[2, 3] = -height
    return T @ correction


def mating_frame(T_reference_body, shape, role, frame, *, catalog=None):
    """Return a CAD-defined entry, shoulder or tip datum in any reference frame."""
    spec = _spec(shape, catalog)
    if role not in ('peg', 'socket') or frame not in spec[role]['frames']:
        raise ValueError(f'Unknown mating frame: {role}/{frame}')
    return _pose(T_reference_body) @ np.asarray(spec[role]['frames'][frame], float)


def peg_target_pose(T_reference_socket, shape, *, insertion_depth_m=None,
                    twist_rad=0., catalog=None):
    """Desired peg BODY pose relative to an observed socket BODY pose.

    Depth 0: tip datum at socket entry. Positive: inward along socket -Z.
    Negative: pre-insertion standoff. None: nominal shoulder seating (30 mm).
    Twist is about socket +Z before Rx(pi); only design-equivalent twists
    are accepted. The result is geometric; it is not a collision-free route.
    """
    spec = _spec(shape, catalog)
    depth = spec['fit']['seated_insertion_depth_m'] if insertion_depth_m is None else float(insertion_depth_m)
    twist = float(twist_rad)
    if not np.isfinite([depth, twist]).all():
        raise ValueError('Depth and twist must be finite')
    if depth > spec['fit']['seated_insertion_depth_m'] + 1e-9:
        raise ValueError('Insertion exceeds the CAD shoulder stop')
    rotation = spec['rotation']
    if rotation['kind'] == 'discrete':
        angles = np.deg2rad(rotation['equivalent_twists_deg'])
        differences = np.arctan2(np.sin(twist-angles), np.cos(twist-angles))
        if np.min(np.abs(differences)) > 1e-6:
            raise ValueError(f'Twist is not a mating-equivalent orientation for {shape}')
    c, s = np.cos(twist), np.sin(twist)
    entry_T_tip = np.eye(4)
    entry_T_tip[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1., -1., -1.])
    entry_T_tip[2, 3] = -depth
    return (mating_frame(T_reference_socket, shape, 'socket', 'entry', catalog=catalog)
            @ entry_T_tip @ np.linalg.inv(np.asarray(spec['peg']['frames']['tip'])))


def tcp_target_pose(T_reference_part_target, T_tcp_part):
    """Map a part target to TCP using a known/estimated part-in-gripper pose.

    T_tcp_part maps CAD body points into TCP coordinates. It must be obtained
    from the grasp/observation; CAD mating definitions do not determine it.
    """
    return _pose(T_reference_part_target) @ np.linalg.inv(_pose(T_tcp_part))
