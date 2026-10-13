"""Conservative half-space workspace using the URDF's collision geometry."""
from functools import lru_cache
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import PyKDL as kdl

from teleop.motion_mapping import finite
from teleop.urdf_kdl import _pose_to_frame


@lru_cache(maxsize=32)
def mesh_bounds(filename):
    """Read binary STL bounds without adding a collision-engine dependency."""
    if filename.startswith('package://'):
        package, relative = filename[10:].split('/', 1)
        path = Path(get_package_share_directory(package)) / relative
    else:
        path = Path(filename)
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f'Invalid binary STL: {path}')
    count = struct.unpack_from('<I', data, 80)[0]
    if len(data) != 84 + 50 * count:
        raise ValueError(f'Separation workspace requires binary STL: {path}')
    lower, upper = [math.inf] * 3, [-math.inf] * 3
    for triangle in struct.iter_unpack('<12fH', data[84:]):
        for vertex in (triangle[3:6], triangle[6:9], triangle[9:12]):
            for axis, value in enumerate(vertex):
                lower[axis] = min(lower[axis], value)
                upper[axis] = max(upper[axis], value)
    if not finite(lower + upper):
        raise ValueError(f'Non-finite or empty STL: {path}')
    return lower, upper


class SeparationWorkspace:
    """Keep every collision shape on one side of a plane in the robot root.

    Each shape is enclosed by a local box. Its projected extent is conservative
    under rotation, including gripper mimic joints. This is a workspace rule,
    not a general collision planner or a self-collision check.
    """

    def __init__(self, description, normal, minimum):
        if len(normal) != 3 or not finite([*normal, minimum]):
            raise ValueError('Separation plane must be finite')
        self.normal = kdl.Vector(*normal)
        if self.normal.Norm() < 1e-9:
            raise ValueError('Separation plane normal must be nonzero')
        self.normal.Normalize()
        self.minimum = minimum
        root = ET.fromstring(description)
        joints = list(root.findall('joint'))
        children = {j.find('child').get('link') for j in joints}
        roots = [link.get('name') for link in root.findall('link')
                 if link.get('name') not in children]
        if len(roots) != 1:
            raise ValueError('Separation model must have a single root')
        self.root = roots[0]
        self.joints, known = [], {self.root}
        while joints:
            ready = [j for j in joints if j.find('parent').get('link') in known]
            if not ready:
                raise ValueError('Separation model has a disconnected joint tree')
            for joint in ready:
                axis = joint.find('axis')
                vector = ([float(x) for x in axis.get('xyz').split()]
                          if axis is not None else [1, 0, 0])
                mimic = joint.find('mimic')
                self.joints.append((
                    joint.get('name'), joint.get('type'), joint.find('parent').get('link'),
                    joint.find('child').get('link'), _pose_to_frame(joint.find('origin')),
                    kdl.Vector(*vector),
                    None if mimic is None else (mimic.get('joint'),
                                                float(mimic.get('multiplier', '1')),
                                                float(mimic.get('offset', '0')))))
                known.add(joint.find('child').get('link'))
                joints.remove(joint)
        self.shapes = []
        for link in root.findall('link'):
            for collision in link.findall('collision'):
                geometry = collision.find('geometry')
                shape = next(iter(geometry))
                if shape.tag == 'mesh':
                    lo, hi = mesh_bounds(shape.get('filename'))
                    scale = [float(v) for v in shape.get('scale', '1 1 1').split()]
                    lo, hi = ([v * s for v, s in zip(side, scale)] for side in (lo, hi))
                elif shape.tag == 'box':
                    hi = [float(v) / 2 for v in shape.get('size').split()]
                    lo = [-v for v in hi]
                elif shape.tag in ('cylinder', 'sphere'):
                    radius = float(shape.get('radius'))
                    hi = [radius, radius, float(shape.get('length')) / 2
                          if shape.tag == 'cylinder' else radius]
                    lo = [-v for v in hi]
                else:
                    raise ValueError(f'Unsupported separation geometry: {shape.tag}')
                center = kdl.Vector(*((a + b) / 2 for a, b in zip(lo, hi)))
                half = [(b - a) / 2 for a, b in zip(lo, hi)]
                self.shapes.append((link.get('name'), _pose_to_frame(collision.find('origin')),
                                    center, half))
        if not self.shapes:
            raise ValueError('Separation model has no collision geometry')

    def clearance(self, positions):
        frames, values = {self.root: kdl.Frame()}, dict(positions)
        for name, kind, parent, child, origin, axis, mimic in self.joints:
            value = values.get(name, 0.0)
            if mimic is not None:
                source, multiplier, offset = mimic
                value = values.get(source, 0.0) * multiplier + offset
            values[name] = value
            motion = kdl.Frame()
            if kind in ('revolute', 'continuous'):
                motion.M = kdl.Rotation.Rot(axis, value)
            elif kind == 'prismatic':
                motion.p = axis * value
            frames[child] = frames[parent] * origin * motion
        minimum = math.inf
        for link, origin, center, half in self.shapes:
            frame = frames[link] * origin
            extent = sum(abs(kdl.dot(self.normal, axis)) * size for axis, size in
                         zip((frame.M.UnitX(), frame.M.UnitY(), frame.M.UnitZ()), half))
            minimum = min(minimum, kdl.dot(self.normal, frame * center) - extent - self.minimum)
        return minimum

    def allows(self, positions):
        return finite(positions.values()) and self.clearance(positions) >= -1e-9
