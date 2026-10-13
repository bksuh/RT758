"""Independent visual-mesh clearance check for the recorded dual-arm regression.

Convex envelopes conservatively enclose the rendered meshes. Positive clearance
proves separation at a sampled pose, not continuous safety or self-collision.
This checker never changes controller commands.
"""
import ctypes
from pathlib import Path
import struct
import subprocess
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import numpy as np
import PyKDL as kdl
import pytest
from teleop.separation_workspace import SeparationWorkspace
from teleop.urdf_kdl import _pose_to_frame
import xacro


class MeshClearance:
    """Use URDF tree transforms, independently of the controller's KDL chain."""

    def __init__(self, library, description):
        self.lib = ctypes.CDLL(str(library))
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        self.lib.add_shape.argtypes = [array, ctypes.c_int]
        self.lib.minimum_distance.argtypes = [array, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self.lib.minimum_distance.restype = ctypes.c_double
        for name, count in [('add_box', 3), ('add_cylinder', 2), ('add_sphere', 1)]:
            getattr(self.lib, name).argtypes = [ctypes.c_double] * count
        self.tree = SeparationWorkspace(description, [1.0, 0.0, 0.0], -0.33)
        self.shapes = []
        for link in ET.fromstring(description).findall('link'):
            for visual in link.findall('visual'):
                geometry = next(iter(visual.find('geometry')))
                if geometry.tag == 'mesh':
                    package, relative = geometry.get('filename')[10:].split('/', 1)
                    data = (Path(get_package_share_directory(package)) / relative).read_bytes()
                    vertices = np.array([v[3:12] for v in struct.iter_unpack('<12fH', data[84:])])
                    vertices = np.unique(vertices.reshape(-1, 3), axis=0).astype('float64')
                    vertices *= [float(v) for v in geometry.get('scale', '1 1 1').split()]
                    self.lib.add_shape(vertices, len(vertices))
                elif geometry.tag == 'box':
                    self.lib.add_box(*[float(v) / 2 for v in geometry.get('size').split()])
                elif geometry.tag == 'cylinder':
                    self.lib.add_cylinder(float(geometry.get('radius')),
                                          float(geometry.get('length')) / 2)
                elif geometry.tag == 'sphere':
                    self.lib.add_sphere(float(geometry.get('radius')))
                else:
                    raise ValueError(f'Unsupported visual geometry: {geometry.tag}')
                self.shapes.append((link.get('name'), _pose_to_frame(visual.find('origin'))))

    def poses(self, joints, gripper, base_x):
        values = {**dict(zip([f'joint{i}' for i in range(1, 7)], joints)),
                  'rh_r1_joint': gripper}
        frames = {self.tree.root: kdl.Frame(kdl.Vector(base_x, 0.0, 0.0))}
        for name, kind, parent, child, origin, axis, mimic in self.tree.joints:
            value = values.get(name, 0.0)
            if mimic:
                value = values.get(mimic[0], 0.0) * mimic[1] + mimic[2]
            values[name] = value
            motion = kdl.Frame()
            if kind in ('revolute', 'continuous'):
                motion.M = kdl.Rotation.Rot(axis, value)
            elif kind == 'prismatic':
                motion.p = axis * value
            frames[child] = frames[parent] * origin * motion
        result = []
        for link, origin in self.shapes:
            frame = frames[link] * origin
            result.append([*frame.p, *frame.M.GetQuaternion()])
        return result

    def distance(self, left, right, grippers=(0.0, 0.0)):
        poses = np.array([*self.poses(left, grippers[0], 0.35),
                          *self.poses(right, grippers[1], -0.35)], dtype='float64')
        pair = (ctypes.c_int * 2)()
        distance = self.lib.minimum_distance(poses, len(self.shapes), pair)
        return distance, tuple(self.shapes[index][0] for index in pair)


@pytest.fixture(scope='session')
def mesh_clearance(tmp_path_factory):
    """Compile the test-only Bullet bridge; requires g++ and libbullet-dev."""
    output = tmp_path_factory.mktemp('mesh-clearance') / 'clearance.so'
    subprocess.run(['g++', '-O2', '-fPIC', '-shared',
                    str(Path(__file__).with_suffix('.cpp')), '-o', str(output),
                    '-I/usr/include/bullet', '-lBulletCollision', '-lLinearMath'], check=True)
    model = Path(get_package_share_directory('omy_description')) / 'urdf/omy_f3m.urdf.xacro'
    return MeshClearance(output, xacro.process_file(str(model)).toxml())
