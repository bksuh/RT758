from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from pose_metrics import pose_errors
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sim'))
from mating import peg_target_pose


class InterfaceSymmetryTests(unittest.TestCase):
    @staticmethod
    def pose(rotation):
        out = np.eye(4)
        out[:3, :3] = rotation
        return out

    def test_equivalent_twists_preserve_body_error(self):
        # Use a tilted world frame: symmetry belongs to the LOCAL mating axis.
        world = Rotation.from_euler('xyz', [22, -31, 17], degrees=True).as_matrix()
        truth = self.pose(world)
        for shape, angles in [('round', [-179, -73, 11, 91, 169]),
                              ('square', [-180, -90, 90, 180, 270])]:
            for angle in angles:
                with self.subTest(shape=shape, angle=angle):
                    estimate = self.pose(world @ Rotation.from_euler('z', angle, degrees=True).as_matrix())
                    errors = pose_errors(estimate, truth, shape)
                    self.assertAlmostEqual(errors['interface_rotation_deg'], 0., delta=2e-6)
                    self.assertGreater(errors['rotation_deg'], 1.)
        diagonal = self.pose(world @ Rotation.from_euler('z', 45, degrees=True).as_matrix())
        self.assertAlmostEqual(pose_errors(diagonal, truth, 'square')['interface_rotation_deg'], 45.)

    def test_symmetry_does_not_hide_lean_or_upside_down(self):
        for shape in ('round', 'square'):
            for tilt in (8., 180.):
                estimate = self.pose(Rotation.from_euler('x', tilt, degrees=True).as_matrix()
                                     @ Rotation.from_euler('z', 90, degrees=True).as_matrix())
                result = pose_errors(estimate, np.eye(4), shape)
                self.assertAlmostEqual(result['axis_deg'], tilt)
                self.assertAlmostEqual(result['interface_rotation_deg'], tilt)

    def test_asymmetric_parts_and_tcp_keep_full_orientation(self):
        estimate = self.pose(Rotation.from_euler('z', 90, degrees=True).as_matrix())
        for shape in ('d_flat', 'keyed', 'dual'):
            self.assertAlmostEqual(pose_errors(estimate, np.eye(4), shape)['interface_rotation_deg'], 90.)
        tcp = pose_errors(estimate, np.eye(4))
        self.assertNotIn('interface_rotation_deg', tcp)
        self.assertAlmostEqual(tcp['rotation_deg'], 90.)

    def test_actual_mating_target_accepts_only_interface_equivalent_twists(self):
        socket = self.pose(Rotation.from_euler('xyz', [8, -3, 27], degrees=True).as_matrix())
        for shape, angles in [('round', [-149., 13.7, 45., 98.2, 271.]),
                              ('square', [0., 90., 180., 270.])]:
            for angle in angles:
                peg = peg_target_pose(socket, shape, twist_rad=np.deg2rad(angle))
                self.assertAlmostEqual(float(peg[:3, 2] @ socket[:3, 2]), -1.)
        with self.assertRaises(ValueError):
            peg_target_pose(socket, 'square', twist_rad=np.deg2rad(45.))


if __name__ == '__main__':
    unittest.main()
