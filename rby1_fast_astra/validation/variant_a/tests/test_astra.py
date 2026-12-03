from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from fast_assembly.mission import direct_peg_ready
from fast_assembly.fp_pose import confirm_large_tilt


class AstraRegression(unittest.TestCase):
    def test_inverted_asymmetric_peg_does_not_require_two_flips(self):
        for shape in ("keyed", "dual", "d_flat"):
            self.assertTrue(direct_peg_ready({"label": shape, "state": "down", "verified_up": False}))
        self.assertFalse(direct_peg_ready({"label": "unknown", "state": "down", "verified_up": False}))
        self.assertFalse(direct_peg_ready({"label": "keyed", "state": "side", "verified_up": False}))

    def test_consistent_real_lean_is_correctable_but_conflicting_estimates_are_not(self):
        def result(deg, dx=0):
            T = np.eye(4)
            T[:3,:3] = Rotation.from_euler('x', deg, degrees=True).as_matrix()
            T[0,3] = dx
            return dict(geometry_ok=True, tilt_deg=deg, Tp_rel=T)
        a, b = result(28), result(29, .001)
        self.assertTrue(confirm_large_tilt(a, b, np.eye(4), np.eye(4)))
        self.assertFalse(confirm_large_tilt(a, result(7), np.eye(4), np.eye(4)))
        self.assertFalse(confirm_large_tilt(a, result(28, .010), np.eye(4), np.eye(4)))
        bad = result(28); bad['geometry_ok'] = False
        self.assertFalse(confirm_large_tilt(a, bad, np.eye(4), np.eye(4)))


if __name__ == '__main__':
    unittest.main()
