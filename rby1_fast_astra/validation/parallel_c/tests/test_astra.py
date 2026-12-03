from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from fast_assembly.mission import direct_peg_ready
from fast_assembly.fp_pose import confirm_large_tilt
from fast_assembly.pose_validation import depth_rest_scores, fit_base_plane
from fast_assembly.stereo_depth import cad_surface_cloud
from fast_assembly.perception import peg_lean_rests
from fast_assembly.flipping import execute_flip_sequence


class AstraRegression(unittest.TestCase):
    def test_base_plane_distinguishes_real_lean_from_pose_fit_noise(self):
        rng = np.random.default_rng(12)
        flat = np.c_[rng.uniform(-.035,.035,400), rng.uniform(-.025,.025,400), rng.normal(0,.0005,400)]
        outliers = rng.uniform(-.04,.04,(100,3))
        for angle in (0, 28):
            R = Rotation.from_euler('x',angle,degrees=True).as_matrix()
            result = fit_base_plane(np.vstack([flat@R.T, outliers]), np.array([0.,0.,1.]))
            self.assertIsNotNone(result)
            self.assertAlmostEqual(result['angle_deg'], angle, delta=1.)
        self.assertIsNone(fit_base_plane(flat[:12], np.array([0.,0.,1.])))

    def test_compound_flip_does_not_execute_stale_second_grasp(self):
        class Controller:
            bias = {}
            def latest(self): return {'q': {}}
            def log(self, text): pass
        initial, actual = np.eye(4), np.eye(4)
        actual[0,3] = .077  # Realistic slide observed after the first release.
        steps = [dict(side='left', role='socket', settled_part=initial, goal_state='side'),
                 dict(side='left', role='socket', settled_part=initial, goal_state='up')]
        target = dict(id='socket_1', role='socket', label='square')
        with patch('fast_assembly.flipping.execute_flip_step', return_value=True) as motion, \
             patch('fast_assembly.assembly.observe_staging_pad_part', return_value=(actual, 'side')), \
             patch('fast_assembly.flipping.plan_single_step_flip', return_value=None) as planner:
            self.assertTrue(execute_flip_sequence(Controller(), steps, target, {'socket_1': target}))
        self.assertEqual(motion.call_count, 1)
        np.testing.assert_allclose(planner.call_args.args[1]['T'], actual)
        np.testing.assert_allclose(steps[-1]['settled_part'], actual)
        self.assertEqual(steps[-1]['goal_state'], 'side')

    def test_inverted_asymmetric_peg_does_not_require_two_flips(self):
        for shape in ("keyed", "dual", "d_flat"):
            self.assertTrue(direct_peg_ready({"label": shape, "state": "down", "verified_up": False}))
        self.assertFalse(direct_peg_ready({"label": "unknown", "state": "down", "verified_up": False}))
        self.assertTrue(direct_peg_ready({"label": "keyed", "state": "side", "verified_up": False}))
        self.assertFalse(direct_peg_ready({"label": "unknown", "state": "side", "verified_up": False}))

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

    def test_stereo_surface_separates_lean_from_inverted_silhouette(self):
        # An overhead rectangle alone is ambiguous; the measured height slope
        # must distinguish a leaning dual peg from an inverted one.
        pts = cad_surface_cloud('peg', shape='dual')
        lean = next(iter(peg_lean_rests('dual').values()))
        down = Rotation.from_euler('x', 180, degrees=True).as_matrix()
        hypotheses = []
        for name, R in [('wrong_down', down), ('true_lean', lean)]:
            p = np.array([.46, -.30, .78-(pts@R.T)[:, 2].min()])
            hypotheses.append(dict(rest=name, R=R, p=p))
        h = hypotheses[1]
        cloud = pts @ h['R'].T + h['p']
        cloud = cloud[::5] + np.random.default_rng(3).normal(0, .0006, size=cloud[::5].shape)
        scores = depth_rest_scores(hypotheses, cloud, 'dual')
        self.assertEqual(scores[0][1]['rest'], 'true_lean')
        self.assertGreater(scores[1][0]-scores[0][0], 1.)


if __name__ == '__main__':
    unittest.main()
