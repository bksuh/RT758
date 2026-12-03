"""Concurrency regressions: independent sweeps and joined failure cleanup."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import copy
import sys
import threading
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sim'))
from rig import HOME
from fast_assembly.config import WORK_TORSO, HEAD_WORK, READY_ARM
from fast_assembly.perception import resting_pose
from fast_assembly.assembly import (
    assemble_and_deliver_pair, plan_up_socket_topdown_pick, plan_peg_insert_pick,
)
from fast_assembly.collision import independent_pick_clearance


class ParallelPickTests(unittest.TestCase):
    def test_parallel_marker_detection_preserves_camera_encoder_snapshot(self):
        import cv2
        from rig import MARKS
        from fast_assembly.calibration import CalibSample
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        image = np.full((480, 640, 3), 255, np.uint8)
        marker = cv2.aruco.generateImageMarker(dictionary, int(next(iter(MARKS))), 160)
        image[120:280, 220:380] = marker[..., None]
        cams = ('left', 'left_r', 'right', 'right_r', 'head', 'head_r')
        obs = {'q': {'joint': 0.25}, 'rgb': {k: image for k in cams}, 'K': {k: np.eye(3) for k in cams}}
        serial = [CalibSample.from_obs(k, obs) for k in cams]
        with ThreadPoolExecutor(max_workers=2) as pool:
            parallel = list(pool.map(lambda k: CalibSample.from_obs(k, obs), cams))
        for a, b in zip(serial, parallel):
            self.assertEqual(a.key, b.key)
            self.assertEqual(b.q, {'joint': .25})
            self.assertEqual(len(a.marker_uv), 4)
            np.testing.assert_array_equal(a.marker_uv, b.marker_uv)
            np.testing.assert_array_equal(a.marker_xyz, b.marker_xyz)

    def fixture(self):
        q = {**HOME, **WORK_TORSO, **HEAD_WORK, **READY_ARM['left'], **READY_ARM['right']}
        parts = {}
        for side, role, state, y in [('left', 'socket', 'up', .23), ('right', 'peg', 'down', -.23)]:
            p, R = resting_pose(role, state, .43, y, .2)
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
            parts[role] = dict(id=role, side=side, role=role, state=state, label='square', T=T)
        left = plan_up_socket_topdown_pick(parts['socket'], parts, q, {})
        right = plan_peg_insert_pick(parts['peg']['T'], {'socket': (parts['socket']['T'], 'socket')},
                                     q, {}, for_inbin=True)
        self.assertIsNotNone(left); self.assertIsNotNone(right)
        return q, parts, left, right

    def test_sweep_separation_includes_held_parts_and_rejects_shared_joints(self):
        q, parts, left, right = self.fixture()
        self.assertTrue(independent_pick_clearance(q, left, right, {})['clear'])
        intruding = copy.deepcopy(right)
        # A carried part protruding into the other arm's sweep must veto overlap.
        intruding['T_tcp_part'][1, 3] += 1.0
        self.assertFalse(independent_pick_clearance(q, left, intruding, {})['clear'])
        shared = copy.deepcopy(right)
        shared['goals']['pre']['torso_0'] = 0.1
        self.assertIsNone(independent_pick_clearance(q, left, shared, {}))

    def test_failed_socket_pick_returns_concurrently_picked_peg_after_join(self):
        q, parts, left, right = self.fixture()
        barrier = threading.Barrier(2)
        finished = []
        cleanup = []

        class Ctrl:
            bias = {}
            phase = ''
            def latest(self): return {'q': q}
            def sim_time(self): return 0.
            def audit(self, *args, **kwargs): pass
            def log(self, *args): pass
            def parallel(self, *funcs):
                with ThreadPoolExecutor(max_workers=len(funcs)) as ex:
                    futures = [ex.submit(fn) for fn in funcs]
                    return tuple(f.result() for f in futures)
            def follow(self, *args, **kwargs):
                self_outer.assertEqual(set(finished), {'left', 'right'})
            def servo_tcp(self, *args, **kwargs): pass
            def open_fingers_settled(self, side, *args, **kwargs): cleanup.append(side)

        self_outer = self
        def pick(ctrl, plan):
            barrier.wait(timeout=2.)  # Serial execution fails this test.
            finished.append(plan['side'])
            return (plan['side'] == 'right', np.eye(4))

        with patch.dict('os.environ', {'ASTRA_PARALLEL_PICK': '1'}), \
             patch('fast_assembly.assembly.plan_up_socket_topdown_pick', return_value=left), \
             patch('fast_assembly.assembly.plan_peg_insert_pick', return_value=[right]), \
             patch('fast_assembly.assembly.plan_inbin_assembly', return_value={'mode': 'inbin'}), \
             patch('fast_assembly.assembly.execute_pick', side_effect=pick):
            self.assertFalse(assemble_and_deliver_pair(Ctrl(), 'square', parts['socket'], parts['peg'], parts))
        self.assertEqual(cleanup, ['right'])

    def test_failed_concurrent_peg_is_observed_before_another_pick(self):
        q, parts, left, right = self.fixture()
        calls = []
        inbin = {'mode': 'inbin', 'slot': (.655, .06), 'byaw': 0., 'rot': 0.,
                 'torso_0_left': 0., 'torso_0_right': .1, 'left': {'pitch_deg': 0.}}

        class Ctrl:
            bias = {}
            phase = ''
            def latest(self): return {'q': q}
            def sim_time(self): return 0.
            def audit(self, *args, **kwargs): pass
            def log(self, *args): pass
            def parallel(self, *funcs):
                with ThreadPoolExecutor(max_workers=len(funcs)) as ex:
                    futures = [ex.submit(fn) for fn in funcs]
                    return tuple(f.result() for f in futures)
            def follow(self, *args, **kwargs): pass
            def servo_tcp(self, *args, **kwargs): pass
            def open_fingers_settled(self, *args, **kwargs): pass

        def pick(ctrl, plan):
            calls.append('pick_' + plan['side'])
            return (plan['side'] == 'left', np.eye(4))

        def observe(*args, **kwargs):
            calls.append('observe')
            return None, 'missing'

        with patch.dict('os.environ', {'ASTRA_PARALLEL_PICK': '1'}), \
             patch('fast_assembly.assembly.plan_up_socket_topdown_pick', return_value=left), \
             patch('fast_assembly.assembly.plan_peg_insert_pick', return_value=[right]), \
             patch('fast_assembly.assembly.plan_inbin_assembly', return_value=inbin), \
             patch('fast_assembly.assembly.execute_pick', side_effect=pick), \
             patch('fast_assembly.assembly.observe_staging_pad_part', side_effect=observe):
            self.assertFalse(assemble_and_deliver_pair(Ctrl(), 'square', parts['socket'], parts['peg'], parts))
        self.assertEqual(calls.count('pick_right'), 1)
        self.assertEqual(calls[-1], 'observe')


if __name__ == '__main__':
    unittest.main()
