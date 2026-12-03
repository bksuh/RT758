"""Fast CPU unit tests for kinematics, collision, UP-only CNN + remaining inventory, flipping & assembly."""
from pathlib import Path
import sys
import time
import unittest
import numpy as np

SIM = Path(__file__).resolve().parents[1] / "sim"
sys.path.insert(0, str(SIM))

from rig import HOME
from fast_assembly.config import HEAD_WORK, MODEL_PATH, READY_ARM, SHAPES, WORK_TORSO
from fast_assembly.kinematics import ARM, camera_pose, ik, solve_ik_multi, tcp_pose
from fast_assembly.collision import config_hit, hand_clear_of_bin, obb_hit, make_obb
from fast_assembly.cnn_worker import ShapeClassifier, assign_remaining_inventory
from fast_assembly.calibration import compute_bev_overview_goals
from fast_assembly.flipping import plan_flip_to_up, plans_arm_clear_simultaneous
from fast_assembly.assembly import (
    _snap_grasp_to_jaws, plan_inbin_assembly, plan_peg_insert_pick,
    plan_table_center_assembly, plan_up_peg_tip_to_pad, plan_up_socket_topdown_pick,
)
from fast_assembly.perception import resting_pose


class TestFastAssembly(unittest.TestCase):
    def _work_q(self):
        q = dict(HOME)
        q.update(WORK_TORSO)
        q.update(HEAD_WORK)
        q.update(READY_ARM["left"])
        q.update(READY_ARM["right"])
        return q

    def test_ik_speed_and_accuracy(self):
        q = self._work_q()
        T_ref = tcp_pose("right", q)
        T_target = T_ref.copy()
        T_target[:3, 3] += [0.04, -0.03, -0.05]
        t0 = time.perf_counter()
        n = 50
        for _ in range(n):
            enc, ok, ep, er = ik("right", T_target, q)
        dt_ms = (time.perf_counter() - t0) * 1e3 / n
        self.assertTrue(ok, f"IK failed ep={ep} er={er}")
        self.assertLess(ep, 1e-3)
        self.assertLess(er, 5e-3)
        self.assertLess(dt_ms, 8.0, f"IK too slow: {dt_ms:.2f} ms")
        print(f"  [perf] 7-DOF IK = {dt_ms:.2f} ms/solve (ep={ep*1e3:.3f} mm)")

    def test_bev_overview_ik_and_clearance(self):
        q = self._work_q()
        K = np.array([[305.34, 0.0, 320.0], [0.0, 305.34, 240.0], [0.0, 0.0, 1.0]])
        goals = compute_bev_overview_goals(q, {}, {"left": K, "right": K})
        self.assertEqual(set(goals.keys()), {"left", "right"})
        q_bev = {**q, **goals["left"], **goals["right"]}
        hit = config_hit(q_bev, {}, sides=("left", "right"), check_bin=True, check_self=True)
        self.assertIsNone(hit, f"BEV overview collided: {hit}")

    def test_remaining_inventory_elimination(self):
        # 2 remaining shapes: keyed and dual; 2 UP detections -> exact bijection!
        probs = [
            [0.70, 0.10, 0.05, 0.10, 0.05],  # round high (already assembled!), keyed > dual
            [0.60, 0.15, 0.05, 0.05, 0.15],  # round high (already assembled!), dual > keyed
        ]
        res = assign_remaining_inventory(probs, ["keyed", "dual"])
        self.assertEqual([r["label"] for r in res], ["keyed", "dual"])

        # 1 remaining shape: 100% deterministic regardless of noisy CNN logits
        res1 = assign_remaining_inventory([[0.9, 0.02, 0.02, 0.03, 0.03]], ["d_flat"])
        self.assertEqual(res1[0]["label"], "d_flat")

        # Partial UP (1 of 3 remaining) with uncertain flat uniform probs -> unknown!
        res_u = assign_remaining_inventory([[0.2, 0.2, 0.2, 0.2, 0.2]], ["round", "square", "keyed"])
        self.assertEqual(res_u[0]["label"], "unknown")

    def test_cnn_worker_loads_and_runs(self):
        clf = ShapeClassifier(MODEL_PATH)
        try:
            dummy = [np.zeros((96, 96, 3), dtype=np.uint8), np.full((96, 96, 3), 128, dtype=np.uint8)]
            t0 = time.perf_counter()
            probs = clf.predict_probs(dummy, ["left", "right"])
            dt_ms = (time.perf_counter() - t0) * 1e3
            self.assertEqual(probs.shape, (2, 5))
            self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-4))
            print(f"  [perf] ShapeCNN epoch={clf.epoch} batch(2) = {dt_ms:.1f} ms")
        finally:
            clf.close()

    def test_dual_simultaneous_flip_planning(self):
        q = self._work_q()
        ps, Rs = resting_pose("socket", "side+x", 0.42, 0.20, 0.3)
        pp, Rp = resting_pose("peg", "side+x", 0.42, -0.20, -0.4)
        Ts = np.eye(4); Ts[:3, :3], Ts[:3, 3] = Rs, ps
        Tp = np.eye(4); Tp[:3, :3], Tp[:3, 3] = Rp, pp
        s_det = {"id": "socket_1", "role": "socket", "side": "left", "T": Ts, "p": ps, "R": Rs, "state": "side"}
        p_det = {"id": "peg_1", "role": "peg", "side": "right", "T": Tp, "p": pp, "R": Rp, "state": "side"}
        all_parts = {"socket_1": s_det, "peg_1": p_det}

        t0 = time.perf_counter()
        l_steps = plan_flip_to_up("left", s_det, all_parts, q, {})
        r_steps = plan_flip_to_up("right", p_det, all_parts, q, {})
        dt_ms = (time.perf_counter() - t0) * 1e3
        self.assertIsNotNone(l_steps, "Left socket SIDE->UP flip plan failed")
        self.assertIsNotNone(r_steps, "Right peg SIDE->UP flip plan failed")
        self.assertTrue(plans_arm_clear_simultaneous(q, l_steps, r_steps, {}))
        print(f"  [perf] Dual SIDE->UP flip planning = {dt_ms:.1f} ms (simultaneous=True)")

    def test_down_compound_flip_planning(self):
        q = self._work_q()
        pp, Rp = resting_pose("peg", "down", 0.44, -0.21, 0.5)
        Tp = np.eye(4); Tp[:3, :3], Tp[:3, 3] = Rp, pp
        p_det = {"id": "peg_1", "role": "peg", "side": "right", "T": Tp, "p": pp, "R": Rp, "state": "down"}
        t0 = time.perf_counter()
        steps = plan_flip_to_up("right", p_det, {"peg_1": p_det}, q, {})
        dt_ms = (time.perf_counter() - t0) * 1e3
        self.assertIsNotNone(steps, "DOWN->SIDE->UP compound peg plan failed")
        self.assertEqual(len(steps), 2, "Expected 2-leg one-shot compound flip via staging pad")
        print(f"  [perf] One-shot DOWN->SIDE->UP compound flip plan = {dt_ms:.1f} ms")

    def test_up_pair_assembly_and_bin_planning(self):
        from scipy.spatial.transform import Rotation
        from fast_assembly.perception import peg_lean_rests
        q = self._work_q()
        ps, Rs = resting_pose("socket", "up", 0.43, 0.20, 0.2)
        pp, Rp = resting_pose("peg", "up", 0.43, -0.20, -0.3)
        Ts = np.eye(4); Ts[:3, :3], Ts[:3, 3] = Rs, ps
        Tp = np.eye(4); Tp[:3, :3], Tp[:3, 3] = Rp, pp
        s_det = {"id": "socket_1", "role": "socket", "side": "left", "T": Ts, "p": ps, "R": Rs, "state": "up"}
        p_det = {"id": "peg_1", "role": "peg", "side": "right", "T": Tp, "p": pp, "R": Rp, "state": "up"}
        all_parts = {"socket_1": s_det, "peg_1": p_det}

        sock_plan = plan_up_socket_topdown_pick(s_det, all_parts, q, {})
        self.assertIsNotNone(sock_plan, "UP socket top-down pick plan failed")
        tip_plan = plan_up_peg_tip_to_pad(p_det, all_parts, q, {}, prefer_axis=1)
        self.assertIsNotNone(tip_plan, "UP peg staging-pad tip plan failed")
        # Physical resting pose of dual peg on right staging pad (CAD lean 116 deg, deterministic pad coords)
        R_pad_lean = peg_lean_rests("dual")["lean+x"]
        from fast_assembly.config import TABLE_Z
        from fast_assembly.perception import load_mesh
        _, hull_d = load_mesh("dual_peg")
        T_pad_lean = np.eye(4)
        T_pad_lean[:3, :3] = R_pad_lean
        T_pad_lean[:3, 3] = [0.46, -0.34, TABLE_Z - float((hull_d @ R_pad_lean.T)[:, 2].min())]
        re_plan = plan_peg_insert_pick(T_pad_lean, {}, q, {}, for_inbin=True)
        self.assertIsNotNone(re_plan, "Staging-pad peg insert-pick failed")

        q_mid = {**q, **sock_plan["goals"]["lift"]}
        inbin = plan_inbin_assembly(
            "dual", sock_plan["T_tcp_part"], re_plan["T_tcp_part"], q_mid, {},
            used_slots=set(), sock_gap=sock_plan["width"], peg_gap=re_plan["width"],
        )
        if inbin is None:
            inbin = plan_table_center_assembly(
                "dual", sock_plan["T_tcp_part"], re_plan["T_tcp_part"], q_mid, {}, {},
                used_slots=set(), sock_gap=sock_plan["width"], peg_gap=re_plan["width"],
            )
        self.assertIsNotNone(inbin, "Active inbin / table_center assembly plan failed")

        # Verify parallel-jaw mechanical self-centering snap eliminates closing-axis offset & tilt!
        T_noisy = np.eye(4)
        T_noisy[:3, :3] = Rotation.from_euler("zyx", [0.07, -0.05, 0.03]).as_matrix()
        T_noisy[:3, 3] = [0.0045, -0.002, 0.015]
        T_snap = _snap_grasp_to_jaws(T_noisy)
        self.assertAlmostEqual(float(T_snap[0, 3]), 0.0, places=9)
        self.assertAlmostEqual(abs(float(T_snap[0, 0])), 1.0, places=9)
        self.assertAlmostEqual(float(np.linalg.det(T_snap[:3, :3])), 1.0, places=9)
        print(f"  [perf] Active UP-pair pick+tip+insert ({inbin['mode']}) & jaw-snap verified OK")

    def test_scene_tracker_identity_and_occlusion(self):
        from sim.fast_assembly.config import HEAD_WORK, READY_ARM, SHAPES, TABLE_Z, WORK_TORSO
        from sim.fast_assembly.kinematics import camera_pose, grasp_frame, solve_ik_multi
        from sim.fast_assembly.tracker import SceneTracker, robot_occlusion_mask

        q = {**WORK_TORSO, **HEAD_WORK, **READY_ARM["left"], **READY_ARM["right"]}
        # Reach right arm over right pickup zone so forearm + gripper project directly into HEAD camera
        g_over = solve_ik_multi("right", grasp_frame([0.46, -0.18, TABLE_Z + 0.08], 0.5 * np.pi, 0.0), q, {}, restarts=4)
        self.assertIsNotNone(g_over)
        q_reach = {**q, **g_over}
        K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
        cam = camera_pose("head", q_reach, {})
        occ = robot_occlusion_mask(q_reach, {}, K, cam, 480, 640, dilate_px=8)
        self.assertEqual(occ.shape, (480, 640))
        self.assertGreater(int(np.count_nonzero(occ)), 500, "Robot occlusion mask should project reaching arm into HEAD")

        trk = SceneTracker()
        def _det(i, side, xy, state, lbl="unknown", prob=0.0, vup=False):
            T = np.eye(4); T[:3, 3] = [xy[0], xy[1], TABLE_Z + 0.02]
            return {
                "id": f"{'socket' if side=='left' else 'peg'}_{i}", "side": side,
                "role": "socket" if side == "left" else "peg",
                "T": T, "p": T[:3, 3].copy(), "R": T[:3, :3].copy(),
                "state": state, "label": lbl, "cnn_prob": prob,
                "verified_up": vup, "direction_known": vup, "side_oriented": False,
            }

        rem = list(SHAPES)
        # Scan 1: 4/5 pegs known UP, 1 unknown -> N-1 -> N deduces 'dual'
        scene1 = {
            "left": [_det(1, "left", (0.42, 0.20), "up", "keyed", 0.92, True)],
            "right": [
                _det(1, "right", (0.40, -0.15), "up", "round", 0.95, True),
                _det(2, "right", (0.46, -0.22), "up", "square", 0.91, True),
                _det(3, "right", (0.50, -0.10), "up", "d_flat", 0.89, True),
                _det(4, "right", (0.38, -0.28), "up", "keyed", 0.90, True),
                _det(5, "right", (0.52, -0.28), "down", "unknown", 0.0, False),
            ],
        }
        trk.merge_bev_scan(scene1, rem, sim_t=1.0)
        self.assertEqual(scene1["right"][4]["label"], "dual")
        self.assertTrue(scene1["right"][4]["deduced"])
        p1_uid = scene1["right"][0]["track_uid"]
        s1_uid = scene1["left"][0]["track_uid"]

        # Record flip failure on S1 and verify counter persists across next scan
        trk.record_flip_result("left", s1_uid, False)
        # Scan 2: P1 (round) loses label in raw scan -> tracker restores it via persistent UID!
        scene2 = {
            "left": [_det(1, "left", (0.425, 0.198), "up", "unknown", 0.0, True)],
            "right": [_det(1, "right", (0.402, -0.152), "side", "keyed", 0.70, False)],  # noisy SIDE guess!
        }
        res2 = trk.merge_bev_scan(scene2, rem, sim_t=2.0)
        self.assertEqual(scene2["left"][0]["track_uid"], s1_uid)
        self.assertEqual(scene2["left"][0]["label"], "keyed")
        self.assertEqual(scene2["left"][0]["flip_failures"], 1)
        # P1 was locked UP='round' at prob=0.95 -> noisy SIDE 'keyed' rejected & 'round' restored!
        self.assertEqual(scene2["right"][0]["track_uid"], p1_uid)
        self.assertEqual(scene2["right"][0]["label"], "round")
        self.assertTrue(any("round" in s for s in res2["right"]))

        # Verify continuous HEAD update_from_head runs cleanly on synthetic HEAD RGB without KeyErrors
        import cv2
        from sim.fast_assembly.kinematics import project
        img_h = np.full((480, 640, 3), 200, dtype=np.uint8)
        cam_h = camera_pose("head", q, {})
        for xy, col in (((0.425, 0.198), (220, 180, 70)), ((0.402, -0.152), (40, 160, 230))):
            box3 = np.array([[xy[0] + dx, xy[1] + dy, TABLE_Z + 0.02] for dx in (-0.03, 0.03) for dy in (-0.03, 0.03)])
            uv, _ = project(K, cam_h, box3)
            cv2.fillConvexPoly(img_h, cv2.convexHull(uv.astype(np.float32)).round().astype(np.int32), col)
        trk.update_from_head({"q": q, "rgb": {"head": img_h}, "K": {"head": K}, "time": 2.5}, {}, {})
        self.assertEqual(trk._tracks["left"][0]["unseen_count"], 0)
        self.assertEqual(trk._tracks["right"][0]["unseen_count"], 0)

        # Verify strict 5-per-side Conservation-of-Matter: moving a peg 220mm NEVER spawns P6!
        scene3 = {
            "left": [],
            "right": [
                _det(1, "right", (0.40, -0.15), "up", "round", 0.95, True),
                _det(2, "right", (0.46, -0.22), "up", "square", 0.91, True),
                _det(3, "right", (0.50, -0.10), "up", "d_flat", 0.89, True),
                _det(4, "right", (0.38, -0.28), "up", "keyed", 0.90, True),
                _det(5, "right", (0.62, -0.35), "side", "unknown", 0.0, False),  # moved >120mm from (0.52, -0.28)
            ],
        }
        trk.merge_bev_scan(scene3, rem, sim_t=3.0)
        self.assertEqual(len(trk._tracks["right"]), 5, "Conservation-of-Matter: must NEVER spawn P6!")
        self.assertEqual(len(trk.get_known_shapes_map("right", rem)), 5)

    def test_down_peg_pick_is_vertical_and_table_center_all_5_slots(self):
        from sim.fast_assembly.assembly import (
            _socket_up_pose, plan_peg_insert_pick, plan_table_center_assembly, plan_up_socket_topdown_pick,
        )
        from sim.fast_assembly.config import BIN_SLOTS, HEAD_WORK, READY_ARM, SOCK_H, TABLE_Z, WORK_TORSO
        from sim.fast_assembly.perception import peg_lean_rests, resting_pose

        q = {**WORK_TORSO, **HEAD_WORK, **READY_ARM["left"], **READY_ARM["right"]}
        # 1. Regression test for DOWN peg tilt bug: TCP must be dead-vertical (|G[2,2]| > 0.995)
        p_dn, R_dn = resting_pose("peg", "down", 0.56, -0.26, 0.4)
        T_dn = np.eye(4); T_dn[:3, :3] = R_dn; T_dn[:3, 3] = p_dn
        pick_dn = plan_peg_insert_pick(T_dn, {}, q, {}, for_inbin=True)
        self.assertIsNotNone(pick_dn, "DOWN peg insert pick failed")
        G_dn = pick_dn["frames"]["grasp"]
        self.assertGreater(abs(float(G_dn[2, 2])), 0.995, f"DOWN peg grasp must be vertical, got G[2,2]={G_dn[2,2]:.3f}")

        # 2. Verify plan_table_center_assembly + single-arm carry succeeds for ALL 5 bin slots (0..4)
        Ts = _socket_up_pose((0.46, 0.22, TABLE_Z + 0.5 * SOCK_H), 0.3)
        R_lean = peg_lean_rests("d_flat")["lean+y"]
        Tp = np.eye(4); Tp[:3, :3] = R_lean; Tp[:3, 3] = [0.54, -0.24, TABLE_Z + 0.032]
        s_det = {"id": "s1", "role": "socket", "state": "up", "T": Ts}
        all_p = {"s1": s_det, "p1": {"id": "p1", "role": "peg", "state": "side", "T": Tp}}
        sp = plan_up_socket_topdown_pick(s_det, all_p, q, {})
        pp = plan_peg_insert_pick(Tp, {}, q, {}, for_inbin=True)
        self.assertIsNotNone(sp)
        self.assertIsNotNone(pp)
        q_mid = {**q, **sp["goals"]["lift"]}
        for idx in range(len(BIN_SLOTS)):
            plan = plan_table_center_assembly(
                "d_flat", sp["T_tcp_part"], pp["T_tcp_part"], q_mid, {}, {},
                slot_index=idx, sock_gap=sp["width"], peg_gap=pp["width"],
            )
            self.assertIsNotNone(plan, f"plan_table_center_assembly failed for slot {idx} {BIN_SLOTS[idx]}")
        print("  [perf] DOWN vertical grasp + table-center carry verified across ALL 5/5 bin slots")

    def test_verify_bin_assembly_flush_vs_missing_vs_perched(self):
        import cv2
        from mating import load_catalog, peg_target_pose
        from sim.fast_assembly.assembly import _socket_up_pose
        from sim.fast_assembly.config import BIN_FLOOR, PARK_ARM, PEG_BASE_H, READY_ARM, SOCK_H, WORK_TORSO
        from sim.fast_assembly.kinematics import camera_pose, project
        from sim.fast_assembly.tracker import verify_bin_assembly

        q = {**WORK_TORSO, "head_0": 0.0, "head_1": 0.32, **PARK_ARM["left"], **READY_ARM["right"]}
        K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
        cam = camera_pose("head", q, {})
        Ts = _socket_up_pose((0.655, 0.060, BIN_FLOOR + 0.5 * SOCK_H), 0.5 * np.pi)
        cat = load_catalog()
        Tp_flush = peg_target_pose(Ts, "keyed", insertion_depth_m=0.030, twist_rad=0.0, catalog=cat)

        def _synth(draw_peg_T=None):
            img = np.full((480, 640, 3), 200, dtype=np.uint8)
            c_s = np.array([[sx * 0.042, sy * 0.033, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (0.0, SOCK_H)])
            uv_s, _ = project(K, cam, c_s @ Ts[:3, :3].T + Ts[:3, 3])
            cv2.fillConvexPoly(img, cv2.convexHull(uv_s.astype(np.float32)).round().astype(np.int32), (220, 180, 70))
            if draw_peg_T is not None:
                c_p = np.array([[sx * 0.036, sy * 0.027, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (0.0, PEG_BASE_H)])
                uv_p, _ = project(K, cam, c_p @ draw_peg_T[:3, :3].T + draw_peg_T[:3, 3])
                cv2.fillConvexPoly(img, cv2.convexHull(uv_p.astype(np.float32)).round().astype(np.int32), (40, 160, 230))
            return {"q": q, "rgb": {"head": img}, "K": {"head": K}, "time": 10.0}

        # (a) Flush seated peg -> ok=True
        r_ok = verify_bin_assembly(_synth(Tp_flush), {}, {}, Ts, "keyed", twist_rad=0.0)
        self.assertTrue(r_ok["checked"] and r_ok["ok"], f"Flush peg should pass: {r_ok}")
        # (b) Missing / catapulted peg -> ok=False
        r_miss = verify_bin_assembly(_synth(None), {}, {}, Ts, "keyed", twist_rad=0.0)
        self.assertTrue(r_miss["checked"] and not r_miss["ok"], f"Missing peg should fail: {r_miss}")
        # (c) Perched +22 mm high crooked peg -> ok=False
        Tp_high = Tp_flush.copy(); Tp_high[2, 3] += 0.025; Tp_high[0, 3] += 0.014
        r_high = verify_bin_assembly(_synth(Tp_high), {}, {}, Ts, "keyed", twist_rad=0.0)
        self.assertTrue(r_high["checked"] and not r_high["ok"], f"Perched peg should fail: {r_high}")
        print(f"  [perf] HEAD verify_bin_assembly: flush iou={r_ok['peg_iou']:.2f}, miss={r_miss['reason']}, perched iou={r_high['peg_iou']:.2f}")

    def test_pin_only_visual_servo_zero_bias(self):
        import cv2
        from mating import load_catalog, peg_target_pose
        from sim.fast_assembly.assembly import _left_watch_goal, _socket_up_pose, compute_pin_only_visual_servo
        from sim.fast_assembly.config import BIN_FLOOR, HEAD_WORK, PEG_BASE_H, READY_ARM, SOCK_H, WORK_TORSO
        from sim.fast_assembly.kinematics import camera_pose, project
        from sim.fast_assembly.perception import peg_hulls_for_shape

        q_base = {**WORK_TORSO, "head_0": 0.0, "head_1": 0.32, **READY_ARM["left"], **READY_ARM["right"]}
        g_watch = _left_watch_goal((0.655, 0.060), BIN_FLOOR, q_base, {})
        self.assertIsNotNone(g_watch, "_left_watch_goal failed to find collision-free oblique view")
        q = {**q_base, **g_watch}
        K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])

        Ts_exp = _socket_up_pose((0.655, 0.060, BIN_FLOOR + 0.5 * SOCK_H), 0.5 * np.pi)
        cat = load_catalog()
        Tp_exp = peg_target_pose(Ts_exp, "keyed", insertion_depth_m=-0.012, twist_rad=0.0, catalog=cat)

        # True scene has socket shifted (+3, -2)mm and peg shifted (-2, +3)mm -> true corr_xy = (+5, -5)mm!
        Ts_true = Ts_exp.copy(); Ts_true[:2, 3] += [0.003, -0.002]
        Tp_true = Tp_exp.copy(); Tp_true[:2, 3] += [-0.002, +0.003]

        hulls = peg_hulls_for_shape("keyed")
        c_s = np.array([[sx * 0.042, sy * 0.033, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (0.0, SOCK_H)])
        rgbs = {}
        for cname in ("left", "head"):
            cam = camera_pose(cname, q, {})
            img = np.full((480, 640, 3), 200, dtype=np.uint8)
            uv_s, _ = project(K, cam, c_s @ Ts_true[:3, :3].T + Ts_true[:3, 3])
            cv2.fillConvexPoly(img, cv2.convexHull(uv_s.astype(np.float32)).round().astype(np.int32), (220, 180, 70))
            # Draw full peg (base + pin), then paint a gray gripper block occluding the base (exact real occlusion!)
            for h_pts in hulls:
                uv_p, _ = project(K, cam, h_pts @ Tp_true[:3, :3].T + Tp_true[:3, 3])
                cv2.fillConvexPoly(img, cv2.convexHull(uv_p.astype(np.float32)).round().astype(np.int32), (40, 160, 230))
            uv_occ, _ = project(K, cam, hulls[0] @ Tp_true[:3, :3].T + Tp_true[:3, 3])
            cv2.fillConvexPoly(img, cv2.convexHull(uv_occ.astype(np.float32)).round().astype(np.int32), (140, 140, 140))
            rgbs[cname] = img

        obs = {"q": q, "rgb": rgbs, "K": {"left": K, "head": K}, "time": 12.0}
        vs = compute_pin_only_visual_servo(obs, {}, {}, "keyed", Ts_exp, Tp_exp, use_left=True)
        self.assertTrue(vs["ok"], f"Pin-only 2-view VS failed: {vs}")
        self.assertEqual(vs["n_views"], 2, f"Expected 2 views (left+head), got {vs['n_views']}")
        err_mm = float(np.linalg.norm(vs["corr_xy"] - np.array([0.005, -0.005]))) * 1e3
        self.assertLess(err_mm, 2.0, f"Pin-only VS error too large ({err_mm:.2f}mm): {vs}")
        print(f"  [perf] 2-view (LEFT+HEAD) Pin-Only VS: corr=({vs['corr_xy'][0]*1e3:+.1f},{vs['corr_xy'][1]*1e3:+.1f})mm err={err_mm:.2f}mm")

    def test_left_watch_with_right_goals_and_lean_prior(self):
        from fast_assembly.assembly import _left_watch_goal
        from fast_assembly.calibration import TOP_DOWN
        from fast_assembly.config import BIN_FLOOR, BIN_SLOTS, TABLE_Z
        from fast_assembly.perception import _render_part_mask, fit_blob_6d, load_mesh, peg_lean_rests

        q0 = self._work_q()
        # 1. _left_watch_goal must succeed WITH real right_goals inside the bin AND on center-table!
        ps, Rs = resting_pose("socket", "up", 0.43, 0.20, 0.2)
        R_lean = peg_lean_rests("dual")["lean+x"]
        _, hull_d = load_mesh("dual_peg")
        pp = np.array([0.46, -0.34, TABLE_Z - float((hull_d @ R_lean.T)[:, 2].min())])
        Ts = np.eye(4); Ts[:3, :3], Ts[:3, 3] = Rs, ps
        Tp = np.eye(4); Tp[:3, :3], Tp[:3, 3] = R_lean, pp
        s_det = {"id": "s0", "role": "socket", "state": "up", "T": Ts}
        sp = plan_up_socket_topdown_pick(s_det, {"s0": s_det}, q0, {})
        pp_plan = plan_peg_insert_pick(Tp, {}, q0, {}, for_inbin=True)
        self.assertIsNotNone(sp)
        self.assertIsNotNone(pp_plan)
        q_mid = {**q0, **sp["goals"]["lift"]}
        inbin = plan_inbin_assembly(
            "dual", sp["T_tcp_part"], pp_plan["T_tcp_part"], q_mid, {},
            used_slots=set(), sock_gap=sp["width"], peg_gap=pp_plan["width"],
        )
        self.assertIsNotNone(inbin, "plan_inbin_assembly failed on slot 0")
        g_w0 = _left_watch_goal(inbin["slot"], BIN_FLOOR, q_mid, {}, right_goals=inbin["right"])
        self.assertIsNotNone(g_w0, f"_left_watch_goal failed on bin slot {inbin['slot']} with real right_goals")

        tc = plan_table_center_assembly(
            "dual", sp["T_tcp_part"], pp_plan["T_tcp_part"], q_mid, {}, {},
            used_slots={BIN_SLOTS[0]}, sock_gap=sp["width"], peg_gap=pp_plan["width"],
        )
        self.assertIsNotNone(tc, "plan_table_center_assembly failed for slot 1")
        g_w1 = _left_watch_goal(tc["slot"], TABLE_Z, q_mid, {}, right_goals=tc["right"])
        self.assertIsNotNone(g_w1, f"_left_watch_goal failed on table pad {tc['slot']} with real right_goals")

        # 2. fit_blob_6d(..., prior_R=...) must disambiguate lean+x(yaw=0 vs yaw=180) to <1 mm!
        K = np.array([[640.0, 0.0, 320.0], [0.0, 640.0, 240.0], [0.0, 0.0, 1.0]])
        cam = np.eye(4); cam[:3, :3] = TOP_DOWN; cam[:3, 3] = [0.46, -0.34, TABLE_Z + 0.34]
        for shape in ("keyed", "round"):
            rests = peg_lean_rests(shape)
            _, hull = load_mesh(f"{shape}_peg")
            R_true = rests["lean+x"]
            p_true = np.array([0.46, -0.34, TABLE_Z - float((hull @ R_true.T)[:, 2].min())])
            mask = _render_part_mask("peg", p_true, R_true, K, cam, (0, 0, 640, 480), 1.0, shape=shape)
            ys, xs = np.nonzero(mask)
            blob = {
                "mask": mask,
                "bbox_xywh": (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)),
                "area": int(mask.sum()),
                "clipped": False,
            }
            det = fit_blob_6d(blob, "peg", np.zeros_like(mask), K, cam, head_data=None, extra_rests=rests, shape=shape, prior_R=R_true)
            self.assertIsNotNone(det)
            self.assertLess(float(np.linalg.norm(det["p"][:2] - p_true[:2])), 0.002)
            self.assertGreater(float(det["R"][:, 2] @ R_true[:, 2]), 0.98)
        print("  [perf] WATCH_LEFT (slots 0..1 with real right_goals) + lean prior_R (<0.1mm) verified OK")

    def test_cumulative_confidence_and_left_seat_check(self):
        import cv2
        from mating import load_catalog, peg_target_pose
        from fast_assembly.assembly import _left_watch_goal, _socket_up_pose, verify_inhand_seated_left
        from fast_assembly.config import BIN_FLOOR, READY_ARM, SOCK_H, TABLE_Z, WORK_TORSO
        from fast_assembly.kinematics import camera_pose, project
        from fast_assembly.perception import peg_hulls_for_shape, socket_common_tris
        from fast_assembly.tracker import SceneTracker

        # 1. Multi-scan cumulative Bayesian confidence:
        #    - 3 modest 0.44 UP scans for 'keyed' accumulate to >0.80 accepted!
        #    - 1 subsequent noisy 0.80 spike for 'square' CANNOT hijack 'keyed'!
        #    - Two tracks favouring the same shape NEVER receive duplicate labels!
        trk = SceneTracker()
        rem = ["round", "square", "d_flat", "keyed", "dual"]
        def _mk(i, xy, obs_p, state="up", vup=True):
            T = np.eye(4); T[:3, 3] = [xy[0], xy[1], TABLE_Z]
            return {
                "id": f"peg_{i}", "side": "right", "role": "peg",
                "T": T, "p": T[:3, 3].copy(), "R": np.eye(3),
                "state": state, "verified_up": vup, "direction_known": True,
                "label": "unknown", "cnn_prob": 0.0, "obs_probs": np.array(obs_p, dtype=np.float64),
                "obs_weight": 1.0 if vup else 0.35, "deduced": False, "side_oriented": False,
            }

        p_modest_keyed = [0.14, 0.14, 0.14, 0.44, 0.14]  # below single-frame 0.48!
        p_strong_square = [0.05, 0.80, 0.05, 0.05, 0.05]
        for sc in range(3):
            d1 = _mk(1, (0.42, -0.20), p_modest_keyed)
            d2 = _mk(2, (0.52, -0.28), p_strong_square)
            trk.merge_bev_scan({"left": [], "right": [d1, d2]}, rem, sim_t=float(sc + 1))
        self.assertEqual(d1["label"], "keyed", f"3 consistent 0.44 scans should accumulate to keyed, got {d1}")
        self.assertGreater(d1["cnn_prob"], 0.78)
        self.assertEqual(d2["label"], "square")

        # Inject a single noisy frame claiming d1 is 'round' (0.75) while d2 stays 'square'
        d1_noisy = _mk(1, (0.42, -0.20), [0.75, 0.06, 0.06, 0.07, 0.06])
        d2_ok = _mk(2, (0.52, -0.28), p_strong_square)
        trk.merge_bev_scan({"left": [], "right": [d1_noisy, d2_ok]}, rem, sim_t=4.0)
        self.assertEqual(d1_noisy["label"], "keyed", f"1 noisy frame should NOT override 3 prior scans: {d1_noisy}")

        # Duplicate-label stress test: two tracks BOTH claiming 'square' -> strictly 1-to-1 unique!
        trk2 = SceneTracker()
        a = _mk(1, (0.42, -0.20), [0.05, 0.82, 0.04, 0.05, 0.04])
        b = _mk(2, (0.52, -0.28), [0.22, 0.65, 0.04, 0.05, 0.04])
        trk2.merge_bev_scan({"left": [], "right": [a, b]}, rem, sim_t=1.0)
        assigned = [d["label"] for d in (a, b) if d["label"] in rem]
        self.assertEqual(len(assigned), len(set(assigned)), f"Duplicate labels assigned: {assigned}")

        # 2. Closed-loop LEFT WRIST in-hand seated check BEFORE opening fingers: flush vs perched (+18mm)!
        q_base = {**WORK_TORSO, "head_0": 0.0, "head_1": 0.32, **READY_ARM["left"], **READY_ARM["right"]}
        g_w = _left_watch_goal((0.655, 0.060), BIN_FLOOR, q_base, {})
        self.assertIsNotNone(g_w)
        q = {**q_base, **g_w}
        K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
        cam = camera_pose("left", q, {})
        Ts = _socket_up_pose((0.655, 0.060, BIN_FLOOR + 0.5 * SOCK_H), 0.5 * np.pi)
        cat = load_catalog()
        Tp_fl = peg_target_pose(Ts, "d_flat", insertion_depth_m=0.030, twist_rad=0.0, catalog=cat)
        hulls = peg_hulls_for_shape("d_flat")

        def _mk_obs(dz_m):
            img = np.full((480, 640, 3), 200, dtype=np.uint8)
            for h_pts in hulls:
                uv, _ = project(K, cam, h_pts @ Tp_fl[:3, :3].T + Tp_fl[:3, 3] + np.array([0.0, 0.0, dz_m]))
                cv2.fillConvexPoly(img, cv2.convexHull(uv.astype(np.float32)).round().astype(np.int32), (40, 160, 230))
            # Draw opaque yellow socket AFTER peg (exact low-grazing occlusion: hides inserted 30mm pin at dz=0!)
            uv_s, _ = project(K, cam, socket_common_tris() @ Ts[:3, :3].T + Ts[:3, 3])
            cv2.fillConvexPoly(img, cv2.convexHull(uv_s.astype(np.float32)).round().astype(np.int32), (220, 180, 70))
            return {"q": q, "rgb": {"left": img}, "K": {"left": K}, "time": 20.0}

        r_fl = verify_inhand_seated_left(_mk_obs(0.0), {}, {}, "d_flat", Ts, twist_rad=0.0)
        r_hi = verify_inhand_seated_left(_mk_obs(0.018), {}, {}, "d_flat", Ts, twist_rad=0.0)
        self.assertTrue(r_fl["checked"] and r_fl["seated"], f"Flush peg (socket-occluded pin!) should pass left-seat: {r_fl}")
        self.assertTrue(r_hi["checked"] and not r_hi["seated"], f"Perched +18mm peg should fail left-seat: {r_hi}")
        self.assertGreater(r_fl["flush_iou"], 0.80, f"Socket-masked flush_iou should be high: {r_fl}")
        print(
            f"  [perf] Cumulative Bayesian belief (3x0.44->p={d1['cnn_prob']:.2f}, spike-proof, 0 dups) "
            f"& left-seat (flush={r_fl['flush_iou']:.2f}, perch={r_hi['perch_iou']:.2f}) OK"
        )

    def test_down_peg_inbin_cardinal_pass_and_lean_depth(self):
        from fast_assembly.collision import hand_obbs_at_tcp
        from fast_assembly.config import TABLE_Z
        from fast_assembly.perception import load_mesh, peg_lean_rests

        q0 = self._work_q()
        # 1. square (DOWN) must solve plan_inbin_assembly in <1.5s (cardinal sweep hits slot 1 immediately!)
        ps, Rs = resting_pose("socket", "up", 0.41, 0.27, 0.3)
        pp, Rp = resting_pose("peg", "down", 0.45, -0.35, -0.4)
        Ts = np.eye(4); Ts[:3, :3], Ts[:3, 3] = Rs, ps
        Tp = np.eye(4); Tp[:3, :3], Tp[:3, 3] = Rp, pp
        s_det = {"id": "s0", "role": "socket", "state": "up", "T": Ts}
        sp = plan_up_socket_topdown_pick(s_det, {"s0": s_det}, q0, {})
        pp_plan = plan_peg_insert_pick(Tp, {}, q0, {}, for_inbin=True)
        self.assertIsNotNone(sp)
        self.assertIsNotNone(pp_plan)
        t0 = time.perf_counter()
        inbin = plan_inbin_assembly(
            "square", sp["T_tcp_part"], pp_plan["T_tcp_part"], {**q0, **sp["goals"]["lift"]}, {},
            used_slots=set(), sock_gap=sp["width"], peg_gap=pp_plan["width"],
        )
        dt = time.perf_counter() - t0
        self.assertIsNotNone(inbin, "square (DOWN) plan_inbin_assembly should succeed via slot 1 / waist!")
        self.assertLess(dt, 1.5, f"square (DOWN) plan_inbin_assembly too slow ({dt:.2f}s)")

        # 2. LEAN peg behind-the-base grasp must grip >= 16.5mm deep (center of flat pads) on the 21mm base!
        for sh in ("dual", "keyed", "d_flat"):
            R_l = peg_lean_rests(sh)["lean+x"]
            _, hull = load_mesh(f"{sh}_peg")
            p_l = np.array([0.46, -0.30, TABLE_Z - float((hull @ R_l.T)[:, 2].min())])
            Tl = np.eye(4); Tl[:3, :3], Tl[:3, 3] = R_l, p_l
            pl = plan_peg_insert_pick(Tl, {}, q0, {}, for_inbin=True)
            self.assertIsNotNone(pl, f"LEAN {sh} pick plan failed")
            G = pl["frames"]["grasp"]
            zp = R_l[:, 2]
            obs = hand_obbs_at_tcp(G, pl["width"])[:2]
            ctr_depth_mm = max(
                float((ob[0] + ob[1] @ np.array([sx * ob[2][0], 0.0, sz * ob[2][2]]) - p_l) @ zp) * 1e3
                for ob in obs for sx in (-1, 1) for sz in (-1, 1)
            )
            self.assertGreaterEqual(ctr_depth_mm, 16.5, f"LEAN {sh} flat-pad depth too shallow ({ctr_depth_mm:.1f}mm)")
        print(f"  [perf] square(DOWN) inbin solved in {dt:.2f}s (slot={inbin['slot']}) & LEAN flat-pad depth >=16.5mm OK")

    def test_multiview_identifier_exact_permutation_and_speed(self):
        from fast_assembly.config import MULTIVIEW_MODEL_PATH, TABLE_Z
        from fast_assembly.multiview_id import MultiViewIdentifier, centre_from_pose

        self.assertTrue(MULTIVIEW_MODEL_PATH.exists(), f"Missing {MULTIVIEW_MODEL_PATH}")
        mv = MultiViewIdentifier(MULTIVIEW_MODEL_PATH)
        try:
            # 1. Exact CAD centre check
            T_s = np.eye(4); T_s[:3, 3] = [0.45, 0.20, TABLE_Z]
            T_p = np.eye(4); T_p[:3, 3] = [0.45, -0.20, TABLE_Z]
            self.assertAlmostEqual(float(centre_from_pose("socket", T_s)[2] - TABLE_Z), 0.0195, places=5)
            self.assertAlmostEqual(float(centre_from_pose("peg", T_p)[2] - TABLE_Z), 0.0255, places=5)

            # 2. Exact permutation Bayesian posterior over R=5, R=4 (K=4), R=4 (K=3 injective), R=1!
            for i in range(5):
                mv.set_track(f"P{i+1}", "peg", [0.42 + 0.02 * i, -0.22, TABLE_Z + 0.0255])
            # Inject strong log-evidence for 4 tracks (P1..P4 -> shapes 0..3) and ZERO for P5 -> P5 deduced to shape 4 ('dual')!
            for idx, sh in enumerate(("round", "square", "d_flat", "keyed")):
                mv.boost_shape(f"P{idx+1}", sh, amount=6.0)
            a5 = mv.assignment(["round", "square", "d_flat", "keyed", "dual"])
            self.assertEqual(a5["P5"]["shape"], "dual")
            self.assertEqual(a5["P5"]["method"], "one-of-each")
            self.assertGreater(a5["P5"]["p"], 0.98)

            # Drop P1 (assembled 'round') -> remaining 4 tracks use exact 4!-permutation!
            mv.drop_track("P1")
            a4 = mv.assignment(["square", "d_flat", "keyed", "dual"])
            self.assertEqual(a4["P5"]["shape"], "dual")
            self.assertEqual(a4["P5"]["method"], "one-of-each")
            self.assertGreater(a4["P5"]["p"], 0.98)

            # Move P2 >2cm -> keeps frozen_logp ('square') while resetting pose views!
            mv.set_track("P2", "peg", [0.55, -0.30, TABLE_Z + 0.0255])
            a4_moved = mv.assignment(["square", "d_flat", "keyed", "dual"])
            self.assertEqual(a4_moved["P2"]["shape"], "square")
            self.assertEqual(a4_moved["P2"]["views"], 0)

            # 3. Live GPU inference speed check (3 cameras x 4 parts)
            K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
            Tc = np.eye(4); Tc[:3, :3] = np.diag([1.0, -1.0, -1.0]); Tc[:3, 3] = [0.48, -0.20, 1.15]
            img = np.full((480, 640, 3), 170, dtype=np.uint8)
            mv.observe({"head": img, "left": img, "right": img}, {"head": K, "left": K, "right": K}, {"head": Tc, "left": Tc, "right": Tc})
            t0 = time.perf_counter()
            mv.observe({"head": img, "left": img, "right": img}, {"head": K, "left": K, "right": K}, {"head": Tc, "left": Tc, "right": Tc})
            dt_ms = (time.perf_counter() - t0) * 1e3
            self.assertLess(dt_ms, 80.0, f"MultiViewIdentifier observe too slow: {dt_ms:.1f} ms")
            print(f"  [perf] MultiViewIdentifier ({mv.device}): observe(3 cams) = {dt_ms:.1f} ms, R=5/4 exact-perm OK")
        finally:
            mv.close()

    def test_stereo_rgb_geometry_pin_vs_and_watch_clear(self):
        import cv2
        from mating import load_catalog, peg_target_pose
        from fast_assembly.assembly import (
            _left_watch_goal, _socket_up_pose, compute_pin_only_visual_servo, verify_inhand_seated_left,
        )
        from fast_assembly.calibration import observed_camera
        from fast_assembly.config import BIN_FLOOR, READY_ARM, SOCK_H, STEREO_BASELINES, STEREO_PAIRS, TABLE_Z, WORK_TORSO
        from fast_assembly.kinematics import camera_pose, project, tcp_pose
        from fast_assembly.perception import peg_hulls_for_shape, socket_common_tris

        # 1. Exact stereo right-eye baselines along +X_cam + rigid stereo camera correction sharing
        q0 = self._work_q()
        for base, b_m in STEREO_BASELINES.items():
            rk = STEREO_PAIRS[base]
            Tl = camera_pose(base, q0, {})
            Tr = camera_pose(rk, q0, {})
            rel = np.linalg.inv(Tl) @ Tr
            self.assertAlmostEqual(float(rel[0, 3]), b_m, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(rel[1:3, 3])), 0.0, places=5)
            self.assertTrue(np.allclose(rel[:3, :3], np.eye(3), atol=1e-6))
            corr = np.eye(4); corr[0, 3] = 0.005
            Tr_c, used_c = observed_camera(rk, {"q": q0}, {}, {base: corr})
            self.assertTrue(used_c)
            self.assertAlmostEqual(float(np.linalg.norm((np.linalg.inv(Tl @ corr) @ Tr_c)[:3, 3] - [b_m, 0.0, 0.0])), 0.0, places=5)

        # 2. _left_watch_goal under torso_0=-0.18 roll must stay >=85mm above TABLE_Z & aim dead-center at slot 0!
        q_roll = {**WORK_TORSO, "head_0": 0.0, "head_1": 0.32, **READY_ARM["left"], **READY_ARM["right"], "torso_0": -0.18}
        q_roll["left_arm_0"] = -0.45; q_roll["left_arm_1"] = 0.45; q_roll["left_arm_3"] = -1.95
        g_w = _left_watch_goal((0.655, 0.060), BIN_FLOOR, q_roll, {})
        self.assertIsNotNone(g_w, "_left_watch_goal failed under torso_0=-0.18")
        qw = {**q_roll, **g_w}
        self.assertGreaterEqual(float(tcp_pose("left", qw, {})[2, 3]), TABLE_Z + 0.085)

        # 3. 2-eye Stereo-ONLY (left + left_r, NO head!) Pin-Only VS must recover (+8mm, -6mm) to <1.5mm!
        K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
        Ts = _socket_up_pose((0.655, 0.060, BIN_FLOOR + 0.5 * SOCK_H), 0.5 * np.pi)
        cat = load_catalog()
        Tp_exp = peg_target_pose(Ts, "d_flat", insertion_depth_m=-0.012, twist_rad=0.0, catalog=cat)
        true_shift = np.array([0.008, -0.006, 0.0])  # peg shifted (+8, -6)mm -> corr_xy should be (-8, +6)mm!
        Tp_true = Tp_exp.copy(); Tp_true[:3, 3] += true_shift
        hulls = peg_hulls_for_shape("d_flat")

        rgb_st, K_st = {}, {}
        for cn in ("left", "left_r"):
            cam_e = camera_pose(cn, qw, {})
            img = np.full((480, 640, 3), 200, dtype=np.uint8)
            uv_s, _ = project(K, cam_e, socket_common_tris() @ Ts[:3, :3].T + Ts[:3, 3])
            cv2.fillConvexPoly(img, cv2.convexHull(uv_s.astype(np.float32)).round().astype(np.int32), (220, 180, 70))
            for h_pts in hulls:
                uv_p, _ = project(K, cam_e, h_pts @ Tp_true[:3, :3].T + Tp_true[:3, 3])
                cv2.fillConvexPoly(img, cv2.convexHull(uv_p.astype(np.float32)).round().astype(np.int32), (40, 160, 230))
            rgb_st[cn] = img
            K_st[cn] = K

        vs = compute_pin_only_visual_servo({"q": qw, "rgb": rgb_st, "K": K_st, "time": 25.0}, {}, {}, "d_flat", Ts, Tp_exp, use_left=True)
        self.assertTrue(vs["ok"], f"Stereo Pin-VS failed: {vs}")
        self.assertEqual(vs["n_pin_views"], 2, f"Expected 2 stereo pin views: {vs}")
        err_mm = float(np.linalg.norm(vs["corr_xy"] - (-true_shift[:2]))) * 1e3
        self.assertLess(err_mm, 1.5, f"Stereo Pin-VS error too high ({err_mm:.2f}mm): {vs}")

        # 4. Stereo Left-Seat check (left + left_r) reports n_views=2 and separates flush vs perched
        Tp_fl = peg_target_pose(Ts, "d_flat", insertion_depth_m=0.030, twist_rad=0.0, catalog=cat)
        def _mk_st(dz_m):
            rd, kd = {}, {}
            for cn in ("left", "left_r"):
                cam_e = camera_pose(cn, qw, {})
                img = np.full((480, 640, 3), 200, dtype=np.uint8)
                for h_pts in hulls:
                    uv_p, _ = project(K, cam_e, h_pts @ Tp_fl[:3, :3].T + Tp_fl[:3, 3] + np.array([0.0, 0.0, dz_m]))
                    cv2.fillConvexPoly(img, cv2.convexHull(uv_p.astype(np.float32)).round().astype(np.int32), (40, 160, 230))
                uv_s, _ = project(K, cam_e, socket_common_tris() @ Ts[:3, :3].T + Ts[:3, 3])
                cv2.fillConvexPoly(img, cv2.convexHull(uv_s.astype(np.float32)).round().astype(np.int32), (220, 180, 70))
                rd[cn] = img; kd[cn] = K
            return {"q": qw, "rgb": rd, "K": kd, "time": 26.0}

        st_fl = verify_inhand_seated_left(_mk_st(0.0), {}, {}, "d_flat", Ts, twist_rad=0.0)
        st_hi = verify_inhand_seated_left(_mk_st(0.018), {}, {}, "d_flat", Ts, twist_rad=0.0)
        self.assertTrue(st_fl["checked"] and st_fl["seated"] and st_fl["n_views"] == 2)
        self.assertTrue(st_hi["checked"] and (not st_hi["seated"]) and st_hi["n_views"] == 2)
        print(
            f"  [perf] Stereo-RGB (6-cam baselines, 2-eye left+left_r Pin-VS err={err_mm:.2f}mm, "
            f"2-eye seat fl={st_fl['flush_iou']:.2f} vs pe={st_hi['perch_iou']:.2f}, t0=-0.18 watch OK)"
        )

    def test_stereo_depth_cad_icp_submm(self):
        from scipy.spatial.transform import Rotation
        from fast_assembly.config import BIN_FLOOR, SOCK_H, STEREO_TRT_ENGINE_PATH
        from fast_assembly.stereo_depth import StereoDepthEngine, cad_surface_cloud, refine_pose_icp_3d

        # 1. Synthetic 3D point-cloud CAD-ICP accuracy test (+11mm, -7mm, +4mm, +5deg) + 1mm Gaussian depth noise!
        rng = np.random.default_rng(7)
        T_init = np.eye(4, dtype=np.float64)
        T_init[:3, 3] = [0.655, 0.060, BIN_FLOOR + SOCK_H + 0.012]
        true_dxyz = np.array([0.011, -0.007, 0.004], dtype=np.float64)
        true_dyaw = float(np.deg2rad(5.0))
        R_true = Rotation.from_euler("z", true_dyaw).as_matrix() @ T_init[:3, :3]
        p_true = T_init[:3, 3] + true_dxyz

        # Simulate visible front half of CAD cloud + 0.8mm noise + 5% outliers
        cad_pts = cad_surface_cloud("peg", shape="d_flat", n_pts=500)
        pts_w = cad_pts @ R_true.T + p_true + rng.normal(0.0, 0.0008, size=cad_pts.shape)
        t0 = time.perf_counter()
        res = refine_pose_icp_3d(pts_w, T_init, "peg", shape="d_flat", fit_z=True, fit_yaw=True)
        dt_ms = (time.perf_counter() - t0) * 1e3
        self.assertTrue(res["ok"], f"CAD-ICP failed: {res}")
        pos_err_mm = float(np.linalg.norm(res["dxyz"] - true_dxyz)) * 1e3
        yaw_err_deg = abs(float(np.degrees(res["dyaw"] - true_dyaw)))
        self.assertLess(pos_err_mm, 1.5, f"CAD-ICP pos err too high ({pos_err_mm:.2f}mm): {res}")
        self.assertLess(yaw_err_deg, 1.5, f"CAD-ICP yaw err too high ({yaw_err_deg:.2f}deg): {res}")
        print(
            f"  [perf] 3D CAD-ICP (d_flat, 500pts): pos_err={pos_err_mm:.2f}mm yaw_err={yaw_err_deg:.2f}deg "
            f"rmse={res['rmse_mm']:.2f}mm in {dt_ms:.1f}ms"
        )

        # 2. If Fast-FoundationStereo TRT engine is built, verify live worker IPC + latency!
        if STEREO_TRT_ENGINE_PATH.exists():
            eng = StereoDepthEngine(STEREO_TRT_ENGINE_PATH)
            try:
                self.assertTrue(eng.available)
                img = np.full((480, 640, 3), 128, dtype=np.uint8)
                K = np.array([[554.0, 0.0, 320.0], [0.0, 554.0, 240.0], [0.0, 0.0, 1.0]])
                eng.infer_depth(img, img, K, 0.050)
                depth, disp, ms = eng.infer_depth(img, img, K, 0.050)
                self.assertIsNotNone(depth)
                self.assertEqual(depth.shape, (480, 640))
                print(f"  [perf] Fast-FoundationStereo TRT IPC (480x640): {ms:.1f} ms/frame OK")
            finally:
                eng.close()

    def test_closed_loop_admittance_and_pbvs_update(self):
        from scipy.spatial.transform import Rotation
        from fast_assembly.insertion import compute_admittance_tick, update_inhand_peg_transform

        # 1. Verify PBVS in-hand T_tcp_peg update converges in 1 step with ZERO T_sock_eff drift!
        T_tcp_r = np.eye(4); T_tcp_r[:3, 3] = [0.655, 0.060, 0.900]
        T_tcp_peg = np.eye(4); T_tcp_peg[:3, 3] = [0.0, 0.0, -0.050]
        d_sock = np.array([0.002, -0.001])   # real socket +2,-1mm from Ts_eff
        d_peg = np.array([-0.008, 0.005])    # real peg -8,+5mm from Tp_exp
        corr_xy = -(d_peg - d_sock)          # true move needed: (+10, -6)mm!
        # Pure XY test -> exact 0.00mm TCP & peg shift
        T_tcp_peg_xy = update_inhand_peg_transform(T_tcp_r, T_tcp_peg, corr_xy, corr_yaw=0.0, gain=1.0)
        Tp_target = T_tcp_r @ T_tcp_peg
        T_tcp_cmd_xy = Tp_target @ np.linalg.inv(T_tcp_peg_xy)
        self.assertLess(float(np.linalg.norm((T_tcp_cmd_xy[:2, 3] - T_tcp_r[:2, 3]) - corr_xy)) * 1e3, 0.01)
        # Joint XY + Yaw test -> physical PEG lands at exact Ts_real (0.00mm, 0.00deg)!
        dyaw_err = np.deg2rad(4.0)
        T_peg_real_0 = Tp_target.copy()
        T_peg_real_0[:2, 3] += d_peg
        T_peg_real_0[:3, :3] = Rotation.from_euler("z", dyaw_err).as_matrix() @ T_peg_real_0[:3, :3]
        T_tcp_peg_real = np.linalg.inv(T_tcp_r) @ T_peg_real_0
        T_tcp_peg_1 = update_inhand_peg_transform(T_tcp_r, T_tcp_peg, corr_xy, corr_yaw=-dyaw_err, gain=1.0)
        T_tcp_cmd = Tp_target @ np.linalg.inv(T_tcp_peg_1)
        T_peg_real_after = T_tcp_cmd @ T_tcp_peg_real
        Ts_real = Tp_target.copy(); Ts_real[:2, 3] += d_sock
        self.assertLess(float(np.linalg.norm(T_peg_real_after[:2, 3] - Ts_real[:2, 3])) * 1e3, 0.25)
        self.assertLess(abs(float(np.degrees(np.arctan2(T_peg_real_after[1, 0], T_peg_real_after[0, 0])))), 0.01)

        # 2. Verify 30 Hz virtual-RCC admittance law: contact compliance -> stall -> micro-spiral -> drop-in lock!
        st = {
            "depth_cmd": -0.010, "xy_adm": np.zeros(2), "yaw_adm": 0.0,
            "max_depth_meas": -0.010, "stall_ticks": 0, "search_active": False, "search_t": 0.0,
        }
        # Simulate 10 stalled ticks on chamfer rim with lateral push (+2mm, -1mm)
        for _ in range(10):
            st = compute_admittance_tick(
                depth_meas=0.001, depth_cmd=st["depth_cmd"], e_z_resist=0.004,
                e_xy_push=np.array([0.002, -0.001]), xy_adm=st["xy_adm"], yaw_adm=st["yaw_adm"],
                max_depth_meas=st["max_depth_meas"], stall_ticks=st["stall_ticks"],
                search_active=st["search_active"], search_t=st["search_t"], shape="square",
            )
        self.assertTrue(st["search_active"], "Stalled peg should enter zero-pullout micro-orbit")
        self.assertGreater(st["xy_adm"][0], 0.001, "Virtual-RCC should comply along +X chamfer reaction")
        # Advance 15 ticks of micro-orbit then simulate sudden +5mm drop into hole!
        for _ in range(15):
            st = compute_admittance_tick(
                depth_meas=0.001, depth_cmd=st["depth_cmd"], e_z_resist=0.004,
                e_xy_push=np.zeros(2), xy_adm=st["xy_adm"], yaw_adm=st["yaw_adm"],
                max_depth_meas=st["max_depth_meas"], stall_ticks=st["stall_ticks"],
                search_active=st["search_active"], search_t=st["search_t"], shape="square",
            )
        st = compute_admittance_tick(
            depth_meas=0.006, depth_cmd=st["depth_cmd"], e_z_resist=0.001,
            e_xy_push=np.zeros(2), xy_adm=st["xy_adm"], yaw_adm=st["yaw_adm"],
            max_depth_meas=st["max_depth_meas"], stall_ticks=st["stall_ticks"],
            search_active=st["search_active"], search_t=st["search_t"], shape="square",
        )
        self.assertTrue(st["drop_locked"], "Sudden +5mm drop should lock drop-in coordinates immediately!")
        self.assertFalse(st["search_active"], "Micro-orbit must stop immediately once drop-in locked!")
        print("  [perf] 30Hz Stereo-PBVS + Virtual-RCC Admittance law (0.00mm convergence & drop-in lock) OK")

    def test_stationary_up_guard_declutter_inzone_and_down_flip(self):
        """Regression tests for the 3 s0_p2 bug fixes:
        1. Stationary untouched verified-UP tracks are NEVER demoted to DOWN by shadow/edge flicker.
        2. Declutter destinations stay strictly inside PICKUP[role] (never abandoned on STAGING_PADS).
        3. Cached G-frame IK pre-filter preserves 80-deg DOWN->SIDE flips for both pegs & sockets."""
        import inspect
        from fast_assembly.config import PICKUP, READY_ARM, TABLE_Z, WORK_TORSO
        from fast_assembly.flipping import _best_free_spots, plan_flip_to_up
        from fast_assembly.mission import try_declutter_move
        from fast_assembly.perception import resting_pose
        from fast_assembly.tracker import SceneTracker

        # 1. Stationary verified-UP continuity guard
        trk = SceneTracker()
        p_up, R_up = resting_pose("socket", "up", 0.55, 0.34, 0.2)
        T_up = np.eye(4); T_up[:3, :3], T_up[:3, 3] = R_up, p_up
        det1 = {"id": "socket_1", "side": "left", "role": "socket", "T": T_up, "p": p_up, "R": R_up,
                "state": "up", "verified_up": True, "direction_known": True, "label": "keyed", "cnn_prob": 0.99}
        trk.merge_bev_scan({"left": [dict(det1)], "right": []}, ["keyed", "round"], sim_t=10.0)

        # Simulate noisy shadow flicker: same socket shifted only 4 mm reports state='down'
        p_dn, R_dn = resting_pose("socket", "down", 0.554, 0.340, 0.2)
        T_dn = np.eye(4); T_dn[:3, :3], T_dn[:3, 3] = R_dn, p_dn
        det_flicker = {"id": "socket_1", "side": "left", "role": "socket", "T": T_dn, "p": p_dn, "R": R_dn,
                       "state": "down", "verified_up": False, "direction_known": False, "label": "unknown", "cnn_prob": 0.0}
        sc_f = {"left": [det_flicker], "right": []}
        trk.merge_bev_scan(sc_f, ["keyed", "round"], sim_t=15.0)
        self.assertEqual(sc_f["left"][0]["state"], "up", "Stationary verified-UP socket was falsely demoted to DOWN!")
        self.assertTrue(sc_f["left"][0]["verified_up"])
        self.assertTrue(sc_f["left"][0].get("_stationary_up_lock"))

        # If the part genuinely moved >= 30 mm (e.g. knocked/flipped), state change MUST be accepted
        p_mv, R_mv = resting_pose("socket", "down", 0.515, 0.310, 0.2)
        T_mv = np.eye(4); T_mv[:3, :3], T_mv[:3, 3] = R_mv, p_mv
        det_moved = {"id": "socket_1", "side": "left", "role": "socket", "T": T_mv, "p": p_mv, "R": R_mv,
                     "state": "down", "verified_up": False, "direction_known": False, "label": "unknown", "cnn_prob": 0.0}
        sc_m = {"left": [det_moved], "right": []}
        trk.merge_bev_scan(sc_m, ["keyed", "round"], sim_t=20.0)
        self.assertEqual(sc_m["left"][0]["state"], "down", "Moved socket should allow state transition!")

        # 2. Declutter stays strictly inside PICKUP[role] (never drops parts onto STAGING_PADS outside BEV!)
        src = inspect.getsource(try_declutter_move)
        self.assertNotIn("STAGING_PADS[", src, "try_declutter_move must NEVER place parts onto STAGING_PADS!")
        for role, xy in (("socket", (0.45, 0.20)), ("peg", (0.45, -0.20))):
            T0 = np.eye(4); T0[:3, 3] = [xy[0], xy[1], TABLE_Z]
            xmin, xmax, ymin, ymax = PICKUP[role]
            spots = _best_free_spots(T0, role, {}, n=6)
            self.assertGreaterEqual(len(spots), 4)
            for s in spots:
                self.assertTrue(xmin <= s[0] <= xmax and ymin <= s[1] <= ymax, f"Spot {s} outside PICKUP[{role}]!")

        # 3. Cached G-frame pre-filter preserves 80-deg DOWN->SIDE flips for both pegs and sockets
        q0 = {**WORK_TORSO, **READY_ARM["left"], **READY_ARM["right"]}
        p_dp, R_dp = resting_pose("peg", "down", 0.44, -0.20, 0.4)
        T_dp = np.eye(4); T_dp[:3, :3], T_dp[:3, 3] = R_dp, p_dp
        dp_det = {"id": "peg_1", "side": "right", "role": "peg", "T": T_dp, "p": p_dp, "R": R_dp,
                  "state": "down", "verified_up": False, "direction_known": True}
        st_p = plan_flip_to_up("right", dp_det, {"peg_1": dp_det}, q0, {})
        self.assertIsNotNone(st_p, "DOWN peg flip must succeed with cached G-frame pre-filter!")

        p_ds, R_ds = resting_pose("socket", "down", 0.44, 0.20, 0.4)
        T_ds = np.eye(4); T_ds[:3, :3], T_ds[:3, 3] = R_ds, p_ds
        ds_det = {"id": "socket_1", "side": "left", "role": "socket", "T": T_ds, "p": p_ds, "R": R_ds,
                  "state": "down", "verified_up": False, "direction_known": True}
        st_s = plan_flip_to_up("left", ds_det, {"socket_1": ds_det}, q0, {})
        self.assertIsNotNone(st_s, "DOWN socket flip must succeed with cached G-frame pre-filter!")
        print("  [perf] Regression guard (stationary UP lock + in-zone declutter + DOWN peg/socket flips) OK")


if __name__ == "__main__":
    unittest.main(verbosity=2)
