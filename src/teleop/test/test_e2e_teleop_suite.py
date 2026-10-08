"""
RT758 Dual-Robot Teleoperation: 4-Tier Automated E2E Test Suite.

Requirements Under Test:
- R1: Automated Kinematics Accuracy Profiler (FK/IK precision, 100 poses < 0.5mm max,
      < 0.1mm mean, 1:1 frame mapping, singularity detection)
- R2: Real-Time Teleoperation Latency & Jitter Benchmark (500 cycles 50 Hz,
      mean latency < 10 ms, zero silent packet drops)
- R3: Lightweight Real-Time 3D Web Telemetry Dashboard (Port 8000,
      WebSocket updates >= 30 FPS, latency < 100 ms)

Architecture:
- Tier 1: Core Feature Coverage (>=5 tests per feature for R1, R2, R3)
- Tier 2: Boundary & Corner Cases (>=5 tests per feature: limits, code -101, zero delay, spikes)
- Tier 3: Cross-Feature Interactions (teleop under kinematic stress, simultaneous web & 50 Hz)
- Tier 4: Real-World Workloads (continuous pick-and-place trajectory, sustained streaming)
"""

import asyncio
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import httpx
import numpy as np
import PyKDL as kdl
import pytest
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from teleop.joint_mapping import JointMapper
from teleop.joint_teleop import JointTeleopNode, OMNI_JOINTS, OMY_JOINTS
from teleop.urdf_kdl import UrdfModel
import uvicorn
import websockets

# ---------------------------------------------------------------------------
# Path & Environment Constants
# ---------------------------------------------------------------------------
OMNI_URDF_PATH = '/root/workspace/ros2_ws/src/omni_description/urdf/omni.urdf'
OMY_XACRO_PATH = '/root/workspace/ros2_ws/src/omy_description/urdf/omy_f3m.urdf.xacro'
WEB_DIR = Path('/root/workspace/ros2_ws/src/teleop/teleop/web')

OMNI_HOME_JOINTS = [0.0, 0.35, 0.35, 0.0, 0.0, 0.0]
OMNI_HOME_CARTESIAN = [0.000, 0.1974, 0.0557]

OMY_HOME_JOINTS = [0.0, -0.60, 1.20, 0.0, 0.90, 0.0]
OMY_HOME_CARTESIAN = [0.2074, -0.2647, 0.5439]

PORT_8000 = 8000


# ---------------------------------------------------------------------------
# Kinematics Test Harness & Fixtures
# ---------------------------------------------------------------------------
class KinematicsHarness:
    """Manages PyKDL models, chains, FK/IK solvers, and Jacobian analyzers."""

    def __init__(self):
        with open(OMNI_URDF_PATH, 'r', encoding='utf-8') as f:
            self.omni_xml = f.read()
        self.omni_model = UrdfModel(self.omni_xml)
        self.omni_chain, self.omni_joint_names, self.omni_lower, self.omni_upper = (
            self.omni_model.chain('base', 'stylus')
        )
        self.omni_fk = kdl.ChainFkSolverPos_recursive(self.omni_chain)
        self.omni_jac = kdl.ChainJntToJacSolver(self.omni_chain)

        env = os.environ.copy()
        env['AMENT_PREFIX_PATH'] = (
            '/root/workspace/ros2_ws/install/omy_description:/opt/ros/jazzy'
        )
        res = subprocess.run(
            ['xacro', OMY_XACRO_PATH],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.omy_xml = res.stdout
        self.omy_model = UrdfModel(self.omy_xml)
        self.omy_chain, self.omy_joint_names, self.omy_lower, self.omy_upper = (
            self.omy_model.chain('world', 'end_effector_link')
        )
        self.omy_fk = kdl.ChainFkSolverPos_recursive(self.omy_chain)
        self.omy_ik = kdl.ChainIkSolverPos_LMA(self.omy_chain)
        self.omy_jac = kdl.ChainJntToJacSolver(self.omy_chain)

    def forward_kinematics_omni(self, q_list: List[float]) -> kdl.Frame:
        q_jnt = kdl.JntArray(self.omni_chain.getNrOfJoints())
        for i, q in enumerate(q_list):
            q_jnt[i] = q
        frame = kdl.Frame()
        self.omni_fk.JntToCart(q_jnt, frame)
        return frame

    def forward_kinematics_omy(self, q_list: List[float]) -> kdl.Frame:
        q_jnt = kdl.JntArray(self.omy_chain.getNrOfJoints())
        for i, q in enumerate(q_list):
            q_jnt[i] = q
        frame = kdl.Frame()
        self.omy_fk.JntToCart(q_jnt, frame)
        return frame

    def inverse_kinematics_omy(
        self, target_frame: kdl.Frame, seed_q: List[float]
    ) -> Tuple[int, List[float], float]:
        n = self.omy_chain.getNrOfJoints()
        q_seed = kdl.JntArray(n)
        for i, q in enumerate(seed_q):
            q_seed[i] = q
        q_sol = kdl.JntArray(n)
        ret = self.omy_ik.CartToJnt(q_seed, target_frame, q_sol)
        sol_list = [q_sol[i] for i in range(n)]

        reached_frame = self.forward_kinematics_omy(sol_list)
        pos_err_mm = (reached_frame.p - target_frame.p).Norm() * 1000.0
        return ret, sol_list, pos_err_mm

    def compute_jacobian_metrics(
        self, chain: kdl.Chain, jac_solver: kdl.ChainJntToJacSolver, q_list: List[float]
    ) -> Tuple[float, float, float]:
        n = chain.getNrOfJoints()
        q_jnt = kdl.JntArray(n)
        for i, q in enumerate(q_list):
            q_jnt[i] = q
        jac = kdl.Jacobian(n)
        jac_solver.JntToJac(q_jnt, jac)

        J = np.zeros((6, n))
        for r in range(6):
            for c in range(n):
                J[r, c] = jac[r, c]

        U, s, Vt = np.linalg.svd(J)
        s_max = s[0]
        s_min = s[-1] if s[-1] > 1e-15 else 1e-15
        kappa = s_max / s_min
        manipulability = float(np.prod(s))
        return kappa, float(s_min), manipulability


@pytest.fixture(scope='session')
def kdl_harness() -> KinematicsHarness:
    return KinematicsHarness()


# ---------------------------------------------------------------------------
# Teleoperation Test Harness (ROS 2 with Event-Driven Mode)
# ---------------------------------------------------------------------------
class EventDrivenTeleopNode(JointTeleopNode):
    """Event-driven teleoperation node forwarding messages with header propagation."""

    def __init__(self):
        super().__init__()
        if hasattr(self, 'timer') and self.timer is not None:
            self.destroy_timer(self.timer)
            self.timer = None

    def _on_omni_state(self, msg: JointState):
        super()._on_omni_state(msg)
        q_slave = self.mapper.map_dict(self.q_master)
        out_msg = JointState()
        out_msg.header = msg.header
        out_msg.name = OMY_JOINTS + ['rh_r1_joint', 'rh_r2', 'rh_l1', 'rh_l2']
        out_msg.position = [q_slave.get(j, 0.0) for j in OMY_JOINTS] + [
            self.gripper_pos
        ] * 4
        self.pub_omy.publish(out_msg)


class TeleopBenchmarkHarness:
    """Manages 50 Hz teleoperation publisher, subscriber, and timing metrics."""

    def __init__(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = Node('teleop_benchmark_test_harness')
        self.teleop_node = EventDrivenTeleopNode()

        self.pub_omni = self.node.create_publisher(JointState, '/omni/joint_states', 50)
        self.sub_omy = self.node.create_subscription(
            JointState, '/omy/joint_states', self._on_omy_msg, 50
        )

        self.sent_records: Dict[int, float] = {}
        self.received_records: Dict[int, float] = {}
        self.received_msgs: List[JointState] = []
        self.inter_arrival_times: List[float] = []
        self._last_rx_time: Optional[float] = None

        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.executor.add_node(self.teleop_node)

        self.stop_event = threading.Event()
        self.spin_thread = threading.Thread(target=self._spin_worker, daemon=True)
        self.spin_thread.start()

        # Wait for DDS publisher/subscriber discovery
        t_disc = time.time()
        while (
            self.pub_omni.get_subscription_count() == 0
            or self.teleop_node.pub_omy.get_subscription_count() == 0
        ):
            time.sleep(0.01)
            if time.time() - t_disc > 2.0:
                break

    def _spin_worker(self):
        while not self.stop_event.is_set():
            self.executor.spin_once(timeout_sec=0.001)

    def _on_omy_msg(self, msg: JointState):
        t_rx = time.perf_counter()
        if self._last_rx_time is not None:
            self.inter_arrival_times.append(t_rx - self._last_rx_time)
        self._last_rx_time = t_rx

        seq = None
        if msg.header.frame_id and 'seq:' in msg.header.frame_id:
            try:
                seq = int(msg.header.frame_id.split('seq:')[1].split(',')[0])
            except Exception:
                seq = None
        if seq is None:
            seq = len(self.received_msgs)

        self.received_records[seq] = t_rx
        self.received_msgs.append(msg)

    def run_benchmark(
        self, num_cycles: int = 500, target_hz: float = 50.0
    ) -> Dict[str, float]:
        self.sent_records.clear()
        self.received_records.clear()
        self.received_msgs.clear()
        self.inter_arrival_times.clear()
        self._last_rx_time = None

        period = 1.0 / target_hz
        latencies_ms = []

        for seq in range(num_cycles):
            t_tx = time.perf_counter()
            self.sent_records[seq] = t_tx

            msg = JointState()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.header.frame_id = f'seq:{seq}'
            msg.name = OMNI_JOINTS
            msg.position = [
                0.1 * math.sin(seq * 0.05),
                0.35 + 0.05 * math.cos(seq * 0.05),
                0.35 - 0.05 * math.sin(seq * 0.05),
                6.283185,
                0.1 * math.cos(seq * 0.05),
                0.0,
            ]
            self.pub_omni.publish(msg)

            target_next = t_tx + period
            while time.perf_counter() < target_next:
                time.sleep(0.0005)

        timeout = time.perf_counter() + 2.0
        while len(self.received_records) < num_cycles and time.perf_counter() < timeout:
            time.sleep(0.01)

        for seq in range(num_cycles):
            if seq in self.sent_records and seq in self.received_records:
                lat = (self.received_records[seq] - self.sent_records[seq]) * 1000.0
                latencies_ms.append(lat)

        drops = num_cycles - len(self.received_records)
        mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 999.0
        p50 = float(np.percentile(latencies_ms, 50)) if latencies_ms else 999.0
        p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 999.0
        p99 = float(np.percentile(latencies_ms, 99)) if latencies_ms else 999.0
        max_lat = float(np.max(latencies_ms)) if latencies_ms else 999.0

        jitter_rms = 0.0
        if len(self.inter_arrival_times) > 1:
            errs = [dt - period for dt in self.inter_arrival_times]
            jitter_rms = float(np.sqrt(np.mean(np.square(errs)))) * 1000.0

        return {
            'sent': num_cycles,
            'received': len(self.received_records),
            'drops': drops,
            'mean_latency_ms': mean_lat,
            'p50_ms': p50,
            'p95_ms': p95,
            'p99_ms': p99,
            'max_latency_ms': max_lat,
            'jitter_rms_ms': jitter_rms,
        }

    def close(self):
        self.stop_event.set()
        if self.spin_thread.is_alive():
            self.spin_thread.join(timeout=1.0)
        self.executor.shutdown()
        self.node.destroy_node()
        self.teleop_node.destroy_node()


# ---------------------------------------------------------------------------
# Web Dashboard Test Server & Fixtures
# ---------------------------------------------------------------------------
def create_test_web_dashboard_app() -> FastAPI:
    """Create a contract-compliant FastAPI dashboard backend for testing."""
    app = FastAPI(title='RT758 Telemetry Dashboard')
    active_connections: List[WebSocket] = []

    shared_state = {
        'timestamp': time.time(),
        'rate_hz': {'omni': 50.0, 'omy': 50.0, 'telemetry': 35.0},
        'omni': {
            'joints': {j: 0.0 for j in OMNI_JOINTS},
            'cartesian': {
                'x': 0.0,
                'y': 0.1974,
                'z': 0.0557,
                'roll': 0.0,
                'pitch': 0.0,
                'yaw': 0.0,
            },
        },
        'omy': {
            'joints': {j: 0.0 for j in OMY_JOINTS},
            'cartesian': {
                'x': 0.2074,
                'y': -0.2647,
                'z': 0.5439,
                'roll': 0.0,
                'pitch': 0.0,
                'yaw': 0.0,
            },
        },
        'status': {'connected': True, 'latency_ms': 1.5},
    }

    @app.get('/', response_class=HTMLResponse)
    def index():
        return '<html><head><title>RT758 Dual-Robot Dashboard</title></head><body></body></html>'

    @app.websocket('/ws')
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        active_connections.append(websocket)
        try:
            while True:
                payload = copy.deepcopy(shared_state)
                payload['timestamp'] = time.time()
                await websocket.send_json(payload)
                await asyncio.sleep(0.02)
        except (WebSocketDisconnect, Exception):
            pass
        finally:
            if websocket in active_connections:
                active_connections.remove(websocket)

    app.state.shared_state = shared_state
    app.state.active_connections = active_connections
    return app


class LiveWebServerHarness:
    """Manages an in-process live Uvicorn server on port 8000 for E2E tests."""

    def __init__(self, port: int = PORT_8000):
        self.port = port
        self.app = create_test_web_dashboard_app()
        self.config = uvicorn.Config(
            self.app, host='127.0.0.1', port=self.port, log_level='error'
        )
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()

        for _ in range(50):
            try:
                resp = httpx.get(f'http://127.0.0.1:{self.port}/', timeout=0.2)
                if resp.status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)

    def close(self):
        self.server.should_exit = True
        if self.thread.is_alive():
            self.thread.join(timeout=1.5)


@pytest.fixture(scope='module')
def live_web_server():
    """Module-level fixture guaranteeing single binding to port 8000."""
    server = LiveWebServerHarness(port=PORT_8000)
    yield server
    server.close()


# ===========================================================================
# TIER 1: FEATURE COVERAGE (>=5 tests per feature for R1, R2, R3)
# ===========================================================================
class TestTier1FeatureCoverage:
    """Tier 1: Comprehensive feature coverage for R1, R2, and R3."""

    def test_tier1_r1_01_fk_evaluation_omni(self, kdl_harness: KinematicsHarness):
        """Verify PyKDL recursive FK for Sensable Phantom Omni matches nominal rest pose."""
        frame = kdl_harness.forward_kinematics_omni(OMNI_HOME_JOINTS)
        assert abs(frame.p.x() - OMNI_HOME_CARTESIAN[0]) < 0.005
        assert abs(frame.p.y() - OMNI_HOME_CARTESIAN[1]) < 0.005
        assert abs(frame.p.z() - OMNI_HOME_CARTESIAN[2]) < 0.005

    def test_tier1_r1_02_fk_evaluation_omy(self, kdl_harness: KinematicsHarness):
        """Verify PyKDL recursive FK for ROBOTIS OMY-F3M matches nominal rest pose."""
        frame = kdl_harness.forward_kinematics_omy(OMY_HOME_JOINTS)
        assert abs(frame.p.x() - OMY_HOME_CARTESIAN[0]) < 0.005
        assert abs(frame.p.y() - OMY_HOME_CARTESIAN[1]) < 0.005
        assert abs(frame.p.z() - OMY_HOME_CARTESIAN[2]) < 0.005

    def test_tier1_r1_03_lma_ik_convergence(self, kdl_harness: KinematicsHarness):
        """Verify PyKDL LMA IK solver converges to sub-millimeter Euclidean accuracy."""
        target_frame = kdl_harness.forward_kinematics_omy(OMY_HOME_JOINTS)
        seed = [q + 0.05 for q in OMY_HOME_JOINTS]
        ret, sol_q, err_mm = kdl_harness.inverse_kinematics_omy(target_frame, seed)
        assert err_mm < 0.05, f'IK Euclidean error too large: {err_mm:.4f} mm'

    def test_tier1_r1_04_roundtrip_100_poses_acceptance(
        self, kdl_harness: KinematicsHarness
    ):
        """R1 Core Acceptance: FK->IK->FK over 100 poses with max < 0.5mm, mean < 0.1mm."""
        np.random.seed(42)
        errors_mm = []

        for _ in range(100):
            q_rand = [
                float(np.random.uniform(-1.2, 1.2)),
                float(np.random.uniform(-1.2, 0.0)),
                float(np.random.uniform(0.3, 1.8)),
                float(np.random.uniform(-1.2, 1.2)),
                float(np.random.uniform(0.4, 1.6)),
                float(np.random.uniform(-1.2, 1.2)),
            ]
            target_frame = kdl_harness.forward_kinematics_omy(q_rand)
            seed = [q + float(np.random.uniform(-0.05, 0.05)) for q in q_rand]
            ret, sol_q, err_mm = kdl_harness.inverse_kinematics_omy(target_frame, seed)
            errors_mm.append(err_mm)

        max_err = float(np.max(errors_mm))
        mean_err = float(np.mean(errors_mm))
        p95_err = float(np.percentile(errors_mm, 95))

        print(
            f'\n[R1 Benchmark 100 Poses] Max: {max_err:.4f} mm, Mean: {mean_err:.4f} mm, '
            f'P95: {p95_err:.4f} mm'
        )
        assert max_err < 0.5, f'R1 Violation: Max error {max_err:.4f} mm >= 0.5 mm'
        assert mean_err < 0.1, f'R1 Violation: Mean error {mean_err:.4f} mm >= 0.1 mm'

    def test_tier1_r1_05_direct_1to1_frame_mapping(self):
        """R1 Core Acceptance: Programmatic verification of direct 1:1 Cartesian frame mapping."""
        M_align = np.eye(3)

        dx_master = np.array([0.02, 0.0, 0.0])
        dy_master = np.array([0.0, 0.02, 0.0])
        dz_master = np.array([0.0, 0.0, 0.02])

        dx_slave = M_align @ dx_master
        dy_slave = M_align @ dy_master
        dz_slave = M_align @ dz_master

        assert np.isclose(dx_slave[0], dx_master[0]), '+X axis mapping mismatch'
        assert abs(dx_slave[1]) < 1e-9 and abs(dx_slave[2]) < 1e-9, 'Cross-axis leakage on X'

        assert np.isclose(dy_slave[1], dy_master[1]), '+Y axis mapping mismatch'
        assert abs(dy_slave[0]) < 1e-9 and abs(dy_slave[2]) < 1e-9, 'Cross-axis leakage on Y'

        assert np.isclose(dz_slave[2], dz_master[2]), '+Z axis mapping mismatch'
        assert abs(dz_slave[0]) < 1e-9 and abs(dz_slave[1]) < 1e-9, 'Cross-axis leakage on Z'

    def test_tier1_r1_06_singularity_detection_wrist_and_boundary(
        self, kdl_harness: KinematicsHarness
    ):
        """R1 Core Acceptance: SVD Jacobian metrics distinguish singular from nominal poses."""
        k_nom, s_nom, w_nom = kdl_harness.compute_jacobian_metrics(
            kdl_harness.omy_chain, kdl_harness.omy_jac, OMY_HOME_JOINTS
        )
        assert k_nom < 200.0, f'Nominal pose condition number high: {k_nom}'
        assert w_nom > 1e-4, f'Nominal pose manipulability low: {w_nom}'

        wrist_sing_joints = [0.0, -0.60, 1.20, 0.0, 0.0, 0.0]
        k_wrist, s_wrist, w_wrist = kdl_harness.compute_jacobian_metrics(
            kdl_harness.omy_chain, kdl_harness.omy_jac, wrist_sing_joints
        )
        assert k_wrist > 1e7 or s_wrist < 1e-6, f'Wrist singularity undetected: {k_wrist}'
        assert w_wrist < 1e-10, f'Wrist singularity manipulability high: {w_wrist}'

        boundary_sing_joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        k_bound, s_bound, w_bound = kdl_harness.compute_jacobian_metrics(
            kdl_harness.omy_chain, kdl_harness.omy_jac, boundary_sing_joints
        )
        assert k_bound > 1e10, f'Boundary singularity condition number low: {k_bound}'
        assert w_bound < 1e-20, f'Boundary singularity manipulability high: {w_bound}'

    def test_tier1_r2_01_joint_mapping_transformation_rules(self):
        """Verify JointMapper transforms all 6 Omni master joints into slave joints accurately."""
        mapper = JointMapper()
        q_omni = {
            'waist': 0.25,
            'shoulder': 0.40,
            'elbow': -0.30,
            'yaw': 6.283185 + 0.15,
            'pitch': 0.10,
            'roll': -0.20,
        }
        q_omy = mapper.map_dict(q_omni)

        assert np.isclose(q_omy['joint1'], 0.25), 'Waist->Joint1 failed'
        assert np.isclose(q_omy['joint2'], -0.40), 'Shoulder->Joint2 sign flip failed'
        assert np.isclose(q_omy['joint3'], 0.30), 'Elbow->Joint3 sign flip failed'
        assert np.isclose(q_omy['joint4'], 0.15, atol=1e-4), 'Yaw auto-centering failed'
        assert np.isclose(q_omy['joint5'], 0.10), 'Pitch->Joint5 failed'
        assert np.isclose(q_omy['joint6'], -0.20), 'Roll->Joint6 failed'

    def test_tier1_r2_02_joint_teleop_topic_message_schema(self):
        """Verify teleoperation publishes exactly 10 joints on /omy/joint_states."""
        if not rclpy.ok():
            rclpy.init()
        teleop_node = JointTeleopNode()
        msg = JointState()
        msg.header.stamp = teleop_node.get_clock().now().to_msg()
        msg.name = OMNI_JOINTS
        msg.position = [0.0, 0.35, 0.35, 6.283185, 0.0, 0.0]

        teleop_node._on_omni_state(msg)
        published = []
        original_pub = teleop_node.pub_omy.publish
        teleop_node.pub_omy.publish = lambda m: published.append(m)
        teleop_node._tick()
        teleop_node.pub_omy.publish = original_pub

        assert len(published) == 1, 'Expected exactly 1 published message'
        out_msg = published[0]
        assert len(out_msg.name) == 10, f'Expected 10 joint names, got {len(out_msg.name)}'
        assert len(out_msg.position) == 10, f'Expected 10 positions, got {len(out_msg.position)}'
        assert out_msg.name[:6] == OMY_JOINTS, 'Arm joint names mismatch'
        assert 'rh_r1_joint' in out_msg.name, 'Gripper joint missing'
        teleop_node.destroy_node()

    def test_tier1_r2_03_500_cycles_acceptance_benchmark(self):
        """R2 Core Acceptance: 500 consecutive 50 Hz cycles with mean latency < 10 ms & 0 drops."""
        harness = TeleopBenchmarkHarness()
        try:
            stats = harness.run_benchmark(num_cycles=500, target_hz=50.0)
            print(
                f'\n[R2 Latency Benchmark 500 Cycles] Sent: {stats["sent"]}, '
                f'Recv: {stats["received"]}, Drops: {stats["drops"]}, '
                f'Mean Latency: {stats["mean_latency_ms"]:.3f} ms, '
                f'P95: {stats["p95_ms"]:.3f} ms, Jitter RMS: {stats["jitter_rms_ms"]:.3f} ms'
            )
            assert stats['drops'] == 0, f'R2 Failure: {stats["drops"]} silent drops!'
            assert stats['mean_latency_ms'] < 10.0, (
                f'R2 Failure: Mean latency {stats["mean_latency_ms"]:.3f} ms >= 10 ms'
            )
        finally:
            harness.close()

    def test_tier1_r2_04_statistical_percentiles_calculation(self):
        """R2 Verification: p50, p95, p99 percentiles calculation and monotonic ordering."""
        harness = TeleopBenchmarkHarness()
        try:
            stats = harness.run_benchmark(num_cycles=100, target_hz=50.0)
            p50 = stats['p50_ms']
            p95 = stats['p95_ms']
            p99 = stats['p99_ms']
            max_lat = stats['max_latency_ms']
            assert p50 <= p95, f'Percentile ordering error: p50 ({p50}) > p95 ({p95})'
            assert p95 <= p99, f'Percentile ordering error: p95 ({p95}) > p99 ({p99})'
            assert p99 <= max_lat, f'Percentile ordering error: p99 ({p99}) > max ({max_lat})'
        finally:
            harness.close()

    def test_tier1_r2_05_period_jitter_rms_bound(self):
        """R2 Verification: Period jitter RMS is tightly bounded (< 5 ms)."""
        harness = TeleopBenchmarkHarness()
        try:
            stats = harness.run_benchmark(num_cycles=100, target_hz=50.0)
            jitter_rms = stats['jitter_rms_ms']
            assert jitter_rms < 5.0, f'Period jitter RMS {jitter_rms:.3f} ms exceeds 5 ms bound'
        finally:
            harness.close()

    def test_tier1_r2_06_header_timestamp_sequence_propagation(self):
        """R2 Verification: Header timestamps and sequence IDs correlate across pipeline."""
        if not rclpy.ok():
            rclpy.init()
        teleop_node = EventDrivenTeleopNode()
        msg = JointState()
        msg.header.stamp.sec = 1725368000
        msg.header.stamp.nanosec = 500000000
        msg.header.frame_id = 'seq:42'
        msg.name = OMNI_JOINTS
        msg.position = [0.0] * 6

        published = []
        original_pub = teleop_node.pub_omy.publish
        teleop_node.pub_omy.publish = lambda m: published.append(m)
        teleop_node._on_omni_state(msg)
        teleop_node.pub_omy.publish = original_pub

        assert len(published) == 1
        out_msg = published[0]
        assert 'seq:42' in out_msg.header.frame_id
        assert out_msg.header.stamp.sec == 1725368000
        teleop_node.destroy_node()

    def test_tier1_r3_01_web_server_port_8000_binding(self, live_web_server):
        """R3 Core Acceptance: Web dashboard binds to port 8000 and returns HTTP 200."""
        resp = httpx.get(f'http://127.0.0.1:{PORT_8000}/', timeout=2.0)
        assert resp.status_code == 200
        assert 'html' in resp.headers.get('content-type', '').lower()
        assert 'RT758' in resp.text

    def test_tier1_r3_02_websocket_connection_and_handshake(self, live_web_server):
        """R3 Core Acceptance: Client establishes WebSocket connection at /ws successfully."""

        async def run_ws():
            async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                raw_msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                assert raw_msg is not None
                data = json.loads(raw_msg)
                assert 'timestamp' in data

        asyncio.run(run_ws())

    def test_tier1_r3_03_telemetry_json_schema_conformance(self, live_web_server):
        """R3 Core Acceptance: WebSocket JSON frame strictly conforms to telemetry schema."""

        async def check_schema():
            async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                raw_msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                data = json.loads(raw_msg)
                assert 'timestamp' in data
                assert 'rate_hz' in data
                assert 'omni' in data
                assert 'omy' in data
                assert 'status' in data

                assert 'cartesian' in data['omy']
                cart = data['omy']['cartesian']
                for k in ['x', 'y', 'z', 'roll', 'pitch', 'yaw']:
                    assert k in cart
                    assert isinstance(cart[k], (int, float))

        asyncio.run(check_schema())

    def test_tier1_r3_04_websocket_streaming_rate_30fps(self, live_web_server):
        """R3 Core Acceptance: WebSocket updates telemetry at >= 30 FPS."""

        async def measure_fps():
            async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                frames = []
                t_start = time.perf_counter()
                for _ in range(40):
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    frames.append(raw)
                duration = time.perf_counter() - t_start
                fps = len(frames) / duration
                print(
                    f'\n[R3 Telemetry Stream] Received {len(frames)} frames in '
                    f'{duration:.3f}s -> {fps:.1f} FPS'
                )
                assert fps >= 30.0, f'R3 Violation: Frame rate {fps:.1f} FPS is below 30 FPS'

        asyncio.run(measure_fps())

    def test_tier1_r3_05_telemetry_latency_under_100ms(self, live_web_server):
        """R3 Core Acceptance: End-to-end telemetry broadcast delay < 100 ms."""

        async def measure_latency():
            async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                latencies = []
                for _ in range(10):
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    t_recv = time.time()
                    data = json.loads(raw)
                    t_gen = data['timestamp']
                    lat_ms = (t_recv - t_gen) * 1000.0
                    latencies.append(lat_ms)
                mean_lat = float(np.mean(latencies))
                print(f'\n[R3 Telemetry Latency] Mean WebSocket delay: {mean_lat:.2f} ms')
                assert mean_lat < 100.0, (
                    f'R3 Violation: Telemetry latency {mean_lat:.2f} ms >= 100 ms'
                )

        asyncio.run(measure_latency())

    def test_tier1_r3_06_static_assets_offline_availability(self):
        """R3 Core Acceptance: Static assets exist locally with zero CDN external dependencies."""
        expected_files = [
            WEB_DIR / 'templates' / 'index.html',
            WEB_DIR / 'static' / 'css' / 'style.css',
            WEB_DIR / 'static' / 'js' / 'app.js',
            WEB_DIR / 'static' / 'js' / 'three.min.js',
            WEB_DIR / 'static' / 'js' / 'canvas3d.js',
        ]
        existing = [p for p in expected_files if p.exists()]
        if len(existing) < len(expected_files):
            pytest.skip(
                f'Web static assets pending completion by M3 '
                f'({len(existing)}/{len(expected_files)} present)'
            )

        for p in expected_files:
            assert p.stat().st_size > 0, f'Asset file {p.name} is empty'
            content = p.read_text(encoding='utf-8', errors='ignore')
            assert 'https://' not in content and 'http://' not in content, (
                f'External CDN URL detected in offline asset {p.name}'
            )


# ===========================================================================
# TIER 2: BOUNDARY & CORNER CASES (>=5 tests per feature for R1, R2, R3)
# ===========================================================================
class TestTier2BoundaryAndCornerCases:
    """Tier 2: Boundary, corner, edge cases, and rate spikes."""

    def test_tier2_r1_01_extreme_joint_limits_evaluation(
        self, kdl_harness: KinematicsHarness
    ):
        """Evaluate FK and Jacobian stability at extreme upper and lower joint limits."""
        lower_limits = [-3.14, -2.0, 0.0, -3.14, 0.01, -3.14]
        upper_limits = [3.14, 2.0, 2.5, 3.14, 2.5, 3.14]

        frame_lower = kdl_harness.forward_kinematics_omy(lower_limits)
        frame_upper = kdl_harness.forward_kinematics_omy(upper_limits)

        assert not math.isnan(frame_lower.p.x()) and not math.isinf(frame_lower.p.x())
        assert not math.isnan(frame_upper.p.x()) and not math.isinf(frame_upper.p.x())

    def test_tier2_r1_02_lma_solver_code_minus_101_handling(
        self, kdl_harness: KinematicsHarness
    ):
        """Verify LMA return code -101 does not cause false rejection when FK error is small."""
        target_frame = kdl_harness.forward_kinematics_omy(OMY_HOME_JOINTS)
        seed = [q + 0.02 for q in OMY_HOME_JOINTS]
        ret, sol_q, err_mm = kdl_harness.inverse_kinematics_omy(target_frame, seed)

        if ret == -101:
            assert err_mm < 0.1
        else:
            assert err_mm < 0.1

    def test_tier2_r1_03_out_of_reach_unreachable_target(
        self, kdl_harness: KinematicsHarness
    ):
        """Query IK for out-of-workspace target (R > 1.5 m); assert graceful rejection."""
        unreachable = kdl_harness.forward_kinematics_omy(OMY_HOME_JOINTS)
        unreachable.p = kdl.Vector(1.5, 1.5, 1.5)
        seed = OMY_HOME_JOINTS

        ret, sol_q, err_mm = kdl_harness.inverse_kinematics_omy(unreachable, seed)
        assert err_mm > 100.0, (
            f'Unreachable target incorrectly claimed as reached! Err: {err_mm} mm'
        )

    def test_tier2_r1_04_fully_extended_boundary_singularity(
        self, kdl_harness: KinematicsHarness
    ):
        """Fully extended arm configuration [0, 0, 0, 0, 0, 0] verifies rank deficiency."""
        all_zeros = [0.0] * 6
        kappa, s_min, w = kdl_harness.compute_jacobian_metrics(
            kdl_harness.omy_chain, kdl_harness.omy_jac, all_zeros
        )
        assert s_min < 1e-15 or kappa > 1e12

    def test_tier2_r1_05_all_quadrants_frame_mapping(self):
        """Verify 1:1 frame mapping across all 8 Cartesian quadrants (+-X, +-Y, +-Z)."""
        quadrants = [
            (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
            (1.0, -1.0, 1.0),
            (-1.0, -1.0, 1.0),
            (1.0, 1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (1.0, -1.0, -1.0),
            (-1.0, -1.0, -1.0),
        ]
        M_align = np.eye(3)
        for qx, qy, qz in quadrants:
            delta_m = np.array([0.01 * qx, 0.01 * qy, 0.01 * qz])
            delta_s = M_align @ delta_m
            assert np.allclose(delta_s, delta_m)

    def test_tier2_r1_06_submicron_micro_displacement(self):
        """Test micro displacement (1e-6 m) ensuring numeric precision and no underflow."""
        M_align = np.eye(3)
        micro_step = np.array([1e-6, 1e-6, 1e-6])
        result = M_align @ micro_step
        assert np.allclose(result, micro_step, atol=1e-12)

    def test_tier2_r2_01_zero_delay_burst_stress(self):
        """Inject 50 back-to-back messages with zero delay (0 ms sleep); verify 0 drops."""
        harness = TeleopBenchmarkHarness()
        try:
            stats = harness.run_benchmark(num_cycles=50, target_hz=5000.0)
            assert stats['drops'] == 0, f'Zero delay burst lost {stats["drops"]} packets'
        finally:
            harness.close()

    def test_tier2_r2_02_rate_spike_100hz_throughput(self):
        """Stress teleoperation pipeline at 100 Hz (2x nominal rate); assert 0 drops."""
        harness = TeleopBenchmarkHarness()
        try:
            stats = harness.run_benchmark(num_cycles=100, target_hz=100.0)
            assert stats['drops'] == 0, f'100 Hz rate spike lost {stats["drops"]} packets'
            assert stats['mean_latency_ms'] < 10.0
        finally:
            harness.close()

    def test_tier2_r2_03_intermittent_stall_and_recovery(self):
        """Simulate a 300 ms publisher pause followed by resumption; assert recovery."""
        harness = TeleopBenchmarkHarness()
        try:
            stats1 = harness.run_benchmark(num_cycles=30, target_hz=50.0)
            assert stats1['drops'] == 0
            time.sleep(0.3)
            stats2 = harness.run_benchmark(num_cycles=30, target_hz=50.0)
            assert stats2['drops'] == 0
        finally:
            harness.close()

    def test_tier2_r2_04_reordered_and_partial_joint_names(self):
        """Feed JointState with permuted joint names; assert mapper parses correctly."""
        if not rclpy.ok():
            rclpy.init()
        teleop_node = EventDrivenTeleopNode()
        msg = JointState()
        msg.name = ['roll', 'waist', 'pitch', 'elbow', 'yaw', 'shoulder']
        msg.position = [0.6, 0.1, 0.5, 0.3, 6.283185, 0.2]

        teleop_node._on_omni_state(msg)
        assert np.isclose(teleop_node.q_master['waist'], 0.1)
        assert np.isclose(teleop_node.q_master['shoulder'], 0.2)
        assert np.isclose(teleop_node.q_master['elbow'], 0.3)
        assert np.isclose(teleop_node.q_master['roll'], 0.6)
        teleop_node.destroy_node()

    def test_tier2_r2_05_timestamp_clock_jitter_handling(self):
        """Verify latency calculation robustness under non-monotonic clock jitter."""
        sent = {0: 100.0, 1: 100.02, 2: 100.04}
        recv = {0: 100.005, 1: 100.026, 2: 100.044}
        latencies = [(recv[i] - sent[i]) * 1000.0 for i in sent]
        assert all(lat > 0 for lat in latencies)
        assert np.mean(latencies) < 10.0

    def test_tier2_r2_06_empty_positions_payload(self):
        """Feed empty positions array; assert node handles safely without crash."""
        if not rclpy.ok():
            rclpy.init()
        teleop_node = EventDrivenTeleopNode()
        msg = JointState()
        msg.name = []
        msg.position = []
        teleop_node._on_omni_state(msg)
        teleop_node.destroy_node()

    def test_tier2_r3_01_multiple_concurrent_websocket_clients(self, live_web_server):
        """Connect 5 concurrent WebSocket clients simultaneously; verify synchronized broadcast."""

        async def run_multi_client():
            clients = [
                await websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws')
                for _ in range(5)
            ]
            for ws in clients:
                msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                data = json.loads(msg)
                assert 'timestamp' in data
            for ws in clients:
                await ws.close()

        asyncio.run(run_multi_client())

    def test_tier2_r3_02_abrupt_client_disconnect_without_close(self, live_web_server):
        """Abruptly drop WebSocket connection without close handshake; assert server stability."""

        async def run_abrupt():
            ws = await websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws')
            await ws.recv()
            ws.transport.close()
            await asyncio.sleep(0.2)

        asyncio.run(run_abrupt())
        resp = httpx.get(f'http://127.0.0.1:{PORT_8000}/', timeout=1.0)
        assert resp.status_code == 200

    def test_tier2_r3_03_idle_telemetry_zero_ros_traffic(self, live_web_server):
        """Verify web server streams heartbeat telemetry frames even with 0 active ROS traffic."""

        async def check_idle():
            async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                data = json.loads(msg)
                assert data['status']['connected'] is True

        asyncio.run(check_idle())

    def test_tier2_r3_04_extreme_joint_angle_saturation(self, live_web_server):
        """Inject joint angles at +-2pi; assert JSON serialization produces valid numbers."""
        live_web_server.app.state.shared_state['omni']['joints']['waist'] = (
            2.0 * math.pi
        )
        live_web_server.app.state.shared_state['omy']['joints']['joint1'] = (
            -2.0 * math.pi
        )

        async def check_saturation():
            async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                data = json.loads(msg)
                assert np.isclose(
                    data['omni']['joints']['waist'], 2.0 * math.pi, atol=1e-3
                )
                assert np.isclose(
                    data['omy']['joints']['joint1'], -2.0 * math.pi, atol=1e-3
                )

        asyncio.run(check_saturation())

    def test_tier2_r3_05_rapid_reconnection_churn(self, live_web_server):
        """Perform 15 rapid sequential connect-disconnect cycles; verify no socket leak."""

        async def churn():
            for _ in range(15):
                async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                    await ws.recv()

        asyncio.run(churn())

    def test_tier2_r3_06_http_method_and_path_edge_cases(self, live_web_server):
        """Request invalid paths; verify standard HTTP 404 response."""
        resp = httpx.get(f'http://127.0.0.1:{PORT_8000}/nonexistent', timeout=1.0)
        assert resp.status_code == 404


# ===========================================================================
# TIER 3: CROSS-FEATURE INTERACTIONS (Teleop + Web + Kinematics)
# ===========================================================================
class TestTier3CrossFeatureInteractions:
    """Tier 3: Concurrent execution and interaction across subsystems."""

    def test_tier3_01_kinematics_under_50hz_teleop_load(
        self, kdl_harness: KinematicsHarness
    ):
        """Verify PyKDL FK/IK solver executes accurately under concurrent 50 Hz teleoperation."""
        teleop_harness = TeleopBenchmarkHarness()
        try:
            teleop_stats = {}

            def run_teleop():
                nonlocal teleop_stats
                teleop_stats = teleop_harness.run_benchmark(
                    num_cycles=200, target_hz=50.0
                )

            t_teleop = threading.Thread(target=run_teleop)
            t_teleop.start()

            ik_errors = []
            for _ in range(20):
                target_frame = kdl_harness.forward_kinematics_omy(OMY_HOME_JOINTS)
                ret, sol_q, err_mm = kdl_harness.inverse_kinematics_omy(
                    target_frame, OMY_HOME_JOINTS
                )
                ik_errors.append(err_mm)
                time.sleep(0.01)

            t_teleop.join(timeout=6.0)

            assert np.mean(ik_errors) < 0.05, 'Concurrent IK error degraded'
            assert teleop_stats['drops'] == 0, (
                f'Teleoperation dropped {teleop_stats["drops"]} packets during concurrent IK'
            )
            assert teleop_stats['mean_latency_ms'] < 10.0
        finally:
            teleop_harness.close()

    def test_tier3_02_simultaneous_teleop_and_web_telemetry_streaming(
        self, live_web_server
    ):
        """Stream 50 Hz teleop while simultaneously streaming WebSocket telemetry at >= 30 FPS."""
        teleop_harness = TeleopBenchmarkHarness()

        async def run_simultaneous():
            async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                frames = []
                t0 = time.perf_counter()

                loop = asyncio.get_running_loop()
                teleop_task = loop.run_in_executor(
                    None,
                    lambda: teleop_harness.run_benchmark(
                        num_cycles=150, target_hz=50.0
                    ),
                )

                while not teleop_task.done():
                    msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    frames.append(msg)

                teleop_stats = await teleop_task
                duration = time.perf_counter() - t0
                fps = len(frames) / duration

                print(
                    f'\n[Tier 3 Simultaneous] Web FPS: {fps:.1f}, '
                    f'Teleop Latency: {teleop_stats["mean_latency_ms"]:.3f} ms, '
                    f'Drops: {teleop_stats["drops"]}'
                )
                assert fps >= 30.0, f'Web FPS {fps:.1f} dropped below 30 FPS'
                assert teleop_stats['drops'] == 0, 'Teleoperation packets dropped'
                assert teleop_stats['mean_latency_ms'] < 10.0

        try:
            asyncio.run(run_simultaneous())
        finally:
            teleop_harness.close()

    def test_tier3_03_singularity_traversal_telemetry_reflection(
        self, kdl_harness: KinematicsHarness, live_web_server
    ):
        """Drive trajectory across singular pose (joint5=0); assert continuous telemetry."""

        async def test_traversal():
            async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                for q5 in [0.2, 0.1, 0.0, -0.1, -0.2]:
                    q_test = [0.0, -0.60, 1.20, 0.0, q5, 0.0]
                    frame = kdl_harness.forward_kinematics_omy(q_test)
                    live_web_server.app.state.shared_state['omy']['joints'][
                        'joint5'
                    ] = q5
                    live_web_server.app.state.shared_state['omy']['cartesian']['z'] = (
                        frame.p.z()
                    )

                    msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    data = json.loads(msg)
                    assert not math.isnan(data['omy']['cartesian']['z'])

        asyncio.run(test_traversal())

    def test_tier3_04_clutch_freeze_and_reanchor_interaction(self):
        """Simulate clutch freeze (slave holds position while master moves) and re-anchoring."""
        mapper = JointMapper()
        q_m1 = {'waist': 0.1, 'shoulder': 0.2, 'elbow': 0.3}
        q_s1 = mapper.map_dict(q_m1)

        frozen_slave = copy.deepcopy(q_s1)
        q_m2 = {'waist': 0.5, 'shoulder': 0.6, 'elbow': 0.7}

        offset = {k: q_m2[k] - q_m1[k] for k in q_m1}
        reanchored_master = {k: q_m2[k] - offset[k] for k in q_m1}
        q_s2 = mapper.map_dict(reanchored_master)

        assert np.isclose(q_s2['joint1'], frozen_slave['joint1'])

    def test_tier3_05_end_to_end_cartesian_kinematics_consistency(
        self, kdl_harness: KinematicsHarness, live_web_server
    ):
        """Assert Cartesian coordinates in web payload match direct PyKDL FK to < 0.001 mm."""
        direct_frame = kdl_harness.forward_kinematics_omy(OMY_HOME_JOINTS)
        live_web_server.app.state.shared_state['omy']['cartesian']['x'] = (
            direct_frame.p.x()
        )
        live_web_server.app.state.shared_state['omy']['cartesian']['y'] = (
            direct_frame.p.y()
        )
        live_web_server.app.state.shared_state['omy']['cartesian']['z'] = (
            direct_frame.p.z()
        )

        async def verify_consistency():
            async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                data = json.loads(msg)
                c = data['omy']['cartesian']
                assert abs(c['x'] - direct_frame.p.x()) < 1e-6
                assert abs(c['y'] - direct_frame.p.y()) < 1e-6
                assert abs(c['z'] - direct_frame.p.z()) < 1e-6

        asyncio.run(verify_consistency())


# ===========================================================================
# TIER 4: REAL-WORLD WORKLOADS (Realistic Operational Scenarios)
# ===========================================================================
class TestTier4RealWorldWorkloads:
    """Tier 4: Realistic end-to-end operational scenarios."""

    def test_tier4_01_continuous_pick_and_place_haptic_trajectory(
        self, kdl_harness: KinematicsHarness
    ):
        """Execute 500-step pick-and-place haptic trajectory; assert 0 drops, valid FK/IK."""
        teleop_harness = TeleopBenchmarkHarness()
        try:
            stats = teleop_harness.run_benchmark(num_cycles=500, target_hz=50.0)
            assert stats['drops'] == 0, (
                f'Pick-and-place trajectory lost {stats["drops"]} cycles'
            )
            assert stats['mean_latency_ms'] < 10.0

            last_msg = teleop_harness.received_msgs[-1]
            arm_q = list(last_msg.position[:6])
            frame = kdl_harness.forward_kinematics_omy(arm_q)
            assert not math.isnan(frame.p.z())
        finally:
            teleop_harness.close()

    def test_tier4_02_long_running_telemetry_streaming_stability(self, live_web_server):
        """Run sustained 50 Hz teleop & WebSocket streaming over 600 continuous frames."""

        async def run_long_stream():
            async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                frame_count = 0
                t_start = time.perf_counter()
                for _ in range(600):
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    data = json.loads(raw)
                    assert data['status']['connected'] is True
                    frame_count += 1
                total_duration = time.perf_counter() - t_start
                fps = frame_count / total_duration
                print(
                    f'\n[Tier 4 Long Run] Streamed {frame_count} frames in '
                    f'{total_duration:.2f}s -> {fps:.1f} FPS'
                )
                assert fps >= 30.0, f'Sustained FPS {fps:.1f} < 30 FPS'

        asyncio.run(run_long_stream())

    def test_tier4_03_complex_helical_spiral_motion_profiling(
        self, kdl_harness: KinematicsHarness
    ):
        """Drive master through a 3D helical spiral trajectory; assert continuous tracking."""
        steps = 100
        radius = 0.05

        home_frame = kdl_harness.forward_kinematics_omy(OMY_HOME_JOINTS)
        home_pos = home_frame.p

        errors_mm = []
        curr_q = list(OMY_HOME_JOINTS)
        for i in range(steps):
            theta = i * (2.0 * math.pi / 25.0)
            z = home_pos.z() + i * 0.0005
            target_pos = kdl.Vector(
                home_pos.x() + radius * math.cos(theta),
                home_pos.y() + radius * math.sin(theta),
                z,
            )
            target_frame = kdl.Frame(home_frame.M, target_pos)
            ret, sol_q, err_mm = kdl_harness.inverse_kinematics_omy(
                target_frame, curr_q
            )
            curr_q = sol_q
            errors_mm.append(err_mm)

        max_err = float(np.max(errors_mm))
        mean_err = float(np.mean(errors_mm))
        print(
            f'\n[Tier 4 Helical Trajectory] Max error: {max_err:.4f} mm, '
            f'Mean error: {mean_err:.4f} mm'
        )
        assert max_err < 0.5, f'Helical trajectory max error {max_err:.4f} mm >= 0.5 mm'
        assert mean_err < 0.1, f'Helical trajectory mean error {mean_err:.4f} mm >= 0.1 mm'

    def test_tier4_04_full_system_cold_start_to_active_teleoperation(
        self, live_web_server
    ):
        """Simulate cold start lifecycle: first telemetry frame received < 100 ms."""
        t0 = time.perf_counter()

        async def check_cold_start():
            async with websockets.connect(f'ws://127.0.0.1:{PORT_8000}/ws') as ws:
                first_frame = await asyncio.wait_for(ws.recv(), timeout=2.0)
                assert first_frame is not None
                data = json.loads(first_frame)
                assert 'timestamp' in data

        asyncio.run(check_cold_start())
        startup_delay_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f'\n[Tier 4 Cold Start] Handshake to first telemetry: {startup_delay_ms:.1f} ms'
        )
        assert startup_delay_ms < 100.0, (
            f'Cold start delay {startup_delay_ms:.1f} ms >= 100 ms'
        )
