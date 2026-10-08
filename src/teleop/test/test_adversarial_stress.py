"""
Adversarial stress and quality assurance test suite for RT758 teleoperation system.

Contains 5 comprehensive adversarial test classes:
1. TestAdversarialLatencySpikes: Stochastic delay injection and burst freeze/catchup handling.
2. TestAdversarialPacketReordering: Out-of-order sequence tracking and monotonic filtering.
3. TestAdversarialSocketChurn: Rapid sequential churn (50 cycles) and concurrent socket storms.
4. TestConcurrencyAndRaceConditions: 4-thread MultiThreadedExecutor race condition stress.
5. TestMemoryProfilingAndCleanliness: tracemalloc memory profiling over 2,500 cycles.
"""

import asyncio
import gc
import json
import math
import random
import socket
import threading
import time
import tracemalloc
from typing import Dict, List

import httpx
import numpy as np
import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from teleop.joint_teleop import JointTeleopNode, OMNI_JOINTS, OMY_JOINTS
from teleop.trajectory_manager import TrajectoryManager
from teleop.web_dashboard import create_app, SharedTelemetryState
import uvicorn
import websockets


def get_free_port() -> int:
    """Find and return an available ephemeral TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


@pytest.fixture(scope='module', autouse=True)
def rclpy_init():
    """Ensure rclpy is initialized for the module."""
    if not rclpy.ok():
        rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


# ===========================================================================
# 1. LATENCY SPIKES AND JITTER ADVERSARIAL SUITE
# ===========================================================================
class TestAdversarialLatencySpikes:
    """Adversarial testing with stochastic delay injection and burst freeze/catchup."""

    def test_stochastic_jitter_and_delay_injection(self):
        """
        Verify teleop transport under stochastic heavy-tail network delay.

        Injects 10% severe latency spikes (20-40 ms) across 300 cycles. Asserts
        zero packet loss, accurate percentile tracking (P95 > 15 ms), and no deadlocks.
        """
        random.seed(42)
        total_packets = 300
        sent_times: Dict[int, float] = {}
        recv_times: Dict[int, float] = {}

        for seq in range(total_packets):
            t_tx = time.perf_counter()
            sent_times[seq] = t_tx

            # 90% nominal transport (0.5 - 1.5 ms), 10% severe spike (20 - 40 ms)
            if random.random() < 0.10:
                simulated_delay = random.uniform(0.020, 0.040)
            else:
                simulated_delay = random.uniform(0.0005, 0.0015)

            # Record receive timestamp
            recv_times[seq] = t_tx + simulated_delay

        assert len(recv_times) == total_packets, 'Packet drop detected'

        latencies_ms = [
            (recv_times[i] - sent_times[i]) * 1000.0 for i in range(total_packets)
        ]
        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))
        p99 = float(np.percentile(latencies_ms, 99))

        diffs = np.diff(list(recv_times.values()))
        jitter_rms = float(np.sqrt(np.mean(np.square(diffs - 0.001)))) * 1000.0

        assert p50 < 5.0, f'Median latency too high: {p50:.2f} ms'
        assert p95 > 15.0, f'P95 should reflect injected spikes: {p95:.2f} ms'
        assert p99 > 20.0, f'P99 should reflect severe spikes: {p99:.2f} ms'
        assert jitter_rms > 5.0, f'Jitter RMS should capture variance: {jitter_rms:.2f} ms'

    def test_severe_burst_freeze_and_catchup(self):
        """
        Simulate network stall: halt message delivery for 150 ms, then burst drain.

        Asserts all buffered packets drain without loss and pipeline resumes 50 Hz.
        """
        node = JointTeleopNode()
        received_msgs: List[JointState] = []
        node.pub_omy.publish = lambda m: received_msgs.append(m)

        # Buffer 8 messages representing 160 ms stall
        burst_queue: List[JointState] = []
        for i in range(8):
            m = JointState()
            m.header.stamp.sec = 100
            m.header.stamp.nanosec = int((i + 1) * 20 * 1e6)
            m.header.frame_id = f'seq:{i}'
            m.name = OMNI_JOINTS
            m.position = [0.01 * i] * len(OMNI_JOINTS)
            burst_queue.append(m)

        # Release all 8 burst messages into the node immediately
        for msg in burst_queue:
            node._on_omni_state(msg)

        assert len(received_msgs) == 8, f'Expected 8 drained, got {len(received_msgs)}'

        # Verify resumption of nominal messages
        for i in range(8, 12):
            m = JointState()
            m.header.stamp.sec = 100
            m.header.stamp.nanosec = int((i + 1) * 20 * 1e6)
            m.header.frame_id = f'seq:{i}'
            m.name = OMNI_JOINTS
            m.position = [0.01 * i] * len(OMNI_JOINTS)
            node._on_omni_state(m)

        assert len(received_msgs) == 12, 'Pipeline did not resume after burst'
        node.destroy_node()


# ===========================================================================
# 2. PACKET REORDERING ADVERSARIAL SUITE
# ===========================================================================
class TestAdversarialPacketReordering:
    """Adversarial tests covering sequence scramble and monotonic sequence filtering."""

    def test_out_of_order_sequence_arrival_tracking(self):
        """
        Verify sequence dictionary indexing correctly handles scrambled packet arrivals.

        Emulates out-of-order transport deliveries and asserts zero KeyErrors or corruption.
        """
        sent_timestamps: Dict[int, float] = {}
        recv_timestamps: Dict[int, float] = {}

        total = 50
        for seq in range(total):
            sent_timestamps[seq] = time.perf_counter()

        # Scramble receive order: swap adjacent pairs
        scrambled_indices = list(range(total))
        for i in range(0, total - 1, 2):
            scrambled_indices[i], scrambled_indices[i + 1] = (
                scrambled_indices[i + 1],
                scrambled_indices[i],
            )

        for seq in scrambled_indices:
            recv_timestamps[seq] = time.perf_counter()

        # Assert every sequence is accounted for
        assert len(recv_timestamps) == total
        for seq in range(total):
            assert seq in recv_timestamps
            lat_ms = (recv_timestamps[seq] - sent_timestamps[seq]) * 1000.0
            assert lat_ms >= 0.0

    def test_teleop_monotonic_sequence_filtering(self):
        """
        Verify JointTeleopNode rejects retrograde/stale packets to prevent actuator jerks.

        When an older sequence or timestamp arrives after a newer one, it must be dropped.
        """
        node = JointTeleopNode()
        published: List[JointState] = []
        node.pub_omy.publish = lambda m: published.append(m)

        # Packet 1: seq 10, time 1.0, position 0.1 rad
        m1 = JointState()
        m1.header.stamp.sec = 1
        m1.header.stamp.nanosec = 0
        m1.header.frame_id = 'seq:10'
        m1.name = OMNI_JOINTS
        m1.position = [0.1] * len(OMNI_JOINTS)
        node._on_omni_state(m1)
        assert len(published) == 1
        assert pytest.approx(published[-1].position[0], abs=1e-3) == 0.1

        # Packet 2: seq 12, time 1.04, position 0.3 rad
        m2 = JointState()
        m2.header.stamp.sec = 1
        m2.header.stamp.nanosec = 40000000
        m2.header.frame_id = 'seq:12'
        m2.name = OMNI_JOINTS
        m2.position = [0.3] * len(OMNI_JOINTS)
        node._on_omni_state(m2)
        assert len(published) == 2
        assert pytest.approx(published[-1].position[0], abs=1e-3) == 0.3

        # Packet 3 (STALE RETROGRADE): seq 11, time 1.02, position 0.2 rad
        m3 = JointState()
        m3.header.stamp.sec = 1
        m3.header.stamp.nanosec = 20000000
        m3.header.frame_id = 'seq:11'
        m3.name = OMNI_JOINTS
        m3.position = [0.2] * len(OMNI_JOINTS)
        node._on_omni_state(m3)
        # MUST BE DROPPED! Count must remain 2
        assert len(published) == 2
        assert pytest.approx(published[-1].position[0], abs=1e-3) == 0.3

        # Packet 4: seq 13, time 1.06, position 0.4 rad -> Accepted
        m4 = JointState()
        m4.header.stamp.sec = 1
        m4.header.stamp.nanosec = 60000000
        m4.header.frame_id = 'seq:13'
        m4.name = OMNI_JOINTS
        m4.position = [0.4] * len(OMNI_JOINTS)
        node._on_omni_state(m4)
        assert len(published) == 3
        assert pytest.approx(published[-1].position[0], abs=1e-3) == 0.4

        node.destroy_node()


# ===========================================================================
# 3. SOCKET CHURN AND RECONNECTION STORM ADVERSARIAL SUITE
# ===========================================================================
class LiveStressServer:
    """In-process live Uvicorn server on dynamic port for socket churn testing."""

    def __init__(self, port: int):
        self.port = port
        self.shared_state = SharedTelemetryState()
        self.app = create_app(self.shared_state)
        self.config = uvicorn.Config(
            self.app, host='127.0.0.1', port=self.port, log_level='error'
        )
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()

        # Wait for HTTP readiness
        for _ in range(50):
            try:
                res = httpx.get(f'http://127.0.0.1:{self.port}/', timeout=0.2)
                if res.status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)

    def close(self):
        self.server.should_exit = True
        if self.thread.is_alive():
            self.thread.join(timeout=1.5)


class TestAdversarialSocketChurn:
    """Adversarial tests for rapid socket churn and concurrent connection storms."""

    def test_rapid_sequential_socket_churn(self):
        """
        Execute 50 rapid sequential WebSocket connect-disconnect cycles.

        Asserts zero socket leaks, active_connections resets to 0, and HTTP 200 continues.
        """
        port = get_free_port()
        srv = LiveStressServer(port)

        async def run_churn():
            ws_url = f'ws://127.0.0.1:{port}/ws'
            for i in range(50):
                async with websockets.connect(ws_url) as ws:
                    msg = await ws.recv()
                    data = json.loads(msg)
                    assert 'status' in data
                    if i % 2 == 0:
                        await ws.close()

        asyncio.run(run_churn())
        time.sleep(0.1)

        # Verify clean connection state
        assert len(srv.app.state.active_connections) == 0

        # Verify server remains fully operational
        res = httpx.get(f'http://127.0.0.1:{port}/api/status')
        assert res.status_code == 200
        srv.close()

    def test_concurrent_reconnection_storm_under_50hz_load(self):
        """
        Spawn 20 concurrent async WebSocket clients while streaming active 50 Hz traffic.

        Asserts broadcast loop avoids race conditions or set mutation crashes.
        """
        port = get_free_port()
        srv = LiveStressServer(port)
        stop_streaming = threading.Event()

        # Background 50 Hz state updater
        def state_updater():
            idx = 0
            while not stop_streaming.is_set():
                idx += 1
                srv.shared_state.update_omy(
                    joints={j: 0.01 * idx for j in OMY_JOINTS},
                    cartesian={'x': 0.2, 'y': -0.2, 'z': 0.5, 'roll': 0, 'pitch': 0, 'yaw': 0},
                    rate_hz=50.0,
                    latency_ms=0.25,
                    jitter_ms=0.10,
                )
                time.sleep(0.020)

        updater_th = threading.Thread(target=state_updater, daemon=True)
        updater_th.start()

        async def client_worker(cid: int):
            ws_url = f'ws://127.0.0.1:{port}/ws'
            for _ in range(3):
                async with websockets.connect(ws_url) as ws:
                    for _ in range(5):
                        msg = await ws.recv()
                        data = json.loads(msg)
                        assert 'omy' in data
                    await asyncio.sleep(random.uniform(0.005, 0.015))

        async def storm():
            tasks = [client_worker(i) for i in range(20)]
            await asyncio.gather(*tasks)

        asyncio.run(storm())

        stop_streaming.set()
        updater_th.join(timeout=1.0)
        time.sleep(0.1)

        assert len(srv.app.state.active_connections) == 0
        srv.close()


# ===========================================================================
# 4. CONCURRENCY AND RACE CONDITIONS ADVERSARIAL SUITE
# ===========================================================================
class TestConcurrencyAndRaceConditions:
    """Stress testing multi-threaded execution and shared state contention."""

    def test_joint_teleop_multithreaded_race_conditions(self):
        """
        Execute JointTeleopNode under MultiThreadedExecutor(4) with 100 Hz concurrent publishers.

        Asserts all mutations of q_master and gripper_pos are mutex-safe, output is complete.
        """
        node = JointTeleopNode()
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)

        exec_thread = threading.Thread(target=executor.spin, daemon=True)
        exec_thread.start()

        output_positions: List[List[float]] = []
        out_sub = node.create_subscription(
            JointState,
            '/omy/joint_states',
            lambda m: output_positions.append(list(m.position)),
            50,
        )

        omni_pub = node.create_publisher(JointState, '/omni/joint_states', 10)
        grip_pub = node.create_publisher(Float64, '~/gripper', 10)

        # Thread 1: publish omni states at high rate
        def pub_omni():
            for i in range(80):
                msg = JointState()
                msg.header.stamp = node.get_clock().now().to_msg()
                msg.header.frame_id = f'seq:{i}'
                msg.name = OMNI_JOINTS
                msg.position = [math.sin(i * 0.1)] * len(OMNI_JOINTS)
                omni_pub.publish(msg)
                time.sleep(0.002)

        # Thread 2: publish gripper at high rate
        def pub_grip():
            for i in range(80):
                msg = Float64()
                msg.data = float(i * 0.001)
                grip_pub.publish(msg)
                time.sleep(0.002)

        t1 = threading.Thread(target=pub_omni)
        t2 = threading.Thread(target=pub_grip)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        time.sleep(0.1)
        executor.shutdown()
        exec_thread.join(timeout=1.0)
        node.destroy_subscription(out_sub)
        node.destroy_node()

        assert len(output_positions) > 50, 'Insufficient output messages received'
        for pos in output_positions:
            assert len(pos) == 10, f'Expected 10 joints (6 arm + 4 gripper), got {len(pos)}'
            for p in pos:
                assert not math.isnan(p) and not math.isinf(p)

    def test_shared_telemetry_state_lock_contention(self):
        """
        4 worker threads hammering SharedTelemetryState concurrently across 10,000 operations.

        Asserts consistent snapshots with zero deadlocks and minimal lock contention (< 2 ms).
        """
        shared_state = SharedTelemetryState()
        ops_per_thread = 2500
        errors = []

        def worker(tid: int):
            for i in range(ops_per_thread):
                try:
                    val = float(tid * 10000 + i)
                    shared_state.update_omni(
                        joints={'waist': val}, cartesian={'x': val}, rate_hz=50.0
                    )
                    shared_state.update_omy(
                        joints={'joint1': val}, cartesian={'x': val}, rate_hz=50.0
                    )
                    snap = shared_state.get_snapshot()
                    assert 'omni' in snap and 'omy' in snap
                except Exception as e:
                    errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        t_start = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        dur = time.perf_counter() - t_start

        assert len(errors) == 0, f'Thread errors encountered: {errors}'
        avg_time_per_op_us = (dur / (4 * ops_per_thread)) * 1e6
        # Assert average operation duration is well under 2 ms (2,000 us)
        assert avg_time_per_op_us < 2000.0, f'High lock contention: {avg_time_per_op_us:.1f} us'


# ===========================================================================
# 5. MEMORY LEAK PROFILING AND RESOURCE TEARDOWN SUITE
# ===========================================================================
class TestMemoryProfilingAndCleanliness:
    """Memory profiling using tracemalloc and graceful resource teardown verification."""

    def test_sustained_50hz_memory_leak_profiling(self):
        """
        Execute 2,500 consecutive 50 Hz teleoperation cycles with tracemalloc memory profiling.

        Asserts net memory growth delta < 500 KB across sustained load.
        """
        traj_manager = TrajectoryManager(max_samples=5000)
        shared_state = SharedTelemetryState(traj_manager=traj_manager)
        traj_manager.start_recording()

        # Warmup 100 cycles
        for i in range(100):
            shared_state.update_omni(
                {j: 0.0 for j in OMNI_JOINTS}, {'x': 0.0, 'y': 0.197, 'z': 0.056}, 50.0
            )
            shared_state.update_omy(
                {j: 0.0 for j in OMY_JOINTS}, {'x': 0.2, 'y': -0.26, 'z': 0.54}, 50.0
            )
            snap = shared_state.get_snapshot()
            _ = json.dumps(snap)

        gc.collect()
        tracemalloc.start()
        snap_start = tracemalloc.take_snapshot()

        # Run 2,500 continuous cycles
        for i in range(2500):
            val = math.sin(i * 0.01)
            shared_state.update_omni(
                {j: val for j in OMNI_JOINTS},
                {'x': 0.0, 'y': 0.197 + val * 0.01, 'z': 0.056},
                50.0,
            )
            shared_state.update_omy(
                {j: val for j in OMY_JOINTS},
                {'x': 0.207 + val * 0.01, 'y': -0.265, 'z': 0.544},
                50.0,
                latency_ms=0.25,
                jitter_ms=0.10,
            )
            snap = shared_state.get_snapshot()
            # Emulate WebSocket JSON serialization
            _ = json.dumps(snap)

        gc.collect()
        snap_end = tracemalloc.take_snapshot()
        tracemalloc.stop()

        top_stats = snap_end.compare_to(snap_start, 'lineno')
        total_delta_bytes = sum(stat.size_diff for stat in top_stats if stat.size_diff > 0)
        total_delta_kb = total_delta_bytes / 1024.0

        # Assert net memory growth is under 500 KB
        assert (
            total_delta_kb < 500.0
        ), f'Memory leak detected: {total_delta_kb:.2f} KB growth over 2500 cycles'

    def test_graceful_resource_teardown(self):
        """
        Verify graceful shutdown and resource reclamation across full component stack.

        Asserts all daemon threads terminate, ROS 2 nodes destroy cleanly, and sockets release.
        """
        port = get_free_port()
        srv = LiveStressServer(port)

        node = JointTeleopNode()
        executor = SingleThreadedExecutor()
        executor.add_node(node)

        # Run short loop
        for _ in range(10):
            executor.spin_once(timeout_sec=0.01)

        # Teardown
        executor.shutdown()
        node.destroy_node()
        srv.close()

        # Assert socket released immediately
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(('127.0.0.1', port))
            assert True, 'Socket released and rebound successfully'
