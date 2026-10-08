#!/usr/bin/env python3
"""
latency_benchmark.py - Real-Time Teleoperation Latency & Jitter Benchmark.
Measures end-to-end communication latency and jitter across 500+ cycles at 50 Hz.
"""

import argparse
import json
import math
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState

from teleop.joint_teleop import JointTeleopNode, OMNI_JOINTS, OMY_JOINTS


class LatencyBenchmarkNode(Node):
    """Benchmark probe publishing test trajectories and measuring round-trip latency."""

    def __init__(self):
        super().__init__('latency_benchmark_probe')
        self.pub_omni = self.create_publisher(JointState, '/omni/joint_states', 10)
        self.sub_omy = self.create_subscription(JointState, '/omy/joint_states', self._on_omy_msg, 10)

        self.sent_timestamps: Dict[int, float] = {}
        self.recv_timestamps: Dict[int, float] = {}
        self.arrival_times: List[float] = []
        self._lock = threading.Lock()

    def _on_omy_msg(self, msg: JointState):
        t_rx = time.perf_counter()
        with self._lock:
            self.arrival_times.append(t_rx)
            if msg.header.frame_id.startswith('seq:'):
                try:
                    seq = int(msg.header.frame_id.split(':')[1])
                    if seq not in self.recv_timestamps:
                        self.recv_timestamps[seq] = t_rx
                except (ValueError, IndexError):
                    pass


class StandaloneTeleopHarness:
    """Manages an in-process teleoperation node and probe executor for deterministic testing."""

    def __init__(self, publish_rate: float = 50.0):
        self.executor = SingleThreadedExecutor()
        self.teleop_node = JointTeleopNode()
        self.probe_node = LatencyBenchmarkNode()
        self.executor.add_node(self.teleop_node)
        self.executor.add_node(self.probe_node)

        self.stop_event = threading.Event()
        self.spin_thread = threading.Thread(target=self._spin_worker, daemon=True)
        self.spin_thread.start()

    def _spin_worker(self):
        while not self.stop_event.is_set():
            self.executor.spin_once(timeout_sec=0.001)

    def run_benchmark(self, cycles: int = 500, rate_hz: float = 50.0) -> Dict[str, Any]:
        period = 1.0 / rate_hz
        probe = self.probe_node

        for seq in range(cycles):
            t_tx = time.perf_counter()
            with probe._lock:
                probe.sent_timestamps[seq] = t_tx

            msg = JointState()
            msg.header.stamp = probe.get_clock().now().to_msg()
            msg.header.frame_id = f'seq:{seq}'
            msg.name = OMNI_JOINTS
            msg.position = [
                0.15 * math.sin(seq * 0.04),
                0.35 + 0.08 * math.cos(seq * 0.04),
                0.35 - 0.08 * math.sin(seq * 0.04),
                6.283185,
                0.10 * math.cos(seq * 0.04),
                0.0,
            ]
            probe.pub_omni.publish(msg)

            target_next = t_tx + period
            while time.perf_counter() < target_next:
                time.sleep(0.0002)

        # Wait for inflight messages
        timeout = time.perf_counter() + 2.0
        while time.perf_counter() < timeout:
            with probe._lock:
                if len(probe.recv_timestamps) >= cycles:
                    break
            time.sleep(0.01)

        latencies_ms: List[float] = []
        with probe._lock:
            for seq in range(cycles):
                if seq in probe.sent_timestamps and seq in probe.recv_timestamps:
                    lat = (probe.recv_timestamps[seq] - probe.sent_timestamps[seq]) * 1000.0
                    latencies_ms.append(lat)

            received = len(probe.recv_timestamps)
            arrivals = list(probe.arrival_times)

        drops = cycles - received
        delivery_rate = (received / cycles) * 100.0 if cycles > 0 else 0.0

        mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 999.0
        std_lat = float(np.std(latencies_ms)) if latencies_ms else 0.0
        min_lat = float(np.min(latencies_ms)) if latencies_ms else 999.0
        max_lat = float(np.max(latencies_ms)) if latencies_ms else 999.0
        p50 = float(np.percentile(latencies_ms, 50)) if latencies_ms else 999.0
        p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 999.0
        p99 = float(np.percentile(latencies_ms, 99)) if latencies_ms else 999.0

        jitter_rms = 0.0
        if len(arrivals) > 1:
            diffs = np.diff(arrivals)
            errs = diffs - period
            jitter_rms = float(np.sqrt(np.mean(np.square(errs)))) * 1000.0

        return {
            'cycles_target': cycles,
            'cycles_sent': cycles,
            'cycles_received': received,
            'packet_drops': drops,
            'delivery_rate_pct': delivery_rate,
            'target_rate_hz': rate_hz,
            'mean_latency_ms': mean_lat,
            'std_latency_ms': std_lat,
            'min_latency_ms': min_lat,
            'max_latency_ms': max_lat,
            'p50_ms': p50,
            'p95_ms': p95,
            'p99_ms': p99,
            'jitter_rms_ms': jitter_rms,
            'passed': bool(mean_lat < 10.0 and drops == 0),
        }

    def close(self):
        self.stop_event.set()
        if self.spin_thread.is_alive():
            self.spin_thread.join(timeout=1.0)
        self.executor.shutdown()
        self.probe_node.destroy_node()
        self.teleop_node.destroy_node()


def print_report(results: Dict[str, Any]):
    passed = results['passed']

    print("=" * 80)
    print("       RT758 TELEOPERATION LATENCY & JITTER BENCHMARK REPORT")
    print("=" * 80)
    print(f"Target Cycles:    {results['cycles_target']:<8} Target Rate: {results['target_rate_hz']:.1f} Hz")
    print(f"Cycles Delivered: {results['cycles_received']:<8} Packet Drops: {results['packet_drops']}")
    print(f"Delivery Rate:    {results['delivery_rate_pct']:.2f}%")
    print("-" * 80)
    print("LATENCY STATISTICS (End-to-End Processing & Transport):")
    print(f"  • Mean Latency:  {results['mean_latency_ms']:.3f} ms   (Threshold: < 10.0 ms)")
    print(f"  • Std Deviation: {results['std_latency_ms']:.3f} ms")
    print(f"  • Min / Max:     {results['min_latency_ms']:.3f} ms / {results['max_latency_ms']:.3f} ms")
    print(f"  • 50th % (p50):  {results['p50_ms']:.3f} ms")
    print(f"  • 95th % (p95):  {results['p95_ms']:.3f} ms")
    print(f"  • 99th % (p99):  {results['p99_ms']:.3f} ms")
    print(f"  • Period Jitter: {results['jitter_rms_ms']:.3f} ms RMS")
    print("=" * 80)
    if passed:
        print("          >>> OVERALL RESULT: BENCHMARK PASSED (ALL CRITERIA MET) <<<")
    else:
        print("          >>> OVERALL RESULT: BENCHMARK FAILED <<<")
    print("=" * 80)


def main(args=None):
    parser = argparse.ArgumentParser(description="RT758 Teleoperation Latency & Jitter Benchmark")
    parser.add_argument("--cycles", type=int, default=500, help="Number of benchmark cycles (default: 500)")
    parser.add_argument("--rate", type=float, default=50.0, help="Publishing rate in Hz (default: 50.0)")
    parser.add_argument("--report-json", type=str, default=None, help="Save report to JSON file")
    parser.add_argument("--quiet", action="store_true", help="Suppress console text output")
    parsed = parser.parse_args(args)

    if not rclpy.ok():
        rclpy.init()

    harness = StandaloneTeleopHarness(publish_rate=parsed.rate)
    try:
        results = harness.run_benchmark(cycles=parsed.cycles, rate_hz=parsed.rate)
    finally:
        harness.close()
        if rclpy.ok():
            rclpy.shutdown()

    if parsed.report_json:
        with open(parsed.report_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)

    if not parsed.quiet:
        print_report(results)

    sys.exit(0 if results['passed'] else 1)


if __name__ == '__main__':
    main()
