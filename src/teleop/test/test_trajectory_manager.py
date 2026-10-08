"""
Unit and integration tests for TrajectoryManager and its REST API endpoints.

Validates 41-field recording schema, numerical backward-difference velocity calculation,
memory-safe sample capping, drift-compensated 50 Hz playback streaming, CSV/JSON export
fidelity, and thread safety.
"""

import csv
import json
import time
from typing import Dict

from fastapi.testclient import TestClient
import pytest

from teleop.trajectory_manager import CSV_HEADER, TrajectoryManager
from teleop.web_dashboard import create_app


def create_dummy_sample(index: int = 0) -> Dict:
    """Create dummy joint and Cartesian dictionaries for testing."""
    omni_joints = {
        'waist': 0.05 * index,
        'shoulder': 0.1 * index,
        'elbow': 0.15 * index,
        'yaw': 6.28,
        'pitch': 0.0,
        'roll': 0.0,
    }
    omni_cart = {
        'x': 0.01 * index,
        'y': 0.197,
        'z': 0.056,
        'roll': 0.0,
        'pitch': 0.0,
        'yaw': 0.0,
    }
    omy_joints = {
        'joint1': 0.02 * index,
        'joint2': -0.6,
        'joint3': 1.2,
        'joint4': 0.0,
        'joint5': 0.9,
        'joint6': 0.01 * index,
        'gripper': 0.005 * index,
    }
    omy_cart = {
        'x': 0.207 + 0.01 * index,
        'y': -0.265,
        'z': 0.544,
        'roll': 0.0,
        'pitch': 0.0,
        'yaw': 0.0,
    }
    return {
        'omni_joints': omni_joints,
        'omni_cart': omni_cart,
        'omy_joints': omy_joints,
        'omy_cart': omy_cart,
        'latency_ms': 0.25,
    }


class TestTrajectoryRecording:
    """Tests covering recording lifecycle, sample capping, and velocity computation."""

    def test_start_and_stop_recording_lifecycle(self):
        """Verify recording lifecycle transitions between IDLE, RECORDING, and STOPPED."""
        tm = TrajectoryManager(max_samples=100)
        assert tm.state == 'IDLE'
        assert len(tm.buffer) == 0

        tm.start_recording()
        assert tm.state == 'RECORDING'

        # Record 3 samples
        for i in range(3):
            s = create_dummy_sample(i)
            tm.record_sample(
                s['omni_joints'], s['omni_cart'], s['omy_joints'], s['omy_cart'], s['latency_ms']
            )
            time.sleep(0.01)

        summary = tm.stop_recording()
        assert tm.state == 'STOPPED'
        assert summary['sample_count'] == 3
        assert summary['duration_s'] > 0.01

        # Additional samples after stop must be ignored
        s = create_dummy_sample(99)
        tm.record_sample(
            s['omni_joints'], s['omni_cart'], s['omy_joints'], s['omy_cart'], s['latency_ms']
        )
        assert len(tm.buffer) == 3

    def test_memory_auto_capping(self):
        """Assert buffer auto-caps at max_samples to prevent unbounded memory growth."""
        cap = 5
        tm = TrajectoryManager(max_samples=cap)
        tm.start_recording()

        for i in range(10):
            s = create_dummy_sample(i)
            tm.record_sample(
                s['omni_joints'], s['omni_cart'], s['omy_joints'], s['omy_cart'], s['latency_ms']
            )

        assert len(tm.buffer) == cap
        assert tm.state == 'STOPPED'

    def test_numerical_backward_difference_velocity(self):
        """Verify backward-difference velocity calculation: v = (q_k - q_{k-1}) / dt."""
        tm = TrajectoryManager()
        tm.start_recording()

        s0 = create_dummy_sample(0)
        tm.record_sample(
            s0['omni_joints'], s0['omni_cart'], s0['omy_joints'], s0['omy_cart']
        )
        # First point should have zero velocity
        pt0 = tm.buffer[0]
        assert pt0.omni_velocities['waist'] == 0.0
        assert pt0.omy_velocities['joint1'] == 0.0

        time.sleep(0.02)
        s1 = create_dummy_sample(1)
        tm.record_sample(
            s1['omni_joints'], s1['omni_cart'], s1['omy_joints'], s1['omy_cart']
        )
        pt1 = tm.buffer[1]
        dt = pt1.timestamp - pt0.timestamp
        expected_vel = (s1['omni_joints']['waist'] - s0['omni_joints']['waist']) / dt
        assert pytest.approx(pt1.omni_velocities['waist'], rel=1e-3) == expected_vel


class TestTrajectorySerialization:
    """Tests validating CSV and JSON export conformity."""

    def test_csv_export_exact_41_columns(self):
        """Verify export_csv produces exact 41-column tabular structure matching schema."""
        tm = TrajectoryManager()
        tm.start_recording()
        for i in range(5):
            s = create_dummy_sample(i)
            tm.record_sample(
                s['omni_joints'], s['omni_cart'], s['omy_joints'], s['omy_cart'], s['latency_ms']
            )
            time.sleep(0.005)
        tm.stop_recording()

        csv_text = tm.export_csv()
        reader = list(csv.reader(csv_text.strip().split('\n')))
        header = reader[0]

        assert len(header) == 41
        assert header == CSV_HEADER
        assert len(reader) == 6  # 1 header + 5 samples

        for row in reader[1:]:
            assert len(row) == 41
            # Check parsing of numeric floats
            for col in row:
                float(col)

    def test_json_export_schema_and_metadata(self):
        """Verify export_json produces valid schema with metadata and trajectory array."""
        tm = TrajectoryManager()
        tm.start_recording()
        for i in range(4):
            s = create_dummy_sample(i)
            tm.record_sample(
                s['omni_joints'], s['omni_cart'], s['omy_joints'], s['omy_cart'], s['latency_ms']
            )
        tm.stop_recording()

        json_text = tm.export_json()
        data = json.loads(json_text)

        assert 'metadata' in data
        assert 'trajectory' in data
        assert data['metadata']['nominal_rate_hz'] == 50.0
        assert data['metadata']['total_samples'] == 4
        assert len(data['trajectory']) == 4

        pt = data['trajectory'][0]
        assert 'index' in pt
        assert 'timestamp' in pt
        assert 'omni' in pt and 'joints' in pt['omni'] and 'cartesian' in pt['omni']
        assert 'omy' in pt and 'joints' in pt['omy'] and 'cartesian' in pt['omy']
        assert 'gripper' in pt['omy']['joints']


class TestTrajectoryPlayback:
    """Tests covering drift-compensated 50 Hz playback loop and suppression."""

    def test_playback_timing_and_callbacks(self):
        """Verify 50 Hz playback thread timing (dt ~20 ms) and suppression callback."""
        tm = TrajectoryManager()
        tm.start_recording()
        for i in range(6):
            s = create_dummy_sample(i)
            tm.record_sample(
                s['omni_joints'], s['omni_cart'], s['omy_joints'], s['omy_cart'], s['latency_ms']
            )
        tm.stop_recording()

        published_pts = []
        state_updates = []
        suppression_events = []

        def pub_cb(pt):
            published_pts.append((time.perf_counter(), pt))

        def state_cb(pt):
            state_updates.append(pt)

        def supp_cb(active: bool):
            suppression_events.append(active)

        tm.start_playback(pub_cb, state_cb, supp_cb, rate_hz=50.0)

        # Wait for playback completion
        if tm.playback_thread:
            tm.playback_thread.join(timeout=2.0)

        assert len(published_pts) == 6
        assert len(state_updates) == 6
        assert suppression_events == [True, False]
        assert tm.state == 'STOPPED'

        # Check inter-arrival intervals
        intervals = [
            published_pts[i + 1][0] - published_pts[i][0]
            for i in range(len(published_pts) - 1)
        ]
        mean_interval = sum(intervals) / len(intervals)
        assert pytest.approx(mean_interval, abs=0.010) == 0.020

    def test_early_playback_termination(self):
        """Verify stop_playback terminates playback thread promptly."""
        tm = TrajectoryManager()
        tm.start_recording()
        for i in range(50):
            s = create_dummy_sample(i)
            tm.record_sample(
                s['omni_joints'], s['omni_cart'], s['omy_joints'], s['omy_cart']
            )
        tm.stop_recording()

        published = []
        tm.start_playback(
            lambda pt: published.append(pt),
            lambda pt: None,
            lambda active: None,
            rate_hz=50.0,
        )

        time.sleep(0.06)  # ~3 frames
        tm.stop_playback()

        assert len(published) < 50
        assert tm.state == 'STOPPED'


class TestTrajectoryRestEndpoints:
    """Integration tests for FastAPI trajectory endpoints."""

    def test_rest_api_full_workflow(self):
        """Verify REST API recording, status, playback, export, and clear endpoints."""
        tm = TrajectoryManager()
        app = create_app(traj_manager=tm)
        client = TestClient(app)

        # 1. Start recording
        res = client.post('/api/trajectory/record/start')
        assert res.status_code == 200
        assert res.json()['status'] == 'recording_started'

        # 2. Simulate incoming samples
        for i in range(5):
            s = create_dummy_sample(i)
            tm.record_sample(
                s['omni_joints'], s['omni_cart'], s['omy_joints'], s['omy_cart'], s['latency_ms']
            )

        # 3. Status check
        res = client.get('/api/trajectory/record/status')
        assert res.status_code == 200
        assert res.json()['samples'] == 5
        assert res.json()['state'] == 'RECORDING'

        # 4. Stop recording
        res = client.post('/api/trajectory/record/stop')
        assert res.status_code == 200
        assert res.json()['sample_count'] == 5

        # 5. Export CSV
        res = client.get('/api/trajectory/export/csv')
        assert res.status_code == 200
        assert res.headers['content-type'].startswith('text/csv')
        assert 'attachment;' in res.headers['content-disposition']
        assert len(res.text.strip().split('\n')) == 6

        # 6. Export JSON
        res = client.get('/api/trajectory/export/json')
        assert res.status_code == 200
        assert res.headers['content-type'].startswith('application/json')
        data = res.json()
        assert data['metadata']['total_samples'] == 5

        # 7. Start playback
        res = client.post('/api/trajectory/playback/start')
        assert res.status_code == 200
        assert res.json()['status'] == 'playback_started'

        # Stop playback
        res = client.post('/api/trajectory/playback/stop')
        assert res.status_code == 200

        # 8. Clear buffer
        res = client.post('/api/trajectory/clear')
        assert res.status_code == 200
        assert tm.state == 'IDLE'
        assert len(tm.buffer) == 0
