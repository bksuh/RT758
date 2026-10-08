#!/usr/bin/env python3
"""
trajectory_manager.py - Real-time teleoperation trajectory recording, playback & export engine.

Provides 50 Hz synchronized recording of master-slave joint trajectories,
numerical backward-difference velocity calculation, drift-compensated playback,
memory-safe auto-capping, and 41-column CSV / structured JSON serialization.
"""

import copy
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
import threading
import time
from typing import Any, Callable, Dict, List, Optional

OMNI_JOINTS = ['waist', 'shoulder', 'elbow', 'yaw', 'pitch', 'roll']
OMY_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
CARTESIAN_KEYS = ['x', 'y', 'z', 'roll', 'pitch', 'yaw']

CSV_HEADER = [
    'index', 'timestamp_unix', 'elapsed_time_s',
    'omni_waist', 'omni_shoulder', 'omni_elbow', 'omni_yaw', 'omni_pitch', 'omni_roll',
    'omni_waist_vel', 'omni_shoulder_vel', 'omni_elbow_vel',
    'omni_yaw_vel', 'omni_pitch_vel', 'omni_roll_vel',
    'omni_cart_x', 'omni_cart_y', 'omni_cart_z',
    'omni_cart_roll', 'omni_cart_pitch', 'omni_cart_yaw',
    'omy_joint1', 'omy_joint2', 'omy_joint3', 'omy_joint4', 'omy_joint5', 'omy_joint6',
    'omy_gripper',
    'omy_joint1_vel', 'omy_joint2_vel', 'omy_joint3_vel',
    'omy_joint4_vel', 'omy_joint5_vel', 'omy_joint6_vel',
    'omy_cart_x', 'omy_cart_y', 'omy_cart_z',
    'omy_cart_roll', 'omy_cart_pitch', 'omy_cart_yaw',
    'latency_ms'
]


@dataclass
class TrajectoryPoint:
    """
    Synchronized trajectory sample containing master and slave kinematic states.

    Maintains 41 scalar fields covering timestamps, joint positions, numerical
    velocities, Cartesian poses, and teleoperation transport latency.
    """

    index: int
    timestamp: float
    rel_time: float
    latency_ms: float
    omni_joints: Dict[str, float]
    omni_velocities: Dict[str, float]
    omni_cartesian: Dict[str, float]
    omy_joints: Dict[str, float]
    omy_velocities: Dict[str, float]
    omy_cartesian: Dict[str, float]


class TrajectoryManager:
    """
    Thread-safe engine for recording, playing back, and serializing robot trajectories.

    Supports synchronized 50 Hz data collection with memory auto-capping,
    drift-compensated playback streaming, and CSV/JSON formatting.
    """

    def __init__(self, max_samples: int = 15000):
        """
        Initialize the trajectory manager.

        :param max_samples: Maximum number of trajectory points to retain (default: 15,000).
        """
        self._lock = threading.RLock()
        self.max_samples = max_samples
        self.buffer: List[TrajectoryPoint] = []
        self.state = 'IDLE'  # 'IDLE', 'RECORDING', 'STOPPED', 'PLAYING'

        self.t_start: Optional[float] = None
        self.recorded_at_iso: str = ''
        self.prev_point: Optional[TrajectoryPoint] = None

        # Playback control
        self.playback_thread: Optional[threading.Thread] = None
        self.stop_playback_event = threading.Event()
        self.current_playback_index = 0

    def start_recording(self):
        """
        Start recording trajectory samples.

        Clears any existing buffer and resets elapsed timers.
        :raises ValueError: If playback is currently active.
        """
        with self._lock:
            if self.state == 'PLAYING':
                raise ValueError('Cannot record while playback is active')
            self.buffer.clear()
            self.t_start = None
            self.prev_point = None
            self.recorded_at_iso = datetime.now(timezone.utc).isoformat()
            self.state = 'RECORDING'

    def record_sample(
        self,
        omni_joints: Dict[str, float],
        omni_cart: Dict[str, float],
        omy_joints: Dict[str, float],
        omy_cart: Dict[str, float],
        latency_ms: float = 0.25,
    ):
        """
        Record a single synchronized telemetry snapshot.

        Calculates numerical backward-difference velocities for master and slave joints.
        """
        with self._lock:
            if self.state != 'RECORDING':
                return
            if len(self.buffer) >= self.max_samples:
                self.state = 'STOPPED'
                return

            now = time.time()
            if self.t_start is None:
                self.t_start = now
            rel_time = now - self.t_start
            idx = len(self.buffer)

            # Numerical velocity computation (backward difference)
            omni_vel = {}
            omy_vel = {}
            if self.prev_point is not None:
                dt = now - self.prev_point.timestamp
                if dt > 1e-5:
                    for k in OMNI_JOINTS:
                        prev_pos = self.prev_point.omni_joints.get(k, 0.0)
                        curr_pos = omni_joints.get(k, 0.0)
                        omni_vel[k] = (curr_pos - prev_pos) / dt
                    for k in OMY_JOINTS:
                        prev_pos = self.prev_point.omy_joints.get(k, 0.0)
                        curr_pos = omy_joints.get(k, 0.0)
                        omy_vel[k] = (curr_pos - prev_pos) / dt

            if not omni_vel:
                omni_vel = {k: 0.0 for k in OMNI_JOINTS}
            if not omy_vel:
                omy_vel = {k: 0.0 for k in OMY_JOINTS}

            pt = TrajectoryPoint(
                index=idx,
                timestamp=now,
                rel_time=rel_time,
                latency_ms=latency_ms,
                omni_joints=copy.deepcopy(omni_joints),
                omni_velocities=omni_vel,
                omni_cartesian=copy.deepcopy(omni_cart),
                omy_joints=copy.deepcopy(omy_joints),
                omy_velocities=omy_vel,
                omy_cartesian=copy.deepcopy(omy_cart),
            )
            self.buffer.append(pt)
            self.prev_point = pt

    def stop_recording(self) -> Dict[str, Any]:
        """
        Stop active trajectory recording.

        :return: Summary dictionary with status, sample count, and duration.
        """
        with self._lock:
            if self.state == 'RECORDING':
                self.state = 'STOPPED'
            dur = self.buffer[-1].rel_time if self.buffer else 0.0
            return {
                'status': 'stopped',
                'sample_count': len(self.buffer),
                'duration_s': dur,
            }

    def start_playback(
        self,
        publish_cb: Callable[[TrajectoryPoint], None],
        update_state_cb: Callable[[TrajectoryPoint], None],
        playback_active_cb: Callable[[bool], None],
        rate_hz: float = 50.0,
        speed: float = 1.0,
    ):
        """
        Start drift-compensated background playback loop.

        :param publish_cb: Callback publishing to ROS 2 topics.
        :param update_state_cb: Callback updating shared web state.
        :param playback_active_cb: Callback setting /teleop/playback_active suppression.
        :param rate_hz: Target playback rate in Hz (default: 50.0).
        :param speed: Speed multiplier (default: 1.0).
        :raises ValueError: If buffer is empty or recording is active.
        """
        with self._lock:
            if self.state == 'RECORDING':
                raise ValueError('Cannot playback while recording')
            if not self.buffer:
                raise ValueError('No trajectory recorded to playback')
            if self.state == 'PLAYING':
                return
            self.state = 'PLAYING'
            self.stop_playback_event.clear()
            self.current_playback_index = 0

            self.playback_thread = threading.Thread(
                target=self._playback_loop,
                args=(publish_cb, update_state_cb, playback_active_cb, rate_hz, speed),
                daemon=True,
            )
            self.playback_thread.start()

    def _playback_loop(
        self,
        publish_cb: Callable[[TrajectoryPoint], None],
        update_state_cb: Callable[[TrajectoryPoint], None],
        playback_active_cb: Callable[[bool], None],
        rate_hz: float,
        speed: float,
    ):
        """Execute high-precision 50 Hz playback streaming."""
        playback_active_cb(True)
        dt = (1.0 / rate_hz) / speed
        t_next = time.perf_counter()

        try:
            with self._lock:
                pts = list(self.buffer)

            for i, pt in enumerate(pts):
                if self.stop_playback_event.is_set():
                    break
                self.current_playback_index = i

                publish_cb(pt)
                update_state_cb(pt)

                t_next += dt
                sleep_dur = t_next - time.perf_counter()
                if sleep_dur > 0:
                    time.sleep(sleep_dur)
                elif sleep_dur < -dt:
                    t_next = time.perf_counter()
        finally:
            playback_active_cb(False)
            with self._lock:
                self.state = 'STOPPED'
                self.current_playback_index = 0

    def stop_playback(self):
        """Halt active playback and restore live teleoperation."""
        self.stop_playback_event.set()
        if self.playback_thread and self.playback_thread.is_alive():
            self.playback_thread.join(timeout=1.0)
        with self._lock:
            self.state = 'STOPPED'
            self.current_playback_index = 0

    def clear(self):
        """Halt playback and reset buffer to IDLE."""
        with self._lock:
            self.stop_playback()
            self.buffer.clear()
            self.prev_point = None
            self.t_start = None
            self.state = 'IDLE'

    def get_recording_status(self) -> Dict[str, Any]:
        """Return current recording status dictionary."""
        with self._lock:
            dur = self.buffer[-1].rel_time if self.buffer else 0.0
            return {
                'state': self.state,
                'samples': len(self.buffer),
                'duration_s': dur,
            }

    def get_playback_status(self) -> Dict[str, Any]:
        """Return current playback status dictionary."""
        with self._lock:
            total = len(self.buffer)
            idx = self.current_playback_index
            pct = (idx / total * 100.0) if total > 0 else 0.0
            return {
                'is_playing': (self.state == 'PLAYING'),
                'index': idx,
                'total': total,
                'progress_pct': round(pct, 1),
            }

    def export_csv(self) -> str:
        """
        Serialize recorded buffer into 41-column CSV string.

        :return: UTF-8 CSV string with exact 41-column header.
        """
        with self._lock:
            output = io.StringIO()
            writer = csv.writer(output, lineterminator='\n')
            writer.writerow(CSV_HEADER)

            for pt in self.buffer:
                row = [
                    pt.index,
                    f'{pt.timestamp:.3f}',
                    f'{pt.rel_time:.3f}',
                    # Omni joints
                    *[f'{pt.omni_joints.get(j, 0.0):.6f}' for j in OMNI_JOINTS],
                    # Omni velocities
                    *[f'{pt.omni_velocities.get(j, 0.0):.6f}' for j in OMNI_JOINTS],
                    # Omni cartesian
                    *[f'{pt.omni_cartesian.get(k, 0.0):.6f}' for k in CARTESIAN_KEYS],
                    # Omy joints (6 joints + gripper)
                    *[f'{pt.omy_joints.get(j, 0.0):.6f}' for j in OMY_JOINTS],
                    f'{pt.omy_joints.get("gripper", 0.0):.6f}',
                    # Omy velocities
                    *[f'{pt.omy_velocities.get(j, 0.0):.6f}' for j in OMY_JOINTS],
                    # Omy cartesian
                    *[f'{pt.omy_cartesian.get(k, 0.0):.6f}' for k in CARTESIAN_KEYS],
                    f'{pt.latency_ms:.3f}',
                ]
                writer.writerow(row)

            return output.getvalue()

    def export_json(self) -> str:
        """
        Serialize recorded buffer into structured JSON string.

        :return: JSON string with metadata and trajectory array.
        """
        with self._lock:
            total = len(self.buffer)
            dur = self.buffer[-1].rel_time if self.buffer else 0.0
            actual_hz = (total / dur) if dur > 0 else 50.0

            traj_list = []
            for pt in self.buffer:
                traj_list.append({
                    'index': pt.index,
                    'timestamp': round(pt.timestamp, 3),
                    'rel_time': round(pt.rel_time, 3),
                    'latency_ms': round(pt.latency_ms, 3),
                    'omni': {
                        'joints': {k: round(v, 6) for k, v in pt.omni_joints.items()},
                        'velocities': {k: round(v, 6) for k, v in pt.omni_velocities.items()},
                        'cartesian': {k: round(v, 6) for k, v in pt.omni_cartesian.items()},
                    },
                    'omy': {
                        'joints': {k: round(v, 6) for k, v in pt.omy_joints.items()},
                        'velocities': {k: round(v, 6) for k, v in pt.omy_velocities.items()},
                        'cartesian': {k: round(v, 6) for k, v in pt.omy_cartesian.items()},
                    },
                })

            data = {
                'metadata': {
                    'version': '1.0.0',
                    'system': 'RT758 Dual-Robot Master-Slave Teleoperation',
                    'master': 'Sensable Phantom Omni (6-DOF Haptic)',
                    'slave': 'ROBOTIS OMY-F3M (6-DOF Manipulator + Parallel Gripper)',
                    'nominal_rate_hz': 50.0,
                    'actual_rate_hz': round(actual_hz, 2),
                    'recorded_at': self.recorded_at_iso or datetime.now(timezone.utc).isoformat(),
                    'total_samples': total,
                    'duration_s': round(dur, 3),
                    'units': {
                        'timestamps': 'seconds',
                        'joint_position': 'radians',
                        'joint_velocity': 'radians/second',
                        'cartesian_position': 'meters',
                        'cartesian_orientation': 'radians (intrinsic RPY)',
                        'latency': 'milliseconds',
                    },
                },
                'trajectory': traj_list,
            }
            return json.dumps(data, indent=2)
