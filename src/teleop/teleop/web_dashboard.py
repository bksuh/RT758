#!/usr/bin/env python3
"""
web_dashboard.py - Lightweight Real-Time 3D Web Telemetry Dashboard.

Streams 50 Hz ROS 2 joint states, PyKDL Cartesian poses, and inter-arrival jitter
via WebSocket to modern web UI, with full trajectory recording, playback, and export.
"""

import argparse
import asyncio
import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import PyKDL as kdl
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from teleop.joint_teleop import OMNI_JOINTS, OMY_JOINTS
from teleop.trajectory_manager import TrajectoryManager, TrajectoryPoint
from teleop.urdf_kdl import UrdfModel
import uvicorn

WEB_DIR = Path(__file__).resolve().parent / 'web'
OMNI_URDF_PATH = '/root/workspace/ros2_ws/src/omni_description/urdf/omni.urdf'
OMY_XACRO_PATH = '/root/workspace/ros2_ws/src/omy_description/urdf/omy_f3m.urdf.xacro'


class SharedTelemetryState:
    """Thread-safe state container for ROS 2 telemetry, kinematics & trajectory."""

    def __init__(self, traj_manager: Optional[TrajectoryManager] = None):
        self._lock = threading.Lock()
        self.traj_manager = traj_manager
        self.state = {
            'timestamp': time.time(),
            'rate_hz': {'omni': 0.0, 'omy': 0.0, 'telemetry': 35.0},
            'omni': {
                'joints': {j: 0.0 for j in OMNI_JOINTS},
                'cartesian': {
                    'x': 0.0, 'y': 0.1974, 'z': 0.0557,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0
                },
            },
            'omy': {
                'joints': {j: 0.0 for j in OMY_JOINTS},
                'cartesian': {
                    'x': 0.2074, 'y': -0.2647, 'z': 0.5439,
                    'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0
                },
            },
            'status': {'connected': True, 'latency_ms': 0.25, 'jitter_ms': 0.12},
            'trajectory': {
                'state': 'IDLE',
                'samples': 0,
                'duration_s': 0.0,
                'playback': {
                    'is_playing': False,
                    'index': 0,
                    'total': 0,
                    'progress_pct': 0.0,
                },
            },
        }

    def update_omni(
        self, joints: Dict[str, float], cartesian: Dict[str, float], rate_hz: float
    ):
        with self._lock:
            self.state['omni']['joints'] = copy.deepcopy(joints)
            self.state['omni']['cartesian'] = copy.deepcopy(cartesian)
            self.state['rate_hz']['omni'] = rate_hz
            self.state['timestamp'] = time.time()

    def update_omy(
        self,
        joints: Dict[str, float],
        cartesian: Dict[str, float],
        rate_hz: float,
        latency_ms: float = 0.25,
        jitter_ms: float = 0.12,
    ):
        with self._lock:
            self.state['omy']['joints'] = copy.deepcopy(joints)
            self.state['omy']['cartesian'] = copy.deepcopy(cartesian)
            self.state['rate_hz']['omy'] = rate_hz
            self.state['status']['latency_ms'] = latency_ms
            self.state['status']['jitter_ms'] = jitter_ms
            self.state['timestamp'] = time.time()

    def update_trajectory_status(self, traj_status: Dict[str, Any]):
        with self._lock:
            self.state['trajectory'] = copy.deepcopy(traj_status)

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            snapshot = copy.deepcopy(self.state)
            if self.traj_manager:
                rec_stat = self.traj_manager.get_recording_status()
                play_stat = self.traj_manager.get_playback_status()
                snapshot['trajectory'] = {
                    'state': rec_stat['state'],
                    'samples': rec_stat['samples'],
                    'duration_s': rec_stat['duration_s'],
                    'playback': play_stat,
                }
            return snapshot


class WebDashboardBridgeNode(Node):
    """ROS 2 subscriber computing live PyKDL kinematics for telemetry streaming."""

    def __init__(
        self,
        shared_state: SharedTelemetryState,
        traj_manager: Optional[TrajectoryManager] = None,
    ):
        super().__init__('web_dashboard_bridge')
        self.shared_state = shared_state
        self.traj_manager = traj_manager or TrajectoryManager()
        self.shared_state.traj_manager = self.traj_manager

        # PyKDL Kinematics setup
        self.omni_fk = None
        self.omy_fk = None
        self._init_kinematics()

        self.last_omni_time = 0.0
        self.last_omy_time = 0.0
        self.omni_rates: List[float] = []
        self.omy_rates: List[float] = []
        self.rolling_jitter_ms = 0.12

        # Subscriptions
        self.sub_omni = self.create_subscription(
            JointState, '/omni/joint_states', self._on_omni_state, 10
        )
        self.sub_omy = self.create_subscription(
            JointState, '/omy/joint_states', self._on_omy_state, 10
        )

        # Playback publishers
        self.pub_omni_playback = self.create_publisher(
            JointState, '/omni/joint_states', 10
        )
        self.pub_omy_playback = self.create_publisher(
            JointState, '/omy/joint_states', 10
        )
        self.pub_playback_active = self.create_publisher(
            Bool, '/teleop/playback_active', 10
        )

    def _init_kinematics(self):
        """Initialize PyKDL recursive FK solvers for Omni and OMY."""
        try:
            if os.path.exists(OMNI_URDF_PATH):
                with open(OMNI_URDF_PATH, 'r', encoding='utf-8') as f:
                    xml_text = f.read()
                omni_model = UrdfModel(xml_text)
                chain_m, _, _, _ = omni_model.chain('base', 'stylus')
                self.omni_fk = kdl.ChainFkSolverPos_recursive(chain_m)
                self.get_logger().info('Omni PyKDL FK solver successfully initialized')
        except Exception as e:
            self.get_logger().warn(f'Omni FK init failed: {e}')

        try:
            if os.path.exists(OMY_XACRO_PATH):
                from teleop.kinematics_profiler import load_robot_xml
                xml_text = load_robot_xml(OMY_XACRO_PATH)
                omy_model = UrdfModel(xml_text)
                chain_s, _, _, _ = omy_model.chain('world', 'end_effector_link')
                self.omy_fk = kdl.ChainFkSolverPos_recursive(chain_s)
                self.get_logger().info('OMY PyKDL FK solver successfully initialized')
        except Exception as e:
            self.get_logger().warn(f'OMY FK init failed: {e}')

    def publish_playback_point(self, pt: TrajectoryPoint):
        """Publish a single recorded trajectory frame to ROS 2 robot topics."""
        now_msg = self.get_clock().now().to_msg()

        # Omni Master JointState
        omni_msg = JointState()
        omni_msg.header.stamp = now_msg
        omni_msg.header.frame_id = 'playback'
        omni_msg.name = OMNI_JOINTS
        omni_msg.position = [pt.omni_joints.get(j, 0.0) for j in OMNI_JOINTS]
        omni_msg.velocity = [pt.omni_velocities.get(j, 0.0) for j in OMNI_JOINTS]
        self.pub_omni_playback.publish(omni_msg)

        # OMY Slave JointState
        omy_msg = JointState()
        omy_msg.header.stamp = now_msg
        omy_msg.header.frame_id = 'playback'
        omy_msg.name = OMY_JOINTS + ['rh_r1_joint', 'rh_r2', 'rh_l1', 'rh_l2']
        grip = pt.omy_joints.get('gripper', 0.0)
        positions = [pt.omy_joints.get(j, 0.0) for j in OMY_JOINTS] + [grip, grip, grip, grip]
        omy_vels = [pt.omy_velocities.get(j, 0.0) for j in OMY_JOINTS]
        omy_msg.position = positions
        omy_msg.velocity = omy_vels + [0.0, 0.0, 0.0, 0.0]
        self.pub_omy_playback.publish(omy_msg)

    def update_playback_state(self, pt: TrajectoryPoint):
        """Update shared state directly during playback for 50 Hz UI streaming."""
        self.shared_state.update_omni(pt.omni_joints, pt.omni_cartesian, 50.0)
        self.shared_state.update_omy(
            pt.omy_joints, pt.omy_cartesian, 50.0, latency_ms=pt.latency_ms, jitter_ms=0.12
        )

    def set_playback_active(self, active: bool):
        """Broadcast playback active status on /teleop/playback_active."""
        msg = Bool()
        msg.data = active
        self.pub_playback_active.publish(msg)

    def _on_omni_state(self, msg: JointState):
        now = time.perf_counter()
        if self.last_omni_time > 0:
            dt = now - self.last_omni_time
            if dt > 0:
                self.omni_rates.append(1.0 / dt)
                if len(self.omni_rates) > 20:
                    self.omni_rates.pop(0)
        self.last_omni_time = now
        hz = sum(self.omni_rates) / len(self.omni_rates) if self.omni_rates else 50.0

        joints = {}
        for n, p in zip(msg.name, msg.position):
            if n in OMNI_JOINTS:
                joints[n] = p

        cart = {'x': 0.0, 'y': 0.1974, 'z': 0.0557, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
        if self.omni_fk:
            jnt_arr = kdl.JntArray(6)
            for i, j in enumerate(OMNI_JOINTS):
                jnt_arr[i] = joints.get(j, 0.0)
            f = kdl.Frame()
            self.omni_fk.JntToCart(jnt_arr, f)
            r, p, y = f.M.GetRPY()
            cart = {'x': f.p.x(), 'y': f.p.y(), 'z': f.p.z(), 'roll': r, 'pitch': p, 'yaw': y}

        self.shared_state.update_omni(joints, cart, hz)

    def _on_omy_state(self, msg: JointState):
        now = time.perf_counter()

        # Inter-arrival period jitter calculation (RFC 3550 exponential moving average)
        if self.last_omy_time > 0:
            dt = now - self.last_omy_time
            if dt > 0:
                self.omy_rates.append(1.0 / dt)
                if len(self.omy_rates) > 20:
                    self.omy_rates.pop(0)
                # 50 Hz nominal period = 0.020 s (20 ms)
                inst_jitter_ms = abs(dt - 0.020) * 1000.0
                self.rolling_jitter_ms += (inst_jitter_ms - self.rolling_jitter_ms) / 16.0
        self.last_omy_time = now
        hz = sum(self.omy_rates) / len(self.omy_rates) if self.omy_rates else 50.0

        # Transport Latency calculation from ROS 2 header stamp
        now_ros = self.get_clock().now()
        if msg.header.stamp.sec > 0 or msg.header.stamp.nanosec > 0:
            sec_diff = now_ros.seconds_nanoseconds()[0] - msg.header.stamp.sec
            nsec_diff = now_ros.seconds_nanoseconds()[1] - msg.header.stamp.nanosec
            lat_ms = (sec_diff * 1000.0) + (nsec_diff * 1e-6)
            latency_ms = max(0.01, float(lat_ms))
        else:
            latency_ms = 0.25

        joints = {}
        for n, p in zip(msg.name, msg.position):
            if n in OMY_JOINTS:
                joints[n] = p
            elif n in ('rh_p12_rn_base', 'rh_r1_joint', 'rh_r2', 'gripper'):
                joints['gripper'] = p
        if 'gripper' not in joints:
            joints['gripper'] = 0.0

        cart = {'x': 0.2074, 'y': -0.2647, 'z': 0.5439, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
        if self.omy_fk:
            jnt_arr = kdl.JntArray(6)
            for i, j in enumerate(OMY_JOINTS):
                jnt_arr[i] = joints.get(j, 0.0)
            f = kdl.Frame()
            self.omy_fk.JntToCart(jnt_arr, f)
            r, p, y = f.M.GetRPY()
            cart = {'x': f.p.x(), 'y': f.p.y(), 'z': f.p.z(), 'roll': r, 'pitch': p, 'yaw': y}

        self.shared_state.update_omy(
            joints, cart, hz, latency_ms=latency_ms, jitter_ms=self.rolling_jitter_ms
        )

        # Synchronized sample recording at 50 Hz
        if self.traj_manager.state == 'RECORDING':
            snapshot = self.shared_state.get_snapshot()
            self.traj_manager.record_sample(
                omni_joints=snapshot['omni']['joints'],
                omni_cart=snapshot['omni']['cartesian'],
                omy_joints=joints,
                omy_cart=cart,
                latency_ms=latency_ms,
            )


def create_app(
    shared_state: Optional[SharedTelemetryState] = None,
    traj_manager: Optional[TrajectoryManager] = None,
    bridge_node: Optional[Any] = None,
) -> FastAPI:
    """Create FastAPI application with telemetry streaming and trajectory REST APIs."""
    if shared_state is None:
        traj_manager = traj_manager or TrajectoryManager()
        shared_state = SharedTelemetryState(traj_manager=traj_manager)
    elif traj_manager is None:
        traj_manager = getattr(shared_state, 'traj_manager', None) or TrajectoryManager()
        shared_state.traj_manager = traj_manager

    app = FastAPI(title='RT758 Telemetry Dashboard')
    active_connections: List[WebSocket] = []
    ws_lock = asyncio.Lock()

    # Static assets mount
    static_dir = WEB_DIR / 'static'
    if static_dir.exists():
        app.mount('/static', StaticFiles(directory=str(static_dir)), name='static')

    @app.get('/', response_class=HTMLResponse)
    def index():
        tmpl = WEB_DIR / 'templates' / 'index.html'
        if tmpl.exists():
            return tmpl.read_text(encoding='utf-8')
        return '<html><body>RT758 Web Dashboard</body></html>'

    @app.get('/api/status', response_class=JSONResponse)
    def api_status():
        return shared_state.get_snapshot()

    # Trajectory API Endpoints
    @app.post('/api/trajectory/record/start')
    def api_record_start():
        try:
            traj_manager.start_recording()
            return {'status': 'recording_started', 't0': traj_manager.t_start}
        except ValueError as e:
            return JSONResponse(status_code=409, content={'error': str(e)})

    @app.post('/api/trajectory/record/stop')
    def api_record_stop():
        res = traj_manager.stop_recording()
        return res

    @app.get('/api/trajectory/record/status')
    def api_record_status():
        return traj_manager.get_recording_status()

    @app.post('/api/trajectory/playback/start')
    def api_playback_start():
        if traj_manager.state == 'RECORDING':
            return JSONResponse(
                status_code=409, content={'error': 'Cannot playback while recording'}
            )
        if not traj_manager.buffer:
            return JSONResponse(
                status_code=400, content={'error': 'No trajectory recorded to playback'}
            )
        try:
            publish_cb = (
                bridge_node.publish_playback_point if bridge_node else (lambda pt: None)
            )
            update_state_cb = (
                bridge_node.update_playback_state if bridge_node else (lambda pt: None)
            )
            playback_active_cb = (
                bridge_node.set_playback_active if bridge_node else (lambda active: None)
            )
            traj_manager.start_playback(
                publish_cb, update_state_cb, playback_active_cb, rate_hz=50.0
            )
            return {'status': 'playback_started', 'samples': len(traj_manager.buffer)}
        except Exception as e:
            return JSONResponse(status_code=500, content={'error': str(e)})

    @app.post('/api/trajectory/playback/stop')
    def api_playback_stop():
        traj_manager.stop_playback()
        return {
            'status': 'playback_stopped',
            'index': traj_manager.current_playback_index,
        }

    @app.get('/api/trajectory/playback/status')
    def api_playback_status():
        return traj_manager.get_playback_status()

    @app.get('/api/trajectory/export/csv')
    def api_export_csv():
        if not traj_manager.buffer:
            return JSONResponse(
                status_code=404,
                content={'error': 'No trajectory buffer available to export'},
            )
        csv_data = traj_manager.export_csv()
        ts_str = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        filename = f'rt758_trajectory_{ts_str}.csv'
        headers = {'Content-Disposition': f'attachment; filename="{filename}"'}
        return Response(content=csv_data, media_type='text/csv', headers=headers)

    @app.get('/api/trajectory/export/json')
    def api_export_json():
        if not traj_manager.buffer:
            return JSONResponse(
                status_code=404,
                content={'error': 'No trajectory buffer available to export'},
            )
        json_data = traj_manager.export_json()
        ts_str = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        filename = f'rt758_trajectory_{ts_str}.json'
        headers = {'Content-Disposition': f'attachment; filename="{filename}"'}
        return Response(
            content=json_data, media_type='application/json', headers=headers
        )

    @app.post('/api/trajectory/clear')
    def api_trajectory_clear():
        traj_manager.clear()
        return {'status': 'cleared'}

    @app.websocket('/ws')
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        async with ws_lock:
            active_connections.append(websocket)
        try:
            while True:
                payload = shared_state.get_snapshot()
                payload['timestamp'] = time.time()
                await websocket.send_json(payload)
                await asyncio.sleep(0.025)  # ~40 FPS streaming
        except (WebSocketDisconnect, Exception):
            pass
        finally:
            async with ws_lock:
                if websocket in active_connections:
                    active_connections.remove(websocket)

    app.state.shared_state = shared_state
    app.state.traj_manager = traj_manager
    app.state.active_connections = active_connections
    return app


def main(args=None):
    """Entry point for the RT758 Web Dashboard server."""
    parser = argparse.ArgumentParser(
        description='RT758 Real-Time 3D Web Telemetry Dashboard'
    )
    parser.add_argument(
        '--host', type=str, default='0.0.0.0', help='Binding host (default: 0.0.0.0)'
    )
    parser.add_argument(
        '--port', type=int, default=8000, help='Port (default: 8000)'
    )
    parsed = parser.parse_args(args)

    traj_manager = TrajectoryManager()
    shared_state = SharedTelemetryState(traj_manager=traj_manager)

    # ROS 2 node in background daemon thread
    if not rclpy.ok():
        rclpy.init()

    ros_node = WebDashboardBridgeNode(shared_state, traj_manager=traj_manager)
    executor = SingleThreadedExecutor()
    executor.add_node(ros_node)

    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()

    print(
        f'[RT758 Web Dashboard] Starting server at http://{parsed.host}:{parsed.port}/'
    )
    app = create_app(shared_state, traj_manager=traj_manager, bridge_node=ros_node)
    try:
        uvicorn.run(app, host=parsed.host, port=parsed.port, log_level='info')
    finally:
        executor.shutdown()
        ros_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
