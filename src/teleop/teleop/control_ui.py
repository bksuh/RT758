#!/usr/bin/env python3
"""
control_ui.py
Dedicated PyQt5 Robot Teleoperation Control Cockpit for RT758 IRM Course.
Supports:
1) High-Contrast Dark Theme UI (100% visible and readable fonts)
2) Cartesian Position Delta Teleoperation (Master FK -> Delta p -> Slave IK via PyKDL LMA)
3) Direct Joint-to-Joint Teleoperation
4) Standalone RViz2 Lifecycle Management
5) Real-Time 50 Hz ROS 2 Streaming & Telemetry
"""

import os
import sys
import math
import signal
import subprocess
import threading
from typing import Dict, Optional, List

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QPainter, QPen, QBrush
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QProgressBar, QGroupBox,
    QDoubleSpinBox, QStatusBar, QFrame, QRadioButton, QButtonGroup,
    QGridLayout, QScrollArea
)

import PyKDL as kdl
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, QoSDurabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from teleop.joint_mapping import JointMapper
from teleop.urdf_kdl import UrdfModel

OMNI_JOINTS = ['waist', 'shoulder', 'elbow', 'yaw', 'pitch', 'roll']
OMY_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']

OMNI_RANGES = {
    'waist': (-0.98, 0.98),
    'shoulder': (0.0, 1.75),
    'elbow': (-0.81, 1.25),
    'yaw': (3.92, 8.83),     # centered at 2*pi = 6.283
    'pitch': (-0.50, 1.75),
    'roll': (-2.58, 2.58)
}

OMNI_DEFAULTS = {
    'waist': 0.0,
    'shoulder': 0.35,
    'elbow': 0.35,
    'yaw': 6.283185,
    'pitch': 0.0,
    'roll': 0.0
}

OMY_DEFAULTS = {
    'joint1': 0.0,
    'joint2': -0.60,
    'joint3': 1.20,
    'joint4': 0.0,
    'joint5': 0.90,
    'joint6': 0.0
}

LATCHED = QoSProfile(
    depth=1,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
)

APPLE_DARK_STYLESHEET = """
QMainWindow {
    background-color: #141416;
}
QWidget {
    color: #F5F5F7;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
/* Cards and Groupboxes */
QGroupBox {
    background-color: #1C1C20;
    border: 1px solid #282830;
    border-radius: 12px;
    margin-top: 14px;
    padding: 18px 14px 14px 14px;
    font-size: 12px;
    font-weight: 600;
    color: #8E8E93;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0px 8px;
    background-color: transparent;
    color: #8E8E93;
    letter-spacing: 0.5px;
}
/* HUD Metric Cards */
QFrame.metric-card {
    background-color: #222228;
    border: 1px solid #2E2E38;
    border-radius: 10px;
    padding: 10px 14px;
}
/* Push Buttons */
QPushButton {
    background-color: #282830;
    color: #F5F5F7;
    border: 1px solid #363642;
    border-radius: 7px;
    padding: 7px 16px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #343440;
    border-color: #484856;
}
QPushButton:pressed {
    background-color: #1F1F24;
}
/* Sliders */
QSlider::groove:horizontal {
    height: 4px;
    background: #2C2C34;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #0A84FF;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #FFFFFF;
    border: 1px solid #C7C7CC;
    width: 16px;
    height: 16px;
    margin-top: -6px;
    margin-bottom: -6px;
    border-radius: 8px;
}
QSlider::handle:horizontal:hover {
    background: #F2F2F7;
}
/* Vertical Slider for Z */
QSlider::groove:vertical {
    width: 4px;
    background: #2C2C34;
    border-radius: 2px;
}
QSlider::add-page:vertical {
    background: #0A84FF;
    border-radius: 2px;
}
QSlider::sub-page:vertical {
    background: #2C2C34;
    border-radius: 2px;
}
QSlider::handle:vertical {
    background: #FFFFFF;
    border: 1px solid #C7C7CC;
    width: 16px;
    height: 16px;
    margin-left: -6px;
    margin-right: -6px;
    border-radius: 8px;
}
/* Segmented Radio Buttons (Pills without radio dots) */
QRadioButton {
    background-color: #24242A;
    color: #8E8E93;
    border: 1px solid #32323A;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 500;
}
QRadioButton::indicator {
    width: 0px;
    height: 0px;
}
QRadioButton:checked {
    background-color: #0A84FF;
    color: #FFFFFF;
    border-color: #0A84FF;
    font-weight: 600;
}
QRadioButton:hover:!checked {
    background-color: #2C2C34;
    color: #E5E5EA;
}
/* Progress Bars */
QProgressBar {
    background-color: #26262E;
    border: none;
    border-radius: 3px;
    height: 6px;
}
QProgressBar::chunk {
    background-color: #30D158;
    border-radius: 3px;
}
/* Spin Boxes */
QDoubleSpinBox {
    background-color: #222228;
    color: #FFFFFF;
    border: 1px solid #33333E;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12px;
    font-family: "SF Mono", "Menlo", "Consolas", monospace;
    font-weight: 600;
}
/* Status Bar */
QStatusBar {
    background-color: #141416;
    color: #8E8E93;
    font-size: 12px;
    border-top: 1px solid #222226;
    padding: 4px 12px;
}
"""



class CartesianPadWidget(QWidget):
    """2D XY Trackpad for intuitive Cartesian End-Effector Control.
    
    - Drag mouse to move Master (Omni) EE in horizontal XY plane.
    - Mouse wheel adjusts Z height directly.
    - Accurately mapped to Omni base frame:
        Up on screen: Forward (+Y)
        Down on screen: Backward (-Y)
        Right on screen: Right (+X)
        Left on screen: Left (-X)
    """
    delta_changed = pyqtSignal(float, float)  # dx_m, dy_m in meters
    z_scroll = pyqtSignal(int)               # delta in mm

    def __init__(self, workspace_range=0.16, parent=None):
        super().__init__(parent)
        self.setMinimumSize(270, 270)
        self.setFixedSize(280, 280)
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)

        self.workspace_range = workspace_range  # total range in meters (-range/2 to +range/2)
        self.dx = 0.0  # current X delta in meters
        self.dy = 0.0  # current Y delta in meters
        self.dragging = False
        self.trail = []

    def reset(self):
        self.dx = 0.0
        self.dy = 0.0
        self.trail.clear()
        self.delta_changed.emit(0.0, 0.0)
        self.update()

    def wheelEvent(self, event):
        num_degrees = event.angleDelta().y() / 8
        num_steps = int(num_degrees / 15)
        if num_steps != 0:
            self.z_scroll.emit(num_steps * 3)  # 3 mm per notch
        event.accept()

    def _pixel_to_meters(self, px, py):
        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0
        dx_m = ((px - cx) / cx) * (self.workspace_range / 2.0)
        dy_m = -((py - cy) / cy) * (self.workspace_range / 2.0)  # Y-up
        return dx_m, dy_m

    def _meters_to_pixel(self, dx_m, dy_m):
        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0
        px = cx + (dx_m / (self.workspace_range / 2.0)) * cx
        py = cy - (dy_m / (self.workspace_range / 2.0)) * cy
        return int(px), int(py)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.dragging = True
            self.dx, self.dy = self._pixel_to_meters(event.x(), event.y())
            half = self.workspace_range / 2.0
            self.dx = max(-half, min(half, self.dx))
            self.dy = max(-half, min(half, self.dy))
            self.delta_changed.emit(self.dx, self.dy)
            self.trail.append((self.dx, self.dy))
            if len(self.trail) > 60:
                self.trail.pop(0)
            self.update()

    def mouseMoveEvent(self, event):
        if self.dragging:
            self.dx, self.dy = self._pixel_to_meters(event.x(), event.y())
            half = self.workspace_range / 2.0
            self.dx = max(-half, min(half, self.dx))
            self.dy = max(-half, min(half, self.dy))
            self.delta_changed.emit(self.dx, self.dy)
            self.trail.append((self.dx, self.dy))
            if len(self.trail) > 60:
                self.trail.pop(0)
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.dragging = False

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w // 2, h // 2

        # Apple Trackpad matte surface
        p.fillRect(0, 0, w, h, QColor(26, 26, 30))

        # Delicate hairline grid (every 20mm)
        p.setPen(QPen(QColor(38, 38, 44), 1))
        step_m = 0.02
        half = self.workspace_range / 2.0
        val = -half
        while val <= half + 1e-6:
            px, _ = self._meters_to_pixel(val, 0)
            _, py = self._meters_to_pixel(0, val)
            p.drawLine(px, 0, px, h)
            p.drawLine(0, py, w, py)
            val += step_m

        # Subtle axis guides
        p.setPen(QPen(QColor(50, 50, 58), 1))
        p.drawLine(cx, 0, cx, h)
        p.drawLine(0, cy, w, cy)

        # Subtle boundary circle
        r_px = int(cx * 0.92)
        p.setPen(QPen(QColor(42, 42, 50), 1))
        p.drawEllipse(cx - r_px, cy - r_px, 2 * r_px, 2 * r_px)

        # Clean typography labels (no broken arrows/emojis)
        p.setFont(QFont("Arial", 8))
        p.setPen(QPen(QColor(142, 142, 147), 1))
        p.drawText(cx - 20, 16, "Forward")
        p.drawText(cx - 12, h - 7, "Back")
        p.drawText(w - 32, cy - 6, "Right")
        p.drawText(8, cy - 6, "Left")

        # Subtle elegant motion trail
        if len(self.trail) > 1:
            for i in range(1, len(self.trail)):
                alpha = int(20 + 90 * (i / len(self.trail)))
                color = QColor(10, 132, 255, alpha)
                p.setPen(QPen(color, 1.5))
                x0, y0 = self._meters_to_pixel(*self.trail[i - 1])
                x1, y1 = self._meters_to_pixel(*self.trail[i])
                p.drawLine(x0, y0, x1, y1)

        # Current position cursor (Apple Precision Reticle)
        cur_px, cur_py = self._meters_to_pixel(self.dx, self.dy)

        # Soft halo
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(10, 132, 255, 35)))
        p.drawEllipse(cur_px - 14, cur_py - 14, 28, 28)

        # Crisp white ring
        p.setPen(QPen(QColor(255, 255, 255), 1.5))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(cur_px - 7, cur_py - 7, 14, 14)

        # Solid blue center dot
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(10, 132, 255)))
        p.drawEllipse(cur_px - 3, cur_py - 3, 6, 6)

        # Subtle coordinate readout (top-left)
        p.setPen(QPen(QColor(142, 142, 147), 1))
        p.setFont(QFont("Menlo", 8))
        p.drawText(8, 26, f"X: {self.dx*1000:+4.0f} mm")
        p.drawText(8, 38, f"Y: {self.dy*1000:+4.0f} mm")

        p.end()


class TeleopRosNode(Node):
    """ROS 2 Node handling joint states and URDF synchronization."""

    def __init__(self, master_cb, slave_cb, urdf_cb):
        super().__init__('teleop_control_ui_node')
        self.master_cb = master_cb
        self.slave_cb = slave_cb
        self.urdf_cb = urdf_cb

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.sub_master = self.create_subscription(
            JointState, '/omni/joint_states', self._on_master_msg, qos
        )
        self.sub_slave = self.create_subscription(
            JointState, '/omy/joint_states', self._on_slave_msg, qos
        )
        self.sub_omni_urdf = self.create_subscription(
            String, '/omni/robot_description', lambda m: self.urdf_cb('omni', m.data), LATCHED
        )
        self.sub_omy_urdf = self.create_subscription(
            String, '/omy/robot_description', lambda m: self.urdf_cb('omy', m.data), LATCHED
        )

        self.pub_master = self.create_publisher(JointState, '/omni/joint_states', 10)
        self.pub_slave = self.create_publisher(JointState, '/omy/joint_states', 10)

    def _on_master_msg(self, msg: JointState):
        mapping = dict(zip(msg.name, msg.position))
        self.master_cb(mapping)

    def _on_slave_msg(self, msg: JointState):
        mapping = dict(zip(msg.name, msg.position))
        self.slave_cb(mapping)

    def publish_master(self, joints: Dict[str, float]):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = OMNI_JOINTS
        msg.position = [joints.get(j, 0.0) for j in OMNI_JOINTS]
        self.pub_master.publish(msg)

    def publish_slave(self, joints: Dict[str, float], gripper: float = 0.0):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = OMY_JOINTS + ['rh_r1_joint', 'rh_r2', 'rh_l1', 'rh_l2']
        positions = [joints.get(j, 0.0) for j in OMY_JOINTS]
        positions.extend([gripper, gripper, gripper, gripper])
        msg.position = positions
        self.pub_slave.publish(msg)


class TeleopControlUI(QMainWindow):
    master_updated = pyqtSignal(dict)
    slave_updated = pyqtSignal(dict)
    urdf_received = pyqtSignal(str, str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("RT758 Intelligent Robot Manipulation - Teleoperation Cockpit")
        self.resize(1260, 930)

        self.teleop_active = True
        self.teleop_mode = "cartesian"  # "cartesian" or "joint"
        self.motion_scale = 1.5
        self.smoothing_alpha = 1.0
        self.manual_mode = True

        self.rviz_procs: List[subprocess.Popen] = []

        # Current Joint Values
        self.master_positions = dict(OMNI_DEFAULTS)
        self.slave_positions = dict(OMY_DEFAULTS)
        self.gripper_position = 0.0

        # Cartesian Pad direct control state
        self.pad_mode = True        # True when XY pad is active input
        self.pad_delta_x = 0.0      # meters, in slave world frame
        self.pad_delta_y = 0.0
        self.pad_delta_z = 0.0

        # Kinematics state
        self.omni_chain = None
        self.omni_names = None
        self.omni_fk = None
        self.omni_ik = None

        # Terminate any duplicate background teleop nodes to prevent topic conflicts
        subprocess.run(['pkill', '-f', 'cartesian_teleop'], stderr=subprocess.DEVNULL)
        subprocess.run(['pkill', '-f', 'joint_teleop'], stderr=subprocess.DEVNULL)

        self.omy_chain = None
        self.omy_names = None
        self.omy_fk = None
        self.omy_ik = None

        # Anchor poses for Cartesian Delta Tracking
        self.anchor_omni_p = None
        self.anchor_omni_R = None
        self.anchor_omy_p = None
        self.anchor_omy_R = None

        # Mapper for Joint Mode
        self.mapper = JointMapper(smoothing_factor=self.smoothing_alpha)

        # Load Kinematic Models
        self._init_kinematics()

        self.init_ui()
        self.setStyleSheet(APPLE_DARK_STYLESHEET)

        # ROS 2 Context & Thread
        if not rclpy.ok():
            rclpy.init()
        self.ros_node = TeleopRosNode(
            master_cb=lambda d: self.master_updated.emit(d),
            slave_cb=lambda d: self.slave_updated.emit(d),
            urdf_cb=lambda r, u: self.urdf_received.emit(r, u)
        )
        self.master_updated.connect(self.on_master_state_received)
        self.slave_updated.connect(self.on_slave_state_received)
        self.urdf_received.connect(self.on_urdf_received)

        self.ros_thread = threading.Thread(target=self._spin_ros, daemon=True)
        self.ros_thread.start()

        # Teleoperation mapping timer at 50 Hz (20 ms)
        self.teleop_timer = QTimer(self)
        self.teleop_timer.setInterval(20)
        self.teleop_timer.timeout.connect(self.perform_teleoperation_step)
        self.teleop_timer.start()

        # Publish initial rest pose
        QTimer.singleShot(200, self.publish_initial_poses)

    def _init_kinematics(self):
        try:
            omni_urdf_path = '/root/workspace/ros2_ws/src/omni_description/urdf/omni.urdf'
            if os.path.exists(omni_urdf_path):
                with open(omni_urdf_path, 'r') as f:
                    omni_urdf = f.read()
                omni_model = UrdfModel(omni_urdf)
                self.omni_chain, self.omni_names, _, _ = omni_model.chain('base', 'stylus')
                self.omni_fk = kdl.ChainFkSolverPos_recursive(self.omni_chain)
                self.omni_ik = kdl.ChainIkSolverPos_LMA(self.omni_chain)

            # Generate OMY URDF via xacro
            cmd = ['xacro', '/root/workspace/ros2_ws/src/omy_description/urdf/omy_f3m.urdf.xacro']
            env = os.environ.copy()
            env['AMENT_PREFIX_PATH'] = '/root/workspace/ros2_ws/install/omy_description:/opt/ros/jazzy'
            omy_urdf = subprocess.check_output(cmd, env=env).decode('utf-8')
            omy_model = UrdfModel(omy_urdf)
            self.omy_chain, self.omy_names, _, _ = omy_model.chain('world', 'end_effector_link')
            self.omy_fk = kdl.ChainFkSolverPos_recursive(self.omy_chain)
            # PyKDL Levenberg-Marquardt IK Solver
            self.omy_ik = kdl.ChainIkSolverPos_LMA(self.omy_chain)
            print("[Control UI] Kinematic FK/IK (PyKDL LMA) models initialized successfully for both Master & Slave.")
        except Exception as e:
            print(f"[Control UI] Warning initializing kinematics: {e}")

    def on_urdf_received(self, robot_type: str, urdf_str: str):
        try:
            if robot_type == 'omni' and self.omni_fk is None:
                model = UrdfModel(urdf_str)
                self.omni_chain, self.omni_names, _, _ = model.chain('base', 'stylus')
                self.omni_fk = kdl.ChainFkSolverPos_recursive(self.omni_chain)
                self.omni_ik = kdl.ChainIkSolverPos_LMA(self.omni_chain)
            elif robot_type == 'omy' and self.omy_ik is None:
                model = UrdfModel(urdf_str)
                self.omy_chain, self.omy_names, _, _ = model.chain('world', 'end_effector_link')
                self.omy_fk = kdl.ChainFkSolverPos_recursive(self.omy_chain)
                self.omy_ik = kdl.ChainIkSolverPos_LMA(self.omy_chain)
        except Exception as e:
            print(f"[Control UI] Error parsing received URDF: {e}")

    def _spin_ros(self):
        while rclpy.ok():
            try:
                rclpy.spin_once(self.ros_node, timeout_sec=0.05)
            except Exception:
                break

    def publish_initial_poses(self):
        if self.ros_node:
            self.ros_node.publish_master(self.master_positions)
            self.ros_node.publish_slave(self.slave_positions, self.gripper_position)
        self.reanchor()

    def reanchor(self):
        """Re-anchors master and slave poses for Cartesian delta reference."""
        if self.omni_fk is not None and self.omy_fk is not None:
            f_omni = self._solve_omni_fk(self.master_positions)
            f_omy = self._solve_omy_fk(self.slave_positions)
            self.anchor_omni_p = kdl.Vector(f_omni.p.x(), f_omni.p.y(), f_omni.p.z())
            self.anchor_omni_R = kdl.Rotation(f_omni.M)
            self.anchor_omy_p = kdl.Vector(f_omy.p.x(), f_omy.p.y(), f_omy.p.z())
            self.anchor_omy_R = kdl.Rotation(f_omy.M)
            self.statusBar().showMessage(
                f"Re-anchored: Master [{f_omni.p.x():.3f}, {f_omni.p.y():.3f}, {f_omni.p.z():.3f}] to "
                f"Slave [{f_omy.p.x():.3f}, {f_omy.p.y():.3f}, {f_omy.p.z():.3f}]", 4000
            )

    def _solve_omni_fk(self, q_dict: Dict[str, float]) -> kdl.Frame:
        ja = kdl.JntArray(6)
        for i, j in enumerate(OMNI_JOINTS):
            ja[i] = q_dict.get(j, 0.0)
        f = kdl.Frame()
        self.omni_fk.JntToCart(ja, f)
        return f

    def _solve_omy_fk(self, q_dict: Dict[str, float]) -> kdl.Frame:
        ja = kdl.JntArray(6)
        for i, j in enumerate(OMY_JOINTS):
            ja[i] = q_dict.get(j, 0.0)
        f = kdl.Frame()
        self.omy_fk.JntToCart(ja, f)
        return f

    def init_ui(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: #141416; }")
        self.setCentralWidget(scroll)

        central = QWidget()
        central.setStyleSheet("background-color: #141416;")
        scroll.setWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(20, 16, 20, 16)
        main_layout.setSpacing(14)

        # ----------------- 1. Top Header (macOS Toolbar style) -----------------
        header_row = QHBoxLayout()
        header_row.setContentsMargins(4, 2, 4, 2)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Teleoperation Cockpit")
        title.setFont(QFont("Arial", 16, QFont.Bold))
        title.setStyleSheet("color: #FFFFFF; font-weight: 700; letter-spacing: -0.3px; border: none;")
        
        subtitle = QLabel("Sensable Phantom Omni & ROBOTIS OMY-F3M  ·  PyKDL Kinematics")
        subtitle.setFont(QFont("Arial", 11))
        subtitle.setStyleSheet("color: #8E8E93; border: none;")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header_row.addLayout(title_col)

        header_row.addStretch()

        self.btn_rviz_dual = QPushButton("Launch RViz")
        self.btn_rviz_dual.setStyleSheet(
            "background-color: #0A84FF; color: #FFFFFF; font-weight: 600; padding: 7px 18px; border-radius: 7px; border: none;"
        )
        self.btn_rviz_dual.clicked.connect(lambda: self.launch_rviz("dual"))
        header_row.addWidget(self.btn_rviz_dual)

        self.btn_rviz_slave = QPushButton("Slave View")
        self.btn_rviz_slave.setStyleSheet(
            "background-color: #24242A; color: #E5E5EA; font-weight: 500; padding: 7px 14px; border: 1px solid #33333E; border-radius: 7px;"
        )
        self.btn_rviz_slave.clicked.connect(lambda: self.launch_rviz("omy"))
        header_row.addWidget(self.btn_rviz_slave)

        self.btn_rviz_master = QPushButton("Master View")
        self.btn_rviz_master.setStyleSheet(
            "background-color: #24242A; color: #E5E5EA; font-weight: 500; padding: 7px 14px; border: 1px solid #33333E; border-radius: 7px;"
        )
        self.btn_rviz_master.clicked.connect(lambda: self.launch_rviz("omni"))
        header_row.addWidget(self.btn_rviz_master)

        self.btn_close_rviz = QPushButton("Close RViz")
        self.btn_close_rviz.setStyleSheet(
            "background-color: #1C1C20; color: #8E8E93; font-weight: 500; padding: 7px 14px; border: 1px solid #282830; border-radius: 7px;"
        )
        self.btn_close_rviz.clicked.connect(self.close_all_rviz)
        header_row.addWidget(self.btn_close_rviz)

        main_layout.addLayout(header_row)

        # ----------------- 2. Telemetry HUD Cards (macOS Widget row) -----------------
        hud_row = QHBoxLayout()
        hud_row.setSpacing(10)

        card_style = "background-color: #1C1C20; border: 1px solid #282830; border-radius: 10px;"
        lbl_cap_style = "color: #8E8E93; font-size: 10px; font-weight: 600; letter-spacing: 0.5px; border: none; background: transparent;"
        val_style = "color: #FFFFFF; font-family: 'SF Mono', 'Menlo', monospace; font-size: 12px; font-weight: 600; border: none; background: transparent;"

        # Card 1: Master EE
        c1 = QFrame()
        c1.setStyleSheet(card_style)
        c1_l = QVBoxLayout(c1)
        c1_l.setContentsMargins(12, 10, 12, 10)
        c1_l.setSpacing(4)
        c1_t = QLabel("MASTER END-EFFECTOR")
        c1_t.setStyleSheet(lbl_cap_style)
        self.lbl_master_ee = QLabel("X: +0.000  Y: +0.197  Z: +0.056 m")
        self.lbl_master_ee.setStyleSheet(val_style)
        c1_l.addWidget(c1_t)
        c1_l.addWidget(self.lbl_master_ee)
        hud_row.addWidget(c1)

        # Card 2: Displacement Delta
        c2 = QFrame()
        c2.setStyleSheet(card_style)
        c2_l = QVBoxLayout(c2)
        c2_l.setContentsMargins(12, 10, 12, 10)
        c2_l.setSpacing(4)
        c2_t = QLabel("DISPLACEMENT DELTA")
        c2_t.setStyleSheet(lbl_cap_style)
        self.lbl_delta_ee = QLabel("ΔX: +0.0  ΔY: +0.0  ΔZ: +0.0 mm")
        self.lbl_delta_ee.setStyleSheet(val_style)
        c2_l.addWidget(c2_t)
        c2_l.addWidget(self.lbl_delta_ee)
        hud_row.addWidget(c2)

        # Card 3: Slave EE
        c3 = QFrame()
        c3.setStyleSheet(card_style)
        c3_l = QVBoxLayout(c3)
        c3_l.setContentsMargins(12, 10, 12, 10)
        c3_l.setSpacing(4)
        c3_t = QLabel("SLAVE END-EFFECTOR")
        c3_t.setStyleSheet(lbl_cap_style)
        self.lbl_slave_ee = QLabel("X: +0.207  Y: -0.265  Z: +0.544 m")
        self.lbl_slave_ee.setStyleSheet(val_style)
        c3_l.addWidget(c3_t)
        c3_l.addWidget(self.lbl_slave_ee)
        hud_row.addWidget(c3)

        # Card 4: Kinematics status
        c4 = QFrame()
        c4.setStyleSheet(card_style)
        c4_l = QVBoxLayout(c4)
        c4_l.setContentsMargins(12, 10, 12, 10)
        c4_l.setSpacing(4)
        c4_t = QLabel("KINEMATICS ENGINE")
        c4_t.setStyleSheet(lbl_cap_style)
        self.lbl_ik_status = QLabel("PyKDL LMA · Optimal (0.0 mm)")
        self.lbl_ik_status.setStyleSheet("color: #30D158; font-family: 'SF Mono', 'Menlo', monospace; font-size: 12px; font-weight: 600; border: none; background: transparent;")
        c4_l.addWidget(c4_t)
        c4_l.addWidget(self.lbl_ik_status)
        hud_row.addWidget(c4)

        main_layout.addLayout(hud_row)

        # ----------------- 3. Mode Selection Bar -----------------
        mode_box = QFrame()
        mode_box.setStyleSheet("background-color: #1C1C20; border: 1px solid #282830; border-radius: 10px;")
        mode_layout = QHBoxLayout(mode_box)
        mode_layout.setContentsMargins(14, 8, 14, 8)
        mode_layout.setSpacing(16)

        lbl_teleop_mode = QLabel("Mode:")
        lbl_teleop_mode.setStyleSheet("color: #8E8E93; font-size: 12px; font-weight: 500; border: none; background: transparent;")
        mode_layout.addWidget(lbl_teleop_mode)

        self.radio_cartesian = QRadioButton("Cartesian Delta (IK)")
        self.radio_joint = QRadioButton("Joint Mapping (1:1)")
        self.radio_cartesian.toggled.connect(self.on_teleop_mode_changed)
        self.radio_cartesian.setChecked(True)
        mode_grp = QButtonGroup(self)
        mode_grp.addButton(self.radio_cartesian)
        mode_grp.addButton(self.radio_joint)
        mode_layout.addWidget(self.radio_cartesian)
        mode_layout.addWidget(self.radio_joint)

        mode_layout.addSpacing(20)

        lbl_input_mode = QLabel("Input:")
        lbl_input_mode.setStyleSheet("color: #8E8E93; font-size: 12px; font-weight: 500; border: none; background: transparent;")
        mode_layout.addWidget(lbl_input_mode)

        self.radio_pad = QRadioButton("3D Trackpad")
        self.radio_sliders = QRadioButton("Joint Sliders")
        self.radio_pad.toggled.connect(self.on_pad_mode_changed)
        self.radio_pad.setChecked(True)
        input_grp = QButtonGroup(self)
        input_grp.addButton(self.radio_pad)
        input_grp.addButton(self.radio_sliders)
        mode_layout.addWidget(self.radio_pad)
        mode_layout.addWidget(self.radio_sliders)

        mode_layout.addStretch()

        self.btn_reanchor = QPushButton("Re-Anchor")
        self.btn_reanchor.setStyleSheet(
            "background-color: #282830; color: #FFFFFF; font-weight: 500; padding: 5px 14px; border: 1px solid #363642; border-radius: 6px;"
        )
        self.btn_reanchor.clicked.connect(self.reanchor)
        mode_layout.addWidget(self.btn_reanchor)

        main_layout.addWidget(mode_box)

        # ----------------- 4. Cartesian Trackpad Controller -----------------
        pad_box = QGroupBox("Cartesian Controller")
        pad_box_layout = QHBoxLayout(pad_box)
        pad_box_layout.setContentsMargins(18, 14, 18, 14)
        pad_box_layout.setSpacing(28)

        # Left: 2D XY Trackpad
        pad_col = QVBoxLayout()
        pad_col.setSpacing(6)
        pad_title = QLabel("XY Plane (Horizontal)")
        pad_title.setStyleSheet("color: #8E8E93; font-size: 11px; font-weight: 600; border: none;")
        pad_title.setAlignment(Qt.AlignCenter)
        pad_col.addWidget(pad_title)

        self.xy_pad = CartesianPadWidget(workspace_range=0.16)
        self.xy_pad.delta_changed.connect(self.on_pad_xy_changed)
        self.xy_pad.z_scroll.connect(lambda d: self.z_slider.setValue(self.z_slider.value() + d))
        pad_col.addWidget(self.xy_pad, alignment=Qt.AlignCenter)
        pad_box_layout.addLayout(pad_col)

        # Center: Vertical Z Slider
        z_col = QVBoxLayout()
        z_col.setSpacing(4)
        z_title = QLabel("Height (Z)")
        z_title.setStyleSheet("color: #8E8E93; font-size: 11px; font-weight: 600; border: none;")
        z_title.setAlignment(Qt.AlignCenter)
        z_col.addWidget(z_title)

        self.lbl_z_up = QLabel("+60 mm")
        self.lbl_z_up.setStyleSheet("color: #636366; font-size: 10px; border: none;")
        self.lbl_z_up.setAlignment(Qt.AlignCenter)
        z_col.addWidget(self.lbl_z_up)

        self.z_slider = QSlider(Qt.Vertical)
        self.z_slider.setRange(-60, 60)
        self.z_slider.setValue(0)
        self.z_slider.setFixedHeight(220)
        self.z_slider.valueChanged.connect(self.on_pad_z_changed)
        z_col.addWidget(self.z_slider, alignment=Qt.AlignHCenter)

        self.lbl_z_down = QLabel("-60 mm")
        self.lbl_z_down.setStyleSheet("color: #636366; font-size: 10px; border: none;")
        self.lbl_z_down.setAlignment(Qt.AlignCenter)
        z_col.addWidget(self.lbl_z_down)

        self.lbl_z_val = QLabel("Z: +0 mm")
        self.lbl_z_val.setFont(QFont("SF Mono", 10, QFont.Bold))
        self.lbl_z_val.setStyleSheet("color: #FFFFFF; border: none;")
        self.lbl_z_val.setAlignment(Qt.AlignCenter)
        z_col.addWidget(self.lbl_z_val)

        pad_box_layout.addLayout(z_col)

        # Right: Clean Guidance & Actions
        guide_col = QVBoxLayout()
        guide_col.setSpacing(8)
        guide_col.addStretch()

        guide_title = QLabel("Positioning Guide")
        guide_title.setStyleSheet("color: #FFFFFF; font-size: 13px; font-weight: 600; border: none;")
        guide_col.addWidget(guide_title)

        tips = [
            "• Drag cursor to position end-effector in XY",
            "• Scroll mouse wheel or use vertical slider for Z",
            "• Master Omni & Slave OMY update live in RViz",
            "• Click Center Trackpad to zero all axes",
        ]
        for t in tips:
            lbl = QLabel(t)
            lbl.setStyleSheet("color: #8E8E93; font-size: 12px; border: none;")
            guide_col.addWidget(lbl)

        guide_col.addSpacing(10)

        btn_pad_reset = QPushButton("Center Trackpad")
        btn_pad_reset.setStyleSheet(
            "background-color: #24242A; color: #E5E5EA; font-weight: 500; padding: 7px 16px; border: 1px solid #33333E; border-radius: 7px;"
        )
        btn_pad_reset.clicked.connect(self.reset_pad)
        guide_col.addWidget(btn_pad_reset, alignment=Qt.AlignLeft)

        guide_col.addStretch()
        pad_box_layout.addLayout(guide_col)
        pad_box_layout.addStretch()

        main_layout.addWidget(pad_box)

        # ----------------- 5. Dual Robot State Panels -----------------
        robots_layout = QHBoxLayout()
        robots_layout.setSpacing(14)

        # Left Column: Master Robot (Omni)
        master_box = QGroupBox("Master: Phantom Omni")
        master_layout = QVBoxLayout(master_box)
        master_layout.setSpacing(8)

        source_row = QHBoxLayout()
        src_lbl = QLabel("Source:")
        src_lbl.setStyleSheet("color: #8E8E93; font-size: 12px; font-weight: 500; border: none;")
        source_row.addWidget(src_lbl)

        self.radio_gui = QRadioButton("Simulation")
        self.radio_hw = QRadioButton("Hardware")
        self.radio_gui.setChecked(True)
        self.radio_gui.toggled.connect(self.on_source_toggled)
        src_grp = QButtonGroup(self)
        src_grp.addButton(self.radio_gui)
        src_grp.addButton(self.radio_hw)
        source_row.addWidget(self.radio_gui)
        source_row.addWidget(self.radio_hw)
        source_row.addStretch()
        master_layout.addLayout(source_row)

        self.master_labels = {}
        self.master_sliders = {}
        self.master_bars = {}

        for j in OMNI_JOINTS:
            row = QHBoxLayout()
            row.setSpacing(10)
            lbl_name = QLabel(j.capitalize())
            lbl_name.setFont(QFont("Arial", 11))
            lbl_name.setStyleSheet("color: #8E8E93; border: none;")
            lbl_name.setFixedWidth(70)

            min_val, max_val = OMNI_RANGES[j]
            slider = QSlider(Qt.Horizontal)
            slider.setRange(int(min_val * 100), int(max_val * 100))
            slider.setValue(int(OMNI_DEFAULTS[j] * 100))
            slider.valueChanged.connect(self.on_master_slider_changed)

            lbl_val = QLabel("+0.000 rad")
            lbl_val.setFont(QFont("SF Mono", 10))
            lbl_val.setStyleSheet("color: #FFFFFF; border: none;")
            lbl_val.setFixedWidth(130)
            lbl_val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

            row.addWidget(lbl_name)
            row.addWidget(slider)
            row.addWidget(lbl_val)
            master_layout.addLayout(row)

            self.master_labels[j] = lbl_val
            self.master_sliders[j] = slider

        btn_master_reset = QPushButton("Reset to Home Pose")
        btn_master_reset.setStyleSheet(
            "background-color: #24242A; color: #8E8E93; font-weight: 500; padding: 6px 14px; border: 1px solid #303038; border-radius: 6px;"
        )
        btn_master_reset.clicked.connect(self.reset_master_pose)
        master_layout.addWidget(btn_master_reset, alignment=Qt.AlignRight)

        robots_layout.addWidget(master_box)

        # Right Column: Slave Robot (OMY-F3M)
        slave_box = QGroupBox("Slave: ROBOTIS OMY-F3M")
        slave_layout = QVBoxLayout(slave_box)
        slave_layout.setSpacing(8)

        self.slave_mode_lbl = QLabel("Tracking Master via PyKDL LMA")
        self.slave_mode_lbl.setStyleSheet("color: #8E8E93; font-size: 11px; border: none;")
        slave_layout.addWidget(self.slave_mode_lbl)

        self.slave_labels = {}
        self.slave_bars = {}

        for j in OMY_JOINTS:
            row = QHBoxLayout()
            row.setSpacing(10)
            lbl_name = QLabel(j.capitalize())
            lbl_name.setFont(QFont("Arial", 11))
            lbl_name.setStyleSheet("color: #8E8E93; border: none;")
            lbl_name.setFixedWidth(70)

            bar = QProgressBar()
            bar.setRange(-314, 314)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(6)

            lbl_val = QLabel("+0.000 rad")
            lbl_val.setFont(QFont("SF Mono", 10))
            lbl_val.setStyleSheet("color: #FFFFFF; border: none;")
            lbl_val.setFixedWidth(130)
            lbl_val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

            row.addWidget(lbl_name)
            row.addWidget(bar)
            row.addWidget(lbl_val)
            slave_layout.addLayout(row)

            self.slave_labels[j] = lbl_val
            self.slave_bars[j] = bar

        # Parallel Gripper
        grip_row = QHBoxLayout()
        grip_row.setSpacing(8)
        self.lbl_gripper = QLabel("Gripper: Open")
        self.lbl_gripper.setFont(QFont("Arial", 11))
        self.lbl_gripper.setStyleSheet("color: #8E8E93; border: none;")
        self.lbl_gripper.setFixedWidth(110)

        self.gripper_slider = QSlider(Qt.Horizontal)
        self.gripper_slider.setRange(0, 113)
        self.gripper_slider.setValue(0)
        self.gripper_slider.valueChanged.connect(self.on_gripper_changed)

        btn_open = QPushButton("Open")
        btn_open.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        btn_open.clicked.connect(lambda: self.gripper_slider.setValue(0))

        btn_half = QPushButton("50%")
        btn_half.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        btn_half.clicked.connect(lambda: self.gripper_slider.setValue(56))

        btn_close = QPushButton("Close")
        btn_close.setStyleSheet("padding: 4px 10px; font-size: 11px;")
        btn_close.clicked.connect(lambda: self.gripper_slider.setValue(113))

        grip_row.addWidget(self.lbl_gripper)
        grip_row.addWidget(self.gripper_slider)
        grip_row.addWidget(btn_open)
        grip_row.addWidget(btn_half)
        grip_row.addWidget(btn_close)
        slave_layout.addLayout(grip_row)

        robots_layout.addWidget(slave_box)
        main_layout.addLayout(robots_layout)

        # ----------------- 6. Teleoperation Engine Controls -----------------
        engine_box = QGroupBox("Teleoperation Engine")
        engine_layout = QVBoxLayout(engine_box)
        engine_layout.setSpacing(10)

        self.btn_teleop = QPushButton("Stop Teleoperation (Streaming 50 Hz)")
        self.btn_teleop.setMinimumHeight(42)
        self.btn_teleop.setFont(QFont("Arial", 13, QFont.Bold))
        self.btn_teleop.setStyleSheet(
            "background-color: #FF453A; color: #FFFFFF; font-weight: 700; border-radius: 8px; border: none;"
        )
        self.btn_teleop.clicked.connect(self.toggle_teleoperation)
        engine_layout.addWidget(self.btn_teleop)

        params_row = QHBoxLayout()
        params_row.setSpacing(12)

        lbl_scale = QLabel("Motion Scale:")
        lbl_scale.setStyleSheet("color: #8E8E93; font-size: 12px; border: none;")
        params_row.addWidget(lbl_scale)

        self.spin_scale = QDoubleSpinBox()
        self.spin_scale.setRange(0.1, 4.0)
        self.spin_scale.setSingleStep(0.1)
        self.spin_scale.setValue(1.5)
        self.spin_scale.valueChanged.connect(self.on_scale_changed)
        params_row.addWidget(self.spin_scale)

        params_row.addSpacing(16)

        lbl_smooth = QLabel("Smoothing Alpha:")
        lbl_smooth.setStyleSheet("color: #8E8E93; font-size: 12px; border: none;")
        params_row.addWidget(lbl_smooth)

        self.spin_smooth = QDoubleSpinBox()
        self.spin_smooth.setRange(0.05, 1.0)
        self.spin_smooth.setSingleStep(0.05)
        self.spin_smooth.setValue(1.0)
        self.spin_smooth.valueChanged.connect(self.on_smooth_changed)
        params_row.addWidget(self.spin_smooth)

        params_row.addStretch()

        mapping_info = QLabel("World Alignment: +X_slave = +X_master  |  +Y_slave = +Y_master  |  +Z_slave = +Z_master")
        mapping_info.setStyleSheet("color: #636366; font-size: 11px; border: none;")
        params_row.addWidget(mapping_info)

        engine_layout.addLayout(params_row)
        main_layout.addWidget(engine_box)

        self.refresh_master_ui()
        self.refresh_slave_ui()

    def on_pad_mode_changed(self):
        self.pad_mode = self.radio_pad.isChecked()
        if self.pad_mode:
            self.radio_cartesian.setChecked(True)
            self.reanchor()
            self.statusBar().showMessage("Input: 3D Trackpad Active", 3000)
        else:
            self.statusBar().showMessage("Input: Joint Sliders Active", 3000)

    def on_pad_xy_changed(self, dx_m, dy_m):
        self.pad_delta_x = dx_m
        self.pad_delta_y = dy_m

    def on_pad_z_changed(self, val):
        self.pad_delta_z = val / 1000.0
        self.lbl_z_val.setText(f"Z: {val:+.0f} mm")

    def reset_pad(self):
        self.xy_pad.reset()
        self.z_slider.setValue(0)
        self.pad_delta_x = 0.0
        self.pad_delta_y = 0.0
        self.pad_delta_z = 0.0
        self.reset_master_pose()
        self.statusBar().showMessage("Trackpad reset to center", 3000)

    def on_teleop_mode_changed(self):
        if self.radio_cartesian.isChecked():
            self.teleop_mode = "cartesian"
            if hasattr(self, 'slave_mode_lbl'):
                self.slave_mode_lbl.setText("Tracking Master via PyKDL LMA")
            self.reanchor()
        else:
            self.teleop_mode = "joint"
            if hasattr(self, 'slave_mode_lbl'):
                self.slave_mode_lbl.setText("Direct 1-to-1 Joint Mapping")
        self.statusBar().showMessage(f"Mode: {self.teleop_mode.capitalize()}", 3000)

    def on_source_toggled(self):
        self.manual_mode = self.radio_gui.isChecked()
        for s in self.master_sliders.values():
            s.setEnabled(self.manual_mode)

    def launch_rviz(self, mode="dual"):
        env = os.environ.copy()
        env['DISPLAY'] = ':1'
        if mode == "dual":
            cmd = ["ros2", "launch", "teleop", "teleop.launch.py", "use_omni_gui:=false"]
        elif mode == "omy":
            cmd = ["ros2", "launch", "omy_f3m", "display.launch.py"]
        else:
            cmd = ["ros2", "launch", "omni", "display.launch.py"]

        proc = subprocess.Popen(cmd, env=env, preexec_fn=os.setsid)
        self.rviz_procs.append(proc)
        self.statusBar().showMessage(f"Launched {mode.upper()} RViz2 window (PID: {proc.pid})", 4000)

    def close_all_rviz(self):
        for p in self.rviz_procs:
            if p.poll() is None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except Exception:
                    pass
        self.rviz_procs.clear()
        subprocess.run(['pkill', '-9', '-f', 'rviz2'])
        subprocess.run(['pkill', '-9', '-f', 'robot_state_publisher'])
        subprocess.run(['pkill', '-9', '-f', 'static_transform_publisher'])
        self.statusBar().showMessage("Closed all RViz2 visualization processes", 4000)

    def on_master_slider_changed(self):
        if not self.manual_mode:
            return
        for j in OMNI_JOINTS:
            val = self.master_sliders[j].value() / 100.0
            self.master_positions[j] = val
        self.refresh_master_ui()
        if self.ros_node:
            self.ros_node.publish_master(self.master_positions)

    def on_gripper_changed(self, val):
        self.gripper_position = val / 100.0
        pct = int((val / 113.0) * 100)
        self.lbl_gripper.setText(f"Gripper: {pct}% ({self.gripper_position:.2f} rad)")

    def on_scale_changed(self, val):
        self.motion_scale = val
        for j in OMNI_JOINTS:
            self.mapper.set_config(j, scale=val)

    def on_smooth_changed(self, val):
        self.smoothing_alpha = val
        self.mapper.smoothing_factor = val

    def reset_master_pose(self):
        self.master_positions = dict(OMNI_DEFAULTS)
        for j in OMNI_JOINTS:
            self.master_sliders[j].blockSignals(True)
            self.master_sliders[j].setValue(int(OMNI_DEFAULTS[j] * 100))
            self.master_sliders[j].blockSignals(False)
        self.refresh_master_ui()
        if self.ros_node:
            self.ros_node.publish_master(self.master_positions)
        self.reanchor()

    def refresh_master_ui(self):
        for j, val in self.master_positions.items():
            if j in self.master_labels:
                deg = math.degrees(val)
                self.master_labels[j].setText(f"{deg:+5.1f}° ({val:+5.2f} rad)")

    def refresh_slave_ui(self):
        for j, val in self.slave_positions.items():
            if j in self.slave_labels:
                deg = math.degrees(val)
                self.slave_labels[j].setText(f"{deg:+5.1f}° ({val:+5.2f} rad)")
                if j in self.slave_bars:
                    self.slave_bars[j].setValue(int(val * 100))

    def on_master_state_received(self, data: dict):
        if not self.manual_mode:
            self.master_positions.update(data)
            for j, val in data.items():
                if j in self.master_sliders:
                    self.master_sliders[j].blockSignals(True)
                    self.master_sliders[j].setValue(int(val * 100))
                    self.master_sliders[j].blockSignals(False)
            self.refresh_master_ui()

    def on_slave_state_received(self, data: dict):
        # When teleop is active, UI generates slave trajectory; ignore echo to prevent conflict
        if self.teleop_active:
            return
        self.slave_positions.update(data)
        self.refresh_slave_ui()

    def toggle_teleoperation(self):
        self.teleop_active = not self.teleop_active
        if self.teleop_active:
            self.btn_teleop.setText("Stop Teleoperation (Streaming 50 Hz)")
            self.btn_teleop.setStyleSheet(
                "background-color: #FF453A; color: #FFFFFF; font-weight: 700; border-radius: 8px; border: none;"
            )
            self.statusBar().showMessage("Streaming Active (50 Hz)", 4000)
        else:
            self.btn_teleop.setText("Start Teleoperation (50 Hz)")
            self.btn_teleop.setStyleSheet(
                "background-color: #0A84FF; color: #FFFFFF; font-weight: 700; border-radius: 8px; border: none;"
            )
            self.statusBar().showMessage("Teleoperation Standby", 4000)

    def perform_teleoperation_step(self):
        if not self.teleop_active or not self.ros_node:
            return

        try:
            if self.teleop_mode == "joint":
                # Mode 1: Direct Joint Mapping
                q_target = self.mapper.map_dict(self.master_positions)
                self.slave_positions.update(q_target)
                self.ros_node.publish_slave(self.slave_positions, self.gripper_position)
                self.slave_updated.emit(self.slave_positions)

            elif self.teleop_mode == "cartesian" and self.omy_fk is not None and self.omy_ik is not None:
                # Mode 2: Cartesian Position Delta Control (PyKDL LMA Solver)

                if self.anchor_omy_p is None or self.anchor_omy_R is None or self.anchor_omni_p is None:
                    self.reanchor()
                    return

                if self.pad_mode:
                    # 1. Direct displacement from 3D Trackpad
                    dp_m = kdl.Vector(self.pad_delta_x, self.pad_delta_y, self.pad_delta_z)
                    norm_dp = dp_m.Norm()

                    # 2. Update Master Omni pose via Omni IK
                    if self.omni_ik is not None:
                        target_p_m = self.anchor_omni_p + dp_m
                        target_f_m = kdl.Frame(self.anchor_omni_R, target_p_m)
                        seed_m = kdl.JntArray(6)
                        for i, j in enumerate(OMNI_JOINTS):
                            seed_m[i] = self.master_positions.get(j, 0.0)
                        sol_m = kdl.JntArray(6)
                        self.omni_ik.CartToJnt(seed_m, target_f_m, sol_m)
                        for i, j in enumerate(OMNI_JOINTS):
                            self.master_positions[j] = sol_m[i]
                            self.master_sliders[j].blockSignals(True)
                            self.master_sliders[j].setValue(int(sol_m[i] * 100))
                            self.master_sliders[j].blockSignals(False)
                        self.refresh_master_ui()
                        self.ros_node.publish_master(self.master_positions)
                    f_omni = self._solve_omni_fk(self.master_positions)
                else:
                    # Driven by Master joint sliders
                    f_omni = self._solve_omni_fk(self.master_positions)
                    dp_m = f_omni.p - self.anchor_omni_p
                    norm_dp = dp_m.Norm()

                # Direct 1:1 World frame alignment & scaling
                # Left/Right: +X_slave = +X_master
                # Forward/Back: +Y_slave = +Y_master
                # Up/Down: +Z_slave = +Z_master
                dp_s = kdl.Vector(
                    self.motion_scale * dp_m.x(),
                    self.motion_scale * dp_m.y(),
                    self.motion_scale * dp_m.z()
                )

                # 3. Target slave end-effector position
                target_p = self.anchor_omy_p + dp_s

                # Workspace boundary protection
                r_xy = math.sqrt(target_p.x()**2 + target_p.y()**2)
                if r_xy > 0.48:
                    target_p[0] = target_p.x() * (0.48 / r_xy)
                    target_p[1] = target_p.y() * (0.48 / r_xy)
                elif r_xy < 0.12 and r_xy > 1e-4:
                    target_p[0] = target_p.x() * (0.12 / r_xy)
                    target_p[1] = target_p.y() * (0.12 / r_xy)
                if target_p.z() < 0.05:
                    target_p[2] = 0.05

                target_frame = kdl.Frame(self.anchor_omy_R, target_p)

                # 4. Solve IK for Slave using PyKDL LMA solver
                seed_s = kdl.JntArray(6)
                for i, j in enumerate(OMY_JOINTS):
                    seed_s[i] = self.slave_positions.get(j, 0.0)
                sol_s = kdl.JntArray(6)
                self.omy_ik.CartToJnt(seed_s, target_frame, sol_s)

                reached_s = kdl.Frame()
                self.omy_fk.JntToCart(sol_s, reached_s)
                pos_err_s = (reached_s.p - target_p).Norm()

                if pos_err_s <= 0.015:  # 15 mm acceptance
                    for i, j in enumerate(OMY_JOINTS):
                        self.slave_positions[j] = sol_s[i]
                    self.lbl_ik_status.setText(f"PyKDL LMA · Optimal ({pos_err_s*1000:.1f} mm)")
                    self.lbl_ik_status.setStyleSheet(
                        "color: #30D158; font-family: 'SF Mono', 'Menlo', monospace; font-size: 12px; font-weight: 600; border: none; background: transparent;"
                    )
                else:
                    self.lbl_ik_status.setText(f"PyKDL LMA · Boundary ({pos_err_s*1000:.1f} mm)")
                    self.lbl_ik_status.setStyleSheet(
                        "color: #FF9F0A; font-family: 'SF Mono', 'Menlo', monospace; font-size: 12px; font-weight: 600; border: none; background: transparent;"
                    )

                # 5. Publish slave joints to ROS
                self.ros_node.publish_slave(self.slave_positions, self.gripper_position)
                self.refresh_slave_ui()

                # 6. Update 3D Telemetry labels
                f_omy_curr = self._solve_omy_fk(self.slave_positions)
                self.lbl_master_ee.setText(
                    f"X: {f_omni.p.x():+5.3f}  Y: {f_omni.p.y():+5.3f}  Z: {f_omni.p.z():+5.3f} m"
                )
                self.lbl_delta_ee.setText(
                    f"ΔX: {dp_m.x()*1000:+4.0f}  ΔY: {dp_m.y()*1000:+4.0f}  ΔZ: {dp_m.z()*1000:+4.0f} mm"
                )
                self.lbl_slave_ee.setText(
                    f"X: {f_omy_curr.p.x():+5.3f}  Y: {f_omy_curr.p.y():+5.3f}  Z: {f_omy_curr.p.z():+5.3f} m"
                )

        except Exception as e:
            print(f"[Control UI] Teleop step exception: {e}")

    def closeEvent(self, event):
        self.close_all_rviz()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    ui = TeleopControlUI()
    ui.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
