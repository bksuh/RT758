"""Standard joint-state publisher sliders with clutch and HW5 camera controls."""
import math
import signal
import sys

from geometry_msgs.msg import Transform
from joint_state_publisher.joint_state_publisher import JointStatePublisher
from joint_state_publisher_gui.joint_state_publisher_gui import JointStatePublisherGui
import PyKDL as kdl
from python_qt_binding.QtCore import QTimer
from python_qt_binding.QtWidgets import (
    QApplication, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton,
)
import rclpy
from std_msgs.msg import Bool, Empty, Float64, String

from teleop.cartesian_teleop import LATCHED


class MasterGui(JointStatePublisherGui):
    """Keep the upstream slider implementation and publish control events."""

    def __init__(self, jsp):
        if not jsp.has_parameter('show_camera_controls'):
            jsp.declare_parameter('show_camera_controls', False)
        if not jsp.has_parameter('position_scale'):
            jsp.declare_parameter('position_scale', 1.5)
        super().__init__(f'Omni master {jsp.get_namespace()} - HW teleoperation', jsp)
        self.clutch_pub = jsp.create_publisher(Bool, 'clutch', 10)
        self.reanchor_pub = jsp.create_publisher(Empty, 'reanchor', 10)
        self.gripper_pub = jsp.create_publisher(Float64, 'gripper', 10)
        self.scale_pub = jsp.create_publisher(Float64, 'scale', 10)
        self.clutch_button = QPushButton()
        self.clutch_button.setCheckable(True)
        self.clutch_button.setChecked(True)
        self._clutch_state(Bool(data=True))
        self.clutch_button.clicked.connect(self._toggle_clutch)
        self.main_layout.insertWidget(0, self.clutch_button)
        hint = QLabel('OFF: hold OMY and reposition master. ON: resume without a jump.')
        hint.setWordWrap(True)
        self.main_layout.insertWidget(1, hint)
        jsp.create_subscription(Bool, 'clutch', self._clutch_state, 10)
        self.status_label = QLabel('Waiting for controller...')
        self.status_label.setWordWrap(True)
        self.main_layout.insertWidget(2, self.status_label)
        jsp.create_subscription(String, 'status',
                                lambda msg: self.status_label.setText(msg.data), LATCHED)
        reindex = QPushButton('Re-index here (keep slave pose)')
        reindex.clicked.connect(lambda: self.reanchor_pub.publish(Empty()))
        self.main_layout.addWidget(reindex)
        row = QHBoxLayout()
        row.addWidget(QLabel('Motion scale'))
        scale = QDoubleSpinBox()
        scale.setRange(0.1, 5.0)
        scale.setSingleStep(0.1)
        scale.setValue(float(jsp.get_parameter('position_scale').value))
        scale.valueChanged.connect(lambda v: self.scale_pub.publish(Float64(data=v)))
        row.addWidget(scale)
        row.addWidget(QLabel('Gripper (rad)'))
        self.gripper = QDoubleSpinBox()
        self.gripper.setRange(0.0, 1.135)
        self.gripper.setSingleStep(0.05)
        self.gripper.valueChanged.connect(lambda v: self.gripper_pub.publish(Float64(data=v)))
        row.addWidget(self.gripper)
        self.main_layout.addLayout(row)
        if jsp.get_parameter('show_camera_controls').value:
            self._add_camera_controls()
        self.resize(680, 820)

    def _clutch_state(self, msg):
        self.clutch_button.setChecked(msg.data)
        self.clutch_button.setText('Clutch ON - following (click to HOLD)' if msg.data
                                   else 'Clutch OFF - holding (click to FOLLOW)')
        self.clutch_button.setStyleSheet(
            'background: #238636; color: white; padding: 10px;' if msg.data
            else 'background: #a65f00; color: white; padding: 10px;')
        if hasattr(self, 'gripper'):
            self.gripper.setEnabled(msg.data)

    def _toggle_clutch(self, enabled):
        msg = Bool(data=enabled)
        self._clutch_state(msg)
        self.clutch_pub.publish(msg)

    def _add_camera_controls(self):
        self.camera_pub = self.jsp.create_publisher(Transform, '/camera/delta_pose', 10)
        self.camera_clutch_pub = self.jsp.create_publisher(Bool, '/clutch/camera', 10)
        self.camera_button = QPushButton('Camera clutch OFF')
        self.camera_button.setCheckable(True)
        self.camera_button.clicked.connect(
            lambda on: self.camera_clutch_pub.publish(Bool(data=on)))
        self.jsp.create_subscription(Bool, '/clutch/camera', self._camera_clutch_state, 10)
        self.main_layout.addWidget(self.camera_button)
        self.main_layout.addWidget(QLabel('Camera-local steps: 2 cm / 5 degrees'))
        for rotation, labels in [(False, ('X', 'Y', 'Z')), (True, ('Roll', 'Pitch', 'Yaw'))]:
            row = QHBoxLayout()
            for axis, label in enumerate(labels):
                for sign in (-1, 1):
                    button = QPushButton(f'{label} {"+" if sign > 0 else "-"}')
                    button.clicked.connect(
                        lambda _, a=axis, s=sign, r=rotation: self._camera_step(a, s, r))
                    row.addWidget(button)
            self.main_layout.addLayout(row)

    def _camera_clutch_state(self, msg):
        self.camera_button.setChecked(msg.data)
        self.camera_button.setText('Camera clutch ON' if msg.data else 'Camera clutch OFF')

    def _camera_step(self, axis, sign, rotation):
        delta = Transform()
        delta.rotation.w = 1.0
        if rotation:
            angles = [0.0, 0.0, 0.0]
            angles[axis] = sign * math.radians(5)
            q = kdl.Rotation.RPY(*angles).GetQuaternion()
            delta.rotation.x, delta.rotation.y, delta.rotation.z, delta.rotation.w = q
        else:
            setattr(delta.translation, ('x', 'y', 'z')[axis], sign * 0.02)
        self.camera_pub.publish(delta)


def main(args=None):
    rclpy.init(args=args)
    app = QApplication(rclpy.utilities.remove_ros_args(sys.argv))
    jsp = JointStatePublisher(None)
    gui = MasterGui(jsp)
    timer = QTimer()
    timer.timeout.connect(lambda: rclpy.spin_once(jsp, timeout_sec=0.0))
    timer.start(5)
    gui.show()
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    try:
        app.exec_()
    finally:
        timer.stop()
        jsp.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
