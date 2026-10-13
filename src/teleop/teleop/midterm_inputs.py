"""Adapt the recorded Omni joint names and finger aperture to the local model."""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64


MASTER_JOINTS = ['waist', 'shoulder', 'elbow', 'yaw', 'pitch', 'roll']


def ordered_positions(msg, names):
    """Read by name, rejecting ambiguous, missing, or non-finite samples."""
    if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
        raise ValueError('JointState names and positions must be unique and paired')
    values = dict(zip(msg.name, msg.position))
    if any(name not in values or not math.isfinite(values[name]) for name in names):
        raise ValueError('JointState is missing required joints or has non-finite positions')
    return [values[name] for name in names]


def gripper_command(angle, open_angle, closed_angle):
    """Map master aperture (zero = closed) to RH-P12 (zero = open)."""
    if not all(math.isfinite(v) for v in (angle, open_angle, closed_angle)):
        raise ValueError('Gripper calibration and input must be finite')
    if open_angle <= closed_angle:
        raise ValueError('gripper_open_angle must exceed gripper_closed_angle')
    fraction = (open_angle - angle) / (open_angle - closed_angle)
    return 1.13514578304 * max(0.0, min(1.0, fraction))


class MidtermInputs(Node):
    """Keep raw bag topics untouched; publish canonical joints for FK and RViz."""

    def __init__(self, **kwargs):
        super().__init__('midterm_inputs', **kwargs)
        self.declare_parameter('master', 'omni1')
        self.declare_parameter('gripper_open_angle', math.pi / 4)
        self.declare_parameter('gripper_closed_angle', 0.0)
        master = self.get_parameter('master').value
        self.recorded_names = [f'{master}_m{i}' for i in range(1, 7)]
        self.gripper_names = [f'{master}_m7', f'{master}_m8']
        self.fingers = [0.0, 0.0]
        self.open_angle = float(self.get_parameter('gripper_open_angle').value)
        self.closed_angle = float(self.get_parameter('gripper_closed_angle').value)
        gripper_command(0.0, self.open_angle, self.closed_angle)
        self.joints_pub = self.create_publisher(JointState, 'model_joint_states', 10)
        self.gripper_pub = self.create_publisher(Float64, 'gripper_command', 10)
        self.create_subscription(JointState, 'joint_states', self._joints, qos_profile_sensor_data)
        self.create_subscription(JointState, 'gripper/joint_states',
                                 self._gripper, qos_profile_sensor_data)

    def _joints(self, msg):
        try:
            names = MASTER_JOINTS if set(MASTER_JOINTS).issubset(msg.name) else self.recorded_names
            values = ordered_positions(msg, names)
        except ValueError as error:
            self.get_logger().warning(str(error), throttle_duration_sec=2.0)
            # Invalidate the controller's anchor immediately; do not turn a bad
            # sample into an apparently valid, held master measurement.
            values = [float('nan')] * 6
        self.joints_pub.publish(JointState(
            header=msg.header, name=MASTER_JOINTS + ['master_finger_left', 'master_finger_right'],
            position=values + self.fingers))

    def _gripper(self, msg):
        try:
            angles = ordered_positions(msg, self.gripper_names)
            aperture = (angles[0] - angles[1]) / 2.0
            value = gripper_command(aperture, self.open_angle, self.closed_angle)
        except ValueError as error:
            self.get_logger().warning(str(error), throttle_duration_sec=2.0)
            return
        self.fingers = [max(-1.0, min(1.0, angle)) for angle in angles]
        self.gripper_pub.publish(Float64(data=value))


def main(args=None):
    rclpy.init(args=args)
    node = MidtermInputs()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
