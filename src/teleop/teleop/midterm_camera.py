"""World-pose replay or master deltas, with clutch-relative camera output."""
from copy import deepcopy
import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, TransformStamped
import PyKDL as kdl
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Bool

from teleop.camera_control import CameraControl
from teleop.master_camera_mapping import MasterCameraMapping
from teleop.midterm_inputs import ordered_positions
from teleop.midterm_model import master_description
from teleop.motion_mapping import finite, frame_from_pose


def look_at(position, target):
    """Optical +Z forward, +X image-right, +Y image-down; world +Z is up."""
    if len(position) != 3 or len(target) != 3 or not finite([*position, *target]):
        raise ValueError('Camera position and target must be finite xyz triples')
    forward = kdl.Vector(*(b - a for a, b in zip(position, target)))
    if forward.Norm() < 1e-9:
        raise ValueError('Camera look-at target must differ from its position')
    forward.Normalize()
    right = forward * kdl.Vector(0.0, 0.0, 1.0)
    if right.Norm() < 1e-9:
        raise ValueError('Camera look-at direction is parallel to world up')
    right.Normalize()
    down = forward * right
    return kdl.Frame(kdl.Rotation(right, down, forward), kdl.Vector(*position))


def default_intrinsics(width=640, height=480, horizontal_fov=80.0):
    info = CameraInfo(width=width, height=height, distortion_model='plumb_bob')
    f = width / (2 * math.tan(math.radians(horizontal_fov) / 2))
    info.k = [f, 0.0, width / 2, 0.0, f, height / 2, 0.0, 0.0, 1.0]
    info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.p = [f, 0.0, width / 2, 0.0, 0.0, f, height / 2, 0.0, 0.0, 0.0, 1.0, 0.0]
    info.d = [0.0] * 5
    return info


class MidtermCamera(CameraControl):
    """T(t) = T0 * delta(t); T0 changes only on a camera-clutch rising edge."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.destroy_subscription(self.delta_subscription)
        self.declare_parameter('camera_source', 'master')
        self.declare_parameter('look_at_target', [0.0, -0.28, 0.43])
        self.source = self.get_parameter('camera_source').value
        if self.source not in ('pose', 'master'):
            raise ValueError('camera_source must be pose or master')
        self.frame = look_at(self.get_parameter('initial_position').value,
                             self.get_parameter('look_at_target').value)
        self.reference = kdl.Frame(self.frame)
        self.info = default_intrinsics()
        self.blank = bytes([238]) * (self.info.width * self.info.height * 3)
        self.delta_pub = self.create_publisher(TransformStamped, '/camera/delta_cmd', 10)
        self.info_pub = self.create_publisher(
            CameraInfo, '/midterm/virtual_camera/camera_info', 10)
        self.image_pub = self.create_publisher(Image, '/midterm/virtual_camera/image_raw', 10)
        self.mapping = None
        if self.source == 'pose':
            self.create_subscription(PoseStamped, '/camera/pose_cmd', self._on_pose_cmd,
                                     qos_profile_sensor_data)
        else:
            path = Path(get_package_share_directory('omni_description')) / 'urdf/omni.urdf'
            defaults = {
                'master_description': master_description(path.read_text()),
                'camera_translation_scale': 1.0, 'camera_rotation_scale': -0.5,
                'camera_joint_signs': [1.0, 1.0, 1.0, 1.0, 1.0, -1.0],
                'camera_tip_offset': [0.0, -0.0525, 0.0],
                'camera_translation_rpy': [math.pi / 2, 0.0, math.pi],
                'camera_rotation_rpy': [-math.pi / 2, 0.0, 0.0],
            }
            for key, value in defaults.items():
                self.declare_parameter(key, value)
            values = {key: self.get_parameter(key).value for key in defaults}
            self.mapping = MasterCameraMapping(
                values.pop('master_description'),
                **{key.removeprefix('camera_'): value for key, value in values.items()})
            self.mapping.set_clutch(self.engaged)
            self.create_subscription(JointState, '/omni2/joint_states', self._on_master,
                                     qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/virtual_camera/camera_info',
                                 self._on_info, qos_profile_sensor_data)
        self._publish()

    def _on_clutch(self, msg: Bool):
        if msg.data == self.engaged:
            return
        self.engaged = msg.data
        if self.mapping is not None:
            self.mapping.set_clutch(self.engaged)
        if self.engaged:
            self.reference = kdl.Frame(self.frame)
            self._publish_delta()

    def _on_pose_cmd(self, msg: PoseStamped):
        if self.source != 'pose' or not self.engaged:
            return
        if msg.header.frame_id != 'world':
            self.get_logger().warning('camera/pose_cmd must be expressed in world',
                                      throttle_duration_sec=2.0)
            return
        p, q = msg.pose.position, msg.pose.orientation
        try:
            self.frame = frame_from_pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
        except ValueError as error:
            self.get_logger().warning(str(error), throttle_duration_sec=2.0)
            return
        self._publish()

    def _on_delta(self, msg):
        # Midterm master input is processed directly at its incoming sample rate.
        # External /camera/delta_pose would apply a second, competing increment.
        pass

    def _on_master(self, msg):
        if self.mapping is None:
            return
        try:
            names = (self.mapping.names if set(self.mapping.names).issubset(msg.name)
                     else [f'omni2_m{i}' for i in range(1, 7)])
            values = ordered_positions(msg, names)
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if stamp == 0.0:
                stamp = self.get_clock().now().nanoseconds * 1e-9
            delta = self.mapping.update(values, stamp)
        except ValueError as error:
            self.mapping.invalidate()
            self.get_logger().warning(str(error), throttle_duration_sec=2.0)
            return
        if delta is not None:
            self.frame = self.frame * delta
            self._publish_delta()
        # Pose/TF and the much larger background image use the 20 Hz timer.

    def _on_info(self, msg):
        if (not 0 < msg.width <= 4096 or not 0 < msg.height <= 4096 or
                not finite([*msg.k, *msg.p, *msg.r, *msg.d]) or
                msg.k[0] <= 0 or msg.k[4] <= 0 or msg.p[0] <= 0 or msg.p[5] <= 0):
            self.get_logger().warning('Invalid virtual camera intrinsics',
                                      throttle_duration_sec=2.0)
            return
        if (msg.width, msg.height) != (self.info.width, self.info.height):
            self.blank = bytes([238]) * (msg.width * msg.height * 3)
        self.info = deepcopy(msg)

    def _publish_delta(self):
        delta = self.reference.Inverse() * self.frame
        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        # This is a measurement, not a TF edge: the parent is a frozen frame
        # at clutch engagement, not the continuously moving optical frame.
        msg.header.frame_id = 'teleop_camera_clutch_start'
        msg.child_frame_id = 'teleop_camera'
        (msg.transform.translation.x, msg.transform.translation.y,
         msg.transform.translation.z) = delta.p
        (msg.transform.rotation.x, msg.transform.rotation.y,
         msg.transform.rotation.z, msg.transform.rotation.w) = delta.M.GetQuaternion()
        self.delta_pub.publish(msg)

    def _publish(self):
        super()._publish()
        if self.engaged:
            self._publish_delta()
        info = deepcopy(self.info)
        info.header.stamp = self.get_clock().now().to_msg()
        info.header.frame_id = 'teleop_camera_optical_frame'
        self.info_pub.publish(info)
        # RViz Camera display renders the robot geometry over this neutral
        # background, using the actual CameraInfo projection and zoom factor.
        self.image_pub.publish(Image(header=info.header, width=info.width, height=info.height,
                                     encoding='rgb8', step=info.width * 3, data=self.blank))


def main(args=None):
    rclpy.init(args=args)
    node = MidtermCamera()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
