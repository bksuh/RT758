"""Accumulate camera-local delta transforms and visualize the camera in RViz."""
from geometry_msgs.msg import Point, PoseStamped, Transform, TransformStamped
import PyKDL as kdl
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool

from teleop.cartesian_teleop import LATCHED
from teleop.motion_mapping import finite, frame_from_pose
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker


class CameraControl(Node):
    """Apply W_T_C_next = W_T_C * C_delta_T only when camera clutch is ON."""

    def __init__(self, **kwargs):
        super().__init__('camera_control', **kwargs)
        self.declare_parameter('initial_position', [0.0, 0.0, 1.0])
        self.declare_parameter('initial_rpy', [0.0, 0.0, 0.0])
        self.declare_parameter('clutch_engaged', False)
        xyz = self.get_parameter('initial_position').value
        rpy = self.get_parameter('initial_rpy').value
        if len(xyz) != 3 or len(rpy) != 3 or not finite(xyz + rpy):
            raise ValueError('Camera pose must contain finite xyz/rpy triples')
        self.frame = kdl.Frame(kdl.Rotation.RPY(*rpy), kdl.Vector(*xyz))
        self.engaged = self.get_parameter('clutch_engaged').value
        self.pose_pub = self.create_publisher(PoseStamped, '/camera/pose', LATCHED)
        self.marker_pub = self.create_publisher(Marker, '/camera/marker', LATCHED)
        self.tf = TransformBroadcaster(self)
        self.delta_subscription = self.create_subscription(
            Transform, '/camera/delta_pose', self._on_delta, 10)
        self.create_subscription(Bool, '/clutch/camera', self._on_clutch, 10)
        self.create_timer(0.05, self._publish)

    def _on_clutch(self, msg):
        self.engaged = msg.data

    def _on_delta(self, msg):
        if not self.engaged:
            return
        p, q = msg.translation, msg.rotation
        try:
            delta = frame_from_pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
        except ValueError as error:
            self.get_logger().warning(str(error))
            return
        self.frame = self.frame * delta
        self._publish()

    def _publish(self):
        msg = PoseStamped()
        msg.header.frame_id = 'world'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = list(self.frame.p)
        q = self.frame.M.GetQuaternion()
        (msg.pose.orientation.x, msg.pose.orientation.y,
         msg.pose.orientation.z, msg.pose.orientation.w) = q
        self.pose_pub.publish(msg)
        transform = TransformStamped()
        transform.header = msg.header
        transform.child_frame_id = 'teleop_camera'
        transform.transform.translation.x = msg.pose.position.x
        transform.transform.translation.y = msg.pose.position.y
        transform.transform.translation.z = msg.pose.position.z
        transform.transform.rotation = msg.pose.orientation
        self.tf.sendTransform(transform)
        marker = Marker()
        marker.header = msg.header
        marker.ns = 'camera'
        marker.id = 0
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.pose = msg.pose
        marker.scale.x = 0.007
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = (1.0, 0.8, 0.1, 1.0)
        corners = [(-0.09, -0.06, 0.15), (0.09, -0.06, 0.15),
                   (0.09, 0.06, 0.15), (-0.09, 0.06, 0.15)]
        for i, corner in enumerate(corners):
            for xyz in [(0.0, 0.0, 0.0), corner, corner, corners[(i + 1) % 4]]:
                marker.points.append(Point(x=xyz[0], y=xyz[1], z=xyz[2]))
        self.marker_pub.publish(marker)


def main(args=None):
    rclpy.init(args=args)
    node = CameraControl()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
