"""HW4/HW5 Cartesian controller for one simulated Omni/OMY pair."""
import math
import time

from geometry_msgs.msg import PoseStamped
import PyKDL as kdl
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty, Float64, String

from teleop.motion_mapping import clamp_workspace, finite, frame_from_pose, MotionMapping
from teleop.urdf_kdl import UrdfModel

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class CartesianTeleopNode(Node):
    """Publish one slave command stream; topics are remappable for dual arms."""

    def __init__(self):
        super().__init__('cartesian_teleop_node')
        defaults = {
            'position_scale': 1.5, 'publish_rate': 50.0,
            'source_root': 'base', 'source_tip': 'stylus',
            'target_root': 'world', 'target_tip': 'end_effector_link',
            'target_home': [0.0, -0.6, 1.2, 0.0, 0.9, 0.0],
            'gripper_joint': 'rh_r1_joint', 'orientation_mode': 'absolute',
            'ik_tolerance': 0.002, 'ik_rotation_tolerance': 0.02,
            'camera_enabled': False, 'input_timeout': 0.5,
            'workspace_min': [-0.65, -0.65, 0.05],
            'workspace_max': [0.65, 0.65, 0.95],
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        def value(name):
            return self.get_parameter(name).value

        mode = value('orientation_mode')
        if mode not in ('absolute', 'follow', 'fixed'):
            raise ValueError('orientation_mode must be absolute, follow, or fixed')
        self.mapper = MotionMapping(float(value('position_scale')), mode != 'fixed')
        self.mapper.set_scale(self.mapper.scale)
        self.ik_tol = float(value('ik_tolerance'))
        self.rot_tol = float(value('ik_rotation_tolerance'))
        self.bounds = (value('workspace_min'), value('workspace_max'))
        if (any(len(b) != 3 for b in self.bounds) or
                not finite(self.bounds[0] + self.bounds[1]) or
                any(a >= b for a, b in zip(*self.bounds))):
            raise ValueError('Workspace bounds must be finite ordered xyz triples')
        self.src = self.dst = self.q_src = self.q_dst = None
        self.last_master = None
        self.last_input = 0.0
        self.timeout = float(value('input_timeout'))
        self.clutch_engaged = True
        self.gripper = 0.0
        self.gripper_joint = value('gripper_joint')
        self.camera_enabled = bool(value('camera_enabled'))
        self.camera_ready = not self.camera_enabled
        self.status = None
        self.pub_slave = self.create_publisher(JointState, '/omy/joint_states', 10)
        self.pub_status = self.create_publisher(String, '/teleop/status', LATCHED)
        self.create_subscription(JointState, '/omni/joint_states',
                                 self._on_master_joints, qos_profile_sensor_data)
        self.create_subscription(String, '/omni/robot_description',
                                 self._on_source_urdf, LATCHED)
        self.create_subscription(String, '/omy/robot_description',
                                 self._on_target_urdf, LATCHED)
        # Volatile reader accepts both GUI events and continuously streamed pedals.
        self.create_subscription(Bool, '/teleop/clutch', self._on_clutch, 10)
        self.create_subscription(Empty, '/teleop/reanchor', self._on_reanchor, 10)
        self.create_subscription(Float64, '/teleop/gripper', self._on_gripper, 10)
        self.create_subscription(Float64, '/teleop/scale', self._on_scale, 10)
        if self.camera_enabled:
            self.create_subscription(PoseStamped, '/camera/pose', self._on_camera, LATCHED)
        rate = float(value('publish_rate'))
        if rate <= 0 or self.timeout <= 0 or self.ik_tol <= 0 or self.rot_tol <= 0:
            raise ValueError('Rates, timeout, and IK tolerances must be positive')
        self.create_timer(1.0 / rate, self._tick)
        self._set_status('waiting for robot descriptions / master input')

    def _set_status(self, status):
        if status != self.status:
            self.status = status
            self.pub_status.publish(String(data=status))
            self.get_logger().info(status)

    def _on_source_urdf(self, msg):
        if self.src is not None:
            return
        chain, names, lower, upper = UrdfModel(msg.data).chain(
            self.get_parameter('source_root').value,
            self.get_parameter('source_tip').value)
        # PyKDL solvers borrow the chain; keep it alive for the node lifetime.
        self.source_chain = chain
        self.src = (names, kdl.ChainFkSolverPos_recursive(chain), lower, upper)

    def _on_target_urdf(self, msg):
        if self.dst is not None:
            return
        chain, names, lower, upper = UrdfModel(msg.data).chain(
            self.get_parameter('target_root').value,
            self.get_parameter('target_tip').value)
        self.target_chain = chain
        self.dst = (names, kdl.ChainFkSolverPos_recursive(chain),
                    kdl.ChainIkSolverPos_LMA(chain), lower, upper)
        home = list(self.get_parameter('target_home').value)
        if (len(home) != len(names) or not finite(home) or
                any(not lo <= q <= hi for q, lo, hi in zip(home, lower, upper))):
            raise ValueError('target_home must match the slave chain and joint limits')
        self.q_dst = home
        _, outside = clamp_workspace(self._fk(self.dst[1], home), *self.bounds)
        if outside:
            raise ValueError('target_home is outside workspace bounds')

    def _on_master_joints(self, msg):
        if self.src is None:
            return
        lookup = dict(zip(msg.name, msg.position))
        names, _, lower, upper = self.src
        q = [lookup.get(name, float('nan')) for name in names]
        if (len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name) or
                not finite(q) or
                any(not lo - 1e-6 <= v <= hi + 1e-6 for v, lo, hi in zip(q, lower, upper))):
            self.q_src = None
            self.mapper.anchor = None
            self._set_status('invalid master input: holding slave; check names / limits')
            return
        self.q_src = q
        self.last_input = time.monotonic()

    def _on_clutch(self, msg):
        if self.clutch_engaged == msg.data:
            return
        self.clutch_engaged = msg.data
        self.mapper.anchor = None
        self._set_status('clutch ON: re-indexing' if msg.data else 'clutch OFF: holding slave')

    def _on_reanchor(self, msg):
        self.mapper.anchor = None

    def _on_scale(self, msg):
        try:
            self.mapper.set_scale(msg.data)
        except ValueError as error:
            self.get_logger().warning(str(error))

    def _on_gripper(self, msg):
        if math.isfinite(msg.data) and self.clutch_engaged:
            self.gripper = max(0.0, min(1.13514578304, msg.data))

    def _on_camera(self, msg):
        if msg.header.frame_id != 'world':
            self.get_logger().warning('camera/pose must be expressed in world')
            return
        p, q = msg.pose.position, msg.pose.orientation
        try:
            frame = frame_from_pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
        except ValueError as error:
            self.get_logger().warning(str(error))
            return
        self.mapper.set_camera(frame.M)
        self.camera_ready = True

    @staticmethod
    def _fk(solver, q):
        joints = kdl.JntArray(len(q))
        for i, value in enumerate(q):
            joints[i] = value
        frame = kdl.Frame()
        solver.JntToCart(joints, frame)
        return frame

    def _solve_ik(self, target):
        names, fk, ik, lower, upper = self.dst
        seed, result = kdl.JntArray(len(names)), kdl.JntArray(len(names))
        for i, value in enumerate(self.q_dst):
            seed[i] = value
        ik.CartToJnt(seed, target, result)
        # LMA can report -101 even for an accurate solution. Verify both pose
        # errors ourselves, and choose the equivalent angle nearest the seed.
        q = []
        for i, previous in enumerate(self.q_dst):
            angle = result[i]
            if not math.isfinite(angle):
                return None
            angle += 2 * math.pi * round((previous - angle) / (2 * math.pi))
            if not lower[i] <= angle <= upper[i]:
                return None
            q.append(angle)
        reached = self._fk(fk, q)
        _, outside = clamp_workspace(reached, *self.bounds)
        if (outside or (reached.p - target.p).Norm() > self.ik_tol or
                (reached.M.Inverse() * target.M).GetRot().Norm() > self.rot_tol):
            return None
        return q

    def _tick(self):
        if self.dst is None:
            return
        if self.q_src is not None and time.monotonic() - self.last_input > self.timeout:
            self.q_src = None
            self.mapper.anchor = None
            self._set_status('master input timed out: holding slave')
        if self.src is not None and self.q_src is not None and self.camera_ready:
            master = self._fk(self.src[1], self.q_src)
            slave = self._fk(self.dst[1], self.q_dst)
            if not self.clutch_engaged:
                self.mapper.reindex(master, slave)
            elif self.mapper.anchor is None:
                # No IK on re-index: camera/clutch/scale changes alone cannot move the arm.
                self.mapper.reindex(master, slave)
                self._set_status('tracking')
            elif self.last_master != self.q_src:
                target = self.mapper.target(master, slave)
                target, bounded = clamp_workspace(target, *self.bounds)
                q = self._solve_ik(target)
                if q is not None:
                    self.q_dst = q
                if q is None or bounded:
                    # Drop unreachable displacement; the next small reverse movement
                    # responds immediately instead of accumulating a large dead zone.
                    self.mapper.reindex(master, self._fk(self.dst[1], self.q_dst))
                    self._set_status('workspace / IK boundary: re-indexed for recovery')
                else:
                    self._set_status('tracking')
            self.last_master = list(self.q_src)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.dst[0]) + [self.gripper_joint]
        msg.position = [float(q) for q in self.q_dst] + [self.gripper]
        self.pub_slave.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = CartesianTeleopNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
