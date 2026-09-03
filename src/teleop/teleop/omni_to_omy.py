"""Teleoperate the omy_f3m arm with the omni stylus pose.

The omni end-effector (``stylus``) pose is read through forward kinematics,
the motion since the clutch was engaged is scaled up to the much larger
omy_f3m workspace, and inverse kinematics turns the resulting target pose
back into ``joint1``..``joint6``.  The gripper has no counterpart on the omni,
so it is driven separately through ``~/gripper``.

Topics
------
``/omni/joint_states``   (in)  source arm pose
``/omni/robot_description``  (in)  source model
``/omy/robot_description``   (in)  target model
``/omy/joint_states``    (out) commanded arm + gripper position
``~/clutch``             (in)  Bool, False freezes the target and re-anchors
``~/gripper``            (in)  Float64, gripper opening in radians
"""

import math

import PyKDL as kdl
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String

from teleop.urdf_kdl import UrdfModel

LATCHED = QoSProfile(
    depth=1,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    reliability=QoSReliabilityPolicy.RELIABLE,
)


class OmniToOmy(Node):

    def __init__(self):
        super().__init__('omni_to_omy_teleop')

        self.declare_parameter('position_scale', 5.0)
        self.declare_parameter('publish_rate', 50.0)
        self.declare_parameter('source_root', 'base')
        self.declare_parameter('source_tip', 'stylus')
        self.declare_parameter('target_root', 'world')
        self.declare_parameter('target_tip', 'end_effector_link')
        self.declare_parameter('target_home', [0.0, -0.6, 1.2, 0.0, 0.9, 0.0])
        self.declare_parameter('gripper_joint', 'rh_r1_joint')
        self.declare_parameter('orientation_enabled', True)
        self.declare_parameter('ik_position_tolerance', 0.002)

        self.scale = self.get_parameter('position_scale').value
        self.gripper_joint = self.get_parameter('gripper_joint').value
        self.use_orientation = self.get_parameter('orientation_enabled').value
        self.ik_tol = self.get_parameter('ik_position_tolerance').value

        self.src = None          # (chain, joint names, fk solver)
        self.dst = None          # (chain, joint names, fk solver, ik solver)
        self.q_src = None        # latest omni joint positions
        self.anchor = None       # (source frame, target frame) at clutch engage
        self.q_dst = None        # last accepted omy solution
        self.engaged = True
        self.gripper = 0.0
        self.ik_failures = 0

        self.create_subscription(
            JointState, '/omni/joint_states', self._on_source_joints, 10)
        self.create_subscription(
            Bool, '~/clutch', self._on_clutch, 10)
        self.create_subscription(
            Float64, '~/gripper', self._on_gripper, 10)
        self.create_subscription(
            String, '/omni/robot_description', self._on_source_urdf, LATCHED)
        self.create_subscription(
            String, '/omy/robot_description', self._on_target_urdf, LATCHED)

        self.pub = self.create_publisher(JointState, '/omy/joint_states', 10)
        period = 1.0 / float(self.get_parameter('publish_rate').value)
        self.create_timer(period, self._tick)

        self.get_logger().info(
            f'waiting for robot descriptions (position_scale={self.scale})')

    # ---------------------------------------------------------------- models

    def _on_source_urdf(self, msg):
        if self.src is not None:
            return
        model = UrdfModel(msg.data)
        chain, names, _, _ = model.chain(
            self.get_parameter('source_root').value,
            self.get_parameter('source_tip').value)
        self.src = (chain, names, kdl.ChainFkSolverPos_recursive(chain))
        self.get_logger().info(f'source chain: {len(names)} joints {names}')

    def _on_target_urdf(self, msg):
        if self.dst is not None:
            return
        model = UrdfModel(msg.data)
        chain, names, lower, upper = model.chain(
            self.get_parameter('target_root').value,
            self.get_parameter('target_tip').value)
        self.dst = (chain, names,
                    kdl.ChainFkSolverPos_recursive(chain),
                    kdl.ChainIkSolverPos_LMA(chain))
        home = list(self.get_parameter('target_home').value)
        if len(home) != len(names):
            self.get_logger().warn(
                f'target_home has {len(home)} values for {len(names)} joints; using zeros')
            home = [0.0] * len(names)
        self.q_dst = home
        self.get_logger().info(f'target chain: {len(names)} joints {names}')

    # ---------------------------------------------------------------- inputs

    def _on_source_joints(self, msg):
        if self.src is None:
            return
        lookup = dict(zip(msg.name, msg.position))
        try:
            self.q_src = [lookup[n] for n in self.src[1]]
        except KeyError:
            self.q_src = None

    def _on_clutch(self, msg):
        if msg.data == self.engaged:
            return
        self.engaged = msg.data
        if self.engaged:
            self.anchor = None          # re-anchor on the next tick
            self.get_logger().info('clutch engaged - re-anchored')
        else:
            self.get_logger().info('clutch released - target frozen')

    def _on_gripper(self, msg):
        self.gripper = float(msg.data)

    # ------------------------------------------------------------------ loop

    def _fk(self, solver, q):
        ja = kdl.JntArray(len(q))
        for i, v in enumerate(q):
            ja[i] = v
        frame = kdl.Frame()
        solver.JntToCart(ja, frame)
        return frame


    def _solve_ik(self, target):
        """Solve IK and accept on the measured FK error, not the return code.

        KDL's LMA solver reports failure (-101) for solutions that are in fact
        accurate to a few microns, so the return code alone is useless here.
        """
        _, names, fk, ik = self.dst
        seed = kdl.JntArray(len(names))
        for i, v in enumerate(self.q_dst):
            seed[i] = v
        sol = kdl.JntArray(len(names))
        ik.CartToJnt(seed, target, sol)
        reached = kdl.Frame()
        fk.JntToCart(sol, reached)
        if (reached.p - target.p).Norm() > self.ik_tol:
            return None
        return [sol[i] for i in range(len(names))]

    def _reach_toward(self, origin, target):
        """Take the furthest reachable point on the way from origin to target."""
        rot = (origin.M.Inverse() * target.M).GetRot()
        angle = rot.Norm()
        for frac in (0.75, 0.5, 0.25):
            turned = (origin.M * kdl.Rotation.Rot(rot / angle, angle * frac)
                      if angle > 1e-9 else origin.M)
            probe = kdl.Frame(turned, origin.p + frac * (target.p - origin.p))
            q = self._solve_ik(probe)
            if q is not None:
                return q
        return None

    def _tick(self):
        if self.src is None or self.dst is None or self.q_src is None:
            return

        _, _, src_fk = self.src
        _, dst_names, dst_fk, _ = self.dst

        if self.engaged:
            x_src = self._fk(src_fk, self.q_src)
            if self.anchor is None:
                self.anchor = (x_src, self._fk(dst_fk, self.q_dst))
                self.get_logger().info('anchored to current pose')
            x_src0, x_dst0 = self.anchor

            target = kdl.Frame()
            target.p = x_dst0.p + self.scale * (x_src.p - x_src0.p)
            if self.use_orientation:
                target.M = (x_src.M * x_src0.M.Inverse()) * x_dst0.M
            else:
                target.M = x_dst0.M

            q = self._solve_ik(target)
            if q is None:
                # Out of reach: go as far along the way as the arm can.
                q = self._reach_toward(x_dst0, target)
            if q is not None:
                self.q_dst = q
            else:
                self.ik_failures += 1
                if self.ik_failures % 100 == 1:
                    self.get_logger().warn(
                        f'target unreachable ({self.ik_failures} so far); holding pose')

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(dst_names) + [self.gripper_joint]
        msg.position = [float(v) for v in self.q_dst] + [self.gripper]
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = OmniToOmy()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
