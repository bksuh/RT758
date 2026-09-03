#!/usr/bin/env python3
"""
cartesian_teleop.py
Task-Space End-Effector Incremental / Delta Master-Slave Teleoperation.
Course: RT758 Intelligent Robot Manipulation (IRM)

Calculates the master end-effector displacement delta:
  delta_p_m = p_master(t) - p_master(t0)
Applies coordinate frame alignment and scaling:
  delta_p_s = scale * R_align * delta_p_m
Computes slave target end-effector pose:
  p_slave_target = p_slave(t0) + delta_p_s
Solves Slave Inverse Kinematics (IK) using KDL LMA solver seeded with previous joint state.
"""

import math
import numpy as np
import PyKDL as kdl

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String, Empty

from teleop.urdf_kdl import UrdfModel

LATCHED = QoSProfile(
    depth=1,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    reliability=QoSReliabilityPolicy.RELIABLE,
)


class CartesianTeleopNode(Node):

    def __init__(self):
        super().__init__('cartesian_teleop_node')

        # Parameters
        self.declare_parameter('position_scale', 1.5)
        self.declare_parameter('publish_rate', 50.0)
        self.declare_parameter('source_root', 'base')
        self.declare_parameter('source_tip', 'stylus')
        self.declare_parameter('target_root', 'world')
        self.declare_parameter('target_tip', 'end_effector_link')
        self.declare_parameter('target_home', [0.0, -0.6, 1.2, 0.0, 0.9, 0.0])
        self.declare_parameter('gripper_joint', 'rh_r1_joint')
        self.declare_parameter('orientation_mode', 'fixed')  # 'fixed' or 'follow'
        self.declare_parameter('ik_tolerance', 0.005)        # 5 mm tolerance

        self.scale = float(self.get_parameter('position_scale').value)
        self.gripper_joint = self.get_parameter('gripper_joint').value
        self.orientation_mode = self.get_parameter('orientation_mode').value
        self.ik_tol = float(self.get_parameter('ik_tolerance').value)

        # Kinematic chains & solvers
        self.src = None          # (chain, names, fk_solver)
        self.dst = None          # (chain, names, fk_solver, ik_solver)
        self.q_src = None        # latest master joint positions
        self.anchor = None       # (p_src0, R_src0, p_dst0, R_dst0)
        self.q_dst = None        # current slave joint configuration
        self.clutch_engaged = True
        self.gripper = 0.0
        self.ik_failures = 0

        # Subscriptions
        self.create_subscription(JointState, '/omni/joint_states', self._on_master_joints, 10)
        self.create_subscription(Bool, '/teleop/clutch', self._on_clutch, 10)
        self.create_subscription(Empty, '/teleop/reanchor', self._on_reanchor, 10)
        self.create_subscription(Float64, '/teleop/gripper', self._on_gripper, 10)
        self.create_subscription(Float64, '/teleop/scale', self._on_scale, 10)
        self.create_subscription(String, '/omni/robot_description', self._on_source_urdf, LATCHED)
        self.create_subscription(String, '/omy/robot_description', self._on_target_urdf, LATCHED)

        # Publishers
        self.pub_slave = self.create_publisher(JointState, '/omy/joint_states', 10)
        self.pub_debug = self.create_publisher(JointState, '/teleop/ee_positions', 10)

        rate = float(self.get_parameter('publish_rate').value)
        self.create_timer(1.0 / rate, self._tick)

        self.get_logger().info(f'CartesianTeleopNode initialized (scale={self.scale}, rate={rate}Hz)')

    def _on_scale(self, msg: Float64):
        self.scale = max(0.1, min(5.0, msg.data))
        self.get_logger().info(f'Position scale updated to: {self.scale:.2f}')

    def _on_source_urdf(self, msg: String):
        if self.src is not None:
            return
        model = UrdfModel(msg.data)
        chain, names, _, _ = model.chain(
            self.get_parameter('source_root').value,
            self.get_parameter('source_tip').value
        )
        self.src = (chain, names, kdl.ChainFkSolverPos_recursive(chain))
        self.get_logger().info(f'Master kinematic chain ready: {len(names)} joints {names}')

    def _on_target_urdf(self, msg: String):
        if self.dst is not None:
            return
        model = UrdfModel(msg.data)
        chain, names, lower, upper = model.chain(
            self.get_parameter('target_root').value,
            self.get_parameter('target_tip').value
        )
        fk_solver = kdl.ChainFkSolverPos_recursive(chain)
        ik_solver = kdl.ChainIkSolverPos_LMA(chain)
        self.dst = (chain, names, fk_solver, ik_solver)

        home = list(self.get_parameter('target_home').value)
        self.q_dst = home if len(home) == len(names) else [0.0] * len(names)
        self.get_logger().info(f'Slave kinematic chain ready: {len(names)} joints {names}')

    def _on_master_joints(self, msg: JointState):
        if self.src is None:
            return
        lookup = dict(zip(msg.name, msg.position))
        try:
            self.q_src = [lookup[n] for n in self.src[1]]
        except KeyError:
            self.q_src = None

    def _on_clutch(self, msg: Bool):
        self.clutch_engaged = msg.data
        if self.clutch_engaged:
            self.anchor = None  # Re-anchor reference on next tick
            self.get_logger().info('Clutch ENGAGED: Re-anchored to current master/slave poses.')
        else:
            self.get_logger().info('Clutch RELEASED: Slave position frozen.')

    def _on_reanchor(self, msg: Empty):
        self.anchor = None
        self.get_logger().info('Manual re-anchor triggered.')

    def _on_gripper(self, msg: Float64):
        self.gripper = float(msg.data)

    def _fk(self, solver, q):
        ja = kdl.JntArray(len(q))
        for i, v in enumerate(q):
            ja[i] = v
        frame = kdl.Frame()
        solver.JntToCart(ja, frame)
        return frame

    def _solve_ik(self, target_frame):
        _, names, fk_solver, ik_solver = self.dst
        seed = kdl.JntArray(len(names))
        for i, v in enumerate(self.q_dst):
            seed[i] = v
        sol = kdl.JntArray(len(names))
        ik_solver.CartToJnt(seed, target_frame, sol)

        reached = kdl.Frame()
        fk_solver.JntToCart(sol, reached)
        pos_err = (reached.p - target_frame.p).Norm()

        if pos_err <= self.ik_tol:
            return [sol[i] for i in range(len(names))], pos_err
        return None, pos_err

    def _tick(self):
        if self.src is None or self.dst is None or self.q_src is None:
            return

        _, _, src_fk = self.src
        _, dst_names, dst_fk, _ = self.dst

        # 1. Forward Kinematics of Master
        frame_src = self._fk(src_fk, self.q_src)

        # 2. Re-anchor if not set or clutch re-engaged
        if self.anchor is None:
            frame_dst0 = self._fk(dst_fk, self.q_dst)
            self.anchor = (frame_src, frame_dst0)
            self.get_logger().info(
                f'Anchor Established | Master EE: [{frame_src.p.x():.3f}, {frame_src.p.y():.3f}, {frame_src.p.z():.3f}] '
                f'| Slave EE: [{frame_dst0.p.x():.3f}, {frame_dst0.p.y():.3f}, {frame_dst0.p.z():.3f}]'
            )

        frame_src0, frame_dst0 = self.anchor

        if self.clutch_engaged:
            # 3. Master displacement delta
            dp_master = frame_src.p - frame_src0.p

            # 4. Direct 1:1 World frame alignment:
            #   delta_x_world = +delta_x_master (Left/Right)
            #   delta_y_world = +delta_y_master (Forward/Back)
            #   delta_z_world = +delta_z_master (Up/Down)
            dp_slave = kdl.Vector(
                self.scale * dp_master.x(),
                self.scale * dp_master.y(),
                self.scale * dp_master.z()
            )

            # Target position
            target_p = frame_dst0.p + dp_slave

            # Workspace bounds safeguard for OMY-F3M
            # Clamp radial distance from base center to [0.10, 0.48] m, Z >= 0.05 m
            r_xy = math.sqrt(target_p.x()**2 + target_p.y()**2)
            if r_xy > 0.48:
                target_p[0] = target_p.x() * (0.48 / r_xy)
                target_p[1] = target_p.y() * (0.48 / r_xy)
            elif r_xy < 0.10 and r_xy > 1e-4:
                target_p[0] = target_p.x() * (0.10 / r_xy)
                target_p[1] = target_p.y() * (0.10 / r_xy)
            if target_p.z() < 0.05:
                target_p[2] = 0.05

            target_frame = kdl.Frame()
            target_frame.p = target_p

            if self.orientation_mode == 'follow':
                # Map rotational change
                target_frame.M = (frame_src.M * frame_src0.M.Inverse()) * frame_dst0.M
            else:
                target_frame.M = frame_dst0.M

            # 5. Inverse Kinematics
            sol, err = self._solve_ik(target_frame)
            if sol is not None:
                self.q_dst = sol
            else:
                # Local interpolation toward target if full target reached limit
                for step in (0.7, 0.4, 0.1):
                    sub_p = frame_dst0.p + step * dp_slave
                    sub_frame = kdl.Frame(frame_dst0.M, sub_p)
                    sub_sol, sub_err = self._solve_ik(sub_frame)
                    if sub_sol is not None:
                        self.q_dst = sub_sol
                        break

        # 6. Publish slave joint states
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(dst_names) + [self.gripper_joint, 'rh_r2', 'rh_l1', 'rh_l2']
        msg.position = [float(v) for v in self.q_dst] + [self.gripper, self.gripper, self.gripper, self.gripper]
        self.pub_slave.publish(msg)

        # 7. Publish EE positions for dashboard monitoring
        ee_msg = JointState()
        ee_msg.header.stamp = self.get_clock().now().to_msg()
        ee_msg.name = ['m_x', 'm_y', 'm_z', 's_x', 's_y', 's_z', 'dx', 'dy', 'dz']
        frame_dst_curr = self._fk(dst_fk, self.q_dst)
        ee_msg.position = [
            frame_src.p.x(), frame_src.p.y(), frame_src.p.z(),
            frame_dst_curr.p.x(), frame_dst_curr.p.y(), frame_dst_curr.p.z(),
            frame_src.p.x() - frame_src0.p.x(),
            frame_src.p.y() - frame_src0.p.y(),
            frame_src.p.z() - frame_src0.p.z(),
        ]
        self.pub_debug.publish(ee_msg)


def main(args=None):
    rclpy.init(args=args)
    node = CartesianTeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
