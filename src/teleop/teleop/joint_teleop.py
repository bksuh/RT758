#!/usr/bin/env python3
"""
joint_teleop.py - Real-time Master-Slave Joint-to-Joint teleoperation node.
Subscribes to /omni/joint_states, maps to /omy/joint_states at 50 Hz.
"""

import sys
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

from teleop.joint_mapping import JointMapper

OMNI_JOINTS = ['waist', 'shoulder', 'elbow', 'yaw', 'pitch', 'roll']
OMY_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']


class JointTeleopNode(Node):

    def __init__(self):
        super().__init__('joint_teleop_node')

        self.declare_parameter('publish_rate', 50.0)
        self.declare_parameter('scale', 1.0)
        self.declare_parameter('smoothing', 1.0)

        rate = self.get_parameter('publish_rate').value
        scale = self.get_parameter('scale').value
        smoothing = self.get_parameter('smoothing').value

        self.mapper = JointMapper(smoothing_factor=smoothing)
        for j in OMNI_JOINTS:
            self.mapper.set_config(j, scale=scale)

        self.q_master = {j: 0.0 for j in OMNI_JOINTS}
        self.q_master['yaw'] = 6.283185
        self.gripper_pos = 0.0

        self.sub_omni = self.create_subscription(JointState, '/omni/joint_states', self._on_omni_state, 10)
        self.sub_gripper = self.create_subscription(Float64, '~/gripper', self._on_gripper, 10)
        self.pub_omy = self.create_publisher(JointState, '/omy/joint_states', 10)

        self.timer = self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(f'JointTeleopNode active: 50 Hz streaming Master (/omni) -> Slave (/omy)')

    def _on_omni_state(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            if name in self.q_master:
                self.q_master[name] = pos

    def _on_gripper(self, msg: Float64):
        self.gripper_pos = msg.data

    def _tick(self):
        q_slave = self.mapper.map_dict(self.q_master)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = OMY_JOINTS + ['rh_r1_joint', 'rh_r2', 'rh_l1', 'rh_l2']
        positions = [q_slave.get(j, 0.0) for j in OMY_JOINTS]
        positions.extend([self.gripper_pos, self.gripper_pos, self.gripper_pos, self.gripper_pos])
        msg.position = positions
        self.pub_omy.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = JointTeleopNode()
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
