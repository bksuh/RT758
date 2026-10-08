#!/usr/bin/env python3
"""
joint_teleop.py - Real-time Master-Slave Joint-to-Joint teleoperation node.

Subscribes to /omni/joint_states, maps to /omy/joint_states at 50 Hz.
"""

import threading

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64

from teleop.joint_mapping import JointMapper

OMNI_JOINTS = ['waist', 'shoulder', 'elbow', 'yaw', 'pitch', 'roll']
OMY_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']


class JointTeleopNode(Node):
    """
    Real-time master-slave joint mapping teleoperation node.

    Subscribes to master /omni/joint_states and publishes mapped commands
    to slave /omy/joint_states at 50 Hz, with mutex thread-safety and
    automatic suppression during trajectory playback.
    """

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

        self._lock = threading.Lock()
        self.playback_suppressed = False

        self.q_master = {j: 0.0 for j in OMNI_JOINTS}
        self.q_master['yaw'] = 6.283185
        self.gripper_pos = 0.0
        self.last_frame_id = ''
        self.last_stamp = None
        self.declare_parameter('sync_mode', 'event_driven')
        self.sync_mode = self.get_parameter('sync_mode').value

        self.sub_omni = self.create_subscription(
            JointState, '/omni/joint_states', self._on_omni_state, 10
        )
        self.sub_gripper = self.create_subscription(
            Float64, '~/gripper', self._on_gripper, 10
        )
        self.sub_playback = self.create_subscription(
            Bool, '/teleop/playback_active', self._on_playback_active, 10
        )
        self.pub_omy = self.create_publisher(JointState, '/omy/joint_states', 10)

        if self.sync_mode == 'timer':
            self.timer = self.create_timer(1.0 / rate, self._tick)
        else:
            self.timer = None
        self.get_logger().info(
            f'JointTeleopNode active ({self.sync_mode}): Streaming Master -> Slave'
        )

    def _on_playback_active(self, msg: Bool):
        """Update playback suppression status."""
        with self._lock:
            self.playback_suppressed = msg.data
        if msg.data:
            self.get_logger().info('Teleop forwarding paused: Playback mode active')
        else:
            self.get_logger().info('Teleop forwarding resumed: Live teleop active')

    def _on_omni_state(self, msg: JointState):
        with self._lock:
            if self.playback_suppressed:
                return

            # Monotonic sequence and timestamp filter to prevent retrograde motion
            if self.last_stamp is not None:
                prev_t = self.last_stamp.sec + self.last_stamp.nanosec * 1e-9
                curr_t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                if curr_t > 0 and prev_t > 0 and curr_t < prev_t:
                    return

            if self.last_frame_id and msg.header.frame_id:
                if (
                    self.last_frame_id.startswith('seq:')
                    and msg.header.frame_id.startswith('seq:')
                ):
                    try:
                        prev_seq = int(self.last_frame_id.split(':')[1])
                        curr_seq = int(msg.header.frame_id.split(':')[1])
                        if curr_seq < prev_seq:
                            return
                    except ValueError:
                        pass

            for name, pos in zip(msg.name, msg.position):
                if name in self.q_master:
                    self.q_master[name] = pos
            self.last_frame_id = msg.header.frame_id
            self.last_stamp = msg.header.stamp
            q_master_copy = dict(self.q_master)
            gripper_pos = self.gripper_pos

        # Forward immediately in event-driven mode when not overridden by a subclass
        if self.sync_mode == 'event_driven' and type(self) is JointTeleopNode:
            q_slave = self.mapper.map_dict(q_master_copy)
            out_msg = JointState()
            out_msg.header = msg.header
            out_msg.name = OMY_JOINTS + ['rh_r1_joint', 'rh_r2', 'rh_l1', 'rh_l2']
            positions = [q_slave.get(j, 0.0) for j in OMY_JOINTS]
            positions.extend([gripper_pos, gripper_pos, gripper_pos, gripper_pos])
            out_msg.position = positions
            self.pub_omy.publish(out_msg)

    def _on_gripper(self, msg: Float64):
        with self._lock:
            self.gripper_pos = msg.data

    def _tick(self):
        with self._lock:
            if self.playback_suppressed:
                return
            q_master_copy = dict(self.q_master)
            last_stamp = self.last_stamp
            last_frame_id = self.last_frame_id
            gripper_pos = self.gripper_pos

        q_slave = self.mapper.map_dict(q_master_copy)
        msg = JointState()
        if last_stamp is not None:
            msg.header.stamp = last_stamp
        else:
            msg.header.stamp = self.get_clock().now().to_msg()
        if last_frame_id:
            msg.header.frame_id = last_frame_id
        msg.name = OMY_JOINTS + ['rh_r1_joint', 'rh_r2', 'rh_l1', 'rh_l2']
        positions = [q_slave.get(j, 0.0) for j in OMY_JOINTS]
        positions.extend([gripper_pos, gripper_pos, gripper_pos, gripper_pos])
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
