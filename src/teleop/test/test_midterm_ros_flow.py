"""Opt-in launch/DDS/TF checks for the exact midterm input and output topics."""
from copy import deepcopy
import os
import signal
import subprocess
import time

from geometry_msgs.msg import PoseStamped, TransformStamped
import pytest
import rclpy
from sensor_msgs.msg import CameraInfo, JointState
from std_msgs.msg import Bool
from teleop.cartesian_teleop import LATCHED
from tf2_ros import Buffer, TransformListener


@pytest.mark.skipif(os.environ.get('RUN_ROS_INTEGRATION') != '1',
                    reason='Set RUN_ROS_INTEGRATION=1 with local DDS enabled')
@pytest.mark.parametrize('source', ['pose', 'master'])
def test_midterm_launch_topics_grippers_camera_and_tf(tmp_path, source):
    with (tmp_path / 'midterm.log').open('w+') as log:
        proc = subprocess.Popen([
            'ros2', 'launch', 'teleop', 'midterm.launch.py', 'rviz:=false',
            'use_sim_time:=false', f'camera_source:={source}'],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        rclpy.init()
        node = rclpy.create_node('midterm_flow_test')
        received, poses, deltas, infos = {}, [], [], []
        tf = Buffer()
        listener = TransformListener(tf, node)
        q = [[0.0, 0.3, -0.4, 0.0, 0.5, 0.0] for _ in (1, 2)]
        masters, grippers = [], []
        for i in (1, 2):
            masters.append(node.create_publisher(JointState, f'/omni{i}/joint_states', 10))
            grippers.append(node.create_publisher(
                JointState, f'/omni{i}/gripper/joint_states', 10))
            node.create_subscription(
                JointState, f'/OMY{i}/joint_states',
                lambda msg, arm=i: received.update({arm: list(msg.position)}), 10)
        clutch = node.create_publisher(Bool, '/clutch/robot', 10)
        camera_clutch = node.create_publisher(Bool, '/clutch/camera', 10)
        camera_pose = node.create_publisher(PoseStamped, '/camera/pose_cmd', 10)
        node.create_subscription(PoseStamped, '/camera/pose', poses.append, LATCHED)
        node.create_subscription(TransformStamped, '/camera/delta_cmd', deltas.append, 10)
        node.create_subscription(
            CameraInfo, '/midterm/virtual_camera/camera_info', infos.append, 10)

        def pump(seconds=0.3):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                assert proc.poll() is None
                for i, (pub, values) in enumerate(zip(masters, q), 1):
                    msg = JointState(name=[f'omni{i}_m{j}' for j in range(1, 7)], position=values)
                    msg.header.stamp = node.get_clock().now().to_msg()
                    pub.publish(msg)
                rclpy.spin_once(node, timeout_sec=0.01)

        def wait_for(predicate):
            end = time.monotonic() + 12
            while not predicate() and time.monotonic() < end:
                pump(0.1)
            assert predicate(), tf.all_frames_as_yaml()

        try:
            wait_for(lambda: len(received) == 2 and poses and infos)
            clutch.publish(Bool(data=True))
            pump()
            baseline = {i: list(v) for i, v in received.items()}
            q[0][0] += 0.005
            wait_for(lambda: received[1] != baseline[1])
            assert received[2] == baseline[2]
            for i, pub in enumerate(grippers, 1):
                pub.publish(JointState(name=[f'omni{i}_m7', f'omni{i}_m8'], position=[0.0, 0.0]))
            wait_for(lambda: all(v[-1] > 1.13 for v in received.values()))
            camera_clutch.publish(Bool(data=True))
            pump()
            held = {i: list(v) for i, v in received.items()}
            camera_start = poses[-1].pose
            target = PoseStamped()
            target.header.frame_id = 'world'
            target.pose = deepcopy(camera_start)
            target.pose.position.x += 0.02
            target.pose.orientation.z = 0.0
            target.pose.orientation.w = 1.0
            target.pose.orientation.x = target.pose.orientation.y = 0.0
            camera_pose.publish(target)
            q[0][0] += 0.1
            q[1][0] -= 0.1
            if source == 'pose':
                wait_for(lambda: poses[-1].pose == target.pose and deltas)
            else:
                wait_for(lambda: poses[-1].pose != camera_start and deltas)
                assert poses[-1].pose != target.pose
                assert node.count_subscribers('/camera/pose_cmd') == 0
            pump()
            assert received == held
            camera_clutch.publish(Bool(data=False))
            pump()
            assert received == held
            clutch.publish(Bool(data=False))
            pump()
            for values in q:
                values[0] += 0.1
            pump()
            assert received == held
            for i in (1, 2):
                assert node.count_publishers(f'/OMY{i}/joint_states') == 1
                for frame in (f'OMY{i}/end_effector_link', f'omni{i}/master_finger_left_link'):
                    wait_for(lambda: tf.can_transform('world', frame, rclpy.time.Time()))
            wait_for(lambda: tf.can_transform('teleop_camera', 'teleop_camera_optical_frame',
                                              rclpy.time.Time()))
            optical = tf.lookup_transform('teleop_camera', 'teleop_camera_optical_frame',
                                          rclpy.time.Time()).transform
            assert optical.rotation.w == 1.0
            assert optical.translation.x == optical.translation.y == optical.translation.z == 0.0
        finally:
            listener.unregister()
            node.destroy_node()
            rclpy.shutdown()
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
            log.seek(0)
            output = log.read()
            assert 'Traceback' not in output, output
