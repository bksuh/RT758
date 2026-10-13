"""Opt-in DDS/launch integration checks (isolated ROS_DOMAIN_ID recommended)."""
import os
import signal
import subprocess
import time

from geometry_msgs.msg import PoseStamped, Transform
import pytest
import rclpy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

from teleop.cartesian_teleop import LATCHED
from tf2_ros import Buffer, TransformListener

pytestmark = pytest.mark.skipif(os.environ.get('RUN_ROS_INTEGRATION') != '1',
                                reason='Set RUN_ROS_INTEGRATION=1 with local DDS enabled')


@pytest.mark.parametrize('dual', [False, True])
def test_homework_launch_data_flow(dual, tmp_path):
    hw = 'hw5' if dual else 'hw4'
    log = open(tmp_path / f'{hw}.log', 'w+')
    proc = subprocess.Popen(['ros2', 'launch', 'teleop', f'{hw}.launch.py',
                             'use_omni_gui:=false', 'rviz:=false'],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rclpy.init()
    node = rclpy.create_node('homework_flow_test')
    tf_buffer = Buffer()
    tf_listener = TransformListener(tf_buffer, node)
    received = {}
    camera_poses = []
    masters = []
    q = [[0.0] * 6 for _ in range(2 if dual else 1)]
    for i in range(len(q)):
        suffix = str(i + 1) if dual else ''
        masters.append(node.create_publisher(JointState, f'/omni{suffix}/joint_states', 10))
        node.create_subscription(JointState, f'/omy{suffix}/joint_states',
                                 lambda msg, arm=i: received.update({arm: list(msg.position)}), 10)
    clutch = node.create_publisher(Bool, '/clutch/robot' if dual else '/teleop/clutch', 10)
    camera_clutch = node.create_publisher(Bool, '/clutch/camera', 10)
    camera_delta = node.create_publisher(Transform, '/camera/delta_pose', 10)
    node.create_subscription(PoseStamped, '/camera/pose', camera_poses.append, LATCHED)
    names = ['waist', 'shoulder', 'elbow', 'yaw', 'pitch', 'roll']

    def pump(seconds=0.35):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            assert proc.poll() is None, 'Launch exited unexpectedly'
            for pub, values in zip(masters, q):
                pub.publish(JointState(name=names, position=list(values)))
            rclpy.spin_once(node, timeout_sec=0.01)

    def wait_for(predicate, timeout=12.0):
        until = time.monotonic() + timeout
        while not predicate() and time.monotonic() < until:
            pump(0.1)
        assert predicate()

    try:
        wait_for(lambda: len(received) == len(q) and (camera_poses or not dual))
        pump()
        baseline = {arm: list(values) for arm, values in received.items()}
        q[0][0] = 0.02
        wait_for(lambda: received[0] != baseline[0])
        if dual:
            assert received[1] == baseline[1], 'Cross-talk between arms'
            q[1][1] = 0.02
            wait_for(lambda: received[1] != baseline[1])
        pump()
        clutch.publish(Bool(data=False))
        pump()
        held = {arm: list(values) for arm, values in received.items()}
        for values in q:
            values[0] = 0.3
        pump()
        assert received == held, 'Clutch OFF moved a slave'
        clutch.publish(Bool(data=True))
        pump()
        assert received == held, 'Clutch resume jumped'
        for _ in range(3):
            clutch.publish(Bool(data=True))
            q[0][0] += 0.005
            pump(0.1)
        assert received[0] != held[0], 'Streaming clutch ON blocks motion'
        if dual:
            pump()
            held = {arm: list(values) for arm, values in received.items()}
            before = camera_poses[-1]
            delta = Transform()
            delta.translation.x = 0.02
            delta.rotation.w = 0.7071067811865476
            delta.rotation.z = 0.7071067811865475
            camera_delta.publish(delta)
            pump()
            assert camera_poses[-1].pose == before.pose, 'Camera clutch OFF ignored'
            camera_clutch.publish(Bool(data=True))
            pump()
            assert camera_poses[-1].pose == before.pose, 'Camera engagement jumped'
            q[1][0] += 0.01
            q[1][5] += 0.02
            wait_for(lambda: camera_poses[-1].pose != before.pose)
            pump()
            assert received == held, 'Omni2 camera motion moved a slave'
            moved = camera_poses[-1].pose
            assert moved.position != before.pose.position
            assert moved.orientation != before.pose.orientation
            camera_clutch.publish(Bool(data=False))
            pump()
            assert received == held, 'Camera release jumped the slave'
            q[1][0] += 0.005
            wait_for(lambda: received[1] != held[1])
            assert camera_poses[-1].pose == moved, 'Camera moved while clutch OFF'
            pump()
            held = {arm: list(values) for arm, values in received.items()}
            before = camera_poses[-1]
            camera_clutch.publish(Bool(data=True))
            pump()
            camera_delta.publish(delta)
            wait_for(lambda: camera_poses[-1].pose != before.pose)
            pump()
            assert received == held, 'Moving camera alone moved a slave'
            q[0][0] += 0.01
            wait_for(lambda: received[0] != held[0])
        for i in range(len(q)):
            suffix = str(i + 1) if dual else ''
            prefix = f'omy{suffix}/' if dual else ''
            wait_for(lambda: tf_buffer.can_transform(
                'world', prefix + 'end_effector_link', rclpy.time.Time()))
            assert node.count_publishers(f'/omy{suffix}/joint_states') == 1
    finally:
        tf_listener.unregister()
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
        log.close()
        assert 'Traceback' not in output, output
