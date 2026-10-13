"""Regressions for master-driven camera control and reference independence."""
import os

from geometry_msgs.msg import Transform
import PyKDL as kdl
import pytest
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from teleop.compare_camera_bag import compare_bag
from test_midterm_behavior import make_camera, pose_message
from test_midterm_behavior import ros_context  # noqa: F401


def sample(q, seconds):
    msg = JointState(name=[f'omni2_m{i}' for i in range(1, 7)], position=q)
    ns = round(seconds * 1e9)
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 10 ** 9)
    return msg


def assert_same(a, b):
    assert (a.p - b.p).Norm() < 1e-12
    assert (a.M.Inverse() * b.M).GetRot().Norm() < 1e-12


def test_roll_uses_body_increment_and_inverse_half_scale():
    camera = make_camera('master')
    try:
        # Nonzero upstream joints distinguish a body increment from a spatial one.
        q = [0.3, 0.7, -0.2, 0.4, 0.5, 0.3]
        camera._on_master(sample(q, 1.0))
        camera._on_clutch(Bool(data=True))
        start = kdl.Frame(camera.frame)
        q[5] += 0.2
        camera._on_master(sample(q, 1.002))
        local = start.Inverse() * camera.frame
        assert local.p.Norm() < 1e-12
        assert (kdl.Rotation.RotZ(-0.1).Inverse() * local.M).GetRot().Norm() < 1e-9
    finally:
        camera.destroy_node()


def test_reference_independence_clutch_hold_and_reentry():
    camera = make_camera('master')
    try:
        q = [0.0, 0.3, -0.4, 0.0, 0.5, 0.0]
        camera._on_master(sample(q, 1.0))
        camera._on_clutch(Bool(data=True))
        start = kdl.Frame(camera.frame)
        camera._on_pose_cmd(pose_message(kdl.Frame(kdl.Vector(100.0, 100.0, 100.0))))
        delta = Transform()
        delta.translation.x, delta.rotation.w = 10.0, 1.0
        camera._on_delta(delta)
        assert_same(camera.frame, start)
        q[1] += 0.1
        camera._on_master(sample(q, 1.002))
        assert (camera.frame.p - start.p).Norm() > 0.001
        camera._on_clutch(Bool(data=False))
        held = kdl.Frame(camera.frame)
        q[1] += 0.5
        camera._on_master(sample(q, 1.004))
        assert_same(camera.frame, held)
        camera._on_clutch(Bool(data=True))
        camera._on_master(sample(q, 1.006))
        assert_same(camera.frame, held)
        q[1] += 0.01
        camera._on_master(sample(q, 1.008))
        assert (camera.frame.p - held.p).Norm() > 0.0001
    finally:
        camera.destroy_node()


def test_missing_invalid_and_stale_master_samples_reanchor():
    camera = make_camera('master')
    try:
        q = [0.0, 0.3, -0.4, 0.0, 0.5, 0.0]
        camera._on_master(sample(q, 1.0))
        camera._on_clutch(Bool(data=True))
        held = kdl.Frame(camera.frame)
        q[1] += 0.5
        camera._on_master(sample(q, 2.0))  # input gap
        assert_same(camera.frame, held)
        for invalid in (JointState(), sample([float('nan')] * 6, 2.002),
                        sample([100.0] * 6, 2.002)):
            camera._on_master(invalid)
            q[1] += 0.01
            camera._on_master(sample(q, 2.004))
            assert_same(camera.frame, held)
        # A backwards time jump also resets the anchor.
        q[1] += 0.1
        camera._on_master(sample(q, 0.5))
        assert_same(camera.frame, held)
    finally:
        camera.destroy_node()


@pytest.mark.skipif(not os.environ.get('MIDTERM_BAG'),
                    reason='Set MIDTERM_BAG for reference check')
def test_whole_bag_camera_reference_error():
    report, _ = compare_bag(os.environ['MIDTERM_BAG'])
    assert report['invalid_master_samples'] == 0
    assert report['all']['samples'] > 19000
    assert report['all']['position_rmse_m'] < 0.009
    assert report['all']['rotation_rmse_deg'] < 0.8
    assert report['all']['position_max_m'] < 0.015
    assert report['all']['rotation_max_deg'] < 1.5
    assert report['from_100_seconds']['position_rmse_m'] < 0.01
