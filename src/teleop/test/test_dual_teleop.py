"""Kinematic behaviour of the midterm node (no ROS graph needed)."""
import math
import subprocess

from ament_index_python.packages import get_package_share_directory as share
import PyKDL as kdl
import pytest
from sensor_msgs.msg import JointState

from teleop.teleop import Arm, BOUNDARY, HOLD, NO_INPUT, TRACKING

BASE = [0.0, 0.6, 0.5, 0.0, 0.5, 0.0]
CFG = {
    'scale': 1.5, 'home': [0.0, -0.6, 1.2, 0.0, 0.9, 0.0],
    'ws_min': [-0.65, -0.65, 0.05], 'ws_max': [0.65, 0.65, 0.95],
    'ik_tol': 0.002, 'rot_tol': 0.02, 'max_joint_step': 0.35, 'sigma_min': 0.006,
    'gripper_in': [0.0, 1.0], 'timeout': 0.5,
}


@pytest.fixture()
def arm():
    master = open(share('omni_description') + '/urdf/omni.urdf').read()
    slave = subprocess.run(
        ['xacro', share('omy_description') + '/urdf/omy_f3m.urdf.xacro'],
        capture_output=True, text=True, check=True).stdout
    return Arm('OMY1', master, slave, dict(CFG))


def feed(arm, q, now=100.0):
    msg = JointState()
    msg.name, msg.position = arm.m_names, list(q)
    assert arm.set_master(msg, now)


def move(arm, joint, delta, steps=60, clutch=True, now=100.0):
    start = list(arm.q_master)
    for k in range(1, steps + 1):
        q = list(start)
        q[joint] += delta * k / steps
        feed(arm, q, now)
        arm.step(clutch, False, now)


def test_clutch_off_holds_and_resume_does_not_jump(arm):
    feed(arm, BASE)
    arm.step(True, False, 100.0)
    move(arm, 1, 0.05)
    held = list(arm.q_slave)
    move(arm, 2, -0.3, clutch=False)
    assert arm.q_slave == held and arm.state == HOLD
    feed(arm, arm.q_master)
    arm.step(True, False, 100.0)
    assert arm.q_slave == held and arm.state == TRACKING


def test_position_is_relative_and_scaled(arm):
    feed(arm, BASE)
    arm.step(True, False, 100.0)
    p0 = list(arm.slave_ee)
    m0 = arm.master_frame().p
    move(arm, 0, 0.1)
    dm = arm.master_frame().p - m0
    ds = [a - b for a, b in zip(arm.slave_ee, p0)]
    assert arm.state == TRACKING
    assert math.dist(ds, [1.5 * dm[i] for i in range(3)]) < 0.01


def test_camera_rotation_redirects_motion_without_moving_slave(arm):
    feed(arm, BASE)
    arm.step(True, False, 100.0)
    before = list(arm.q_slave)
    arm.mapper.set_camera(kdl.Rotation.RotZ(math.pi / 2))
    arm.step(True, False, 100.0)
    assert arm.q_slave == before                       # camera alone: no motion
    p0 = list(arm.slave_ee)
    move(arm, 0, 0.1)
    ds = [a - b for a, b in zip(arm.slave_ee, p0)]
    # waist moves the master along x; a 90 degree camera turns that into world y.
    assert abs(ds[1]) > 3 * abs(ds[0])


def test_gripper_maps_input_range(arm):
    msg = JointState()
    msg.position = [0.5]
    arm.set_gripper(msg)
    assert arm.gripper == pytest.approx(1.13514578304 * 0.5)
    msg.position = [9.0]
    arm.set_gripper(msg)
    assert arm.gripper == pytest.approx(1.13514578304)


def test_input_timeout_and_invalid_input_hold(arm):
    feed(arm, BASE, now=100.0)
    assert arm.step(True, False, 100.0) == TRACKING
    assert arm.step(True, False, 101.0) == NO_INPUT
    msg = JointState()
    msg.name, msg.position = arm.m_names, [float('nan')] * 6
    assert not arm.set_master(msg, 102.0)


def test_sweep_stays_continuous_and_bounded(arm):
    feed(arm, BASE)
    arm.step(True, False, 100.0)
    last = list(arm.q_slave)
    biggest = 0.0
    for joint, delta in [(1, 1.0), (2, 0.7), (1, -1.0), (0, 0.9), (2, -1.0), (0, -1.8)]:
        start = list(arm.q_master)
        for k in range(1, 201):
            q = list(start)
            q[joint] = min(max(q[joint] + delta * k / 200, arm.m_lo[joint]), arm.m_hi[joint])
            feed(arm, q)
            arm.step(True, False, 100.0)
            biggest = max(biggest, max(abs(a - b) for a, b in zip(arm.q_slave, last)))
            last = list(arm.q_slave)
            assert all(lo <= v <= hi for v, lo, hi in zip(arm.q_slave, arm.s_lo, arm.s_hi))
            assert all(lo - 1e-9 <= v <= hi + 1e-9
                       for v, lo, hi in zip(arm.slave_ee, CFG['ws_min'], CFG['ws_max']))
    assert biggest < CFG['max_joint_step']
    assert arm.state in (TRACKING, BOUNDARY)
