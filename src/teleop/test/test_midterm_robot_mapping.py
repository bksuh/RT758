"""Absolute robot orientation must survive clutch and workspace re-indexing."""
import math

import PyKDL as kdl
import pytest
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

from teleop.midterm_camera import look_at
from teleop.midterm_inputs import MASTER_JOINTS
from teleop.motion_mapping import MotionMapping
from test_midterm_behavior import make_controller, pose_message
from test_midterm_behavior import ros_context  # noqa: F401


def test_absolute_robot_rotation_uses_tool_alignment_and_camera_change():
    """Position axes must not be reused as the absolute tool rotation basis."""
    node = make_controller()
    try:
        initial = look_at([0.0, 0.165421, 0.65], [0.0, -0.28, 0.43]).M
        node._on_master_joints(JointState(
            name=MASTER_JOINTS, position=[-0.311, 0.419, -0.023, -0.967, -0.239, 0.916]))
        master = node._master_frame()
        slave = node._fk(node.dst[1], node.q_dst)
        for camera in (initial, kdl.Rotation.RPY(0.2, -0.1, 0.3) * initial):
            node._on_camera(pose_message(kdl.Frame(camera)))
            node.mapper.reindex(master, slave)
            target = node.mapper.target(master, slave)
            expected = (camera * initial.Inverse() * kdl.Rotation.RotX(math.pi)
                        * master.M * kdl.Rotation.RotY(math.pi))
            assert (target.M.Inverse() * expected).GetRot().Norm() < 1e-10
            assert (target.p - slave.p).Norm() < 1e-12
    finally:
        node.destroy_node()


def test_fixed_orientation_offset_survives_reindex_and_camera_change():
    offset = kdl.Rotation.RotZ(0.2)
    mapping = MotionMapping(1.2, orientation_offset=offset)
    master = kdl.Frame(kdl.Rotation.RPY(0.1, 0.2, 0.3), kdl.Vector(0.1, 0.2, 0.3))
    for camera in (kdl.Rotation(), kdl.Rotation.RPY(-0.4, 0.2, 0.1)):
        mapping.set_camera(camera)
        for held_rotation in (kdl.Rotation(), kdl.Rotation.RotX(0.7)):
            held = kdl.Frame(held_rotation, kdl.Vector(-0.2, -0.4, 0.43))
            mapping.reindex(master, held)
            target = mapping.target(master, held)
            assert (target.p - held.p).Norm() < 1e-12
            assert (target.M.Inverse() * camera * master.M * offset).GetRot().Norm() < 1e-12


@pytest.mark.parametrize('index', [1, 2])
def test_midterm_absolute_orientation_reaches_target_and_clutch_off_holds(index):
    node = make_controller(
        index, reindex_orientation=False, rate_limited_tracking=True,
        source_joint_signs=[1.0, 1.0, 1.0, 1.0, 1.0, -1.0],
        source_tip_offset=[0.0, -0.0525, 0.0])
    try:
        camera = kdl.Frame(kdl.Rotation.RPY(-2.0295349, 0.0, -math.pi))
        node._on_camera(pose_message(camera))
        raw = [-0.14, 0.36, -0.12, -0.66, -0.12, 0.44]
        node._on_master_joints(JointState(name=MASTER_JOINTS, position=raw))
        node._on_clutch(Bool(data=True))
        before = list(node.q_dst)
        node._tick()
        assert node.q_dst == before
        # Engagement alone holds; subsequent input activates the absolute target.
        node._tick()
        assert node.q_dst == before
        raw[0] += 0.001
        node._on_master_joints(JointState(name=MASTER_JOINTS, position=raw))
        for _ in range(200):
            previous = list(node.q_dst)
            node._tick()
            assert max(abs(a - b) for a, b in zip(previous, node.q_dst)) <= 0.048 + 1e-12
        source = node._fk(node.src[1], [*raw[:5], -raw[5]])
        initial = look_at([0.0, 0.165421, 0.65], [0.0, -0.28, 0.43]).M
        target_rotation = (camera.M * initial.Inverse() * kdl.Rotation.RotX(math.pi)
                           * source.M * kdl.Rotation.RotY(math.pi))
        reached = node._fk(node.dst[1], node.q_dst)
        assert (reached.M.Inverse() * target_rotation).GetRot().Norm() < 0.02
        master = node._master_frame()
        assert (master.p - source * kdl.Vector(0.0, -0.0525, 0.0)).Norm() < 1e-12
        node._on_clutch(Bool(data=False))
        held = list(node.q_dst)
        node._on_master_joints(JointState(name=MASTER_JOINTS, position=[0.0] * 6))
        for _ in range(10):
            node._tick()
        assert node.q_dst == held
    finally:
        node.destroy_node()
