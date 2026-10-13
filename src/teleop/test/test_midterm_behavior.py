"""Revised midterm contracts with real URDF FK and camera frame composition."""
import math
from pathlib import Path
from types import SimpleNamespace

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Transform
import PyKDL as kdl
import pytest
import rclpy
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from teleop.cartesian_teleop import CartesianTeleopNode
from teleop.midterm_camera import default_intrinsics, look_at, MidtermCamera
from teleop.midterm_inputs import gripper_command, MASTER_JOINTS, MidtermInputs, ordered_positions
from teleop.midterm_launch import HOME_DEGREES, ROBOT_MAPPING_PARAMETERS
from teleop.midterm_model import master_description
import xacro


@pytest.fixture(autouse=True)
def ros_context():
    rclpy.init()
    yield
    rclpy.shutdown()


def params(**values):
    return [Parameter(name, value=value) for name, value in values.items()]


def make_controller(index=1, **overrides):
    values = {
        **ROBOT_MAPPING_PARAMETERS,
        'target_home': [math.radians(v if index == 1 else -v) for v in HOME_DEGREES],
    }
    values.update(overrides)
    node = CartesianTeleopNode(parameter_overrides=params(**values))
    path = Path(get_package_share_directory('omni_description')) / 'urdf/omni.urdf'
    node._on_source_urdf(String(data=master_description(path.read_text())))
    path = Path(get_package_share_directory('omy_description')) / 'urdf/omy_f3m.urdf.xacro'
    node._on_target_urdf(String(data=xacro.process_file(str(path)).toxml()))
    return node


def make_camera(source='pose'):
    return MidtermCamera(parameter_overrides=params(
        camera_source=source, initial_position=[0.0, 0.165421, 0.65]))


def pose_message(frame):
    msg = PoseStamped()
    msg.header.frame_id = 'world'
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = frame.p
    (msg.pose.orientation.x, msg.pose.orientation.y,
     msg.pose.orientation.z, msg.pose.orientation.w) = frame.M.GetQuaternion()
    return msg


def test_pdf_homes_match_both_world_ee_poses():
    for index, sign in ((1, 1), (2, -1)):
        node = make_controller(index)
        try:
            frame = node._fk(node.dst[1], node.q_dst)
            world = frame.p + kdl.Vector(sign * 0.35, 0.0, 0.0)
            expected = kdl.Vector(sign * 0.146781, -0.408625, 0.43)
            assert (world - expected).Norm() < 1e-6
            assert frame.M.GetRot().Norm() < 1e-6
        finally:
            node.destroy_node()


def test_optical_look_at_and_intrinsics_match_pdf():
    frame = look_at([0.0, 0.165421, 0.65], [0.0, -0.28, 0.43])
    assert list(frame.M.UnitX()) == [-1.0, 0.0, 0.0]
    assert frame.M.UnitY().z() < 0
    assert math.degrees(frame.M.GetRPY()[0]) == pytest.approx(-116.285, abs=0.001)
    info = default_intrinsics(320, 240)
    assert info.k[0] == pytest.approx(190.68057482)


def test_camera_delta_is_cumulative_and_off_holds():
    camera = make_camera()
    output = []
    camera.delta_pub = SimpleNamespace(publish=output.append)
    try:
        start = kdl.Frame(camera.frame)
        camera._on_pose_cmd(pose_message(kdl.Frame(kdl.Vector(2.0, 1.0, 0.5))))
        assert (camera.frame.p - start.p).Norm() == 0
        camera._on_clutch(Bool(data=True))
        for x in (0.01, 0.02, 0.03):
            camera._on_clutch(Bool(data=True))
            relative = kdl.Frame(kdl.Rotation.RotZ(x), kdl.Vector(x, 0.0, 0.0))
            camera._on_pose_cmd(pose_message(start * relative))
        assert output[-1].transform.translation.x == pytest.approx(0.03)
        assert output[-1].transform.rotation.z == pytest.approx(math.sin(0.015))
        camera._on_clutch(Bool(data=False))
        held = kdl.Frame(camera.frame)
        camera._on_pose_cmd(pose_message(start))
        assert (camera.frame.p - held.p).Norm() == 0
        camera._on_clutch(Bool(data=True))
        assert output[-1].transform.translation.x == pytest.approx(0.0)
        camera._on_pose_cmd(pose_message(held * kdl.Frame(kdl.Vector(0.01, 0.0, 0.0))))
        assert output[-1].transform.translation.x == pytest.approx(0.01)
        bad = pose_message(start)
        bad.pose.orientation.w = float('nan')
        before = kdl.Frame(camera.frame)
        camera._on_pose_cmd(bad)
        assert (camera.frame.p - before.p).Norm() == 0
    finally:
        camera.destroy_node()


def test_pose_mode_ignores_master_deltas_and_accepts_recorded_intrinsics():
    camera = make_camera()
    try:
        camera._on_clutch(Bool(data=True))
        start = kdl.Frame(camera.frame)
        delta = Transform()
        delta.translation.x = 1.0
        delta.rotation.w = 1.0
        camera._on_delta(delta)
        assert (camera.frame.p - start.p).Norm() == 0
        camera._on_info(default_intrinsics(320, 240))
        assert camera.info.width == 320 and len(camera.blank) == 320 * 240 * 3
    finally:
        camera.destroy_node()


def test_input_names_gripper_direction_and_visual_fingers():
    adapter = MidtermInputs()
    joints, grip = [], []
    adapter.joints_pub = SimpleNamespace(publish=joints.append)
    adapter.gripper_pub = SimpleNamespace(publish=grip.append)
    try:
        adapter._gripper(JointState(name=['omni1_m8', 'omni1_m7'],
                                    position=[-math.pi / 4, math.pi / 4]))
        adapter._joints(JointState(name=[f'omni1_m{i}' for i in range(6, 0, -1)],
                                   position=[float(i) / 10 for i in range(6, 0, -1)]))
        assert joints[-1].name[:6] == MASTER_JOINTS
        assert list(joints[-1].position[:6]) == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        assert joints[-1].position[-2] == math.pi / 4
        assert grip[-1].data == 0.0
        assert gripper_command(0.0, math.pi / 4, 0.0) == pytest.approx(1.13514578304)
        with pytest.raises(ValueError):
            ordered_positions(JointState(name=['a', 'a'], position=[0.0, 1.0]), ['a'])
    finally:
        adapter.destroy_node()


def test_both_arms_hold_for_camera_then_resume_without_jump():
    camera = pose_message(look_at([0.0, 0.165421, 0.65], [0.0, -0.28, 0.43]))
    for index in (1, 2):
        node = make_controller(index)
        try:
            q = [0.0, 0.3, -0.4, 0.0, 0.5, 0.0]
            node._on_camera(camera)
            node._on_master_joints(JointState(name=MASTER_JOINTS, position=q))
            node._on_clutch(Bool(data=True))
            node._tick()
            held = list(node.q_dst)
            node._on_camera_clutch(Bool(data=True))
            q[0] += 0.1
            node._on_master_joints(JointState(name=MASTER_JOINTS, position=q))
            node._tick()
            assert node.q_dst == held
            node._on_camera_clutch(Bool(data=False))
            node._tick()
            assert node.q_dst == held
            for _ in range(10):
                q[0] += 0.0005
                node._on_master_joints(JointState(name=MASTER_JOINTS, position=q))
                node._tick()
            assert node.q_dst != held
        finally:
            node.destroy_node()


def test_camera_master_incremental_translation_and_inverse_half_rotation():
    node = make_controller(camera_incremental=True, camera_rotation_scale=-0.5)
    messages = []
    node.pub_camera = SimpleNamespace(publish=messages.append)
    try:
        node._drive_camera(kdl.Frame())
        node._drive_camera(kdl.Frame(kdl.Rotation.RotX(0.2), kdl.Vector(0.01, 0.0, 0.0)))
        assert messages[-1].translation.x == pytest.approx(0.01)
        assert messages[-1].rotation.x == pytest.approx(math.sin(-0.05))
        node._drive_camera(kdl.Frame(kdl.Rotation.RotX(0.3), kdl.Vector(0.03, 0.0, 0.0)))
        assert messages[-1].translation.x == pytest.approx(0.02)
        assert messages[-1].rotation.x == pytest.approx(math.sin(-0.025))
    finally:
        node.destroy_node()


def test_large_ik_branch_and_unreachable_targets_are_rejected():
    node = make_controller()
    try:
        joints = [q + (0.5 if i == 0 else 0.0) for i, q in enumerate(node.q_dst)]
        target = node._fk(node.dst[1], joints)
        assert node._solve_ik(target) is None
        assert node._solve_ik(kdl.Frame(kdl.Vector(3.0, 3.0, 3.0))) is None
    finally:
        node.destroy_node()
