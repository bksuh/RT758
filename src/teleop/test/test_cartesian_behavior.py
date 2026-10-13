"""Real URDF/KDL regressions for pose tracking, indexing and boundary recovery."""
import math
from pathlib import Path
from types import SimpleNamespace

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Transform
import PyKDL as kdl
import pytest
import rclpy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String

from teleop.camera_control import CameraControl
from teleop.cartesian_teleop import CartesianTeleopNode
from teleop.motion_mapping import frame_from_pose, MotionMapping
import xacro


@pytest.fixture(scope='module', autouse=True)
def ros_context():
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def controller():
    node = CartesianTeleopNode()
    for name, package, file in [('source', 'omni_description', 'omni.urdf'),
                                ('target', 'omy_description', 'omy_f3m.urdf.xacro')]:
        path = Path(get_package_share_directory(package)) / 'urdf' / file
        getattr(node, f'_on_{name}_urdf')(String(data=xacro.process_file(str(path)).toxml()))
    yield node
    node.destroy_node()


def feed(node, q):
    node._on_master_joints(JointState(name=list(node.src[0]), position=list(q)))
    node._tick()


def distance(a, b):
    return (a.p - b.p).Norm(), (a.M.Inverse() * b.M).GetRot().Norm()


def pose(node):
    return node._fk(node.dst[1], node.q_dst)


def test_real_master_motion_moves_slave_with_correct_pose(controller):
    node = controller
    q = [0.0] * 6
    feed(node, q)
    before = pose(node)
    q[0] = 0.02
    master = node._fk(node.src[1], q)
    expected = node.mapper.target(master, before)
    feed(node, q)
    after = pose(node)
    assert distance(before, after)[0] > 0.001
    dp, dr = distance(expected, after)
    assert dp < node.ik_tol and dr < node.rot_tol


def test_clutch_hold_resume_and_repeated_true(controller):
    node = controller
    q = [0.0] * 6
    feed(node, q)
    q[0] = 0.02
    feed(node, q)
    saved = list(node.q_dst)
    node._on_clutch(Bool(data=False))
    q[0] = 0.3
    feed(node, q)
    assert node.q_dst == saved
    node._on_clutch(Bool(data=True))
    feed(node, q)
    assert node.q_dst == saved
    for _ in range(3):
        node._on_clutch(Bool(data=True))
        q[0] += 0.005
        feed(node, q)
    assert node.q_dst != saved


def test_camera_changes_and_scale_alone_cannot_move_slave(controller):
    node = controller
    q = [0.0] * 6
    feed(node, q)
    q[0] = 0.02
    feed(node, q)
    saved = list(node.q_dst)
    camera = PoseStamped()
    camera.header.frame_id = 'world'
    camera.pose.position.z = 1.0
    camera.pose.orientation.z = math.sin(math.pi / 4)
    camera.pose.orientation.w = math.cos(math.pi / 4)
    node._on_camera(camera)
    feed(node, q)
    assert node.q_dst == saved
    node._on_scale(Float64(data=0.8))
    feed(node, q)
    assert node.q_dst == saved
    camera.pose.position.x = 1.0
    node._on_camera(camera)
    feed(node, q)
    assert node.q_dst == saved
    q[0] += 0.01
    expected = node.mapper.target(node._fk(node.src[1], q), pose(node))
    feed(node, q)
    dp, dr = distance(expected, pose(node))
    assert dp < node.ik_tol and dr < node.rot_tol
    assert node.q_dst != saved


def test_boundary_does_not_accumulate_unreachable_motion(controller):
    node = controller
    q = [0.0] * 6
    feed(node, q)
    saved = list(node.q_dst)
    # A tight box around the starting pose forces a real workspace clamp.
    p = pose(node).p
    node.bounds = ([p[i] - 0.001 for i in range(3)], [p[i] + 0.001 for i in range(3)])
    q[0] = 0.5
    feed(node, q)
    assert 'boundary' in node.status
    anchor, _ = node.mapper.anchor
    assert distance(anchor, node._fk(node.src[1], q))[0] < 1e-10
    held = list(node.q_dst)
    for _ in range(5):
        feed(node, q)
    assert node.q_dst == held
    # Recover from this master position without travelling back to original zero.
    node.bounds = ([-0.65, -0.65, 0.05], [0.65, 0.65, 0.95])
    q[0] -= 0.005
    feed(node, q)
    assert node.q_dst != held
    assert all(math.isfinite(v) for v in node.q_dst + saved)


def test_invalid_and_stale_input_holds_and_reindexes(controller):
    node = controller
    q = [0.0] * 6
    feed(node, q)
    saved = list(node.q_dst)
    feed(node, [float('nan')] * 6)
    assert node.q_src is None and node.q_dst == saved
    q[0] = 0.2
    feed(node, q)
    assert node.q_dst == saved
    node.last_input -= 10
    node._tick()
    assert node.q_src is None and node.q_dst == saved
    feed(node, [5.0] * 6)
    assert node.q_src is None
    node._on_master_joints(JointState(name=['wrong'], position=[0.0]))
    assert node.q_src is None


def test_orientation_is_absolute_with_fixed_offset():
    mapping = MotionMapping()
    a = kdl.Frame(kdl.Rotation.RPY(0.1, 0.2, 0.3), kdl.Vector(0.0, 0.0, 0.0))
    b = kdl.Frame(kdl.Rotation.RPY(-0.3, 0.5, 0.1), kdl.Vector(0.2, 0.1, 0.4))
    mapping.set_camera(kdl.Rotation.RotZ(math.pi / 2))
    mapping.reindex(a, b)
    new = kdl.Frame(kdl.Rotation.RPY(0.2, 0.3, -0.2), kdl.Vector(0.1, 0.0, 0.0))
    target = mapping.target(new, b)
    assert (target.p - b.p - kdl.Vector(0.0, 0.15, 0.0)).Norm() < 1e-9
    expected = mapping.camera * new.M * mapping.offset
    assert (expected.Inverse() * target.M).GetRot().Norm() < 1e-9


def test_camera_delta_is_right_multiplied_and_clutch_gated():
    camera = SimpleNamespace(engaged=False,
                             frame=kdl.Frame(kdl.Rotation.RotZ(math.pi / 2)),
                             _publish=lambda: None)
    delta = Transform()
    delta.rotation.w = 1.0
    delta.translation.x = 0.1
    CameraControl._on_delta(camera, delta)
    assert camera.frame.p.Norm() == 0
    camera.engaged = True
    CameraControl._on_delta(camera, delta)
    assert (camera.frame.p - kdl.Vector(0.0, 0.1, 0.0)).Norm() < 1e-9


def test_invalid_camera_quaternion_is_rejected():
    with pytest.raises(ValueError):
        frame_from_pose([0.0] * 3, [0.0] * 4)
    with pytest.raises(ValueError):
        frame_from_pose([float('nan'), 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])


def test_camera_master_holds_arm_and_reanchors_after_interruptions(controller):
    node = controller
    camera = SimpleNamespace(engaged=True,
                             frame=kdl.Frame(kdl.Rotation.RPY(0.3, -0.4, 0.5)),
                             _publish=lambda: None)
    node.pub_camera = SimpleNamespace(publish=lambda msg: CameraControl._on_delta(camera, msg))
    q = [0.0] * 6
    feed(node, q)
    held = list(node.q_dst)
    node._on_camera_clutch(Bool(data=True))
    feed(node, q)
    start = kdl.Frame(camera.frame)
    master0 = node._fk(node.src[1], q)
    # Camera control works even with robot clutch released, including rotation.
    node._on_clutch(Bool(data=False))
    for i in range(1, 4):
        node._on_camera_clutch(Bool(data=True))
        q[0], q[5] = 0.01 * i, 0.02 * i
        feed(node, q)
    master = node._fk(node.src[1], q)
    expected = start * kdl.Frame(master.M * master0.M.Inverse(),
                                 node.mapper.scale * (master.p - master0.p))
    assert max(distance(camera.frame, expected)) < 1e-8
    assert node.q_dst == held
    node._on_gripper(Float64(data=0.5))
    assert node.gripper == 0.0
    saved = kdl.Frame(camera.frame)
    for _ in range(3):
        feed(node, q)
    assert max(distance(camera.frame, saved)) < 1e-8
    for interruption in ('invalid', 'timeout', 'scale'):
        if interruption == 'invalid':
            feed(node, [float('nan')] * 6)
        elif interruption == 'timeout':
            node.last_input -= 10
            node._tick()
        else:
            node._on_scale(Float64(data=0.8))
        q[0] += 0.01
        feed(node, q)
        assert max(distance(camera.frame, saved)) < 1e-8
    node._on_camera_clutch(Bool(data=False))
    node._on_clutch(Bool(data=True))
    feed(node, q)
    assert node.q_dst == held
    q[0] += 0.005
    feed(node, q)
    assert node.q_dst != held
    assert max(distance(camera.frame, saved)) < 1e-8
