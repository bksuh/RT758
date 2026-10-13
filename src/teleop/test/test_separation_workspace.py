"""Regression cases from the midterm arm overlap and joint-rate drift."""
import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import PyKDL as kdl
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from teleop.midterm_inputs import MASTER_JOINTS
from teleop.midterm_launch import HOME_DEGREES
from teleop.separation_workspace import SeparationWorkspace
from test_midterm_behavior import make_controller, pose_message
from test_midterm_behavior import ros_context  # noqa: F401
import xacro


def test_rate_limit_keeps_reachable_target_until_stationary_master_is_reached():
    node = make_controller(max_joint_step=0.001, reindex_orientation=True)
    try:
        node._on_camera(pose_message(kdl.Frame()))
        q = [0.0, 0.3, -0.4, 0.0, 0.5, 0.0]
        node._on_master_joints(JointState(name=MASTER_JOINTS, position=q))
        node._on_clutch(Bool(data=True))
        node._tick()
        q[0] += 0.08
        node._on_master_joints(JointState(name=MASTER_JOINTS, position=q))
        target = node.mapper.target(node._master_frame(), node._fk(node.dst[1], node.q_dst))
        for _ in range(250):
            before = list(node.q_dst)
            node._tick()
            assert max(abs(a - b) for a, b in zip(before, node.q_dst)) <= 0.001 + 1e-12
        reached = node._fk(node.dst[1], node.q_dst)
        assert (target.p - reached.p).Norm() < 0.002
        assert (target.M.Inverse() * reached.M).GetRot().Norm() < 0.02
    finally:
        node.destroy_node()


def test_separation_geometry_accepts_homes_and_rejects_recorded_overlap():
    path = Path(get_package_share_directory('omy_description')) / 'urdf/omy_f3m.urdf.xacro'
    description = xacro.process_file(str(path)).toxml()
    overlapping = [
        [-2.033628436, 1.547167420, -1.323053227, 0.262514045, 1.539697341, 0.832322725],
        [1.952488576, -1.663263152, 1.482956433, -2.477274377, -4.851461598, -2.985504199],
    ]
    for index, sign in enumerate((1.0, -1.0)):
        guard = SeparationWorkspace(description, [sign, 0.0, 0.0], -0.33)
        names = [f'joint{i}' for i in range(1, 7)]
        home = dict(zip(names, [sign * math.radians(v) for v in HOME_DEGREES]))
        for grip in (0.0, 0.5, 1.13514578304):
            assert guard.allows({**home, 'rh_r1_joint': grip})
        assert not guard.allows(dict(zip(names, overlapping[index])))
