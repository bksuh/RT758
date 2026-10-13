"""Opt-in deterministic replay of every message in the actual input bag."""
from collections import Counter
import json
import math
import os
from types import SimpleNamespace

from mesh_clearance import mesh_clearance  # noqa: F401
import PyKDL as kdl
import pytest
from rclpy.serialization import deserialize_message
import rosbag2_py
from rosidl_runtime_py.utilities import get_message

from teleop.midterm_inputs import MidtermInputs
from test_midterm_behavior import make_camera, make_controller, params, pose_message
from test_midterm_behavior import ros_context  # noqa: F401


@pytest.mark.skipif(not os.environ.get('MIDTERM_BAG'), reason='Set MIDTERM_BAG to run full replay')
@pytest.mark.parametrize('source,separated',
                         [('pose', False), ('master', False), ('master', True)])
def test_full_bag_holds_limits_continuity_and_camera_delta(
        source, separated, mesh_clearance):  # noqa: F811
    arms = [make_controller(
        i, separation_enabled=separated,
        separation_normal=[1.0 if i == 1 else -1.0, 0.0, 0.0],
        separation_minimum=-0.33) for i in (1, 2)]
    adapters = [MidtermInputs(parameter_overrides=params(master=f'omni{i}')) for i in (1, 2)]
    camera = make_camera(source)
    counts, status = Counter(), [Counter(), Counter()]
    changed = [0, 0]
    max_step = [0.0, 0.0]
    gripper_ranges = [[math.inf, -math.inf], [math.inf, -math.inf]]
    camera_updates = []
    distances, x_gaps = [], []
    clearances = [[], []]
    mesh_distances = []

    def camera_publish():
        for arm in arms:
            arm._on_camera(pose_message(camera.frame))
        if camera.engaged:
            camera._publish_delta()

    def delta(msg):
        p, q = msg.transform.translation, msg.transform.rotation
        relative = kdl.Frame(kdl.Rotation.Quaternion(q.x, q.y, q.z, q.w),
                             kdl.Vector(p.x, p.y, p.z))
        reconstructed = camera.reference * relative
        assert (reconstructed.p - camera.frame.p).Norm() < 1e-10
        assert (reconstructed.M.Inverse() * camera.frame.M).GetRot().Norm() < 1e-10
        camera_updates.append(relative.p.Norm())

    camera._publish = camera_publish
    camera.delta_pub = SimpleNamespace(publish=delta)
    for adapter, arm in zip(adapters, arms):
        adapter.joints_pub = SimpleNamespace(publish=arm._on_master_joints)
        adapter.gripper_pub = SimpleNamespace(publish=arm._on_gripper)
        arm.pub_slave = SimpleNamespace(publish=lambda msg: None)
    camera_publish()
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=os.environ['MIDTERM_BAG'], storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    next_tick = None

    def tick():
        camera_publish()
        for i, arm in enumerate(arms):
            before = list(arm.q_dst)
            held = arm.camera_clutch or not arm.clutch_engaged
            arm._tick()
            steps = [abs(a - b) for a, b in zip(before, arm.q_dst)]
            max_step[i] = max(max_step[i], *steps)
            changed[i] += max(steps) > 1e-8
            if held:
                assert arm.q_dst == before
            assert all(math.isfinite(v) for v in arm.q_dst)
            assert max(steps) <= 0.048 + 1e-12
            assert all(lo <= q <= hi for q, lo, hi in zip(arm.q_dst, arm.dst[3], arm.dst[4]))
            status[i][arm.status] += 1
            gripper_ranges[i][0] = min(gripper_ranges[i][0], arm.gripper)
            gripper_ranges[i][1] = max(gripper_ranges[i][1], arm.gripper)
            if separated:
                positions = {**dict(zip(arm.dst[0], arm.q_dst)), arm.gripper_joint: arm.gripper}
                clearance = arm.separation.clearance(positions)
                assert clearance >= -1e-9
                clearances[i].append(clearance)
        tips = [arm._fk(arm.dst[1], arm.q_dst).p + kdl.Vector(x, 0.0, 0.0)
                for arm, x in zip(arms, (0.35, -0.35))]
        distances.append((tips[0] - tips[1]).Norm())
        x_gaps.append(tips[0].x() - tips[1].x())
        distance, links = mesh_clearance.distance(
            arms[0].q_dst, arms[1].q_dst, [arm.gripper for arm in arms])
        assert distance > 0.0, f'Inter-arm visual overlap: {distance:.6f} m, {links}'
        mesh_distances.append(distance)

    try:
        while reader.has_next():
            topic, data, stamp = reader.read_next()
            if next_tick is None:
                next_tick = stamp
            while next_tick <= stamp:
                tick()
                next_tick += 10_000_000
            msg = deserialize_message(data, types[topic])
            counts[topic] += 1
            if topic == '/clutch/robot':
                for arm in arms:
                    arm._on_clutch(msg)
            elif topic == '/clutch/camera':
                camera._on_clutch(msg)
                for arm in arms:
                    arm._on_camera_clutch(msg)
            elif topic == '/camera/pose_cmd':
                before = kdl.Frame(camera.frame)
                camera._on_pose_cmd(msg)
                if not camera.engaged:
                    assert (before.p - camera.frame.p).Norm() == 0
                    assert (before.M.Inverse() * camera.frame.M).GetRot().Norm() < 1e-10
            elif topic == '/virtual_camera/camera_info':
                camera._on_info(msg)
            else:
                for i, adapter in enumerate(adapters, 1):
                    if topic == f'/omni{i}/joint_states':
                        adapter._joints(msg)
                        if i == 2:
                            camera._on_master(msg)
                        assert arms[i - 1].q_src is not None, 'Valid bag sample rejected'
                    elif topic == f'/omni{i}/gripper/joint_states':
                        before = arms[i - 1].gripper
                        adapter._gripper(msg)
                        if arms[i - 1].camera_clutch or not arms[i - 1].clutch_engaged:
                            assert arms[i - 1].gripper == before
        tick()
        assert min(changed) > (100 if separated else 500), changed
        assert len(camera_updates) > 100 and max(camera_updates) > 0.01
        assert all(hi - lo > (0.0 if separated else 0.3) for lo, hi in gripper_ranges)
        # Bag-specific regression for the former crossed arms / 8 mm tip separation.
        # This does not substitute for a general inter-arm collision test.
        assert min(distances) > 0.07
        assert min(x_gaps) > 0.0
        print('\nBAG_VALIDATION ' + json.dumps({
            'camera_source': source,
            'separation_enabled': separated,
            'minimum_ee_distance_m': min(distances), 'minimum_ee_x_gap_m': min(x_gaps),
            'minimum_visual_mesh_clearance_m': min(mesh_distances),
            'visual_mesh_samples': len(mesh_distances),
            'minimum_guard_clearance_m': [min(v) if v else None for v in clearances],
            'messages': dict(counts), 'moving_ticks': changed, 'max_joint_step_rad': max_step,
            'gripper_ranges': gripper_ranges, 'camera_deltas_checked': len(camera_updates),
            'status_ticks': [dict(s) for s in status],
        }, indent=2))
    finally:
        for node in [*arms, *adapters, camera]:
            node.destroy_node()
