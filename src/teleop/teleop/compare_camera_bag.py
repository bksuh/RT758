"""Replay master/clutch inputs offline and compare against camera/pose_cmd."""
import argparse
import csv
import json
import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from rclpy.serialization import deserialize_message
import rosbag2_py
from rosidl_runtime_py.utilities import get_message

from teleop.master_camera_mapping import MasterCameraMapping
from teleop.midterm_camera import look_at
from teleop.midterm_inputs import ordered_positions
from teleop.midterm_model import master_description
from teleop.motion_mapping import frame_from_pose


def statistics(rows):
    if not rows:
        return {'samples': 0}
    return {
        'samples': len(rows),
        'position_rmse_m': math.sqrt(sum(r[-2] ** 2 for r in rows) / len(rows)),
        'position_max_m': max(r[-2] for r in rows),
        'rotation_rmse_deg': math.sqrt(sum(r[-1] ** 2 for r in rows) / len(rows)),
        'rotation_max_deg': max(r[-1] for r in rows),
    }


def compare_bag(bag, description=None):
    """Use recording order; reference values never update the predicted state."""
    if description is None:
        path = Path(get_package_share_directory('omni_description')) / 'urdf/omni.urdf'
        description = master_description(path.read_text())
    mapping = MasterCameraMapping(description)
    frame = look_at([0.0, 0.165421, 0.65], [0.0, -0.28, 0.43])
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    required = ['/omni2/joint_states', '/clutch/camera', '/camera/pose_cmd']
    if any(t not in types for t in required):
        raise ValueError('Comparison requires Omni2, camera clutch, and camera/pose_cmd')
    reader.set_filter(rosbag2_py.StorageFilter(topics=required))
    rows, start = [], None
    masters = invalid = intervals = 0
    while reader.has_next():
        topic, data, stamp_ns = reader.read_next()
        if start is None:
            start = stamp_ns
        msg = deserialize_message(data, types[topic])
        if topic == '/clutch/camera':
            intervals += bool(msg.data) and not mapping.engaged
            mapping.set_clutch(msg.data)
        elif topic == '/omni2/joint_states':
            masters += 1
            try:
                joints = ordered_positions(msg, [f'omni2_m{i}' for i in range(1, 7)])
                stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                delta = mapping.update(joints, stamp if stamp else stamp_ns * 1e-9)
            except ValueError:
                mapping.invalidate()
                invalid += 1
                continue
            if delta is not None:
                frame = frame * delta
        else:
            if msg.header.frame_id != 'world':
                raise ValueError('Reference camera pose must be expressed in world')
            p, q = msg.pose.position, msg.pose.orientation
            reference = frame_from_pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
            error = reference.M.Inverse() * frame.M
            rows.append([(stamp_ns - start) * 1e-9, *frame.p, *reference.p,
                         (frame.p - reference.p).Norm(), math.degrees(error.GetRot().Norm())])
    if not rows or not masters or not intervals:
        raise ValueError('Bag contains no usable camera comparison sequence')
    report = {
        'bag': str(Path(bag).resolve()), 'master_samples': masters,
        'invalid_master_samples': invalid, 'camera_clutch_intervals': intervals,
        'alignment': 'recording order; latest prediction; no reference resets or fitting',
        'all': statistics(rows),
        'before_100_seconds': statistics([r for r in rows if r[0] < 100.0]),
        'from_100_seconds': statistics([r for r in rows if r[0] >= 100.0]),
    }
    return report, rows


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', help='MCAP file or rosbag directory')
    parser.add_argument('--output', type=Path, help='Write per-sample CSV and sibling JSON report')
    parsed = parser.parse_args(args)
    report, rows = compare_bag(parsed.bag)
    if parsed.output:
        parsed.output.parent.mkdir(parents=True, exist_ok=True)
        with parsed.output.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['time_s', 'pred_x', 'pred_y', 'pred_z', 'ref_x', 'ref_y', 'ref_z',
                             'position_error_m', 'rotation_error_deg'])
            writer.writerows(rows)
        parsed.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
