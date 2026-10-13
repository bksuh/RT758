"""Reproducible dual-arm configuration for the revised midterm evaluation."""
import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction, TimerAction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import PyKDL as kdl
from teleop.midterm_camera import look_at
from teleop.midterm_model import master_description
import xacro


HOME_DEGREES = [-115.390684, 9.502481, 107.779074, -117.281555, 115.390684, 0.0]
CAMERA_INITIAL_POSITION = [0.0, 0.165421, 0.65]
CAMERA_LOOK_AT = [0.0, -0.28, 0.43]
CAMERA_INITIAL_ROTATION = look_at(CAMERA_INITIAL_POSITION, CAMERA_LOOK_AT).M
POSITION_BASIS = kdl.Rotation.RotX(math.pi / 2)
# Repo Omni tool -> OMY tool: Rx(pi) R_master Ry(pi) at the initial view.
# Only subsequent camera rotation changes that absolute alignment. Position
# remains clutch-relative in the current optical view; it uses a different basis.
ORIENTATION_ALIGNMENT = (POSITION_BASIS.Inverse() * CAMERA_INITIAL_ROTATION.Inverse()
                         * kdl.Rotation.RotX(math.pi))
ROBOT_MAPPING_PARAMETERS = {
    'position_scale': 1.2, 'publish_rate': 100.0, 'max_joint_step': 0.048,
    'rate_limited_tracking': True,
    'max_ik_branch_step': 0.5, 'ik_rotation_weight': 0.3,
    'max_position_step': 0.004, 'max_rotation_step': 0.03,
    'reindex_orientation': False, 'orientation_mode': 'absolute',
    'orientation_alignment_rpy': list(ORIENTATION_ALIGNMENT.GetRPY()),
    'orientation_offset_rpy': [0.0, math.pi, 0.0],
    'source_joint_signs': [1.0, 1.0, 1.0, 1.0, 1.0, -1.0],
    'source_tip_offset': [0.0, -0.0525, 0.0],
    'source_limit_tolerance': 0.01,
    'camera_enabled': True, 'hold_on_camera_clutch': True, 'clutch_engaged': False,
    # Omni base X right/Y forward/Z up -> optical X right/Y down/Z forward.
    'master_to_camera_rpy': [math.pi / 2, 0.0, 0.0],
}
INPUT_TOPICS = [
    '/omni1/joint_states', '/omni2/joint_states',
    '/omni1/gripper/joint_states', '/omni2/gripper/joint_states',
    '/clutch/robot', '/clutch/camera', '/camera/pose_cmd', '/virtual_camera/camera_info',
]


def _setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    def enabled(name):
        return arg(name).lower() == 'true'

    share = Path(get_package_share_directory('teleop'))
    master_path = arg('master_model')
    master_xml = xacro.process_file(master_path).toxml()
    # The recorded pitch reaches -0.89 rad, outside the old GUI's -0.5
    # range. Adjust validation only; preserve this repo's FK axes/origins.
    master_xml = master_description(master_xml, float(arg('master_pitch_lower')))
    slave_path = Path(get_package_share_directory('omy_description')) / 'urdf/omy_f3m.urdf.xacro'
    slave_xml = xacro.process_file(str(slave_path)).toxml()
    clock = {'use_sim_time': enabled('use_sim_time')}
    source = arg('camera_source')
    margin = float(arg('separation_margin'))
    if not math.isfinite(margin) or margin < 0:
        raise ValueError('separation_margin must be finite and non-negative')
    actions = []
    for index in (1, 2):
        master, slave = f'omni{index}', f'OMY{index}'
        base_x = 0.35 if index == 1 else -0.35
        for namespace, xml in ((master, master_xml), (slave, slave_xml)):
            remaps = ([('joint_states', f'/{master}/model_joint_states')]
                      if namespace == master else [])
            actions.append(Node(
                package='robot_state_publisher', executable='robot_state_publisher',
                namespace=namespace, output='screen',
                parameters=[clock, {'robot_description': xml, 'frame_prefix': f'{namespace}/',
                                    'publish_frequency': 100.0}], remappings=remaps))
        actions.append(Node(
            package='teleop', executable='midterm_inputs', namespace=master, output='screen',
            parameters=[clock, {'master': master,
                                'gripper_open_angle': float(arg('gripper_open_angle'))}]))
        actions.append(Node(
            package='teleop', executable='cartesian_teleop', name=f'midterm_teleop{index}',
            output='screen', parameters=[clock, {
                **ROBOT_MAPPING_PARAMETERS,
                'position_scale': float(arg('robot_translation_scale')),
                'separation_enabled': enabled('robot_separation'),
                'separation_normal': [1.0 if index == 1 else -1.0, 0.0, 0.0],
                'separation_minimum': -0.35 + margin,
                'target_home': [math.radians(v if index == 1 else -v) for v in HOME_DEGREES],
                'camera_master': False,
            }], remappings=[
                ('/omni/joint_states', f'/{master}/model_joint_states'),
                ('/omni/robot_description', f'/{master}/robot_description'),
                ('/omy/robot_description', f'/{slave}/robot_description'),
                ('/omy/joint_states', f'/{slave}/joint_states'),
                ('/teleop/clutch', '/clutch/robot'),
                ('/teleop/gripper', f'/{master}/gripper_command'),
                ('/teleop/status', f'/midterm/{slave}/status'),
                ('/teleop/reanchor', f'/midterm/{slave}/reanchor'),
                ('/teleop/scale', f'/midterm/{slave}/scale'),
            ]))
        for child, x, y in ((f'{slave}/world', base_x, 0.0),
                            (f'{master}/base', base_x, 0.8)):
            actions.append(Node(
                package='tf2_ros', executable='static_transform_publisher',
                name=child.replace('/', '_') + '_anchor', parameters=[clock],
                arguments=['--x', str(x), '--y', str(y), '--z', '0',
                           '--frame-id', 'world', '--child-frame-id', child]))
    actions.extend([
        Node(package='teleop', executable='midterm_camera', output='screen',
             parameters=[clock, {
                 'camera_source': source, 'initial_position': CAMERA_INITIAL_POSITION,
                 'master_description': master_xml,
                 'look_at_target': CAMERA_LOOK_AT}]),
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='camera_optical_identity', parameters=[clock],
             arguments=['--frame-id', 'teleop_camera',
                        '--child-frame-id', 'teleop_camera_optical_frame']),
    ])
    if enabled('rviz'):
        for name, config in (('midterm_omni_view', 'midterm_omni.rviz'),
                             ('midterm_omy_view', 'midterm_omy.rviz')):
            actions.append(Node(package='rviz2', executable='rviz2', name=name,
                                parameters=[clock],
                                arguments=['-d', str(share / 'rviz' / config)]))
    if enabled('clutch_gui'):
        actions.append(Node(package='teleop', executable='clutch_status', parameters=[clock]))
    if enabled('play_bag'):
        bag = Path(arg('bag')).expanduser().resolve()
        if not bag.exists():
            raise ValueError(f'Bag does not exist: {bag}')
        rate = float(arg('bag_rate'))
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('bag_rate must be finite and positive')
        cmd = ['ros2', 'bag', 'play', str(bag), '--rate', str(rate), '--topics', *INPUT_TOPICS]
        if enabled('use_sim_time'):
            cmd += ['--clock', '100']
        actions.append(TimerAction(period=4.0, actions=[ExecuteProcess(cmd=cmd, output='screen')]))
    actions.append(LogInfo(
        msg=f'Midterm: camera_source={source}; outputs /OMY1/joint_states, /OMY2/joint_states'))
    return actions


def midterm_launch():
    master = str(Path(get_package_share_directory('omni_description')) / 'urdf/omni.urdf')
    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('clutch_gui', default_value=LaunchConfiguration('rviz'),
                              choices=['true', 'false']),
        DeclareLaunchArgument('play_bag', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('bag', default_value='ros_bag/midterm_bag'),
        DeclareLaunchArgument('bag_rate', default_value='1.0'),
        DeclareLaunchArgument('use_sim_time', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('camera_source', default_value='master', choices=['pose', 'master']),
        DeclareLaunchArgument('robot_translation_scale', default_value='1.2'),
        DeclareLaunchArgument('robot_separation', default_value='false',
                              choices=['true', 'false']),
        DeclareLaunchArgument('separation_margin', default_value='0.02'),
        DeclareLaunchArgument('master_model', default_value=master),
        DeclareLaunchArgument('master_pitch_lower', default_value='-1.0'),
        DeclareLaunchArgument('gripper_open_angle', default_value=str(math.pi / 4)),
        OpaqueFunction(function=_setup),
    ])
