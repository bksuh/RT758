"""Shared launch assembly; each slave has exactly one command publisher."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def homework_launch(dual=False):
    count = 2 if dual else 1
    scale = ParameterValue(LaunchConfiguration('position_scale'), value_type=float)

    def description(package, filename):
        return ParameterValue(Command([
            'xacro ', PathJoinSubstitution([FindPackageShare(package), 'urdf', filename])]),
            value_type=str)

    master_xml = description('omni_description', 'omni.urdf')
    slave_xml = description('omy_description', 'omy_f3m.urdf.xacro')
    actions = [
        DeclareLaunchArgument('position_scale', default_value='1.5'),
        DeclareLaunchArgument('use_omni_gui', default_value='true',
                              description='Disable when external master publishers are used'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('orientation_mode', default_value='absolute',
                              choices=['absolute', 'fixed']),
    ]
    for index in range(count):
        suffix = str(index + 1) if dual else ''
        master, slave = f'omni{suffix}', f'omy{suffix}'
        control = f'/teleop{suffix}' if dual else '/teleop'
        clutch = '/clutch/robot' if dual else '/teleop/clutch'
        offset = (index - 0.5) * 1.2 if dual else 0.0
        for namespace, xml in [(master, master_xml), (slave, slave_xml)]:
            prefix = f'{namespace}/' if dual else ''
            actions.append(Node(
                package='robot_state_publisher', executable='robot_state_publisher',
                namespace=namespace, output='screen',
                parameters=[{'robot_description': xml, 'frame_prefix': prefix}]))
        actions.append(Node(
            package='teleop', executable='master_gui', namespace=master,
            condition=IfCondition(LaunchConfiguration('use_omni_gui')),
            parameters=[{'robot_description': master_xml, 'rate': 50,
                         'show_camera_controls': dual and index == 1,
                         'position_scale': scale}],
            remappings=[('clutch', clutch), ('status', f'{control}/status'),
                        ('reanchor', f'{control}/reanchor'),
                        ('gripper', f'{control}/gripper'), ('scale', f'{control}/scale')],
            output='screen'))
        actions.append(Node(
            package='teleop', executable='cartesian_teleop', name=f'cartesian_teleop{suffix}',
            output='screen',
            parameters=[{'position_scale': scale, 'camera_enabled': dual,
                         'camera_master': dual and index == 1,
                         'orientation_mode': LaunchConfiguration('orientation_mode')}],
            remappings=[('/omni/joint_states', f'/{master}/joint_states'),
                        ('/omni/robot_description', f'/{master}/robot_description'),
                        ('/omy/robot_description', f'/{slave}/robot_description'),
                        ('/omy/joint_states', f'/{slave}/joint_states'),
                        ('/teleop/clutch', clutch),
                        ('/teleop/reanchor', f'{control}/reanchor'),
                        ('/teleop/gripper', f'{control}/gripper'),
                        ('/teleop/scale', f'{control}/scale'),
                        ('/teleop/status', f'{control}/status')]))
        anchors = [(f'{master}/base' if dual else 'base', -0.85, offset)]
        if dual:
            anchors.append((f'{slave}/world', 0.0, offset))
        for child, x, y in anchors:
            actions.append(Node(
                package='tf2_ros', executable='static_transform_publisher',
                name=f'{child.replace("/", "_")}_anchor',
                arguments=['--x', str(x), '--y', str(y), '--z', '0',
                           '--frame-id', 'world', '--child-frame-id', child]))
    if dual:
        actions.extend([
            DeclareLaunchArgument('camera_view', default_value=LaunchConfiguration('rviz'),
                                  description='Open the virtual camera RViz window'),
            Node(package='teleop', executable='camera_control', output='screen',
                 parameters=[{'initial_position': [0.0, 0.0, 3.0],
                              'initial_rpy': [3.141592653589793, 0.0, 0.0]}]),
            # Optical camera: +Z forward, +X right, +Y down. RViz's frame
            # view uses +X forward, +Y left, +Z up instead.
            Node(package='tf2_ros', executable='static_transform_publisher',
                 name='camera_view_axes',
                 arguments=['--qx', '0.5', '--qy', '-0.5', '--qz', '0.5', '--qw', '0.5',
                            '--frame-id', 'teleop_camera',
                            '--child-frame-id', 'teleop_camera_view']),
            Node(package='rviz2', executable='rviz2', name='virtual_camera_view',
                 output='screen', condition=IfCondition(LaunchConfiguration('camera_view')),
                 arguments=['-d', PathJoinSubstitution([
                     FindPackageShare('teleop'), 'rviz', 'camera_view.rviz'])]),
        ])
    actions.append(Node(
        package='rviz2', executable='rviz2', output='screen',
        condition=IfCondition(LaunchConfiguration('rviz')),
        arguments=['-d', PathJoinSubstitution([
            FindPackageShare('teleop'), 'rviz', 'hw5.rviz' if dual else 'teleop.rviz'])]))
    return LaunchDescription(actions)
