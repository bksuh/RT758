"""Midterm check: teleop.py + two OMY visualisations + masters + cockpit GUI.

  ros2 launch teleop eval.launch.py            # real instructor inputs
  ros2 launch teleop eval.launch.py sim:=true  # desk test: GUI sliders act as the masters
"""
from typing import List

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import (
    Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    def xml(package, filename):
        return ParameterValue(Command([
            'xacro ', PathJoinSubstitution([FindPackageShare(package), 'urdf', filename])]),
            value_type=str)

    master_xml = xml('omni_description', 'omni.urdf')
    slave_xml = xml('omy_description', 'omy_f3m.urdf.xacro')
    actions = [
        DeclareLaunchArgument('sim', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('render', default_value='true',
                              description='Publish /camera/image_raw from the virtual camera'),
        DeclareLaunchArgument('position_scale', default_value='1.5'),
        DeclareLaunchArgument('camera_z', default_value='0.5',
                              description='Initial camera height above world z=0 [m]'),
        DeclareLaunchArgument('spacing', default_value='0.8',
                              description='Distance between the two OMY (and Omni) models [m]'),
        DeclareLaunchArgument('yaw_deg', default_value='90.0',
                              description='Yaw of every model base about world z [deg]'),
    ]
    rig_xml = ParameterValue(Command([
        'xacro ', PathJoinSubstitution([FindPackageShare('teleop'), 'urdf', 'camera_rig.urdf.xacro'])]),
        value_type=str)
    yaw = PythonExpression(['3.141592653589793 / 180.0 * ', LaunchConfiguration('yaw_deg')])
    # Visualisation: RViz TF uses lower-case prefixes, topics follow the spec names.
    for index in (0, 1):
        n = index + 1
        offset = PythonExpression([str(index - 0.5), ' * ', LaunchConfiguration('spacing')])
        for ns, tf_prefix, xml_param in [(f'OMY{n}', f'omy{n}/', slave_xml),
                                         (f'omni{n}', f'omni{n}/', master_xml)]:
            actions.append(Node(
                package='robot_state_publisher', executable='robot_state_publisher',
                namespace=ns, output='log',
                parameters=[{'robot_description': xml_param, 'frame_prefix': tf_prefix}]))
        for child, x in [(f'omni{n}/base', -0.85), (f'omy{n}/world', 0.0)]:
            actions.append(Node(
                package='tf2_ros', executable='static_transform_publisher', output='log',
                name=child.replace('/', '_') + '_anchor',
                arguments=['--x', str(x), '--y', offset, '--z', '0', '--yaw', yaw,
                           '--frame-id', 'world', '--child-frame-id', child]))
    camera_initial = ParameterValue(
        PythonExpression(['[-0.3, 0.0, ', LaunchConfiguration('camera_z'), ', 0.0, 0.0, -1.5707963267948966]']),
        value_type=List[float])
    yaw_param = ParameterValue(yaw, value_type=float)
    spacing_param = ParameterValue(LaunchConfiguration('spacing'), value_type=float)
    actions.append(Node(
        package='teleop', executable='teleop', name='teleop', output='screen',
        parameters=[{'master_urdf': master_xml, 'slave_urdf': slave_xml,
                     'base_yaw': yaw_param, 'spacing': spacing_param,
                     'camera_initial': camera_initial,
                     'position_scale': ParameterValue(
                         LaunchConfiguration('position_scale'), value_type=float)}]))
    actions.append(Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        namespace='camera_rig', output='log', parameters=[{'robot_description': rig_xml}]))
    actions.append(Node(
        package='teleop', executable='camera_render', output='screen',
        condition=IfCondition(LaunchConfiguration('render')),
        parameters=[{'slave_urdf': slave_xml}]))
    actions.append(Node(
        package='teleop', executable='teleop_gui', output='screen',
        condition=IfCondition(LaunchConfiguration('gui')),
        parameters=[{'sim': ParameterValue(LaunchConfiguration('sim'), value_type=bool)}]))
    actions.append(Node(
        package='rviz2', executable='rviz2', output='log',
        condition=IfCondition(LaunchConfiguration('rviz')),
        arguments=['-d', PathJoinSubstitution([FindPackageShare('teleop'), 'rviz', 'eval.rviz'])]))
    return LaunchDescription(actions)
