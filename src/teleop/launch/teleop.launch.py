"""Drive the omy_f3m arm from the omni stylus, both shown in one RViz2.

The two robots keep their own namespaces so that ``joint_states`` and
``robot_description`` do not collide; their TF frame names are already
distinct, and a static transform parents the omni base to the omy world so
that both trees show up in a single RViz view.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    omni_share = FindPackageShare('omni_description')
    omy_share = FindPackageShare('omy_description')
    teleop_share = FindPackageShare('teleop')

    position_scale = LaunchConfiguration('position_scale')
    rviz_config = LaunchConfiguration('rviz_config')

    declare_scale = DeclareLaunchArgument(
        'position_scale',
        default_value='5.0',
        description='How much the omni stylus travel is magnified on omy_f3m.',
    )
    declare_rviz = DeclareLaunchArgument(
        'rviz_config',
        default_value=PathJoinSubstitution([teleop_share, 'rviz', 'teleop.rviz']),
        description='Absolute path to the RViz2 config file.',
    )

    omni_description = ParameterValue(
        Command(['xacro ', PathJoinSubstitution([omni_share, 'urdf', 'omni.urdf'])]),
        value_type=str)
    omy_description = ParameterValue(
        Command(['xacro ', PathJoinSubstitution([omy_share, 'urdf', 'omy_f3m.urdf.xacro'])]),
        value_type=str)

    # --- source robot: omni, driven by the GUI sliders -------------------
    omni_rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace='omni',
        output='screen',
        parameters=[{'robot_description': omni_description}],
    )
    omni_gui = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        namespace='omni',
    )

    # --- target robot: omy_f3m, driven by the teleop node ----------------
    omy_rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace='omy',
        output='screen',
        parameters=[{'robot_description': omy_description}],
    )

    teleop = Node(
        package='teleop',
        executable='omni_to_omy',
        name='omni_to_omy_teleop',
        output='screen',
        parameters=[{'position_scale': position_scale}],
    )

    # Park the omni beside the omy so both trees share one fixed frame.
    bridge_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='omni_anchor',
        arguments=['--x', '-0.8', '--y', '0.0', '--z', '0.0',
                   '--frame-id', 'world', '--child-frame-id', 'base'],
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
    )

    return LaunchDescription([
        declare_scale,
        declare_rviz,
        omni_rsp,
        omni_gui,
        omy_rsp,
        teleop,
        bridge_tf,
        rviz,
    ])
