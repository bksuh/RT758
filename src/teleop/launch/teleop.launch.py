"""Drive the omy_f3m arm from the omni stylus, both shown in one RViz2.

Supports:
- mode:=joint (legacy direct joint mapping)
- mode:=cartesian (default: end-effector pose teleop using KDL IK)
- use_omni_gui:=true/false (master sliders; Cartesian mode adds clutch controls)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import (
    Command, EqualsSubstitution, LaunchConfiguration, PathJoinSubstitution, PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    omni_share = FindPackageShare('omni_description')
    omy_share = FindPackageShare('omy_description')
    teleop_share = FindPackageShare('teleop')

    position_scale = LaunchConfiguration('position_scale')
    rviz_config = LaunchConfiguration('rviz_config')
    mode = LaunchConfiguration('mode')
    use_omni_gui = LaunchConfiguration('use_omni_gui')

    declare_mode = DeclareLaunchArgument(
        'mode',
        default_value='cartesian',
        description='Teleop mapping mode: "ui" (managed by control_ui), "joint" (1:1 direct joint), or "cartesian" (standalone KDL IK).',
    )
    declare_scale = DeclareLaunchArgument(
        'position_scale',
        default_value='1.5',
        description='Magnification scale for master motion.',
    )
    declare_rviz = DeclareLaunchArgument(
        'rviz_config',
        default_value=PathJoinSubstitution([teleop_share, 'rviz', 'teleop.rviz']),
        description='Absolute path to the RViz2 config file.',
    )
    declare_omni_gui = DeclareLaunchArgument(
        'use_omni_gui',
        default_value='true',
        description='Launch standard joint_state_publisher_gui for Omni',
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
        package='teleop',
        executable='master_gui',
        parameters=[{'position_scale': ParameterValue(position_scale, value_type=float)}],
        remappings=[('clutch', '/teleop/clutch'), ('reanchor', '/teleop/reanchor'),
                    ('gripper', '/teleop/gripper'), ('scale', '/teleop/scale'),
                    ('status', '/teleop/status')],
        namespace='omni',
        condition=IfCondition(PythonExpression([
            "'", mode, "' == 'cartesian' and '", use_omni_gui, "'.lower() == 'true'"
        ])),
    )

    omni_plain_gui = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        namespace='omni',
        condition=IfCondition(PythonExpression([
            "'", mode, "' != 'cartesian' and '", use_omni_gui, "'.lower() == 'true'"
        ])),
    )

    # --- target robot: omy_f3m, driven by the teleop node ----------------
    omy_rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace='omy',
        output='screen',
        parameters=[{'robot_description': omy_description}],
    )

    # Mode 1: Legacy joint-to-joint mapping node
    joint_teleop_node = Node(
        package='teleop',
        executable='joint_teleop',
        name='joint_teleop_node',
        output='screen',
        condition=IfCondition(EqualsSubstitution(mode, 'joint')),
    )

    # Mode 2: Cartesian IK delta teleop node
    cartesian_teleop_node = Node(
        package='teleop',
        executable='cartesian_teleop',
        name='cartesian_teleop_node',
        output='screen',
        parameters=[{'position_scale': ParameterValue(position_scale, value_type=float)}],
        condition=IfCondition(EqualsSubstitution(mode, 'cartesian')),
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
        declare_mode,
        declare_scale,
        declare_rviz,
        declare_omni_gui,
        omni_rsp,
        omni_gui,
        omni_plain_gui,
        omy_rsp,
        joint_teleop_node,
        cartesian_teleop_node,
        bridge_tf,
        rviz,
    ])
