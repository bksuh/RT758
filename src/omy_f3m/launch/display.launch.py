"""Display the omy_f3m model in RViz2 with GUI joint sliders.

Brings up robot_state_publisher fed by the xacro in omy_description,
joint_state_publisher(_gui) to drive the joints, and rviz2 to view it.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    description_share = FindPackageShare('omy_description')
    f3m_share = FindPackageShare('omy_f3m')

    model = LaunchConfiguration('model')
    rviz_config = LaunchConfiguration('rviz_config')
    gui = LaunchConfiguration('gui')
    prefix = LaunchConfiguration('prefix')

    declare_model = DeclareLaunchArgument(
        'model',
        default_value=PathJoinSubstitution(
            [description_share, 'urdf', 'omy_f3m.urdf.xacro']),
        description='Absolute path to the robot xacro/URDF file.',
    )
    declare_rviz_config = DeclareLaunchArgument(
        'rviz_config',
        default_value=PathJoinSubstitution([f3m_share, 'rviz', 'omy_f3m.rviz']),
        description='Absolute path to the RViz2 config file.',
    )
    declare_gui = DeclareLaunchArgument(
        'gui',
        default_value='true',
        description='Use joint_state_publisher_gui (sliders) instead of joint_state_publisher.',
    )
    declare_prefix = DeclareLaunchArgument(
        'prefix',
        default_value='',
        description='Prefix applied to every joint and link name.',
    )

    robot_description = ParameterValue(
        Command(['xacro ', model, ' prefix:=', prefix]), value_type=str)

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description}],
    )

    joint_state_publisher_gui = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        name='joint_state_publisher_gui',
        condition=IfCondition(gui),
    )

    joint_state_publisher = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        name='joint_state_publisher',
        condition=UnlessCondition(gui),
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
    )

    return LaunchDescription([
        declare_model,
        declare_rviz_config,
        declare_gui,
        declare_prefix,
        robot_state_publisher,
        joint_state_publisher_gui,
        joint_state_publisher,
        rviz,
    ])
