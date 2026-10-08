from glob import glob

from setuptools import find_packages, setup

package_name = 'teleop'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
        ('share/' + package_name + '/urdf', glob('urdf/*.xacro')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bksuh',
    maintainer_email='162313703+bksuh@users.noreply.github.com',
    description='Teleoperate omy_f3m with the omni device',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
            'numpy',
        ],
    },
    package_data={
        package_name: [
            'web/templates/*',
            'web/static/css/*',
            'web/static/js/*',
        ],
    },
    include_package_data=True,
    entry_points={
        'console_scripts': [
            'omni_to_omy = teleop.omni_to_omy:main',
            'joint_teleop = teleop.joint_teleop:main',
            'cartesian_teleop = teleop.cartesian_teleop:main',
            'control_ui = teleop.control_ui:main',
            'kinematics_profiler = teleop.kinematics_profiler:main',
            'latency_benchmark = teleop.latency_benchmark:main',
            'web_dashboard = teleop.web_dashboard:main',
            'master_gui = teleop.master_gui:main',
            'camera_control = teleop.camera_control:main',
            'teleop = teleop.teleop:main',
            'teleop_gui = teleop.teleop_gui:main',
            'camera_render = teleop.camera_render:main',
        ],
    },
)
