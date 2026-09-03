from glob import glob

from setuptools import find_packages, setup

package_name = 'omy_description'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/urdf', glob('urdf/*')),
        ('share/' + package_name + '/meshes/omy_f3m',
            glob('meshes/omy_f3m/*')),
        ('share/' + package_name + '/meshes/rh_p12_rn_a',
            glob('meshes/rh_p12_rn_a/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bksuh',
    maintainer_email='162313703+bksuh@users.noreply.github.com',
    description='Standalone omy_f3m URDF and meshes (from ROBOTIS open_manipulator)',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
        ],
    },
)
