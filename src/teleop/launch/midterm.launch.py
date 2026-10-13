"""Dual OMY teleoperation with the distributed midterm rosbag."""
from teleop.midterm_launch import midterm_launch


def generate_launch_description():
    return midterm_launch()
