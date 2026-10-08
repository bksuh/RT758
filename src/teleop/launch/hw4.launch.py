"""HW4: one Omni, one OMY, Cartesian mapping, scale and clutch GUI."""
from teleop.homework_launch import homework_launch


def generate_launch_description():
    return homework_launch(dual=False)
