"""HW5: two Omni/OMY pairs, camera-frame mapping and foot-clutch inputs."""
from teleop.homework_launch import homework_launch


def generate_launch_description():
    return homework_launch(dual=True)
