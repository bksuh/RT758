"""Exercise actual Qt clutch buttons with the real Cartesian controller."""
import os
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
from joint_state_publisher.joint_state_publisher import JointStatePublisher
import pytest
from python_qt_binding.QtWidgets import QApplication
import rclpy
from std_msgs.msg import String

from teleop.cartesian_teleop import CartesianTeleopNode
from teleop.master_gui import MasterGui
import xacro

pytestmark = pytest.mark.skipif(os.environ.get('RUN_ROS_INTEGRATION') != '1',
                                reason='Set RUN_ROS_INTEGRATION=1; uses Qt and local DDS')


def test_slider_and_clutch_button_drive_controller():
    rclpy.init(args=['--ros-args', '-r', 'clutch:=/teleop/clutch',
                     '-r', 'joint_states:=/omni/joint_states'])
    app = QApplication.instance() or QApplication([])
    source = Path(get_package_share_directory('omni_description')) / 'urdf/omni.urdf'
    jsp = JointStatePublisher(str(source))
    jsp.declare_parameter('show_camera_controls', True)
    gui = MasterGui(jsp)
    gui.show()
    controller = CartesianTeleopNode()
    controller._on_source_urdf(String(data=source.read_text()))
    target = Path(get_package_share_directory('omy_description')) / 'urdf/omy_f3m.urdf.xacro'
    controller._on_target_urdf(String(data=xacro.process_file(str(target)).toxml()))

    def pump(seconds=0.4):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            app.processEvents()
            rclpy.spin_once(jsp, timeout_sec=0.001)
            rclpy.spin_once(controller, timeout_sec=0.001)

    try:
        pump(1.0)
        if os.environ.get('RT758_GUI_CAPTURE'):
            gui.grab().save(os.environ['RT758_GUI_CAPTURE'])
        before = list(controller.q_dst)
        slider = gui.joint_map['waist']['slider']
        slider.setValue(slider.value() + 100)
        pump()
        assert controller.q_dst != before
        gui.clutch_button.click()
        pump()
        assert not controller.clutch_engaged
        held = list(controller.q_dst)
        slider.setValue(slider.value() + 500)
        pump()
        assert controller.q_dst == held
        gui.clutch_button.click()
        pump()
        assert controller.clutch_engaged and controller.q_dst == held
        slider.setValue(slider.value() + 50)
        pump()
        assert controller.q_dst != held
    finally:
        gui.close()
        controller.destroy_node()
        jsp.destroy_node()
        rclpy.shutdown()
