"""The status display observes both pedals and distinguishes missing data."""
from python_qt_binding.QtWidgets import QApplication
import rclpy
from std_msgs.msg import Bool
from teleop.clutch_status import ClutchStatusNode, ClutchStatusWindow


def test_clutch_indicators_on_off_waiting_and_stale():
    app = QApplication.instance() or QApplication([])
    rclpy.init()
    node = ClutchStatusNode()
    window = ClutchStatusWindow(node)
    try:
        assert all(b.text() == 'WAITING' for b in window.badges.values())
        node.receive('robot', Bool(data=True))
        node.receive('camera', Bool(data=False))
        window.refresh()
        assert window.badges['robot'].text() == 'ON'
        assert window.badges['camera'].text() == 'OFF'
        assert window.mode_label.text().startswith('Robot control')
        node.receive('camera', Bool(data=True))
        window.refresh()
        assert window.badges['camera'].text() == 'ON'
        assert 'both robot arms hold' in window.mode_label.text()
        node.receive('robot', Bool(data=False))
        node.receive('camera', Bool(data=False))
        window.refresh()
        assert all(b.text() == 'OFF' for b in window.badges.values())
        assert window.mode_label.text().startswith('Hold')
        window.refresh(now=max(node.received_at.values()) + 1.1)
        assert all(b.text() == 'STALE' for b in window.badges.values())
        assert node.count_publishers('/clutch/robot') == 0
        assert node.count_publishers('/clutch/camera') == 0
    finally:
        window.close()
        app.processEvents()
        node.destroy_node()
        rclpy.shutdown()
