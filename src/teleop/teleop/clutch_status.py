"""Read-only clutch indicators for bag playback and live master inputs."""
import signal
import sys
import time

from python_qt_binding.QtCore import Qt, QTimer
from python_qt_binding.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget,
)
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool


class ClutchStatusNode(Node):
    """Observe the actual topics; never publish competing pedal commands."""

    def __init__(self, **kwargs):
        super().__init__('clutch_status', **kwargs)
        self.states = {'robot': None, 'camera': None}
        self.received_at = {'robot': None, 'camera': None}
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for key in self.states:
            self.create_subscription(Bool, f'/clutch/{key}',
                                     lambda msg, name=key: self.receive(name, msg), qos)

    def receive(self, name, msg):
        self.states[name] = bool(msg.data)
        self.received_at[name] = time.monotonic()


class ClutchStatusWindow(QWidget):
    """Show ON/OFF, waiting, and stale states without relying only on color."""

    def __init__(self, node):
        super().__init__()
        self.node = node
        self.setWindowTitle('Midterm · Clutch status')
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setStyleSheet('QWidget {background: #171d29; color: #edf2fa;}')
        layout = QVBoxLayout(self)
        title = QLabel('CLUTCH INPUTS')
        title.setStyleSheet('font-size: 18px; font-weight: bold; padding: 3px;')
        layout.addWidget(title)
        row = QHBoxLayout()
        self.badges, self.details = {}, {}
        for key in ('robot', 'camera'):
            card = QFrame()
            card.setStyleSheet('QFrame {background: #232c3b; border-radius: 8px;}')
            box = QVBoxLayout(card)
            heading = QLabel(key.upper())
            heading.setStyleSheet('font-size: 15px; font-weight: bold;')
            box.addWidget(heading)
            badge = QLabel()
            badge.setAlignment(Qt.AlignCenter)
            badge.setMinimumHeight(48)
            box.addWidget(badge)
            detail = QLabel()
            detail.setAlignment(Qt.AlignCenter)
            box.addWidget(detail)
            topic = QLabel(f'/clutch/{key}')
            topic.setStyleSheet('color: #aab7ce; font-size: 12px;')
            box.addWidget(topic)
            row.addWidget(card)
            self.badges[key], self.details[key] = badge, detail
        layout.addLayout(row)
        self.mode_label = QLabel()
        layout.addWidget(self.mode_label)
        self.resize(440, 215)
        self.move(24, 60)
        self.refresh()

    def refresh(self, now=None):
        now = time.monotonic() if now is None else now
        stale = {}
        for key, value in self.node.states.items():
            stamp = self.node.received_at[key]
            stale[key] = stamp is None or now - stamp > 1.0
            if stamp is None:
                text, detail, color = 'WAITING', 'No input received', '#806214'
            elif stale[key]:
                text, detail, color = 'STALE', f'Last: {"ON" if value else "OFF"}', '#806214'
            elif value:
                text, detail, color = 'ON', 'Pressed / engaged', '#147d64'
            else:
                text, detail, color = 'OFF', 'Released / disengaged', '#48566d'
            self.badges[key].setText(text)
            self.badges[key].setStyleSheet(
                f'background: {color}; font-size: 26px; font-weight: bold; border-radius: 6px;')
            self.details[key].setText(detail)
        if any(stale.values()):
            mode = 'Waiting for live input · playback may be paused'
        elif self.node.states['camera']:
            mode = 'Camera control · both robot arms hold'
        elif self.node.states['robot']:
            mode = 'Robot control · both arms follow their masters'
        else:
            mode = 'Hold · reposition the masters'
        self.mode_label.setText(mode)


def main(args=None):
    rclpy.init(args=args)
    app = QApplication(rclpy.utilities.remove_ros_args(sys.argv))
    node = ClutchStatusNode()
    window = ClutchStatusWindow(node)

    def update():
        # Latest-value subscriptions prevent a high-rate bag from building a
        # stale GUI queue. Also drain the optional /clock subscription.
        for _ in range(6):
            rclpy.spin_once(node, timeout_sec=0.0)
        window.refresh()

    timer = QTimer()
    timer.timeout.connect(update)
    timer.start(20)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    window.show()
    try:
        app.exec_()
    finally:
        timer.stop()
        window.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
