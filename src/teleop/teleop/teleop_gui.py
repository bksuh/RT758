"""Teleop cockpit: one-glance status of the two master/slave pairs and the camera.

Reads /teleop/state (JSON from teleop.py).  With ``sim:=true`` it also replaces
the instructor's devices: sliders publish /omni1,2 joint and gripper states and
the two clutch topics, so the whole pipeline can be exercised at a desk.
"""
import json
import math
import signal
import sys

from ament_index_python.packages import get_package_share_directory
from python_qt_binding.QtCore import QPointF, QRectF, Qt, QTimer
from python_qt_binding.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF
from python_qt_binding.QtWidgets import (
    QApplication, QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar,
    QPushButton, QSlider, QVBoxLayout, QWidget,
)
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool, String

from teleop.urdf_kdl import UrdfModel

BG, CARD, EDGE = '#0d1117', '#161b22', '#262c36'
TEXT, MUTED = '#e6edf3', '#8b949e'
GREEN, AMBER, RED, BLUE, GREY = '#3fb950', '#d29922', '#f85149', '#58a6ff', '#6e7681'
STATE_COLOR = {'TRACKING': GREEN, 'HOLD': AMBER, 'CAMERA HOLD': BLUE,
               'BOUNDARY': RED, 'NO INPUT': GREY}
INPUTS = [('omni1', 'L master'), ('omni2', 'R master'), ('grip1', 'L gripper'),
          ('grip2', 'R gripper'), ('clutch_robot', 'robot clutch'),
          ('clutch_camera', 'camera clutch')]
EXPECTED_HZ = {'omni1': 500, 'omni2': 500, 'grip1': 100, 'grip2': 100,
               'clutch_robot': 100, 'clutch_camera': 100}
BASES = [(0.0, -0.4), (0.0, 0.4)]          # OMY1 / OMY2 bases in world (default layout)

QSS = f"""
QWidget {{ background: {BG}; color: {TEXT}; font-family: 'Inter','Segoe UI','Ubuntu',sans-serif; font-size: 13px; }}
QFrame#card {{ background: {CARD}; border: 1px solid {EDGE}; border-radius: 14px; }}
QLabel {{ background: transparent; }}
QLabel#title {{ font-size: 20px; font-weight: 700; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#h {{ color: {MUTED}; font-size: 11px; font-weight: 700; letter-spacing: 1px; }}
QLabel#mono {{ font-family: 'JetBrains Mono','DejaVu Sans Mono',monospace; font-size: 13px; }}
QPushButton {{ background: {CARD}; border: 1px solid {EDGE}; border-radius: 10px; padding: 8px 14px; font-weight: 600; }}
QPushButton:hover {{ border-color: {BLUE}; }}
QProgressBar {{ background: {BG}; border: none; border-radius: 4px; height: 8px; text-align: center; }}
QProgressBar::chunk {{ background: {BLUE}; border-radius: 4px; }}
QSlider::groove:horizontal {{ background: {EDGE}; height: 4px; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {BLUE}; width: 14px; margin: -6px 0; border-radius: 7px; }}
"""


def rgba(color, alpha):
    """Qt style sheets read #RRGGBBAA wrongly; spell alpha out."""
    c = QColor(color)
    return f'rgba({c.red()},{c.green()},{c.blue()},{alpha})'


def card(*widgets, layout=QVBoxLayout):
    frame = QFrame()
    frame.setObjectName('card')
    inner = layout(frame)
    inner.setContentsMargins(16, 14, 16, 14)
    inner.setSpacing(8)
    for w in widgets:
        inner.addWidget(w)
    return frame, inner


def label(text='', name=None, bold=False):
    w = QLabel(text)
    if name:
        w.setObjectName(name)
    if bold:
        f = w.font()
        f.setBold(True)
        w.setFont(f)
    return w


def pill(text, color):
    return (f'background: {rgba(color, 0.14)}; color: {color}; '
            f'border: 1px solid {rgba(color, 0.4)}; '
            f'border-radius: 12px; padding: 3px 12px; font-weight: 700;')


class Chip(QLabel):
    def __init__(self, title):
        super().__init__(title)
        self.title = title
        self.level = RED
        self.setAlignment(Qt.AlignCenter)
        self.update_value(None, 1)

    def update_value(self, hz, expected):
        if hz is None or hz < 5:
            color, text = RED, 'no signal'
        elif hz < 0.5 * expected:
            color, text = AMBER, f'{hz:.0f} Hz'
        else:
            color, text = GREEN, f'{hz:.0f} Hz'
        self.level = color
        self.setText(f'<span style="color:{MUTED};font-size:11px">{self.title}</span>'
                     f'<br><b>{text}</b>')
        self.setStyleSheet(f'background: {rgba(color, 0.09)}; '
                           f'border: 1px solid {rgba(color, 0.33)}; '
                           f'border-radius: 10px; padding: 6px 10px; color: {color};')


class ArmCard(QFrame):
    def __init__(self, title, side):
        super().__init__()
        self.setObjectName('card')
        box = QVBoxLayout(self)
        box.setContentsMargins(16, 14, 16, 14)
        box.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(label(f'{title}  ·  {side}', 'h'))
        head.addStretch()
        self.badge = QLabel('NO INPUT')
        head.addWidget(self.badge)
        box.addLayout(head)
        self.master = label('', 'mono')
        self.slave = label('', 'mono')
        grid = QGridLayout()
        grid.addWidget(label('MASTER', 'h'), 0, 0)
        grid.addWidget(self.master, 0, 1)
        grid.addWidget(label('SLAVE', 'h'), 1, 0)
        grid.addWidget(self.slave, 1, 1)
        box.addLayout(grid)
        box.addWidget(label('GRIPPER', 'h'))
        self.grip = QProgressBar()
        self.grip.setRange(0, 100)
        self.grip.setTextVisible(False)
        box.addWidget(self.grip)
        box.addWidget(label('SINGULARITY MARGIN', 'h'))
        self.sing = QProgressBar()
        self.sing.setRange(0, 100)
        self.sing.setTextVisible(False)
        box.addWidget(self.sing)
        self.foot = label('', 'muted')
        box.addWidget(self.foot)

    def update_arm(self, arm):
        color = STATE_COLOR.get(arm['state'], GREY)
        self.badge.setText(arm['state'])
        self.badge.setStyleSheet(pill(arm['state'], color))
        fmt = '  '.join(f'{v:+.3f}' for v in arm['master'])
        self.master.setText(fmt + '  m')
        self.slave.setText('  '.join(f'{v:+.3f}' for v in arm['slave']) + '  m')
        self.grip.setValue(int(100 * arm['gripper'] / 1.135))
        sigma = arm['sigma']
        self.sing.setValue(int(min(1.0, sigma / 0.1) * 100))
        color = RED if sigma < 0.01 else AMBER if sigma < 0.02 else GREEN
        self.sing.setStyleSheet(
            f'QProgressBar::chunk {{ background: {color}; border-radius: 4px; }}')
        self.foot.setText(f'scale ×{arm["scale"]:.2f}   ·   IK rejects {arm["rejects"]}')


class MapView(QWidget):
    """Top-down world view: slave bases, workspace boxes and the camera heading."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(300, 220)
        self.cam = {'pos': [-0.3, 0.0, 0.5], 'rpy': [0.0, 0.0, -math.pi / 2]}
        self.states = ['NO INPUT', 'NO INPUT']
        self.bases = BASES

    def set_data(self, cam, arms, spacing=0.8):
        self.cam = cam
        self.bases = [(0.0, -spacing / 2), (0.0, spacing / 2)]
        self.states = [a['state'] for a in arms]
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        span = 3.4                                    # metres across the shorter side
        scale = min(w, h) / span
        cx, cy = w / 2, h * 0.5

        def pt(x, y):
            return QPointF(cx + x * scale, cy - (y + 0.2) * scale)

        p.setPen(QPen(QColor(EDGE), 1))
        for g in range(-1, 2):
            p.drawLine(pt(g, -1.7), pt(g, 1.5))
            p.drawLine(pt(-1.7, g), pt(1.7, g))
        for (bx, by), state in zip(self.bases, self.states):
            color = QColor(STATE_COLOR.get(state, GREY))
            fill = QColor(color)
            fill.setAlpha(30)
            p.setPen(QPen(color, 1, Qt.DashLine))
            p.setBrush(fill)
            p.drawRect(QRectF(pt(bx - 0.65, by + 0.65), pt(bx + 0.65, by - 0.65)))
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            p.drawEllipse(pt(bx, by), 7, 7)
        x, y, _ = self.cam['pos']
        roll, pitch, yaw = self.cam['rpy']
        # Camera forward is its local +y axis; project to the ground plane.
        fx = -math.sin(yaw) * math.cos(pitch)
        fy = math.cos(yaw) * math.cos(pitch)
        ang = math.atan2(fy, fx)
        tip = QPointF(pt(x, y).x() + 56 * math.cos(ang), pt(x, y).y() - 56 * math.sin(ang))
        left = QPointF(pt(x, y).x() + 36 * math.cos(ang + 0.55), pt(x, y).y() - 36 * math.sin(ang + 0.55))
        right = QPointF(pt(x, y).x() + 36 * math.cos(ang - 0.55), pt(x, y).y() - 36 * math.sin(ang - 0.55))
        cone = QColor('#e3b341')
        cone.setAlpha(60)
        p.setPen(QPen(QColor('#e3b341'), 1.5))
        p.setBrush(cone)
        p.drawPolygon(QPolygonF([pt(x, y), left, tip, right]))
        p.setBrush(QColor('#e3b341'))
        p.drawEllipse(pt(x, y), 6, 6)
        p.setPen(QColor(MUTED))
        p.setFont(QFont('Sans', 8))
        p.drawText(pt(self.bases[0][0] + 0.1, self.bases[0][1] + 0.05), 'OMY1')
        p.drawText(pt(self.bases[1][0] + 0.1, self.bases[1][1] + 0.05), 'OMY2')
        p.drawText(pt(x + 0.1, y - 0.12), 'camera')
        p.drawText(10, 16, 'TOP VIEW · world')


class Gui(QWidget):

    def __init__(self, node, sim):
        super().__init__()
        self.node, self.sim = node, sim
        self.state = None
        self.setWindowTitle('Teleop Cockpit')
        self.setStyleSheet(QSS)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        head = QHBoxLayout()
        head.addWidget(label('Teleop Cockpit', 'title'))
        self.link = QLabel('OFFLINE')
        head.addSpacing(10)
        head.addWidget(self.link)
        head.addStretch()
        self.clutch_robot = QLabel()
        self.clutch_camera = QLabel()
        head.addWidget(self.clutch_robot)
        head.addWidget(self.clutch_camera)
        root.addLayout(head)

        chips = QHBoxLayout()
        self.chips = {}
        for key, title in INPUTS:
            self.chips[key] = Chip(title)
            chips.addWidget(self.chips[key])
        root.addLayout(chips)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.cards = [ArmCard('OMY1', 'LEFT'), ArmCard('OMY2', 'RIGHT')]
        body.addWidget(self.cards[0], 3)
        self.map = MapView()
        self.cam_text = label('', 'mono')
        self.view = QLabel('camera view: waiting for /camera/image_raw')
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumHeight(150)
        self.view.setStyleSheet(f'background: {BG}; border-radius: 8px; color: {MUTED};')
        cam_frame, cam_box = card(label('VIRTUAL CAMERA', 'h'), self.map, self.view, self.cam_text)
        if sim:
            cam_box.addLayout(self._camera_sliders())
        body.addWidget(cam_frame, 4)
        body.addWidget(self.cards[1], 3)
        root.addLayout(body, 1)

        if sim:
            root.addWidget(self._sim_panel())
        self.resize(1180, 960 if sim else 700)
        self._refresh_clutch(False, False)

        timer = QTimer(self)
        timer.timeout.connect(self._render)
        timer.start(50)

    # --------------------------------------------------------------- state
    def on_image(self, msg):
        if msg.encoding != 'rgb8':
            return
        image = QImage(bytes(msg.data), msg.width, msg.height, msg.step, QImage.Format_RGB888)
        self.view.setPixmap(QPixmap.fromImage(image).scaledToWidth(
            max(200, self.view.width() - 8), Qt.SmoothTransformation))

    def on_state(self, msg):
        self.state = json.loads(msg.data)

    def _refresh_clutch(self, robot, camera):
        for lab, name, on, color in [(self.clutch_robot, 'ROBOT CLUTCH', robot, GREEN),
                                     (self.clutch_camera, 'CAMERA CLUTCH', camera, BLUE)]:
            lab.setText(f'{name}  {"ON" if on else "OFF"}')
            lab.setStyleSheet(pill('', color if on else GREY))

    def _render(self):
        s = self.state
        if s is None:
            self.link.setText('NO TELEOP NODE')
            self.link.setStyleSheet(pill('', RED))
            return
        live = 0
        for key, _ in INPUTS:
            expected = min(EXPECTED_HZ[key], 100) if self.sim else EXPECTED_HZ[key]
            self.chips[key].update_value(s['rates'].get(key), expected)
            live += self.chips[key].level != RED
        text, color = (('LIVE', GREEN) if live == 6 else
                       ('PARTIAL', AMBER) if live else ('WAITING FOR INPUTS', RED))
        self.link.setText(text)
        self.link.setStyleSheet(pill('', color))
        self._refresh_clutch(s['robot_clutch'], s['camera_clutch'])
        for c, arm in zip(self.cards, s['arms']):
            c.update_arm(arm)
        cam = s['camera']
        self.map.set_data(cam, s['arms'], s.get('spacing', 0.8))
        if self.sim:
            self._follow_camera(cam['rpy'])
        deg = [math.degrees(v) for v in cam['rpy']]
        self.cam_text.setText(
            'xyz  ' + '  '.join(f'{v:+.2f}' for v in cam['pos']) + ' m\n' +
            'rpy  ' + '  '.join(f'{v:+.0f}' for v in deg) + ' °')

    # -------------------------------------------------------------- camera
    def _camera_sliders(self):
        """Roll / pitch / yaw of the virtual camera, independent of the right master."""
        grid = QGridLayout()
        self.rpy_sliders, self.rpy_values = [], []
        for row, (name, limit) in enumerate((('roll', 180), ('pitch', 89), ('yaw', 180))):
            slider = QSlider(Qt.Horizontal)
            slider.setRange(-limit, limit)
            value = label('0°', 'mono')
            value.setMinimumWidth(48)
            slider.valueChanged.connect(lambda v, k=row: self._send_rpy(k, v))
            grid.addWidget(label(name.upper(), 'h'), row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(value, row, 2)
            self.rpy_sliders.append(slider)
            self.rpy_values.append(value)
        return grid

    def _send_rpy(self, _, __):
        deg = [s.value() for s in self.rpy_sliders]
        for lab, v in zip(self.rpy_values, deg):
            lab.setText(f'{v}°')
        self.node.camera_rpy.publish(Vector3(
            x=math.radians(deg[0]), y=math.radians(deg[1]), z=math.radians(deg[2])))

    def _follow_camera(self, rpy):
        """Keep the sliders in step with hand-driven camera motion."""
        for slider, lab, v in zip(self.rpy_sliders, self.rpy_values, rpy):
            if not slider.isSliderDown():
                slider.blockSignals(True)
                slider.setValue(int(round(math.degrees(v))))
                slider.blockSignals(False)
                lab.setText(f'{slider.value()}°')

    # ----------------------------------------------------------------- sim
    def _sim_panel(self):
        path = get_package_share_directory('omni_description') + '/urdf/omni.urdf'
        _, names, lo, hi = UrdfModel(open(path).read()).chain('base', 'stylus')
        self.sim_names = names
        base = [0.0, 0.6, 0.5, 0.0, 0.5, 0.0]
        self.sim_q = [list(base), list(base)]
        self.sim_grip = [0.0, 0.0]
        self.sim_clutch = [False, False]
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        for col, side in enumerate(('LEFT master (omni1)', 'RIGHT master (omni2)')):
            grid.addWidget(label(side.upper(), 'h'), 0, col * 3, 1, 3)
            for j, (n, l, h) in enumerate(zip(names, lo, hi)):
                self._slider(grid, col, j, n, l, h, self.sim_q[col][j],
                             lambda v, c=col, k=j: self.sim_q[c].__setitem__(k, v))
            self._slider(grid, col, 6, 'gripper', 0.0, 1.0, 0.0,
                         lambda v, c=col: self.sim_grip.__setitem__(c, v))
        buttons = QHBoxLayout()
        self.sim_buttons = []
        for i, (title, color) in enumerate((('Robot clutch', GREEN), ('Camera clutch', BLUE))):
            b = QPushButton(title)
            b.setCheckable(True)
            b.setStyleSheet(f'QPushButton:checked {{ background: {rgba(color, 0.25)}; border-color: {color}; }}')
            b.clicked.connect(lambda on, k=i: self.sim_clutch.__setitem__(k, on))
            buttons.addWidget(b)
        frame, inner = card(label('SIMULATED INPUTS  ·  replaces the instructor\'s devices', 'h'))
        inner.addLayout(grid)
        inner.addLayout(buttons)
        timer = QTimer(self)
        timer.timeout.connect(self._publish_sim)
        timer.start(10)
        return frame

    @staticmethod
    def _slider(grid, col, row, name, lo, hi, value, setter):
        grid.addWidget(label(name, 'muted'), row + 1, col * 3)
        s = QSlider(Qt.Horizontal)
        s.setRange(0, 1000)
        s.setValue(int(1000 * (value - lo) / (hi - lo)))
        s.valueChanged.connect(lambda v: setter(lo + (hi - lo) * v / 1000))
        grid.addWidget(s, row + 1, col * 3 + 1)
        grid.addWidget(QLabel(), row + 1, col * 3 + 2)

    def _publish_sim(self):
        now = self.node.get_clock().now().to_msg()
        for i in range(2):
            m = JointState()
            m.header.stamp, m.name, m.position = now, self.sim_names, list(self.sim_q[i])
            self.node.master_pubs[i].publish(m)
            g = JointState()
            g.header.stamp, g.name, g.position = now, ['gripper'], [self.sim_grip[i]]
            self.node.grip_pubs[i].publish(g)
        self.node.clutch_robot.publish(Bool(data=self.sim_clutch[0]))
        self.node.clutch_camera.publish(Bool(data=self.sim_clutch[1]))


class GuiNode(Node):

    def __init__(self):
        super().__init__('teleop_gui')
        self.declare_parameter('sim', False)
        self.sim = bool(self.get_parameter('sim').value)
        self.master_pubs = [self.create_publisher(JointState, f'/omni{i}/joint_states', 10)
                            for i in (1, 2)] if self.sim else []
        self.grip_pubs = [self.create_publisher(JointState, f'/omni{i}/gripper/joint_states', 10)
                          for i in (1, 2)] if self.sim else []
        self.clutch_robot = self.create_publisher(Bool, '/clutch/robot', 10) if self.sim else None
        self.clutch_camera = self.create_publisher(Bool, '/clutch/camera', 10) if self.sim else None
        self.camera_rpy = self.create_publisher(Vector3, '/camera/set_rpy', 10) if self.sim else None


def main(args=None):
    rclpy.init(args=args)
    app = QApplication(rclpy.utilities.remove_ros_args(sys.argv))
    node = GuiNode()
    gui = Gui(node, node.sim)
    node.create_subscription(String, '/teleop/state', gui.on_state, 10)
    node.create_subscription(Image, '/camera/image_raw', gui.on_image, 1)
    spin = QTimer()
    spin.timeout.connect(lambda: rclpy.spin_once(node, timeout_sec=0.0))
    spin.start(5)
    gui.show()
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    try:
        app.exec_()
    finally:
        spin.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
