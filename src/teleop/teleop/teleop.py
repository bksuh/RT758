"""Midterm integration node: two Omni masters -> two OMY slaves, plus a virtual camera.

Inputs (instructor)                        Outputs
  /omni1/joint_states   left master          /OMY1/joint_states  left slave
  /omni2/joint_states   right master         /OMY2/joint_states  right slave
  /omni1/gripper/joint_states                /camera/pose, TF teleop_camera, marker
  /omni2/gripper/joint_states                /teleop/state  (JSON, drives the GUI)
  /clutch/robot  /clutch/camera

Mapping: position relative (scaled), orientation absolute, both seen through the
virtual camera rotation.  Camera clutch ON turns the right master into a camera
joystick: each FK increment is applied on the right of the camera pose
(T_cam <- T_cam * dT) while the right slave holds.
"""
import json
import math
import time

from geometry_msgs.msg import Point, PoseStamped, TransformStamped, Vector3
import numpy as np
import PyKDL as kdl
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker

from teleop.motion_mapping import clamp_workspace, finite, MotionMapping
from teleop.urdf_kdl import UrdfModel

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
GRIPPER_MAX = 1.13514578304

# Arm states shown by the GUI.
TRACKING, HOLD, BOUNDARY, NO_INPUT, CAMERA = 'TRACKING', 'HOLD', 'BOUNDARY', 'NO INPUT', 'CAMERA HOLD'


def rpy_of(frame):
    return list(frame.M.GetRPY())


class Arm:
    """One master/slave pair; pure kinematics, no ROS."""

    def __init__(self, name, master_xml, slave_xml, cfg):
        self.name = name
        self.cfg = cfg
        self.master = UrdfModel(master_xml)
        m_chain, self.m_names, self.m_lo, self.m_hi = self.master.chain('base', 'stylus')
        self.m_chain = m_chain
        self.m_fk = kdl.ChainFkSolverPos_recursive(m_chain)
        slave = UrdfModel(slave_xml)
        s_chain, self.s_names, self.s_lo, self.s_hi = slave.chain('world', 'end_effector_link')
        self.s_chain = s_chain
        self.s_fk = kdl.ChainFkSolverPos_recursive(s_chain)
        self.s_ik = kdl.ChainIkSolverPos_LMA(s_chain)
        self.s_jac = kdl.ChainJntToJacSolver(s_chain)
        self.mapper = MotionMapping(cfg['scale'], True)
        self.q_slave = list(cfg['home'])
        self.q_master = None
        self.last_input = 0.0
        self.last_q = None
        self.gripper = 0.0
        self.gripper_raw = 0.0
        self.state = HOLD
        self.ik_rejects = 0
        self.master_ee = [0.0] * 3
        self.slave_ee = list(self._fk(self.s_fk, self.q_slave).p)
        self.sigma = self._sigma(self.q_slave)

    # ------------------------------------------------------------ kinematics
    @staticmethod
    def _fk(solver, q):
        joints = kdl.JntArray(len(q))
        for i, v in enumerate(q):
            joints[i] = v
        frame = kdl.Frame()
        solver.JntToCart(joints, frame)
        return frame

    def _sigma(self, q):
        """Smallest singular value of the slave Jacobian (0 at a singularity)."""
        joints = kdl.JntArray(len(q))
        for i, v in enumerate(q):
            joints[i] = v
        jac = kdl.Jacobian(len(q))
        self.s_jac.JntToJac(joints, jac)
        mat = np.array([[jac[r, c] for c in range(len(q))] for r in range(6)])
        return float(np.linalg.svd(mat, compute_uv=False)[-1])

    def _solve(self, target):
        """IK seeded at the current joints; None if the result is unsafe."""
        cfg = self.cfg
        seed, out = kdl.JntArray(6), kdl.JntArray(6)
        for i, v in enumerate(self.q_slave):
            seed[i] = v
        self.s_ik.CartToJnt(seed, target, out)
        q = []
        for i, prev in enumerate(self.q_slave):
            angle = out[i]
            if not math.isfinite(angle):
                return None
            # Equivalent angle nearest the previous one: no 2*pi flips.
            angle += 2 * math.pi * round((prev - angle) / (2 * math.pi))
            if not self.s_lo[i] <= angle <= self.s_hi[i]:
                return None
            q.append(angle)
        reached = self._fk(self.s_fk, q)
        _, outside = clamp_workspace(reached, cfg['ws_min'], cfg['ws_max'])
        if (outside or (reached.p - target.p).Norm() > cfg['ik_tol'] or
                (reached.M.Inverse() * target.M).GetRot().Norm() > cfg['rot_tol']):
            return None
        # Branch guard: a legitimate small Cartesian step never needs a big joint jump.
        if max(abs(a - b) for a, b in zip(q, self.q_slave)) > cfg['max_joint_step']:
            return None
        # Singularity guard: refuse to dive into a singularity, allow leaving one.
        sigma = self._sigma(q)
        if sigma < cfg['sigma_min'] and sigma < self.sigma:
            return None
        self.sigma = sigma
        return q

    # --------------------------------------------------------------- inputs
    def set_master(self, msg, now):
        lookup = dict(zip(msg.name, msg.position))
        q = [lookup.get(n, float('nan')) for n in self.m_names]
        if (len(set(msg.name)) != len(msg.name) or not finite(q) or
                any(not lo - 1e-6 <= v <= hi + 1e-6
                    for v, lo, hi in zip(q, self.m_lo, self.m_hi))):
            self.q_master = None
            self.mapper.anchor = None
            return False
        self.q_master = q
        self.last_input = now
        return True

    def set_gripper(self, msg):
        if not msg.position or not math.isfinite(msg.position[0]):
            return
        lo, hi = self.cfg['gripper_in']
        self.gripper_raw = msg.position[0]
        frac = (msg.position[0] - lo) / (hi - lo) if hi != lo else 0.0
        self.gripper = GRIPPER_MAX * max(0.0, min(1.0, frac))

    def master_frame(self):
        return self._fk(self.m_fk, self.q_master)

    # ----------------------------------------------------------------- step
    def step(self, robot_clutch, camera_hold, now):
        """Advance one control tick; returns the arm state."""
        if self.q_master is not None and now - self.last_input > self.cfg['timeout']:
            self.q_master = None
            self.mapper.anchor = None
        if self.q_master is None:
            self.state = NO_INPUT
            return self.state
        master = self.master_frame()
        self.master_ee = list(master.p)
        slave = self._fk(self.s_fk, self.q_slave)
        if camera_hold or not robot_clutch:
            self.mapper.reindex(master, slave)          # follow the hand, hold the arm
            self.state = CAMERA if camera_hold else HOLD
        elif self.mapper.anchor is None:
            self.mapper.reindex(master, slave)          # resume: no IK, so no jump
            self.state = TRACKING
        else:
            self.state = TRACKING
            if self.last_q != self.q_master:
                self._track(master, slave)
        self.last_q = list(self.q_master)
        self.slave_ee = list(self._fk(self.s_fk, self.q_slave).p)
        return self.state

    def _track(self, master, slave):
        """Move toward the mapped target; on failure hold and re-index to recover."""
        target, bounded = clamp_workspace(
            self.mapper.target(master, slave), self.cfg['ws_min'], self.cfg['ws_max'])
        q = self._solve(target)
        if q is None:                                   # try a shorter step first
            for frac in (0.5, 0.25):
                probe = kdl.Frame(slave.M, slave.p + frac * (target.p - slave.p))
                q = self._solve(probe)
                if q is not None:
                    break
        if q is not None:
            self.q_slave = q
        if q is None or bounded:
            self.ik_rejects += q is None
            self.mapper.reindex(master, self._fk(self.s_fk, self.q_slave))
            self.state = BOUNDARY


class Teleop(Node):

    def __init__(self):
        super().__init__('teleop')
        defaults = {
            'master_urdf': '', 'slave_urdf': '',
            'position_scale': 1.5, 'rate': 100.0, 'input_timeout': 0.5,
            'camera_position_scale': 2.0, 'camera_rotation_scale': 1.0,
            'camera_initial': [-0.3, 0.0, 0.5, 0.0, 0.0, -1.5707963267948966],
            'home': [0.0, -0.6, 1.2, 0.0, 0.9, 0.0],
            'workspace_min': [-0.65, -0.65, 0.05], 'workspace_max': [0.65, 0.65, 0.95],
            'ik_tolerance': 0.002, 'ik_rotation_tolerance': 0.02,
            'max_joint_step': 0.35, 'sigma_min': 0.006,
            'gripper_input_range': [0.0, 1.0],
            'state_rate': 10.0,
            'base_yaw': 0.0, 'spacing': 1.2,
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)

        def p(key):
            return self.get_parameter(key).value

        if not p('master_urdf') or not p('slave_urdf'):
            raise ValueError('master_urdf and slave_urdf parameters are required')
        cfg = {
            'scale': float(p('position_scale')), 'home': list(p('home')),
            'ws_min': list(p('workspace_min')), 'ws_max': list(p('workspace_max')),
            'ik_tol': float(p('ik_tolerance')), 'rot_tol': float(p('ik_rotation_tolerance')),
            'max_joint_step': float(p('max_joint_step')), 'sigma_min': float(p('sigma_min')),
            'gripper_in': list(p('gripper_input_range')), 'timeout': float(p('input_timeout')),
        }
        self.arms = [Arm('OMY1', p('master_urdf'), p('slave_urdf'), cfg),
                     Arm('OMY2', p('master_urdf'), p('slave_urdf'), cfg)]
        self.robot_clutch = False
        self.camera_clutch = False
        init = list(p('camera_initial'))
        self.camera = kdl.Frame(kdl.Rotation.RPY(*init[3:]), kdl.Vector(*init[:3]))
        # Slave bases are turned by base_yaw about world z; the camera lives in world,
        # so its rotation is re-expressed in the slave base frame for the mapping.
        self.base_inv = kdl.Rotation.RotZ(-float(p('base_yaw')))
        self.spacing = float(p('spacing'))
        self.cam_ref = None
        self.cam_scale = (float(p('camera_position_scale')), float(p('camera_rotation_scale')))
        self.counts = {}
        self.rate_t0 = time.monotonic()
        self.rates = {}

        for i, arm in enumerate(self.arms):
            n = i + 1
            self.create_subscription(
                JointState, f'/omni{n}/joint_states',
                lambda m, a=arm, k=f'omni{n}': self._on_master(a, m, k), qos_profile_sensor_data)
            self.create_subscription(
                JointState, f'/omni{n}/gripper/joint_states',
                lambda m, a=arm, k=f'grip{n}': self._on_gripper(a, m, k), qos_profile_sensor_data)
        self.create_subscription(Bool, '/clutch/robot', self._on_robot_clutch,
                                 qos_profile_sensor_data)
        self.create_subscription(Bool, '/clutch/camera', self._on_camera_clutch,
                                 qos_profile_sensor_data)
        self.create_subscription(Float64, '/teleop/scale', self._on_scale, 10)
        self.create_subscription(Vector3, '/camera/set_rpy', self._on_set_rpy, 10)
        self.pubs = [self.create_publisher(JointState, f'/OMY{i + 1}/joint_states', 10)
                     for i in range(2)]
        self.pub_cam = self.create_publisher(PoseStamped, '/camera/pose', LATCHED)
        self.pub_marker = self.create_publisher(Marker, '/camera/marker', LATCHED)
        self.pub_state = self.create_publisher(String, '/teleop/state', 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(1.0 / float(p('rate')), self._tick)
        self.create_timer(1.0 / float(p('state_rate')), self._publish_state)
        self.create_timer(0.05, self._broadcast_camera_tf)    # TF goes stale if sent once
        self._apply_camera()
        self.get_logger().info('teleop ready: waiting for /omni1,2 and /clutch inputs')

    # -------------------------------------------------------------- inputs
    def _count(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1

    def _on_master(self, arm, msg, key):
        self._count(key)
        arm.set_master(msg, time.monotonic())

    def _on_gripper(self, arm, msg, key):
        self._count(key)
        arm.set_gripper(msg)

    def _on_robot_clutch(self, msg):
        self._count('clutch_robot')
        if msg.data != self.robot_clutch:
            self.robot_clutch = msg.data
            self.get_logger().info(f'robot clutch {"ON" if msg.data else "OFF"}')

    def _on_camera_clutch(self, msg):
        self._count('clutch_camera')
        if msg.data == self.camera_clutch:
            return
        self.camera_clutch = msg.data
        self.cam_ref = None        # reference is (re)captured on the next tick
        self.get_logger().info(f'camera clutch {"ON" if msg.data else "OFF"}')

    def _on_scale(self, msg):
        for arm in self.arms:
            try:
                arm.mapper.set_scale(msg.data)
            except ValueError as error:
                self.get_logger().warning(str(error))

    # -------------------------------------------------------------- camera
    def _on_set_rpy(self, msg):
        """Desk-test override: set the camera orientation (roll, pitch, yaw in rad)."""
        if not finite([msg.x, msg.y, msg.z]):
            return
        self.camera = kdl.Frame(kdl.Rotation.RPY(msg.x, msg.y, msg.z), self.camera.p)
        self.cam_ref = None
        self._apply_camera()

    def _camera_step(self, arm):
        """Apply the right-master FK increment on the right of the camera pose."""
        if arm.q_master is None:
            self.cam_ref = None
            return
        now = arm.master_frame()
        if self.cam_ref is None:
            self.cam_ref = now
            return
        ref = self.cam_ref
        d_p = self.cam_scale[0] * (now.p - ref.p)
        d_rot = (now.M * ref.M.Inverse()).GetRot() * self.cam_scale[1]
        angle = d_rot.Norm()
        d_m = kdl.Rotation.Rot(d_rot / angle, angle) if angle > 1e-12 else kdl.Rotation.Identity()
        self.cam_ref = now                               # advance the reference
        if d_p.Norm() < 1e-9 and angle < 1e-9:
            return
        self.camera = self.camera * kdl.Frame(d_m, d_p)  # T_cam <- T_cam * dT
        self._apply_camera()

    def _broadcast_camera_tf(self):
        tfm = TransformStamped()
        tfm.header.frame_id, tfm.header.stamp = 'world', self.get_clock().now().to_msg()
        tfm.child_frame_id = 'teleop_camera'
        t, r = tfm.transform.translation, tfm.transform.rotation
        t.x, t.y, t.z = list(self.camera.p)
        r.x, r.y, r.z, r.w = self.camera.M.GetQuaternion()
        self.tf.sendTransform(tfm)

    def _apply_camera(self):
        for arm in self.arms:
            arm.mapper.set_camera(self.base_inv * self.camera.M)  # re-indexes on change: no jump
        stamp = self.get_clock().now().to_msg()
        pose = PoseStamped()
        pose.header.frame_id, pose.header.stamp = 'world', stamp
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = list(self.camera.p)
        (pose.pose.orientation.x, pose.pose.orientation.y,
         pose.pose.orientation.z, pose.pose.orientation.w) = self.camera.M.GetQuaternion()
        self.pub_cam.publish(pose)
        marker = Marker()
        marker.header, marker.ns, marker.id = pose.header, 'camera', 0
        marker.type, marker.action, marker.pose = Marker.LINE_LIST, Marker.ADD, pose.pose
        marker.scale.x = 0.007
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = (1.0, 0.8, 0.1, 1.0)
        # Camera frame = master base frame: x right, y forward (view), z up.
        corners = [(-0.09, 0.15, -0.06), (0.09, 0.15, -0.06),
                   (0.09, 0.15, 0.06), (-0.09, 0.15, 0.06)]
        for i, c in enumerate(corners):
            for xyz in [(0.0, 0.0, 0.0), c, c, corners[(i + 1) % 4]]:
                marker.points.append(Point(x=xyz[0], y=xyz[1], z=xyz[2]))
        self.pub_marker.publish(marker)

    # ---------------------------------------------------------------- loop
    def _tick(self):
        now = time.monotonic()
        self._count('tick')
        if self.camera_clutch:
            self._camera_step(self.arms[1])
        for i, arm in enumerate(self.arms):
            hold = self.camera_clutch and i == 1
            arm.step(self.robot_clutch, hold, now)
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = list(arm.s_names) + ['rh_r1_joint']
            msg.position = [float(q) for q in arm.q_slave] + [float(arm.gripper)]
            self.pubs[i].publish(msg)

    def _publish_state(self):
        now = time.monotonic()
        dt = now - self.rate_t0
        self.rates = {k: v / dt for k, v in self.counts.items()}
        self.counts, self.rate_t0 = {}, now
        cam = self.camera
        state = {
            'robot_clutch': self.robot_clutch, 'camera_clutch': self.camera_clutch,
            'rates': self.rates, 'spacing': self.spacing,
            'camera': {'pos': list(cam.p), 'rpy': rpy_of(cam)},
            'arms': [{
                'name': a.name, 'state': a.state, 'gripper': a.gripper,
                'master': a.master_ee, 'slave': a.slave_ee, 'sigma': a.sigma,
                'rejects': a.ik_rejects, 'q': a.q_slave, 'scale': a.mapper.scale,
            } for a in self.arms],
        }
        self.pub_state.publish(String(data=json.dumps(state)))


def main(args=None):
    rclpy.init(args=args)
    node = Teleop()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
