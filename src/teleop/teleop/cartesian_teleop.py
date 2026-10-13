"""HW4/HW5 Cartesian controller for one simulated Omni/OMY pair."""
import math
import time

from geometry_msgs.msg import PoseStamped, Transform
import numpy as np
import PyKDL as kdl
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty, Float64, String

from teleop.motion_mapping import clamp_workspace, finite, frame_from_pose, MotionMapping
from teleop.separation_workspace import SeparationWorkspace
from teleop.urdf_kdl import UrdfModel

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class CartesianTeleopNode(Node):
    """Publish one slave command stream; topics are remappable for dual arms."""

    def __init__(self, **kwargs):
        super().__init__('cartesian_teleop_node', **kwargs)
        defaults = {
            'position_scale': 1.5, 'publish_rate': 50.0,
            'source_root': 'base', 'source_tip': 'stylus',
            'target_root': 'world', 'target_tip': 'end_effector_link',
            'target_home': [0.0, -0.6, 1.2, 0.0, 0.9, 0.0],
            'gripper_joint': 'rh_r1_joint', 'orientation_mode': 'absolute',
            'ik_tolerance': 0.002, 'ik_rotation_tolerance': 0.02,
            'ik_rotation_weight': 0.01,
            'camera_enabled': False, 'camera_master': False, 'input_timeout': 0.5,
            'hold_on_camera_clutch': False, 'clutch_engaged': True,
            'camera_incremental': False, 'camera_translation_scale': 1.0,
            'camera_rotation_scale': 1.0, 'max_joint_step': 0.12,
            'source_limit_tolerance': 1e-6,
            'source_joint_signs': [1.0] * 6, 'source_tip_offset': [0.0, 0.0, 0.0],
            'reindex_orientation': True, 'orientation_offset_rpy': [0.0, 0.0, 0.0],
            'orientation_alignment_rpy': [0.0, 0.0, 0.0],
            'rate_limited_tracking': False, 'max_ik_branch_step': 0.5,
            'max_position_step': 0.0, 'max_rotation_step': 0.0,
            'separation_enabled': False, 'separation_normal': [1.0, 0.0, 0.0],
            'separation_minimum': -0.33,
            'master_to_camera_rpy': [0.0, 0.0, 0.0],
            'workspace_min': [-0.65, -0.65, 0.05],
            'workspace_max': [0.65, 0.65, 0.95],
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        def value(name):
            return self.get_parameter(name).value

        mode = value('orientation_mode')
        if mode not in ('absolute', 'follow', 'fixed'):
            raise ValueError('orientation_mode must be absolute, follow, or fixed')
        self.reindex_orientation = bool(value('reindex_orientation'))
        offset = value('orientation_offset_rpy')
        alignment = value('orientation_alignment_rpy')
        self.source_signs = value('source_joint_signs')
        tip = value('source_tip_offset')
        if (len(offset) != 3 or not finite(offset) or
                len(alignment) != 3 or not finite(alignment) or
                len(tip) != 3 or not finite(tip) or
                len(self.source_signs) != 6 or
                any(v not in (-1.0, 1.0) for v in self.source_signs)):
            raise ValueError('Invalid master joint signs, tip offset or orientation offset')
        self.source_tip_offset = kdl.Vector(*tip)
        self.mapper = MotionMapping(
            float(value('position_scale')), mode != 'fixed',
            None if self.reindex_orientation else kdl.Rotation.RPY(*offset),
            kdl.Rotation.RPY(*alignment))
        self.mapper.set_scale(self.mapper.scale)
        self.ik_rotation_weight = float(value('ik_rotation_weight'))
        if not math.isfinite(self.ik_rotation_weight) or self.ik_rotation_weight <= 0:
            raise ValueError('ik_rotation_weight must be finite and positive')
        self.ik_tol = float(value('ik_tolerance'))
        self.rot_tol = float(value('ik_rotation_tolerance'))
        self.bounds = (value('workspace_min'), value('workspace_max'))
        if (any(len(b) != 3 for b in self.bounds) or
                not finite(self.bounds[0] + self.bounds[1]) or
                any(a >= b for a, b in zip(*self.bounds))):
            raise ValueError('Workspace bounds must be finite ordered xyz triples')
        self.src = self.dst = self.q_src = self.q_dst = None
        self.last_master = None
        self.last_input = 0.0
        self.timeout = float(value('input_timeout'))
        self.clutch_engaged = bool(value('clutch_engaged'))
        self.max_joint_step = float(value('max_joint_step'))
        self.rate_limited_tracking = bool(value('rate_limited_tracking'))
        self.max_branch_step = float(value('max_ik_branch_step'))
        if not math.isfinite(self.max_branch_step) or self.max_branch_step <= 0:
            raise ValueError('max_ik_branch_step must be finite and positive')
        self.max_position_step = float(value('max_position_step'))
        self.max_rotation_step = float(value('max_rotation_step'))
        if (not finite([self.max_position_step, self.max_rotation_step]) or
                min(self.max_position_step, self.max_rotation_step) < 0):
            raise ValueError('Cartesian step limits must be finite and non-negative')
        self.tracking_pending = False
        self.separation = None
        self.source_limit_tolerance = float(value('source_limit_tolerance'))
        if not math.isfinite(self.source_limit_tolerance) or self.source_limit_tolerance < 0:
            raise ValueError('source_limit_tolerance must be finite and non-negative')
        if not math.isfinite(self.max_joint_step) or self.max_joint_step <= 0:
            raise ValueError('max_joint_step must be finite and positive')
        self.gripper = 0.0
        self.gripper_joint = value('gripper_joint')
        self.camera_enabled = bool(value('camera_enabled'))
        basis = value('master_to_camera_rpy')
        if len(basis) != 3 or not finite(basis):
            raise ValueError('master_to_camera_rpy must be a finite RPY triple')
        self.master_to_camera = kdl.Rotation.RPY(*basis)
        self.camera_ready = not self.camera_enabled
        self.camera_clutch = False
        self.camera_mapper = MotionMapping(self.mapper.scale)
        self.camera_target = kdl.Frame()
        self.camera_previous = None
        self.camera_incremental = bool(value('camera_incremental'))
        self.camera_translation_scale = float(value('camera_translation_scale'))
        self.camera_rotation_scale = float(value('camera_rotation_scale'))
        if not finite([self.camera_translation_scale, self.camera_rotation_scale]):
            raise ValueError('Camera scales must be finite')
        self.pub_camera = None
        if value('camera_master'):
            self.pub_camera = self.create_publisher(Transform, '/camera/delta_pose', 10)
        if value('camera_master') or value('hold_on_camera_clutch'):
            self.create_subscription(Bool, '/clutch/camera', self._on_camera_clutch, 10)
        self.status = None
        self.pub_slave = self.create_publisher(JointState, '/omy/joint_states', 10)
        self.pub_status = self.create_publisher(String, '/teleop/status', LATCHED)
        self.create_subscription(JointState, '/omni/joint_states',
                                 self._on_master_joints, qos_profile_sensor_data)
        self.create_subscription(String, '/omni/robot_description',
                                 self._on_source_urdf, LATCHED)
        self.create_subscription(String, '/omy/robot_description',
                                 self._on_target_urdf, LATCHED)
        # Volatile reader accepts both GUI events and continuously streamed pedals.
        self.create_subscription(Bool, '/teleop/clutch', self._on_clutch, 10)
        self.create_subscription(Empty, '/teleop/reanchor', self._on_reanchor, 10)
        self.create_subscription(Float64, '/teleop/gripper', self._on_gripper, 10)
        self.create_subscription(Float64, '/teleop/scale', self._on_scale, 10)
        if self.camera_enabled:
            self.create_subscription(PoseStamped, '/camera/pose', self._on_camera, LATCHED)
        rate = float(value('publish_rate'))
        if rate <= 0 or self.timeout <= 0 or self.ik_tol <= 0 or self.rot_tol <= 0:
            raise ValueError('Rates, timeout, and IK tolerances must be positive')
        self.create_timer(1.0 / rate, self._tick)
        self._set_status('waiting for robot descriptions / master input')

    def _set_status(self, status):
        if status != self.status:
            self.status = status
            self.pub_status.publish(String(data=status))
            self.get_logger().info(status)

    def _on_source_urdf(self, msg):
        if self.src is not None:
            return
        chain, names, lower, upper = UrdfModel(msg.data).chain(
            self.get_parameter('source_root').value,
            self.get_parameter('source_tip').value)
        # PyKDL solvers borrow the chain; keep it alive for the node lifetime.
        self.source_chain = chain
        if len(names) != len(self.source_signs):
            raise ValueError('source_joint_signs must match the master chain')
        self.src = (names, kdl.ChainFkSolverPos_recursive(chain), lower, upper)

    def _on_target_urdf(self, msg):
        if self.dst is not None:
            return
        chain, names, lower, upper = UrdfModel(msg.data).chain(
            self.get_parameter('target_root').value,
            self.get_parameter('target_tip').value)
        self.target_chain = chain
        self.dst = (names, kdl.ChainFkSolverPos_recursive(chain),
                    kdl.ChainIkSolverPos_LMA(
                        chain, np.array([1.0] * 3 + [self.ik_rotation_weight] * 3)), lower, upper)
        home = list(self.get_parameter('target_home').value)
        if (len(home) != len(names) or not finite(home) or
                any(not lo <= q <= hi for q, lo, hi in zip(home, lower, upper))):
            raise ValueError('target_home must match the slave chain and joint limits')
        self.q_dst = home
        if self.get_parameter('separation_enabled').value:
            self.separation = SeparationWorkspace(
                msg.data, self.get_parameter('separation_normal').value,
                float(self.get_parameter('separation_minimum').value))
            if not self._within_separation(home):
                raise ValueError('target_home violates the separation workspace')
        _, outside = clamp_workspace(self._fk(self.dst[1], home), *self.bounds)
        if outside:
            raise ValueError('target_home is outside workspace bounds')

    def _on_master_joints(self, msg):
        if self.src is None:
            return
        lookup = dict(zip(msg.name, msg.position))
        names, _, lower, upper = self.src
        q = [lookup.get(name, float('nan')) for name in names]
        if (len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name) or
                not finite(q) or
                any(not lo - self.source_limit_tolerance <= v <= hi + self.source_limit_tolerance
                    for v, lo, hi in zip(q, lower, upper))):
            self.q_src = None
            self.mapper.anchor = None
            self.camera_mapper.anchor = None
            self._set_status('invalid master input: holding slave; check names / limits')
            return
        self.q_src = q
        self.last_input = time.monotonic()

    def _on_clutch(self, msg):
        if self.clutch_engaged == msg.data:
            return
        self.clutch_engaged = msg.data
        self.tracking_pending = False
        self.mapper.anchor = None
        self._set_status('clutch ON: re-indexing' if msg.data else 'clutch OFF: holding slave')

    def _on_reanchor(self, msg):
        self.mapper.anchor = None
        self.camera_mapper.anchor = None

    def _on_camera_clutch(self, msg):
        if self.camera_clutch == msg.data:
            return
        self.camera_clutch = msg.data
        self.tracking_pending = False
        self.mapper.anchor = None
        self.camera_mapper.anchor = None
        self._set_status('camera control: holding OMY' if msg.data else
                         'camera released: re-indexing OMY')

    def _on_scale(self, msg):
        try:
            self.mapper.set_scale(msg.data)
            self.camera_mapper.set_scale(msg.data)
        except ValueError as error:
            self.get_logger().warning(str(error))

    def _on_gripper(self, msg):
        if math.isfinite(msg.data) and self.clutch_engaged and not self.camera_clutch:
            proposed = max(0.0, min(1.13514578304, msg.data))
            if self.q_dst is not None and not self._within_separation(self.q_dst, proposed):
                self._set_status('separation workspace: holding gripper')
                return
            self.gripper = proposed

    def _on_camera(self, msg):
        if msg.header.frame_id != 'world':
            self.get_logger().warning('camera/pose must be expressed in world')
            return
        p, q = msg.pose.position, msg.pose.orientation
        try:
            frame = frame_from_pose([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])
        except ValueError as error:
            self.get_logger().warning(str(error))
            return
        self.mapper.set_camera(frame.M * self.master_to_camera)
        self.camera_ready = True

    @staticmethod
    def _fk(solver, q):
        joints = kdl.JntArray(len(q))
        for i, value in enumerate(q):
            joints[i] = value
        frame = kdl.Frame()
        solver.JntToCart(joints, frame)
        return frame

    def _within_separation(self, joints, gripper=None):
        if self.separation is None:
            return True
        positions = dict(zip(self.dst[0], joints))
        positions[self.gripper_joint] = self.gripper if gripper is None else gripper
        return self.separation.allows(positions)

    def _master_frame(self):
        """Calibrate control input after validating the raw model joint limits."""
        frame = self._fk(self.src[1], [q * s for q, s in zip(self.q_src, self.source_signs)])
        return kdl.Frame(frame.M, frame * self.source_tip_offset)

    def _tracking_step(self, current, target):
        """Approach distant poses before IK to stay near the current solution."""
        position = target.p - current.p
        rotation = (current.M.Inverse() * target.M).GetRot()
        distance, angle = position.Norm(), rotation.Norm()
        fraction = 1.0
        for limit, length in ((self.max_position_step, distance),
                              (self.max_rotation_step, angle)):
            if limit > 0 and length > limit:
                fraction = min(fraction, limit / length)
        if fraction == 1.0:
            return target, False
        part = (kdl.Rotation.Rot(rotation / angle, angle * fraction)
                if angle > 1e-12 else kdl.Rotation())
        return kdl.Frame(current.M * part, current.p + fraction * position), True

    def _solve_ik(self, target, enforce_step=True):
        names, fk, ik, lower, upper = self.dst
        seed, result = kdl.JntArray(len(names)), kdl.JntArray(len(names))
        for i, value in enumerate(self.q_dst):
            seed[i] = value
        ik.CartToJnt(seed, target, result)
        # LMA can report -101 even for an accurate solution. Verify both pose
        # errors ourselves, and choose the equivalent angle nearest the seed.
        q = []
        for i, previous in enumerate(self.q_dst):
            angle = result[i]
            if not math.isfinite(angle):
                return None
            angle += 2 * math.pi * round((previous - angle) / (2 * math.pi))
            if not lower[i] <= angle <= upper[i]:
                return None
            # Reject distant IK branches, including flips near singularities.
            limit = self.max_joint_step if enforce_step else self.max_branch_step
            if abs(angle - previous) > limit:
                return None
            q.append(angle)
        reached = self._fk(fk, q)
        _, outside = clamp_workspace(reached, *self.bounds)
        if (outside or not self._within_separation(q) or
                (reached.p - target.p).Norm() > self.ik_tol or
                (reached.M.Inverse() * target.M).GetRot().Norm() > self.rot_tol):
            return None
        return q

    def _tick(self):
        if self.dst is None:
            return
        if self.q_src is not None and time.monotonic() - self.last_input > self.timeout:
            self.q_src = None
            self.mapper.anchor = None
            self.camera_mapper.anchor = None
            self._set_status('master input timed out: holding slave')
        if self.src is not None and self.q_src is not None and self.camera_ready:
            master = self._master_frame()
            slave = self._fk(self.dst[1], self.q_dst)
            if self.camera_clutch:
                self.mapper.reindex(master, slave)
                if self.pub_camera is not None:
                    self._drive_camera(master)
                self._set_status('camera control: holding OMY')
            elif not self.clutch_engaged:
                self.mapper.reindex(master, slave)
                self._set_status('clutch OFF: holding slave')
            elif self.mapper.anchor is None:
                # No IK on re-index: camera/clutch/scale changes alone cannot move the arm.
                self.mapper.reindex(master, slave)
                self.tracking_pending = False
                self._set_status('tracking')
            elif self.last_master != self.q_src or self.tracking_pending:
                self.tracking_pending = False
                target = self.mapper.target(master, slave)
                target, bounded = clamp_workspace(target, *self.bounds)
                target, pending = self._tracking_step(slave, target)
                self.tracking_pending = pending
                q = self._solve_ik(target, enforce_step=not self.rate_limited_tracking)
                if q is not None and self.rate_limited_tracking:
                    largest = max(abs(a - b) for a, b in zip(q, self.q_dst))
                    if largest > self.max_joint_step:
                        fraction = self.max_joint_step / largest
                        q = [a + fraction * (b - a) for a, b in zip(self.q_dst, q)]
                        reached = self._fk(self.dst[1], q)
                        _, outside = clamp_workspace(reached, *self.bounds)
                        if outside or not self._within_separation(q):
                            q = None
                        else:
                            # A rate limit is not an unreachable workspace boundary.
                            # Retain the original target, even if the master stops.
                            self.tracking_pending = True
                if q is None:
                    # Approach a reachable boundary in bounded steps instead
                    # of freezing as soon as the complete target is infeasible.
                    rotation = (slave.M.Inverse() * target.M).GetRot()
                    angle = rotation.Norm()
                    for factor in (0.5, 0.25, 0.125, 0.0625, 0.03125):
                        part = (kdl.Rotation.Rot(rotation / angle, angle * factor)
                                if angle > 1e-12 else kdl.Rotation.Identity())
                        candidate = kdl.Frame(slave.M * part,
                                              slave.p + factor * (target.p - slave.p))
                        q = self._solve_ik(candidate)
                        if q is not None:
                            break
                    bounded = True
                if q is not None:
                    self.q_dst = q
                if q is None or bounded:
                    # Drop unreachable displacement; the next small reverse movement
                    # responds immediately instead of accumulating a large dead zone.
                    self.mapper.reindex(master, self._fk(self.dst[1], self.q_dst))
                    self.tracking_pending = q is not None and not self.reindex_orientation
                    self._set_status('workspace / IK boundary: re-indexed for recovery')
                else:
                    self._set_status('tracking')
            self.last_master = list(self.q_src)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.dst[0]) + [self.gripper_joint]
        msg.position = [float(q) for q in self.q_dst] + [self.gripper]
        self.pub_slave.publish(msg)

    def _drive_camera(self, master):
        if self.camera_incremental:
            if self.camera_mapper.anchor is None:
                self.camera_mapper.reindex(master, kdl.Frame())
                self.camera_previous = kdl.Frame(master)
                return
            previous = self.camera_previous
            rotation = (self.master_to_camera * master.M * previous.M.Inverse()
                        * self.master_to_camera.Inverse()).GetRot()
            angle = rotation.Norm()
            scaled = (kdl.Rotation.Rot(rotation / angle, self.camera_rotation_scale * angle)
                      if angle > 1e-12 else kdl.Rotation.Identity())
            delta = kdl.Frame(scaled, self.camera_translation_scale *
                              (self.master_to_camera * (master.p - previous.p)))
            self.camera_previous = kdl.Frame(master)
            self._publish_camera_delta(delta)
            return
        # Keep the mapping axes fixed for each engagement. Feeding the changing
        # camera rotation back here would rotate the input axes on every sample.
        if self.camera_mapper.anchor is None:
            self.camera_target = kdl.Frame()
            self.camera_mapper.reindex(master, self.camera_target)
            return
        target = self.camera_mapper.target(master, self.camera_target)
        delta = self.camera_target.Inverse() * target
        self._publish_camera_delta(delta)
        self.camera_target = target

    def _publish_camera_delta(self, delta):
        if delta.p.Norm() < 1e-10 and delta.M.GetRot().Norm() < 1e-10:
            return
        msg = Transform()
        msg.translation.x, msg.translation.y, msg.translation.z = list(delta.p)
        (msg.rotation.x, msg.rotation.y,
         msg.rotation.z, msg.rotation.w) = delta.M.GetQuaternion()
        self.pub_camera.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = CartesianTeleopNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
