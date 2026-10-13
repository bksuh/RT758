"""Camera-local increments from the current repo's Omni FK, without reference poses."""
import math

import PyKDL as kdl

from teleop.motion_mapping import finite
from teleop.urdf_kdl import UrdfModel


class MasterCameraMapping:
    """Keep camera input calibration separate from the robot and display model.

    Body rotation, roll sign, and nominal axis permutations were checked against
    the midterm bag. The additional -52.5 mm stylus-Y control point is an empirical
    approximation for that recording, not a supplied physical gripper model.
    """

    def __init__(self, description, translation_scale=1.0, rotation_scale=-0.5,
                 joint_signs=(1.0, 1.0, 1.0, 1.0, 1.0, -1.0),
                 tip_offset=(0.0, -0.0525, 0.0),
                 translation_rpy=(math.pi / 2, 0.0, math.pi),
                 rotation_rpy=(-math.pi / 2, 0.0, 0.0)):
        triples = (tip_offset, translation_rpy, rotation_rpy)
        if (len(joint_signs) != 6 or any(s not in (-1.0, 1.0) for s in joint_signs) or
                any(len(v) != 3 or not finite(v) for v in triples) or
                not finite([translation_scale, rotation_scale])):
            raise ValueError('Invalid camera scales, joint signs or xyz/rpy calibration')
        self.chain, self.names, self.lower, self.upper = (
            UrdfModel(description).chain('base', 'stylus'))
        if len(self.names) != 6:
            raise ValueError('Camera master must have six joints from base to stylus')
        self.fk = kdl.ChainFkSolverPos_recursive(self.chain)
        self.signs = joint_signs
        self.offset = kdl.Vector(*tip_offset)
        self.translation_basis = kdl.Rotation.RPY(*translation_rpy)
        self.rotation_basis = kdl.Rotation.RPY(*rotation_rpy)
        self.translation_scale, self.rotation_scale = translation_scale, rotation_scale
        self.engaged = False
        self.latest = self.previous = self.last_stamp = None

    def invalidate(self):
        """Drop the anchor after a bad sample; recovery must not cause a jump."""
        self.latest = self.previous = self.last_stamp = None

    def set_clutch(self, engaged):
        if bool(engaged) != self.engaged:
            self.engaged = bool(engaged)
            self.previous = self.latest if self.engaged else None

    def update(self, joints, stamp):
        """Return one local camera increment, or None for hold/re-indexing."""
        if (len(joints) != 6 or not finite([*joints, stamp]) or
                any(q < lo - 0.01 or q > hi + 0.01
                    for q, lo, hi in zip(joints, self.lower, self.upper))):
            self.invalidate()
            raise ValueError('Invalid or out-of-range camera master sample')
        if self.last_stamp is not None:
            if stamp == self.last_stamp:
                return None
            if stamp < self.last_stamp or stamp - self.last_stamp > 0.5:
                self.previous = None
        q = kdl.JntArray(6)
        for i, value in enumerate(joints):
            q[i] = value * self.signs[i]
        frame = kdl.Frame()
        if self.fk.JntToCart(q, frame) < 0:
            self.invalidate()
            raise ValueError('Camera master FK failed')
        current = kdl.Frame(frame.M, frame * self.offset)
        previous = self.previous
        self.latest, self.last_stamp = current, stamp
        self.previous = current if self.engaged else None
        if not self.engaged or previous is None:
            return None
        position = self.translation_basis * (current.p - previous.p) * self.translation_scale
        # The camera integrates on the right: use the master's BODY increment.
        body = previous.M.Inverse() * current.M
        mapped = self.rotation_basis * body * self.rotation_basis.Inverse()
        rotation = mapped.GetRot() * self.rotation_scale
        angle = rotation.Norm()
        orientation = (kdl.Rotation.Rot(rotation / angle, angle)
                       if angle > 1e-12 else kdl.Rotation())
        return kdl.Frame(orientation, position)
