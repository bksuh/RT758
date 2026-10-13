"""Camera-aware Cartesian mapping, independent of the ROS transport."""
import math

import PyKDL as kdl


def finite(values):
    return all(math.isfinite(v) for v in values)


def frame_from_pose(position, quaternion):
    """Reject invalid data and normalize ROS xyzw quaternions."""
    if not finite([*position, *quaternion]):
        raise ValueError('Pose contains non-finite values')
    norm = math.sqrt(sum(v * v for v in quaternion))
    if norm < 1e-9:
        raise ValueError('Quaternion has zero length')
    return kdl.Frame(kdl.Rotation.Quaternion(*(v / norm for v in quaternion)),
                     kdl.Vector(*position))


class MotionMapping:
    """Relative position and absolute orientation with an indexing offset.

    R_target = R_camera * R_alignment * R_master * R_offset.
    R_alignment lets tool orientation use its own calibrated input frame,
    independently of the position-displacement basis. A supplied orientation_offset
    is a fixed frame calibration, independent of clutch or workspace indexing.
    With no supplied offset, preserve the legacy clutch-relative orientation.
    All positions and camera rotations are expressed in the slave base frame.
    """

    def __init__(self, scale=1.5, orientation=True, orientation_offset=None,
                 orientation_alignment=None):
        self.scale = scale
        self.orientation = orientation
        self.fixed_offset = orientation_offset
        self.orientation_alignment = (orientation_alignment if orientation_alignment is not None
                                      else kdl.Rotation.Identity())
        self.camera = kdl.Rotation.Identity()
        self.anchor = None

    def reindex(self, master, slave):
        self.anchor = (kdl.Frame(master), kdl.Frame(slave))
        self.offset = (self.fixed_offset if self.fixed_offset is not None else
                       (self.camera * self.orientation_alignment * master.M).Inverse() * slave.M)

    def target(self, master, slave):
        if self.anchor is None:
            self.reindex(master, slave)
        master0, slave0 = self.anchor
        position = slave0.p + self.scale * (self.camera * (master.p - master0.p))
        rotation = (self.camera * self.orientation_alignment * master.M * self.offset
                    if self.orientation else slave0.M)
        return kdl.Frame(rotation, position)

    def set_camera(self, rotation):
        if (self.camera.Inverse() * rotation).GetRot().Norm() > 1e-10:
            self.camera = rotation
            self.anchor = None

    def set_scale(self, scale):
        if not math.isfinite(scale) or not 0.1 <= scale <= 5.0:
            raise ValueError('Scale must be finite and between 0.1 and 5.0')
        if scale != self.scale:
            self.scale = scale
            self.anchor = None


def clamp_workspace(frame, lower, upper):
    """Bound the requested tip position; IK separately checks reachability."""
    position = [max(lo, min(hi, frame.p[i]))
                for i, (lo, hi) in enumerate(zip(lower, upper))]
    bounded = kdl.Frame(frame.M, kdl.Vector(*position))
    return bounded, (bounded.p - frame.p).Norm() > 1e-10
