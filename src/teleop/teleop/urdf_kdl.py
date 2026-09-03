"""Build a PyKDL chain straight from URDF text.

``kdl_parser_py`` is not released for Jazzy, so this module does the small
part of its job that the teleop node needs: turn a URDF string into a
``PyKDL.Chain`` plus the joint limits along that chain.  Only the joint types
an arm actually uses are handled (revolute, continuous, prismatic, fixed).
"""

import xml.etree.ElementTree as ET

import PyKDL as kdl


def _pose_to_frame(origin):
    """Convert a URDF <origin> element into a KDL frame."""
    if origin is None:
        return kdl.Frame()
    xyz = [float(v) for v in origin.get('xyz', '0 0 0').split()]
    rpy = [float(v) for v in origin.get('rpy', '0 0 0').split()]
    return kdl.Frame(kdl.Rotation.RPY(*rpy), kdl.Vector(*xyz))


def _joint_to_kdl(name, jtype, origin_frame, axis):
    if jtype == 'fixed':
        return kdl.Joint(name, kdl.Joint.Fixed)
    # The axis is expressed in the child frame, so rotate it into the parent.
    a = origin_frame.M * kdl.Vector(*axis)
    if jtype in ('revolute', 'continuous'):
        return kdl.Joint(name, origin_frame.p, a, kdl.Joint.RotAxis)
    if jtype == 'prismatic':
        return kdl.Joint(name, origin_frame.p, a, kdl.Joint.TransAxis)
    raise ValueError(f"unsupported joint type '{jtype}' on joint '{name}'")


def _limit(limit, which):
    if limit is None or not limit.get(which):
        return None
    return float(limit.get(which))


class UrdfModel:
    """Minimal URDF view: parent/child links and the joints between them."""

    def __init__(self, urdf_xml):
        root = ET.fromstring(urdf_xml)
        self.name = root.get('name', '')
        self.joints = {}
        self.parent_of = {}
        for j in root.findall('joint'):
            name = j.get('name')
            parent = j.find('parent').get('link')
            child = j.find('child').get('link')
            axis_el = j.find('axis')
            axis = (
                [float(v) for v in axis_el.get('xyz', '1 0 0').split()]
                if axis_el is not None else [1.0, 0.0, 0.0]
            )
            limit = j.find('limit')
            mimic = j.find('mimic')
            self.joints[name] = {
                'name': name,
                'type': j.get('type'),
                'parent': parent,
                'child': child,
                'axis': axis,
                'origin': _pose_to_frame(j.find('origin')),
                'lower': _limit(limit, 'lower'),
                'upper': _limit(limit, 'upper'),
                'mimic': mimic.get('joint') if mimic is not None else None,
            }
            self.parent_of[child] = name

    def link_path(self, root_link, tip_link):
        """Links from root to tip, root first. Assumes tip descends from root."""
        path = [tip_link]
        while path[-1] != root_link:
            jname = self.parent_of.get(path[-1])
            if jname is None:
                raise ValueError(f"'{tip_link}' is not a descendant of '{root_link}'")
            path.append(self.joints[jname]['parent'])
        path.reverse()
        return path

    def chain(self, root_link, tip_link):
        """Return (KDL chain, movable joint names, lower limits, upper limits)."""
        links = self.link_path(root_link, tip_link)
        ch = kdl.Chain()
        names, lower, upper = [], [], []
        for child in links[1:]:
            j = self.joints[self.parent_of[child]]
            ch.addSegment(kdl.Segment(
                child,
                _joint_to_kdl(j['name'], j['type'], j['origin'], j['axis']),
                j['origin'],
            ))
            if j['type'] != 'fixed':
                names.append(j['name'])
                lower.append(j['lower'] if j['lower'] is not None else -1e9)
                upper.append(j['upper'] if j['upper'] is not None else 1e9)
        return ch, names, lower, upper
