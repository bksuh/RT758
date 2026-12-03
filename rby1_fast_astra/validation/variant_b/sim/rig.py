"""Nominal robot kinematics and the dimensioned calibration fixture (metres, radians)."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
ROBOT = ET.parse(ROOT / "robot" / "model.urdf")
FRAMES = {"head": "link_head_2", "left": "ee_left", "right": "ee_right"}
HOME = {"head_1": .36}
for side, sign in (("left", 1), ("right", -1)):
    HOME.update({side+"_arm_0": .15, side+"_arm_1": sign*.13, side+"_arm_3": -1.85,
                 side+"_arm_5": 1.10, "gripper_finger_"+side[0]+"1": -.035,
                 "gripper_finger_"+side[0]+"2": .035})

# Eight separate 56 mm, 4x4 ArUco markers on a jig indexed to the bolted robot base.
# These are drawing dimensions, available before a run. The workpieces have no registered poses.
TAG_SIDE = .056
MARKS = {0:(.33,-.406,.782), 1:(.49,-.406,.782), 2:(.68,-.285,.782),
         3:(.33,.406,.782), 4:(.49,.406,.782), 5:(.68,.285,.782),
         6:(.34,0,.782), 7:(.50,0,.782)}

def transform(rotation=None, position=(0, 0, 0)):
    mat = np.eye(4)
    mat[:3, 3] = position
    if rotation is not None:
        mat[:3, :3] = rotation
    return mat


def numbers(node, field):
    return np.fromstring(node.get(field), sep=" ")


JOINTS = []
for node in ROBOT.findall("joint"):
    origin = node.find("origin")
    fixed = transform(Rotation.from_euler("xyz", numbers(origin, "rpy")).as_matrix(), numbers(origin, "xyz"))
    axis = numbers(node.find("axis"), "xyz") if node.find("axis") is not None else np.zeros(3)
    JOINTS.append((node.get("name"), node.get("type"), node.find("parent").get("link"),
                   node.find("child").get("link"), fixed, axis))


def forward(angles):
    links = {"base": np.eye(4)}
    for name, typ, parent, child, fixed, axis in JOINTS:
        q = angles.get(name, 0)
        motion = np.eye(4)
        if q and typ == "revolute":
            motion[:3,:3] = Rotation.from_rotvec(axis*q).as_matrix()
        elif q and typ == "prismatic":
            motion[:3,3] = axis*q
        links[child] = links[parent] @ fixed @ motion
    return links


def camera_mounts():
    # Fixed bracket orientations, dimensioned by the optical sightline at the assembly home pose.
    home = forward(HOME)
    mounts = {}
    for key, link in FRAMES.items():
        sign = 1 if key == "left" else -1
        pos = np.array([.085, 0, .028] if key=="head" else [.020, -sign*.067, -.048])
        aim = np.array([.49, 0, .79] if key=="head" else [.445, sign*.155, .78])
        z = aim - (home[link] @ np.r_[pos,1])[:3]
        z /= np.linalg.norm(z)
        x = np.cross(z, [0,0,1])
        x /= np.linalg.norm(x)
        axes = np.column_stack((x, np.cross(z,x), z))  # optical right, down, forward
        mounts[key] = transform(home[link][:3,:3].T @ axes, pos)
    return mounts


MOUNTS = camera_mounts()


def corners(marker):
    h = TAG_SIDE/2
    return np.array(MARKS[marker]) + np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]])

