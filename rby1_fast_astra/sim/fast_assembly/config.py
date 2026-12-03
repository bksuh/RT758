"""Workspace geometry, part dimensions, speed profiles, and paths."""
import os
from pathlib import Path
import shutil
import numpy as np

PKG_DIR = Path(__file__).resolve().parent
SIM_DIR = PKG_DIR.parent
REPO_DIR = SIM_DIR.parent


def _find_isaac_torch_dir():
    """Locate Isaac Sim's bundled PyTorch prebundle directory (if installed)."""
    env_root = os.environ.get("ISAAC_SIM_ROOT") or os.environ.get("ISAAC_PATH")
    roots = [Path(env_root)] if env_root else []
    roots.extend(sorted(Path.home().glob("isaacsim-*"), reverse=True))
    for root in roots:
        for sub in (
            "exts/omni.isaac.ml_archive/pip_prebundle",
            "extsDeprecated/omni.isaac.ml_archive/pip_prebundle",
        ):
            cand = root / sub
            if cand.is_dir():
                return str(cand)
    return ""


def _find_python(env_var, conda_env=None):
    """Locate a Python executable via env var, standard conda locations, or PATH."""
    val = os.environ.get(env_var)
    if val:
        return val
    candidates = []
    for base in (Path.home() / "anaconda3", Path.home() / "miniconda3", Path.home() / "mambaforge"):
        if conda_env:
            candidates.append(base / "envs" / conda_env / "bin" / "python")
        else:
            candidates.append(base / "bin" / "python")
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return shutil.which("python3") or "python3"


MODEL_PATH = REPO_DIR / "models" / "shape_cnn_20261128_epoch33.pt"
ANYSTATE_MODEL_PATH = REPO_DIR / "models" / "shape_anystate.pt"
MULTIVIEW_MODEL_PATH = REPO_DIR / "models" / "fa_multiview.pt"
STEREO_ONNX_PATH = REPO_DIR / "models" / "fast_foundationstereo" / "c_fast_foundationstereo.onnx"
STEREO_TRT_ENGINE_PATH = REPO_DIR / "models" / "fast_foundationstereo" / "c_fast_foundationstereo_480x640_fp16.engine"
ISAAC_TORCH_DIR = _find_isaac_torch_dir()
STEREO_PYTHON_PATH = _find_python("FAST_ASM_STEREO_PYTHON", conda_env="foundation_stereo")
EXTERNAL_PYTHON_PATH = _find_python("RBY_CNN_PYTHON")
CALIB_POSES_PATH = PKG_DIR / "calib_poses.json"
COLLISION_BOXES_PATH = PKG_DIR / "robot_collision_boxes_v30.json"

SHAPES = ("round", "square", "d_flat", "keyed", "dual")
SIDES = ("left", "right")
SIDE_TO_ROLE = {"left": "socket", "right": "peg"}
ROLE_TO_SIDE = {"socket": "left", "peg": "right"}
# Stereo-RGB right-eye baselines along camera +X_cam (63mm ZED Mini head, 50mm RealSense D435i wrists)
STEREO_BASELINES = {"head": 0.063, "left": 0.050, "right": 0.050}
STEREO_PAIRS = {"head": "head_r", "left": "left_r", "right": "right_r"}

# Official RT758 workbench geometry (metres, robot base frame)
TABLE_Z = 0.780
TABLE_BOUNDS = (0.265, 0.875, -0.440, 0.440)  # xmin, xmax, ymin, ymax
PICKUP = {
    "peg": (0.280, 0.580, -0.370, -0.040),
    "socket": (0.280, 0.580, 0.040, 0.370),
}
# Extended perception/staging bounds covering pickup zones + staging pads (x up to 0.665; 3D bin is masked out separately!)
PERCEIVE_BOUNDS = {
    "peg": (0.268, 0.665, -0.425, -0.015),
    "socket": (0.268, 0.665, 0.015, 0.425),
}
BIN_CENTER = (0.705, 0.0)
BIN_SIZE = (0.220, 0.360)
BIN_FLOOR = TABLE_Z + 0.006   # 0.786 m
BIN_TOP = TABLE_Z + 0.046     # 0.826 m
BIN_INTERIOR = (0.601, 0.809, -0.174, 0.174)  # xmin, xmax, ymin, ymax
BIN_WALLS = (
    ((0.595, 0.601), (-0.180, 0.180)),
    ((0.809, 0.815), (-0.180, 0.180)),
    ((0.595, 0.815), (-0.180, -0.174)),
    ((0.595, 0.815), (0.174, 0.180)),
)

# 5 non-overlapping target placement slots inside the 208x348 mm bin interior (x in [0.601, 0.809])
# Every pair is >= 101 mm apart (sockets are 84x66 mm):
# - Slots 0,1 (front row x=0.655, y=±60mm): 12/12 yaws reachable for direct in-bin OR center-table carry!
# - Slots 2,3,4 (back row x=0.740): 100% reachable via single-arm assembled-pair carry (left for +Y, right for -Y)!
BIN_SLOTS = (
    (0.655, +0.060),
    (0.655, -0.060),
    (0.740, +0.115),
    (0.740, +0.000),
    (0.740, -0.115),
)

# Dedicated empty staging pads beside the bin ([0.605, ±0.330] fast primary, [0.645, ±0.340] wide clearance fallback)
STAGING_PADS = {
    "left": (
        np.array([0.605, 0.330]),
        np.array([0.645, 0.340]),
        np.array([0.625, 0.285]),
        np.array([0.575, 0.350]),
    ),
    "right": (
        np.array([0.605, -0.330]),
        np.array([0.645, -0.340]),
        np.array([0.625, -0.285]),
        np.array([0.575, -0.350]),
    ),
}

# Part dimensions (metres)
PEG_W, PEG_D, PEG_BASE_H, PEG_PIN_H = 0.072, 0.054, 0.021, 0.030
PEG_TOTAL_H = PEG_BASE_H + PEG_PIN_H  # 0.051
PEG_COM_LOCAL = np.array([0.0, 0.0, 0.0153])

SOCK_W, SOCK_D, SOCK_H = 0.084, 0.066, 0.039
SOCK_COM_LOCAL = np.array([0.0, 0.0, 0.0175])

# Exact rotational symmetry of mating features (fixes dual=1 bug in old repo!)
MATING_TWISTS = {
    # Try cardinal twists (0, 90, 180, 270 deg) FIRST for round pegs -> neat rectangular packing & 3x faster IK!
    "round": (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi, np.pi / 6.0, np.pi / 3.0, 2.0 * np.pi / 3.0, 5.0 * np.pi / 6.0),
    "square": (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi),
    "d_flat": (0.0,),
    "keyed": (0.0,),
    "dual": (0.0,),
}

# Gripper dimensions (ee frame: TCP at [0,0,-0.118], fingertips at [0,0,-0.1335])
TCP_Z_IN_EE = -0.118
FINGER_TIP_Z_IN_EE = -0.1335
FINGER_BOTTOM_IN_TCP = FINGER_TIP_Z_IN_EE - TCP_Z_IN_EE  # -0.0155
PALM_BOTTOM_IN_TCP = -0.073 - TCP_Z_IN_EE                # +0.045
FINGER_THICK = 0.016
FINGER_WIDTH = 0.032
MAX_GRIP_GAP = 0.098

# Fixed work posture (torso leans forward once after calibration, then stays locked!)
WORK_TORSO = {
    "torso_0": 0.0,
    "torso_1": 0.44,
    "torso_2": -0.60,
    "torso_3": 0.44,
    "torso_4": 0.0,
    "torso_5": 0.0,
}
HEAD_WORK = {"head_0": 0.0, "head_1": 0.56}

# Safe high ready poses (elbow-out, clear of table, bin, and head camera view)
READY_ARM = {
    "left": {
        "left_arm_0": -0.35, "left_arm_1": 0.50, "left_arm_2": 0.15,
        "left_arm_3": -1.75, "left_arm_4": -0.10, "left_arm_5": 1.10, "left_arm_6": 0.0,
    },
    "right": {
        "right_arm_0": -0.35, "right_arm_1": -0.50, "right_arm_2": -0.15,
        "right_arm_3": -1.75, "right_arm_4": 0.10, "right_arm_5": 1.10, "right_arm_6": 0.0,
    },
}
# Wide-parked poses (tucked completely outside workspace at y=+-0.62 -> zero arm-to-arm overlap!)
PARK_ARM = {
    "left": {
        "left_arm_0": 0.15, "left_arm_1": 0.95, "left_arm_2": 0.20,
        "left_arm_3": -1.85, "left_arm_4": 0.0, "left_arm_5": 0.90, "left_arm_6": 0.0,
    },
    "right": {
        "right_arm_0": 0.15, "right_arm_1": -0.95, "right_arm_2": -0.20,
        "right_arm_3": -1.85, "right_arm_4": 0.0, "right_arm_5": 0.90, "right_arm_6": 0.0,
    },
}

# Motion velocity / acceleration profiles (rad/s, rad/s^2, m/s)
# High-speed unloaded transit (ARM_V=4.5), fast zero-slip 120N u=2.2 carry (LOAD_V=2.55), controlled insertion (INSERT_V=0.72)
ARM_V = float(os.environ.get("FAST_ASM_ARM_V", "4.5"))
ARM_A = float(os.environ.get("FAST_ASM_ARM_A", "14.0"))
LOAD_V = float(os.environ.get("FAST_ASM_LOAD_V", "2.55"))
LOAD_A = float(os.environ.get("FAST_ASM_LOAD_A", "6.8"))
TORSO_V = float(os.environ.get("FAST_ASM_TORSO_V", "1.8"))
TORSO_A = float(os.environ.get("FAST_ASM_TORSO_A", "5.0"))
INSERT_V = 0.72
INSERT_A = 2.4
FINGER_V = 0.26

# Default mission budget (seconds wall clock; 120s official live demo)
DEFAULT_WALL_BUDGET_S = 118.0
MIN_TIME_FOR_PAIR_S = 14.0
MIN_TIME_FOR_FLIP_S = 9.0
