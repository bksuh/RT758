"""Nominal fixture dimensions and randomized part poses, in the robot base frame (metres)."""
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BLOCKS = Path(__file__).resolve().parent / "blocks"
PARTS = sorted(path.parent.name for path in BLOCKS.glob("*/part.urdf"))
TABLE = .780
# xmin, xmax, ymin, ymax; +X points away from the robot, +Y to its left.
PICKUP = {"peg": (.280, .580, -.370, -.040), "socket": (.280, .580, .040, .370)}
BIN_CENTER = (.705, 0.)
BIN_SIZE = (.220, .360)


@lru_cache(maxsize=None)
def body_corners(name):
    data = (BLOCKS / name / "body.stl").read_bytes()
    count = int.from_bytes(data[80:84], "little")
    faces = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    points = np.frombuffer(data, faces, count, offset=84)["vertices"].reshape(-1, 3)
    return np.array(list(product(*zip(points.min(axis=0), points.max(axis=0)))))


def layout(rng):
    poses = {}
    for role, (xmin, xmax, ymin, ymax) in PICKUP.items():
        # Five parts occupy five different cells of a 2-by-3 grid. Rotation and
        # position are continuous within the available footprint of each cell.
        step = np.array([(xmax-xmin)/2, (ymax-ymin)/3])
        names = [name for name in PARTS if name.endswith("_" + role)]
        for name, cell in zip(names, rng.permutation(6)):
            rest = rng.integers(3)  # upright, inverted, or any of the four sides
            tilt = Rotation.identity()
            if rest == 1:
                tilt = Rotation.from_euler("x", 180, degrees=True)
            elif rest == 2:
                tilt = Rotation.from_euler(rng.choice(["x", "y"]), rng.choice([-90, 90]), degrees=True)
            rotation = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi)) * tilt
            corners = rotation.apply(body_corners(name))
            lo, hi = corners.min(axis=0), corners.max(axis=0)
            cell_min = np.array([xmin, ymin]) + step * [cell//3, cell%3]
            xy = rng.uniform(cell_min-lo[:2]+.001, cell_min+step-hi[:2]-.001)
            poses[name] = ((*xy, TABLE-lo[2]+.001), rotation.as_matrix())
    return poses
