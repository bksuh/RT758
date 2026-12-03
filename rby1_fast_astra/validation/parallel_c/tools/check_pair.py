"""Official RT758 ground-truth pair scorer (identical thresholds to competition check_pair.py)."""
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation

SHAPES = ("d_flat", "dual", "keyed", "round", "square")


def score_truth(truth_dict):
    parts = truth_dict["parts_final"]
    results = {}
    ok_count = 0
    for shape in SHAPES:
        vs = parts[shape + "_socket"]
        vp = parts[shape + "_peg"]
        ps = np.asarray(vs["pos"], dtype=np.float64)
        ws, xs, ys, zs = vs["quat_wxyz"]
        Rs = Rotation.from_quat([xs, ys, zs, ws]).as_matrix()
        pp = np.asarray(vp["pos"], dtype=np.float64)
        wp, xp, yp, zp = vp["quat_wxyz"]
        Rp = Rotation.from_quat([xp, yp, zp, wp]).as_matrix()

        top = ps + Rs[:, 2] * (0.039 + 0.021)
        axis_err = float(np.degrees(np.arccos(np.clip(-(Rp[:, 2] @ Rs[:, 2]), -1.0, 1.0))))
        lateral = float(np.linalg.norm((pp - top) - Rs[:, 2] * ((pp - top) @ Rs[:, 2])) * 1e3)
        gap = float(((pp - top) @ Rs[:, 2]) * 1e3)
        in_bin = bool(all(0.601 < c[0] < 0.809 and -0.174 < c[1] < 0.174 and c[2] < 0.90 for c in (ps, pp)))
        assembled = bool(axis_err < 5.0 and lateral < 8.0 and gap < 3.0)
        success = bool(in_bin and assembled)
        if success:
            ok_count += 1
        results[shape] = {
            "axis_err_deg": round(axis_err, 2),
            "lateral_mm": round(lateral, 2),
            "gap_mm": round(gap, 2),
            "in_bin": in_bin,
            "assembled": assembled,
            "success": success,
            "socket_xyz": np.round(ps, 4).tolist(),
            "peg_xyz": np.round(pp, 4).tolist(),
        }
    return ok_count, results


if __name__ == "__main__":
    truth = json.loads(open(sys.argv[1]).read())
    ok, res = score_truth(truth)
    for sh, r in res.items():
        print(
            f"  {sh:7s}: axis={r['axis_err_deg']:5.1f}deg lat={r['lateral_mm']:5.1f}mm "
            f"gap={r['gap_mm']:5.1f}mm in_bin={str(r['in_bin']):5s} ASSEMBLED={str(r['assembled']):5s} SUCCESS={r['success']}"
        )
    print(f"SCORE {ok}/5 pairs assembled in the bin")
