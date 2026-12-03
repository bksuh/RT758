#!/usr/bin/env python3
"""Replay saved RGB/encoder frames to compare CPU thread settings, without GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sim'))
from fast_assembly.calibration import CalibSample
from fast_assembly.perception import scan_scene
from fast_assembly.config import SHAPES


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    first = json.loads((args.run/'pose_gt.jsonl').read_text().splitlines()[0])
    scan = next(json.loads(x) for x in (args.run/'policy_events.jsonl').read_text().splitlines()
                if json.loads(x)['event'] == 'scan')
    # Only recorded encoder readings and policy-estimated bias are replayed.
    # Ground-truth part positions/bias are not used by either path.
    rgb = {p.stem[6:]: np.asarray(Image.open(p).convert('RGB')) for p in args.run.glob('start_*.png')}
    Ks = {}
    for cam in rgb:
        focal = 13. if cam.startswith('head') else 10.
        Ks[cam] = np.array([[640*focal/20.96, 0, 320], [0, 480*focal/15.72, 240], [0, 0, 1.]])
    obs = {'q': first['q'], 'time': first['sim_s'], 'rgb': rgb, 'K': Ks}
    results = []
    reference = None
    for threads in (1, 2, 24):
        cv2.setNumThreads(threads)
        for parallel in (False, True):
            os.environ['ASTRA_PARALLEL_SCAN'] = str(int(parallel))
            dt = []
            for repeat in range(4):
                t = time.perf_counter()
                scene = scan_scene(obs, scan['bias'], {}, None, list(SHAPES))
                dt.append(time.perf_counter()-t)
                signature = [(side, d['state'], d['T'].tolist()) for side in ('left','right') for d in scene[side]]
                if reference is None: reference = signature
                assert len(signature) == len(reference)
                for a, b in zip(signature, reference):
                    assert a[:2] == b[:2]
                    np.testing.assert_allclose(a[2], b[2], atol=1e-9)
            row = {'kind':'scan', 'opencv_threads':threads, 'parallel':parallel,
                   'median_ms':float(np.median(dt[1:])*1000), 'detections':len(signature)}
            results.append(row); print(json.dumps(row), flush=True)
        # Detector instance ownership is per worker, with stable input order.
        with ThreadPoolExecutor(max_workers=2) as pool:
            for parallel in (False, True):
                dt=[]
                for repeat in range(8):
                    t=time.perf_counter()
                    cams=sorted(rgb)
                    if parallel:
                        samples=list(pool.map(lambda k: CalibSample.from_obs(k, obs), cams))
                    else:
                        samples=[CalibSample.from_obs(k, obs) for k in cams]
                    dt.append(time.perf_counter()-t)
                row={'kind':'aruco','opencv_threads':threads,'parallel':parallel,
                     'median_ms':float(np.median(dt[1:])*1000),'corners':sum(len(s.marker_uv) for s in samples)}
                results.append(row); print(json.dumps(row), flush=True)
    args.out.write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
