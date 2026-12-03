#!/usr/bin/env python3
"""Offline-only pose audit. This module is never imported by the robot policy.

Join estimates to interpolated evaluator poses in simulation time, retaining
label-blind nearest-part association and explicit yaw/axis errors. True encoder
bias is used only here to separate arm calibration from actual in-hand slip.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation, Slerp
from pose_metrics import pose_errors as errors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from fast_assembly.kinematics import tcp_pose
from fast_assembly.grasp_library import contact_quality
from mating import peg_target_pose


def pose(value):
    T = np.eye(4)
    T[:3, 3] = value['pos']
    q = value['quat_wxyz']
    T[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    return T


def analyze(run):
    truth = json.loads((run / 'truth.json').read_text())
    samples = [json.loads(x) for x in (run / 'pose_gt.jsonl').read_text().splitlines()]
    events = [json.loads(x) for x in (run / 'policy_events.jsonl').read_text().splitlines()]
    times = np.array([x['sim_s'] for x in samples])

    def at(t):
        j = min(int(np.searchsorted(times, t)), len(times)-1)
        i = max(0, j-1)
        f = float(np.clip((t-times[i])/max(times[j]-times[i], 1e-9), 0, 1))
        out = {}
        for name in samples[i]['parts']:
            a, b = pose(samples[i]['parts'][name]), pose(samples[j]['parts'][name])
            T = a.copy()
            T[:3, 3] = a[:3, 3]*(1-f) + b[:3, 3]*f
            T[:3, :3] = Slerp([0., 1.], Rotation.from_matrix([a[:3, :3], b[:3, :3]]))([f])[0].as_matrix()
            out[name] = T
        return out, float(min(abs(times[i]-t), abs(times[j]-t)))

    records, held, closed = [], {}, {}
    for e in events:
        parts, dt = at(e['sim_s'])
        base = dict(event=e['event'], sim_s=e['sim_s'], wall_s=e['wall_s'], sample_distance_s=dt,
                    phase=e.get('phase', ''), flip=bool(e.get('flip')))
        if e['event'] == 'scan':
            for role in ('peg', 'socket'):
                detections = [d for d in e['detections'] if d['role'] == role]
                names = [n for n in parts if n.endswith('_'+role)]
                if not detections:
                    continue
                cost = np.array([[np.linalg.norm(np.array(d['T'])[:3, 3]-parts[n][:3, 3]) for n in names] for d in detections])
                rows, cols = linear_sum_assignment(cost)
                for i, j in zip(rows, cols):
                    d, n = detections[i], names[j]
                    records.append(dict(base, part=n, detected_label=d['label'], detected_state=d['state'],
                                        label_correct=d['label']==n.rsplit('_', 1)[0],
                                        **errors(d['T'], parts[n], n.rsplit('_', 1)[0])))
            continue
        if e['event'] == 'pick_plan':
            role = 'peg' if e['side'] == 'right' else 'socket'
            n = min((n for n in parts if n.endswith('_'+role)),
                    key=lambda n: np.linalg.norm(parts[n][:3, 3]-np.array(e['T_part'])[:3, 3]))
            held[e['side']] = n
            err = errors(e['T_part'], parts[n], n.rsplit('_', 1)[0])
            records.append(dict(base, part=n, association_confident=err['position_mm'] < 50, **err))
        elif e['event'] in ('pick_closed', 'pick_lifted') and e['side'] in held:
            n, side = held[e['side']], e['side']
            real_tcp = tcp_pose(side, e['q'], truth['bias'])
            local = np.linalg.inv(real_tcp) @ parts[n]
            prediction = np.array(e['T_part']) if 'T_part' in e else np.array(e['T_tcp']) @ np.array(e['T_tcp_part'])
            row = dict(base, part=n, gap_mm=e['gap']*1000, **errors(prediction, parts[n], n.rsplit('_', 1)[0]),
                       tcp_error=errors(e['T_tcp'], real_tcp), true_T_tcp_part=local.tolist())
            if side == 'right':
                row['contact'] = contact_quality(local)
            if e['event'] == 'pick_closed':
                closed[side] = local
            elif side in closed:
                row['slip_since_close'] = errors(closed[side], local)
            records.append(row)
        elif e['event'] in ('insert_start', 'insert_hover'):
            name = e['shape']+'_peg'
            prediction = np.array(e['T_tcp']) @ np.array(e['T_tcp_part'])
            records.append(dict(base, part=name, **errors(prediction, parts[name], e['shape']),
                                socket_error=errors(e['T_socket'], parts[e['shape']+'_socket'], e['shape'])))
        elif e['event'] == 'pad_pose':
            names = [n for n in parts if n.endswith('_'+e['role'])]
            if e.get('shape'):
                names = [e['shape']+'_'+e['role']]
            name = min(names, key=lambda n: np.linalg.norm(parts[n][:3,3]-np.array(e['T_part'])[:3,3]))
            records.append(dict(base, part=name, rest=e['rest'],
                                **errors(e['T_part'], parts[name], name.rsplit('_', 1)[0])))
    deadline_mating = {}
    if 'parts_deadline' in truth:
        for shape, official in truth['pair_scores_deadline'].items():
            socket = pose(truth['parts_deadline'][shape+'_socket'])
            peg = pose(truth['parts_deadline'][shape+'_peg'])
            nominal = peg_target_pose(socket, shape)
            deadline_mating[shape] = dict(errors(peg, nominal, shape), official_success=official['success'])
    result = dict(seed=truth['seed'], score=truth['score'], score_deadline=truth.get('score_deadline'),
                  deadline_mating=deadline_mating,
                  rotation_metric_notes={
                      'rotation_deg': 'Full CAD-body rotation; retained for grasp and slip diagnosis.',
                      'interface_rotation_deg': 'Minimum over CAD mating twists; round continuous, square90deg.',
                      'axis_deg': 'Directed insertion-axis error; tilt and upside-down poses remain errors.',
                  }, events=records)
    (run / 'gt_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(f"{run.name}: {truth['score']}/5")
    for r in records:
        if r['event'] == 'scan':
            continue
        extra = f" body_rot={r['rotation_deg']:.1f}deg interface_rot={r['interface_rotation_deg']:.1f}deg"
        if 'contact' in r:
            c = r['contact']
            extra += f" pad={c['area_mm2']:.0f}mm2 face={c['face_angle_deg']:.1f}deg"
        if 'slip_since_close' in r:
            s = r['slip_since_close']
            extra += f" slip={s['position_mm']:.1f}mm/{s['axis_deg']:.1f}deg"
        print(f"  {r['wall_s']:5.1f}s {r['event']:13s} {r['part']:14s} pose={r['position_mm']:5.1f}mm axis={r['axis_deg']:5.1f}deg{extra}")
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    for run in parser.parse_args().runs:
        analyze(run)
