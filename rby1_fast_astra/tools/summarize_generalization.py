#!/usr/bin/env python3
"""Offline coverage diagnostics grouped by scene conditions, never policy input.

Groups overlap. These descriptive, post-hoc strata are not new acceptance
thresholds and do not turn development results into independent validation.
"""
import argparse
from collections import Counter
import json
from math import hypot
from pathlib import Path
import statistics


def orientation(part):
    w, x, y, z = part['quat_wxyz']
    norm2 = w*w+x*x+y*y+z*z
    axis_z = 1-2*(x*x+y*y)/norm2
    if axis_z >= .9:
        return 'up'
    if axis_z <= -.9:
        return 'down'
    if abs(axis_z) <= .25:
        return 'side'
    return 'lean'


def metrics(rows):
    scores = [r['score'] for r in rows]
    count = len(scores)
    return dict(seeds=count, successful_pairs=sum(scores), possible_pairs=5*count,
                mean_pairs=statistics.mean(scores) if count else None,
                zero_pair_runs=scores.count(0), all_five_runs=scores.count(5))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('summary', type=Path)
    ap.add_argument('--development-seeds', nargs='+', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    aggregate = json.loads(args.summary.read_text())
    if not aggregate['complete']:
        ap.error('aggregate must be complete')
    development = set(args.development_seeds)
    rows = []
    for row in aggregate['rows']:
        truth = json.loads((root/row['run']/'truth.json').read_text())
        parts = truth['parts_initial']
        states = {name: orientation(part) for name, part in parts.items()}
        up_sockets = sum(n.endswith('_socket') and s == 'up' for n, s in states.items())
        ready_pegs = sum(n.endswith('_peg') and s in ('side', 'down') for n, s in states.items())
        distances = []
        for role in ('socket', 'peg'):
            poses = [p['pos'] for n, p in parts.items() if n.endswith('_'+role)]
            distances.extend(hypot(a[0]-b[0], a[1]-b[1])
                             for i, a in enumerate(poses) for b in poses[i+1:])
        nearest = min(distances)
        rows.append(dict(seed=row['seed'], score=row['score_deadline'],
                         split='development' if row['seed'] in development else 'unseen_at_run',
                         initially_up_sockets=up_sockets, initially_side_or_down_pegs=ready_pegs,
                         nearest_same_role_centres_mm=nearest*1000,
                         orientation_counts=dict(Counter(states.values())),
                         groups=[f'up_sockets_{up_sockets}',
                                 'same_role_centres_lt_100mm' if nearest < .100 else 'same_role_centres_ge_100mm']))
    groups = sorted({g for row in rows for g in row['groups']})
    result = dict(source=str(args.summary), policy_sha256=aggregate['policy_sha256'],
                  notes=['GT is used offline for scene labels only.',
                         'Distance is centre-to-centre, not mesh clearance or measured occlusion.',
                         'Groups overlap and are descriptive; low-count groups do not establish generality.',
                         'Unseen means unused when these runs were first evaluated; all are now observed.'],
                  overall=metrics(rows),
                  splits={s: metrics([r for r in rows if r['split']==s])
                          for s in ('development', 'unseen_at_run')},
                  groups={g: metrics([r for r in rows if g in r['groups']]) for g in groups}, rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','notes')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
