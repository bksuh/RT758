#!/usr/bin/env python3
"""Compare complete, matched-seed aggregates without mixing different seed sets."""
import argparse
import json
from pathlib import Path
import statistics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('before', type=Path)
    ap.add_argument('after', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    before, after = (json.loads(p.read_text()) for p in (args.before, args.after))
    if not before['complete'] or not after['complete']:
        ap.error('both seed sets must be complete')
    if set(before['requested_seeds']) != set(after['requested_seeds']):
        ap.error('seed sets must match exactly')
    if before['wall_limit_s'] != after['wall_limit_s']:
        ap.error('time limits must match')
    old = {r['seed']: r for r in before['rows']}
    new = {r['seed']: r for r in after['rows']}
    rows = []
    for seed in before['requested_seeds']:
        a, b = old[seed], new[seed]
        common = sorted(set(a['completion_log_wall_s']) & set(b['completion_log_wall_s']))
        rows.append({'seed': seed, 'before': a['score_deadline'], 'after': b['score_deadline'],
                     'delta_pairs': b['score_deadline']-a['score_deadline'],
                     'before_shapes': a['successful_shapes'], 'after_shapes': b['successful_shapes'],
                     'common_shape_completion_delta_s': {
                         s: b['completion_log_wall_s'][s]-a['completion_log_wall_s'][s] for s in common},
                     'before_rtf': a['rtf'], 'after_rtf': b['rtf']})
    deltas = [r['delta_pairs'] for r in rows]
    result = {'before_source': str(args.before), 'after_source': str(args.after),
              'before_policy_sha256': before['policy_sha256'],
              'after_policy_sha256': after['policy_sha256'],
              'seed_count': len(rows), 'wall_limit_s': before['wall_limit_s'],
              'successful_pairs': {'before': before['successful_pairs'], 'after': after['successful_pairs']},
              'possible_pairs': len(rows)*5, 'mean_delta_pairs': statistics.mean(deltas),
              'seed_comparison': {'improved': sum(d>0 for d in deltas),
                                  'tied': deltas.count(0), 'regressed': sum(d<0 for d in deltas)},
              'median_rtf': {'before': before['median_rtf'], 'after': after['median_rtf']},
              'rows': rows,
              'limitations': ['One run per seed and policy; contact and wall-time variation remain.',
                              'Completion times refer to delivery logs only for GT-successful shapes at deadline.',
                              'Timing differences include changed action sequences, not just thread speed.']}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
