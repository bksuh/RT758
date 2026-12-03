#!/usr/bin/env python3
"""Aggregate one frozen policy across multiple sequential benchmark batches."""
import argparse
import json
from pathlib import Path
import re
import statistics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tags', nargs='+', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        ap.error('seeds must be unique')
    root = Path(__file__).resolve().parents[1]
    rows = {}
    for tag in args.tags:
        path = root/'runs'/f'{tag}_summary.json'
        if not path.exists(): continue
        try: batch = json.loads(path.read_text())
        except json.JSONDecodeError: continue  # Writer may be between truncation and write.
        for row in batch:
            seed = row['seed']
            if seed not in args.seeds: continue
            if seed in rows: raise ValueError(f'Duplicate seed {seed}')
            if row['exit_code'] != 0: raise RuntimeError(f'{tag} seed{seed}: nonzero exit')
            run = root/'runs'/f'{tag}_s{seed}'
            truth = json.loads((run/'truth.json').read_text())
            if truth['seed'] != seed or truth['score_deadline'] != row['score_deadline']:
                raise ValueError(f'{tag} seed{seed}: summary disagrees with evaluator truth')
            console = Path(str(run)+'_console.log').read_text(errors='replace')
            patterns = {
                'mission_error': r'MISSION ERROR:',
                'policy_timeout': r'policy timed out waiting for reply',
                'grasp_width_rejection': r'failed width check',
                'approach_rejection': r'approach did not settle',
                'pad_observation_rejection': r'no valid part within|peg not ready on staging pad|tumbled asymmetric peg',
                'planning_rejection': r'plan infeasible|plan unavailable|planning blocked|no joint in-bin slot',
                'failed_assembly': r'\] FAILED \w+ via|Pair \w+ attempt failed after motion',
                'parallel_pick_enabled': r'parallel-pick \w+: enabled',
                'parallel_pick_serial_fallback': r'parallel-pick \w+: serial fallback',
            }
            successful = [name for name,p in truth['pair_scores_deadline'].items() if p['success']]
            completed_logs = {shape: float(wall) for wall,shape in
                              re.findall(r'\[\s*([\d.]+)w.*?\] DELIVERED (\w+)', console)}
            rows[seed] = {**row, 'batch': tag, 'run': str(run.relative_to(root)),
                          'successful_shapes': successful,
                          'completion_log_wall_s': {name:t for name,t in completed_logs.items() if name in successful},
                          'delivered_logs_not_successful_at_deadline': sorted(set(completed_logs)-set(successful)),
                          'log_counts': {name:len(re.findall(pattern,console)) for name,pattern in patterns.items()},
                          'loop_timing': truth.get('loop_timing')}
    ordered = [rows[s] for s in args.seeds if s in rows]
    hashes = sorted({r['code_sha256'] for r in ordered})
    limits = sorted({r['wall_limit_s'] for r in ordered})
    if len(hashes) > 1 or len(limits) > 1:
        raise ValueError('Cannot pool different policy hashes or time limits')
    scores = [r['score_deadline'] for r in ordered]
    result = {'complete': len(ordered)==len(args.seeds), 'requested_seeds': args.seeds,
              'completed_seeds': len(ordered), 'pending_seeds': [s for s in args.seeds if s not in rows],
              'policy_sha256': hashes[0] if hashes else None, 'wall_limit_s': limits[0] if limits else None,
              'successful_pairs': sum(scores), 'possible_pairs_completed': len(ordered)*5,
              'mean_pairs_per_seed': statistics.mean(scores) if scores else None,
              'score_histogram': {str(i): scores.count(i) for i in range(6)},
              'seeds_with_any_success': sum(s>0 for s in scores), 'seeds_with_all_five': scores.count(5),
              'median_rtf': statistics.median(r['rtf'] for r in ordered) if ordered else None,
              'batches': {tag: {'completed_seeds': sum(r['batch']==tag for r in ordered),
                                'successful_pairs': sum(r['score_deadline'] for r in ordered if r['batch']==tag)}
                          for tag in args.tags},
              'log_counts': {name:sum(r['log_counts'][name] for r in ordered) for name in patterns} if ordered else {},
              'rows': ordered}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix+'.tmp')
    tmp.write_text(json.dumps(result,indent=2)+'\n'); tmp.replace(args.out)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','requested_seeds')},ensure_ascii=False))


if __name__ == '__main__':
    main()
