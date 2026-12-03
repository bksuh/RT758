#!/usr/bin/env python3
"""Run independent wall-time-limited seeds sequentially on the shared GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', nargs='+', type=int, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--seconds', type=float, default=120.)
    ap.add_argument('--policy-root', type=Path, default=root)
    ap.add_argument('--audit-gt', action='store_true')
    args = ap.parse_args()
    if Path(args.tag).name != args.tag or args.seconds <= 0:
        ap.error('tag must be a simple directory prefix; seconds must be positive')
    policy = args.policy_root.resolve()
    h = hashlib.sha256()
    for p in sorted((policy/'sim').rglob('*.py')):
        h.update(str(p.relative_to(policy)).encode()); h.update(p.read_bytes())
    results = []
    for seed in args.seeds:
        out = root/'runs'/f'{args.tag}_s{seed}'
        if out.exists():
            raise FileExistsError(f'Refusing to overwrite {out}; choose a new --tag')
        out.parent.mkdir(parents=True, exist_ok=True)
        command = ['bash', str(policy/'tools/run_demo.sh'), '--seed', str(seed), '--seconds', str(args.seconds),
                   '--no-video', '--out', str(out)]
        if args.audit_gt:
            command.append('--audit-gt')
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        env.setdefault('FA_RELPOSE', '0')
        with open(str(out)+'_console.log', 'w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        row = dict(seed=seed, exit_code=result.returncode, code_sha256=h.hexdigest(), policy_root=str(policy),
                   wall_limit_s=args.seconds, audit_gt=args.audit_gt)
        if result.returncode == 0 and (out/'truth.json').exists():
            truth = json.loads((out/'truth.json').read_text())
            row.update({k: truth.get(k) for k in ('score', 'score_deadline', 'control_wall_s', 'wall_s', 'sim_s', 'rtf')})
        results.append(row)
        (root/'runs'/f'{args.tag}_summary.json').write_text(json.dumps(results, indent=2)+'\n')
        print(json.dumps(row), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
