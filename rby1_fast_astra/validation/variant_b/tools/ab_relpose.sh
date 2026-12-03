#!/usr/bin/env bash
# Sequential A/B: FA_RELPOSE=0 (fast_assembly ICP) vs 1 (constrained relative-pose ICP), 120 s official budget.
cd "$(dirname "$0")/.."
TAG=${TAG:-ab1}; SECS=${SECS:-120}
for seed in ${SEEDS:-5 1 2}; do
  for rp in 0 1; do
    out=runs/${TAG}_s${seed}_rp${rp}
    FA_RELPOSE=$rp bash tools/run_demo.sh --seed $seed --seconds $SECS --out $out > ${out}_console.log 2>&1
    echo "$(date +%T) seed=$seed relpose=$rp $(grep -E '^SCORE' ${out}_console.log | cut -c1-40)"
  done
done
