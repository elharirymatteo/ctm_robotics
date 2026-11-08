#!/usr/bin/env bash
# Rerun of the three Phase 1 CTM arms with the scaled init (diagnostic 2026-11-08: default init
# gives NLM grad norm ~100x backbone/heads under post_norm, input-independent sync without it).
# Same protocol as phase1_matrix.sh for CTM arms (cpu, 4 envs, --ctm-n-steps 100, eval every 100k).
# Variant A: post_norm on (Gate 1 architecture) -> results/phase1/TASK/<arm>_scaled/sSEED
# Variant B: post_norm off (Sokoban-Lite recipe) -> results/phase1/TASK/<arm>_scaled_nopn/sSEED
# Usage: bash scripts/phase1_ctm_rerun.sh TASK STEPS
set -euo pipefail
TASK=${1:?usage: phase1_ctm_rerun.sh TASK STEPS}
STEPS=${2:?usage: phase1_ctm_rerun.sh TASK STEPS}
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export PY TASK STEPS EVAL_EVERY PYTHONUNBUFFERED=1
{ for A in ppo_ctm ppo_ctm_nosync ppo_ctm_gated; do for SEED in 42 123 456; do
    echo "$A $SEED ${A}_scaled"
    echo "$A $SEED ${A}_scaled_nopn --ctm-no-post-norm"
  done; done; } |
  xargs -P 18 -L 1 bash -c '
    OUT=results/phase1/$TASK/$2/s$1; mkdir -p "$OUT"
    nice -n "${NICE:-5}" "$PY" run_comparison.py --agents $0 --envs "$TASK" --steps "$STEPS" --seed $1 \
      --results-dir "$OUT" --no-ctm-analysis --device cpu --eval-every "${EVAL_EVERY:-100000}" \
      --ctm-n-steps 100 --ctm-init scaled "${@:3}" > "$OUT/train.log" 2>&1'
