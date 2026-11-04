#!/usr/bin/env bash
# Phase 1 LSTM-tuned sweep on ff_tv_po, seed 42:
# hidden {64,128} x seq_len {16,64} x n_epochs {1,4}, lr 3e-4; 8 runs in parallel.
# Optional: EVAL_EVERY (default 25000) — TrackVel evals cost 20 eps x 1000 steps each.
# Usage: bash scripts/phase1_sweep_lstm.sh STEPS
set -euo pipefail
STEPS=${1:?usage: phase1_sweep_lstm.sh STEPS}
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export PY STEPS EVAL_EVERY
for H in 64 128; do for S in 16 64; do for E in 1 4; do echo "$H $S $E"; done; done; done |
  xargs -P 8 -L 1 bash -c '
    OUT=results/phase1/sweep_lstm/h$0_s$1_e$2; mkdir -p "$OUT"
    "$PY" run_comparison.py --agents ppo_lstm --envs ff_tv_po --steps "$STEPS" --seed 42 \
      --results-dir "$OUT" --no-ctm-analysis --quiet --device cpu --eval-every "${EVAL_EVERY:-25000}" \
      --lstm-hidden $0 --lstm-seq-len $1 --lstm-n-epochs $2 --lstm-lr 3e-4 > "$OUT/train.log" 2>&1'
