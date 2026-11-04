#!/usr/bin/env bash
# Phase 1 LSTM-tuned sweep on TASK, seed 42:
# hidden {64,128} x seq_len {16,64} x n_epochs {1,4}, with the tuned PPO-LSTM flags
# (--lstm-head-hidden 64 --n-envs 16 --lstm-lr 1e-3 --lstm-ent-coef 0.03); 8 runs in parallel.
# Outputs: results/phase1/sweep_lstm_${TASK#ff_tv_}/h*_s*_e* (e.g. ff_tv_drop -> sweep_lstm_drop).
# Optional: EVAL_EVERY (default 25000) — TrackVel evals cost 20 eps x 1000 steps each.
# Usage: bash scripts/phase1_sweep_lstm.sh TASK STEPS
set -euo pipefail
TASK=${1:?usage: phase1_sweep_lstm.sh TASK STEPS}
STEPS=${2:?usage: phase1_sweep_lstm.sh TASK STEPS}
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
ROOT=results/phase1/sweep_lstm_${TASK#ff_tv_}
export PY TASK STEPS ROOT EVAL_EVERY
for H in 64 128; do for S in 16 64; do for E in 1 4; do echo "$H $S $E"; done; done; done |
  xargs -P 8 -L 1 bash -c '
    OUT=$ROOT/h$0_s$1_e$2; mkdir -p "$OUT"
    "$PY" run_comparison.py --agents ppo_lstm --envs "$TASK" --steps "$STEPS" --seed 42 \
      --results-dir "$OUT" --no-ctm-analysis --quiet --device cpu --eval-every "${EVAL_EVERY:-25000}" \
      --lstm-hidden $0 --lstm-seq-len $1 --lstm-n-epochs $2 \
      --lstm-head-hidden 64 --n-envs 16 --lstm-lr 1e-3 --lstm-ent-coef 0.03 > "$OUT/train.log" 2>&1'
