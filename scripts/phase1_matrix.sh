#!/usr/bin/env bash
# Phase 1 matrix: 7 arms x seeds {42,123,456} on TASK, 8 runs in parallel.
# LSTM arms use the best sweep config from env vars LSTM_H, LSTM_SEQ, LSTM_EPOCHS.
# Optional: EVAL_EVERY (default 25000) — TrackVel evals cost 20 eps x 1000 steps each.
# CTM arms use the established CTM config (n_steps 100).
# Usage: LSTM_H=.. LSTM_SEQ=.. LSTM_EPOCHS=.. bash scripts/phase1_matrix.sh TASK STEPS
set -euo pipefail
TASK=${1:?usage: phase1_matrix.sh TASK STEPS}
STEPS=${2:?usage: phase1_matrix.sh TASK STEPS}
: "${LSTM_H:?set LSTM_H}" "${LSTM_SEQ:?set LSTM_SEQ}" "${LSTM_EPOCHS:?set LSTM_EPOCHS}"
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export PY TASK STEPS LSTM_H LSTM_SEQ LSTM_EPOCHS EVAL_EVERY
ARMS="ppo_mlp ppo_lstm ppo_lstm_lin16 ppo_lstm_sync ppo_ctm ppo_ctm_nosync ppo_ctm_gated"
for A in $ARMS; do for SEED in 42 123 456; do echo "$A $SEED"; done; done |
  xargs -P 8 -L 1 bash -c '
    OUT=results/phase1/$TASK/$0/s$1; mkdir -p "$OUT"
    "$PY" run_comparison.py --agents $0 --envs "$TASK" --steps "$STEPS" --seed $1 \
      --results-dir "$OUT" --no-ctm-analysis --quiet --device cpu --eval-every "${EVAL_EVERY:-25000}" \
      --lstm-hidden "$LSTM_H" --lstm-seq-len "$LSTM_SEQ" --lstm-n-epochs "$LSTM_EPOCHS" \
      --ctm-n-steps 100 > "$OUT/train.log" 2>&1'
