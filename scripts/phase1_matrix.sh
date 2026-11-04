#!/usr/bin/env bash
# Phase 1 matrix: 7 arms x seeds {42,123,456} on TASK, 8 runs in parallel.
# LSTM arms use the best sweep config from env vars LSTM_H, LSTM_SEQ, LSTM_EPOCHS plus the
# tuned PPO-LSTM flags (--lstm-head-hidden 64 [ppo_lstm only] --n-envs 16 --lstm-lr 1e-3
# --lstm-ent-coef 0.03); MLP and CTM arms keep the default 4 envs and get no LSTM flags.
# Optional: EVAL_EVERY (default 25000) — TrackVel evals cost 20 eps x 1000 steps each.
# CTM arms use the established CTM config (n_steps 100).
# ppo_lstm_sync also runs with sync window W=1 and W=4 (dirs ppo_lstm_sync_w1/_w4; default W=8).
# Usage: LSTM_H=.. LSTM_SEQ=.. LSTM_EPOCHS=.. bash scripts/phase1_matrix.sh TASK STEPS
# Optional: LSTM_EXTRA — extra flags for all ppo_lstm* arms (e.g. --lstm-skip-to-heads).
set -euo pipefail
TASK=${1:?usage: phase1_matrix.sh TASK STEPS}
STEPS=${2:?usage: phase1_matrix.sh TASK STEPS}
: "${LSTM_H:?set LSTM_H}" "${LSTM_SEQ:?set LSTM_SEQ}" "${LSTM_EPOCHS:?set LSTM_EPOCHS}"
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export PY TASK STEPS EVAL_EVERY
LSTMF="--lstm-hidden $LSTM_H --lstm-seq-len $LSTM_SEQ --lstm-n-epochs $LSTM_EPOCHS"
LSTMF="$LSTMF --lstm-head-hidden 64 --n-envs 16 --lstm-lr 1e-3 --lstm-ent-coef 0.03 ${LSTM_EXTRA:-}"
ARMS="ppo_mlp ppo_lstm ppo_lstm_lin16 ppo_lstm_sync ppo_ctm ppo_ctm_nosync ppo_ctm_gated"
# each line: AGENT SEED OUT_NAME [extra flags]
{ for A in $ARMS; do
    case $A in ppo_lstm*) X=$LSTMF ;; *) X="" ;; esac
    for SEED in 42 123 456; do echo "$A $SEED $A${X:+ $X}"; done; done
  for W in 1 4; do for SEED in 42 123 456; do echo "ppo_lstm_sync $SEED ppo_lstm_sync_w$W --sync-window $W $LSTMF"; done; done; } |
  xargs -P 8 -L 1 bash -c '
    OUT=results/phase1/$TASK/$2/s$1; mkdir -p "$OUT"
    "$PY" run_comparison.py --agents $0 --envs "$TASK" --steps "$STEPS" --seed $1 \
      --results-dir "$OUT" --no-ctm-analysis --quiet --device cpu --eval-every "${EVAL_EVERY:-25000}" \
      --ctm-n-steps 100 "${@:3}" > "$OUT/train.log" 2>&1'
