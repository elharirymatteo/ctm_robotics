#!/usr/bin/env bash
# Extra seeds for the CleanRL-trainer FreeFlyer arms of paper/phase1_ctm_rerun_2026-11-08.md §3.
# Args copied from the s42 runs' train.log headers (results/phase1/ff_tv_drop/cleanrl{,2}/<arm>/s42).
# cleanrl/  = 4x4 recipe (num_minibatches 4, update_epochs 4), 3M, threads 1
# cleanrl2/ = 2x2 recipe, 1.5M (CTM 4x4 arms on GPU, 1.5M)
# Usage: [SEEDS="123 456"] [PAR=10] [NICE=10] [SKIP_GPU=1] bash scripts/cleanrl_ff_seeds.sh
# Runs whose train.log already has a DONE line are skipped (safe to relaunch).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SEEDS=${SEEDS:-"123 456"}
R=results/phase1/ff_tv_drop
export PY R PYTHONUNBUFFERED=1
M22="--num_minibatches 2 --update_epochs 2 --total_steps 1500000"
{
  # long poles first (GPU 4x4 CTM, ~11 h each alone; SKIP_GPU=1 defers them when CPU is contended)
  [ "${SKIP_GPU:-0}" = 1 ] || for S in $SEEDS; do
    echo "$S cleanrl2/ctm_scaled_tb1_4x4_gpu ctm --tbptt 1 --ctm_init scaled --device cuda --total_steps 1500000"
    echo "$S cleanrl2/ctm_def_tb1_4x4_gpu ctm --tbptt 1 --ctm_init default --device cuda --total_steps 1500000"
  done
  for S in $SEEDS; do
    echo "$S cleanrl2/mlp mlp $M22"
    echo "$S cleanrl2/mlp_3M mlp --num_minibatches 2 --update_epochs 2 --total_steps 3000000"
    echo "$S cleanrl2/lstm_tb16 lstm --tbptt 16 $M22"
    echo "$S cleanrl2/lstm_tb16_3M lstm --tbptt 16 --num_minibatches 2 --update_epochs 2 --total_steps 3000000"
    echo "$S cleanrl/mlp mlp --threads 1 --total_steps 3000000"
    echo "$S cleanrl/lstm lstm --threads 1 --tbptt 16 --total_steps 3000000"
    echo "$S cleanrl2/ctm_scaled_tb1 ctm --tbptt 1 --ctm_init scaled $M22"
    echo "$S cleanrl2/ctm_def_tb1 ctm --tbptt 1 --ctm_init default $M22"
    echo "$S cleanrl2/ctm_nosync_scaled_tb1 ctm_nosync --tbptt 1 --ctm_init scaled $M22"
    echo "$S cleanrl2/ctm_gated_scaled_tb1 ctm_gated --tbptt 1 --ctm_init scaled $M22"
    echo "$S cleanrl2/ctm_scaled_tb1_mlpcritic ctm --tbptt 1 --ctm_init scaled --critic mlp $M22"
  done
} | xargs -P "${PAR:-10}" -L 1 bash -c '
  OUT=$R/$1/s$0; mkdir -p "$OUT"
  grep -q "^DONE" "$OUT/train.log" 2>/dev/null && exit 0
  nice -n "${NICE:-10}" "$PY" scripts/cleanrl_ppo_ff.py --task ff_tv_drop --kind "$2" --seed "$0" --out "$OUT" "${@:3}" > "$OUT/launch.log" 2>&1'
