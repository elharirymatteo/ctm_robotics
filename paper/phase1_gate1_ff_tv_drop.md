Means over {vx_b, vy_b, omega}. pR² = ΔR² / (1 − R²_vis). Gate 1 uses matched pR² vs the matched ppo_lstm PCA-16 control. All columns except 'pR² all steps' use masked steps only (velocity not shown).

| arm | n_seeds | return (mean ± std) | ΔR² ridge | R²_vis | pR² | ΔR² matched | pR² matched | ctrl pR² matched | MLP-probe R² | sign-cons. δ=+1 | Gate 1 | n_masked | pR² all steps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ppo_mlp | 3 | 729.4 ± 17.5 | — | — | — | — | — | — | — | — | — | — | — |
| ppo_lstm | 3 | 672.6 ± 9.0 | 0.151 | 0.469 | 0.295 | — | — | — | 0.889 | 0.696 | — | 5134 | 0.307 |
| ppo_lstm_lin16 | 3 | 650.8 ± 27.4 | 0.069 | 0.449 | 0.141 | 0.069 | 0.141 | 0.137 | 0.858 | 0.537 | — | 5134 | 0.128 |
| ppo_lstm_sync | 3 | 633.4 ± 11.7 | 0.050 | 0.443 | 0.092 | 0.050 | 0.092 | 0.136 | 0.781 | 0.477 | fail | 5134 | 0.079 |
| ppo_lstm_sync_w1 | 3 | 668.8 ± 13.4 | 0.028 | 0.467 | 0.061 | 0.028 | 0.061 | 0.102 | 0.774 | 0.495 | fail | 5134 | 0.053 |
| ppo_lstm_sync_w4 | 3 | 634.8 ± 8.9 | 0.043 | 0.450 | 0.080 | 0.043 | 0.080 | 0.120 | 0.768 | 0.529 | fail | 5134 | 0.075 |
| ppo_lstm_sync_hard | 3 | 199.7 ± 24.0 | 0.125 | 0.071 | 0.136 | 0.125 | 0.136 | 0.261 | 0.647 | 0.726 | fail | 5134 | 0.165 |
| ppo_ctm (superseded¹) | 3 | 153.8 ± 18.2 | 0.021 | 0.046 | 0.024 | 0.021 | 0.024 | 0.305 | 0.181 | 0.441 | fail | 5134 | 0.049 |
| ppo_ctm_nosync (superseded¹) | 3 | 178.1 ± 16.6 | 0.057 | 0.040 | 0.059 | 0.057 | 0.059 | 0.305 | 0.344 | 0.623 | — | 5134 | 0.060 |
| ppo_ctm_gated (superseded¹) | 3 | 181.6 ± 9.5 | 0.080 | 0.038 | 0.084 | 0.080 | 0.084 | 0.305 | 0.354 | 0.313 | fail | 5134 | 0.076 |
| ppo_mlp, CleanRL 4×4 3M² | 3 | 562.7 ± 3.3 | — | — | — | — | — | — | — | — | — | — | — |
| ppo_lstm, CleanRL 4×4 3M² | 3 | 687.6 ± 54.3 | 0.080 | 0.562 | 0.215 | — | — | — | 0.846 | 0.868 | — | 5134 | 0.373 |
| ppo_ctm, CleanRL 4×4 3M, scaled init² | 3 | 371.2 ± 30.3 | 0.065 | 0.362 | 0.095 | 0.065 | 0.095 | 0.261 | 0.562 | 0.794 | fail | 5134 | 0.128 |
| ppo_ctm, CleanRL 4×4 3M, default init² | 3 | 407.2 ± 78.7 | 0.121 | 0.303 | 0.161 | 0.121 | 0.161 | 0.250 | 0.715 | 0.551 | fail | 5134 | 0.177 |

Control (ppo_lstm h_t, best ckpt): PCA-16 ΔR² = 0.071, R²_vis = 0.469, pR² = 0.146; random-16 ΔR² = 0.078, pR² = 0.149

Control for the CleanRL rows² (ppo_lstm CleanRL h_t, best ckpt): PCA-16 ΔR² = 0.050, R²_vis = 0.562, pR² = 0.138; random-16 ΔR² = 0.046, pR² = 0.127. Return-matched ppo_lstm checkpoints (returns 330–520): h_t pR² 0.37–0.43, PCA-16 pR² 0.24–0.31.

¹ **Superseded (2026-11-11).** The three CTM rows were produced by policies that never learned the task (return 154–182 vs no-op 227) because of the home-grown trainer's CTM-only update path, not because of the architecture: under a CleanRL-style PPO the same CTM policies reach 257–293 at the 2×2 recipe (on par with the same-recipe LSTM, 280 ± 13) and 328–335 at 1.5M on the 4×4 recipe, 3 seeds each. Their return, ΔR²/pR², MLP-probe and sign-consistency values above describe untrained networks and must not be read as a result about CTM readability. See `paper/phase1_ctm_rerun_2026-11-08.md`. The LSTM-family rows are unaffected (they used the batched LSTM update path).

² **CleanRL rows (2026-11-13).** Same protocol, policies trained by `scripts/cleanrl_ppo_ff.py` (CleanRL `ppo_atari_lstm` layout, 4 epochs × 4 minibatches, 3M steps, TBPTT 1 for CTM, 16 for LSTM; seeds 42/123/456), matched checkpoints drawn from every eval checkpoint (`evals.pt`) of the arm and of `cleanrl/lstm_ck`; matched returns CTM / LSTM per seed 359/371, 342/330, 413/436 (scaled) and 340/344, 364/357, 518/515 (default). These are the valid CTM rows: CTM learns the task (371–407 vs no-op 227) but reaches only 0.54–0.59× the LSTM return, and its 16-d synchrony state is less linearly readable than a PCA-16 of the return-matched LSTM h_t (0.095 / 0.161 vs 0.261 / 0.250) and less nonlinearly readable (MLP probe 0.56 / 0.72 vs 0.85). Gate 1 fails on both criteria. Note the two trainers' LSTM controls differ (h_t pR² 0.295 vs 0.215; R²_vis 0.469 vs 0.562): the CleanRL LSTM is the stronger policy, and a stronger policy leaves less velocity for h_t to add over the position-only observation. Outputs: `results/phase1/ff_tv_drop/cleanrl2/gate1_4x4_scaled/`, `gate1_4x4_def/`; light-recipe (2×2, 1.5M) CTM rows in `paper/phase1_ctm_rerun_2026-11-08.md` §5.

## Missing runs

None.
