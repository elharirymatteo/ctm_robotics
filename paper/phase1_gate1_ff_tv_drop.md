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
| ppo_ctm | 3 | 153.8 ± 18.2 | 0.021 | 0.046 | 0.024 | 0.021 | 0.024 | 0.305 | 0.181 | 0.441 | fail | 5134 | 0.049 |
| ppo_ctm_nosync | 3 | 178.1 ± 16.6 | 0.057 | 0.040 | 0.059 | 0.057 | 0.059 | 0.305 | 0.344 | 0.623 | — | 5134 | 0.060 |
| ppo_ctm_gated | 3 | 181.6 ± 9.5 | 0.080 | 0.038 | 0.084 | 0.080 | 0.084 | 0.305 | 0.354 | 0.313 | fail | 5134 | 0.076 |

Control (ppo_lstm h_t, best ckpt): PCA-16 ΔR² = 0.071, R²_vis = 0.469, pR² = 0.146; random-16 ΔR² = 0.078, pR² = 0.149

## Missing runs

None.
