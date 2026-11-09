# Phase 1 follow-up: FreeFlyer-TrackVel-Drop CTM arms re-examined (2026-11-08)

Question: is the Gate 1 result "CTM ≈ no-op" (`phase1_gate1_ff_tv_drop.md`: CTM 154–182 vs no-op 227, LSTM 673, MLP 729) a property of the architecture or an artifact of how the CTM arms were trained? Seed 42 only unless stated; returns are the 20-episode sampled-action eval (seeds 9999+ep), as in Gate 1.

## 1. Three confounds found in the Gate 1 CTM arms

1. **Init.** With `use_post_norm=True` (Gate 1 setting) the raw NLM tanh outputs are ~1e-2; the LayerNorm rescales them ~50× and the NLM gradient norm at init is 320 vs 3 (backbone) / 0.8 (actor head), so the global clip (0.5) starves every module but the NLM. Without post_norm the sync representation is input-independent at init (batch-std 3e-5; same defect as on Sokoban-Lite). `init_scheme="scaled"` (orthogonal √2 backbone and synapse, NLM w1 ~ U(−1,1), 3× wider w_out) balances gradient norms in both settings (commit cee5c6e).
2. **PPO config.** CTM arms used lr 5e-4, clip 0.1, vf 0.25, ent 0.1→0.005, n_steps 100, 1 epoch, 4 envs; LSTM arms used lr 1e-3, clip 0.2, vf 0.5, ent 0.03, n_steps 512, 4 epochs, seq 16, 16 envs.
3. **Update rule.** `PPOTrainer` takes a CTM-only path (`CTMActorCritic.ppo_loss_chunked`): one environment trajectory per gradient step, advantages re-normalised per trajectory, chunk 128 regardless of `recurrent_seq_len`, per-group clipping, KL early-stop across environments. LSTM arms use the batched `evaluate_actions` path. Under the LSTM config the CTM path diverges (NaN) inside the first rollout.

## 2. Re-runs under the home-grown trainer (fixing 1 and part of 2) — complete, 3M steps, 3 seeds each

| arm | setting | best eval (mean ± sd) | final eval @3M (mean ± sd) |
|---|---|---|---|
| ppo_ctm | scaled init, post_norm on | 173 ± 20 | 139 ± 6 |
| ppo_ctm | scaled init, post_norm off | 151 ± 8 | 137 ± 15 |
| ppo_ctm_nosync | scaled init, post_norm on | 155 ± 18 | 113 ± 9 |
| ppo_ctm_nosync | scaled init, post_norm off | 177 ± 21 | 160 ± 25 |
| ppo_ctm_gated | scaled init, post_norm on | 156 ± 11 | 123 ± 11 |
| ppo_ctm_gated | scaled init, post_norm off | 143 ± 6 | 125 ± 10 |
| ppo_ctm | scaled init, ent 0.03 const, 16 envs | 124 ± 4 | 101 ± 3 |
| (Gate 1) ppo_ctm / nosync / gated, default init | | — | 154 / 178 / 182 |

Indistinguishable from the Gate 1 curves: every arm stays at the random-policy level (~100–180 < no-op 227) for the full 3M steps. Fixing the init alone (or the entropy/env-count settings) does not change the outcome under this trainer. Dirs `results/phase1/ff_tv_drop/*_scaled*`, `ppo_ctm_scaled_ent03_e16`.

## 3. Re-runs under a proven trainer (fixing 1–3)

`scripts/cleanrl_ppo_ff.py`: CleanRL `ppo_atari_lstm` layout (env-slice minibatches replaying the full rollout, bootstrap of γV on time-limit truncation, reward scale 0.1, clipped value loss), repo policies plugged in unchanged. Recurrent arms use TBPTT (full BPTT through 128 steps × 20 ticks diverges for the scaled-init CTM; TBPTT 16 explodes, gn 3e4–1e5; TBPTT 1 — gradient through the 20 ticks only, the regime the home-grown trainer always used — is stable, gn ≈ 0.5). The 4-epoch × 4-minibatch recipe costs ~25–50 CTM steps/s on this machine, so the CTM comparison uses a lighter 2-epoch × 2-minibatch recipe with matched MLP/LSTM controls.

| run (`results/phase1/ff_tv_drop/`) | recipe | steps | best sampled | final | best greedy |
|---|---|---|---|---|---|
| cleanrl/mlp | 4×4 | 3M | 558 | 545 | 518 |
| cleanrl/lstm (TBPTT 16) | 4×4 | 3M | 613 | 606 | 643 |
| cleanrl2/mlp | 2×2 | 1.5M | 179 | 150 | 286 |
| cleanrl2/mlp_3M | 2×2 | 3M | 297 | 257 | 330 |
| cleanrl2/lstm_tb16 | 2×2 | 1.5M | 289 | 253 | 337 |
| cleanrl2/lstm_tb16_3M | 2×2 | 3M | 321 | 321 | 366 |
| cleanrl2/ctm_scaled_tb1 | 2×2 | 1.5M | 262 | 243 | 273 |
| cleanrl2/ctm_def_tb1 (default init) | 2×2 | 1.5M | 286 | 267 | 363 |
| cleanrl2/ctm_def_tb16 (default init, TBPTT 16) | 2×2 | 1.5M | 136 | 136 | 194 |
| cleanrl2/ctm_nosync_scaled_tb1 | 2×2 | 1.5M | 279 | 279 | 211 |
| cleanrl2/ctm_gated_scaled_tb1 | 2×2 | 1.5M | 266 | 260 | 296 |
| cleanrl2/ctm_scaled_tb1_mlpcritic (stateless MLP critic) | 2×2 | 1.5M | 300 | 295 | 338 |
| cleanrl2/ctm_scaled_tb1_4x4_gpu | 4×4 | 1.5M | 333 | 293 | 372 |
| cleanrl2/ctm_def_tb1_4x4_gpu (default init) | 4×4 | 1.5M | 327 | 276 | 389 |

Reference: no-op 227, random ≈126, Gate 1 CTM 154–182 (3M).

## 4. Reading

- **The Gate 1 CTM negative is a trainer artifact.** Under the proven trainer every CTM arm with TBPTT 1 clears the no-op floor by 0.6–0.8M steps and at 1.5M sits at 262–300, on par with or above the LSTM and MLP trained with the identical recipe and budget (LSTM 289 at 1.5M, 321 at 3M; MLP 179 at 1.5M, 297 at 3M). Under the home-grown trainer the same policies stay at ~100 for 3M steps regardless of init.
- **What CTM needs**: TBPTT 1 (no gradient across env steps through the CTM recurrence) — the LSTM is stable with TBPTT 16. Default vs scaled init makes no clear difference once the trainer is sound (2×2: 286 vs 262; 4×4: 327 vs 333 best, 276 vs 293 final; one seed).
- **What is not shown**: parity with the full-recipe LSTM/MLP (613/558 at 3M, 4×4). The 4×4 CTM (scaled, TBPTT 1, 1.5M) reaches 329 by 0.4M and then plateaus at 255–333 (final 293, greedy up to 372); the 4×4 LSTM at the same step count was 382 and still climbing (613 at 3M). So under the proven trainer CTM learns the task above no-op quickly but, at 1.5M, sits ~90 below the LSTM and far below the 3M ceiling; whether it keeps improving past 1.5M is untested (CTM 4×4 runs at ~38 steps/s, 11 h per 1.5M). 3 seeds and the decodability analysis (`phase1_collect` / `phase1_analyze`, which read the home-grown checkpoint format) have not been run on these policies.
- Consequence for the Gate 1 table: the `ppo_ctm*` return rows and the pR² values computed on those untrained policies should be marked as superseded; the readability question for CTM on FreeFlyer is unanswered, not negative.
