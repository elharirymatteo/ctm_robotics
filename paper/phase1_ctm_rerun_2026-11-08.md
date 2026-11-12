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

| run (`results/phase1/ff_tv_drop/`) | recipe | steps | best sampled (mean ± sd) | final (mean ± sd) | best per seed 42 / 123 / 456 |
|---|---|---|---|---|---|
| cleanrl/mlp | 4×4 | 3M | 563 ± 4 | 551 ± 6 | 558 / 566 / 564 |
| cleanrl/lstm (TBPTT 16) | 4×4 | 3M | 688 ± 67 | 685 ± 70 | 613 / 741 / 709 |
| cleanrl2/mlp | 2×2 | 1.5M | 214 ± 30 | 193 ± 38 | 179 / 234 / 229 |
| cleanrl2/mlp_3M | 2×2 | 3M | 283 ± 13 | 254 ± 22 | 296 / 271 / 281 |
| cleanrl2/lstm_tb16 | 2×2 | 1.5M | 280 ± 13 | 268 ± 16 | 289 / 265 / 284 |
| cleanrl2/lstm_tb16_3M | 2×2 | 3M | 309 ± 10 | 290 ± 26 | 320 / 302 / 304 |
| cleanrl2/ctm_scaled_tb1 | 2×2 | 1.5M | 215 ± 61 | 206 ± 54 | 262 / 147 / 238 |
| cleanrl2/ctm_def_tb1 (default init) | 2×2 | 1.5M | 257 ± 27 | 248 ± 18 | 286 / 254 / 232 |
| cleanrl2/ctm_def_tb16 (default init, TBPTT 16) | 2×2 | 1.5M | 136 | 136 | s42 only |
| cleanrl2/ctm_nosync_scaled_tb1 | 2×2 | 1.5M | 285 ± 6 | 280 ± 3 | 279 / 290 / 287 |
| cleanrl2/ctm_gated_scaled_tb1 | 2×2 | 1.5M | 293 ± 36 | 286 ± 41 | 266 / 334 / 279 |
| cleanrl2/ctm_scaled_tb1_mlpcritic (stateless MLP critic) | 2×2 | 1.5M | 277 ± 73 | 274 ± 72 | 300 / 195 / 335 |
| cleanrl2/ctm_scaled_tb1_4x4_gpu | 4×4 | 1.5M | 328 ± 7 | 280 ± 20 | 333 / 321 / 332 |
| cleanrl2/ctm_def_tb1_4x4_gpu (default init) | 4×4 | 1.5M | 335 ± 53 | 296 ± 26 | 326 / 392 / 286 |
| cleanrl2/ctm_scaled_tb1_4x4_gpu_3M | 4×4 | 3M | 371 ± 37 | 367 ± 42 | 359 / 342 / 413 |
| cleanrl2/ctm_def_tb1_4x4_cpu_3M (default init) | 4×4 | 3M | 407 ± 96 | 380 ± 94 | 340 / 364 / 518 |

Seeds 42/123/456, 2026-11-11 (`scripts/cleanrl_ff_seeds.sh`); 20 sampled-action eval episodes per point. For comparison at the CTM budget, the 4×4 LSTM's best eval within its first 1.5M steps was 454 ± 117 (404 / 588 / 370) and the 4×4 MLP's 367 ± 12. Greedy-eval column of the earlier single-seed table dropped (s42 greedy bests were 273–389 for the CTM arms). The two 4×4 CTM seeds 123/456 finished 2026-11-12 (24k s wall each, 4 concurrent on the GPU). The 4×4 3M CTM runs (2026-11-12/13; GPU trio 40–42k s wall at ~65 steps/s, CPU trio 31k s at ~93 steps/s, 2 threads) save every eval checkpoint (`evals.pt`); their best within the first 1.5M was 290 ± 18 (scaled) / 307 ± 30 (default), consistent with the 1.5M runs above. `cleanrl/lstm_ck` is a re-run of the 4×4 LSTM with checkpoints (688 ± 66, same seeds' bests 613 / 741 / 709).

Reference: no-op 227, random ≈126, Gate 1 CTM 154–182 (3M).

## 4. Reading

- **The Gate 1 CTM negative is a trainer artifact (3 seeds).** Under the proven trainer every CTM arm with TBPTT 1 clears the no-op floor by 0.6–0.8M steps and at 1.5M, 2×2 recipe, sits at 215–293 mean best vs the same-recipe LSTM 280 ± 13 and MLP 214 ± 30. Under the home-grown trainer the same policies stay at ~100–160 for 3M steps regardless of init (§2).
- **Which CTM variant**: the linear (no-sync) readout is the most reliable (285 ± 6), the gated readout the best on average (293 ± 36), the plain quadratic-sync CTM with scaled init the weakest and most variable (215 ± 61; seed 123 reached only 147). Default init is not worse than scaled init once the trainer is sound (257 ± 27 vs 215 ± 61; same ordering at 4×4 on s42). The stateless MLP critic helps on two seeds and hurts on one (277 ± 73). None of these differences is significant at n = 3.
- **What CTM needs**: TBPTT 1 (no gradient across env steps through the CTM recurrence; TBPTT 16 explodes and lands at 136) — the LSTM is stable with TBPTT 16.
- **What is not shown**: parity with the full-recipe LSTM/MLP (4×4, 3M: LSTM 688 ± 67, MLP 563 ± 4). The 4×4 CTM at 1.5M (TBPTT 1, 3 seeds) reaches 328 ± 7 best / 280 ± 20 final with scaled init and 335 ± 53 / 296 ± 26 with default init, while the 4×4 LSTM within the same first 1.5M steps had already reached 454 ± 117 and the MLP 367 ± 12. The CTM typically plateaus from ~0.4M (best-eval step well before 1.5M, final below best on 5 of 6 runs). So under the proven trainer CTM learns the task above no-op quickly but, at equal steps and recipe, sits ~100–150 below the LSTM; **Past 1.5M it does keep improving, slowly**: the 4×4 3M runs reach 371 ± 37 (scaled) / 407 ± 96 (default; s456 518) best, final 367 ± 42 / 380 ± 94, with the best-eval step at 2.4–3.0M on 5 of 6 runs — a gain of ~80–100 over the second 1.5M, against the LSTM's ~230 over the same interval (454 → 688). At 3M the gap to the 4×4 LSTM is ~300 (and ~160–190 to the MLP's 563): CTM is not at parity with the full-recipe baselines on this task and the curves do not suggest it is about to be. The decodability analysis (`phase1_collect` / `phase1_analyze`, which read the home-grown checkpoint format) has not been run on these policies.
- Consequence for the Gate 1 table: the `ppo_ctm*` return rows and the pR² values computed on those untrained policies should be marked as superseded; the readability question for CTM on FreeFlyer is unanswered, not negative.

## 5. Decodability of the trained CTM policies (2026-11-12)

Gate 1 decodability analysis (`scripts/phase1_analyze.py`, now reading CleanRL checkpoints) re-run on the 2×2-recipe policies of §3 — the first time the CTM readability question is asked of CTM policies that actually learned the task. Same protocol as `paper/phase1_gate1_ff_tv_drop.md`: 10k-step rollouts on a fixed env seed, hidden velocity {vx_b, vy_b, ω} regressed from the representation on masked steps only (velocity not shown), pR² = ΔR² / (1 − R²_vis); the control is a PCA-16 of the LSTM's 64-d h_t. Matched-checkpoint pool for these runs is {best, final} only (per-eval checkpoints are saved from commit b5279f7 onward). Outputs: `results/phase1/ff_tv_drop/cleanrl2/gate1_scaled/`, `gate1_def/`.

| representation (2×2, 1.5M, 3 seeds) | return | pR² best | pR² matched | ctrl PCA-16 pR² (matched) | MLP-probe R² | sign-cons. δ=+1 | Gate 1 |
|---|---|---|---|---|---|---|---|
| LSTM h_t (64-d) | 280 ± 10 | 0.528 | — | — | 0.911 | 0.828 | — |
| PCA-16 of LSTM h_t | | 0.289 | | | | | |
| random-16 of LSTM h_t | | 0.268 | | | | | |
| CTM sync (16-d), scaled init | 215 ± 50 | 0.084 | 0.084 | 0.265 | 0.147 | 0.629 | fail |
| CTM sync (16-d), default init | 257 ± 22 | 0.108 | 0.108 | 0.289 | 0.474 | 0.530 | fail |
| CTM linear readout (no sync) | 285 ± 5 | 0.048 | 0.038 | 0.289 | 0.237 | 0.479 | — |
| CTM gated sync | 293 ± 29 | 0.074 | 0.074 | 0.265 | 0.285 | 0.485 | fail |

Per-tick ΔR² of the sync representation (mean over seeds, ticks 1→20): scaled init 0.059 → 0.075, default init 0.048 → 0.092 — a weak monotone rise within the tick loop, on a low base.

**Reading.** With CTM policies that perform at the level of the same-recipe LSTM, the Gate 1 readability result does *not* change: the 16-d synchrony representation carries little linearly decodable velocity (pR² 0.05–0.11) — below a 16-d PCA, and even a random 16-d projection, of the LSTM's hidden state (0.29 / 0.27) and far below the raw LSTM h_t (0.53) — and little nonlinearly decodable velocity either (MLP probe 0.15–0.47 vs 0.91). The gated and linear readouts are no better. Caveats: light recipe (returns ~280, not the ~700 of the 4×4 3M LSTM); matched pool of two checkpoints; the 2×2 LSTM's h_t is more readable (0.53) than the Gate 1 4×4 LSTM's (0.30). The Gate 1 NO-GO for CTM therefore stands on its merits, with the earlier trainer artifact removed: the L1 CartPole result (sync readout readable) does not transfer to FreeFlyer-Drop. The same analysis on the 4×4 3M runs follows.

### 5.1 Full-recipe policies (4×4, 3M, 3 seeds; 2026-11-13)

Same protocol on the 4×4 3M CTM runs of §3 against the checkpointed 4×4 LSTM (`cleanrl/lstm_ck`), now with full matched pools (every eval checkpoint): matched returns CTM / LSTM per seed were 359/371, 342/330, 413/436 (scaled) and 340/344, 364/357, 518/515 (default). Outputs: `results/phase1/ff_tv_drop/cleanrl2/gate1_4x4_scaled/`, `gate1_4x4_def/`.

| representation (4×4, 3M, 3 seeds) | return | pR² best | pR² matched | ctrl PCA-16 pR² (matched) | MLP-probe R² | sign-cons. δ=+1 | Gate 1 |
|---|---|---|---|---|---|---|---|
| LSTM h_t (64-d), best ckpt | 688 ± 54 | 0.215 | — | — | 0.846 | 0.868 | — |
| LSTM h_t, return-matched ckpts (~330–520) | | | 0.37–0.43 | 0.24–0.31 | | | |
| PCA-16 of LSTM h_t, best ckpt | | 0.138 | | | | | |
| random-16 of LSTM h_t, best ckpt | | 0.127 | | | | | |
| CTM sync (16-d), scaled init | 371 ± 30 | 0.095 (0.15 / 0.04 / 0.09) | 0.095 | 0.261 | 0.562 | 0.794 | fail |
| CTM sync (16-d), default init | 407 ± 79 | 0.161 (0.15 / 0.19 / 0.14) | 0.161 | 0.250 | 0.715 | 0.551 | fail |

Per-tick ΔR² (mean over seeds, ticks 1→20): scaled 0.041 → 0.065, default 0.057 → 0.121 — same weak monotone rise as at 2×2, slightly higher base for default init. Per-component (default init, matched): pR² vx_b 0.22, vy_b 0.21, ω 0.05 vs PCA-16 control 0.35 / 0.39 / 0.02 — the sync representation carries some planar-velocity information but about half of what 16 principal components of the LSTM carry.

**Reading.** At the full recipe the picture is unchanged: the CTM sync representation is less linearly readable than a PCA-16 of the return-matched LSTM's h_t (0.10 / 0.16 vs 0.25–0.26), Gate 1 fails on both the return criterion (371–407 vs 688, i.e. 0.54–0.59× LSTM, needs ≥ 0.9×) and the decodability criterion (needs ≥ 2× the PCA-16 control, is ≈ 0.4–0.6×). Default init is more readable than scaled init here too (0.161 vs 0.095; MLP probe 0.72 vs 0.56), consistent with §5. One side observation on the control: the best-checkpoint 4×4 LSTM's h_t is *less* linearly readable (pR² 0.215) than its own return-matched mid-training checkpoints (0.37–0.43) and than the 2×2 LSTM (0.53) — the better the policy, the more of the velocity the position-only observation already predicts (R²_vis 0.56 vs 0.20) and the less the hidden state adds linearly, while the MLP probe stays high (0.85). This does not help the CTM: its gap to the matched control is measured at equal return. Conclusion for the paper: on FreeFlyer-TrackVel-Drop, with policies trained by a sound trainer at both light and full recipes, synchrony readouts are not a more readable belief state than an LSTM's hidden state; the Gate 1 NO-GO stands.
