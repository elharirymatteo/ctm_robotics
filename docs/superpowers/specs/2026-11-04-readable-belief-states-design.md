# Readable Belief States: Synchrony Readouts for Partially Observable Robot Control

**Date:** 2026-11-04
**Status:** Design. Supersedes the planning pivot (2026-05-27) as the primary line; retains the RAL spacecraft spec (2026-05-12) as Phases 2–3.
**Target venues:** IEEE RA-L (primary, rolling), CoRL 2027 (if hardware headline lands), RSS 2027 (stretch only).
**Repos:** `ctm_robotics` (Phase 1, gym-scale), `Isaaclab_RANSv2` (Phase 2, IsaacLab Pingu), hardware testbed (Phase 3). `ctm-planning` (Boxoban) is parked, not deleted.

---

## 0. Where we actually stand (2026-11-04)

Evidence gathered from the three repos, the five prior specs, memory, and a fresh literature check.

### 0.1 Assets

| Asset | State | Value |
|---|---|---|
| CTM/LSTM/MLP PPO stack (`ctm_robotics`) | 14/14 tests pass; `CTMCore` extracted; decodability R²_CV protocol in `analysis/decodability.py` | Reusable for all Phase 1 work |
| L1 CartPole-PO decodability | CTM sync ΔR² = 0.64 / 0.60 (cart_vel / pole_angvel) vs LSTM h_t ΔR² = 0.03 / 0.02, 3 seeds (`paper/l1_supplementary_results.json`) | Strongest live result. The spine of any interpretability claim |
| L1 performance | CartPole-PO peak: MLP 65.9 > CTM 46.8 > LSTM 26.5. LunarLander-PO: MLP −37 > CTM −115 > LSTM −161 | Weak. MLP wins → tasks do not truly require memory; LSTM is untuned |
| IsaacLab `ActorCriticCTM` (rsl_rl) | Works. Pingu GoToPose full-obs solved (pos 0.018 m). Pingu-PO fails for all 5 CTM variants incl. LongMem (M=60, 6 ticks); sync std collapses to ≈0 under PO. LSTM-tuned PO: +45, pos 1.58 m (partial) | Robot anchor exists but no CTM-family policy passes the PO task. Nobody fully solves Pingu-PO |
| Cost | CTM ≈30× MLP, ≈5× LSTM wall-clock (sweep 2026-05-22) | Must be disclosed, not hidden |
| `ctm-planning` Boxoban | NO-GO at tractability (eval flat −11.5 over 2M steps); Path Y SB3 adapter built, never run (needs Py 3.11 + 4090) | Parked. Compute gap 500–15000×; ML-venue not robotics |
| Hardware | Air-bearing free-flyer + OptiTrack (RoboRAN lineage; user is first author) | Unique differentiator no ML-venue competitor has |
| Local compute | 1× RTX 4070 12 GB, currently 8.8 GB / 94 % used by another project (`oshd_baselines`); 20 CPU cores, 31 GB RAM. 4090 boxes mentioned in `ctm-planning/README` but not verified | Phase 1 must be CPU-feasible. IsaacLab waits for GPU |

### 0.2 Literature position (checked 2026-11-04)

- **Still unclaimed:** no paper uses CTM as a trained RL policy with any interpretability analysis. Search found only scCTM (arXiv 2610.23927, biology, RL over frozen CTM latents) and an unpublished GitHub repo on CTM in-context RL. CTM is a NeurIPS 2025 paper; its RL section is PPO on PO CartPole/Acrobot/MiniGrid at LSTM parity, no interpretability.
- **Closest competitors for "structured / readable hidden state in PO control":**
  - Neural Co-state Policies (Leeftink et al., arXiv 2605.05373, May 2026): adds a co-state loss so GRU hidden states align with Pontryagin co-states; PO DMControl. Interpretable-by-construction via an *auxiliary loss*. Ours: by *architecture/readout*, no auxiliary target.
  - Belief-State RWKV (arXiv 2604.09671, Apr 2026): belief = (μ, Σ) from recurrent statistics; no robotics, no decodability evaluation.
  - PLOS Comp Bio 2023 belief emergence: RNNs under RL develop linearly decodable beliefs. Means "decodable hidden state" alone is not novel; the *quantitative gap* and *the mechanism producing it* are.
  - Ni & Eysenbach 2022: tuned recurrent PPO is a strong POMDP baseline. Any LSTM baseline must be tuned per their prescription or reviewers dismiss the comparison.
  - LTC/Liquid networks: biologically inspired, interpretable, cheaper, already on drones. Must be cited; we do not compete on cost.
- **Framings to avoid as headlines** (already lost): "no reconstruction loss" (TD-MPC2, iQRL), "no probe needed" (a ridge fit is a probe), "CTM beats LSTM" (untuned baseline).

### 0.3 The three holes a reviewer will find

1. **Confounded decodability.** LSTM h_t decodes velocity poorly, but the LSTM policy also performs worse, so it has less reason to encode velocity. Also h_t is 64-d vs sync 16-d; no dimension-matched control. Also no sync ablation: is readability due to the synchrony readout or CTM's neuron dynamics?
2. **No robot result for CTM under PO.** Pingu-PO fails; sync collapses. The only robotics PO test is a negative.
3. **Benchmark validity.** Pingu-PO with zeroed velocities is not solved by anyone. A PO benchmark where the best agent reaches 1.58 m error on a task solved to 0.018 m with full obs may be unlearnable under the current reward, not a memory test.

---

## 1. The line of work

### 1.1 Core question

> Is the readable belief state we observe in CTM caused by the **synchrony readout** (a windowed, quadratic, low-dimensional bottleneck over activation history) or by CTM's **neuron-level dynamics**?

This question is cheap to answer at gym scale, and *either* answer yields a publishable robotics paper:

- **If the readout is the cause**, the synchrony readout is a portable module. Attach it to a tuned LSTM/GRU that already solves the robot PO task. Contribution: *a drop-in synchrony bottleneck that makes recurrent policies' belief states linearly readable at no performance cost, validated on a real free-flyer.* CTM is the origin and an evaluated arm, and its failure on reactive control becomes an honest ablation result, not an embarrassment.
- **If CTM dynamics are the cause**, the fix is a gated cross-step state so CTM integrates across env steps. Contribution: *CTM made to work for PO control, with readable belief states, validated on hardware.*

### 1.2 Thesis (paper-level)

Partially observable control of safety-critical free-flyers needs recurrent policies, but LSTM/GRU hidden states are opaque. We show that a synchrony readout, a 16-d quadratic summary of recent activation history inherited from Continuous Thought Machines, yields belief states from which hidden physical variables (body velocities, angular rate) are linearly decodable at substantially higher R² than from standard hidden states, under matched performance, matched dimensionality, and causal intervention tests. We validate in IsaacLab and on an air-bearing platform with motion-capture ground truth.

### 1.3 Contributions (target)

1. **Mechanism:** factorized study isolating readout vs dynamics (sync ablation, LSTM+Sync, CTM-gated) on gym-scale PO tasks including a free-flyer proxy where MLP fails by construction.
2. **Rigorous decodability protocol:** ΔR²_CV with dimension-matched random-projection controls, probe-capacity ladder (ridge → 2-layer MLP), performance-matched checkpoints, tick/window progression, and a causal intervention test (perturb representation along the decoded velocity direction; measure action shift predicted by a velocity-using controller).
3. **Robot results:** IsaacLab Pingu GoToPose-PO and TrackVel-PO (Option B, delta-history obs) with tuned-LSTM, LSTM+Sync, CTM(-gated), MLP; 3–5 seeds; cost disclosure.
4. **Hardware headline:** decoded velocity from the policy's belief state vs OptiTrack velocity on the real platform.

### 1.4 Non-goals / anti-goals

- Not claiming CTM beats LSTM/MLP on return. Parity suffices.
- Not pursuing Boxoban/Sokoban planning legibility in this line (parked; compute and venue mismatch).
- Not claiming "no probe". We claim *linear* readability at *matched dimension* and *matched performance*.
- Anti-goal: a paper whose only robot result is negative. Gate 2 exists to prevent this.

---

## 2. Phases and gates

### Phase 1 — Mechanism study at gym scale (CPU-feasible; ~3 weeks)

**New environment: `FreeFlyer-PO` (gym).** 2-D planar point mass with yaw, thruster-style discrete actions, mirroring Pingu GoToPose and TrackVel. Two tasks:

- **GoToPose-PO:** observation as Pingu GoToPose with (vx, vy, ω) zeroed (Option A). Full-obs variant for reference.
- **TrackVel-PO (Option C, "position-only"):** observation = target velocity (vx*, vy*, ω*) in body frame + current position and heading relative to the episode start frame + last action. No velocity, no deltas. Reward = −‖v* − v‖ computed from true velocity. Velocity is recoverable only by differencing observations *across* env steps, so MLP fails by construction and ΔR² (which subtracts what the visible obs predicts linearly) is meaningful.

**Decision (my call, revises RAL spec §3.2 Option B):** Option B's K=4 position delta is a finite-difference velocity estimate, so an MLP can read velocity off it and ΔR² would be ≈0 for every arm. Option C replaces it in Phase 1 and carries over to Phase 2 (Pingu TrackVel-PO) and Phase 3. Option B is kept only as an easier fallback if LSTM-tuned cannot learn Option C.

This is the de-risk proxy for Phase 2 and answers hole 3 cheaply.

**Arms (all under the existing PPO trainer):**

| Arm | Purpose |
|---|---|
| MLP | reactive floor |
| LSTM-tuned | Ni & Eysenbach-style sweep (see tuning policy below) |
| LSTM+Lin16 | LSTM-tuned with heads on `Linear(hidden→16)(h_t)`. Control: does a low-dim bottleneck alone give readability? |
| LSTM+Sync | LSTM-tuned; heads read a synchrony readout (16 pairs, decay 0.9) over the last W *env-step* hidden states h_{t−W+1..t}. W ∈ {1, 4, 8}; W=1 isolates the quadratic pairing from the window. Tests "readout is portable" |
| CTM | `CTMConfig` as in L1: d_model 128, n_ticks 20, M 20, n_synch_out 16, synch_window 8, post_norm **on** (matches the L1 result). Control arm. `CTMActorCritic` must expose `use_post_norm` as a kwarg; post_norm-off is an optional extra ablation, lowest priority |
| CTM-noSync | identical CTM dynamics; heads on `Linear(128→16)(post_act_last)` instead of sync. Same dimension, same dynamics, different readout. With CTM it forms the clean "readout vs dynamics" factor |
| CTM-gated | GRU-style update gate on the `post_act` carried across env steps (`post_act ← z·post_act_new + (1−z)·post_act_prev`, z learned); kwarg on `CTMCore`. Tests "dynamics fixable" |

Note on windows: CTM's sync window (8 ticks of a 20-tick step) is within-step; LSTM+Sync's window is across steps. The two are not the same mechanism and the paper must say so. The clean factor is CTM vs CTM-noSync; LSTM+Sync vs LSTM+Lin16 is the portability test.

**Tasks and priority order (cut from the bottom if CPU budget binds):**
1. FreeFlyer-TrackVel-PO — Gate 1 lives here. All 7 arms × 3 seeds.
2. FreeFlyer-GoToPose-PO — all arms × 3 seeds.
3. CartPole-PO-v1 — reuse existing MLP/LSTM/CTM checkpoints in `results/`; train only the 4 new arms.
4. LunarLander-PO — optional; only if time remains.

Step budgets are set by the builder after a timing pass; "~3 weeks" is a soft target, not a hard limit.

**Tuning policy (fairness):**
- LSTM-tuned sweep on FreeFlyer-TrackVel-PO only, 1 seed: hidden {64, 128} × seq_len {16, 64} × n_epochs {1, 4}, lr 3e-4 (8 configs). Best config → 3 seeds, reused for the other tasks.
- LSTM+Lin16 and LSTM+Sync inherit the best LSTM config and the LSTM training path (chunked BPTT). Only W is swept for LSTM+Sync.
- CTM arms use the established CTM training config (n_steps 100, n_epochs 1, lr 5e-4, clip 0.1, vf_coef 0.25, ent 0.1→0.005 by 50 %, full-rollout path) from memory/`run_comparison.py`. No further sweep.
- The paper states this asymmetry explicitly.

**Checkpointing:** save a checkpoint at every evaluation (not only best) so performance-matched comparison is possible.

**Analysis (hole 1 controls):**
- ΔR²_CV for hidden variables per arm, with: (a) dimension-matched control: 16-d random projection of h_t (and PCA-16), (b) probe ladder: ridge vs 2-layer MLP probe, (c) performance-matched checkpoints: compare at equal return, not best-of-run, (d) tick/window progression.
- Causal intervention: add δ·w (w = ridge direction for velocity) to the representation before the actor head, sweep δ, record action-logit shift; report sign-consistency with a known velocity-feedback controller. Report for CTM sync, LSTM+Sync, LSTM h_t.

**Gate 1 (go/no-go for Phase 2), on FreeFlyer-TrackVel-PO, precisely:**
- *Return:* a synchrony-readout arm (LSTM+Sync, CTM, or CTM-gated) has mean best-checkpoint return over 3 seeds ≥ 0.9× that of LSTM-tuned.
- *Decodability (revised 2026-11-04 after final review):* for each hidden variable define the **partial R²** `pR² = ΔR²_CV / (1 − R²_CV(visible))`, the fraction of the variance *not* explained by visible observations that the representation recovers. Reason: on TrackVel a good tracker keeps `v ≈ v*` and `v*` is visible, so raw ΔR² is capped at `1 − R²_vis` (≈0.07–0.23 for an oracle controller), making a raw 0.20 floor unreachable. Let `pR²_arm` = mean over {vx_b, vy_b, ω} from the arm's representation; `pR²_ctrl` = the same from the 16-d **PCA** projection of LSTM-tuned's h_t (random-projection control also reported). Pass requires `pR²_arm ≥ 2 × pR²_ctrl` **and** `pR²_arm ≥ 0.20`. Raw ΔR² and R²_vis are reported alongside. To keep `1 − R²_vis` non-trivial, the FreeFlyer default disturbance is `disturbance_std = 0.3` N (≈30 % of per-step control authority), mirroring IsaacLab wrench randomisation.
- *Matched performance:* both representations are taken from checkpoints whose eval return is closest to `min(best_arm, best_LSTM)`.
- Outcomes: only LSTM+Sync passes → "portable readout" paper. A CTM variant passes → "CTM done right" paper. Both → report both. Nothing passes → write up Phase 1 as a diagnostic workshop paper; stop.

**Status 2026-11-04 (end of day 1).** Infrastructure complete and reviewed (Tasks 1–7, 58 tests). Two pre-existing trainer bugs found and fixed along the way (GAE done-mask off-by-one; gymnasium NEXT_STEP autoreset phantom transition) — *all PPO results before this date carried them*. Learnability gate on FreeFlyer-TrackVel (1M steps, seed 42): MLP full-obs 950 ≈ greedy oracle 920; LSTM full-obs 200 → 727–803 after 2×64 MLP heads, 4 epochs, 16 envs (new `--lstm-*` flags); **LSTM position-only PO ≈ 210–260 vs MLP-PO 227 and no-op 175** → the position-only PO task is not yet learnable by the tuned recurrent baseline (velocity appears only as ~0.006 obs-units/step of position change). The matrix was therefore **not** launched. Decision pending (user): see "Open decision" below.

**Open decision — PO formulation for TrackVel.** Options: (i) *intermittent velocity sensing*: velocity dims visible with probability p per step (else zeroed + flag); memory carries/integrates the belief across dropouts; realistic (sensor dropout), smooth difficulty knob, directly comparable to Neural Co-state Policies' 50 % masking, trivial to port to IsaacLab/hardware; ΔR² evaluated on masked steps. (ii) coarser control step (dt 0.5 s, 50-step segments) so per-step position change is ~2 % of range, as in CartPole-PO. (iii) keep position-only and accept a weak LSTM baseline (not recommended: Gate 1 return criterion becomes vacuous). Controller recommendation: (i), keeping (ii) as the "hard" supplementary condition.

**Gate 1 result (2026-11-05, FreeFlyer-TrackVel-Drop, 3M steps, 3 seeds, masked steps; CTM rows finalised 2026-11-13). Verdict: NO-GO — no synchrony arm passes.** Full table: `paper/phase1_gate1_ff_tv_drop.md` / `.json`; CTM re-examination: `paper/phase1_ctm_rerun_2026-11-08.md`.

| arm | return | pR² (ridge) | ctrl pR² (PCA-16 h_t) | MLP-probe R² | sign-cons. |
|---|---|---|---|---|---|
| MLP | 729 ± 18 | — | — | — | — |
| LSTM-tuned (h_t, 64-d) | 673 ± 9 | **0.295** | 0.146 | 0.889 | 0.70 |
| LSTM+Lin16 | 651 ± 27 | 0.141 | 0.137 | 0.858 | 0.54 |
| LSTM+Sync W8 (soft) | 633 ± 12 | 0.092 | 0.136 | 0.781 | 0.48 |
| LSTM+Sync W1 (soft) | 669 ± 13 | 0.061 | 0.102 | 0.774 | 0.50 |
| LSTM+Sync W4 (soft) | 635 ± 9 | 0.080 | 0.120 | 0.768 | 0.53 |
| LSTM+Sync W8 (hard) | 200 ± 24 | 0.136 | 0.261 | 0.647 | 0.73 |
| CTM (home-grown trainer, superseded¹) | 154 ± 18 | 0.024 | 0.305 | 0.181 | 0.44 |
| CTM-noSync (superseded¹) | 178 ± 17 | 0.059 | 0.305 | 0.344 | 0.62 |
| CTM-gated (superseded¹) | 182 ± 10 | 0.084 | 0.305 | 0.354 | 0.31 |
| **CTM, CleanRL PPO, 4×4 3M, scaled init¹** | 371 ± 37 | 0.095 | 0.261 | 0.562 | 0.79 |
| **CTM, CleanRL PPO, 4×4 3M, default init¹** | 407 ± 96 | 0.161 | 0.250 | 0.715 | 0.55 |
| LSTM, CleanRL PPO, 4×4 3M (control for ¹) | 688 ± 66 | 0.215 (matched ckpts 0.37–0.43) | 0.138 | 0.846 | 0.87 |

Reference returns: no-op 227, random 126, greedy oracle 1056.

Reading: (1) the synchrony readout makes the belief *less* linearly readable than a 16-d PCA of h_t at matched performance (0.06–0.09 vs 0.10–0.14), although nonlinear probes recover it (0.77–0.78 vs 0.89) — the sync readout encodes velocity, but quadratically, not linearly. (2) As the sole bottleneck (hard variant) the readout does not train in this PPO stack (200 ≈ no-op). (3) *Revised 2026-11-13:* the original CTM ≈ no-op rows were a trainer artifact (the home-grown PPO's CTM-only update path; see ¹). Under a CleanRL-layout PPO with TBPTT 1 the CTM learns (371–407 at 3M, 4×4) but stays at 0.54–0.59× the LSTM and its 16-d synchrony state is *less* linearly readable than a PCA-16 of the return-matched LSTM h_t (pR² 0.10 / 0.16 vs 0.25–0.26; MLP probe 0.56 / 0.72 vs 0.85). Both Gate 1 criteria fail for CTM on the merits; gating and a linear (no-sync) readout do not help (2×2 recipe: pR² 0.07 / 0.05). (4) The raw 64-d LSTM hidden state is the most linearly readable belief here (pR² 0.30). The spec's "nothing passes" branch applies: write Phase 1 up as a diagnostic (workshop-length) result; Phases 2–3 as designed are not justified by this evidence.

Caveats: single task; LSTM baseline at 0.92× MLP (MLP exploits the ≈50 % visible steps); all LSTM-family PPO arms share one trainer whose recurrent path needed tuning (see §0.3 and the ledger); CTM rows ¹ come from a second trainer (below).

¹ **CTM addendum (2026-11-08 → 2026-11-13).** The home-grown trainer used a separate CTM-only update path (one trajectory per gradient step, per-trajectory advantage renormalisation, KL early-stop) that keeps every CTM variant at random level for 3M steps regardless of init; 21 reruns with the gradient-flow init fix (`init_scheme="scaled"`) confirmed init alone is not the blocker. `scripts/cleanrl_ppo_ff.py` (CleanRL `ppo_atari_lstm` layout, repo policies as plugins, TBPTT 1 for CTM) was then run for MLP / LSTM / CTM × seeds 42/123/456: at a light 2×2 recipe (1.5M) CTM ≈ LSTM (257–293 vs 280 ± 13; scaled-init sync 215 ± 61); at the full 4×4 recipe (3M) CTM 371 ± 37 (scaled) / 407 ± 96 (default) vs LSTM 688 ± 66 and MLP 563 ± 4, plateauing slowly from ~0.4M. Decodability (same protocol, full return-matched checkpoint pools from `evals.pt`): rows above; per-tick ΔR² rises weakly within the 20-tick loop (0.04 → 0.07 / 0.06 → 0.12). The 4×4 LSTM's best-checkpoint h_t is itself less linearly readable (0.215, R²_vis 0.56) than its mid-training checkpoints (0.37–0.43) or the 2×2 LSTM (0.53): the better the policy, the more velocity the position-only observation already predicts. Outputs: `results/phase1/ff_tv_drop/cleanrl{,2}/`, `cleanrl2/gate1_{scaled,def,4x4_scaled,4x4_def}/`. Phase 1 CTM question closed; the L1 CartPole readability result does not transfer to FreeFlyer-Drop.

### Phase 2 — IsaacLab Pingu (GPU; ~3 weeks after GPU is free) — NOT TRIGGERED (Gate 1 NO-GO)

Port the passing arm(s) into `Isaaclab_RANSv2` rsl_rl policies (`ActorCriticCTM` exists; add `ActorCriticLSTMSync`). Run GoToPose-PO (Option A and B) and TrackVel-PO (Option B) per the RAL spec §6: MLP / LSTM-tuned / passing arms × 5 seeds, plus full-obs references; n_ticks / window ablation; decodability + causal protocol; wall-clock table.

**Gate 2:** a synchrony-readout arm reaches parity (≥ 0.9×) with LSTM-tuned on at least one Pingu PO task with ΔR² advantage preserved. Otherwise fall back to Phase 1 + IsaacLab negative as a RA-L short / workshop.

### Phase 3 — Hardware (~3 weeks)

Deploy LSTM-tuned and the passing synchrony arm on the air-bearing platform; PO observations fed to the policy; OptiTrack logs full state; compute decodability of OptiTrack velocity from the logged belief state. Headline figure: decoded vs measured velocity over time. 5 episodes per (task, arm) as in the RAL spec §6.4.

### Phase 4 — Writing (~3 weeks)

RA-L 8-page. Related-work must differentiate from Co-state Policies (loss vs architecture), Belief-State RWKV, PLOS 2023, LTC, Ni & Eysenbach, PIWM, TD-MPC2.

---

## 3. Constraints and decisions already made

- **Compute now:** GPU is occupied by another project. Phase 1 runs on CPU (20 cores). Builders must size step budgets after a timing pass and must not launch IsaacLab or anything needing > 2 GB GPU without checking `nvidia-smi`.
- **Baseline fairness:** LSTM must be tuned (Ni & Eysenbach). Report best-of-sweep LSTM, not default.
- **Discrete actions in Phase 1:** existing PPO is discrete. FreeFlyer uses a small discrete thruster set (e.g., 9 actions: none, ±x, ±y, ±yaw, two diagonals or body-frame combos). Builder's call on exact set; must be documented.
- **Metric:** linear ΔR²_CV with 5-fold CV (existing protocol) remains the primary metric. All new controls extend `analysis/decodability.py`.
- **Checkpoint reporting:** best-checkpoint return, as the training is known to oscillate; state this in the paper.
- **Code style:** follow CLAUDE.md (surgical, minimal). New arms are new modules, not edits to `CTMCore` internals, except the gate option which is a kwarg.
- **Boxoban:** not touched.

## 4. Left to the builder

- Exact FreeFlyer dynamics constants (mass, thrust, dt, episode length, reward shaping mirroring `go_to_pose.py` / `track_velocities.py` in `Isaaclab_RANSv2`; 8 thrusters at 1 N, split thrust, as in `floating_platform_cfg.py`). Discrete action set of ~9 actions documented in the env docstring.
- Target-velocity segment schedule for TrackVel-PO (default: resample every 200 steps, episode 1000 steps, as in the RAL spec).
- Exact gate parameterisation for CTM-gated.
- Step budgets per task after timing.
- Plot/table scripts for the paper figures.

## 4b. Calls made during the builder check (for the reader to verify)

1. TrackVel-PO uses position-only observations (Option C), replacing Option B deltas. Reason: deltas are a velocity estimate.
2. Gate 1 denominator = PCA-16 of LSTM-tuned h_t; mean over hidden variables; 2× ratio plus 0.20 absolute floor; matched-performance checkpoints.
3. LSTM+Sync window is over env steps, W ∈ {1,4,8}; CTM vs CTM-noSync is the clean readout-vs-dynamics factor.
4. CTM control arm = `CTMConfig` with post_norm on (L1 setting). Post-norm-off is optional extra.
5. Tuning asymmetry: LSTM swept once on the gate task; sync arms inherit; CTM arms use the established config.
6. Added LSTM+Lin16 and made CTM-noSync a 16-d linear projection, so dimension is held fixed across all readouts.
7. Cut order: TrackVel-PO → GoToPose-PO → CartPole-PO (new arms only) → LunarLander-PO optional.

## 5. Risks

| Risk | Mitigation |
|---|---|
| LSTM+Sync loses return (bottleneck too tight) | sweep W and n_pairs; allow concatenating sync with a small linear projection of h_t as a "soft" variant, reported separately |
| Dimension-matched control erases the ΔR² gap | then the claim is false; Phase 1 finds out for ~zero cost. Report honestly |
| FreeFlyer-PO is also unlearnable for LSTM | Option B (delta history) is designed to be learnable; if GoToPose Option A is not, drop Option A from the benchmark and say why |
| GPU remains occupied | Phase 1 is CPU-only by design; Phase 2 waits or moves to the 4090 boxes |
| Scoop | CTM × RL still unclaimed at 2026-11-04; Phase 1 results are enough for an arXiv preprint early |

## 6. Sources

- CTM: https://arxiv.org/abs/2505.05522 (NeurIPS 2025)
- Neural Co-state Policies: https://arxiv.org/abs/2605.05373
- Belief-State RWKV: https://arxiv.org/abs/2604.09671
- Ni & Eysenbach 2022: https://arxiv.org/abs/2110.05038
- PLOS Comp Bio 2023 belief emergence: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011067
- scCTM (shows CTM × RL remains unclaimed in control): https://arxiv.org/abs/2610.23927
- Prior specs: `2026-05-12-ctm-spacecraft-ral.md`, `2026-05-25-ctm-lit-review-novelty-assessment.md`, `2026-05-27-ctm-rl-novelty-analysis-planning-pivot.md`, `ctm-planning/docs/specs/derisk-result.md`
