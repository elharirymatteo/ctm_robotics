# Phase 1 — Readable Belief States (gym-scale mechanism study) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the FreeFlyer-PO gym proxy, the four new policy arms (LSTM+Lin16, LSTM+Sync, CTM-noSync, CTM-gated), the decodability controls and causal-intervention harness, and the scripts that run the Phase 1 matrix and compute Gate 1.

**Architecture:** Everything plugs into the existing home-grown PPO stack (`PPOTrainer`, `RolloutBuffer`, `run_comparison.train_agent`). New arms are new modules or kwargs; the trainer is generalised once to carry arbitrary tuples of hidden tensors and to save every eval checkpoint. Analysis extends `analysis/decodability.py` and adds `analysis/controls.py`, `analysis/intervention.py`. Tasks 1–6 create disjoint files so they can run in parallel worktrees; Task 7 wires registrations into `config.py`, `models/__init__.py`, `run_comparison.py`.

**Tech Stack:** Python 3.10, torch 2.6 (CPU), gymnasium, numpy, scikit-learn, pytest. Venv: `/home/matteo/Projects/ctm_robotics/.venv/bin/python`.

**Spec:** `docs/superpowers/specs/2026-11-04-readable-belief-states-design.md` (Phase 1, §2 and §4b).

## Global Constraints

- CPU only. Do not launch anything on the GPU without checking `nvidia-smi` (another project occupies ~9 GB).
- Follow `CLAUDE.md`: surgical changes, no speculative abstractions, match existing style.
- Representation dimension for every readout arm is exactly 16.
- Hidden variables in FreeFlyer tasks are body-frame `vx_b`, `vy_b`, `omega`, in that order.
- All env variants keep the same observation shape between full and PO (PO zeroes dims, as `cartpole_po.py` does), and expose `env.last_full_obs` with the true values filled in.
- Decodability metric stays `analysis.decodability.linear_decodability` (ridge, 5-fold, alphas `(1e-3,1e-2,1e-1,1,10)`).
- Checkpoint file naming stays `{agent_name}_{env_id with '-'→'_'}.pt` in the results dir; new per-eval file is `{same stem}_evals.pt`.
- Tasks 1–6 must not edit `config.py`, `models/__init__.py`, or `run_comparison.py`; Task 7 owns those.
- Each task: tests pass (`.venv/bin/python -m pytest tests -q`), then commit on branch `feature/phase1-readable-belief`.

## Review Focus

1. A PO FreeFlyer episode that ends by boundary violation at the same step as a target-velocity segment switch must not produce NaN or an off-by-one in `last_full_obs` (Task 1, `test_boundary_terminates`).
2. `_reset_hidden_for_dones` with a 3-tuple hidden state where only env 2 of 4 is done must leave envs 0,1,3 bit-identical (Task 2, `test_reset_tuple_hidden_partial`).
3. LSTM+Sync with `window=1` must still return a 16-d representation and train one PPO update without error (Task 3, `test_window_one_shape`; Task 7 smoke).
4. CTM-gated must load a checkpoint saved with `gated=False` only if `gated=False`; with `gated=True` the state dict has extra keys and loading with `strict=True` must raise (Task 4, `test_gated_statedict_keys`).
5. `linear_decodability` raises if `T < 2*D`; `project_pca` with `T < k` must raise a clear `ValueError`, not a sklearn traceback (Task 5, `test_pca_too_few_samples`).

---

### Task 1: FreeFlyer gym environment (GoToPose + TrackVel, full and PO)

**Files:**
- Create: `ctm_robotics/envs/freeflyer.py`
- Test: `tests/test_freeflyer.py`

**Interfaces:**
- Produces: `class FreeFlyerEnv(gym.Env)` with `__init__(self, task: str = "goto", partial_obs: bool = False, disturbance_std: float = 0.1, seed: int | None = None)`; `task ∈ {"goto", "trackvel"}`.
- Produces: `FreeFlyerEnv.last_full_obs: np.ndarray` (same shape as obs, hidden dims filled with true values).
- Produces: module-level `META: dict[str, dict]` keyed by env id, each with keys `obs_names: list[str]`, `visible_idx: list[int]`, `hidden_idx: list[int]`, `hidden_names: list[str]` (= `["vx_b","vy_b","omega"]`), `brake_actions: dict[str, tuple[int,int]]` (= `{"vx_b": (1,2), "vy_b": (3,4), "omega": (5,6)}` meaning (action that increases var, action that decreases var)).
- Produces: registered gym ids `FreeFlyer-GoToPose-v0`, `FreeFlyer-GoToPose-PO-v0`, `FreeFlyer-TrackVel-v0`, `FreeFlyer-TrackVel-PO-v0` via `gym.register(..., entry_point=lambda: FreeFlyerEnv(...), max_episode_steps=...)`. Max steps: GoToPose 500, TrackVel 1000.

**Fixed values (spec §4, my calls):**
- Dynamics: planar rigid body, `m = 5.0` kg, `I = 0.1` kg·m², `dt = 0.1` s, thrust `F = 1.0` N, torque `tau = 0.2` N·m, semi-implicit Euler, no damping. State `(x, y, theta, vx, vy, omega)` in world frame; `vx_b, vy_b` = world velocity rotated into body frame.
- Actions (7, `spaces.Discrete(7)`): 0 none, 1 +x body force, 2 −x, 3 +y body, 4 −y, 5 +yaw torque, 6 −yaw.
- Disturbance: each step, world-frame force `~N(0, disturbance_std)` per axis and torque `~N(0, disturbance_std/5)`.
- GoToPose obs (15): `[dist, cos(hdg_to_target), sin(hdg_to_target), cos(hdg_err), sin(hdg_err), vx_b, vy_b, omega, onehot(last_action, 7)]`. PO zeroes idx `[5,6,7]`. Target = origin, target heading 0. Spawn: distance `U(1,3)` m, random bearing, random heading. Reward per step: `exp(-dist/1.0) + 0.5*exp(-|hdg_err|/0.5) - 0.05*(|vx|+|vy|) - 0.05*|omega| - 0.01*[action != 0]`. Boundary: `dist > 6` → reward `-10`, `terminated=True`.
- TrackVel obs (17): `[vx_star, vy_star, omega_star, x_rel, y_rel, cos(theta_rel), sin(theta_rel), onehot(last_action, 7), vx_b, vy_b, omega]`. PO zeroes idx `[14,15,16]`. `x_rel, y_rel, theta_rel` = pose relative to the pose at the start of the current target segment, expressed in that segment-start body frame. Targets: body-frame speed `U(0.05,0.3)` m/s with random direction, `omega_star ~ U(-0.3,0.3)` rad/s; resampled every 200 steps. Reward: `exp(-||v_b - v_star||/0.1) + 0.5*exp(-|omega - omega_star|/0.1) - 0.01*[action != 0]`. No boundary termination.
- `info` dict always contains `"full_obs"` (same as `last_full_obs`) and `"hidden"`: `np.array([vx_b, vy_b, omega])`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_freeflyer.py
import numpy as np, gymnasium as gym, pytest
import ctm_robotics.envs.freeflyer as ff

@pytest.mark.parametrize("env_id,dim", [("FreeFlyer-GoToPose-v0",15),("FreeFlyer-GoToPose-PO-v0",15),
                                        ("FreeFlyer-TrackVel-v0",17),("FreeFlyer-TrackVel-PO-v0",17)])
def test_shapes(env_id, dim):
    env = gym.make(env_id); obs, _ = env.reset(seed=0)
    assert obs.shape == (dim,) and env.action_space.n == 7
    obs2, r, term, trunc, info = env.step(1)
    assert obs2.shape == (dim,) and np.isfinite(r) and info["hidden"].shape == (3,)

def test_po_hides_velocity_but_full_obs_keeps_it():
    env = gym.make("FreeFlyer-TrackVel-PO-v0").unwrapped; env.reset(seed=0)
    for _ in range(5): obs, *_ = env.step(1)
    assert np.all(obs[14:17] == 0.0)
    assert abs(env.last_full_obs[14]) > 1e-4   # +x thrust produced vx_b

def test_thrust_changes_velocity_by_F_dt_over_m():
    env = gym.make("FreeFlyer-GoToPose-v0", disturbance_std=0.0).unwrapped; env.reset(seed=0)
    env.step(1)
    assert np.isclose(env.last_full_obs[5], 1.0*0.1/5.0, atol=1e-6)

def test_boundary_terminates():
    env = gym.make("FreeFlyer-GoToPose-v0", disturbance_std=0.0).unwrapped; env.reset(seed=0)
    env.state[0] = 6.5   # x beyond boundary
    obs, r, term, trunc, info = env.step(0)
    assert term and r == pytest.approx(-10.0) and np.all(np.isfinite(env.last_full_obs))

def test_trackvel_segment_resample_and_meta():
    env = gym.make("FreeFlyer-TrackVel-v0").unwrapped; obs0, _ = env.reset(seed=0)
    for _ in range(200): obs, *_ = env.step(0)
    assert not np.allclose(obs[:3], obs0[:3])          # target changed at step 200
    m = ff.META["FreeFlyer-TrackVel-PO-v0"]
    assert m["hidden_idx"] == [14,15,16] and m["hidden_names"] == ["vx_b","vy_b","omega"]
    assert m["brake_actions"] == {"vx_b": (1,2), "vy_b": (3,4), "omega": (5,6)}
```

- [ ] **Step 2: Run to verify failure** — `.venv/bin/python -m pytest tests/test_freeflyer.py -q` → FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `FreeFlyerEnv` and `META` in `ctm_robotics/envs/freeflyer.py`** with the fixed values above. Store state as `self.state = np.array([x,y,theta,vx,vy,omega])`. `step()` in `trackvel` keeps `self._seg_start_pose` and `self._seg_step`. Registration at module bottom, mirroring `cartpole_po.py`. Do **not** edit `envs/__init__.py` (Task 7).
- [ ] **Step 4: Run tests** → PASS.
- [ ] **Step 5: Commit** — `git add ctm_robotics/envs/freeflyer.py tests/test_freeflyer.py && git commit -m "feat(envs): FreeFlyer GoToPose/TrackVel gym env with PO variants"`.

---

### Task 2: Trainer generalisation — tuple hidden states and per-eval checkpoints

**Files:**
- Modify: `ctm_robotics/training/ppo.py` (`_reset_hidden_for_dones` ~L155-180, `update` LSTM path ~L283-290, `train` eval block ~L420-428, `save` ~L440)
- Modify: `ctm_robotics/training/rollout_buffer.py` (`store_hidden_snapshot` L71-88)
- Test: `tests/test_trainer_hidden.py`

**Interfaces:**
- Consumes: policies whose hidden state is either `(tensor, list[tensor])` (CTM) or a `tuple[Tensor, ...]` of any length with the batch dimension at index 1 (LSTM, LSTM+Sync).
- Produces: `RolloutBuffer.store_hidden_snapshot(step, hidden)` stores a tuple of numpy arrays for any all-tensor tuple.
- Produces: `PPOTrainer.update()` LSTM path rebuilds `h0 = tuple(torch.FloatTensor(x).to(device) for x in stored)`.
- Produces: `PPOTrainer.eval_checkpoints: list[dict]` with keys `step: int`, `ret: float`, `policy_state: dict`; `save(path)` additionally writes `path[:-3] + "_evals.pt"` containing `{"eval_checkpoints": [...]}`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_trainer_hidden.py
import torch, numpy as np
from ctm_robotics.training.rollout_buffer import RolloutBuffer

def test_snapshot_three_tuple():
    buf = RolloutBuffer(n_steps=4, n_envs=2, obs_dim=3, action_dim=1, gamma=.99, gae_lambda=.95,
                        is_recurrent=True, continuous=False, device="cpu")
    hid = (torch.ones(1,2,5), torch.zeros(1,2,5), torch.full((8,2,5), 2.0))
    buf.store_hidden_snapshot(0, hid)
    snap = buf.hidden_snapshots[0]
    assert len(snap) == 3 and snap[2].shape == (8,2,5) and snap[2][0,0,0] == 2.0

def test_reset_tuple_hidden_partial():
    from ctm_robotics.training.ppo import PPOTrainer
    class P(torch.nn.Module):
        def init_hidden(self, b, d): return (torch.zeros(1,b,5), torch.zeros(1,b,5), torch.zeros(8,b,5))
    t = PPOTrainer.__new__(PPOTrainer); t.policy = P(); t.device = torch.device("cpu")
    hid = tuple(torch.full(s, 7.0) for s in [(1,4,5),(1,4,5),(8,4,5)])
    out = t._reset_hidden_for_dones(hid, np.array([False,False,True,False]), 4)
    for x in out:
        assert torch.all(x[:,2] == 0) and torch.all(x[:,[0,1,3]] == 7.0)
```

- [ ] **Step 2: Run to verify failure** → FAIL (`store_hidden_snapshot` ignores 3-tuples; reset unpacks 2 values).
- [ ] **Step 3: Implement.** In `store_hidden_snapshot`: if `isinstance(hidden, tuple) and all(isinstance(x, torch.Tensor) for x in hidden)` → store `tuple(x.detach().cpu().numpy().copy() ...)`; keep the CTM branch. In `_reset_hidden_for_dones`: branch on "all tensors" → `for x, fx in zip(hidden, fresh): x[:, i] = fx[:, i]`; keep CTM branch. In `update()` LSTM path replace `h_np, c_np = stored` with the tuple comprehension. In `train()` eval block append `{"step", "ret", "policy_state"}` (CPU clones) to `self.eval_checkpoints` (init in `__init__`). In `save()` write the `_evals.pt` file.
- [ ] **Step 4: Run full suite** `.venv/bin/python -m pytest tests -q` → all PASS (existing LSTM/CTM paths unaffected).
- [ ] **Step 5: Commit** — `git commit -am "feat(ppo): generic tuple hidden states + per-eval checkpoints"`.

---

### Task 3: LSTM+Sync and LSTM+Lin16 policy

**Files:**
- Create: `ctm_robotics/models/lstm_sync_policy.py`
- Test: `tests/test_lstm_sync_policy.py`

**Interfaces:**
- Consumes: `SynchronizationHead(d_model, n_synch_out, synch_window, synch_decay)` from `ctm_robotics/models/ctm.py` — `forward` accepts a `(batch, D, T)` tensor and returns `(batch, n_synch_out)`.
- Produces: `class LSTMSyncActorCritic(nn.Module)` with `__init__(self, obs_dim: int, action_dim: int, hidden_size: int = 64, n_layers: int = 1, readout: str = "sync", window: int = 8, n_pairs: int = 16, decay: float = 0.9)`; `readout ∈ {"sync", "lin16"}`.
- Hidden state: `(h, c, hist)` with `h, c: (n_layers, batch, hidden_size)`, `hist: (window, batch, hidden_size)` holding the last `window` values of `h[-1]` (zeros before the episode has produced them). For `readout="lin16"`, `window` is forced to 1 so the hidden tuple shape is uniform.
- Methods (same contract as `LSTMActorCritic`): `init_hidden(batch_size, device)`, `forward(obs, hidden) -> (logits, values, hidden)`, `get_action(obs, hidden)`, `evaluate_actions(obs_seq, actions_seq, hidden_state_0, dones_seq=None, tbptt_k=16)`, plus `get_representation() -> Tensor (batch, 16)` returning the detached last readout (mirrors `CTMActorCritic.get_sync_saliency`).
- Heads: 2-layer MLP `16→64→64→out`, orthogonal init gain 1.0 (same as CTM heads), so head capacity matches the CTM arms.
- `readout="sync"`: `self.readout = SynchronizationHead(hidden_size, n_pairs, window, decay)` applied to `hist` permuted to `(batch, hidden_size, window)`. `readout="lin16"`: `nn.Linear(hidden_size, 16)` applied to `h[-1]`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_lstm_sync_policy.py
import torch, pytest
from ctm_robotics.models.lstm_sync_policy import LSTMSyncActorCritic

@pytest.mark.parametrize("readout,window", [("sync",8),("sync",1),("lin16",8)])
def test_window_one_shape(readout, window):
    p = LSTMSyncActorCritic(obs_dim=5, action_dim=7, hidden_size=32, readout=readout, window=window)
    hid = p.init_hidden(3, torch.device("cpu"))
    assert len(hid) == 3 and hid[2].shape[0] == (1 if readout=="lin16" else window)
    logits, values, hid = p(torch.randn(3,5), hid)
    assert logits.shape == (3,7) and values.shape == (3,) and p.get_representation().shape == (3,16)

def test_hist_slides():
    p = LSTMSyncActorCritic(5, 7, hidden_size=8, window=4)
    hid = p.init_hidden(1, torch.device("cpu"))
    for _ in range(6): _, _, hid = p(torch.randn(1,5), hid)
    h, c, hist = hid
    assert torch.allclose(hist[-1,0], h[-1,0])          # newest h at the end
    assert not torch.allclose(hist[0], hist[-1])

def test_evaluate_actions_matches_forward():
    p = LSTMSyncActorCritic(5, 7, hidden_size=8, window=4); p.eval()
    obs = torch.randn(2, 10, 5); acts = torch.randint(0, 7, (2, 10))
    h0 = p.init_hidden(2, torch.device("cpu"))
    lp, ent, val = p.evaluate_actions(obs, acts, h0)
    assert lp.shape == (20,) and val.shape == (20,)
    hid = h0; step_lp = []
    for t in range(10):
        logits, v, hid = p(obs[:, t], hid)
        step_lp.append(torch.distributions.Categorical(logits=logits).log_prob(acts[:, t]))
    assert torch.allclose(torch.stack(step_lp, 1).reshape(-1), lp, atol=1e-5)
```

- [ ] **Step 2: Run to verify failure** → FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `LSTMSyncActorCritic`** in `ctm_robotics/models/lstm_sync_policy.py`. `evaluate_actions` mirrors `LSTMActorCritic.evaluate_actions` (per-step loop, mask reset on `dones_seq` applied to `h, c, hist`, detach every `tbptt_k`), rolling `hist = torch.cat([hist[1:], h[-1:]], 0)` each step.
- [ ] **Step 4: Run tests** → PASS.
- [ ] **Step 5: Commit** — `git add ctm_robotics/models/lstm_sync_policy.py tests/test_lstm_sync_policy.py && git commit -m "feat(models): LSTM+Sync / LSTM+Lin16 actor-critic"`.

---

### Task 4: CTM readout and gating options

**Files:**
- Modify: `ctm_robotics/models/ctm_core.py` (`__init__` signature + `forward`)
- Modify: `ctm_robotics/models/ctm.py` (`CTMActorCritic.__init__` ~L288-315: pass-through kwargs)
- Test: `tests/test_ctm_variants.py`

**Interfaces:**
- Produces: `CTMCore.__init__(..., use_post_norm: bool = True, readout: str = "sync", gated: bool = False)`; `readout ∈ {"sync", "linear"}`.
- `readout="linear"`: `self.lin_readout = nn.Linear(d_model, n_synch_out)`; `forward` returns `self.lin_readout(post_act_last_tick)` in place of the sync representation (shape unchanged `(batch, n_synch_out)`); `self.sync_head` still constructed (so state dict keys stay) but not used in forward.
- `gated=True`: `self.gate = nn.Linear(2*d_model, d_model)` (bias init to +1.0 so the gate starts ≈ open). At the end of `forward`, with `prev = post_list[-1]` (carried from the previous env step) and `new = tick_post_acts[-1]`: `z = sigmoid(self.gate(cat([prev, new], -1)))`, `carry = z*new + (1-z)*prev`, and `new_post_list[-1] = carry`. Document in the docstring that the gate alters the last window element used by the sync head.
- Produces: `CTMActorCritic.__init__(..., use_post_norm: bool = True, readout: str = "sync", gated: bool = False)` forwarded to `CTMCore`.
- Existing behaviour with defaults is bit-identical (existing checkpoints still load: `tests/test_ctm_backcompat.py` must stay green).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_ctm_variants.py
import torch, pytest
from ctm_robotics.models.ctm_core import CTMCore
from ctm_robotics.models.ctm import CTMActorCritic
KW = dict(d_model=32, synapse_hidden=32, synapse_depth=2, memory_length=10, nlm_hidden=4,
          nlm_depth=2, n_synch_out=16, synch_window=8, synch_decay=0.9, n_ticks=5, input_hidden=32)

def test_linear_readout_shape_and_bypasses_sync():
    core = CTMCore(obs_dim=4, readout="linear", **KW)
    hid = core.init_hidden(2, torch.device("cpu"))
    rep, _ = core(torch.randn(2,4), hid)
    assert rep.shape == (2,16)
    assert core.sync_head.proj.weight.grad is None
    rep.sum().backward()
    assert core.sync_head.proj.weight.grad is None and core.lin_readout.weight.grad is not None

def test_gated_changes_carry():
    torch.manual_seed(0)
    a = CTMCore(obs_dim=4, gated=False, **KW); b = CTMCore(obs_dim=4, gated=True, **KW)
    b.load_state_dict(a.state_dict(), strict=False)
    with torch.no_grad(): b.gate.bias.fill_(-5.0)       # gate ≈ closed → carry ≈ prev
    hid_a = a.init_hidden(1, torch.device("cpu")); hid_b = b.init_hidden(1, torch.device("cpu"))
    x = torch.randn(1,4)
    _, (_, pl_a) = a(x, hid_a); _, (_, pl_b) = b(x, hid_b)
    assert not torch.allclose(pl_a[-1], pl_b[-1])
    assert torch.allclose(pl_b[-1], hid_b[1][-1], atol=1e-2)

def test_gated_statedict_keys():
    sd = CTMActorCritic(4, 2, gated=False, **KW).state_dict()
    with pytest.raises(RuntimeError):
        CTMActorCritic(4, 2, gated=True, **KW).load_state_dict(sd, strict=True)

def test_post_norm_passthrough():
    m = CTMActorCritic(4, 2, use_post_norm=False, **KW)
    assert isinstance(m.post_norm, torch.nn.Identity)
```

- [ ] **Step 2: Run to verify failure** → FAIL (`unexpected keyword 'readout'`).
- [ ] **Step 3: Implement** the kwargs in `CTMCore` and pass-through in `CTMActorCritic` (also forward `use_post_norm`, which is currently dropped).
- [ ] **Step 4: Run full suite** → PASS including `tests/test_ctm_backcompat.py`.
- [ ] **Step 5: Commit** — `git commit -am "feat(ctm): linear readout and gated cross-step carry options"`.

---

### Task 5: Decodability controls and performance-matched checkpoint selection

**Files:**
- Modify: `ctm_robotics/analysis/decodability.py` (append functions)
- Create: `ctm_robotics/analysis/controls.py`
- Test: `tests/test_controls.py`

**Interfaces:**
- Produces in `decodability.py`: `project_pca(z: np.ndarray, k: int = 16) -> np.ndarray` (fit PCA on `z`, return `(T,k)`; raise `ValueError` if `z.shape[0] < k` or `z.shape[1] < k`); `project_random(z, k=16, seed=0) -> np.ndarray` (Gaussian matrix `(D,k)/sqrt(D)`); `mlp_probe_r2_cv(z, hidden_vars: dict, hidden: int = 64, n_splits: int = 5) -> dict[name, {"r2_cv", "r2_cv_std"}]` using `sklearn.neural_network.MLPRegressor(hidden_layer_sizes=(hidden,hidden), max_iter=500, random_state=0)` with the same `KFold(5, shuffle=True, random_state=0)`.
- Produces in `controls.py`: `select_matched(evals_a: list[dict], evals_b: list[dict]) -> tuple[int, int]` where each list is the `eval_checkpoints` list from Task 2; target `= min(max ret_a, max ret_b)`; returns indices of the checkpoints whose `ret` is closest to target in each list (ties → later step). `gate1(delta_arm: dict[str,float], delta_ctrl: dict[str,float], ret_arm: float, ret_lstm: float, ratio: float = 2.0, floor: float = 0.20, ret_frac: float = 0.9) -> dict` returning `{"pass": bool, "return_ok": bool, "decod_ok": bool, "mean_delta_arm": float, "mean_delta_ctrl": float}` implementing spec Gate 1 exactly (means over the hidden-variable dict values).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_controls.py
import numpy as np, pytest
from ctm_robotics.analysis.decodability import project_pca, project_random, mlp_probe_r2_cv, linear_decodability
from ctm_robotics.analysis.controls import select_matched, gate1

def test_pca_too_few_samples():
    with pytest.raises(ValueError): project_pca(np.random.randn(10, 64), k=16)

def test_projections_shape():
    z = np.random.randn(500, 64)
    assert project_pca(z).shape == (500,16) and project_random(z, seed=1).shape == (500,16)

def test_mlp_probe_recovers_nonlinear_target():
    rng = np.random.default_rng(0); z = rng.normal(size=(2000, 4)); y = np.sin(z[:,0]) * z[:,1]
    lin = linear_decodability(z, {"y": y})["y"]["r2_cv"]; mlp = mlp_probe_r2_cv(z, {"y": y})["y"]["r2_cv"]
    assert mlp > lin + 0.3

def test_select_matched():
    a = [{"step":1,"ret":10.},{"step":2,"ret":50.},{"step":3,"ret":80.}]
    b = [{"step":1,"ret":20.},{"step":2,"ret":45.},{"step":3,"ret":52.}]
    assert select_matched(a, b) == (1, 2)      # target = min(80,52)=52 → a:50 (idx1), b:52 (idx2)

def test_gate1_floor_blocks_tiny_denominator():
    d_arm = {"vx_b":.05,"vy_b":.05,"omega":.05}; d_ctrl = {"vx_b":.01,"vy_b":.01,"omega":.01}
    assert gate1(d_arm, d_ctrl, ret_arm=100, ret_lstm=100)["pass"] is False
    d_arm = {k: .3 for k in d_arm}
    assert gate1(d_arm, d_ctrl, ret_arm=91, ret_lstm=100)["pass"] is True
    assert gate1(d_arm, d_ctrl, ret_arm=89, ret_lstm=100)["pass"] is False
```

- [ ] **Step 2: Run to verify failure** → FAIL.
- [ ] **Step 3: Implement** the four functions. `project_pca` uses `sklearn.decomposition.PCA(n_components=k, random_state=0)`.
- [ ] **Step 4: Run tests** → PASS.
- [ ] **Step 5: Commit** — `git add ctm_robotics/analysis/decodability.py ctm_robotics/analysis/controls.py tests/test_controls.py && git commit -m "feat(analysis): PCA/random projection controls, MLP probe, matched checkpoints, Gate 1"`.

---

### Task 6: Causal intervention harness

**Files:**
- Create: `ctm_robotics/analysis/intervention.py`
- Test: `tests/test_intervention.py`

**Interfaces:**
- Consumes: any policy with attribute `actor_head: nn.Module` whose input is the representation `z` (true for `CTMActorCritic`, `LSTMSyncActorCritic`, `LSTMActorCritic`), and a recorded dataset `z: (T, D)`, `logits: (T, A)`.
- Produces: `ridge_direction(z: np.ndarray, y: np.ndarray) -> np.ndarray` unit-norm `(D,)` ridge weight vector (alpha 1e-2).
- Produces: `action_shift(actor_head: nn.Module, z: np.ndarray, w: np.ndarray, deltas: list[float], brake_pair: tuple[int,int]) -> dict` — for each `delta`, compute `logits(z + delta*w) - logits(z)` and return `{"deltas": [...], "mean_shift": [...], "sign_consistency": [...]}` where `shift = Δlogit[dec] - Δlogit[inc]` with `(inc, dec) = brake_pair` and `sign_consistency = mean(shift > 0)` for `delta > 0`, `mean(shift < 0)` for `delta < 0`. Interpretation: pushing the decoded velocity up should favour the braking action.
- Produces: `run_intervention(policy, z, hidden_vars: dict, brake_actions: dict, deltas=(−2,−1,−0.5,0.5,1,2)) -> dict[var, action_shift output]` convenience wrapper (deltas are in units of the std of `z @ w`).

- [ ] **Step 1: Write failing tests**

```python
# tests/test_intervention.py
import numpy as np, torch
from ctm_robotics.analysis.intervention import ridge_direction, action_shift

def test_ridge_direction_unit_and_aligned():
    rng = np.random.default_rng(0); z = rng.normal(size=(1000, 8)); y = 3*z[:,2] + 0.1*rng.normal(size=1000)
    w = ridge_direction(z, y)
    assert np.isclose(np.linalg.norm(w), 1.0) and abs(w[2]) > 0.95

def test_action_shift_sign_consistency_on_known_head():
    # head: logit[dec] = +z·w, logit[inc] = -z·w  → pushing along w must favour dec
    w = np.zeros(4); w[0] = 1.0
    head = torch.nn.Linear(4, 7, bias=False)
    with torch.no_grad(): head.weight.zero_(); head.weight[2,0] = 1.0; head.weight[1,0] = -1.0
    z = np.random.default_rng(0).normal(size=(50, 4))
    out = action_shift(head, z, w, deltas=[1.0, -1.0], brake_pair=(1, 2))
    assert out["sign_consistency"] == [1.0, 1.0] and out["mean_shift"][0] > 0 > out["mean_shift"][1]
```

- [ ] **Step 2: Run to verify failure** → FAIL.
- [ ] **Step 3: Implement** in `ctm_robotics/analysis/intervention.py` (torch no_grad; `deltas` scaled by `std(z @ w)` inside `run_intervention`, raw in `action_shift`).
- [ ] **Step 4: Run tests** → PASS.
- [ ] **Step 5: Commit** — `git add ctm_robotics/analysis/intervention.py tests/test_intervention.py && git commit -m "feat(analysis): causal intervention harness (ridge direction, action shift)"`.

---

### Task 7: Registration, CLI flags, Phase 1 scripts, smoke test

Depends on Tasks 1–6 merged.

**Files:**
- Modify: `ctm_robotics/envs/__init__.py` (import `freeflyer` so registration runs)
- Modify: `ctm_robotics/models/__init__.py` (export `LSTMSyncActorCritic`)
- Modify: `ctm_robotics/config.py` (env ids, `AGENTS` entries, `LSTMConfig` fields)
- Modify: `run_comparison.py` (`ENV_MAP`, `OBS_NAMES`, `_make_single_env`, `make_env` PO mapping in `envs/cartpole_po.py` is **not** needed — FreeFlyer ids are registered with gym so `gym.make` works; `train_agent` branches; CLI flags)
- Create: `scripts/phase1_collect.py`, `scripts/phase1_analyze.py`, `scripts/phase1_sweep_lstm.sh`, `scripts/phase1_matrix.sh`
- Test: `tests/test_phase1_smoke.py`

**Interfaces:**
- `config.py`: add `FF_GTP_FULL = "FreeFlyer-GoToPose-v0"`, `FF_GTP_PO = "FreeFlyer-GoToPose-PO-v0"`, `FF_TV_FULL = "FreeFlyer-TrackVel-v0"`, `FF_TV_PO = "FreeFlyer-TrackVel-PO-v0"`. `AGENTS` gains `"ppo_lstm_lin16"`, `"ppo_lstm_sync"`, `"ppo_ctm_nosync"`, `"ppo_ctm_gated"` (all `algo="ppo"`). `LSTMConfig` gains `lr: float = 3e-4`, `seq_len: int = 16`, `n_epochs: int = 1`, `sync_window: int = 8`.
- `run_comparison.py`: `ENV_MAP` gains `"ff_gtp_full"`, `"ff_gtp_po"`, `"ff_tv_full"`, `"ff_tv_po"`; `OBS_NAMES` from `freeflyer.META[...]["obs_names"]`. New flags `--lstm-hidden`, `--lstm-seq-len`, `--lstm-lr`, `--sync-window`, `--ctm-no-post-norm` (set module-level overrides like `_LSTM_N_EPOCHS`). `train_agent` branches:
  - `ppo_lstm` uses `LSTMConfig` lr/seq_len/n_epochs (CLI overrides win).
  - `ppo_lstm_lin16` / `ppo_lstm_sync`: `LSTMSyncActorCritic(obs_dim, action_dim, hidden_size, readout="lin16"/"sync", window=sync_window)`, same `PPOConfig` as `ppo_lstm`, `is_recurrent=True`.
  - `ppo_ctm_nosync`: `CTMActorCritic(..., readout="linear")`; `ppo_ctm_gated`: `CTMActorCritic(..., gated=True)`; both with the existing `ctm_ppo` config block.
  - Results path unchanged: `{results_dir}/{agent}_{env}.pt`, `.json`, `_evals.pt`.
- `scripts/phase1_collect.py --results-dir R --agent A --env E --n-steps 10000 --ckpt best|matched:<return> --out Z.npz`: loads the policy (best state, or the `_evals.pt` checkpoint closest to the given return), rolls out with `disturbance_std` as in training, saves `npz` with `z (T,16 or hidden)`, `full_obs (T,obs_dim)`, `logits (T,A)`, `hidden (T,3)`, `visible_idx`, `hidden_idx`, `hidden_names`, `brake_actions` (json string). Representation getter: `get_sync_saliency()` for CTM arms, `get_representation()` for LSTM-sync arms, `h[-1]` for `ppo_lstm`.
- `scripts/phase1_analyze.py --results-root results/phase1 --task ff_tv_po --seeds 42 123 456 --out results/phase1/ff_tv_po/gate1.json`: for each arm × seed, calls `phase1_collect` logic for the best checkpoint and for the matched checkpoint (matched against `ppo_lstm`), computes `linear_decodability` with `visible_vars = full_obs[:, visible_idx]`, PCA-16 and random-16 controls on `ppo_lstm` h_t, `mlp_probe_r2_cv`, `run_intervention`, then `gate1(...)` per sync arm; writes JSON + a markdown table `gate1.md` with columns: arm, mean return ± std, mean ΔR² (ridge), mean ΔR² matched, MLP-probe R², sign-consistency at δ=+1, Gate 1 pass.
- `scripts/phase1_sweep_lstm.sh`: 8 configs `hidden∈{64,128} × seq_len∈{16,64} × n_epochs∈{1,4}` on `ff_tv_po`, seed 42, writing to `results/phase1/sweep_lstm/h{H}_s{S}_e{E}/`; runs 8 in parallel via `xargs -P 8`.
- `scripts/phase1_matrix.sh TASK STEPS`: 7 arms × seeds `42 123 456` → `results/phase1/{TASK}/{arm}/s{seed}/`, `xargs -P 8`, LSTM arms use the best sweep config (passed as env vars `LSTM_H LSTM_SEQ LSTM_EPOCHS`).

- [ ] **Step 1: Write failing smoke test**

```python
# tests/test_phase1_smoke.py
import subprocess, sys, os, pytest
PY = sys.executable
ARMS = ["ppo_mlp","ppo_lstm","ppo_lstm_lin16","ppo_lstm_sync","ppo_ctm","ppo_ctm_nosync","ppo_ctm_gated"]

@pytest.mark.parametrize("arm", ARMS)
def test_arm_trains_two_rollouts(tmp_path, arm):
    r = subprocess.run([PY, "run_comparison.py", "--agents", arm, "--envs", "ff_tv_po", "--steps", "1200",
                        "--seed", "1", "--results-dir", str(tmp_path), "--no-ctm-analysis", "--quiet"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert os.path.exists(tmp_path / f"{arm}_FreeFlyer_TrackVel_PO_v0_evals.pt")
```

(Set `eval_every` so at least one eval happens within 1200 steps: pass `--eval-every 400` — add this flag too.)

- [ ] **Step 2: Run to verify failure** → FAIL (unknown agent / env).
- [ ] **Step 3: Implement registrations, flags, `train_agent` branches.**
- [ ] **Step 4: Run smoke test** `.venv/bin/python -m pytest tests/test_phase1_smoke.py -q` → 7 PASS. Run full suite → PASS.
- [ ] **Step 5: Implement `scripts/phase1_collect.py`, `scripts/phase1_analyze.py`, the two shell scripts.** Verify `phase1_analyze.py` end-to-end on the smoke outputs of two arms (`ppo_lstm`, `ppo_lstm_sync`) in a tmp results root: it must produce `gate1.json` and `gate1.md` without error (numbers meaningless at 1200 steps).
- [ ] **Step 6: Commit** — `git add -A && git commit -m "feat(phase1): register FreeFlyer + new arms, CLI flags, collect/analyze/sweep scripts"`.

---

### Task 8: Timing pass and step budgets (execution, no new code)

- [ ] **Step 1:** For each of the 7 arms run `run_comparison.py --agents ARM --envs ff_tv_po --steps 20000 --seed 1 --results-dir results/phase1/timing2/ARM --eval-every 100000 --no-ctm-analysis --quiet --device cpu` (CTM arms add `--ctm-n-steps 100`; `-P 4`), record train-only wall seconds from stdout (`Done in Ns`); time one 20-episode evaluation of `ppo_ctm` and `ppo_lstm` separately. (`--device cpu` is the default; `--device cuda` opts in.)
- [ ] **Step 2:** Compute steps/s per arm; choose `STEPS_TV` so the slowest arm finishes ≤ 10 h; cap at 1,000,000; floor 300,000. Same for `ff_gtp_po` with a 5-arm sample if time permits, else reuse.
- [ ] **Step 3:** Write `results/phase1/budgets.json` `{"ff_tv_po": STEPS, "ff_gtp_po": STEPS, "steps_per_sec": {...}}` and commit it (results dir is gitignored → commit under `docs/superpowers/plans/phase1-budgets.json` instead).

### Task 9: Run Phase 1 (execution)

- [ ] **Step 1:** `bash scripts/phase1_sweep_lstm.sh STEPS_TV` → pick the config with the best mean best-checkpoint return; record in `docs/superpowers/plans/phase1-budgets.json` under `"lstm_best"`.
- [ ] **Step 2:** `LSTM_H=.. LSTM_SEQ=.. LSTM_EPOCHS=.. bash scripts/phase1_matrix.sh ff_tv_po STEPS_TV`.
- [ ] **Step 3:** `.venv/bin/python scripts/phase1_analyze.py --results-root results/phase1 --task ff_tv_po --seeds 42 123 456 --out results/phase1/ff_tv_po/gate1.json`; copy `gate1.md` into `docs/superpowers/specs/2026-11-04-readable-belief-states-design.md` §2 as "Gate 1 result (date)".
- [ ] **Step 4:** If the matrix finished within budget: repeat Steps 2–3 for `ff_gtp_po`; then CartPole-PO new arms only (`ppo_lstm_lin16 ppo_lstm_sync ppo_ctm_nosync ppo_ctm_gated`, 3 seeds, 300k steps, reusing `results/cartpole_nticks20_s{seed}` for the old arms).
- [ ] **Step 5:** Report Gate 1 outcome per spec §2 (which arms pass; which paper framing follows).

---

## Self-review notes

- Spec coverage: env (T1), arms (T3, T4), tuned LSTM (T7 flags + T9 sweep), controls incl. PCA/random/MLP/matched (T5), causal intervention (T6), tick progression — **gap**: CTM per-tick decodability already exists via `capture_ticks` in `CTMCore` and `run_interp_analysis.py`; `phase1_analyze.py` should call `core(obs, hidden, capture_ticks=True)` for CTM arms and report ΔR² per tick — added to T7 Step 5 interface as an optional `tick_delta_r2` field; low priority.
- Type consistency: hidden tuple `(h, c, hist)` used in T2 tests and T3; `eval_checkpoints` dict keys `step/ret/policy_state` used in T2, T5, T7; `META["brake_actions"]` tuple order `(inc, dec)` used in T1 and T6.
- Parallelism: T1–T6 touch disjoint files; T7 merges. Recommended: T1, T2+T3 (same worker, sequential), T4, T5+T6 as four parallel workers in worktrees.
