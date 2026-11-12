"""
scripts/phase1_collect.py — roll out a trained Phase 1 policy and save its
representation alongside ground-truth observations for decodability analysis.

    python scripts/phase1_collect.py --results-dir R --agent A --env ff_tv_po \
        --n-steps 10000 --ckpt best|matched:<return> --out Z.npz

Architecture sizes (LSTM hidden, sync window, CTM post_norm) are read back from
the checkpoint's state dict, so no training flags need to be repeated.
Runs trained with scripts/cleanrl_ppo_ff.py (best.pt / final.pt / evals.pt in --results-dir)
are detected automatically; --agent still names the arm (ppo_lstm, ppo_ctm, ...).

Rollouts use a fixed env/action-sampling seed (default 0, also what
phase1_analyze.py uses) so every arm and checkpoint is evaluated on the same
env seed for comparability; episodes after the first continue the env's RNG.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gymnasium as gym  # noqa: E402
import ctm_robotics.config as C  # noqa: E402
from ctm_robotics.envs.freeflyer import META  # noqa: E402
from ctm_robotics.models import (  # noqa: E402
    LSTMActorCritic, LSTMSyncActorCritic, CTMActorCritic)
from ctm_robotics.analysis.controls import _closest  # noqa: E402
from run_comparison import ENV_MAP, _ctm_kwargs  # noqa: E402

CTM_ARMS = ("ppo_ctm", "ppo_ctm_nosync", "ppo_ctm_gated")
LSTM_SYNC_ARMS = ("ppo_lstm_lin16", "ppo_lstm_sync")


def is_cleanrl(results_dir):
    """CleanRL layout (scripts/cleanrl_ppo_ff.py): best.pt / final.pt / curve.json [/ evals.pt]."""
    return os.path.exists(os.path.join(results_dir, "best.pt"))


def _unwrap(sd):
    """Strip the cleanrl_ppo_ff adapter prefixes (TwoTrunk actor_net., StatelessWrap/LSTMWrap inner.)."""
    if any(k.startswith("actor_net.") for k in sd):
        sd = {k[len("actor_net."):]: v for k, v in sd.items() if k.startswith("actor_net.")}
    if all(k.startswith("inner.") for k in sd):
        sd = {k[len("inner."):]: v for k, v in sd.items()}
    # CTMActorCritic.state_dict() strips "core." only when called at top level; nested saves keep it
    return {(k[len("core."):] if k.startswith("core.") else k): v for k, v in sd.items()}


def ckpt_path(results_dir, agent, env_id):
    if is_cleanrl(results_dir):
        return os.path.join(results_dir, "best.pt")
    return os.path.join(results_dir, f"{agent}_{env_id.replace('-', '_')}.pt")


def load_evals(results_dir, agent, env_id):
    """[{step, ret, policy_state}, ...]. CleanRL runs without evals.pt fall back to {best, final}."""
    if is_cleanrl(results_dir):
        ev = os.path.join(results_dir, "evals.pt")
        if os.path.exists(ev):
            evals = torch.load(ev, map_location="cpu", weights_only=False)["eval_checkpoints"]
        else:
            best = torch.load(os.path.join(results_dir, "best.pt"), map_location="cpu", weights_only=False)
            final = torch.load(os.path.join(results_dir, "final.pt"), map_location="cpu", weights_only=False)
            with open(os.path.join(results_dir, "curve.json")) as f:
                final_ret = json.load(f)["returns"][-1]
            evals = [{"step": best["step"], "ret": best["return"], "policy_state": best["policy_state"]},
                     {"step": final["step"], "ret": final_ret, "policy_state": final["policy_state"]}]
        return [dict(e, policy_state=_unwrap(e["policy_state"])) for e in evals]
    path = ckpt_path(results_dir, agent, env_id)[:-3] + "_evals.pt"
    return torch.load(path, map_location="cpu", weights_only=False)["eval_checkpoints"]


def _select_state(results_dir, agent, env_id, ckpt):
    if ckpt == "best":
        sd = torch.load(ckpt_path(results_dir, agent, env_id), map_location="cpu",
                        weights_only=False)["policy_state"]
        return _unwrap(sd) if is_cleanrl(results_dir) else sd
    assert ckpt.startswith("matched:"), ckpt
    evals = load_evals(results_dir, agent, env_id)
    return evals[_closest(evals, float(ckpt.split(":", 1)[1]))]["policy_state"]


def build_policy(agent, obs_dim, action_dim, sd):
    if agent == "ppo_lstm":
        head_hidden = sd["actor_head.0.weight"].shape[0] if "actor_head.0.weight" in sd else 0
        hidden = sd["lstm.weight_hh_l0"].shape[1]
        head_in = sd["actor_head.0.weight" if head_hidden else "actor_head.weight"].shape[1]
        return LSTMActorCritic(obs_dim, action_dim, hidden_size=hidden,
                               n_layers=C.LSTM.n_layers, head_hidden=head_hidden,
                               skip_to_heads=head_in == 2 * hidden)
    if agent in LSTM_SYNC_ARMS:
        sync = agent == "ppo_lstm_sync"
        hidden = sd["lstm.weight_hh_l0"].shape[1]
        return LSTMSyncActorCritic(
            obs_dim, action_dim, hidden_size=hidden,
            n_layers=C.LSTM.n_layers, readout="sync" if sync else "lin16",
            window=sd["readout.decays"].shape[0] if sync else 1,
            skip_to_heads=sd["actor_head.0.weight"].shape[1] == 16 + hidden)
    if agent in CTM_ARMS:
        return CTMActorCritic(obs_dim, action_dim, **_ctm_kwargs(),
                              use_post_norm="post_norm.weight" in sd,
                              readout="linear" if agent == "ppo_ctm_nosync" else "sync",
                              gated=agent == "ppo_ctm_gated")
    raise ValueError(f"Unknown agent: {agent}")


def load_policy(results_dir, agent, env_id, ckpt="best"):
    sd = _select_state(results_dir, agent, env_id, ckpt)
    env = gym.make(env_id)
    policy = build_policy(agent, env.observation_space.shape[0], env.action_space.n, sd)
    env.close()
    policy.load_state_dict(sd)
    return policy.eval()


def collect(policy, agent, env_id, n_steps=10_000, seed=0):
    """Roll out with sampled actions; returns dict of arrays (see module doc).

    For ppo_ctm also records `tick_z` (T, n_ticks, n_synch_out) — per-tick sync.
    """
    meta = META[env_id]
    torch.manual_seed(seed)   # action sampling: same ckpt + seed -> same rollout
    env = gym.make(env_id)   # default disturbance_std, as in training
    obs, _ = env.reset(seed=seed)
    hidden = policy.init_hidden(1, torch.device("cpu"))
    zs, full_obs, logits_hist, ticks, extras = [], [], [], [], []
    for _ in range(n_steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        full_obs.append(env.unwrapped.last_full_obs.copy())
        with torch.no_grad():
            if agent == "ppo_ctm":
                rep, hidden, tick_syncs = policy.core(obs_t, hidden, capture_ticks=True)
                logits = policy.actor_head(rep)
                ticks.append(torch.stack(tick_syncs, dim=1)[0].numpy())
            else:
                logits, _, hidden = policy(obs_t, hidden)
            if agent in CTM_ARMS:
                z = policy.get_sync_saliency()
            elif agent in LSTM_SYNC_ARMS:
                z = policy.get_representation()
            else:   # ppo_lstm: h_t of the last layer
                z = hidden[0][-1]
            action = torch.distributions.Categorical(logits=logits).sample().item()
        zs.append(z[0].numpy())
        if getattr(policy, "skip_to_heads", False):   # fixed context the heads read after z
            with torch.no_grad():
                extras.append(policy.encoder(obs_t)[0].numpy())
        logits_hist.append(logits[0].numpy())
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            obs, _ = env.reset()
            hidden = policy.init_hidden(1, torch.device("cpu"))
    env.close()
    full_obs = np.array(full_obs)
    out = {
        "z": np.array(zs),
        "full_obs": full_obs,
        "logits": np.array(logits_hist),
        "hidden": full_obs[:, meta["hidden_idx"]],
        "visible_idx": np.array(meta["visible_idx"]),
        "hidden_idx": np.array(meta["hidden_idx"]),
        "hidden_names": np.array(meta["hidden_names"]),
        "brake_actions": json.dumps(meta["brake_actions"]),
    }
    if extras:
        out["head_extra"] = np.array(extras)
    if ticks:
        out["tick_z"] = np.array(ticks)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", required=True)
    p.add_argument("--agent", required=True)
    p.add_argument("--env", required=True, help="ENV_MAP key, e.g. ff_tv_po")
    p.add_argument("--n-steps", type=int, default=10_000)
    p.add_argument("--ckpt", default="best", help="best | matched:<return>")
    p.add_argument("--seed", type=int, default=0,
                   help="env reset + action-sampling seed; fixed at 0 by default so all "
                        "arms/checkpoints are rolled out on the same env seed (comparability)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    env_id = ENV_MAP[a.env]
    policy = load_policy(a.results_dir, a.agent, env_id, a.ckpt)
    np.savez(a.out, **collect(policy, a.agent, env_id, a.n_steps, a.seed))
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
