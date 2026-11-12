"""CleanRL-style recurrent PPO (``ppo_atari_lstm`` layout) for the FreeFlyer tasks.

Same trainer that established learnability on Sokoban-Lite in ctm-planning
(``scripts/cleanrl_ppo_rnn.py``): env-slice minibatches replaying the full
rollout from the stored initial hidden state, bootstrap of gamma*V(final_obs) on
time-limit truncation, reward scaling, clipped value loss, per-minibatch
advantage normalisation, global grad clip. The repo policies are plugged in
unchanged: ``mlp`` (MLPActorCritic), ``lstm`` (LSTMActorCritic, Phase 1 tuned
layout) and the three CTM arms (CTMActorCritic ``sync`` / ``linear`` readout /
gated), so a CTM failure here cannot be attributed to the home-grown trainer's
CTM-only update path (``ppo_loss_chunked``: one trajectory per gradient step).

Eval protocol matches ``PPOTrainer.evaluate``: 20 episodes, reset seeds
9999+ep, sampled actions (greedy also logged).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ctm_robotics.envs  # noqa: F401,E402 — registers FreeFlyer ids
import ctm_robotics.config as C  # noqa: E402
from ctm_robotics.envs.cartpole_po import make_vec_env  # noqa: E402
from ctm_robotics.models import CTMActorCritic, LSTMActorCritic, MLPActorCritic  # noqa: E402

KINDS = ("mlp", "lstm", "ctm", "ctm_nosync", "ctm_gated")
TASKS = {"ff_tv_drop": C.FF_TV_DROP, "ff_tv_drop97": C.FF_TV_DROP97,
         "ff_tv_po": C.FF_TV_PO, "ff_tv_full": C.FF_TV_FULL}


# ── hidden-state tree utilities (batch dim 0 everywhere) ─────────────────────

def tree_map(fn, *trees):
    t0 = trees[0]
    if isinstance(t0, torch.Tensor):
        return fn(*trees)
    if isinstance(t0, (list, tuple)):
        out = [tree_map(fn, *sub) for sub in zip(*trees)]
        return type(t0)(out) if isinstance(t0, tuple) else out
    raise TypeError(type(t0))


def tree_detach(h):
    return tree_map(lambda x: x.detach(), h)


def tree_index(h, idx):
    return tree_map(lambda x: x[idx], h)


def tree_reset(h, fresh, done):
    """Replace batch rows of ``h`` where ``done`` (B,) is set with ``fresh``."""
    def _f(x, f):
        m = (done > 0.5).view(-1, *([1] * (x.dim() - 1)))
        return torch.where(m, f, x)
    return tree_map(_f, h, fresh)


# ── policy adapters: forward(obs, hidden) -> (logits, value, hidden), batch-first hidden ──

class StatelessWrap(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def init_hidden(self, batch_size, device):
        return torch.zeros(batch_size, 1, device=device)

    def forward(self, obs, hidden):
        logits, value = self.inner(obs)
        return logits, value, hidden


class LSTMWrap(nn.Module):
    """LSTMActorCritic keeps hidden as (n_layers, B, H); store it batch-first."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def init_hidden(self, batch_size, device):
        return tuple(x.transpose(0, 1).contiguous() for x in self.inner.init_hidden(batch_size, device))

    def forward(self, obs, hidden):
        h = tuple(x.transpose(0, 1).contiguous() for x in hidden)
        logits, value, h = self.inner(obs, h)
        return logits, value, tuple(x.transpose(0, 1).contiguous() for x in h)


class TwoTrunk(nn.Module):
    """Separate actor and critic networks; hidden = (actor_hidden, critic_hidden)."""

    def __init__(self, actor, critic):
        super().__init__()
        self.actor_net = actor
        self.critic_net = critic

    def init_hidden(self, batch_size, device):
        return (self.actor_net.init_hidden(batch_size, device),
                self.critic_net.init_hidden(batch_size, device))

    def forward(self, obs, hidden):
        ha, hc = hidden
        logits, _, ha = self.actor_net(obs, ha)
        _, value, hc = self.critic_net(obs, hc)
        return logits, value, (ha, hc)


def ctm_kwargs():
    return dict(
        d_model=C.CTM.d_model, synapse_hidden=C.CTM.synapse_hidden,
        synapse_depth=C.CTM.synapse_depth, memory_length=C.CTM.memory_length,
        nlm_hidden=C.CTM.nlm_hidden, nlm_depth=C.CTM.nlm_depth,
        n_synch_out=C.CTM.n_synch_out, synch_window=C.CTM.synch_window,
        synch_decay=C.CTM.synch_decay, n_ticks=C.CTM.n_ticks,
        input_hidden=C.CTM.input_hidden,
    )


def build_actor(kind, obs_dim, n_actions, args):
    if kind == "mlp":
        return StatelessWrap(MLPActorCritic(obs_dim, n_actions, hidden_sizes=C.MLP.hidden_sizes))
    if kind == "lstm":
        return LSTMWrap(LSTMActorCritic(obs_dim, n_actions, hidden_size=args.lstm_hidden,
                                        head_hidden=args.lstm_head_hidden, encoder_act="tanh",
                                        skip_to_heads=bool(args.lstm_skip_to_heads)))
    kw = ctm_kwargs()
    if args.ctm_n_ticks is not None:
        kw["n_ticks"] = args.ctm_n_ticks
    return CTMActorCritic(obs_dim, n_actions, **kw,
                          use_post_norm=not args.ctm_no_post_norm, init_scheme=args.ctm_init,
                          readout="linear" if kind == "ctm_nosync" else "sync",
                          gated=kind == "ctm_gated")


@torch.no_grad()
def evaluate(agent, env, n_episodes, device, greedy):
    rets = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep + 9999)
        hidden = agent.init_hidden(1, device)
        done, ep_ret = False, 0.0
        while not done:
            logits, _, hidden = agent(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0), hidden)
            a = logits.argmax(-1) if greedy else Categorical(logits=logits).sample()
            obs, r, term, trunc, _ = env.step(int(a.item()))
            ep_ret += float(r)
            done = bool(term or trunc)
        rets.append(ep_ret)
    return float(np.mean(rets)), float(np.std(rets))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="ff_tv_drop", choices=list(TASKS))
    ap.add_argument("--kind", default="ctm", choices=KINDS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total_steps", type=int, default=3_000_000)
    ap.add_argument("--num_envs", type=int, default=16)
    ap.add_argument("--num_steps", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--anneal_lr", type=int, default=1)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae_lambda", type=float, default=0.95)
    ap.add_argument("--num_minibatches", type=int, default=4)
    ap.add_argument("--update_epochs", type=int, default=4)
    ap.add_argument("--clip_coef", type=float, default=0.2)
    ap.add_argument("--ent_coef", type=float, default=0.01)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--max_grad_norm", type=float, default=0.5)
    ap.add_argument("--tbptt", type=int, default=0, help="detach hidden every k steps (0 = full rollout)")
    ap.add_argument("--critic", default="same", choices=["same", "mlp"],
                    help="mlp: stateless MLP critic with the recurrent actor")
    ap.add_argument("--reward_scale", type=float, default=0.1)
    ap.add_argument("--clip_vloss", type=int, default=1)
    ap.add_argument("--bootstrap_trunc", type=int, default=1)
    ap.add_argument("--ctm_init", default="scaled", choices=["default", "scaled"])
    ap.add_argument("--ctm_no_post_norm", action="store_true")
    ap.add_argument("--ctm_n_ticks", type=int, default=None)
    ap.add_argument("--lstm_hidden", type=int, default=64)
    ap.add_argument("--lstm_head_hidden", type=int, default=64)
    ap.add_argument("--lstm_skip_to_heads", type=int, default=1)
    ap.add_argument("--eval_every", type=int, default=100_000)
    ap.add_argument("--eval_episodes", type=int, default=20)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train.log"), "a")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"args: {vars(args)}")
    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    env_id = TASKS[args.task]
    assert args.num_envs % args.num_minibatches == 0

    envs = make_vec_env(env_id, n_envs=args.num_envs, seed=args.seed)
    eval_env = gym.make(env_id)
    obs_dim = int(envs.single_observation_space.shape[0])
    n_actions = int(envs.single_action_space.n)

    agent = build_actor(args.kind, obs_dim, n_actions, args)
    if args.critic == "mlp" and args.kind != "mlp":
        agent = TwoTrunk(agent, StatelessWrap(MLPActorCritic(obs_dim, n_actions, hidden_sizes=C.MLP.hidden_sizes)))
    agent = agent.to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    log(f"env {env_id} obs_dim {obs_dim} n_actions {n_actions} params {sum(p.numel() for p in agent.parameters())}")

    batch_size = args.num_envs * args.num_steps
    eval_ckpts = []
    envs_per_mb = args.num_envs // args.num_minibatches
    num_updates = args.total_steps // batch_size

    obs = torch.zeros((args.num_steps, args.num_envs, obs_dim), device=device)
    actions = torch.zeros((args.num_steps, args.num_envs), dtype=torch.long, device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)
    values = torch.zeros((args.num_steps, args.num_envs), device=device)

    global_step = 0
    start = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs, device=device)
    next_hidden = agent.init_hidden(args.num_envs, device)
    fresh_all = tree_detach(agent.init_hidden(args.num_envs, device))

    curve = {"steps": [], "returns": [], "returns_std": [], "greedy": [],
             "train_steps": [], "train_return": []}
    ep_ret_acc = np.zeros(args.num_envs, dtype=np.float64)
    finished_rets = []
    next_eval = args.eval_every
    best = -float("inf")

    for update in range(1, num_updates + 1):
        initial_hidden = tree_detach(next_hidden)
        if args.anneal_lr:
            optimizer.param_groups[0]["lr"] = (1.0 - (update - 1.0) / num_updates) * args.lr

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done
            with torch.no_grad():
                next_hidden = tree_reset(next_hidden, fresh_all, next_done)
                logits, value, next_hidden = agent(next_obs, next_hidden)
                dist = Categorical(logits=logits)
                action = dist.sample()
                logprob = dist.log_prob(action)
            values[step] = value
            actions[step] = action
            logprobs[step] = logprob

            next_obs_np, reward_raw, term, trunc, infos = envs.step(action.cpu().numpy())
            done_np = np.logical_or(term, trunc)
            ep_ret_acc += np.asarray(reward_raw, dtype=np.float64)
            if done_np.any():
                finished_rets.extend(ep_ret_acc[done_np].tolist())
                ep_ret_acc[done_np] = 0.0
            reward = np.asarray(reward_raw, dtype=np.float32) * args.reward_scale
            only_trunc = np.logical_and(trunc, ~np.asarray(term))
            if args.bootstrap_trunc and only_trunc.any():
                fo = infos["final_obs"]
                idx = np.flatnonzero(only_trunc)
                final = torch.as_tensor(np.stack([fo[i] for i in idx]), dtype=torch.float32, device=device)
                with torch.no_grad():
                    _, vf, _ = agent(final, tree_index(next_hidden, torch.as_tensor(idx, device=device)))
                reward[only_trunc] += args.gamma * vf.cpu().numpy()
            rewards[step] = torch.as_tensor(reward, dtype=torch.float32, device=device)
            next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(done_np, dtype=torch.float32, device=device)

        with torch.no_grad():
            h = tree_reset(next_hidden, fresh_all, next_done)
            _, next_value, _ = agent(next_obs, h)
            advantages = torch.zeros_like(rewards)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        env_inds = np.arange(args.num_envs)
        clipfracs, gnorms = [], []
        for epoch in range(args.update_epochs):
            np.random.shuffle(env_inds)
            for s in range(0, args.num_envs, envs_per_mb):
                mb = torch.as_tensor(env_inds[s:s + envs_per_mb], device=device)
                hidden = tree_index(initial_hidden, mb)
                fresh = tree_index(fresh_all, mb)
                new_logits, new_values = [], []
                for t in range(args.num_steps):
                    hidden = tree_reset(hidden, fresh, dones[t, mb])
                    lg, v, hidden = agent(obs[t, mb], hidden)
                    new_logits.append(lg)
                    new_values.append(v)
                    if args.tbptt and (t + 1) % args.tbptt == 0:
                        hidden = tree_detach(hidden)
                new_logits = torch.stack(new_logits)
                newvalue = torch.stack(new_values).reshape(-1)
                dist = Categorical(logits=new_logits.reshape(-1, n_actions))
                newlogprob = dist.log_prob(actions[:, mb].reshape(-1))
                entropy = dist.entropy()
                logratio = newlogprob - logprobs[:, mb].reshape(-1)
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                mb_adv = advantages[:, mb].reshape(-1)
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                mb_ret = returns[:, mb].reshape(-1)
                mb_val = values[:, mb].reshape(-1)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss_unclipped = (newvalue - mb_ret) ** 2
                if args.clip_vloss:
                    v_clipped = mb_val + torch.clamp(newvalue - mb_val, -args.clip_coef, args.clip_coef)
                    v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - mb_ret) ** 2).mean()
                else:
                    v_loss = 0.5 * v_loss_unclipped.mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
                optimizer.zero_grad()
                loss.backward()
                gnorms.append(nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm).item())
                optimizer.step()

        y_pred, y_true = values.cpu().numpy(), returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        if not np.isfinite(np.max(gnorms)):
            log(f"step {global_step}  NON-FINITE GRAD NORM {gnorms}")
        if update % 5 == 0 and finished_rets:
            tr = float(np.mean(finished_rets))
            curve["train_steps"].append(global_step)
            curve["train_return"].append(tr)
            sps = int(global_step / (time.time() - start))
            log(f"step {global_step}  train_return {tr:.1f} ({len(finished_rets)} eps)  "
                f"vloss {v_loss.item():.3f}  pgloss {pg_loss.item():.4f}  ent {entropy_loss.item():.3f}  "
                f"kl {approx_kl.item():.4f}  clipfrac {np.mean(clipfracs):.3f}  gn {np.max(gnorms):.2f}  ev {explained_var:.3f}  sps {sps}")
            finished_rets = []

        if global_step >= next_eval or update == num_updates:
            next_eval += args.eval_every
            agent.eval()
            m, sd = evaluate(agent, eval_env, args.eval_episodes, device, greedy=False)
            g, _ = evaluate(agent, eval_env, args.eval_episodes, device, greedy=True)
            agent.train()
            curve["steps"].append(global_step)
            curve["returns"].append(m)
            curve["returns_std"].append(sd)
            curve["greedy"].append(g)
            log(f"EVAL step {global_step}  return {m:.1f}±{sd:.1f}  greedy {g:.1f}  t={time.time() - start:.0f}s")
            if m > best:
                best = m
                torch.save({"policy_state": agent.state_dict(), "args": vars(args),
                            "step": global_step, "return": m}, os.path.join(args.out, "best.pt"))
            # every eval checkpoint (for return-matched decodability analysis, phase1_analyze.py)
            eval_ckpts.append({"step": global_step, "ret": m, "greedy": g,
                               "policy_state": {k: v.detach().cpu().clone() for k, v in agent.state_dict().items()}})
            torch.save({"eval_checkpoints": eval_ckpts, "args": vars(args)}, os.path.join(args.out, "evals.pt"))
            with open(os.path.join(args.out, "curve.json"), "w") as f:
                json.dump(curve, f)

    torch.save({"policy_state": agent.state_dict(), "args": vars(args), "step": global_step},
               os.path.join(args.out, "final.pt"))
    log(f"DONE  best eval return {best:.1f}  final {curve['returns'][-1]:.1f}  wall {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
