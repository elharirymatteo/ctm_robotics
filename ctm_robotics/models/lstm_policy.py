"""
models/lstm_policy.py

LSTM-based Actor-Critic for PPO-LSTM.

Architecture:
    obs_t → Linear encoder → LSTM(h_{t-1}, c_{t-1}) → h_t → [actor | critic]

The hidden state (h_t, c_t) is carried across environment steps within an episode,
giving the agent a compressed memory of past observations.

Key difference from CTM:
- Memory = fixed-size vector (h_t ∈ R^{hidden_size})
- No notion of neuron timing or synchronization
- All neurons share the same gating mechanism
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical


class LSTMActorCritic(nn.Module):
    """
    LSTM Actor-Critic compatible with our PPO trainer's recurrent interface.

    Interface contract (matches CTMActorCritic):
        forward(obs, hidden_state) → (logits, values, new_hidden_state)
        get_action(obs, hidden_state) → (action, log_prob, value, entropy, new_hidden_state)
        evaluate_actions(obs_seq, actions_seq, hidden_state_0) → (log_probs, entropies, values)
        init_hidden(batch_size, device) → hidden_state tuple

    hidden_state = (h, c) where h, c ∈ (n_layers, batch, hidden_size)
    """

    def __init__(self, obs_dim: int, action_dim: int,
                 hidden_size: int = 64, n_layers: int = 1,
                 head_hidden: int = 0, encoder_act: str = "tanh",
                 separate_critic: bool = False, skip_to_heads: bool = False):
        """
        head_hidden:     0 → linear actor/critic heads on h_t (original);
                         >0 → 2-layer ReLU MLP heads of that width.
        encoder_act:     "tanh" (original) | "relu" | "none".
        separate_critic: if True the critic has its own encoder + LSTM, so the
                         value loss does not shape the actor's memory; hidden
                         state becomes (h, c, h_v, c_v).
        skip_to_heads:   if True the heads read cat([h_t, encoder(o_t)]) (2*hidden_size).
        """
        super().__init__()
        self.obs_dim     = obs_dim
        self.action_dim  = action_dim
        self.hidden_size = hidden_size
        self.n_layers    = n_layers
        self.separate_critic = separate_critic
        self.skip_to_heads = skip_to_heads
        head_in = 2 * hidden_size if skip_to_heads else hidden_size

        def _encoder():
            act = {"tanh": [nn.Tanh()], "relu": [nn.ReLU()], "none": []}[encoder_act]
            return nn.Sequential(nn.Linear(obs_dim, hidden_size), *act)

        def _lstm():
            return nn.LSTM(input_size=hidden_size, hidden_size=hidden_size,
                           num_layers=n_layers, batch_first=True)

        def _head(out_dim):
            if head_hidden <= 0:
                return nn.Linear(head_in, out_dim)
            return nn.Sequential(
                nn.Linear(head_in, head_hidden), nn.ReLU(),
                nn.Linear(head_hidden, head_hidden), nn.ReLU(),
                nn.Linear(head_hidden, out_dim))

        # Observation encoder (linear projection before LSTM) and core LSTM
        self.encoder = _encoder()
        self.lstm = _lstm()
        if separate_critic:
            self.critic_encoder = _encoder()
            self.critic_lstm = _lstm()

        # Actor and critic heads read from LSTM hidden output
        self.actor_head  = _head(action_dim)
        self.critic_head = _head(1)

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(p)
        _last = lambda m: m[-1] if isinstance(m, nn.Sequential) else m
        nn.init.orthogonal_(_last(self.actor_head).weight, gain=0.01)
        nn.init.orthogonal_(_last(self.critic_head).weight, gain=1.0)

    def init_hidden(self, batch_size: int, device: torch.device):
        """Zero-initialize hidden state. Called at episode start."""
        n = 4 if self.separate_critic else 2
        return tuple(torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device)
                     for _ in range(n))

    def _step(self, obs, hidden_state):
        """One recurrent step → (actor features, critic features, new hidden)."""
        e = self.encoder(obs)
        x = e.unsqueeze(1)                                   # (batch, 1, hidden_size)
        out, (h, c) = self.lstm(x, tuple(hidden_state[:2]))
        out = out.squeeze(1)                                 # (batch, hidden_size)
        if self.skip_to_heads:
            out = torch.cat([out, e], dim=-1)                # (batch, 2*hidden_size)
        if not self.separate_critic:
            return out, out, (h, c)
        ev = self.critic_encoder(obs)
        out_v, (hv, cv) = self.critic_lstm(ev.unsqueeze(1), tuple(hidden_state[2:]))
        out_v = out_v.squeeze(1)
        if self.skip_to_heads:
            out_v = torch.cat([out_v, ev], dim=-1)
        return out, out_v, (h, c, hv, cv)

    def forward(self, obs, hidden_state):
        """
        Single-step forward pass (one environment step).

        Args:
            obs:          (batch, obs_dim)
            hidden_state: (h, c) each (n_layers, batch, hidden_size)

        Returns:
            logits:        (batch, action_dim)
            values:        (batch,)
            hidden_state:  updated (h, c)
        """
        out, out_v, hidden_state = self._step(obs, hidden_state)
        logits = self.actor_head(out)                # (batch, action_dim)
        values = self.critic_head(out_v).squeeze(-1) # (batch,)
        return logits, values, hidden_state

    def get_action(self, obs, hidden_state):
        """
        Sample action for one step.

        Returns:
            action, log_prob, value, entropy, new_hidden_state
        """
        logits, values, hidden_state = self.forward(obs, hidden_state)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), values, dist.entropy(), hidden_state

    def evaluate_actions(self, obs_seq, actions_seq, hidden_state_0, dones_seq=None,
                         tbptt_k: int = 16):
        """
        Evaluate a sequence of (obs, action) pairs collected from a rollout.
        Used during the PPO update step.

        Args:
            obs_seq:       (batch, seq_len, obs_dim)  — one episode per row
            actions_seq:   (batch, seq_len)
            hidden_state_0:(h0, c0) at episode start, (n_layers, batch, hidden_size)
            dones_seq:     (batch, seq_len) float — reset hidden at episode boundaries
            tbptt_k:       BPTT truncation length (default 16)

        Returns:
            log_probs:  (batch * seq_len,)
            entropies:  (batch * seq_len,)
            values:     (batch * seq_len,)
        """
        batch, seq_len, _ = obs_seq.shape
        all_logits, all_values = [], []
        hid = tuple(hidden_state_0)

        for t in range(seq_len):
            # Reset hidden state for envs starting a new episode.
            if dones_seq is not None and dones_seq[:, t].any():
                mask = (dones_seq[:, t] > 0.5).float().view(1, batch, 1)
                hid = tuple(x * (1 - mask) for x in hid)

            out, out_v, hid = self._step(obs_seq[:, t, :], hid)
            if (t + 1) % tbptt_k == 0:
                hid = tuple(x.detach() for x in hid)
            all_logits.append(self.actor_head(out))
            all_values.append(self.critic_head(out_v).squeeze(-1))

        logits_flat = torch.stack(all_logits, dim=1).view(batch * seq_len, -1)
        values_flat = torch.stack(all_values, dim=1).view(-1)
        dist = torch.distributions.Categorical(logits=logits_flat)
        return dist.log_prob(actions_seq.reshape(-1)), dist.entropy(), values_flat
