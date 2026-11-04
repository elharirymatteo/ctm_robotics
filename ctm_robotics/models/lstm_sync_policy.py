"""
models/lstm_sync_policy.py

LSTM Actor-Critic whose heads read a 16-d readout instead of h_t directly.

Architecture:
    obs_t → Linear encoder → LSTM(h_{t-1}, c_{t-1}) → h_t
    readout="sync":  last `window` values of h_t → SynchronizationHead → 16-d
    readout="lin16": h_t → Linear(hidden, 16) → 16-d
    16-d → [actor MLP | critic MLP]   (same head shape/init as CTMActorCritic)

hidden_state = (h, c, hist):
    h, c: (n_layers, batch, hidden_size)
    hist: (window, batch, hidden_size), last `window` values of h[-1] (oldest first)
"""

import torch
import torch.nn as nn

from ctm_robotics.models.ctm import SynchronizationHead


class LSTMSyncActorCritic(nn.Module):
    """LSTM + synchrony (or linear) 16-d readout; same interface as LSTMActorCritic."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_size: int = 64,
                 n_layers: int = 1, readout: str = "sync", window: int = 8,
                 n_pairs: int = 16, decay: float = 0.9, skip_to_heads: bool = False):
        """skip_to_heads: heads read cat([readout, encoder(o_t)]) ("soft" variant);
        get_representation() still returns only the 16-d readout."""
        super().__init__()
        if readout not in ("sync", "lin16"):
            raise ValueError(f"readout must be 'sync' or 'lin16', got {readout!r}")
        if readout == "lin16":
            window = 1   # keep the hidden tuple shape uniform
        self.obs_dim     = obs_dim
        self.action_dim  = action_dim
        self.hidden_size = hidden_size
        self.n_layers    = n_layers
        self.readout_type = readout
        self.window      = window
        self.skip_to_heads = skip_to_heads

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.Tanh(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
        )
        if readout == "sync":
            self.readout = SynchronizationHead(hidden_size, n_pairs, window, decay)
            repr_dim = n_pairs
        else:
            self.readout = nn.Linear(hidden_size, 16)
            repr_dim = 16

        head_in = repr_dim + hidden_size if skip_to_heads else repr_dim

        def _make_head(out_dim):
            return nn.Sequential(
                nn.Linear(head_in, 64), nn.ReLU(),
                nn.Linear(64, 64), nn.ReLU(),
                nn.Linear(64, out_dim),
            )

        self.actor_head  = _make_head(action_dim)
        self.critic_head = _make_head(1)

        for name, p in self.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(p)

        self._last_repr = None

    def init_hidden(self, batch_size: int, device: torch.device):
        h = torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device)
        c = torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device)
        hist = torch.zeros(self.window, batch_size, self.hidden_size, device=device)
        return (h, c, hist)

    def _step(self, obs, h, c, hist):
        """One env step: returns (logits, values, h, c, hist)."""
        e = self.encoder(obs)
        _, (h, c) = self.lstm(e.unsqueeze(1), (h, c))
        hist = torch.cat([hist[1:], h[-1:]], dim=0)        # (window, batch, hidden)
        if self.readout_type == "sync":
            rep = self.readout(hist.permute(1, 2, 0))      # (batch, hidden, window)
        else:
            rep = self.readout(h[-1])
        self._last_repr = rep.detach()
        if self.skip_to_heads:
            rep = torch.cat([rep, e], dim=-1)
        logits = self.actor_head(rep)
        values = self.critic_head(rep).squeeze(-1)
        return logits, values, h, c, hist

    def forward(self, obs, hidden_state):
        logits, values, h, c, hist = self._step(obs, *hidden_state)
        return logits, values, (h, c, hist)

    def get_action(self, obs, hidden_state):
        logits, values, hidden_state = self.forward(obs, hidden_state)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), values, dist.entropy(), hidden_state

    def evaluate_actions(self, obs_seq, actions_seq, hidden_state_0, dones_seq=None,
                         tbptt_k: int = 16):
        batch, seq_len, _ = obs_seq.shape
        all_logits, all_values = [], []
        h, c, hist = hidden_state_0

        for t in range(seq_len):
            # Reset hidden state for envs starting a new episode.
            if dones_seq is not None and dones_seq[:, t].any():
                mask = (dones_seq[:, t] > 0.5).float().view(1, batch, 1)
                h, c, hist = h * (1 - mask), c * (1 - mask), hist * (1 - mask)

            logits, values, h, c, hist = self._step(obs_seq[:, t, :], h, c, hist)
            if (t + 1) % tbptt_k == 0:
                h, c, hist = h.detach(), c.detach(), hist.detach()
            all_logits.append(logits)
            all_values.append(values)

        logits_flat = torch.stack(all_logits, dim=1).view(batch * seq_len, -1)
        values_flat = torch.stack(all_values, dim=1).view(-1)
        dist = torch.distributions.Categorical(logits=logits_flat)
        return dist.log_prob(actions_seq.reshape(-1)), dist.entropy(), values_flat

    def get_representation(self):
        """Detached 16-d readout from the last step, (batch, 16)."""
        return self._last_repr
