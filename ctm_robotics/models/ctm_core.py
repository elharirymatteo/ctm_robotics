"""
models/ctm_core.py

Framework-agnostic Continuous Thought Machine core.

Encapsulates the tick loop, sync head, and hidden-state management.
No actor/critic heads, no trainer-specific code. Wrap this from any
trainer (rsl_rl, home-grown PPO, etc.) by adding heads on top of the
sync representation.

Interface:
    forward(obs, hidden_state, capture_ticks=False)
        -> (sync_repr, new_hidden_state)
        or -> (sync_repr, new_hidden_state, list_of_tick_syncs)  if capture_ticks
    init_hidden(batch_size, device) -> hidden_state

hidden_state = (pre_act_history, post_act_history_list)
    pre_act_history:      (batch, d_model, memory_length)
    post_act_history_list: list of (batch, d_model), bounded at synch_window
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn

from .ctm import SynapseModel, NeuronLevelModels, SynchronizationHead


def scaled_init(core: "CTMCore") -> None:
    """Re-initialise backbone, synapse and NLMs so activations stay O(0.1-1).

    Default init shrinks activations stage by stage (backbone gain 1 on small
    obs, synapse gain 0.7, NLM fan-in bounds): raw NLM tanh outputs are ~1e-2
    on FreeFlyer / ~1e-4 with a conv backbone. With post_norm the LayerNorm
    rescales them ~50x and the NLM gradient norm is ~100x every other module's,
    so the global clip starves backbone and heads; without post_norm the
    quadratic sync head squares them and the policy is input-independent.
    Orthogonal sqrt(2) in backbone and synapse, NLM w1 ~ U(-1, 1) and a 3x
    wider w_out bound give balanced gradient norms at init (diagnostic 2026-11-08).
    """
    for mod in (core.backbone, core.synapse):
        for m in mod.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(m.weight, math.sqrt(2))
                nn.init.zeros_(m.bias)
    nn.init.uniform_(core.nlms.w1, -1.0, 1.0)
    b = 3.0 / math.sqrt(core.nlms.w_out.shape[-1])
    nn.init.uniform_(core.nlms.w_out, -b, b)


class CTMCore(nn.Module):
    """CTM architecture without actor/critic heads — for arbitrary trainers."""

    def __init__(
        self,
        obs_dim: int,
        d_model: int = 128,
        synapse_hidden: int = 64,
        synapse_depth: int = 2,
        memory_length: int = 20,
        nlm_hidden: int = 4,
        nlm_depth: int = 2,
        n_synch_out: int = 16,
        synch_window: int = 8,
        synch_decay: float = 0.9,
        n_ticks: int = 20,
        input_hidden: int = 128,
        use_post_norm: bool = True,
        readout: str = "sync",
        gated: bool = False,
        init_scheme: str = "default",
    ):
        """Args:
            use_post_norm: when True (default, matches L1) applies LayerNorm to
                NLM outputs. When False uses Identity. The LayerNorm mean-centers
                across the d_model dimension, which empirically collapses the
                sync representation under PPO RL with constant-input ticks
                (sync std observed at 1e-4 when tanh-NLM outputs uniform).
            readout: "sync" (default) returns the synchrony representation.
                "linear" returns a linear projection (d_model -> n_synch_out)
                of the last tick's post-activation; sync_head is still built
                (state-dict keys unchanged) but unused in forward.
            gated: when True, a GRU-style gate blends the previous env step's
                carried post-activation with the new last-tick one:
                z = sigmoid(gate([prev, new])), carry = z*new + (1-z)*prev.
                The carry replaces the last element of the post-act window,
                so it alters the window used by the sync head (and the
                post-act fed into the next env step).
            init_scheme: "default" (historical init) or "scaled" (see
                `scaled_init`). Checkpoints are unaffected: loading a
                state_dict overwrites either init.
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.d_model = d_model
        self.M = memory_length
        self.n_ticks = n_ticks
        self.synch_window = synch_window
        self.n_synch_out = n_synch_out

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, input_hidden),
            nn.GELU(),
            nn.Linear(input_hidden, input_hidden),
        )

        self.synapse = SynapseModel(d_model, input_hidden, synapse_hidden, synapse_depth)
        self.nlms = NeuronLevelModels(d_model, memory_length, nlm_hidden, nlm_depth)
        self.sync_head = SynchronizationHead(d_model, n_synch_out, synch_window, synch_decay)

        self.init_post_act = nn.Parameter(torch.randn(1, d_model) * 0.1)
        self.post_norm = nn.LayerNorm(d_model) if use_post_norm else nn.Identity()

        if readout not in ("sync", "linear"):
            raise ValueError(f"readout must be 'sync' or 'linear', got {readout!r}")
        self.readout = readout
        if readout == "linear":
            self.lin_readout = nn.Linear(d_model, n_synch_out)
        self.gated = gated
        if gated:
            self.gate = nn.Linear(2 * d_model, d_model)
            nn.init.constant_(self.gate.bias, 1.0)  # gate starts ~open

        if init_scheme not in ("default", "scaled"):
            raise ValueError(f"init_scheme must be 'default' or 'scaled', got {init_scheme!r}")
        if init_scheme == "scaled":
            scaled_init(self)

        self.last_sync_repr = None
        self.last_post_act_seq = None

    def init_hidden(self, batch_size: int, device: torch.device):
        """Initialize hidden state at episode start."""
        pre_h = torch.zeros(batch_size, self.d_model, self.M, device=device)
        post_0 = self.init_post_act.to(device).expand(batch_size, -1).detach().clone()
        return (pre_h, [post_0] * self.synch_window)

    def forward(self, obs, hidden_state, capture_ticks: bool = False):
        """Single env step — runs n_ticks internal iterations.

        Args:
            obs:          (batch, obs_dim)
            hidden_state: (pre_act_history, post_act_history_list)
            capture_ticks: if True, also return per-tick sync vectors

        Returns:
            sync_repr:  (batch, n_synch_out)  — final tick sync
            new_hidden: updated hidden state
            tick_syncs: (only if capture_ticks=True) list of n_ticks sync vectors
        """
        pre_h, post_list = hidden_state

        obs_embed = self.backbone(obs)
        post_act = post_list[-1]

        tick_post_acts = []
        tick_syncs = [] if capture_ticks else None
        running_post_list = list(post_list) if capture_ticks else None

        for _tick in range(self.n_ticks):
            pre_act = self.synapse(post_act, obs_embed)
            pre_h = torch.cat([pre_h[..., 1:], pre_act.unsqueeze(-1)], dim=-1)
            post_act = self.post_norm(self.nlms(pre_h))
            tick_post_acts.append(post_act)

            if capture_ticks:
                running_post_list = running_post_list + [post_act]
                if len(running_post_list) > self.synch_window:
                    running_post_list = running_post_list[-self.synch_window:]
                tick_syncs.append(self.sync_head(running_post_list))

        new_post_list = post_list + tick_post_acts
        if len(new_post_list) > self.synch_window:
            new_post_list = new_post_list[-self.synch_window:]

        if self.gated:
            prev, new = post_list[-1], tick_post_acts[-1]
            z = torch.sigmoid(self.gate(torch.cat([prev, new], dim=-1)))
            new_post_list[-1] = z * new + (1 - z) * prev

        if self.readout == "linear":
            sync_repr = self.lin_readout(tick_post_acts[-1])
        else:
            sync_repr = self.sync_head(new_post_list)

        self.last_sync_repr = sync_repr.detach()
        self.last_post_act_seq = tick_post_acts

        new_hidden = (pre_h, new_post_list)

        if capture_ticks:
            return sync_repr, new_hidden, tick_syncs
        return sync_repr, new_hidden

    def get_sync_saliency(self):
        return self.last_sync_repr

    def get_neural_dynamics(self):
        return self.last_post_act_seq

    @staticmethod
    def detach_hidden(hidden_state):
        """Detach hidden state from computation graph (for use between rollout chunks)."""
        pre_h, post_list = hidden_state
        return (pre_h.detach(), [p.detach() for p in post_list])
