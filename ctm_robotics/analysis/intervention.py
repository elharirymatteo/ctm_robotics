"""
analysis/intervention.py

Causal intervention harness: perturb the representation z fed to a policy's
actor_head along the ridge direction that decodes a hidden variable, and
measure how the action logits shift. Pushing the decoded velocity up should
favour the braking action.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge


def ridge_direction(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unit-norm (D,) ridge weight vector (alpha=1e-2) decoding y from z."""
    w = Ridge(alpha=1e-2).fit(np.asarray(z), np.asarray(y).reshape(-1)).coef_
    return w / np.linalg.norm(w)


def action_shift(
    actor_head: nn.Module,
    z: np.ndarray,
    w: np.ndarray,
    deltas: list,
    brake_pair: tuple,
) -> dict:
    """Logit shift from z -> z + delta*w (raw delta, in units of z).

    shift = Δlogit[dec] - Δlogit[inc] with (inc, dec) = brake_pair.
    sign_consistency = mean(shift > 0) for delta > 0, mean(shift < 0) otherwise.

    Returns {"deltas": [...], "mean_shift": [...], "sign_consistency": [...]}.
    """
    inc, dec = brake_pair
    zt = torch.as_tensor(np.asarray(z), dtype=torch.float32)
    wt = torch.as_tensor(np.asarray(w), dtype=torch.float32)
    out = {"deltas": [], "mean_shift": [], "sign_consistency": []}
    with torch.no_grad():
        base = actor_head(zt)
        for delta in deltas:
            d_logit = actor_head(zt + delta * wt) - base
            shift = (d_logit[:, dec] - d_logit[:, inc]).numpy()
            consistent = shift > 0 if delta > 0 else shift < 0
            out["deltas"].append(float(delta))
            out["mean_shift"].append(float(shift.mean()))
            out["sign_consistency"].append(float(consistent.mean()))
    return out


def run_intervention(
    policy,
    z: np.ndarray,
    hidden_vars: dict,
    brake_actions: dict,
    deltas=(-2, -1, -0.5, 0.5, 1, 2),
) -> dict:
    """Run action_shift for each hidden variable on policy.actor_head.

    Args:
        policy:        any module with attribute actor_head taking z as input
        z:             (T, D) recorded representation
        hidden_vars:   {name: (T,) ground-truth hidden variable}
        brake_actions: {name: (inc, dec)} action-index pair per hidden variable
        deltas:        perturbation sizes in units of std(z @ w)

    Returns:
        {name: action_shift output}
    """
    z = np.asarray(z)
    out = {}
    for name, y in hidden_vars.items():
        w = ridge_direction(z, y)
        scale = float(np.std(z @ w))
        res = action_shift(
            policy.actor_head, z, w, [d * scale for d in deltas], brake_actions[name]
        )
        res["deltas"] = [float(d) for d in deltas]   # report in std units
        out[name] = res
    return out
