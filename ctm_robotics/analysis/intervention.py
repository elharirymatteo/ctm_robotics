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


def ridge_direction(z: np.ndarray, y: np.ndarray, visible: np.ndarray | None = None) -> np.ndarray:
    """Unit-norm (D,) ridge weight vector (alpha=1e-2) decoding y from z.

    If `visible` (T, D_vis) is given, the ridge is fit on [z, visible] and the
    z-block of the weights is returned, so the direction carries the information
    in z beyond the visible observations. A zero-norm fit returns zeros.
    """
    z = np.asarray(z)
    X = z if visible is None else np.concatenate([z, np.asarray(visible)], axis=1)
    w = Ridge(alpha=1e-2).fit(X, np.asarray(y).reshape(-1)).coef_[:z.shape[1]]
    n = np.linalg.norm(w)
    return w / n if n > 0 and np.isfinite(n) else np.zeros_like(w)


def action_shift(
    actor_head: nn.Module,
    z: np.ndarray,
    w: np.ndarray,
    deltas: list,
    brake_pair: tuple,
    head_extra: np.ndarray | None = None,
) -> dict:
    """Logit shift from z -> z + delta*w (raw delta, in units of z).

    shift = Δlogit[dec] - Δlogit[inc] with (inc, dec) = brake_pair.
    sign_consistency = mean(shift > 0) for delta > 0, mean(shift < 0) otherwise.

    If `head_extra` (T, E) is given (skip-to-heads policies), the head input is
    cat([z, head_extra]); only z is perturbed.

    Returns {"deltas": [...], "mean_shift": [...], "sign_consistency": [...]}.
    """
    inc, dec = brake_pair
    zt = torch.as_tensor(np.asarray(z), dtype=torch.float32)
    wt = torch.as_tensor(np.asarray(w), dtype=torch.float32)
    et = None if head_extra is None else torch.as_tensor(np.asarray(head_extra), dtype=torch.float32)
    head = actor_head if et is None else (lambda x: actor_head(torch.cat([x, et], dim=-1)))
    out = {"deltas": [], "mean_shift": [], "sign_consistency": []}
    with torch.no_grad():
        base = head(zt)
        for delta in deltas:
            d_logit = head(zt + delta * wt) - base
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
    visible: np.ndarray | None = None,
    head_extra: np.ndarray | None = None,
) -> dict:
    """Run action_shift for each hidden variable on policy.actor_head.

    Args:
        policy:        any module with attribute actor_head taking z as input
        z:             (T, D) recorded representation
        hidden_vars:   {name: (T,) ground-truth hidden variable}
        brake_actions: {name: (inc, dec)} action-index pair per hidden variable
        deltas:        perturbation sizes in units of std(z @ w)
        visible:       optional (T, D_vis) visible obs to control for in ridge_direction
        head_extra:    optional (T, E) fixed context concatenated after z at the head

    Returns:
        {name: action_shift output}, or {name: {"skipped": "degenerate direction"}}
        when w is zero/NaN or std(z @ w) < 1e-8
    """
    z = np.asarray(z)
    out = {}
    for name, y in hidden_vars.items():
        w = ridge_direction(z, y, visible)
        n = np.linalg.norm(w)
        scale = float(np.std(z @ w)) if n > 0 and np.isfinite(n) else 0.0
        if scale < 1e-8:
            out[name] = {"skipped": "degenerate direction"}
            continue
        res = action_shift(
            policy.actor_head, z, w, [d * scale for d in deltas], brake_actions[name],
            head_extra=head_extra,
        )
        res["deltas"] = [float(d) for d in deltas]   # report in std units
        out[name] = res
    return out
