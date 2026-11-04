"""
analysis/controls.py

Performance-matched checkpoint selection and the Gate 1 go/no-go decision
(spec 2026-11-04-readable-belief-states-design.md, Phase 1 Gate 1).
"""

from __future__ import annotations
import numpy as np


def _closest(evals: list, target: float) -> int:
    """Index of the checkpoint whose ret is closest to target (ties -> later step)."""
    best = None
    for i, e in enumerate(evals):
        d = abs(e["ret"] - target)
        if best is None or d < best[0] or (d == best[0] and e["step"] >= evals[best[1]]["step"]):
            best = (d, i)
    return best[1]


def select_matched(evals_a: list, evals_b: list) -> tuple:
    """Pick one checkpoint per run with eval return closest to min(best_a, best_b).

    Args:
        evals_a, evals_b: lists of {"step": int, "ret": float, ...}

    Returns:
        (idx_a, idx_b) indices into evals_a / evals_b.
    """
    target = min(max(e["ret"] for e in evals_a), max(e["ret"] for e in evals_b))
    return _closest(evals_a, target), _closest(evals_b, target)


def gate1(
    delta_arm: dict,
    delta_ctrl: dict,
    ret_arm: float,
    ret_lstm: float,
    ratio: float = 2.0,
    floor: float = 0.20,
    ret_frac: float = 0.9,
) -> dict:
    """Gate 1: return within ret_frac of LSTM, and ΔR² ≥ ratio×control and ≥ floor.

    delta_arm / delta_ctrl: {hidden_var: ΔR²_CV}; means are over the dict values.
    """
    mean_arm = float(np.mean(list(delta_arm.values())))
    mean_ctrl = float(np.mean(list(delta_ctrl.values())))
    return_ok = bool(ret_arm >= ret_frac * ret_lstm)
    decod_ok = bool(mean_arm >= ratio * mean_ctrl and mean_arm >= floor)
    return {
        "pass":            return_ok and decod_ok,
        "return_ok":       return_ok,
        "decod_ok":        decod_ok,
        "mean_delta_arm":  mean_arm,
        "mean_delta_ctrl": mean_ctrl,
    }
