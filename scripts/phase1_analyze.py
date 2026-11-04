"""
scripts/phase1_analyze.py — Phase 1 Gate 1 analysis
(spec docs/superpowers/specs/2026-11-04-readable-belief-states-design.md §2).

    python scripts/phase1_analyze.py --results-root results/phase1 --task ff_tv_po \
        --seeds 42 123 456 --out results/phase1/ff_tv_po/gate1.json

Expects runs at {results_root}/{task}/{arm}/s{seed}/{arm}_{env}.pt (+ _evals.pt).
Writes the JSON to --out and a markdown table gate1.md next to it.
Per-tick ΔR² (tick progression) is computed for ppo_ctm only.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase1_collect import load_policy, load_evals, collect  # noqa: E402
from run_comparison import ENV_MAP  # noqa: E402
from ctm_robotics.analysis.decodability import (  # noqa: E402
    linear_decodability, project_pca, project_random, mlp_probe_r2_cv)
from ctm_robotics.analysis.controls import select_matched, gate1  # noqa: E402
from ctm_robotics.analysis.intervention import run_intervention  # noqa: E402

REPR_ARMS = ["ppo_lstm", "ppo_lstm_lin16", "ppo_lstm_sync",
             "ppo_ctm", "ppo_ctm_nosync", "ppo_ctm_gated"]
SYNC_ARMS = ["ppo_lstm_sync", "ppo_ctm", "ppo_ctm_gated"]   # Gate 1 candidates
DELTA_PLUS1 = 1.0


def _delta(z, roll):
    """{var: ΔR²_CV} of z over visible obs."""
    names = [str(n) for n in roll["hidden_names"]]
    hv = {n: roll["hidden"][:, i] for i, n in enumerate(names)}
    vis = roll["full_obs"][:, roll["visible_idx"]]
    return {n: d["delta_r2"] for n, d in linear_decodability(z, hv, visible_vars=vis).items()}


def _hidden_vars(roll):
    return {str(n): roll["hidden"][:, i] for i, n in enumerate(roll["hidden_names"])}


def _mean_dicts(ds):
    return {k: float(np.mean([d[k] for d in ds])) for k in ds[0]}


def _analyze_run(run_dir, arm, env_id, n_steps, ckpt, full):
    """Collect + decodability for one checkpoint; `full` adds probes/intervention/controls."""
    policy = load_policy(run_dir, arm, env_id, ckpt)
    roll = collect(policy, arm, env_id, n_steps)
    out = {"delta_r2": _delta(roll["z"], roll)}
    if arm == "ppo_lstm":
        out["delta_r2_pca16"] = _delta(project_pca(roll["z"], 16), roll)
        if full:
            out["delta_r2_rand16"] = _delta(project_random(roll["z"], 16), roll)
    if full:
        hv = _hidden_vars(roll)
        out["mlp_r2"] = {k: v["r2_cv"] for k, v in mlp_probe_r2_cv(roll["z"], hv).items()}
        brake = {k: tuple(v) for k, v in json.loads(str(roll["brake_actions"])).items()}
        iv = run_intervention(policy, roll["z"], hv, brake)
        out["intervention"] = iv
        out["sign_consistency_plus1"] = float(np.mean(
            [r["sign_consistency"][r["deltas"].index(DELTA_PLUS1)] for r in iv.values()]))
        if "tick_z" in roll:
            out["tick_delta_r2"] = [float(np.mean(list(_delta(roll["tick_z"][:, k], roll).values())))
                                    for k in range(roll["tick_z"].shape[1])]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results/phase1")
    p.add_argument("--task", default="ff_tv_po")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    p.add_argument("--n-steps", type=int, default=10_000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    env_id = ENV_MAP[a.task]
    run_dir = lambda arm, s: os.path.join(a.results_root, a.task, arm, f"s{s}")  # noqa: E731
    has = lambda arm: all(os.path.exists(os.path.join(run_dir(arm, s), f"{arm}_{env_id.replace('-', '_')}.pt"))
                          for s in a.seeds)  # noqa: E731
    if not has("ppo_lstm"):
        sys.exit("ppo_lstm runs (the Gate 1 control) are required for all seeds")

    res = {"task": a.task, "env_id": env_id, "seeds": a.seeds, "arms": {}}
    if has("ppo_mlp"):
        rets = [max(e["ret"] for e in load_evals(run_dir("ppo_mlp", s), "ppo_mlp", env_id)) for s in a.seeds]
        res["arms"]["ppo_mlp"] = {"best_return": rets}

    for arm in [x for x in REPR_ARMS if has(x)]:
        print(f"── {arm}")
        per_seed = []
        for s in a.seeds:
            evals = load_evals(run_dir(arm, s), arm, env_id)
            r = {"seed": s, "best_return": max(e["ret"] for e in evals),
                 "best": _analyze_run(run_dir(arm, s), arm, env_id, a.n_steps, "best", full=True)}
            if arm != "ppo_lstm":
                lstm_evals = load_evals(run_dir("ppo_lstm", s), "ppo_lstm", env_id)
                i_arm, i_lstm = select_matched(evals, lstm_evals)
                r["matched_returns"] = [evals[i_arm]["ret"], lstm_evals[i_lstm]["ret"]]
                r["matched"] = _analyze_run(run_dir(arm, s), arm, env_id, a.n_steps,
                                            f"matched:{evals[i_arm]['ret']}", full=False)
                r["matched_lstm"] = _analyze_run(run_dir("ppo_lstm", s), "ppo_lstm", env_id, a.n_steps,
                                                 f"matched:{lstm_evals[i_lstm]['ret']}", full=False)
            per_seed.append(r)
        res["arms"][arm] = {"per_seed": per_seed, "best_return": [r["best_return"] for r in per_seed]}
        if arm == "ppo_ctm":
            res["arms"][arm]["tick_delta_r2"] = list(np.mean(
                [r["best"]["tick_delta_r2"] for r in per_seed], axis=0).astype(float))

    ret_lstm = float(np.mean(res["arms"]["ppo_lstm"]["best_return"]))
    for arm in [x for x in SYNC_ARMS if x in res["arms"]]:
        ps = res["arms"][arm]["per_seed"]
        res["arms"][arm]["gate1"] = gate1(
            _mean_dicts([r["matched"]["delta_r2"] for r in ps]),
            _mean_dicts([r["matched_lstm"]["delta_r2_pca16"] for r in ps]),
            float(np.mean(res["arms"][arm]["best_return"])), ret_lstm)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)

    fmt = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
    rows = ["| arm | return (mean ± std) | ΔR² ridge | ΔR² matched | MLP-probe R² | sign-cons. δ=+1 | Gate 1 |",
            "|---|---|---|---|---|---|---|"]
    for arm, d in res["arms"].items():
        ret = f"{np.mean(d['best_return']):.1f} ± {np.std(d['best_return']):.1f}"
        ps = d.get("per_seed")
        mean_of = lambda f: float(np.mean([f(r) for r in ps])) if ps else None  # noqa: E731
        dr = mean_of(lambda r: np.mean(list(r["best"]["delta_r2"].values())))
        dm = mean_of(lambda r: np.mean(list(r["matched"]["delta_r2"].values()))) if arm not in ("ppo_lstm", "ppo_mlp") else None
        mlp = mean_of(lambda r: np.mean(list(r["best"]["mlp_r2"].values())))
        sc = mean_of(lambda r: r["best"]["sign_consistency_plus1"])
        g = d.get("gate1")
        gate = "—" if g is None else ("PASS" if g["pass"] else "fail")
        rows.append(f"| {arm} | {ret} | {fmt(dr)} | {fmt(dm)} | {fmt(mlp)} | {fmt(sc)} | {gate} |")
    lp = res["arms"]["ppo_lstm"]["per_seed"]
    rows.append("")
    rows.append(f"Control (ppo_lstm h_t, best ckpt): PCA-16 ΔR² = "
                f"{np.mean([np.mean(list(r['best']['delta_r2_pca16'].values())) for r in lp]):.3f}, "
                f"random-16 ΔR² = {np.mean([np.mean(list(r['best']['delta_r2_rand16'].values())) for r in lp]):.3f}")
    md = "\n".join(rows) + "\n"
    with open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "gate1.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
