"""
scripts/phase1_analyze.py — Phase 1 Gate 1 analysis
(spec docs/superpowers/specs/2026-11-04-readable-belief-states-design.md §2).

    python scripts/phase1_analyze.py --results-root results/phase1 --task ff_tv_po \
        --seeds 42 123 456 --out results/phase1/ff_tv_po/gate1.json

Expects runs at {results_root}/{task}/{arm}/s{seed}/{agent}_{env}.pt (+ _evals.pt),
where agent == arm except ppo_lstm_sync_w1/_w4 (agent ppo_lstm_sync, W read from ckpt).
CleanRL runs (scripts/cleanrl_ppo_ff.py) are supported via --arm-dirs ARM=DIR and --env, e.g.
    --results-root results/phase1/ff_tv_drop --task cleanrl2 --env ff_tv_drop \
    --arm-dirs ppo_mlp=mlp ppo_lstm=lstm_tb16 ppo_ctm=ctm_scaled_tb1 ...
(matched checkpoints come from evals.pt, or only {best, final} for runs trained before it existed).
Writes the JSON to --out and a markdown table gate1.md next to it.
Gate 1 uses partial R² = ΔR² / (1 − R²_vis) (spec §2); raw ΔR² and R²_vis are reported.
Missing (arm, seed) runs are listed under "missing"; arms are analysed over the
seeds they have. Per-tick ΔR² (tick progression) is computed for ppo_ctm only.
For envs with META mask_flag_idx (ff_tv_drop) every decodability quantity is computed on
the masked steps only (flag == 0, velocity not shown); `n_masked` and the all-steps
partial R² (`partial_r2_all`) are reported alongside.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase1_collect import load_policy, load_evals, collect, is_cleanrl  # noqa: E402
from run_comparison import ENV_MAP  # noqa: E402
from ctm_robotics.envs.freeflyer import META  # noqa: E402
from ctm_robotics.analysis.decodability import (  # noqa: E402
    linear_decodability, project_pca, project_random, mlp_probe_r2_cv)
from ctm_robotics.analysis.controls import select_matched, gate1  # noqa: E402
from ctm_robotics.analysis.intervention import run_intervention  # noqa: E402

REPR_ARMS = ["ppo_lstm", "ppo_lstm_lin16", "ppo_lstm_sync", "ppo_lstm_sync_w1", "ppo_lstm_sync_w4", "ppo_lstm_sync_hard",
             "ppo_ctm", "ppo_ctm_nosync", "ppo_ctm_gated"]
SYNC_ARMS = ["ppo_lstm_sync", "ppo_lstm_sync_w1", "ppo_lstm_sync_w4", "ppo_lstm_sync_hard",
             "ppo_ctm", "ppo_ctm_gated"]   # Gate 1 candidates
AGENT_OF = {"ppo_lstm_sync_w1": "ppo_lstm_sync", "ppo_lstm_sync_w4": "ppo_lstm_sync",
            "ppo_lstm_sync_hard": "ppo_lstm_sync"}  # hard = no --lstm-skip-to-heads
DELTA_PLUS1 = 1.0


def _decod(z, roll, suffix=""):
    """{delta_r2, r2_vis, partial_r2}{suffix}: per-var dicts of z over visible obs."""
    names = [str(n) for n in roll["hidden_names"]]
    hv = {n: roll["hidden"][:, i] for i, n in enumerate(names)}
    vis = roll["full_obs"][:, roll["visible_idx"]]
    d = linear_decodability(z, hv, visible_vars=vis)
    return {f"{key}{suffix}": {n: v[src] for n, v in d.items()}
            for key, src in (("delta_r2", "delta_r2"), ("r2_vis", "r2_cv_visible"),
                             ("partial_r2", "partial_r2"))}


def _nanmean(xs):
    xs = [x for x in xs if x is not None and not np.isnan(x)]
    return float(np.mean(xs)) if xs else None


def _hidden_vars(roll):
    return {str(n): roll["hidden"][:, i] for i, n in enumerate(roll["hidden_names"])}


def _mean_dicts(ds):
    """Per-key mean over dicts; None values ignored (key -> None if all None)."""
    return {k: _nanmean([d[k] for d in ds]) for k in ds[0]}


def _analyze_run(run_dir, arm, env_id, n_steps, ckpt, full):
    """Collect + decodability for one checkpoint; `full` adds probes/intervention/controls."""
    agent = AGENT_OF.get(arm, arm)
    policy = load_policy(run_dir, agent, env_id, ckpt)
    roll = collect(policy, agent, env_id, n_steps)
    flag = META[env_id]["mask_flag_idx"]
    extra = {}
    if flag is not None:   # analyse masked steps only (velocity not in the input)
        extra["partial_r2_all"] = _decod(roll["z"], roll)["partial_r2"]
        keep = roll["full_obs"][:, flag] == 0
        extra["n_masked"] = int(keep.sum())
        roll = {k: (v[keep] if k in ("z", "full_obs", "logits", "hidden", "tick_z", "head_extra") else v)
                for k, v in roll.items()}
    out = _decod(roll["z"], roll)
    out.update(extra)
    if arm == "ppo_lstm":
        out.update(_decod(project_pca(roll["z"], 16), roll, "_pca16"))
        if full:
            out.update(_decod(project_random(roll["z"], 16), roll, "_rand16"))
    if full:
        hv = _hidden_vars(roll)
        out["mlp_r2"] = {k: v["r2_cv"] for k, v in mlp_probe_r2_cv(roll["z"], hv).items()}
        brake = {k: tuple(v) for k, v in json.loads(str(roll["brake_actions"])).items()}
        iv = run_intervention(policy, roll["z"], hv, brake,
                              visible=roll["full_obs"][:, roll["visible_idx"]],
                              head_extra=roll.get("head_extra"))
        out["intervention"] = iv
        out["sign_consistency_plus1"] = _nanmean(
            [r["sign_consistency"][r["deltas"].index(DELTA_PLUS1)] for r in iv.values() if "skipped" not in r])
        if "tick_z" in roll:
            out["tick_delta_r2"] = [float(np.mean(list(_decod(roll["tick_z"][:, k], roll)["delta_r2"].values())))
                                    for k in range(roll["tick_z"].shape[1])]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results/phase1")
    p.add_argument("--task", default="ff_tv_po")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    p.add_argument("--n-steps", type=int, default=10_000)
    p.add_argument("--out", required=True)
    p.add_argument("--env", default=None,
                   help="ENV_MAP key if --task is only a directory name (e.g. --task cleanrl2 --env ff_tv_drop)")
    p.add_argument("--arm-dirs", nargs="*", default=[], metavar="ARM=DIR",
                   help="run directory per arm, e.g. ppo_lstm=lstm_tb16 ppo_ctm=ctm_scaled_tb1 "
                        "(CleanRL layouts are detected from best.pt)")
    a = p.parse_args()
    torch.set_num_threads(1)
    env_id = ENV_MAP[a.env or a.task]
    dir_of = dict(kv.split("=", 1) for kv in a.arm_dirs)
    run_dir = lambda arm, s: os.path.join(a.results_root, a.task, dir_of.get(arm, arm), f"s{s}")  # noqa: E731
    exists = lambda arm, s: os.path.exists(os.path.join(  # noqa: E731
        run_dir(arm, s), f"{AGENT_OF.get(arm, arm)}_{env_id.replace('-', '_')}.pt")) or is_cleanrl(run_dir(arm, s))
    seeds_of = {arm: [s for s in a.seeds if exists(arm, s)] for arm in ["ppo_mlp"] + REPR_ARMS}
    missing = [[arm, s] for arm, ss in seeds_of.items() for s in a.seeds if s not in ss]
    if missing:
        print("Missing runs (arm, seed): " + ", ".join(f"({m[0]}, {m[1]})" for m in missing))
    if not seeds_of["ppo_lstm"]:
        sys.exit(f"ERROR: no ppo_lstm runs (the Gate 1 control) under {a.results_root}/{a.task}/ppo_lstm")
    # non-LSTM arms need the same-seed ppo_lstm run for checkpoint matching
    for arm in REPR_ARMS[1:]:
        seeds_of[arm] = [s for s in seeds_of[arm] if s in seeds_of["ppo_lstm"]]

    res = {"task": a.task, "env_id": env_id, "seeds": a.seeds, "missing": missing, "arms": {}}
    if seeds_of["ppo_mlp"]:
        rets = [max(e["ret"] for e in load_evals(run_dir("ppo_mlp", s), "ppo_mlp", env_id))
                for s in seeds_of["ppo_mlp"]]
        res["arms"]["ppo_mlp"] = {"best_return": rets, "n_seeds": len(rets)}

    for arm in [x for x in REPR_ARMS if seeds_of[x]]:
        print(f"── {arm}")
        agent = AGENT_OF.get(arm, arm)
        per_seed = []
        for s in seeds_of[arm]:
            evals = load_evals(run_dir(arm, s), agent, env_id)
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
        res["arms"][arm] = {"per_seed": per_seed, "best_return": [r["best_return"] for r in per_seed],
                            "n_seeds": len(per_seed)}
        if arm == "ppo_ctm":
            res["arms"][arm]["tick_delta_r2"] = list(np.mean(
                [r["best"]["tick_delta_r2"] for r in per_seed], axis=0).astype(float))

    ret_lstm = float(np.mean(res["arms"]["ppo_lstm"]["best_return"]))
    for arm in [x for x in SYNC_ARMS if x in res["arms"]]:
        ps = res["arms"][arm]["per_seed"]
        m = {k: _mean_dicts([r["matched"][k] for r in ps]) for k in ("delta_r2", "r2_vis", "partial_r2")}
        c = {k: _mean_dicts([r["matched_lstm"][k + "_pca16"] for r in ps])
             for k in ("delta_r2", "r2_vis", "partial_r2")}
        valid = lambda d: {k: v for k, v in d.items() if v is not None}  # noqa: E731
        # mean_delta_arm / mean_delta_ctrl below are means of partial R² (spec §2)
        g = gate1(valid(m["partial_r2"]), valid(c["partial_r2"]),
                  float(np.mean(res["arms"][arm]["best_return"])), ret_lstm)
        g.update({"metric": "partial_r2", "n_seeds": len(ps), "arm_matched": m, "ctrl_pca16_matched": c})
        res["arms"][arm]["gate1"] = g

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)

    fmt = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
    rows = ["Means over {vx_b, vy_b, omega}. pR² = ΔR² / (1 − R²_vis). Gate 1 uses matched pR² vs "
            "the matched ppo_lstm PCA-16 control.", "",
            "| arm | n_seeds | return (mean ± std) | ΔR² ridge | R²_vis | pR² | ΔR² matched | pR² matched "
            "| ctrl pR² matched | MLP-probe R² | sign-cons. δ=+1 | Gate 1 | n_masked | pR² all steps |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    if META[env_id]["mask_flag_idx"] is not None:
        rows[0] += " All columns except 'pR² all steps' use masked steps only (velocity not shown)."
    vmean = lambda dct: _nanmean(list(dct.values()))  # noqa: E731
    for arm, d in res["arms"].items():
        ret = f"{np.mean(d['best_return']):.1f} ± {np.std(d['best_return']):.1f}"
        ps = d.get("per_seed")
        mean_of = lambda f: _nanmean([f(r) for r in ps]) if ps else None  # noqa: E731
        matched = arm not in ("ppo_lstm", "ppo_mlp")
        dr = mean_of(lambda r: vmean(r["best"]["delta_r2"]))
        rv = mean_of(lambda r: vmean(r["best"]["r2_vis"]))
        pr = mean_of(lambda r: vmean(r["best"]["partial_r2"]))
        dm = mean_of(lambda r: vmean(r["matched"]["delta_r2"])) if matched else None
        pm = mean_of(lambda r: vmean(r["matched"]["partial_r2"])) if matched else None
        cm = mean_of(lambda r: vmean(r["matched_lstm"]["partial_r2_pca16"])) if matched else None
        mlp = mean_of(lambda r: vmean(r["best"]["mlp_r2"]))
        sc = mean_of(lambda r: r["best"]["sign_consistency_plus1"])
        g = d.get("gate1")
        gate = "—" if g is None else ("PASS" if g["pass"] else "fail")
        nm = mean_of(lambda r: r["best"].get("n_masked"))
        pa = mean_of(lambda r: vmean(r["best"]["partial_r2_all"]) if "partial_r2_all" in r["best"] else None)
        rows.append(f"| {arm} | {d['n_seeds']} | {ret} | {fmt(dr)} | {fmt(rv)} | {fmt(pr)} | {fmt(dm)} | "
                    f"{fmt(pm)} | {fmt(cm)} | {fmt(mlp)} | {fmt(sc)} | {gate} | "
                    f"{'—' if nm is None else int(nm)} | {fmt(pa)} |")
    lp = res["arms"]["ppo_lstm"]["per_seed"]
    ctrl = lambda k: fmt(_nanmean([vmean(r["best"][k]) for r in lp]))  # noqa: E731
    rows.append("")
    rows.append(f"Control (ppo_lstm h_t, best ckpt): PCA-16 ΔR² = {ctrl('delta_r2_pca16')}, "
                f"R²_vis = {ctrl('r2_vis_pca16')}, pR² = {ctrl('partial_r2_pca16')}; random-16 ΔR² = "
                f"{ctrl('delta_r2_rand16')}, pR² = {ctrl('partial_r2_rand16')}")
    rows += ["", "## Missing runs", ""]
    rows += [f"- {m[0]} seed {m[1]}" for m in missing] or ["None."]
    md = "\n".join(rows) + "\n"
    with open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "gate1.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
