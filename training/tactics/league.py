"""Evaluation league across independently trained seeds (master plan M4 / M7 gates).

    .venv\\Scripts\\python.exe -m training.tactics.league --group q --runs q_seed1 q_seed2 q_seed3

For every run: matches against scripted, random, an old frozen snapshot (self-play runs
only) and the held-out opponents, on the frozen final-test seeds, with side swaps, ties
recorded and paired against the scripted policy playing the *same* matches.  Training-seed
variation is the unit of replication, so per-seed values are published next to a pooled
interval that resamples trained seeds first.

Promotion rule (fixed before looking at final-test results): promote a policy only if
(1) its pooled paired goal-difference improvement over scripted vs the scripted opponent
has a 95% CI above zero, (2) every trained seed's improvement is positive, (3) it shows no
collapse (goal-difference CI entirely below zero) against any held-out opponent, and
(4) it takes no illegal actions.  Otherwise it is reported as an educational experiment.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np
import yaml

from training.tactics import metrics
from training.tactics.evaluate import (load_run_policy, paired_comparison, run_matchup, summarize)
from training.tactics.marl import league_opponents
from training.tactics.scripted import ScriptedPolicy

EXPERIMENTS = os.path.join("experiments", "tactics")


def league_for_run(run_id: str, cfg: dict, baseline_cache: dict) -> dict:
    run_dir = os.path.join(EXPERIMENTS, run_id)
    policy = load_run_policy(run_dir)
    seeds = [cfg["seed_start"] + i for i in range(cfg["n_matches"])]
    ms, sl = cfg.get("match_seconds", 45.0), cfg.get("score_limit", 3)
    out = {"run_id": run_id, "matchups": {}}
    for name, opp in league_opponents(run_dir).items():
        rec = run_matchup(policy, opp, seeds, ms, sl, cfg.get("profile"))
        key = (name, os.path.basename(run_dir) if name.startswith("old_snapshot") else "shared")
        if key not in baseline_cache:
            baseline_cache[key] = run_matchup(ScriptedPolicy(), opp, seeds, ms, sl, cfg.get("profile"))
        base = baseline_cache[key]
        out["matchups"][name] = {"summary": summarize(rec, f"{run_id} vs {name}"),
                                 "scripted_baseline": summarize(base, f"scripted vs {name}"),
                                 "paired_vs_scripted": paired_comparison(rec, base),
                                 "paired_goal_diff": [r["goal_diff"] - b["goal_diff"] for r, b in zip(rec, base)],
                                 "raw_goal_diff": [r["goal_diff"] for r in rec]}
    return out


def aggregate(per_run: List[dict]) -> dict:
    names = sorted({m for r in per_run for m in r["matchups"]})
    table: Dict[str, dict] = {}
    for name in names:
        runs = [r for r in per_run if name in r["matchups"]]
        paired = [r["matchups"][name]["paired_goal_diff"] for r in runs]
        raw = [r["matchups"][name]["raw_goal_diff"] for r in runs]
        pooled_imp = metrics.clustered_bootstrap(paired)
        pooled_gd = metrics.clustered_bootstrap(raw)
        table[name] = {
            "n_trained_seeds": len(runs),
            "per_seed_goal_diff": [round(float(np.mean(x)), 3) for x in raw],
            "per_seed_improvement_over_scripted": [round(float(np.mean(x)), 3) for x in paired],
            "pooled_improvement": {"mean": pooled_imp[0], "ci95": [pooled_imp[1], pooled_imp[2]]},
            "pooled_goal_diff": {"mean": pooled_gd[0], "ci95": [pooled_gd[1], pooled_gd[2]]},
            "W_D_L_per_seed": [[r["matchups"][name]["summary"][k] for k in ("W", "D", "L")] for r in runs],
            "illegal_actions": sum(r["matchups"][name]["summary"]["illegal_actions"] for r in runs),
        }
    return table


def promotion_decision(table: dict) -> dict:
    s = table["scripted"]
    c1 = s["pooled_improvement"]["ci95"][0] > 0
    c2 = all(x > 0 for x in s["per_seed_improvement_over_scripted"])
    held = [n for n in ("always_shoot", "park_the_bus") if n in table]
    collapse = [n for n in held if table[n]["pooled_goal_diff"]["ci95"][1] < 0]
    c3 = not collapse
    c4 = all(table[n]["illegal_actions"] == 0 for n in table)
    return {"ci_above_zero_vs_scripted": c1, "all_seeds_positive": c2, "no_heldout_collapse": c3,
            "collapsed_against": collapse, "zero_illegal": c4, "promote": bool(c1 and c2 and c3 and c4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--config", default="config/tactics/evaluation.yaml")
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cache: dict = {}
    per_run = [league_for_run(r, cfg, cache) for r in args.runs]
    table = aggregate(per_run)
    decision = promotion_decision(table)
    result = {"group": args.group, "runs": args.runs, "eval_config": cfg, "table": table,
              "promotion": decision, "per_run": [{k: v for k, v in r.items()} for r in per_run]}
    for r in result["per_run"]:   # keep the file readable: drop the long raw vectors
        for m in r["matchups"].values():
            m.pop("paired_goal_diff", None)
            m.pop("raw_goal_diff", None)
    path = os.path.join(EXPERIMENTS, f"league_{args.group}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=float)
    for name, row in table.items():
        print(f"{name:16s} goal_diff/seed {row['per_seed_goal_diff']}  improvement vs scripted/seed "
              f"{row['per_seed_improvement_over_scripted']}  pooled {row['pooled_improvement']['mean']:+.3f} "
              f"[{row['pooled_improvement']['ci95'][0]:+.3f}, {row['pooled_improvement']['ci95'][1]:+.3f}]")
    print("promotion:", decision)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
