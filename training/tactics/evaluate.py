"""Held-out evaluation of tactical policies on the toy football environment.

Usage (from the project root)::

    .venv\\Scripts\\python.exe -m training.tactics.evaluate --run experiments/tactics/q_seed1 \\
        --config config/tactics/evaluation.yaml

Matches use fixed scenario seeds reserved for the final test (900,000,000+), alternate the
kick-off team and swap which side the evaluated policy plays, so every comparison is paired
(same seeds, starts and opponents).  Success is reported with denominators and intervals.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from training.tactics import metrics
from training.tactics.policies import QTablePolicy
from training.tactics.scripted import ScriptedPolicy
from training.tactics.toy_env import RandomPolicy, ToyFootball, physics_for, play_episode


def run_matchup(policy_a, policy_b, seeds: Sequence[int], match_seconds: float = 45.0,
                score_limit: int = 3, profile: Optional[str] = None) -> List[dict]:
    """Play one match per seed.  ``policy_a`` is the policy under test (its side alternates)."""
    env = ToyFootball(match_seconds=match_seconds, score_limit=score_limit, physics=physics_for(profile))
    records = []
    for seed in seeds:
        kickoff = seed % 2
        a_team = (seed // 2) % 2
        pols = [None, None]
        pols[a_team], pols[1 - a_team] = policy_a, policy_b
        res = play_episode(env, pols, seed, kickoff_team=kickoff)
        a, b = res["stats"][a_team], res["stats"][1 - a_team]
        gd = a["goals"] - b["goals"]
        records.append({"seed": seed, "a_team": a_team, "kickoff": kickoff, "goal_diff": gd,
                        "result": "W" if gd > 0 else ("L" if gd < 0 else "D"),
                        "stats_a": a, "stats_b": b, "ticks": res["ticks"]})
    return records


def summarize(records: List[dict], label: str = "") -> dict:
    n = len(records)
    w = sum(r["result"] == "W" for r in records)
    d = sum(r["result"] == "D" for r in records)
    l = sum(r["result"] == "L" for r in records)
    gd = [r["goal_diff"] for r in records]
    mean, lo, hi = metrics.bootstrap_ci(gd)
    tot = lambda k: sum(r["stats_a"][k] for r in records)
    pa, pc = tot("passes_attempted"), tot("passes_completed")
    sh, so = tot("shots"), tot("shots_on_target")
    return {
        "label": label, "n_matches": n,
        "W": w, "D": d, "L": l,
        "win_rate": w / n, "win_rate_ci95": metrics.wilson_interval(w, n),
        "non_loss_rate": (w + d) / n, "non_loss_ci95": metrics.wilson_interval(w + d, n),
        "goal_diff_mean": mean, "goal_diff_ci95": [lo, hi],
        "goals_for_per_match": tot("goals") / n,
        "goals_against_per_match": sum(r["stats_b"]["goals"] for r in records) / n,
        "passes_completed": pc, "passes_attempted": pa,
        "pass_completion": pc / pa if pa else None,
        "pass_completion_ci95": metrics.wilson_interval(pc, pa) if pa else None,
        "shots": sh, "shots_on_target": so,
        "turnovers_per_match": tot("turnovers") / n,
        "illegal_actions": tot("illegal"),
    }


def paired_comparison(records_x: List[dict], records_y: List[dict]) -> dict:
    """Paired goal-difference improvement of X over Y on identical (seed, side, kickoff) matches."""
    assert [r["seed"] for r in records_x] == [r["seed"] for r in records_y]
    mean, lo, hi = metrics.paired_diff_ci([r["goal_diff"] for r in records_x],
                                          [r["goal_diff"] for r in records_y])
    return {"metric": "goal_diff", "mean_improvement": mean, "ci95": [lo, hi],
            "ci_excludes_zero": bool(lo > 0 or hi < 0), "n_pairs": len(records_x)}


def make_baseline(name: str):
    return {"scripted": ScriptedPolicy, "random": RandomPolicy}[name]()


def load_run_policy(run_dir: str):
    with open(os.path.join(run_dir, "model_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    path = os.path.join(run_dir, meta["file"])
    if meta["type"] == "q":
        return QTablePolicy.load(path)
    from training.tactics.dqn import DQNPolicy
    return DQNPolicy.load(path)


def evaluate_run(run_dir: str, cfg: dict) -> dict:
    policy = load_run_policy(run_dir)
    seeds = [cfg["seed_start"] + i for i in range(cfg["n_matches"])]
    ms, sl = cfg.get("match_seconds", 45.0), cfg.get("score_limit", 3)
    out = {"run": run_dir, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "seeds": [seeds[0], seeds[-1]], "rows": {}, "paired_vs_scripted": {}}
    scripted = make_baseline("scripted")
    for opp_name in cfg["opponents"]:
        opp = make_baseline(opp_name)
        rec = run_matchup(policy, opp, seeds, ms, sl, cfg.get("profile"))
        out["rows"][f"policy_vs_{opp_name}"] = summarize(rec, f"policy vs {opp_name}")
        base = run_matchup(scripted, make_baseline(opp_name), seeds, ms, sl, cfg.get("profile"))
        out["rows"][f"scripted_vs_{opp_name}"] = summarize(base, f"scripted vs {opp_name}")
        out["paired_vs_scripted"][opp_name] = paired_comparison(rec, base)
    return out


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory with model_meta.json")
    ap.add_argument("--config", default="config/tactics/evaluation.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    result = evaluate_run(args.run, cfg)
    path = args.out or os.path.join(args.run, "eval_final.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    for k, row in result["rows"].items():
        print(f"{k:24s} n={row['n_matches']} W/D/L={row['W']}/{row['D']}/{row['L']} "
              f"goal_diff={row['goal_diff_mean']:+.2f} {row['goal_diff_ci95'][0]:+.2f}..{row['goal_diff_ci95'][1]:+.2f}")
    for k, p in result["paired_vs_scripted"].items():
        print(f"paired vs scripted ({k}): {p['mean_improvement']:+.3f} CI95 {p['ci95'][0]:+.3f}..{p['ci95'][1]:+.3f}")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
