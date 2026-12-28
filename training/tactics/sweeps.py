"""Lab 3 controlled sweeps: epsilon in {0, .1, .4}, alpha in {.05, .3, .9}, gamma in {.2, .6, .95}.

One parameter is varied while the others stay at the base setting (the middle values);
every cell is repeated over several training seeds and judged with a greedy policy
(epsilon = 0), as the lab asks.  Two environments:

* the Lecture 3 5x5 grid: does the greedy policy reach the goal in the 8 optimal steps?
* safe-vs-long (Lab 3 p. 7): which route does the greedy policy choose?  The optimal choice
  flips at gamma = sqrt(0.3) ~ 0.548, so gamma = 0.2 -> SAFE, 0.6 and 0.95 -> LONG.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict

import numpy as np

from training.tactics import gridworlds as gw
from training.tactics import q_learning as ql

BASE = {"epsilon": 0.1, "alpha": 0.3, "gamma": 0.95}
GRID = {"epsilon": [0.0, 0.1, 0.4], "alpha": [0.05, 0.3, 0.9], "gamma": [0.2, 0.6, 0.95]}


def grid_cell(params: dict, seeds, episodes: int = 300) -> dict:
    env = gw.GridEnv()
    q_star = ql.optimal_q(env, params["gamma"])
    reached, optimal, errs = 0, 0, []
    for s in seeds:
        q = ql.train_tabular(env, episodes, params["alpha"], params["gamma"], epsilon=params["epsilon"],
                             seed=s, max_steps=100)
        route = ql.greedy_route(q, env, max_steps=30)
        if env.is_terminal(route[-1]):
            reached += 1
            optimal += (len(route) - 1) == 8
        visited = q.visits > 0
        errs.append(float(np.abs(q.Q - q_star)[visited].mean()))
    n = len(seeds)
    return {"greedy_reaches_goal": reached / n, "greedy_is_optimal_8_steps": optimal / n,
            "mean_abs_q_error_on_visited": float(np.mean(errs))}


def safe_long_cell(params: dict, seeds, episodes: int = 300) -> dict:
    env = gw.safe_vs_long()
    best = int(np.argmax(ql.optimal_q(env, params["gamma"])[0]))
    picks = []
    for s in seeds:
        q = ql.train_tabular(env, episodes, params["alpha"], params["gamma"], epsilon=params["epsilon"], seed=s)
        picks.append(q.greedy(0, env.valid_actions(0)))
    return {"optimal_choice": "SAFE" if best == 4 else "LONG",
            "greedy_chooses_optimal": float(np.mean([p == best for p in picks])),
            "greedy_choices": {"SAFE": picks.count(4), "LONG": picks.count(1)}}


def run_sweeps(n_seeds: int = 20, episodes: int = 300) -> Dict[str, dict]:
    seeds = list(range(n_seeds))
    out: Dict[str, dict] = {"base": BASE, "n_seeds": n_seeds, "episodes": episodes, "grid": {}, "safe_vs_long": {}}
    for param, values in GRID.items():
        out["grid"][param], out["safe_vs_long"][param] = {}, {}
        for v in values:
            p = {**BASE, param: v}
            out["grid"][param][str(v)] = grid_cell(p, seeds, episodes)
            out["safe_vs_long"][param][str(v)] = safe_long_cell(p, seeds, episodes)
    return out


def main() -> int:
    res = run_sweeps()
    os.makedirs(os.path.join("experiments", "tactics"), exist_ok=True)
    path = os.path.join("experiments", "tactics", "sweeps.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for env_name in ("grid", "safe_vs_long"):
        print(env_name)
        for param, cells in res[env_name].items():
            for v, r in cells.items():
                print(f"  {param}={v}: {r}")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
