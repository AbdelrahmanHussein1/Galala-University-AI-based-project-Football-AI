"""Course report: runs every lecture/lab example and writes experiments/tactics/course_report.md.

    .venv\\Scripts\\python.exe -m analysis.tactics.report

Everything in sections 1-5 is recomputed live from the code (not pasted), so the report cannot
drift from the implementation.  Section 6 embeds saved experiment results when they exist.
"""
from __future__ import annotations

import json
import os
import sys
from typing import List

import numpy as np

from analysis.tactics import coalition as co
from analysis.tactics import equilibria as eq
from analysis.tactics import game_tree as gt
from analysis.tactics import payoff_matrix as pm
from analysis.tactics import tictactoe as ttt
from training.tactics import agents as ag
from training.tactics import gridworlds as gw
from training.tactics import q_learning as ql
from training.tactics import search

OUT = os.path.join("experiments", "tactics", "course_report.md")
EXP = os.path.join("experiments", "tactics")


def md_table(header: List[str], rows: List[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def f(x, nd=3):
    return f"{x:.{nd}f}".rstrip("0").rstrip(".") if isinstance(x, (float, np.floating)) else str(x)


def section_agents() -> str:
    env = gw.GridEnv()
    succ = search.grid_successors(env)
    goal = lambda rc: rc == env.goal_rc
    path, cost, expanded = search.a_star(env.start_rc, goal, succ, search.manhattan(env.goal_rc))
    _, bfs_expanded = search.bfs(env.start_rc, goal, succ)
    sc = ag.UtilityAgent({"safety": 0.45, "time": 0.35, "energy": 0.20}).scores(ag.ROUTES)
    sc2 = ag.UtilityAgent({"safety": 0.5, "time": 0.3, "energy": 0.2}).scores(ag.ROUTES)
    log = ag.simulate(ag.ReflexAgent(ag.PARKING_RULES, "STAY"), ag.parking_percepts(0), 10)
    s = ["## 1. Intelligent agents (Lecture 1, Lab 1)", "",
         "**PEAS of the football agent**: " + "; ".join(
             f"{k}: {', '.join(getattr(ag.FOOTBALL_PEAS, k)[:3])}..." for k in
             ("performance", "environment", "actuators", "sensors")), "",
         "**Utility agent** (route scores, weights safety/time/energy):", "",
         md_table(["Route", "U (0.45/0.35/0.20)", "U (0.5/0.3/0.2)"],
                  [[r, f(sc[r], 2), f(sc2[r], 2)] for r in "ABC"]),
         "", f"Best route: **{max(sc, key=sc.get)}** with the first weights, **{max(sc2, key=sc2.get)}** with the second "
         "-- the best choice depends on the utility weights.", "",
         f"**Goal-based agent** on the 5x5 grid: A* path length {len(path) - 1} (cost {f(cost, 0)}), expanding {expanded} nodes "
         f"vs BFS {bfs_expanded}.", "",
         "**Lab 1: 10-step reflex log**", "",
         md_table(["step", "occupancy", "user dist (m)", "action"],
                  [[e["step"], f(e["percept"]["occupancy"], 2), e["percept"]["user_distance"], e["action"]] for e in log])]
    return "\n".join(s)


def section_q() -> str:
    rows = []
    for name, (q, r, m, a, g, term) in {
        "Lecture 2/3: Q(1,5)": (20, 100, 40, 0.5, 0.9, False),
        "Lecture 2: Q(2,3)": (0, 0, 80, 0.5, 0.9, False),
        "Lecture 3 check": (12, 4, 20, 0.25, 0.9, False),
        "Lab 3 task 1": (15, 2, 40, 0.2, 0.9, False),
        "Lab 3 normal": (8, 5, 30, 0.5, 0.9, False),
        "Lab 3 terminal": (8, 5, 30, 0.5, 0.9, True),
        "Midterm MCQ 7": (4, 2, 6, 0.5, 0.9, False)}.items():
        new, tgt, err = ql.td_update(q, r, m, a, g, term)
        rows.append([name, q, r, m, a, g, "yes" if term else "no", f(tgt, 2), f(err, 2), f(new, 2)])
    p1, v1 = gw.apply_trace(gw.lab3_problem1(), gw.LAB3_P1_STEPS, 0.5, 0.8)
    p2, v2 = gw.apply_trace(gw.lab3_problem2(), gw.LAB3_P2_STEPS, 0.5, 0.9)
    probs = ql.epsilon_greedy_probs([8, 12, 5], None, 0.3)
    env = gw.lecture2_rooms()
    q = ql.train_tabular(env, 600, 1.0, 0.8, epsilon=0.5, seed=0, random_starts=True)
    s = ["## 2. Q-learning and exploration (Lectures 2-3, Lab 3, midterm)", "",
         md_table(["example", "Q_old", "r", "max Q'", "alpha", "gamma", "terminal", "target", "TD error", "new Q"], rows), "",
         f"Lab 3 Problem 1 successive values {[f(x, 2) for x in v1]}; final Q rows {p1.Q.tolist()}", "",
         f"Lab 3 Problem 2 successive values {[f(x, 2) for x in v2]}; final Q rows {p2.Q.tolist()}", "",
         f"Epsilon-greedy with eps = 0.3 over Q = (8, 12, 5): P = {[f(x, 2) for x in probs]} (the unique best gets 1 - eps + eps/n = 0.8).", "",
         f"Lecture 2 rooms, learned greedy route from room 2: **{ql.greedy_route(q, env, 2)}**.", "",
         f"Safe-vs-long switch at gamma = sqrt(0.3) = {f(0.3 ** 0.5, 4)}: long-route value 10*gamma^2 is "
         f"{f(gw.long_route_value(0.2), 2)} (gamma 0.2), {f(gw.long_route_value(0.6), 2)} (0.6), {f(gw.long_route_value(0.95), 3)} (0.95) vs SAFE = 3."]
    path = os.path.join(EXP, "sweeps.json")
    if os.path.exists(path):
        sw = json.load(open(path, encoding="utf-8"))
        rows = []
        for param, cells in sw["grid"].items():
            for v, r in cells.items():
                sl = sw["safe_vs_long"][param][v]
                rows.append([param, v, f(r["greedy_is_optimal_8_steps"], 2), f(r["mean_abs_q_error_on_visited"], 1),
                             sl["optimal_choice"], f(sl["greedy_chooses_optimal"], 2)])
        s += ["", f"**Controlled sweeps** ({sw['n_seeds']} seeds x {sw['episodes']} episodes, base eps 0.1 / alpha 0.3 / gamma 0.95, greedy judging):", "",
              md_table(["param", "value", "grid: greedy optimal", "grid: mean abs(Q-Q*)", "safe/long optimal", "chooses optimal"], rows)]
    return "\n".join(s)


def section_games() -> str:
    games = [pm.robot_corridor(), pm.price_game(), pm.prisoners_dilemma(), pm.netflix_spotify(),
             pm.coordination_game(), pm.rock_paper_scissors(), pm.cyber_attack_defence(), pm.matching_pennies()]
    rows = []
    for g in games:
        mixed = None
        if g.shape == (2, 2):
            m = eq.mixed_2x2(g)
            mixed = None if m is None else f"x={[f(v, 3) for v in m[0]]}, y={[f(v, 3) for v in m[1]]}"
        if g.is_zero_sum():
            x, y, v = eq.solve_zero_sum(g.A)
            mixed = f"x={[f(t, 3) for t in x]}, y={[f(t, 3) for t in y]}, value={f(v, 3)}"
        rows.append([g.name, g.labelled_nash() or "none", mixed or "-"])
    phi = co.shapley_subsets(["A", "B", "C"], co.data_centre_v)
    s = ["## 3. Game theory (Lecture 4, Game Theory Lab 3)", "",
         md_table(["game", "pure Nash", "mixed / zero-sum solution"], rows), "",
         "Dominance: price game -> Low strictly dominant for both; prisoner's dilemma -> Implicate dominant. "
         "Netflix/Spotify: the unique NE ($10,$10) = (50,50) is Pareto-dominated by ($15,$15) = (60,60).", "",
         f"**Shapley (data centre)**: {{{', '.join(f'{k}: {f(v, 0)}' for k, v in phi.items())}}}; "
         f"efficiency {co.is_efficient(phi, ['A', 'B', 'C'], co.data_centre_v)}, "
         f"core {co.in_core(phi, ['A', 'B', 'C'], co.data_centre_v)}; final costs {co.cost_shares(phi)}.", "",
         "Source-document errors noted while verifying: the zero-sum cyber game heading says value +1/3 but the body (and this "
         "computation) gives 1.5; the data-centre doc prints A's share as 30% (it is 33.3%)."]
    return "\n".join(s)


def trace_lines(tree, limit=12):
    v, st = gt.alphabeta(tree)
    return v, st


def section_trees() -> str:
    rows = []
    for name, t in (("Lecture 5 ex. 1", gt.lecture5_example1()), ("Market entry", gt.market_entry()),
                    ("Lecture 5 ex. 3", gt.lecture5_example3()), ("Lecture 5 ex. 4 / Lab 05 ex. 3", gt.lecture5_example4()),
                    ("Lab 05 practice 1", gt.practice1()), ("Midterm Q3-B", gt.midterm_tree())):
        payoff, plan = gt.backward_induction(t)
        rows.append([name, payoff, plan, " -> ".join(gt.equilibrium_path(t, plan))])
    mm = []
    for name, t in (("toy", gt.TOY_TREE), ("Lab 05 tree", gt.LAB_TREE), ("Practice 2", gt.PRACTICE2_TREE),
                    ("Lab tree, root reversed", gt.LAB_TREE[::-1]), ("Lab tree, all reversed", gt.reverse_all(gt.LAB_TREE))):
        v, st = gt.alphabeta(t)
        total = len(gt.leaves_of(t))
        mm.append([name, gt.minimax(t), total, st["leaves"], st["pruned"], st["cuts"]])
    _, v, n_mm = ttt.best_move(["."] * 9, "X", False)
    _, _, n_ab = ttt.best_move(["."] * 9, "X", True)
    lab = gt.alphabeta(gt.LAB_TREE)[1]["trace"]
    mp = gt.nash_equilibria(gt.market_entry())
    s = ["## 4. Sequential games and search (Lecture 5, Lab 05)", "",
         "**Backward induction / SPNE** (full plans, ties keep the first move):", "",
         md_table(["tree", "outcome", "plan (every node)", "path"], rows), "",
         f"Market entry has {len(mp)} pure Nash equilibria but only one subgame-perfect: "
         f"{gt.subgame_perfect_equilibria(gt.market_entry())}. (Stay Out, Fight) relies on a non-credible threat.", "",
         "Practice 1 of Lab 05 is *claimed* to have a Nash-but-not-SPNE profile (Top/Down at Z, Left/Left); full "
         f"normal-form enumeration finds only {len(gt.nash_equilibria(gt.practice1()))} pure Nash equilibrium (the SPNE) -- "
         "recorded as an unverified claim of the handout (see docs/COURSE_CONCEPTS.md).", "",
         "**Minimax vs alpha-beta**:", "",
         md_table(["tree", "minimax value", "leaves", "alpha-beta leaves", "pruned (L->R)", "cut at"], mm), "",
         "Alpha-beta trace on the Lab 05 tree:", "", "```", *lab, "```", "",
         f"Tic-tac-toe, empty board: value {v}; nodes below the root minimax {n_mm:,} vs alpha-beta {n_ab:,} "
         f"({n_ab / n_mm:.1%}); random 1000 trees depth 4 / branching 3 average "
         f"{gt.pruning_experiment():.1f} of 81 leaves."]
    return "\n".join(s)


def section_football() -> str:
    s = ["## 5. Football tactics on the toy environment", "",
         "> These results are for the *toy* 2v2 option-level simulation in `training/tactics/toy_env.py`. They demonstrate the "
         "algorithms and the evaluation protocol; they do **not** show the Unity humanoid match improves. The match is "
         "simultaneous and continuous, and the matrix/tree games are teaching abstractions, not solutions of football."]
    for group in ("q", "dqn", "selfplay"):
        path = os.path.join(EXP, f"league_{group}.json")
        if not os.path.exists(path):
            continue
        d = json.load(open(path, encoding="utf-8"))
        rows = []
        for opp, r in d["table"].items():
            rows.append([opp, r["per_seed_goal_diff"], r["per_seed_improvement_over_scripted"],
                         f"{r['pooled_improvement']['mean']:+.3f} [{r['pooled_improvement']['ci95'][0]:+.3f}, {r['pooled_improvement']['ci95'][1]:+.3f}]"])
        pr = d["promotion"]
        s += ["", f"### Group `{group}` (runs {', '.join(d['runs'])}; {d['eval_config']['n_matches']} matches per matchup per seed, final-test seeds)", "",
              md_table(["opponent", "goal diff per trained seed", "improvement over scripted per seed", "pooled improvement (clustered 95% CI)"], rows), "",
              f"Promotion rule: CI above zero vs scripted = {pr['ci_above_zero_vs_scripted']}, all seeds positive = {pr['all_seeds_positive']}, "
              f"no held-out collapse = {pr['no_heldout_collapse']}, zero illegal = {pr['zero_illegal']} -> **promote: {pr['promote']}**."]
    if len(s) == 3:
        s += ["", "_No league results saved yet; run `experiments/tactics/run_all.sh`._"]
    return "\n".join(s)


def main() -> int:
    parts = ["# AI Football Arena -- course concepts report", "",
             "Generated by `python -m analysis.tactics.report`. Sections 1-4 are recomputed from the code each run.", "",
             section_agents(), "", section_q(), "", section_games(), "", section_trees(), "", section_football(), "",
             "## 6. Limitations", "",
             "- Toy-environment results do not transfer automatically to the Unity humanoid match (Phase B work: tactical interface, "
             "side channel, Unity-side inference parity, humanoid evaluation).",
             "- Three trained seeds give unstable pooled intervals; per-seed values are published beside them.",
             "- The scripted opponent in the toy environment is a port of the *decision rules* of `ScriptedFootballBrain.cs`, "
             "not of its motor behaviour.", ""]
    os.makedirs(EXP, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
