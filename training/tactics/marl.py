"""Multi-agent learning: independent Q-learners on matrix games, and pooled self-play.

* ``independent_q_learning`` -- Lecture 4 p. 26: each player runs Q-learning on its own,
  treating the other as part of the environment.  There is no guarantee it reaches a Nash
  equilibrium: it does in the prisoner's dilemma, may or may not coordinate in the
  corridor game, and cycles in rock-paper-scissors (non-stationary opponent).
* ``train_selfplay_q`` -- tabular Q team policy trained against a versioned opponent pool
  (current self, older snapshots, frozen scripted), with side/kick-off randomisation.
  Held-out opponents are never part of the pool (``HELD_OUT_OPPONENTS``).
"""
from __future__ import annotations

import copy
import json
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from analysis.tactics.payoff_matrix import Game
from training.tactics import metrics
from training.tactics import q_learning as ql
from training.tactics.actions import N_ACTIONS, TacticalAction as A, valid_actions
from training.tactics.policies import QTablePolicy
from training.tactics.scripted import ScriptedPolicy
from training.tactics.state import N_BINS, discretize


# --------------------------------------------------------------------------
# Independent Q-learning on a matrix game
# --------------------------------------------------------------------------
def independent_q_learning(game: Game, steps: int = 4000, alpha: float = 0.1, epsilon=None,
                           gamma: float = 0.0, seed: int = 0):
    """Two stateless Q-learners playing ``game`` repeatedly.

    ``epsilon`` is a float or ``f(t)``; default decays 1.0 -> 0.02.  ``gamma = 0`` because
    the repeated stateless game has no meaningful successor value.  Returns the joint-action
    history, the final Q rows and the empirical action frequencies over the last quarter.
    """
    rng = np.random.default_rng(seed)
    n, m = game.shape
    Q = [np.zeros(n), np.zeros(m)]
    eps_fn = epsilon if callable(epsilon) else (
        (lambda t: ql.epsilon_decay(t, 1.0, 0.999, 0.02)) if epsilon is None else (lambda t: epsilon))
    history = []
    greedy_history = []
    for t in range(steps):
        a = ql.epsilon_greedy_action(Q[0], None, eps_fn(t), rng)
        b = ql.epsilon_greedy_action(Q[1], None, eps_fn(t), rng)
        r_a, r_b = game.A[a, b], game.B[a, b]
        Q[0][a], _, _ = ql.td_update(Q[0][a], r_a, Q[0].max(), alpha, gamma)
        Q[1][b], _, _ = ql.td_update(Q[1][b], r_b, Q[1].max(), alpha, gamma)
        history.append((a, b))
        greedy_history.append((int(np.argmax(Q[0])), int(np.argmax(Q[1]))))
    tail = history[-steps // 4:]
    freq_a = np.bincount([a for a, _ in tail], minlength=n) / len(tail)
    freq_b = np.bincount([b for _, b in tail], minlength=m) / len(tail)
    return {"history": history, "greedy_history": greedy_history, "Q": Q,
            "freq": (freq_a, freq_b), "final_greedy": greedy_history[-1]}


def greedy_switches(greedy_history, window: int = 1000) -> int:
    """How often the greedy joint action changes over the last ``window`` steps (cycling)."""
    tail = greedy_history[-window:]
    return sum(1 for x, y in zip(tail[:-1], tail[1:]) if x != y)


def reaches_pure_nash(game: Game, result) -> bool:
    return tuple(result["final_greedy"]) in set(game.pure_nash())


# --------------------------------------------------------------------------
# Held-out opponents (never in the training pool)
# --------------------------------------------------------------------------
class AlwaysShootPolicy:
    """Takes every shot it can; otherwise falls back to defending."""
    name = "always_shoot"

    def reset(self, episode_id: int = 0) -> None:
        pass

    def choose(self, s, valid, rng=None) -> int:
        if s.legal_mask[A.SHOOT]:
            return int(A.SHOOT)
        return int(A.DEFEND)


class ParkTheBusPolicy:
    """Defends deep and only clears the ball from its own half."""
    name = "park_the_bus"

    def reset(self, episode_id: int = 0) -> None:
        pass

    def choose(self, s, valid, rng=None) -> int:
        if s.legal_mask[A.SHOOT] and s.ball_pos[1] < -4.0:
            return int(A.SHOOT)
        return int(A.DEFEND)


HELD_OUT_OPPONENTS = {"always_shoot": AlwaysShootPolicy, "park_the_bus": ParkTheBusPolicy}


# --------------------------------------------------------------------------
# Opponent pool and self-play
# --------------------------------------------------------------------------
class OpponentPool:
    """Versioned pool: frozen scripted, older snapshots of the learner, and the current self.

    ``mixture`` gives sampling weights for ``{"current", "old", "scripted"}``; weights of
    unavailable kinds (no snapshot yet) are renormalised away.
    """

    def __init__(self, mixture: Dict[str, float], seed: int):
        self.mixture = mixture
        self.snapshots: List[dict] = []     # {"version", "episode", "table"}
        self.rng = np.random.default_rng([seed, 4242])
        self.current_frozen: Optional[QTablePolicy] = None
        self.drawn: Dict[str, int] = {"current": 0, "old": 0, "scripted": 0}

    def add_snapshot(self, table: ql.QTable, episode: int) -> int:
        version = len(self.snapshots)
        self.snapshots.append({"version": version, "episode": episode, "table": copy.deepcopy(table)})
        return version

    def refresh_current(self, table: ql.QTable) -> None:
        self.current_frozen = QTablePolicy(copy.deepcopy(table), 0.0)

    def sample(self):
        kinds = {k: w for k, w in self.mixture.items()
                 if w > 0 and (k != "old" or self.snapshots) and (k != "current" or self.current_frozen)}
        names = list(kinds)
        p = np.array([kinds[k] for k in names], float)
        kind = names[int(self.rng.choice(len(names), p=p / p.sum()))]
        self.drawn[kind] += 1
        if kind == "scripted":
            return kind, "scripted", ScriptedPolicy()
        if kind == "current":
            return kind, "current", self.current_frozen
        snap = self.snapshots[int(self.rng.integers(len(self.snapshots)))]
        return kind, f"snapshot-{snap['version']}", QTablePolicy(snap["table"], 0.0)

    def describe(self) -> dict:
        return {"snapshots": [{"version": s["version"], "episode": s["episode"]} for s in self.snapshots],
                "draws": dict(self.drawn), "mixture": self.mixture}


def train_selfplay_q(cfg: dict, seed: int, run_dir: str) -> dict:
    from training.tactics.evaluate import make_baseline, run_matchup, summarize
    from training.tactics.toy_env import ToyFootball, physics_for, play_episode

    qc, ec, sp = cfg["q"], cfg["env"], cfg["selfplay"]
    env = ToyFootball(ec["match_seconds"], ec["score_limit"], ec["gamma"], physics_for(ec.get("profile")))
    table = ql.QTable(N_BINS, N_ACTIONS)
    pol = QTablePolicy(table, tie_seed=seed, tie_break="seeded")   # seeded ties while exploring
    pool = OpponentPool(sp["mixture"], seed)
    pool.refresh_current(table)
    os.makedirs(os.path.join(run_dir, "snapshots"), exist_ok=True)
    log = open(os.path.join(run_dir, "metrics.jsonl"), "w", encoding="utf-8")
    base = metrics.SEED_RANGES["train"][0] + seed * 1_000_000
    tune_seeds = [metrics.SEED_RANGES["tune"][0] + i for i in range(cfg.get("eval_matches", 40))]
    recent, t0 = [], time.time()
    for ep in range(cfg["episodes"]):
        if ep % sp["snapshot_every"] == 0:
            v = pool.add_snapshot(table, ep)
            QTablePolicy(copy.deepcopy(table)).save(os.path.join(run_dir, "snapshots", f"v{v}.json"))
        if ep % sp["refresh_every"] == 0:
            pool.refresh_current(table)
        pol.epsilon = ql.epsilon_decay(ep, qc["eps0"], qc["eps_decay"], qc["eps_min"])
        side = (ep // 2) % 2
        kind, opp_name, opp = pool.sample()

        def on_transition(r):
            table.update(discretize(r["s"]), r["a"], r["R"], discretize(r["s2"]), valid_actions(r["mask2"]),
                         qc["alpha"], qc["gamma"], terminated=r["terminated"], k=r["k"])

        pols = [None, None]
        pols[side], pols[1 - side] = pol, opp
        res = play_episode(env, pols, base + ep, kickoff_team=ep % 2, learners=(side,), on_transition=on_transition)
        recent.append(res["score"][side] - res["score"][1 - side])
        if (ep + 1) % cfg["eval_every"] == 0:
            pol.epsilon = 0.0
            tune = summarize(run_matchup(pol, make_baseline("scripted"), tune_seeds, ec["match_seconds"],
                                         ec["score_limit"], ec.get("profile")), "tune vs scripted")
            row = {"episode": ep + 1, "train_goal_diff_recent": float(np.mean(recent[-cfg["eval_every"]:])),
                   "tune_goal_diff_vs_scripted": tune["goal_diff_mean"], "pool": pool.describe()["draws"],
                   "wall_s": round(time.time() - t0, 1)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
    log.close()
    pol.epsilon = 0.0
    pol.save(os.path.join(run_dir, "q_policy.json"))
    with open(os.path.join(run_dir, "opponent_pool.json"), "w", encoding="utf-8") as f:
        json.dump(pool.describe() | {"held_out": sorted(HELD_OUT_OPPONENTS)}, f, indent=1)
    return {"type": "q", "file": "q_policy.json", "env_steps": int(table.visits.sum()),
            "opponent_versions": pool.describe()["snapshots"]}


# --------------------------------------------------------------------------
# Evaluation league
# --------------------------------------------------------------------------
def league_opponents(run_dir: Optional[str] = None) -> Dict[str, object]:
    """scripted, random, an old frozen snapshot (if the run has one) and the held-out opponents."""
    from training.tactics.toy_env import RandomPolicy
    league: Dict[str, object] = {"scripted": ScriptedPolicy(), "random": RandomPolicy()}
    if run_dir:
        snap = os.path.join(run_dir, "snapshots", "v1.json")
        if os.path.exists(snap):
            league["old_snapshot_v1"] = QTablePolicy.load(snap)
    for name, cls in HELD_OUT_OPPONENTS.items():
        league[name] = cls()
    return league
