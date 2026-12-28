"""Hybrid tactics: the scripted brain plays, a learned policy chooses the team's *style* every 2 s.

A style is a setting of the brain's own knobs (``scripted.ScriptedPolicy``: shot range, pass gain, supporter defends).  The learner sees a
coarse team-level situation (where the ball is, who has it, the score, the clock) and picks the style that maximises the team reward over the
next block (an SMDP: ``Q += alpha (R + gamma^k max Q' - Q)``).  Both players of a team read the same team-level state, so they always follow the
same style.  The same table drives Unity (``Tactics/StyleBrain.cs``) through ``export_style_table``.
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from training.tactics import q_learning as ql
from training.tactics.scripted import ScriptedPolicy
from training.tactics.state import TacticalState

BLOCK_TICKS = 10      # a style is held for 2 s (10 decision ticks of 0.2 s)
GAMMA_TICK = 0.99

# name, shot_range, pass_gain, supporter_defends
STYLES: List[Tuple[str, float, float, bool]] = [
    ("default", 12.0, 3.0, False),     # exactly the brain
    ("direct", 18.0, 5.0, False),      # shoot from further out, pass rarely
    ("build-up", 8.0, 1.5, False),     # pass and carry more, shoot only close in
    ("cautious", 12.0, 3.0, True),     # the second player always stays back to defend
]
N_STYLES = len(STYLES)

ZONES, POSS, LEAD, CLOCK = 3, 3, 3, 2
N_STYLE_STATES = ZONES * POSS * LEAD * CLOCK     # 54


def style_state(s: TacticalState) -> int:
    """Team-level state: ball zone x team possession (ours / theirs / free) x score (behind / level / ahead) x clock (first / second half)."""
    z = s.ball_pos[1]
    zone = 0 if z < -4.0 else (1 if z < 4.0 else 2)
    poss = {"self": 0, "team": 0, "opponent": 1, "free": 2}[s.possession]
    lead = 0 if s.score_diff < 0 else (1 if s.score_diff == 0 else 2)
    clock = 0 if s.time_remaining > 0.5 else 1
    return ((zone * POSS + poss) * LEAD + lead) * CLOCK + clock


class StylePolicy:
    """Per-player ``choose`` that follows the team's current style.  One instance per team; ``bind(env)`` gives it the match so it can
    measure the reward of each block (goals, completed passes, turnovers)."""
    name = "style"

    def __init__(self, table: Optional[ql.QTable] = None, team: int = 0, epsilon: float = 0.0, alpha: float = 0.1,
                 learn: bool = False, seed: int = 0):
        self.table = table or ql.QTable(N_STYLE_STATES, N_STYLES)
        self.team, self.epsilon, self.alpha, self.learn = team, epsilon, alpha, learn
        self.rng = np.random.default_rng([seed, 31337, team])
        self.env = None
        self.reset()
        self.style_counts = [0] * N_STYLES

    def bind(self, env) -> "StylePolicy":
        self.env = env
        return self

    def reset(self, episode_id: int = 0) -> None:
        self.block = -1
        self.style = 0
        self.prev: Optional[Tuple[int, int, float]] = None      # (state, style, reward baseline)
        self.base_score = self.base_passes = self.base_turn = 0
        self.inner = ScriptedPolicy()

    # ---- reward of the block just finished: goal difference + passes - turnovers --------------------------------
    def _snapshot(self) -> Tuple[int, int, int]:
        e, t = self.env, self.team
        return (e.score[t] - e.score[1 - t], e.stats[t].passes_completed, e.stats[t].turnovers)

    def _finish_block(self, s_next: Optional[int], terminated: bool, k: int) -> None:
        if self.prev is None or not self.learn:
            return
        st, style, _ = self.prev
        gd, pc, to = self._snapshot()
        r = (gd - self.base_score) + 0.05 * (pc - self.base_passes) - 0.05 * (to - self.base_turn)
        nxt = 0.0 if (terminated or s_next is None) else float(self.table.Q[s_next].max())
        target = r + (0.0 if terminated else (GAMMA_TICK ** k) * nxt)
        self.table.Q[st, style] += self.alpha * (target - self.table.Q[st, style])
        self.table.visits[st, style] += 1

    def end_episode(self, terminated: bool = False) -> None:
        self._finish_block(None, terminated, BLOCK_TICKS)
        self.prev = None

    def choose(self, state: TacticalState, valid: Sequence[int], rng: np.random.Generator) -> int:
        block = state.tick // BLOCK_TICKS
        if block != self.block:
            sidx = style_state(state)
            if self.env is not None and self.learn:
                self._finish_block(sidx, False, BLOCK_TICKS)
            if self.learn and self.rng.random() < self.epsilon:
                self.style = int(self.rng.integers(N_STYLES))
            else:
                self.style = int(np.argmax(self.table.Q[sidx]))           # lowest index on ties: the default style first
            self.block = block
            self.style_counts[self.style] += 1
            if self.env is not None:
                gd, pc, to = self._snapshot()
                self.base_score, self.base_passes, self.base_turn = gd, pc, to
            self.prev = (sidx, self.style, 0.0)
        _, shot_range, pass_gain, supporter_defends = STYLES[self.style]
        self.inner.shot_range, self.inner.pass_gain, self.inner.supporter_defends = shot_range, pass_gain, supporter_defends
        return self.inner.choose(state, valid, rng)

    # ---- model package ------------------------------------------------------------------------------------------------
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"kind": "style-table", "styles": [dict(name=n, shotRange=a, passGain=b, supporterDefends=c) for n, a, b, c in STYLES],
                       "n_states": N_STYLE_STATES, "q": self.table.Q.reshape(-1).tolist()}, f)

    @classmethod
    def load(cls, path: str, team: int = 0) -> "StylePolicy":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        t = ql.QTable(d["n_states"], len(d["styles"]))
        t.Q = np.array(d["q"], dtype=float).reshape(d["n_states"], len(d["styles"]))
        return cls(t, team=team)


# --------------------------------------------------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------------------------------------------------
def train_styles(seed: int, episodes: int = 6000, profile: str = "unity", match_seconds: float = 90.0,
                 opponents: Sequence[Tuple[str, float]] = (("scripted", 0.5), ("always_shoot", 0.25), ("park_the_bus", 0.25)),
                 eps0: float = 0.5, eps_decay: float = 0.9995, eps_min: float = 0.05, alpha: float = 0.1,
                 log=None) -> StylePolicy:
    from training.tactics import metrics
    from training.tactics.marl import HELD_OUT_OPPONENTS
    from training.tactics.toy_env import RandomPolicy, ToyFootball, physics_for, play_episode
    env = ToyFootball(match_seconds, 3, 0.99, physics_for(profile))
    pol = StylePolicy(learn=True, alpha=alpha, seed=seed)
    rng = np.random.default_rng([seed, 99])
    names = [n for n, _ in opponents]
    weights = np.array([w for _, w in opponents], float)
    weights /= weights.sum()
    base = metrics.SEED_RANGES["train"][0] + seed * 1_000_000
    recent = []
    for ep in range(episodes):
        side = (ep // 2) % 2
        pol.team = side
        pol.epsilon = max(eps_min, eps0 * eps_decay ** ep)
        opp_name = names[int(rng.choice(len(names), p=weights))]
        opp = {"scripted": ScriptedPolicy, "random": RandomPolicy, **HELD_OUT_OPPONENTS}[opp_name]()
        pols = [None, None]
        pols[side], pols[1 - side] = pol, opp
        res = play_episode(env, pols, base + ep, kickoff_team=ep % 2)
        recent.append(res["score"][side] - res["score"][1 - side])
        if log and (ep + 1) % 1000 == 0:
            log({"episode": ep + 1, "epsilon": round(pol.epsilon, 3), "recent_goal_diff": round(float(np.mean(recent[-1000:])), 3),
                 "styles_used": list(pol.style_counts)})
    pol.epsilon, pol.learn = 0.0, False
    return pol


def evaluate_styles(pol: StylePolicy, opponents: Sequence[str] = ("scripted", "always_shoot", "park_the_bus", "random"),
                    n: int = 200, profile: str = "unity", match_seconds: float = 90.0) -> Dict[str, dict]:
    """Goal difference of (style policy) vs (the opponent) and of (plain scripted) vs the same opponent, on the same final-test matches."""
    from training.tactics.evaluate import make_baseline, paired_comparison, run_matchup, summarize
    from training.tactics.marl import HELD_OUT_OPPONENTS
    seeds = [900_000_000 + i for i in range(n)]
    out = {}
    for name in opponents:
        make = (lambda nm=name: HELD_OUT_OPPONENTS[nm]()) if name in HELD_OUT_OPPONENTS else (lambda nm=name: make_baseline(nm))
        rec = run_matchup(pol, make(), seeds, match_seconds, 3, profile)
        base = run_matchup(ScriptedPolicy(), make(), seeds, match_seconds, 3, profile)
        out[name] = {"style": summarize(rec, f"style vs {name}"), "scripted": summarize(base, f"scripted vs {name}"),
                     "paired": paired_comparison(rec, base)}
    return out


def main(argv=None) -> int:
    import argparse, os, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--profile", default="unity")
    args = ap.parse_args(argv)
    run_dir = os.path.join("experiments", "tactics", args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    pol = train_styles(args.seed, args.episodes, args.profile, log=lambda r: print(r, flush=True))
    pol.save(os.path.join(run_dir, "style_table.json"))
    res = evaluate_styles(pol, profile=args.profile)
    with open(os.path.join(run_dir, "eval_final.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    for name, r in res.items():
        p = r["paired"]
        print(f"vs {name:13s} style gd {r['style']['goal_diff_mean']:+.2f}  scripted gd {r['scripted']['goal_diff_mean']:+.2f}  "
              f"paired {p['mean_improvement']:+.3f} [{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}]")
    print("styles chosen in eval:", pol.style_counts)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
