"""Export a trained tabular policy and parity fixtures for the Unity tactical layer (Phase B).

    .venv\\Scripts\\python.exe -m training.tactics.export_unity --run experiments/tactics/q_seed1

Writes to UnityProject/Assets/StreamingAssets/Tactics/:
  q_table.json      {"schema_version", "n_states", "n_actions", "q": [flat row-major], "visits": [...]}
  fixtures.json     states with the exact inputs the Unity discretiser/mask see, and the Python results
                    (bin, mask, greedy action with lowest-index ties).  The Play Mode test must agree exactly.

Tie rule (one rule everywhere): among the *legal* actions, the best Q value wins and ties keep the LOWEST
index.  Python's evaluated policy (``QTablePolicy`` default ``tie_break="lowest"``) and Unity's
``QTablePolicy.Choose`` both do this; seeded random ties exist only for exploration while training.  Two
tags on every fixture row pin the cases: ``tie`` (several legal actions share the best value) and
``maskedTie`` (the best unmasked value sits on an illegal action, so the choice is made among what is
left).  Values within ~1e-9 count as equal in Unity, ``np.isclose`` in Python; the exported table has no
distinct values that close.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

from training.tactics import q_learning as ql
from training.tactics.actions import KICK_REACH_DISTANCE, KICK_BALL_MAX_SPEED, valid_actions
from training.tactics.policies import QTablePolicy
from training.tactics.scripted import ScriptedPolicy
from training.tactics.state import N_BINS, SCHEMA_VERSION, discretize
from training.tactics.toy_env import RandomPolicy, ToyFootball, play_episode

OUT = os.path.join("UnityProject", "Assets", "StreamingAssets", "Tactics")


def state_row(s, restricted: bool) -> dict:
    p = lambda v: [float(v[0]), float(v[1])]
    return {"ball": p(s.ball_pos), "ballVel": p(s.ball_vel), "self": p(s.self_pos), "selfVel": p(s.self_vel),
            "mate": p(s.teammate_pos), "opp0": p(s.opponents_pos[0]), "opp1": p(s.opponents_pos[1]),
            "possession": ["self", "team", "opponent", "free"].index(s.possession), "restricted": bool(restricted),
            "matePresent": bool(s.teammate_present)}


def tie_flags(q_row, mask):
    """``tie``: several *legal* actions share the best legal value.  ``maskedTie``: a tie that masking changes,
    i.e. an illegal action also shares that value, so the unmasked lowest index differs from the legal one."""
    valid = [a for a in range(len(q_row)) if mask[a]]
    best = max(q_row[a] for a in valid)
    tied = [a for a in valid if abs(q_row[a] - best) <= 1e-9]
    tie = len(tied) > 1
    illegal_equal = any((not mask[a]) and abs(q_row[a] - best) <= 1e-9 for a in range(len(q_row)))
    return tie, bool(tie and illegal_equal)


def synthetic_states(n: int, seed: int = 7):
    """Random team-frame states (any pitch position), reaching bins real play rarely visits; the mask comes
    from the same Python rule the simulation uses, so the expected values are not hand-written."""
    from training.tactics.actions import compute_legal_mask
    from training.tactics.state import TacticalState, POSSESSION
    rng = np.random.default_rng(seed)
    pt = lambda: (float(rng.uniform(-8, 8)), float(rng.uniform(-12, 12)))
    rows = []
    for _ in range(n):
        ball, me, mate, o0, o1 = pt(), pt(), pt(), pt(), pt()
        bv = (float(rng.normal(0, 3)), float(rng.normal(0, 3)))
        restricted = bool(rng.random() < 0.25)
        present = bool(rng.random() >= 0.2)          # 20% of rows have no teammate (absent-entity case)
        mask = compute_legal_mask(controllable=True, restricted=restricted, ball_distance=math.dist(me, ball),
                                  ball_speed=math.hypot(*bv), teammate_present=present, pass_distance=math.dist(me, mate))
        rows.append((TacticalState(team=0, player=0, ball_pos=ball, ball_vel=bv, self_pos=me, self_vel=(0.0, 0.0),
                                   teammate_pos=mate, teammate_present=present, opponents_pos=(o0, o1),
                                   possession=POSSESSION[int(rng.integers(4))], legal_mask=tuple(mask)), restricted))
    return rows


def write_tie_fixtures(out_dir: str, n: int = 400, seed: int = 11):
    """A tie-heavy synthetic Q table (values from {0,1,2}) and states, with the action Python's real
    ``QTablePolicy`` picks for each.  Unity must pick the same on plain ties and on ties that only exist
    after illegal actions are masked.  (Trained tables have no tied rows, so ties need a constructed table.)"""
    from training.tactics.policies import QTablePolicy
    rng = np.random.default_rng(seed)
    tie_q = rng.integers(0, 3, size=(N_BINS, 6)).astype(float)
    table = ql.QTable(N_BINS, 6)
    table.Q = tie_q
    policy = QTablePolicy(table)                       # default tie_break="lowest"
    rows = []
    for st, restricted in synthetic_states(n, seed):
        mask = list(st.legal_mask)
        idx = discretize(st)
        a = policy.choose(st, valid_actions(mask), np.random.default_rng(0))
        tie, masked_tie = tie_flags(tie_q[idx], mask)
        row = state_row(st, restricted)
        row.update({"bin": idx, "mask": mask, "action": int(a), "tie": tie, "maskedTie": masked_tie})
        rows.append(row)
    ties, masked = sum(r["tie"] for r in rows), sum(r["maskedTie"] for r in rows)
    if ties < 50 or masked < 20:
        raise SystemExit(f"too few tie fixtures (tie {ties}, maskedTie {masked})")
    with open(os.path.join(out_dir, "tie_q_table.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "n_states": N_BINS, "n_actions": 6, "source_run": "synthetic-ties",
                   "q": tie_q.reshape(-1).tolist()}, f)
    with open(os.path.join(out_dir, "tie_fixtures.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "rows": rows}, f)
    return ties, masked


def write_scripted_fixtures(out_dir: str, n: int = 500) -> int:
    """Fixtures for the C# port of the scripted decision rules (ScriptedTacticalPolicy): raw state fields (both opponents, the player's slot) and the action
    Python's ScriptedPolicy chooses.  Sources: mixed play states and random synthetic states, so far, near and contested balls are all covered."""
    from training.tactics.scripted import ScriptedPolicy
    pol = ScriptedPolicy()
    rng = np.random.default_rng(5)
    rows = []
    for st, restricted in collect_states(n // 2, seed=77) + synthetic_states(n - n // 2, seed=9):
        mask = list(st.legal_mask)
        row = state_row(st, restricted)
        row.update({"slot": int(st.player), "mask": mask, "action": int(pol.choose(st, valid_actions(mask), rng))})
        rows.append(row)
    with open(os.path.join(out_dir, "scripted_fixtures.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "rows": rows}, f)
    return len(rows)


def collect_states(n: int, seed: int = 123):
    """States from mixed random/scripted play, plus the restart flag the toy env used."""
    rows = []
    env = ToyFootball()

    class Recorder:
        name = "rec"

        def __init__(self, inner):
            self.inner = inner

        def reset(self, e=0):
            self.inner.reset(e)

        def choose(self, s, valid, rng):
            if len(rows) < n and rng.random() < 0.5:
                restricted = env.restricted_team == s.team
                rows.append((s, restricted))
            return self.inner.choose(s, valid, rng)

    for ep in range(1000):
        if len(rows) >= n:
            break
        play_episode(env, [Recorder(RandomPolicy()), Recorder(ScriptedPolicy())], seed + ep, kickoff_team=ep % 2)
    return rows[:n]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--fixtures", type=int, default=300)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    pol = QTablePolicy.load(os.path.join(args.run, "q_policy.json"))
    os.makedirs(args.out, exist_ok=True)
    table = pol.table
    flat = table.Q.reshape(-1).tolist()
    with open(os.path.join(args.out, "q_table.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "n_states": table.n_states, "n_actions": table.n_actions,
                   "source_run": os.path.basename(args.run), "q": flat}, f)
    fixtures = []
    for s, restricted in collect_states(args.fixtures) + synthetic_states(args.fixtures):
        mask = list(s.legal_mask)
        idx = discretize(s)
        action = ql.greedy_action(table.Q[idx], valid_actions(mask))   # lowest index on ties
        row = state_row(s, restricted)
        tie, masked_tie = tie_flags(table.Q[idx], mask)
        row.update({"bin": idx, "mask": mask, "action": int(action), "tie": tie, "maskedTie": masked_tie})
        fixtures.append(row)
    with open(os.path.join(args.out, "fixtures.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "kickReach": KICK_REACH_DISTANCE,
                   "kickBallMaxSpeed": KICK_BALL_MAX_SPEED, "rows": fixtures}, f)
    ties, masked = write_tie_fixtures(args.out)
    n_scripted = write_scripted_fixtures(args.out)
    digest = hashlib.sha256(json.dumps(flat).encode()).hexdigest()[:16]
    print(f"exported {len(flat)} Q values (hash {digest}) and {len(fixtures)} fixtures "
          f"+ tie set ({ties} ties, {masked} of them changed by masking) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
