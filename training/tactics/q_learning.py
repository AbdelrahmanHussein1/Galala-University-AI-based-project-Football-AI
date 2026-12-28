"""Tabular Q-learning: TD update, greedy / epsilon-greedy, epsilon schedule, Q table.

Course sources: Lecture 2 (MDP, Q-update), Lecture 3 (Bellman, TD, greedy,
epsilon-greedy, decay) and Lab 3 (terminal TD, valid actions, sweeps).

Option-aware form used by the tactical layer (master plan, section 3/4): an option
that lasted ``k`` base ticks and accumulated discounted reward ``R`` bootstraps with
``gamma**k``.  ``k = 1`` gives the textbook one-step rule.
"""
from __future__ import annotations

import json
from typing import Iterable, List, Optional, Sequence

import numpy as np


# --------------------------------------------------------------------------
# TD update
# --------------------------------------------------------------------------
def td_target(r: float, gamma: float, max_next: float, terminated: bool = False, k: int = 1) -> float:
    """``r`` at a true termination, otherwise ``r + gamma**k * max_next``."""
    return r if terminated else r + (gamma ** k) * max_next


def td_update(q_old: float, r: float, max_next: float, alpha: float, gamma: float,
              terminated: bool = False, k: int = 1):
    """One Bellman/TD step.  Returns ``(q_new, target, td_error)``."""
    target = td_target(r, gamma, max_next, terminated, k)
    error = target - q_old
    return q_old + alpha * error, target, error


# --------------------------------------------------------------------------
# Action selection
# --------------------------------------------------------------------------
def _valid_list(valid: Optional[Sequence[int]], n: int) -> List[int]:
    return list(range(n)) if valid is None else list(valid)


def greedy_action(q_row: Sequence[float], valid: Optional[Sequence[int]] = None,
                  rng: Optional[np.random.Generator] = None) -> int:
    """argmax over *valid* actions.  Ties: lowest index, or seeded random with ``rng``."""
    acts = _valid_list(valid, len(q_row))
    if not acts:
        raise ValueError("no valid action (HOLD must always be legal)")
    best = max(q_row[a] for a in acts)
    ties = [a for a in acts if np.isclose(q_row[a], best)]
    return ties[0] if rng is None or len(ties) == 1 else int(rng.choice(ties))


def epsilon_greedy_action(q_row, valid, epsilon: float, rng: np.random.Generator,
                          tie_rng: Optional[np.random.Generator] = None) -> int:
    """With probability epsilon a uniformly random valid action, else greedy."""
    acts = _valid_list(valid, len(q_row))
    if rng.random() < epsilon:
        return int(acts[rng.integers(len(acts))])
    return greedy_action(q_row, acts, tie_rng)


def epsilon_greedy_probs(q_row, valid: Optional[Sequence[int]], epsilon: float) -> np.ndarray:
    """Selection probabilities over all actions (0 for invalid ones).

    Unique best of ``n`` valid actions: ``1 - eps + eps/n`` for it, ``eps/n`` for the
    rest.  With ties the greedy mass is shared equally between the tied actions.
    """
    probs = np.zeros(len(q_row))
    acts = _valid_list(valid, len(q_row))
    n = len(acts)
    best = max(q_row[a] for a in acts)
    ties = [a for a in acts if np.isclose(q_row[a], best)]
    for a in acts:
        probs[a] = epsilon / n
    for a in ties:
        probs[a] += (1 - epsilon) / len(ties)
    return probs


def epsilon_decay(episode: int, eps0: float = 0.90, decay: float = 0.988, eps_min: float = 0.02) -> float:
    """``max(eps_min, eps0 * decay**episode)`` -- the Lecture 3 / Lab 3 schedule."""
    return max(eps_min, eps0 * decay ** episode)


def exploration_roll(u: float, epsilon: float) -> str:
    """The Lecture 3 coin: ``u < epsilon`` explores (eps 0.3, u 0.12 -> explore)."""
    return "explore" if u < epsilon else "exploit"


# --------------------------------------------------------------------------
# Q table
# --------------------------------------------------------------------------
class QTable:
    """``Q[s, a]`` with legal-action masks, visit counts and JSON persistence."""

    def __init__(self, n_states: int, n_actions: int, init: float = 0.0):
        self.Q = np.full((n_states, n_actions), init, dtype=float)
        self.visits = np.zeros((n_states, n_actions), dtype=int)

    @property
    def n_states(self) -> int:
        return self.Q.shape[0]

    @property
    def n_actions(self) -> int:
        return self.Q.shape[1]

    def max_valid(self, s: int, valid: Optional[Iterable[int]] = None) -> float:
        acts = _valid_list(None if valid is None else list(valid), self.n_actions)
        return float(max(self.Q[s, a] for a in acts)) if acts else 0.0

    def update(self, s: int, a: int, r: float, s2: int, valid_next: Optional[Iterable[int]],
               alpha: float, gamma: float, terminated: bool = False, k: int = 1) -> float:
        """TD update with a mask on the next state's actions; returns the TD error."""
        max_next = 0.0 if terminated else self.max_valid(s2, valid_next)
        new, _, err = td_update(self.Q[s, a], r, max_next, alpha, gamma, terminated, k)
        self.Q[s, a] = new
        self.visits[s, a] += 1
        return err

    def greedy(self, s: int, valid=None, rng=None) -> int:
        return greedy_action(self.Q[s], valid, rng)

    def act(self, s: int, valid, epsilon: float, rng, tie_rng=None) -> int:
        return epsilon_greedy_action(self.Q[s], valid, epsilon, rng, tie_rng)

    def to_json(self) -> str:
        return json.dumps({"Q": self.Q.tolist(), "visits": self.visits.tolist()})

    @classmethod
    def from_json(cls, text: str) -> "QTable":
        d = json.loads(text)
        t = cls(len(d["Q"]), len(d["Q"][0]))
        t.Q = np.array(d["Q"], dtype=float)
        t.visits = np.array(d["visits"], dtype=int)
        return t

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path) -> "QTable":
        with open(path, encoding="utf-8") as f:
            return cls.from_json(f.read())


# --------------------------------------------------------------------------
# Generic training loop for any TabularEnv (see gridworlds.py)
# --------------------------------------------------------------------------
def train_tabular(env, episodes: int, alpha: float, gamma: float,
                  epsilon=lambda ep: epsilon_decay(ep), seed: int = 0, max_steps: int = 200,
                  random_starts: bool = False, q: Optional[QTable] = None) -> QTable:
    """Q-learning on ``env``.

    ``epsilon`` is a float or a function of the episode index.  ``random_starts``
    begins each episode from a random non-terminal state (the Lecture 2 procedure).
    """
    rng = np.random.default_rng(seed)
    q = q or QTable(env.n_states, env.n_actions)
    eps_fn = epsilon if callable(epsilon) else (lambda ep, v=epsilon: v)
    for ep in range(episodes):
        s = env.random_start(rng) if random_starts else env.start
        for _ in range(max_steps):
            if env.is_terminal(s):
                break
            a = q.act(s, env.valid_actions(s), eps_fn(ep), rng)
            r, s2, done = env.step(s, a)
            q.update(s, a, r, s2, env.valid_actions(s2), alpha, gamma, terminated=done)
            s = s2
            if done:
                break
    return q


def greedy_route(q: QTable, env, start: Optional[int] = None, max_steps: int = 50) -> List[int]:
    """Follow argmax Q (lowest-index ties) until a terminal state or ``max_steps``."""
    s = env.start if start is None else start
    route = [s]
    for _ in range(max_steps):
        if env.is_terminal(s):
            break
        a = q.greedy(s, env.valid_actions(s))
        _, s, _ = env.step(s, a)
        route.append(s)
    return route


def optimal_q(env, gamma: float, iterations: int = 500) -> np.ndarray:
    """Exact Q* by value iteration on a deterministic TabularEnv."""
    Q = np.zeros((env.n_states, env.n_actions))
    for _ in range(iterations):
        new = np.zeros_like(Q)
        for s in range(env.n_states):
            if env.is_terminal(s):
                continue
            for a in env.valid_actions(s):
                r, s2, done = env.step(s, a)
                nxt = 0.0 if done else max((Q[s2, b] for b in env.valid_actions(s2)), default=0.0)
                new[s, a] = r + gamma * nxt
        if np.allclose(new, Q, atol=1e-12):
            break
        Q = new
    return Q
