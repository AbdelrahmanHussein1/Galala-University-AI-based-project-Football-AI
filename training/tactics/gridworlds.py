"""Deterministic tabular environments taken from the lectures, labs and midterm.

Every environment exposes the ``TabularEnv`` interface used by ``q_learning``:
``n_states, n_actions, start, valid_actions(s), step(s, a) -> (reward, s2, done),
is_terminal(s), random_start(rng)``.  In the room worlds the action index is the
room you move *to* (Lab 3: "the action number equals the room you move to").
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class RoomEnv:
    """Rooms joined by doors.  ``R[s][a]`` is the reward for moving s -> a, -1 = no door."""

    def __init__(self, R: Sequence[Sequence[float]], start: int, goals: Sequence[int],
                 terminal_goals: bool = True, name: str = ""):
        self.R = np.asarray(R, dtype=float)
        self.n_states = self.n_actions = self.R.shape[0]
        self.start = start
        self.goals = set(goals)
        self.terminal_goals = terminal_goals
        self.name = name
        self._valid = [[a for a in range(self.n_actions) if self.R[s, a] != -1]
                       for s in range(self.n_states)]

    def valid_actions(self, s: int) -> List[int]:
        return self._valid[s]

    def is_terminal(self, s: int) -> bool:
        return self.terminal_goals and s in self.goals

    def step(self, s: int, a: int):
        if a not in self._valid[s]:
            raise ValueError(f"invalid move {s}->{a}")
        done = self.terminal_goals and a in self.goals
        return float(self.R[s, a]), a, done

    def random_start(self, rng: np.random.Generator) -> int:
        choices = [s for s in range(self.n_states) if not self.is_terminal(s) and self._valid[s]]
        return int(choices[rng.integers(len(choices))])


def rooms_from_edges(n: int, edges: Sequence[Tuple[int, int]], goal_reward: Dict[int, float],
                     default: float = 0.0, directed: Sequence[Tuple[int, int]] = ()) -> np.ndarray:
    """Build an R matrix: ``goal_reward[room]`` is paid for entering that room."""
    R = -np.ones((n, n))
    for a, b in list(edges) + [(b, a) for a, b in edges] + list(directed):
        R[a, b] = goal_reward.get(b, default)
    return R


# ---- Lecture 2: six rooms, start 2, goal 5 (the printed R matrix) ----------
LECTURE2_R = [[-1, -1, -1, -1, 0, -1],
              [-1, -1, -1, 0, -1, 100],
              [-1, -1, -1, 0, -1, -1],
              [-1, 0, 0, -1, 0, -1],
              [0, -1, -1, 0, -1, 100],
              [-1, 0, -1, -1, 0, 100]]

# printed converged table (gamma = 0.8, normalised so the maximum is 100)
LECTURE2_Q_STAR = [[0, 0, 0, 0, 80, 0],
                   [0, 0, 0, 64, 0, 100],
                   [0, 0, 0, 64, 0, 0],
                   [0, 80, 51, 0, 80, 0],
                   [64, 0, 0, 64, 0, 100],
                   [0, 80, 0, 0, 80, 100]]


def lecture2_rooms(terminal_goal: bool = True) -> RoomEnv:
    return RoomEnv(LECTURE2_R, start=2, goals=[5], terminal_goals=terminal_goal, name="lecture2")


def lecture2_reference_table() -> np.ndarray:
    """Reproduce the printed table: absorbing goal (5->5 pays 100), gamma 0.8, rescaled to 100."""
    env = lecture2_rooms(terminal_goal=False)
    from training.tactics.q_learning import optimal_q
    Q = optimal_q(env, 0.8, iterations=2000)
    return Q / Q.max() * 100


# ---- Lab 3 problems ----------------------------------------------------------
def lab3_problem1() -> RoomEnv:
    """Edges 0-1, 1-2, 1-3, 2-3; entering room 3 pays 100."""
    R = rooms_from_edges(4, [(0, 1), (1, 2), (1, 3), (2, 3)], {3: 100})
    return RoomEnv(R, start=0, goals=[3], name="lab3-p1")


LAB3_P1_STEPS = [(2, 1, 0, 1), (1, 3, 100, 3), (0, 1, 0, 1), (1, 3, 100, 3), (2, 1, 0, 1), (2, 3, 100, 3)]
LAB3_P1_EXPECTED = [0, 50, 20, 75, 30, 50]
LAB3_P1_FINAL = [[0, 20, 0, 0], [0, 0, 0, 75], [0, 30, 0, 50], [0, 0, 0, 0]]


def lab3_problem2() -> RoomEnv:
    """Edges 0-1, 0-2, 1-3, 2-3; entering 3 pays +50, entering 2 pays -10."""
    R = rooms_from_edges(4, [(0, 1), (0, 2), (1, 3), (2, 3)], {3: 50, 2: -10})
    return RoomEnv(R, start=0, goals=[3], name="lab3-p2")


LAB3_P2_STEPS = [(0, 2, -10, 2), (2, 3, 50, 3), (0, 1, 0, 1), (1, 3, 50, 3), (0, 2, -10, 2), (0, 1, 0, 1)]
LAB3_P2_EXPECTED = [-5, 25, 0, 25, 3.75, 11.25]
LAB3_P2_FINAL = [[0, 11.25, 3.75, 0], [0, 0, 0, 25], [0, 0, 0, 25], [0, 0, 0, 0]]


def apply_trace(env: RoomEnv, steps, alpha: float, gamma: float):
    """Replay ``(s, a, r, s2)`` experiences by hand; returns ``(QTable, updated values)``."""
    from training.tactics.q_learning import QTable
    q = QTable(env.n_states, env.n_actions)
    values = []
    for s, a, r, s2 in steps:
        q.update(s, a, r, s2, env.valid_actions(s2), alpha, gamma, terminated=env.is_terminal(s2))
        values.append(float(q.Q[s, a]))
    return q, values


# ---- midterm: warehouse -------------------------------------------------------
WAREHOUSE_MOVES = {0: [1, 3], 1: [0, 2, 4], 2: [1, 5], 3: [0, 4], 4: [1, 3, 5], 5: [2, 4]}


def warehouse() -> RoomEnv:
    R = -np.ones((6, 6))
    for s, nxt in WAREHOUSE_MOVES.items():
        for a in nxt:
            R[s, a] = 100 if a == 5 else 0
    return RoomEnv(R, start=0, goals=[5], name="warehouse")


# ---- Lab 3: safe vs long route (gamma decides) --------------------------------
def safe_vs_long() -> RoomEnv:
    """START(0): SAFE -> end(4) pays +3; LONG -> ROOM1(1) -> ROOM2(2) -> GOAL(3) pays +10."""
    R = -np.ones((5, 5))
    R[0, 4] = 3
    R[0, 1] = 0
    R[1, 2] = 0
    R[2, 3] = 10
    return RoomEnv(R, start=0, goals=[3, 4], name="safe-vs-long")


def long_route_value(gamma: float) -> float:
    return 10 * gamma ** 2


# ---- Lecture 3: 5x5 grid ------------------------------------------------------
class GridEnv:
    """5x5 grid, start bottom-left (4,0), goal top-right (0,4), walls as drawn.

    Actions: 0 UP, 1 RIGHT, 2 DOWN, 3 LEFT.  Reward -1 per step, +100 on entering the goal.
    Walls and edges are illegal moves (masked), so Q-learning sees only legal actions.
    """
    ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    NAMES = ["UP", "RIGHT", "DOWN", "LEFT"]

    def __init__(self, size: int = 5, walls=((1, 1), (2, 3), (3, 1)), start=(4, 0), goal=(0, 4)):
        self.size, self.walls, self.start_rc, self.goal_rc = size, set(walls), start, goal
        self.n_states, self.n_actions = size * size, 4
        self.start = self.enc(start)

    def enc(self, rc) -> int:
        return rc[0] * self.size + rc[1]

    def dec(self, s: int):
        return divmod(s, self.size)

    def _ok(self, rc) -> bool:
        return 0 <= rc[0] < self.size and 0 <= rc[1] < self.size and rc not in self.walls

    def valid_actions(self, s: int) -> List[int]:
        r, c = self.dec(s)
        return [a for a, (dr, dc) in enumerate(self.ACTIONS) if self._ok((r + dr, c + dc))]

    def is_terminal(self, s: int) -> bool:
        return self.dec(s) == self.goal_rc

    def step(self, s: int, a: int):
        r, c = self.dec(s)
        dr, dc = self.ACTIONS[a]
        rc = (r + dr, c + dc)
        if not self._ok(rc):
            raise ValueError("illegal move")
        done = rc == self.goal_rc
        return (100.0 if done else -1.0), self.enc(rc), done

    def random_start(self, rng) -> int:
        cells = [self.enc((r, c)) for r in range(self.size) for c in range(self.size)
                 if (r, c) not in self.walls and (r, c) != self.goal_rc]
        return int(cells[rng.integers(len(cells))])

    def neighbours(self, rc):
        return [(rc[0] + dr, rc[1] + dc) for dr, dc in self.ACTIONS if self._ok((rc[0] + dr, rc[1] + dc))]


# ---- Lecture 3: the greedy trap -----------------------------------------------
def greedy_trap(epsilon: float, steps: int = 300, alpha: float = 0.5, seed: int = 0):
    """Two arms: A pays 3 (estimate 3), B pays 10 (estimate 0).  Returns final estimates and pulls."""
    from training.tactics.q_learning import epsilon_greedy_action
    rng = np.random.default_rng(seed)
    est = [3.0, 0.0]
    true = [3.0, 10.0]
    pulls = [0, 0]
    for _ in range(steps):
        a = epsilon_greedy_action(est, None, epsilon, rng)
        est[a] += alpha * (true[a] - est[a])
        pulls[a] += 1
    return est, pulls
