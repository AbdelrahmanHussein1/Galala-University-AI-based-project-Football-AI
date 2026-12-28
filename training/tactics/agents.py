"""Lecture 1: intelligent agents -- PEAS and the five agent types, plus the Lab 1 simulation.

Reflex, model-based, goal-based, utility-based and learning agents are implemented
as small, testable classes.  The football-specific controllers (scripted brain,
Q table, DQN) are mapped onto these types in ``docs/COURSE_CONCEPTS.md``; the
mapping describes what the code actually does rather than labelling it by analogy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from training.tactics import q_learning as ql
from training.tactics import search


# --------------------------------------------------------------------------
# PEAS
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PEAS:
    performance: Tuple[str, ...]
    environment: Tuple[str, ...]
    actuators: Tuple[str, ...]
    sensors: Tuple[str, ...]
    properties: Tuple[str, ...] = ()


SHUTTLE_PEAS = PEAS(
    performance=("safety", "travel time", "comfort", "energy", "punctuality"),
    environment=("roads", "pedestrians", "signs", "weather"),
    actuators=("steer", "brake", "accelerate", "doors", "horn", "alerts"),
    sensors=("cameras", "GPS", "LiDAR/radar", "speed", "door sensors", "maps"),
)

FOOTBALL_PEAS = PEAS(
    performance=("goals for/against", "win/draw/loss", "pass completion", "ball reach", "falls",
                 "rule violations"),
    environment=("24x16 m pitch", "ball", "four players", "rules and clock", "physics"),
    actuators=("tactical option (shoot/pass/dribble/support/defend/hold)",
               "capsule: 4 continuous actions", "humanoid: 42 motor actions"),
    sensors=("team-relative ball/self/teammate/opponent positions and velocities",
             "possession, time remaining, score difference", "capsule vector: 31 observations"),
    properties=("dynamic", "sequential", "multi-agent", "continuous", "partially observable"),
)


# --------------------------------------------------------------------------
# Agent types
# --------------------------------------------------------------------------
def reflex_agent(percept: Dict[str, bool]) -> str:
    """Lecture 1 p. 14, verbatim."""
    if percept["obstacle"]:
        return "TURN_LEFT"
    if percept["dark"]:
        return "TURN_LIGHT_ON"
    return "MOVE_FORWARD"


def study_agent(score: float, time_min: float, fatigue: float) -> str:
    """Lecture 1 p. 23, verbatim (a prioritised condition-action rule list)."""
    if fatigue > 7:
        return "Rest 20 minutes"
    if score < 60 and time_min >= 45:
        return "Solve targeted exercises"
    if score < 60:
        return "Review summary notes"
    if time_min >= 30:
        return "Attempt challenge problems"
    return "Quick flashcard revision"


class ReflexAgent:
    """Simple reflex agent: an ordered list of ``(condition, action)`` rules, no memory."""

    def __init__(self, rules: Sequence[Tuple[Callable[[dict], bool], str]], default: str):
        self.rules, self.default = list(rules), default

    def act(self, percept: dict) -> str:
        for cond, action in self.rules:
            if cond(percept):
                return action
        return self.default


class ModelBasedAgent:
    """Maze robot with an internal state: remembers visited cells and prefers new ones."""

    def __init__(self):
        self.visited = set()
        self.path: List[Tuple[int, int]] = []

    def act(self, percept: Dict) -> Tuple[int, int]:
        """``percept = {'pos': (r, c), 'neighbours': [(r, c), ...]}`` -> next cell."""
        pos = percept["pos"]
        self.visited.add(pos)
        fresh = [n for n in percept["neighbours"] if n not in self.visited]
        choice = fresh[0] if fresh else (self.path[-2] if len(self.path) > 1 else pos)  # backtrack
        if fresh:
            self.path.append(choice)
        elif len(self.path) > 1:
            self.path.pop()
        return choice

    def reset(self, pos: Tuple[int, int]):
        self.visited, self.path = set(), [pos]


class GoalBasedAgent:
    """State space + goal test + successor function; plans with BFS or A*."""

    def __init__(self, successors, goal_test, heuristic=None):
        self.successors, self.goal_test, self.heuristic = successors, goal_test, heuristic

    def plan(self, start):
        if self.heuristic is not None:
            path, _, _ = search.a_star(start, self.goal_test, self.successors, self.heuristic)
        else:
            path, _ = search.bfs(start, self.goal_test, self.successors)
        return path


ROUTES = {"A": {"time": 85, "safety": 65, "energy": 45},
          "B": {"time": 60, "safety": 90, "energy": 72},
          "C": {"time": 78, "safety": 75, "energy": 80}}


def utility(option: Dict[str, float], weights: Dict[str, float]) -> float:
    return sum(weights[k] * option[k] for k in weights)


class UtilityAgent:
    """Chooses the option with the highest weighted utility ``U = sum_k w_k * score_k``."""

    def __init__(self, weights: Dict[str, float]):
        self.weights = weights

    def scores(self, options: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        return {name: utility(o, self.weights) for name, o in options.items()}

    def choose(self, options: Dict[str, Dict[str, float]]) -> str:
        sc = self.scores(options)
        return max(sc, key=sc.get)


class LearningAgent:
    """Lecture 1's four learning-agent components around a Q table.

    * performance element: epsilon-greedy over legal actions,
    * critic: the environment reward signal,
    * learning element: the TD update,
    * problem generator: the exploration probability epsilon.
    """

    def __init__(self, n_states: int, n_actions: int, alpha=0.5, gamma=0.9, epsilon=0.2, seed=0):
        self.q = ql.QTable(n_states, n_actions)
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.rng = np.random.default_rng(seed)

    def act(self, s: int, valid: Iterable[int]) -> int:           # performance element
        return self.q.act(s, list(valid), self.epsilon, self.rng)

    def learn(self, s, a, r, s2, valid_next, done):               # critic feedback -> learning element
        return self.q.update(s, a, r, s2, valid_next, self.alpha, self.gamma, terminated=done)


# --------------------------------------------------------------------------
# Lab 1: percept dictionary, condition-action rules, 10-step simulation log
# --------------------------------------------------------------------------
PARKING_RULES = [
    (lambda p: p["occupancy"] >= 0.95, "NOTIFY_FULL"),
    (lambda p: p["occupancy"] >= 0.7 and p["user_distance"] < 500, "RECOMMEND_OTHER_LOT"),
    (lambda p: p["gate_car_waiting"], "ROUTE_TO_FREE_LOT"),
]


def simulate(agent: ReflexAgent, percepts: Sequence[dict], steps: int = 10) -> List[dict]:
    """Run ``steps`` decisions and log percept, action and (optional) outcome."""
    log = []
    for t in range(steps):
        p = percepts[t % len(percepts)]
        log.append({"step": t, "percept": dict(p), "action": agent.act(p)})
    return log


def parking_percepts(seed: int = 0, n: int = 10) -> List[dict]:
    rng = np.random.default_rng(seed)
    return [{"occupancy": float(rng.uniform(0.3, 1.0)), "user_distance": int(rng.integers(100, 2000)),
             "gate_car_waiting": bool(rng.random() < 0.3)} for _ in range(n)]
