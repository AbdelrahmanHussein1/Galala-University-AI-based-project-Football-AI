"""Cooperative games: characteristic function, Shapley value, core.

Course source: AiBasedProg Lab 3 (data-centre coalition) and Lecture 4 p. 23.
``v`` maps a ``frozenset`` of players to the coalition's worth (utility/savings).
Shapley values are offline analysis; they do not assume binding agreements.
"""
from __future__ import annotations

import itertools
import math
from typing import Callable, Dict, FrozenSet, Iterable, List, Sequence

Value = Callable[[FrozenSet[str]], float]


def shapley_subsets(players: Sequence[str], v: Value) -> Dict[str, float]:
    """phi_i = sum_S |S|!(n-|S|-1)!/n! * (v(S u {i}) - v(S)) over S subset N\\{i}."""
    n = len(players)
    phi = {}
    for i in players:
        others = [p for p in players if p != i]
        total = 0.0
        for k in range(n):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for S in itertools.combinations(others, k):
                s = frozenset(S)
                total += w * (v(s | {i}) - v(s))
        phi[i] = total
    return phi


def shapley_permutations(players: Sequence[str], v: Value) -> Dict[str, float]:
    """Average marginal contribution over all join orders (equals the subset form)."""
    phi = {p: 0.0 for p in players}
    perms = list(itertools.permutations(players))
    for order in perms:
        joined = frozenset()
        for p in order:
            phi[p] += v(joined | {p}) - v(joined)
            joined = joined | {p}
    return {p: x / len(perms) for p, x in phi.items()}


def marginal_contributions(player: str, players: Sequence[str], v: Value) -> Dict[tuple, float]:
    out = {}
    for order in itertools.permutations(players):
        before = frozenset(order[: order.index(player)])
        out[order] = v(before | {player}) - v(before)
    return out


def coalitions(players: Sequence[str]) -> List[FrozenSet[str]]:
    return [frozenset(c) for k in range(1, len(players) + 1)
            for c in itertools.combinations(players, k)]


def is_efficient(phi: Dict[str, float], players: Sequence[str], v: Value, tol: float = 1e-9) -> bool:
    return abs(sum(phi.values()) - v(frozenset(players))) <= tol


def core_violations(phi: Dict[str, float], players: Sequence[str], v: Value, tol: float = 1e-9):
    """Coalitions S with sum_{i in S} phi_i < v(S): the allocation is in the core iff none."""
    return [S for S in coalitions(players) if sum(phi[i] for i in S) < v(S) - tol]


def in_core(phi, players, v) -> bool:
    return is_efficient(phi, players, v) and not core_violations(phi, players, v)


# ---- data-centre example (savings game, in dollars) -------------------------
DATA_CENTRE_COSTS = {"A": 100_000, "B": 120_000, "C": 80_000}
_DC = {frozenset(): 0, frozenset("A"): 0, frozenset("B"): 0, frozenset("C"): 0,
       frozenset("AB"): 50_000, frozenset("AC"): 30_000, frozenset("BC"): 40_000,
       frozenset("ABC"): 90_000}


def data_centre_v(S: FrozenSet[str]) -> float:
    return _DC[frozenset(S)]


def cost_shares(phi: Dict[str, float]) -> Dict[str, float]:
    """Final cost = stand-alone cost - Shapley saving."""
    return {p: DATA_CENTRE_COSTS[p] - phi[p] for p in phi}
