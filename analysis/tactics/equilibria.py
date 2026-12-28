"""Mixed-strategy equilibria and equilibrium verification.

* ``mixed_2x2``: the indifference-based interior mixed NE of any 2x2 game.
* ``solve_zero_sum``: exact n x m zero-sum solution by support enumeration (numpy
  only; no scipy in the project environment).
* ``exploitability`` / ``is_delta_nash``: unilateral-deviation verification.
* ``estimate_cells``: empirical payoff matrix from sampled rollouts with counts
  and uncertainty (for abstractions of the football match).
"""
from __future__ import annotations

import itertools
import math
from typing import Callable, Optional, Tuple

import numpy as np

from analysis.tactics.payoff_matrix import Game


def mixed_2x2(game: Game) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Fully mixed NE ``(x, y)`` of a 2x2 game, or ``None`` if there is none.

    The row player's mix makes the *column* player indifferent and vice versa.
    Degenerate games (zero denominators, mixes outside (0,1)) return ``None``.
    """
    assert game.shape == (2, 2)
    A, B = game.A, game.B
    dp = B[0, 0] - B[1, 0] - B[0, 1] + B[1, 1]
    dq = A[0, 0] - A[0, 1] - A[1, 0] + A[1, 1]
    if abs(dp) < 1e-12 or abs(dq) < 1e-12:
        return None
    p = (B[1, 1] - B[1, 0]) / dp   # prob. row plays 0
    q = (A[1, 1] - A[0, 1]) / dq   # prob. column plays 0
    if not (0 < p < 1 and 0 < q < 1):
        return None
    return np.array([p, 1 - p]), np.array([q, 1 - q])


def solve_zero_sum(A, tol: float = 1e-9) -> Tuple[np.ndarray, np.ndarray, float]:
    """Optimal mixed strategies and value of a zero-sum game (row maximises ``A``).

    Support enumeration over equal-size supports.  When several optimal
    solutions exist (degenerate games) the one with the smallest support found
    first is returned; the value is unique.
    """
    A = np.asarray(A, dtype=float)
    n, m = A.shape
    for k in range(1, min(n, m) + 1):
        for I in itertools.combinations(range(n), k):
            for J in itertools.combinations(range(m), k):
                sub = A[np.ix_(I, J)]
                # column mix y on J: sub @ y = v (all rows in I), sum y = 1
                M = np.zeros((k + 1, k + 1))
                M[:k, :k] = sub
                M[:k, k] = -1
                M[k, :k] = 1
                rhs = np.zeros(k + 1)
                rhs[k] = 1
                # row mix x on I: x @ sub = v (all columns in J), sum x = 1
                M2 = np.zeros((k + 1, k + 1))
                M2[:k, :k] = sub.T
                M2[:k, k] = -1
                M2[k, :k] = 1
                try:
                    sol_y = np.linalg.solve(M, rhs)
                    sol_x = np.linalg.solve(M2, rhs)
                except np.linalg.LinAlgError:
                    continue
                y_s, v = sol_y[:k], sol_y[k]
                x_s = sol_x[:k]
                if (y_s < -tol).any() or (x_s < -tol).any() or abs(v - sol_x[k]) > 1e-7:
                    continue
                x = np.zeros(n)
                y = np.zeros(m)
                x[list(I)] = np.clip(x_s, 0, None)
                y[list(J)] = np.clip(y_s, 0, None)
                if exploitability(Game.zero_sum(A), x, y) < 1e-8:
                    return x, y, float(v)
    raise RuntimeError("no equilibrium found (should not happen for finite games)")


def exploitability(game: Game, x, y) -> float:
    """Largest gain either player could get by deviating alone (``delta``)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ux, uy = game.payoffs(x, y)
    gain_row = float((game.A @ y).max() - ux)
    gain_col = float((x @ game.B).max() - uy)
    return max(gain_row, gain_col, 0.0)


def is_delta_nash(game: Game, x, y, delta: float = 1e-9) -> bool:
    return exploitability(game, x, y) <= delta


def pure_as_mixed(game: Game, i: int, j: int):
    n, m = game.shape
    x, y = np.zeros(n), np.zeros(m)
    x[i], y[j] = 1, 1
    return x, y


def estimate_cells(sampler: Callable[[int, int, np.random.Generator], Tuple[float, float]],
                   shape: Tuple[int, int], n: int, seed: int = 0):
    """Empirical general-sum game from ``n`` rollouts per cell.

    ``sampler(i, j, rng)`` returns one ``(u_row, u_col)`` outcome.  Returns the
    :class:`Game` of means plus ``counts``, ``std`` and 95% half-widths so the
    caller can report uncertainty rather than treat estimates as exact.
    """
    rng = np.random.default_rng(seed)
    r, c = shape
    A = np.zeros(shape)
    B = np.zeros(shape)
    sdA = np.zeros(shape)
    sdB = np.zeros(shape)
    for i in range(r):
        for j in range(c):
            xs = np.array([sampler(i, j, rng) for _ in range(n)], float)
            A[i, j], B[i, j] = xs.mean(axis=0)
            sdA[i, j], sdB[i, j] = xs.std(axis=0, ddof=1) if n > 1 else (0.0, 0.0)
    half = 1.96 * np.maximum(sdA, sdB) / math.sqrt(n)
    return Game(A, B, name="empirical"), {"n": n, "std_row": sdA, "std_col": sdB, "ci95": half}
