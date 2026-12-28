"""Normal-form (simultaneous) games: best responses, dominance, pure Nash, Pareto.

Course sources: Lecture 4 (pp. 9-26) and Game Theory Lab 3 (the answer key).
Payoffs are *utilities* (higher is better).  Games stated in "years in jail"
are entered negated so that the same maximising code applies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np


@dataclass
class Game:
    """Two-player game: ``A`` is the row player's payoff, ``B`` the column player's."""

    A: np.ndarray
    B: np.ndarray
    rows: Sequence[str] = field(default_factory=list)
    cols: Sequence[str] = field(default_factory=list)
    name: str = ""

    def __post_init__(self):
        self.A = np.asarray(self.A, dtype=float)
        self.B = np.asarray(self.B, dtype=float)
        assert self.A.shape == self.B.shape
        n, m = self.A.shape
        if not self.rows:
            self.rows = [f"r{i}" for i in range(n)]
        if not self.cols:
            self.cols = [f"c{j}" for j in range(m)]

    @property
    def shape(self) -> Tuple[int, int]:
        return self.A.shape

    @classmethod
    def from_cells(cls, cells, rows, cols, name="") -> "Game":
        """``cells[i][j] = (u_row, u_col)`` exactly as printed in the slides."""
        A = [[c[0] for c in r] for r in cells]
        B = [[c[1] for c in r] for r in cells]
        return cls(A, B, rows, cols, name)

    @classmethod
    def zero_sum(cls, A, rows=None, cols=None, name="") -> "Game":
        A = np.asarray(A, dtype=float)
        return cls(A, -A, rows or [], cols or [], name)

    def is_zero_sum(self) -> bool:
        return bool(np.allclose(self.A + self.B, 0))

    # ---- best responses (all ties kept) ---------------------------------
    def row_best_responses(self, j: int) -> List[int]:
        col = self.A[:, j]
        return [i for i in range(self.shape[0]) if np.isclose(col[i], col.max())]

    def col_best_responses(self, i: int) -> List[int]:
        row = self.B[i, :]
        return [j for j in range(self.shape[1]) if np.isclose(row[j], row.max())]

    # ---- dominance --------------------------------------------------------
    def dominant_row(self, strict: bool = True):
        n, _ = self.shape
        for i in range(n):
            others = [k for k in range(n) if k != i]
            cmp = (lambda a, b: a > b) if strict else (lambda a, b: a >= b)
            if all(all(cmp(self.A[i, j], self.A[k, j]) for j in range(self.shape[1])) for k in others):
                return i
        return None

    def dominant_col(self, strict: bool = True):
        _, m = self.shape
        for j in range(m):
            others = [k for k in range(m) if k != j]
            cmp = (lambda a, b: a > b) if strict else (lambda a, b: a >= b)
            if all(all(cmp(self.B[i, j], self.B[i, k]) for i in range(self.shape[0])) for k in others):
                return j
        return None

    # ---- equilibria -------------------------------------------------------
    def pure_nash(self) -> List[Tuple[int, int]]:
        """Cells where each action is a best response to the other (ties included)."""
        return [(i, j) for i in range(self.shape[0]) for j in range(self.shape[1])
                if i in self.row_best_responses(j) and j in self.col_best_responses(i)]

    def labelled_nash(self) -> List[Tuple[str, str]]:
        return [(self.rows[i], self.cols[j]) for i, j in self.pure_nash()]

    def deviation_table(self):
        """For every cell, who can profitably deviate unilaterally (Netflix/Spotify table)."""
        table = {}
        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                who = []
                if self.A[i, j] < self.A[:, j].max() - 1e-12:
                    who.append("row")
                if self.B[i, j] < self.B[i, :].max() - 1e-12:
                    who.append("col")
                table[(self.rows[i], self.cols[j])] = who
        return table

    def pareto_optimal(self) -> List[Tuple[int, int]]:
        cells = [(i, j) for i in range(self.shape[0]) for j in range(self.shape[1])]
        out = []
        for i, j in cells:
            dominated = any(
                self.A[k, l] >= self.A[i, j] and self.B[k, l] >= self.B[i, j]
                and (self.A[k, l] > self.A[i, j] or self.B[k, l] > self.B[i, j])
                for k, l in cells)
            if not dominated:
                out.append((i, j))
        return out

    def total_welfare(self, i: int, j: int) -> float:
        return float(self.A[i, j] + self.B[i, j])

    def payoffs(self, x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
        x, y = np.asarray(x, float), np.asarray(y, float)
        return float(x @ self.A @ y), float(x @ self.B @ y)


# ---- the course's games (payoffs exactly as printed) -----------------------
def robot_corridor() -> Game:
    return Game.from_cells(
        [[(-10, -10), (5, 0)], [(0, 5), (1, 1)]], ["Go", "Wait"], ["Go", "Wait"], "robot corridor")


def price_game() -> Game:
    return Game.from_cells(
        [[(5, 5), (1, 7)], [(7, 1), (3, 3)]], ["High", "Low"], ["High", "Low"], "price game")


def prisoners_dilemma() -> Game:
    """Years in jail (to minimise) entered as negative utilities."""
    years = [[(1, 1), (6, 0)], [(0, 6), (5, 5)]]
    cells = [[(-a, -b) for a, b in row] for row in years]
    return Game.from_cells(cells, ["DontImplicate", "Implicate"], ["DontImplicate", "Implicate"],
                           "prisoner's dilemma (utility = -years)")


def rock_paper_scissors() -> Game:
    return Game.zero_sum([[0, -1, 1], [1, 0, -1], [-1, 1, 0]],
                         ["R", "P", "S"], ["R", "P", "S"], "rock-paper-scissors")


def netflix_spotify() -> Game:
    return Game.from_cells(
        [[(50, 50), (70, 30)], [(30, 70), (60, 60)]], ["$10", "$15"], ["$10", "$15"],
        "Netflix vs Spotify")


def cyber_attack_defence() -> Game:
    """Attacker's payoff (rows: attack DB/WS, columns: defend DB/WS); zero-sum."""
    return Game.zero_sum([[-2, 5], [4, -1]], ["AttackDB", "AttackWS"], ["DefendDB", "DefendWS"],
                         "cyber attack/defence")


def matching_pennies() -> Game:
    return Game.zero_sum([[1, -1], [-1, 1]], ["H", "T"], ["H", "T"], "matching pennies")


def coordination_game() -> Game:
    return Game.from_cells([[(2, 2), (0, 0)], [(0, 0), (1, 1)]], ["A", "B"], ["A", "B"],
                           "coordination")
