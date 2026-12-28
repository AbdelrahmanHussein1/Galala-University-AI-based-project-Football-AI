"""Tic-tac-toe with minimax and alpha-beta (AIE314 Lab 05 challenge).

Board: list of 9 cells ``'X' | 'O' | '.'``; X is MAX (+1 win, 0 draw, -1 loss).
Node counts include every call (terminal ones too), as in the lab.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def parse(rows: str) -> List[str]:
    return list(rows.replace(" ", "").replace("\n", ""))


def winner(b: List[str]) -> Optional[str]:
    for i, j, k in LINES:
        if b[i] != "." and b[i] == b[j] == b[k]:
            return b[i]
    return None


def terminal_value(b: List[str]) -> Optional[int]:
    w = winner(b)
    if w == "X":
        return 1
    if w == "O":
        return -1
    return 0 if "." not in b else None


def minimax(b: List[str], turn: str, stats: dict, order: Optional[List[int]] = None) -> int:
    stats["nodes"] += 1
    tv = terminal_value(b)
    if tv is not None:
        return tv
    best = -2 if turn == "X" else 2
    for i in (order or range(9)):
        if b[i] != ".":
            continue
        b[i] = turn
        v = minimax(b, "O" if turn == "X" else "X", stats, order)
        b[i] = "."
        best = max(best, v) if turn == "X" else min(best, v)
    return best


def alphabeta(b: List[str], turn: str, stats: dict, alpha: int = -2, beta: int = 2,
              order: Optional[List[int]] = None) -> int:
    stats["nodes"] += 1
    tv = terminal_value(b)
    if tv is not None:
        return tv
    best = -2 if turn == "X" else 2
    for i in (order or range(9)):
        if b[i] != ".":
            continue
        b[i] = turn
        v = alphabeta(b, "O" if turn == "X" else "X", stats, alpha, beta, order)
        b[i] = "."
        if turn == "X":
            best = max(best, v)
            alpha = max(alpha, best)
        else:
            best = min(best, v)
            beta = min(beta, best)
        if alpha >= beta:
            break
    return best


def best_move(b: List[str], turn: str = "X", use_alphabeta: bool = True,
              order: Optional[List[int]] = None) -> Tuple[int, int, int]:
    """Return ``(move_index, value, nodes_searched)`` for the side to move."""
    stats = {"nodes": 0}
    best_i, best_v = None, None
    for i in (order or range(9)):
        if b[i] != ".":
            continue
        b[i] = turn
        nxt = "O" if turn == "X" else "X"
        v = (alphabeta(b, nxt, stats, order=order) if use_alphabeta
             else minimax(b, nxt, stats, order))
        b[i] = "."
        better = best_v is None or (v > best_v if turn == "X" else v < best_v)
        if better:
            best_i, best_v = i, v
    return best_i, best_v, stats["nodes"]


def self_play(use_alphabeta: bool = True) -> Tuple[List[str], Optional[str]]:
    """Both sides play optimally from an empty board; the game is a draw."""
    b, turn = ["."] * 9, "X"
    while terminal_value(b) is None:
        i, _, _ = best_move(b, turn, use_alphabeta)
        b[i] = turn
        turn = "O" if turn == "X" else "X"
    return b, winner(b)
