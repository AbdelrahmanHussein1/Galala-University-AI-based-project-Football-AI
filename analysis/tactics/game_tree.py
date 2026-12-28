"""Sequential games: backward induction / SPNE, minimax and alpha-beta.

Course sources: Lecture 5 (backward induction, SPNE) and AIE314 Lab 05
(minimax, alpha-beta, pruning counts).  Pure Python, no dependencies.

Two separate models are kept apart on purpose (see the master plan, section 4):

* General-payoff trees: a *node* is a dict ``{"name", "player", "moves"}`` and a
  *leaf* is a tuple of payoffs, one entry per player.  Backward induction
  propagates payoff vectors and records the choice at every decision node,
  including off-path ones, which is the full SPNE strategy profile.
* Zero-sum trees: nested lists whose leaves are numbers (the utility of MAX).
"""
from __future__ import annotations

import itertools
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Payoff = Tuple[float, ...]


# --------------------------------------------------------------------------
# General-payoff trees: backward induction (SPNE)
# --------------------------------------------------------------------------
def is_leaf(node) -> bool:
    return isinstance(node, tuple)


def node(name: str, player: int, moves: Dict[str, object]) -> dict:
    """Build a decision node. ``player`` is a 0-based index into the payoff tuple."""
    return {"name": name, "player": player, "moves": moves}


def backward_induction(tree, plan: Optional[Dict[str, str]] = None):
    """Return ``(payoff_vector, plan)``.

    ``plan`` maps *every* decision node name (also those off the equilibrium
    path) to the chosen move.  Ties keep the first move listed (the Lab 05
    convention).
    """
    if plan is None:
        plan = {}
    if is_leaf(tree):
        return tree, plan
    best_move, best_payoff = None, None
    for move, child in tree["moves"].items():
        payoff, _ = backward_induction(child, plan)
        if best_payoff is None or payoff[tree["player"]] > best_payoff[tree["player"]]:
            best_move, best_payoff = move, payoff
    plan[tree["name"]] = best_move
    return best_payoff, plan


def equilibrium_path(tree, plan: Dict[str, str]) -> List[str]:
    """Names of the nodes visited and moves taken when ``plan`` is followed."""
    path: List[str] = []
    while not is_leaf(tree):
        move = plan[tree["name"]]
        path += [tree["name"], move]
        tree = tree["moves"][move]
    return path


def outcome(tree, plan: Dict[str, str]) -> Payoff:
    """Payoff vector reached when every node follows ``plan``."""
    while not is_leaf(tree):
        tree = tree["moves"][plan[tree["name"]]]
    return tree


def decision_nodes(tree) -> List[dict]:
    if is_leaf(tree):
        return []
    found = [tree]
    for child in tree["moves"].values():
        found += decision_nodes(child)
    return found


def player_strategies(tree, player: int) -> List[Dict[str, str]]:
    """All pure strategies of ``player``: one move at EVERY node they own."""
    owned = [n for n in decision_nodes(tree) if n["player"] == player]
    names = [n["name"] for n in owned]
    choices = [list(n["moves"]) for n in owned]
    return [dict(zip(names, combo)) for combo in itertools.product(*choices)]


def _outcome_of_profile(tree, profile: Sequence[Dict[str, str]]) -> Payoff:
    while not is_leaf(tree):
        move = profile[tree["player"]][tree["name"]]
        tree = tree["moves"][move]
    return tree


def normal_form(tree, n_players: int = 2):
    """Convert a 2-player tree to a normal form.

    Returns ``(strategies_0, strategies_1, payoffs)`` where
    ``payoffs[i][j]`` is the payoff vector for (strategy i, strategy j).
    """
    assert n_players == 2
    s0, s1 = player_strategies(tree, 0), player_strategies(tree, 1)
    table = [[_outcome_of_profile(tree, (a, b)) for b in s1] for a in s0]
    return s0, s1, table


def nash_equilibria(tree) -> List[Tuple[Dict[str, str], Dict[str, str]]]:
    """All pure Nash equilibria of the normal form of a 2-player tree."""
    s0, s1, t = normal_form(tree)
    found = []
    for i, a in enumerate(s0):
        for j, b in enumerate(s1):
            best0 = max(t[k][j][0] for k in range(len(s0)))
            best1 = max(t[i][k][1] for k in range(len(s1)))
            if t[i][j][0] == best0 and t[i][j][1] == best1:
                found.append((a, b))
    return found


def subgame_perfect_equilibria(tree) -> List[Tuple[Dict[str, str], Dict[str, str]]]:
    """Nash equilibria whose strategies are also best replies in every subgame.

    A profile is subgame perfect iff at every decision node the move it
    prescribes maximises the mover's payoff given the profile below it.  With
    ties several SPNE exist; this enumerates all of them.
    """

    def credible(node_, profile) -> bool:
        if is_leaf(node_):
            return True
        mover = node_["player"]
        chosen = profile[mover][node_["name"]]
        value = lambda mv: _outcome_of_profile(node_["moves"][mv], profile)[mover]
        if value(chosen) < max(value(mv) for mv in node_["moves"]):
            return False
        return all(credible(c, profile) for c in node_["moves"].values())

    return [(a, b) for a, b in nash_equilibria(tree) if credible(tree, (a, b))]


def is_subgame_perfect(tree, profile: Tuple[Dict[str, str], Dict[str, str]]) -> bool:
    return any(profile == sp for sp in subgame_perfect_equilibria(tree))


# --------------------------------------------------------------------------
# Zero-sum trees: minimax and alpha-beta (nested lists, MAX at the root)
# --------------------------------------------------------------------------
def minimax(tree, maximizing: bool = True) -> float:
    if not isinstance(tree, list):
        return tree
    values = [minimax(child, not maximizing) for child in tree]
    return max(values) if maximizing else min(values)


def minimax_counted(tree, maximizing: bool = True, stats: Optional[dict] = None):
    """Minimax that counts evaluated leaves in ``stats['leaves']``."""
    if stats is None:
        stats = {"leaves": 0}
    if not isinstance(tree, list):
        stats["leaves"] += 1
        return tree, stats
    values = [minimax_counted(c, not maximizing, stats)[0] for c in tree]
    return (max(values) if maximizing else min(values)), stats


def best_move(tree) -> Tuple[int, List[float]]:
    """Index of MAX's best root move and the value of every root child."""
    values = [minimax(child, False) for child in tree]
    return values.index(max(values)), values


def principal_variation(tree, maximizing: bool = True, name: str = "") -> List[str]:
    """Names of the moves along the optimal line, e.g. ``['A', 'A1', '5']``.

    Root children are named A, B, C...; deeper nodes append their 1-based index
    (A -> A1 -> A11), the same naming used in the Lab 05 trace.
    """
    path: List[str] = []
    depth = 0
    while isinstance(tree, list):
        values = [minimax(c, not maximizing) for c in tree]
        target = max(values) if maximizing else min(values)
        i = values.index(target)
        if isinstance(tree[i], list):  # leaf choices are not named; the value closes the line
            path.append("ABC"[i] if depth == 0 else f"{name}{i + 1}")
            name = path[-1]
        tree = tree[i]
        maximizing = not maximizing
        depth += 1
    path.append(str(tree))
    return path


def alphabeta(tree, maximizing: bool = True, alpha: float = float("-inf"),
              beta: float = float("inf"), stats: Optional[dict] = None,
              name: str = "root", depth: int = 0):
    """Alpha-beta search; returns ``(value, stats)``.

    ``stats`` collects ``leaves`` (evaluated leaf count), ``pruned`` (leaf values
    skipped, in left-to-right order), ``cuts`` (names of the nodes that cut) and
    ``trace`` (one line per visited decision node).  A cut node returns only a
    *bound*, not its exact value.  Pruning uses ``alpha >= beta``.
    """
    if stats is None:
        stats = {"leaves": 0, "pruned": [], "cuts": [], "trace": []}
    if not isinstance(tree, list):
        stats["leaves"] += 1
        return tree, stats
    value = float("-inf") if maximizing else float("inf")
    for i, child in enumerate(tree):
        child_name = "ABC"[i] if depth == 0 else f"{name}{i + 1}"
        v, _ = alphabeta(child, not maximizing, alpha, beta, stats, child_name, depth + 1)
        if maximizing:
            value = max(value, v)
            alpha = max(alpha, value)
        else:
            value = min(value, v)
            beta = min(beta, value)
        stats["trace"].append(
            f"{name}: child {child_name} -> {v}; value={value} alpha={alpha} beta={beta}")
        if alpha >= beta:
            stats["cuts"].append(name)
            for rest in tree[i + 1:]:
                stats["pruned"] += leaves_of(rest)
            break
    return value, stats


def leaves_of(tree) -> List[float]:
    if not isinstance(tree, list):
        return [tree]
    out: List[float] = []
    for c in tree:
        out += leaves_of(c)
    return out


def count_leaves(tree) -> int:
    return len(leaves_of(tree))


def reverse_all(tree):
    """Reverse the move order at every level (the Lab 05 ordering experiment)."""
    if not isinstance(tree, list):
        return tree
    return [reverse_all(c) for c in reversed(tree)]


def random_tree(depth: int, branching: int, rng: random.Random, low: int = 1, high: int = 99):
    if depth == 0:
        return rng.randint(low, high)
    return [random_tree(depth - 1, branching, rng, low, high) for _ in range(branching)]


def pruning_experiment(n_trees: int = 1000, depth: int = 4, branching: int = 3, seed: int = 0):
    """Average alpha-beta leaves over random trees (Lab 05: about 45 of 81)."""
    rng = random.Random(seed)
    total = 0
    for _ in range(n_trees):
        t = random_tree(depth, branching, rng)
        v_mm = minimax(t)
        v_ab, stats = alphabeta(t)
        assert v_mm == v_ab, "alpha-beta must agree with minimax at the root"
        total += stats["leaves"]
    return total / n_trees


# --------------------------------------------------------------------------
# Course fixtures (names and payoffs exactly as printed in the lectures/labs)
# --------------------------------------------------------------------------
def lecture5_example1():
    return node("P1", 0, {
        "Left": node("P2-L", 1, {"Up": (1, 3), "Down": (3, 2)}),
        "Right": node("P2-R", 1, {"Up": (4, 2), "Down": (3, 1)}),
    })


def market_entry():
    return node("Entrant", 0, {
        "StayOut": (0, 3),
        "Enter": node("Incumbent", 1, {"Accommodate": (2, 2), "Fight": (-1, 0)}),
    })


def lecture5_example3():
    return node("N8", 0, {
        "L": (1, 10),
        "R": node("N9", 1, {
            "L": (0, 2),
            "R": node("N10", 0, {"L": (3, 1), "R": (2, 4)}),
        }),
    })


def lecture5_example4():
    """Lecture 5 'Example 4' = Lab 05 'Example 3' (N5's mover is assumed to be II)."""
    return node("N4", 0, {
        "L": node("N5", 1, {"L": (3, 3), "R": (0, 5)}),
        "R": node("N6", 1, {
            "L": (-1, 0),
            "R": node("N7", 0, {"L": (4, 5), "R": (5, -1)}),
        }),
    })


def practice1(z_up=(6, 0)):
    return node("Root", 0, {
        "Top": node("X", 1, {"Left": (2, 3), "Right": (5, 1)}),
        "Bottom": node("Y", 1, {
            "Left": node("Z", 0, {"Up": z_up, "Down": (1, 5)}),
            "Right": (4, 2),
        }),
    })


def midterm_tree():
    return node("P1", 0, {
        "A": node("P2", 1, {"X": (2, 3), "Y": (4, 1)}),
        "B": (3, 2),
    })


TOY_TREE = [[3, 5], [2, 9]]
LAB_TREE = [[[3, 5], [6, 9]], [[2, 1], [7, 4]]]
PRACTICE2_TREE = [[[7, 4], [9, 6]], [[5, 2], [3, 5]]]
