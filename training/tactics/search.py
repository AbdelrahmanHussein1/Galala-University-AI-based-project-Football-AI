"""Uninformed and informed search for the goal-based agent (Lecture 1, p. 16).

State space + goal test + successor function; BFS / DFS / A*.  Works on any
``successors(state) -> iterable[(next_state, step_cost)]``.
"""
from __future__ import annotations

import heapq
from collections import deque
from typing import Callable, Dict, Hashable, Iterable, List, Optional, Tuple

State = Hashable
Successors = Callable[[State], Iterable[Tuple[State, float]]]


def _path(parents: Dict[State, Optional[State]], end: State) -> List[State]:
    out = []
    while end is not None:
        out.append(end)
        end = parents[end]
    return out[::-1]


def bfs(start: State, goal: Callable[[State], bool], successors: Successors):
    """Shortest path in number of steps.  Returns ``(path or None, nodes_expanded)``."""
    parents = {start: None}
    frontier = deque([start])
    expanded = 0
    while frontier:
        s = frontier.popleft()
        expanded += 1
        if goal(s):
            return _path(parents, s), expanded
        for n, _ in successors(s):
            if n not in parents:
                parents[n] = s
                frontier.append(n)
    return None, expanded


def dfs(start: State, goal: Callable[[State], bool], successors: Successors):
    """Depth-first search (finds *a* path, not necessarily the shortest)."""
    parents = {start: None}
    stack = [start]
    expanded = 0
    while stack:
        s = stack.pop()
        expanded += 1
        if goal(s):
            return _path(parents, s), expanded
        for n, _ in reversed(list(successors(s))):
            if n not in parents:
                parents[n] = s
                stack.append(n)
    return None, expanded


def a_star(start: State, goal: Callable[[State], bool], successors: Successors,
           heuristic: Callable[[State], float]):
    """A*; with an admissible heuristic the path is cost-optimal.

    Returns ``(path or None, cost, nodes_expanded)``.
    """
    best = {start: 0.0}
    parents = {start: None}
    tie = 0
    heap = [(heuristic(start), tie, start)]
    expanded = 0
    closed = set()
    while heap:
        _, _, s = heapq.heappop(heap)
        if s in closed:
            continue
        closed.add(s)
        expanded += 1
        if goal(s):
            return _path(parents, s), best[s], expanded
        for n, c in successors(s):
            g = best[s] + c
            if g < best.get(n, float("inf")):
                best[n] = g
                parents[n] = s
                tie += 1
                heapq.heappush(heap, (g + heuristic(n), tie, n))
    return None, float("inf"), expanded


def manhattan(goal_rc) -> Callable[[Tuple[int, int]], float]:
    return lambda rc: abs(rc[0] - goal_rc[0]) + abs(rc[1] - goal_rc[1])


def grid_successors(env) -> Successors:
    """Successors over (row, col) cells of a ``GridEnv``; each step costs 1."""
    return lambda rc: [(n, 1.0) for n in env.neighbours(rc)]
