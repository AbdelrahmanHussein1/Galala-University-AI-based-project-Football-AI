"""Versioned team-relative tactical state and the 96-bin discretiser.

Coordinates are mirrored so every team attacks +z in its own frame (side mirroring);
x is the pitch width axis, z the length axis, matching the Unity project.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from training.tactics.actions import N_ACTIONS

SCHEMA_VERSION = "tactics-state-v1"

HALF_LENGTH = 12.0   # z
HALF_WIDTH = 8.0     # x
GOAL_HALF_WIDTH = 2.5
POS_SCALE = (HALF_WIDTH, HALF_LENGTH)
VEL_SCALE = 10.0

Vec = Tuple[float, float]

POSSESSION = ("self", "team", "opponent", "free")


def to_team_frame(p: Vec, team: int) -> Vec:
    """Team 0 attacks +z (identity); team 1 is rotated 180 degrees so it also attacks +z."""
    return (p[0], p[1]) if team == 0 else (-p[0], -p[1])


@dataclass
class TacticalState:
    team: int
    player: int
    ball_pos: Vec
    ball_vel: Vec
    self_pos: Vec
    self_vel: Vec
    teammate_pos: Vec = (0.0, 0.0)
    teammate_present: bool = True
    opponents_pos: Tuple[Vec, Vec] = ((0.0, 0.0), (0.0, 0.0))
    opponents_present: Tuple[bool, bool] = (True, True)
    possession: str = "free"
    time_remaining: float = 1.0       # fraction of the match left
    score_diff: float = 0.0           # own goals - opponent goals
    busy: bool = False
    down: bool = False
    legal_mask: Tuple[bool, ...] = field(default_factory=lambda: (True,) * N_ACTIONS)
    episode_id: int = 0
    tick: int = 0
    schema_version: str = SCHEMA_VERSION

    # ---- derived geometry (team frame, metres) ---------------------------
    @property
    def goal_pos(self) -> Vec:
        return (0.0, HALF_LENGTH)

    def ball_dist(self) -> float:
        return math.dist(self.ball_pos, self.self_pos)

    def dist_ball_to_goal(self) -> float:
        return math.dist(self.ball_pos, self.goal_pos)

    # ---- model input ---------------------------------------------------------
    FEATURES = (
        ["ball_x", "ball_z", "ball_vx", "ball_vz", "self_x", "self_z", "self_vx", "self_vz",
         "mate_x", "mate_z", "opp1_x", "opp1_z", "opp2_x", "opp2_z", "goal_dx", "goal_dz"]
        + [f"poss_{p}" for p in POSSESSION]
        + ["time_remaining", "score_diff", "busy", "down", "mate_present", "opp1_present", "opp2_present"]
        + [f"legal_{i}" for i in range(N_ACTIONS)]
    )

    def to_vector(self) -> np.ndarray:
        sx, sz = POS_SCALE
        n = lambda p: (p[0] / sx, p[1] / sz)
        v = lambda p: (p[0] / VEL_SCALE, p[1] / VEL_SCALE)
        gx, gz = self.goal_pos[0] - self.self_pos[0], self.goal_pos[1] - self.self_pos[1]
        parts: List[float] = []
        for pair in (n(self.ball_pos), v(self.ball_vel), n(self.self_pos), v(self.self_vel),
                     n(self.teammate_pos) if self.teammate_present else (0.0, 0.0),
                     n(self.opponents_pos[0]) if self.opponents_present[0] else (0.0, 0.0),
                     n(self.opponents_pos[1]) if self.opponents_present[1] else (0.0, 0.0),
                     (gx / sx, gz / (2 * sz))):
            parts += list(pair)
        parts += [1.0 if self.possession == p else 0.0 for p in POSSESSION]
        parts += [self.time_remaining, self.score_diff / 5.0, float(self.busy), float(self.down),
                  float(self.teammate_present), float(self.opponents_present[0]),
                  float(self.opponents_present[1])]
        parts += [float(b) for b in self.legal_mask]
        vec = np.clip(np.asarray(parts, dtype=np.float32), -1.5, 1.5)
        assert vec.shape[0] == len(self.FEATURES)
        return vec

    def validate(self) -> None:
        vec = self.to_vector()
        if not np.isfinite(vec).all():
            raise ValueError("non-finite feature")
        if not self.legal_mask[5]:
            raise ValueError("HOLD must always be legal")


N_FEATURES = len(TacticalState.FEATURES)


# --------------------------------------------------------------------------
# Discretiser: ball zone x possession x teammate open x pressure x shot lane = 3*4*2*2*2 = 96
# --------------------------------------------------------------------------
ZONE_EDGES = (-4.0, 4.0)       # ball z in the team frame: defensive | middle | attacking
PRESSURE_DISTANCE = 3.0        # an opponent within this of the player = high pressure
OPEN_RADIUS = 2.5              # teammate is "open" if no opponent is this close to them
LANE_CLEARANCE = 1.0           # same clearance as ScriptedFootballBrain.LaneClear
N_BINS = 3 * 4 * 2 * 2 * 2
N_BINS_V2 = N_BINS * 2        # state version 2 adds 'I am the teammate nearest the ball' (the scripted brain's attacker role)
BIN_SPEC = {"zone_edges": ZONE_EDGES, "pressure_distance": PRESSURE_DISTANCE,
            "open_radius": OPEN_RADIUS, "lane_clearance": LANE_CLEARANCE, "schema": SCHEMA_VERSION}


def dist_point_to_segment(p: Vec, a: Vec, b: Vec) -> float:
    ax, az = a
    bx, bz = b
    dx, dz = bx - ax, bz - az
    L2 = dx * dx + dz * dz
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - az) * dz) / L2))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (az + t * dz))


def lane_clear(a: Vec, b: Vec, opponents: List[Vec], clearance: float = LANE_CLEARANCE) -> bool:
    return all(dist_point_to_segment(o, a, b) >= clearance for o in opponents)


def discretize(s: TacticalState, version: int = 1) -> int:
    z = s.ball_pos[1]
    zone = 0 if z < ZONE_EDGES[0] else (1 if z < ZONE_EDGES[1] else 2)
    poss = POSSESSION.index(s.possession)
    opps = [o for o, ok in zip(s.opponents_pos, s.opponents_present) if ok]
    mate_open = int(s.teammate_present and all(math.dist(o, s.teammate_pos) > OPEN_RADIUS for o in opps))
    pressure = int(any(math.dist(o, s.self_pos) < PRESSURE_DISTANCE for o in opps))
    shot_lane = int(lane_clear(s.ball_pos, s.goal_pos, opps))
    idx = zone
    idx = idx * 4 + poss
    idx = idx * 2 + mate_open
    idx = idx * 2 + pressure
    idx = idx * 2 + shot_lane
    if version == 2:
        nearest = (not s.teammate_present) or math.dist(s.self_pos, s.ball_pos) <= math.dist(s.teammate_pos, s.ball_pos)
        idx = idx * 2 + int(nearest)
    return idx


def describe_bin(idx: int) -> dict:
    lane = idx % 2
    idx //= 2
    pressure = idx % 2
    idx //= 2
    mate = idx % 2
    idx //= 2
    poss = idx % 4
    zone = idx // 4
    return {"zone": ("defensive", "middle", "attacking")[zone], "possession": POSSESSION[poss],
            "teammate_open": bool(mate), "pressure": "high" if pressure else "low",
            "shot_lane": "open" if lane else "blocked"}
