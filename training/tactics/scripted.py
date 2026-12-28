"""Python port of the *choice* rules of ``ScriptedFootballBrain.cs`` (L91-274).

The Unity brain issues motor commands directly; here only its tactical decisions are
reproduced so they can act as the baseline policy and fallback for the learned ones:

* attacker = the teammate nearest the ball; the other player supports or defends
  (defends when the opponents "have the ball": nearest opponent >0.5 m closer),
* the attacker passes when the ball is >12 m from goal and a teammate is 3-14 m away,
  >=3 m nearer the goal, with a clear lane (1 m); otherwise it carries the ball up the
  pitch (the brain's "flex kick" toward goal) or shoots from inside 12 m,
* during the other team's restart everyone holds position.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from training.tactics.actions import TacticalAction as A
from training.tactics.state import TacticalState, lane_clear

SHOT_RANGE = 12.0
PASS_GAIN = 3.0
OWNERSHIP_MARGIN = 0.5


class ScriptedPolicy:
    """The brain's decision rules.  ``shot_range`` (when a far ball is passed or carried instead of shot), ``pass_gain`` (how much nearer the
    goal a pass must be) and ``supporter_defends`` (the non-attacker always defends) are the knobs a style changes; the defaults are the brain's."""
    name = "scripted"

    def __init__(self, shot_range: float = SHOT_RANGE, pass_gain: float = PASS_GAIN, supporter_defends: bool = False):
        self.shot_range, self.pass_gain, self.supporter_defends = shot_range, pass_gain, supporter_defends

    def reset(self, episode_id: int = 0) -> None:
        pass

    def is_attacker(self, s: TacticalState) -> bool:
        d_self = math.dist(s.self_pos, s.ball_pos)
        d_mate = math.dist(s.teammate_pos, s.ball_pos)
        return d_self < d_mate or (d_self == d_mate and s.player == 0)

    def opponents_have_ball(self, s: TacticalState) -> bool:
        ours = min(math.dist(s.self_pos, s.ball_pos), math.dist(s.teammate_pos, s.ball_pos))
        theirs = min(math.dist(o, s.ball_pos) for o in s.opponents_pos)
        return theirs < ours - OWNERSHIP_MARGIN

    def pass_viable(self, s: TacticalState) -> bool:
        if not s.legal_mask[A.PASS_TO_TEAMMATE]:
            return False
        gain = math.dist(s.ball_pos, s.goal_pos) - math.dist(s.teammate_pos, s.goal_pos)
        return gain >= self.pass_gain and lane_clear(s.ball_pos, s.teammate_pos, list(s.opponents_pos))

    def choose(self, s: TacticalState, valid: Sequence[int], rng: np.random.Generator = None) -> int:
        kick_legal = any(s.legal_mask[a] for a in (A.SHOOT, A.DRIBBLE_FORWARD))
        if self.is_attacker(s):
            if kick_legal:
                if math.dist(s.ball_pos, s.goal_pos) > self.shot_range:
                    return int(A.PASS_TO_TEAMMATE if self.pass_viable(s) else A.DRIBBLE_FORWARD)
                return int(A.SHOOT)
            if s.ball_dist() <= 7.0:      # near the ball but kicks illegal: the other side's restart
                return int(A.HOLD)
            return int(A.DEFEND if s.ball_pos[1] < 0 else A.SUPPORT)
        return int(A.DEFEND if (self.supporter_defends or self.opponents_have_ball(s)) else A.SUPPORT)
