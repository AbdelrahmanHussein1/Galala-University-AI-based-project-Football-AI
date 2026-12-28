"""Tactical action set and legality rules (master plan, section 3 'contract v1')."""
from __future__ import annotations

from enum import IntEnum
from typing import List, Optional, Sequence


class TacticalAction(IntEnum):
    SHOOT = 0
    PASS_TO_TEAMMATE = 1
    DRIBBLE_FORWARD = 2
    SUPPORT = 3
    DEFEND = 4
    HOLD = 5


N_ACTIONS = len(TacticalAction)
KICK_ACTIONS = (TacticalAction.SHOOT, TacticalAction.PASS_TO_TEAMMATE, TacticalAction.DRIBBLE_FORWARD)

# pass legality (ScriptedFootballBrain: passes are 3-14 m long)
PASS_MIN, PASS_MAX = 3.0, 14.0
# a kick option must be able to reach the ball within the 2 s option limit
KICK_REACH_DISTANCE = 7.0
KICK_BALL_MAX_SPEED = 8.0


def compute_legal_mask(*, controllable: bool, restricted: bool, ball_distance: float, ball_speed: float,
                       teammate_present: bool, pass_distance: float,
                       ball_z: Optional[float] = None, no_shot_own_half: bool = False) -> List[bool]:
    """One bool per action.

    Kicks need a controllable, unrestricted player with a reachable, slow ball
    (``CanKick``); a pass additionally needs a teammate at a legal pass distance.
    SUPPORT/DEFEND/HOLD are always legal for a controllable player, and HOLD is
    legal even for a restricted or busy one so a non-terminal state always has an action.

    ``no_shot_own_half`` (the Unity ScriptedFootballBrain.noShotOwnHalf rule, off by default): SHOOT is legal
    only when the ball is at or beyond the half line, ``ball_z >= 0`` in the team frame (every team attacks +z).
    ``ball_z=None`` means unknown and leaves SHOOT as it was.
    """
    can_kick = (controllable and not restricted and ball_distance <= KICK_REACH_DISTANCE
                and ball_speed <= KICK_BALL_MAX_SPEED)
    mask = [False] * N_ACTIONS
    mask[TacticalAction.SHOOT] = can_kick and not (no_shot_own_half and ball_z is not None and ball_z < 0.0)
    mask[TacticalAction.DRIBBLE_FORWARD] = can_kick
    mask[TacticalAction.PASS_TO_TEAMMATE] = (
        can_kick and teammate_present and PASS_MIN <= pass_distance <= PASS_MAX)
    mask[TacticalAction.SUPPORT] = controllable
    mask[TacticalAction.DEFEND] = controllable
    mask[TacticalAction.HOLD] = True
    return mask


def valid_actions(mask: Sequence[bool]) -> List[int]:
    return [a for a, ok in enumerate(mask) if ok]
