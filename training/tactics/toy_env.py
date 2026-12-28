"""Seeded, option-level 2v2 football simulation for the tactical layer (Phase A, no Unity).

A deliberately small abstraction of ``HumanoidMatch``: same pitch (24 x 16 m, 5 m goal),
same decision clock (0.2 s) and option limit (2 s), same restart rule (non-restart team
stays 3.5 m away), same reward (+1 goal, -1 conceded, +0.05 completed pass, -0.05
turnover).  Players move kinematically (no falls, no player-player collisions, like
``playersCollide = false``), and kicks carry aim noise so outcomes are stochastic.
It is NOT a model of the real physics: it exists so the course algorithms (Q-learning,
DQN, game-theory analysis, self-play) can be trained, tested and compared offline.

Decisions are asynchronous: each player decides when its previous option ends.  A
transition ``(s, mask, a, R, s', mask', terminated, truncated, k, info)`` is produced
per finished option with ``R = sum_j gamma^j r_j`` over its ``k`` base ticks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from training.tactics.actions import (KICK_ACTIONS, N_ACTIONS, PASS_MAX, PASS_MIN, TacticalAction,
                                      compute_legal_mask, valid_actions)
from training.tactics.state import (GOAL_HALF_WIDTH, HALF_LENGTH, HALF_WIDTH, TacticalState,
                                    dist_point_to_segment, lane_clear, to_team_frame)

# ---- constants mirrored from the Unity project (see docs/COURSE_CONCEPTS.md) ------
TICK = 0.2                    # decision clock (HumanoidMatch brain interval)
SUBSTEPS = 2
DT = TICK / SUBSTEPS
OPTION_MAX_TICKS = 10         # 2 s
PLAYER_SPEED = 3.5            # m/s (humanoid jog 3 - run 6)
PLAYER_RADIUS = 0.4
CONTACT_RADIUS = 0.55         # player body + ball
KICK_REACH = 0.9
KICK_COOLDOWN_TICKS = 3       # 0.6 s
BALL_DAMPING = 0.5            # per second
BOARD_RESTITUTION = 0.6
SHOT_SPEED = 12.0
DRIBBLE_SPEED = 3.0
AIM_NOISE_DEG = {TacticalAction.SHOOT: 8.0, TacticalAction.PASS_TO_TEAMMATE: 6.0,
                 TacticalAction.DRIBBLE_FORWARD: 4.0}
RESTART_DISTANCE = 3.5
RESTART_RELEASE_TICKS = 50    # 10 s
PASS_EXPIRY_TICKS = 15        # an unanswered pass stops counting after 3 s
INTERCEPT_SPEED = 1.0
SHOT_OFFSETS = (-1.6, -0.8, 0.0, 0.8, 1.6)

R_GOAL, R_PASS, R_TURNOVER = 1.0, 0.05, -0.05


@dataclass(frozen=True)
class Physics:
    """Movement and kick parameters.  The default is the original idealised toy (fast players, every kick lands).
    ``UNITY_PHYSICS`` is calibrated to measurements of the real humanoid match (docs/MOTOR_SKILLS.md, kick diagnostics)."""
    player_speed: float = PLAYER_SPEED
    shot_speed: float = SHOT_SPEED
    dribble_speed: float = DRIBBLE_SPEED
    pass_scale: float = 1.0              # multiplies the pass speed formula
    aim_noise: tuple = (8.0, 6.0, 4.0)   # degrees: shoot, pass, dribble
    touch_prob: float = 1.0              # chance an attempted kick actually strikes the ball
    option_max_ticks: int = OPTION_MAX_TICKS
    hold_ticks: int = 1                  # a Hold lasts this many decision ticks (0.2 s each)


# Measured in Unity (HumanoidMatch, original walker, scripted brain, 12 to 20 matches): the walker moves about 1.3 to 1.5 m/s; about 70% of
# kicks touch the ball; a kick (walk-in plus strike) takes about 3.4 s and times out at 7 s; touched kicks send the ball at about 4 m/s with a mean
# score of 0.2 (large aim error); shots on target were about 11% of attempts (aim noise fitted so the toy gives 13% and about 1 goal per 90 s).
UNITY_PHYSICS = Physics(player_speed=1.4, shot_speed=5.0, dribble_speed=2.5, pass_scale=0.65, aim_noise=(75.0, 60.0, 40.0),
                        touch_prob=0.72, option_max_ticks=35, hold_ticks=5)


def _norm(dx: float, dz: float):
    d = math.hypot(dx, dz)
    return (dx / d, dz / d, d) if d > 1e-9 else (0.0, 1.0, 0.0)


@dataclass
class Player:
    team: int
    slot: int
    pos: List[float] = field(default_factory=lambda: [0.0, 0.0])
    vel: List[float] = field(default_factory=lambda: [0.0, 0.0])
    action: Optional[int] = None
    option_tick: int = 0
    cooldown: int = 0
    start_touch_id: int = 0
    acc_reward: float = 0.0
    option_result: str = ""


@dataclass
class TeamStats:
    goals: int = 0
    kicks: int = 0
    shots: int = 0
    shots_on_target: int = 0
    passes_attempted: int = 0
    passes_completed: int = 0
    turnovers: int = 0
    illegal: int = 0


# Recalibrated to the final match (kicker motor_kick_match_v4, asked speed 7, 60 official matches): about 96% of kicks touch the ball, ball speed about 6.3 m/s,
# shots on target about 54% (the toy gives 46% at 18 degrees), about 5.4 goals per 3-minute match (the toy gives about 2.9 per 90 s).
UNITY2_PHYSICS = Physics(player_speed=1.4, shot_speed=6.3, dribble_speed=3.1, pass_scale=0.8, aim_noise=(18.0, 14.0, 10.0),
                         touch_prob=0.96, option_max_ticks=35, hold_ticks=5)

PROFILES = {"default": Physics(), "unity": UNITY_PHYSICS, "unity2": UNITY2_PHYSICS}


def physics_for(name: Optional[str]) -> Physics:
    return PROFILES[name or "default"]


class ToyFootball:
    def __init__(self, match_seconds: float = 45.0, score_limit: int = 3, gamma: float = 0.99, physics: Optional[Physics] = None,
                 no_shot_own_half: bool = False):
        self.phys = physics or Physics()
        self.no_shot_own_half = no_shot_own_half     # SHOOT illegal with the ball in the player's own half (off by default)
        self.max_ticks = int(round(match_seconds / TICK))
        self.score_limit = score_limit
        self.gamma = gamma
        self.players: List[Player] = []
        self.reset(0)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int, kickoff_team: int = 0, episode_id: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.episode_id = seed if episode_id is None else episode_id
        self.players = [Player(t, s) for t in (0, 1) for s in (0, 1)]
        self.score = [0, 0]
        self.stats = [TeamStats(), TeamStats()]
        self.tick_count = 0
        self.touch_id = 0
        self.last_touch_team: Optional[int] = None
        self.last_toucher: Optional[int] = None
        self.pending_pass: Optional[dict] = None
        self.terminated = False
        self.truncated = False
        self.team_reward = [0.0, 0.0]
        self._goal_this_tick = False
        self._kickoff(kickoff_team)

    def _kickoff(self, restart_team: int) -> None:
        self.ball = [0.0, 0.0]
        self.ball_vel = [0.0, 0.0]
        self.restart_team = restart_team
        self.restricted_team: Optional[int] = 1 - restart_team
        self.restart_ticks = 0
        for p in self.players:
            first = (p.slot == 0)
            if first:
                z = -2.5 if p.team == restart_team else -4.5
                local = (0.0, z)
            else:
                local = (4.0, -8.0)
            x, z = to_team_frame(local, p.team)
            # options are NOT cleared here: those running through a goal must still report
            # their accumulated reward (including the goal) as an 'interrupted' transition
            p.pos, p.vel, p.cooldown = [x, z], [0.0, 0.0], 0

    # --------------------------------------------------------------- queries
    def mate(self, i: int) -> Player:
        return self.players[i ^ 1]

    def needs_decision(self, i: int) -> bool:
        return self.players[i].action is None

    def possession_label(self, i: int) -> str:
        best, best_d = None, 1.2
        for j, p in enumerate(self.players):
            d = math.dist(p.pos, self.ball)
            if d < best_d:
                best, best_d = j, d
        if best is None:
            return "free"
        if best == i:
            return "self"
        return "team" if self.players[best].team == self.players[i].team else "opponent"

    def _restricted(self, i: int) -> bool:
        return self.restricted_team is not None and self.players[i].team == self.restricted_team

    def legal_mask(self, i: int) -> List[bool]:
        p = self.players[i]
        m = self.mate(i)
        ball_speed = math.hypot(*self.ball_vel)
        return compute_legal_mask(controllable=True, restricted=self._restricted(i),
                                  ball_distance=math.dist(p.pos, self.ball), ball_speed=ball_speed,
                                  teammate_present=True, pass_distance=math.dist(p.pos, m.pos),
                                  ball_z=to_team_frame((self.ball[0], self.ball[1]), p.team)[1],
                                  no_shot_own_half=self.no_shot_own_half)

    def build_state(self, i: int) -> TacticalState:
        p = self.players[i]
        t = p.team
        tf = lambda v: to_team_frame((v[0], v[1]), t)
        opp = sorted((q for q in self.players if q.team != t), key=lambda q: math.dist(q.pos, p.pos))
        m = self.mate(i)
        return TacticalState(
            team=t, player=p.slot, ball_pos=tf(self.ball), ball_vel=tf(self.ball_vel),
            self_pos=tf(p.pos), self_vel=tf(p.vel), teammate_pos=tf(m.pos),
            opponents_pos=(tf(opp[0].pos), tf(opp[1].pos)), possession=self.possession_label(i),
            time_remaining=1.0 - self.tick_count / self.max_ticks,
            score_diff=float(self.score[t] - self.score[1 - t]), busy=False, down=False,
            legal_mask=tuple(self.legal_mask(i)), episode_id=self.episode_id, tick=self.tick_count)

    # ---------------------------------------------------------------- options
    def begin_option(self, i: int, action: int) -> str:
        """Start ``action``.  Illegal actions are NOT silently substituted for credit:
        the player holds, the result is recorded as ``illegal`` and counted."""
        p = self.players[i]
        action = int(action)
        legal = self.legal_mask(i)[action]
        p.option_tick, p.acc_reward, p.option_result = 0, 0.0, ""
        p.start_touch_id = self.touch_id
        if not legal:
            self.stats[p.team].illegal += 1
            p.action = int(TacticalAction.HOLD)
            p.option_result = "illegal"
            return "illegal"
        p.action = action
        return "ok"

    def _attack_goal_z(self, team: int) -> float:
        return HALF_LENGTH if team == 0 else -HALF_LENGTH

    def _kick_vector(self, i: int, action: int):
        """Intended direction and speed for a kick option (world frame)."""
        p = self.players[i]
        gz = self._attack_goal_z(p.team)
        bx, bz = self.ball
        if action == TacticalAction.SHOOT:
            opps = [q.pos for q in self.players if q.team != p.team]
            best, best_score = 0.0, -1e9
            for xo in SHOT_OFFSETS:
                # lateral clearance of the shot line to the nearest opponent, capped at 3 m
                clr = min(3.0, min(dist_point_to_segment(o, (bx, bz), (xo, gz)) for o in opps))
                score = clr - 0.1 * abs(xo)
                if score > best_score:
                    best, best_score = xo, score
            dx, dz, _ = _norm(best - bx, gz - bz)
            return dx, dz, self.phys.shot_speed
        if action == TacticalAction.PASS_TO_TEAMMATE:
            m = self.mate(i)
            tx, tz = m.pos
            d = math.dist(self.ball, (tx, tz))
            for _ in range(2):  # lead the receiver by the ball's travel time (0.8 x kick speed)
                speed = self.phys.pass_scale * min(10.0, max(6.0, 5.0 + 0.35 * d))
                t_travel = d / (0.8 * speed)
                tx, tz = m.pos[0] + m.vel[0] * t_travel, m.pos[1] + m.vel[1] * t_travel
                d = math.dist(self.ball, (tx, tz))
            speed = self.phys.pass_scale * min(10.0, max(6.0, 5.0 + 0.35 * d))
            dx, dz, _ = _norm(tx - bx, tz - bz)
            return dx, dz, speed
        dx, dz, _ = _norm(0.0 - bx, gz - bz)  # DRIBBLE_FORWARD: carry toward the attacked goal
        return dx, dz, self.phys.dribble_speed

    def _support_point(self, i: int):
        t = self.players[i].team
        bx, bz = to_team_frame(self.ball, t)
        x = -4.0 if bx > 0 else 4.0
        z = min(bz + 5.0, HALF_LENGTH - 1.0)
        return to_team_frame((max(-HALF_WIDTH + 1, min(HALF_WIDTH - 1, x)), max(-HALF_LENGTH + 1, z)), t)

    def _defend_point(self, i: int):
        t = self.players[i].team
        bx, bz = to_team_frame(self.ball, t)
        gx, gz = 0.0, -HALF_LENGTH
        dx, dz, d = _norm(bx - gx, bz - gz)
        out = max(min(2.0, d), min(0.4 * d, max(0.0, d - 2.0)))
        return to_team_frame((gx + dx * out, gz + dz * out), t)

    def _move_toward(self, p: Player, tx: float, tz: float, stop: float = 0.0) -> None:
        dx, dz, d = _norm(tx - p.pos[0], tz - p.pos[1])
        step = self.phys.player_speed * DT
        if d <= max(stop, 1e-9):
            p.vel = [0.0, 0.0]
            return
        move = min(step, d - stop) if d > stop else 0.0
        p.vel = [dx * move / DT, dz * move / DT]
        p.pos[0] += dx * move
        p.pos[1] += dz * move

    def _drive(self, i: int) -> Optional[str]:
        """One physics substep of player ``i``'s option.  Returns a result when it ends."""
        p = self.players[i]
        a = p.action
        if a == TacticalAction.HOLD:
            p.vel = [0.0, 0.0]
            return None
        if a in KICK_ACTIONS:
            dx, dz, speed = self._kick_vector(i, a)
            to_ball = _norm(self.ball[0] - p.pos[0], self.ball[1] - p.pos[1])
            facing = to_ball[0] * dx + to_ball[1] * dz
            if to_ball[2] <= KICK_REACH and (facing > 0.34 or to_ball[2] <= 0.45) and p.cooldown == 0 \
                    and not self._restricted(i):
                if self.phys.touch_prob < 1.0 and self.rng.random() >= self.phys.touch_prob:
                    p.cooldown = KICK_COOLDOWN_TICKS          # the swing missed the ball
                    p.option_result = "missed"
                    return "success"
                self._do_kick(i, a, dx, dz, speed)
                return "success"
            if facing < 0.3:   # wrong side of the ball: go round to the point behind it
                self._move_toward(p, self.ball[0] - dx * 0.8, self.ball[1] - dz * 0.8)
            else:
                self._move_toward(p, self.ball[0], self.ball[1], stop=0.3)
            return None
        target = self._support_point(i) if a == TacticalAction.SUPPORT else self._defend_point(i)
        self._move_toward(p, target[0], target[1])
        return "success" if math.dist(p.pos, target) <= 0.8 else None

    def _do_kick(self, i: int, action: int, dx: float, dz: float, speed: float) -> None:
        p = self.players[i]
        sigma = math.radians(self.phys.aim_noise[(TacticalAction.SHOOT, TacticalAction.PASS_TO_TEAMMATE, TacticalAction.DRIBBLE_FORWARD).index(TacticalAction(action))])
        ang = math.atan2(dx, dz) + self.rng.normal(0.0, sigma)
        vx, vz = speed * math.sin(ang), speed * math.cos(ang)
        self.ball_vel = [vx, vz]
        p.cooldown = KICK_COOLDOWN_TICKS
        st = self.stats[p.team]
        st.kicks += 1
        self._register_touch(i)
        if action == TacticalAction.SHOOT:
            st.shots += 1
            gz = self._attack_goal_z(p.team)
            if vz * (gz - self.ball[1]) > 0:
                t = (gz - self.ball[1]) / vz
                if abs(self.ball[0] + vx * t) < GOAL_HALF_WIDTH:
                    st.shots_on_target += 1
        elif action == TacticalAction.PASS_TO_TEAMMATE:
            st.passes_attempted += 1
            self.pending_pass = {"kicker": i, "team": p.team, "tick": self.tick_count}

    def _register_touch(self, i: int) -> None:
        """Record a touch, applying the turnover rule once per possession change."""
        p = self.players[i]
        if self.last_touch_team is not None and self.last_touch_team != p.team:
            self.team_reward[self.last_touch_team] += R_TURNOVER
            self.stats[self.last_touch_team].turnovers += 1
            self.pending_pass = None
        self.last_touch_team, self.last_toucher = p.team, i
        self.touch_id += 1
        if self.restricted_team is not None:   # first touch releases the restart
            self.restricted_team = None

    # ---------------------------------------------------------------- physics
    def _ball_step(self) -> Optional[int]:
        """Advance the ball one substep; returns the scoring team on a goal."""
        bx = self.ball[0] + self.ball_vel[0] * DT
        bz = self.ball[1] + self.ball_vel[1] * DT
        damp = math.exp(-BALL_DAMPING * DT)
        self.ball_vel[0] *= damp
        self.ball_vel[1] *= damp
        if abs(bz) > HALF_LENGTH:
            if abs(bx) < GOAL_HALF_WIDTH:
                return 0 if bz > 0 else 1
            bz = math.copysign(HALF_LENGTH, bz) - (bz - math.copysign(HALF_LENGTH, bz))
            self.ball_vel[1] *= -BOARD_RESTITUTION
        if abs(bx) > HALF_WIDTH:
            bx = math.copysign(HALF_WIDTH, bx) - (bx - math.copysign(HALF_WIDTH, bx))
            self.ball_vel[0] *= -BOARD_RESTITUTION
        self.ball = [bx, bz]
        if math.hypot(*self.ball_vel) < 0.05:
            self.ball_vel = [0.0, 0.0]
        return None

    def _contacts(self) -> None:
        speed = math.hypot(*self.ball_vel)
        if speed < INTERCEPT_SPEED:
            return
        for i, p in enumerate(self.players):
            if p.cooldown > 0 or self._restricted(i):
                continue
            if math.dist(p.pos, self.ball) > CONTACT_RADIUS:
                continue
            if self.last_touch_team is not None and p.team != self.last_touch_team:
                self.ball_vel = [self.ball_vel[0] * 0.25, self.ball_vel[1] * 0.25]
                self._register_touch(i)
            elif self.last_toucher is not None and i != self.last_toucher:
                self.ball_vel = [self.ball_vel[0] * 0.3, self.ball_vel[1] * 0.3]
                pp = self.pending_pass
                if pp is not None and pp["team"] == p.team:
                    self.team_reward[p.team] += R_PASS
                    self.stats[p.team].passes_completed += 1
                    self.pending_pass = None
                self.last_toucher = i
                self.touch_id += 1
            return

    # ------------------------------------------------------------------- tick
    def tick(self) -> Dict[int, dict]:
        """Advance one 0.2 s decision tick.  Returns ``{player: {R, k, result}}`` for options that ended."""
        self.team_reward = [0.0, 0.0]
        finished: Dict[int, str] = {}
        for sub in range(SUBSTEPS):
            for i, p in enumerate(self.players):
                if p.action is None or i in finished:
                    continue
                res = self._drive(i)
                if self._restricted(i):  # keep clear of the ball during the opponent's restart
                    d = math.dist(p.pos, self.ball)
                    if d < RESTART_DISTANCE:
                        dx, dz, _ = _norm(p.pos[0] - self.ball[0], p.pos[1] - self.ball[1])
                        p.pos = [self.ball[0] + dx * RESTART_DISTANCE, self.ball[1] + dz * RESTART_DISTANCE]
                if res:
                    finished[i] = res
            scorer = self._ball_step()
            self._contacts()
            if scorer is not None:
                self._goal(scorer)
                break
        # options running through a goal are interrupted
        interrupted = self._goal_this_tick
        self._goal_this_tick = False
        self.tick_count += 1
        for p in self.players:
            if p.cooldown > 0:
                p.cooldown -= 1
        if self.restricted_team is not None:
            self.restart_ticks += 1
            if self.restart_ticks >= RESTART_RELEASE_TICKS:
                self.restricted_team = None
        if self.pending_pass and self.tick_count - self.pending_pass["tick"] > PASS_EXPIRY_TICKS:
            self.pending_pass = None
        out: Dict[int, dict] = {}
        for i, p in enumerate(self.players):
            if p.action is None:
                continue
            p.acc_reward += (self.gamma ** p.option_tick) * self.team_reward[p.team]
            p.option_tick += 1
            result = None
            if interrupted:
                result = "interrupted"
            elif i in finished:
                result = p.option_result or finished[i]
            elif p.action == TacticalAction.HOLD and p.option_tick >= self.phys.hold_ticks:
                result = p.option_result or "success"
            elif p.action in KICK_ACTIONS and self.touch_id != p.start_touch_id \
                    and self.last_touch_team != p.team:
                result = "interrupted"   # the opponent took the ball while we were approaching
            elif p.option_tick >= self.phys.option_max_ticks:
                result = "timeout"
            if result:
                out[i] = {"R": p.acc_reward, "k": p.option_tick, "result": p.option_result or result}
                p.action = None
        if self.score[0] >= self.score_limit or self.score[1] >= self.score_limit:
            self.terminated = True
        elif self.tick_count >= self.max_ticks:
            self.truncated = True
        return out

    def _goal(self, scorer: int) -> None:
        self.score[scorer] += 1
        self.stats[scorer].goals += 1
        self.team_reward[scorer] += R_GOAL
        self.team_reward[1 - scorer] -= R_GOAL
        self.last_touch_team, self.last_toucher, self.pending_pass = None, None, None
        self._goal_this_tick = True
        self._kickoff(1 - scorer)   # the conceding team kicks off

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


# --------------------------------------------------------------------------
# Policies and episode runner
# --------------------------------------------------------------------------
class RandomPolicy:
    """Uniformly random over the legal actions."""
    name = "random"

    def reset(self, episode_id: int = 0) -> None:
        pass

    def choose(self, state: TacticalState, valid: Sequence[int], rng: np.random.Generator) -> int:
        return int(valid[rng.integers(len(valid))])


def play_episode(env: ToyFootball, policies: Sequence, seed: int, kickoff_team: int = 0,
                 learners: Sequence[int] = (), on_transition: Optional[Callable[[dict], None]] = None,
                 max_decisions: int = 100000) -> dict:
    """Play one match.  ``policies[team].choose(state, valid, rng)``.

    Learner teams get a transition record per finished option via ``on_transition``.
    Returns the final stats.  Policy RNGs are derived from ``seed`` so a (seed, side) pair
    always reproduces the same match.
    """
    env.reset(seed, kickoff_team)
    rngs = [np.random.default_rng([seed, 1000 + t]) for t in (0, 1)]
    for pol in policies:
        if hasattr(pol, "bind"):
            pol.bind(env)          # team-level policies (styles) measure rewards on the match itself
        pol.reset(seed)
    pending: Dict[int, dict] = {}
    info_ended: Dict[int, dict] = {}

    def finalize(i: int, terminated: bool, truncated: bool) -> None:
        rec = pending.pop(i)
        ended = info_ended.pop(i, {"R": 0.0, "k": 1, "result": "interrupted"})
        s2 = env.build_state(i)
        rec.update({"s2": s2, "mask2": list(s2.legal_mask), "R": ended["R"], "k": max(1, ended["k"]),
                    "result": ended["result"], "terminated": terminated, "truncated": truncated})
        if on_transition:
            on_transition(rec)

    decisions = 0
    while not env.done and decisions < max_decisions:
        for i in range(4):
            if not env.needs_decision(i):
                continue
            if i in pending:
                finalize(i, False, False)
            st = env.build_state(i)
            mask = list(st.legal_mask)
            a = policies[st.team].choose(st, valid_actions(mask), rngs[st.team])
            env.begin_option(i, a)
            decisions += 1
            if st.team in learners:
                pending[i] = {"s": st, "mask": mask, "a": int(a), "team": st.team, "player": st.player}
        for i, info in env.tick().items():
            info_ended[i] = info
    for pol in policies:
        if hasattr(pol, "end_episode"):
            pol.end_episode(env.terminated)
    for i in list(pending):
        if i not in info_ended and env.players[i].action is not None:   # cut off mid-option
            p = env.players[i]
            info_ended[i] = {"R": p.acc_reward, "k": p.option_tick, "result": "interrupted"}
        finalize(i, env.terminated, env.truncated)
    return {"score": list(env.score), "stats": [vars(s).copy() for s in env.stats],
            "terminated": env.terminated, "truncated": env.truncated, "ticks": env.tick_count,
            "kickoff_team": kickoff_team, "seed": seed}
