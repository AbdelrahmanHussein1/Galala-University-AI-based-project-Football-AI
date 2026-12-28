"""
Where do shots and passes fail? Reads what match_experiments.py record wrote (the player's arena recording: ball and
player paths at 10 Hz; per kick, what the kicker was asked for and what the ball then did) and classifies every kick.

    .venv\\Scripts\\python.exe experiments\\continuous\\analyse_passes.py <folder of one recorded label> [...]

The rules are the game's (HumanoidMatch.cs):
  shot          any kick that is not a pass (and not a carry; none happen with noShotOwnHalf off)
  on target     k.touched && OnTarget(ball position and velocity 0.2 s after the first touch): the velocity has at least
                0.1 m/s toward the attacked goal line and the straight line crosses it within 2.5 m of the middle
  pass done     the passer touched the ball during the kick, and the next OTHER player to touch it is its teammate
                (out of play, a drop ball, a goal or a new kick-off forget the pass)
A pass is told from a shot by its asked speed: shots ask exactly shotSpeed (7), passes PassSpeed(distance).
What the game counts is checked against what is rebuilt here, match by match.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HALF_LENGTH, HALF_WIDTH, GOAL_HALF = 15.0, 10.0, 2.5
SHOT_SPEED = 7.0
REACH = 0.8                  # m the brain's own precisePass allows a pass to miss its receiver by (FlexKick)
BRUSH_DISTANCE = 0.42        # hips this near the ball counts as a touch even if the ball's path shows nothing (a foot
                             # brushing over the ball; the game counts any contact)
TOUCH_DISTANCE = 0.8         # hips to ball, flat: a player this near a ball that changes its motion touched it
# these four are fitted so that the inferred touches and completed passes match the game's own counts
TOUCH_ANGLE = 8.0            # degrees the ball's path must bend, or ...
TOUCH_SPEED = 1.35           # ... the factor its speed must jump or drop by. (The sample spacing, 0.10 or 0.12 s, is only
                             # known to the nearest tenth, so speeds carry 20% noise; directions do not.)
DECELERATION = [0.0, 0.0]    # rolling ball: a = c0 + c1 v, fitted from the recordings


def pass_speed(d):
    return min(10.0, max(6.0, 5.0 + 0.35 * d))


def angle_of(v):
    return math.atan2(v[0], v[1])                      # Unity yaw: clockwise from +z, v = (x, z)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def direction(a):
    return np.array([math.sin(a), math.cos(a)])


def heads_into_goal(p, v, goal_z):
    to_line = goal_z - p[1]
    if v[1] * np.sign(to_line) < 0.1:
        return False
    return abs(p[0] + v[0] * (to_line / v[1])) < GOAL_HALF


def goal_window(p, goal_z):
    """The directions from p that cross the goal line between the posts, as (low, high) yaw angles."""
    a = angle_of((-GOAL_HALF - p[0], goal_z - p[1]))
    b = wrap(angle_of((GOAL_HALF - p[0], goal_z - p[1])) - a)
    return (a, a + b) if b > 0 else (a + b, a)


# ---------------------------------------------------------------------------------------------------- reading

def sample_times(tenths):
    """
    The recorder stamps a sample to the nearest tenth, but takes it 5 or 6 physics steps (0.10 or 0.12 s) after the
    last one. Find the physics step of every sample that fits all the stamps, so that velocities are right.
    """
    possible = [{s for s in range(int(tenths[0]) * 5 - 2, int(tenths[0]) * 5 + 3)}]
    for stamp in tenths[1:]:
        fits = {s + d for s in possible[-1] for d in (5, 6) if abs((s + d) - stamp * 5) <= 2.5}
        if not fits:                                   # a gap (the hold after full time): start again from the stamp
            fits = {s for s in range(int(stamp) * 5 - 2, int(stamp) * 5 + 3)}
        possible.append(fits)
    steps = [0] * len(tenths)
    steps[-1] = min(possible[-1], key=lambda s: abs(s - tenths[-1] * 5))
    for i in range(len(tenths) - 2, -1, -1):
        before = [s for s in (steps[i + 1] - 5, steps[i + 1] - 6) if s in possible[i]]
        steps[i] = before[0] if before else min(possible[i], key=lambda s: abs(s - tenths[i] * 5))
    return np.array(steps) * 0.02


class Match:
    def __init__(self, replay, teams, stats):
        f = np.array(replay["frames"], dtype=float).reshape(-1, 19)
        self.t = sample_times(f[:, 0])
        self.ball = f[:, 1:3] / 100.0
        self.pos = f[:, 3:].reshape(-1, 4, 4)[:, :, :2] / 100.0
        self.yaw = np.radians(f[:, 3:].reshape(-1, 4, 4)[:, :, 2])
        self.state = f[:, 3:].reshape(-1, 4, 4)[:, :, 3].astype(int)
        self.goals = list(zip([g / 10.0 for g in replay["goals"][::2]], replay["goals"][1::2]))
        self.teams, self.stats = teams, stats
        self.jumps = self.find_jumps()

    def find_jumps(self):
        """
        Samples at which the ball was put somewhere else: a kick-off (a long step), out of play (set down exactly 1 m
        inside the boundary), a drop ball (at rest before and after a step).
        """
        step = np.linalg.norm(np.diff(self.ball, axis=0), axis=1)
        out = []
        for i in range(1, len(self.ball)):
            d = step[i - 1]
            x, z = np.abs(self.ball[i])
            set_down = d > 0.3 and (i >= len(step) or step[i] < 0.05) and (abs(x - (HALF_WIDTH - 1)) < 0.015 or abs(z - (HALF_LENGTH - 1)) < 0.015)
            dropped = d > 0.5 and i >= 2 and step[i - 2] < 0.02 and i < len(step) and step[i] < 0.02
            if d > 1.6 or set_down or dropped:
                out.append(i)
        return out

    def index(self, t):
        return int(np.clip(np.searchsorted(self.t, t - 0.05), 0, len(self.t) - 1))

    def velocity(self, i, j):
        dt = self.t[j] - self.t[i]
        return (self.ball[j] - self.ball[i]) / dt if dt > 0 else np.zeros(2)

    def intervals(self):
        """Every (start index, end index, player) of a kick (the recorder's state 2)."""
        out = []
        for p in range(4):
            busy = np.concatenate([[0], (self.state[:, p] == 2).astype(int), [0]])
            starts, ends = np.nonzero(np.diff(busy) == 1)[0], np.nonzero(np.diff(busy) == -1)[0]
            out += [(int(a), int(b) - 1, p) for a, b in zip(starts, ends)]
        return sorted(out)


def episodes_to_kicks(episodes):
    """The kicker's decisions, one list per kick: [tick, ball x y z, velocity/10 x y z, dir x y z, speed/20, touched, dist/20]."""
    kicks = []
    for e in sorted((sorted(e, key=lambda r: r[0]) for e in episodes if e), key=lambda e: e[0][0]):
        last = next((k for k in reversed(kicks) if 0 <= e[0][0] - k[-1][0] <= 1 and abs(k[-1][10] - e[0][10]) < 1e-6
                     and k[-1][11] < 0.5 and np.linalg.norm(np.subtract(k[-1][1:4], e[0][1:4])) < 0.4), None)
        if last is not None:                           # the agent restarted its episode within one kick
            last.extend(e)
        else:
            kicks.append(list(e))
    return kicks


def align(matches, kicks):
    """
    Give every recorded kick interval its decisions. The decisions are stamped with a count of 0.1 s ticks which runs
    slightly ahead of game time (fallen walkers decide out of step), so the offset is followed from kick to kick. The
    player's distance to the ball, seen in both, settles which is which.
    """
    starts = np.array([k[0][0] for k in kicks]) / 10.0
    seen_distance = np.array([math.hypot(k[0][1], k[0][3]) for k in kicks])

    def cost(k, match, a, p, offset):
        dt = abs(starts[k] - (match.t[a] + offset))
        dd = abs(seen_distance[k] - np.linalg.norm(match.ball[a] - match.pos[a, p]))
        return dt / 0.5 + dd / 0.15 if dt < 1.0 and dd < 0.4 else None

    used, pairs, offset = set(), [], 0.0
    for m, match in enumerate(matches):
        intervals = match.intervals()
        if not intervals:
            continue
        guess = offset if m == 0 else offset + matches[m - 1].t[-1] + 1.0

        def fit(shift):
            costs = [[c for k in range(len(kicks)) if k not in used and abs(starts[k] - match.t[a] - shift) < 1.0
                      for c in [cost(k, match, a, p, shift)] if c is not None] for a, _, p in intervals[:5]]
            return (sum(bool(c) for c in costs), -sum(min(c) for c in costs if c))

        offset = max(np.arange(guess - 4.0, guess + 6.0, 0.05), key=fit)
        for a, b, p in intervals:
            found = [(c, k) for k in range(len(kicks)) if k not in used and abs(starts[k] - match.t[a] - offset) < 1.0
                     for c in [cost(k, match, a, p, offset)] if c is not None]
            if found:
                k = min(found)[1]
                used.add(k)
                offset = starts[k] - match.t[a]
                pairs.append((m, a, b, p, kicks[k]))
            else:
                pairs.append((m, a, b, p, None))
    return pairs


def read(folder):
    """[(match, [kicks of that match])] of every part in the folder, and the alignment counts."""
    out, seen = [], dict(intervals=0, unmatched=0, decisions=0, unused=0)
    for replay_file in sorted(Path(folder).glob("arena_*_replay.json")):
        seed = replay_file.name.split("_")[1]
        replay = json.loads(replay_file.read_text(encoding="utf-8-sig"))
        stats = json.loads((Path(folder) / f"part_{seed}.json").read_text(encoding="utf-8-sig"))["matches"]
        episodes = json.loads((Path(folder) / f"kicks_{seed}.json").read_text())["episodes"]
        matches = [Match(r, replay["teams"], s) for r, s in zip(replay["matches"], stats)]
        kicks = episodes_to_kicks(episodes)
        pairs = align(matches, kicks)
        seen["intervals"] += len(pairs)
        seen["unmatched"] += sum(k is None for *_, k in pairs)
        seen["decisions"] += len(kicks)
        seen["unused"] += len(kicks) - sum(k is not None for *_, k in pairs)
        for m, match in enumerate(matches):
            out.append((match, [describe(match, a, b, p, k) for mm, a, b, p, k in pairs if mm == m and k is not None]))
    return out, seen


# ---------------------------------------------------------------------------------------------------- one kick

def describe(match, a, b, p, rows):
    """What was asked and what left the foot. Directions are world yaw angles; positions (x, z) in metres."""
    rows = np.array(rows, dtype=float)
    touched = np.nonzero(rows[:, 11] > 0.5)[0]
    pre = rows[max(0, touched[0] - 1)] if len(touched) else rows[0]
    team = match.teams[p]
    goal_z = HALF_LENGTH if team == 0 else -HALF_LENGTH
    asked, distance = float(pre[10] * 20), float(pre[12] * 20)
    ticks_in = (pre[0] - rows[0][0]) / 10.0
    i = match.index(match.t[a] + ticks_in)
    rel_world = match.ball[i] - match.pos[i, p]
    rel_local = np.array([pre[1], pre[3]])
    yaw = wrap(angle_of(rel_world) - angle_of(rel_local)) if np.linalg.norm(rel_local) > 0.25 else match.yaw[i, p]
    ball = match.ball[i].copy()
    aim = wrap(yaw + angle_of((pre[7], pre[9])))
    kick = dict(player=p, team=team, goal_z=goal_z, start=a, end=b, asked=asked, distance=distance, ball=ball, aim=aim,
                pass_=abs(asked - SHOT_SPEED) > 1e-3, touched=bool(len(touched)), measured=False, achieved=0.0,
                error=None, contact=None, yaw_check=abs(wrap(yaw - match.yaw[i, p])))
    kick["target"] = ball + distance * direction(aim)
    kick["turn"] = wrap(aim - match.yaw[a, p])                 # asked direction against the player's way at the start
    kick["axis_angle"] = wrap(aim - (0.0 if team == 0 else math.pi))   # against the direction of attack
    kick["facing"] = float(match.yaw[a, p])
    kick["kickoff"] = bool(np.linalg.norm(ball) < 0.5)
    if len(touched):
        first = int(touched[0])
        kick["contact"] = match.index(match.t[a] + (rows[first][0] - rows[0][0]) / 10.0)
        m = min(first + 2, len(rows) - 1)              # 0.2 to 0.3 s after the first touch: the game measures at 0.2
        if m > first:
            r = rows[m]
            v = np.array([r[4], r[6]]) * 10.0
            kick["measured"] = True
            kick["achieved"] = float(np.linalg.norm(v))
            kick["error"] = float(wrap(angle_of(v) - angle_of((r[7], r[9])))) if kick["achieved"] > 0.1 else math.pi
            velocity = kick["achieved"] * direction(wrap(aim + kick["error"]))
            kick["velocity"] = velocity
            kick["at"] = ball + velocity * 0.2
    kick["aim_on_goal"] = heads_into_goal(ball, direction(aim), goal_z)
    kick["on_target"] = bool(kick["measured"] and heads_into_goal(kick["at"], kick["velocity"], goal_z))
    low, high = goal_window(ball, goal_z)
    kick["window"] = high - low
    kick["goal_distance"] = float(np.linalg.norm(np.array([0.0, goal_z]) - ball))
    return kick


def kick_score(k):
    if not k["measured"] or k["achieved"] < 0.1:
        return 0.0
    accuracy = max(0.0, 1.0 - abs(math.degrees(k["error"])) / 45.0)
    s, d = k["achieved"], k["asked"]
    return accuracy * (s / d if s <= d else math.exp(-((s - d) / (0.5 * d)) ** 2))


# ---------------------------------------------------------------------------------------------------- afterwards

def decayed(v):
    speed = np.linalg.norm(v)
    if speed < 1e-6:
        return v
    slower = max(0.0, speed - (DECELERATION[0] + DECELERATION[1] * speed) * 0.1)
    return v * (slower / speed)


def fit_rolling(data):
    """a = c0 + c1 v for a ball no player is near and no board has just turned."""
    speeds, losses = [], []
    for match, _ in data:
        t, ball = match.t, match.ball
        for i in range(1, len(t) - 1):
            if not (t[i] - t[i - 1] < 0.13 and t[i + 1] - t[i] < 0.13):
                continue
            v0, v1 = match.velocity(i - 1, i), match.velocity(i, i + 1)
            s0, s1 = np.linalg.norm(v0), np.linalg.norm(v1)
            if s0 < 1.0 or s0 > 12 or np.min(np.linalg.norm(match.pos[i] - ball[i], axis=1)) < 1.8:
                continue
            if abs(ball[i, 0]) > HALF_WIDTH - 1 or abs(ball[i, 1]) > HALF_LENGTH - 1 or np.dot(v0, v1) < 0.95 * s0 * s1:
                continue
            speeds.append((s0 + s1) / 2)
            losses.append((s0 - s1) / ((t[i + 1] - t[i - 1]) / 2))
    speeds, losses = np.array(speeds), np.array(losses)
    keep = np.abs(losses - np.median(losses)) < 6
    c1, c0 = np.polyfit(speeds[keep], losses[keep], 1)
    return [float(c0), float(c1)], int(keep.sum()), float(np.median(losses[keep]))


def touches(match):
    """[(index, player)]: a player near a ball whose path bent, or whose speed jumped or dropped."""
    found, ball = [], match.ball
    jumps = set(match.jumps)
    for i in range(1, len(match.t) - 1):
        if i in jumps or i + 1 in jumps:
            continue
        near = np.linalg.norm(match.pos[i] - ball[i], axis=1)
        p = int(np.argmin(near))
        if near[p] < BRUSH_DISTANCE:
            found.append((i, p))
            continue
        if near[p] >= TOUCH_DISTANCE:
            continue
        v0, v1 = match.velocity(i - 1, i), match.velocity(i, i + 1)
        s0, s1 = np.linalg.norm(v0), np.linalg.norm(v1)
        bent = min(s0, s1) > 0.4 and abs(wrap(angle_of(v1) - angle_of(v0))) > math.radians(TOUCH_ANGLE)
        if bent or s1 > TOUCH_SPEED * s0 + 0.3 or s1 < s0 / TOUCH_SPEED - 0.2:
            found.append((i, p))
    return found


def dedupe(events, match):
    """The game counts one touch while the same player stays in contact (0.5 s)."""
    out = []
    for i, p in events:
        if out and out[-1][1] == p and match.t[i] - match.t[out[-1][0]] < 0.5:
            continue
        out.append((i, p))
    return out


def after(match, kick, events):
    """
    What happened to the ball after the kick's contact: who touched it next, whether it scored, was reset, or the match
    ended. events = touches(match).
    """
    c = kick["contact"]
    t0 = match.t[c]
    # the passer touching it again does not end a pass; a shooter's later touch (after the follow-through) is told apart
    next_touch = next(((i, q) for i, q in events
                       if i > c + 1 and (q != kick["player"] or (not kick["pass_"] and i > c + 8))), None)
    goal = next((match.index(t) for t, _ in match.goals if t > t0), None)
    jump = next((i for i in match.jumps if i > c), None)
    end = len(match.t) - 1
    candidates = [(x, kind, q) for x, kind, q in (
        (next_touch[0] if next_touch else None, "touch", next_touch[1] if next_touch else None),
        (goal, "goal", None), (jump, "reset", None), (end, "whistle", None)) if x is not None]
    i, kind, q = min(candidates, key=lambda x: x[0])
    return i, kind, q


def nearest_approach(match, c, i, point):
    """The closest the ball came to a point between two frames."""
    return float(np.min(np.linalg.norm(match.ball[c:i + 1] - point, axis=1)))


def rolled(speed, seconds=None):
    """How far a ball struck at this speed rolls (on open grass) before it stops."""
    d, s = 0.0, speed
    while s > 0.2:
        d += s * 0.1
        s -= max(0.2, DECELERATION[0] + DECELERATION[1] * s) * 0.1
    return d


def tolerance(distance):
    return math.atan2(REACH, max(distance, 0.5))


def pass_outcome(match, kick, events):
    """One category for every pass: completed, or the first reason in the order below."""
    if not kick["measured"]:
        return "ball missed (not touched, or the kick ended at once)", None
    i, kind, q = after(match, kick, events)
    mate = next(x for x in range(4) if x != kick["player"] and match.teams[x] == kick["team"])
    if kind == "touch" and q == mate:
        return "completed", (i, kind, q)
    off_line = abs(kick["error"]) > tolerance(kick["distance"])
    short = rolled(kick["achieved"]) < kick["distance"] - REACH
    c = kick["contact"]
    out = float(np.max(np.linalg.norm(match.ball[c:i + 1] - kick["ball"], axis=1)))    # how far it got before that
    if off_line:
        return "direction error beyond the receiver's reach (kicker)", (i, kind, q)
    if kind == "touch" and out < kick["distance"] - 1.0:
        return "blocked or intercepted by an opponent on its way", (i, kind, q)
    if short:
        return "too slow to arrive (kicker)", (i, kind, q)
    if out < kick["distance"] - 1.0:
        return ("ended by the whistle on its way" if kind == "whistle" else
                "other: stopped, reset or in a goal before it got there"), (i, kind, q)
    reach = np.linalg.norm(match.pos[c:min(i, c + 30) + 1, mate] - match.ball[c:min(i, c + 30) + 1], axis=1).min()
    if reach <= TOUCH_DISTANCE:
        return "reached the receiver, who did not touch it (it ran past or by the legs)", (i, kind, q)
    return f"reached the target area, but the receiver was more than {TOUCH_DISTANCE} m from the ball's path", (i, kind, q)


def shot_outcome(match, kick, events):
    """Why a shot was not on target (the game judges the launch only)."""
    if kick["on_target"]:
        return "on target"
    if not kick["measured"]:
        return "ball missed (not touched, or the kick ended at once)"
    if not kick["aim_on_goal"]:
        return "the brain asked for a direction outside the goal mouth"
    deflected = any(kick["contact"] - 1 <= i <= kick["contact"] + 2 and q != kick["player"] for i, q in events)
    if deflected:
        return "another player touched it as it left the foot"
    velocity = kick["velocity"]
    if velocity[1] * np.sign(kick["goal_z"]) < 0.1:
        return "mishit: not moving toward the goal line"
    return "direction error beyond the goal mouth at that distance (kicker)"


def fate(match, kick, events):
    """What became of a shot, whatever the game's on-target rule said."""
    if not kick["measured"]:
        return "missed"
    i, kind, q = after(match, kick, events)
    if kind == "goal":
        return "goal"
    if kind == "touch":
        if q == kick["player"]:
            return "kicker touched it again (walked onto it)"
        if match.teams[q] == kick["team"]:
            return "teammate touched next"
        moving = np.linalg.norm(match.velocity(max(i - 2, 0), i)) > 1.5
        return "opponent stopped or deflected it while it moved" if moving else "opponent collected it after it had slowed"
    if kind == "whistle":
        return "whistle"
    v = kick["velocity"]
    if v[1] * np.sign(kick["goal_z"]) > 0.1 and rolled(kick["achieved"]) < np.linalg.norm(v) * (kick["goal_z"] - kick["at"][1]) / v[1]:
        return "too slow to reach the goal line"
    return "stopped, dropped or out of play"


def pass_context(match, kick):
    """Where the receiver and the opponents are when the ball is struck."""
    c, p, team = kick["contact"], kick["player"], kick["team"]
    mate = next(x for x in range(4) if x != p and match.teams[x] == team)
    a, b = kick["ball"], kick["target"]
    lane = []
    for q in range(4):
        if match.teams[q] != team:
            ap, ab = match.pos[c, q] - a, b - a
            u = float(np.clip(np.dot(ap, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0))
            lane.append(float(np.linalg.norm(ap - u * ab)))
    return dict(mate_down=match.state[c, mate] == 1, mate_kicking=match.state[c, mate] == 2,
                mate_gap=float(np.linalg.norm(match.pos[c, mate] - b)), lane=min(lane),
                passer_down=bool((match.state[c:c + 15, p] == 1).any()),
                mate_fell=bool((match.state[c:c + 30, mate] == 1).any()))


def accurate(k):
    return k["measured"] and abs(math.degrees(k["error"])) <= 6 and 0.8 <= k["achieved"] / k["asked"] <= 1.2


# ---------------------------------------------------------------------------------------------------- the tables

def share(part, whole):
    """value [Wilson 95%] of part out of whole."""
    if not whole:
        return "-"
    p, z = part / whole, 1.96
    d = 1 + z * z / whole
    centre = (p + z * z / (2 * whole)) / d
    half = z * math.sqrt(p * (1 - p) / whole + z * z / (4 * whole * whole)) / d
    return f"{p:.3f} [{centre - half:.3f}, {centre + half:.3f}]"


def quantiles(values, scale=1.0):
    if not len(values):
        return "-"
    q = np.percentile(values, [10, 25, 50, 75, 90]) * scale
    return " / ".join(f"{x:.2f}" for x in q)


def table(title, counts, total):
    print(f"\n{title} (n = {total})\n| category | count | share [95%] |\n|---|---|---|")
    for name, n in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"| {name} | {n} | {share(n, total)} |")


TURNS = (0, 10, 20, 35, 60, 181)


def turn_bin(turn):
    return int(np.searchsorted(TURNS, abs(math.degrees(turn)), side="right")) - 1


def predicted_on_target_by_turn(shots, by_turn):
    """As predicted_on_target, but each shot draws its error from the shots that asked a turn of the same size."""
    hits = []
    for k in shots:
        low, high = goal_window(k["ball"], k["goal_z"])
        errors = by_turn[min(turn_bin(wrap(k["aim"] - k["facing"])), max(by_turn))]
        hits.append(np.mean(np.abs(wrap(k["aim"] - (low + high) / 2) + errors) < (high - low) / 2))
    return float(np.mean(hits))


def predicted_on_target(shots, errors, keep=lambda k: True):
    """
    Share of the shots passing `keep` that would be on target if each were struck with one of the kicker's measured
    direction errors (all of them in turn), and how many shots pass.
    """
    hits, n = 0.0, 0
    for k in shots:
        if not keep(k):
            continue
        n += 1
        low, high = goal_window(k["ball"], k["goal_z"])
        mid, half = (low + high) / 2, (high - low) / 2
        offset = wrap(k["aim"] - mid)
        hits += np.mean(np.abs(offset + errors) < half)
    return (hits / n if n else 0.0), n


def analyse(folders):
    data, seen = [], dict(intervals=0, unmatched=0, decisions=0, unused=0)
    for folder in folders:
        d, s = read(folder)
        data += d
        seen = {k: seen[k] + s[k] for k in seen}
    global DECELERATION
    DECELERATION, samples, median = fit_rolling(data)
    print(f"matches {len(data)}; kick intervals {seen['intervals']}, without decisions {seen['unmatched']}; "
          f"decision sequences {seen['decisions']}, unused {seen['unused']}")
    print(f"rolling ball: deceleration = {DECELERATION[0]:.2f} + {DECELERATION[1]:.3f} v (median {median:.2f} m/s2, n {samples})")

    events = [touches(m) for m, _ in data]
    kicks = [(m, k, e) for (m, ks), e in zip(data, events) for k in ks]
    shots = [(m, k, e) for m, k, e in kicks if not k["pass_"]]
    passes = [(m, k, e) for m, k, e in kicks if k["pass_"]]

    # ---- is what was rebuilt what the game counted?
    print("\n## Rebuilt against the game's own counts (totals; and matches that differ)")
    rows = [("kicks", lambda m, ks, e: len(ks), "kicks"),
            ("passes", lambda m, ks, e: sum(k["pass_"] for k in ks), "passes"),
            ("shots", lambda m, ks, e: sum(not k["pass_"] for k in ks), "shots"),
            ("kicks touched", lambda m, ks, e: sum(k["touched"] for k in ks), "kicksTouched"),
            ("sum of kick scores", lambda m, ks, e: sum(kick_score(k) for k in ks), "kickScoreSum"),
            ("shots on target", lambda m, ks, e: sum(k["on_target"] for k in ks if not k["pass_"]), "shotsOnTarget"),
            ("passes completed", lambda m, ks, e: sum(pass_outcome(m, k, e)[0] == "completed" for k in ks if k["pass_"]),
             "passesCompleted")]
    for name, rebuild, field in rows:
        mine = np.array([rebuild(m, ks, e) for (m, ks), e in zip(data, events)], dtype=float)
        game = np.array([m.stats[field] for m, _ in data], dtype=float)
        print(f"- {name}: rebuilt {mine.sum():.1f}, game {game.sum():.1f}; mean absolute difference per match "
              f"{np.mean(np.abs(mine - game)):.2f}")
    put = sum(len(m.jumps) for m, _ in data)
    game_put = sum(m.stats["whiteGoals"] + m.stats["redGoals"] + m.stats["outOfPlay"] + m.stats["dropBalls"] for m, _ in data)
    print(f"- ball put somewhere else: seen {put}, game {game_put:.0f} (goals + out of play + drop balls)")
    mine = sum(len(dedupe(e, m)) for (m, _), e in zip(data, events))
    print(f"- touches: inferred {mine}, game {sum(m.stats['touches'] for m, _ in data)}")
    print(f"- kick-off pass completion: game {sum(m.stats['kickOffPassesCompleted'] for m, _ in data)}"
          f"/{sum(m.stats['kickOffPasses'] for m, _ in data)}")
    print(f"- yaw from the ball against the recorded yaw, median difference "
          f"{math.degrees(np.median([k['yaw_check'] for _, k, _ in kicks])):.1f} deg")

    # ---- asked against achieved
    print("\n## Asked against achieved (10 / 25 / 50 / 75 / 90th percentile)")
    for name, group in (("shots", shots), ("passes", passes)):
        measured = [k for _, k, _ in group if k["measured"]]
        err = np.array([math.degrees(abs(k["error"])) for k in measured])
        signed = np.array([math.degrees(k["error"]) for k in measured])
        print(f"- {name}: n {len(group)}, touched {share(len(measured), len(group))}")
        print(f"  asked speed m/s {quantiles([k['asked'] for _, k, _ in group])}; achieved {quantiles([k['achieved'] for k in measured])}; "
              f"achieved / asked {quantiles([k['achieved'] / k['asked'] for k in measured])}")
        print(f"  |direction error| deg {quantiles(err)}; signed mean {signed.mean():+.1f}, SD {signed.std():.1f}; within 3 deg "
              f"{np.mean(err < 3):.2f}, within 10 deg {np.mean(err < 10):.2f}, beyond 45 deg {np.mean(err > 45):.3f}")
        print(f"  target distance m {quantiles([k['distance'] for _, k, _ in group])}; distance to the goal attacked "
              f"{quantiles([k['goal_distance'] for _, k, _ in group])}")
    print(f"- shots: goal mouth seen under deg {quantiles([math.degrees(k['window']) for _, k, _ in shots])}; "
          f"aim inside the mouth {share(sum(k['aim_on_goal'] for _, k, _ in shots), len(shots))}")
    edges = [0, 8, 12, 16, 20, 40]
    print("\n| shot from (m to goal) | shots | aim inside mouth | on target | on target, aim inside | median error deg | goals |")
    print("|---|---|---|---|---|---|---|")
    for low, high in zip(edges, edges[1:]):
        g = [(m, k, e) for m, k, e in shots if low <= k["goal_distance"] < high]
        inside = [k for _, k, _ in g if k["aim_on_goal"]]
        errors = [math.degrees(abs(k["error"])) for _, k, _ in g if k["measured"]]
        print(f"| {low}-{high} | {len(g)} | {share(len(inside), len(g))} | {share(sum(k['on_target'] for _, k, _ in g), len(g))} | "
              f"{share(sum(k['on_target'] for k in inside), len(inside))} | {np.median(errors) if errors else float('nan'):.1f} | "
              f"{sum(fate(m, k, e) == 'goal' for m, k, e in g)} |")
    edges = [0, 4, 6, 8, 10, 40]
    print("\n| pass length m | passes | completed | median error deg | error beyond reach | teammate distance to target at contact |")
    print("|---|---|---|---|---|---|")
    for low, high in zip(edges, edges[1:]):
        g = [(m, k, e) for m, k, e in passes if low <= k["distance"] < high]
        done = sum(pass_outcome(m, k, e)[0] == "completed" for m, k, e in g)
        errors = [math.degrees(abs(k["error"])) for _, k, _ in g if k["measured"]]
        beyond = sum(abs(k["error"]) > tolerance(k["distance"]) for _, k, _ in g if k["measured"])
        gap = [np.linalg.norm(m.pos[k["contact"], next(x for x in range(4) if x != k["player"] and m.teams[x] == k["team"])]
                              - k["target"]) for m, k, _ in g if k["measured"]]
        print(f"| {low}-{high} | {len(g)} | {share(done, len(g))} | {np.median(errors) if errors else float('nan'):.1f} | "
              f"{share(beyond, len(errors))} | {np.median(gap) if gap else float('nan'):.1f} |")

    print("\n## Angles (10 / 25 / 50 / 75 / 90th percentile, degrees)")
    for name, group in (("shots", shots), ("passes", passes)):
        print(f"- {name}: asked direction off the line of attack {quantiles([math.degrees(abs(k['axis_angle'])) for _, k, _ in group])}; "
              f"turn from the player's way at the start {quantiles([math.degrees(abs(k['turn'])) for _, k, _ in group])}")
    print("\n| asked turn from the player's way (deg) | kicks | touched | median error deg | achieved/asked median |")
    print("|---|---|---|---|---|")
    edges = [0, 10, 20, 35, 60, 181]
    for low, high in zip(edges, edges[1:]):
        g = [k for _, k, _ in kicks if low <= abs(math.degrees(k["turn"])) < high]
        m_ = [k for k in g if k["measured"]]
        if g:
            print(f"| {low}-{high} | {len(g)} | {share(len(m_), len(g))} | {np.median([abs(math.degrees(k['error'])) for k in m_]):.1f} | "
                  f"{np.median([k['achieved'] / k['asked'] for k in m_]):.2f} |")

    # ---- why
    counts = {}
    for m, k, e in shots:
        name = shot_outcome(m, k, e)
        counts[name] = counts.get(name, 0) + 1
    table("## Shots by the game's on-target rule", counts, len(shots))
    for label, group in (("on-target shots", [x for x in shots if x[1]["on_target"]]),
                         ("shots not on target", [x for x in shots if not x[1]["on_target"]])):
        counts = {}
        for m, k, e in group:
            counts[fate(m, k, e)] = counts.get(fate(m, k, e), 0) + 1
        table(f"What became of the {label}", counts, len(group))
    counts, whole = {}, {}
    for m, k, e in passes:
        name = pass_outcome(m, k, e)[0]
        counts[name] = counts.get(name, 0) + 1
        if k["measured"]:
            after_ = after(m, k, e)
            who = ("teammate" if m.teams[after_[2]] == k["team"] else "opponent") if after_[1] == "touch" else after_[1]
            whole[who] = whole.get(who, 0) + 1
    table("## Passes", counts, len(passes))
    follow = {}
    for m, k, e in passes:
        name, info = pass_outcome(m, k, e)
        if name != "completed":
            continue
        i, _, q = info
        later = [(j, x) for j, x in e if m.t[j] - m.t[i] > 0.6]
        stop = min([j for j in m.jumps if j > i] + [m.index(t) for t, _ in m.goals if t > m.t[i]] + [len(m.t) - 1])
        kicked = next((j for j in range(i, min(stop, i + 40)) if m.state[j, q] == 2), None)
        nxt = next(((j, x) for j, x in later if j < stop), None)
        if kicked is not None:
            what = "the receiver kicked (or was already kicking) within 4 s"
        elif nxt is None:
            what = "nobody touched it again before a goal, reset or the whistle"
        elif nxt[1] == q:
            what = "the receiver touched it again (keeps it)"
        elif m.teams[nxt[1]] == k["team"]:
            what = "the passer touched it next"
        else:
            what = "an opponent touched it next"
        follow[what] = follow.get(what, 0) + 1
    table("After a completed pass", follow, sum(follow.values()))
    print("\n| pass outcome | n | receiver's closest hips-to-ball distance while the ball moved, m (10/25/50/75/90th) | "
          "receiver's speed then, median m/s |")
    print("|---|---|---|---|")
    approach = {}
    for m, k, e in passes:
        if not k["measured"]:
            continue
        name, info = pass_outcome(m, k, e)
        c, mate = k["contact"], next(x for x in range(4) if x != k["player"] and m.teams[x] == k["team"])
        end = min(info[0], c + 30)
        d = np.linalg.norm(m.pos[c:end + 1, mate] - m.ball[c:end + 1], axis=1)
        j = c + int(np.argmin(d))
        a0, a1 = max(j - 5, 0), min(j + 5, len(m.t) - 1)
        approach.setdefault(name, []).append((d.min(), np.linalg.norm(m.pos[a1, mate] - m.pos[a0, mate]) / (m.t[a1] - m.t[a0])))
    for name, rows in sorted(approach.items(), key=lambda x: -len(x[1])):
        print(f"| {name} | {len(rows)} | {quantiles([r[0] for r in rows])} | {np.median([r[1] for r in rows]):.2f} |")
    near = []
    for m, k, e in passes:
        name, info = pass_outcome(m, k, e)
        if name == "completed":
            i, _, q = info
            j = min(i + 10, len(m.t) - 1)
            near.append(bool(np.linalg.norm(m.ball[j] - m.pos[j, q]) <= 1.5))
    print(f"Completed passes with the ball within 1.5 m of the receiver 1 s after the touch: {share(sum(near), len(near))}")
    for label, group in (("Kick-off passes", [x for x in passes if x[1]["kickoff"]]),
                         ("Open-play passes", [x for x in passes if not x[1]["kickoff"]])):
        sub = {}
        for m, k, e in group:
            name = pass_outcome(m, k, e)[0]
            sub[name] = sub.get(name, 0) + 1
        table(label, sub, len(group))
    table("Who or what had the ball next after a pass that was struck", whole, sum(whole.values()))

    # ---- how fast players really move (positions over 1 s, only while not kicking or down all that second)
    speeds = []
    for m, _ in data:
        for i in range(0, len(m.t) - 10, 10):
            if 0.9 < m.t[i + 9] - m.t[i] < 1.2 and not any(i < j <= i + 9 for j in m.jumps):
                up = (m.state[i:i + 10] == 0).all(axis=0)
                speeds += list(np.linalg.norm(m.pos[i + 9] - m.pos[i], axis=1)[up] / (m.t[i + 9] - m.t[i]))
    speeds = np.array(speeds)
    print(f"\n## Ground covered by players who are walking or standing, m/s over 1 s (n {len(speeds)}): 10/25/50/75/90th "
          f"{quantiles(speeds)}; mean {speeds.mean():.2f}; under 0.3 m/s {np.mean(speeds < 0.3):.3f}")

    print("\n| shot category (game's rule) | n | goal | opponent blocked it moving | opponent collected it slow | teammate next "
          "| kicker again | too slow | other |")
    print("|---|---|---|---|---|---|---|---|---|")
    groups = {}
    for m, k, e in shots:
        groups.setdefault(shot_outcome(m, k, e), []).append(fate(m, k, e))
    for name, fates in sorted(groups.items(), key=lambda x: -len(x[1])):
        cells = [fates.count(x) for x in ("goal", "opponent stopped or deflected it while it moved",
                                          "opponent collected it after it had slowed", "teammate touched next",
                                          "kicker touched it again (walked onto it)", "too slow to reach the goal line")]
        print(f"| {name} | {len(fates)} | " + " | ".join(map(str, cells)) + f" | {len(fates) - sum(cells)} |")

    # ---- ceilings
    print("\n## Ceilings")
    done = lambda g: sum(pass_outcome(m, k, e)[0] == "completed" for m, k, e in g)
    print(f"- passes completed now: {share(done(passes), len(passes))}")
    for name, rule in (("error <= 3 deg, speed 0.85-1.15 of asked", lambda k: abs(math.degrees(k["error"])) <= 3 and 0.85 <= k["achieved"] / k["asked"] <= 1.15),
                       ("error <= 6 deg, speed 0.8-1.2 of asked", lambda k: abs(math.degrees(k["error"])) <= 6 and 0.8 <= k["achieved"] / k["asked"] <= 1.2),
                       ("error within 0.8 m at the target, any speed", lambda k: abs(k["error"]) <= tolerance(k["distance"])),
                       ("any struck pass", lambda k: True)):
        g = [(m, k, e) for m, k, e in passes if k["measured"] and rule(k)]
        print(f"- completion among passes with {name}: {share(done(g), len(g))}, n {len(g)}")
    # accurate passes, reweighted to the lengths of all passes
    edges = [0, 4, 6, 8, 10, 40]
    total, weight = 0.0, 0
    for low, high in zip(edges, edges[1:]):
        g = [(m, k, e) for m, k, e in passes if low <= k["distance"] < high]
        good = [x for x in g if accurate(x[1])]
        if good:
            total += len(g) * done(good) / len(good)
            weight += len(g)
    if weight:
        print(f"- accurate passes (6 deg, 0.8-1.2), reweighted to all pass lengths: {total / weight:.3f} "
              f"({weight} of {len(passes)} passes in lengths that have accurate ones)")

    # ---- what besides the kicker decides a pass: all struck passes, and the accurate ones alone
    struck_passes = [(m, k, e, pass_context(m, k)) for m, k, e in passes if k["measured"]]
    print("\n| situation when the ball is struck | share of passes | completed (all) | completed (accurate only) |")
    print("|---|---|---|---|")
    situations = [("receiver within 1.5 m of the target", lambda c: c["mate_gap"] <= 1.5),
                  ("receiver 1.5-4 m from the target", lambda c: 1.5 < c["mate_gap"] <= 4),
                  ("receiver over 4 m from the target", lambda c: c["mate_gap"] > 4),
                  ("receiver lying down", lambda c: c["mate_down"]),
                  ("receiver kicking", lambda c: c["mate_kicking"]),
                  ("an opponent within 1 m of the pass line", lambda c: c["lane"] <= 1),
                  ("opponents 1-2 m from the pass line", lambda c: 1 < c["lane"] <= 2),
                  ("opponents over 2 m from the pass line", lambda c: c["lane"] > 2),
                  ("receiver falls within 3 s", lambda c: c["mate_fell"])]
    for name, rule in situations:
        g = [(m, k, e) for m, k, e, c in struck_passes if rule(c)]
        good = [x for x in g if accurate(x[1])]
        print(f"| {name} | {share(len(g), len(struck_passes))} | {share(done(g), len(g))} | {share(done(good), len(good))} |")
    perfect = shots
    inside = sum(k["aim_on_goal"] for _, k, _ in perfect)
    print(f"- shots on target now: {share(sum(k['on_target'] for _, k, _ in shots), len(shots))}")
    print(f"- perfect kicker (always touches, no error): {share(inside, len(shots))} (= aim inside the goal mouth)")
    errors = np.array([k["error"] for _, k, _ in shots if k["measured"]])
    struck = [k for _, k, _ in shots if k["measured"]]
    all_shots = [k for _, k, _ in shots]
    value, n = predicted_on_target(struck, errors)
    print(f"- check of the model: struck shots with the measured errors drawn at random: {value:.3f} (measured "
          f"{np.mean([k['on_target'] for k in struck]):.3f})")
    print("\n| change outside the kicker (today's kick errors) | shots on target share | shots kept |")
    print("|---|---|---|")
    changes = [("none", lambda k: True),
               ("only shoot when the aim is inside the mouth", lambda k: k["aim_on_goal"])]
    for limit in (20, 16, 12, 10, 8):
        changes.append((f"only shoot from within {limit} m, aim as now", lambda k, limit=limit: k["goal_distance"] <= limit))
    for name, keep in changes:
        value, n = predicted_on_target(struck, errors, keep)
        print(f"| {name} | {value:.3f} | {n / len(struck):.2f} |")
    # aim at the middle of the mouth, same shots
    centred = [dict(k, aim=sum(goal_window(k["ball"], k["goal_z"])) / 2) for k in struck]
    value, _ = predicted_on_target(centred, errors)
    print(f"| aim at the middle of the mouth as seen from the ball | {value:.3f} | 1.00 |")
    by_turn = {b: np.array([k["error"] for k in struck if turn_bin(k["turn"]) == b]) for b in range(len(TURNS) - 1)}
    by_turn = {b: e for b, e in by_turn.items() if len(e) >= 20}
    print(f"| aim at the middle, errors taken from shots asking the same turn | "
          f"{predicted_on_target_by_turn(centred, by_turn):.3f} | 1.00 |")
    print(f"| (same model, aim as now) | {predicted_on_target_by_turn(struck, by_turn):.3f} | 1.00 |")
    value, _ = predicted_on_target(struck, errors - np.median(errors))
    print(f"| (kicker change, for scale) no median direction bias ({math.degrees(np.median(errors)):+.1f} deg) | {value:.3f} | 1.00 |")
    value, _ = predicted_on_target(struck, errors * 0.5)
    print(f"| (kicker change, for scale) half the direction error | {value:.3f} | 1.00 |")


if __name__ == "__main__":
    analyse(sys.argv[1:])
