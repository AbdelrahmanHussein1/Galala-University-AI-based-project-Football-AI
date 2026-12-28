"""
What happens after a player's first touch? Reads recordings made by record_passes.py and follows, for 10 s, every first
touch of three kinds: a completed kick-off pass, a completed open-play pass, and a loose ball won in open play (a team's
first touch after the other team's, or after a restart, that was not a pass to it). It reports where the ball goes, who
touches next, what the brain told the player, and how the time until the next kick is spent.

    .venv\\Scripts\\python.exe experiments\\continuous\\passes\\after_touch.py <folder of recordings> [--show N]

What the recording holds: ball and player paths at 10 Hz (touches are inferred, analyse_passes.py), who is down or
kicking, and every 0.5 s each player's role, special-move label and the point the brain sent it to. The brain's branch
(straight at the ball, staging, go-round, holding off) is read from where that point lies against the ball.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import analyse_passes as ap  # noqa: E402
import pass_diagnosis as pd  # noqa: E402

FOLLOW = 10.0                 # s followed after the touch
KICK_WITHIN = 8.0             # s for "the same team kicks again" (the measure of the drill, step 3)
STILL = 0.3                   # m/s: ScriptedFootballBrain.maxKickBallSpeed, a faster ball is not kicked
KINDS = ("kick-off receive", "open-play receive", "loose ball won")
LINE = re.compile(r"^([\d.]+) (Blue|Orange) (\w+) (.*?) ?-> (-?[\d.]+),(-?[\d.]+) [LR]$")


def decisions_of(folder):
    """Per match of every part, in ap.read's order: {player: [(t, role, label, (x, z))]}."""
    out = []
    for replay_file in sorted(Path(folder).glob("arena_*_replay.json")):
        for m in json.loads(replay_file.read_text(encoding="utf-8-sig"))["matches"]:
            by = {p: [] for p in range(4)}
            stamp, seen = None, 0
            for line in m["diagnostics"]:
                g = LINE.match(line)
                if not g:
                    raise ValueError("unread line: " + line)
                t = float(g[1])
                seen = seen + 1 if t == stamp else 0             # one line per player, in roster order
                stamp = t
                if seen < 4:
                    by[seen].append((t, g[3], g[4].strip(), np.array([float(g[5]), float(g[6])])))
            out.append(by)
    return out


def ball_speed(match, i):
    a, b = max(i - 1, 0), min(i + 2, len(match.t) - 1)
    jumps = [j for j in match.jumps if a < j <= b]
    if jumps:
        return 0.0
    return float(np.linalg.norm(match.velocity(a, b)))


def said(log, t):
    """The last decision logged for a player at or before t."""
    best = None
    for row in log:
        if row[0] > t + 0.05:
            break
        best = row
    return best


def doing(match, log, i, p, team):
    """One word for what the player with the ball is doing in sample i, and why it cannot kick yet."""
    state = match.state[i, p]
    if state == 1:
        return "down"
    if state == 2:
        return "kicking"
    ball, me = match.ball[i], match.pos[i, p]
    away = float(np.linalg.norm(ball - me))
    row = said(log[p], match.t[i])
    role, label, dest = (row[1], row[2], row[3]) if row else ("?", "", ball)
    theirs = [float(np.linalg.norm(ball - match.pos[i, q])) for q in range(4) if match.teams[q] != team and match.state[i, q] != 1]
    if label == "Receive" or label == "Meet pass":
        return "still on the receive move"
    if label == "Widen turn":
        return "widening the turn (walks away to turn)"
    if label:
        return label.lower()
    if role != "Attacker":
        return "not the attacker (role: " + role.lower() + ")"
    gap = float(np.linalg.norm(dest - ball))
    if theirs and min(theirs) < 3.0 and min(theirs) < away - 0.3 and 1.4 < gap < 2.6:
        return "holding off (opponent nearer)"
    if gap > 5.0:
        return "going round (point 5 m behind, 5 m aside)"
    if gap > 2.4:
        return "to the staging point 3.5 m behind"
    if ball_speed(match, i) >= STILL:
        return "at / leading a moving ball"
    heading = ap.direction(match.yaw[i, p])
    off = float(np.degrees(np.arccos(np.clip(np.dot(heading, (ball - me) / max(away, 1e-9)), -1, 1))))
    if off > 45:
        return "turning to a still ball (> 45 deg off)"
    if away > 1.5:
        return "walking to a still ball"
    return "within 1.5 m, facing it, no kick"


def events_of(match, kicks, touched):
    """The first touches to follow: (kind, sample, player)."""
    kicks = sorted(kicks, key=lambda k: k["start"])
    receives = {}
    for k in kicks:
        if pd.is_pass(k) and k["touched"] and k["contact"] is not None:
            i, how, q = ap.after(match, k, touched)
            if how == "touch" and q != k["player"] and match.teams[q] == k["team"]:
                receives[i, q] = "kick-off receive" if k["kickoff"] else "open-play receive"
    out, last_team, last_i = [], None, -1
    for i, p in touched:
        if any(last_i < j <= i for j in match.jumps):
            last_team = None                                      # a restart: the ball is nobody's
        team = match.teams[p]
        kicking = match.state[i, p] == 2
        if (i, p) in receives:
            out.append((receives[i, p], i, p))
        elif team != last_team and not kicking and np.linalg.norm(match.ball[i]) > 0.5:
            out.append(("loose ball won", i, p))
        last_team, last_i = team, i
    return out, kicks


def follow(match, log, kicks, touched, kind, i, p):
    team, t0 = match.teams[p], match.t[i]
    mate = next(x for x in range(4) if x != p and match.teams[x] == team)
    stop = next((j for j in match.jumps if j > i), None)          # goal, out of play, drop ball
    goal = next((match.index(t) for t, _ in match.goals if t > t0), None)
    ends = [j for j in (stop, goal, match.index(t0 + FOLLOW), len(match.t) - 1) if j is not None]
    end = min(ends)
    broke = "out of play / drop ball" if end == stop else "goal" if end == goal else None
    mine = next((k for k in kicks if k["team"] == team and k["start"] >= i and match.t[k["start"]] - t0 <= KICK_WITHIN
                 and k["start"] <= end), None)
    limit = mine["start"] if mine else end
    other = next(((j, q) for j, q in touched if i < j <= limit and match.teams[q] != team), None)
    second = next(((j, q) for j, q in touched if i < j <= end and (q != p or match.t[j] - t0 > 0.6)), None)

    one = min(match.index(t0 + 1.0), end)
    away_1s = float(np.linalg.norm(match.ball[one] - match.pos[one, p]))
    near_1s = np.linalg.norm(match.pos[one] - match.ball[one], axis=1)
    attack = np.array([0.0, 1.0 if team == 0 else -1.0])
    step = match.ball[min(match.index(t0 + 0.4), end)] - match.ball[i]
    forward = float(np.degrees(np.arccos(np.clip(np.dot(step, attack) / max(np.linalg.norm(step), 1e-9), -1, 1))))
    heading = ap.direction(match.yaw[i, p])
    off_nose = float(np.degrees(np.arccos(np.clip(np.dot(step, heading) / max(np.linalg.norm(step), 1e-9), -1, 1))))
    speed_after = float(np.linalg.norm(step) / 0.4)
    still_at = next((match.t[j] - t0 for j in range(i + 2, end + 1) if ball_speed(match, j) < STILL), None)

    budget = Counter()                                            # time, until the next kick or the loss
    until = other[0] if other else limit
    for j in range(i + 1, until):
        dt = match.t[j] - match.t[j - 1]
        what = doing(match, log, j, p, team)
        moving = ball_speed(match, j) >= STILL
        budget[("ball moving | " if moving else "ball still | ") + what] += dt

    if mine:
        ending = "our kick"
    elif other:
        ending = "opponent touched it first"
    elif broke:
        ending = broke
    else:
        ending = "no kick in 8 s, not lost"

    team_time = Counter()                                         # the same time, followed at whoever is the team's attacker
    for j in range(i + 1, until):
        dt = match.t[j] - match.t[j - 1]
        roles = {x: said(log[x], match.t[j]) for x in (p, mate)}
        a = next((x for x in (p, mate) if roles[x] and roles[x][1] == "Attacker"), p)
        moving = ball_speed(match, j) >= STILL
        team_time[("ball moving | " if moving else "ball still | ") + ("" if a == p else "mate: ") + doing(match, log, j, a, team)] += dt

    # the first moment the ball can be kicked at all (slower than STILL) with nobody having touched it since
    after_still = None
    first_still = next((j for j in range(i + 1, end + 1) if ball_speed(match, j) < STILL), None)
    if first_still is not None and not any(i < a < first_still and (b != p or match.t[a] - t0 > 0.6) for a, b in touched):
        j = first_still
        halt = min([x for x in (stop, goal, match.index(match.t[j] + 10.0), len(match.t) - 1) if x is not None])
        ball = match.ball[j]
        kick = next((k for k in kicks if k["team"] == team and j - 2 <= k["start"] <= halt), None)
        theirs = next((a for a, b in touched if a >= j and match.teams[b] != team and a <= (kick["start"] if kick else halt)), None)
        nearer = p if np.linalg.norm(match.pos[j, p] - ball) <= np.linalg.norm(match.pos[j, mate] - ball) else mate
        to_goal = np.array([0.0, ap.HALF_LENGTH if team == 0 else -ap.HALF_LENGTH]) - ball
        me = match.pos[j, nearer] - ball
        behind = float(np.degrees(np.arccos(np.clip(np.dot(-me, to_goal) / max(np.linalg.norm(me) * np.linalg.norm(to_goal), 1e-9), -1, 1))))
        heading = ap.direction(match.yaw[j, nearer])
        off = float(np.degrees(np.arccos(np.clip(np.dot(heading, -me) / max(np.linalg.norm(me), 1e-9), -1, 1))))
        walked = 0.0
        if kick:
            x = kick["player"]
            walked = float(np.sum(np.linalg.norm(np.diff(match.pos[j:kick["start"] + 1, x], axis=0), axis=1)))
        after_still = dict(at=float(match.t[j] - t0), distance=float(np.linalg.norm(me)), off=off, behind=behind,
                           kick=float(match.t[kick["start"]] - match.t[j]) if kick and theirs is None else None,
                           opp=float(match.t[theirs] - match.t[j]) if theirs is not None else None,
                           walked=walked if kick and theirs is None else None,
                           watched=float(match.t[halt] - match.t[j]))

    later = lambda t_, side: any(k["team"] == side and k["kind"] == "shot" and k["on_target"]        # noqa: E731
                                 and 0 <= match.t[k["start"]] - t0 <= t_ for k in kicks)
    curve = []
    for s in range(1, 11):
        j = match.index(t0 + s)
        if j > end or match.t[j] - t0 < s - 0.2:
            curve.append(None)
            continue
        near = np.linalg.norm(match.pos[j] - match.ball[j], axis=1)
        q = int(np.argmin(near))
        curve.append(dict(away=float(near[p]), speed=ball_speed(match, j), who="player" if q == p else "mate" if q == mate else "opponent",
                          down=bool(match.state[j, p] == 1), kicked=any(k["player"] == p and i <= k["start"] <= j for k in kicks),
                          lost=any(i < a <= j and match.teams[b] != team for a, b in touched),
                          doing=doing(match, log, j, p, team)))

    return dict(kind=kind, i=i, p=p, team=team, ending=ending,
                kick_after=float(match.t[mine["start"]] - t0) if mine else None,
                kick_by=("same player" if mine["player"] == p else "teammate") if mine else None,
                kick_kind=mine["kind"] if mine else None,
                other_after=float(match.t[other[0]] - t0) if other and not mine else None,
                next_touch=("nobody" if not second else "same player" if second[1] == p else "teammate" if second[1] == mate else "opponent"),
                away_1s=away_1s, nearest_1s=("player" if int(np.argmin(near_1s)) == p else "mate" if int(np.argmin(near_1s)) == mate else "opponent"),
                forward=forward, off_nose=off_nose, speed_after=speed_after, still_at=still_at,
                fell=bool((match.state[i:(mine["start"] if mine else until) + 1, p] == 1).any()),
                budget=budget, team_time=team_time, after_still=after_still, curve=curve, on_for=later(20.0, team), on_against=later(20.0, 1 - team))


def cause(r):
    """One cause for every touch after which the team did not kick within 8 s (first that applies)."""
    if r["ending"] == "our kick":
        return None
    if r["fell"]:
        return "the player fell"
    if r["ending"] in ("out of play / drop ball", "goal"):
        return "out of play, drop ball or goal before anyone of ours kicked"
    if r["ending"] == "opponent touched it first":
        if r["other_after"] <= 1.0:
            return "opponent within 1 s of the touch (contested at once)"
        if r["away_1s"] > 1.5:
            return "opponent: the touch had sent the ball > 1.5 m away"
        return "opponent: ball stayed within 1.5 m at 1 s, no kick before they came"
    return "kept it, but no kick within 8 s"


def load(folder):
    data, seen = ap.read(folder)
    ap.DECELERATION, _, _ = ap.fit_rolling(data)
    logs = decisions_of(folder)
    assert len(logs) == len(data)
    records = []
    for number, ((match, kicks), log) in enumerate(zip(data, logs)):
        touched = ap.dedupe(ap.touches(match), match)
        for k in kicks:
            k["kind"] = "pass" if pd.is_pass(k) else "carry" if abs(k["asked"] - 6.7) < 0.005 or (abs(k["asked"] - 6.4) < 0.005 and k["distance"] <= 4.01) else "shot"
        events, kicks = events_of(match, kicks, touched)
        for kind, i, p in events:
            r = follow(match, log, kicks, touched, kind, i, p)
            r["match"] = number
            records.append(r)
    return data, records, seen


def q(values, unit=""):
    values = [v for v in values if v is not None]
    return " / ".join(f"{x:.2f}" for x in np.percentile(values, [25, 50, 75])) + unit if values else "-"


def share(n, d):
    return f"{n / d:.0%}" if d else "-"


def report(records, matches):
    for name in KINDS:
        rows = [r for r in records if r["kind"] == name]
        n = len(rows)
        print(f"\n# {name}: {n} first touches ({n / matches:.2f} a match)")
        if not n:
            continue
        print("| | |\n|---|---|")
        print(f"| ball speed just after, m/s (25/50/75%) | {q([r['speed_after'] for r in rows])} |")
        print(f"| ball direction off the player's nose, deg | {q([r['off_nose'] for r in rows])} |")
        print(f"| ball direction off the opponents' goal, deg | {q([r['forward'] for r in rows])} |")
        print(f"| ball from the player 1 s later, m | {q([r['away_1s'] for r in rows])} |")
        print(f"| ball slower than 0.3 m/s (kickable) after, s | {q([r['still_at'] for r in rows])}; never in the window {sum(r['still_at'] is None for r in rows)} |")
        for label, key in (("nearest at 1 s", "nearest_1s"), ("who touches next", "next_touch"), ("how it ends", "ending")):
            c = Counter(r[key] for r in rows)
            print(f"| {label} | " + ", ".join(f"{k} {share(v, n)}" for k, v in c.most_common()) + " |")
        kicked = [r for r in rows if r["ending"] == "our kick"]
        print(f"| same team kicks within 8 s | {len(kicked)}/{n} = {share(len(kicked), n)}; after s {q([r['kick_after'] for r in kicked])} |")
        c = Counter((r["kick_by"], r["kick_kind"]) for r in kicked)
        print("| that kick | " + ", ".join(f"{a} {b} {v}" for (a, b), v in c.most_common()) + " |")
        print(f"| player falls before the kick or loss | {share(sum(r['fell'] for r in rows), n)} |")
        print(f"| shot on target within 20 s, for / against | {share(sum(r['on_for'] for r in rows), n)} / {share(sum(r['on_against'] for r in rows), n)} |")

        print("\n| second after the touch | still followed | ball from player m (median) | ball m/s | nearest: player / mate / opp | opp has touched | player has kicked |")
        print("|---|---|---|---|---|---|---|")
        for s in range(10):
            here = [r["curve"][s] for r in rows if r["curve"][s]]
            if not here:
                continue
            who = Counter(x["who"] for x in here)
            print(f"| {s + 1} | {len(here)} | {np.median([x['away'] for x in here]):.2f} | {np.median([x['speed'] for x in here]):.2f} | "
                  f"{share(who['player'], len(here))} / {share(who['mate'], len(here))} / {share(who['opponent'], len(here))} | "
                  f"{share(sum(x['lost'] for x in here), len(here))} | {share(sum(x['kicked'] for x in here), len(here))} |")

        failed = [r for r in rows if r["ending"] != "our kick"]
        print(f"\n| why the team did not kick within 8 s | count | of {len(failed)} | of all {n} | on target against in 20 s |")
        print("|---|---|---|---|---|")
        for c, v in Counter(cause(r) for r in failed).most_common():
            group = [r for r in failed if cause(r) == c]
            print(f"| {c} | {v} | {share(v, len(failed))} | {share(v, n)} | {share(sum(r['on_against'] for r in group), v)} |")

        total = Counter()
        for r in rows:
            total.update(r["budget"])
        seconds = sum(total.values())
        print(f"\n| what the player does from the touch to our kick / the opponent's touch ({seconds / n:.1f} s on average) | s per touch | share |")
        print("|---|---|---|")
        for key, v in total.most_common(14):
            print(f"| {key} | {v / n:.2f} | {share(v, seconds)} |")


def extra(records):
    """Is it the bounce or the approach? Touches by how fast they sent the ball, and what follows once it can be kicked."""
    for name in KINDS[::2]:
        rows = [r for r in records if r["kind"] == name]
        print(f"\n# {name}: by the ball's speed just after the touch")
        print("| speed m/s | touches | share | ball from player 1 s later | kickable after s (median) | same team kicks within 8 s | opp touches first | no kick, not lost |")
        print("|---|---|---|---|---|---|---|---|")
        for low, high in ((0, 0.6), (0.6, 1.5), (1.5, 3.0), (3.0, 99)):
            g = [r for r in rows if low <= r["speed_after"] < high]
            if not g:
                continue
            stills = [r["still_at"] for r in g if r["still_at"] is not None]
            n = len(g)
            print(f"| {low}-{high if high < 99 else ''} | {n} | {share(n, len(rows))} | {np.median([r['away_1s'] for r in g]):.2f} m | "
                  f"{np.median(stills) if stills else 0:.1f} | {share(sum(r['ending'] == 'our kick' for r in g), n)} | "
                  f"{share(sum(r['ending'] == 'opponent touched it first' for r in g), n)} | {share(sum(r['ending'] == 'no kick in 8 s, not lost' for r in g), n)} |")

        g = [r["after_still"] for r in rows if r["after_still"]]
        print(f"\n# {name}: from the moment the ball can be kicked (untouched since), n {len(g)} of {len(rows)}")
        print(f"ball can be kicked after, s (25/50/75%): {q([x['at'] for x in g])}")
        print(f"nearer player of ours then: distance to the ball, m {q([x['distance'] for x in g])}; heading off the ball, deg {q([x['off'] for x in g])}; "
              f"angle between player-to-ball and ball-to-goal, deg {q([x['behind'] for x in g])}")
        print(f"metres walked by the kicker from then to its kick (25/50/75%): {q([x['walked'] for x in g])}")
        print("| within s of it | our kick | opponent touched it | neither (of those watched that long) |\n|---|---|---|---|")
        for limit in (1, 2, 4, 6, 8, 10):
            seen = [x for x in g if x["watched"] >= limit - 0.15 or (x["kick"] is not None and x["kick"] <= limit) or (x["opp"] is not None and x["opp"] <= limit)]
            ours = sum(x["kick"] is not None and x["kick"] <= limit for x in seen)
            opp = sum(x["opp"] is not None and x["opp"] <= limit for x in seen)
            print(f"| {limit} (n {len(seen)}) | {share(ours, len(seen))} | {share(opp, len(seen))} | {share(len(seen) - ours - opp, len(seen))} |")

        total = Counter()
        for r in rows:
            total.update(r["team_time"])
        seconds = sum(total.values())
        print(f"\n| the team's attacker, from the touch to our kick / the opponent's touch | s per touch | share |\n|---|---|---|")
        for key, v in total.most_common(14):
            print(f"| {key} | {v / len(rows):.2f} | {share(v, seconds)} |")
        mate = sum(v for k, v in total.items() if "mate: " in k)
        print(f"the mate is the attacker {share(mate, seconds)} of that time")


def ready(a):
    """Where a kick comes quickly: facing the ball, behind it, a run-up away (a = after_still of one touch)."""
    return a is not None and 1.0 <= a["distance"] < 4.5 and a["off"] < 45 and a["behind"] < 60


def funnel(records):
    """One line per first touch: where the 8 s went."""
    for name in KINDS[::2]:
        rows = [r for r in records if r["kind"] == name]
        count, against, left = Counter(), Counter(), []
        for r in rows:
            s, lost = r["still_at"], r["other_after"]
            if r["ending"] == "our kick":
                key = "1 our kick within 8 s"
            elif r["fell"]:
                key = "7 the player fell"
            elif lost is not None and lost <= KICK_WITHIN and (s is None or lost < s):
                key = "2 opponent got it while it still rolled"
            elif r["ending"] in ("out of play / drop ball", "goal") and (s is None or s > KICK_WITHIN):
                key = "3 out or goal while rolling"
            elif s is None or s > KICK_WITHIN:
                key = "4 still rolling after 8 s"
            else:
                key = ("5 stopped in time, player ready, no kick" if ready(r["after_still"]) else
                       "6 stopped in time, player not ready, no kick")
                left.append(KICK_WITHIN - s)
            count[key] += 1
            against[key] += r["on_against"]
        print(f"\n# {name}: where the 8 s after {len(rows)} touches went\n| | touches | on target against within 20 s |\n|---|---|---|")
        for key in sorted(count):
            print(f"| {key[2:]} | {count[key]} ({share(count[key], len(rows))}) | {share(against[key], count[key])} |")
        print(f"seconds of the 8 left when it stopped (25/50/75%): {q(left)}")


def readiness(records):
    """The nearer player's state when the ball first can be kicked, against what follows."""
    g = [r["after_still"] for r in records if r["after_still"]]
    print(f"\n# the nearer player of ours when the ball first can be kicked, all kinds, n {len(g)}")
    print("| | n | our kick within 4 s | within 8 s | opponent touches within 8 s |\n|---|---|---|---|---|")
    groups = [("ready (facing, behind, 1 to 4.5 m)", ready), ("not ready", lambda a: not ready(a)),
              ("  nearer than 1 m", lambda a: a["distance"] < 1.0), ("  farther than 4.5 m", lambda a: a["distance"] >= 4.5),
              ("  not facing the ball (> 45 deg)", lambda a: a["off"] >= 45), ("  wrong side of the ball (> 60 deg)", lambda a: a["behind"] >= 60)]
    for name, pick in groups:
        x = [a for a in g if pick(a)]
        cells = []
        for limit in (4, 8):
            seen = [a for a in x if a["watched"] >= limit - 0.15 or (a["kick"] is not None and a["kick"] <= limit)
                    or (a["opp"] is not None and a["opp"] <= limit)]
            cells.append(share(sum(a["kick"] is not None and a["kick"] <= limit for a in seen), len(seen)))
        print(f"| {name} | {len(x)} | {cells[0]} | {cells[1]} | {share(sum(a['opp'] is not None and a['opp'] <= 8 for a in x), len(x))} |")


def rolling(data):
    """How fast a free ball really slows (nobody within 1 m, away from the lines), against the brain's model."""
    rows = []
    for match, _ in data:
        for i in range(3, len(match.t) - 8):
            if any(i - 3 < j <= i + 8 for j in match.jumps):
                continue
            b = match.ball[i - 3:i + 9]
            if (np.abs(b[:, 0]) > ap.HALF_WIDTH - 1.5).any() or (np.abs(b[:, 1]) > ap.HALF_LENGTH - 1.5).any():
                continue
            if np.linalg.norm(match.pos[i - 3:i + 9] - b[:, None, :], axis=2).min() < 1.0:
                continue
            s0 = float(np.linalg.norm(match.velocity(i - 3, i + 1)))
            s1 = float(np.linalg.norm(match.velocity(i + 4, i + 8)))
            rows.append((s0, (s0 - s1) / ((match.t[i + 4] + match.t[i + 8] - match.t[i - 3] - match.t[i + 1]) / 2)))
    a = np.array(rows)
    print("\n# a free ball's deceleration, m/s^2\n| speed m/s | samples | measured | brain's 0.29 + 0.345 v | 0.31 v |\n|---|---|---|---|---|")
    for low, high in ((0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0)):
        g = a[(a[:, 0] >= low) & (a[:, 0] < high)]
        v = float(np.median(g[:, 0]))
        print(f"| {low}-{high} | {len(g)} | {np.median(g[:, 1]):.2f} | {0.29 + 0.345 * v:.2f} | {0.31 * v:.2f} |")


def main(argv=None) -> int:
    a = argparse.ArgumentParser()
    a.add_argument("folder")
    a.add_argument("--show", type=int, default=0, help="print the timeline of this many touches")
    args = a.parse_args(argv)
    data, records, seen = load(args.folder)
    print(f"{len(data)} matches; {seen}")
    if args.show:
        logs = decisions_of(args.folder)
        for r in records[:args.show]:
            match = data[r["match"]][0]
            print(f"\n== {r['kind']} match {r['match']} t={match.t[r['i']]:.1f} player {r['p']} -> {r['ending']} {r['kick_after']} {r['other_after']}")
            for j in range(r["i"], min(r["i"] + 100, len(match.t)), 5):
                p = r["p"]
                row = said(logs[r["match"]][p], match.t[j])
                print(f"  +{match.t[j] - match.t[r['i']]:4.1f} ball {match.ball[j].round(1)} v {ball_speed(match, j):4.1f} me {match.pos[j, p].round(1)} "
                      f"yaw {np.degrees(match.yaw[j, p]):4.0f} st {match.state[j, p]} | {row[1]} '{row[2]}' -> {row[3]} | {doing(match, logs[r['match']], j, p, match.teams[p])}")
    else:
        report(records, len(data))
        extra(records)
        funnel(records)
        readiness(records)
        rolling(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
