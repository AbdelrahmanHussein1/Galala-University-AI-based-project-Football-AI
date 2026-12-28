"""
Why do passes fail? Reads recordings made by record_passes.py (ball and player paths at 10 Hz, what each kicker was asked)
and classifies every pass, kick-off and open play apart, then compares the ball's real roll and the receiver's real walk
with what MatchDecisions.ReceivePoint assumes (the ball at v t / (1 + 0.25 t), the receiver 1.5 m/s at once).

    .venv\\Scripts\\python.exe experiments\\continuous\\passes\\pass_diagnosis.py <folder of recordings> [--json out.json]

A pass is completed when the next other player to touch the ball is the passer's teammate (the game's rule; touches are
inferred from the paths as analyse_passes.py does, and the totals are checked against the game's own counts).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyse_passes as ap  # noqa: E402

REACH = 0.45          # m hips to the ball's line: nearer than this the legs are on the line
MARGIN = 0.15         # s within which ball and receiver count as arriving together
WALK = 1.41           # m/s measured walking pace
SLACK = 0.6           # ScriptedFootballBrain.ReceiveSlack


def is_pass(kick):
    """The recording has no pass flag: told by the asked speed. A pass asks PassSpeed(distance), a short pass 1.2 times it;
    shots ask 7 (the scene's shotSpeed), the outlet carry 6.7 and the escape carry PassSpeed(4) over at most 4 m."""
    speed, distance = kick["asked"], kick["distance"]
    if speed >= 9.999 or abs(speed - 7.0) < 0.0005 or abs(speed - 6.7) < 0.005 or (abs(speed - 6.4) < 0.005 and distance <= 4.01):
        return False
    return abs(speed - ap.pass_speed(distance)) < 0.02 or abs(speed - min(10.0, 1.2 * ap.pass_speed(distance))) < 0.02


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def receive_point(player, ball, velocity, slack=SLACK):
    """MatchDecisions.ReceivePoint, without the clamp to the field (kick passes end well inside it)."""
    best, best_gap, when = ball, math.inf, 0.0
    for step in range(1, 21):
        t = step * 0.1
        point = ball + velocity * t / (1 + 0.25 * t)
        gap = np.linalg.norm(point - player) - 1.5 * t - slack
        if gap <= 0:
            return point, t, True
        if gap < best_gap:
            best, best_gap, when = point, gap, t
    return best, when, False


def describe_pass(match, kick, events):
    """One pass: its outcome and the geometry of ball and receiver."""
    p, team = kick["player"], kick["team"]
    mate = next(x for x in range(4) if x != p and match.teams[x] == team)
    out = dict(kickoff=kick["kickoff"], asked=kick["asked"], distance=kick["distance"], mate=mate,
               receiver_down_at_kick=False, side=0)
    if not kick["touched"] or kick["contact"] is None:
        out["outcome"] = "missed"
        return out
    c = kick["contact"]
    i_end, kind, q = ap.after(match, kick, events)
    out["outcome"] = "completed" if kind == "touch" and q == mate else "failed"
    out["ended"] = kind if kind != "touch" else ("teammate" if q == mate else "opponent" if match.teams[q] != team else "passer")
    t = match.t - match.t[c]

    # the ball's line: from where it was struck along the way it went in the first 0.4 s (or the measured velocity)
    ball0 = match.ball[c]
    j = min(c + 4, max(i_end, c + 1), len(match.t) - 1)
    step = match.ball[j] - ball0
    if np.linalg.norm(step) < 0.3 and kick["measured"]:
        step = kick["velocity"]
    d = step / max(np.linalg.norm(step), 1e-9)
    aim = ap.direction(kick["aim"])
    error = math.atan2(cross(d, aim), float(np.dot(d, aim)))
    out["angle_error"] = math.degrees(abs(error))
    out["lateral_miss"] = abs(kick["distance"] * math.sin(error))
    out["speed_ratio"] = kick["achieved"] / kick["asked"] if kick["measured"] else 0.0

    r = match.pos[:, mate]
    out["r0"] = r[c]
    out["ball0"] = ball0
    out["facing0"] = match.yaw[c, mate]
    out["speed0"] = float(np.linalg.norm(r[c] - r[max(c - 3, 0)]) / max(match.t[c] - match.t[max(c - 3, 0)], 0.1))
    out["off_line0"] = float(abs(cross(d, r[c] - ball0)))
    out["receiver_down_at_kick"] = bool(match.state[c, mate] == 1)

    # how long the ball ran free: to the next touch, reset or 4 s
    last = min(i_end if kind == "touch" or kind == "reset" or kind == "goal" else len(t) - 1, c + 40)
    last = min(last, len(match.t) - 1)
    frames = range(c, max(last, min(c + 1, len(match.t) - 1)) + 1)
    sb = np.array([float(np.dot(match.ball[i] - ball0, d)) for i in frames])
    sr = np.array([float(np.dot(r[i] - ball0, d)) for i in frames])
    lr = np.array([float(cross(d, r[i] - ball0)) for i in frames])
    tt = np.array([t[i] for i in frames])
    out["fell"] = bool((match.state[c:max(last, c + 1) + 1, mate] == 1).any())
    out["min_gap"] = float(min(np.linalg.norm(match.ball[i] - r[i]) for i in frames))
    out["free_seconds"] = float(tt[-1])
    out["ball_path"] = list(zip(tt.tolist(), [float(np.linalg.norm(match.ball[i] - ball0)) for i in frames]))
    out["receiver_path"] = [(float(t[i]), (r[i] - r[c]).tolist()) for i in range(c, min(c + 31, len(t)))
                            if i <= max(last, c + 1) and match.state[i, mate] != 1]
    out["receiver_pos"] = [r[min(c + k, len(t) - 1)].tolist() for k in range(0, 31)]
    out["ball_pos"] = [match.ball[min(c + k, len(t) - 1)].tolist() for k in range(0, 31)]
    out["times"] = [float(t[min(c + k, len(t) - 1)]) for k in range(0, 31)]
    out["free_frames"] = int(max(last, c + 1) - c)

    def ball_time(s):
        """When the free ball reached s metres along its line (None: it never did)."""
        for k in range(1, len(sb)):
            if sb[k] >= s:
                f = (s - sb[k - 1]) / max(sb[k] - sb[k - 1], 1e-9)
                return tt[k - 1] + f * (tt[k] - tt[k - 1])
        return None

    def at(series, time):
        return float(np.interp(time, tt, series))

    on = np.nonzero(np.abs(lr) <= REACH)[0]
    crossed = np.nonzero(lr[0] * lr <= 0)[0]
    reach_at = None
    if len(on):
        reach_at = int(on[0])
    elif len(crossed):
        reach_at = int(crossed[0])
    # where along its line the ball was when it ended, and whether it had got to the receiver by then
    passed = bool(sb[-1] >= sr[-1] - 0.3) or bool((sb >= sr - 0.1).any())
    if out["outcome"] == "completed":
        out["cause"] = "completed"
    elif out["fell"]:
        out["cause"] = "receiver fell"
    elif out["ended"] == "opponent" and not passed:
        out["cause"] = "opponent got to it before it reached the receiver"
    elif out["ended"] in ("reset", "goal") and not passed:
        out["cause"] = "ball out / goal before it reached the receiver"
    elif out["lateral_miss"] > 0.8:
        out["cause"] = "off line by more than 0.8 m at the target"
    elif not passed and sb.max() < kick["distance"] - 0.8:
        out["cause"] = "too short (stopped before the receiver)"
    elif reach_at is not None and ball_time(sr[reach_at]) is not None:
        t_r = float(tt[reach_at])
        t_b = ball_time(sr[reach_at])
        out["delta"] = t_r - t_b                          # > 0: the receiver got to the line after the ball had gone by
        if out["delta"] > MARGIN:
            out["cause"] = "receiver late"
        elif out["delta"] < -MARGIN and abs(at(lr, t_b)) > REACH:
            out["cause"] = "receiver early, walked past"
        else:
            out["cause"] = "ball at the receiver, not touched"
    else:
        passes = next((k for k in range(len(sb)) if sb[k] >= sr[k]), None)
        if passes is None:
            out["cause"] = "too short (stopped before the receiver)"
        else:
            out["cause"] = "receiver late"
            out["delta"] = float((abs(lr[passes]) - REACH) / WALK)
            out["never_reached_line"] = True

    # what ReceivePoint assumed at the brain's first look after the kick (about 0.2 s later)
    k = min(c + 1, len(t) - 2)
    v = match.velocity(k, k + 1)
    if np.linalg.norm(v) > 0.2:
        point, when, ok = receive_point(r[k], match.ball[k], v)
        out["model"] = dict(point=point.tolist(), t=when, ok=ok, from_=r[k].tolist(), ball=match.ball[k].tolist(),
                            v=float(np.linalg.norm(v)), turn=math.degrees(abs(ap.wrap(ap.angle_of(point - r[k]) - match.yaw[k, mate]))),
                            need=float(max(0.0, np.linalg.norm(point - r[k]) - SLACK)))
        i = int(np.searchsorted(match.t, match.t[k] + when - 0.05))
        if ok and i <= min(i_end, len(t) - 1):
            out["model"]["ball_error"] = float(np.linalg.norm(match.ball[i] - point))
            out["model"]["receiver_gap"] = float(np.linalg.norm(match.pos[i, mate] - point))
    return out


def load(folder):
    data, seen = ap.read(folder)
    ap.DECELERATION, _, _ = ap.fit_rolling(data)
    passes, game = [], Counter()
    for match, kicks in data:
        events = ap.dedupe(ap.touches(match), match)
        for key in ("kickOffPasses", "kickOffPassesCompleted", "passes", "passesCompleted"):
            game[key] += match.stats[key]
        for kick in kicks:
            kick["pass_"] = is_pass(kick)
            if kick["pass_"]:
                passes.append(describe_pass(match, kick, events))
    return data, passes, game, seen


def quant(values, unit=""):
    if not len(values):
        return "-"
    q = np.percentile(values, [10, 25, 50, 75, 90])
    return " / ".join(f"{x:.2f}" for x in q) + unit + f"  (n {len(values)})"


def table(name, passes):
    n = len(passes)
    done = sum(p["outcome"] == "completed" for p in passes)
    print(f"\n## {name}: {n} passes, {done} completed ({done / max(n, 1):.3f})")
    causes = Counter(p.get("cause", "ball missed by the kicker") for p in passes if p["outcome"] != "completed")
    failed = n - done
    print(f"| cause of failure | count | share of {failed} failures |\n|---|---|---|")
    for cause, count in causes.most_common():
        print(f"| {cause} | {count} | {count / max(failed, 1):.0%} |")
    failed_ = [p for p in passes if p["outcome"] != "completed" and "angle_error" in p]
    late = [p["delta"] for p in failed_ if p.get("cause") == "receiver late"]
    early = [-p["delta"] for p in failed_ if p.get("cause") == "receiver early, walked past"]
    print(f"receiver late by, s (10/25/50/75/90%): {quant(late)}; of these never reached the line: "
          f"{sum(p.get('never_reached_line', False) for p in failed_ if p.get('cause') == 'receiver late')}")
    print(f"receiver early by, s: {quant(early)}")
    measured = [p for p in passes if "angle_error" in p]
    for label, group in (("completed", [p for p in measured if p["outcome"] == "completed"]), ("failed", failed_)):
        print(f"[{label}] lateral miss at the target, m: {quant([p['lateral_miss'] for p in group])}")
        print(f"[{label}] speed achieved / asked:      {quant([p['speed_ratio'] for p in group if p['speed_ratio']])}")
        print(f"[{label}] receiver's speed at the kick, m/s: {quant([p['speed0'] for p in group])}")
        print(f"[{label}] receiver's distance from the ball's line at the kick, m: {quant([p['off_line0'] for p in group])}")
        print(f"[{label}] receiver facing to line at kick, hips-ball min gap, m: {quant([p['min_gap'] for p in group])}")


def assumptions(passes):
    measured = [p for p in passes if "model" in p]
    print("\n## the ball: metres travelled after t seconds, free passes (real / model v t/(1+0.25 t))")
    for t in (0.3, 0.5, 0.8, 1.0, 1.3, 1.6, 2.0):
        ratio, real = [], []
        for p in measured:
            times = [a for a, _ in p["ball_path"]]
            if times[-1] < t:
                continue
            s = float(np.interp(t, times, [b for _, b in p["ball_path"]]))
            v = p["asked"] * p["speed_ratio"] if p["speed_ratio"] else p["model"]["v"]
            real.append(s)
            ratio.append(s / (v * t / (1 + 0.25 * t)))
        print(f"  t={t}: ratio {quant(ratio)}")
    print("\n## the receiver at the moment the model says it arrives")
    ok = [p for p in measured if "receiver_gap" in p["model"]]
    print(f"  model's arrival time, s: {quant([p['model']['t'] for p in ok])}")
    print(f"  metres the model asked it to walk: {quant([p['model']['need'] for p in ok])}")
    print(f"  turn asked, degrees: {quant([p['model']['turn'] for p in ok])}")
    print(f"  receiver's distance from the point then, m: {quant([p['model']['receiver_gap'] for p in ok])} (stop radius 0.55)")
    print(f"  ball's distance from the point then, m: {quant([p['model']['ball_error'] for p in ok])}")


def main(argv=None) -> int:
    a = argparse.ArgumentParser()
    a.add_argument("folder")
    a.add_argument("--json")
    args = a.parse_args(argv)
    data, passes, game, seen = load(args.folder)
    mine = Counter()
    for p in passes:
        key = "kickOff" if p["kickoff"] else "open"
        mine[key] += 1
        mine[key + "Done"] += p["outcome"] == "completed"
    print(f"matches {len(data)}; {seen}")
    print(f"game:  kick-off {game['kickOffPassesCompleted']}/{game['kickOffPasses']}, all passes {game['passesCompleted']}/{game['passes']}")
    print(f"here:  kick-off {mine['kickOffDone']}/{mine['kickOff']}, all passes {mine['kickOffDone'] + mine['openDone']}/{len(passes)}")
    print(f"rolling deceleration a = {ap.DECELERATION[0]:.2f} + {ap.DECELERATION[1]:.3f} v")
    table("kick-off passes", [p for p in passes if p["kickoff"]])
    table("open play passes", [p for p in passes if not p["kickoff"]])
    print("\n# kick-off")
    assumptions([p for p in passes if p["kickoff"]])
    print("\n# open play")
    assumptions([p for p in passes if not p["kickoff"]])
    if args.json:
        Path(args.json).write_text(json.dumps([{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in p.items()} for p in passes]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
