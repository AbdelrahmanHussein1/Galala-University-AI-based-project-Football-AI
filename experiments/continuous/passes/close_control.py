"""
What a close-control skill (trap or soft touch from standing) would have to handle, read from recorded matches: the same
first touches as after_touch.py. For each, how the ball arrives (speed, side, where it is), how it leaves, how far it
runs and where the player is relative to it 1, 2 and 4 s later. Medians with the 10th and 90th percentiles.

    .venv\\Scripts\\python.exe experiments\\continuous\\passes\\close_control.py <folder of recordings>

Recordings are 10 Hz and touches are inferred from the ball's path, so a speed is a mean over 0.3 s (before) or 0.4 s
(after) and the distance to the ball at a touch is good to about 0.2 m. Angles are against the player's heading: 0 ahead,
180 behind.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import after_touch as at  # noqa: E402
import analyse_passes as ap  # noqa: E402

LATER = (1, 2, 4)


def angle(a, b) -> float:
    """Unsigned degrees between two vectors."""
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9), -1, 1))))


def measure(match, touched, r) -> dict:
    i, p = r["i"], r["p"]
    heading = ap.direction(match.yaw[i, p])
    out = {"kind": r["kind"], "ball_at": float(np.linalg.norm(match.ball[i] - match.pos[i, p])),
           "ball_bearing": angle(match.ball[i] - match.pos[i, p], heading)}
    a = max(i - 3, 0)
    if a < i and not any(a < j <= i for j in match.jumps):
        coming = match.velocity(a, i)
        walking = (match.pos[i, p] - match.pos[a, p]) / (match.t[i] - match.t[a])
        out["speed_in"] = float(np.linalg.norm(coming))
        out["player_speed"] = float(np.linalg.norm(walking))
        out["closing"] = float(np.linalg.norm(coming - walking))
        if out["speed_in"] >= at.STILL:                   # a still ball comes from nowhere
            out["from"] = angle(-coming, heading)
            # cross of heading and where it comes from, in (x, z): positive is the player's right (yaw turns z toward x)
            out["right"] = bool(heading[1] * -coming[0] - heading[0] * -coming[1] > 0)
    b = min(match.index(match.t[i] + 0.4), len(match.t) - 1)
    if b > i and not any(i < j <= b for j in match.jumps):
        out["speed_out"] = float(np.linalg.norm(match.ball[b] - match.ball[i]) / (match.t[b] - match.t[i]))
        out["out_angle"] = angle(match.ball[b] - match.ball[i], heading)

    # how far the ball runs: to the next touch by anyone, or until it is slow enough to kick, whichever comes first
    stop = next((j for j in match.jumps if j > i), len(match.t) - 1)
    end = min(stop, match.index(match.t[i] + at.FOLLOW), len(match.t) - 1)
    next_touch = next((j for j, q in touched if i < j <= end and (q != p or match.t[j] - match.t[i] > 0.6)), None)
    still = next((j for j in range(i + 2, end + 1) if at.ball_speed(match, j) < at.STILL), None)
    ends = [x for x in (next_touch, still) if x is not None]
    if ends:
        out["run"] = float(np.linalg.norm(match.ball[min(ends)] - match.ball[i]))
        out["ran_to"] = "next touch" if next_touch is not None and min(ends) == next_touch else "stopped"
    for s in LATER:
        j = match.index(match.t[i] + s)
        if j >= stop or match.t[j] - match.t[i] < s - 0.2:
            continue
        away = match.ball[j] - match.pos[j, p]
        out[f"away{s}"] = float(np.linalg.norm(away))
        out[f"bearing{s}"] = angle(away, ap.direction(match.yaw[j, p]))
    return out


ROWS = [("ball speed arriving, m/s", "speed_in"), ("ball speed against the player's, m/s", "closing"),
        ("player speed at the touch, m/s", "player_speed"), ("side it comes from, deg off the heading", "from"),
        ("ball from the player's hips at the touch, m", "ball_at"), ("ball bearing at the touch, deg", "ball_bearing"),
        ("ball speed leaving, m/s", "speed_out"), ("direction leaving, deg off the heading", "out_angle"),
        ("how far it runs (to next touch or kickable), m", "run")] \
    + [(f"ball from the player {s} s later, m", f"away{s}") for s in LATER] \
    + [(f"ball bearing {s} s later, deg", f"bearing{s}") for s in LATER]


def main(argv=None) -> int:
    folder = (argv or sys.argv[1:])[0]
    data, records, _ = at.load(folder)
    touches = [ap.dedupe(ap.touches(match), match) for match, _ in data]
    found = [measure(data[r["match"]][0], touches[r["match"]], r) for r in records]
    groups = [("all", found)] + [(k, [f for f in found if f["kind"] == k]) for k in at.KINDS]
    print(f"{len(data)} matches; median [10th, 90th percentile] (number of touches)\n")
    print("| | " + " | ".join(f"{name} ({len(rows)})" for name, rows in groups) + " |")
    print("|---" * (len(groups) + 1) + "|")
    for label, key in ROWS:
        cells = []
        for _, rows in groups:
            values = [f[key] for f in rows if key in f]
            if len(values) < 10:
                cells.append(f"- (n {len(values)})")
                continue
            low, mid, high = np.percentile(values, [10, 50, 90])
            cells.append(f"{mid:.2f} [{low:.2f}, {high:.2f}] (n {len(values)})" if high < 20
                         else f"{mid:.0f} [{low:.0f}, {high:.0f}] (n {len(values)})")
        print(f"| {label} | " + " | ".join(cells) + " |")
    print()
    for name, rows in groups:
        sides = [f for f in rows if "from" in f]
        if sides:
            n = len(sides)
            front = sum(f["from"] <= 45 for f in sides)
            behind = sum(f["from"] >= 135 for f in sides)
            right = sum(f["right"] for f in sides if 45 < f["from"] < 135)
            left = n - front - behind - right
            print(f"{name}: moving ball comes from ahead {front / n:.0%}, the right {right / n:.0%}, the left {left / n:.0%}, "
                  f"behind {behind / n:.0%} (n {n}); ball still or nearly at the touch {1 - n / max(1, sum('speed_in' in f for f in rows)):.0%}")
        ran = [f for f in rows if "ran_to" in f]
        if ran:
            print(f"{name}: the run ends at the next touch in {sum(f['ran_to'] == 'next touch' for f in ran) / len(ran):.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
