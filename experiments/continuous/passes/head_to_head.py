"""
One team with a change against the other without it, the same scenario seeds played both ways round (adopt_check.md,
"Timed receive"). Reads two arms of play_matches.py: the change on white, and the change on red. Statistics over scenario
pairs (the two matches of one seed), 95% bootstrap intervals.

    .venv\\Scripts\\python.exe experiments\\continuous\\passes\\head_to_head.py <arm with it on white> <arm with it on red>
    .venv\\Scripts\\python.exe experiments\\continuous\\passes\\head_to_head.py --sides <arm with it on neither>
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import match_arms as ma  # noqa: E402

# name: (numerator, denominator or None for a count per match), from one team's counts (HumanoidMatchStats.white / red)
MEASURES = {
    "goals": ("goals", None),
    "own goals": ("ownGoals", None),
    "kick-off own goals": ("kickOffOwnGoals", None),
    "kick-off pass completion": ("kickOffPassesCompleted", "kickOffPasses"),
    "kick-off passes": ("kickOffPasses", None),
    "pass completion": ("passesCompleted", "passes"),
    "passes": ("passes", None),
    "shots": ("shots", None),
    "shots on target": ("shotsOnTarget", None),
    "carries": ("carries", None),
    "kicks": ("kicks", None),
    "kick score": ("kickScoreSum", "kicksTouched"),
    "falls/player-min": ("falls", "playerMinutes"),
    # first touches and movement (MatchEvalPlayer6 on; rows left out for older reports)
    "first touches": ("firstTouches", None),
    "own kick within 8 s of a first touch": ("firstTouchKicks", "firstTouches"),
    "next touch own": ("firstTouchKept", "firstTouches"),
    "shot on target or goal for, within 20 s": ("firstTouchOnFor", "firstTouches"),
    "opponents' shot on target or goal, within 20 s": ("firstTouchOnAgainst", "firstTouches"),
    "metres walked a kick": ("walked", "kicks"),
    "circling a still ball, s": ("circling", None),
    "team mates within 1.5 m, s": ("together", None),
    "team mates sent to one spot, s": ("sameTarget", None),
}


def keyed(matches: list) -> dict:
    """(seed, which match of that seed) -> match."""
    seen, out = defaultdict(int), {}
    for m in matches:
        out[m["scenarioSeed"], seen[m["scenarioSeed"]]] = m
        seen[m["scenarioSeed"]] += 1
    return out


def interval(values, rng, statistic=lambda x: x.mean(0), draws=20000):
    picks = rng.integers(0, len(values), (draws, len(values)))
    boot = np.array([statistic(values[p]) for p in picks])
    return np.percentile(boot, [2.5, 97.5], axis=0)


def sides(name: str) -> None:
    """The test's own check: with the change on neither team, is white as good as red?"""
    matches = ma.load(name)
    rng = np.random.default_rng(1)
    d = np.array([m["white"]["goals"] - m["red"]["goals"] for m in matches], float)
    low, high = interval(d, rng)
    won = [int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())]
    print(f"{name}: {len(matches)} matches, white - red goals per match {d.mean():+.3f} [{low:+.3f}, {high:+.3f}]; "
          f"white won/drew/lost {won[0]}/{won[1]}/{won[2]}")
    for label, (top, bottom) in MEASURES.items():
        if top not in matches[0]["white"]:
            continue
        values = []
        for side in ("white", "red"):
            n = sum(m[side][top] for m in matches)
            values.append(n / max(1e-9, sum(m[side][bottom] for m in matches)) if bottom else n / len(matches))
        print(f"  {label:26s} white {values[0]:.3f}  red {values[1]:.3f}")


def compare(on_white: str, on_red: str) -> None:
    rng = np.random.default_rng(1)
    first, second = keyed(ma.load(on_white)), keyed(ma.load(on_red))
    keys = sorted(set(first) & set(second))
    if len(keys) != len(first) or len(keys) != len(second):
        print(f"WARNING: {len(first)} and {len(second)} matches, {len(keys)} pairs")
    # per pair: [(with the change, without)] for its two matches
    pairs = [((first[k]["white"], first[k]["red"]), (second[k]["red"], second[k]["white"])) for k in keys]

    d = np.array([np.mean([a["goals"] - b["goals"] for a, b in p]) for p in pairs])
    low, high = interval(d, rng)
    every = np.array([a["goals"] - b["goals"] for p in pairs for a, b in p])
    print(f"{len(keys)} scenario pairs, {len(every)} matches: the team with the change")
    print(f"  goal difference per match {d.mean():+.3f} [{low:+.3f}, {high:+.3f}]")
    print(f"  won/drew/lost {(every > 0).sum()}/{(every == 0).sum()}/{(every < 0).sum()}")
    for label, run, index in (("on white", first, "white"), ("on red", second, "red")):
        other = "red" if index == "white" else "white"
        v = np.array([run[k][index]["goals"] - run[k][other]["goals"] for k in keys], float)
        print(f"  with it {label}: goal difference {v.mean():+.3f}, won/drew/lost {(v > 0).sum()}/{(v == 0).sum()}/{(v < 0).sum()}")

    print("\n| per team, over all matches | with | without | difference [95%, over pairs] |\n|---|---|---|---|")
    for label, (top, bottom) in MEASURES.items():
        if top not in pairs[0][0][0]:
            continue
        # per pair: numerator and denominator, with and without
        t = np.array([[sum(x[i][top] for x in p) for i in (0, 1)] for p in pairs], float)
        b = np.array([[sum(x[i][bottom] for x in p) for i in (0, 1)] for p in pairs], float) if bottom else np.full_like(t, 2.0)

        def diff(rows):
            sums = rows.sum(0)
            return sums[0] / max(sums[2], 1e-9) - sums[1] / max(sums[3], 1e-9)

        table = np.concatenate([t, b], axis=1)
        low, high = interval(table, rng, diff)
        value = [t[:, i].sum() / max(b[:, i].sum(), 1e-9) for i in (0, 1)]
        clear = "  *" if low > 0 or high < 0 else ""
        count = f" ({int(t[:, 0].sum())} / {int(t[:, 1].sum())})" if label in ("own goals", "kick-off own goals", "goals") else ""
        print(f"| {label} | {value[0]:.3f} | {value[1]:.3f} | {value[0] - value[1]:+.3f} [{low:+.3f}, {high:+.3f}]{clear}{count} |")

    for name in (on_white, on_red):
        print(f"\ngates, {name} (20-match blocks)\n{ma.gates(ma.load(name))}")


if __name__ == "__main__":
    if sys.argv[1] == "--sides":
        sides(sys.argv[2])
    else:
        compare(sys.argv[1], sys.argv[2])
