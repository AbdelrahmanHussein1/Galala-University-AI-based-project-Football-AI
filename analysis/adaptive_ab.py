"""The adaptive tactics' A/B: the adaptive team's goal difference per match, pooled over both arms.

Usage:
    .venv\\Scripts\\python.exe analysis\\adaptive_ab.py [folder]

Reads <folder>/ab_adapt_white_<block>_eval.json and ab_adapt_red_<block>_eval.json (default folder: experiments/humanoid_match), written by
experiments/humanoid_match/run_adaptive_ab.sh (HumanoidMatchEvaluation.Report). In the "white" arm WHITE (Team.Blue) is adaptive, in the
"red" arm RED (Team.Orange); the other team plays the default brain. Per match, the adaptive team's goal difference is its goals minus its
opponent's (perMatch whiteGoals / redGoals). Prints the mean over all matches of both arms (so a side bias cancels) with a 95% bootstrap
interval over matches (10000 resamples, fixed seed), the same per arm, and the seconds the adaptive team spent in each style.
"""
import glob
import json
import os
import random
import re
import sys

STYLES = ("Support", "Cautious", "Press")
RESAMPLES = 10000
SEED = 20260101


def load(folder):
    """{arm: [(block, [match, ...]), ...]} for every ab_adapt_<arm>_<block>_eval.json in the folder."""
    arms = {"white": [], "red": []}
    for path in sorted(glob.glob(os.path.join(folder, "ab_adapt_*_eval.json"))):
        m = re.match(r"ab_adapt_(white|red)_(\d+)_eval\.json$", os.path.basename(path))
        if not m:
            continue
        with open(path, encoding="utf-8") as f:
            report = json.load(f)
        arms[m.group(1)].append((int(m.group(2)), report.get("perMatch", [])))
    return arms


def difference(match, arm):
    ours, theirs = (match["whiteGoals"], match["redGoals"]) if arm == "white" else (match["redGoals"], match["whiteGoals"])
    return ours - theirs


def styles_of(match, arm):
    seconds = match.get("whiteStyleSeconds" if arm == "white" else "redStyleSeconds") or []
    return list(seconds) + [0.0] * (len(STYLES) - len(seconds))


def bootstrap(values, rng):
    """The mean and its 95% percentile interval over resampled matches."""
    n = len(values)
    mean = sum(values) / n
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(RESAMPLES))
    return mean, means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def line(label, values, rng):
    if not values:
        return f"{label}: no matches"
    mean, low, high = bootstrap(values, rng)
    return f"{label}: {len(values)} matches, adaptive team's goal difference per match {mean:+.2f} [{low:+.2f}, {high:+.2f}]"


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "experiments", "humanoid_match")
    arms = load(folder)
    rng = random.Random(SEED)
    pooled, seconds = [], [0.0] * len(STYLES)
    for arm in ("white", "red"):
        values = [difference(m, arm) for _, matches in arms[arm] for m in matches]
        blocks = ", ".join(str(b) for b, _ in arms[arm])
        print(line(f"{arm} arm (blocks {blocks or '-'})", values, rng))
        pooled += values
        for _, matches in arms[arm]:
            for m in matches:
                for i, s in enumerate(styles_of(m, arm)):
                    seconds[i] += s
    if not pooled:
        print("No ab_adapt_*_eval.json found in", folder)
        return
    print(line("both arms", pooled, rng))
    wins, draws = sum(d > 0 for d in pooled), sum(d == 0 for d in pooled)
    print(f"matches won {wins}, drawn {draws}, lost {len(pooled) - wins - draws} (goal difference summed {sum(pooled):+d})")
    total = sum(seconds)
    if total > 0:
        print("adaptive team's seconds per style: " + ", ".join(f"{name} {s:.0f} ({100 * s / total:.0f}%)" for name, s in zip(STYLES, seconds)))
    else:
        print("no style seconds in the reports (adaptive tactics were off)")


if __name__ == "__main__":
    main()
