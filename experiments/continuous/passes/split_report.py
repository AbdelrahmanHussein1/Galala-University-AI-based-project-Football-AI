"""
Pass completion of match arms, kick-off and open play apart (match_arms.py's report pools them), with 95% bootstrap
intervals over matches and the difference from the first arm, and the own-goal counts.

    .venv\\Scripts\\python.exe experiments\\continuous\\passes\\split_report.py base new      (arm_<name>_eval.json; a+b pools two)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import match_arms as ma  # noqa: E402

PASSES = {
    "kick-off": ("kickOffPassesCompleted", "kickOffPasses", lambda m: m["kickOffPassesCompleted"], lambda m: m["kickOffPasses"]),
    "open play": ("", "", lambda m: m["passesCompleted"] - m["kickOffPassesCompleted"], lambda m: m["passes"] - m["kickOffPasses"]),
    "all": ("", "", lambda m: m["passesCompleted"], lambda m: m["passes"]),
}
COUNTS = ("ownGoals", "kickOffOwnGoals", "kickOffPasses", "passes", "dropBalls", "falls", "shotsOnTarget", "whiteGoals", "redGoals")


def main(names: list) -> int:
    rng = np.random.default_rng(1)
    base = {}
    for name in names:
        matches = ma.load(name)
        print(f"\n{name}: {len(matches)} matches")
        for label, (_, _, top, bottom) in PASSES.items():
            n = np.array([top(m) for m in matches], float)
            d = np.array([bottom(m) for m in matches], float)
            samples = ma.resample(n, d, 20000, rng)
            low, high = np.nanpercentile(samples, [2.5, 97.5])
            line = f"  {label:10s} {int(n.sum())}/{int(d.sum())} = {n.sum() / d.sum():.3f} [{low:.3f}, {high:.3f}]"
            if label in base:
                value, other = base[label]
                a, b = np.nanpercentile(samples - other, [2.5, 97.5])
                line += f"   vs {names[0]}: {n.sum() / d.sum() - value:+.3f} [{a:+.3f}, {b:+.3f}]"
            else:
                base[label] = (n.sum() / d.sum(), samples)
            print(line)
        print("  totals " + ", ".join(f"{k} {sum(m[k] for m in matches)}" for k in COUNTS))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
