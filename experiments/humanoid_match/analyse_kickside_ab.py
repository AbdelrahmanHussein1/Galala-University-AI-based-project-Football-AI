"""Per block and pooled numbers of run_kickside_ab.sh (ab_kickside_<off|on>_<block>_eval.json). usage: python analyse_kickside_ab.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ["goals", "ownGoals", "kickOffOwnGoals", "kickOffs", "kickOffPasses", "kickOffPassesCompleted", "passes", "passesCompleted",
        "shots", "shotsOnTarget", "kicks", "kicksTouched", "falls", "dropBalls"]
RATES = ["goalsPerMatch", "meanKickScore", "kickTouchRate", "fallsPerPlayerMinute", "longestWithoutTouch"]

reports = {}
for arm in ("off", "on"):
    for block in range(1, 10):
        path = HERE / f"ab_kickside_{arm}_{block}_eval.json"
        if path.exists():
            reports[arm, block] = json.loads(path.read_text(encoding="utf-8-sig"))

print(f"{'block':8}" + "".join(f"{k[:11]:>12}" for k in KEYS + RATES) + "  gates")
for (arm, block), r in sorted(reports.items(), key=lambda x: (x[0][1], x[0][0])):
    print(f"{arm + ' ' + str(block):8}" + "".join(f"{r[k]:>12}" for k in KEYS) + "".join(f"{r[k]:>12.2f}" for k in RATES) + f"  {'pass' if r['passed'] else 'FAIL'}")
for arm in ("off", "on"):
    rs = [r for (a, _), r in reports.items() if a == arm]
    if not rs:
        continue
    print(f"{arm + ' all':8}" + "".join(f"{sum(r[k] for r in rs):>12}" for k in KEYS) + "".join(f"{sum(r[k] for r in rs) / len(rs):>12.2f}" for k in RATES))
