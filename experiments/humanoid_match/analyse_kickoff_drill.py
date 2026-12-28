"""Per-arm totals of a kick-off drill CSV (kickoff_drill.cs). usage: python analyse_kickoff_drill.py kickoff_drill_<label>.csv [...]"""
import csv
import sys


def rows(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r["seconds"] not in (None, "")]


COLUMNS = [("kicked", "kick started"), ("struck", "kicker touched"), ("passCompleted", "pass completed"), ("receiverTouched", "receiver touched"),
           ("teamKept", "team kept it 2 s"), ("control", "receiver control 2 s"), ("ownGoalThreat", "ball heading at own goal"),
           ("kickOffOwnGoal", "kick-off own goals"), ("ownGoal", "own goals"), ("conceded", "goals conceded"), ("scored", "goals scored"), ("falls", "falls"), ("placementFalls", "falls in the countdown")]

for path in sys.argv[1:]:
    data = rows(path)
    arms = {a: [r for r in data if r["arm"] == a] for a in ("off", "on")}
    print(path)
    print(f"{'':28}{'off':>14}{'on':>14}")
    print(f"{'kick-offs':28}{len(arms['off']):>14}{len(arms['on']):>14}")
    for key, name in COLUMNS:
        cells = []
        for a in ("off", "on"):
            n, total = sum(int(r[key]) for r in arms[a]), max(1, len(arms[a]))
            cells.append(f"{n} ({100 * n / total:.0f}%)")
        print(f"{name:28}{cells[0]:>14}{cells[1]:>14}")
    for who in ("receiver", "opponent", "none"):
        cells = [str(sum(r["firstOther"] == who for r in arms[a])) for a in ("off", "on")]
        print(f"{'first other touch ' + who:28}{cells[0]:>14}{cells[1]:>14}")
