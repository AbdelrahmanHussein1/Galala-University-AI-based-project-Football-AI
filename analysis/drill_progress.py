"""Drill success over training, from a training-journal session.

Usage:
    .venv\\Scripts\\python.exe analysis\\drill_progress.py [session folder] [--block N]

With no folder, uses the newest folder in training_logs/. Prints, per block of N drill episodes (default 2000):
the success rate, Blue 1's kicks on the ball per episode, and own goals.
Success follows DrillController: Approach ends with DrillSuccess; Shoot ends with the learner's team winning.
"""
import argparse
import json
from pathlib import Path


def success(match):
    if match.get("drill") == "Approach":
        return match["reason"] == "DrillSuccess"
    return match["reason"] == "ScoreLimit" and match["winner"] == "Blue"


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?", help="training_logs/<session> folder")
    ap.add_argument("--block", type=int, default=2000)
    args = ap.parse_args()

    folder = Path(args.session) if args.session else max(
        (p for p in (root / "training_logs").iterdir() if (p / "events.jsonl").exists()),
        key=lambda p: p.name)
    matches = []
    with open(folder / "events.jsonl", encoding="utf-8") as f:
        for line in f:
            if '"type":"match"' in line:
                m = json.loads(line)
                if m.get("drill") in ("Approach", "Shoot"):
                    matches.append(m)

    print(f"{folder.name}: {len(matches)} drill episodes")
    for i in range(0, len(matches), args.block):
        c = matches[i:i + args.block]
        rate = sum(success(m) for m in c) / len(c)
        kicks = sum(m["stats"]["kicks"][0] for m in c) / len(c)
        own = sum(m["stats"]["ownGoals"][0] for m in c)
        print(f"  episodes {i:6d}-{i + len(c):6d}: success {rate:6.1%}   kicks/episode {kicks:5.2f}   own goals {own}")


if __name__ == "__main__":
    main()
