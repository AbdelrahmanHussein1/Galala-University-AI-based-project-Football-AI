"""Build a self-contained HTML report for one training-journal session.

The game writes the journal to training_logs/<session>/ (session.json, events.jsonl, milestones.json).
This script adds the trainer's own curves (TensorBoard), checkpoints and configuration from
results/<run-id>/, and writes training_logs/<session>/report.html. The report opens offline.

Usage (from the project root, with the project's virtual environment):
    .venv\\Scripts\\python.exe analysis\\export_journal.py                     # latest session, run found by time
    .venv\\Scripts\\python.exe analysis\\export_journal.py --session training_logs\\20261123-164023_training --run results\\my_run
    .venv\\Scripts\\python.exe analysis\\export_journal.py --no-trainer        # journal only
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = os.path.join(ROOT, "analysis", "journal_report_template.html")
PLACEHOLDER = "/*__JOURNAL_DATA__*/null"
MAX_POINTS = 400            # per trainer curve, keeps the report small
MAX_MATCHES = 20000         # match records embedded in the report
MATCH_WINDOW_SECONDS = 15 * 60


def parse_utc(text: str | None) -> dt.datetime | None:
    """Parse the journal's .NET round-trip timestamps (7 fractional digits, trailing Z)."""
    if not text:
        return None
    text = text.strip().replace("Z", "+00:00")
    if "." in text:
        head, rest = text.split(".", 1)
        frac, tz = (rest[:-6], rest[-6:]) if rest[-6] in "+-" else (rest, "")
        text = head + "." + frac[:6].ljust(6, "0") + tz
    try:
        value = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    return value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)


def latest_session(logs_dir: str) -> str:
    sessions = sorted(d for d in glob.glob(os.path.join(logs_dir, "*")) if os.path.isfile(os.path.join(d, "session.json")))
    if not sessions:
        sys.exit(f"No journal sessions found in {logs_dir}. Train with the Pitch scene open first.")
    return sessions[-1]


def read_journal(session_dir: str) -> dict:
    with open(os.path.join(session_dir, "session.json"), encoding="utf-8") as f:
        session = json.load(f)
    milestones, matches, snapshots, bad = [], [], [], 0
    events_path = os.path.join(session_dir, "events.jsonl")
    if os.path.exists(events_path):
        with open(events_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1   # a line cut short by a crash; everything before it is intact
                    continue
                kind = record.get("type")
                if kind == "milestone":
                    milestones.append(record)
                elif kind == "match":
                    matches.append(record)
                elif kind == "snapshot":
                    snapshots.append(record)
    return {"session": session, "milestones": milestones, "matches": matches, "snapshots": snapshots, "badLines": bad}


def run_times(run_dir: str) -> tuple[float | None, float | None]:
    try:
        with open(os.path.join(run_dir, "run_logs", "timers.json"), encoding="utf-8") as f:
            meta = json.load(f).get("metadata", {})
        start = float(meta["start_time_seconds"]) if "start_time_seconds" in meta else None
        end = float(meta["end_time_seconds"]) if "end_time_seconds" in meta else None
        return start, end
    except (OSError, ValueError, json.JSONDecodeError):
        return None, None


def find_run(results_dir: str, session: dict) -> str | None:
    """The run whose time span overlaps the session, or the closest start within 15 minutes."""
    started = parse_utc(session.get("startedUtc"))
    if started is None:
        return None
    s0 = started.timestamp()
    s1 = s0 + float(session.get("realSeconds") or 0)
    best, best_gap = None, None
    for run_dir in glob.glob(os.path.join(results_dir, "*")):
        start, end = run_times(run_dir)
        if start is None:
            continue
        end = end or start
        gap = 0.0 if (start <= s1 and end >= s0) else min(abs(start - s0), abs(end - s1))
        if gap <= MATCH_WINDOW_SECONDS and (best_gap is None or gap < best_gap):
            best, best_gap = run_dir, gap
    return best


def downsample(points: list[list[float]], limit: int = MAX_POINTS) -> list[list[float]]:
    if len(points) <= limit:
        return points
    stride = len(points) / float(limit - 1)
    picked = [points[int(i * stride)] for i in range(limit - 1)]
    picked.append(points[-1])
    return picked


def read_trainer(run_dir: str) -> dict:
    trainer = {"runId": os.path.basename(os.path.normpath(run_dir)), "path": os.path.relpath(run_dir, ROOT), "policies": [], "checkpoints": []}
    config = os.path.join(run_dir, "configuration.yaml")
    if os.path.exists(config):
        with open(config, encoding="utf-8") as f:
            trainer["config"] = f.read()

    status = os.path.join(run_dir, "run_logs", "training_status.json")
    if os.path.exists(status):
        with open(status, encoding="utf-8") as f:
            data = json.load(f)
        for behavior, info in data.items():
            if behavior == "metadata" or not isinstance(info, dict):
                continue
            for checkpoint in info.get("checkpoints", []):
                trainer["checkpoints"].append({**checkpoint, "behavior": behavior})

    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        trainer["note"] = "TensorBoard is not installed in this Python, so trainer curves were skipped."
        return trainer

    for events_file in sorted(glob.glob(os.path.join(run_dir, "*", "events.out.tfevents.*"))):
        behavior = os.path.basename(os.path.dirname(events_file))
        accumulator = EventAccumulator(events_file, size_guidance={"scalars": 0})
        accumulator.Reload()
        scalars = {}
        for tag in accumulator.Tags().get("scalars", []):
            scalars[tag] = downsample([[e.step, round(float(e.value), 6)] for e in accumulator.Scalars(tag)])
        if scalars:
            trainer["policies"].append({"name": behavior, "label": behavior + " (both teams)", "scalars": scalars})
    return trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an HTML report for a training-journal session.")
    parser.add_argument("--session", help="training_logs/<session> folder (default: the latest one)")
    parser.add_argument("--run", help="results/<run-id> folder of the matching training run (default: found by time)")
    parser.add_argument("--no-trainer", action="store_true", help="leave out the trainer's curves and checkpoints")
    parser.add_argument("--out", help="output HTML path (default: <session>/report.html)")
    args = parser.parse_args()

    session_dir = os.path.abspath(args.session) if args.session else latest_session(os.path.join(ROOT, "training_logs"))
    journal = read_journal(session_dir)
    session = journal["session"]
    notes = []
    if journal["badLines"]:
        notes.append(f"{journal['badLines']} unreadable line(s) in events.jsonl were skipped.")
    if len(journal["matches"]) > MAX_MATCHES:
        notes.append(f"Only the last {MAX_MATCHES} of {len(journal['matches'])} matches are embedded.")
        journal["matches"] = journal["matches"][-MAX_MATCHES:]

    trainer = None
    if not args.no_trainer:
        run_dir = os.path.abspath(args.run) if args.run else find_run(os.path.join(ROOT, "results"), session)
        if run_dir and os.path.isdir(run_dir):
            trainer = read_trainer(run_dir)
            if trainer.get("note"):
                notes.append(trainer["note"])
        else:
            notes.append("No trainer run matched this session's time; pass --run to link one.")

    data = {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(),
        "session": session,
        "snapshotEvery": session.get("snapshotEveryMatches") or 25,
        "milestones": journal["milestones"],
        "matches": journal["matches"],
        "snapshots": journal["snapshots"],
        "trainer": trainer,
        "notes": notes,
    }

    with open(TEMPLATE, encoding="utf-8") as f:
        template = f.read()
    if PLACEHOLDER not in template:
        sys.exit("The report template has no data placeholder; was it edited?")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = template.replace(PLACEHOLDER, payload, 1)

    out = os.path.abspath(args.out) if args.out else os.path.join(session_dir, "report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Session   {os.path.relpath(session_dir, ROOT)}  ({session.get('mode')}, {len(journal['milestones'])} milestones, "
          f"{len(journal['matches'])} matches, {len(journal['snapshots'])} summaries)")
    print(f"Trainer   {trainer['runId'] + ' (' + str(len(trainer['policies'])) + ' behavior logs, ' + str(len(trainer['checkpoints'])) + ' checkpoints)' if trainer else 'not linked'}")
    for note in notes:
        print(f"Note      {note}")
    print(f"Report    {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
