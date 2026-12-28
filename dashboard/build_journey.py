"""Builds static/journey.json, the data behind the dashboard's "How it learned" page, from the project's own records:
the TensorBoard logs of every training run (results/), the champion history and the official match reports.

    .venv\\Scripts\\python.exe dashboard\\build_journey.py

Run it again after more training. The page itself only reads the JSON, so it also works where results/ is not present.
Steps are agent decisions (one every 0.1 s of simulated time). The trainer logs the mean episode length of every summary,
not the count, so episodes = the sum of steps / mean length: 3 to 4% below the count printed in the two logs checked at the end, so
the page says "about". A run's time is added up per run, also when several ran side by side.
"""
import csv
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

import results

ROOT = results.ROOT
RUNS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "static" / "journey.json"
STEP_SECONDS = 0.1

# The chain that ends in the two networks of the game: each run started from the one before it (docs/MOTOR_SKILLS.md).
WALK = ["motor_walk_seed3", "motor_walk_seed4", "motor_walk_seed5"]
STEER = ["motor_steer_seed1", "motor_steer_seed2", "motor_steer_seed3"]
SEGMENTS = ["motor_steer_seed4_s%02d" % i for i in range(1, 6)]
KICK = ["motor_kick_seed%d" % i for i in range(1, 7)] + ["motor_kick_seed7_s%02d" % i for i in range(1, 9)]
MATCH = ["motor_kick_match_v%d" % i for i in range(1, 7)]
FLOW = ["motor_kick_flow_v1", "motor_kick_flow_v2"]


def read_run(name):
    """(name, rows) of a run: the scalars of its last complete event file, one row per summary."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    best, minutes, steps, episodes = [], 0.0, 0, 0.0
    for f in sorted((RUNS / name).glob("events*")):
        acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags()["scalars"]
        if "Environment/Episode Length" not in tags:
            continue
        length = acc.Scalars("Environment/Episode Length")
        score = {s.step: s.value for s in acc.Scalars("Kick/Score")} if "Kick/Score" in tags else {}
        rows, last = [], 0
        for s in length:
            rows.append({"step": s.step, "steps": s.step - last, "length": s.value, "score": score.get(s.step)})
            last = s.step
        # restarted runs have several files: all of them were training, the last one is the run that was kept
        steps += last
        episodes += sum(r["steps"] / max(r["length"], 1.0) for r in rows)
        minutes += (length[-1].wall_time - length[0].wall_time) / 60
        best = rows
    return name, {"rows": best, "steps": steps, "episodes": episodes, "minutes": minutes}


def thin(points, n=90):
    """At most n points, each the mean of its bucket, the last one kept."""
    if len(points) <= n:
        return points
    size = len(points) / n
    out = []
    for i in range(n):
        part = points[int(i * size):max(int((i + 1) * size), int(i * size) + 1)]
        out.append([part[-1][0], sum(p[1] for p in part) / len(part)])
    return out


def stage(runs, names, key):
    names = [n for n in names if n in runs and runs[n]["rows"]]
    points, offset = [], 0
    for n in names:
        rows = runs[n]["rows"]
        for r in rows:
            v = r["score"] if key == "score" else r["length"] * STEP_SECONDS
            if v is not None:
                points.append([offset + r["step"], v])
        offset += rows[-1]["step"]
    return {"runs": len(names), "steps": offset,
            "episodes": round(sum(r["steps"] / max(r["length"], 1.0) for n in names for r in runs[n]["rows"])),
            "curve": [[int(x), round(y, 3)] for x, y in thin(points)]}


def kept_rounds():
    kicker = results.continuous_rounds()
    walker = (results.default_walker() or "").replace("motor_steer_forever_", "forever_walker_")
    return kicker, [walker] if walker.startswith("forever_walker_") else []


def rounds():
    out = []
    with open(ROOT / "experiments/continuous/history.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out.append({"round": int(r["round"]), "skill": r["skill"], "result": r["result"]})
    return out


def official(label):
    """The pooled official runs (3 x 20 matches) of one setup."""
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(results.REPORTS.glob(label + "_r*_eval.json"))]
    both = results.pool(reports)
    both["shotsOnTarget"] = sum(r["shotsOnTarget"] for r in reports) / sum(r["shots"] for r in reports)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in both.items()}


def ppo_settings():
    cfg = yaml.safe_load((ROOT / "config/motor_kick_flow1.yaml").read_text(encoding="utf-8"))["behaviors"]
    b = next(iter(cfg.values()))
    h, n = b["hyperparameters"], b["network_settings"]
    return {"layers": n["num_layers"], "hidden": n["hidden_units"], "buffer": h["buffer_size"], "batch": h["batch_size"],
            "epochs": h["num_epoch"], "clip": h["epsilon"], "lambda": h["lambd"], "gamma": b["reward_signals"]["extrinsic"]["gamma"]}


def dqn():
    """The network of the game (StreamingAssets/Tactics/dqn_net.json) with weights rounded to 6 decimals, for the browser."""
    net = json.loads((ROOT / "UnityProject/Assets/StreamingAssets/Tactics/dqn_net.json").read_text(encoding="utf-8"))
    small = [{k: [round(x, 6) for x in v] if isinstance(v, list) else v for k, v in layer.items()} for layer in net["layers"]]
    (OUT.parent / "dqn.json").write_text(json.dumps({"layers": small}, separators=(",", ":")), encoding="utf-8")


def main():
    dqn()
    names = sorted(p.name for p in RUNS.iterdir() if p.is_dir() and re.match(r"(motor_|forever_|walk_starts|walk_clips)", p.name)
                   and not re.search(r"smoke|check", p.name))
    with ProcessPoolExecutor(4) as pool:
        runs = dict(pool.map(read_run, names, chunksize=4))
    runs = {k: v for k, v in runs.items() if v["rows"]}
    kick_rounds, walk_rounds = kept_rounds()
    data = {
        "totals": {"runs": len(runs), "steps": sum(r["steps"] for r in runs.values()),
                   "episodes": round(sum(r["episodes"] for r in runs.values())),
                   "hours": round(sum(r["minutes"] for r in runs.values()) / 60),
                   "simulatedDays": round(sum(r["steps"] for r in runs.values()) * STEP_SECONDS / 86400)},
        "stages": {"walk": stage(runs, WALK, "seconds"), "steer": stage(runs, STEER + SEGMENTS + ["motor_steer_stand_v1"] + walk_rounds, "seconds"),
                   "kick": stage(runs, KICK, "score"), "match": stage(runs, MATCH, "score"), "flow": stage(runs, FLOW, "score"),
                   "continuous": stage(runs, kick_rounds, "score")},
        "rounds": rounds(), "ppo": ppo_settings(),
        "official": {"before": official("final_flowv2_20"), "now": official("final_k0065_20")},
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(OUT.name, OUT.stat().st_size, "bytes")
    print(json.dumps(data["totals"]))
    for k, s in data["stages"].items():
        print(k, s["runs"], "runs", s["steps"], "steps", s["episodes"], "episodes", s["curve"][0], s["curve"][-1], "best", max(p[1] for p in s["curve"]))
    print(json.dumps(data["official"]))
    print(data["ppo"], kick_rounds, walk_rounds)
    return runs


if __name__ == "__main__":
    runs = main()
    for name, log in (("motor_kick_flow_v2", results.REPORTS / "motor_kick_flow_v2_train.log"), ("forever_kicker_r0065", results.ROUNDS / "forever_kicker_r0065.log")):
        said = sum(int(m[1]) for m in re.finditer(r"episodes\s+(\d+)", log.read_text(encoding="utf-8-sig", errors="replace")))
        print("check", name, "log says", said, "computed", round(runs[name]["episodes"]))
