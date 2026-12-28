"""
Train the humanoid's kicker and walker until the user stops it or every target is met (config/continuous.yaml).

A round continues the champion of one skill with a config variant, evaluates the result on the held-out seeds and
promotes it only if it is better beyond the noise with no measure significantly worse, and (config match.gate) not
worse in long matches against the champion either: the drill alone has promoted a kicker that was worse in matches.
Between rounds, champions that changed are also played in full matches (evaluate_match.py, config match.auto): that fills the match targets, warns
when they are clearly worse than the champions tested before (it never demotes) and keeps match_history.csv. Run from
anywhere:

    .venv\\Scripts\\python.exe experiments\\continuous\\train_forever.py
    stop:     create experiments\\continuous\\STOP   (delete it to go on; the unfinished round is resumed)
    progress: experiments\\continuous\\status.md, history.csv, logs\\
    again:    --consider forever_kicker_r0018 ...   judges earlier runs against the champion before any new round
    back:     --champion k0041                      puts an earlier model back as champion (supervisor stopped)
    trial:    --config <a temporary config> --folder <another folder>: state, STOP, champions, evaluations and logs
              are then that folder's, so nothing a trial promotes reaches the real training

Nothing is ever deleted or overwritten in results/: each round writes its own results/forever_<skill>_r<NNNN>.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from arena_runner import Guard, read_sensors  # noqa: E402  (its heat and battery rules; memory limits are ours)

SKILLS = ("kicker", "walker")
EVAL_PLAYER = {"kicker": "kick", "walker": "walk"}
PREFIX = {"kicker": "k", "walker": "w"}
RUN_ID = re.compile(r"forever_(kicker|walker)_r(\d+)")
EVAL_NAME = {"kicks_touched": "foot_touched"}            # a target's name -> the held-out evaluation's measure
COLUMNS = ["kick_score", "kick_score_touched", "foot_touched", "direction_3deg", "speed_10pct", "on_target", "no_fall",
           "direction_error_deg", "speed_ratio", "falls_per_minute", "idle_falls_per_minute"]
# recorded after a match evaluation: (of one match of a report, over (None: per match), 1 higher is better, -1 lower, 0 neither)
MATCH_MEASURES = {
    "goals_per_match": (lambda m: m["whiteGoals"] + m["redGoals"], None, 0),
    "own_goals_per_match": (lambda m: m["ownGoals"], None, -1),
    "kickoff_own_goals_per_match": (lambda m: m["kickOffOwnGoals"], None, -1),
    "kick_score": (lambda m: m["kickScoreSum"], lambda m: m["kicksTouched"], 1),
    "kicks_touched": (lambda m: m["kicksTouched"], lambda m: m["kicks"], 1),
    "passes_completed": (lambda m: m["passesCompleted"], lambda m: m["passes"], 1),
    "shots_on_target": (lambda m: m["shotsOnTarget"], lambda m: m["shots"], 1),
    "falls_per_player_minute": (lambda m: m["falls"], lambda m: m["playerMinutes"], -1),
    "drop_balls_per_match": (lambda m: m["dropBalls"], None, -1),
    # a shot held back (shotsInsideGoal) is often a carry instead, which flatters shots_on_target: report both kinds too
    "on_target_per_shot_or_carry": (lambda m: m["shotsOnTarget"], lambda m: m["shots"] + m.get("carries", 0), 1),
    "carries_per_match": (lambda m: m.get("carries", 0), None, 0),
}
# what a challenger must not be worse in, in long matches (match.gate): 1 higher is better, -1 lower. Goals count here
# (for the gate only: MATCH_MEASURES warns about neither direction).
GATE_MEASURES = {"kick_score": 1, "passes_completed": 1, "on_target_per_shot_or_carry": 1, "goals_per_match": 1,
                 "own_goals_per_match": -1, "kickoff_own_goals_per_match": -1, "falls_per_player_minute": -1,
                 "drop_balls_per_match": -1}


# ======================================================================================== pure rules

def write_atomic(path: Path, text: str) -> None:
    """Whole or not at all: a kill or power cut leaves the previous file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:                          # Windows: someone is reading the target
            if attempt == 19:
                raise
            time.sleep(0.25)


def flags_tag(flags: str) -> str:
    """The match flags as part of a report's label: "smooth,steady,shots=0.25" -> "_smooth_steady_shots_025"."""
    words = re.sub(r"[^a-z0-9]+", "_", flags.lower().replace(".", "")).strip("_")
    return "_" + words if words else ""


def match_results(folder: Path, labels: list, flags: str = "") -> list:
    """
    The match reports whose label is one of `labels` or starts with one followed by "_", made under the match flags
    `flags` (a report without the entry: none); their raw measures. Other flags are another game: never pooled.
    """
    found = []
    for path in sorted(Path(folder).glob("*_eval.json")):
        try:
            d = json.loads(path.read_text(encoding="utf-8-sig"))
            label = d["label"]
            if d.get("flags", "") != flags or not any(label == x or label.startswith(x + "_") for x in labels):
                continue
            found.append({
                "file": path.name,
                "kick_score": (d["meanKickScore"], d["kicksTouched"]),
                "kicks_touched": (d["kicksTouched"] / d["kicks"] if d["kicks"] else 0.0, d["kicks"]),
                "passes_completed": (d["passesCompleted"] / d["passes"] if d["passes"] else 0.0, d["passes"]),
                "shots_on_target": (d["shotsOnTarget"] / d["shots"] if d["shots"] else 0.0, d["shots"]),
            })
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Ignoring {path.name}: {error!r}")
    return found


def match_summary(reports: list) -> dict:
    """
    MATCH_MEASURES over every match of these reports, as {measure: {value, se, n, better}}. The standard error is from
    the spread between matches (the kicks of one match are not independent).
    """
    matches = [m for r in reports for m in r.get("perMatch", [])]
    n, summary = len(matches), {}
    for name, (of, over, better) in MATCH_MEASURES.items():
        top = [of(m) for m in matches]
        bottom = [over(m) if over else 1 for m in matches]
        total = sum(bottom)
        if n < 2 or total <= 0:
            continue
        value = sum(top) / total
        se = math.sqrt(n / (n - 1) * sum((a - value * b) ** 2 for a, b in zip(top, bottom))) / total
        summary[name] = dict(value=value, se=se, n=n, better=better)
    return summary


def gate_compare(champion: dict, challenger: dict, z_worse: float) -> tuple:
    """
    (measures the challenger is worse in, {measure: (champion, challenger, z)}) of two match_summary results over
    GATE_MEASURES; z positive = the challenger is better. Worse: by z_worse standard errors or more, or nothing to
    measure at all where the champion has something (a challenger that never passes has no pass completion).
    """
    worse, table = [], {}
    z = z_scores(champion, {n: {**m, "better": GATE_MEASURES[n]} for n, m in challenger.items() if n in GATE_MEASURES})
    for name in GATE_MEASURES:
        if name not in champion:
            continue
        if name not in challenger:
            table[name] = (champion[name]["value"], None, -math.inf)
        else:
            table[name] = (champion[name]["value"], challenger[name]["value"], z[name])
        if table[name][2] <= -z_worse:
            worse.append(name)
    return worse, table


def gate_text(table: dict, names) -> str:
    return ", ".join(f"{n} {table[n][0]:.3f} -> " + ("none" if table[n][1] is None else f"{table[n][1]:.3f}")
                     + f" (z {table[n][2]:+.1f})" for n in names)


def player_files(player: Path) -> list:
    """What changes when a player is built again: the game's own code and scenes (without them, the file itself)."""
    data = player.parent / (player.stem + "_Data")
    return sorted(data.glob("Managed/FootballArena*.dll")) + sorted(data.glob("level*")) or [player]


def target_rows(config: dict, evals: dict, match: list) -> list:
    """
    One row per target. eval / match: the value, or None when not measured. A row is met when every source it needs
    is at least the target (each match report on its own, so one lucky report cannot carry a bad one).
    """
    goal, rows = config["target"], []
    for skill, targets in config["targets"].items():
        for name, sources in targets.items():
            row = dict(skill=skill, name=name, sources=sources, eval=None, match=None, met=True, matches=0)
            if "eval" in sources:
                m = (evals.get(skill) or {}).get("measures", {}).get(EVAL_NAME.get(name, name))
                if m and m["n"]:
                    row.update(eval=m["value"], lo=m["lo"], hi=m["hi"], n=m["n"])
                row["met"] &= row["eval"] is not None and row["eval"] >= goal
            if "match" in sources:
                values = [r[name] for r in match if name in r and r[name][1] > 0]
                if values:
                    row["match"] = sum(v * n for v, n in values) / sum(n for _, n in values)
                    row["match_n"] = sum(n for _, n in values)
                row["matches"] = len(values)
                row["met"] &= bool(values) and all(v >= goal for v, _ in values)
            rows.append(row)
    return rows


def skill_gaps(config: dict, rows: list) -> dict:
    """How far each skill is from its targets: the largest shortfall among its measured values (unmeasured: ignored)."""
    gaps = {}
    for skill in config["targets"]:
        known = [min(v for v in (r["eval"], r["match"]) if v is not None)
                 for r in rows if r["skill"] == skill and (r["eval"] is not None or r["match"] is not None)]
        gaps[skill] = max(0.0, config["target"] - min(known)) if known else config["target"]
    return gaps


def pick_skill(credit: dict, gaps: dict) -> str:
    """
    Smooth weighted round robin: the skill further from its targets gets more rounds (at most 3 for 1), the other
    still gets its turn. Changes `credit`.
    """
    top = max(gaps.values())
    weights = {skill: max(gap, top / 3, 0.01) for skill, gap in gaps.items()}
    for skill, weight in weights.items():
        credit[skill] = credit.get(skill, 0.0) + weight
    chosen = max(weights, key=lambda skill: credit[skill])
    credit[chosen] -= sum(weights.values())
    return chosen


def winning_measures(config: dict, skill: str) -> list:
    """The held-out measures that can win a promotion: the skill's eval targets and promotion.also's."""
    names = [EVAL_NAME.get(n, n) for n, src in config["targets"][skill].items() if "eval" in src]
    return list(dict.fromkeys(names + config["promotion"].get("also", {}).get(skill, [])))


def episodes_for(eval_episodes, skill: str):
    """training.eval_episodes: one number for both skills, or {skill: number}. None: the evaluator's own."""
    return eval_episodes.get(skill) if isinstance(eval_episodes, dict) else eval_episodes


def promotion_limits(config: dict, skill: str) -> dict:
    """The numbers and guards promote and confirm_promotion judge one skill with."""
    rules = config["promotion"]
    return dict(z_better=rules["z_better"], z_worse=rules["z_worse"],
                closer_to_one=rules.get("closer_to_one", {}).get(skill, []),
                floor=rules.get("floor", {}).get(skill, {}))


def as_distance_from_one(measures: dict, names) -> dict:
    """These measures as |value - 1|, smaller is better (the evaluator reports them as information only)."""
    return {**measures, **{n: {**measures[n], "value": abs(measures[n]["value"] - 1), "better": -1}
                           for n in names if n in measures}}


def z_scores(champion: dict, challenger: dict, closer_to_one=()) -> dict:
    """The difference in standard errors per measure, positive = the challenger is better."""
    champion, challenger = (as_distance_from_one(x, closer_to_one) for x in (champion, challenger))
    z = {}
    for name, new in challenger.items():
        old = champion.get(name)
        if not old or not new["better"] or not new["n"] or not old["n"]:
            continue
        se = math.hypot(new["se"], old["se"])
        difference = new["better"] * (new["value"] - old["value"])
        z[name] = difference / se if se > 0 else (math.copysign(math.inf, difference) if difference else 0.0)
    return z


def promote(champion: dict, challenger: dict, targets: list, z_better: float, z_worse: float, closer_to_one=(),
            floor=None) -> tuple:
    """
    (promote?, reason). Both are {measure: {value, se, better}} from the same seeds. Promote when a target measure is
    better by z_better standard errors and no measure at all is worse by z_worse. Two guards only ever refuse:
    closer_to_one measures are compared as |value - 1|, and no measure may be z_worse of the challenger's own standard
    errors below its floor, whatever the champion has (small losses over many promotions would add up).
    """
    z = z_scores(champion, challenger, closer_to_one)
    worse = [f"{k} {v:+.1f}" for k, v in z.items() if v <= -z_worse]
    better = [f"{k} {v:+.1f}" for k, v in z.items() if k in targets and v >= z_better]
    fixed = {k: {**challenger[k], "value": v, "se": 0.0} for k, v in (floor or {}).items() if k in challenger}
    low = [f"{k} {v:+.1f}" for k, v in z_scores(fixed, challenger, closer_to_one).items() if v <= -z_worse]
    refused = [f"{what}: {', '.join(names)}" for what, names in (("worse", worse), ("below the floor", low)) if names]
    if refused:
        return False, "; ".join(refused)
    if not better:
        return False, "no target measure better beyond the noise"
    return True, "better: " + ", ".join(better)


def pool(a: dict, b: dict) -> dict:
    """Two evaluations of one checkpoint on different seeds as one, each measure weighted by what it was taken over."""
    pooled = {}
    for name, x in a.items():
        y = b.get(name)
        if not y or not y["n"] or not x["n"]:
            pooled[name] = x if x["n"] or not y else y
            continue
        wx, wy = x.get("weight", x["n"]), y.get("weight", y["n"])
        value = (x["value"] * wx + y["value"] * wy) / (wx + wy)
        se = math.hypot(x["se"] * wx, y["se"] * wy) / (wx + wy)
        pooled[name] = dict(value=value, se=se, lo=value - 1.96 * se, hi=value + 1.96 * se, n=x["n"] + y["n"],
                            weight=wx + wy, better=x["better"])
    return pooled


def confirm_promotion(first: tuple, fresh: tuple, targets: list, z_better: float, z_worse: float, closer_to_one=(),
                      floor=None) -> tuple:
    """
    The second look at a promotion. first / fresh: (champion, challenger) measures on the usual and on never used
    seeds. A measure that won the first time must still be better on the fresh seeds, and on both pooled it must win
    at z_better with nothing worse or below its floor: rounds judged on the same seeds would otherwise promote luck.
    """
    z = z_scores(*first)
    fresh_z = z_scores(*fresh)
    winners = [name for name in targets if z.get(name, 0.0) >= z_better]
    held = [name for name in winners if fresh_z.get(name, 0.0) > 0]
    if not held:
        return False, "not better on the fresh seeds: " + ", ".join(f"{n} {fresh_z.get(n, 0.0):+.1f}" for n in winners)
    return promote(pool(first[0], fresh[0]), pool(first[1], fresh[1]), held, z_better, z_worse, closer_to_one, floor)


def merge_variants(a: dict, b: dict) -> dict:
    merged = {**b, **a, "name": f"{a['name']}+{b['name']}"}
    for part in ("hyper", "env"):
        merged[part] = {**b.get(part, {}), **a.get(part, {})}
    return merged


def pick_variant(normal: list, plateau: list, index: int, since_promotion: int, plateau_after: int) -> dict:
    """The normal list in turn; on a plateau the other list once, then pairs from both (the same for the same index)."""
    if since_promotion < plateau_after:
        return normal[index % len(normal)]
    k = since_promotion - plateau_after
    if k < len(plateau):
        return plateau[k]
    a, b = random.Random(index).sample(normal + plateau, 2)
    return merge_variants(a, b)


def round_config(base: Path, variant: dict, training: dict) -> dict:
    cfg = yaml.safe_load(Path(base).read_text())
    behavior = next(iter(cfg["behaviors"].values()))
    hyper = dict(variant.get("hyper", {}))
    behavior["max_steps"] = hyper.pop("max_steps", training["round_steps"])
    behavior["checkpoint_interval"] = training["checkpoint_interval"]
    behavior["summary_freq"] = training["summary_freq"]
    behavior["hyperparameters"].update(hyper)
    cfg.setdefault("environment_parameters", {}).update(variant.get("env", {}))
    return cfg


def players_for(free_gb: float, player_gb: float, trainer_gb: float, keep_free_gb: float, cap: int) -> int:
    """As many players as leave keep_free_gb free beside the trainer, at least 1."""
    return max(1, min(cap, int((free_gb - keep_free_gb - trainer_gb) / max(0.1, player_gb))))


def alive(record) -> bool:
    """Is the process of {"pid", "created"} still running (and not a new one with the same number)?"""
    try:
        return bool(record) and psutil.Process(record["pid"]).create_time() == record["created"]
    except psutil.Error:
        return False


# ======================================================================================== processes

class Jobs:
    """The trainer and the evaluator as separate programs (a crash in one does not end the supervisor)."""

    def __init__(self, root: Path, logs: Path, eval_episodes=None):
        self.root, self.logs, self.eval_episodes = root, logs, eval_episodes

    def _start(self, args: list, log: str) -> subprocess.Popen:
        self.logs.mkdir(parents=True, exist_ok=True)
        with open(self.logs / log, "a", encoding="utf-8") as f:
            # below normal, so the laptop stays usable; Windows hands the class on to the players the job starts
            return subprocess.Popen([sys.executable, *map(str, args)], cwd=self.root, stdout=f, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))

    def train(self, current: dict, player: Path, players: int, port: int, control: Path, champion: Path):
        out = self.root / "results" / current["run_id"]
        start = ["--resume"] if (out / "checkpoint.pt").exists() else ["--init", champion]
        return self._start(["training/ppo_trainer.py", current["config"], "--run-id", current["run_id"],
                            "--seed", current["round"], "--env", player, "--num-envs", players, "--base-port", port,
                            "--control", control, "--no-snapshots", *start], current["run_id"] + ".log")

    def evaluate(self, skill: str, checkpoint: Path, player: Path, players: int, port: int, offset: int, out: Path):
        episodes = episodes_for(self.eval_episodes, skill)
        count = ["--episodes", episodes] if episodes else []                        # default: the evaluator's own
        return self._start(["training/evaluate_motor.py", checkpoint, "--skill", skill, "--env", player,
                            "--num-envs", players, "--base-port", port, "--seed-offset", offset, "--out", out, *count],
                           out.stem + ".log")

    def match_eval(self, kicker: Path, walker: Path, label: str, auto: dict, player: Path, players: int, port: int,
                   control: Path, out: Path, work: Path, flags: str = ""):
        return self._start(["experiments/continuous/evaluate_match.py", "--kicker", kicker, "--walker", walker,
                            "--label", label, "--matches", auto["matches"], "--runs", auto["runs"], "--seed", auto["seed"],
                            "--env", player, "--num-envs", players, "--base-port", port, "--control", control,
                            "--out-folder", out, "--work-folder", work, "--resume",
                            *(["--flags", flags] if flags else [])], f"match_{label}.log")


# ======================================================================================== the supervisor

class Supervisor:
    def __init__(self, root: Path, config: dict, folder: Path, jobs=None, sensors=read_sensors,
                 sleep=time.sleep, clock=time.time):
        self.root, self.config, self.folder = Path(root), config, Path(folder)
        self.jobs = jobs or Jobs(self.root, self.folder / "logs", config["training"].get("eval_episodes"))
        self.sensors, self.sleep, self.clock = sensors, sleep, clock
        self.guard, self.rest_until = Guard(), 0.0
        self.note = ""
        self.state_path = self.folder / "state.json"
        self.state = self.load_state()
        # match evaluations: whom they last measured, what has happened since, and the one that is running
        self.state.setdefault("match", {"tested": None, "promotions": 0, "rounds": 0, "last": None, "warning": "",
                                        "job": None})
        self.state.setdefault("consider", [])            # run ids waiting to be judged again
        self.state.setdefault("considered", [])          # [run id, the champion it was judged again against]
        self.state.setdefault("gate_blocks", 0)          # match gate: seed blocks used, one per decision
        self.state.setdefault("last_gate", None)

    # ---------------------------------------------------------------- state

    def load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {
            "round": 0, "current": None, "finished": False, "credit": {}, "confirm": None, "confirm_failed": None,
            "offsets_used": 0, "cap": self.config["training"]["max_players"], "player_gb": {}, "trainer_gb": None,
            "champions": {s: {"id": PREFIX[s] + "0000", "checkpoint": self.config["champions"][s], "eval": None}
                          for s in SKILLS},
            "skills": {s: {"since_promotion": 0, "index": 0} for s in SKILLS},
        }

    def save(self) -> None:
        write_atomic(self.state_path, json.dumps(self.state, indent=1))

    def stop_requested(self) -> bool:
        return (self.folder / "STOP").exists()

    def rest(self, seconds: int) -> None:
        """Back off after a failure, still answering the STOP file."""
        for _ in range(0, seconds, 10):
            if self.stop_requested():
                return
            self.sleep(10)

    def say(self, text: str) -> None:
        print(time.strftime("%Y-%m-%d %H:%M:%S ") + text, flush=True)

    def path(self, name: str) -> Path:
        return self.root / name

    def player(self, key: str) -> Path:
        return self.path(self.config["players"][key])

    def match_flags(self) -> str:
        """The game settings the matches are played under (match.flags, MatchEvalRunner.ApplyFlags); "" for none."""
        return self.config["match"].get("flags") or ""

    def match_labels(self) -> list:
        k, w = (self.state["champions"][s]["id"] for s in SKILLS)
        labels = [f"forever_{k}_{w}{flags_tag(self.match_flags())}"]
        if (k, w) == ("k0000", "w0000"):
            labels += self.config["match"].get("starting_labels", [])
        return labels

    def rows(self) -> list:
        evals = {s: self.state["champions"][s]["eval"] for s in SKILLS}
        return target_rows(self.config, evals, self.champion_matches())

    def champion_matches(self) -> list:
        return match_results(self.path(self.config["match"]["folder"]), self.match_labels(), self.match_flags())

    # ---------------------------------------------------------------- hardware

    def hardware(self) -> tuple:
        """(go | pause | restart, free memory in GB), from arena_runner's limits plus free disk."""
        try:
            data = self.sensors()
        except Exception as error:                       # no reading: do not train blind
            self.note = f"paused: no sensor reading ({error})"
            return "pause", 0.0
        limits = self.config["guard"]
        action = self.guard.check(self.clock(), data["temp"], data["ac"], free=math.inf, commit=0.0)   # heat, battery
        self.note = f"{data['temp']} C, {data['free']:.1f} GB free, {'mains' if data['ac'] else 'BATTERY'}"
        if action == "stop":                             # 3 heat pauses in an hour: rest, but do not give up
            self.say("Third heat pause within an hour: resting for 30 minutes")
            self.guard, self.rest_until = Guard(), self.clock() + 1800
        if self.clock() < self.rest_until:
            action, self.note = "pause", "resting after repeated heat"
        if action == "go" and data["free"] < limits["pause_below_gb"]:
            action = "pause"
        elif action == "go" and (data["free"] < limits["fewer_below_gb"] or data["commit"] > limits["commit_limit"]):
            action = "restart"
        if shutil.disk_usage(self.root).free < self.config["training"]["disk_free_gb"] * 2 ** 30:
            action, self.note = "pause", "paused: disk almost full"
        return action, data["free"]

    def wait_for_go(self) -> tuple:
        """Wait out heat, battery and memory pauses. (False, _) if STOP appears."""
        said = None
        while not self.stop_requested():
            action, free = self.hardware()
            if action != "pause":
                return True, free
            if said != "pause":
                said = "pause"
                self.say("Waiting: " + self.note)
                self.write_status("PAUSED (" + self.note + ")")
            self.sleep(10)
        return False, 0.0

    def watch_children(self, process, player: Path, seen: dict, peak: dict, trainer: bool, measure: bool) -> None:
        """
        Remember the job's processes (to end them with it) and what they really use at most: one player, and, for a
        training job, the trainer (every Python process of the job). Used when the next job picks its players.
        """
        try:
            root = psutil.Process(process.pid)
            tree = [root, *root.children(recursive=True)]
            for child in tree[1:]:
                seen[child.pid] = child
        except (psutil.Error, AttributeError, TypeError):
            return
        sizes, players, python = [], 0, 0
        for p in tree:
            try:
                name, rss = p.name(), p.memory_info().rss
            except psutil.Error:
                continue
            if name == player.name or name.startswith("UnityCrashHandler"):
                sizes.append(rss)
                players += name == player.name
            elif name.lower().startswith("python"):
                python += rss
        if not measure or not players:
            return
        peak["player"] = max(peak.get("player", 0), sum(sizes) / players / 2 ** 30)
        self.state["player_gb"][player.stem] = round(max(0.2, peak["player"]), 2)
        if trainer:
            peak["trainer"] = max(peak.get("trainer", 0), python / 2 ** 30)
            self.state["trainer_gb"] = round(max(0.3, peak["trainer"]), 2)

    def end(self, process, control: Path, seen: dict, grace: int) -> None:
        """Ask the trainer to save and stop; after `grace` seconds, kill only what this supervisor started."""
        write_atomic(control, "stop")
        for _ in range(grace):
            if process.poll() is not None:
                break
            self.sleep(1)
        else:
            process.kill()
        self.end_children(seen)

    def end_children(self, seen: dict) -> None:
        for child in seen.values():
            try:
                if child.is_running():
                    child.kill()
            except psutil.Error:
                pass

    def watch(self, start, player: Path, trainer: bool, grace: int = None) -> str:
        """
        Run one job (start(number of players) -> process) under the guard. Returns "exited", "stopped" (STOP file),
        "paused" or "fewer" (ended for heat / battery / memory: start it again later).
        """
        ok, free = self.wait_for_go()
        if not ok:
            return "stopped"
        t = self.config["training"]
        players = players_for(free, self.state["player_gb"].get(player.stem, t["player_gb"]),
                              self.state["trainer_gb"] or t["trainer_gb"], self.config["guard"]["keep_free_gb"],
                              min(t["max_players"], self.state["cap"]))
        grace = grace or (150 if trainer else 5)         # the trainer reads the control file and saves first
        control, seen, peak, since, started = self.folder / "control", {}, {}, None, self.clock()
        write_atomic(control, "go")
        process = start(players)
        self.state["running"] = {"pid": process.pid, "players": players}
        try:
            self.state["running"]["created"] = psutil.Process(process.pid).create_time()
        except (psutil.Error, AttributeError, TypeError):
            pass
        self.save()
        self.write_status(f"running, {players} player(s)")
        while process.poll() is None:
            if self.stop_requested():
                self.end(process, control, seen, grace)
                return "stopped"
            action, _ = self.hardware()
            since = None if action == "go" else since or self.clock()
            write_atomic(control, "pause" if action == "pause" else "go")     # the trainer and the match evaluation read it
            if action == "restart" and players > 1 and self.clock() - since >= 60:
                self.state["cap"] = players - 1          # until the next round; kept across a restart
                self.save()
                self.say(f"Low memory ({self.note}): restarting with {players - 1} player(s)")
                self.end(process, control, seen, grace)
                return "fewer"
            if action == "pause" and self.clock() - since >= 120:       # give the memory back while waiting
                self.say("Pausing: " + self.note)
                self.end(process, control, seen, grace)
                return "paused"
            self.watch_children(process, player, seen, peak, trainer, measure=self.clock() - started > 30)
            self.sleep(5)
        self.end_children(seen)                          # players of a trainer that died
        return "exited"

    # ---------------------------------------------------------------- evaluation

    def build_key(self, skill: str) -> str:
        """Changes with the evaluation code or the player build: results with different keys are not compared."""
        files = player_files(self.player(EVAL_PLAYER[skill])) + [self.path("training/evaluate_motor.py")]
        digest = hashlib.sha256()
        for f in files:
            digest.update(f.name.encode() + (f.read_bytes() if f.exists() else b""))
        episodes = episodes_for(self.config["training"].get("eval_episodes"), skill)
        if episodes:
            digest.update(f"episodes {episodes}".encode())
        return digest.hexdigest()[:16]

    def evaluation(self, skill: str, checkpoint: str, name: str, offset: int = 0):
        """The held-out result for a checkpoint (kept in evals/, reused after a crash). None if STOP; "failed"."""
        key = self.build_key(skill)
        which = hashlib.sha256(checkpoint.encode()).hexdigest()[:6]   # the same id may name another file after a reset
        out = self.folder / "evals" / f"{name}_{which}_{offset}_{key}.json"
        player = self.player(EVAL_PLAYER[skill])
        failures = 0
        while failures < 3:
            if out.exists():
                return {**json.loads(out.read_text(encoding="utf-8")), "key": key}
            outcome = self.watch(lambda players: self.jobs.evaluate(
                skill, self.path(checkpoint), player, players, self.config["training"]["base_port"] + 100, offset, out),
                player, trainer=False)
            if outcome == "stopped":
                return None
            if outcome == "exited" and not out.exists():
                failures += 1
                self.say(f"Evaluation of {name} failed ({failures}/3); see logs/{out.stem}.log")
                self.sleep(30)
        return "failed"

    def champion_eval(self, skill: str) -> bool:
        """Make sure the champion's held-out result is current. False if STOP."""
        champion = self.state["champions"][skill]
        while not champion["eval"] or champion["eval"].get("key") != self.build_key(skill):
            result = self.evaluation(skill, champion["checkpoint"], "champion_" + champion["id"])
            if result is None:
                return False
            if result == "failed":
                self.write_status(f"cannot evaluate the {skill} champion; retrying in 10 minutes (see logs/)")
                self.rest(600)
                if self.stop_requested():
                    return False
                continue
            champion["eval"] = result
            self.save()
        return True

    # ---------------------------------------------------------------- one round

    def next_round_number(self) -> int:
        number = self.state["round"] + 1
        while any((self.root / "results" / f"forever_{s}_r{number:04d}").exists() for s in SKILLS):
            number += 1                                  # never write into an existing run
        return number

    def new_round(self) -> None:
        skill = pick_skill(self.state["credit"], skill_gaps(self.config, self.rows()))
        spec, info = self.config["variants"][skill], self.state["skills"][skill]

        def usable(variants):
            return [v for v in variants if self.player(v.get("player", spec["player"])).exists()
                    and (not v.get("init") or self.path(v["init"]).exists())]

        variant = pick_variant(usable(spec["normal"]), usable(spec["plateau"]), info["index"],
                               info["since_promotion"], self.config["plateau_after"])
        number = self.next_round_number()
        run_id = f"forever_{skill}_r{number:04d}"
        config = self.folder / "rounds" / (run_id + ".yaml")
        cfg = round_config(self.path(variant.get("config", spec["config"])), variant, self.config["training"])
        write_atomic(config, yaml.safe_dump(cfg, sort_keys=False))
        info["index"] += 1
        self.state["round"] = number
        self.state["current"] = {
            "round": number, "skill": skill, "variant": variant["name"], "run_id": run_id, "config": str(config),
            "player": variant.get("player", spec["player"]), "phase": "train", "failures": 0,
            "champion": self.state["champions"][skill]["id"], "max_steps": next(iter(cfg["behaviors"].values()))["max_steps"],
        }
        if variant.get("init"):                          # start from this checkpoint instead of the champion; judged as always
            self.state["current"]["init"] = variant["init"]
        self.save()
        self.say(f"Round {number}: {skill}, variant {variant['name']}")

    def consider(self, run_ids: list) -> None:
        """Queue earlier runs to be judged again (--consider). All are checked before any is queued."""
        for run_id in run_ids:
            if not RUN_ID.fullmatch(run_id):
                raise SystemExit(f"--consider {run_id}: not a forever_<kicker|walker>_r<NNNN> run")
            if not (self.root / "results" / run_id / "checkpoint.pt").exists():
                raise SystemExit(f"--consider {run_id}: there is no results/{run_id}/checkpoint.pt")
        current = self.state["current"]
        for run_id in run_ids:
            champion = self.state["champions"][RUN_ID.fullmatch(run_id)[1]]
            skip = ("it is the champion" if champion["checkpoint"] == f"results/{run_id}/checkpoint.pt" else
                    "it is the round in progress" if current and current["run_id"] == run_id else
                    "already queued" if run_id in self.state["consider"] else
                    f"already judged again against {champion['id']}"
                    if [run_id, champion["id"]] in self.state["considered"] else None)
            if skip:
                self.say(f"Not queued {run_id}: {skip}")
            else:
                self.state["consider"].append(run_id)
        self.save()

    def next_considered(self) -> None:
        """The next queued run becomes the round to decide, with nothing to train."""
        run_id = self.state["consider"].pop(0)
        skill, number = RUN_ID.fullmatch(run_id).groups()
        champion = self.state["champions"][skill]
        if champion["checkpoint"] != f"results/{run_id}/checkpoint.pt":
            self.state["current"] = {
                "round": int(number), "skill": skill, "variant": "reconsidered", "run_id": run_id, "phase": "eval",
                "failures": 0, "champion": champion["id"], "max_steps": self.steps_done(run_id), "reconsidered": True,
            }
            self.say(f"Judging {run_id} again, against {champion['id']}")
        self.save()

    def steps_done(self, run_id: str) -> int:
        try:
            return int(json.loads((self.root / "results" / run_id / "progress.json").read_text())["steps"])
        except (OSError, ValueError, KeyError):
            return 0

    def train(self) -> bool:
        """Train the current round to its end. False if STOP."""
        current = self.state["current"]
        champion = self.path(current.get("init") or self.state["champions"][current["skill"]]["checkpoint"])
        player = self.player(current["player"])
        while self.steps_done(current["run_id"]) < current["max_steps"]:
            before = self.steps_done(current["run_id"])
            outcome = self.watch(lambda players: self.jobs.train(
                current, player, players, self.config["training"]["base_port"], self.folder / "control", champion),
                player, trainer=True)
            if outcome == "stopped":
                return False
            done = self.steps_done(current["run_id"])
            if outcome == "exited" and done <= before:
                current["failures"] += 1
                self.save()
                self.say(f"Training ended without progress ({current['failures']}/3); see logs/{current['run_id']}.log")
                if current["failures"] >= 3:
                    current["phase"] = "failed"
                    return True
                self.sleep(30)
        current["phase"] = "eval"
        self.save()
        return True

    def history(self, current: dict, result: str, reason: str, measures: dict) -> None:
        path = self.folder / "history.csv"
        while True:
            try:
                return self.append_history(path, current, result, reason, measures)
            except PermissionError:                      # open in a spreadsheet program
                self.say(f"Cannot write {path.name}: close it")
                self.sleep(30)

    def append_history(self, path: Path, current: dict, result: str, reason: str, measures: dict) -> None:
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                once = (str(current["round"]), current["variant"], current["champion"])     # a run can be judged again
                if any((row["round"], row["variant"], row["champion"]) == once for row in csv.DictReader(f)):
                    return                               # killed after writing it: once is enough
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            if new:
                out.writerow(["round", "time", "skill", "variant", "run_id", "champion", "result", "reason", *COLUMNS])
            out.writerow([current["round"], time.strftime("%Y-%m-%d %H:%M:%S"), current["skill"], current["variant"],
                          current["run_id"], current["champion"], result, reason,
                          *[f"{measures[c]['value']:.4f}" if c in measures else "" for c in COLUMNS]])

    def finish_round(self) -> bool:
        """Evaluate the challenger and decide. False if STOP."""
        current = self.state["current"]
        skill, info = current["skill"], self.state["skills"][current["skill"]]
        challenger = f"results/{current['run_id']}/checkpoint.pt"
        result, verdict, reason, measures = None, "failed", "training failed 3 times", {}
        if current["phase"] == "eval":
            if not self.champion_eval(skill):
                return False
            result = self.evaluation(skill, challenger, current["run_id"])
            if result is None:
                return False
            reason = "evaluation failed 3 times"
        if isinstance(result, dict):
            champion = self.state["champions"][skill]
            measures = result["measures"]
            names = winning_measures(self.config, skill)
            limits = promotion_limits(self.config, skill)
            better, reason = promote(champion["eval"]["measures"], measures, names, **limits)
            verdict = "promoted" if better else "kept"
            if better:
                offset = self.fresh_offset(current.setdefault("fresh", {}))
                old = self.evaluation(skill, champion["checkpoint"], "fresh_" + champion["id"], offset)
                new = None if old is None else self.evaluation(skill, challenger, "fresh_" + current["run_id"], offset)
                if new is None:
                    return False
                if "failed" in (old, new):
                    better, reason = False, "the fresh-seed evaluation failed"
                else:
                    better, reason = confirm_promotion(
                        (champion["eval"]["measures"], measures), (old["measures"], new["measures"]), names, **limits)
                if better:
                    # both looks together: the first one alone is what got it picked, so it reads high
                    result = {**result, "measures": pool(measures, new["measures"])}
                else:
                    verdict = "not confirmed on fresh seeds"
            if better and self.config["match"].get("gate"):      # the drill says yes: long matches decide
                gate = self.play_gate(current, skill, challenger)
                if gate is None:
                    return False
                passed, words = gate
                reason += "; " + words
                verdict = "promoted" if passed else "refused in matches"
        self.history(current, verdict, reason, measures)
        again = current.get("reconsidered", False)       # not a training round: the plateau and match counts stay
        self.state["match"]["rounds"] += not again
        self.state["match"]["promotions"] += verdict == "promoted"
        if again:
            self.state["considered"].append([current["run_id"], current["champion"]])
        if verdict == "promoted":
            self.state["champions"][skill] = {"id": f"{PREFIX[skill]}{current['round']:04d}",
                                              "checkpoint": challenger, "eval": result}
            info["since_promotion"] = 0
        elif not again:
            info["since_promotion"] += 1
        self.say(f"Round {current['round']} {verdict}: {reason}")
        self.state["current"] = None
        self.save()
        if verdict == "failed":                          # something is broken: do not churn through rounds
            self.rest(600)
        return True

    # ---------------------------------------------------------------- the match gate

    def gate_key(self) -> str:
        """Changes with the match player, the evaluator or the flags: matches of different keys are never compared."""
        digest = hashlib.sha256(self.match_flags().encode())
        for f in player_files(self.player("match_eval")) + [self.path("experiments/continuous/evaluate_match.py")]:
            digest.update(f.name.encode() + (f.read_bytes() if f.exists() else b""))
        return digest.hexdigest()[:16]

    def gate_label(self, ids: list, block: int) -> str:
        return f"forever_{ids[0]}_{ids[1]}{flags_tag(self.match_flags())}_gate_b{block}"

    def next_gate_block(self, sides: list) -> int:
        """The next seed block no report of these two sides has: nothing is written over or taken for another's."""
        folder, block = self.path(self.config["match"]["folder"]), self.state["gate_blocks"]
        while True:
            block += 1
            if not any(any(folder.glob(self.gate_label(ids, block) + "_*")) for ids in sides):
                self.state["gate_blocks"] = block
                return block

    def report_done(self, path: Path, matches: int) -> bool:
        """A whole report of so many matches under the present flags (one cut short by a kill is made again)."""
        try:
            d = json.loads(path.read_text(encoding="utf-8-sig"))
            return len(d["perMatch"]) == matches and d.get("flags", "") == self.match_flags()
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def play_reports(self, job: dict, kicker: Path, walker: Path, label: str, spec: dict, files: list):
        """One side's matches, unless its reports are there. True / False (failed 3 times) / None (STOP)."""
        gate, player = self.config["match"]["gate"], self.player("match_eval")
        folder = self.path(self.config["match"]["folder"])
        each = spec["matches"]
        while not all(self.report_done(f, each) for f in files):
            if job["failures"] >= 3:
                return False
            outcome = self.watch(lambda players: self.jobs.match_eval(
                kicker, walker, label, spec, player, min(players, gate.get("max_players", 4)),
                self.config["training"]["base_port"] + 200, self.folder / "control", folder,
                self.folder / "match_eval" / label, flags=self.match_flags()), player, trainer=False, grace=30)
            if outcome == "stopped":
                return None
            if outcome == "exited" and not all(self.report_done(f, each) for f in files):
                job["failures"] += 1
                self.save()
                self.say(f"Match gate: the matches of {label} failed ({job['failures']}/3); see logs/match_{label}.log")
                self.sleep(30)
        return True

    def play_gate(self, current: dict, skill: str, challenger: str):
        """
        The champion and the challenger each play match.gate.matches matches under the match flags, on the same seeds;
        refused if the challenger is worse (gate_compare). Each decision has its own block of seeds, kept in the state,
        so a restart goes on with the matches it has. With gate.early the matches are played in two parts and a measure
        already far worse after the first one ends it. Returns (promote?, words for history.csv), or None on STOP.
        """
        rules, flags = self.config["match"]["gate"], self.match_flags()
        champion = {s: (self.state["champions"][s]["id"], self.state["champions"][s]["checkpoint"]) for s in SKILLS}
        sides = [champion, {**champion, skill: (f"{PREFIX[skill]}{current['round']:04d}", challenger)}]
        ids = [[side[s][0] for s in SKILLS] for side in sides]
        key = self.gate_key()
        job = current.get("gate")
        if not job or job["key"] != key or job["champions"] != ids[0]:       # other build, flags or champion: afresh
            job = current["gate"] = dict(block=self.next_gate_block(ids), key=key, champions=ids[0], failures=0)
            self.save()
        seed = rules["seed"] + 1000 * (job["block"] - 1)
        self.say(f"Match gate: {ids[1][0]} {ids[1][1]} against {ids[0][0]} {ids[0][1]}, {rules['matches']} matches a "
                 f"side, block {job['block']} (seeds from {seed})")
        early = rules.get("early")
        stages = [early["matches"], rules["matches"] - early["matches"]] if early else [rules["matches"]]
        folder = self.path(self.config["match"]["folder"])
        files, played = [[], []], 0
        for number, matches in enumerate(stages, 1):
            for i, side in enumerate(sides):
                label = self.gate_label(ids[i], job["block"]) + (f"_s{number}" if early else "")
                pair = [folder / f"{label}_r{r}_eval.json" for r in (1, 2)]
                # evaluate_match gives every 4 matches a seed: the same ones for both sides, none twice in a block
                spec = dict(matches=matches // 2, runs=2, seed=seed + played // 4)
                job["now"] = f"{ids[i][0]} {ids[i][1]}, part {number} of {len(stages)}"
                done = self.play_reports(job, self.path(side["kicker"][1]), self.path(side["walker"][1]), label, spec, pair)
                if done is None:
                    return None
                if not done:
                    return False, "the match gate could not be played (3 failures); judge it again with --consider"
                files[i] += pair
            played += matches
            old, new = (match_summary([json.loads(f.read_text(encoding="utf-8-sig")) for f in side]) for side in files)
            limit = early["z_worse"] if early and number < len(stages) else rules["z_worse"]
            worse, table = gate_compare(old, new, limit)
            if worse:
                break
        head = f"{played} a side, block {job['block']}"
        rest = gate_text(table, [n for n in table if n not in worse])
        words = (f"refused in matches ({head}): {gate_text(table, worse)}; also {rest}" if worse
                 else f"matches ({head}) nothing worse: {rest}")
        self.state["last_gate"] = dict(round=current["round"], champion=ids[0], challenger=ids[1], matches=played,
                                       block=job["block"], seed=seed, flags=flags, worse=worse,
                                       table={n: list(row) for n, row in table.items()})
        return not worse, words

    def fresh_offset(self, holder: dict) -> int:
        """
        A seed offset no evaluation has had, for one decision. `holder` (part of the state) keeps it, so a restart in
        the middle of that decision uses the same one again. One counter for promotions and the final confirmation.
        """
        if "offset" not in holder:
            self.state["offsets_used"] += 1
            holder["offset"] = 1000 * self.state["offsets_used"]
            self.save()
        return holder["offset"]

    def confirmed(self):
        """All targets met on the champions' results: check them again on fresh seeds. True / False / None (STOP)."""
        rows = self.rows()
        need = self.config["match"]["files_to_confirm"]
        if not all(r["met"] and ("match" not in r["sources"] or r["matches"] >= need) for r in rows):
            return False
        ids = [self.state["champions"][s]["id"] for s in SKILLS]
        matches = sorted(r["file"] for r in self.champion_matches())
        if self.state["confirm_failed"] == [ids, matches]:
            return False
        if not self.state["confirm"] or self.state["confirm"]["champions"] != ids:
            self.state["confirm"] = {"champions": ids}
        offset = self.fresh_offset(self.state["confirm"])
        fresh = {}
        for skill in SKILLS:
            champion = self.state["champions"][skill]
            fresh[skill] = self.evaluation(skill, champion["checkpoint"], "confirm_" + champion["id"], offset)
            if fresh[skill] is None:
                return None
            if fresh[skill] == "failed":
                return False
        self.state["confirm"] = None
        again = target_rows(self.config, fresh, self.champion_matches())
        passed = all(r["met"] for r in again)
        if not passed:
            self.state["confirm_failed"] = [ids, matches]
            self.say("Targets met once but not on fresh seeds: training goes on")
        self.save()
        return passed

    # ---------------------------------------------------------------- matches

    def champion_ids(self) -> list:
        return [self.state["champions"][s]["id"] for s in SKILLS]

    def match_due(self) -> bool:
        """Changed champions are played: the first time, after enough promotions or rounds, or when only that is missing."""
        record, auto = self.state["match"], self.config["match"]["auto"]
        if record["tested"] is None or record.get("flags", "") != self.match_flags():       # other flags: a new baseline
            return True
        if record["promotions"] >= auto["every_promotions"] or record["rounds"] >= auto["every_rounds"]:
            return True
        return all(r["eval"] is not None and r["eval"] >= self.config["target"]
                   for r in self.rows() if "eval" in r["sources"])

    def matches_automatic(self) -> bool:
        """Off without match.auto or the built player."""
        return bool(self.config["match"].get("auto")) and "match_eval" in self.config["players"] \
            and self.player("match_eval").exists()

    def match_evaluation(self) -> bool:
        """
        Plays the champions' matches when due and writes the reports the match targets are read from. Off without
        match.auto or the built player. False if STOP.
        """
        if not self.matches_automatic():
            return True
        auto = self.config["match"]["auto"]
        record, ids, flags = self.state["match"], self.champion_ids(), self.match_flags()
        if record["tested"] == ids and record.get("flags", "") == flags:     # the same champions on the same seeds play the same matches
            return True
        folder = self.path(self.config["match"]["folder"])
        job = record["job"]
        if not job or job["champions"] != ids or job.get("flags", "") != flags:
            have = self.champion_matches()
            if len(have) >= self.config["match"]["files_to_confirm"]:      # measured already, by hand or at the start
                self.record_matches([folder / r["file"] for r in have])
                return True
            if not self.match_due():
                return True
            label = self.match_labels()[0]
            if any(folder.glob(label + "*_eval.json")):                    # never write over somebody's report
                label += "_auto"
            job = record["job"] = {"champions": ids, "label": label, "failures": 0, **({"flags": flags} if flags else {})}
            self.save()
            self.say(f"Match evaluation of {ids[0]} {ids[1]}: {auto['runs']} x {auto['matches']} matches"
                     + (f", flags {flags}" if flags else ""))
        label = job["label"]
        names = [label] if auto["runs"] == 1 else [f"{label}_r{i + 1}" for i in range(auto["runs"])]
        files = [folder / f"{name}_eval.json" for name in names]
        kicker, walker = (self.path(self.state["champions"][s]["checkpoint"]) for s in SKILLS)
        player = self.player("match_eval")
        while not all(f.exists() for f in files) and job["failures"] < 3:
            outcome = self.watch(lambda players: self.jobs.match_eval(
                kicker, walker, label, auto, player, min(players, auto["max_players"]),
                self.config["training"]["base_port"] + 200, self.folder / "control", folder,
                self.folder / "match_eval" / label, flags=flags), player, trainer=False, grace=30)
            if outcome == "stopped":
                return False
            if outcome == "exited" and not all(f.exists() for f in files):
                job["failures"] += 1
                self.save()
                self.say(f"Match evaluation failed ({job['failures']}/3); see logs/match_{label}.log")
                self.sleep(30)
        if all(f.exists() for f in files):
            self.record_matches(files)
        else:                                            # training goes on; the next champions are tried again
            record.update(tested=ids, flags=flags, promotions=0, rounds=0, job=None)
            self.say(f"No match evaluation of {ids[0]} {ids[1]}: it failed 3 times")
            self.save()
        return True

    def record_matches(self, files: list) -> None:
        """Note the champions' match results in match_history.csv and warn if they are clearly worse than before."""
        record, ids, flags = self.state["match"], self.champion_ids(), self.match_flags()
        summary = match_summary([json.loads(f.read_text(encoding="utf-8-sig")) for f in files])
        previous = record["last"]
        if previous and previous.get("flags", "") != flags:
            previous = None                              # other flags: nothing to compare with, this is the new baseline
        if not previous and ids != ["k0000", "w0000"]:   # the starting champions' reports, if they are there
            folder = self.path(self.config["match"]["folder"])
            start = [folder / f"{x}_eval.json" for x in self.config["match"].get("starting_labels", [])]
            reports = [json.loads(f.read_text(encoding="utf-8-sig")) for f in start if f.exists()]
            measures = match_summary([r for r in reports if r.get("flags", "") == flags])
            previous = {"champions": ["k0000", "w0000"], "measures": measures} if measures else None
        worse = []
        if previous and previous["champions"] != ids:
            worse = [f"{name} {previous['measures'][name]['value']:.3f} -> {summary[name]['value']:.3f} (z {z:+.1f})"
                     for name, z in z_scores(previous["measures"], summary).items()
                     if z <= -self.config["match"]["auto"]["warn_z"]]
        warning = (f"the champions {ids[0]} {ids[1]} are clearly WORSE in matches than {previous['champions'][0]} "
                   f"{previous['champions'][1]}: " + ", ".join(worse)) if worse else ""
        if warning:
            self.say("WARNING: " + warning)
        while True:
            try:
                self.append_match_history(ids, previous, files, summary, worse)
                break
            except PermissionError:                      # open in a spreadsheet program
                self.say("Cannot write match_history.csv: close it")
                self.sleep(30)
        record.update(tested=ids, flags=flags, promotions=0, rounds=0, job=None, warning=warning,
                      last={"champions": ids, "flags": flags, "measures": summary})
        self.save()

    def append_match_history(self, ids: list, previous, files: list, summary: dict, worse: list) -> None:
        path, flags = self.folder / "match_history.csv", self.match_flags()
        header = ["time", "round", "kicker", "walker", "compared_with", "matches", "reports", "clearly_worse",
                  *[c for name in MATCH_MEASURES for c in (name, name + "_se")], "flags"]
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                table = csv.DictReader(f)
                rows, columns = list(table), table.fieldnames
            if rows and [rows[-1]["kicker"], rows[-1]["walker"]] == ids and (rows[-1].get("flags") or "") == flags:
                return                                   # killed after writing it: once is enough
            if columns != header:                        # written before a column was added: the old rows stay, those cells empty
                text = io.StringIO()
                out = csv.DictWriter(text, header + [c for c in columns or [] if c not in header], restval="")
                out.writeheader()
                out.writerows(rows)
                write_atomic(path, text.getvalue())
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            if new:
                out.writerow(header)
            out.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), self.state["round"], *ids,
                          " ".join(previous["champions"]) if previous else "",
                          max((m["n"] for m in summary.values()), default=0), " ".join(x.name for x in files),
                          "; ".join(worse),
                          *[f"{summary[name][key]:.4f}" if name in summary else ""
                            for name in MATCH_MEASURES for key in ("value", "se")], flags])

    # ---------------------------------------------------------------- status

    def write_status(self, activity: str) -> None:
        def number(v):
            return "-" if v is None else f"{v:.3f}"

        state, goal = self.state, self.config["target"]
        rows = self.rows()
        labels, flags = self.match_labels(), self.match_flags()
        lines = [f"# Continuous training: {activity}", "",
                 f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')}. Rounds started: {state['round']}. {self.note}", ""]
        current = state["current"]
        if current:
            job = current.get("gate")
            playing = f" (match gate, block {job['block']}: {job.get('now', 'starting')})" if job else ""
            lines += [f"Round {current['round']}: {current['skill']}, variant {current['variant']}, phase {current['phase']}"
                      f"{playing}, {self.steps_done(current['run_id']):,} of {current['max_steps']:,} steps.", ""]
        lines += [f"## Targets (all {goal:.0%})", "",
                  "| skill | measure | held-out eval (95%) | n | match reports | files | met |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            held = "-" if "eval" not in r["sources"] else number(r["eval"])
            if r["eval"] is not None:
                held += f" [{r['lo']:.3f}, {r['hi']:.3f}]"
            need = "match" in r["sources"]
            lines.append(f"| {r['skill']} | {r['name']} | {held} | {r.get('n', '-')} | {number(r['match']) if need else '-'} "
                         f"| {r['matches'] if need else '-'} | {'yes' if r['met'] else 'no'} |")
        lines += ["", f"Match evaluations for the current champions: label them `{labels[0]}_r1`, `{labels[0]}_r2`, ... "
                      f"in {self.config['match']['folder']}/."
                      + (" The supervisor makes them itself (match.auto) and keeps match_history.csv."
                         if self.matches_automatic() else "")
                      + (f" Played under the match flags `{flags}`: only reports made under them count." if flags else ""),
                  "", "## Champions", ""]
        for skill in SKILLS:
            champion, info = state["champions"][skill], state["skills"][skill]
            plateau = info["since_promotion"] >= self.config["plateau_after"]
            lines.append(f"- {skill} **{champion['id']}**: `{champion['checkpoint']}` "
                         f"(the .onnx is beside it); {info['since_promotion']} round(s) since a promotion"
                         + (". **PLATEAU**: trying different variants" if plateau else ""))
        lines += ["", "## Champions' other held-out measures", ""]
        for skill in SKILLS:
            for name, m in (state["champions"][skill]["eval"] or {}).get("measures", {}).items():
                lines.append(f"- {skill} {name}: {m['value']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}], n {m['n']}")
        last_match = state["match"]["last"]
        if last_match:
            under = last_match.get("flags", "")
            note = (f" (flags {under or 'none'}" + ("" if under == flags else ": not comparable with the current ones")
                    + ")") if under or flags else ""
            lines += ["", "## Last match evaluation", "", f"- {' '.join(last_match['champions'])}{note}: " + ", ".join(
                f"{name} {m['value']:.3f} ± {1.96 * m['se']:.3f}" for name, m in last_match["measures"].items())]
            if state["match"]["warning"]:
                lines.append(f"- **WARNING**: {state['match']['warning']}")
        gate = state["last_gate"]
        if gate:
            lines += ["", "## Last match gate", "",
                      f"Round {gate['round']}: {' '.join(gate['challenger'])} against {' '.join(gate['champion'])}, "
                      f"{gate['matches']} matches a side, block {gate['block']}: "
                      + ("refused in matches." if gate["worse"] else "not worse: promoted."), "",
                      "| measure | champion | challenger | z (+ better) |", "|---|---|---|---|"]
            lines += [f"| {name} | {old:.3f} | {number(new)} | {z:+.1f}{' **worse**' if name in gate['worse'] else ''} |"
                      for name, (old, new, z) in gate["table"].items()]
        history = self.folder / "history.csv"
        if history.exists():
            with open(history, newline="", encoding="utf-8") as f:
                last = list(csv.DictReader(f))[-10:]
            lines += ["", "## Last rounds", ""]
            lines += [f"- {r['round']} {r['skill']} {r['variant']}: {r['result']} ({r['reason']})" for r in last]
        write_atomic(self.folder / "status.md", "\n".join(lines) + "\n")

    # ---------------------------------------------------------------- by hand

    def restore_champion(self, name: str) -> str:
        """
        Put an earlier model back as champion: "k0041", "w0035", "k0000" (the starting one) or a run id. The state is
        copied first; a round in progress of that skill is dropped (it started from the model being replaced).
        """
        found = re.fullmatch(r"([kw])(\d+)", name) or RUN_ID.fullmatch(name)
        if not found:
            raise SystemExit(f"--champion {name}: give k0041, w0035 or forever_kicker_r0041")
        skill = found[1] if found[1] in SKILLS else next(s for s in SKILLS if PREFIX[s] == found[1])
        number = int(found[2])
        checkpoint = (f"results/forever_{skill}_r{number:04d}/checkpoint.pt" if number
                      else self.config["champions"][skill])
        if not self.path(checkpoint).exists():
            raise SystemExit(f"--champion {name}: there is no {checkpoint}")
        old, new = self.state["champions"][skill], f"{PREFIX[skill]}{number:04d}"
        if old["id"] == new:
            return f"{new} is the {skill} champion already"
        if self.state_path.exists():
            shutil.copy2(self.state_path, self.folder / f"state_before_{new}_{time.strftime('%Y%m%d_%H%M%S')}.json")
        self.state["champions"][skill] = {"id": new, "checkpoint": checkpoint, "eval": None}
        dropped = ""
        current = self.state["current"]
        if current and current["skill"] == skill:
            dropped, self.state["current"] = f"; round {current['round']} in progress dropped", None
        self.state.update(confirm=None, finished=False)
        self.state["match"].update(tested=None, job=None, warning="")          # its matches are read or played again
        self.history(dict(round=self.state["round"], skill=skill, variant="by hand", run_id=new, champion=old["id"]),
                     "restored by hand", f"{skill} champion {old['id']} -> {new}{dropped}", {})
        self.save()
        self.write_status("stopped (champion set by hand)")
        return f"{skill} champion {old['id']} -> {new}{dropped}. Start the supervisor to go on."

    # ---------------------------------------------------------------- the loop

    def recover(self) -> None:
        """A supervisor killed mid-round may have left its trainer running: it is told to stop, then waited for."""
        running = self.state.get("running")
        if alive(running):
            self.say("A job from the last run is still going: asking it to stop")
            write_atomic(self.folder / "control", "stop")
            for _ in range(900):     # an evaluation does not read the order: a walker one takes minutes (264 s at 2 players)
                if not alive(running):
                    break
                self.sleep(1)
            if alive(running):
                raise SystemExit(f"Process {running['pid']} from the last run is still running: close it first.")

    def run(self, max_rounds=None) -> str:
        """Until STOP or confirmed targets ("finished" / "stopped"; "max_rounds" for tests)."""
        # the evaluation's players and each skill's usual training player (without it that skill has no variant)
        for key in dict.fromkeys(["kick", "walk", *(self.config["variants"][s]["player"] for s in SKILLS)]):
            if not self.player(key).exists():
                raise SystemExit(f"No player at {self.player(key)}: build it first (experiments/continuous/unity_drafts).")
        for skill in SKILLS:
            if not self.path(self.state["champions"][skill]["checkpoint"]).exists():
                raise SystemExit(f"No champion checkpoint {self.state['champions'][skill]['checkpoint']}")
        gate = self.config["match"].get("gate")
        if gate:                          # a gate that cannot be played must not let the drill decide alone
            if "match_eval" not in self.config["players"] or not self.player("match_eval").exists():
                raise SystemExit("match.gate needs players.match_eval: build it (HeadlessBuild.BuildMatchEval2).")
            sizes = [gate["matches"], *([gate["early"]["matches"]] if gate.get("early") else [])]
            if any(n <= 0 or n % 8 for n in sizes) or (len(sizes) > 1 and sizes[1] >= sizes[0]):
                raise SystemExit("match.gate: matches (and early.matches, below it) must be multiples of 8")
        self.recover()
        played, outcome = 0, "stopped"
        while not self.stop_requested():
            if self.state["finished"]:
                outcome = "finished"
                break
            if not all(self.champion_eval(skill) for skill in SKILLS):
                break
            if not self.state["current"]:
                if not self.match_evaluation():
                    break
                done = self.confirmed()
                if done is None:
                    break
                if done:
                    self.state["finished"] = True
                    self.save()
                    continue
                if max_rounds is not None and played >= max_rounds:
                    outcome = "max_rounds"
                    break
                self.state["cap"] = self.config["training"]["max_players"]    # a new round may try more again
                if self.state["consider"]:
                    self.next_considered()
                    if not self.state["current"]:
                        continue
                else:
                    self.new_round()
            if self.state["current"]["phase"] == "train" and not self.train():
                break
            if not self.finish_round():
                break
            played += 1
        self.write_status({"finished": "TARGETS MET AND CONFIRMED", "stopped": "stopped (STOP file)",
                           "max_rounds": "stopped"}[outcome])
        return outcome


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Champion / challenger training until STOP or all targets.")
    ap.add_argument("--config", default=str(ROOT / "config" / "continuous.yaml"))
    ap.add_argument("--folder", help="where state.json, STOP, status.md, history.csv, evals/, rounds/ and logs/ are "
                                     "(default experiments/continuous; another one for a trial run)")
    ap.add_argument("--consider", nargs="+", default=[], metavar="RUN_ID",
                    help="earlier runs (results/<RUN_ID>) to judge against the champion before any new training round")
    ap.add_argument("--champion", metavar="ID", help="put an earlier model back as champion (k0041, w0035, k0000 or "
                                                     "forever_kicker_r0041) and exit; the supervisor must not be running")
    args = ap.parse_args(argv)
    folder = Path(args.folder).resolve() if args.folder else ROOT / "experiments" / "continuous"
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    lock = folder / "supervisor.lock"
    if lock.exists() and alive(json.loads(lock.read_text())):
        raise SystemExit("Another supervisor is running.")           # it holds the state in memory: stop it first
    if args.champion:
        print(Supervisor(ROOT, config, folder).restore_champion(args.champion))
        return
    write_atomic(lock, json.dumps({"pid": os.getpid(), "created": psutil.Process().create_time()}))
    supervisor = Supervisor(ROOT, config, folder)
    if supervisor.stop_requested():
        raise SystemExit(f"{folder / 'STOP'} exists: remove it to train.")
    if args.consider:
        supervisor.consider(args.consider)
    try:
        print(supervisor.run())
    except KeyboardInterrupt:
        print("Interrupted; the unfinished round is resumed next time.")


if __name__ == "__main__":
    main()
