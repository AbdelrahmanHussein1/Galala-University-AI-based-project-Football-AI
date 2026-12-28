"""
Match experiments on top of evaluate_match.py (which is used as it is; the built MatchEvalPlayer is not changed).

A. arms    do matches get better when a policy plays its mean action instead of a sample?
B. record  the same matches with the player's own arena recorder (ball and player paths, 10 Hz), plus what each
           kicker was asked for; analyse_passes.py classifies every shot and pass from them.

    .venv\\Scripts\\python.exe experiments\\continuous\\match_experiments.py arms --kicker ... --walker ... --work <folder>
    .venv\\Scripts\\python.exe experiments\\continuous\\match_experiments.py record --kicker ... --walker ... --work <folder>
    .venv\\Scripts\\python.exe experiments\\continuous\\match_experiments.py report --work <folder> det_base det_kmean ...
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_match as em  # noqa: E402

ORIGINAL = em.Policy
RUN_SPEED = 6.0                                   # HumanoidAgent.RunSpeed: the walker sees speeds / this
NEARLY_STANDING = 0.3                             # m/s
JITTER = 0.001                                    # "both mean" needs a trace of noise, or every part is the same match
# arm -> (share of the policy's own noise: kicker, walker)
ARMS = {"base": (1.0, 1.0), "kmean": (0.0, 1.0), "wmean": (1.0, 0.0), "both": (JITTER, JITTER), "exact": (0.0, 0.0)}
RESULTS = em.ROOT / "experiments" / "humanoid_match"


class Probe(ORIGINAL):
    """A policy whose noise is scaled (1: exactly evaluate_match's sample). A walker's also notes how it walks."""

    def __init__(self, checkpoint, scale: float, walks: dict, lock):
        super().__init__(checkpoint)
        self.scale, self.walks, self.lock = scale, walks, lock

    def act(self, obs: np.ndarray, noise: torch.Generator) -> np.ndarray:
        with torch.no_grad():
            mean = self.actor.action_mean(torch.as_tensor(obs))
            sample = mean + torch.randn(mean.shape, generator=noise) * self.std * self.scale
        if self.walks is not None:
            self.note(obs, noise.initial_seed())
        return em.to_game(sample.numpy()).astype(np.float32)

    def note(self, obs: np.ndarray, part: int) -> None:
        """Observation layout (HumanoidAgent.BuildObservations): 0 asked direction, 3 asked speed, 4 stand, 5 velocity,
        8 hips height. Every row is one decision (0.1 s) of a walker."""
        up = obs[:, 8] > -0.5                                       # not lying on the ground
        asked = obs[:, 3] * RUN_SPEED
        walking = up & (obs[:, 4] < 0.5) & (asked > 0.05)
        v = obs[walking][:, [5, 7]] * RUN_SPEED
        d = obs[walking][:, [0, 2]]
        speed = np.hypot(v[:, 0], v[:, 1])
        with self.lock:
            s = self.walks.setdefault(part, dict(decisions=0, up=0, walking=0, asked=0.0, speed=0.0, along=0.0, slow=0))
            s["decisions"] += len(obs)
            s["up"] += int(up.sum())
            s["walking"] += int(walking.sum())
            s["asked"] += float(asked[walking].sum())
            s["speed"] += float(speed.sum())
            s["along"] += float((v * d).sum())
            s["slow"] += int((speed < NEARLY_STANDING).sum())


def supervisor_evaluating() -> bool:
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            if "evaluate_match.py" in " ".join(p.info["cmdline"] or []):
                return True
        except (psutil.Error, TypeError):
            pass
    return False


def players_now(wanted: int) -> int:
    return min(wanted, 2) if supervisor_evaluating() else wanted


def run_arm(arm: str, label: str, args, seed: int) -> None:
    """One arm as evaluate_match plays it, with its two policies' noise scaled. Reports: <label>_r1.. in RESULTS."""
    kicker, walker = Path(args.kicker).resolve(), Path(args.walker).resolve()
    walks, lock = {}, threading.Lock()
    kick_scale, walk_scale = ARMS[arm]

    def policy(checkpoint):
        is_kicker = Path(checkpoint).resolve() == kicker
        return Probe(checkpoint, kick_scale if is_kicker else walk_scale, None if is_kicker else walks, lock)

    work = Path(args.work).resolve() / label
    envs = players_now(args.num_envs)
    started = time.time()
    em.Policy = policy
    try:
        em.evaluate(kicker, walker, label, matches=args.matches, runs=args.runs, num_envs=envs, seed=seed,
                    base_port=args.base_port, out=args.out, work=work)
    finally:
        em.Policy = ORIGINAL
    (work / "walker.json").write_text(json.dumps(dict(arm=arm, seed=seed, parts=walks)))
    print(f"{label}: arm {arm}, seed {seed}, {envs} players, {time.time() - started:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------------- recording

def record_part(part: dict, policies: dict, folder: Path, worker_id: int, base_port: int, match_seconds: float,
                settings: str = "long") -> None:
    """
    One part with the arena recorder on (ArenaBatch: "-arena prefix long N seconds seed -recordArena"; "long" leaves
    every brain switch as the match evaluation has it; further comma-separated keys of ArenaOptions.cs, such as
    "long,meet,receive", turn switches on). It differs from evaluate_match's matches in one thing: at each match's first
    kick-off the defending pair stands up to 0.4 m to the side.
    """
    seed, matches = part["seed"], part["matches"]
    path = folder / f"part_{seed}.json"
    prefix = folder / f"arena_{seed}"
    replay, control = Path(f"{prefix}_replay.json"), Path(f"{prefix}.control")
    kicks_file = folder / f"kicks_{seed}.json"
    if kicks_file.exists() and replay.exists():
        return
    for old in (path, replay, kicks_file):
        old.unlink(missing_ok=True)

    def go():
        tmp = Path(f"{control}.tmp")
        tmp.write_text("go")
        try:
            tmp.replace(control)
        except PermissionError:
            pass

    go()
    engine = em.EngineConfigurationChannel()
    engine.set_configuration_parameters(time_scale=4, target_frame_rate=-1, capture_frame_rate=60)
    env = em.UnityEnvironment(
        file_name=str(em.PLAYER), worker_id=worker_id, base_port=base_port, seed=seed,
        side_channels=[engine, em.StatsSideChannel()], no_graphics=True, timeout_wait=120, log_folder=str(folder),
        additional_args=["-job-worker-count", "1", "-matchEval", str(path), str(matches), f"{match_seconds:g}", str(seed),
                         "-arena", str(prefix), settings, str(matches), f"{match_seconds:g}", str(seed), "-recordArena"])
    noise = {name: torch.Generator().manual_seed(seed * len(em.BEHAVIORS) + i) for i, name in enumerate(em.BEHAVIORS)}
    episodes, tick, touched = {}, 0, time.time()
    try:
        env.reset()
        while True:
            if replay.exists() and em.complete(path, matches):
                break
            walkers_asked = False
            for name in list(env.behavior_specs):
                decision, terminal = env.get_steps(name)
                behavior = name.split("?")[0]
                if behavior == "HumanoidKick":
                    for steps in (terminal, decision):
                        for row, agent in enumerate(steps.agent_id):
                            # the last 12 observations: ball (3), its velocity / 10 (3), asked direction (3),
                            # asked speed / 20, kicked already, distance ball to target / 20
                            episodes.setdefault(int(agent), []).append(
                                [tick] + [round(float(x), 6) for x in steps.obs[0][row][-12:]])
                if len(decision):
                    walkers_asked |= behavior == "Humanoid"
                    env.set_actions(name, em.ActionTuple(continuous=policies[behavior].act(decision.obs[0], noise[behavior])))
            tick += walkers_asked                  # one tick = 0.1 s of game time (walkers decide in phase)
            if time.time() - touched > 5:
                go()
                touched = time.time()
            try:
                env.step()
            except Exception:                      # the player quits itself after writing the recording
                if replay.exists() and em.complete(path, matches):
                    break
                raise
            if tick > matches * (match_seconds + 60) * 10 * 3:
                raise RuntimeError(f"seed {seed}: the matches did not finish")
    finally:
        try:
            em.close_game(env)
        except Exception as error:                 # it may be gone already
            print(f"closing seed {seed}: {error!r}")
    kicks_file.write_text(json.dumps(dict(seed=seed, matches=matches, episodes=list(episodes.values()))))


def record(args) -> None:
    kicker, walker = Path(args.kicker).resolve(), Path(args.walker).resolve()
    for label, arm, seed in zip(args.labels, args.arms, args.seeds):
        folder = Path(args.work).resolve() / label
        folder.mkdir(parents=True, exist_ok=True)
        lock = threading.Lock()
        kick_scale, walk_scale = ARMS[arm]
        walks = {}
        policies = {"Humanoid": Probe(walker, walk_scale, walks, lock), "HumanoidKick": Probe(kicker, kick_scale, None, lock)}
        parts = em.plan(label, 1, args.matches, 4, seed)
        envs = players_now(args.num_envs)
        started = time.time()

        def job(i_part):
            i, part = i_part
            for attempt in range(3):
                try:
                    record_part(part, policies, folder, i + attempt * len(parts), args.base_port, 180.0, args.settings)
                    return
                except Exception as error:
                    print(f"seed {part['seed']}: attempt {attempt + 1} failed: {error!r}", flush=True)
                    if attempt == 2:
                        raise

        with ThreadPoolExecutor(envs) as pool:
            list(pool.map(job, enumerate(parts)))
        print(f"recorded {label}: arm {arm}, {args.matches} matches, {envs} players, {time.time() - started:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------------- the arms' table

MEASURES = [  # name, numerator, denominator (None: per match)
    ("goals/match", lambda m: m["whiteGoals"] + m["redGoals"], None),
    ("own goals/match", lambda m: m["ownGoals"], None),
    ("kick-off own goals/match", lambda m: m["kickOffOwnGoals"], None),
    ("kick-off passes/match", lambda m: m["kickOffPasses"], None),
    ("kick-off pass completion", lambda m: m["kickOffPassesCompleted"], lambda m: m["kickOffPasses"]),
    ("passes/match", lambda m: m["passes"], None),
    ("passes completed share", lambda m: m["passesCompleted"], lambda m: m["passes"]),
    ("passes completed/match", lambda m: m["passesCompleted"], None),
    ("shots/match", lambda m: m["shots"], None),
    ("shots on target share", lambda m: m["shotsOnTarget"], lambda m: m["shots"]),
    ("shots on target/match", lambda m: m["shotsOnTarget"], None),
    ("kicks/match", lambda m: m["kicks"], None),
    ("kick score", lambda m: m["kickScoreSum"], lambda m: m["kicksTouched"]),
    ("touch rate", lambda m: m["kicksTouched"], lambda m: m["kicks"]),
    ("falls/player-minute", lambda m: m["falls"], lambda m: m["playerMinutes"]),
    ("drop balls/match", lambda m: m["dropBalls"], None),
    ("touches/match", lambda m: m["touches"], None),
]


def ratio(tops, bottoms):
    """Ratio of sums with a standard error from the spread between the clusters."""
    n, total = len(tops), sum(bottoms)
    value = sum(tops) / total
    return value, math.sqrt(n / (n - 1) * sum((a - value * b) ** 2 for a, b in zip(tops, bottoms))) / total


def load_arm(labels: list, work: Path):
    """Every match of these labels' reports, and the walker sums of every part."""
    matches, walkers = [], []
    for label in labels:
        for path in sorted(RESULTS.glob(f"{label}_r*_eval.json")):
            matches += json.loads(path.read_text(encoding="utf-8-sig"))["perMatch"]
        file = work / label / "walker.json"
        if file.exists():
            walkers += list(json.loads(file.read_text())["parts"].values())
    return matches, walkers


def measures_of(matches: list, walkers: list) -> dict:
    out = {}
    for name, of, over in MEASURES:
        out[name] = ratio([of(m) for m in matches], [over(m) if over else 1 for m in matches])
    if walkers:
        for name, a, b in (("walker asked speed (m/s)", "asked", "walking"), ("walker speed (m/s)", "speed", "walking"),
                           ("speed / asked", "speed", "asked"), ("speed along asked / asked", "along", "asked"),
                           ("share nearly standing when asked to walk", "slow", "walking"),
                           ("share of walker time lying down", "down", "decisions")):
            tops = [w["decisions"] - w["up"] if a == "down" else w[a] for w in walkers]
            out[name] = ratio(tops, [w[b] for w in walkers])
    return out


def distinct(matches: list) -> int:
    """Matches that differ in anything recorded."""
    return len({json.dumps({k: v for k, v in m.items() if k not in ("match", "scenarioSeed")}, sort_keys=True) for m in matches})


def report(args) -> None:
    """Every arm against the first: value +- 95% and the difference with its interval. An arm is label[+label2]."""
    work = Path(args.work).resolve()
    arms = {}
    for spec in args.labels:
        matches, walkers = load_arm(spec.split("+"), work)
        arms[spec] = (measures_of(matches, walkers), matches)
    first = args.labels[0]
    for spec, (_, matches) in arms.items():
        goals = [m["whiteGoals"] + m["redGoals"] for m in matches]
        kicks = [m["kicks"] for m in matches]
        print(f"{spec}: {len(matches)} matches, {distinct(matches)} distinct; SD between matches: goals {np.std(goals, ddof=1):.2f}, "
              f"kicks {np.std(kicks, ddof=1):.2f}, touches {np.std([m['touches'] for m in matches], ddof=1):.2f}")
    names = list(arms[first][0])
    print("| measure | " + " | ".join(args.labels) + " |")
    print("|---|" + "---|" * len(args.labels))
    for name in names:
        base, base_se = arms[first][0][name]
        cells = [f"{base:.3f} ±{1.96 * base_se:.3f}"]
        for spec in args.labels[1:]:
            if name not in arms[spec][0]:
                cells.append("-")
                continue
            value, se = arms[spec][0][name]
            d, sd = value - base, math.hypot(se, base_se)
            z = d / sd if sd else 0.0
            cells.append(f"{value:.3f}; {d:+.3f} [{d - 1.96 * sd:+.3f}, {d + 1.96 * sd:+.3f}] z {z:+.1f}")
        print(f"| {name} | " + " | ".join(cells) + " |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Match experiments with the headless match player.")
    ap.add_argument("command", choices=["arms", "record", "report"])
    ap.add_argument("labels", nargs="*", help="arms / record: det_<arm>[2]; report: the arms to compare, the first is the reference")
    ap.add_argument("--kicker", default=str(em.ROOT / "results" / "forever_kicker_r0022" / "checkpoint.pt"))
    ap.add_argument("--walker", default=str(em.ROOT / "results" / "motor_steer_stand_v1" / "checkpoint.pt"))
    ap.add_argument("--work", required=True, help="folder for parts, recordings and walker sums")
    ap.add_argument("--out", default=str(RESULTS), help="arms: where the det_ reports go")
    ap.add_argument("--matches", type=int, default=20, help="arms: per report; record: per label")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--base-port", type=int, default=5600)
    ap.add_argument("--seed", type=int, default=em.SEED)
    ap.add_argument("--settings", default="long", help="record: ArenaOptions keys; keep long")
    ap.add_argument("--arms", nargs="+", help="record: the arm of each label")
    ap.add_argument("--seeds", nargs="+", type=int, help="record: the seed of each label")
    args = ap.parse_intermixed_args(argv)
    torch.set_num_threads(1)
    if args.command == "report":
        report(args)
    elif args.command == "arms":
        for label in args.labels:
            if not label.startswith("det_"):
                ap.error("labels must start with det_")
            run_arm(label[4:].rstrip("0123456789"), label, args, args.seed)
    else:
        args.arms = args.arms or ["base"] * len(args.labels)
        args.seeds = args.seeds or [args.seed + 1000 * i for i in range(len(args.labels))]
        record(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
