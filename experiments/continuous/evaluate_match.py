"""
The official match evaluation without the Editor, for any kicker and walker checkpoint.

The matches run in MatchEvalPlayer (UnityProject: HeadlessBuild.BuildMatchEval, MatchEvalRunner), which plays as the
Editor's HumanoidMatchEvaluation does and writes the same report (ArenaReport.Build). Its eight agents take their actions
from here. Without --flags: the checkpoint's policy, SAMPLED from the noise of the part's seed, so a run repeats (the game
before steadyActions). With --flags (MatchEvalRunner.ApplyFlags, needs MatchEvalPlayer2) the player takes the game's opt-in
settings, "steady" serves the mean action as the game now does, and the report carries the flags:
"smooth,steady,shots=0.25" is the game as saved (HumanoidMatch.unity, smoothPlay on).

The matches of a label are cut into parts of --part-matches matches; one player plays one part with its own seed
(--seed + part number), --num-envs players at once. --num-envs changes only the speed, never the matches played.

    .venv\\Scripts\\python.exe experiments\\continuous\\evaluate_match.py --kicker results\\forever_kicker_r0012\\checkpoint.pt ^
        --walker results\\motor_steer_stand_v1\\checkpoint.pt --label forever_k0012_w0000 --matches 20 --runs 3 --num-envs 4

writes experiments/humanoid_match/forever_k0012_w0000_r1_eval.json, _r2, _r3 (with --runs 1: <label>_eval.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mlagents_envs.base_env import ActionTuple  # noqa: E402
from mlagents_envs.environment import UnityEnvironment  # noqa: E402
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel  # noqa: E402
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel  # noqa: E402

from training.evaluate_motor import load_policy  # noqa: E402
from training.ppo_trainer import close_game, read_control, to_game  # noqa: E402

PLAYER = ROOT / "UnityProject" / "Builds" / "MatchEvalPlayer" / "MatchEvalPlayer.exe"
SEED = 2_000_001                 # training seeds are below 900,000, the held-out drill's start at 1,000,001
BEHAVIORS = ("Humanoid", "HumanoidKick")                     # the walker's and the kicker's
PLAYER_GB = 0.3                  # measured: a player 0.2 GB


class Stopped(Exception):
    """The control file says stop."""


class Policy:
    """A checkpoint's policy as the game runs its exported model in a match: a sample, clipped to the action range."""

    def __init__(self, checkpoint, mean=False):
        self.mean = mean                             # the match flag "steady": the mean action, not a sample
        self.actor = load_policy(checkpoint)
        self.obs_size = self.actor.body[0].in_features
        self.std = self.actor.log_std.detach().clamp(-20, 2).exp()

    def act(self, obs: np.ndarray, noise: torch.Generator) -> np.ndarray:
        with torch.no_grad():
            mean = self.actor.action_mean(torch.as_tensor(obs))
            sample = mean if self.mean else mean + torch.randn(mean.shape, generator=noise) * self.std
        return to_game(sample.numpy()).astype(np.float32)


def plan(label: str, runs: int, matches: int, part_matches: int, seed: int) -> list:
    """Every part: {label (of its report), seed, matches}. Seeds are consecutive over all parts, so no two are alike."""
    parts = []
    for run in range(runs):
        name = label if runs == 1 else f"{label}_r{run + 1}"
        for start in range(0, matches, part_matches):
            parts.append(dict(label=name, seed=seed + len(parts), matches=min(part_matches, matches - start)))
    return parts


def fingerprint(kicker: Path, walker: Path, player: Path, match_seconds: float, flags: str = "") -> str:
    """Changes with a policy, the player build, the way the policies are served or the match length."""
    data = player.parent / (player.stem + "_Data")
    files = [kicker, walker, Path(__file__), *sorted(data.glob("Managed/FootballArena*.dll")), *sorted(data.glob("level*"))]
    digest = hashlib.sha256(f"{match_seconds:g}{flags}".encode())
    for f in files:
        digest.update(f.name.encode() + f.read_bytes())
    return digest.hexdigest()[:12]


def read_part(path: Path):
    """The part a player wrote, or None while there is no whole file."""
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def complete(path: Path, matches: int) -> bool:
    part = read_part(path)
    return bool(part) and bool(part.get("complete")) and len(part["matches"]) == matches


class Order:
    """The supervisor's control file (go / pause / stop), shared by the players' threads."""

    def __init__(self, path=None):
        self.path, self.stop = path, threading.Event()

    def wait(self) -> None:
        """Returns on "go", waits on "pause", raises Stopped on "stop" (or when another part has given up)."""
        while True:
            order = "stop" if self.stop.is_set() else read_control(self.path) if self.path else "go"
            if order == "stop":
                self.stop.set()
                raise Stopped()
            if order != "pause":
                return
            time.sleep(1.0)


def play_part(player: Path, policies: dict, part: dict, path: Path, worker_id: int, base_port: int, time_scale: float,
              match_seconds: float, order: Order, logs: Path, flags: str = "") -> None:
    """One player plays one part to its end; it writes the part file itself."""
    path.unlink(missing_ok=True)                       # an old run's file must not count as this one's
    engine = EngineConfigurationChannel()
    engine.set_configuration_parameters(time_scale=time_scale, target_frame_rate=-1, capture_frame_rate=60)
    env = UnityEnvironment(file_name=str(player), worker_id=worker_id, base_port=base_port, seed=part["seed"],
                           side_channels=[engine, StatsSideChannel()], no_graphics=True, timeout_wait=120, log_folder=str(logs),
                           additional_args=["-job-worker-count", "1", "-matchEval", str(path), str(part["matches"]),
                                            f"{match_seconds:g}", str(part["seed"]),
                                            *(["-matchFlags", flags] if flags else [])])
    noise = {name: torch.Generator().manual_seed(part["seed"] * len(BEHAVIORS) + i) for i, name in enumerate(BEHAVIORS)}
    served = dict.fromkeys(BEHAVIORS, 0)
    try:
        env.reset()
        # a decision is 0.1 s of game time; kick-offs and goal pauses add to the match, so 3x is far above any real one
        for step in range(int(part["matches"] * (match_seconds + 60) / 0.1 * 3)):
            for name in list(env.behavior_specs):      # the kicker's behaviour appears with the first kick
                decision, _ = env.get_steps(name)
                if len(decision) == 0:
                    continue
                behavior = name.split("?")[0]
                policy, obs = policies[behavior], decision.obs[0]
                if obs.shape[1] != policy.obs_size:
                    raise ValueError(f"{behavior}: the player gives {obs.shape[1]} observations, "
                                     f"the checkpoint takes {policy.obs_size}")
                env.set_actions(name, ActionTuple(continuous=policy.act(obs, noise[behavior])))
                served[behavior] += len(decision)
            if step % 20 == 0:
                if complete(path, part["matches"]):
                    break
                order.wait()
            env.step()
        else:
            raise RuntimeError(f"seed {part['seed']}: the matches did not finish")
        if not all(served.values()):
            raise RuntimeError(f"seed {part['seed']}: a policy was never asked: {served}")
    finally:
        close_game(env)


def merge(player: Path, out: Path, label: str, walk: str, kick: str, time_scale: float, parts: list, logs: Path) -> None:
    """The player itself builds the report from the parts, with the Editor evaluation's own code (ArenaReport.Build)."""
    out.unlink(missing_ok=True)
    log = logs / f"merge_{label}.log"
    subprocess.run([str(player), "-batchmode", "-nographics", "-logFile", str(log), "-matchEvalMerge", str(out), label,
                    walk, kick, f"{time_scale:g}", *map(str, parts)], timeout=180, check=False)
    if not out.exists():
        raise RuntimeError(f"No report for {label}; see {log}")


def summary(report: dict) -> str:
    share = lambda a, b: f"{report[a]}/{report[b]}"
    carries, on_target = report.get("carries", 0), report["shotsOnTarget"]
    per_both = on_target / max(1, report["shots"] + carries)     # a held-back shot is often a carry instead: count both
    return (f"{report['label']}: {report['matches']} matches, goals/match {report['goalsPerMatch']:.2f}, "
            f"kick score {report['meanKickScore']:.3f}, touched {share('kicksTouched', 'kicks')}, "
            f"passes {share('passesCompleted', 'passes')}, on target {share('shotsOnTarget', 'shots')}, "
            f"carries {carries}, on target per shot or carry {per_both:.3f}, "
            f"own goals {report['ownGoals']} (kick-off {report['kickOffOwnGoals']}), "
            f"falls/player-min {report['fallsPerPlayerMinute']:.3f}, drop balls {report['dropBalls']}")


def relative(path: Path) -> str:
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def evaluate(kicker: Path, walker: Path, label: str, matches: int = 20, runs: int = 1, num_envs: int = 1,
             seed: int = SEED, base_port: int = 5500, player: Path = PLAYER, out: Path = None, work: Path = None,
             part_matches: int = 4, time_scale: float = 20.0, match_seconds: float = 180.0, control=None,
             resume: bool = False, min_free_gb: float = 2.0, flags: str = "") -> list:
    """Plays every part and writes one report per run; returns the report paths."""
    kicker, walker, player = Path(kicker).resolve(), Path(walker).resolve(), Path(player).resolve()
    out = Path(out or ROOT / "experiments" / "humanoid_match").resolve()
    work = Path(work or out / "match_eval_work" / label).resolve()
    work.mkdir(parents=True, exist_ok=True)
    mean = "steady" in flags.split(",")
    policies = {"Humanoid": Policy(walker, mean), "HumanoidKick": Policy(kicker, mean)}
    key = fingerprint(kicker, walker, player, match_seconds, flags)
    parts = plan(label, runs, matches, part_matches, seed)
    for part in parts:
        part["path"] = work / f"part_{part['seed']}_{part['matches']}_{key}.json"
    todo = [(i, p) for i, p in enumerate(parts) if not (resume and complete(p["path"], p["matches"]))]
    order, busy, lock = Order(control), [0], threading.Lock()
    started, done = time.time(), []

    def run(indexed) -> None:
        i, part = indexed
        while True:                                        # no new player while memory is short and others still play
            order.wait()
            with lock:
                if busy[0] == 0 or psutil.virtual_memory().available / 2 ** 30 >= min_free_gb + PLAYER_GB:
                    busy[0] += 1
                    break
            time.sleep(5.0)
        try:
            for attempt in range(3):
                try:
                    play_part(player, policies, part, part["path"], i + attempt * len(parts), base_port, time_scale,
                              match_seconds, order, work, flags)
                    break
                except (Stopped, ValueError):
                    raise
                except Exception as error:                 # a crashed or hung player, a busy port
                    print(f"Seed {part['seed']} failed ({attempt + 1}/3): {type(error).__name__}: "
                          f"{str(error).strip()[:300]}", flush=True)
                    if attempt == 2:
                        raise
        except BaseException:
            order.stop.set()                               # the other players end theirs too
            raise
        finally:
            with lock:
                busy[0] -= 1
        done.append(part["matches"])
        print(f"{sum(done)}/{sum(p['matches'] for _, p in todo)} matches, "
              f"{sum(done) / (time.time() - started) * 60:.1f} per minute", flush=True)

    with ThreadPoolExecutor(max(1, num_envs)) as pool:
        futures = [pool.submit(run, item) for item in todo]
        errors = [f.exception() for f in futures]
    failures = [e for e in errors if e is not None]
    if failures:
        raise next((e for e in failures if not isinstance(e, Stopped)), failures[0])

    reports = []
    for name in dict.fromkeys(p["label"] for p in parts):
        report = out / f"{name}_eval.json"
        merge(player, report, name, relative(walker), relative(kicker), time_scale,
              [p["path"] for p in parts if p["label"] == name], work)
        if flags:       # in the report itself: results under different flags are never compared (train_forever.py)
            written = json.loads(report.read_text(encoding="utf-8-sig"))
            report.write_text(json.dumps({**written, "flags": flags}, indent=4), encoding="utf-8")
        print(summary(json.loads(report.read_text(encoding="utf-8-sig"))), flush=True)
        reports.append(report)
    return reports


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Headless match evaluation of a kicker and a walker checkpoint.")
    ap.add_argument("--kicker", required=True, help="the kicker's checkpoint.pt")
    ap.add_argument("--walker", required=True, help="the walker's checkpoint.pt")
    ap.add_argument("--label", required=True, help="the report's label; with --runs above 1, <label>_r1, <label>_r2, ...")
    ap.add_argument("--matches", type=int, default=20, help="matches per report")
    ap.add_argument("--runs", type=int, default=1, help="reports to write")
    ap.add_argument("--num-envs", type=int, default=1, help="players at once")
    ap.add_argument("--seed", type=int, default=SEED, help="the first part's seed; the others follow it")
    ap.add_argument("--base-port", type=int, default=5500)
    ap.add_argument("--env", default=str(PLAYER), help="the built MatchEvalPlayer")
    ap.add_argument("--out-folder", help="where the reports go (default experiments/humanoid_match)")
    ap.add_argument("--work-folder", help="parts and player logs (default <out-folder>/match_eval_work/<label>)")
    ap.add_argument("--part-matches", type=int, default=4,
                    help="matches one player plays before the next seed; keep it even (the kick-off alternates)")
    ap.add_argument("--time-scale", type=float, default=20.0)
    ap.add_argument("--match-seconds", type=float, default=180.0)
    ap.add_argument("--control", help="a file holding go, pause or stop (train_forever.py)")
    ap.add_argument("--resume", action="store_true", help="keep the parts an earlier run with the same inputs finished")
    ap.add_argument("--min-free-gb", type=float, default=2.0)
    ap.add_argument("--flags", default="", help="MatchEvalRunner's -matchFlags, e.g. steady,shots=0.25 (needs MatchEvalPlayer2)")
    args = ap.parse_args(argv)
    if min(args.matches, args.runs, args.num_envs, args.part_matches) < 1:
        ap.error("--matches, --runs, --num-envs and --part-matches must be at least 1")
    for path in (args.kicker, args.walker, args.env):
        if not Path(path).exists():
            ap.error(f"no file {path}")
    torch.set_num_threads(1)                               # tiny batches; the cores are for the players
    try:
        evaluate(args.kicker, args.walker, args.label, args.matches, args.runs, args.num_envs, args.seed, args.base_port,
                 args.env, args.out_folder, args.work_folder, args.part_matches, args.time_scale, args.match_seconds,
                 args.control, args.resume, args.min_free_gb, args.flags)
    except Stopped:
        print("Stopped by the control file.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
