"""
The kick-off drill (KickOffDrill.cs) in MatchEvalPlayer4: only the kick-off, from the whistle until the pass is completed,
lost or 6 s have passed, then the next one, both teams playing as in a match with the game's own flags and mean actions.
An arm is name=flags, the flags added to the game's (MatchEvalRunner.ApplyFlags: recv, kospot, koaim, kospeed, koface).

    .venv\\Scripts\\python.exe experiments\\continuous\\passes\\kickoff_drill.py play --work <folder> --trials 500 --arm now= --arm recv=recv
    .venv\\Scripts\\python.exe experiments\\continuous\\passes\\kickoff_drill.py report --work <folder> now recv

Completion is the match's: kick-off passes completed over kick-off passes asked (a kick that misses and is asked again
counts again), so it compares with HumanoidMatchStats.kickOffPassesCompleted / kickOffPasses.

--run-on SECONDS plays each kick-off on for that long (or to a goal) instead, to see what follows the first touches (KickOffDrill.runOn,
in MatchEvalPlayer6 and later), and `after` reports it, both teams added up, each arm against the first:

    ... play --work <folder> --trials 400 --run-on 40 --env UnityProject/Builds/MatchEvalPlayer6/MatchEvalPlayer6.exe --arm base=recv --arm rest25=recv,rest=2.5
    ... after --work <folder> base rest25
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import evaluate_match as em  # noqa: E402
from machine import PAUSE_GB, free_gb  # noqa: E402

PLAYER = em.ROOT / "UnityProject" / "Builds" / "MatchEvalPlayer4" / "MatchEvalPlayer4.exe"
FLAGS = "smooth,steady,shots=0.25"                 # the game as saved
KICKER = em.ROOT / "results" / "forever_kicker_r0041" / "checkpoint.pt"
WALKER = em.ROOT / "results" / "forever_walker_r0035" / "checkpoint.pt"


def done(path: Path) -> bool:
    try:
        return path.read_text().rstrip().endswith("DONE")
    except OSError:
        return False


def play_part(policies: dict, flags: str, path: Path, trials: int, seed: int, worker: int, args) -> None:
    path.unlink(missing_ok=True)
    engine = em.EngineConfigurationChannel()
    engine.set_configuration_parameters(time_scale=20, target_frame_rate=-1, capture_frame_rate=60)
    env = em.UnityEnvironment(file_name=str(args.env), worker_id=worker, base_port=args.base_port, seed=seed,
                              side_channels=[engine, em.StatsSideChannel()], no_graphics=True, timeout_wait=120,
                              log_folder=str(path.parent),
                              additional_args=["-job-worker-count", "1", "-kickOffDrill", str(path), str(trials), str(seed)]
                                              + ([str(args.run_on)] if args.run_on else []) + ["-matchFlags", flags])
    noise = {name: em.torch.Generator().manual_seed(seed * 2 + i) for i, name in enumerate(em.BEHAVIORS)}
    try:
        env.reset()
        step = 0
        while True:
            for name in list(env.behavior_specs):
                decision, _ = env.get_steps(name)
                if len(decision):
                    behavior = name.split("?")[0]
                    env.set_actions(name, em.ActionTuple(continuous=policies[behavior].act(decision.obs[0], noise[behavior])))
            if step % 50 == 0 and done(path):
                break
            while step % 20 == 0 and free_gb() < PAUSE_GB:          # other work on the machine goes first
                time.sleep(10)
            try:
                env.step()
            except Exception:                                       # the player quits itself after the last row
                if done(path):
                    break
                raise
            step += 1
            if step > trials * max(200, int(args.run_on * 100)):
                raise RuntimeError(f"seed {seed}: the drill did not finish")
    finally:
        try:
            em.close_game(env)
        except Exception as error:                                  # it may be gone already
            print(f"closing seed {seed}: {error!r}")


def play(args) -> None:
    mean = "steady" in FLAGS.split(",")
    policies = {"Humanoid": em.Policy(args.walker, mean), "HumanoidKick": em.Policy(args.kicker, mean)}
    jobs = []
    for spec in args.arm:
        name, _, extra = spec.partition("=")
        folder = Path(args.work).resolve() / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "flags.txt").write_text(",".join(f for f in (FLAGS, extra) if f))
        for k in range(math.ceil(args.trials / args.part)):
            seed = args.seed + k
            jobs.append((name, ",".join(f for f in (FLAGS, extra) if f), folder / f"part_{seed}.csv",
                         min(args.part, args.trials - k * args.part), seed))
    lock, ports, started = threading.Lock(), iter(range(10000)), time.time()

    def run(job):
        name, flags, path, trials, seed = job
        if done(path):
            return
        for attempt in range(3):
            while free_gb() < PAUSE_GB + 0.5:
                time.sleep(10)
            with lock:
                worker = next(ports) % 40
            try:
                play_part(policies, flags, path, trials, seed, worker, args)
                print(f"{name} seed {seed}: {trials} kick-offs, {time.time() - started:.0f} s", flush=True)
                return
            except Exception as error:
                print(f"{name} seed {seed}: attempt {attempt + 1} failed: {error!r}", flush=True)
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(args.num_envs) as pool:
        list(pool.map(run, jobs))


def rows_of(folder: Path) -> list:
    rows = []
    for path in sorted(folder.glob("part_*.csv")):
        if done(path):
            with open(path, newline="") as f:
                rows += [dict(r, seed=path.stem) for r in csv.DictReader(f) if r["trial"] != "DONE"]
    return rows


def ratio(tops, bottoms, rng, draws=4000):
    """Sum of tops over sum of bottoms with a 95% bootstrap interval over the kick-offs."""
    tops, bottoms = np.asarray(tops, float), np.asarray(bottoms, float)
    i = rng.integers(0, len(tops), (draws, len(tops)))
    low, high = np.percentile(tops[i].sum(1) / np.maximum(bottoms[i].sum(1), 1e-9), [2.5, 97.5])
    return tops.sum() / max(bottoms.sum(), 1e-9), low, high


def stats(rows):
    asked = [int(r["asked"]) for r in rows]
    completed = [r["outcome"] == "completed" for r in rows]
    return asked, completed


def report(args) -> None:
    rng = np.random.default_rng(1)
    base = None
    print("| arm | kick-offs | completed / passes | share [95%] | difference from first [95%] | lost | timeout | no kick | own threat | own goals (kick-off) | receiver fell | ball speed 10/50% |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in args.arms:
        rows = []
        for part in name.split("+"):
            rows += rows_of(Path(args.work).resolve() / part)
        if not rows:
            print(f"| {name} | - |")
            continue
        asked, completed = stats(rows)
        value, low, high = ratio(completed, asked, rng)
        diff = "-"
        if base is None:
            base = (np.asarray(completed, float), np.asarray(asked, float))
        else:
            n = 4000
            i = rng.integers(0, len(rows), (n, len(rows)))
            j = rng.integers(0, len(base[0]), (n, len(base[0])))
            a = np.asarray(completed, float)[i].sum(1) / np.asarray(asked, float)[i].sum(1)
            b = base[0][j].sum(1) / base[1][j].sum(1)
            d_low, d_high = np.percentile(a - b, [2.5, 97.5])
            diff = f"{value - base[0].sum() / base[1].sum():+.3f} [{d_low:+.3f}, {d_high:+.3f}]"
        count = lambda o: sum(r["outcome"] == o for r in rows)                       # noqa: E731
        speeds = [float(r["speed"]) for r in rows if float(r["speed"]) > 0]
        print(f"| {name} | {len(rows)} | {sum(completed)}/{sum(asked)} | {value:.3f} [{low:.3f}, {high:.3f}] | {diff} | "
              f"{count('lost') + count('out')} | {count('timeout')} | {count('nokick')} | {sum(int(r['ownThreat']) for r in rows)} | "
              f"{sum(int(r['ownGoals']) for r in rows)} ({sum(int(r['kickOffOwnGoals']) for r in rows)}) | "
              f"{sum(int(r['receiverFell']) for r in rows)} | "
              + (f"{np.percentile(speeds, 10):.1f} / {np.median(speeds):.1f} |" if speeds else "- |"))


# (row title, top, bottom, scale): sum of the top field over the sum of the bottom one, both teams added up. The first is close_control.md's
# measure; a row whose fields a drill file lacks (an older player) is left out.
AFTER = [("own kick within 15 s of a first touch", "firstTouchKicks15", "firstTouches15", 1),
         ("own kick within 8 s of a first touch", "firstTouchKicks", "firstTouches", 1),
         ("next touch own", "firstTouchKept", "firstTouches", 1),
         ("shot on target or goal for, within 20 s", "firstTouchOnFor", "firstTouches", 1),
         ("opponents' shot on target or goal, within 20 s", "firstTouchOnAgainst", "firstTouches", 1),
         ("first touches a minute", "firstTouches", "seconds", 60),
         ("kicks a minute", "kicks", "seconds", 60),
         ("shots on target a minute", "shotsOnTarget", "seconds", 60),
         ("goals a minute", "goals", "seconds", 60),
         ("own goals a minute", "ownGoals", "seconds", 60),
         ("falls a minute", "falls", "seconds", 60),
         ("metres walked a kick", "walked", "kicks", 1),
         ("circling a still ball, s a minute", "circling", "seconds", 60),
         ("team mates within 1.5 m, s a minute", "together", "seconds", 60),
         ("team mates sent to one spot, s a minute", "sameTarget", "seconds", 60),
         # the what-ifs, to see that each happened (HumanoidMatch.whatIf, ScriptedFootballBrain.whatIfKickRoll)
         ("what-ifs per first touch", "whatIfs", "firstTouches", 1),
         ("ball speed a step after a what-if, m/s", "whatIfSpeed", "whatIfs", 1),
         ("what-ifs dropped a minute", "whatIfDropped", "seconds", 60),
         ("placed rolls cut by another player, per what-if", "whatIfCut", "whatIfs", 1),
         ("placed rolls cut by the first toucher, per what-if", "whatIfCutOwn", "whatIfs", 1),
         ("rolling-ball kicks a minute", "rollingKicks", "seconds", 60),
         ("ball speed before a rolling-ball kick, m/s", "rollingKickSpeed", "rollingKicks", 1),
         ("ball speed a step after it, m/s", "rollingKickAfter", "rollingKicks", 1)]


def columns(rows) -> dict:
    """Field -> one value per kick-off, white and red added; 'together' and 'sameTarget' are counted once per player of a pair."""
    fields = [k[len("white_"):] for k in rows[0] if k.startswith("white_")]
    out = {f: np.array([float(r["white_" + f]) + float(r["red_" + f]) for r in rows]) for f in fields}
    out["seconds"] = np.array([float(r["seconds"]) for r in rows])
    return out


def after(args) -> None:
    rng = np.random.default_rng(1)
    arms = {}
    for name in args.arms:
        rows = []
        for part in name.split("+"):
            rows += rows_of(Path(args.work).resolve() / part)
        if not rows:
            sys.exit(f"{name}: no finished parts")
        arms[name] = columns(rows)
    draws = {name: rng.integers(0, len(a["seconds"]), (4000, len(a["seconds"]))) for name, a in arms.items()}
    base = args.arms[0]
    print("| measure | " + " | ".join(args.arms) + " |")
    print("|---" * (len(args.arms) + 1) + "|")
    print("| kick-offs, first touches | " + " | ".join(f"{len(a['seconds'])}, {a['firstTouches'].sum():.0f}" for a in arms.values()) + " |")
    if all("firstTouches15" in a for a in arms.values()):
        print("| first touches followed 15 s (or to a stop) | " + " | ".join(f"{a['firstTouches15'].sum():.0f}" for a in arms.values()) + " |")
    for title, top, bottom, scale in AFTER:
        if not all(top in a and bottom in a for a in arms.values()):
            continue
        cells, resampled = [], {}
        for name, a in arms.items():
            value = scale * a[top].sum() / max(a[bottom].sum(), 1e-9)
            r = resampled[name] = scale * a[top][draws[name]].sum(1) / np.maximum(a[bottom][draws[name]].sum(1), 1e-9)
            if name == base:
                cells.append(f"{value:.3g}")
            else:
                first = arms[base]
                low, high = np.percentile(r - resampled[base], [2.5, 97.5])
                difference = value - scale * first[top].sum() / max(first[bottom].sum(), 1e-9)
                cells.append(f"{value:.3g} ({difference:+.3g} [{low:+.2g}, {high:+.2g}])")
        print(f"| {title} | " + " | ".join(cells) + " |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play")
    p.add_argument("--work", required=True)
    p.add_argument("--arm", action="append", required=True, help="name=flags added to the game's")
    p.add_argument("--trials", type=int, default=500)
    p.add_argument("--part", type=int, default=250, help="kick-offs one player plays (one seed)")
    p.add_argument("--run-on", type=float, default=0.0, help="seconds to play each kick-off on (0: the kick-off pass only)")
    p.add_argument("--seed", type=int, default=51_000_001)
    p.add_argument("--num-envs", type=int, default=2)       # two at most: the laptop froze on more beside training
    p.add_argument("--base-port", type=int, default=6200)
    p.add_argument("--env", default=str(PLAYER))
    p.add_argument("--kicker", default=str(KICKER))
    p.add_argument("--walker", default=str(WALKER))
    for command in ("report", "after"):
        r = sub.add_parser(command)
        r.add_argument("--work", required=True)
        r.add_argument("arms", nargs="+")
    args = ap.parse_args(argv)
    if args.command == "report":
        report(args)
    elif args.command == "after":
        after(args)
    else:
        em.torch.set_num_threads(1)
        play(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
