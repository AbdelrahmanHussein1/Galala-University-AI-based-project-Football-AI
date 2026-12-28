"""
Records matches of the game as it plays (match_experiments.record_part: ball and player paths at 10 Hz, and what every
kicker was asked for) for pass_diagnosis.py.

record_part was written for the player without match flags. Here it gets the player that takes them, with the game's own
(smooth, steady, shots=0.25; mean actions) or with --flags, and the arena settings that keep smoothPlay on: ArenaOptions sets every brain
switch from those keys, so "long" alone would switch it off again.

    .venv\\Scripts\\python.exe experiments\\continuous\\passes\\record_passes.py --out <folder> --matches 80
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import evaluate_match as em  # noqa: E402
import match_experiments as me  # noqa: E402
from machine import PAUSE_GB, free_gb  # noqa: E402

ARENA = "long,space,break,short"                 # smoothPlay as ArenaOptions spells it
FLAGS = "smooth,steady,shots=0.25"


def wait_for_memory(need_gb: float) -> None:
    while free_gb() < need_gb:
        time.sleep(10)


def pausing(env, folder: Path):
    """The player stands still (no step is sent) while free memory is under PAUSE_GB: other work on the machine goes first."""
    step = env.step

    def careful(*a, **kwargs):
        if free_gb() < PAUSE_GB:
            wait_for_memory(PAUSE_GB + 0.2)
            for control in folder.glob("arena_*.control"):        # the player stops its clock on an order older than 30 s
                try:
                    control.write_text("go")
                except OSError:
                    pass
        return step(*a, **kwargs)

    env.step = careful
    return env


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--matches", type=int, default=80)
    ap.add_argument("--seed", type=int, default=41_000_001)
    ap.add_argument("--num-envs", type=int, default=2, choices=(1, 2))
    ap.add_argument("--flags", default=FLAGS, help="the match flags, the game's by default")
    ap.add_argument("--base-port", type=int, default=6100)
    ap.add_argument("--player", default=str(em.ROOT / "UnityProject" / "Builds" / "MatchEvalPlayer3" / "MatchEvalPlayer3.exe"))
    ap.add_argument("--kicker", default=str(em.ROOT / "results" / "forever_kicker_r0041" / "checkpoint.pt"))
    ap.add_argument("--walker", default=str(em.ROOT / "results" / "forever_walker_r0035" / "checkpoint.pt"))
    args = ap.parse_args(argv)
    em.torch.set_num_threads(1)

    environment = em.UnityEnvironment

    def flagged(*a, **kwargs):
        kwargs["additional_args"] = [*kwargs["additional_args"], "-matchFlags", args.flags]
        return pausing(environment(*a, **kwargs), folder)

    em.UnityEnvironment = flagged
    em.PLAYER = Path(args.player)
    lock = threading.Lock()
    folder = Path(args.out).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    policies = {"Humanoid": me.Probe(args.walker, 0.0, None, lock), "HumanoidKick": me.Probe(args.kicker, 0.0, None, lock)}
    parts = em.plan("passes", 1, args.matches, 4, args.seed)

    def job(item):
        i, part = item
        for attempt in range(3):
            wait_for_memory(PAUSE_GB + 0.3)
            try:
                me.record_part(part, policies, folder, i + attempt * len(parts), args.base_port, 180.0, ARENA)
                print(f"seed {part['seed']} done", flush=True)
                return
            except Exception as error:
                print(f"seed {part['seed']}: attempt {attempt + 1} failed: {error!r}", flush=True)
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(args.num_envs) as pool:
        list(pool.map(job, enumerate(parts)))
    print("recorded", args.matches, "matches in", folder, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
