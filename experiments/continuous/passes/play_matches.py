"""
match_arms.py's "play" for the pass work: MatchEvalPlayer4, the adopted kicker and walker, two players at most, and a
control file that says "pause" while the health log shows under 3 GB free (the players wait between decisions).

    .venv\\Scripts\\python.exe experiments\\continuous\\passes\\play_matches.py --work <folder> --matches 60 --seed 61000001 ^
        --arm pa_base=smooth,steady,shots=0.25 --arm pa_recv=smooth,steady,shots=0.25,recv=1.38/0.2/0.3/0/0.2/0.25
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import match_arms as ma  # noqa: E402
from machine import PAUSE_GB, free_gb  # noqa: E402

em = ma.em
PLAYER = em.ROOT / "UnityProject" / "Builds" / "MatchEvalPlayer4" / "MatchEvalPlayer4.exe"
KICKER = em.ROOT / "results" / "forever_kicker_r0041" / "checkpoint.pt"
WALKER = em.ROOT / "results" / "forever_walker_r0035" / "checkpoint.pt"


def watch(control: Path, stop: threading.Event) -> None:
    last = ""
    while not stop.is_set():
        order = "pause" if free_gb() < PAUSE_GB else "go"
        control.write_text(order)      # every time: an order two minutes old reads as "stop" (ppo_trainer.read_control)
        if order != last:
            print(f"{time.strftime('%H:%M:%S')} {order}: {free_gb():.1f} GB free", flush=True)
            last = order
        stop.wait(10)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="folder for parts and logs (temporary)")
    ap.add_argument("--arm", action="append", required=True, help="name=flags (the game's and the arm's)")
    ap.add_argument("--matches", type=int, default=60)
    ap.add_argument("--part-matches", type=int, default=4, help="matches one player plays on one seed (1: a seed per match)")
    ap.add_argument("--seed", type=int, default=12_000_001)
    ap.add_argument("--base-port", type=int, default=6300)
    ap.add_argument("--num-envs", type=int, default=2, choices=(1, 2))
    ap.add_argument("--env", default=str(PLAYER), help="the built match player")
    args = ap.parse_args(argv)
    em.torch.set_num_threads(1)
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    control, stop = work / "control.txt", threading.Event()
    control.write_text("go")
    watcher = threading.Thread(target=watch, args=(control, stop), daemon=True)
    watcher.start()
    try:
        for spec in args.arm:
            name, _, flags = spec.partition("=")
            if (ma.REPORTS / f"arm_{name}_eval.json").exists():
                print(f"{name}: already played", flush=True)
                continue
            started = time.time()
            print(f"== {name}: {flags}", flush=True)
            ma.play(KICKER, WALKER, f"arm_{name}", flags, matches=args.matches, seed=args.seed, num_envs=args.num_envs,
                    base_port=args.base_port, work=work / name, player=Path(args.env), control=control, min_free_gb=PAUSE_GB,
                    part_matches=args.part_matches, resume=True)
            print(f"== {name}: {(time.time() - started) / 60:.0f} min", flush=True)
    finally:
        stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
