"""Train a tactical policy (tabular Q-learning or DQN) on the toy football environment.

    .venv\\Scripts\\python.exe -m training.tactics.train --config config/tactics/q_learning.yaml \\
        --seed 1 --run-id q_seed1

Writes ``experiments/tactics/<run-id>/``: config copy, ``manifest.json``, ``metrics.jsonl``,
the model and ``model_meta.json``.  Training scenario seeds come from the train range
only; periodic validation uses the tuning range; the final test range is never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import yaml

from training.tactics import metrics
from training.tactics import q_learning as ql
from training.tactics.actions import N_ACTIONS, valid_actions
from training.tactics.evaluate import make_baseline, run_matchup, summarize
from training.tactics.policies import QTablePolicy
from training.tactics.state import N_BINS, N_BINS_V2, discretize
from training.tactics.toy_env import ToyFootball, physics_for, play_episode

EXPERIMENTS = os.path.join("experiments", "tactics")


def make_opponent(name: str, episode: int, pool=None, rng=None):
    if name in ("scripted", "random"):
        return make_baseline(name)
    if name == "mixed":   # half scripted, half random: a simple opponent mixture
        return make_baseline("scripted" if episode % 2 == 0 else "random")
    raise ValueError(name)


def seed_from_scripted(table: ql.QTable, version: int, env, bonus: float, episodes: int, seed: int) -> None:
    """Warm start: play the scripted policy against itself and give the action it picks most often in every state a head start
    (``bonus``), so learning starts from the scripted behaviour and only departs from it where the reward says it pays."""
    import collections
    from training.tactics.scripted import ScriptedPolicy
    counts = collections.defaultdict(collections.Counter)

    class Recorder:
        name = "scripted-recorder"

        def __init__(self):
            self.inner = ScriptedPolicy()

        def reset(self, e=0):
            pass

        def choose(self, st, valid, rng):
            a = self.inner.choose(st, valid, rng)
            counts[discretize(st, version)][a] += 1
            return a

    base = metrics.SEED_RANGES["train"][0] + seed * 1_000_000 + 900_000
    for ep in range(episodes):
        play_episode(env, [Recorder(), Recorder()], base + ep, kickoff_team=ep % 2)
    for b, c in counts.items():
        table.Q[b, c.most_common(1)[0][0]] = bonus


def train_q(cfg: dict, seed: int, run_dir: str) -> dict:
    qc, ec = cfg["q"], cfg["env"]
    env = ToyFootball(ec["match_seconds"], ec["score_limit"], ec["gamma"], physics_for(ec.get("profile")))
    version = cfg.get("state_version", 1)
    table = ql.QTable(N_BINS if version == 1 else N_BINS_V2, N_ACTIONS)
    pol = QTablePolicy(table, tie_seed=seed, tie_break="seeded", version=version)   # seeded ties while exploring
    if cfg.get("init") == "scripted":
        seed_from_scripted(table, version, env, cfg.get("init_bonus", 0.3), cfg.get("init_episodes", 400), seed)
    log = open(os.path.join(run_dir, "metrics.jsonl"), "w", encoding="utf-8")
    t0 = time.time()
    base = metrics.SEED_RANGES["train"][0] + seed * 1_000_000
    tune_seeds = [metrics.SEED_RANGES["tune"][0] + i for i in range(cfg.get("eval_matches", 40))]
    recent = []
    for ep in range(cfg["episodes"]):
        pol.epsilon = ql.epsilon_decay(ep, qc["eps0"], qc["eps_decay"], qc["eps_min"])
        side = (ep // 2) % 2

        def on_transition(r):
            table.update(discretize(r["s"], version), r["a"], r["R"], discretize(r["s2"], version), valid_actions(r["mask2"]),
                         qc["alpha"], qc["gamma"], terminated=r["terminated"], k=r["k"])

        pols = [None, None]
        pols[side], pols[1 - side] = pol, make_opponent(cfg["opponent"], ep)
        res = play_episode(env, pols, base + ep, kickoff_team=ep % 2, learners=(side,),
                           on_transition=on_transition)
        recent.append(res["score"][side] - res["score"][1 - side])
        if (ep + 1) % cfg["eval_every"] == 0:
            pol.epsilon = 0.0
            tune = summarize(run_matchup(pol, make_baseline("scripted"), tune_seeds,
                                         ec["match_seconds"], ec["score_limit"], ec.get("profile")), "tune vs scripted")
            row = {"episode": ep + 1, "epsilon": ql.epsilon_decay(ep, qc["eps0"], qc["eps_decay"], qc["eps_min"]),
                   "train_goal_diff_recent": float(np.mean(recent[-cfg["eval_every"]:])),
                   "tune_goal_diff_vs_scripted": tune["goal_diff_mean"],
                   "visited_state_actions": int((table.visits > 0).sum()), "wall_s": round(time.time() - t0, 1)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
    log.close()
    pol.epsilon = 0.0
    pol.save(os.path.join(run_dir, "q_policy.json"))
    return {"type": "q", "file": "q_policy.json", "env_steps": int(table.visits.sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite an existing run directory")
    ap.add_argument("--episodes", type=int, default=None, help="override the config (smoke tests)")
    ap.add_argument("--resume", action="store_true", help="continue a DQN run from its checkpoint")
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.episodes:
        cfg["episodes"] = args.episodes
    run_dir = os.path.join(EXPERIMENTS, args.run_id)
    if os.path.exists(run_dir) and not args.force and not args.resume:
        print(f"{run_dir} exists; pass --force to overwrite", file=sys.stderr)
        return 1
    os.makedirs(run_dir, exist_ok=True)
    if not args.resume:
        shutil.copy(args.config, os.path.join(run_dir, "config.yaml"))
    np.random.seed(args.seed)
    if cfg["algo"] == "q":
        meta = train_q(cfg, args.seed, run_dir)
    elif cfg["algo"] == "q_selfplay":
        from training.tactics.marl import train_selfplay_q
        meta = train_selfplay_q(cfg, args.seed, run_dir)
    else:
        from training.tactics.dqn import train_dqn
        meta = train_dqn(cfg, args.seed, run_dir, resume=args.resume)
    with open(os.path.join(run_dir, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    manifest = metrics.run_manifest(
        run_id=args.run_id, config=cfg, config_path=args.config, train_seed=args.seed,
        trainer=cfg["algo"], scenario_seed_ranges=metrics.SEED_RANGES,
        artifacts={"model": os.path.join(run_dir, meta["file"])},
        extra={"opponent": cfg["opponent"], "env_steps": meta.get("env_steps"),
               "evaluation_policy_mode": "greedy, epsilon=0, lowest-index tie-breaking (same as Unity)"})
    with open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print("done:", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
