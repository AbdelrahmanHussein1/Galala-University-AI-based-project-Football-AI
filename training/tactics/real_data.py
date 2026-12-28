"""Learn the tactical DQN from transitions recorded in the REAL Unity match.

Simulators were shown to mislead (the DQN that beat the scripted brain by +1.27 in the calibrated simulator lost by -1.62 in the real match), so the policy is
trained on what the match actually does.  Loop (experiments/humanoid_match/run_real_loop.sh):

    init    start from the simulator-trained network (a sensible prior) with an empty replay buffer
    update  add a JSON-lines file recorded by ``TacticalBrain.Dump`` (state, mask, action, discounted goal reward, k, next state, terminal),
            run gradient updates with the option-aware target  y = R + (1-d) * gamma^k * max_{a' legal} Q_target(s', a'),
            save the checkpoint and export ``dqn_net.json`` for Unity's DqnPolicy

    .venv\\Scripts\\python.exe -m training.tactics.real_data init   --run experiments/tactics/real/r1 --from experiments/tactics/du2_seed1
    .venv\\Scripts\\python.exe -m training.tactics.real_data update --run experiments/tactics/real/r1 --data experiments/tactics/real/r1/data_1.jsonl --steps 12000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Tuple

import numpy as np
import torch
import yaml

from training.tactics.actions import N_ACTIONS
from training.tactics.dqn import DQNAgent, DQNPolicy
from training.tactics.export_dqn_unity import layers_of
from training.tactics.state import N_FEATURES, SCHEMA_VERSION

UNITY_NET = os.path.join("UnityProject", "Assets", "StreamingAssets", "Tactics", "dqn_net.json")
CONFIG = os.path.join("config", "tactics", "dqn_unity2.yaml")


def load_config(overrides: dict = None) -> dict:
    with open(CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["dqn"].update({"lr": 1e-4, "warmup": 2000, "batch": 128, "target_sync": 500, "replay_capacity": 400_000})
    if overrides:
        cfg["dqn"].update(overrides)
    return cfg


def read_transitions(path: str) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def add_to_replay(agent: DQNAgent, rows: List[dict]) -> Tuple[int, float, int]:
    """Returns (n added, mean reward, number with a non-zero reward)."""
    nonzero, total = 0, 0.0
    for r in rows:
        assert len(r["s"]) == N_FEATURES and len(r["s2"]) == N_FEATURES and len(r["m"]) == N_ACTIONS
        agent.replay.add(np.asarray(r["s"], np.float32), np.asarray(r["m"], bool), int(r["a"]), float(r["R"]),
                         np.asarray(r["s2"], np.float32), np.asarray(r["m2"], bool), bool(r["d"]), int(r["k"]))
        agent.env_steps += 1
        total += r["R"]
        nonzero += r["R"] != 0
    return len(rows), total / max(1, len(rows)), nonzero


def write_unity_net(agent: DQNAgent, path: str = UNITY_NET, source: str = "real") -> None:
    pol = DQNPolicy(agent.online)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "n_features": N_FEATURES, "n_actions": N_ACTIONS, "source_run": source,
                   "layers": layers_of(pol)}, f)


def init_run(run: str, pretrained: str, overrides: dict = None) -> DQNAgent:
    os.makedirs(run, exist_ok=True)
    cfg = load_config(overrides)
    agent = DQNAgent(cfg, seed=1)
    if pretrained:
        pol = DQNPolicy.load(os.path.join(pretrained, "dqn_policy.pt"))
        agent.online.load_state_dict(pol.net.state_dict())
        agent.target.load_state_dict(pol.net.state_dict())
    agent.save_checkpoint(os.path.join(run, "checkpoint.pt"), {"iterations": 0})
    with open(os.path.join(run, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"pretrained": pretrained, "dqn": cfg["dqn"]}, f, indent=1)
    return agent


def update_run(run: str, data: str, steps: int, overrides: dict = None, export: str = UNITY_NET) -> dict:
    cfg = load_config(overrides)
    agent = DQNAgent(cfg, seed=1)
    extra = agent.load_checkpoint(os.path.join(run, "checkpoint.pt"))
    n, mean_r, nonzero = add_to_replay(agent, read_transitions(data))
    losses = []
    for _ in range(steps):
        loss = agent.update()
        if loss is not None:
            losses.append(loss)
    agent.episodes += 1
    iterations = extra.get("iterations", 0) + 1
    agent.save_checkpoint(os.path.join(run, "checkpoint.pt"), {"iterations": iterations})
    write_unity_net(agent, export, source=f"{os.path.basename(run)}-iter{iterations}")
    pol = DQNPolicy(agent.online)
    pol.save(os.path.join(run, f"dqn_policy_iter{iterations}.pt"), cfg["dqn"]["hidden"], cfg["dqn"]["layers"])
    report = {"iteration": iterations, "added": n, "replay": len(agent.replay), "mean_reward_per_transition": round(mean_r, 5),
              "transitions_with_reward": nonzero, "updates": agent.updates,
              "mean_loss_last_1000": round(float(np.mean(losses[-1000:])), 5) if losses else None}
    with open(os.path.join(run, "training_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(report) + "\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init")
    a.add_argument("--run", required=True)
    a.add_argument("--from", dest="pretrained", default="")
    b = sub.add_parser("update")
    b.add_argument("--run", required=True)
    b.add_argument("--data", required=True)
    b.add_argument("--steps", type=int, default=12000)
    b.add_argument("--export", default=UNITY_NET)
    args = ap.parse_args(argv)
    if args.cmd == "init":
        init_run(args.run, args.pretrained)
        write_unity_net(DQNAgent(load_config(), 1) if not args.pretrained else _agent_from(args.pretrained), UNITY_NET, source="init")
        print("initialised", args.run)
    else:
        print(json.dumps(update_run(args.run, args.data, args.steps, export=args.export)))
    return 0


def _agent_from(pretrained: str) -> DQNAgent:
    agent = DQNAgent(load_config(), 1)
    pol = DQNPolicy.load(os.path.join(pretrained, "dqn_policy.pt"))
    agent.online.load_state_dict(pol.net.state_dict())
    return agent


if __name__ == "__main__":
    sys.exit(main())
