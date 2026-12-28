"""Tactical DQN with action masks, option-aware TD targets and full checkpoint/resume.

Q_theta(x) has one output per tactical action.  Target for ``(s, a, R, s', terminated, k)``::

    y = R + (1 - terminated) * gamma**k * max_{a' valid in s'} Q_target(s', a')

with gradient stopped through ``y``, Huber loss and gradient-norm clipping.  Truncations
(time limit) bootstrap because a valid final observation is stored.  Double DQN is an
optional ablation (``double: true``).
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.tactics import metrics
from training.tactics.actions import N_ACTIONS, valid_actions
from training.tactics.replay import ReplayBuffer
from training.tactics.state import N_FEATURES, SCHEMA_VERSION, TacticalState

NEG = -1e9


class QNet(nn.Module):
    def __init__(self, n_in: int = N_FEATURES, n_out: int = N_ACTIONS, hidden: int = 128, layers: int = 2):
        super().__init__()
        dims = [n_in] + [hidden] * layers
        mods = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b), nn.ReLU()]
        mods.append(nn.Linear(dims[-1], n_out))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


def masked_max(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """max over valid actions; invalid ones can never be selected or bootstrapped from."""
    return q.masked_fill(~mask, NEG).max(dim=1).values


def td_targets(q_next_target: torch.Tensor, mask2: torch.Tensor, R: torch.Tensor, term: torch.Tensor,
               k: torch.Tensor, gamma: float, q_next_online: Optional[torch.Tensor] = None) -> torch.Tensor:
    if q_next_online is None:
        best = masked_max(q_next_target, mask2)
    else:  # Double DQN: online net picks the action, target net evaluates it
        pick = q_next_online.masked_fill(~mask2, NEG).argmax(dim=1, keepdim=True)
        best = q_next_target.gather(1, pick).squeeze(1)
    return R + (1.0 - term) * torch.pow(torch.full_like(k, gamma), k) * best


class DQNAgent:
    def __init__(self, cfg: dict, seed: int):
        d = cfg["dqn"]
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.cfg, self.seed = d, seed
        self.online = QNet(hidden=d["hidden"], layers=d["layers"])
        self.target = QNet(hidden=d["hidden"], layers=d["layers"])
        self.target.load_state_dict(self.online.state_dict())
        self.opt = torch.optim.Adam(self.online.parameters(), lr=d["lr"])
        self.replay = ReplayBuffer(d["replay_capacity"], N_FEATURES, N_ACTIONS)
        self.sample_rng = np.random.default_rng([seed, 77])
        self.env_steps = self.updates = self.episodes = 0
        self.owed = 0.0   # fractional gradient updates owed (updates_per_transition < 1)

    # ---- acting -----------------------------------------------------------
    @torch.no_grad()
    def q_values(self, vec: np.ndarray) -> np.ndarray:
        return self.online(torch.from_numpy(np.asarray(vec, np.float32)).unsqueeze(0))[0].numpy()

    def act(self, vec: np.ndarray, valid: Sequence[int], epsilon: float, rng: np.random.Generator) -> int:
        if epsilon > 0 and rng.random() < epsilon:
            return int(valid[rng.integers(len(valid))])
        q = self.q_values(vec)
        return int(max(valid, key=lambda a: (q[a], -a)))   # greedy over valid, lowest index on ties

    # ---- learning -----------------------------------------------------------
    def observe(self, rec: dict) -> None:
        self.replay.add(rec["s"].to_vector(), rec["mask"], rec["a"], rec["R"], rec["s2"].to_vector(),
                        rec["mask2"], rec["terminated"], rec["k"])
        self.env_steps += 1

    def update(self) -> Optional[float]:
        d = self.cfg
        if len(self.replay) < max(d["warmup"], d["batch"]):
            return None
        b = self.replay.sample(d["batch"], self.sample_rng)
        s, s2 = torch.from_numpy(b["s"]), torch.from_numpy(b["s2"])
        a = torch.from_numpy(b["a"]).unsqueeze(1)
        R, term, k = (torch.from_numpy(b[x]) for x in ("R", "term", "k"))
        mask2 = torch.from_numpy(b["mask2"])
        with torch.no_grad():
            q_t = self.target(s2)
            y = td_targets(q_t, mask2, R, term, k, d["gamma"],
                           self.online(s2) if d.get("double") else None)
        pred = self.online(s).gather(1, a).squeeze(1)
        loss = F.smooth_l1_loss(pred, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), d["grad_clip"])
        self.opt.step()
        self.updates += 1
        if self.updates % d["target_sync"] == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss)

    # ---- checkpoint / resume -----------------------------------------------------
    def save_checkpoint(self, path: str, extra: Optional[dict] = None) -> None:
        torch.save({"online": self.online.state_dict(), "target": self.target.state_dict(),
                    "opt": self.opt.state_dict(), "replay": self.replay.state_dict(),
                    "sample_rng": self.sample_rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "counters": {"env_steps": self.env_steps, "updates": self.updates, "episodes": self.episodes,
                                 "owed": self.owed},
                    "schema_version": SCHEMA_VERSION, "cfg": self.cfg, "extra": extra or {}}, path)

    def load_checkpoint(self, path: str) -> dict:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["schema_version"] != SCHEMA_VERSION:
            raise ValueError("checkpoint schema mismatch")
        self.online.load_state_dict(ck["online"])
        self.target.load_state_dict(ck["target"])
        self.opt.load_state_dict(ck["opt"])
        self.replay.load_state_dict(ck["replay"])
        self.sample_rng.bit_generator.state = ck["sample_rng"]
        torch.set_rng_state(ck["torch_rng"])
        c = ck["counters"]
        self.env_steps, self.updates, self.episodes = c["env_steps"], c["updates"], c["episodes"]
        self.owed = c["owed"]
        return ck["extra"]


class DQNPolicy:
    """Inference policy: masked greedy over the online network (epsilon optional for training)."""

    name = "dqn"

    def __init__(self, net: QNet, epsilon: float = 0.0):
        self.net, self.epsilon = net, epsilon
        self.net.eval()

    def reset(self, episode_id: int = 0) -> None:
        pass

    @torch.no_grad()
    def q(self, vec) -> np.ndarray:
        return self.net(torch.from_numpy(np.asarray(vec, np.float32)).unsqueeze(0))[0].numpy()

    def choose(self, state: TacticalState, valid: Sequence[int], rng: np.random.Generator) -> int:
        if self.epsilon > 0 and rng.random() < self.epsilon:
            return int(valid[rng.integers(len(valid))])
        q = self.q(state.to_vector())
        return int(max(valid, key=lambda a: (q[a], -a)))

    def save(self, path: str, hidden: int = 128, layers: int = 2) -> None:
        torch.save({"state_dict": self.net.state_dict(), "hidden": hidden, "layers": layers,
                    "schema_version": SCHEMA_VERSION, "feature_names": TacticalState.FEATURES,
                    "actions": list(range(N_ACTIONS))}, path)

    @classmethod
    def load(cls, path: str) -> "DQNPolicy":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["schema_version"] != SCHEMA_VERSION:
            raise ValueError("model schema mismatch: fall back to the scripted policy")
        net = QNet(hidden=ck["hidden"], layers=ck["layers"])
        net.load_state_dict(ck["state_dict"])
        return cls(net)


def export_fixtures(policy: DQNPolicy, states: Sequence[TacticalState], path: str) -> None:
    """Fixed inputs with Q outputs and masked greedy actions, for the Phase B Unity parity check
    (agreement to 1e-4 absolute/relative is the plan's gate)."""
    rows = []
    for s in states:
        q = policy.q(s.to_vector())
        valid = valid_actions(s.legal_mask)
        rows.append({"x": s.to_vector().tolist(), "mask": list(s.legal_mask), "q": q.tolist(),
                     "action": int(max(valid, key=lambda a: (q[a], -a)))})
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "tolerance": 1e-4, "rows": rows}, f)


def train_dqn(cfg: dict, seed: int, run_dir: str, resume: bool = False, max_episodes: Optional[int] = None) -> dict:
    from training.tactics.evaluate import make_baseline, run_matchup, summarize
    from training.tactics.train import make_opponent
    from training.tactics.toy_env import ToyFootball, physics_for, play_episode
    from training.tactics import q_learning as ql

    ec, d = cfg["env"], cfg["dqn"]
    env = ToyFootball(ec["match_seconds"], ec["score_limit"], ec["gamma"], physics_for(ec.get("profile")))
    agent = DQNAgent(cfg, seed)
    ckpt_path = os.path.join(run_dir, "checkpoint.pt")
    if resume and os.path.exists(ckpt_path):
        agent.load_checkpoint(ckpt_path)
    pol = DQNPolicy(agent.online)
    base = metrics.SEED_RANGES["train"][0] + seed * 1_000_000
    tune_seeds = [metrics.SEED_RANGES["tune"][0] + i for i in range(cfg.get("eval_matches", 40))]
    log = open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8")
    ratio = d["updates_per_transition"]
    losses, recent = [], []
    t0 = time.time()
    total = cfg["episodes"] if max_episodes is None else min(cfg["episodes"], max_episodes)
    while agent.episodes < total:
        ep = agent.episodes
        eps = ql.epsilon_decay(ep, d["eps0"], d["eps_decay"], d["eps_min"])
        side = (ep // 2) % 2
        agent.online.eval()

        def on_transition(r):
            agent.observe(r)
            agent.owed += ratio
            while agent.owed >= 1.0:
                agent.owed -= 1.0
                loss = agent.update()
                if loss is not None:
                    losses.append(loss)

        class _Train:
            name = "dqn-train"

            def reset(self, e=0):
                pass

            def choose(self, state, valid, rng):
                return agent.act(state.to_vector(), valid, eps, rng)

        pols = [None, None]
        pols[side], pols[1 - side] = _Train(), make_opponent(cfg["opponent"], ep)
        res = play_episode(env, pols, base + ep, kickoff_team=ep % 2, learners=(side,), on_transition=on_transition)
        recent.append(res["score"][side] - res["score"][1 - side])
        agent.episodes += 1
        if agent.episodes % cfg["eval_every"] == 0 or agent.episodes == total:
            tune = summarize(run_matchup(DQNPolicy(agent.online), make_baseline("scripted"), tune_seeds,
                                         ec["match_seconds"], ec["score_limit"], ec.get("profile")), "tune vs scripted")
            row = {"episode": agent.episodes, "epsilon": eps, "env_steps": agent.env_steps,
                   "updates": agent.updates, "mean_loss": float(np.mean(losses[-1000:])) if losses else None,
                   "train_goal_diff_recent": float(np.mean(recent[-cfg["eval_every"]:])),
                   "tune_goal_diff_vs_scripted": tune["goal_diff_mean"], "wall_s": round(time.time() - t0, 1)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
            agent.save_checkpoint(ckpt_path, {"train_seed": seed})
    log.close()
    DQNPolicy(agent.online).save(os.path.join(run_dir, "dqn_policy.pt"), d["hidden"], d["layers"])
    return {"type": "dqn", "file": "dqn_policy.pt", "env_steps": agent.env_steps, "updates": agent.updates,
            "update_to_env_step_ratio": agent.updates / max(1, agent.env_steps)}
