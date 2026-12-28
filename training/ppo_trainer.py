"""
Our own PPO trainer for the AI Football Arena.

This file is the whole learning algorithm: one readable file instead of the ML-Agents trainer package. It talks to
the Unity game through `mlagents_envs` (only the socket protocol, no learning code from ML-Agents), trains a policy
with Proximal Policy Optimization (Schulman et al., 2017), and exports an .onnx model that the game runs as it is. The same file trains both the
football players (config/stage*.yaml) and the physical humanoid's muscles (config/motor_*.yaml).

    Unity (C#)                                    this file (Python)
    ----------                                    ------------------
    SoccerAgent.CollectObservations  -- obs -->   Actor: obs -> Gaussian over 4 actions -> sample
    SoccerAgent rewards              -- r   -->   store (obs, action, log-prob, value, reward)
    PlayerActuator.SetAction         <-- a  --    every 10,240 steps: GAE advantages, then PPO updates

Usage (project root, Unity Editor open on Assets/Scenes/Training.unity):
    .venv\\Scripts\\python.exe training\\ppo_trainer.py config\\stage1_approach.yaml --run-id own_stage1 --seed 1
then press Play. Same YAML files as mlagents-learn: hyperparameters from `behaviors.Football`, game settings
(drill, reward weights) from `environment_parameters`. Output in results/<run-id>/: checkpoint.pt, Football.onnx,
TensorBoard logs.

Without the Editor: --env <player.exe> --num-envs N trains in N headless built players at once (ports --base-port,
--base-port + 1, ...); one that crashes is restarted. --resume continues a run that was cut off.

Sections:
  1. Settings          read the YAML
  2. Networks          the actor (policy) and the critic (value function)
  3. Experience        per-agent trajectories, cut into segments, turned into GAE advantages
  4. PPO update        the clipped surrogate objective
  5. Export            .onnx in the format the Unity side expects
  6. Games             connect to the Editor or to built players
  7. Main loop         connect, act, collect, update, log, save
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
from torch.utils.tensorboard import SummaryWriter


# ======================================================================================== 1. Settings

@dataclass
class Settings:
    """PPO hyperparameters. Defaults are the project guide's (section 10); the YAML overrides them."""
    batch_size: int = 1024          # samples per gradient step (minibatch)
    buffer_size: int = 10240        # samples collected before each update
    learning_rate: float = 3e-4
    beta: float = 5e-3              # entropy bonus weight: keeps the policy exploring
    epsilon: float = 0.2            # PPO clip range: how far one update may move the policy
    lambd: float = 0.95             # GAE lambda: bias/variance trade-off of the advantage estimate
    num_epoch: int = 3              # passes over the buffer per update
    learning_rate_schedule: str = "linear"   # learning rate, beta and epsilon decay linearly to max_steps
    ratio: str = "joint"            # "joint": one ratio per sample (PPO paper); "per_dimension": one per action (ML-Agents)
    hidden_units: int = 128
    num_layers: int = 2
    normalize: bool = False         # running observation normalization (network_settings.normalize)
    gamma: float = 0.99             # discount: a reward 1 s (10 decisions) later is worth 0.99^10 = 0.90
    max_steps: int = 500_000        # agent decisions, summed over all agents (as ML-Agents counts)
    time_horizon: int = 128         # longest piece of trajectory before bootstrapping with the critic
    summary_freq: int = 20_000
    checkpoint_interval: int = 100_000
    env_params: dict = field(default_factory=dict)
    behavior: str = "Football"      # the behaviors: key in the YAML (Football for the players, Humanoid for the bodies)

    @staticmethod
    def from_yaml(path: str) -> "Settings":
        cfg = yaml.safe_load(Path(path).read_text())
        name, b = next(iter(cfg["behaviors"].items()))
        s = Settings(behavior=name)
        for k, v in {**b.get("hyperparameters", {}), **b.get("network_settings", {}), **b}.items():
            if hasattr(s, k) and not isinstance(v, dict):
                setattr(s, k, type(getattr(s, k))(v))
        s.gamma = float(b["reward_signals"]["extrinsic"]["gamma"])
        s.env_params = {k: float(v) for k, v in cfg.get("environment_parameters", {}).items()}
        return s


# ======================================================================================== 2. Networks

def mlp(inputs: int, hidden: int, layers: int) -> nn.Sequential:
    """`layers` fully connected layers with Swish activations (x * sigmoid(x)), like ML-Agents."""
    parts, size = [], inputs
    for _ in range(layers):
        parts += [nn.Linear(size, hidden), nn.SiLU()]
        size = hidden
    return nn.Sequential(*parts)


class Normalizer(nn.Module):
    """
    Running mean and variance of every observation, so each input reaches the network on the same scale:
        x_normalized = clip((x - mean) / sqrt(var), -5, 5)
    The statistics are updated after every PPO update from the samples just used (so one update never mixes two
    scales), saved in the checkpoint, and baked into the exported .onnx. Turned on by `normalize: true` in the YAML
    (the humanoid, as in ML-Agents' Walker); with `normalize: false` it passes observations through unchanged.
    """

    def __init__(self, size: int, enabled: bool):
        super().__init__()
        self.enabled = enabled
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if not self.enabled:
            return
        n = x.shape[0]
        batch_mean, batch_var = x.mean(0), x.var(0, unbiased=False)
        delta, total = batch_mean - self.mean, self.count + n
        self.mean.add_(delta * n / total)                # parallel form of Welford's algorithm
        self.var.copy_((self.var * self.count + batch_var * n + delta ** 2 * self.count * n / total) / total)
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -5.0, 5.0)


class Actor(nn.Module):
    """
    The policy pi(a | s): a Gaussian over the continuous actions.
    The network gives the mean; the spread (log standard deviation) is one learned number per action, the same in
    every state. Training starts with std = 1, which is broad exploration, and narrows it as the policy improves.
    """

    def __init__(self, obs_size: int, act_size: int, hidden: int, layers: int, norm: Normalizer):
        super().__init__()
        self.norm = norm
        self.body = mlp(obs_size, hidden, layers)
        self.mean = nn.Linear(hidden, act_size)
        self.mean.weight.data.mul_(0.1)           # start with means near 0: no preferred action at first
        self.mean.bias.data.zero_()
        self.log_std = nn.Parameter(torch.zeros(act_size))

    def action_mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean(self.body(self.norm(obs)))

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean = self.action_mean(obs)
        std = self.log_std.clamp(-20, 2).exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)


class Critic(nn.Module):
    """The value function V(s): the expected discounted return from state s. Used to compute advantages."""

    def __init__(self, obs_size: int, hidden: int, layers: int, norm: Normalizer):
        super().__init__()
        self.norm = norm
        self.body = mlp(obs_size, hidden, layers)
        self.head = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(self.norm(obs))).squeeze(-1)


@torch.no_grad()
def load_widened(net: nn.Module, saved: dict, buffer_size: int) -> None:
    """
    Load a checkpoint (--init), also when this task has MORE observations than the one it was trained on. Curriculum:
    the kick policy starts from the walking policy, which saw 12 fewer inputs. New inputs are appended at the END of
    the observation, so:
      - the first layer's weights for the old inputs are copied and the new inputs get weight 0. At the start the
        network computes exactly what the old one did, and it learns to use the new inputs from there;
      - the normalizer's mean and variance are copied for the old inputs (new ones start at mean 0, variance 1), and
        its sample count is capped at one buffer, so the statistics adapt to the new task within a few updates.
    """
    own = net.state_dict()                      # tensors that share memory with the network: copy_ writes into it
    if set(own) != set(saved):
        raise SystemExit(f"--init: the checkpoint's network does not match this one ({sorted(set(own) ^ set(saved))})")
    widened = False
    for key, value in saved.items():
        target = own[key]
        if value.shape == target.shape:
            target.copy_(value)
        elif value.dim() == 2 and value.shape[0] == target.shape[0] and value.shape[1] < target.shape[1]:
            target.zero_()
            target[:, :value.shape[1]].copy_(value)      # first layer: old inputs keep their weights, new ones 0
            widened = True
        elif value.dim() == 1 and key.startswith("norm.") and value.shape[0] < target.shape[0]:
            target[:value.shape[0]].copy_(value)
        else:
            raise SystemExit(f"--init: {key} has shape {tuple(value.shape)}, this task needs {tuple(target.shape)}")
    if widened:
        own["norm.count"].clamp_(max=float(buffer_size))
        print(f"--init: widened the first layer from {input_count(saved)} to {input_count(own)} observations")


def input_count(state: dict) -> int:
    """How many observations a saved network takes: the width of its first layer."""
    return state["body.0.weight"].shape[1]


def to_game(raw_action: np.ndarray) -> np.ndarray:
    """
    What the game receives. The Gaussian sample is unbounded, the game wants [-1, 1]: clamp to [-3, 3] and divide
    by 3 (exactly what ML-Agents does, so models from either trainer behave the same in the game). PPO keeps
    learning from the raw sample; this squashing is part of the environment.
    """
    return np.clip(raw_action, -3.0, 3.0) / 3.0


# ======================================================================================== 3. Experience

@dataclass
class Segment:
    """Consecutive steps of ONE agent. Cut when its episode ends or it reaches time_horizon steps."""
    obs: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    log_probs: list = field(default_factory=list)
    values: list = field(default_factory=list)
    rewards: list = field(default_factory=list)


class Buffer:
    """Finished segments, flattened, until there are buffer_size samples for an update."""

    def __init__(self):
        self.obs, self.actions, self.log_probs, self.values, self.advantages, self.returns = [], [], [], [], [], []

    def __len__(self) -> int:
        return len(self.obs)

    def add(self, seg: Segment, bootstrap_value: float, gamma: float, lambd: float) -> None:
        """
        Generalized Advantage Estimation (Schulman et al., 2016), computed backward through the segment:
            delta_t = r_t + gamma * V(s_t+1) - V(s_t)                 one-step surprise
            A_t     = delta_t + gamma * lambda * A_t+1                discounted sum of surprises
            return_t = A_t + V(s_t)                                   the critic's training target
        bootstrap_value is V(s) after the last step: 0 if the episode really ended (a goal, a drill success), or the
        critic's estimate if it was only cut (time limit or time_horizon). A time limit is not the end of the world,
        so the value of what would come next must still count.
        """
        advantage = 0.0
        next_value = bootstrap_value
        advantages = [0.0] * len(seg.rewards)
        for t in reversed(range(len(seg.rewards))):
            delta = seg.rewards[t] + gamma * next_value - seg.values[t]
            advantage = delta + gamma * lambd * advantage
            advantages[t] = advantage
            next_value = seg.values[t]
        self.obs += seg.obs
        self.actions += seg.actions
        self.log_probs += seg.log_probs
        self.values += seg.values
        self.advantages += advantages
        self.returns += [a + v for a, v in zip(advantages, seg.values)]

    def tensors(self) -> dict:
        return {
            "obs": torch.as_tensor(np.array(self.obs), dtype=torch.float32),
            "actions": torch.as_tensor(np.array(self.actions), dtype=torch.float32),
            "log_probs": torch.as_tensor(np.array(self.log_probs), dtype=torch.float32),   # [samples, actions]
            "values": torch.as_tensor(self.values, dtype=torch.float32),
            "advantages": torch.as_tensor(self.advantages, dtype=torch.float32),
            "returns": torch.as_tensor(self.returns, dtype=torch.float32),
        }


# ======================================================================================== 4. PPO update

def ppo_update(actor: Actor, critic: Critic, optimizer: torch.optim.Optimizer, buffer: Buffer,
               s: Settings, epsilon: float, beta: float) -> dict:
    """
    Proximal Policy Optimization, clipped objective. For each sample, with r = pi_new(a|s) / pi_old(a|s):
        policy loss  = -min( r * A,  clip(r, 1 - eps, 1 + eps) * A )
    If an action did better than expected (A > 0) its probability goes up, but only until r reaches 1 + eps; after
    that the gradient is zero. So one batch of experience cannot move the policy far: the "proximal" part.
    The ratio r: "joint" (the PPO paper) uses the probability of the whole action vector, the product over its
    dimensions. With many action dimensions (the humanoid has 42) that product swings a lot and most samples get
    clipped, so learning stalls. "per_dimension" (what ML-Agents does) clips each action dimension's ratio on its own.
        value loss   = (return - V(s))^2, also clipped around the old value estimate
        entropy      = how spread out the policy is (averaged over action dimensions); subtracting beta * entropy
                       rewards exploring
        total        = policy loss + 0.5 * value loss - beta * entropy
    """
    data = buffer.tensors()
    adv = data["advantages"]
    data["advantages"] = (adv - adv.mean()) / (adv.std() + 1e-8)   # normalize: same scale whatever the rewards
    n = len(buffer)
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "clip_fraction": []}

    for _ in range(s.num_epoch):
        order = torch.randperm(n)
        for start in range(0, n - s.batch_size + 1, s.batch_size):
            idx = order[start:start + s.batch_size]
            obs, actions, old_log_probs = data["obs"][idx], data["actions"][idx], data["log_probs"][idx]
            advantages, returns, old_values = data["advantages"][idx], data["returns"][idx], data["values"][idx]

            dist = actor.distribution(obs)
            log_probs = dist.log_prob(actions)                   # log pi(a_i|s) for each action dimension i
            if s.ratio == "per_dimension":
                ratio = torch.exp(log_probs - old_log_probs)     # [batch, actions]
                adv = advantages.unsqueeze(-1)
            else:
                ratio = torch.exp(log_probs.sum(-1) - old_log_probs.sum(-1))   # whole action: sum of logs = product
                adv = advantages
            clipped_ratio = ratio.clamp(1 - epsilon, 1 + epsilon)
            policy_loss = -torch.min(ratio * adv, clipped_ratio * adv).mean()

            values = critic(obs)
            clipped_values = old_values + (values - old_values).clamp(-epsilon, epsilon)
            value_loss = torch.max((returns - values) ** 2, (returns - clipped_values) ** 2).mean()

            # mean over action dimensions, as ML-Agents computes it: its beta assumes that. Summing instead made the
            # bonus 42x stronger for the humanoid and its exploration noise grew without limit.
            entropy = dist.entropy().mean(-1).mean()
            loss = policy_loss + 0.5 * value_loss - beta * entropy

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy"].append(entropy.item())
            stats["clip_fraction"].append(((ratio - 1).abs() > epsilon).float().mean().item())
    return {k: float(np.mean(v)) for k, v in stats.items()}


# ======================================================================================== 5. Export

class UnityPolicy(nn.Module):
    """
    The actor wrapped in the input and output names the Unity side (ML-Agents' ModelRunner) looks for:
    input obs_0; outputs version_number (3 = the ML-Agents 2.0 model format), memory_size (0: no recurrent
    memory), continuous_actions (a sample, for play as in training), continuous_action_output_shape (4) and
    deterministic_continuous_actions (the mean).
    """

    def __init__(self, actor: Actor):
        super().__init__()
        self.actor = actor
        act_size = actor.log_std.numel()
        self.version_number = nn.Parameter(torch.tensor([3.0]), requires_grad=False)
        self.memory_size = nn.Parameter(torch.tensor([0.0]), requires_grad=False)
        self.action_shape = nn.Parameter(torch.tensor([float(act_size)]), requires_grad=False)

    def forward(self, obs: torch.Tensor):
        mean = self.actor.action_mean(obs)                # includes the observation normalization
        std = self.actor.log_std.clamp(-20, 2).exp()
        sample = mean + torch.randn_like(mean) * std
        return (self.version_number, self.memory_size, torch.clamp(sample, -3, 3) / 3,
                self.action_shape, torch.clamp(mean, -3, 3) / 3)


def export_onnx(actor: Actor, obs_size: int, path: Path) -> None:
    torch.onnx.export(
        UnityPolicy(actor).eval(), (torch.zeros(1, obs_size),), str(path), opset_version=9,
        input_names=["obs_0"],
        output_names=["version_number", "memory_size", "continuous_actions",
                      "continuous_action_output_shape", "deterministic_continuous_actions"],
        dynamic_axes={"obs_0": {0: "batch"}, "continuous_actions": {0: "batch"},
                      "deterministic_continuous_actions": {0: "batch"}})


# ======================================================================================== 6. Games

def connect(env_path, env_params: dict, seed: int, time_scale: float, worker_id: int = 0, base_port: int = 5005,
            log_folder=None, job_workers: int = 2):
    """
    One game and its statistics channel. Without env_path it is the Editor (press Play); with it, a built player is
    started headless and listens on base_port + worker_id. Each game has its own side channels.
    """
    params, engine, stats = EnvironmentParametersChannel(), EngineConfigurationChannel(), StatsSideChannel()
    for k, v in env_params.items():
        params.set_float_parameter(k, v)
    engine.set_configuration_parameters(time_scale=time_scale, target_frame_rate=-1, capture_frame_rate=60)
    channels = [params, engine, stats]
    if env_path is None:
        env = UnityEnvironment(file_name=None, seed=seed, side_channels=channels, timeout_wait=600)
    else:
        env = UnityEnvironment(file_name=str(env_path), worker_id=worker_id, base_port=base_port, seed=seed,
                               side_channels=channels, no_graphics=True, timeout_wait=120, log_folder=log_folder,
                               additional_args=["-job-worker-count", str(job_workers)])
    try:
        env.reset()
    except BaseException:
        close_game(env)
        raise
    return env, stats


def close_game(env) -> None:
    try:
        env.close()
    except Exception as error:                  # a crashed player: nothing left to say goodbye to
        print(f"Closing a player: {type(error).__name__}", flush=True)


def try_step(env):
    """env.step() for one of several players: the error instead of a raise, so one crash does not lose the others."""
    try:
        env.step()
    except Exception as error:
        return error
    return None


def replace_file(tmp: Path, path: Path) -> None:
    """os.replace, retried: on Windows it fails while another program (a virus scanner) has the target open."""
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def read_control(path: str, stale: float = 120.0) -> str:
    """
    The supervisor's order: "go", "pause" or "stop". An order nobody has rewritten for `stale` seconds means the
    supervisor is gone: stop, so that no trainer is left running on its own.
    """
    try:
        if time.time() - os.path.getmtime(path) > stale:
            return "stop"
        return Path(path).read_text().strip()
    except OSError:
        return "go"


# ======================================================================================== 7. Main loop

def linear(start: float, end: float, progress: float) -> float:
    return start + (end - start) * min(1.0, progress)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train the football agents with our own PPO.")
    ap.add_argument("config", help="training YAML, e.g. config/stage1_approach.yaml")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", help="start from this trainer's checkpoint.pt (curriculum: the previous stage)")
    ap.add_argument("--fresh-critic", action="store_true",
                    help="with --init: load only the policy (and the shared normalizer); the value network starts new. "
                         "For a new task whose returns have another scale, e.g. kicking (about 0 to 10 per 2 s "
                         "episode) from walking (hundreds per minute): the copied critic's errors swamp the advantages")
    ap.add_argument("--time-scale", type=float, default=20.0)
    ap.add_argument("--force", action="store_true", help="overwrite an existing results/<run-id>")
    ap.add_argument("--env", help="a built player to train in, headless, instead of the Editor")
    ap.add_argument("--num-envs", type=int, default=1, help="with --env: this many players at once")
    ap.add_argument("--base-port", type=int, default=5005, help="with --env: the first player's port")
    ap.add_argument("--resume", action="store_true",
                    help="continue results/<run-id> from its checkpoint: weights, normalizer, optimizer, step count")
    ap.add_argument("--control", help="a file holding go, pause or stop (experiments/continuous/train_forever.py)")
    ap.add_argument("--no-snapshots", action="store_true",
                    help="periodic saves write checkpoint.pt only, not a numbered .onnx")
    args = ap.parse_args(argv)
    if args.num_envs < 1 or (args.num_envs > 1 and not args.env):
        ap.error("--num-envs above 1 needs --env")
    if args.resume and (args.init or args.force):
        ap.error("--resume continues a run as it is: not with --init or --force")

    s = Settings.from_yaml(args.config)
    out = Path("results") / args.run_id
    saved = out / "checkpoint.pt"
    if args.resume:
        if not saved.exists():
            raise SystemExit(f"--resume: there is no {saved}")
    elif saved.exists() and not args.force:
        raise SystemExit(f"{out} already exists; use another --run-id or --force")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---- connect to the game(s) and send the settings
    if args.env:
        torch.set_num_threads(4)                              # the cores are for the players
    job_workers = max(1, min(4, ((os.cpu_count() or 8) - 4) // args.num_envs))
    restarts = [0] * args.num_envs

    def start_game(k: int):
        if not args.env:
            return connect(None, s.env_params, args.seed, args.time_scale)
        # below 900,000: the evaluation's seeds (evaluate_motor.py) start at 1,000,000 and are never trained on
        seed = ((args.seed + 1000 * restarts[k]) * 100 + k) % 900_000
        worker = k + args.num_envs * (restarts[k] % 4)        # a restarted player moves port: the old one may linger
        return connect(args.env, s.env_params, seed, args.time_scale, worker, args.base_port,
                       str(out.resolve()), job_workers)

    if not args.env:
        print("Waiting for Unity: press Play in the Editor (the scene for this config)...")
    games = []                                                # (environment, statistics channel) or None
    try:
        for k in range(args.num_envs):
            games.append(start_game(k))
    except BaseException:
        for env, _ in games:
            close_game(env)
        raise
    env = games[0][0]
    behavior = list(env.behavior_specs)[0]
    spec = env.behavior_specs[behavior]
    obs_size, act_size = spec.observation_specs[0].shape[0], spec.action_spec.continuous_size
    print(f"Connected: {behavior}, {obs_size} observations, {act_size} actions"
          + (f", {args.num_envs} players" if args.env else ""), flush=True)

    norm = Normalizer(obs_size, s.normalize)
    actor = Actor(obs_size, act_size, s.hidden_units, s.num_layers, norm)
    critic = Critic(obs_size, s.hidden_units, s.num_layers, norm)
    if args.init:
        start = torch.load(args.init, map_location="cpu")
        load_widened(actor, start["actor"], s.buffer_size)        # also fills the normalizer the critic shares
        if args.fresh_critic:
            print("--fresh-critic: the value network starts new")
        else:
            load_widened(critic, start["critic"], s.buffer_size)
        print(f"Initialized from {args.init}")
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=s.learning_rate)
    steps = 0
    if args.resume:
        state = torch.load(saved, map_location="cpu")
        actor.load_state_dict(state["actor"])                     # includes the normalizer
        critic.load_state_dict(state["critic"])
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        else:
            print("--resume: this checkpoint has no optimizer state; the optimizer starts new")
        steps = int(state["steps"])
        print(f"Resumed {args.run_id} at step {steps:,}")
    writer = SummaryWriter(str(out))

    # per agent; the key is (game, agent id): ids repeat from one player to the next
    segments: dict[tuple, Segment] = {}      # each agent's current segment
    pending: dict[tuple, tuple] = {}         # each agent's last (obs, raw action, log-prob, value), awaiting its reward
    episode_return: dict[tuple, float] = {}
    episode_length: dict[tuple, int] = {}
    finished_returns, finished_lengths = [], []
    buffer = Buffer()
    next_summary = (steps // s.summary_freq + 1) * s.summary_freq
    next_checkpoint = (steps // s.checkpoint_interval + 1) * s.checkpoint_interval
    last_stats, started = {}, time.time()
    reported: dict[str, list] = {}           # values the game reports (StatsRecorder), e.g. Kick/Score
    next_control = 0.0

    def record(key: tuple, reward: float) -> None:
        """The reward for an agent's previous action has arrived: complete that step."""
        obs, action, log_prob, value = pending.pop(key)
        seg = segments.setdefault(key, Segment())
        seg.obs.append(obs); seg.actions.append(action); seg.log_probs.append(log_prob)
        seg.values.append(value); seg.rewards.append(reward)
        episode_return[key] = episode_return.get(key, 0.0) + reward
        episode_length[key] = episode_length.get(key, 0) + 1

    def save(final: bool = False, model: bool = True) -> None:
        tmp = out / "checkpoint.pt.tmp"
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "steps": steps,
                    "optimizer": optimizer.state_dict()}, tmp)
        replace_file(tmp, saved)                                   # a kill mid-write leaves the old checkpoint whole
        if args.control:                                           # the supervisor reads how far the run got
            (out / "progress.tmp").write_text(json.dumps({"steps": steps, "max_steps": s.max_steps}))
            replace_file(out / "progress.tmp", out / "progress.json")
        if not final and (args.no_snapshots or not model):
            print("Saved checkpoint", flush=True)
            return
        name = f"{s.behavior}.onnx" if final else f"{s.behavior}-{steps}.onnx"
        export_onnx(actor, obs_size, out / name)
        print(f"Saved checkpoint and {name}", flush=True)

    def collect(k: int, env) -> None:
        """One game's step: finish the steps whose rewards arrived and send the next actions."""
        nonlocal steps
        decision, terminal = env.get_steps(behavior)

        # -- episodes that ended: last reward, then close the segment
        if len(terminal) > 0:
            with torch.no_grad():
                last_values = critic(torch.as_tensor(terminal.obs[0])).numpy()
            for i, agent in enumerate(terminal.agent_id):
                key = (k, int(agent))
                if key not in pending:
                    continue
                record(key, float(terminal.reward[i]))
                # interrupted = cut by the time limit (or the agent switched off): bootstrap with V(s)
                bootstrap = float(last_values[i]) if terminal.interrupted[i] else 0.0
                buffer.add(segments.pop(key), bootstrap, s.gamma, s.lambd)
                finished_returns.append(episode_return.pop(key))
                finished_lengths.append(episode_length.pop(key))

        # -- agents asking for a decision: reward for their last action, then a new action
        if len(decision) > 0:
            obs = decision.obs[0]
            with torch.no_grad():
                obs_t = torch.as_tensor(obs)
                dist = actor.distribution(obs_t)
                raw = dist.sample()
                log_probs = dist.log_prob(raw).numpy()          # per action dimension; summed when needed
                values = critic(obs_t).numpy()
            raw = raw.numpy()
            for i, agent in enumerate(decision.agent_id):
                key = (k, int(agent))
                if key in pending:
                    record(key, float(decision.reward[i]))
                    steps += 1
                    if len(segments[key].rewards) >= s.time_horizon:   # long enough: bootstrap and cut
                        buffer.add(segments.pop(key), float(values[i]), s.gamma, s.lambd)
                pending[key] = (obs[i], raw[i], log_probs[i], float(values[i]))
            env.set_actions(behavior, ActionTuple(continuous=to_game(raw).astype(np.float32)))

    def restart(k: int, error: Exception) -> None:
        """Player k crashed or hung: keep what it gave, save, start it again."""
        print(f"Player {k} failed: {type(error).__name__}: {str(error).strip()[:300]}", flush=True)
        # its unfinished trajectories are still good experience: cut them as at time_horizon, at the state whose
        # action has no reward yet
        for key in [key for key in pending if key[0] == k]:
            value = pending.pop(key)[3]
            if key in segments:
                buffer.add(segments.pop(key), value, s.gamma, s.lambd)
            episode_return.pop(key, None)
            episode_length.pop(key, None)
        save(model=False)
        close_game(games[k][0])
        games[k] = None
        for attempt in range(3):
            restarts[k] += 1
            try:
                games[k] = start_game(k)
                print(f"Player {k} restarted", flush=True)
                return
            except Exception as again:
                print(f"Player {k} did not start: {type(again).__name__}: {str(again).strip()[:300]}", flush=True)
        print(f"Going on without player {k}", flush=True)
        if all(game is None for game in games):
            raise SystemExit("No player left.")

    pool = ThreadPoolExecutor(args.num_envs) if args.env else None
    try:
        while steps < s.max_steps:
            if args.control and time.time() >= next_control:
                next_control = time.time() + 1.0
                order = read_control(args.control)
                while order == "pause":                            # the players wait for their actions meanwhile
                    time.sleep(1.0)
                    order = read_control(args.control)
                if order == "stop":
                    print("Stopped by the supervisor.", flush=True)
                    break

            live = [k for k, game in enumerate(games) if game is not None]
            for k in live:
                collect(k, games[k][0])
            if pool:                                               # all players simulate at the same time
                errors = list(pool.map(try_step, [games[k][0] for k in live]))
            else:
                games[0][0].step()
                errors = [None]
            for k, error in zip(live, errors):
                if error is not None:
                    restart(k, error)
                    continue
                for key, values in games[k][1].get_and_reset_stats().items():
                    reported.setdefault(key, []).extend(v for v, _ in values)

            # -- learn
            if len(buffer) >= s.buffer_size:
                progress = steps / s.max_steps
                lr = linear(s.learning_rate, 1e-10, progress) if s.learning_rate_schedule == "linear" else s.learning_rate
                beta = linear(s.beta, 1e-5, progress) if s.learning_rate_schedule == "linear" else s.beta
                eps = linear(s.epsilon, 0.1, progress) if s.learning_rate_schedule == "linear" else s.epsilon
                for group in optimizer.param_groups:
                    group["lr"] = lr
                last_stats = ppo_update(actor, critic, optimizer, buffer, s, eps, beta)
                norm.update(torch.as_tensor(np.array(buffer.obs), dtype=torch.float32))
                last_stats.update(learning_rate=lr, beta=beta, epsilon=eps,
                                  policy_std=float(actor.log_std.exp().mean()))
                buffer = Buffer()

            # -- report and save
            if steps >= next_summary:
                next_summary += s.summary_freq
                mean_r = float(np.mean(finished_returns)) if finished_returns else math.nan
                mean_len = float(np.mean(finished_lengths)) if finished_lengths else math.nan
                writer.add_scalar("Environment/Cumulative Reward", mean_r, steps)
                writer.add_scalar("Environment/Episode Length", mean_len, steps)
                for k, v in last_stats.items():
                    writer.add_scalar(f"Training/{k}", v, steps)
                game = ""
                for key, values in reported.items():
                    writer.add_scalar(key, float(np.mean(values)), steps)
                    game += f"  {key} {np.mean(values):.3f}"
                print(f"Step {steps:>9,}  {time.time() - started:7.0f} s  episodes {len(finished_returns):5d}  "
                      f"reward {mean_r:7.3f}  length {mean_len:6.1f}  "
                      f"entropy {last_stats.get('entropy', math.nan):5.2f}  std {last_stats.get('policy_std', math.nan):4.2f}"
                      + game, flush=True)
                finished_returns.clear(); finished_lengths.clear(); reported.clear()
            if steps >= next_checkpoint:
                next_checkpoint += s.checkpoint_interval
                save()
    except KeyboardInterrupt:
        print("Stopped by the user.")
    finally:
        save(final=True)
        writer.close()
        for game in games:
            if game is not None:
                close_game(game[0])
        if pool:
            pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
