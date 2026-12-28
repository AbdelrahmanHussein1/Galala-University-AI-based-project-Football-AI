"""
Held-out evaluation of a physical-humanoid checkpoint (the kicker or the walker), in headless built players.

The policy acts DETERMINISTICALLY (the mean action, as the model's deterministic output), on fixed environment seeds that
training never uses (training seeds are below 900,000, these start at 1,000,001), and every agent contributes the same
number of episodes (stopping at the first N finished would favour the short ones, which are the falls). Each measure is
reported with its n and a 95% interval. This is a drill, not a match: see DIFFERENCES below, which is also in the output.

    .venv\\Scripts\\python.exe training\\evaluate_motor.py results\\motor_kick_flow_v2\\checkpoint.pt --skill kicker ^
        --env UnityProject\\Builds\\MotorKickTrain\\MotorKickTrain.exe --num-envs 4

How the drill's results reach Python without new game code: the evaluation sets its own reward weights (they do not
change what the game does, only what it pays), so the reward says what happened:
    a fall            -100,000
    a foot kick       10,000 + 1,000 x KickScore   (kick_foot_reward needs experiments/continuous/unity_drafts)
Everything else pays nothing. Ball direction and speed come from the observation that arrives with that reward.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlagents_envs.base_env import ActionTuple  # noqa: E402

from training.ppo_trainer import Actor, Normalizer, close_game, connect, input_count, replace_file, to_game  # noqa: E402

FALL_PENALTY, FOOT_REWARD, SCORE_REWARD = 100_000.0, 10_000.0, 1_000.0
DECISION_SECONDS = 0.1                       # 5 physics steps of 0.02 s

SETTINGS = {
    "kicker": {
        "episodes_per_agent": 50,
        "max_decisions": 100,                # MaxStep 500 physics steps = 10 s
        # Passes: ScriptedFootballBrain.PassSpeed clamps to 6 to 10 m/s. Shots: exactly 7, the SCENE's shotSpeed
        # (HumanoidMatch.unity; the C# default of 10 is not what matches play). Target distance: the median
        # ballToTargetAtStart of the match kick logs (experiments/humanoid_match/ab_flowv2_v2_*_kicks.csv).
        "bands": [
            {"name": "pass", "env": {"kick_min_ball_speed": 6.0, "kick_max_ball_speed": 10.0, "kick_target_distance": 7.0},
             "seeds": [1_000_001, 1_000_002]},
            {"name": "shot", "env": {"kick_min_ball_speed": 7.0, "kick_max_ball_speed": 7.0, "kick_target_distance": 10.0},
             "seeds": [1_000_003, 1_000_004]},
        ],
        "env": {
            # the start of a match kick: HumanoidPlayer.WalkInMin/Max/Angle/Facing
            "kick_walk_in": 1.0, "kick_walk_in_min": 0.3, "kick_walk_in_max": 1.6, "kick_walk_in_angle": 40.0,
            "kick_walk_in_facing": 35.0, "kick_walk_in_min_speed": 1.0, "kick_walk_in_slack": 1.5, "kick_miss_grace": 1.0,
            "kick_flow": 1.0, "kick_imitation": 1e-9,          # above 0: the ball lies where the kick clip strikes
            "kick_ball_distance": 2.5, "kick_spread": 25.0, "kick_balance_time": 0.8,
            "kick_mirror_chance": 0.0,
            # rewards as a measuring channel
            "kick_approach_weight": 0.0, "kick_walk_in_approach_weight": 0.0, "kick_balance_weight": 0.0,
            "motor_energy_cost": 0.0, "kick_under_power_exponent": 1.0, "kick_accuracy_bonus_weight": 0.0,
            "kick_speed_bonus_weight": 0.0, "kick_reward": SCORE_REWARD, "kick_foot_reward": FOOT_REWARD,
            "kick_fall_penalty": FALL_PENALTY,
        },
    },
    "walker": {
        "episodes_per_agent": 4,
        "max_decisions": 600,                # MaxStep 3000 = 60 s
        "bands": [{"name": "walk", "env": {}, "seeds": [1_000_101, 1_000_102, 1_000_103, 1_000_104]}],
        "env": {
            # the match walker: walk or stand, turns up to 90 degrees at 60 degrees per second (HumanoidPlayer)
            "motor_imitation": 0.7, "motor_max_speed": 1.6, "motor_stand_chance": 0.5, "motor_turn_interval": 2.5,
            "motor_max_turn": 90.0, "motor_turn_rate": 60.0, "motor_switch_interval": 3.0, "motor_drift_memory": 3.0,
            "motor_switch_grace": 2.0,
            "motor_max_drift": 0.0,          # only real falls end an episode, as in a match
            "motor_fall_penalty": FALL_PENALTY, "motor_energy_cost": 0.0,
        },
    },
}

DIFFERENCES = {
    "kicker": [
        "Drill, not a match: one player, a still ball, flat ground, no other bodies, walls or goals.",
        "Each walk-in starts in the walk clip's pose, not in whatever pose the match walker hands over.",
        "Asked speeds: half uniform 6-10 m/s (the passes' possible range; in the logs most ask 7.4), half 7 m/s (shots, "
        "the scene's shotSpeed). A match's mix depends on the play.",
        "Target distance: 7 m for passes and 10 m for shots (match medians); match shots range from 3 to 27 m. "
        "Training so far used 15 m only.",
        "kick_score averages ALL episodes (a miss scores 0). The match's meanKickScore averages only kicks that touched "
        "the ball: compare it with kick_score_touched.",
        "foot_touched requires a foot first; the match counts any touch.",
        "Direction and speed are read from the observation up to 0.1 s after the game measures the score.",
        "Passes completed and shots on target cannot be measured here: they come from match evaluations.",
    ],
    "walker": [
        "Drill, not a match: one player, no ball, no restarts and no hand-over to the kicker (match players do not "
        "collide with each other either: playersCollide 0).",
        "Commands (stand/walk, turns) are random at training's rates, not the football brain's.",
        "no_fall is the share of 60 s episodes without a fall; the match reports falls per player-minute.",
        "idle_falls_per_minute counts falls while the command is to stand, per minute of standing.",
        "speed_10pct: share of 1 s walking windows (from 2 s after a start) with mean forward speed within 10% of 1.5 m/s.",
    ],
}


# ---------------------------------------------------------------------------------------- policy

def load_policy(path) -> Actor:
    """The actor of a trainer checkpoint, its sizes read from the weights."""
    state = torch.load(path, map_location="cpu")["actor"]
    layers = sum(1 for k in state if k.startswith("body.") and k.endswith(".weight"))
    obs_size = input_count(state)
    norm = Normalizer(obs_size, bool(state["norm.count"] > 1))     # an unused normalizer never counted past 1e-4
    actor = Actor(obs_size, state["log_std"].numel(), state["body.0.weight"].shape[0], layers, norm)
    actor.load_state_dict(state)
    return actor.eval()


# ---------------------------------------------------------------------------------------- one episode

class KickEpisode:
    """Follows one kick episode. The last 12 observations: ball pos 3, velocity/10 3, shot direction 3, asked/20,
    touched, ball-to-target/20 (HumanoidKickAgent.BuildObservations)."""

    def __init__(self, obs):
        self.result_ = dict(foot=False, touched=False, fell=False, score=0.0, angle=None, ratio=None)

    def update(self, obs, reward: float, terminal: bool) -> None:
        r = self.result_
        if terminal and reward < -FALL_PENALTY / 2:
            r["fell"] = True
            reward += FALL_PENALTY
        if reward >= FOOT_REWARD / 2 and not r["foot"]:
            velocity, wanted = obs[-9:-6] * 10.0, obs[-6:-3]
            vx, vz, wx, wz = float(velocity[0]), float(velocity[2]), float(wanted[0]), float(wanted[2])
            r["foot"] = r["touched"] = True
            r["score"] = min(1.0, max(0.0, (reward - FOOT_REWARD) / SCORE_REWARD))
            r["angle"] = math.degrees(abs(math.atan2(vx * wz - vz * wx, vx * wx + vz * wz)))
            r["ratio"] = math.hypot(vx, vz) / max(1e-6, float(obs[-3]) * 20.0)
        r["touched"] = r["touched"] or bool(obs[-2] > 0.5)

    def result(self) -> dict:
        return self.result_


class WalkEpisode:
    """Follows one walking episode. Observations: command direction 3, speed/6, stand flag, velocity/6 3, ... in the
    hips' heading frame (HumanoidAgent.BuildObservations)."""

    def __init__(self, obs):
        self.r = dict(fell=False, idle_fell=False, minutes=0.0, stand_minutes=0.0, windows=0, good=0, ratio_sum=0.0)
        self.walking = 0                      # decisions since the command last became "walk"
        self.window: list[float] = []
        self.standing = bool(obs[4] > 0.5)
        self.see(obs)

    def see(self, obs) -> None:
        self.standing = bool(obs[4] > 0.5)
        if self.standing:
            self.walking, self.window = 0, []
            return
        self.walking += 1
        if self.walking <= 20:                # 2 s to get going
            return
        dx, dz = float(obs[0]), float(obs[2])
        vx, vz = float(obs[5]) * 6.0, float(obs[7]) * 6.0
        speed = float(obs[3]) * 6.0
        self.window.append((vx * dx + vz * dz) / max(1e-6, math.hypot(dx, dz) * speed))
        if len(self.window) == 10:
            ratio = sum(self.window) / 10
            self.r["windows"] += 1
            self.r["good"] += abs(ratio - 1) <= 0.1
            self.r["ratio_sum"] += ratio
            self.window = []

    def update(self, obs, reward: float, terminal: bool) -> None:
        self.r["minutes"] += DECISION_SECONDS / 60
        if self.standing:
            self.r["stand_minutes"] += DECISION_SECONDS / 60
        if terminal:
            if reward < -FALL_PENALTY / 2:
                self.r["fell"] = True
                self.r["idle_fell"] = bool(obs[4] > 0.5)
        else:
            self.see(obs)

    def result(self) -> dict:
        return self.r


# ---------------------------------------------------------------------------------------- statistics

def measure(value, lo, hi, n, se, better: int, weight=None) -> dict:
    """
    better: +1 higher is better, -1 lower is better, 0 information only (never decides a promotion). weight: what the
    value is a share or mean of (default n), so that two evaluations can be pooled.
    """
    return dict(value=float(value), lo=float(lo), hi=float(hi), n=int(n), se=float(se), better=better,
                weight=float(n if weight is None else weight))


def proportion(k: int, n: int, better: int = 1) -> dict:
    """Wilson 95% interval; the standard error is Agresti-Coull's, so it is not 0 at 0% or 100%."""
    if n == 0:
        return measure(0, 0, 1, 0, 1, better)
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    smooth = (k + 2) / (n + 4)
    return measure(p, max(0.0, centre - half), min(1.0, centre + half), n, math.sqrt(smooth * (1 - smooth) / (n + 4)), better)


def mean(values: list, better: int = 1) -> dict:
    n = len(values)
    if n == 0:
        return measure(0, 0, 0, 0, 1, better)
    m = float(np.mean(values))
    se = float(np.std(values, ddof=1) / math.sqrt(n)) if n > 1 else 1.0
    return measure(m, m - 1.96 * se, m + 1.96 * se, n, se, better)


def per_episode_ratio(num: list, den: list, better: int, top: float = math.inf, floor_se: float = 0.0) -> dict:
    """sum(num) / sum(den), with the interval from the spread between episodes (steps within one are not independent)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    total, n = den.sum(), len(num)
    if total <= 0 or n < 2:
        return measure(0, 0, 0, 0, 1, better)
    r = num.sum() / total
    se = max(floor_se, math.sqrt(n / (n - 1) * float(((num - r * den) ** 2).sum())) / total)
    return measure(r, max(0.0, r - 1.96 * se), min(top, r + 1.96 * se), n, se, better, weight=total)


def measures(skill: str, episodes: list) -> dict:
    n = len(episodes)
    if skill == "kicker":
        feet = [e for e in episodes if e["foot"]]
        straight = [e for e in feet if e["angle"] <= 3.0]
        paced = [e for e in feet if abs(e["ratio"] - 1) <= 0.1]
        return {
            "foot_touched": proportion(len(feet), n),
            "kick_score": mean([e["score"] for e in episodes]),
            "kick_score_touched": mean([e["score"] for e in episodes if e["touched"]]),
            "direction_3deg": proportion(len(straight), n),
            "speed_10pct": proportion(len(paced), n),
            "on_target": proportion(sum(abs(e["ratio"] - 1) <= 0.1 for e in straight), n),
            "no_fall": proportion(sum(not e["fell"] for e in episodes), n),
            "direction_error_deg": mean([e["angle"] for e in feet], 0),
            "speed_ratio": mean([e["ratio"] for e in feet], 0),
        }
    column = {k: [e[k] for e in episodes] for k in (episodes[0] if episodes else {})}
    falls, idle = sum(column.get("fell", [])), sum(column.get("idle_fell", []))
    return {
        "speed_10pct": per_episode_ratio(column.get("good", []), column.get("windows", []), 1, top=1.0),
        "speed_ratio": per_episode_ratio(column.get("ratio_sum", []), column.get("windows", []), 0),
        # a floor on the error: with no fall seen, the spread between episodes is 0 and would claim certainty
        "falls_per_minute": per_episode_ratio(column.get("fell", []), column.get("minutes", []), -1,
                                              floor_se=math.sqrt(falls + 1) / max(1e-9, sum(column.get("minutes", [])))),
        "idle_falls_per_minute": per_episode_ratio(
            column.get("idle_fell", []), column.get("stand_minutes", []), -1,
            floor_se=math.sqrt(idle + 1) / max(1e-9, sum(column.get("stand_minutes", [])))),
        "no_fall": proportion(n - falls, n),
    }


# ---------------------------------------------------------------------------------------- running

def run_seed(actor: Actor, skill: str, player, seed: int, env_params: dict, quota: int, worker_id: int,
             base_port: int, log_folder) -> list:
    """One player on one seed until every agent has finished `quota` episodes; their results."""
    env, stats = connect(player, env_params, seed, 20.0, worker_id, base_port, log_folder, 2)
    episode_type = KickEpisode if skill == "kicker" else WalkEpisode
    running, done, results, foot_stats = {}, {}, [], 0.0
    try:
        behavior = list(env.behavior_specs)[0]
        obs_size = env.behavior_specs[behavior].observation_specs[0].shape[0]
        if obs_size != actor.body[0].in_features:
            raise SystemExit(f"{player} gives {obs_size} observations, the checkpoint takes {actor.body[0].in_features}")
        for _ in range((quota + 1) * SETTINGS[skill]["max_decisions"] * 2):
            decision, terminal = env.get_steps(behavior)
            for i, agent in enumerate(terminal.agent_id):
                episode = running.pop(int(agent), None)
                if episode is None:
                    continue
                episode.update(terminal.obs[0][i], float(terminal.reward[i]), True)
                results.append(episode.result())
                done[int(agent)] += 1
            if len(decision) > 0:
                obs = decision.obs[0]
                for i, agent in enumerate(decision.agent_id):
                    agent = int(agent)
                    if agent in running:
                        running[agent].update(obs[i], float(decision.reward[i]), False)
                    elif done.setdefault(agent, 0) < quota:
                        running[agent] = episode_type(obs[i])
                with torch.no_grad():
                    action = actor.action_mean(torch.as_tensor(obs)).numpy()
                env.set_actions(behavior, ActionTuple(continuous=to_game(action).astype(np.float32)))
            if done and all(count >= quota for count in done.values()):
                break
            env.step()
            foot_stats += sum(v for v, _ in stats.get_and_reset_stats().get("Kick/Foot first", []))
        else:
            raise RuntimeError(f"seed {seed}: the episodes did not finish")
    finally:
        close_game(env)
    if skill == "kicker" and foot_stats > 0 and not any(e["foot"] for e in results):
        raise SystemExit("This player was built without the kick_foot_reward patch "
                         "(experiments/continuous/unity_drafts/HumanoidKickAgent_changes.cs.txt): apply it and rebuild.")
    return results


def evaluate(checkpoint, skill: str, player, num_envs: int = 1, seed_offset: int = 0, episodes=None,
             base_port: int = 5105, log_folder=None) -> dict:
    """All seeds of one skill, num_envs players at a time; measures per band and pooled."""
    actor = load_policy(checkpoint)
    setting = SETTINGS[skill]
    quota = episodes or setting["episodes_per_agent"]
    jobs = [(band["name"], seed + seed_offset, {**setting["env"], **band["env"]})
            for band in setting["bands"] for seed in band["seeds"]]

    def run(indexed):
        i, (band, seed, env_params) = indexed
        return band, run_seed(actor, skill, player, seed, env_params, quota, i, base_port, log_folder)

    with ThreadPoolExecutor(max(1, num_envs)) as pool:
        runs = list(pool.map(run, enumerate(jobs)))
    pooled = [e for _, results in runs for e in results]
    return {
        "skill": skill, "checkpoint": str(checkpoint), "player": str(player),
        "deterministic": True, "seeds": [seed for _, seed, _ in jobs], "episodes": len(pooled),
        "measures": measures(skill, pooled),
        "bands": {band["name"]: measures(skill, [e for b, results in runs if b == band["name"] for e in results])
                  for band in setting["bands"]},
        "differences_from_match": DIFFERENCES[skill],
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Held-out deterministic evaluation of a kicker or walker checkpoint.")
    ap.add_argument("checkpoint")
    ap.add_argument("--skill", required=True, choices=sorted(SETTINGS))
    ap.add_argument("--env", required=True, help="the built player (MotorKickTrain or MotorWalkTrain)")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--seed-offset", type=int, default=0, help="fresh seeds: added to every held-out seed")
    ap.add_argument("--episodes", type=int, help="episodes per agent and seed (default: the settings')")
    ap.add_argument("--base-port", type=int, default=5105)
    ap.add_argument("--out", help="write the result as JSON here")
    args = ap.parse_args(argv)
    torch.set_num_threads(4)
    logs = None
    if args.out:
        folder = Path(args.out).resolve().parent
        folder.mkdir(parents=True, exist_ok=True)
        logs = str(folder)
    result = evaluate(args.checkpoint, args.skill, args.env, args.num_envs, args.seed_offset, args.episodes,
                      args.base_port, logs)
    print(f"{args.skill}: {result['episodes']} episodes, deterministic, seeds {result['seeds']}")
    for band, table in [("all", result["measures"]), *result["bands"].items()]:
        print(f"-- {band}")
        for name, m in table.items():
            print(f"  {name:24s} {m['value']:8.3f}   95% [{m['lo']:.3f}, {m['hi']:.3f}]   n {m['n']}")
    print("How this differs from a match:")
    for line in result["differences_from_match"]:
        print("  - " + line)
    if args.out:
        out = Path(args.out)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=1))
        replace_file(tmp, out)


if __name__ == "__main__":
    main()
