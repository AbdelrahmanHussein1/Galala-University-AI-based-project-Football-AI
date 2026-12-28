"""Records how the real body moves under the networks saved along the training, for the "How it learned" page.

    .venv\\Scripts\\python.exe dashboard\\record_motion.py

Nothing is trained and no match is played: each saved network drives the physical body for a few seconds in the small headless
training player, and the positions of its 14 parts are read from the network's own observations (HumanoidAgent.BuildObservations),
10 times per simulated second. The page draws those positions; it invents no movement. Output: static/motion.json.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlagents_envs.base_env import ActionTuple  # noqa: E402
from training import evaluate_motor as ev  # noqa: E402
from training.ppo_trainer import close_game, connect, to_game  # noqa: E402

RUNS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "static" / "motion.json"
WALKER, KICKER = (ROOT / "UnityProject/Builds" / n / (n + ".exe") for n in ("MotorWalkTrain", "MotorKickTrain"))
HIPS_HEIGHT = 0.0       # filled from the prefab
SEGMENTS = ["Hips", "Spine", "Chest", "Head"] + [s + p for s in ("Left", "Right") for p in ("UpperLeg", "LowerLeg", "Foot", "UpperArm", "LowerArm")]
# tips the body has no part for: (part, offset in the part's own axes: right, up, forward), in metres
TIPS = [("Head", (0, .25, .02)), ("LeftFoot", (0, -.06, .16)), ("RightFoot", (0, -.06, .16)), ("LeftLowerArm", None), ("RightLowerArm", None)]

# id, network, player, seconds, episodes to keep, what the walker is told
CLIPS = [
    ("walk0", None, WALKER, 6, 5, {}),
    ("walk1", "motor_walk_seed3/Humanoid-3000001.onnx", WALKER, 6, 4, {}),
    ("walk1b", "motor_walk_seed3/Humanoid-8000003.onnx", WALKER, 6, 3, {}),
    ("walk2", "motor_walk_seed3/Humanoid-15000009.onnx", WALKER, 7, 2, {}),
    ("walk3", "motor_walk_seed4/Humanoid.onnx", WALKER, 8, 1, {}),
    ("steer1", "motor_steer_seed1/Humanoid-1000009.onnx", WALKER, 8, 3, "steer"),
    ("steer2", "motor_steer_stand_v1/Humanoid.onnx", WALKER, 10, 1, "steer"),
    ("steer3", "forever_walker_r0035/Humanoid.onnx", WALKER, 10, 1, "steer"),
    ("kick0", "motor_kick_seed1/HumanoidKick-500003.onnx", KICKER, 7, 4, "kick"),
    ("kick1", "motor_kick_seed7_s08/HumanoidKick.onnx", KICKER, 5, 3, "kick"),
    ("kick2", "motor_kick_match_v6/HumanoidKick.onnx", KICKER, 5, 3, "kick"),
    ("kick3", "motor_kick_flow_v2/HumanoidKick.onnx", KICKER, 5, 3, "kick"),
    ("kick4", "forever_kicker_r0065/HumanoidKick.onnx", KICKER, 5, 3, "kick"),
]


class Net:
    """The policy inside a saved .onnx: normalise, three layers of 256 with Swish, the mean of the 42 actions."""

    def __init__(self, path):
        w = {i.name: numpy_helper.to_array(i) for i in onnx.load(str(path)).graph.initializer}
        self.mean = w["actor.norm.mean"]
        self.std = next(v for k, v in w.items() if k.startswith("onnx::Div"))
        self.layers = [(w[f"actor.body.{i}.weight"], w[f"actor.body.{i}.bias"]) for i in (0, 2, 4)]
        self.out = w["actor.mean.weight"], w["actor.mean.bias"]

    def __call__(self, obs):
        x = np.clip((obs - self.mean) / self.std, -5, 5)
        for w, b in self.layers:
            x = x @ w.T + b
            x = x / (1 + np.exp(-x))
        return x @ self.out[0].T + self.out[1]


def untrained(rng):
    """Training starts with means near 0 and a spread of 1: random movement."""
    return lambda obs: rng.normal(0, 1, (len(obs), 42))


def settings(kind):
    if kind == "kick":
        return {**ev.SETTINGS["kicker"]["env"], "kick_min_ball_speed": 7.0, "kick_max_ball_speed": 9.0, "kick_target_distance": 10.0}
    env = dict(ev.SETTINGS["walker"]["env"])
    if kind != "steer":
        env.update(motor_stand_chance=0.0, motor_turn_interval=0.0, motor_max_turn=0.0, motor_switch_interval=0.0)
    return env


def record(job):
    index, (name, net, player, seconds, keep, kind) = job
    policy = Net(RUNS / net) if net else untrained(np.random.default_rng(1))
    env, _ = connect(player, settings(kind), 1_000_201 + index, 20.0, index, 7300, None, 2)
    running, finished, need = {}, [], int(seconds * 10)
    try:
        behavior = list(env.behavior_specs)[0]
        for _ in range(need * 3 + 60):
            decision, terminal = env.get_steps(behavior)
            for i, agent in enumerate(terminal.agent_id):
                frames = running.pop(int(agent), [])
                fell = float(terminal.reward[i]) < -ev.FALL_PENALTY / 2
                finished.append((int(agent), frames + [terminal.obs[0][i].copy()], fell))
            if len(decision):
                obs = decision.obs[0]
                for i, agent in enumerate(decision.agent_id):
                    running.setdefault(int(agent), []).append(obs[i].copy())
                env.set_actions(behavior, ActionTuple(continuous=to_game(policy(obs)).astype(np.float32)))
            env.step()
    finally:
        close_game(env)
    finished += [(a, f, False) for a, f in running.items()]
    return name, finished, need, keep, kind


def points(o):
    """(19 x 3) positions relative to the hips in the heading frame, from one observation."""
    seg = o[12:12 + 15 * 14].reshape(14, 15)
    pos = {n: seg[i, :3] for i, n in enumerate(SEGMENTS)}
    axes = {n: (np.cross(seg[i, 9:12], seg[i, 12:15]), seg[i, 9:12], seg[i, 12:15]) for i, n in enumerate(SEGMENTS)}
    out = [pos[n] for n in SEGMENTS]
    for part, offset in TIPS:
        if offset is None:                       # the hand: the forearm goes on along the axis it has at rest (sideways, the T-pose)
            side = -1.0 if part.startswith("Left") else 1.0
            out.append(pos[part] + axes[part][0] * side * .28)
        else:
            out.append(pos[part] + sum(k * a for k, a in zip(offset, axes[part])))
    return np.array(out)


def world(frames, kind):
    """Positions in a fixed frame: the hips' path from their velocity, the heading from the turn rate (or the fixed target direction)."""
    n = len(frames)
    if kind == "kick":
        aim = np.array([np.arctan2(o[291 + 6], o[291 + 8]) for o in frames])
        yaw = np.unwrap(aim[0] - aim)
    else:
        rate = np.array([o[19] * 20 for o in frames])
        yaw = np.concatenate([[0], np.cumsum((rate[1:] + rate[:-1]) / 2 * .1)])
    turn = lambda v, a: np.stack([v[..., 0] * np.cos(a) + v[..., 2] * np.sin(a), v[..., 1], -v[..., 0] * np.sin(a) + v[..., 2] * np.cos(a)], -1)
    vel = np.array([turn(o[15:18] * 10, yaw[i]) for i, o in enumerate(frames)])
    path = np.concatenate([np.zeros((1, 3)), np.cumsum((vel[1:] + vel[:-1]) / 2 * .1, 0)])
    ball = None
    if kind == "kick":
        rel = np.array([turn(o[291:294], yaw[i]) for i, o in enumerate(frames)])
        touched = np.array([o[291 + 10] > .5 for o in frames])
        still = rel[0]
        path[~touched] = np.stack([still - r for r in rel])[~touched]        # the ball lies still until the kick: exact
        if touched.any():
            first = int(np.argmax(touched))
            for i in range(max(first, 1), n):
                path[i] = path[i - 1] + (vel[i] + vel[i - 1]) / 2 * .1
        ball = path + rel
        ball[:, 1] = rel[:, 1]
    path[:, 1] = 0
    height = np.array([(o[8] + 1) * HIPS_HEIGHT for o in frames])
    out = []
    for i, o in enumerate(frames):
        p = turn(points(o), yaw[i]) + path[i]
        p[:, 1] += height[i]
        row = p.ravel()
        if ball is not None:
            row = np.concatenate([row, [ball[i, 0], ball[i, 1] + height[i], ball[i, 2]]])
        out.append([int(round(v * 1000)) for v in row])
    return out


def pick(name, finished, need, keep, kind):
    """Typical episodes, not the best: of every agent's first episodes, those nearest the median length."""
    full = [e for e in finished if len(e[1]) >= 5 and (e[2] or len(e[1]) >= need or kind == "kick")]
    if kind == "kick":
        full = [e for e in full if e[1][-1][291 + 10] > .5 or e[2]] or full
    falls = float(np.mean([e[2] for e in full]))
    full = [e for e in full if e[2] == (falls >= .5)]                         # the usual outcome
    middle = np.median([min(len(e[1]), need) for e in full])
    full.sort(key=lambda e: abs(min(len(e[1]), need) - middle))
    chosen = full[:keep]
    seconds = float(np.median([len(e[1]) for e in full])) / 10
    print(f"{name}: {len(finished)} episodes seen, typical {seconds:.1f} s, falls {falls:.0%}; kept {[len(e[1]) for e in chosen]}", flush=True)
    return {"kind": kind or "walk", "typicalSeconds": round(seconds, 1), "fallShare": round(falls, 2),
            "episodes": [{"fell": bool(e[2]), "frames": world(e[1][-need:] if e[2] else e[1][:need], kind)} for e in chosen]}


def main():
    global HIPS_HEIGHT
    prefab = next((ROOT / "UnityProject/Assets").rglob("*Humanoid*.prefab"), None)
    for p in (ROOT / "UnityProject/Assets").rglob("*.prefab"):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if "standingHipsHeight:" in line:
                HIPS_HEIGHT = float(line.split(":")[1])
    assert HIPS_HEIGHT > .5, prefab
    with ThreadPoolExecutor(3) as pool:
        clips = {r[0]: pick(*r) for r in pool.map(record, enumerate(CLIPS))}
    OUT.write_text(json.dumps({"parts": SEGMENTS + ["HeadTop", "LeftToe", "RightToe", "LeftHand", "RightHand"], "hz": 10, "clips": clips},
                              separators=(",", ":")), encoding="utf-8")
    print(OUT.name, OUT.stat().st_size, "bytes, hips height", HIPS_HEIGHT)


if __name__ == "__main__":
    main()
