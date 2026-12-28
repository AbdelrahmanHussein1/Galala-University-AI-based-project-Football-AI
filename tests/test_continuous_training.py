"""
Continuous training without Unity: the trainer's players (several, resume, crash), the held-out evaluation and the
champion / challenger supervisor, against a fake game.
"""
import contextlib
import csv
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml

from training import evaluate_motor as ev
from training import ppo_trainer as ppo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "continuous"))
import train_forever as tf  # noqa: E402

# ======================================================================================== the fake game

AGENTS, OBS, ACT = 4, 6, 2
Spec = namedtuple("Spec", "observation_specs action_spec")
Shape = namedtuple("Shape", "shape")
Action = namedtuple("Action", "continuous_size")


class Steps:
    def __init__(self, obs, reward, agent_id, interrupted=()):
        self.obs = [np.array(obs, np.float32)]
        self.reward = np.array(reward, np.float32)
        self.agent_id = np.array(agent_id, np.int32)
        self.interrupted = np.array(interrupted, bool)

    def __len__(self):
        return len(self.agent_id)


class FakeGame:
    """
    UnityEnvironment's surface. 4 agents whose ids repeat in every game; agent a's episodes last 5 + 2a steps. An
    observation says whose it is: [game port, agent, step in the episode, episode, two random numbers].
    """
    made: list = []
    fail: dict = {}          # game number (order of construction) -> the step() call on which it dies
    barrier = None           # games wait for each other in step(): only concurrent stepping passes

    def __init__(self, file_name=None, seed=0, side_channels=(), worker_id=0, **kwargs):
        self.number = len(FakeGame.made)
        self.file_name, self.seed, self.worker_id, self.kwargs = file_name, seed, worker_id, kwargs
        self.rng = np.random.default_rng(seed)
        self.calls, self.closed = 0, False
        FakeGame.made.append(self)
        self.behavior_specs = {"Fake": Spec([Shape((OBS,))], Action(ACT))}

    def observe(self, agent):
        return [self.worker_id, agent, self.t[agent], self.episode[agent], *self.rng.normal(size=2)]

    def reset(self):
        self.t, self.episode = [0] * AGENTS, [0] * AGENTS
        self.decision = Steps([self.observe(a) for a in range(AGENTS)], [0] * AGENTS, range(AGENTS))
        self.terminal = Steps(np.zeros((0, OBS)), [], [])

    def get_steps(self, name):
        return self.decision, self.terminal

    def set_actions(self, name, action):
        assert action.continuous.shape == (AGENTS, ACT)
        self.action = action.continuous

    def step(self):
        self.calls += 1
        if FakeGame.barrier and self.calls < 5:
            FakeGame.barrier.wait(timeout=5)
        if FakeGame.fail.get(self.number) == self.calls:
            raise RuntimeError("the player crashed")
        obs, reward, done, last = [], [], [], []
        for a in range(AGENTS):
            self.t[a] += 1
            r = float(1 - np.abs(self.action[a]).mean())
            if self.t[a] >= 5 + 2 * a:
                done.append(a)
                last.append((self.observe(a), r, a % 2 == 0))
                self.t[a], self.episode[a] = 0, self.episode[a] + 1
                r = 0.0
            obs.append(self.observe(a))
            reward.append(r)
        self.decision = Steps(obs, reward, range(AGENTS))
        self.terminal = Steps([x[0] for x in last] or np.zeros((0, OBS)), [x[1] for x in last], done, [x[2] for x in last])

    def close(self):
        self.closed = True


class CheckedBuffer(ppo.Buffer):
    """Every segment must be one agent of one game, in step order."""
    segments: list = []

    def add(self, seg, bootstrap_value, gamma, lambd):
        obs = np.array(seg.obs)
        owners = {(o[0], o[1], o[3]) for o in obs}
        assert len(owners) == 1, f"a segment mixes {owners}"
        assert np.all(np.diff(obs[:, 2]) == 1), f"steps out of order: {obs[:, 2]}"
        CheckedBuffer.segments.append((owners.pop(), len(obs), bootstrap_value))
        super().add(seg, bootstrap_value, gamma, lambd)


def trainer_yaml(max_steps, **extra):
    return yaml.safe_dump({"behaviors": {"Fake": {
        "hyperparameters": {"batch_size": 32, "buffer_size": 96, "learning_rate": 1e-3, "beta": 0.005,
                            "num_epoch": 2, "learning_rate_schedule": "constant", "ratio": "per_dimension"},
        "network_settings": {"normalize": True, "hidden_units": 8, "num_layers": 1},
        "reward_signals": {"extrinsic": {"gamma": 0.99}},
        "max_steps": max_steps, "time_horizon": 8, "summary_freq": 100, "checkpoint_interval": 200, **extra}}})


class InTempFolder(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        old = os.getcwd()
        os.chdir(self.dir)
        self.addCleanup(os.chdir, old)
        FakeGame.made, FakeGame.fail, FakeGame.barrier = [], {}, None
        CheckedBuffer.segments = []
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)

    def train(self, *args, max_steps=400, buffer=CheckedBuffer):
        Path("fake.yaml").write_text(trainer_yaml(max_steps))
        out = io.StringIO()
        with mock.patch.object(ppo, "UnityEnvironment", FakeGame), mock.patch.object(ppo, "Buffer", buffer), \
                contextlib.redirect_stdout(out):
            ppo.main(["fake.yaml", "--run-id", "run", *args])
        return out.getvalue()

    def checkpoint(self):
        return torch.load("results/run/checkpoint.pt", map_location="cpu")


# ======================================================================================== the trainer

class Trainer(InTempFolder):
    def test_without_new_options_the_update_is_the_originals(self):
        # golden values: the trainer as it was before --env/--resume, run on this fake game with seed 1
        torch.set_num_threads(1)
        self.train(buffer=ppo.Buffer)
        state = self.checkpoint()
        self.assertEqual(state["steps"], GOLDEN["steps"])
        for net in ("actor", "critic"):
            total = sum(float(v.double().abs().sum()) for v in state[net].values())
            self.assertAlmostEqual(total, GOLDEN[net], delta=2e-3)
        np.testing.assert_allclose(state["actor"]["mean.weight"][0][:4].numpy(), GOLDEN["mean.weight"], atol=1e-5)
        game, = FakeGame.made                                        # the Editor: no executable, no extra arguments
        self.assertIsNone(game.file_name)
        self.assertEqual((game.seed, game.kwargs), (1, {"timeout_wait": 600}))
        self.assertEqual(sorted(p.name for p in Path("results/run").glob("*.onnx")),
                         sorted(["Fake.onnx", *GOLDEN["snapshots"]]))

    def test_several_players_step_together_and_keep_their_agents_apart(self):
        FakeGame.barrier = threading.Barrier(3)
        self.train("--env", "player.exe", "--num-envs", "3", "--base-port", "6000", "--no-snapshots")
        self.assertEqual([g.worker_id for g in FakeGame.made], [0, 1, 2])
        self.assertEqual(len({g.seed for g in FakeGame.made}), 3)
        self.assertTrue(all(g.seed < 900_000 and g.kwargs["no_graphics"] and g.kwargs["base_port"] == 6000
                            for g in FakeGame.made))
        self.assertTrue(all(g.closed for g in FakeGame.made))
        self.assertEqual({owner[0] for owner, _, _ in CheckedBuffer.segments}, {0, 1, 2})
        self.assertGreaterEqual(self.checkpoint()["steps"], 400)
        self.assertEqual([p.name for p in Path("results/run").glob("*.onnx")], ["Fake.onnx"])   # no snapshots

    def test_resume_continues_steps_optimizer_and_normalizer(self):
        self.train(max_steps=200)
        before = self.checkpoint()
        with self.assertRaises(SystemExit):
            self.train(max_steps=400)                               # without --resume: still refuses to overwrite
        out = self.train("--resume", max_steps=400)
        after = self.checkpoint()
        self.assertIn(f"at step {before['steps']:,}", out)
        self.assertGreaterEqual(after["steps"], 400)
        self.assertGreater(float(after["actor"]["norm.count"]), float(before["actor"]["norm.count"]))
        step = lambda s: float(s["optimizer"]["state"][0]["step"])
        self.assertGreater(step(after), step(before))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.train("--resume", "--init", "results/run/checkpoint.pt")

    def test_resume_loads_exactly_what_was_saved(self):
        self.train(max_steps=200)
        before = self.checkpoint()
        self.train("--resume", max_steps=200)                        # nothing left to do: saved again, unchanged
        after = self.checkpoint()
        self.assertEqual(after["steps"], before["steps"])
        for net in ("actor", "critic"):
            for k, v in before[net].items():
                torch.testing.assert_close(after[net][k], v, rtol=0, atol=0)
        for k, v in before["optimizer"]["state"][0].items():
            torch.testing.assert_close(after["optimizer"]["state"][0][k], v, rtol=0, atol=0)

    def test_a_crashed_player_is_restarted_and_the_run_goes_on(self):
        FakeGame.fail = {1: 12}
        out = self.train("--env", "player.exe", "--num-envs", "2")
        self.assertIn("Player 1 failed", out)
        self.assertIn("Player 1 restarted", out)
        first, crashed, again = FakeGame.made
        self.assertTrue(crashed.closed)
        self.assertNotEqual(again.seed, crashed.seed)
        self.assertNotEqual(again.worker_id, crashed.worker_id)
        self.assertGreater(again.calls, 0)
        self.assertGreaterEqual(self.checkpoint()["steps"], 400)
        # the crashed player's unfinished trajectories were kept, bootstrapped with the critic's value
        kept = [s for s in CheckedBuffer.segments if s[0][0] == crashed.worker_id and s[2] != 0.0]
        self.assertTrue(kept)

    def test_control_file_stops_with_a_checkpoint(self):
        Path("control").write_text("stop")
        self.train("--env", "player.exe", "--control", "control")
        self.assertEqual(self.checkpoint()["steps"], 0)
        self.assertEqual(json.loads(Path("results/run/progress.json").read_text()), {"steps": 0, "max_steps": 400})
        os.utime("control", (0, 0))                                  # nobody rewrites it: the supervisor is gone
        Path("control").write_text("go")
        self.assertEqual(ppo.read_control("control"), "go")
        os.utime("control", (0, 0))
        self.assertEqual(ppo.read_control("control"), "stop")


# golden values, computed with the original training/ppo_trainer.py (commit 1840b92) on FakeGame
GOLDEN = {"steps": 403, "actor": 464.1725612021256, "critic": 467.2389949477948,
          "mean.weight": [0.00907137617468834, -0.02982199750840664, 0.02301330305635929, 0.014148421585559845],
          "snapshots": ["Fake-202.onnx", "Fake-403.onnx"]}


# ======================================================================================== the evaluation

class KickGame(FakeGame):
    """A kicker drill: 20 observations (the last 12 are the ball's). Agent a kicks on step 3 + a; agent 3 falls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.behavior_specs = {"Fake": Spec([Shape((20,))], Action(ACT))}

    def observe(self, agent):
        o = np.zeros(20)
        kicked = self.t[agent] >= 3 + agent
        angle = np.radians([1.0, 10.0, 2.0, 0.0][agent])
        speed = [8.0, 8.0, 4.0, 0.0][agent]
        o[-9:-6] = np.array([np.sin(angle), 0.5, np.cos(angle)]) * speed / 10     # ball velocity
        o[-6:-3] = [0, 0, 1]                                                      # shot direction
        o[-3], o[-2] = 8.0 / 20, float(kicked)
        return o

    def step(self):
        obs, reward, done, last = [], [], [], []
        for a in range(AGENTS):
            self.t[a] += 1
            r = 0.0
            if a < 3 and self.t[a] == 3 + a:
                r = ev.FOOT_REWARD + ev.SCORE_REWARD * [0.9, 0.7, 0.4][a]
            if self.t[a] >= 6 + 3 * a or (a == 3 and self.t[a] == 2):
                done.append(a)
                last.append((self.observe(a), r - (ev.FALL_PENALTY if a == 3 else 0), False))
                self.t[a], r = 0, 0.0
            obs.append(self.observe(a))
            reward.append(r)
        self.decision = Steps(obs, reward, range(AGENTS))
        self.terminal = Steps([x[0] for x in last] or np.zeros((0, 20)), [x[1] for x in last], done, [False] * len(done))


class Evaluation(InTempFolder):
    def test_shots_are_asked_at_the_scenes_speed(self):
        # the scene's value counts, not HumanoidMatch.shotSpeed's C# default (10)
        scene = (ROOT / "UnityProject/Assets/Scenes/HumanoidMatch.unity").read_text(encoding="utf-8")
        speed = float(re.search(r"^  shotSpeed: (\S+)$", scene, re.M).group(1))
        shot, = [b for b in ev.SETTINGS["kicker"]["bands"] if b["name"] == "shot"]
        self.assertEqual((shot["env"]["kick_min_ball_speed"], shot["env"]["kick_max_ball_speed"]), (speed, speed))
        config = yaml.safe_load((ROOT / "config/continuous.yaml").read_text())
        env, = [v["env"] for v in config["variants"]["kicker"]["plateau"] if v["name"] == "shot_speeds"]
        self.assertEqual((env["kick_min_ball_speed"] + env["kick_max_ball_speed"]) / 2, speed)

    def test_each_agent_gives_the_same_number_of_episodes_and_the_reward_decodes(self):
        norm = ppo.Normalizer(20, True)
        torch.save({"actor": ppo.Actor(20, ACT, 8, 1, norm).state_dict()}, "policy.pt")
        with mock.patch.object(ppo, "UnityEnvironment", KickGame):
            result = ev.evaluate("policy.pt", "kicker", "player.exe", num_envs=2, seed_offset=5000, episodes=3)
        self.assertEqual(result["episodes"], 4 * AGENTS * 3)           # not "the first N": falls are short
        self.assertEqual(result["seeds"], [1_005_001, 1_005_002, 1_005_003, 1_005_004])
        m = result["measures"]
        self.assertEqual(m["foot_touched"]["value"], 0.75)
        self.assertEqual(m["no_fall"]["value"], 0.75)
        self.assertAlmostEqual(m["kick_score"]["value"], (0.9 + 0.7 + 0.4) / 4, places=4)
        self.assertAlmostEqual(m["kick_score_touched"]["value"], (0.9 + 0.7 + 0.4) / 3, places=4)
        self.assertEqual(m["direction_3deg"]["value"], 0.5)            # agents 0 (1 degree) and 2 (2 degrees)
        self.assertEqual(m["speed_10pct"]["value"], 0.5)               # agents 0 and 1 (the asked 8 m/s)
        self.assertEqual(m["on_target"]["value"], 0.25)                # agent 0 alone
        self.assertEqual(m["foot_touched"]["n"], 48)
        self.assertLess(m["foot_touched"]["lo"], 0.75)
        self.assertGreater(m["foot_touched"]["hi"], 0.75)
        self.assertEqual(set(result["bands"]), {"pass", "shot"})
        self.assertTrue(result["differences_from_match"])

    def test_walking_measures(self):
        def obs(stand=False, speed=1.5):
            o = np.zeros(20)
            o[2], o[3], o[4], o[7] = 1.0, 0.0 if stand else 1.5 / 6, float(stand), speed / 6
            return o

        good = ev.WalkEpisode(obs())
        for _ in range(39):                                             # 40 walking decisions: 20 to start, 2 windows
            good.update(obs(), 1.0, False)
        good.update(obs(), 1.0, True)                                   # the time limit
        slow_then_fell = ev.WalkEpisode(obs(speed=1.0))
        for _ in range(29):
            slow_then_fell.update(obs(speed=1.0), 1.0, False)
        slow_then_fell.update(obs(stand=True, speed=0), 0.0, False)
        slow_then_fell.update(obs(stand=True, speed=0), -ev.FALL_PENALTY, True)
        m = ev.measures("walker", [good.result(), slow_then_fell.result()])
        self.assertEqual((good.r["windows"], good.r["good"], slow_then_fell.r["windows"]), (2, 2, 1))
        self.assertAlmostEqual(m["speed_10pct"]["value"], 2 / 3)
        self.assertEqual(m["no_fall"]["value"], 0.5)
        self.assertAlmostEqual(m["falls_per_minute"]["value"], 1 / (71 * 0.1 / 60), places=4)
        self.assertGreater(m["idle_falls_per_minute"]["value"], 0)
        self.assertGreater(m["falls_per_minute"]["se"], 0)


# ======================================================================================== the supervisor

def m(value, se=0.01, better=1, n=1000):
    return dict(value=value, se=se, better=better, n=n, lo=value - 2 * se, hi=value + 2 * se)


class Rules(unittest.TestCase):
    def test_promotion(self):
        champion = {"kick_score": m(0.70), "no_fall": m(0.99, 0.002), "falls_per_minute": m(0.2, 0.02, -1),
                    "speed_ratio": m(1.0, 0.001, 0)}
        rule = lambda **new: tf.promote(champion, {**champion, **new}, ["kick_score", "no_fall"], 2.0, 2.0)
        self.assertTrue(rule(kick_score=m(0.75))[0])
        self.assertFalse(rule()[0])                                              # equal
        self.assertFalse(rule(kick_score=m(0.72))[0])                            # within the noise
        self.assertFalse(rule(kick_score=m(0.80), no_fall=m(0.97, 0.002))[0])    # better, but one clearly worse
        self.assertFalse(rule(kick_score=m(0.80), falls_per_minute=m(0.4, 0.02, -1))[0])    # lower is better
        self.assertTrue(rule(kick_score=m(0.80), speed_ratio=m(0.5, 0.001, 0))[0])          # information only
        self.assertFalse(rule(falls_per_minute=m(0.05, 0.02, -1))[0])            # not a target measure

    def test_the_skill_further_from_its_targets_gets_more_rounds(self):
        credit = {}
        picks = [tf.pick_skill(credit, {"kicker": 0.30, "walker": 0.10}) for _ in range(40)]
        self.assertEqual(picks.count("kicker"), 30)
        credit = {}
        picks = [tf.pick_skill(credit, {"kicker": 0.5, "walker": 0.0}) for _ in range(40)]
        self.assertEqual(picks.count("walker"), 10)                              # never starved

    def test_variants_change_on_a_plateau(self):
        normal, plateau = [{"name": "a"}, {"name": "b", "env": {"x": 1}}], [{"name": "c", "hyper": {"beta": 0}}]
        self.assertEqual([tf.pick_variant(normal, plateau, i, 0, 3)["name"] for i in range(3)], ["a", "b", "a"])
        self.assertEqual(tf.pick_variant(normal, plateau, 7, 3, 3)["name"], "c")
        pair = tf.pick_variant(normal, plateau, 8, 4, 3)
        self.assertIn("+", pair["name"])
        self.assertEqual(pair, tf.pick_variant(normal, plateau, 8, 4, 3))        # the same after a restart

    def test_players_from_free_memory(self):
        self.assertEqual(tf.players_for(3.3, 0.6, 0.8, 2.0, 6), 1)
        self.assertEqual(tf.players_for(4.1, 0.6, 0.8, 2.0, 6), 2)
        self.assertEqual(tf.players_for(20.0, 0.5, 0.8, 2.0, 6), 6)
        self.assertEqual(tf.players_for(0.5, 0.6, 0.8, 2.0, 6), 1)

    def test_pooling_weighs_by_what_a_value_was_taken_over(self):
        a, b = dict(m(0.8, 0.02, n=100)), dict(m(0.5, 0.01, n=300))
        pooled = tf.pool({"x": a}, {"x": b})["x"]
        self.assertAlmostEqual(pooled["value"], 0.575)
        self.assertAlmostEqual(pooled["se"], math.hypot(0.02 * 100, 0.01 * 300) / 400)
        self.assertEqual((pooled["n"], pooled["weight"], pooled["better"]), (400, 400, 1))
        ratio = dict(m(0.2, n=10), weight=30.0)                        # a rate: weighted by minutes, not by episodes
        self.assertAlmostEqual(tf.pool({"x": ratio}, {"x": dict(m(0.4, n=10), weight=10.0)})["x"]["value"], 0.25)
        nothing = m(0.0, 0.0, n=0)
        self.assertEqual(tf.pool({"x": nothing}, {"x": a})["x"], a)

    def test_a_promotion_has_to_hold_on_fresh_seeds(self):
        champion = {"kick_score": m(0.50), "no_fall": m(0.99, 0.002)}
        look = lambda score, fall=0.99: (champion, {"kick_score": m(score), "no_fall": m(fall, 0.002)})
        confirm = lambda first, fresh: tf.confirm_promotion(first, fresh, ["kick_score", "no_fall"], 2.0, 2.0)
        self.assertTrue(confirm(look(0.56), look(0.55))[0])
        self.assertTrue(confirm(look(0.60), look(0.51))[0])            # smaller, but the same way, and 2 sigma together
        self.assertFalse(confirm(look(0.60), look(0.49))[0])           # the other way round on fresh seeds
        self.assertFalse(confirm(look(0.53), look(0.501))[0])          # the same way, but not 2 sigma together
        self.assertFalse(confirm(look(0.60), look(0.60, fall=0.96))[0])           # something got worse
        # the winner must be the measure that won: another one doing well on the fresh seeds does not count
        self.assertFalse(confirm(look(0.60), look(0.45, fall=0.999))[0])

    def test_round_18_is_now_a_promotion(self):
        # history.csv round 18 (sharp_aim) against champion k0012, from state.json and evals/: {name: (value, se)}
        k0012 = {"foot_touched": (0.98484, 0.00156), "kick_score": (0.72963, 0.00380),
                 "kick_score_touched": (0.74050, 0.00369), "direction_3deg": (0.54906, 0.00622),
                 "speed_10pct": (0.52391, 0.00624), "on_target": (0.37328, 0.00604), "no_fall": (0.99844, 0.00058)}
        r0018 = {"foot_touched": (0.98219, 0.00236), "kick_score": (0.74009, 0.00530),
                 "kick_score_touched": (0.75276, 0.00512), "direction_3deg": (0.62156, 0.00857),
                 "speed_10pct": (0.54125, 0.00880), "on_target": (0.42250, 0.00873), "no_fall": (0.99844, 0.00083)}
        champion, challenger = ({k: m(*v) for k, v in t.items()} for t in (k0012, r0018))
        names = tf.winning_measures(CONFIG, "kicker")
        self.assertTrue(tf.promote(champion, challenger, names, **tf.promotion_limits(CONFIG, "kicker"))[0])
        better, reason = tf.promote(champion, challenger, names, 2.0, 2.0)
        self.assertTrue(better, reason)
        self.assertEqual(reason, "better: direction_3deg +6.8, on_target +4.6")
        old = [n for n in names if n not in ("direction_3deg", "on_target")]
        self.assertFalse(tf.promote(champion, challenger, old, 2.0, 2.0)[0])       # what threw it away
        # the same gains with any other measure clearly worse, a winning one or not: still no
        for name in set(k0012) - {"direction_3deg", "on_target"}:
            worse = {**challenger, name: m(champion[name]["value"] - 0.1, champion[name]["se"])}
            better, reason = tf.promote(champion, worse, names, 2.0, 2.0)
            self.assertEqual((better, reason.split()[:2]), (False, ["worse:", name]))
            self.assertFalse(tf.confirm_promotion((champion, challenger), (champion, worse), names, 2.0, 2.0)[0], name)

    # smoke/eval4x, 1,024 episodes each: {name: (value, se, better)}
    W0000 = {"speed_10pct": (0.3927, 0.0137, 1), "speed_ratio": (0.5049, 0.0167, 0), "falls_per_minute": (0.1711, 0.0135, -1),
             "idle_falls_per_minute": (0.1502, 0.0178, -1), "no_fall": (0.8418, 0.0114, 1)}
    R0011 = {"speed_10pct": (0.3560, 0.0134, 1), "speed_ratio": (0.4534, 0.0165, 0), "falls_per_minute": (0.1231, 0.0113, -1),
             "idle_falls_per_minute": (0.1191, 0.0158, -1), "no_fall": (0.8838, 0.0100, 1)}

    def walker(self):
        champion, challenger = ({k: m(*v) for k, v in t.items()} for t in (self.W0000, self.R0011))
        return champion, challenger, tf.winning_measures(CONFIG, "walker")

    def test_a_walker_cannot_win_by_walking_less(self):
        champion, challenger, names = self.walker()
        limits = tf.promotion_limits(CONFIG, "walker")
        self.assertTrue(tf.promote(champion, challenger, names, 2.0, 2.0)[0])           # without the guards it passed
        better, reason = tf.promote(champion, challenger, names, 2.0, 2.0, ["speed_ratio"])
        self.assertEqual((better, reason), (False, "worse: speed_ratio -2.2"))
        better, reason = tf.promote(champion, challenger, names, **limits)
        self.assertEqual(reason, "worse: speed_ratio -2.2; below the floor: speed_10pct -2.8, speed_ratio -3.1")
        # it guards the pooled second look too
        same_speed = {**challenger, "speed_ratio": champion["speed_ratio"], "speed_10pct": champion["speed_10pct"]}
        self.assertTrue(tf.confirm_promotion((champion, same_speed), (champion, same_speed), names, **limits)[0])
        slower = {**same_speed, "speed_ratio": m(0.42, 0.0167, 0)}
        better, reason = tf.confirm_promotion((champion, same_speed), (champion, slower), names, **limits)
        self.assertFalse(better)
        self.assertIn("worse: speed_ratio", reason)
        # towards 1 is no worse from either side, too fast is, and by itself it never wins
        rule = lambda old, new: tf.promote({**champion, "speed_ratio": m(old, 0.0167, 0)},
                                           {**champion, "speed_ratio": m(new, 0.0167, 0)}, names, 2.0, 2.0, ["speed_ratio"])
        self.assertEqual(rule(0.5, 0.9), (False, "no target measure better beyond the noise"))
        self.assertTrue(rule(0.9, 1.4)[1].startswith("worse: speed_ratio"))
        self.assertTrue(rule(1.4, 1.1)[1].startswith("no target"))

    def test_small_losses_cannot_add_up_below_the_floor(self):
        champion, challenger, names = self.walker()
        limits = tf.promotion_limits(CONFIG, "walker")
        # a champion that has already slipped, and a challenger within the noise of it in speed
        crept = {**champion, "speed_ratio": m(0.48, 0.0167, 0)}
        next_one = {**challenger, "speed_ratio": m(0.46, 0.0167, 0), "speed_10pct": champion["speed_10pct"]}
        self.assertTrue(tf.promote(crept, next_one, names, 2.0, 2.0, ["speed_ratio"])[0])
        self.assertEqual(tf.promote(crept, next_one, names, **limits), (False, "below the floor: speed_ratio -2.7"))
        self.assertFalse(tf.confirm_promotion((crept, next_one), (crept, next_one), names, **limits)[0])
        just = {**next_one, "speed_ratio": m(0.48, 0.0167, 0)}                          # 1.5 below: within the noise
        self.assertTrue(tf.promote(crept, just, names, **limits)[0])
        self.assertEqual(tf.promotion_limits(CONFIG, "kicker")["floor"], {"foot_touched": 0.9812, "no_fall": 0.9982})
        plain = {"promotion": {"z_better": 2.0, "z_worse": 2.0}}                       # both guards are optional
        self.assertEqual(tf.promotion_limits(plain, "walker"),
                         dict(z_better=2.0, z_worse=2.0, closer_to_one=[], floor={}))

    def test_the_extra_measures_come_from_the_config_and_are_the_evaluators(self):
        self.assertEqual(tf.winning_measures(CONFIG, "kicker"),
                         ["kick_score", "foot_touched", "no_fall", "kick_score_touched", "direction_3deg", "on_target"])
        self.assertEqual(tf.winning_measures(CONFIG, "walker"), ["no_fall", "falls_per_minute", "speed_10pct"])
        episode = {"kicker": dict(foot=True, touched=True, fell=False, score=0.5, angle=1.0, ratio=1.0),
                   "walker": dict(fell=False, idle_fell=False, minutes=1.0, stand_minutes=0.5, windows=1, good=1,
                                  ratio_sum=1.0)}
        for skill in tf.SKILLS:                                        # a misspelled name would silently never win
            known = ev.measures(skill, [episode[skill]] * 2)
            for name in tf.winning_measures(CONFIG, skill):
                self.assertNotEqual(known[name]["better"], 0, name)
            limits = tf.promotion_limits(CONFIG, skill)                 # nor would a guard guard anything
            self.assertLessEqual(set(limits["closer_to_one"]), set(known))
            for name in limits["floor"]:
                self.assertTrue(known[name]["better"] or name in limits["closer_to_one"], name)
        plain = {"targets": CONFIG["targets"], "promotion": {"z_better": 2.0, "z_worse": 2.0}}     # no "also"
        self.assertEqual(tf.winning_measures(plain, "kicker"), ["kick_score", "foot_touched", "no_fall"])


CONFIG = yaml.safe_load((ROOT / "config" / "continuous.yaml").read_text())


class FakeProcess:
    pid = 4_000_000                                                              # no such process

    def __init__(self, work, polls=1):
        self.work, self.polls, self.done = work, polls, None

    def poll(self):
        if self.done is None:
            self.polls -= 1
            if self.polls <= 0:
                self.work()
                self.done = 0
        return self.done

    def kill(self):
        self.done = -9


class FakeJobs:
    """Training writes a checkpoint and its progress; evaluating writes the quality written in the checkpoint."""

    def __init__(self, root):
        self.root, self.trained, self.evaluated = root, [], []
        self.quality = lambda current: 0.5           # of the checkpoint a round produces
        self.measured = lambda q, offset: q          # what an evaluation on these seeds reads
        self.players = []                            # per training launch
        self.during_training = lambda current: None
        self.polls = 1
        names = ["kick_score", "kick_score_touched", "foot_touched", "no_fall", "speed_10pct"]
        self.report = lambda q: {name: m(q) for name in names}       # the measures of an evaluation that reads q

    def train(self, current, player, players, port, control, champion):
        out = self.root / "results" / current["run_id"]
        self.trained.append((current["run_id"], current["variant"], (out / "checkpoint.pt").exists(), champion))
        self.players.append(players)

        def work():
            if Path(control).read_text() == "stop":
                return
            out.mkdir(parents=True, exist_ok=True)
            (out / "checkpoint.pt").write_text(str(self.quality(current)))
            (out / "progress.json").write_text(json.dumps({"steps": current["max_steps"]}))

        self.during_training(current)
        return FakeProcess(work, self.polls)

    def evaluate(self, skill, checkpoint, player, players, port, offset, out):
        self.evaluated.append((skill, offset))

        def work():
            q = self.measured(float(Path(checkpoint).read_text()), offset)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"measures": self.report(q)}))

        return FakeProcess(work)


class SupervisorCase(InTempFolder):
    """A supervisor in a temporary folder, with fake jobs (no tests of its own)."""

    def setUp(self):
        super().setUp()
        self.config = json.loads(json.dumps(CONFIG))
        # the load limits are tuned to the laptop in the config: here fixed ones, so that the rules are tested, not the tuning
        self.config["guard"].update(keep_free_gb=2.0, fewer_below_gb=1.5, pause_below_gb=1.0, commit_limit=0.90)
        self.config["training"]["max_players"] = 6
        self.config["match"]["auto"]["max_players"] = 4
        # and fixed recipes, whatever is being tried at the moment
        self.config["variants"]["kicker"]["normal"] = [
            {"name": "repeat"}, {"name": "no_entropy", "hyper": {"beta": 0.0}},
            {"name": "sharp_aim", "env": {"kick_accuracy_bonus_weight": 0.5, "kick_accuracy_bonus_angle": 5.0}},
            {"name": "low_lr", "hyper": {"learning_rate": 0.00002, "beta": 0.0}}]
        self.config["plateau_after"] = 3
        self.config["players"].pop("match_eval")          # no automatic match evaluation here (MatchEvaluations)
        self.config["match"].pop("gate", None)            # the drill decides here (MatchGate has its own)
        self.config["match"].pop("flags", None)           # match reports without flags here (MatchFlags has its own)
        self.config["promotion"].pop("floor")             # the real floors; the fake game's numbers are not real
        for path in self.config["champions"].values():
            (self.dir / path).parent.mkdir(parents=True)
            (self.dir / path).write_text("0.5")
        for path in self.config["players"].values():
            (self.dir / path).parent.mkdir(parents=True)
            (self.dir / path).write_text("player")
        (self.dir / "config").mkdir()
        for spec in self.config["variants"].values():
            for v in [spec, *spec["normal"], *spec["plateau"]]:
                if "config" in v:
                    (self.dir / v["config"]).write_text((ROOT / v["config"]).read_text())
        (self.dir / "experiments/humanoid_match").mkdir(parents=True)
        self.folder = self.dir / "experiments/continuous"
        self.folder.mkdir()
        self.jobs = FakeJobs(self.dir)
        self.now = 0.0
        self.free = 8.0

    def supervisor(self):
        def sleep(seconds):
            self.now += seconds

        sensors = lambda: dict(temp=60, ac=True, free=self.free, commit=0.5)
        s = tf.Supervisor(self.dir, self.config, self.folder, jobs=self.jobs, sensors=sensors, sleep=sleep,
                          clock=lambda: self.now)
        s.say = lambda text: None
        return s

    def state(self):
        return json.loads((self.folder / "state.json").read_text())

    def history(self):
        return (self.folder / "history.csv").read_text().splitlines()[1:]

    def match(self, label, score):
        report = dict(label=label, meanKickScore=score, kicks=100, kicksTouched=int(100 * score), passes=100,
                      passesCompleted=int(100 * score), shots=100, shotsOnTarget=int(100 * score))
        (self.dir / "experiments/humanoid_match" / (label + "_eval.json")).write_text(json.dumps(report))


class Supervisor(SupervisorCase):
    def test_a_better_challenger_is_promoted_and_nothing_is_overwritten(self):
        self.jobs.quality = lambda current: 0.7
        self.assertEqual(self.supervisor().run(max_rounds=2), "max_rounds")
        state = self.state()
        for skill, champion in state["champions"].items():
            self.assertNotEqual(champion["id"][1:], "0000", skill)
            self.assertTrue(champion["checkpoint"].startswith("results/forever_"))
        for path in self.config["champions"].values():
            self.assertEqual((self.dir / path).read_text(), "0.5")
        self.assertEqual([row.split(",")[6] for row in self.history()], ["promoted", "promoted"])
        status = (self.folder / "status.md").read_text()
        ids = [state["champions"][s]["id"] for s in ("kicker", "walker")]
        self.assertIn(f"forever_{ids[0]}_{ids[1]}_r1", status)
        cfg = yaml.safe_load(next((self.folder / "rounds").glob("*kicker*.yaml")).read_text())
        behavior = cfg["behaviors"]["HumanoidKick"]
        self.assertEqual((behavior["max_steps"], behavior["checkpoint_interval"]), (1500000, 250000))

    def test_a_plateau_moves_to_other_variants_and_never_stops_by_itself(self):
        self.assertEqual(self.supervisor().run(max_rounds=12), "max_rounds")
        self.assertEqual(self.state()["champions"]["kicker"]["id"], "k0000")
        variants = [row.split(",")[3] for row in self.history() if row.split(",")[2] == "kicker"]
        self.assertEqual(variants[:4], ["repeat", "no_entropy", "sharp_aim", "high_lr"])
        self.assertIn("PLATEAU", (self.folder / "status.md").read_text())
        self.assertEqual(len({row.split(",")[4] for row in self.history()}), 12)      # 12 separate run folders

    def test_stop_file_saves_the_round_and_the_next_start_resumes_it(self):
        self.jobs.polls = 3
        self.jobs.during_training = lambda current: (self.folder / "STOP").write_text("")
        self.assertEqual(self.supervisor().run(max_rounds=1), "stopped")
        current = self.state()["current"]
        self.assertEqual(current["phase"], "train")
        self.assertEqual((self.folder / "control").read_text(), "stop")
        (self.folder / "STOP").unlink()
        self.jobs.during_training = lambda current: None
        self.supervisor().run(max_rounds=1)
        self.assertEqual([t[0] for t in self.jobs.trained], [current["run_id"]] * 2)
        self.assertEqual(len(self.history()), 1)

    def test_state_survives_a_kill_in_the_middle_of_a_round(self):
        def killed(current):
            out = self.dir / "results" / current["run_id"]
            out.mkdir(parents=True)
            (out / "checkpoint.pt").write_text("half")                # saved part way, then the power goes
            (out / "progress.json").write_text(json.dumps({"steps": 250000}))
            raise SystemExit("killed")

        self.jobs.during_training = killed
        with self.assertRaises(SystemExit):
            self.supervisor().run(max_rounds=1)
        run_id = self.state()["current"]["run_id"]
        evaluated = len(self.jobs.evaluated)
        self.jobs.during_training = lambda current: None
        self.supervisor().run(max_rounds=1)
        self.assertEqual(self.jobs.trained[-1][0], run_id)
        self.assertTrue(self.jobs.trained[-1][2], "the checkpoint is there: Jobs.train passes --resume")
        self.assertEqual(len(self.jobs.evaluated), evaluated + 1)      # the champions' results were kept
        self.assertIsNone(self.state()["current"])
        self.assertEqual(len(self.history()), 1)
        self.assertEqual(list(self.folder.glob("*.tmp")), [])

    def test_a_missing_training_player_is_said_before_anything_starts(self):
        (self.dir / self.config["players"]["kick32"]).unlink()
        with self.assertRaisesRegex(SystemExit, "MotorKickTrain32"):
            self.supervisor().run(max_rounds=1)
        self.assertEqual((self.jobs.trained, self.jobs.evaluated), ([], []))

    def test_the_kicker_trains_on_32_kickers_and_is_evaluated_on_16(self):
        self.jobs.quality = lambda current: 0.7
        train, evaluate, used = self.jobs.train, self.jobs.evaluate, []
        self.jobs.train = lambda current, player, *rest: (used.append(("train", player.stem)), train(current, player, *rest))[1]
        self.jobs.evaluate = lambda skill, checkpoint, player, *rest: (
            used.append(("eval", player.stem)) if skill == "kicker" else None, evaluate(skill, checkpoint, player, *rest))[1]
        self.supervisor().run(max_rounds=1)
        self.assertEqual({name for what, name in used if what == "train"}, {"MotorKickTrain32"})
        self.assertEqual({name for what, name in used if what == "eval"}, {"MotorKickTrain"})

    def test_the_trainer_is_started_with_init_then_resume(self):
        jobs = tf.Jobs(self.dir, self.folder / "logs")
        started = []
        jobs._start = lambda args, log: started.append([str(a) for a in args])
        current = dict(run_id="forever_kicker_r0001", config="c.yaml", round=1)
        jobs.train(current, Path("p.exe"), 4, 5005, Path("control"), Path("champion.pt"))
        out = self.dir / "results/forever_kicker_r0001"
        out.mkdir(parents=True)
        (out / "checkpoint.pt").write_text("x")
        jobs.train(current, Path("p.exe"), 4, 5005, Path("control"), Path("champion.pt"))
        self.assertIn("--init", started[0])
        self.assertNotIn("--resume", started[0])
        self.assertIn("--resume", started[1])
        self.assertNotIn("--init", started[1])

    def test_repeated_failure_drops_the_round_and_goes_on(self):
        self.jobs.train = lambda *args: FakeProcess(lambda: None)
        self.assertEqual(self.supervisor().run(max_rounds=1), "max_rounds")
        self.assertEqual(self.history()[0].split(",")[6], "failed")
        self.assertEqual(self.state()["champions"]["kicker"]["id"], "k0000")
        self.assertGreaterEqual(self.now, 600)                         # backed off before the next round

    def test_a_lucky_promotion_is_not_confirmed(self):
        self.jobs.quality = lambda current: 0.7
        self.jobs.measured = lambda q, offset: 0.5 if offset else q       # only good on the usual seeds
        self.assertEqual(self.supervisor().run(max_rounds=2), "max_rounds")
        state = self.state()
        self.assertEqual([c["id"][1:] for c in state["champions"].values()], ["0000", "0000"])
        self.assertEqual([row.split(",")[6] for row in self.history()], ["not confirmed on fresh seeds"] * 2)
        # champion and challenger on the same fresh seeds, never the same seeds twice
        self.assertEqual([o for _, o in self.jobs.evaluated if o], [1000, 1000, 2000, 2000])
        self.assertEqual(state["offsets_used"], 2)

    def test_a_confirmed_promotion_keeps_both_looks(self):
        self.jobs.quality = lambda current: 0.7
        self.jobs.measured = lambda q, offset: q - 0.1 if offset and q > 0.6 else q
        self.supervisor().run(max_rounds=1)
        champion, = [c for c in self.state()["champions"].values() if c["id"][1:] != "0000"]
        self.assertAlmostEqual(champion["eval"]["measures"]["kick_score"]["value"], 0.65)
        self.assertEqual(champion["eval"]["measures"]["kick_score"]["n"], 2000)

    def test_a_kill_during_the_fresh_evaluation_uses_the_same_seeds_again(self):
        self.jobs.quality = lambda current: 0.7

        def killed(q, offset):
            if offset:
                raise SystemExit("killed")
            return q

        self.jobs.measured = killed
        with self.assertRaises(SystemExit):
            self.supervisor().run(max_rounds=1)
        self.assertEqual(self.state()["current"]["fresh"], {"offset": 1000})
        self.jobs.measured = lambda q, offset: q
        self.supervisor().run(max_rounds=1)
        self.assertEqual({o for _, o in self.jobs.evaluated if o}, {1000})
        self.assertEqual((self.history()[0].split(",")[6], self.state()["offsets_used"]), ("promoted", 1))
        s = self.supervisor()
        self.assertEqual(s.fresh_offset({}), 2000)                        # the final confirmation counts on from here
        self.assertEqual(self.supervisor().fresh_offset({}), 3000)        # also after a restart

    def test_the_memory_limits_are_the_supervisors_own(self):
        s = self.supervisor()
        read = lambda free, commit=0.5, temp=60: (setattr(s, "sensors", lambda: dict(
            temp=temp, ac=True, free=free, commit=commit)), s.hardware()[0])[1]
        self.assertEqual(read(2.5), "go")                             # arena_runner's 3 GB reserve would restart
        self.assertEqual(read(1.6), "go")
        self.assertEqual(read(1.4), "restart")
        self.assertEqual(read(1.0), "restart")
        self.assertEqual(read(0.9), "pause")
        self.assertEqual(read(8.0, commit=0.95), "restart")
        self.assertEqual(read(8.0, temp=90), "pause")                 # heat: still arena_runner's rules

    def test_a_variant_can_start_from_another_checkpoint_than_the_champion(self):
        other = self.dir / "results" / "somebody" / "checkpoint.pt"
        kicker = self.config["variants"]["kicker"]
        kicker["normal"] = [{"name": "from_other", "init": "results/somebody/checkpoint.pt"}, {"name": "repeat"}]
        self.config["variants"]["walker"]["normal"] = [{"name": "walks"}]
        s = self.supervisor()
        s.run(max_rounds=4)
        self.assertNotIn("from_other", [v for _, v, _, _ in self.jobs.trained])       # not there: the variant is left out
        other.parent.mkdir(parents=True)
        other.write_text("0.5")
        self.jobs.trained.clear()
        self.supervisor().run(max_rounds=4)
        starts = {v: Path(c) for _, v, _, c in self.jobs.trained}
        self.assertEqual(starts["from_other"], other)
        self.assertNotEqual(starts["walks"], other)

    def test_fewer_players_until_the_next_round(self):
        self.jobs.polls = 40
        seen = []
        self.jobs.during_training = lambda current: seen.append(self.state()["cap"])
        s = self.supervisor()
        s.sensors = lambda: dict(temp=60, ac=True, free=1.2 if 10 < self.now < 80 else 8.0, commit=0.5)
        s.run(max_rounds=2)
        self.assertEqual(self.jobs.players, [6, 5, 6])                # fewer within the round, all again in the next
        self.assertEqual(seen, [6, 5, 6])

    def test_memory_of_a_player_and_of_the_trainer_is_measured(self):
        def process(name, gb, children=()):
            p = mock.Mock(pid=id(name) + int(gb * 1000))
            p.name.return_value = name
            p.memory_info.return_value.rss = int(gb * 2 ** 30)
            p.children.return_value = list(children)
            return p

        kids = [process("python.exe", 0.7), process("MotorKickTrain.exe", 0.4),
                process("MotorKickTrain.exe", 0.6), process("UnityCrashHandler64.exe", 0.02)]
        s = self.supervisor()
        with mock.patch.object(tf.psutil, "Process", return_value=process("python.exe", 0.01, kids)):
            s.watch_children(mock.Mock(pid=1), Path("MotorKickTrain.exe"), {}, {}, trainer=True, measure=True)
        self.assertEqual(s.state["player_gb"], {"MotorKickTrain": 0.51})
        self.assertEqual(s.state["trainer_gb"], 0.71)

    @unittest.skipUnless(sys.platform == "win32", "Windows priority classes")
    def test_jobs_and_what_they_start_run_below_normal(self):
        code = ("import subprocess, sys, psutil; print(int(psutil.Process().nice()), flush=True); "
                "subprocess.run([sys.executable, '-c', 'import psutil; print(int(psutil.Process().nice()))'])")
        jobs = tf.Jobs(self.dir, self.folder / "logs")
        self.assertEqual(jobs._start(["-c", code], "priority.log").wait(timeout=60), 0)
        self.assertEqual((self.folder / "logs/priority.log").read_text().split(),
                         [str(int(tf.psutil.BELOW_NORMAL_PRIORITY_CLASS))] * 2)

    def test_low_memory_pauses_until_it_is_back(self):
        readings = iter([0.9, 0.9, 8.0])
        s = self.supervisor()
        s.sensors = lambda: dict(temp=60, ac=True, free=next(readings, 8.0), commit=0.5)
        self.assertEqual(s.run(max_rounds=1), "max_rounds")
        self.assertGreaterEqual(self.now, 20)

    def test_a_trial_folder_keeps_everything_away_from_the_real_one(self):
        config = self.dir / "trial.yaml"
        config.write_text(yaml.safe_dump(self.config))
        made = []

        def fake(root, cfg, folder):
            made.append(Path(folder))
            return mock.Mock(stop_requested=lambda: False, run=lambda: "stopped")

        with mock.patch.object(tf, "ROOT", self.dir), mock.patch.object(tf, "Supervisor", fake), \
                contextlib.redirect_stdout(io.StringIO()):
            tf.main(["--config", str(config), "--folder", "trial"])
            self.assertFalse((self.folder / "supervisor.lock").exists())
            tf.main(["--config", str(config)])                              # the default is where it was
        self.assertEqual(made, [(self.dir / "trial").resolve(), self.dir / "experiments/continuous"])
        self.assertTrue((self.dir / "trial/supervisor.lock").exists())
        self.assertTrue((self.folder / "supervisor.lock").exists())

        # a whole round in the trial folder leaves the real folder's state alone
        (self.folder / "supervisor.lock").unlink()
        self.folder, real = self.dir / "trial", self.folder
        self.jobs.quality = lambda current: 0.7
        self.supervisor().run(max_rounds=1)
        self.assertEqual(self.history()[0].split(",")[6], "promoted")
        self.assertEqual(list(real.iterdir()), [])

    def test_fewer_evaluation_episodes_only_when_the_config_says_so(self):
        started = []
        for episodes in (None, 3):
            jobs = tf.Jobs(self.dir, self.folder / "logs", episodes)
            jobs._start = lambda args, log: started.append([str(a) for a in args])
            jobs.evaluate("kicker", Path("c.pt"), Path("p.exe"), 2, 5105, 0, self.folder / "out.json")
        self.assertNotIn("--episodes", started[0])
        self.assertEqual(started[1][started[1].index("--episodes") + 1], "3")
        usual = self.supervisor().build_key("kicker")
        self.config["training"]["eval_episodes"] = 3
        self.assertEqual(self.supervisor().jobs.__class__, FakeJobs)
        self.assertNotEqual(self.supervisor().build_key("kicker"), usual)  # their results are not mixed up

    def test_a_gain_in_an_extra_measure_alone_is_promoted_and_confirmed(self):
        self.jobs.quality = lambda current: 0.7
        usual = self.jobs.report(0.5)
        self.jobs.report = lambda q: {**usual, "direction_3deg": m(q), "on_target": m(q)}
        self.supervisor().run(max_rounds=2)
        results = {row.split(",")[2]: row.split(",")[6] for row in self.history()}
        self.assertEqual(results, {"kicker": "promoted", "walker": "kept"})     # they are not the walker's measures
        champion = self.state()["champions"]["kicker"]["eval"]["measures"]
        self.assertEqual(champion["direction_3deg"]["n"], 2000)                 # both looks: it went through both

    def test_episodes_per_skill_or_one_number_for_both(self):
        def sent(episodes):
            jobs, started = tf.Jobs(self.dir, self.folder / "logs", episodes), {}
            for skill in tf.SKILLS:
                jobs._start = lambda args, log: started.__setitem__(skill, [str(a) for a in args])
                jobs.evaluate(skill, Path("c.pt"), Path("p.exe"), 2, 5105, 0, self.folder / "out.json")
            return {s: a[a.index("--episodes") + 1] if "--episodes" in a else None for s, a in started.items()}

        def keys(episodes):
            self.config["training"]["eval_episodes"] = episodes
            s = self.supervisor()
            return tuple(s.build_key(skill) for skill in tf.SKILLS)

        self.assertEqual(sent({"kicker": 200, "walker": 16}), {"kicker": "200", "walker": "16"})
        self.assertEqual(sent(7), {"kicker": "7", "walker": "7"})
        self.assertEqual(sent({"walker": 16}), {"kicker": None, "walker": "16"})
        kicker, walker = keys({"kicker": 200, "walker": 16})
        self.assertEqual(keys({"kicker": 50, "walker": 16})[1], walker)       # each skill's key has its own count only
        self.assertNotEqual(keys({"kicker": 50, "walker": 16})[0], kicker)
        self.assertEqual(keys({"kicker": 200, "walker": 4})[0], kicker)
        self.assertNotEqual(keys({"kicker": 200, "walker": 4})[1], walker)
        self.assertEqual((keys(200)[0], keys(16)[1]), (kicker, walker))       # one number: the same as before
        self.assertNotEqual(keys(None)[0], kicker)

    def test_targets_need_match_reports_and_a_fresh_confirmation(self):
        for path in self.config["champions"].values():
            (self.dir / path).write_text("0.99")
        self.config["match"]["starting_labels"] = []
        rows = self.supervisor()
        rows.run(max_rounds=0)
        self.assertFalse(rows.state["finished"])                      # no match report: not met
        self.assertIn("forever_k0000_w0000_r1", (self.folder / "status.md").read_text())
        self.match("forever_k0000_w0000_r1", 0.99)
        self.assertEqual(self.supervisor().run(max_rounds=0), "max_rounds")      # one report cannot confirm
        self.match("forever_k0000_w0000_r2", 0.99)
        self.match("forever_k0001_w0000_r1", 0.10)                     # another champion's: ignored
        self.assertEqual(self.supervisor().run(max_rounds=5), "finished")
        self.assertEqual([offset for _, offset in self.jobs.evaluated if offset], [1000, 1000])
        self.assertEqual(self.jobs.trained, [])
        self.assertIn("TARGETS MET", (self.folder / "status.md").read_text())


class Reconsider(SupervisorCase):
    """--consider: earlier runs judged again."""

    def run_of(self, run_id, quality):
        out = self.dir / "results" / run_id
        out.mkdir(parents=True)
        (out / "checkpoint.pt").write_text(str(quality))
        (out / "progress.json").write_text(json.dumps({"steps": 1_500_000}))

    def judged(self):
        with open(self.folder / "history.csv", newline="") as f:
            return [(r["round"], r["variant"], r["run_id"], r["champion"], r["result"]) for r in csv.DictReader(f)]

    def test_queued_runs_are_judged_in_order_before_any_new_round(self):
        for run_id, quality in (("forever_kicker_r0018", 0.7), ("forever_kicker_r0015", 0.6),
                                ("forever_walker_r0011", 0.9)):
            self.run_of(run_id, quality)
        (self.folder / "history.csv").write_text(                    # its own round's row is already there
            "round,time,skill,variant,run_id,champion,result,reason\n18,t,kicker,sharp_aim,forever_kicker_r0018,k0000,kept,x\n")
        s = self.supervisor()
        s.consider(["forever_kicker_r0018", "forever_kicker_r0015", "forever_walker_r0011"])
        self.assertEqual(s.run(max_rounds=3), "max_rounds")
        self.assertEqual(self.judged()[1:], [
            ("18", "reconsidered", "forever_kicker_r0018", "k0000", "promoted"),
            ("15", "reconsidered", "forever_kicker_r0015", "k0018", "kept"),       # against the new champion
            ("11", "reconsidered", "forever_walker_r0011", "w0000", "promoted")])
        state = self.state()
        self.assertEqual([c["id"] for c in state["champions"].values()], ["k0018", "w0011"])
        self.assertEqual(state["champions"]["kicker"]["checkpoint"], "results/forever_kicker_r0018/checkpoint.pt")
        self.assertEqual((self.jobs.trained, state["consider"], state["round"]), ([], [], 0))
        self.assertEqual([state["skills"][x]["since_promotion"] for x in tf.SKILLS], [0, 0])
        self.assertEqual((state["match"]["rounds"], state["match"]["promotions"]), (0, 2))
        # the normal decision: champion and challenger on never used seeds before a promotion
        self.assertEqual([o for _, o in self.jobs.evaluated if o], [1000, 1000, 2000, 2000])
        self.supervisor().run(max_rounds=1)                          # then training goes on
        self.assertEqual(len(self.jobs.trained), 1)

    def test_the_queue_survives_a_stop(self):
        self.run_of("forever_kicker_r0018", 0.7)
        self.run_of("forever_kicker_r0015", 0.8)
        evaluate = self.jobs.evaluate

        def stop_at_the_challenger(skill, checkpoint, *rest):
            if "forever_kicker_r0018" not in checkpoint.parts:
                return evaluate(skill, checkpoint, *rest)
            (self.folder / "STOP").write_text("")
            return FakeProcess(lambda: None, 3)

        self.jobs.evaluate = stop_at_the_challenger
        s = self.supervisor()
        s.consider(["forever_kicker_r0018", "forever_kicker_r0015"])
        self.assertEqual(s.run(max_rounds=2), "stopped")
        state = self.state()
        self.assertEqual((state["current"]["run_id"], state["consider"]),
                         ("forever_kicker_r0018", ["forever_kicker_r0015"]))
        (self.folder / "STOP").unlink()
        self.jobs.evaluate = evaluate
        self.supervisor().run(max_rounds=2)
        self.assertEqual([(r[2], r[4]) for r in self.judged()],
                         [("forever_kicker_r0018", "promoted"), ("forever_kicker_r0015", "promoted")])
        self.assertEqual(self.jobs.trained, [])

    def test_an_unfinished_round_is_finished_first(self):
        self.run_of("forever_kicker_r0018", 0.7)
        self.jobs.polls = 3
        self.jobs.during_training = lambda current: (self.folder / "STOP").write_text("")
        self.supervisor().run(max_rounds=1)
        started = self.state()["current"]["run_id"]
        (self.folder / "STOP").unlink()
        self.jobs.during_training = lambda current: None
        s = self.supervisor()
        s.consider(["forever_kicker_r0018"])
        s.run(max_rounds=2)
        self.assertEqual([r[2] for r in self.judged()], [started, "forever_kicker_r0018"])

    def test_what_cannot_or_need_not_be_judged_again(self):
        self.run_of("forever_kicker_r0018", 0.4)
        said = []
        s = self.supervisor()
        s.say = said.append
        for bad in ("forever_kicker_r0099", "forever_keeper_r0001", "motor_kick_flow_v2", "forever_kicker_r0018/.."):
            with self.assertRaisesRegex(SystemExit, re.escape(bad)):
                s.consider(["forever_kicker_r0018", bad])
            self.assertEqual(s.state["consider"], [])                 # one bad id: nothing is queued
        s.consider(["forever_kicker_r0018", "forever_kicker_r0018"])
        self.assertEqual(s.state["consider"], ["forever_kicker_r0018"])
        s.run(max_rounds=1)
        s = self.supervisor()
        s.say = said.append
        s.consider(["forever_kicker_r0018"])                          # the same command started again
        self.assertEqual(s.state["consider"], [])
        self.assertIn("already judged again against k0000", said[-1])
        s.state["champions"]["kicker"]["id"] = "k0002"               # another champion: it may try again
        s.consider(["forever_kicker_r0018"])
        self.assertEqual(s.state["consider"], ["forever_kicker_r0018"])
        s.state["champions"]["kicker"].update(checkpoint="results/forever_kicker_r0018/checkpoint.pt")
        s.state["consider"] = []
        s.consider(["forever_kicker_r0018"])
        self.assertEqual(s.state["consider"], [])
        self.assertIn("it is the champion", said[-1])

    def test_the_option_queues_before_the_run(self):
        (self.dir / "c.yaml").write_text(yaml.safe_dump(self.config))
        supervisor = mock.Mock(stop_requested=lambda: False, run=lambda: "stopped")
        with mock.patch.object(tf, "ROOT", self.dir), mock.patch.object(tf, "Supervisor", lambda *a: supervisor), \
                contextlib.redirect_stdout(io.StringIO()):
            tf.main(["--config", "c.yaml", "--consider", "forever_kicker_r0018", "forever_kicker_r0015"])
        supervisor.consider.assert_called_once_with(["forever_kicker_r0018", "forever_kicker_r0015"])

    def test_a_long_leftover_evaluation_is_waited_out(self):
        s = self.supervisor()
        s.state["running"] = {"pid": 1, "created": 0}
        with mock.patch.object(tf, "alive", lambda record: self.now < 600):       # it does not read the stop order
            s.recover()
        self.assertGreaterEqual(self.now, 600)
        with mock.patch.object(tf, "alive", lambda record: True), self.assertRaisesRegex(SystemExit, "still running"):
            s.recover()


def report(label, scores):
    """A match report: one perMatch entry per score (the kick score, and the share touched, passed and on target)."""
    matches = [dict(whiteGoals=2, redGoals=1, ownGoals=0, kickOffOwnGoals=0, kicks=10, kicksTouched=10,
                    kickScoreSum=10 * q, passes=10, passesCompleted=round(10 * q), shots=10, shotsOnTarget=round(10 * q),
                    falls=1, playerMinutes=12.0, dropBalls=1) for q in scores]
    total = sum(m["passesCompleted"] for m in matches)
    return dict(label=label, meanKickScore=sum(scores) / len(scores), kicks=10 * len(scores),
                kicksTouched=10 * len(scores), passes=10 * len(scores), passesCompleted=total, shots=10 * len(scores),
                shotsOnTarget=total, perMatch=matches)


class MatchEvaluationCase(SupervisorCase):
    """A supervisor whose match evaluations are played by a fake evaluate_match.py (no tests of its own)."""

    def setUp(self):
        super().setUp()
        self.config["players"]["match_eval"] = path = CONFIG["players"]["match_eval"]
        (self.dir / path).parent.mkdir(parents=True)
        (self.dir / path).write_text("player")
        self.matches = self.dir / "experiments/humanoid_match"
        self.asked = []                                      # (label, players, port, kicker, walker)
        self.asked_flags = []
        self.score = lambda kicker: 0.5 if float(kicker.read_text()) < 0.6 else 0.7
        self.during_match = lambda: None
        self.crashes = False                                 # the job ends without writing a report
        self.jobs.match_eval = self.match_eval
        for label in self.config["match"]["starting_labels"]:
            self.write(label, [0.6, 0.6])

    def write(self, label, scores, flags=""):
        written = {**report(label, scores), **({"flags": flags} if flags else {})}
        (self.matches / f"{label}_eval.json").write_text(json.dumps(written))

    def match_eval(self, kicker, walker, label, auto, player, players, port, control, out, work, flags=""):
        self.asked.append((label, players, port, kicker, walker))
        self.asked_flags.append(flags)
        self.during_match()

        def work_():
            if Path(control).read_text() == "stop" or self.crashes:
                return
            for run in range(auto["runs"]):
                q = self.score(kicker)
                self.write(f"{label}_r{run + 1}", [q, q + 0.01, q - 0.01, q], flags)

        return FakeProcess(work_, self.jobs.polls)

    def csv_rows(self):
        with open(self.folder / "match_history.csv", newline="") as f:
            return list(csv.DictReader(f))


class MatchEvaluations(MatchEvaluationCase):
    """The supervisor's own match evaluation of its champions."""

    def test_new_champions_are_match_tested_and_the_targets_filled(self):
        self.jobs.quality = lambda current: 0.7
        self.supervisor().run(max_rounds=1)
        state = self.state()
        ids = [state["champions"][s]["id"] for s in ("kicker", "walker")]
        label = f"forever_{ids[0]}_{ids[1]}"
        self.assertEqual([a[0] for a in self.asked], [label])   # the starting ones had reports already: not played again
        self.assertEqual(self.asked[0][1:3], (4, self.config["training"]["base_port"] + 200))
        self.assertEqual(self.asked[0][3], self.dir / state["champions"]["kicker"]["checkpoint"])
        self.assertEqual(sorted(p.name for p in self.matches.glob("forever_*")),
                         [f"{label}_r{i}_eval.json" for i in (1, 2, 3)])
        first, second = self.csv_rows()
        self.assertEqual((first["kicker"], first["walker"]), ("k0000", "w0000"))
        self.assertEqual((second["kicker"], second["compared_with"], second["matches"]), (ids[0], "k0000 w0000", "12"))
        self.assertGreater(float(second["kick_score"]), float(first["kick_score"]))
        self.assertEqual((state["match"]["tested"], state["match"]["warning"], state["match"]["job"]), (ids, "", None))
        status = (self.folder / "status.md").read_text()
        self.assertIn("## Last match evaluation", status)
        row = next(line for line in status.splitlines() if "| kick_score " in line)
        self.assertEqual(row.split("|")[6].strip(), "3")         # the three reports are what the target reads

    def test_unchanged_champions_are_not_played_again(self):
        self.supervisor().run(max_rounds=3)
        self.supervisor().run(max_rounds=4)
        self.assertEqual(self.asked, [])
        self.assertEqual(len(self.csv_rows()), 1)

    def test_promotions_are_counted_up_to_the_configured_number(self):
        self.config["match"]["auto"].update(every_promotions=3, every_rounds=100)
        self.jobs.quality = lambda current: 0.5 + 0.1 * current["round"]
        self.supervisor().run(max_rounds=2)
        self.assertEqual(self.asked, [])
        self.assertEqual((self.state()["match"]["promotions"], self.state()["match"]["rounds"]), (2, 2))
        self.supervisor().run(max_rounds=1)                    # the third promotion, also after a restart
        self.assertEqual(len(self.asked), 1)
        self.assertEqual((self.state()["match"]["promotions"], self.state()["match"]["rounds"]), (0, 0))

    def test_clearly_worse_champions_are_warned_about_and_stay(self):
        self.jobs.quality = lambda current: 0.7
        self.score = lambda kicker: 0.3
        said = []
        s = self.supervisor()
        s.say = said.append
        s.run(max_rounds=1)
        warning = self.state()["match"]["warning"]
        self.assertIn("clearly WORSE", warning)
        self.assertIn("kick_score", warning)
        self.assertNotIn("own_goals", warning)                 # the same as before
        self.assertTrue(any(line.startswith("WARNING") for line in said))
        self.assertIn("**WARNING**", (self.folder / "status.md").read_text())
        self.assertIn("kick_score", self.csv_rows()[-1]["clearly_worse"])
        self.assertEqual(sorted(c["id"][1:] != "0000" for c in self.state()["champions"].values()), [False, True])

    def test_stop_keeps_the_job_and_the_next_start_runs_it_again(self):
        self.jobs.quality = lambda current: 0.7

        def stop():
            (self.folder / "STOP").write_text("")
            self.jobs.polls = 3                                 # still going when the supervisor looks

        self.during_match = stop
        self.assertEqual(self.supervisor().run(max_rounds=1), "stopped")
        self.assertEqual((self.folder / "control").read_text(), "stop")
        job = self.state()["match"]["job"]
        self.assertEqual((job["failures"], job["label"]), (0, self.asked[0][0]))
        (self.folder / "STOP").unlink()
        self.during_match = lambda: None
        self.supervisor().run(max_rounds=0)
        self.assertEqual([a[0] for a in self.asked], [job["label"]] * 2)
        self.assertIsNone(self.state()["match"]["job"])
        self.assertEqual(len(self.csv_rows()), 2)

    def test_a_match_evaluation_that_keeps_failing_is_given_up_and_training_goes_on(self):
        self.jobs.quality = lambda current: 0.7
        self.crashes = True
        self.assertEqual(self.supervisor().run(max_rounds=2), "max_rounds")
        self.assertEqual(len(self.asked), 6)                   # three tries for each of the two champion pairs
        self.assertEqual(len(self.history()), 2)
        self.assertEqual(len(self.csv_rows()), 1)              # only the starting champions' reports
        self.assertIsNone(self.state()["match"]["job"])

    def test_it_is_off_without_the_player_or_the_setting(self):
        self.jobs.quality = lambda current: 0.7
        (self.dir / self.config["players"]["match_eval"]).unlink()
        self.supervisor().run(max_rounds=1)
        (self.dir / self.config["players"]["match_eval"]).write_text("player")
        self.config["match"].pop("auto")
        self.supervisor().run(max_rounds=1)
        self.assertEqual(self.asked, [])
        self.assertFalse((self.folder / "match_history.csv").exists())

    def test_without_the_auto_block_nothing_is_ever_played(self):
        self.config["match"].pop("auto")
        self.config["match"]["starting_labels"] = []             # nothing measured yet: it would be due at once
        self.jobs.quality = lambda current: 0.5 + 0.02 * current["round"]
        s = self.supervisor()
        s.state["match"]["job"] = {"champions": ["k0000", "w0000"], "label": "forever_k0000_w0000", "failures": 0}
        s.save()                                                  # even one left over from a start with the block
        self.supervisor().run(max_rounds=12)
        self.assertGreater(self.state()["match"]["promotions"], 2)
        self.assertGreater(self.state()["match"]["rounds"], 10)
        self.assertEqual(self.asked, [])
        self.assertFalse((self.folder / "match_history.csv").exists())

    def test_somebody_elses_report_is_never_written_over(self):
        self.jobs.quality = lambda current: 0.7
        self.config["training"]["max_players"] = 2

        def by_hand(current):                                  # one report made in the Editor for the champions to come
            self.write(f"forever_k{current['round']:04d}_w0000_r1", [0.9, 0.9]) if current["skill"] == "kicker" else \
                self.write(f"forever_k0000_w{current['round']:04d}_r1", [0.9, 0.9])

        self.jobs.during_training = by_hand
        self.supervisor().run(max_rounds=1)
        label, players = self.asked[0][:2]
        self.assertTrue(label.endswith("_auto"), label)
        self.assertEqual(players, 2)
        kept = json.loads((self.matches / f"{label[:-5]}_r1_eval.json").read_text())
        self.assertEqual(kept["meanKickScore"], 0.9)

    def test_the_job_is_evaluate_match_with_the_champions_and_the_configured_matches(self):
        jobs = tf.Jobs(self.dir, self.folder / "logs")
        started = []
        jobs._start = lambda args, log: started.append(([str(a) for a in args], log))
        auto = self.config["match"]["auto"]
        jobs.match_eval(Path("k.pt"), Path("w.pt"), "forever_k0001_w0000", auto, Path("p.exe"), 3, 5205, Path("control"),
                        Path("out"), Path("work"))
        args, log = started[0]
        sys.path.insert(0, str(ROOT / "experiments" / "continuous"))
        import evaluate_match
        with mock.patch.object(evaluate_match, "evaluate") as run, mock.patch.object(Path, "exists", lambda self: True):
            self.assertEqual(evaluate_match.main(args[1:]), 0)        # the script takes exactly these options
        self.assertEqual(run.call_args.args[:8], ("k.pt", "w.pt", "forever_k0001_w0000", auto["matches"], auto["runs"], 3,
                                                  auto["seed"], 5205))
        self.assertEqual((args[0], log), ("experiments/continuous/evaluate_match.py", "match_forever_k0001_w0000.log"))
        self.assertNotIn("--flags", args)


GAME = "smooth,steady,shots=0.25,recv"
TAG = "_smooth_steady_shots_025_recv"


class MatchFlags(MatchEvaluationCase):
    """match.flags: the matches are played under the game's settings, and results under other flags are never compared."""

    def test_the_repository_config_plays_the_game_as_saved(self):
        self.assertEqual(CONFIG["match"]["flags"], GAME)
        self.assertTrue(CONFIG["players"]["match_eval"].endswith("MatchEvalPlayer5.exe"))
        self.assertEqual((tf.flags_tag(GAME), tf.flags_tag("")), (TAG, ""))

    def test_the_first_result_under_new_flags_is_a_new_baseline(self):
        self.supervisor().run(max_rounds=0)                          # no flags: the starting champions' own reports
        self.assertEqual((self.asked, [(r["compared_with"], r["flags"]) for r in self.csv_rows()]), ([], [("", "")]))

        self.config["match"]["flags"] = GAME                         # the same champions, another game
        self.score = lambda kicker: 0.2                              # far lower: not to be held against them
        self.supervisor().run(max_rounds=0)
        self.assertEqual(([a[0] for a in self.asked], self.asked_flags), (["forever_k0000_w0000" + TAG], [GAME]))
        first = self.csv_rows()[-1]
        self.assertEqual((first["flags"], first["compared_with"], first["clearly_worse"]), (GAME, "", ""))
        self.assertAlmostEqual(float(first["kick_score"]), 0.2, places=3)
        state = self.state()["match"]
        self.assertEqual((state["flags"], state["last"]["flags"], state["warning"]), (GAME, GAME, ""))
        self.assertIn(f"flags `{GAME}`", (self.folder / "status.md").read_text())
        self.supervisor().run(max_rounds=0)                          # measured now: not again
        self.assertEqual(len(self.asked), 1)

        self.jobs.quality = lambda current: 0.7                      # new champions are compared with that baseline
        self.score = lambda kicker: 0.2 if float(kicker.read_text()) < 0.6 else 0.1
        self.supervisor().run(max_rounds=1)
        second = self.csv_rows()[-1]
        self.assertEqual((second["flags"], second["compared_with"]), (GAME, "k0000 w0000"))
        self.assertIn("kick_score", second["clearly_worse"])

    def test_reports_under_other_flags_never_count(self):
        label = "forever_k0000_w0000"
        self.write(label + TAG + "_r1", [0.9, 0.9], GAME)
        self.write(label + TAG + "_r2", [0.9, 0.9])                  # the name alone is not enough
        self.write(label + "_r1", [0.4, 0.4])
        files = lambda flags, tag: [r["file"] for r in tf.match_results(self.matches, [label + tag], flags)]
        self.assertEqual(files(GAME, TAG), [label + TAG + "_r1_eval.json"])
        self.assertEqual(files("", ""), [label + "_r1_eval.json", label + TAG + "_r2_eval.json"])
        self.config["match"]["flags"] = GAME
        kick = next(r for r in self.supervisor().rows() if r["name"] == "kick_score" and r["skill"] == "kicker")
        self.assertAlmostEqual(kick["match"], 0.9)                   # not the starting reports, made without flags

    def test_a_history_from_before_the_new_columns_is_kept(self):
        self.folder.mkdir(exist_ok=True)
        (self.folder / "match_history.csv").write_bytes(
            b"time,round,kicker,walker,compared_with,matches,reports,clearly_worse,kick_score,kick_score_se\r\n"
            b"2026-01-01 00:00:00,3,k0000,w0000,,60,a.json,,0.7000,0.0100\r\n")
        self.config["match"]["flags"] = GAME
        self.supervisor().run(max_rounds=0)
        old, new = self.csv_rows()
        self.assertEqual((old["time"], old["kick_score"], old["flags"], old["on_target_per_shot_or_carry"]),
                         ("2026-01-01 00:00:00", "0.7000", "", ""))
        self.assertEqual((new["flags"], new["compared_with"]), (GAME, ""))
        self.assertAlmostEqual(float(new["on_target_per_shot_or_carry"]), 0.5, places=2)

    def test_carries_count_against_the_on_target_measure(self):
        written = report("x", [0.6, 0.6])
        for m in written["perMatch"]:
            m["carries"] = 10                                        # 6 on target of 10 shots and 10 carries
        summary = tf.match_summary([written])
        self.assertAlmostEqual(summary["shots_on_target"]["value"], 0.6)
        self.assertAlmostEqual(summary["on_target_per_shot_or_carry"]["value"], 0.3)
        self.assertEqual(summary["carries_per_match"]["value"], 10)

    def test_the_job_passes_the_flags_to_evaluate_match(self):
        jobs = tf.Jobs(self.dir, self.folder / "logs")
        started = []
        jobs._start = lambda args, log: started.append([str(a) for a in args])
        jobs.match_eval(Path("k.pt"), Path("w.pt"), "l", self.config["match"]["auto"], Path("p.exe"), 3, 5205,
                        Path("control"), Path("out"), Path("work"), flags=GAME)
        sys.path.insert(0, str(ROOT / "experiments" / "continuous"))
        import evaluate_match
        with mock.patch.object(evaluate_match, "evaluate") as run, mock.patch.object(Path, "exists", lambda self: True):
            self.assertEqual(evaluate_match.main(started[0][1:]), 0)
        self.assertEqual(run.call_args.args[-1], GAME)


def side_report(label, quality, matches, seed, flags):
    """A match report of `matches` matches that differ by seed; `quality`: {measure of one match: its mean}."""
    rng = np.random.default_rng(seed)
    q = dict(score=0.6, passes=0.6, on=0.6, goals=3, own=0, kickoff_own=0, falls=1, drops=1, attempts=10)
    q.update(quality)
    per = []
    for _ in range(matches):
        wiggle = lambda v: float(np.clip(v + rng.normal(0, 0.03), 0, 1))
        count = lambda v: int(rng.poisson(v)) if v else 0
        per.append(dict(whiteGoals=count(q["goals"]), redGoals=0, ownGoals=count(q["own"]), kickOffOwnGoals=count(q["kickoff_own"]),
                        kicks=10, kicksTouched=10, kickScoreSum=10 * wiggle(q["score"]), passes=q["attempts"],
                        passesCompleted=int(round(q["attempts"] * wiggle(q["passes"]))), shots=10,
                        shotsOnTarget=int(round(10 * wiggle(q["on"]))), carries=0, falls=count(q["falls"]), playerMinutes=12.0,
                        dropBalls=count(q["drops"])))
    total = lambda name: sum(m[name] for m in per)
    return dict(label=label, flags=flags, perMatch=per, meanKickScore=total("kickScoreSum") / total("kicksTouched"),
                kicks=total("kicks"), kicksTouched=total("kicksTouched"), passes=total("passes"),
                passesCompleted=total("passesCompleted"), shots=total("shots"), shotsOnTarget=total("shotsOnTarget"))


class GateCase(MatchEvaluationCase):
    """A supervisor with the match gate: the challenger always wins the drill; `skill` sets how it plays matches."""

    def setUp(self):
        super().setUp()
        self.config["match"]["flags"] = GAME
        self.config["match"]["gate"] = dict(matches=64, z_worse=2.5, seed=100, max_players=3)
        self.jobs.quality = lambda current: 0.7                      # better in the drill
        self.skill = lambda kicker: {}                               # what a checkpoint does in matches
        self.played = []                                             # (label, seed, matches a report, runs, players)
        self.order = None                                            # called with each job's label: to stop one
        self.jobs.match_eval = self.gate_eval

    def gate_eval(self, kicker, walker, label, auto, player, players, port, control, out, work, flags=""):
        self.played.append((label, auto["seed"], auto["matches"], auto["runs"], players))
        if self.order:
            self.order(label)

        def work_():
            if Path(control).read_text() == "stop" or self.crashes:
                return
            quality = {**self.skill(float(kicker.read_text())), **self.skill_walker(float(walker.read_text()))}
            for run in range(auto["runs"]):
                name = f"{label}_r{run + 1}"
                written = side_report(name, quality, auto["matches"], auto["seed"] * 10 + run, flags)
                (self.matches / f"{name}_eval.json").write_text(json.dumps(written))

        return FakeProcess(work_, self.jobs.polls)

    def skill_walker(self, quality):
        return {}

    def gates(self):
        return [p for p in self.played if "_gate_" in p[0]]

    def results(self):
        with open(self.folder / "history.csv", newline="") as f:
            return list(csv.DictReader(f))


class MatchGate(GateCase):
    """match.gate: long matches against the champion decide a promotion the drill has passed."""

    def test_the_repository_config_has_the_gate(self):
        gate = CONFIG["match"]["gate"]
        self.assertEqual((gate["matches"], gate["z_worse"], gate["matches"] % 8), (320, 2.5, 0))
        self.assertGreater(gate["seed"], 13_000_000)                 # no block of an earlier study

    def test_a_challenger_worse_in_matches_is_refused(self):
        self.skill = lambda q: {"passes": 0.45} if q > 0.6 else {}   # wins the drill, passes worse: k0054
        self.supervisor().run(max_rounds=1)
        state = self.state()
        self.assertEqual(state["champions"]["kicker"]["id"], "k0000")
        row = self.results()[-1]
        self.assertEqual((row["result"], row["champion"]), ("refused in matches", "k0000"))
        self.assertIn("better: ", row["reason"])                     # what the drill said stays on record
        self.assertRegex(row["reason"], r"refused in matches \(64 a side, block 1\): passes_completed 0\.\d+ -> 0\.4\d+ \(z -")
        self.assertIn("kick_score", row["reason"])                   # every gate measure's numbers
        self.assertEqual(state["skills"]["kicker"]["since_promotion"], 1)
        champion, challenger = self.gates()
        self.assertEqual((champion[0], challenger[0]),
                         ("forever_k0000_w0000" + TAG + "_gate_b1", "forever_k0001_w0000" + TAG + "_gate_b1"))
        self.assertEqual(champion[1:], challenger[1:])               # the same seeds, matches and players
        self.assertEqual((champion[1], champion[2], champion[3]), (100, 32, 2))
        status = (self.folder / "status.md").read_text()
        self.assertIn("## Last match gate", status)
        self.assertIn("refused in matches.", status)
        self.assertIn("**worse**", status)

    def test_a_challenger_not_worse_is_promoted_and_its_matches_are_its_record(self):
        self.supervisor().run(max_rounds=1)
        self.assertEqual(self.state()["champions"]["kicker"]["id"], "k0001")
        row = self.results()[-1]
        self.assertEqual(row["result"], "promoted")
        self.assertIn("nothing worse", row["reason"])
        self.assertEqual(len(self.played), 3)                        # the starting champions' 60, then the two sides
        asked = len(self.played)
        self.supervisor().run(max_rounds=0)
        self.assertEqual(len(self.played), asked)                    # no 60 more for the new champions: they have 64
        record = self.csv_rows()[-1]
        self.assertEqual((record["kicker"], record["matches"]), ("k0001", "64"))
        kick = next(r for r in self.supervisor().rows() if r["name"] == "kick_score" and r["skill"] == "kicker")
        self.assertEqual((kick["matches"], kick["match_n"]), (2, 640))

    def test_the_targets_read_every_match_of_the_champion(self):
        self.skill = lambda q: {"passes": 0.3} if q > 0.6 else {}
        self.supervisor().run(max_rounds=1)                          # refused: the champion's gate matches remain its own
        self.supervisor().run(max_rounds=0)
        files = [r["file"] for r in self.supervisor().champion_matches()]
        self.assertTrue(all("k0000_w0000" in f for f in files))
        self.assertEqual(len([f for f in files if "_gate_b1_" in f]), 2)
        self.assertGreater(len(files), 2)                            # with the reports it had before

    def test_stop_in_the_middle_resumes_without_replaying(self):
        def stop_at_the_challenger(label):
            if label.startswith("forever_k0001"):
                (self.folder / "STOP").write_text("")

        self.order, self.jobs.polls = stop_at_the_challenger, 3
        self.assertEqual(self.supervisor().run(max_rounds=1), "stopped")
        current = self.state()["current"]
        self.assertEqual((current["phase"], current["gate"]["block"], current["gate"]["failures"]), ("eval", 1, 0))
        self.assertEqual(self.results() if (self.folder / "history.csv").exists() else [], [])
        champion_job, stopped_job = self.gates()
        before = {f.name: f.read_bytes() for f in self.matches.glob("forever_k0000_w0000*_gate_*")}
        self.assertEqual(len(before), 2)
        (self.folder / "STOP").unlink()
        self.order, self.jobs.polls = None, 1
        self.supervisor().run(max_rounds=1)
        self.assertEqual(len(self.gates()), 3)                       # the champion's matches were not played again
        self.assertEqual(self.gates()[-1][:4], stopped_job[:4])      # the challenger's: the same label and seeds
        self.assertEqual({f.name: f.read_bytes() for f in self.matches.glob("forever_k0000_w0000*_gate_*")}, before)
        self.assertEqual([r["result"] for r in self.results()], ["promoted"])
        self.assertEqual(self.state()["gate_blocks"], 1)

    def test_another_match_player_after_a_stop_means_a_new_block_for_both(self):
        def stop_at_the_challenger(label):
            if label.startswith("forever_k0001"):
                (self.folder / "STOP").write_text("")

        self.order, self.jobs.polls = stop_at_the_challenger, 3
        self.supervisor().run(max_rounds=1)
        (self.folder / "STOP").unlink()
        self.order, self.jobs.polls = None, 1
        (self.dir / self.config["players"]["match_eval"]).write_text("built again")
        self.supervisor().run(max_rounds=1)
        self.assertEqual([(p[0].split("_gate_")[1], p[1]) for p in self.gates()],
                         [("b1", 100), ("b1", 100), ("b2", 1100), ("b2", 1100)])

    def test_every_decision_has_its_own_seed_block(self):
        self.supervisor().run(max_rounds=2)                          # a kicker and a walker decision
        seeds = [p[1] for p in self.gates()]
        self.assertEqual(seeds, [100, 100, 1100, 1100])
        ids = [p[0].split(TAG)[0] for p in self.gates()]
        self.assertEqual(ids, ["forever_k0000_w0000", "forever_k0001_w0000", "forever_k0001_w0000", "forever_k0001_w0002"])
        self.assertEqual(self.state()["gate_blocks"], 2)

    def test_a_walker_worse_in_matches_is_refused_too(self):
        self.skill_walker = lambda q: {"falls": 4} if q > 0.6 else {}
        self.supervisor().run(max_rounds=2)
        self.assertEqual([r["result"] for r in self.results()], ["promoted", "refused in matches"])
        self.assertIn("falls_per_player_minute", self.results()[-1]["reason"])
        self.assertEqual(self.state()["champions"]["walker"]["id"], "w0000")

    def test_a_report_of_another_run_is_never_written_over(self):
        self.matches.mkdir(exist_ok=True)
        other = self.matches / ("forever_k0001_w0000" + TAG + "_gate_b1_r1_eval.json")
        other.write_text("someone else's")
        self.supervisor().run(max_rounds=1)
        self.assertEqual(other.read_text(), "someone else's")
        self.assertEqual({p[1] for p in self.gates()}, {1100})

    def test_early_refusal_saves_the_second_part(self):
        self.config["match"]["gate"] = dict(matches=64, z_worse=2.5, seed=100, max_players=3,
                                            early=dict(matches=32, z_worse=3.5))
        self.skill = lambda q: {"own": 3} if q > 0.6 else {}
        self.supervisor().run(max_rounds=1)
        self.assertEqual([(p[1], p[2]) for p in self.gates()], [(100, 16), (100, 16)])
        self.assertIn("32 a side", self.results()[-1]["reason"])

    def test_early_part_not_clearly_worse_goes_on_with_new_seeds(self):
        self.config["match"]["gate"] = dict(matches=64, z_worse=2.5, seed=100, max_players=3,
                                            early=dict(matches=32, z_worse=3.5))
        self.supervisor().run(max_rounds=1)
        self.assertEqual([p[1] for p in self.gates()], [100, 100, 108, 108])     # 32 matches: 8 seeds used
        self.assertEqual(self.results()[-1]["result"], "promoted")
        self.assertIn("64 a side", self.results()[-1]["reason"])

    def test_matches_that_cannot_be_played_promote_nothing(self):
        self.order = lambda label: setattr(self, "crashes", "_gate_" in label)
        self.supervisor().run(max_rounds=1)
        self.assertEqual(self.state()["champions"]["kicker"]["id"], "k0000")
        self.assertIn("could not be played", self.results()[-1]["reason"])
        self.assertEqual(len(self.gates()), 3)

    def test_a_gate_without_its_player_stops_the_start(self):
        (self.dir / self.config["players"]["match_eval"]).unlink()
        with self.assertRaisesRegex(SystemExit, "match.gate needs"):
            self.supervisor().run(max_rounds=1)
        self.config["match"]["gate"]["matches"] = 60
        (self.dir / self.config["players"]["match_eval"]).write_text("player")
        with self.assertRaisesRegex(SystemExit, "multiples of 8"):
            self.supervisor().run(max_rounds=1)
        self.assertEqual(self.jobs.trained, [])

    def test_the_rule_over_the_gate_measures(self):
        def summary(**changed):
            values = dict.fromkeys(tf.GATE_MEASURES, 0.5) | changed
            return {n: m(v, 0.01, tf.MATCH_MEASURES[n][2]) for n, v in values.items() if v is not None}       # as match_summary

        self.assertEqual(tf.gate_compare(summary(), summary(), 2.5)[0], [])
        for name in tf.GATE_MEASURES:                                # each one alone, in its bad direction only
            sign = tf.GATE_MEASURES[name]
            self.assertEqual(tf.gate_compare(summary(), summary(**{name: 0.5 - sign * 0.04}), 2.5)[0], [name])
            self.assertEqual(tf.gate_compare(summary(), summary(**{name: 0.5 + sign * 0.2}), 2.5)[0], [])
            self.assertEqual(tf.gate_compare(summary(), summary(**{name: 0.5 - sign * 0.03}), 2.5)[0], [])    # z 2.1
        worse, table = tf.gate_compare(summary(), summary(passes_completed=None), 2.5)
        self.assertEqual((worse, table["passes_completed"][1]), (["passes_completed"], None))


class RestoreChampion(SupervisorCase):
    """--champion: an earlier model back as champion, by hand."""

    def setUp(self):
        super().setUp()
        self.jobs.quality = lambda current: 0.7
        self.supervisor().run(max_rounds=1)                          # k0001 promoted
        self.config_file = self.dir / "trial.yaml"
        self.config_file.write_text(yaml.safe_dump(self.config))

    def command(self, *args):
        out = io.StringIO()
        with mock.patch.object(tf, "ROOT", self.dir), contextlib.redirect_stdout(out):
            tf.main(["--config", str(self.config_file), "--folder", str(self.folder), *args])
        return out.getvalue()

    def test_an_earlier_model_is_put_back(self):
        (self.folder / "supervisor.lock").unlink(missing_ok=True)
        before = self.state()
        (self.folder / "STOP").write_text("")                        # stopped is how it is used
        self.assertIn("k0001 -> k0000", self.command("--champion", "k0000"))
        state = self.state()
        self.assertEqual(state["champions"]["kicker"],
                         {"id": "k0000", "checkpoint": self.config["champions"]["kicker"], "eval": None})
        self.assertEqual(state["champions"]["walker"], before["champions"]["walker"])
        self.assertEqual((state["round"], state["match"]["tested"]), (before["round"], None))
        backup, = self.folder.glob("state_before_k0000_*.json")
        self.assertEqual(json.loads(backup.read_text())["champions"]["kicker"]["id"], "k0001")
        row = self.history()[-1].split(",")
        self.assertEqual((row[5], row[6]), ("k0001", "restored by hand"))
        self.assertIn("**k0000**", (self.folder / "status.md").read_text())
        self.assertIn("-> k0001", self.command("--champion", "forever_kicker_r0001"))
        self.assertEqual(self.state()["champions"]["kicker"]["checkpoint"], "results/forever_kicker_r0001/checkpoint.pt")
        self.assertIn("already", self.command("--champion", "k0001"))
        (self.folder / "STOP").unlink()
        self.assertEqual(self.supervisor().run(max_rounds=1), "max_rounds")      # and training goes on from it
        trained = self.jobs.trained[-1]
        skill = trained[0].split("_")[1]
        self.assertEqual(trained[3], self.dir / before["champions"][skill]["checkpoint"])

    def test_a_round_from_the_replaced_champion_is_dropped(self):
        s = self.supervisor()
        s.state["current"] = dict(round=7, skill="kicker", variant="repeat", run_id="forever_kicker_r0007", phase="eval")
        self.assertIn("round 7 in progress dropped", s.restore_champion("k0000"))
        self.assertIsNone(self.state()["current"])

    def test_nothing_changes_while_the_supervisor_runs_or_for_a_model_that_is_not_there(self):
        before = self.state()
        with mock.patch.object(tf, "alive", lambda record: True), self.assertRaisesRegex(SystemExit, "running"):
            (self.folder / "supervisor.lock").write_text(json.dumps({"pid": 1, "created": 0}))
            self.command("--champion", "k0000")
        (self.folder / "supervisor.lock").unlink()
        with self.assertRaisesRegex(SystemExit, "there is no"):
            self.command("--champion", "k0099")
        with self.assertRaisesRegex(SystemExit, "give k0041"):
            self.command("--champion", "best")
        self.assertEqual(self.state(), before)


if __name__ == "__main__":
    unittest.main()
