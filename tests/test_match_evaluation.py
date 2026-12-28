"""The headless match evaluation (experiments/continuous/evaluate_match.py) without Unity, against a fake player."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from training import ppo_trainer as ppo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "continuous"))
import evaluate_match as em  # noqa: E402

OBS = {"Humanoid": 5, "HumanoidKick": 7}
ACT = 3


def checkpoint(path, obs, seed=0):
    torch.manual_seed(seed)
    actor = ppo.Actor(obs, ACT, 8, 1, ppo.Normalizer(obs, True))
    actor.norm.update(torch.randn(64, obs) * 3 + 1)
    with torch.no_grad():
        actor.log_std.fill_(-0.3)
    torch.save({"actor": actor.state_dict()}, path)
    return actor


Steps = namedtuple("Steps", "obs agent_id")


class Decision(Steps):
    def __len__(self):
        return len(self.agent_id)


class FakePlayer:
    """UnityEnvironment's surface: walkers from the start, a kicker from the third step on; writes the part file."""
    made: list = []
    die: set = set()                 # worker ids that crash on their first step

    def __init__(self, worker_id=0, seed=0, additional_args=(), **kwargs):
        self.worker_id, self.seed, self.kwargs, self.closed, self.steps = worker_id, seed, kwargs, False, 0
        args = list(additional_args)
        self.args = args
        i = args.index("-matchEval")
        self.part, self.matches = Path(args[i + 1]), int(args[i + 2])
        self.actions = []
        FakePlayer.made.append(self)
        self.behavior_specs = {}

    def reset(self):
        self.behavior_specs = {"Humanoid?team=0": None}

    def get_steps(self, name):
        behavior = name.split("?")[0]
        n = 4 if behavior == "Humanoid" else 1
        obs = np.full((n, OBS[behavior]), self.steps * 0.1, np.float32)
        return Decision([obs], np.arange(n)), None

    def set_actions(self, name, action):
        self.actions.append((name.split("?")[0], action.continuous.copy()))

    def step(self):
        if self.worker_id in FakePlayer.die:
            raise RuntimeError("the player crashed")
        self.steps += 1
        if self.steps == 3:
            self.behavior_specs["HumanoidKick?team=0"] = None
        if self.steps == 30:
            self.part.write_text(json.dumps({"complete": True, "seed": self.seed, "matches": [{}] * self.matches}))

    def close(self):
        self.closed = True


class MatchEvaluation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.walker, self.kicker = self.dir / "walker.pt", self.dir / "kicker.pt"
        checkpoint(self.walker, OBS["Humanoid"], 1)
        self.actor = checkpoint(self.kicker, OBS["HumanoidKick"], 2)
        self.player = self.dir / "MatchEvalPlayer.exe"
        self.player.write_text("player")
        FakePlayer.made, FakePlayer.die = [], set()
        self.merged = []

    def merge(self, player, out, label, walk, kick, scale, parts, logs):
        self.merged.append((label, kick, [p.name for p in parts]))
        out.write_text(json.dumps(dict(
            label=label, matches=1, goalsPerMatch=1.0, meanKickScore=0.5, kicks=1, kicksTouched=1, passes=1,
            passesCompleted=1, shots=1, shotsOnTarget=1, ownGoals=0, kickOffOwnGoals=0, fallsPerPlayerMinute=0.0,
            dropBalls=0)))

    def evaluate(self, **options):
        with mock.patch.object(em, "UnityEnvironment", FakePlayer), mock.patch.object(em, "merge", self.merge), \
                contextlib.redirect_stdout(io.StringIO()):
            return em.evaluate(self.kicker, self.walker, "trial", player=self.player, out=self.dir / "out",
                               **{"part_matches": 5, **options})

    def test_the_action_is_the_exported_models_sample(self):
        policy = em.Policy(self.kicker)
        obs = torch.randn(4, OBS["HumanoidKick"])
        torch.manual_seed(11)
        exported = ppo.UnityPolicy(self.actor.eval())(obs)[2]          # continuous_actions: what a match's model gives
        mine = policy.act(obs.numpy(), torch.Generator().manual_seed(11))
        np.testing.assert_allclose(mine, exported.detach().numpy(), atol=1e-6)
        mean = ppo.to_game(self.actor.action_mean(obs).detach().numpy())
        self.assertFalse(np.allclose(mine, mean))                      # the matches are not played on the mean

    def test_without_flags_nothing_changes(self):
        """The running supervisor calls with its old arguments: sampled actions, no -matchFlags, no entry in the report."""
        reports = self.evaluate(matches=5)
        self.assertNotIn("-matchFlags", FakePlayer.made[0].args)
        self.assertNotIn("flags", json.loads(reports[0].read_text()))

    def test_flags_go_to_the_player_and_into_the_report_and_steady_serves_the_mean(self):
        flags = "smooth,steady,shots=0.25"
        reports = self.evaluate(matches=5, flags=flags)
        game = FakePlayer.made[0]
        self.assertEqual(game.args[game.args.index("-matchFlags") + 1], flags)
        self.assertEqual(json.loads(reports[0].read_text())["flags"], flags)
        name, first = next((n, a) for n, a in game.actions if n == "HumanoidKick")
        obs = torch.full((1, OBS[name]), 0.3)                           # the kicker appears with the third step of 0.1
        with torch.no_grad():
            mean = ppo.to_game(self.actor.eval().action_mean(obs).numpy())
        np.testing.assert_allclose(first, mean, atol=1e-6)

        FakePlayer.made = []
        reports = self.evaluate(matches=5, flags="smooth")              # other flags, sampled as before
        self.assertEqual(json.loads(reports[0].read_text())["flags"], "smooth")
        sampled = next(a for n, a in FakePlayer.made[0].actions if n == "HumanoidKick")
        self.assertFalse(np.allclose(sampled, mean))

    def test_parts_are_never_resumed_across_flags(self):
        self.evaluate(matches=5)
        self.evaluate(matches=5, resume=True, flags="smooth,steady")
        self.assertEqual(len(FakePlayer.made), 2)
        self.evaluate(matches=5, resume=True, flags="smooth,steady")
        self.assertEqual(len(FakePlayer.made), 2)

    def test_the_summary_line_counts_carries(self):
        line = em.summary(dict(label="a", matches=1, goalsPerMatch=1.0, meanKickScore=0.5, kicks=20, kicksTouched=20,
                               passes=4, passesCompleted=2, shots=10, shotsOnTarget=6, carries=6, ownGoals=0,
                               kickOffOwnGoals=0, fallsPerPlayerMinute=0.0, dropBalls=0))
        self.assertIn("carries 6, on target per shot or carry 0.375", line)

    def test_every_part_has_its_own_seed_whatever_the_players_at_once(self):
        parts = em.plan("a", 3, 12, 5, 100)
        self.assertEqual([p["matches"] for p in parts], [5, 5, 2] * 3)
        self.assertEqual([p["seed"] for p in parts], list(range(100, 109)))
        self.assertEqual(sorted({p["label"] for p in parts}), ["a_r1", "a_r2", "a_r3"])
        self.assertEqual({p["label"] for p in em.plan("a", 1, 5, 5, 1)}, {"a"})

    def test_parts_are_played_merged_per_report_and_their_players_closed(self):
        reports = self.evaluate(matches=10, runs=2, num_envs=3, seed=50, base_port=6000)
        self.assertEqual([r.name for r in reports], ["trial_r1_eval.json", "trial_r2_eval.json"])
        self.assertEqual(sorted(g.seed for g in FakePlayer.made), [50, 51, 52, 53])
        self.assertEqual(len({g.worker_id for g in FakePlayer.made}), 4)
        self.assertTrue(all(g.closed and g.kwargs["base_port"] == 6000 and g.kwargs["no_graphics"]
                            for g in FakePlayer.made))
        self.assertEqual([len(parts) for _, _, parts in self.merged], [2, 2])
        for game in FakePlayer.made:                                    # both policies served, 3 numbers per agent
            self.assertEqual({name for name, _ in game.actions}, set(OBS))
            self.assertTrue(all(a.shape == (4 if n == "Humanoid" else 1, ACT) for n, a in game.actions))

    def test_the_same_seed_gives_the_same_actions_and_another_seed_others(self):
        def actions(seed):
            FakePlayer.made = []
            self.evaluate(matches=5, seed=seed)
            return np.concatenate([a.ravel() for _, a in FakePlayer.made[0].actions])

        first = actions(7)
        np.testing.assert_array_equal(first, actions(7))
        self.assertFalse(np.allclose(first, actions(8)))

    def test_resume_keeps_finished_parts_and_a_new_policy_does_not(self):
        self.evaluate(matches=10)
        self.assertEqual(len(FakePlayer.made), 2)
        self.evaluate(matches=10, resume=True)
        self.assertEqual(len(FakePlayer.made), 2)                       # nothing to play, only the report again
        self.evaluate(matches=10)
        self.assertEqual(len(FakePlayer.made), 4)                       # without --resume: played again
        checkpoint(self.kicker, OBS["HumanoidKick"], 3)
        self.evaluate(matches=10, resume=True)
        self.assertEqual(len(FakePlayer.made), 6)

    def test_a_crashed_player_is_started_again_on_the_same_seed(self):
        FakePlayer.die = {0}
        self.evaluate(matches=5, seed=9)
        self.assertEqual([(g.seed, g.worker_id, g.closed) for g in FakePlayer.made], [(9, 0, True), (9, 1, True)])
        FakePlayer.die = {0, 1, 2}
        with self.assertRaisesRegex(RuntimeError, "crashed"):
            self.evaluate(matches=5, seed=9)

    def test_a_stop_order_ends_the_players_and_writes_no_report(self):
        control = self.dir / "control"
        control.write_text("stop")
        with self.assertRaises(em.Stopped):
            self.evaluate(matches=10, num_envs=2, control=str(control))
        self.assertEqual((FakePlayer.made, self.merged), ([], []))

    def test_a_checkpoint_of_the_wrong_skill_is_refused(self):
        checkpoint(self.kicker, OBS["HumanoidKick"] + 1)
        with self.assertRaisesRegex(ValueError, "observations"):
            self.evaluate(matches=5)
        self.assertTrue(all(g.closed for g in FakePlayer.made))
        self.assertEqual(len(FakePlayer.made), 1)                       # not retried: it can never work


if __name__ == "__main__":
    unittest.main()
