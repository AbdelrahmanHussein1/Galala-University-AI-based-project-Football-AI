"""Unity-calibrated simulation profile, the role bit (state version 2) and the scripted warm start."""
import unittest

import numpy as np

from training.tactics import q_learning as ql
from training.tactics.actions import N_ACTIONS, TacticalAction as A
from training.tactics.policies import QTablePolicy
from training.tactics.scripted import ScriptedPolicy
from training.tactics.state import N_BINS, N_BINS_V2, discretize
from training.tactics.toy_env import (Physics, RandomPolicy, ToyFootball, UNITY_PHYSICS, physics_for, play_episode)
from training.tactics.train import seed_from_scripted


class Profile(unittest.TestCase):
    def test_default_profile_is_the_original_toy(self):
        self.assertEqual(physics_for(None), Physics())
        self.assertEqual(physics_for("default").touch_prob, 1.0)
        self.assertEqual(physics_for("unity"), UNITY_PHYSICS)

    def test_unity_profile_is_slower_and_misses_kicks(self):
        self.assertLess(UNITY_PHYSICS.player_speed, Physics().player_speed)
        self.assertLess(UNITY_PHYSICS.touch_prob, 1.0)
        self.assertGreater(UNITY_PHYSICS.hold_ticks, 1)
        recs = []
        for seed in range(30):
            play_episode(ToyFootball(60, 3, 0.99, UNITY_PHYSICS), [ScriptedPolicy(), ScriptedPolicy()], seed,
                         learners=(0,), on_transition=recs.append)
        results = {r["result"] for r in recs}
        self.assertIn("missed", results)                       # swings that miss the ball
        self.assertTrue(results <= {"success", "timeout", "interrupted", "missed"})

    def test_a_hold_lasts_hold_ticks(self):
        env = ToyFootball(30, 3, 0.99, UNITY_PHYSICS)
        env.reset(0)
        env.begin_option(1, int(A.HOLD))
        ended = None
        for _ in range(UNITY_PHYSICS.hold_ticks + 1):
            out = env.tick().get(1)
            if out:
                ended = out
                break
        self.assertEqual(ended["k"], UNITY_PHYSICS.hold_ticks)

    def test_unity_profile_is_deterministic_and_legal(self):
        a = play_episode(ToyFootball(60, 3, 0.99, UNITY_PHYSICS), [ScriptedPolicy(), RandomPolicy()], 5)
        b = play_episode(ToyFootball(60, 3, 0.99, UNITY_PHYSICS), [ScriptedPolicy(), RandomPolicy()], 5)
        self.assertEqual(a, b)
        self.assertEqual(a["stats"][0]["illegal"] + a["stats"][1]["illegal"], 0)


class RoleBit(unittest.TestCase):
    def test_version_two_doubles_the_bins_and_adds_the_nearest_bit(self):
        env = ToyFootball()
        env.reset(1)
        seen = set()
        for _ in range(200):
            for i in range(4):
                if env.needs_decision(i):
                    env.begin_option(i, int(A.HOLD))
            env.tick()
            for i in range(4):
                s = env.build_state(i)
                b1, b2 = discretize(s, 1), discretize(s, 2)
                self.assertTrue(0 <= b1 < N_BINS and 0 <= b2 < N_BINS_V2)
                self.assertEqual(b2 // 2, b1)                          # the role bit is the last digit
                mine = np.hypot(s.self_pos[0] - s.ball_pos[0], s.self_pos[1] - s.ball_pos[1])
                mate = np.hypot(s.teammate_pos[0] - s.ball_pos[0], s.teammate_pos[1] - s.ball_pos[1])
                self.assertEqual(b2 % 2, int(mine <= mate))
                seen.add(b2 % 2)
        self.assertEqual(seen, {0, 1})

    def test_policy_versions_use_their_own_table_size_and_survive_save_load(self):
        import os, tempfile
        pol = QTablePolicy(version=2)
        self.assertEqual(pol.table.n_states, N_BINS_V2)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.json")
            pol.save(path)
            again = QTablePolicy.load(path)
        self.assertEqual(again.version, 2)
        self.assertEqual(QTablePolicy().version, 1)


class WarmStart(unittest.TestCase):
    def test_scripted_modal_actions_get_the_bonus(self):
        table = ql.QTable(N_BINS_V2, N_ACTIONS)
        env = ToyFootball(45, 3, 0.99)
        seed_from_scripted(table, 2, env, bonus=0.3, episodes=20, seed=1)
        self.assertGreater(int((table.Q > 0).sum()), 20)
        self.assertEqual(float(table.Q.max()), 0.3)
        # exactly one action per touched state carries the bonus
        touched = (table.Q > 0).sum(axis=1)
        self.assertTrue(set(touched.tolist()) <= {0, 1})


if __name__ == "__main__":
    unittest.main()
