"""Tactical DQN: TD targets, masks, termination/truncation, replay, resume, fixtures."""
import copy
import json
import os
import tempfile
import unittest

import numpy as np
import torch
import yaml

from training.tactics import dqn
from training.tactics.actions import N_ACTIONS
from training.tactics.replay import ReplayBuffer
from training.tactics.state import N_FEATURES, TacticalState
from training.tactics.toy_env import ToyFootball

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "tactics", "dqn.yaml")


def tiny_cfg():
    with open(CFG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["dqn"].update(warmup=64, batch=16, target_sync=20, replay_capacity=5000, hidden=16)
    cfg.update(episodes=6, eval_every=3, eval_matches=4)
    cfg["env"]["match_seconds"] = 15
    return cfg


class TDTargets(unittest.TestCase):
    def t(self, *a):
        return torch.tensor(a, dtype=torch.float32)

    def test_target_formula_with_option_discount(self):
        q = torch.tensor([[1.0, 5.0, 2.0, 0.0, 0.0, 3.0]])
        mask = torch.tensor([[True, True, True, True, True, True]])
        y = dqn.td_targets(q, mask, self.t(0.5), self.t(0.0), self.t(3.0), 0.9)
        self.assertAlmostEqual(float(y), 0.5 + 0.9 ** 3 * 5.0, places=5)

    def test_invalid_actions_never_bootstrapped(self):
        q = torch.tensor([[1.0, 100.0, 2.0, 0.0, 0.0, 3.0]])
        mask = torch.tensor([[True, False, True, False, False, True]])
        y = dqn.td_targets(q, mask, self.t(0.0), self.t(0.0), self.t(1.0), 0.99)
        self.assertAlmostEqual(float(y), 0.99 * 3.0, places=5)    # not 100

    def test_true_termination_zeroes_bootstrap_truncation_keeps_it(self):
        q = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 10.0]] * 2)
        mask = torch.ones(2, N_ACTIONS, dtype=torch.bool)
        y = dqn.td_targets(q, mask, self.t(1.0, 1.0), self.t(1.0, 0.0), self.t(2.0, 2.0), 0.9)
        self.assertAlmostEqual(float(y[0]), 1.0, places=5)                  # terminated
        self.assertAlmostEqual(float(y[1]), 1.0 + 0.81 * 10.0, places=5)   # truncated: bootstraps

    def test_target_has_no_gradient_and_masked_max_is_finite(self):
        q = torch.randn(4, N_ACTIONS, requires_grad=True)
        mask = torch.zeros(4, N_ACTIONS, dtype=torch.bool)
        mask[:, 5] = True
        y = dqn.td_targets(q.detach(), mask, torch.zeros(4), torch.ones(4), torch.ones(4), 0.99)
        self.assertTrue(torch.isfinite(y).all())
        self.assertFalse(y.requires_grad)

    def test_double_dqn_uses_online_argmax(self):
        qt = torch.tensor([[9.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
        qo = torch.tensor([[0.0, 5.0, 0.0, 0.0, 0.0, 0.0]])   # online net prefers action 1
        mask = torch.ones(1, N_ACTIONS, dtype=torch.bool)
        y = dqn.td_targets(qt, mask, self.t(0.0), self.t(0.0), self.t(1.0), 1.0, qo)
        self.assertAlmostEqual(float(y), 1.0)                  # evaluates target net at action 1


class Replay(unittest.TestCase):
    def test_ring_buffer_overwrites_oldest(self):
        buf = ReplayBuffer(3, N_FEATURES, N_ACTIONS)
        m = np.ones(N_ACTIONS, bool)
        for i in range(5):
            buf.add(np.full(N_FEATURES, i), m, i % 6, float(i), np.full(N_FEATURES, i + 1), m, False, 1)
        self.assertEqual(len(buf), 3)
        self.assertEqual(sorted(buf.R.tolist()), [2.0, 3.0, 4.0])
        batch = buf.sample(8, np.random.default_rng(0))
        self.assertEqual(batch["s"].shape, (8, N_FEATURES))

    def test_state_dict_roundtrip(self):
        buf = ReplayBuffer(10, N_FEATURES, N_ACTIONS)
        m = np.ones(N_ACTIONS, bool)
        for i in range(4):
            buf.add(np.full(N_FEATURES, i), m, 1, float(i), np.full(N_FEATURES, i), m, i == 3, 2)
        other = ReplayBuffer(10, N_FEATURES, N_ACTIONS)
        other.load_state_dict(buf.state_dict())
        self.assertEqual((other.size, other.pos), (buf.size, buf.pos))
        np.testing.assert_array_equal(other.R[:4], buf.R[:4])
        np.testing.assert_array_equal(other.term[:4], buf.term[:4])


class Training(unittest.TestCase):
    def test_masked_action_selection_is_always_legal(self):
        agent = dqn.DQNAgent(tiny_cfg(), 0)
        rng = np.random.default_rng(0)
        vec = np.zeros(N_FEATURES, np.float32)
        for eps in (0.0, 0.5, 1.0):
            for _ in range(100):
                self.assertIn(agent.act(vec, [1, 4, 5], eps, rng), (1, 4, 5))

    def test_loss_decreases_on_a_fixed_batch(self):
        cfg = tiny_cfg()
        agent = dqn.DQNAgent(cfg, 0)
        rng = np.random.default_rng(0)
        m = np.ones(N_ACTIONS, bool)
        for _ in range(200):
            x = rng.normal(size=N_FEATURES).astype(np.float32)
            agent.replay.add(x, m, int(rng.integers(0, 6)), float(x[0]), x, m, True, 1)  # y = R
        first = [agent.update() for _ in range(5)]
        for _ in range(300):
            agent.update()
        last = [agent.update() for _ in range(5)]
        self.assertLess(np.mean(last), np.mean(first))

    def test_target_network_hard_sync_every_n_updates(self):
        cfg = tiny_cfg()
        agent = dqn.DQNAgent(cfg, 0)
        rng = np.random.default_rng(1)
        m = np.ones(N_ACTIONS, bool)
        for _ in range(100):
            x = rng.normal(size=N_FEATURES).astype(np.float32)
            agent.replay.add(x, m, 0, 1.0, x, m, False, 1)
        for _ in range(cfg["dqn"]["target_sync"] - 1):
            agent.update()
        w_online = agent.online.net[0].weight.clone()
        self.assertFalse(torch.equal(agent.target.net[0].weight, w_online))
        agent.update()   # the 20th update triggers the copy
        self.assertTrue(torch.equal(agent.target.net[0].weight, agent.online.net[0].weight))

    def test_checkpoint_resume_matches_uninterrupted_training(self):
        cfg = tiny_cfg()
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            dqn.train_dqn(copy.deepcopy(cfg), 3, a)                              # 6 episodes straight
            dqn.train_dqn(copy.deepcopy(cfg), 3, b, max_episodes=3)              # 3 episodes
            dqn.train_dqn(copy.deepcopy(cfg), 3, b, resume=True)                 # resume to 6
            pa = dqn.DQNPolicy.load(os.path.join(a, "dqn_policy.pt"))
            pb = dqn.DQNPolicy.load(os.path.join(b, "dqn_policy.pt"))
            for wa, wb in zip(pa.net.parameters(), pb.net.parameters()):
                torch.testing.assert_close(wa, wb)
            cka = torch.load(os.path.join(a, "checkpoint.pt"), weights_only=False)
            ckb = torch.load(os.path.join(b, "checkpoint.pt"), weights_only=False)
            self.assertEqual(cka["counters"], ckb["counters"])

    def test_policy_roundtrip_and_schema_guard(self):
        agent = dqn.DQNAgent(tiny_cfg(), 0)
        pol = dqn.DQNPolicy(agent.online)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.pt")
            pol.save(path, hidden=16, layers=2)
            again = dqn.DQNPolicy.load(path)
            x = np.random.default_rng(0).normal(size=N_FEATURES).astype(np.float32)
            np.testing.assert_allclose(pol.q(x), again.q(x), atol=1e-6)
            ck = torch.load(path, weights_only=False)
            ck["schema_version"] = "tactics-state-v0"
            torch.save(ck, path)
            with self.assertRaises(ValueError):       # version mismatch -> caller falls back to scripted
                dqn.DQNPolicy.load(path)

    def test_fixture_export_matches_inference(self):
        agent = dqn.DQNAgent(tiny_cfg(), 0)
        pol = dqn.DQNPolicy(agent.online)
        env = ToyFootball()
        env.reset(4)
        states = [env.build_state(i) for i in range(4)]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "fx.json")
            dqn.export_fixtures(pol, states, path)
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        self.assertEqual(data["tolerance"], 1e-4)
        for row, s in zip(data["rows"], states):
            np.testing.assert_allclose(pol.q(np.array(row["x"], np.float32)), row["q"], atol=1e-4)
            self.assertTrue(row["mask"][row["action"]])


if __name__ == "__main__":
    unittest.main()
