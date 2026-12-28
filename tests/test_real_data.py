"""The real-match learning loop: read recorded transitions, learn from them, export a network Unity can run."""
import json
import os
import tempfile
import unittest

import numpy as np
import torch

from training.tactics import dqn
from training.tactics import real_data as rd
from training.tactics.state import N_FEATURES


def forward(layers, x):
    h = np.asarray(x, dtype=np.float64)
    for i, l in enumerate(layers):
        h = np.asarray(l["w"]).reshape(l["out"], l["in"]) @ h + np.asarray(l["b"])
        if i < len(layers) - 1:
            h = np.maximum(h, 0.0)
    return h


def fake_rows(n, seed=0, good_action=1):
    """A tiny bandit-like dataset: action `good_action` always pays +1 and ends the episode, the others pay 0."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        s = rng.uniform(-1, 1, N_FEATURES).round(4).tolist()
        a = int(rng.integers(0, 6))
        rows.append({"s": s, "m": [1] * 6, "a": a, "R": 1.0 if a == good_action else 0.0, "k": 1, "s2": s, "m2": [1] * 6, "d": 1})
    return rows


class RealData(unittest.TestCase):
    def test_learns_the_rewarded_action_exports_a_runnable_net_and_resumes(self):
        with tempfile.TemporaryDirectory() as d:
            run = os.path.join(d, "run")
            rd.init_run(run, "", {"hidden": 32, "layers": 2})
            data = os.path.join(d, "data.jsonl")
            with open(data, "w") as f:
                for r in fake_rows(4000):
                    f.write(json.dumps(r) + "\n")
            net = os.path.join(d, "net.json")
            report = rd.update_run(run, data, 3000, {"hidden": 32, "layers": 2, "lr": 3e-3}, export=net)
            self.assertEqual(report["added"], 4000)
            self.assertGreater(report["transitions_with_reward"], 400)
            self.assertEqual(report["iteration"], 1)
            layers = json.load(open(net))["layers"]
            x = np.random.default_rng(1).uniform(-1, 1, N_FEATURES)
            q = forward(layers, x)
            self.assertEqual(int(np.argmax(q)), 1, f"the rewarded action should win, q={q}")
            self.assertAlmostEqual(q[1], 1.0, delta=0.3)
            # the exported net equals the checkpointed one (what Unity runs is what was trained)
            agent = dqn.DQNAgent(rd.load_config({"hidden": 32, "layers": 2}), 1)
            agent.load_checkpoint(os.path.join(run, "checkpoint.pt"))
            np.testing.assert_allclose(forward(layers, x), agent.q_values(x.astype(np.float32)), atol=1e-4)
            # a second update resumes: the replay buffer keeps the earlier data
            report2 = rd.update_run(run, data, 10, {"hidden": 32, "layers": 2}, export=net)
            self.assertEqual(report2["iteration"], 2)
            self.assertEqual(report2["replay"], 8000)

    def test_rejects_malformed_rows(self):
        with tempfile.TemporaryDirectory() as d:
            run = os.path.join(d, "run")
            agent = rd.init_run(run, "", {"hidden": 16, "layers": 2})
            bad = fake_rows(1)
            bad[0]["s"] = bad[0]["s"][:-1]
            with self.assertRaises(AssertionError):
                rd.add_to_replay(agent, bad)


if __name__ == "__main__":
    unittest.main()
