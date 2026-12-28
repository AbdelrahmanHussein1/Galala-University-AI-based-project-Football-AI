"""The exported DQN JSON must reproduce the network by plain numpy arithmetic: that is all the Unity side will do."""
import json
import os
import tempfile
import unittest

import numpy as np
import torch

from training.tactics import dqn
from training.tactics import export_dqn_unity as ex
from training.tactics.state import N_FEATURES


def forward(layers, x):
    h = np.asarray(x, dtype=np.float64)
    for i, l in enumerate(layers):
        h = np.asarray(l["w"]).reshape(l["out"], l["in"]) @ h + np.asarray(l["b"])
        if i < len(layers) - 1:
            h = np.maximum(h, 0.0)
    return h


class ExportDqn(unittest.TestCase):
    def test_numpy_forward_matches_torch_and_fixtures_are_consistent(self):
        torch.manual_seed(0)
        pol = dqn.DQNPolicy(dqn.QNet(hidden=32, layers=2))
        with tempfile.TemporaryDirectory() as d:
            run = os.path.join(d, "run")
            os.makedirs(run)
            pol.save(os.path.join(run, "dqn_policy.pt"), hidden=32, layers=2)
            out = os.path.join(d, "out")
            self.assertEqual(ex.main(["--run", run, "--out", out, "--fixtures", "40"]), 0)
            net = json.load(open(os.path.join(out, "dqn_net.json")))
            fx = json.load(open(os.path.join(out, "dqn_fixtures.json")))
        self.assertEqual(net["n_features"], N_FEATURES)
        self.assertEqual([l["in"] for l in net["layers"]], [N_FEATURES, 32, 32])
        self.assertEqual(net["layers"][-1]["out"], 6)
        self.assertEqual(fx["tolerance"], 1e-4)
        self.assertGreaterEqual(len(fx["rows"]), 30)
        for r in fx["rows"]:
            self.assertEqual(len(r["features"]), N_FEATURES)
            q = forward(net["layers"], r["features"])
            np.testing.assert_allclose(q, r["q"], atol=1e-4)
            valid = [a for a in range(6) if r["mask"][a]]
            self.assertEqual(r["action"], max(valid, key=lambda a: (r["q"][a], -a)))
            self.assertTrue(r["mask"][r["action"]])


if __name__ == "__main__":
    unittest.main()
