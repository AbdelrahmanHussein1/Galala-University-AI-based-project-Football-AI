"""One tie rule for the evaluated Python policy and the deployed Unity policy: the lowest legal index wins."""
import json
import os
import tempfile
import unittest

import numpy as np

from training.tactics import export_unity as ex
from training.tactics import q_learning as ql
from training.tactics.actions import N_ACTIONS, valid_actions
from training.tactics.policies import QTablePolicy
from training.tactics.state import N_BINS, discretize
from training.tactics.toy_env import ToyFootball


def policy_with_row(bin_idx, row, **kw):
    t = ql.QTable(N_BINS, N_ACTIONS)
    t.Q[bin_idx] = row
    return QTablePolicy(t, **kw)


class Ties(unittest.TestCase):
    def state(self):
        env = ToyFootball()
        env.reset(3)
        return env.build_state(0)

    def test_plain_tie_keeps_lowest_index(self):
        s = self.state()
        pol = policy_with_row(discretize(s), [0, 5, 5, 1, 5, 2])
        valid = valid_actions(s.legal_mask)
        self.assertEqual(pol.choose(s, valid, np.random.default_rng(0)), 1)

    def test_tie_after_masking_uses_the_legal_actions_only(self):
        s = self.state()
        pol = policy_with_row(discretize(s), [7, 7, 7, 7, 7, 7])
        # SHOOT and DRIBBLE illegal -> the lowest *legal* index among equals
        valid = [1, 3, 4, 5]
        self.assertEqual(pol.choose(s, valid, np.random.default_rng(0)), 1)
        self.assertEqual(pol.choose(s, [3, 4, 5], np.random.default_rng(0)), 3)

    def test_default_is_deterministic_and_seeded_mode_is_not_lowest(self):
        s = self.state()
        row = [1, 1, 1, 1, 1, 1]
        det = {policy_with_row(discretize(s), row).choose(s, [0, 1, 2, 3, 4, 5], np.random.default_rng(k)) for k in range(20)}
        self.assertEqual(det, {0})
        picks = {policy_with_row(discretize(s), row, tie_break="seeded", tie_seed=k).choose(s, [0, 1, 2, 3, 4, 5], np.random.default_rng(0))
                 for k in range(40)}
        self.assertGreater(len(picks), 1)       # only exploration-time tie breaking is random

    def test_tie_fixtures_contain_both_kinds_and_match_the_lowest_legal_rule(self):
        with tempfile.TemporaryDirectory() as d:
            ties, masked = ex.write_tie_fixtures(d)
            self.assertGreaterEqual(ties, 50)
            self.assertGreaterEqual(masked, 20)
            q = np.array(json.load(open(os.path.join(d, "tie_q_table.json")))["q"]).reshape(N_BINS, N_ACTIONS)
            rows = json.load(open(os.path.join(d, "tie_fixtures.json")))["rows"]
        for r in rows:
            valid = [a for a in range(N_ACTIONS) if r["mask"][a]]
            best = max(q[r["bin"]][a] for a in valid)
            self.assertEqual(r["action"], min(a for a in valid if q[r["bin"]][a] == best))
        # a masked tie where the lowest *unmasked* index is illegal: the fixture chooses a different action
        self.assertTrue(any(r["maskedTie"] and not r["mask"][int(np.argmax(q[r["bin"]]))] for r in rows))


if __name__ == "__main__":
    unittest.main()
