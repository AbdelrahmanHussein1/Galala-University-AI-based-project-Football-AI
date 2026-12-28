"""Lecture 4 p.26 (independent learners) and the self-play opponent pool."""
import copy
import os
import tempfile
import unittest

import numpy as np
import yaml

from analysis.tactics import payoff_matrix as pm
from training.tactics import marl
from training.tactics import q_learning as ql
from training.tactics.state import N_BINS
from training.tactics.actions import N_ACTIONS
from training.tactics.toy_env import ToyFootball, play_episode


class IndependentLearners(unittest.TestCase):
    def rate(self, game, seeds=20):
        return sum(marl.reaches_pure_nash(game, marl.independent_q_learning(game, 4000, seed=s))
                   for s in range(seeds))

    def test_prisoners_dilemma_converges_to_mutual_defection(self):
        g = pm.prisoners_dilemma()
        self.assertGreaterEqual(self.rate(g), 12)       # measured 16/20; no convergence guarantee
        r = marl.independent_q_learning(g, 4000, seed=0)
        self.assertEqual(r["final_greedy"], (1, 1))

    def test_coordination_games_reach_some_pure_equilibrium(self):
        self.assertGreaterEqual(self.rate(pm.robot_corridor()), 16)
        self.assertGreaterEqual(self.rate(pm.coordination_game()), 16)

    def test_rps_and_pennies_never_settle_on_a_pure_profile(self):
        for g in (pm.rock_paper_scissors(), pm.matching_pennies()):
            self.assertEqual(self.rate(g, 10), 0)       # no pure NE exists
            r = marl.independent_q_learning(g, 4000, seed=1)
            self.assertGreater(marl.greedy_switches(r["greedy_history"]), 5)   # greedy play keeps cycling

    def test_reproducible_by_seed(self):
        g = pm.robot_corridor()
        a = marl.independent_q_learning(g, 500, seed=3)["history"]
        b = marl.independent_q_learning(g, 500, seed=3)["history"]
        self.assertEqual(a, b)


class Pool(unittest.TestCase):
    def setUp(self):
        self.table = ql.QTable(N_BINS, N_ACTIONS)

    def test_unavailable_kinds_are_renormalised_away(self):
        pool = marl.OpponentPool({"current": 0.3, "old": 0.3, "scripted": 0.4}, seed=0)
        for _ in range(50):
            self.assertEqual(pool.sample()[0], "scripted")      # nothing else available yet

    def test_mixture_proportions_and_versioning(self):
        pool = marl.OpponentPool({"current": 0.3, "old": 0.3, "scripted": 0.4}, seed=1)
        pool.add_snapshot(self.table, 0)
        pool.add_snapshot(self.table, 500)
        pool.refresh_current(self.table)
        names = [pool.sample() for _ in range(3000)]
        frac = {k: sum(n[0] == k for n in names) / len(names) for k in ("current", "old", "scripted")}
        self.assertAlmostEqual(frac["current"], 0.3, delta=0.04)
        self.assertAlmostEqual(frac["old"], 0.3, delta=0.04)
        self.assertAlmostEqual(frac["scripted"], 0.4, delta=0.04)
        self.assertEqual({n[1] for n in names if n[0] == "old"}, {"snapshot-0", "snapshot-1"})

    def test_snapshots_are_frozen_copies(self):
        pool = marl.OpponentPool({"old": 1.0}, seed=0)
        pool.add_snapshot(self.table, 0)
        self.table.Q[0, 0] = 99.0
        self.assertEqual(pool.snapshots[0]["table"].Q[0, 0], 0.0)

    def test_held_out_opponents_are_not_pool_members(self):
        pool = marl.OpponentPool({"current": 0.3, "old": 0.3, "scripted": 0.4}, seed=0)
        pool.add_snapshot(self.table, 0)
        pool.refresh_current(self.table)
        seen = {pool.sample()[1].split("-")[0] for _ in range(500)}
        self.assertFalse(seen & set(marl.HELD_OUT_OPPONENTS))

    def test_held_out_opponents_play_legal_matches(self):
        for name, cls in marl.HELD_OUT_OPPONENTS.items():
            res = play_episode(ToyFootball(), [cls(), cls()], 3)
            self.assertEqual(res["stats"][0]["illegal"] + res["stats"][1]["illegal"], 0, name)


class SelfPlayTraining(unittest.TestCase):
    def test_short_run_saves_versioned_snapshots_and_manifest_info(self):
        with open(os.path.join(os.path.dirname(__file__), "..", "config", "tactics", "selfplay.yaml")) as f:
            cfg = yaml.safe_load(f)
        cfg.update(episodes=40, eval_every=20, eval_matches=4)
        cfg["selfplay"].update(snapshot_every=10, refresh_every=5)
        with tempfile.TemporaryDirectory() as d:
            meta = marl.train_selfplay_q(copy.deepcopy(cfg), 1, d)
            self.assertEqual(len(meta["opponent_versions"]), 4)
            for v in range(4):
                self.assertTrue(os.path.exists(os.path.join(d, "snapshots", f"v{v}.json")))
            self.assertTrue(os.path.exists(os.path.join(d, "q_policy.json")))
            league = marl.league_opponents(d)
            self.assertIn("old_snapshot_v1", league)
            self.assertTrue({"scripted", "random", "always_shoot", "park_the_bus"} <= set(league))


if __name__ == "__main__":
    unittest.main()
