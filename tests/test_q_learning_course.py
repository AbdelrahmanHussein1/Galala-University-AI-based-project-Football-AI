"""Lecture 2, Lecture 3, Lab 3 and midterm fixtures for tabular Q-learning."""
import math
import unittest

import numpy as np

from training.tactics import gridworlds as gw
from training.tactics import q_learning as ql


class WorkedUpdates(unittest.TestCase):
    def test_lecture2_and_3_worked_updates(self):
        # Q_old, r, max_next, alpha, gamma -> (target, td error, new Q)
        cases = [
            ((20, 100, 40, 0.5, 0.9), (136, 116, 78)),     # Lecture 2 p18-20, Lecture 3 p9
            ((0, 0, 80, 0.5, 0.9), (72, 72, 36)),          # Lecture 2 p21
            ((10, 20, 30, 0.5, 0.8), (44, 34, 27)),        # Lecture 2 p36-37
            ((12, 4, 20, 0.25, 0.9), (22, 10, 14.5)),      # Lecture 3 check Q1
            ((15, 2, 40, 0.2, 0.9), (38, 23, 19.6)),       # Lab 3 task 1
            ((8, 5, 30, 0.5, 0.9), (32, 24, 20)),          # Lab 3 normal step
        ]
        for (q, r, m, a, g), (tgt, err, new) in cases:
            n, t, e = ql.td_update(q, r, m, a, g)
            self.assertAlmostEqual(t, tgt)
            self.assertAlmostEqual(e, err)
            self.assertAlmostEqual(n, new)

    def test_terminal_update_ignores_future(self):
        new, target, err = ql.td_update(8, 5, 30, 0.5, 0.9, terminated=True)
        self.assertAlmostEqual((target, err, new), (5, -3, 6.5))

    def test_lecture2_code_prints_50(self):
        Q = [[0.0] * 6 for _ in range(6)]
        s, a, ns, reward = 1, 5, 5, 100
        Q[s][a] = Q[s][a] + 0.5 * (reward + 0.9 * max(Q[ns]) - Q[s][a])
        self.assertEqual(Q[s][a], 50)

    def test_midterm_mcq7(self):
        # Q = 4, r = 2, gamma = 0.9, max = 6, alpha = 0.5: none of the printed options is correct
        new, target, _ = ql.td_update(4, 2, 6, 0.5, 0.9)
        self.assertAlmostEqual(target, 7.4)
        self.assertAlmostEqual(new, 5.7)
        self.assertNotIn(round(new, 1), (4.5, 6.7, 7.4, 5.8))

    def test_option_discount_uses_gamma_to_the_k(self):
        self.assertAlmostEqual(ql.td_target(1.0, 0.9, 10.0, k=3), 1.0 + 0.9 ** 3 * 10)
        self.assertAlmostEqual(ql.td_target(1.0, 0.9, 10.0, terminated=True, k=3), 1.0)
        # truncation (time limit) bootstraps: terminated=False
        self.assertGreater(ql.td_target(0.0, 0.99, 5.0, terminated=False, k=2), 0)

    def test_alpha_and_gamma_edge_cases(self):
        self.assertEqual(ql.td_update(7, 3, 9, 0.0, 0.9)[0], 7)                   # alpha 0: no change
        self.assertAlmostEqual(ql.td_update(7, 3, 9, 1.0, 0.9)[0], 3 + 0.9 * 9)   # alpha 1: replace
        self.assertAlmostEqual(ql.td_update(7, 3, 9, 1.0, 0.0)[0], 3)             # gamma 0: myopic


class ActionSelection(unittest.TestCase):
    Q3 = {"S1": [8, 12, 5], "S2": [3, 6, 9], "S3": [14, 2, 7]}  # LEFT, RIGHT, UP

    def test_lecture3_greedy_choices(self):
        picks = {s: ["LEFT", "RIGHT", "UP"][ql.greedy_action(q)] for s, q in self.Q3.items()}
        self.assertEqual(picks, {"S1": "RIGHT", "S2": "UP", "S3": "LEFT"})

    def test_epsilon_greedy_probabilities(self):
        np.testing.assert_allclose(ql.epsilon_greedy_probs([8, 12, 5], None, 0.3), [0.1, 0.8, 0.1])
        np.testing.assert_allclose(ql.epsilon_greedy_probs([8, 12, 5, 1], None, 0.2),
                                   [0.05, 0.85, 0.05, 0.05])
        np.testing.assert_allclose(ql.epsilon_greedy_probs([8, 12, 5], None, 0.0), [0, 1, 0])
        self.assertAlmostEqual(ql.epsilon_greedy_probs([8, 12, 5], None, 0.4).sum(), 1.0)

    def test_probabilities_respect_the_valid_mask_and_ties(self):
        p = ql.epsilon_greedy_probs([5, 99, 5, 1], [0, 2, 3], 0.3)
        self.assertEqual(p[1], 0.0)
        self.assertAlmostEqual(p.sum(), 1.0)
        self.assertAlmostEqual(p[0], p[2])                    # tie shares the greedy mass
        self.assertAlmostEqual(p[0], 0.3 / 3 + 0.7 / 2)
        self.assertAlmostEqual(p[3], 0.1)

    def test_greedy_never_picks_an_invalid_action(self):
        self.assertEqual(ql.greedy_action([1, 100, 2], [0, 2]), 2)
        rng = np.random.default_rng(0)
        for _ in range(100):
            self.assertIn(ql.epsilon_greedy_action([1, 100, 2], [0, 2], 0.5, rng), (0, 2))

    def test_seeded_tie_breaking_is_reproducible_and_covers_all_ties(self):
        picks = [ql.greedy_action([1, 1, 1], None, np.random.default_rng(s)) for s in range(30)]
        self.assertEqual(set(picks), {0, 1, 2})
        again = [ql.greedy_action([1, 1, 1], None, np.random.default_rng(s)) for s in range(30)]
        self.assertEqual(picks, again)
        self.assertEqual(ql.greedy_action([1, 1, 1]), 0)

    def test_empirical_selection_frequency_matches_formula(self):
        rng = np.random.default_rng(1)
        n = 20000
        hits = sum(ql.epsilon_greedy_action([8, 12, 5], None, 0.3, rng) == 1 for _ in range(n))
        self.assertAlmostEqual(hits / n, 0.8, delta=0.015)

    def test_exploration_roll(self):
        self.assertEqual(ql.exploration_roll(0.12, 0.3), "explore")
        self.assertEqual(ql.exploration_roll(0.5, 0.3), "exploit")

    def test_decay_schedule(self):
        self.assertAlmostEqual(ql.epsilon_decay(0), 0.90)
        self.assertAlmostEqual(ql.epsilon_decay(100), 0.9 * 0.988 ** 100)
        self.assertAlmostEqual(ql.epsilon_decay(100), 0.269, places=3)
        self.assertEqual(ql.epsilon_decay(316), 0.02)   # floor reached at t = 316
        self.assertGreater(ql.epsilon_decay(315), 0.02)
        self.assertEqual(ql.epsilon_decay(400), 0.02)
        first_floor = next(t for t in range(1000) if 0.9 * 0.988 ** t <= 0.02)
        self.assertEqual(first_floor, 316)
        # the football default from the master plan
        self.assertEqual(ql.epsilon_decay(2000, 1.0, 0.995, 0.02), 0.02)


class Lab3Traces(unittest.TestCase):
    def test_problem1(self):
        q, vals = gw.apply_trace(gw.lab3_problem1(), gw.LAB3_P1_STEPS, 0.5, 0.8)
        np.testing.assert_allclose(vals, gw.LAB3_P1_EXPECTED)
        np.testing.assert_allclose(q.Q, gw.LAB3_P1_FINAL)
        env = gw.lab3_problem1()
        self.assertEqual(q.greedy(2, env.valid_actions(2)), 3)   # 50 > 30
        self.assertEqual(q.greedy(0, env.valid_actions(0)), 1)

    def test_problem2(self):
        q, vals = gw.apply_trace(gw.lab3_problem2(), gw.LAB3_P2_STEPS, 0.5, 0.9)
        np.testing.assert_allclose(vals, gw.LAB3_P2_EXPECTED)
        np.testing.assert_allclose(q.Q, gw.LAB3_P2_FINAL)
        env = gw.lab3_problem2()
        self.assertEqual(q.greedy(0, env.valid_actions(0)), 1)
        self.assertGreater(q.Q[0, 2], 0)   # positive although the immediate reward is -10

    def test_safe_vs_long_switch(self):
        self.assertAlmostEqual(gw.long_route_value(0.2), 0.4)
        self.assertAlmostEqual(gw.long_route_value(0.95), 9.025)
        self.assertAlmostEqual(gw.long_route_value(0.6), 3.6)
        self.assertAlmostEqual(math.sqrt(0.3), 0.5477, places=4)
        env = gw.safe_vs_long()
        for gamma, choice in ((0.2, 4), (0.6, 1), (0.95, 1)):
            Q = ql.optimal_q(env, gamma)
            self.assertEqual(int(np.argmax(Q[0])), choice, gamma)
        Q = ql.optimal_q(env, 0.95)
        self.assertAlmostEqual(Q[0, 1], 9.025)

    def test_sweep_gamma_changes_learned_policy(self):
        env = gw.safe_vs_long()
        for gamma, choice in ((0.2, 4), (0.95, 1)):
            q = ql.train_tabular(env, 400, alpha=0.5, gamma=gamma, epsilon=0.3, seed=1)
            self.assertEqual(q.greedy(0, env.valid_actions(0)), choice, gamma)

    def test_alpha_sweep_final_values(self):
        env = gw.safe_vs_long()
        best = ql.optimal_q(env, 0.95)[0, 1]
        err = {}
        for alpha in (0.05, 0.3, 0.9):
            q = ql.train_tabular(env, 300, alpha=alpha, gamma=0.95, epsilon=0.3, seed=2)
            err[alpha] = abs(q.Q[0, 1] - best)
        self.assertLess(err[0.9], 0.1)
        self.assertLess(err[0.3], 0.5)
        self.assertGreater(err[0.05], err[0.9])   # a tiny step size is slow to converge

    def test_epsilon_zero_never_explores(self):
        env = gw.safe_vs_long()
        q = ql.train_tabular(env, 50, alpha=0.5, gamma=0.95, epsilon=0.0, seed=0)
        # greedy from an all-zero table always takes the lowest-index action (LONG, room 1)
        self.assertEqual(int(q.visits[0].argmax()), 1)
        self.assertEqual(q.visits[0, 4], 0)


class RoomsAndWarehouse(unittest.TestCase):
    def test_lecture2_reference_table_reproduced(self):
        ref = gw.lecture2_reference_table()
        np.testing.assert_allclose(np.round(ref), gw.LECTURE2_Q_STAR, atol=1)

    def test_lecture2_q_learning_finds_route_2_3_1_5(self):
        env = gw.lecture2_rooms()
        q = ql.train_tabular(env, 600, alpha=1.0, gamma=0.8, epsilon=0.5, seed=0, random_starts=True)
        self.assertEqual(ql.greedy_route(q, env, 2), [2, 3, 1, 5])
        self.assertEqual(q.Q[1, 5], 100)
        self.assertAlmostEqual(q.Q[3, 1], 80)
        self.assertAlmostEqual(q.Q[2, 3], 64)

    def test_warehouse_matrix_and_episode(self):
        env = gw.warehouse()
        self.assertEqual(env.valid_actions(0), [1, 3])
        self.assertEqual(env.R[2, 5], 100)
        self.assertEqual(env.R[0, 2], -1)
        q, vals = gw.apply_trace(env, [(0, 1, 0, 1), (1, 2, 0, 2), (2, 5, 100, 5)], 0.5, 0.8)
        self.assertEqual(vals, [0, 0, 50])
        self.assertEqual(int((q.Q != 0).sum()), 1)   # only Q(2,5) changed

    def test_warehouse_optimal_paths_each_worth_64(self):
        env = gw.warehouse()
        Q = ql.optimal_q(env, 0.8)
        self.assertAlmostEqual(Q[0, 1], 64)
        self.assertAlmostEqual(Q[0, 3], 64)
        self.assertAlmostEqual(Q[1, 2], 80)
        self.assertAlmostEqual(Q[1, 4], 80)
        self.assertAlmostEqual(Q[3, 4], 80)
        self.assertAlmostEqual(Q[2, 5], 100)
        q = ql.QTable(6, 6)
        q.Q = Q
        self.assertEqual(ql.greedy_route(q, env, 0), [0, 1, 2, 5])


class GridAndTrap(unittest.TestCase):
    def test_grid_q_learning_reaches_goal_in_8_steps(self):
        env = gw.GridEnv()
        q = ql.train_tabular(env, 1500, alpha=0.5, gamma=0.95, epsilon=lambda e: ql.epsilon_decay(e, 0.9, 0.995, 0.05),
                             seed=0, max_steps=100)
        route = ql.greedy_route(q, env, max_steps=30)
        self.assertEqual(env.dec(route[-1]), (0, 4))
        self.assertEqual(len(route) - 1, 8)
        self.assertTrue(all(env.dec(s) not in env.walls for s in route))

    def test_grid_masks_walls_and_edges(self):
        env = gw.GridEnv()
        self.assertEqual(env.valid_actions(env.enc((4, 0))), [0, 1])   # UP, RIGHT only
        self.assertNotIn(1, env.valid_actions(env.enc((1, 0))))        # wall at (1,1)

    def test_greedy_trap(self):
        est, pulls = gw.greedy_trap(epsilon=0.0)
        self.assertEqual(pulls[1], 0)            # B is never tried
        self.assertEqual(est[1], 0.0)
        est, pulls = gw.greedy_trap(epsilon=0.2)
        self.assertGreater(est[1], 9.0)          # exploration discovers B's true value
        self.assertGreater(pulls[1], pulls[0])


class QTablePersistence(unittest.TestCase):
    def test_roundtrip_json(self):
        env = gw.lab3_problem1()
        q, _ = gw.apply_trace(env, gw.LAB3_P1_STEPS, 0.5, 0.8)
        q2 = ql.QTable.from_json(q.to_json())
        np.testing.assert_array_equal(q.Q, q2.Q)
        np.testing.assert_array_equal(q.visits, q2.visits)
        self.assertEqual(int(q2.visits[1, 3]), 2)

    def test_training_is_seed_deterministic(self):
        env = gw.lab3_problem1()
        a = ql.train_tabular(env, 50, 0.5, 0.8, epsilon=0.3, seed=7)
        b = ql.train_tabular(env, 50, 0.5, 0.8, epsilon=0.3, seed=7)
        np.testing.assert_array_equal(a.Q, b.Q)


if __name__ == "__main__":
    unittest.main()
