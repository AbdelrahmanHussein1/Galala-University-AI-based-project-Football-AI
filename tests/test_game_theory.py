"""Lecture 4 and Game Theory Lab 3 fixtures: normal-form games, Nash, mixed, coalitions."""
import unittest

import numpy as np

from analysis.tactics import coalition as co
from analysis.tactics import equilibria as eq
from analysis.tactics import payoff_matrix as pm


class PureEquilibria(unittest.TestCase):
    def test_robot_corridor(self):
        g = pm.robot_corridor()
        self.assertEqual(sorted(g.labelled_nash()), [("Go", "Wait"), ("Wait", "Go")])

    def test_price_game_low_is_strictly_dominant(self):
        g = pm.price_game()
        self.assertEqual(g.rows[g.dominant_row()], "Low")
        self.assertEqual(g.cols[g.dominant_col()], "Low")
        self.assertEqual(g.labelled_nash(), [("Low", "Low")])
        self.assertEqual((g.A[1, 1], g.B[1, 1]), (3, 3))
        # and (Low, Low) is NOT Pareto optimal: (High, High) = (5, 5)
        self.assertNotIn((1, 1), g.pareto_optimal())

    def test_prisoners_dilemma(self):
        g = pm.prisoners_dilemma()
        self.assertEqual(g.rows[g.dominant_row()], "Implicate")
        self.assertEqual(g.labelled_nash(), [("Implicate", "Implicate")])
        self.assertEqual(g.A[1, 1], -5)  # 5 years each

    def test_netflix_spotify(self):
        g = pm.netflix_spotify()
        self.assertEqual(g.labelled_nash(), [("$10", "$10")])
        self.assertEqual((g.A[0, 0], g.B[0, 0]), (50, 50))
        self.assertEqual(g.total_welfare(1, 1) - g.total_welfare(0, 0), 20)  # efficiency loss
        dev = g.deviation_table()
        self.assertEqual(dev[("$10", "$15")], ["col"])   # Spotify deviates
        self.assertEqual(dev[("$15", "$10")], ["row"])   # Netflix deviates
        self.assertEqual(dev[("$15", "$15")], ["row", "col"])
        self.assertEqual(dev[("$10", "$10")], [])

    def test_ties_are_kept_as_best_responses(self):
        g = pm.Game([[1, 1], [0, 0]], [[1, 1], [0, 0]])
        self.assertEqual(g.row_best_responses(0), [0])
        self.assertEqual(g.col_best_responses(0), [0, 1])
        self.assertEqual(g.pure_nash(), [(0, 0), (0, 1)])

    def test_lecture4_code_prints_nash_1_1(self):
        A = [[5, 1], [7, 3]]
        B = [[5, 7], [1, 3]]
        found = [(i, j) for i in range(2) for j in range(2)
                 if A[i][j] == max(A[0][j], A[1][j]) and B[i][j] == max(B[i])]
        self.assertEqual(found, [(1, 1)])
        self.assertEqual(pm.Game(A, B).pure_nash(), found)

    def test_no_pure_nash_in_rps_cyber_pennies(self):
        for g in (pm.rock_paper_scissors(), pm.cyber_attack_defence(), pm.matching_pennies()):
            self.assertEqual(g.pure_nash(), [])

    def test_coordination_has_two_pure_nash(self):
        self.assertEqual(pm.coordination_game().pure_nash(), [(0, 0), (1, 1)])


class MixedEquilibria(unittest.TestCase):
    def test_robot_corridor_mixed_2_over_7(self):
        g = pm.robot_corridor()
        x, y = eq.mixed_2x2(g)
        np.testing.assert_allclose(x, [2 / 7, 5 / 7])
        np.testing.assert_allclose(y, [2 / 7, 5 / 7])
        self.assertTrue(eq.is_delta_nash(g, x, y))

    def test_cyber_game_value_and_mixes(self):
        g = pm.cyber_attack_defence()
        x, y, v = eq.solve_zero_sum(g.A)
        np.testing.assert_allclose(x, [5 / 12, 7 / 12])
        np.testing.assert_allclose(y, [0.5, 0.5])
        self.assertAlmostEqual(v, 1.5)  # the lab heading "+1/3" is a typo; body says 1.5
        # attacker's two pure actions both earn 1.5 against a 50/50 defence
        np.testing.assert_allclose(g.A @ y, [1.5, 1.5])
        np.testing.assert_allclose(eq.mixed_2x2(g)[0], x)
        self.assertLess(eq.exploitability(g, x, y), 1e-9)

    def test_rock_paper_scissors_uniform(self):
        g = pm.rock_paper_scissors()
        x, y, v = eq.solve_zero_sum(g.A)
        np.testing.assert_allclose(x, [1 / 3] * 3)
        np.testing.assert_allclose(y, [1 / 3] * 3)
        self.assertAlmostEqual(v, 0.0)
        self.assertAlmostEqual(g.payoffs(x, y)[0], 0.0)

    def test_matching_pennies(self):
        x, y, v = eq.solve_zero_sum(pm.matching_pennies().A)
        np.testing.assert_allclose(x, [0.5, 0.5])
        np.testing.assert_allclose(y, [0.5, 0.5])
        self.assertAlmostEqual(v, 0.0)

    def test_zero_sum_with_saddle_point(self):
        x, y, v = eq.solve_zero_sum([[3, 5], [2, 9]])  # saddle at (row0, col0) = 3
        np.testing.assert_allclose(x, [1, 0])
        np.testing.assert_allclose(y, [1, 0])
        self.assertAlmostEqual(v, 3.0)

    def test_mixed_2x2_returns_none_for_degenerate_or_dominant_games(self):
        self.assertIsNone(eq.mixed_2x2(pm.price_game()))          # dominant strategies
        self.assertIsNone(eq.mixed_2x2(pm.Game([[1, 1], [1, 1]], [[0, 0], [0, 0]])))

    def test_exploitability_detects_non_equilibrium(self):
        g = pm.matching_pennies()
        self.assertAlmostEqual(eq.exploitability(g, [1, 0], [0.5, 0.5]), 1.0)
        self.assertGreater(eq.exploitability(g, [0.7, 0.3], [0.5, 0.5]), 0.0)
        self.assertFalse(eq.is_delta_nash(g, [1, 0], [1, 0]))

    def test_random_zero_sum_solutions_verify(self):
        rng = np.random.default_rng(3)
        for _ in range(40):
            n, m = rng.integers(2, 5, size=2)
            A = rng.integers(-5, 6, size=(n, m)).astype(float)
            x, y, v = eq.solve_zero_sum(A)
            self.assertAlmostEqual(x.sum(), 1.0)
            self.assertAlmostEqual(y.sum(), 1.0)
            self.assertAlmostEqual(float(x @ A @ y), v, places=6)
            self.assertLess(eq.exploitability(pm.Game.zero_sum(A), x, y), 1e-7)

    def test_empirical_cells_report_counts_and_uncertainty(self):
        def sampler(i, j, rng):
            base = [[1.0, -1.0], [-1.0, 1.0]][i][j]
            return base + rng.normal(0, 0.1), -base + rng.normal(0, 0.1)
        g, info = eq.estimate_cells(sampler, (2, 2), n=400, seed=1)
        self.assertEqual(info["n"], 400)
        np.testing.assert_allclose(g.A, [[1, -1], [-1, 1]], atol=0.05)
        self.assertTrue((info["ci95"] < 0.02).all())


class Coalitions(unittest.TestCase):
    P = ["A", "B", "C"]

    def test_shapley_values(self):
        for fn in (co.shapley_subsets, co.shapley_permutations):
            phi = fn(self.P, co.data_centre_v)
            self.assertAlmostEqual(phi["A"], 30_000)
            self.assertAlmostEqual(phi["B"], 35_000)
            self.assertAlmostEqual(phi["C"], 25_000)

    def test_marginal_contributions_of_A(self):
        m = co.marginal_contributions("A", self.P, co.data_centre_v)
        self.assertEqual(m[("A", "B", "C")], 0)
        self.assertEqual(m[("B", "A", "C")], 50_000)
        self.assertEqual(m[("C", "A", "B")], 30_000)
        self.assertEqual(m[("B", "C", "A")], 50_000)
        self.assertAlmostEqual(sum(m.values()) / 6, 30_000)

    def test_efficiency_and_core(self):
        phi = co.shapley_subsets(self.P, co.data_centre_v)
        self.assertTrue(co.is_efficient(phi, self.P, co.data_centre_v))
        self.assertEqual(co.core_violations(phi, self.P, co.data_centre_v), [])
        self.assertTrue(co.in_core(phi, self.P, co.data_centre_v))

    def test_cost_shares(self):
        phi = co.shapley_subsets(self.P, co.data_centre_v)
        self.assertEqual(co.cost_shares(phi), {"A": 70_000, "B": 85_000, "C": 55_000})
        # the doc misprints A's share as 30%; it is 33.3%
        self.assertAlmostEqual(phi["A"] / 90_000, 1 / 3)

    def test_core_detects_a_bad_allocation(self):
        bad = {"A": 5_000, "B": 5_000, "C": 80_000}  # efficient but AB can do 50K alone
        self.assertTrue(co.is_efficient(bad, self.P, co.data_centre_v))
        self.assertTrue(co.core_violations(bad, self.P, co.data_centre_v))
        self.assertFalse(co.in_core(bad, self.P, co.data_centre_v))

    def test_shapley_not_always_in_core(self):
        # three-player majority game: v(S)=1 if |S|>=2.  Shapley = 1/3 each, core is empty.
        v = lambda S: 1.0 if len(S) >= 2 else 0.0
        phi = co.shapley_subsets(self.P, v)
        for p in self.P:
            self.assertAlmostEqual(phi[p], 1 / 3)
        self.assertFalse(co.in_core(phi, self.P, v))


if __name__ == "__main__":
    unittest.main()
