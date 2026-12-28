"""Lecture 5 and AIE314 Lab 05 fixtures for analysis.tactics.game_tree."""
import unittest

from analysis.tactics import game_tree as gt


class BackwardInduction(unittest.TestCase):
    def test_lecture5_example1(self):
        payoff, plan = gt.backward_induction(gt.lecture5_example1())
        self.assertEqual(plan, {"P2-L": "Up", "P2-R": "Up", "P1": "Right"})
        self.assertEqual(payoff, (4, 2))

    def test_market_entry(self):
        payoff, plan = gt.backward_induction(gt.market_entry())
        self.assertEqual(plan, {"Incumbent": "Accommodate", "Entrant": "Enter"})
        self.assertEqual(payoff, (2, 2))

    def test_lecture5_example3(self):
        payoff, plan = gt.backward_induction(gt.lecture5_example3())
        self.assertEqual(plan, {"N10": "L", "N9": "L", "N8": "L"})
        self.assertEqual(payoff, (1, 10))

    def test_lecture5_example4(self):
        t = gt.lecture5_example4()
        payoff, plan = gt.backward_induction(t)
        self.assertEqual(plan, {"N5": "R", "N7": "R", "N6": "L", "N4": "L"})
        self.assertEqual(payoff, (0, 5))
        self.assertEqual(gt.equilibrium_path(t, plan), ["N4", "L", "N5", "R"])

    def test_practice1(self):
        t = gt.practice1()
        payoff, plan = gt.backward_induction(t)
        self.assertEqual(payoff, (4, 2))
        self.assertEqual(plan, {"Z": "Up", "X": "Left", "Y": "Right", "Root": "Bottom"})
        self.assertEqual(gt.equilibrium_path(t, plan), ["Root", "Bottom", "Y", "Right"])

    def test_practice1_variant(self):
        payoff, plan = gt.backward_induction(gt.practice1(z_up=(6, 3)))
        self.assertEqual(payoff, (6, 3))
        self.assertEqual(plan, {"X": "Left", "Z": "Up", "Y": "Left", "Root": "Bottom"})

    def test_midterm_tree(self):
        payoff, plan = gt.backward_induction(gt.midterm_tree())
        self.assertEqual(plan, {"P2": "X", "P1": "B"})
        self.assertEqual(payoff, (3, 2))
        # A would lead to (2,3) because P2 prefers X (3 > 1); P1 prefers B (3 > 2)
        self.assertEqual(gt.outcome(gt.midterm_tree(), {"P2": "X", "P1": "A"}), (2, 3))


class NashVersusSPNE(unittest.TestCase):
    def test_market_entry_threat_not_credible(self):
        t = gt.market_entry()
        stay_fight = ({"Entrant": "StayOut"}, {"Incumbent": "Fight"})
        enter_acc = ({"Entrant": "Enter"}, {"Incumbent": "Accommodate"})
        nash = gt.nash_equilibria(t)
        self.assertIn(stay_fight, nash)
        self.assertIn(enter_acc, nash)
        self.assertFalse(gt.is_subgame_perfect(t, stay_fight))
        self.assertTrue(gt.is_subgame_perfect(t, enter_acc))
        self.assertEqual(gt.subgame_perfect_equilibria(t), [enter_acc])

    def test_practice1_unique_nash_is_the_spne(self):
        # The Lab 05 handout (as relayed) calls P1 (Top, Down at Z) / P2 (Left, Left) a
        # Nash-but-not-SPNE profile.  Full normal-form enumeration disagrees: P1 gains by
        # deviating to (Bottom, Up at Z) (6 > 2).  Recorded in docs/COURSE_CONCEPTS.md.
        t = gt.practice1()
        spne = ({"Root": "Bottom", "Z": "Up"}, {"X": "Left", "Y": "Right"})
        self.assertEqual(gt.nash_equilibria(t), [spne])
        self.assertEqual(gt.subgame_perfect_equilibria(t), [spne])
        p1, p2 = {"Root": "Top", "Z": "Down"}, {"X": "Left", "Y": "Left"}
        self.assertEqual(gt.outcome(t, {**p1, **p2}), (2, 3))
        self.assertNotIn((p1, p2), gt.nash_equilibria(t))

    def test_spne_is_subset_of_nash(self):
        for t in (gt.lecture5_example1(), gt.lecture5_example4(), gt.midterm_tree()):
            nash = gt.nash_equilibria(t)
            for sp in gt.subgame_perfect_equilibria(t):
                self.assertIn(sp, nash)

    def test_backward_induction_plan_is_an_spne(self):
        for t in (gt.lecture5_example1(), gt.market_entry(), gt.practice1(),
                  gt.lecture5_example4(), gt.midterm_tree()):
            _, plan = gt.backward_induction(t)
            profile = tuple({n["name"]: plan[n["name"]] for n in gt.decision_nodes(t)
                             if n["player"] == p} for p in (0, 1))
            self.assertTrue(gt.is_subgame_perfect(t, profile))


class Minimax(unittest.TestCase):
    def test_toy_tree(self):
        self.assertEqual(gt.minimax(gt.TOY_TREE), 3)
        self.assertEqual(gt.best_move(gt.TOY_TREE), (0, [3, 2]))

    def test_lab_tree(self):
        self.assertEqual(gt.minimax(gt.LAB_TREE), 5)
        self.assertEqual(gt.best_move(gt.LAB_TREE), (0, [5, 2]))
        self.assertEqual(gt.minimax_counted(gt.LAB_TREE)[1]["leaves"], 8)
        self.assertEqual(gt.principal_variation(gt.LAB_TREE), ["A", "A1", "5"])

    def test_practice2_tree(self):
        self.assertEqual(gt.minimax(gt.PRACTICE2_TREE), 7)
        self.assertEqual(gt.best_move(gt.PRACTICE2_TREE), (0, [7, 5]))
        self.assertEqual(gt.principal_variation(gt.PRACTICE2_TREE), ["A", "A1", "7"])
        self.assertEqual(gt.minimax_counted(gt.PRACTICE2_TREE)[1]["leaves"], 8)

    def test_practice2_variation_leaf9_becomes_1(self):
        t = [[[7, 4], [1, 6]], [[5, 2], [3, 5]]]
        self.assertEqual(gt.minimax(t), 6)
        self.assertEqual(gt.best_move(t)[0], 0)

    def test_practice2_reversed(self):
        t = [[[5, 3], [2, 5]], [[6, 9], [4, 7]]]
        self.assertEqual(gt.minimax(t), 7)
        self.assertEqual(gt.alphabeta(t)[1]["leaves"], 8)
        self.assertEqual(gt.reverse_all(gt.PRACTICE2_TREE), t)


class AlphaBeta(unittest.TestCase):
    def test_toy_tree_prunes_leaf_9(self):
        v, s = gt.alphabeta(gt.TOY_TREE)
        self.assertEqual(v, 3)
        self.assertEqual(s["leaves"], 3)
        self.assertEqual(s["pruned"], [9])

    def test_lab_tree(self):
        v, s = gt.alphabeta(gt.LAB_TREE)
        self.assertEqual(v, 5)
        self.assertEqual(s["leaves"], 5)
        self.assertEqual(s["pruned"], [9, 7, 4])
        self.assertEqual(s["cuts"], ["A2", "B"])
        self.assertEqual(s["leaves"] + len(s["pruned"]), 8)
        self.assertTrue(s["trace"])

    def test_practice2_tree(self):
        v, s = gt.alphabeta(gt.PRACTICE2_TREE)
        self.assertEqual(v, 7)
        self.assertEqual(s["leaves"], 5)
        self.assertEqual(s["pruned"], [6, 3, 5])
        self.assertEqual(s["cuts"], ["A2", "B"])

    def test_move_order_changes_pruning_not_value(self):
        v, s = gt.alphabeta(gt.LAB_TREE[::-1])
        self.assertEqual(v, 5)
        self.assertEqual(s["leaves"], 6)
        v, s = gt.alphabeta(gt.reverse_all(gt.LAB_TREE))
        self.assertEqual(v, 5)
        self.assertEqual(s["leaves"], 8)

    def test_agrees_with_minimax_on_random_trees(self):
        import random
        rng = random.Random(1)
        for _ in range(200):
            t = gt.random_tree(4, 3, rng)
            self.assertEqual(gt.minimax(t), gt.alphabeta(t)[0])
            self.assertLessEqual(gt.alphabeta(t)[1]["leaves"], 81)

    def test_random_experiment_matches_lab_value(self):
        # random.seed(0), 1000 trees, depth 4, branching 3, leaves randint(1, 99): the lab reports 45.211
        self.assertAlmostEqual(gt.pruning_experiment(1000, 4, 3, seed=0), 45.211, places=3)


if __name__ == "__main__":
    unittest.main()
