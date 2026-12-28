"""Lecture 1 / Lab 1: PEAS, agent types, search."""
import unittest

import numpy as np

from training.tactics import agents as ag
from training.tactics import gridworlds as gw
from training.tactics import search


class ReflexAndRules(unittest.TestCase):
    def test_reflex_agent_priority(self):
        self.assertEqual(ag.reflex_agent({"obstacle": True, "dark": True}), "TURN_LEFT")
        self.assertEqual(ag.reflex_agent({"obstacle": False, "dark": True}), "TURN_LIGHT_ON")
        self.assertEqual(ag.reflex_agent({"obstacle": False, "dark": False}), "MOVE_FORWARD")

    def test_study_agent(self):
        self.assertEqual(ag.study_agent(50, 60, 8), "Rest 20 minutes")
        self.assertEqual(ag.study_agent(50, 60, 3), "Solve targeted exercises")
        self.assertEqual(ag.study_agent(50, 10, 3), "Review summary notes")
        self.assertEqual(ag.study_agent(80, 40, 3), "Attempt challenge problems")
        self.assertEqual(ag.study_agent(80, 10, 3), "Quick flashcard revision")

    def test_lab1_ten_step_log(self):
        rules = ag.ReflexAgent(ag.PARKING_RULES, default="STAY")
        log = ag.simulate(rules, ag.parking_percepts(seed=0), steps=10)
        self.assertEqual(len(log), 10)
        self.assertTrue(all({"step", "percept", "action"} <= set(e) for e in log))
        self.assertTrue(all(e["action"] in {"NOTIFY_FULL", "RECOMMEND_OTHER_LOT", "ROUTE_TO_FREE_LOT", "STAY"}
                            for e in log))
        # reflex agents are memoryless: the same percept always gives the same action
        again = ag.simulate(rules, ag.parking_percepts(seed=0), steps=10)
        self.assertEqual([e["action"] for e in log], [e["action"] for e in again])

    def test_reflex_rule_table_obstacle_distance(self):
        agent = ag.ReflexAgent([(lambda p: p["distance_cm"] < 30, "STOP")], "FORWARD")
        self.assertEqual(agent.act({"distance_cm": 29}), "STOP")
        self.assertEqual(agent.act({"distance_cm": 30}), "FORWARD")


class UtilityAgentTests(unittest.TestCase):
    def test_route_c_best_with_lecture_weights(self):
        a = ag.UtilityAgent({"safety": 0.45, "time": 0.35, "energy": 0.20})
        sc = a.scores(ag.ROUTES)
        self.assertAlmostEqual(sc["A"], 68.0)
        self.assertAlmostEqual(sc["B"], 75.9)
        self.assertAlmostEqual(sc["C"], 77.05)
        self.assertEqual(a.choose(ag.ROUTES), "C")

    def test_changing_weights_changes_the_choice(self):
        a = ag.UtilityAgent({"safety": 0.5, "time": 0.3, "energy": 0.2})
        sc = a.scores(ag.ROUTES)
        self.assertAlmostEqual(sc["A"], 67.0)
        self.assertAlmostEqual(sc["B"], 77.4)
        self.assertAlmostEqual(sc["C"], 76.9)
        self.assertEqual(a.choose(ag.ROUTES), "B")


class ModelBasedAndGoalBased(unittest.TestCase):
    def test_model_based_agent_remembers_visited_cells(self):
        env = gw.GridEnv()
        agent = ag.ModelBasedAgent()
        pos = env.start_rc
        agent.reset(pos)
        revisits = 0
        for _ in range(200):
            neighbours = env.neighbours(pos)
            nxt = agent.act({"pos": pos, "neighbours": neighbours})
            was_visited = nxt in agent.visited
            # it only goes back to a known cell when every neighbour is already known
            if was_visited:
                revisits += 1
                self.assertTrue(all(n in agent.visited for n in neighbours))
            pos = nxt
            if pos == env.goal_rc:
                break
        self.assertEqual(pos, env.goal_rc)          # the memory lets it finish the maze
        self.assertIn(env.start_rc, agent.visited)

    def test_bfs_and_astar_find_the_8_step_path(self):
        env = gw.GridEnv()
        succ = search.grid_successors(env)
        goal = lambda rc: rc == env.goal_rc
        path, n_bfs = search.bfs(env.start_rc, goal, succ)
        self.assertEqual(len(path) - 1, 8)
        path2, cost, n_astar = search.a_star(env.start_rc, goal, succ, search.manhattan(env.goal_rc))
        self.assertEqual(cost, 8)
        self.assertEqual(path2[0], env.start_rc)
        self.assertEqual(path2[-1], env.goal_rc)
        self.assertLessEqual(n_astar, n_bfs)
        self.assertTrue(all(rc not in env.walls for rc in path + path2))

    def test_dfs_finds_some_path_not_necessarily_shortest(self):
        env = gw.GridEnv()
        path, _ = search.dfs(env.start_rc, lambda rc: rc == env.goal_rc, search.grid_successors(env))
        self.assertEqual(path[-1], env.goal_rc)
        self.assertGreaterEqual(len(path) - 1, 8)

    def test_unreachable_goal(self):
        env = gw.GridEnv(walls=((3, 0), (3, 1), (3, 2), (3, 3), (3, 4)))
        path, _ = search.bfs(env.start_rc, lambda rc: rc == env.goal_rc, search.grid_successors(env))
        self.assertIsNone(path)

    def test_goal_based_agent_class(self):
        env = gw.GridEnv()
        agent = ag.GoalBasedAgent(search.grid_successors(env), lambda rc: rc == env.goal_rc,
                                  search.manhattan(env.goal_rc))
        self.assertEqual(len(agent.plan(env.start_rc)) - 1, 8)


class LearningAgentTests(unittest.TestCase):
    def test_learning_agent_improves_on_rooms(self):
        env = gw.lecture2_rooms()
        agent = ag.LearningAgent(env.n_states, env.n_actions, alpha=1.0, gamma=0.8, epsilon=0.5, seed=0)
        rng = np.random.default_rng(0)
        for _ in range(500):
            s = env.random_start(rng)
            while not env.is_terminal(s):
                a = agent.act(s, env.valid_actions(s))
                r, s2, done = env.step(s, a)
                agent.learn(s, a, r, s2, env.valid_actions(s2), done)
                s = s2
        self.assertEqual(agent.q.greedy(1, env.valid_actions(1)), 5)
        self.assertEqual(agent.q.greedy(2, env.valid_actions(2)), 3)


class PEASTests(unittest.TestCase):
    def test_peas_content(self):
        self.assertIn("safety", ag.SHUTTLE_PEAS.performance)
        self.assertIn("LiDAR/radar", ag.SHUTTLE_PEAS.sensors)
        self.assertIn("multi-agent", ag.FOOTBALL_PEAS.properties)
        self.assertTrue(all(len(getattr(ag.FOOTBALL_PEAS, f)) for f in
                            ("performance", "environment", "actuators", "sensors")))


if __name__ == "__main__":
    unittest.main()
