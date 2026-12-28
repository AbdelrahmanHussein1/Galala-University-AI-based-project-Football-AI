"""Tactical state, legality masks, executor semantics and the toy football simulation."""
import math
import unittest

import numpy as np

from training.tactics import actions as act
from training.tactics import state as st
from training.tactics.actions import TacticalAction as A
from training.tactics.scripted import ScriptedPolicy
from training.tactics.toy_env import RandomPolicy, ToyFootball, play_episode, OPTION_MAX_TICKS


class MaskRules(unittest.TestCase):
    base = dict(controllable=True, restricted=False, ball_distance=3.0, ball_speed=1.0,
                teammate_present=True, pass_distance=8.0)

    def mask(self, **kw):
        return act.compute_legal_mask(**{**self.base, **kw})

    def test_all_legal_in_the_open(self):
        self.assertTrue(all(self.mask()))

    def test_hold_always_legal(self):
        for kw in (dict(controllable=False), dict(restricted=True), dict(ball_distance=99)):
            self.assertTrue(self.mask(**kw)[A.HOLD])

    def test_kicks_need_reachable_slow_unrestricted_ball(self):
        for kw in (dict(restricted=True), dict(ball_distance=20.0), dict(ball_speed=12.0)):
            m = self.mask(**kw)
            self.assertFalse(m[A.SHOOT] or m[A.DRIBBLE_FORWARD] or m[A.PASS_TO_TEAMMATE], kw)
            self.assertTrue(m[A.SUPPORT] and m[A.DEFEND])

    def test_pass_needs_a_teammate_at_legal_distance(self):
        self.assertFalse(self.mask(pass_distance=2.0)[A.PASS_TO_TEAMMATE])
        self.assertFalse(self.mask(pass_distance=15.0)[A.PASS_TO_TEAMMATE])
        self.assertFalse(self.mask(teammate_present=False)[A.PASS_TO_TEAMMATE])
        self.assertTrue(self.mask(pass_distance=3.0)[A.PASS_TO_TEAMMATE])
        self.assertTrue(self.mask(pass_distance=14.0)[A.PASS_TO_TEAMMATE])
        self.assertTrue(self.mask(pass_distance=2.0)[A.SHOOT])

    def test_no_shot_own_half_is_off_by_default(self):
        self.assertTrue(self.mask(ball_z=-5.0)[A.SHOOT])
        self.assertTrue(self.mask(ball_z=-5.0, no_shot_own_half=False)[A.SHOOT])

    def test_no_shot_own_half_blocks_only_the_shot_before_the_half_line(self):
        m = self.mask(ball_z=-0.1, no_shot_own_half=True)
        self.assertFalse(m[A.SHOOT])
        self.assertTrue(m[A.PASS_TO_TEAMMATE] and m[A.DRIBBLE_FORWARD] and m[A.SUPPORT] and m[A.DEFEND] and m[A.HOLD])
        self.assertTrue(self.mask(ball_z=0.0, no_shot_own_half=True)[A.SHOOT])
        self.assertTrue(self.mask(ball_z=6.0, no_shot_own_half=True)[A.SHOOT])
        self.assertTrue(self.mask(no_shot_own_half=True)[A.SHOOT])          # ball_z unknown: unchanged

    def test_toy_env_uses_the_team_frame_ball(self):
        env = ToyFootball(no_shot_own_half=True)
        env.reset(1)
        for ball_x, ball_z, shoot_team0, shoot_team1 in ((0.0, -3.0, False, True), (0.0, 3.0, True, False)):
            env.ball = [ball_x, ball_z]
            env.ball_vel = [0.0, 0.0]
            env.restricted_team = None
            for i, pl in enumerate(env.players):
                pl.pos = (ball_x, ball_z)
                self.assertEqual(env.legal_mask(i)[A.SHOOT], shoot_team0 if pl.team == 0 else shoot_team1, (ball_z, pl.team))
        env.no_shot_own_half = False
        env.ball = [0.0, -3.0]
        self.assertTrue(env.legal_mask(0)[A.SHOOT])


class StateSchema(unittest.TestCase):
    def setUp(self):
        self.env = ToyFootball()
        self.env.reset(1)

    def test_vector_shape_and_finite(self):
        for i in range(4):
            s = self.env.build_state(i)
            v = s.to_vector()
            self.assertEqual(v.shape, (st.N_FEATURES,))
            self.assertTrue(np.isfinite(v).all())
            self.assertLessEqual(float(np.abs(v).max()), 1.5)
            s.validate()
            self.assertEqual(s.schema_version, st.SCHEMA_VERSION)

    def test_side_mirroring_gives_identical_team_relative_states(self):
        env0, env1 = ToyFootball(), ToyFootball()
        env0.reset(5, kickoff_team=0)
        env1.reset(5, kickoff_team=1)
        for slot in (0, 1):
            a = env0.build_state(slot)          # team 0, kicks off
            b = env1.build_state(2 + slot)      # team 1, kicks off (mirror image)
            self.assertEqual(a.self_pos, b.self_pos)
            self.assertEqual(a.teammate_pos, b.teammate_pos)
            self.assertEqual(a.opponents_pos, b.opponents_pos)
            self.assertEqual(a.ball_pos, b.ball_pos)
            self.assertEqual(a.legal_mask, b.legal_mask)
            np.testing.assert_array_equal(a.to_vector(), b.to_vector())

    def test_absent_entities_are_masked_to_zero(self):
        s = self.env.build_state(0)
        s.teammate_present = False
        s.opponents_present = (False, True)
        v = s.to_vector()
        names = st.TacticalState.FEATURES
        for n in ("mate_x", "mate_z", "opp1_x", "opp1_z"):
            self.assertEqual(v[names.index(n)], 0.0)
        self.assertEqual(v[names.index("mate_present")], 0.0)
        self.assertEqual(v[names.index("opp2_present")], 1.0)

    def test_nan_state_is_rejected(self):
        s = self.env.build_state(0)
        s.ball_pos = (float("nan"), 0.0)
        with self.assertRaises(ValueError):
            s.validate()

    def test_discretiser_covers_96_bins(self):
        self.assertEqual(st.N_BINS, 96)
        seen = set()
        rng = np.random.default_rng(0)
        for seed in range(30):
            env = ToyFootball()
            play_episode(env, [RandomPolicy(), RandomPolicy()], seed)
            for i in range(4):
                idx = st.discretize(env.build_state(i))
                self.assertTrue(0 <= idx < 96)
                seen.add(idx)
        # decoding is the inverse of encoding for every index
        for idx in range(96):
            d = st.describe_bin(idx)
            zone = ("defensive", "middle", "attacking").index(d["zone"])
            poss = st.POSSESSION.index(d["possession"])
            re = ((((zone * 4 + poss) * 2 + d["teammate_open"]) * 2 + (d["pressure"] == "high")) * 2
                  + (d["shot_lane"] == "open"))
            self.assertEqual(re, idx)
        self.assertGreater(len(seen), 4)

    def test_lane_clear_geometry(self):
        self.assertTrue(st.lane_clear((0, 0), (0, 10), [(3.0, 5.0)]))
        self.assertFalse(st.lane_clear((0, 0), (0, 10), [(0.5, 5.0)]))
        self.assertTrue(st.lane_clear((0, 0), (0, 10), [(0.0, 12.0)]))   # beyond the segment end


class Kickoff(unittest.TestCase):
    def test_restart_restriction_blocks_the_other_teams_kicks(self):
        env = ToyFootball()
        env.reset(0, kickoff_team=0)
        self.assertTrue(env.legal_mask(0)[A.SHOOT])        # 2.5 m from the ball
        self.assertFalse(env.legal_mask(1)[A.SHOOT])       # 8.9 m away: out of kick reach
        self.assertTrue(env.legal_mask(1)[A.SUPPORT])
        for i in (2, 3):
            m = env.legal_mask(i)
            self.assertFalse(m[A.SHOOT] or m[A.DRIBBLE_FORWARD] or m[A.PASS_TO_TEAMMATE])
            self.assertTrue(m[A.HOLD])

    def test_first_touch_releases_the_restart(self):
        env = ToyFootball()
        env.reset(0, kickoff_team=0)
        env.begin_option(0, A.DRIBBLE_FORWARD)
        env.begin_option(1, A.HOLD)
        env.begin_option(2, A.HOLD)
        env.begin_option(3, A.HOLD)
        for _ in range(10):
            env.tick()
            if env.restricted_team is None:
                break
        self.assertIsNone(env.restricted_team)

    def test_restricted_players_stay_clear_of_the_ball(self):
        env = ToyFootball()
        env.reset(0, kickoff_team=0)
        env.players[2].pos = [0.0, 1.0]
        env.begin_option(2, A.HOLD)
        env.tick()
        self.assertGreaterEqual(math.dist(env.players[2].pos, env.ball), 3.5 - 1e-6)

    def test_restart_released_after_ten_seconds(self):
        env = ToyFootball(match_seconds=30)
        env.reset(0, kickoff_team=0)
        for _ in range(51):
            for i in range(4):
                if env.needs_decision(i):
                    env.begin_option(i, A.HOLD)
            env.tick()
        self.assertIsNone(env.restricted_team)


class RewardsAndOptions(unittest.TestCase):
    def test_illegal_action_is_recorded_not_silently_credited(self):
        env = ToyFootball()
        env.reset(0, kickoff_team=0)
        self.assertEqual(env.begin_option(2, A.SHOOT), "illegal")     # restricted team
        out = env.tick()
        self.assertEqual(out[2]["result"], "illegal")
        self.assertEqual(env.stats[1].illegal, 1)

    def test_goal_reward_is_discounted_by_ticks_and_interrupts_options(self):
        env = ToyFootball(gamma=0.99)
        env.reset(0, kickoff_team=0)
        env.begin_option(0, A.SUPPORT)
        env.begin_option(2, A.HOLD)
        env.ball, env.ball_vel = [0.0, 10.6], [0.0, 5.0]
        out = {}
        for _ in range(3):
            out.update(env.tick())
            if env.score[0]:
                break
        self.assertEqual(env.score, [1, 0])
        self.assertEqual(out[0]["result"], "interrupted")
        self.assertEqual(out[0]["k"], 2)
        self.assertAlmostEqual(out[0]["R"], 0.99 ** 1 * 1.0, places=6)   # goal on the second tick
        self.assertEqual(env.restart_team, 1)                          # conceding team kicks off
        self.assertEqual(env.ball, [0.0, 0.0])

    def test_conceding_team_gets_minus_one(self):
        env = ToyFootball(gamma=1.0)
        env.reset(0, kickoff_team=1)
        env.begin_option(2, A.SUPPORT)
        env.ball, env.ball_vel = [0.0, 10.6], [0.0, 5.0]
        out = {}
        for _ in range(3):
            out.update(env.tick())
        self.assertAlmostEqual(out[2]["R"], -1.0, places=6)

    def test_options_time_out_after_two_seconds(self):
        env = ToyFootball()
        env.reset(0, kickoff_team=0)
        env.begin_option(1, A.DEFEND)
        env.players[1].pos = [7.0, 11.0]     # far from the defend point
        res = None
        for _ in range(OPTION_MAX_TICKS + 2):
            res = env.tick().get(1)
            if res:
                break
        self.assertEqual((res["result"], res["k"]), ("timeout", OPTION_MAX_TICKS))

    def test_kick_option_ends_on_contact_with_a_moving_ball(self):
        env = ToyFootball()
        env.reset(0, kickoff_team=0)
        env.begin_option(0, A.DRIBBLE_FORWARD)
        res = None
        for _ in range(OPTION_MAX_TICKS):
            res = env.tick().get(0)
            if res:
                break
        self.assertEqual(res["result"], "success")
        self.assertGreater(math.hypot(*env.ball_vel), 1.0)
        self.assertEqual(env.stats[0].kicks, 1)

    def test_pass_completion_credited_once(self):
        completed = attempted = 0
        for seed in range(40):
            env = ToyFootball(gamma=1.0)
            env.reset(seed, kickoff_team=0)
            env.players[0].pos, env.players[1].pos = [0.0, -1.0], [3.0, 6.0]
            env.ball, env.ball_vel = [0.0, -0.4], [0.0, 0.0]
            env.begin_option(0, A.PASS_TO_TEAMMATE)
            env.begin_option(1, A.HOLD)
            env.begin_option(2, A.HOLD)
            env.begin_option(3, A.HOLD)
            for _ in range(20):
                env.tick()
                for i in range(4):
                    if env.needs_decision(i):
                        env.begin_option(i, A.HOLD)
                if env.done:
                    break
            completed += env.stats[0].passes_completed
            attempted += env.stats[0].passes_attempted
            self.assertLessEqual(env.stats[0].passes_completed, env.stats[0].passes_attempted)
        self.assertEqual(attempted, 40)
        self.assertGreater(completed, 10)

    def test_turnover_penalised_once(self):
        env = ToyFootball(gamma=1.0)
        env.reset(0, kickoff_team=0)
        env.restricted_team = None
        env.last_touch_team, env.last_toucher = 0, 0
        env.players[2].pos = [0.0, 3.0]
        env.ball, env.ball_vel = [0.0, 3.0], [0.0, 0.0]
        env.players[2].action = int(A.HOLD)
        env.ball_vel = [0.0, -3.0]
        env.ball = [0.0, 3.4]
        env.tick()
        self.assertEqual(env.stats[0].turnovers, 1)
        self.assertEqual(env.last_touch_team, 1)


class EpisodeInvariants(unittest.TestCase):
    def test_deterministic_given_seed_and_side(self):
        a = play_episode(ToyFootball(), [ScriptedPolicy(), RandomPolicy()], 7, kickoff_team=1)
        b = play_episode(ToyFootball(), [ScriptedPolicy(), RandomPolicy()], 7, kickoff_team=1)
        self.assertEqual(a, b)

    def test_different_seeds_differ(self):
        outcomes = {tuple(play_episode(ToyFootball(), [RandomPolicy(), RandomPolicy()], s)["score"])
                    for s in range(15)}
        self.assertGreater(len(outcomes), 2)

    def test_transitions_are_complete_and_legal(self):
        recs = []
        for seed in range(25):
            res = play_episode(ToyFootball(), [RandomPolicy(), ScriptedPolicy()], seed,
                               kickoff_team=seed % 2, learners=(0,), on_transition=recs.append)
            self.assertEqual(res["stats"][0]["illegal"] + res["stats"][1]["illegal"], 0)
            self.assertTrue(res["terminated"] or res["truncated"])
            self.assertFalse(res["terminated"] and res["truncated"])
            if res["terminated"]:
                self.assertEqual(max(res["score"]), 3)
        self.assertGreater(len(recs), 500)
        for r in recs:
            self.assertTrue(r["mask"][r["a"]], "learner chose an illegal action")
            self.assertTrue(r["mask"][A.HOLD] and r["mask2"][A.HOLD])
            self.assertGreaterEqual(r["k"], 1)
            self.assertLessEqual(r["k"], OPTION_MAX_TICKS)
            self.assertIn(r["result"], {"success", "timeout", "interrupted"})
            self.assertTrue(np.isfinite(r["R"]))
            r["s"].validate()
            r["s2"].validate()
            self.assertEqual(r["s"].schema_version, r["s2"].schema_version)
        self.assertTrue(any(r["terminated"] or r["truncated"] for r in recs))
        self.assertTrue(any(r["R"] != 0 for r in recs))

    def test_every_option_chain_covers_the_match(self):
        """Each player's transitions tile time: sum of k equals the match length."""
        per = {}
        env = ToyFootball()
        res = play_episode(env, [RandomPolicy(), RandomPolicy()], 3, learners=(0, 1),
                           on_transition=lambda r: per.setdefault((r["team"], r["player"]), []).append(r["k"]))
        for key, ks in per.items():
            self.assertEqual(sum(ks), res["ticks"], key)

    def test_score_difference_matches_goal_stats(self):
        res = play_episode(ToyFootball(), [RandomPolicy(), RandomPolicy()], 11)
        self.assertEqual(res["score"], [res["stats"][0]["goals"], res["stats"][1]["goals"]])

    def test_ball_stays_on_the_pitch(self):
        env = ToyFootball()
        env.reset(2)
        for _ in range(150):
            for i in range(4):
                if env.needs_decision(i):
                    env.begin_option(i, int(np.random.default_rng(i).integers(0, 6)) if env.legal_mask(i)[0] else 5)
            env.tick()
            self.assertLessEqual(abs(env.ball[0]), st.HALF_WIDTH + 1e-9)
            self.assertLessEqual(abs(env.ball[1]), st.HALF_LENGTH + 1e-9)
            if env.done:
                break

    def test_scripted_beats_random_over_many_matches(self):
        wins = losses = 0
        for seed in range(60):
            r = play_episode(ToyFootball(), [ScriptedPolicy(), RandomPolicy()], seed, kickoff_team=seed % 2)
            d = r["score"][0] - r["score"][1]
            wins += d > 0
            losses += d < 0
        self.assertGreater(wins, losses)


if __name__ == "__main__":
    unittest.main()
