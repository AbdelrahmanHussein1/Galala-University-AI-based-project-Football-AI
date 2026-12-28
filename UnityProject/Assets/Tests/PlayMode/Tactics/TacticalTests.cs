using System;
using System.Collections.Generic;
using System.IO;
using FootballArena.Tactics;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    [Serializable] class FxRow { public float[] ball, ballVel, self, selfVel, mate, opp0, opp1; public int possession, bin, action; public bool restricted, matePresent, tie, maskedTie; public bool[] mask; }
    [Serializable] class FxFile { public string schema_version; public FxRow[] rows; }

    class FixedPolicy : ITacticalPolicy
    {
        public int action; public int calls;
        public int Choose(TacticalState s, bool[] mask) { calls++; return action; }
    }

    class ThrowingPolicy : ITacticalPolicy { public int Choose(TacticalState s, bool[] mask) => throw new InvalidOperationException("boom"); }

    /// <summary>The tactical layer: exact agreement with the Python discretiser/mask/table (fixtures), option semantics, restart rule and fallbacks.</summary>
    public class TacticalTests
    {
        static string Dir => Path.Combine(Application.streamingAssetsPath, "Tactics");

        // the parity fixtures and the trained network know a 24 x 16 m pitch: there the team-frame scaling (TacticalState.ToTeamFrame) is the identity
        [SetUp] public void PitchOf24x16() => HumanoidPitch.Set(24f, 16f);
        [TearDown] public void PitchBack() => HumanoidPitch.Set(HumanoidPitch.DefaultLength, HumanoidPitch.DefaultWidth);
        static Vector2 V(float[] a) => new Vector2(a[0], a[1]);

        static TacticalState FromRow(FxRow r) => new TacticalState
        {
            ball = V(r.ball), ballVel = V(r.ballVel), self = V(r.self), selfVel = V(r.selfVel), mate = V(r.mate),
            opp0 = V(r.opp0), opp1 = V(r.opp1), possession = r.possession, restricted = r.restricted, matePresent = r.matePresent
        };

        // ---- parity with Python ----

        [Test]
        public void Fixtures_BinMaskAndAction_MatchPythonExactly()
        {
            var fx = JsonUtility.FromJson<FxFile>(File.ReadAllText(Path.Combine(Dir, "fixtures.json")));
            var policy = QTablePolicy.Load(Path.Combine(Dir, "q_table.json"));
            Assert.AreEqual(TacticalState.SchemaVersion, fx.schema_version);
            Assert.GreaterOrEqual(fx.rows.Length, 100);
            var bins = new HashSet<int>();
            foreach (FxRow r in fx.rows)
            {
                TacticalState s = FromRow(r);
                Assert.AreEqual(r.bin, s.Discretize(), "bin");
                CollectionAssert.AreEqual(r.mask, s.LegalMask(), "mask");
                Assert.AreEqual(r.action, policy.Choose(s, s.LegalMask()), "greedy action");
                bins.Add(r.bin);
            }
            Assert.Greater(bins.Count, 8, "fixtures should cover many bins");
        }

        [Test]
        public void Discretize_StaysInRange_AndHoldIsAlwaysLegal()
        {
            var rng = new System.Random(1);
            Func<Vector2> pt = () => new Vector2((float)(rng.NextDouble() * 16 - 8), (float)(rng.NextDouble() * 24 - 12));
            for (int i = 0; i < 2000; i++)
            {
                var s = new TacticalState { matePresent = true, ball = pt(), self = pt(), mate = pt(), opp0 = pt(), opp1 = pt(), possession = rng.Next(4), restricted = rng.Next(2) == 0, ballVel = pt() };
                int b = s.Discretize();
                Assert.That(b, Is.InRange(0, TacticalState.BinCount - 1));
                Assert.IsTrue(s.LegalMask()[(int)TacticalAction.Hold]);
            }
        }

        [Test]
        public void Mask_NoShotOwnHalf_BlocksOnlyTheShotBeforeTheHalfLine_AndIsOffByDefault()
        {
            Assert.IsFalse(TacticalState.NoShotOwnHalf, "off by default: the parity fixtures stay valid");
            var s = new TacticalState { matePresent = true, ball = new Vector2(0, -2), self = new Vector2(0, -3), mate = new Vector2(0, 5), opp0 = new Vector2(5, 5), opp1 = new Vector2(-5, 5) };
            bool previous = TacticalState.NoShotOwnHalf;
            try
            {
                Assert.IsTrue(s.LegalMask()[(int)TacticalAction.Shoot], "flag off: a shot from the own half is legal");
                TacticalState.NoShotOwnHalf = true;
                bool[] own = s.LegalMask();
                Assert.IsFalse(own[(int)TacticalAction.Shoot], "own half: no shot");
                Assert.IsTrue(own[(int)TacticalAction.Pass] && own[(int)TacticalAction.Dribble] && own[(int)TacticalAction.Hold]);
                s.ball = new Vector2(0, 0);
                Assert.IsTrue(s.LegalMask()[(int)TacticalAction.Shoot], "on the half line: a shot is legal");
                s.ball = new Vector2(0, 4);
                Assert.IsTrue(s.LegalMask()[(int)TacticalAction.Shoot], "the opponents' half: a shot is legal");
            }
            finally { TacticalState.NoShotOwnHalf = previous; }
        }

        [Test]
        public void Mask_RestrictedFarAndFastBallsBlockKicks_AndPassNeedsRange()
        {
            var s = new TacticalState { matePresent = true, ball = new Vector2(0, 0), self = new Vector2(0, -2), mate = new Vector2(0, 8), opp0 = new Vector2(5, 5), opp1 = new Vector2(-5, 5) };
            Assert.IsTrue(s.LegalMask()[(int)TacticalAction.Shoot]);
            Assert.IsTrue(s.LegalMask()[(int)TacticalAction.Pass]);          // 10 m
            s.mate = new Vector2(0, -1);
            Assert.IsFalse(s.LegalMask()[(int)TacticalAction.Pass]);         // 1 m: too short
            s.mate = new Vector2(0, 8); s.restricted = true;
            Assert.IsFalse(s.LegalMask()[(int)TacticalAction.Shoot]);
            s.restricted = false; s.ballVel = new Vector2(0, 9);
            Assert.IsFalse(s.LegalMask()[(int)TacticalAction.Shoot]);
            s.ballVel = Vector2.zero; s.ball = new Vector2(0, 8);
            Assert.IsFalse(s.LegalMask()[(int)TacticalAction.Dribble]);       // 10 m from the ball
        }

        [Test]
        public void TeamFrame_MirrorsOrange()
        {
            Assert.AreEqual(new Vector2(1, 2), TacticalState.ToTeamFrame(new Vector3(1, 0, 2), Team.Blue));
            Assert.AreEqual(new Vector2(-1, -2), TacticalState.ToTeamFrame(new Vector3(1, 0, 2), Team.Orange));
        }

        [Test]
        public void TeamFrame_ScalesTheHumanoidPitchIntoThe24x16Frame()
        {
            HumanoidPitch.Set(30f, 20f);
            Assert.AreEqual(new Vector2(8f, 12f), TacticalState.ToTeamFrame(new Vector3(10f, 0f, 15f), Team.Blue));   // the far corner
            Assert.AreEqual(new Vector2(-4f, -6f), TacticalState.ToTeamFrame(new Vector3(5f, 0f, 7.5f), Team.Orange));
        }

        [Test]
        public void Load_RejectsASchemaMismatchAndMissingFile()
        {
            string tmp = Path.Combine(Path.GetTempPath(), "bad_q.json");
            File.WriteAllText(tmp, "{\"schema_version\":\"tactics-state-v0\",\"n_states\":96,\"n_actions\":6,\"q\":[]}");
            Assert.Throws<InvalidDataException>(() => QTablePolicy.Load(tmp));
            Assert.Throws<FileNotFoundException>(() => QTablePolicy.Load(Path.Combine(Dir, "missing.json")));
            File.Delete(tmp);
        }

        [Test]
        public void QTable_TiesKeepTheLowestLegalIndex()
        {
            var policy = new QTablePolicy(new float[TacticalState.BinCount * TacticalState.ActionCount]);
            var mask = new[] { false, true, true, true, true, true };
            Assert.AreEqual(1, policy.Choose(new TacticalState(), mask));
        }

        // ---- the brain ----

        static (TacticalBrain brain, StubPlayer a, StubPlayer b, StubPlayer o, StubPlayer o2, List<IFootballPlayer> all) Setup(ITacticalPolicy policy)
        {
            var scripted = new ScriptedFootballBrain();
            var a = new StubPlayer(Team.Blue, new Vector3(0, 0, -1f), "a") { KickPossible = true };
            var b = new StubPlayer(Team.Blue, new Vector3(3, 0, 4), "b") { KickPossible = true };
            var o = new StubPlayer(Team.Orange, new Vector3(-3, 0, 6), "o");
            var o2 = new StubPlayer(Team.Orange, new Vector3(3, 0, 9), "o2");
            return (new TacticalBrain(policy, scripted), a, b, o, o2, new List<IFootballPlayer> { a, b, o, o2 });
        }

        [Test]
        public void Shoot_CommandsAKickAtTheGoal_AndPassesTargetTheTeammate()
        {
            var fixedPolicy = new FixedPolicy { action = (int)TacticalAction.Shoot };
            var t = Setup(fixedPolicy);
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            Assert.AreEqual("Kick", t.a.Last);
            Assert.Greater(t.a.KickTarget.z, 11f);
            Assert.IsFalse(t.a.KickWasPass);

            fixedPolicy.action = (int)TacticalAction.Pass;
            var u = Setup(fixedPolicy);
            u.brain.Think(Team.Blue, u.all, Vector3.zero, Vector3.zero, false);
            Assert.AreEqual("Kick", u.a.Last);
            Assert.IsTrue(u.a.KickWasPass);
            Assert.Less(Vector3.Distance(u.a.KickTarget, u.b.Position), 1f);
        }

        [Test]
        public void SupportDefendAndHold_MoveOrStand()
        {
            var p = new FixedPolicy { action = (int)TacticalAction.Hold };
            var t = Setup(p);
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            Assert.AreEqual("Stand", t.a.Last);
            p.action = (int)TacticalAction.Support;
            var u = Setup(p);
            u.a.Position = new Vector3(0, 0, -6f);
            u.brain.Think(Team.Blue, u.all, Vector3.zero, Vector3.zero, false);
            Assert.AreEqual("Walk", u.a.Last);
            p.action = (int)TacticalAction.Defend;
            var d = Setup(p);
            d.a.Position = new Vector3(0, 0, 4f);
            d.brain.Think(Team.Blue, d.all, Vector3.zero, Vector3.zero, false);
            Assert.AreEqual("Walk", d.a.Last);
        }

        [Test]
        public void IllegalOrThrowingPolicy_FallsBackToScripted_AndIsCounted()
        {
            var t = Setup(new FixedPolicy { action = 99 });
            Assert.IsFalse(t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false));
            Assert.AreEqual(1, t.brain.Fallbacks);
            Assert.AreEqual(1, t.brain.IllegalChoices);
            Assert.AreNotEqual("", t.a.Last, "the scripted brain still commanded the player");

            LogAssert.ignoreFailingMessages = true;
            var u = Setup(new ThrowingPolicy());
            Assert.IsFalse(u.brain.Think(Team.Blue, u.all, Vector3.zero, Vector3.zero, false));
            Assert.AreEqual(1, u.brain.Fallbacks);
            LogAssert.ignoreFailingMessages = false;
        }

        [Test]
        public void ChoosingAnIllegalKick_DuringTheOpponentsRestart_FallsBack()
        {
            var t = Setup(new FixedPolicy { action = (int)TacticalAction.Shoot });
            LogAssert.ignoreFailingMessages = true;
            Assert.IsFalse(t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, true));    // keepAway: kicks illegal
            LogAssert.ignoreFailingMessages = false;
            Assert.AreEqual(1, t.brain.IllegalChoices);
        }

        [Test]
        public void AnOptionIsHeldUntilItEnds_ThenThePolicyIsAskedAgain()
        {
            var p = new FixedPolicy { action = (int)TacticalAction.Support };
            var t = Setup(p);
            t.a.Position = new Vector3(0, 0, -8f);
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            int first = p.calls;
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            Assert.AreEqual(first, p.calls - 0, "the option is still running; no new decision for the walker (the teammate may decide)");
            Assert.AreEqual(1, t.brain.ActionCounts[(int)TacticalAction.Support] > 0 ? 1 : 0);
        }

        [Test]
        public void DownAndBusyPlayers_AreNotCommanded()
        {
            var p = new FixedPolicy { action = (int)TacticalAction.Hold };
            var t = Setup(p);
            t.a.Down = true; t.b.Busy = true;
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            Assert.AreEqual(0, p.calls);
            Assert.AreEqual("", t.a.Last);
        }

        // ---- DQN parity (plan gate: 1e-4) ----

        [Serializable] class DqRow { public float[] ball, ballVel, self, selfVel, mate, opp0, opp1, features, q; public int possession, action; public bool restricted, matePresent; public float timeRemaining, scoreDiff; public bool[] mask; }
        [Serializable] class DqFile { public string schema_version; public float tolerance; public DqRow[] rows; }

        [Test]
        public void Dqn_FeaturesQValuesAndActions_MatchPython()
        {
            var fx = JsonUtility.FromJson<DqFile>(File.ReadAllText(Path.Combine(Dir, "dqn_fixtures.json")));
            var policy = DqnPolicy.Load(Path.Combine(Dir, "dqn_net.json"));
            Assert.AreEqual(1e-4f, fx.tolerance);
            Assert.GreaterOrEqual(fx.rows.Length, 100);
            foreach (DqRow r in fx.rows)
            {
                var s = new TacticalState
                {
                    ball = V(r.ball), ballVel = V(r.ballVel), self = V(r.self), selfVel = V(r.selfVel), mate = V(r.mate), opp0 = V(r.opp0), opp1 = V(r.opp1),
                    possession = r.possession, restricted = r.restricted, matePresent = r.matePresent, timeRemaining = r.timeRemaining, scoreDiff = r.scoreDiff
                };
                float[] x = s.ToVector();
                Assert.AreEqual(33, x.Length);
                for (int i = 0; i < 33; i++) Assert.AreEqual(r.features[i], x[i], 1e-4f, $"feature {i}");
                float[] q = policy.Q(x);
                for (int a = 0; a < 6; a++) Assert.AreEqual(r.q[a], q[a], 1e-4f * Mathf.Max(1f, Mathf.Abs(r.q[a])), $"q[{a}]");
                CollectionAssert.AreEqual(r.mask, s.LegalMask());
                Assert.AreEqual(r.action, policy.Choose(s, s.LegalMask()));
            }
        }

        [Test]
        public void Dqn_LoadRejectsBadFiles()
        {
            string tmp = Path.Combine(Path.GetTempPath(), "bad_dqn.json");
            File.WriteAllText(tmp, "{\"schema_version\":\"tactics-state-v0\",\"n_features\":33,\"n_actions\":6,\"layers\":[]}");
            Assert.Throws<InvalidDataException>(() => DqnPolicy.Load(tmp));
            Assert.Throws<FileNotFoundException>(() => DqnPolicy.Load(Path.Combine(Dir, "missing_dqn.json")));
            File.Delete(tmp);
        }

        // ---- learning from the real match: recorded transitions and exploration ----

        [Test]
        public void Recorder_EmitsTheDiscountedGoalRewardAndATerminalOnReset()
        {
            var p = new FixedPolicy { action = (int)TacticalAction.Hold };           // a Hold lasts one tick, so every Think is a new decision
            var t = Setup(p);
            t.brain.Record = true;
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);       // decisions open the first options
            Assert.AreEqual(0, t.brain.TransitionCount);
            t.brain.ScoreDiff = 1f;                                                    // a goal for this team during the next tick
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            Assert.Greater(t.brain.TransitionCount, 0);
            t.brain.Reset();                                                           // the restart ends the open options as terminal
            string path = Path.Combine(Path.GetTempPath(), "tactical_transitions_test.jsonl");
            if (File.Exists(path)) File.Delete(path);
            int n = t.brain.Dump(path);
            Assert.AreEqual(n, File.ReadAllLines(path).Length);
            Assert.AreEqual(0, t.brain.TransitionCount, "dumped transitions are forgotten");
            string[] lines = File.ReadAllLines(path);
            Assert.IsTrue(lines[0].Contains("\"R\":1") && lines[0].Contains("\"k\":1") && lines[0].Contains("\"d\":0"), lines[0]);
            Assert.IsTrue(lines[lines.Length - 1].Contains("\"d\":1"), "the last transitions end at the reset");
            Assert.AreEqual(33, JsonUtility.FromJson<TransitionLine>(lines[0]).s.Length);
            File.Delete(path);
        }

        [Serializable] class TransitionLine { public float[] s, s2; public int[] m, m2; public int a, k, d; public float R; }

        [Test]
        public void Recorder_DiscountsLaterRewardsByGammaPerTick()
        {
            var p = new FixedPolicy { action = (int)TacticalAction.Support };
            var t = Setup(p);
            t.a.Position = new Vector3(0, 0, -9f); t.b.Position = new Vector3(40, 0, 40);   // a long walk: the option keeps running
            t.brain.Record = true;
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            t.brain.ScoreDiff = 1f;                                                    // reward tick 0 was the second Think (no goal); the goal comes at tick index 1
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            t.brain.Reset();
            string path = Path.Combine(Path.GetTempPath(), "tactical_transitions_gamma.jsonl");
            if (File.Exists(path)) File.Delete(path);
            t.brain.Dump(path);
            bool found = false;
            foreach (string line in File.ReadAllLines(path))
            {
                TransitionLine tl = JsonUtility.FromJson<TransitionLine>(line);
                if (tl.R > 0.9f) { found = true; Assert.AreEqual(Mathf.Pow(0.99f, 1), tl.R, 1e-4f); }   // gamma^option_tick, as in the Python simulator
            }
            File.Delete(path);
            Assert.IsTrue(found, "one option carries the discounted goal reward");
        }

        [Test]
        public void Epsilon_ExploresOnlyLegalActions_AndZeroEpsilonFollowsThePolicy()
        {
            var p = new FixedPolicy { action = (int)TacticalAction.Hold };
            var t = Setup(p);
            t.brain.Epsilon = 1f;
            var seen = new HashSet<int>();
            for (int i = 0; i < 200; i++)
            {
                t.brain.Reset();
                t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            }
            for (int a = 0; a < 6; a++) if (t.brain.ActionCounts[a] > 0) seen.Add(a);
            Assert.Greater(seen.Count, 3, "exploration tries many actions");
            Assert.AreEqual(0, t.brain.IllegalChoices);
            Assert.AreEqual(0, t.brain.Fallbacks);
            var t2 = Setup(new FixedPolicy { action = (int)TacticalAction.Hold });
            for (int i = 0; i < 20; i++) { t2.brain.Reset(); t2.brain.Think(Team.Blue, t2.all, Vector3.zero, Vector3.zero, false); }
            Assert.AreEqual(t2.brain.Decisions, t2.brain.ActionCounts[(int)TacticalAction.Hold]);
        }

        // ---- ties: one rule, lowest legal index (Python QTablePolicy default) ----

        [Test]
        public void TieFixtures_PlainAndMaskedTies_MatchPythonExactly()
        {
            var fx = JsonUtility.FromJson<FxFile>(File.ReadAllText(Path.Combine(Dir, "tie_fixtures.json")));
            var policy = QTablePolicy.Load(Path.Combine(Dir, "tie_q_table.json"));
            int ties = 0, masked = 0;
            foreach (FxRow r in fx.rows)
            {
                TacticalState s = FromRow(r);
                Assert.AreEqual(r.bin, s.Discretize());
                CollectionAssert.AreEqual(r.mask, s.LegalMask());
                Assert.AreEqual(r.action, policy.Choose(s, s.LegalMask()), $"tie={r.tie} maskedTie={r.maskedTie}");
                if (r.tie) ties++;
                if (r.maskedTie) masked++;
            }
            Assert.GreaterOrEqual(ties, 50);
            Assert.GreaterOrEqual(masked, 20);
        }

        // ---- review fixes: absent teammate, ongoing options rechecked each tick ----

        [Test]
        public void NoTeammate_IsNeverOpen_AndPassIsIllegal_LikePython()
        {
            var me = new StubPlayer(Team.Blue, new Vector3(0, 0, -1f)) { KickPossible = true };
            var o = new StubPlayer(Team.Orange, new Vector3(5, 0, 9));
            TacticalState s = TacticalState.Build(me, null, o, null, Vector3.zero, Vector3.zero, false, me);
            Assert.IsFalse(s.matePresent);
            Assert.IsFalse(s.LegalMask()[(int)TacticalAction.Pass]);
            var withMate = s; withMate.matePresent = true; withMate.mate = new Vector2(0, 5);
            Assert.AreNotEqual(withMate.Discretize(), s.Discretize(), "an absent teammate must not look 'open'");
        }

        class Sequence : ITacticalPolicy
        {
            public int[] picks; public int calls;
            public int Choose(TacticalState s, bool[] mask) => picks[Math.Min(calls++, picks.Length - 1)];
        }

        [Test]
        public void KickOption_EndsWhenTheOpponentsRestartStarts_AndThePolicyIsAskedAgain()
        {
            var seq = new Sequence { picks = new[] { (int)TacticalAction.Shoot, (int)TacticalAction.Hold } };
            var t = Setup(seq);
            t.a.KickPossible = false;                                   // still walking to the ball: the option stays open
            t.b.Position = new Vector3(40, 0, 40);                       // the teammate far away decides nothing useful
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            Assert.AreEqual("Walk", t.a.Last);
            int before = seq.calls;
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, true);   // the other team restarts: kicks illegal now
            Assert.Greater(seq.calls, before, "an illegal ongoing option must be re-decided, not continued");
            Assert.AreEqual("Stand", t.a.Last, "Hold was chosen instead of continuing to the kick");
            Assert.AreEqual(0, t.brain.IllegalChoices);
            Assert.AreEqual(0, t.a.Kicks, "no kick commanded during the restriction");
        }

        [Test]
        public void KickOption_EndsWhenTheBallMovesOutOfReach()
        {
            var seq = new Sequence { picks = new[] { (int)TacticalAction.Dribble, (int)TacticalAction.Hold } };
            var t = Setup(seq);
            t.a.KickPossible = false;
            t.b.Position = new Vector3(40, 0, 40);
            t.brain.Think(Team.Blue, t.all, Vector3.zero, Vector3.zero, false);
            int before = seq.calls;
            t.brain.Think(Team.Blue, t.all, new Vector3(0, 0, 30f), Vector3.zero, false);   // ball now 31 m away
            Assert.Greater(seq.calls, before);
        }

        [Test]
        public void TacticalBrain_ReDecidesEveryTick_IsOffByDefault()
        {
            Assert.IsFalse(TacticalBrain.ReDecideEveryTick, "the option layer holds an option up to MaxOptionSeconds unless this opt-in is set");
        }

        [Test]
        public void ScriptedTacticalPolicy_PassesWithAClearLane_DribblesWithout_ShootsNearGoal_AndTheSupporterFollowsOwnership()
        {
            var policy = new ScriptedTacticalPolicy();
            bool[] all = { true, true, true, true, true, true };
            var s = new TacticalState { ball = new Vector2(0f, -4f), self = new Vector2(0f, -5f), mate = new Vector2(0f, 3f), opp0 = new Vector2(8f, 0f), opp1 = new Vector2(-8f, 0f), matePresent = true };
            Assert.AreEqual((int)TacticalAction.Pass, policy.Choose(s, all), "far from goal, a teammate 7 m nearer it with a clear lane: pass");
            s.opp0 = new Vector2(0f, -0.5f);
            Assert.AreEqual((int)TacticalAction.Dribble, policy.Choose(s, all), "an opponent on the lane: carry the ball");
            s.ball = new Vector2(0f, 8f); s.self = new Vector2(0f, 7f); s.mate = new Vector2(0f, 2f);
            Assert.AreEqual((int)TacticalAction.Shoot, policy.Choose(s, all), "inside the shot range: shoot");
            s.self = new Vector2(0f, -8f); s.mate = new Vector2(0f, 2f); s.opp0 = new Vector2(1f, 7.2f);
            Assert.AreEqual((int)TacticalAction.Defend, policy.Choose(s, all), "the supporter defends when an opponent is clearly nearer the ball");
            s.opp0 = new Vector2(8f, -8f); s.opp1 = new Vector2(-8f, -8f);
            Assert.AreEqual((int)TacticalAction.Support, policy.Choose(s, all), "otherwise it supports");
        }
    }
}
