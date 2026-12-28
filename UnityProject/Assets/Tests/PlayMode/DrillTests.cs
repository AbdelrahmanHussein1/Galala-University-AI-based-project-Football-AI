using System.Collections;
using NUnit.Framework;
using Unity.MLAgents.Sensors;
using UnityEngine;
using UnityEngine.TestTools;
using static FootballArena.PitchDimensions;

namespace FootballArena.Tests
{
    /// <summary>Curriculum drills (stages 1 and 2), absent-player masks, and the shaped rewards.</summary>
    public class DrillTests : ArenaTestBase
    {
        DrillController drill;
        SoccerAgent learner;
        TrainingJournal journal;

        [SetUp]
        public void SetUpDrill()
        {
            drill = root.GetComponent<DrillController>();
            learner = m.players[drill.learnerIndex].GetComponent<SoccerAgent>();
            DrillResults.Reset();
        }

        [TearDown]
        public void TearDownJournal()
        {
            if (journal != null) Object.DestroyImmediate(journal.gameObject);
            journal = null;
        }

        void BeginDrill(DrillKind kind, int seed = 5)
        {
            drill.drill = kind;
            m.BeginMatch(seed);
        }

        TrainingJournal MakeJournal()
        {
            var go = new GameObject("Test Journal");
            journal = go.AddComponent<TrainingJournal>();
            journal.recordToDisk = TrainingJournal.RecordMode.Never;
            journal.EnsureSession();
            journal.Register(root.GetComponent<BallContactTracker>());
            return journal;
        }

        float[] Observe(SoccerAgent agent)
        {
            var o = new float[SoccerAgent.ObservationSize];
            agent.BuildObservations(o);
            return o;
        }

        Vector3 Local(Component c) => m.transform.InverseTransformPoint(c.transform.position);

        // ------------------------------------------------------------ setup of each drill

        [Test]
        public void Drills_KeepOnlyTheLearner_AndShowOthersAsAbsent()
        {
            BeginDrill(DrillKind.Approach);
            Assert.AreEqual(DrillKind.Approach, drill.Active);
            for (int i = 0; i < 4; i++)
                Assert.AreEqual(i == drill.learnerIndex, m.players[i].gameObject.activeSelf, m.players[i].name);
            Assert.AreEqual(DrillController.ApproachSeconds, m.matchSeconds);
            Assert.AreEqual(DrillController.ApproachSeconds, m.TimeRemaining, "the drill's clock applies to this very episode");
            Assert.AreEqual(1, m.scoreLimit);

            float[] o = Observe(learner);
            for (int block = 0; block < 3; block++)
                for (int k = 0; k < 5; k++)
                    Assert.AreEqual(0f, o[13 + block * 5 + k], $"absent player {block}, value {k}");

            BeginDrill(DrillKind.Match);
            Assert.IsTrue(m.players[3].gameObject.activeSelf, "a normal match brings everyone back");
            Assert.AreEqual(60f, m.matchSeconds);
            o = Observe(learner);
            for (int block = 0; block < 3; block++) Assert.AreEqual(1f, o[13 + block * 5], $"player {block} present");
        }

        [Test]
        public void Approach_StartsAreLegal_ForOneHundredSeeds()
        {
            for (int seed = 0; seed < 100; seed++)
            {
                BeginDrill(DrillKind.Approach, seed);
                Vector3 p = Local(learner), b = Local(m.ball);
                Assert.That(Mathf.Abs(p.x), Is.LessThanOrEqualTo(HalfWidth - DrillController.WallMargin + 1e-3f), "seed " + seed);
                Assert.That(Mathf.Abs(p.z), Is.LessThanOrEqualTo(HalfLength - DrillController.WallMargin + 1e-3f), "seed " + seed);
                Assert.That(Mathf.Abs(b.x), Is.LessThanOrEqualTo(HalfWidth - DrillController.WallMargin + 1e-3f), "seed " + seed);
                Assert.That(Mathf.Abs(b.z), Is.LessThanOrEqualTo(HalfLength - DrillController.WallMargin + 1e-3f), "seed " + seed);
                Assert.That(new Vector2(b.x - p.x, b.z - p.z).magnitude, Is.GreaterThanOrEqualTo(DrillController.ApproachMinDistance - 1e-3f), "seed " + seed);
            }
        }

        [Test]
        public void Shoot_StartsAreLegal_ForOneHundredSeeds()
        {
            for (int seed = 0; seed < 100; seed++)
            {
                BeginDrill(DrillKind.Shoot, seed);
                Vector3 p = Local(learner), b = Local(m.ball);
                Assert.That(b.z, Is.InRange(2f - 1e-3f, HalfLength - 2.5f + 1e-3f), "ball in the attacking half, seed " + seed);
                Assert.That(Mathf.Abs(b.x), Is.LessThanOrEqualTo(HalfWidth - 1.5f + 1e-3f), "seed " + seed);
                float d = new Vector2(b.x - p.x, b.z - p.z).magnitude;
                Assert.That(d, Is.InRange(2f - 1e-3f, 5f + 1e-3f), "learner 2 to 5 m from the ball, seed " + seed);
                Assert.That(Mathf.Abs(p.x), Is.LessThanOrEqualTo(HalfWidth - DrillController.WallMargin + 1e-3f), "seed " + seed);
                Assert.That(Mathf.Abs(p.z), Is.LessThanOrEqualTo(HalfLength - DrillController.WallMargin + 1e-3f), "seed " + seed);
            }
        }

        [Test]
        public void SameSeed_GivesTheSameDrillStart()
        {
            BeginDrill(DrillKind.Shoot, 42);
            Vector3 p1 = Local(learner), b1 = Local(m.ball);
            BeginDrill(DrillKind.Shoot, 42);
            Assert.That((Local(learner) - p1).magnitude, Is.LessThan(1e-4f));
            Assert.That((Local(m.ball) - b1).magnitude, Is.LessThan(1e-4f));
        }

        // ------------------------------------------------------------ outcomes

        [UnityTest]
        public IEnumerator Approach_ReachingTheBall_EndsTheEpisodeAsASuccess()
        {
            TrainingJournal j = MakeJournal();
            BeginDrill(DrillKind.Approach);
            m.ball.ResetTo(learner.transform.position + learner.transform.forward * 0.8f + Vector3.up * BallRadius);
            yield return WaitFixed(3);

            Assert.AreEqual(MatchEndReason.DrillSuccess, m.EndReason);
            Assert.AreEqual(1, DrillResults.Episodes);
            Assert.AreEqual(1, DrillResults.Successes);
            Assert.IsTrue(j.IsUnlocked("first_positive_reward", Team.Blue));
            StringAssert.Contains("reached the ball", new System.Collections.Generic.List<MilestoneRecord>(j.Milestones).Find(r => r.id == "first_positive_reward").detail);
        }

        [Test]
        public void Approach_RunningOutOfTime_IsAFailure()
        {
            BeginDrill(DrillKind.Approach);
            int ticks = 0;
            while (m.State == MatchState.Playing && ticks < 5000) { m.Tick(0.02f); ticks++; }
            int expected = Mathf.RoundToInt(DrillController.ApproachSeconds / 0.02f);
            Assert.AreEqual(MatchEndReason.TimeLimit, m.EndReason);
            Assert.That(ticks, Is.InRange(expected - 1, expected + 1), "the whole episode, at 50 Hz");
            Assert.AreEqual(1, DrillResults.Episodes);
            Assert.AreEqual(0, DrillResults.Successes);
        }

        [Test]
        public void Shoot_Scoring_IsASuccess_ButNotAMatchWin()
        {
            TrainingJournal j = MakeJournal();
            BeginDrill(DrillKind.Shoot);
            PlaceBall(0f, BallRadius, HalfLength + 0.6f);
            Assert.IsTrue(m.NotifyGoal(Team.Orange));

            Assert.AreEqual(MatchEndReason.ScoreLimit, m.EndReason);
            Assert.AreEqual(1, DrillResults.Successes);
            Assert.IsTrue(j.IsUnlocked("first_goal", Team.Blue));
            Assert.IsFalse(j.IsUnlocked("first_win", Team.Blue), "an open-goal drill is not a match");
        }

        [Test]
        public void Shoot_OwnGoal_IsAFailure()
        {
            BeginDrill(DrillKind.Shoot);
            PlaceBall(0f, BallRadius, -(HalfLength + 0.6f));   // into Blue's own goal
            Assert.IsTrue(m.NotifyGoal(Team.Blue));
            Assert.AreEqual(1, DrillResults.Episodes);
            Assert.AreEqual(0, DrillResults.Successes);
        }

        [Test]
        public void GateRate_CountsOnlySuccessesWithinTheGateTime()
        {
            DrillResults.Reset();
            DrillResults.Episodes = 4;
            DrillResults.SuccessTimes.AddRange(new[] { 3f, 9.9f, 12f });   // the third is too slow for a 10 s gate
            DrillResults.Successes = 3;
            Assert.AreEqual(0.5f, DrillResults.SuccessRateWithin(DrillController.ApproachGateSeconds), 1e-6f);
            Assert.AreEqual(0.75f, DrillResults.SuccessRate, 1e-6f);
        }

        [Test]
        public void Evaluation_UsesHeldOutSeeds_AndClearsResults()
        {
            BeginDrill(DrillKind.Approach);
            DrillResults.Episodes = 7;
            DrillController.BeginEvaluation();
            Assert.AreEqual(DrillController.EvaluationSeedBase, m.Seed);
            Assert.AreEqual(0, DrillResults.Episodes);
            Assert.AreEqual(MatchState.Playing, m.State);
        }

        // ------------------------------------------------------------ shaped rewards

        [Test]
        public void Progress_Potential_RunsFromOwnGoalToTheirs_ForBothTeams()
        {
            BeginDrill(DrillKind.Match);
            var orange = m.players[2].GetComponent<SoccerAgent>();
            PlaceBall(0f, BallRadius, HalfLength);
            Assert.AreEqual(1f, learner.ProgressPotential(), 1e-4f);
            Assert.AreEqual(0f, orange.ProgressPotential(), 1e-4f);
            PlaceBall(0f, BallRadius, 0f);
            Assert.AreEqual(0.5f, learner.ProgressPotential(), 1e-4f);
            Assert.AreEqual(0.5f, orange.ProgressPotential(), 1e-4f);
        }

        [Test]
        public void Progress_Shaping_PaysForMovingTheBallForward_AndNotForTeleports()
        {
            BeginDrill(DrillKind.Match);
            var sensor = new VectorSensor(SoccerAgent.ObservationSize);
            PlaceBall(0f, BallRadius, 0f);
            learner.CollectObservations(sensor);            // baseline after the kickoff: pays nothing
            Assert.AreEqual(0f, learner.GetCumulativeReward(), 1e-6f);

            PlaceBall(0f, BallRadius, 3f);                   // 3 m toward the goal Blue attacks
            sensor.Reset();
            learner.CollectObservations(sensor);
            float expected = 0.02f * (learner.ShapingGamma * (15f / 24f) - 0.5f);
            Assert.AreEqual(expected, learner.GetCumulativeReward(), 1e-5f);

            m.BeginMatch(6);                                 // a kickoff teleports the ball back to the center...
            sensor.Reset();
            learner.CollectObservations(sensor);
            Assert.AreEqual(expected, learner.GetCumulativeReward(), 1e-5f, "...and that move pays nothing");
        }

        [Test]
        public void Progress_Shaping_IsClipped_ForImpossibleJumps()
        {
            BeginDrill(DrillKind.Match);
            var sensor = new VectorSensor(SoccerAgent.ObservationSize);
            PlaceBall(0f, BallRadius, -HalfLength + 1f);
            learner.CollectObservations(sensor);            // baseline near Blue's own goal
            PlaceBall(0f, BallRadius, HalfLength - 1f);     // 22 m in one decision: a glitch, not play
            sensor.Reset();
            learner.CollectObservations(sensor);
            Assert.AreEqual(0.02f * SoccerAgent.ShapingClip, learner.GetCumulativeReward(), 1e-6f);
        }

        [Test]
        public void Approach_Shaping_PaysForGettingCloser()
        {
            BeginDrill(DrillKind.Approach);
            var sensor = new VectorSensor(SoccerAgent.ObservationSize);
            m.ball.ResetTo(learner.transform.position + new Vector3(6f, BallRadius, 0f));
            learner.CollectObservations(sensor);   // baseline: 6 m away
            m.ball.ResetTo(learner.transform.position + new Vector3(4f, BallRadius, 0f));
            sensor.Reset();
            learner.CollectObservations(sensor);   // 4 m away
            float expected = 0.5f * (learner.ShapingGamma * (-4f / 24f) - (-6f / 24f));
            Assert.AreEqual(expected, learner.GetCumulativeReward(), 1e-5f);
            Assert.Greater(learner.GetCumulativeReward(), 0f);
        }

        /// <summary>Regression: with shaping_gamma 0.99, idling far from the ball paid every decision (stage 1, run 1).</summary>
        [Test]
        public void Approach_Shaping_PaysNothingForStandingStill()
        {
            BeginDrill(DrillKind.Approach);
            var sensor = new VectorSensor(SoccerAgent.ObservationSize);
            m.ball.ResetTo(learner.transform.position + new Vector3(10f, BallRadius, 0f));
            learner.CollectObservations(sensor);   // baseline, 10 m away
            for (int i = 0; i < 50; i++)
            {
                sensor.Reset();
                learner.CollectObservations(sensor);   // nothing moves
            }
            Assert.AreEqual(1f, learner.ShapingGamma, "the default shaping is a plain difference");
            Assert.AreEqual(0f, learner.GetCumulativeReward(), 1e-6f);
        }

        [UnityTest]
        public IEnumerator KickingAtNothing_CostsALittle()
        {
            BeginDrill(DrillKind.Match);
            PlaceBall(0f, BallRadius, 0f);
            m.players[0].ResetTo(m.transform.TransformPoint(new Vector3(0f, 0f, -6f)), m.transform.rotation);
            float before = learner.GetCumulativeReward();
            learner.Actuator.SetAction(0f, 0f, 0f, 1f);
            yield return WaitFixed(2);
            Assert.AreEqual(before - 0.01f, learner.GetCumulativeReward(), 1e-6f);
        }

        [Test]
        public void ShotOnTarget_PaysTheShooterOnly()
        {
            BeginDrill(DrillKind.Match);
            var teammate = m.players[1].GetComponent<SoccerAgent>();
            root.GetComponent<BallContactTracker>().EvaluateShot(m.players[0], new Vector3(0f, BallRadius, 6f), new Vector3(0f, 0f, 10f));
            Assert.AreEqual(0.03f, learner.GetCumulativeReward(), 1e-6f);
            Assert.AreEqual(0f, teammate.GetCumulativeReward(), 1e-6f);
        }

        [Test]
        public void ShapingRewards_DoNotUnlockRewardMilestones()
        {
            TrainingJournal j = MakeJournal();
            TrainingJournal.ReportReward(Team.Blue, 0.002f, "shaping", false);
            TrainingJournal.ReportReward(Team.Blue, -0.01f, "missed kick", false);
            Assert.IsFalse(j.IsUnlocked("first_positive_reward", Team.Blue));
            Assert.IsFalse(j.IsUnlocked("first_penalty", Team.Blue));
            Assert.AreEqual(-0.008f, j.Totals.reward[0], 1e-6f, "but they count in the totals");
        }
    }
}
