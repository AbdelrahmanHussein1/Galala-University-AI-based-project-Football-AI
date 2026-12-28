using System.Collections;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;
using static FootballArena.PitchDimensions;

namespace FootballArena.Tests
{
    /// <summary>Stage 0 gate: deterministic rule and reset checks on the Arena prefab.</summary>
    public class MatchRulesTests : ArenaTestBase
    {

        /// <summary>Every kickoff rule from docs/RULES.md. immediate = checked before any physics step.</summary>
        void AssertLegalKickoff(bool immediate)
        {
            for (int i = 0; i < 4; i++)
            {
                PlayerBody p = m.players[i];
                Vector3 a = Local(p.transform);
                float side = p.team == Team.Blue ? -1f : 1f;

                Assert.That(a.z * side, Is.GreaterThanOrEqualTo(CenterCircleRadius + PlayerRadius), $"{p.name} not in own half outside the center circle");
                Assert.That(Mathf.Abs(a.x), Is.LessThanOrEqualTo(HalfWidth - PlayerRadius), $"{p.name} inside a side wall");
                Assert.That(Mathf.Abs(a.z), Is.LessThanOrEqualTo(HalfLength - GoalAreaDepth), $"{p.name} inside the goal area");

                for (int j = 0; j < i; j++)
                {
                    Vector3 b = Local(m.players[j].transform);
                    float d = Vector2.Distance(new Vector2(a.x, a.z), new Vector2(b.x, b.z));
                    Assert.That(d, Is.GreaterThanOrEqualTo(2f * PlayerRadius), $"{p.name} overlaps {m.players[j].name}");
                }

                Vector3 forward = m.transform.InverseTransformDirection(p.transform.forward);
                Assert.That(forward.z * -side, Is.GreaterThan(0.99f), $"{p.name} not facing the goal it attacks");
                if (immediate) Assert.That(p.Body.linearVelocity.sqrMagnitude, Is.EqualTo(0f).Within(1e-6f), $"{p.name} moving at kickoff");
            }

            Vector3 ball = Local(m.ball.transform);
            Assert.That(ball.x, Is.EqualTo(0f).Within(0.05f), "ball off center (x)");
            Assert.That(ball.z, Is.EqualTo(0f).Within(0.05f), "ball off center (z)");
            if (immediate)
            {
                Assert.That(ball.y, Is.EqualTo(BallRadius).Within(0.001f));
                Assert.That(m.ball.Body.linearVelocity.sqrMagnitude, Is.EqualTo(0f).Within(1e-6f), "ball moving at kickoff");
            }
        }

        Vector3[] PlayerPositions()
        {
            var result = new Vector3[4];
            for (int i = 0; i < 4; i++) result[i] = Local(m.players[i].transform);
            return result;
        }

        // ------------------------------------------------------------ kickoff

        [Test]
        public void Kickoff_IsLegal_ForOneHundredSeeds()
        {
            for (int seed = 0; seed < 100; seed++)
            {
                m.BeginMatch(seed);
                AssertLegalKickoff(true);
                Assert.AreEqual(1, m.KickoffCount, "seed " + seed);
                Assert.AreEqual(MatchState.Playing, m.State);
                Assert.AreEqual(seed % 2 == 0 ? Team.Blue : Team.Orange, m.KickingTeam, "seed " + seed);
            }
        }

        [Test]
        public void SameSeed_GivesTheSameKickoff()
        {
            foreach (int seed in new[] { 0, 7, 42, 1234 })
            {
                m.BeginMatch(seed);
                Vector3[] first = PlayerPositions();
                m.BeginMatch(seed);
                Vector3[] second = PlayerPositions();
                for (int i = 0; i < 4; i++)
                    Assert.That((first[i] - second[i]).magnitude, Is.LessThan(1e-4f), $"seed {seed}, player {i}");
            }
        }

        [Test]
        public void DifferentSeeds_GiveDifferentKickoffs()
        {
            m.BeginMatch(1);
            Vector3[] a = PlayerPositions();
            m.BeginMatch(2);
            Vector3[] b = PlayerPositions();
            bool anyDifferent = false;
            for (int i = 0; i < 4; i++) anyDifferent |= (a[i] - b[i]).magnitude > 0.01f;
            Assert.IsTrue(anyDifferent);
        }

        // ------------------------------------------------------------ goals

        [UnityTest]
        public IEnumerator Goal_InPlusZ_CountsOnce_ForBlue()
        {
            m.BeginMatch(2);
            PlaceBall(0f, BallRadius, HalfLength + 0.6f);   // fully behind the line, inside the pocket
            yield return WaitFixed(10);

            Assert.AreEqual(1, m.BlueScore);
            Assert.AreEqual(0, m.OrangeScore);
            Assert.AreEqual(Team.Orange, m.KickingTeam, "the conceding team kicks off");
            Assert.AreEqual(2, m.KickoffCount);
            Assert.AreEqual(MatchState.Playing, m.State);
            AssertLegalKickoff(false);
        }

        [UnityTest]
        public IEnumerator Goal_InMinusZ_CountsOnce_ForOrange()
        {
            m.BeginMatch(2);
            PlaceBall(0f, BallRadius, -(HalfLength + 0.6f));
            yield return WaitFixed(10);

            Assert.AreEqual(0, m.BlueScore);
            Assert.AreEqual(1, m.OrangeScore);
            Assert.AreEqual(Team.Blue, m.KickingTeam);
        }

        [UnityTest]
        public IEnumerator Ball_HalfOverTheLine_IsNotAGoal()
        {
            m.BeginMatch(2);
            PlaceBall(0f, BallRadius, HalfLength + 0.1f);   // center just past the line, ball still partly in play
            yield return WaitFixed(10);

            Assert.AreEqual(0, m.BlueScore);
            Assert.AreEqual(1, m.KickoffCount, "no reset should have happened");
        }

        [UnityTest]
        public IEnumerator Goal_IsCounted_WhenTheArenaIsMovedAndRotated()
        {
            Spawn(new Vector3(100f, 0f, 50f), Quaternion.Euler(0f, 90f, 0f));
            m.BeginMatch(5);
            AssertLegalKickoff(true);

            PlaceBall(0f, BallRadius, HalfLength + 0.6f);
            yield return WaitFixed(10);
            Assert.AreEqual(1, m.BlueScore);
            AssertLegalKickoff(false);
        }

        [Test]
        public void NotifyGoal_IsRejected_WhenBallIsNotBehindTheLine()
        {
            m.BeginMatch(2);   // ball at the center
            Assert.IsFalse(m.NotifyGoal(Team.Orange));
            Assert.IsFalse(m.NotifyGoal(Team.Blue));
            Assert.AreEqual(0, m.BlueScore + m.OrangeScore);
        }

        [Test]
        public void NotifyGoal_TwiceInARow_CountsOnce()
        {
            m.BeginMatch(2);
            PlaceBall(0f, BallRadius, HalfLength + 0.6f);
            Assert.IsTrue(m.NotifyGoal(Team.Orange));
            Assert.IsFalse(m.NotifyGoal(Team.Orange), "the reset moved the ball, a repeat must not count");
            Assert.AreEqual(1, m.BlueScore);
        }

        [Test]
        public void Goal_ResetsEveryone_ToRest()
        {
            m.BeginMatch(3);
            m.ball.Body.linearVelocity = new Vector3(5f, 0f, 5f);
            m.ball.Body.angularVelocity = new Vector3(10f, 0f, 0f);
            foreach (var p in m.players) p.Body.linearVelocity = new Vector3(2f, 0f, 2f);

            PlaceBall(0f, BallRadius, HalfLength + 0.6f);
            m.ball.Body.linearVelocity = new Vector3(5f, 0f, 5f);
            Assert.IsTrue(m.NotifyGoal(Team.Orange));

            AssertLegalKickoff(true);
            Assert.That(m.ball.Body.angularVelocity.sqrMagnitude, Is.EqualTo(0f).Within(1e-6f));
        }

        // ------------------------------------------------------------ end of match

        [Test]
        public void ScoreLimit_EndsTheMatch_AsTerminal()
        {
            m.scoreLimit = 3;
            m.BeginMatch(4);
            int ended = 0;
            MatchResult result = default;
            m.MatchEnded += r => { ended++; result = r; };

            for (int i = 1; i <= 3; i++)
            {
                PlaceBall(0f, BallRadius, -(HalfLength + 0.6f));
                Assert.IsTrue(m.NotifyGoal(Team.Blue));
                Assert.AreEqual(i < 3 ? MatchState.Playing : MatchState.Finished, m.State, "after goal " + i);
            }

            Assert.AreEqual(3, m.OrangeScore);
            Assert.AreEqual(MatchEndReason.ScoreLimit, m.EndReason);
            Assert.AreEqual(1, ended, "MatchEnded fires exactly once");
            Assert.AreEqual(Team.Orange, result.Winner);

            PlaceBall(0f, BallRadius, -(HalfLength + 0.6f));
            Assert.IsFalse(m.NotifyGoal(Team.Blue), "no goals after the end");
            Assert.AreEqual(3, m.OrangeScore);
        }

        [Test]
        public void TimeLimit_EndsTheMatch_AfterSixtySeconds_AsTruncation()
        {
            m.BeginMatch(1);
            MatchResult result = default;
            m.MatchEnded += r => result = r;

            int ticks = 0;
            while (m.State == MatchState.Playing && ticks < 4000) { m.Tick(0.02f); ticks++; }

            Assert.AreEqual(MatchState.Finished, m.State);
            Assert.AreEqual(MatchEndReason.TimeLimit, m.EndReason);
            Assert.That(ticks, Is.InRange(2999, 3001), "60 s at 50 Hz");
            Assert.AreEqual(0f, m.TimeRemaining);
            Assert.IsNull(result.Winner, "0-0 is a draw");
        }

        [Test]
        public void BallOutsideTheArena_IsAnInvalidState()
        {
            m.BeginMatch(1);
            m.ball.transform.position = m.transform.TransformPoint(new Vector3(0f, -10f, 0f));
            m.Tick(0.02f);

            Assert.AreEqual(MatchState.Finished, m.State);
            Assert.AreEqual(MatchEndReason.InvalidState, m.EndReason);
            Assert.AreEqual(0, m.BlueScore + m.OrangeScore);
        }

        // ------------------------------------------------------------ physics containment

        [UnityTest]
        public IEnumerator HardKicks_NeverLeaveTheArena()
        {
            m.matchSeconds = 1000f;
            m.scoreLimit = 1000;
            m.driveWithFixedUpdate = true;
            m.BeginMatch(3);

            for (int d = 0; d < 8; d++)
            {
                float angle = d * Mathf.PI / 4f;
                Vector3 direction = new Vector3(Mathf.Sin(angle), 0.35f, Mathf.Cos(angle)).normalized;
                PlaceBall(0f, BallRadius, 0f);
                m.ball.Body.linearVelocity = m.transform.TransformDirection(direction) * 40f;

                yield return WaitFixed(80);
                Assert.AreEqual(MatchState.Playing, m.State, $"direction {d}: ball left the arena or the match ended ({m.EndReason})");
            }
        }
    }
}
