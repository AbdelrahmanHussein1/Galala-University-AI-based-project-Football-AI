using System.Collections;
using NUnit.Framework;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEngine;
using UnityEngine.TestTools;
using static FootballArena.PitchDimensions;

namespace FootballArena.Tests
{
    /// <summary>Observations, actions, kicking, rewards and episode handling of the learning agents.</summary>
    public class AgentTests : ArenaTestBase
    {
        SoccerAgent Agent(Team team, int index) => m.players[(team == Team.Blue ? 0 : 2) + index].GetComponent<SoccerAgent>();

        float[] Observe(SoccerAgent agent)
        {
            var o = new float[SoccerAgent.ObservationSize];
            for (int i = 0; i < o.Length; i++) o[i] = 99f;   // sentinel: every slot must be overwritten
            agent.BuildObservations(o);
            return o;
        }

        /// <summary>Place one player (local arena coordinates, yaw in degrees, velocity in local space).</summary>
        void Put(PlayerBody p, float x, float z, float yaw, Vector3 velocity = default)
        {
            p.ResetTo(m.transform.TransformPoint(new Vector3(x, 0f, z)), m.transform.rotation * Quaternion.Euler(0f, yaw, 0f));
            p.Body.linearVelocity = m.transform.TransformDirection(velocity);
        }

        // ------------------------------------------------------------ setup and observations

        [Test]
        public void EveryPlayer_IsConfigured_ForTheObservationAndActionSizes()
        {
            foreach (PlayerBody p in m.players)
            {
                var bp = p.GetComponent<BehaviorParameters>();
                Assert.AreEqual("Football", bp.BehaviorName);
                Assert.AreEqual(0, bp.TeamId, "one shared policy for both teams until self-play");
                Assert.AreEqual(SoccerAgent.ObservationSize, bp.BrainParameters.VectorObservationSize);
                Assert.AreEqual(1, bp.BrainParameters.NumStackedVectorObservations);
                Assert.AreEqual(SoccerAgent.ActionSize, bp.BrainParameters.ActionSpec.NumContinuousActions);
                Assert.AreEqual(0, bp.BrainParameters.ActionSpec.NumDiscreteActions);
            }
        }

        [Test]
        public void Observations_AreFinite_InRange_AndFullyWritten_ForManySeeds()
        {
            for (int seed = 0; seed < 50; seed++)
            {
                m.BeginMatch(seed);
                foreach (PlayerBody p in m.players)
                {
                    float[] o = Observe(p.GetComponent<SoccerAgent>());
                    for (int i = 0; i < o.Length; i++)
                    {
                        Assert.IsFalse(float.IsNaN(o[i]) || float.IsInfinity(o[i]), $"seed {seed} {p.name} obs[{i}] not finite");
                        Assert.That(o[i], Is.InRange(-1f, 1f), $"seed {seed} {p.name} obs[{i}] = {o[i]}");
                    }
                }
            }
        }

        [Test]
        public void Observations_AreMirrored_ForTheTwoTeams()
        {
            m.BeginMatch(1);
            // a layout that is its own mirror image, with the ball at the center
            Put(m.players[0], 2f, -5f, 30f, new Vector3(1f, 0f, 2f));      // Blue 0
            Put(m.players[2], -2f, 5f, 210f, new Vector3(-1f, 0f, -2f));   // Orange 0
            Put(m.players[1], -3f, -7f, -20f, new Vector3(0.5f, 0f, -1f)); // Blue 1
            Put(m.players[3], 3f, 7f, 160f, new Vector3(-0.5f, 0f, 1f));   // Orange 1
            PlaceBall(0f, BallRadius, 0f);

            for (int index = 0; index < 2; index++)
            {
                float[] blue = Observe(Agent(Team.Blue, index));
                float[] orange = Observe(Agent(Team.Orange, index));
                for (int i = 0; i < blue.Length; i++)
                    Assert.That(blue[i], Is.EqualTo(orange[i]).Within(1e-4f), $"player {index}, obs[{i}]");
            }
        }

        [Test]
        public void Observations_UseTheAttackingDirection_ForBothTeams()
        {
            m.BeginMatch(1);
            // each team, facing the goal it attacks, with the ball 2 m straight ahead
            Put(m.players[0], 0f, -5f, 0f);
            PlaceBall(0f, BallRadius, -3f);
            float[] blue = Observe(Agent(Team.Blue, 0));

            Put(m.players[2], 0f, 5f, 180f);
            PlaceBall(0f, BallRadius, 3f);
            float[] orange = Observe(Agent(Team.Orange, 0));

            foreach (float[] o in new[] { blue, orange })
            {
                Assert.That(o[2], Is.EqualTo(0f).Within(1e-4f), "heading x");
                Assert.That(o[3], Is.EqualTo(1f).Within(1e-4f), "heading z: facing the attacking direction");
                Assert.That(o[4], Is.EqualTo(0f).Within(1e-4f), "ball is straight ahead (x)");
                Assert.That(o[5], Is.EqualTo(2f / Length).Within(1e-4f), "ball is 2 m ahead");
                Assert.Greater(o[10], 0f, "attacking goal is ahead");
                Assert.Less(o[12], 0f, "defended goal is behind");
            }
        }

        [Test]
        public void Observations_AreInThePlayersOwnFrame()
        {
            m.BeginMatch(1);
            Put(m.players[0], 0f, -5f, 90f);             // Blue 1 faces +X
            PlaceBall(2f, BallRadius, -5f);              // 2 m straight ahead of it
            float[] o = Observe(Agent(Team.Blue, 0));

            Assert.That(o[4], Is.EqualTo(0f).Within(1e-4f), "ball is not to the side");
            Assert.That(o[5], Is.EqualTo(2f / Length).Within(1e-4f), "ball is 2 m ahead");
            Assert.That(o[2], Is.EqualTo(-1f).Within(1e-4f), "the goal it attacks (+Z) is to its left");
            Assert.That(o[3], Is.EqualTo(0f).Within(1e-4f));
        }

        // ------------------------------------------------------------ actions and limits

        [UnityTest]
        public IEnumerator Actions_AreLimited_EvenForHugeOrBrokenInputs()
        {
            m.BeginMatch(1);
            PlayerActuator actuator = m.players[0].GetComponent<PlayerActuator>();
            actuator.SetAction(9f, 9f, 9f, 0f);

            float maxSpeed = 0f, maxTurn = 0f;
            for (int i = 0; i < 40; i++)
            {
                yield return new WaitForFixedUpdate();
                Vector3 v = m.players[0].Body.linearVelocity;
                maxSpeed = Mathf.Max(maxSpeed, new Vector2(v.x, v.z).magnitude);
                maxTurn = Mathf.Max(maxTurn, Mathf.Abs(m.players[0].Body.angularVelocity.y));
            }
            Assert.That(maxSpeed, Is.LessThanOrEqualTo(PlayerActuator.MaxSpeed + 0.01f), "diagonal input must not be faster than straight");
            Assert.That(maxTurn, Is.LessThanOrEqualTo(PlayerActuator.MaxTurnRate + 0.01f));

            actuator.SetAction(float.NaN, float.PositiveInfinity, float.NaN, float.NaN);
            yield return WaitFixed(30);
            Vector3 after = m.players[0].Body.linearVelocity;
            Assert.That(new Vector2(after.x, after.z).magnitude, Is.LessThan(0.05f), "bad numbers become zero input");
        }

        // Forward is fastest, sideways slower, backwards slowest, like a real player. Stage 2 showed that with the same speed
        // in every direction the policy never faces the ball, so its kicks (which need the ball in front) never land.
        [UnityTest]
        public IEnumerator Speed_DependsOnDirection_ForwardFastest([Values(0, 1, 2, 3)] int direction)
        {
            m.BeginMatch(1);
            Put(m.players[0], 0f, -5f, 0f);
            PlayerActuator actuator = m.players[0].GetComponent<PlayerActuator>();
            float[] forward = { 1f, -1f, 0f, 0f }, sideways = { 0f, 0f, 1f, -1f };
            float[] expected = { PlayerActuator.MaxSpeed, PlayerActuator.BackwardSpeed, PlayerActuator.SidewaysSpeed, PlayerActuator.SidewaysSpeed };
            actuator.SetAction(forward[direction], sideways[direction], 0f, 0f);
            yield return WaitFixed(40);
            Assert.That(HorizontalSpeed(m.players[0].Body), Is.EqualTo(expected[direction]).Within(0.1f));
        }

        [Test]
        public void Speeds_AreOrdered_ForwardThenSidewaysThenBackward()
        {
            Assert.Greater(PlayerActuator.MaxSpeed, PlayerActuator.SidewaysSpeed);
            Assert.Greater(PlayerActuator.SidewaysSpeed, PlayerActuator.BackwardSpeed);
        }

        [UnityTest]
        public IEnumerator Turn_RotatesThePlayer_AtTheTurnRate()
        {
            // Regression: stage 2 found players turning at a fraction of the commanded rate, so the ball stayed behind them.
            m.BeginMatch(1);
            Put(m.players[0], 0f, -5f, 0f);
            PlayerActuator actuator = m.players[0].GetComponent<PlayerActuator>();
            yield return WaitFixed(5);                      // settle on the ground first
            float before = m.players[0].Body.rotation.eulerAngles.y;
            const int steps = 25;                           // 0.5 s at 50 Hz
            actuator.SetAction(0f, 0f, 1f, 0f);
            yield return WaitFixed(steps);
            float turned = Mathf.DeltaAngle(before, m.players[0].Body.rotation.eulerAngles.y);
            float expected = PlayerActuator.MaxTurnRate * steps * Time.fixedDeltaTime * Mathf.Rad2Deg;
            Assert.That(turned, Is.EqualTo(expected).Within(expected * 0.15f), $"turned {turned:F0} degrees, expected about {expected:F0}");
        }

        // ------------------------------------------------------------ kicking

        void SetUpKick(float ballZ)
        {
            m.BeginMatch(1);
            Put(m.players[0], 0f, -5f, 0f);              // Blue 0 faces +Z
            PlaceBall(0f, BallRadius, ballZ);
        }

        static float HorizontalSpeed(Rigidbody rb) => new Vector2(rb.linearVelocity.x, rb.linearVelocity.z).magnitude;

        [UnityTest]
        public IEnumerator Kick_SendsTheBallForward_WhenItIsInReachAndInFront()
        {
            SetUpKick(-4.2f);   // 0.8 m ahead
            PlayerActuator actuator = m.players[0].GetComponent<PlayerActuator>();
            actuator.SetAction(0f, 0f, 0f, 1f);
            yield return WaitFixed(2);

            Assert.AreEqual(1, actuator.KicksOnBall);
            Assert.Greater(m.ball.Body.linearVelocity.z, 8f, "ball flies toward +Z");
            Assert.That(Mathf.Abs(m.ball.Body.linearVelocity.x), Is.LessThan(0.5f), "and straight");
        }

        [UnityTest]
        public IEnumerator Kick_DoesNothing_WhenTheBallIsBehind()
        {
            SetUpKick(-5.8f);   // 0.8 m behind
            PlayerActuator actuator = m.players[0].GetComponent<PlayerActuator>();
            actuator.SetAction(0f, 0f, 0f, 1f);
            yield return WaitFixed(2);

            Assert.AreEqual(0, actuator.KicksOnBall);
            Assert.AreEqual(1, actuator.KickAttempts);
            Assert.Less(HorizontalSpeed(m.ball.Body), 1f);
        }

        [UnityTest]
        public IEnumerator Kick_DoesNothing_WhenTheBallIsOutOfReach()
        {
            SetUpKick(-3f);     // 2 m ahead
            PlayerActuator actuator = m.players[0].GetComponent<PlayerActuator>();
            actuator.SetAction(0f, 0f, 0f, 1f);
            yield return WaitFixed(2);

            Assert.AreEqual(0, actuator.KicksOnBall);
            Assert.Less(HorizontalSpeed(m.ball.Body), 1f);
        }

        [UnityTest]
        public IEnumerator Kick_HasACooldown()
        {
            SetUpKick(-4.2f);
            PlayerActuator actuator = m.players[0].GetComponent<PlayerActuator>();
            actuator.SetAction(0f, 0f, 0f, 1f);
            yield return WaitFixed(2);
            Assert.AreEqual(1, actuator.KicksOnBall);
            Assert.IsTrue(actuator.RecentlyKicked);

            PlaceBall(0f, BallRadius, -4.2f);          // put it back in reach, straight away
            actuator.SetAction(0f, 0f, 0f, 1f);
            yield return WaitFixed(2);
            Assert.AreEqual(1, actuator.KicksOnBall, "second kick during the cooldown is refused");

            yield return WaitFixed(Mathf.CeilToInt((PlayerActuator.KickCooldown + 0.2f) / Time.fixedDeltaTime));
            PlaceBall(0f, BallRadius, -4.2f);
            actuator.SetAction(0f, 0f, 0f, 1f);
            yield return WaitFixed(2);
            Assert.AreEqual(2, actuator.KicksOnBall, "after the cooldown it works again");
        }

        [UnityTest]
        public IEnumerator Kick_FiresForAnyPositiveAction()
        {
            // ML-Agents sends clamp(sample, -3, 3) / 3, so a threshold above 0 would need a sample several sigma out.
            SetUpKick(-4.2f);
            PlayerActuator actuator = m.players[0].GetComponent<PlayerActuator>();
            actuator.SetAction(0f, 0f, 0f, 0.1f);
            yield return WaitFixed(2);
            Assert.AreEqual(1, actuator.KicksOnBall);
            Assert.Greater(m.ball.Body.linearVelocity.z, 2f, "a weak kick still moves the ball");

            SetUpKick(-4.2f);
            PlayerActuator fresh = m.players[0].GetComponent<PlayerActuator>();
            yield return WaitFixed(Mathf.CeilToInt((PlayerActuator.KickCooldown + 0.2f) / Time.fixedDeltaTime));
            PlaceBall(0f, BallRadius, -4.2f);
            int before = fresh.KicksOnBall;
            fresh.SetAction(0f, 0f, 0f, 0f);
            yield return WaitFixed(2);
            Assert.AreEqual(before, fresh.KicksOnBall, "zero is no kick");
        }

        [UnityTest]
        public IEnumerator MissedKick_StartsTheCooldown_SoMissesArePenalizedAtMostOncePerCooldown()
        {
            SetUpKick(-3f);     // 2 m ahead: out of reach
            PlayerActuator actuator = m.players[0].GetComponent<PlayerActuator>();
            int misses = 0;
            actuator.KickMissed += _ => misses++;

            for (int i = 0; i < 10; i++)          // ten attempts, one per 0.02 s step
            {
                actuator.SetAction(0f, 0f, 0f, 1f);
                yield return new WaitForFixedUpdate();
            }
            Assert.AreEqual(1, misses, "a whiff swings the leg too, so the next attempts wait for the cooldown");
            Assert.IsFalse(actuator.RecentlyKicked, "a miss is not a kick on the ball");

            PlaceBall(0f, BallRadius, -4.2f);     // now in reach, but still inside the cooldown
            actuator.SetAction(0f, 0f, 0f, 1f);
            yield return WaitFixed(2);
            Assert.AreEqual(0, actuator.KicksOnBall);
        }

        // ------------------------------------------------------------ rewards and episodes

        [Test]
        public void Goal_Rewards_TheScoringTeam_AndPenalizesTheOther()
        {
            m.BeginMatch(2);
            PlaceBall(0f, BallRadius, HalfLength + 0.6f);
            Assert.IsTrue(m.NotifyGoal(Team.Orange));   // Blue scores in the +Z goal

            foreach (PlayerBody p in m.players)
                Assert.AreEqual(p.team == Team.Blue ? 1f : -1f, p.GetComponent<SoccerAgent>().GetCumulativeReward(), $"{p.name}");
        }

        [Test]
        public void ScoreLimit_EndsEveryEpisode()
        {
            m.scoreLimit = 2;
            m.BeginMatch(2);
            for (int i = 0; i < 2; i++)
            {
                PlaceBall(0f, BallRadius, HalfLength + 0.6f);
                m.NotifyGoal(Team.Orange);
            }
            Assert.AreEqual(MatchEndReason.ScoreLimit, m.EndReason);
            foreach (PlayerBody p in m.players)
                Assert.AreEqual(1, p.GetComponent<SoccerAgent>().CompletedEpisodes, $"{p.name}");
        }

        [Test]
        public void TimeLimit_EndsEveryEpisode_AndTheNextMatchStartsClean()
        {
            m.autoRestart = true;
            m.BeginMatch(10);
            int ticks = 0;
            while (m.KickoffCount == 1 && m.Seed == 10 && ticks < 4000) { m.Tick(0.02f); ticks++; }

            Assert.AreEqual(11, m.Seed, "next seed");
            Assert.AreEqual(MatchState.Playing, m.State);
            Assert.AreEqual(1, m.KickoffCount);
            Assert.AreEqual(0, m.BlueScore + m.OrangeScore);
            Assert.That(m.TimeRemaining, Is.EqualTo(m.matchSeconds).Within(0.01f));
            foreach (PlayerBody p in m.players)
            {
                var agent = p.GetComponent<SoccerAgent>();
                Assert.AreEqual(1, agent.CompletedEpisodes, $"{p.name} episode ended");
                Assert.AreEqual(0f, agent.GetCumulativeReward(), $"{p.name} reward reset");
            }
        }

        // ------------------------------------------------------------ heuristic

        [Test]
        public void Heuristic_GivesZeroActions_WithoutKeyboardInput()
        {
            foreach (PlayerBody p in m.players)
            {
                var buffers = new ActionBuffers(new float[] { 9f, 9f, 9f, 9f }, new int[0]);
                p.GetComponent<SoccerAgent>().Heuristic(in buffers);
                for (int i = 0; i < SoccerAgent.ActionSize; i++)
                    Assert.AreEqual(0f, buffers.ContinuousActions[i], $"{p.name} action {i}");
            }
        }
    }
}
