using System.Collections;
using System.Collections.Generic;
using FootballArena.Motor;
using NUnit.Framework;
using Unity.MLAgents;
using Unity.MLAgents.Policies;
using UnityEngine;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    /// <summary>The kicking humanoid: sizes, the kick score, which part touched the ball, and the command. No training.</summary>
    public class HumanoidKickTests
    {
        const string PrefabPath = "Assets/Characters/Footballer/HumanoidKickWhite.prefab";
        GameObject root, ground, ballGo;
        HumanoidBody body;
        HumanoidKickAgent agent;
        BallTouch ball;
        bool savedFlowKick;

        [SetUp]
        public void SetUp()
        {
            savedFlowKick = HumanoidKickAgent.FlowKick;
            HumanoidKickAgent.FlowKick = false;      // on by default; these tests are of the standing pass clip and the clip start, which FlowKick replaces
            GameObject prefab = null;
#if UNITY_EDITOR
            prefab = UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);
#endif
            Assert.IsNotNull(prefab, "run HumanoidBuilder.BuildAll() first");
            ground = GameObject.CreatePrimitive(PrimitiveType.Cube);
            ground.transform.localScale = new Vector3(40f, 1f, 40f);
            ground.transform.position = new Vector3(0f, -0.5f, 0f);
            ground.AddComponent<TrainingGround>();
            root = Object.Instantiate(prefab);
            foreach (var r in root.GetComponentsInChildren<DecisionRequester>()) Object.DestroyImmediate(r);
            body = root.GetComponent<HumanoidBody>();
            agent = root.GetComponent<HumanoidKickAgent>();
            body.ResetPose(Vector3.zero, 0f);

            ballGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            ballGo.transform.localScale = Vector3.one * 0.22f;
            var rb = ballGo.AddComponent<Rigidbody>();
            rb.mass = 0.43f;
            rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
            ball = ballGo.AddComponent<BallTouch>();
            ball.body = body;
            agent.ball = ball;
        }

        [TearDown]
        public void TearDown()
        {
            HumanoidKickAgent.FlowKick = savedFlowKick;
            Object.DestroyImmediate(root);
            Object.DestroyImmediate(ground);
            Object.DestroyImmediate(ballGo);
        }

        static IEnumerator Fixed(int n) { for (int i = 0; i < n; i++) yield return new WaitForFixedUpdate(); }

        [Test]
        public void Prefab_SizesMatchTheBrain_WalkingPlusTwelveBallInputs()
        {
            var bp = root.GetComponent<BehaviorParameters>();
            Assert.AreEqual("HumanoidKick", bp.BehaviorName);
            Assert.AreEqual(HumanoidAgent.ObservationSize(14, 13) + 12, bp.BrainParameters.VectorObservationSize);
            Assert.AreEqual(303, bp.BrainParameters.VectorObservationSize);
            Assert.AreEqual(42, bp.BrainParameters.ActionSpec.NumContinuousActions, "the same action as walking");
        }

        [Test]
        public void KickScore_RewardsDirectionAndTheAskedSpeed()
        {
            Vector3 forward = Vector3.forward;
            Assert.AreEqual(1f, HumanoidKickAgent.KickScore(forward * 8f, forward, 8f), 1e-4f, "straight, at the asked speed");
            Assert.AreEqual(0.5f, HumanoidKickAgent.KickScore(forward * 4f, forward, 8f), 1e-4f, "half the asked speed");
            Assert.AreEqual(0.5f, HumanoidKickAgent.KickScore(Quaternion.Euler(0f, 22.5f, 0f) * forward * 8f, forward, 8f), 1e-3f,
                            "half way to 45 degrees off");
            Assert.AreEqual(0f, HumanoidKickAgent.KickScore(Quaternion.Euler(0f, 60f, 0f) * forward * 8f, forward, 8f), "too far off");
            Assert.AreEqual(0f, HumanoidKickAgent.KickScore(-forward * 8f, forward, 8f), "backward");
            Assert.Less(HumanoidKickAgent.KickScore(forward * 20f, forward, 8f), 0.1f, "a hard shot is not what a pass asked for");
            Assert.Greater(HumanoidKickAgent.KickScore(forward * 20f, forward, 20f), 0.99f, "but it is when a shot is asked for");
            Assert.AreEqual(0f, HumanoidKickAgent.KickScore(Vector3.up * 8f, forward, 8f), "only the flat velocity counts");
        }

        [Test]
        public void KickRewardScore_ExponentOneIsKickScore_ExponentTwoSquaresTheUnderHit()
        {
            Vector3 forward = Vector3.forward;
            foreach (float asked in new[] { 6.7f, 8f, 10f })
                foreach (float ratio in new[] { 0.3f, 0.72f, 0.84f, 1f, 1.2f, 2f })
                    foreach (float angle in new[] { 0f, 10f, 30f, 60f })
                    {
                        Vector3 v = Quaternion.Euler(0f, angle, 0f) * forward * (asked * ratio);
                        float score = HumanoidKickAgent.KickScore(v, forward, asked);
                        Assert.AreEqual(score, HumanoidKickAgent.KickRewardScore(v, forward, asked, 1f), 1e-5f, $"exponent 1 = KickScore ({asked}, {ratio}, {angle})");
                        float accuracy = Mathf.Clamp01(1f - angle / HumanoidKickAgent.MaxAngle);
                        float two = HumanoidKickAgent.KickRewardScore(v, forward, asked, 2f);
                        if (ratio <= 1f) Assert.AreEqual(ratio * ratio * accuracy, two, 1e-4f, $"exponent 2 squares the under-hit ({asked}, {ratio}, {angle})");
                        else Assert.AreEqual(score, two, 1e-5f, $"exponent 2 equals KickScore above the asked speed ({asked}, {ratio}, {angle})");
                    }
            Assert.AreEqual(0f, HumanoidKickAgent.KickRewardScore(Vector3.zero, forward, 8f, 2f), "no movement");
        }

        [Test]
        public void KickRewardScore_DefaultExtrasAreTheOldFormula_AndAnAccuracyWeightPaysMoreForTheLastDegrees()
        {
            Vector3 forward = Vector3.forward;
            foreach (float asked in new[] { 6.7f, 8f, 10f })
                foreach (float ratio in new[] { 0.5f, 0.84f, 1f, 1.3f })
                    foreach (float angle in new[] { 0f, 1f, 3f, 20f, 60f })
                        foreach (float exponent in new[] { 1f, 2f })
                        {
                            Vector3 v = Quaternion.Euler(0f, angle, 0f) * forward * (asked * ratio);
                            float accuracy = Mathf.Clamp01(1f - angle / HumanoidKickAgent.MaxAngle);
                            float power = ratio <= 1f ? Mathf.Pow(ratio, exponent) : Mathf.Exp(-Mathf.Pow((asked * ratio - asked) / (0.5f * asked), 2f));
                            Assert.AreEqual(accuracy * power, HumanoidKickAgent.KickRewardScore(v, forward, asked, exponent), 1e-4f, $"the old formula ({asked}, {ratio}, {angle}, {exponent})");
                        }
            float Gain(float accuracyWeight) =>
                HumanoidKickAgent.KickRewardScore(Quaternion.Euler(0f, 1f, 0f) * forward * 8f, forward, 8f, 2f, accuracyWeight)
                - HumanoidKickAgent.KickRewardScore(Quaternion.Euler(0f, 3f, 0f) * forward * 8f, forward, 8f, 2f, accuracyWeight);
            Assert.Greater(Gain(0.5f), Gain(0f), "3 degrees to 1 pays more with an accuracy weight");
        }

        [UnityTest]
        public IEnumerator BallRolledIntoTheFoot_RecordsAFootTouch()
        {
            Segment foot = body.Find("RightFoot");
            Vector3 toe = foot.rb.GetComponent<Collider>().bounds.center;
            agent.PlaceBall(new Vector3(toe.x, 0.11f, toe.z + 1f), new Vector3(toe.x, 0f, toe.z + 16f));
            ball.Rb.linearVelocity = Vector3.back * 4f;                  // roll it into the right foot
            Assert.IsFalse(ball.Touched);
            for (int i = 0; i < 40 && !ball.Touched; i++) yield return new WaitForFixedUpdate();
            Assert.IsTrue(ball.Touched, "the touch was recorded");
            Assert.IsTrue(ball.FirstPart.isFoot, $"first touched by {ball.FirstPart.name}");
        }

        [UnityTest]
        public IEnumerator BallDroppedOnTheHead_RecordsANonFootTouch()
        {
            Vector3 head = body.Head.position;
            agent.PlaceBall(head + Vector3.up * 0.6f, head + Vector3.forward * 15f);
            for (int i = 0; i < 40 && !ball.Touched; i++) yield return new WaitForFixedUpdate();
            Assert.IsTrue(ball.Touched);
            Assert.IsFalse(ball.FirstPart.isFoot, $"first touched by {ball.FirstPart.name}");
        }

        [UnityTest]
        public IEnumerator Command_PointsAtTheBall_ThenAtTheTarget()
        {
            agent.PlaceBall(new Vector3(2f, 0.11f, 2f), new Vector3(2f, 0f, 17f));
            yield return Fixed(2);
            Vector3 toBall = new Vector3(2f, 0f, 2f) - new Vector3(body.Root.position.x, 0f, body.Root.position.z);
            Assert.Greater(Vector3.Dot(agent.TargetDirection, toBall.normalized), 0.99f, "before the touch: go to the ball");
            Assert.Greater(Vector3.Dot(agent.ShotDirection, Vector3.forward), 0.99f);

            ball.ResetTo(body.Head.position + Vector3.up * 0.6f);           // force a touch
            for (int i = 0; i < 40 && !ball.Touched; i++) yield return new WaitForFixedUpdate();
            Assert.IsTrue(ball.Touched);
            Assert.Greater(Vector3.Dot(agent.TargetDirection, agent.ShotDirection), 0.99f, "after it: face the target");
        }

        [UnityTest]
        public IEnumerator Observations_HaveTheBrainsSize_AndAreFinite()
        {
            agent.PlaceBall(new Vector3(0.3f, 0.11f, 1.5f), new Vector3(0f, 0f, 16f));
            agent.DesiredBallSpeed = HumanoidKickAgent.ShotSpeed;
            yield return Fixed(5);
            var obs = new List<float>();
            agent.BuildObservations(obs);
            Assert.AreEqual(HumanoidKickAgent.KickObservationSize(body.segments.Count, body.JointedCount), obs.Count);
            foreach (float v in obs) Assert.That(v, Is.InRange(-5f, 5f));
            Assert.AreEqual(1f, obs[obs.Count - 3], 1e-5f, "the asked speed: a shot");
            Assert.AreEqual(0f, obs[obs.Count - 2], "not kicked yet");
        }

        [UnityTest]
        public IEnumerator Posture_IsHighStanding_AndLowLyingDown()
        {
            yield return Fixed(3);
            Assert.Greater(agent.Posture(), 0.9f);
            body.ResetPose(Vector3.zero, 0f);
            foreach (Segment s in body.segments)                            // lay the whole body face down
            {
                s.rb.transform.RotateAround(Vector3.zero, Vector3.right, 90f);
                s.rb.position = s.rb.transform.position;
                s.rb.rotation = s.rb.transform.rotation;
            }
            Assert.Less(agent.Posture(), 0.2f);
        }

        /// <summary>
        /// In a match the kick clip is placed around the ball as in training: its strike on the ball, facing the
        /// target; the kick spot is where its hips start. The ball then records the kicker's touch.
        /// </summary>
        [Test]
        public void StartKick_PutsTheClipsStrikeOnTheBall_FacingTheTarget()
        {
            agent.Commanded = true;
            Vector3 ballAt = new Vector3(3f, 0.11f, -2f), target = new Vector3(-7f, 0f, 8f);
            agent.PlaceBall(ballAt, target);
            ball.ForgetTouch(null);
            agent.StartKick(target, HumanoidKickAgent.PassSpeed);
            MotionReference r = agent.Reference;
            Assert.AreSame(agent.passMotion, r.clip, "a pass: the pass clip");
            Vector3 strike = r.ToWorld(agent.passMotion.ballPosition);
            Assert.Less(Vector3.Distance(new Vector3(strike.x, 0f, strike.z), new Vector3(ballAt.x, 0f, ballAt.z)), 1e-3f, "the clip's strike is on the ball");
            Vector3 toTarget = (target - ballAt); toTarget.y = 0f;
            Assert.AreEqual(Quaternion.LookRotation(toTarget).eulerAngles.y, r.Yaw, 0.01f, "facing the target");
            Vector3 spot = HumanoidKickAgent.KickSpot(agent.passMotion, ballAt, r.Yaw, 0f);
            Assert.Less(Vector3.Distance(spot, new Vector3(r.Positions[0].x, 0f, r.Positions[0].z)), 1e-3f, "the kick spot is the clip's hips");
            Assert.AreSame(body, ball.body, "the ball records this kicker's touch");
            Assert.IsFalse(ball.Touched);
            Assert.AreSame(agent.shotMotion, agent.ClipFor(16f), "16 m/s: the shot clip");
        }

        /// <summary>
        /// In the first matches the kicker never touched the ball: it had only trained starting in the kick clip's
        /// pose at the clip's spot. A walk-in start (motor_kick_seed7) puts the body in the walk clip's pose, moving at
        /// walking speed, behind the kick spot; the kick clip waits at its start until the hips arrive.
        /// </summary>
        [Test]
        public void WalkIn_StartsWalkingFromBehindTheSpot_AndTheKickClipWaitsUntilItArrives()
        {
            MotionClip pass = agent.passMotion;
            agent.Reference = new MotionReference(pass, Vector3.zero, 0f, 0f);
            Vector3 ballAt = agent.Reference.ToWorld(pass.ballPosition);
            ballAt.y = 0.11f;
            agent.PlaceBall(ballAt, ballAt + Vector3.forward * 15f);
            Vector3 b = new Vector3(ballAt.x, 0f, ballAt.z);
            Vector3 spot = agent.Reference.Positions[0];
            spot.y = 0f;
            float spotDistance = Vector3.Distance(spot, b);

            agent.PlaceWalkIn(2f, 60f, 0f, 0.3f, 0f);
            Vector3 hips = body.Root.position;
            hips.y = 0f;
            Assert.AreEqual(spotDistance + 2f, Vector3.Distance(hips, b), 0.05f, "2 m further back than the kick spot");
            Assert.AreEqual(60f, Vector3.Angle(hips - b, spot - b), 1f, "60 degrees off the kick line");
            Vector3 v = body.AverageVelocity;
            v.y = 0f;
            Assert.Greater(Vector3.Dot(v, (b - hips).normalized), 0.6f * agent.WalkClip.Speed, "walking toward the ball");
            Assert.IsTrue(agent.WalkIn);

            Assert.IsTrue(agent.HoldReference);
            agent.StepImitation();
            Assert.AreEqual(0f, agent.Reference.Time, "the kick clip waits at its start");
            float deadline = Vector3.Distance(hips, spot) / 1f + 1.5f;               // kick_walk_in_min_speed 1, slack 1.5 s
            Assert.AreEqual(deadline, agent.HoldTimeLeft, 0.1f, "the walk-in must arrive in time");
            Assert.Greater(agent.WalkImitation(), 0.4f, "in the walk clip's pose: walking is what the walk-in imitates");
            agent.ReleaseHoldIfNear();
            Assert.IsTrue(agent.HoldReference, "still far from the spot");

            body.SetPose(agent.Reference, 0f);                                   // arrived at the kick spot
            agent.ReleaseHoldIfNear();
            Assert.IsFalse(agent.HoldReference);
            agent.StepImitation();
            Assert.Greater(agent.Reference.Time, 0f, "now the kick clip plays");
            Assert.IsFalse(agent.MissedStrike);
            agent.Reference.Advance(pass.strikeTime + 1.2f);
            Assert.IsTrue(agent.MissedStrike, "past the strike with no touch: the episode would end");
        }

        [Test]
        public void Commanded_AnEpisodeStartResetsNothing()
        {
            agent.Commanded = true;
            body.ResetPose(new Vector3(2f, 0f, 1f), 90f);
            Vector3 hips = body.Root.position;
            Vector3 ballAt = new Vector3(5f, 0.11f, 5f);
            agent.PlaceBall(ballAt, ballAt + Vector3.forward * 10f);
            agent.OnEpisodeBegin();
            Assert.Less(Vector3.Distance(body.Root.position, hips), 0.05f, "the body stays where it is");
            Assert.Less(Vector3.Distance(ball.transform.position, ballAt), 1e-4f, "the ball stays where it is");
        }

        /// <summary>
        /// motor_kick_seed1 and seed2 fell about 0.5 s after every kick: the balance phase paid the standing reward,
        /// which asks for speed 0, and right after a kick the body still moves at 1 to 1.5 m/s, so it paid about 0
        /// for staying up. The balance reward must pay for being upright while the kick's momentum runs out.
        /// </summary>
        [UnityTest]
        public IEnumerator BalanceReward_PaysForStayingUp_WhileTheKicksMomentumRunsOut()
        {
            agent.PlaceBall(new Vector3(0f, 0.11f, 1.5f), new Vector3(0f, 0f, 16.5f));   // target straight ahead
            yield return Fixed(3);
            void Moving(float speed) { foreach (Segment s in body.segments) s.rb.linearVelocity = Vector3.forward * speed; }

            Moving(0f);
            Assert.Greater(agent.BalanceReward(), 0.85f, "standing still, facing the target");
            Moving(1.2f);
            agent.TargetSpeed = 0f;
            Assert.Less(agent.StepReward(), 0.1f, "the standing reward: about 0 while the kick's momentum runs out");
            Assert.Greater(agent.BalanceReward(), 0.5f, "upright at 1.2 m/s after a kick still pays");
            Moving(4f);
            Assert.Less(agent.BalanceReward(), 0.15f, "running off after the kick does not");

            Moving(0f);
            foreach (Segment s in body.segments)                            // lying face down
            {
                s.rb.transform.RotateAround(Vector3.zero, Vector3.right, 90f);
                s.rb.position = s.rb.transform.position;
                s.rb.rotation = s.rb.transform.rotation;
            }
            Assert.Less(agent.BalanceReward(), 0.2f, "on the ground");
        }
    }
}
