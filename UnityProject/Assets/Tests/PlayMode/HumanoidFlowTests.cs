using System.Collections;
using FootballArena.Motor;
using NUnit.Framework;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEngine;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    /// <summary>
    /// A player's flow through a kick: the kick-flow metric (KickFlow) and the FlowOut switch (HumanoidPlayer.FlowOut: walk on after the strike instead of
    /// standing for the balance second). A player as the match builds it (body, walker and kicker on child objects) on the kick prefab's body, the kicker
    /// run by its heuristic (it holds the standing pose); a ball dropped on the head forces a touch, as in HumanoidKickTests. No training.
    /// </summary>
    public class HumanoidFlowTests
    {
        const string PrefabPath = "Assets/Characters/Footballer/HumanoidKickWhite.prefab";
        GameObject root, ground, ballGo;
        HumanoidBody body;
        HumanoidPlayer player;
        BallTouch ball;
        bool savedFlowOut, savedFlowKick;
        float savedFlowOutDelay;

        [SetUp]
        public void SetUp()
        {
            GameObject prefab = null;
#if UNITY_EDITOR
            prefab = UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);
#endif
            Assert.IsNotNull(prefab, "run HumanoidBuilder.BuildAll() first");
            savedFlowOut = HumanoidPlayer.FlowOut; savedFlowOutDelay = HumanoidPlayer.FlowOutDelay; savedFlowKick = HumanoidKickAgent.FlowKick;   // on by default; each test sets what it needs
            HumanoidPlayer.FlowOut = false;
            HumanoidPlayer.FlowOutDelay = 0.3f;
            HumanoidKickAgent.FlowKick = false;
            KickFlow.Reset();
            ground = GameObject.CreatePrimitive(PrimitiveType.Cube);
            ground.transform.localScale = new Vector3(40f, 1f, 40f);
            ground.transform.position = new Vector3(0f, -0.5f, 0f);
            ground.AddComponent<TrainingGround>();

            ballGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            ballGo.transform.localScale = Vector3.one * 0.22f;
            var rb = ballGo.AddComponent<Rigidbody>();
            rb.mass = 0.43f;
            rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
            ball = ballGo.AddComponent<BallTouch>();

            // the prefab's kicker moves to a child object (as HumanoidMatchBuilder.MakePlayer does), next to a walker child
            root = Object.Instantiate(prefab);
            body = root.GetComponent<HumanoidBody>();
            var trained = root.GetComponent<HumanoidKickAgent>();
            MotionClip[] motions = trained.motions;
            MotionClip stop = trained.stopMotion, pass = trained.passMotion, shot = trained.shotMotion;
            Object.DestroyImmediate(root.GetComponent<DecisionRequester>());
            Object.DestroyImmediate(trained);
            Object.DestroyImmediate(root.GetComponent<BehaviorParameters>());
            body.ResetPose(Vector3.zero, 0f);
            ball.body = body;

            var walkGo = new GameObject("Walk");
            walkGo.SetActive(false);                            // off while its fields are set: an agent starts its episode when added to an active object
            walkGo.transform.SetParent(root.transform, false);
            var walker = walkGo.AddComponent<HumanoidAgent>();
            walker.body = body; walker.motions = motions; walker.stopMotion = stop; walker.Commanded = true;
            Brain(walkGo, HumanoidAgent.ObservationSize(body.segments.Count, body.JointedCount), false);

            var kickGo = new GameObject("Kick");
            kickGo.SetActive(false);
            kickGo.transform.SetParent(root.transform, false);
            var kicker = kickGo.AddComponent<HumanoidKickAgent>();
            kicker.body = body; kicker.motions = motions; kicker.ball = ball; kicker.passMotion = pass; kicker.shotMotion = shot; kicker.Commanded = true;
            Brain(kickGo, HumanoidKickAgent.KickObservationSize(body.segments.Count, body.JointedCount), true);

            root.SetActive(false);                              // the fields first, then Awake
            player = root.AddComponent<HumanoidPlayer>();
            player.body = body; player.walker = walker; player.kicker = kicker;
            root.SetActive(true);
            player.UseWalker();
        }

        /// <summary>A heuristic brain; the kicker decides every 5th step as in a match, the walker never (it only needs to be switched on).</summary>
        void Brain(GameObject go, int observations, bool decides)
        {
            var bp = go.GetComponent<BehaviorParameters>();
            bp.BehaviorName = "FlowTest";
            bp.BrainParameters.VectorObservationSize = observations;
            bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(body.ActionCount);
            bp.BehaviorType = BehaviorType.HeuristicOnly;
            if (!decides) return;
            var requester = go.AddComponent<DecisionRequester>();
            requester.DecisionPeriod = 5;
            requester.TakeActionsBetweenDecisions = true;
        }

        [TearDown]
        public void TearDown()
        {
            HumanoidPlayer.FlowOut = savedFlowOut;
            HumanoidPlayer.FlowOutDelay = savedFlowOutDelay;
            HumanoidKickAgent.FlowKick = savedFlowKick;
            KickFlow.Reset();
            Object.DestroyImmediate(root);
            Object.DestroyImmediate(ground);
            Object.DestroyImmediate(ballGo);
        }

        /// <summary>Start a kick from its clip's start (the body placed there) and force a touch with a ball dropped on the head.</summary>
        IEnumerator KickAndTouch()
        {
            Vector3 ballAt = new Vector3(0f, 0.11f, 3f), target = ballAt + Vector3.forward * 15f;
            ball.ResetTo(ballAt);
            player.UseKicker(target, HumanoidKickAgent.PassSpeed);
            body.SetPose(player.kicker.Reference, 0f);
            yield return new WaitForFixedUpdate();
            ball.ResetTo(body.Head.position + Vector3.up * 0.6f);
            for (int i = 0; i < 40 && !ball.Touched; i++) yield return new WaitForFixedUpdate();
            Assert.IsTrue(ball.Touched, "the forced touch was recorded");
            Assert.AreSame(body, ball.body);
        }

        /// <summary>Fixed steps until the player stops kicking (at most maxSteps); the seconds from the touch to then.</summary>
        IEnumerator UntilKickEnds(int maxSteps, System.Action<float> seconds)
        {
            float touched = ball.FirstTime;
            for (int i = 0; i < maxSteps && player.Kicking; i++) yield return new WaitForFixedUpdate();
            Assert.IsFalse(player.Kicking, "the kick ended");
            seconds(Time.fixedTime - touched);
        }

        [UnityTest]
        public IEnumerator FlowOutOff_KickRunsPastTheFlowOutTime_AndEndsWithTheWalkerStanding()
        {
            // The heuristic kicker only holds the standing pose, so the body may topple during the balance second (a fall also ends the kick).
            // What is checked is that nothing ends the kick at the time FlowOut would have, and that it ends with the walker standing.
            yield return KickAndTouch();
            float planned = HumanoidKickAgent.EvaluateAfter + HumanoidPlayer.FlowOutDelay;
            while (Time.fixedTime - ball.FirstTime < planned + 0.2f && player.Kicking) yield return new WaitForFixedUpdate();
            Assert.IsTrue(player.Kicking || player.Falls > 0, "without FlowOut the kick is still on when a FlowOut kick has ended" + $" (falls {player.Falls})");
            yield return UntilKickEnds(150, s => { });
            Assert.IsTrue(player.walker.gameObject.activeSelf);
            Assert.IsFalse(player.kicker.gameObject.activeSelf);
            Assert.AreEqual(0f, player.walker.TargetSpeed, "standing: the walker is in the idle clip");
            Assert.IsFalse(player.walker.Reference.clip.loop && player.walker.Reference.clip.Speed >= 0.1f, "not a walking clip");
            Assert.AreEqual(0, KickFlow.PoseSnaps, "no hand-over snaps in a kick from the clip's start");
        }

        [UnityTest]
        public IEnumerator FlowOutOn_KickEndsSoonAfterTheScore_AndTheWalkerIsWalking()
        {
            HumanoidPlayer.FlowOut = true;
            KickOutcome outcome = default;
            bool ended = false;
            player.KickEnded += (p, o) => { outcome = o; ended = true; };
            yield return KickAndTouch();
            float took = -1f;
            yield return UntilKickEnds(150, s => took = s);
            float planned = HumanoidKickAgent.EvaluateAfter + HumanoidPlayer.FlowOutDelay;
            Assert.AreEqual(0, player.Falls, "the test body stayed up");
            Assert.GreaterOrEqual(took, planned - 0.02f, "not before the score is taken and the delay has passed");
            Assert.LessOrEqual(took, planned + 0.2f, "within the kicker's decision period (0.1 s) and a step or two of the planned time");
            Assert.IsTrue(ended, "the brain is told the kick ended");
            Assert.IsTrue(outcome.touched);
            Assert.IsTrue(player.kicker.KickMeasured, "the kick was scored before it ended");
            Assert.AreEqual(player.kicker.LastKickScore >= 0f ? Mathf.Max(0f, player.kicker.LastKickScore) : 0f, outcome.score, 1e-6f, "and the score is kept");
            Assert.IsTrue(player.walker.gameObject.activeSelf);
            Assert.IsFalse(player.kicker.gameObject.activeSelf);
            Assert.Greater(player.walker.TargetSpeed, 0f, "walking");
            Assert.AreSame(player.walker.WalkClip, player.walker.Reference.clip, "in the walk clip");
        }

        [UnityTest]
        public IEnumerator UseWalkerMoving_BodyAlreadyMoving_IsNotSnapped_BodyStanding_Is()
        {
            Vector3 target = new Vector3(0f, 0f, 18f);
            ball.ResetTo(new Vector3(0f, 0.11f, 3f));
            player.UseKicker(target, HumanoidKickAgent.PassSpeed);
            body.SetPose(player.kicker.Reference, 0f);
            yield return new WaitForFixedUpdate();
            KickFlow.Reset();

            foreach (Segment s in body.segments) s.rb.linearVelocity = Vector3.forward * 1.5f;
            Vector3 hipsBefore = body.Root.position;
            player.UseWalkerMoving();
            Assert.IsFalse(player.Kicking);
            Assert.AreEqual(0, KickFlow.PoseSnaps, "moving at 1.5 m/s (>= 0.8): no snap");
            Assert.Less(Vector3.Distance(hipsBefore, body.Root.position), 1e-4f, "the body was left where it was");
            Assert.Greater(player.walker.TargetSpeed, 0f);
            Assert.AreSame(player.walker.WalkClip, player.walker.Reference.clip);
            Assert.AreEqual(player.TravelYaw, player.walker.CommandYaw, 1e-3f, "commanded along where the body travels");
            Assert.AreEqual(player.walker.CommandYaw, player.walker.GoalYaw, 1e-3f);
            player.Stand();
            Assert.Greater(player.walker.TargetSpeed, 0f, "no stand within MinDwell of the switch");

            player.UseKicker(target, HumanoidKickAgent.PassSpeed);
            body.SetPose(player.kicker.Reference, 0f);
            foreach (Segment s in body.segments) s.rb.linearVelocity = Vector3.zero;
            player.UseWalkerMoving();
            Assert.AreEqual(1, KickFlow.PoseSnaps, "standing: snapped into the walk pose, and counted");
            Assert.Greater(player.walker.TargetSpeed, 0f);
            for (int i = 0; i < body.segments.Count; i++)
                Assert.Less(Vector3.Distance(body.segments[i].rb.position, player.walker.Reference.Positions[i]), 1e-3f, $"part {i} is in the clip's pose");
        }

        [UnityTest]
        public IEnumerator KickFlowMetric_OneTouchedKick_CountsOnceWithSaneNumbers()
        {
            Assert.AreEqual(0, KickFlow.Kicks);
            yield return KickAndTouch();
            for (int i = 0; i < 220 && KickFlow.Kicks == 0; i++) yield return new WaitForFixedUpdate();     // the window closes 2 s after the strike
            Assert.AreEqual(1, KickFlow.Kicks, "one kick measured, once (a toppling test body only adds slow seconds)");
            foreach (float v in new[] { KickFlow.MeanSpeed, KickFlow.MeanMinSpeed, KickFlow.MeanSlowSeconds, KickFlow.MeanSecondsToWalk })
                Assert.IsTrue(!float.IsNaN(v) && !float.IsInfinity(v), "finite");
            Assert.LessOrEqual(KickFlow.MeanMinSpeed, KickFlow.MeanSpeed + 1e-4f, "the slowest speed is not above the mean");
            Assert.GreaterOrEqual(KickFlow.MeanMinSpeed, 0f);
            Assert.That(KickFlow.MeanSlowSeconds, Is.InRange(0f, 3f));
            Assert.That(KickFlow.MeanSecondsToWalk, Is.InRange(0f, KickFlowRecorder.NeverWalked));
            for (int i = 0; i < 100; i++) yield return new WaitForFixedUpdate();
            Assert.AreEqual(1, KickFlow.Kicks, "the same strike is not measured again");
        }

        [Test]
        public void FlowKickOff_ClipForIsStillThePassClipBelowFourteen_AndTheShotClipAbove()
        {
            HumanoidKickAgent kicker = player.kicker;
            Assert.IsFalse(HumanoidKickAgent.FlowKick, "SetUp turns it off for the old behaviour");
            Assert.AreSame(kicker.passMotion, kicker.ClipFor(7f), "a match's 7 m/s kick: the standing pass clip");
            Assert.AreSame(HumanoidMirror.Mirrored(kicker.passMotion), kicker.ClipFor(7f, true));
            Assert.AreSame(kicker.shotMotion, kicker.ClipFor(16f), "16 m/s: the shot clip");
        }

        [Test]
        public void FlowKickAndFlowOut_AreOnByDefault_AdoptedAfterTheOfficial3x20()
        {
            // SetUp has already turned them off for the old-behaviour tests; what it saved is the default the class started with (nothing else in the run changes them).
            Assert.IsTrue(savedFlowKick, "FlowKick is on by default");
            Assert.IsTrue(savedFlowOut, "FlowOut is on by default");
        }

        [Test]
        public void OnEpisodeBegin_WithNoTrainerConnected_LeavesFlowKickAsItWas_TrueAndFalse()
        {
            Assert.IsFalse(Academy.Instance.IsCommunicatorOn, "this test is for a match, without a trainer");
            HumanoidKickAgent kicker = player.kicker;
            bool commanded = kicker.Commanded;
            kicker.Commanded = false;                      // a commanded kicker returns from OnEpisodeBegin before the parameters are read; a training kicker is not commanded
            try
            {
                ballGo.transform.position = new Vector3(100f, 50f, 100f);
                HumanoidKickAgent.FlowKick = true;
                kicker.OnEpisodeBegin();
                Assert.Less(ballGo.transform.position.x, 50f, "the episode did begin (it put the ball at its start)");
                Assert.IsTrue(HumanoidKickAgent.FlowKick, "a kicker episode must not reset an on flag to the missing kick_flow parameter");
                HumanoidKickAgent.FlowKick = false;
                kicker.OnEpisodeBegin();
                Assert.IsFalse(HumanoidKickAgent.FlowKick, "and must not turn an off flag on");
            }
            finally { kicker.Commanded = commanded; }
        }

        [Test]
        public void FlowKickOn_ClipForIsTheJogShotClipForEverySpeed_AndItsMirrorForTheLeftFoot()
        {
            HumanoidKickAgent kicker = player.kicker;
            HumanoidKickAgent.FlowKick = true;
            Assert.IsNotNull(kicker.shotMotion);
            Assert.AreSame(kicker.shotMotion, kicker.ClipFor(7f), "a pass-speed kick: the jog clip");
            Assert.AreSame(HumanoidMirror.Mirrored(kicker.shotMotion), kicker.ClipFor(7f, true), "left foot: its mirror");
            Assert.AreSame(kicker.shotMotion, kicker.ClipFor(HumanoidKickAgent.PassSpeed));
            Assert.AreSame(kicker.shotMotion, kicker.ClipFor(16f), "a shot: still the jog clip");
            Assert.IsTrue(kicker.ClipFor(7f, true).isKick, "the mirrored clip is a kick clip");
        }

        [Test]
        public void WalkInStartTime_IsZeroWithFlowKickOff_AndTheLaterStartWithItOn_WhichIsNearerTheBall()
        {
            HumanoidKickAgent kicker = player.kicker;
            Assert.AreEqual(0f, HumanoidKickAgent.WalkInStartTime, "off: the clip's start, as every earlier kicker trained");
            HumanoidKickAgent.FlowKick = true;
            Assert.AreEqual(0.3f, HumanoidKickAgent.WalkInStartTime, 1e-6f);
            Assert.AreEqual(HumanoidKickAgent.FlowStartTime, HumanoidKickAgent.WalkInStartTime);
            MotionClip shot = kicker.ClipFor(7f);
            Vector3 ballAt = new Vector3(2f, 0f, 3f);
            Vector3 early = HumanoidKickAgent.KickSpot(shot, ballAt, 20f, 0f);
            Vector3 later = HumanoidKickAgent.KickSpot(shot, ballAt, 20f, HumanoidKickAgent.WalkInStartTime);
            float dEarly = Vector3.Distance(early, ballAt), dLater = Vector3.Distance(later, ballAt);
            Assert.Less(dLater, dEarly, "the spot for the 0.3 s start is nearer the ball");
            Assert.AreEqual(0.9f, dEarly - dLater, 0.3f, "by about 0.9 m (1.93 m behind the ball at 0 s, 1.0 m at 0.3 s)");
        }

        [Test]
        public void FlowSpeedFactor_IsOneWhenWalkingOnAlongTheShot_AndLessStandingStillOrDriftingOrRunning()
        {
            Assert.AreEqual(1f, HumanoidKickAgent.FlowSpeedFactor(HumanoidAgent.WalkSpeed, 0f), 1e-6f);
            float standing = HumanoidKickAgent.FlowSpeedFactor(0f, 0f);
            Assert.Less(standing, 1f);
            Assert.Greater(standing, 0.2f, "standing still still pays something: a fallen-over run is not the only way to the reward");
            Assert.Less(HumanoidKickAgent.FlowSpeedFactor(HumanoidAgent.WalkSpeed, 1f), 1f, "sideways drift costs");
            Assert.AreEqual(HumanoidKickAgent.FlowSpeedFactor(HumanoidAgent.WalkSpeed, 1f), HumanoidKickAgent.FlowSpeedFactor(HumanoidAgent.WalkSpeed, -1f), 1e-6f, "either side the same");
            Assert.Less(HumanoidKickAgent.FlowSpeedFactor(HumanoidAgent.WalkSpeed + 2f, 0f), HumanoidKickAgent.FlowSpeedFactor(HumanoidAgent.WalkSpeed + 0.5f, 0f), "running off costs more than a little too fast");
            Assert.Less(HumanoidKickAgent.FlowSpeedFactor(-1f, 0f), standing, "walking backwards is worse than standing");
        }

        [UnityTest]
        public IEnumerator FlowReward_BodyWalkingOnAlongTheShot_PaysMoreThanAStandingBody_AndMoreThanBalanceRewardDoes()
        {
            HumanoidKickAgent.FlowKick = true;
            Vector3 target = new Vector3(0f, 0f, 18f);
            ball.ResetTo(new Vector3(0f, 0.11f, 3f));
            player.UseKicker(target, HumanoidKickAgent.PassSpeed);
            body.SetPose(player.kicker.Reference, 0f);
            yield return new WaitForFixedUpdate();                               // both readings are taken at once after this, so only the velocity differs
            Assert.Greater(Vector3.Dot(player.kicker.ShotDirection, Vector3.forward), 0.99f, "the shot goes along +z");

            foreach (Segment s in body.segments) s.rb.linearVelocity = Vector3.zero;
            float standing = player.kicker.FlowReward();
            foreach (Segment s in body.segments) s.rb.linearVelocity = Vector3.forward * HumanoidAgent.WalkSpeed;
            float walking = player.kicker.FlowReward();
            float walkingBalance = player.kicker.BalanceReward();
            foreach (Segment s in body.segments) s.rb.linearVelocity = Vector3.right * HumanoidAgent.WalkSpeed;
            float sideways = player.kicker.FlowReward();

            Assert.Greater(player.kicker.Posture(), 0f, "the posed body is upright");
            Assert.Greater(walking, standing, "walking on along the shot pays more than standing");
            Assert.Greater(walking, sideways, "and more than moving at the same speed across it");
            Assert.LessOrEqual(walking, 1f);
            Assert.Greater(standing, 0f);
            Assert.Less(walkingBalance, walking, "the balance reward paid less for the same walk (it asked for standing)");
        }

        /// <summary>
        /// A walk-in kick whose hold has just been released (as ReleaseHoldIfNear does at the kick spot), the body standing at the spot. The kicker object
        /// is inactive, so nothing steps it but the test (kicker.StepImitation, once per call of Step).
        /// </summary>
        HumanoidKickAgent ReleasedWalkIn(bool flowKick)
        {
            HumanoidKickAgent.FlowKick = flowKick;
            HumanoidKickAgent kicker = player.kicker;
            Vector3 ballAt = new Vector3(0f, 0.11f, 3f);
            ball.ResetTo(ballAt);
            kicker.StartKick(ballAt + Vector3.forward * 15f, HumanoidKickAgent.PassSpeed, 0f, true);
            Assert.IsTrue(kicker.HoldReference, "a walk-in starts held");
            Assert.AreEqual(HumanoidKickAgent.WalkInStartTime, kicker.Reference.Time, 1e-6f);
            PlaceBodyAtReferenceRoot(kicker);
            kicker.HoldReference = false;
            return kicker;
        }

        void PlaceBodyAtReferenceRoot(HumanoidKickAgent kicker)
        {
            Vector3 root = kicker.Reference.Positions[0];
            body.ResetPose(new Vector3(root.x, 0f, root.z), kicker.Reference.Yaw);
        }

        [Test]
        public void FlowKickOn_ReferenceWaitsForABodyStandingAtTheKickSpot()
        {
            HumanoidKickAgent kicker = ReleasedWalkIn(true);
            const int steps = 20;
            float dt = Time.fixedDeltaTime, from = kicker.Reference.Time;
            for (int i = 0; i < steps; i++) kicker.StepImitation();
            float advanced = kicker.Reference.Time - from;
            Assert.Less(advanced, 0.3f * steps * dt, $"the reference waited (advanced {advanced:0.000} s of {steps * dt:0.000})");
            Assert.Greater(kicker.FlowWaited, 0.5f * steps * dt, "and it counted the wait");
            Assert.Less(kicker.Reference.Time, kicker.Reference.clip.strikeTime, "still before the strike");
        }

        [Test]
        public void FlowKickOn_ABodyMovingAlongWithTheReferenceKeepsItAdvancingToTheStrike()
        {
            HumanoidKickAgent kicker = ReleasedWalkIn(true);
            float dt = Time.fixedDeltaTime, from = kicker.Reference.Time;
            int steps = 0;
            while (kicker.Reference.Time < kicker.Reference.clip.strikeTime - dt && steps < 20)
            {
                PlaceBodyAtReferenceRoot(kicker);                 // the body is exactly where the reference root is
                float before = kicker.Reference.Time;
                kicker.StepImitation();
                Assert.AreEqual(dt, kicker.Reference.Time - before, 1e-5f, $"step {steps}: advanced by dt");
                steps++;
            }
            Assert.Greater(steps, 2, "it covered the 0.3 to 0.43 s lead-in");
            Assert.AreEqual(0f, kicker.FlowWaited, "never waited");
            Assert.AreEqual(from + steps * dt, kicker.Reference.Time, 1e-4f);
        }

        [Test]
        public void FlowKickOn_AfterFlowMaxWaitTheReferenceAdvancesAnyway_SoTheStrikeIsReached()
        {
            HumanoidKickAgent kicker = ReleasedWalkIn(true);
            float dt = Time.fixedDeltaTime;
            int steps = 0, maxSteps = Mathf.CeilToInt((HumanoidKickAgent.FlowMaxWait + 1f) / dt);
            float stuckAt = -1f;
            while (kicker.Reference.Time < kicker.Reference.clip.strikeTime && steps < maxSteps)
            {
                float before = kicker.Reference.Time;
                kicker.StepImitation();
                if (stuckAt < 0f && kicker.FlowWaited > 0f && kicker.Reference.Time == before) stuckAt = steps * dt;
                steps++;
            }
            Assert.GreaterOrEqual(kicker.Reference.Time, kicker.Reference.clip.strikeTime, "a body that never arrives still lets the clip reach its strike");
            Assert.AreEqual(HumanoidKickAgent.FlowMaxWait, kicker.FlowWaited, 2f * dt, "after waiting FlowMaxWait in total");
            Assert.GreaterOrEqual(steps * dt, HumanoidKickAgent.FlowMaxWait, "which took at least that long");
            Assert.GreaterOrEqual(stuckAt, 0f, "it did wait first");
            kicker.StartKick(kicker.TargetPoint, HumanoidKickAgent.PassSpeed, 0f, true);
            Assert.AreEqual(0f, kicker.FlowWaited, "a new kick starts the count again");
        }

        [Test]
        public void FlowKickOff_ReferenceAdvancesByDtEveryStep_WhateverTheBodyDoes()
        {
            HumanoidKickAgent kicker = ReleasedWalkIn(false);
            float dt = Time.fixedDeltaTime, from = kicker.Reference.Time;
            Assert.AreEqual(0f, from, 1e-6f, "off: the clip starts at 0 s");
            for (int i = 0; i < 20; i++) kicker.StepImitation();         // the body stands at the spot throughout
            Assert.AreEqual(from + 20 * dt, kicker.Reference.Time, 1e-4f);
            Assert.AreEqual(0f, kicker.FlowWaited);
        }

        [Test]
        public void Recorder_ComputesTheWindowFromAKnownSpeedProfile()
        {
            // walking at 1.5 m/s until the strike at 1.0 s, 0.2 m/s from the strike (kicking until 1.5 s), walking again at 1.2 m/s from 1.6 s
            var rec = new KickFlowRecorder();
            const float dt = 0.02f, strike = 1f;
            for (int i = 0; i <= 175; i++)
            {
                float now = i * dt;
                float speed = now < strike - 1e-4f ? 1.5f : now < 1.6f - 1e-4f ? 0.2f : 1.2f;
                bool kicking = now < 1.5f - 1e-4f;
                rec.Sample(now, speed, dt, kicking, kicking && now >= strike - 1e-4f, strike);
            }
            Assert.AreEqual(1, KickFlow.Kicks);
            Assert.AreEqual(0.6f, KickFlow.MeanSecondsToWalk, 0.03f, "from the strike to the first step above 0.8 m/s with the kick over");
            Assert.AreEqual(0.6f, KickFlow.MeanSlowSeconds, 0.05f, "0.2 m/s from 1.0 to 1.6 s");
            Assert.AreEqual(0.2f, KickFlow.MeanMinSpeed, 1e-4f);
            Assert.That(KickFlow.MeanSpeed, Is.InRange(0.2f, 1.5f));
            // the window starts 1 s before the strike: the 1.5 m/s walk-in counts from t = 0 (the history keeps 1.5 s, so the strike seen at 1.0 s has it all)
            float expectedMean = (51 * 1.5f + 30 * 0.2f + 70 * 1.2f) / 151f;
            Assert.AreEqual(expectedMean, KickFlow.MeanSpeed, 0.05f);
        }

        [Test]
        public void Recorder_NoReturnToWalking_IsRecordedAsNeverWalked_AndAKickCutShortIsDropped()
        {
            var rec = new KickFlowRecorder();
            const float dt = 0.02f;
            for (int i = 0; i <= 175; i++)
            {
                float now = i * dt;
                rec.Sample(now, 0.1f, dt, now < 1.7f, now < 1.7f && now >= 1f - 1e-4f, 1f);   // stands still throughout, even after the kick
            }
            Assert.AreEqual(1, KickFlow.Kicks);
            Assert.AreEqual(KickFlowRecorder.NeverWalked, KickFlow.MeanSecondsToWalk);
            Assert.AreEqual(3f, KickFlow.MeanSlowSeconds, 0.05f);

            KickFlow.Reset();
            var cut = new KickFlowRecorder();
            for (int i = 0; i <= 60; i++) cut.Sample(i * dt, 1f, dt, true, i * dt >= 0.5f - 1e-4f, 0.5f);
            cut.Cancel();                                                                    // the next kick starts before the window is over
            for (int i = 61; i <= 200; i++) cut.Sample(i * dt, 1f, dt, false, false, 0.5f);
            Assert.AreEqual(0, KickFlow.Kicks, "a window cut short is not counted");
        }

        [Test]
        public void Reset_ClearsTheTotals_AndDropsAnOpenWindow()
        {
            KickFlow.PoseSnaps = 5; KickFlow.Kicks = 2; KickFlow.SumSlowSeconds = 3.0;
            var rec = new KickFlowRecorder();
            const float dt = 0.02f;
            for (int i = 0; i <= 60; i++) rec.Sample(i * dt, 1f, dt, true, i * dt >= 0.5f - 1e-4f, 0.5f);   // a window is open
            KickFlow.Reset();
            for (int i = 61; i <= 200; i++) rec.Sample(i * dt, 1f, dt, false, false, 0.5f);
            Assert.AreEqual(0, KickFlow.Kicks, "the window of the earlier run is not counted into this one");
            Assert.AreEqual(0, KickFlow.PoseSnaps);
            Assert.AreEqual(0f, KickFlow.MeanSlowSeconds);
        }
    }
}
