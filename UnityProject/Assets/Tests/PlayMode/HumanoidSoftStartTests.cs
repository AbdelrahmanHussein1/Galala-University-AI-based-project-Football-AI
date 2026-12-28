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
    /// The softer walk start (HumanoidPlayer.softStart: part way into a made start clip instead of the pose snap), and the walk-start statistics kept with
    /// it on and off. A player as the match builds it, both brains by heuristic. No training.
    /// </summary>
    public class HumanoidSoftStartTests
    {
        const string PrefabPath = "Assets/Characters/Footballer/HumanoidKickWhite.prefab";
        GameObject root, ground, ballGo;
        HumanoidBody body;
        HumanoidPlayer player;

        [SetUp]
        public void SetUp()
        {
            GameObject prefab = null;
#if UNITY_EDITOR
            prefab = UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);
#endif
            Assert.IsNotNull(prefab, "run HumanoidBuilder.BuildAll() first");
            KickFlow.Reset();
            ground = GameObject.CreatePrimitive(PrimitiveType.Cube);
            ground.transform.localScale = new Vector3(40f, 1f, 40f);
            ground.transform.position = new Vector3(0f, -0.5f, 0f);
            ground.AddComponent<TrainingGround>();
            ballGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            ballGo.transform.localScale = Vector3.one * 0.22f;
            ballGo.AddComponent<Rigidbody>().mass = 0.43f;
            var ball = ballGo.AddComponent<BallTouch>();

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
            ball.ResetTo(new Vector3(0f, 0.11f, 8f));

            var walkGo = new GameObject("Walk");
            walkGo.SetActive(false);
            walkGo.transform.SetParent(root.transform, false);
            var walker = walkGo.AddComponent<HumanoidAgent>();
            walker.body = body; walker.motions = motions; walker.stopMotion = stop; walker.Commanded = true;
            Brain(walkGo, HumanoidAgent.ObservationSize(body.segments.Count, body.JointedCount));

            var kickGo = new GameObject("Kick");
            kickGo.SetActive(false);
            kickGo.transform.SetParent(root.transform, false);
            var kicker = kickGo.AddComponent<HumanoidKickAgent>();
            kicker.body = body; kicker.motions = motions; kicker.ball = ball; kicker.passMotion = pass; kicker.shotMotion = shot; kicker.Commanded = true;
            Brain(kickGo, HumanoidKickAgent.KickObservationSize(body.segments.Count, body.JointedCount));

            root.SetActive(false);
            player = root.AddComponent<HumanoidPlayer>();
            player.body = body; player.walker = walker; player.kicker = kicker;
            root.SetActive(true);
            player.Place(Vector3.zero, 0f);
        }

        void Brain(GameObject go, int observations)
        {
            var bp = go.GetComponent<BehaviorParameters>();
            bp.BehaviorName = "SoftStartTest";
            bp.BrainParameters.VectorObservationSize = observations;
            bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(body.ActionCount);
            bp.BehaviorType = BehaviorType.HeuristicOnly;
        }

        [TearDown]
        public void TearDown()
        {
            KickFlow.Reset();
            Object.DestroyImmediate(root);
            Object.DestroyImmediate(ground);
            Object.DestroyImmediate(ballGo);
        }

        float HipSpeed { get { Vector3 v = body.segments[0].rb.linearVelocity; v.y = 0f; return v.magnitude; } }

        void AssertInPose(MotionReference reference)
        {
            for (int i = 0; i < body.segments.Count; i++)
                Assert.Less(Vector3.Distance(body.segments[i].rb.position, reference.Positions[i]), 1e-3f, $"part {i} is in the clip's pose");
        }

        [Test]
        public void Off_AWalkFromStanding_SnapsIntoTheWalkPose_AndTheJumpIsCounted()
        {
            Assert.AreEqual(0f, player.softStart, "off by default");
            player.Walk();
            Assert.AreSame(player.walker.WalkClip, player.walker.Reference.clip);
            AssertInPose(player.walker.Reference);
            WalkStartStats stats = player.StartStats;
            Assert.AreEqual(1, stats.starts);
            Assert.AreEqual(1, stats.start.n);
            Assert.AreEqual(0, stats.soft);
            Assert.Greater(HipSpeed, 0.9f, "the snap gives the walk's speed at once");
            Assert.AreEqual(HipSpeed, stats.start.sumSpeedStep, 0.05f);
            Assert.Greater(stats.start.sumMaxJoint, stats.start.sumMeanJoint);
            Assert.Greater(stats.start.sumMeanJoint, 0f);
            Assert.Greater(stats.start.sumMaxPart, 1f, "cm");
        }

        [Test]
        public void On_AWalkFromStanding_GoesPartWayIntoAStartClip()
        {
            player.softStart = 0.7f;
            player.Walk();
            MotionReference reference = player.walker.Reference;
            Assert.IsTrue(reference.clip.IsTransition && reference.clip.Starts, reference.clip.name);
            float time = HumanoidPlayer.TimeAtHipSpeed(reference.clip, 0.7f);
            Assert.AreEqual(time, reference.Time, 1e-4f);
            Assert.Greater(time, 0.3f);
            Assert.Less(time, TransitionClips.Ramp);
            Assert.Less(HumanoidPlayer.TimeAtHipSpeed(reference.clip, 0.5f), time, "a lower speed is earlier in the clip");
            AssertInPose(reference);
            Assert.That(HipSpeed, Is.InRange(0.65f, 1.05f));
            Assert.AreEqual(player.walker.WalkClip.Speed, player.walker.TargetSpeed, 1e-4f, "told to walk at once");
            Assert.AreEqual(1, player.StartStats.soft);
            Assert.AreEqual(1, player.StartStats.start.n);
            Assert.AreEqual(HipSpeed, player.StartStats.start.sumSpeedStep, 0.05f);
        }

        [Test]
        public void On_ABodyAlreadyMoving_IsLeftAlone()
        {
            player.softStart = 0.7f;
            foreach (Segment s in body.segments) s.rb.linearVelocity = Vector3.forward * 1.2f;
            player.Walk();
            Assert.AreSame(player.walker.WalkClip, player.walker.Reference.clip);
            Assert.AreEqual(1, player.StartStats.starts);
            Assert.AreEqual(0, player.StartStats.start.n);
            Assert.AreEqual(0, player.StartStats.soft);
            Assert.AreEqual(0, KickFlow.PoseSnaps);
        }

        /// <summary>Hold the body in the standing pose for steps physics steps, or until done says so.</summary>
        IEnumerator HoldStill(int steps, System.Func<bool> done)
        {
            var standing = new MotionReference(player.walker.IdleClip, new Vector3(0f, 0f, 0f), 0f, 0f);
            for (int i = 0; i < steps && !done(); i++)
            {
                body.SetPose(standing, 0f, 0f);
                yield return new WaitForFixedUpdate();
            }
        }

        [UnityTest]
        public IEnumerator On_ABodyThatDoesNotGetGoing_GetsOneSnapAfterASecondAndAHalf_AndTheStartIsJudgedAtTwo()
        {
            player.softStart = 0.7f;
            player.Walk();
            float began = Time.fixedTime;
            yield return HoldStill(70, () => player.StartStats.fallbacks > 0);
            Assert.AreEqual(0, player.StartStats.fallbacks, "not before 1.5 s");
            yield return HoldStill(20, () => player.StartStats.fallbacks > 0);
            Assert.AreEqual(1, player.StartStats.fallbacks);
            Assert.AreEqual(HumanoidPlayer.SoftFallbackSeconds, Time.fixedTime - began, 0.06f);
            Assert.AreEqual(1, player.StartStats.fallback.n);
            Assert.AreSame(player.walker.WalkClip, player.walker.Reference.clip);
            Assert.AreEqual(0, player.StartStats.checkedStarts);
            yield return HoldStill(40, () => player.StartStats.checkedStarts > 0);
            Assert.AreEqual(1, player.StartStats.checkedStarts);
            Assert.AreEqual(0, player.StartStats.walkingAfter, "held still");
            Assert.AreEqual(1, player.StartStats.fallbacks, "once");
        }

        [UnityTest]
        public IEnumerator Off_TheStartIsJudgedTwoSecondsLater_AndAKickOffForgetsIt()
        {
            player.Walk();
            yield return HoldStill(110, () => player.StartStats.checkedStarts > 0);
            Assert.AreEqual(1, player.StartStats.checkedStarts);
            Assert.AreEqual(0, player.StartStats.fallbacks, "no fallback without softStart");

            var fresh = new WalkStartStats();
            player.StartStats = fresh;
            player.Place(Vector3.zero, 0f);
            player.Walk();
            player.Place(Vector3.zero, 0f);
            yield return HoldStill(110, () => false);
            Assert.AreEqual(1, fresh.start.n);
            Assert.AreEqual(0, fresh.checkedStarts);
        }

        [Test]
        public void On_AKickDuringTheStartClip_IsHandedOverFromTheWalkPose()
        {
            player.softStart = 0.7f;
            player.Walk();
            player.UseKicker(new Vector3(0f, 0f, 18f), HumanoidKickAgent.PassSpeed, true);
            Assert.IsTrue(player.Kicking);
            Assert.AreEqual(1, player.StartStats.kicksFromStartClip);
            Assert.AreEqual(2, KickFlow.PoseSnaps, "the start, and the walk-in hand-over as before");
        }

        [Test]
        public void TheFlag_SetsTheSpeed()
        {
            var go = new GameObject("Flags");
            try
            {
                var match = go.AddComponent<HumanoidMatch>();
                Assert.AreEqual(0f, match.softStart);
                MatchEvalRunner.ApplyFlags(match, "smooth,soft=0.7");
                Assert.AreEqual(0.7f, match.softStart, 1e-6f);
                Assert.IsTrue(match.smoothPlay);
            }
            finally { Object.DestroyImmediate(go); }
        }
    }
}
