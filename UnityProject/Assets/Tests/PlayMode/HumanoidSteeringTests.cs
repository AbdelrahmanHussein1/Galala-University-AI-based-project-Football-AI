using FootballArena.Motor;
using NUnit.Framework;
using Unity.MLAgents;
using UnityEngine;

namespace FootballArena.Tests
{
    /// <summary>
    /// Steering the walker during an episode (for the football stage, where the football brain sends commands): the
    /// command turns toward a new heading at a limited rate and the reference clip turns with it, and the clip can
    /// switch between standing and walking. No training.
    /// </summary>
    public class HumanoidSteeringTests
    {
        const string PrefabPath = "Assets/Characters/Footballer/HumanoidWhite.prefab";
        const string Motions = "Assets/Characters/Footballer/Motions/";
        GameObject root, ground;
        HumanoidBody body;
        HumanoidAgent agent;

        static MotionClip Load(string name)
        {
            MotionClip clip = null;
#if UNITY_EDITOR
            clip = UnityEditor.AssetDatabase.LoadAssetAtPath<MotionClip>(Motions + name + ".asset");
#endif
            Assert.IsNotNull(clip, $"{name}: run HumanoidBuilder.BuildAll() first");
            return clip;
        }

        [SetUp]
        public void SetUp()
        {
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
            agent = root.GetComponent<HumanoidAgent>();
            body.ResetPose(Vector3.zero, 0f);
        }

        [TearDown]
        public void TearDown()
        {
            Object.DestroyImmediate(root);
            Object.DestroyImmediate(ground);
        }

        static Vector3 Flat(Vector3 v) { v.y = 0f; return v; }

        [Test]
        public void TurningTheClip_KeepsItsHipsInPlace_AndTurnsWhereItWalks()
        {
            MotionClip walk = Load("Walk");
            var reference = new MotionReference(walk, new Vector3(2f, 0f, 3f), 0f, 0.4f);
            Vector3 hips = Flat(reference.Positions[0]);
            Vector3 heading = Flat(reference.Velocity(0)).normalized;
            Assert.Greater(Vector3.Dot(heading, Vector3.forward), 0.8f, "walks along +z before the turn");

            reference.TurnTo(90f);
            Assert.AreEqual(90f, reference.Yaw, 1e-3f);
            Assert.Less(Vector3.Distance(hips, Flat(reference.Positions[0])), 1e-4f, "the hips do not jump");
            Assert.AreEqual(0.4f, reference.Time, 1e-6f, "the phase does not change");
            Assert.Greater(Vector3.Dot(Flat(reference.Velocity(0)).normalized, Vector3.right), 0.8f, "now walks along +x");
        }

        [Test]
        public void Command_TurnsTowardItsGoal_AtTheTurnRate_AndTheClipFollows()
        {
            agent.TurnRate = 90f;
            agent.Reference = new MotionReference(Load("Walk"), Vector3.zero, 0f, 0f);
            agent.CommandYaw = 0f;
            agent.GoalYaw = 120f;

            agent.Steer(0.5f);
            Assert.AreEqual(45f, agent.CommandYaw, 1e-3f, "90 deg/s for 0.5 s");
            Assert.AreEqual(45f, agent.Reference.Yaw, 1e-3f, "the clip turns with the command");
            Assert.Greater(Vector3.Dot(agent.TargetDirection, Quaternion.Euler(0f, 45f, 0f) * Vector3.forward), 0.999f);

            agent.Steer(5f);
            Assert.AreEqual(120f, agent.CommandYaw, 1e-3f, "stops at the goal");

            agent.GoalYaw = -150f;                                           // 90 deg to the right, the short way round
            agent.Steer(0.5f);
            Assert.AreEqual(165f, Mathf.Repeat(agent.CommandYaw, 360f), 1e-3f, "turns the short way");
        }

        [Test]
        public void SwitchingClips_SetsTheSpeed_AndStartsTheNewClipAtTheHips()
        {
            MotionClip walk = Load("Walk"), idle = Load("Idle");
            agent.CommandYaw = 30f;
            agent.Reference = new MotionReference(idle, Vector3.zero, 30f, 1f);
            body.SetPose(agent.Reference, 0f);

            agent.SwitchClip(walk);
            Assert.AreSame(walk, agent.Reference.clip);
            Assert.AreEqual(walk.Speed, agent.TargetSpeed, 1e-4f);
            Assert.Less(agent.Drift, 0.01f, "starts at the body's hips");
            Assert.AreEqual(30f, agent.Reference.Yaw, 1e-3f, "facing the command");
            Assert.Greater(Vector3.Dot(Flat(agent.Reference.Velocity(0)).normalized, Quaternion.Euler(0f, 30f, 0f) * Vector3.forward), 0.8f);

            agent.SwitchClip(idle);
            Assert.AreEqual(0f, agent.TargetSpeed, "idle: stand");
        }

        /// <summary>
        /// motor_steer_seed1 stalled: 93% of episodes ended behind the clip, mostly by offsets the walker cannot see
        /// (about 0.8 m beside the clip after a turn, 1 m behind after walking a little slow). The clip now eases back
        /// toward the body, so old offsets fade, while standing still during a walk clip still falls behind.
        /// </summary>
        [Test]
        public void TheClipEasesBackTowardTheBody_SoOldOffsetsFade_ButStandingStillStillFallsBehind()
        {
            const float dt = 0.02f;
            MotionClip walk = Load("Walk");
            agent.Reference = new MotionReference(walk, new Vector3(0.8f, 0f, 0f), 0f, 0.4f);   // 0.8 m to the side
            body.SetPose(new MotionReference(walk, Vector3.zero, 0f, 0.4f), 0f);
            Assert.AreEqual(0.8f, agent.Drift, 0.02f);

            agent.DriftMemory = 0f;
            agent.FollowBody(dt);
            Assert.AreEqual(0.8f, agent.Drift, 0.02f, "0 = off: the clip stays where it is");

            agent.DriftMemory = 3f;
            for (int i = 0; i < 150; i++) agent.FollowBody(dt);              // 3 s, the body not moving
            Assert.AreEqual(0.8f * Mathf.Exp(-1f), agent.Drift, 0.03f, "after one memory time about 37% is left");

            agent.MaxDrift = 2f;                                              // standing still while the clip walks on
            agent.Reference = new MotionReference(walk, body.Root.position, 0f, 0.4f);
            float behindAt = -1f;
            for (int i = 0; i < 500 && behindAt < 0f; i++)
            {
                agent.Reference.Advance(dt);
                agent.FollowBody(dt);
                if (agent.FellBehind) behindAt = (i + 1) * dt;
            }
            Assert.That(behindAt, Is.InRange(1.4f, 2.4f), "falls behind 2 m in about 1.8 s (1.3 s without easing)");
        }

        /// <summary>
        /// seed1 did not learn to start or stop: most switches ended the episode 2 m behind the clip within about 2 s.
        /// After a switch the clip now stays with the body for a grace period, so the start or stop can be learned
        /// from the reward.
        /// </summary>
        [Test]
        public void AfterASwitch_FallingBehindCannotEndTheEpisode_DuringTheGrace()
        {
            MotionClip walk = Load("Walk"), idle = Load("Idle");
            agent.MaxDrift = 2f;
            agent.Reference = new MotionReference(walk, Vector3.zero, 0f, 0.4f);
            body.SetPose(agent.Reference, 0f);

            agent.SwitchGrace = 0f;
            agent.SwitchClip(idle);
            Assert.IsFalse(agent.InGrace, "0 = no grace");

            agent.SwitchGrace = 2f;
            agent.SwitchClip(walk);
            Assert.IsTrue(agent.InGrace);
            agent.Reference.Advance(2f);                                      // the clip walks 3 m on, the body stays
            Assert.Greater(agent.Drift, 2f);
            Assert.IsFalse(agent.FellBehind, "not during the grace");
            agent.FollowBody(0.02f);
            Assert.Less(agent.Drift, 0.01f, "during the grace the clip stays with the body");
        }

        /// <summary>
        /// motor_steer_seed2 learned to start but survived only about 2 in 3 stops: the idle clip is a still pose, so
        /// nothing showed how to brake from 1.5 m/s. Standing from a walk now plays Mixamo's Run To Stop from where it
        /// has slowed to the walking speed, then the idle clip.
        /// </summary>
        [Test]
        public void Stand_FromAWalk_PlaysTheStopClipFromWalkingSpeed_ThenTheIdleClip()
        {
            MotionClip walk = Load("Walk"), idle = Load("Idle"), stop = Load("Stop");
            Assert.AreSame(stop, agent.stopMotion, "the prefab has the stop clip");
            float entry = stop.TimeAtSpeed(walk.Speed);
            Assert.That(entry, Is.InRange(0.1f, 0.5f), "Run To Stop slows from about 2.8 m/s to the walking speed early on");

            agent.Reference = new MotionReference(walk, Vector3.zero, 0f, 0.4f);
            agent.TargetSpeed = walk.Speed;
            body.SetPose(agent.Reference, 0f);
            agent.Stand();
            Assert.AreSame(stop, agent.Reference.clip);
            Assert.GreaterOrEqual(agent.Reference.Time, entry - 1e-4f, "starts no earlier than the walking speed");
            Assert.AreEqual(0f, agent.TargetSpeed, "the command is to stand");

            agent.Reference.Advance(stop.Length);                            // the stop clip is over
            agent.UpdateCommand(0.02f);
            Assert.AreSame(idle, agent.Reference.clip, "then the idle clip");
            Assert.AreEqual(0f, agent.TargetSpeed);

            agent.Walk();
            Assert.AreSame(walk, agent.Reference.clip);
            Assert.AreEqual(walk.Speed, agent.TargetSpeed, 1e-4f);
        }

        [Test]
        public void SwitchingClips_PicksUpTheNewClipAtItsClosestPose()
        {
            MotionClip walk = Load("Walk");
            float t = walk.Length * 0.3f;
            Assert.AreEqual(t, walk.ClosestTime(walk, t), 1.5f / walk.frameRate, "a clip is closest to itself");
            float fromIdle = walk.ClosestTime(Load("Idle"), 0f);
            Assert.That(fromIdle, Is.InRange(0f, walk.Length));
        }
    }
}
