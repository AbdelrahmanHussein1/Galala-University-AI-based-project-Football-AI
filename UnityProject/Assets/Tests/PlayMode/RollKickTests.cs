using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Text;
using FootballArena.Motor;
using NUnit.Framework;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Unity.MLAgents.SideChannels;
using UnityEngine;
using UnityEngine.TestTools;
using Object = UnityEngine.Object;

namespace FootballArena.Tests
{
    /// <summary>
    /// The rolling-ball kick (rollkick, experiments/continuous/close_control.md step 3): off it changes nothing; the ball's
    /// predicted place agrees with the physics; the clip's strike meets a rolling ball; training's rolling starts; the
    /// player's kick window is judged at the meeting point; one team can have it without the other.
    /// </summary>
    public class RollKickTests
    {
        const string PrefabPath = "Assets/Characters/Footballer/HumanoidKickWhite.prefab";
        const float BallRadius = 0.11f;
        GameObject root, ground, ballGo;
        HumanoidBody body;
        HumanoidKickAgent agent;
        BallTouch ball;
        bool savedFlowKick, savedFlowOut;
        readonly List<GameObject> made = new List<GameObject>();
        readonly List<string> parameters = new List<string>();

        static T Asset<T>(string path) where T : Object
        {
            T asset = null;
#if UNITY_EDITOR
            asset = UnityEditor.AssetDatabase.LoadAssetAtPath<T>(path);
#endif
            Assert.IsNotNull(asset, path);
            return asset;
        }

        /// <summary>The pitch and the ball as the training and match scenes make them (grass, the ball's material and dampings).</summary>
        [SetUp]
        public void SetUp()
        {
            savedFlowKick = HumanoidKickAgent.FlowKick;
            savedFlowOut = HumanoidPlayer.FlowOut;
            HumanoidKickAgent.FlowKick = true;                  // as matches play
            ground = GameObject.CreatePrimitive(PrimitiveType.Cube);
            ground.transform.localScale = new Vector3(60f, 1f, 60f);
            ground.transform.position = new Vector3(0f, -0.5f, 0f);
            ground.AddComponent<TrainingGround>();
            ground.GetComponent<Collider>().sharedMaterial = Asset<PhysicsMaterial>("Assets/Characters/Footballer/Materials/Grass.physicMaterial");

            ballGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            ballGo.transform.localScale = Vector3.one * 0.22f;
            ballGo.transform.position = new Vector3(20f, BallRadius, 20f);
            ballGo.GetComponent<SphereCollider>().sharedMaterial = Asset<PhysicsMaterial>("Assets/Characters/Footballer/Materials/KickBall.physicMaterial");
            var rb = ballGo.AddComponent<Rigidbody>();
            rb.mass = 0.43f;
            rb.linearDamping = 0.2f;
            rb.angularDamping = 0.8f;
            rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
            ball = ballGo.AddComponent<BallTouch>();

            root = Object.Instantiate(Asset<GameObject>(PrefabPath));
            foreach (var r in root.GetComponentsInChildren<DecisionRequester>()) Object.DestroyImmediate(r);
            body = root.GetComponent<HumanoidBody>();
            agent = root.GetComponent<HumanoidKickAgent>();
            body.ResetPose(Vector3.zero, 0f);
            ball.body = body;
            agent.ball = ball;
            agent.Commanded = true;
        }

        [TearDown]
        public void TearDown()
        {
            HumanoidKickAgent.FlowKick = savedFlowKick;
            HumanoidPlayer.FlowOut = savedFlowOut;
            foreach (string key in parameters) Parameters().Remove(key);     // the parameters outlive a test: the Academy keeps them
            parameters.Clear();
            foreach (GameObject go in made) if (go != null) Object.DestroyImmediate(go);
            made.Clear();
            Object.DestroyImmediate(root);
            Object.DestroyImmediate(ground);
            Object.DestroyImmediate(ballGo);
        }

        // ---- helpers ----

        static Vector3 Flat(Vector3 v) => new Vector3(v.x, 0f, v.z);
        static float Apart(Vector3 a, Vector3 b) => Vector3.Distance(Flat(a), Flat(b));

        void Roll(Vector3 from, Vector3 velocity)
        {
            ball.ResetTo(from);
            ball.Rb.linearVelocity = velocity;
            ball.Rb.angularVelocity = Vector3.Cross(Vector3.up, velocity) / BallRadius;
        }

        static object Channel()
        {
            var environment = Academy.Instance.EnvironmentParameters;
            return typeof(EnvironmentParameters).GetField("m_Channel", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(environment);
        }

        static IDictionary Parameters()
        {
            object channel = Channel();
            return (IDictionary)channel.GetType().GetField("m_Parameters", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(channel);
        }

        /// <summary>An environment parameter, delivered as the trainer's side channel delivers it.</summary>
        void Set(string key, float value)
        {
            var bytes = new MemoryStream();
            var writer = new BinaryWriter(bytes);
            writer.Write(key.Length);
            writer.Write(Encoding.ASCII.GetBytes(key));
            writer.Write(0);                                    // a float
            writer.Write(value);
            object channel = Channel();
            channel.GetType().GetMethod("OnMessageReceived", BindingFlags.NonPublic | BindingFlags.Instance)
                .Invoke(channel, new object[] { new IncomingMessage(bytes.ToArray()) });
            parameters.Add(key);
        }

        // ---- off = as before ----

        [Test]
        public void Off_OrStill_AKickIsPlacedOnTheBallWhereItLies_ExactlyAsBefore()
        {
            Assert.IsFalse(agent.meetRollingBall, "off by default");
            Assert.IsTrue(typeof(HumanoidKickAgent).GetField("meetRollingBall").IsNotSerialized);
            Vector3 at = new Vector3(3f, BallRadius, -2f), target = new Vector3(-7f, 0f, 8f);
            foreach (var (on, velocity) in new[] { (false, new Vector3(1f, 0f, 0.4f)), (false, Vector3.zero), (true, new Vector3(0.04f, 0f, 0f)), (true, Vector3.zero) })
                foreach (bool walkIn in new[] { true, false })
                {
                    agent.meetRollingBall = on;
                    Roll(at, velocity);
                    agent.StartKick(target, 8f, 0f, walkIn);
                    // as StartKick did before rollkick: the clip around the ball's own place, facing the target from it
                    float start = walkIn ? HumanoidKickAgent.WalkInStartTime : 0f;
                    Vector3 b = ball.Position;
                    float yaw = Quaternion.LookRotation(Flat(target - b).normalized).eulerAngles.y;
                    Vector3 spot = HumanoidKickAgent.KickSpot(agent.Reference.clip, b, yaw, start);
                    var expected = new MotionReference(agent.Reference.clip, new Vector3(spot.x, b.y - BallRadius, spot.z), yaw, start);
                    string what = $"on {on}, velocity {velocity}, walkIn {walkIn}";
                    void Same()
                    {
                        for (int i = 0; i < expected.Positions.Length; i++)
                        {
                            Assert.IsTrue(expected.Positions[i].Equals(agent.Reference.Positions[i]), $"{what}: part {i} position");
                            Assert.IsTrue(expected.Rotations[i].Equals(agent.Reference.Rotations[i]), $"{what}: part {i} rotation");
                        }
                    }
                    Same();
                    agent.ReleaseHoldIfNear();                   // and it stays there, while the body is still far off
                    Same();
                }
        }

        // ---- the prediction ----

        [UnityTest]
        public IEnumerator BallAfter_AgreesWithARolledBallInThePhysics_Within3Centimetres()
        {
            var report = new StringBuilder("rolling ball, predicted and measured metres:");
            float worst = 0f;
            foreach (float speed in new[] { 0.3f, 0.6f, 1.2f })
            {
                yield return new WaitForFixedUpdate();
                Vector3 from = new Vector3(10f, BallRadius, -20f), velocity = Vector3.forward * speed;
                Roll(from, velocity);
                int step = 0;
                foreach (float seconds in new[] { 0.5f, 1f, 2f })
                {
                    for (; step < Mathf.RoundToInt(seconds / Time.fixedDeltaTime); step++) yield return new WaitForFixedUpdate();
                    float predicted = Apart(HumanoidKickAgent.BallAfter(from, velocity, seconds), from);
                    float measured = Apart(ball.Position, from);
                    worst = Mathf.Max(worst, Mathf.Abs(predicted - measured));
                    report.Append($"\n  {speed} m/s after {seconds} s: BallAfter {predicted:0.000}, physics {measured:0.000} (speed {ball.Rb.linearVelocity.magnitude:0.000}), "
                                  + $"brain's RollDistance {ScriptedFootballBrain.RollDistance(speed, seconds):0.000}");
                }
            }
            Debug.Log(report.ToString());
            Assert.Less(worst, 0.03f, report.ToString());
        }

        // ---- the clip's strike meets the rolling ball ----

        /// <summary>
        /// A body that walks as reckoned (MeetWalkSpeed): moved by hand toward the clip's start until the hold is released, then on toward where the
        /// clip has its hips at the strike; the clip moves as in a kick (hold, flow lead). How far the ball is from the strike point when it strikes.
        /// </summary>
        IEnumerator Strike(Vector3 ballAt, Vector3 velocity, Vector3 target, bool meet, Action<float> miss,
                           bool reaim = false, float walk = HumanoidKickAgent.MeetWalkSpeed)
        {
            foreach (Segment s in body.segments) s.rb.isKinematic = true;                     // moved by hand
            foreach (Collider c in root.GetComponentsInChildren<Collider>(true)) c.enabled = false;      // and nothing of it touches the ball
            float yaw = Quaternion.LookRotation(Flat(target - ballAt)).eulerAngles.y;
            Vector3 spot = HumanoidKickAgent.KickSpot(agent.shotMotion, ballAt, yaw, HumanoidKickAgent.WalkInStartTime);
            Vector3 hips = spot - Quaternion.Euler(0f, yaw, 0f) * Vector3.forward * 1.2f;       // a walk-in from 1.2 m behind the spot
            // ResetPose puts the feet where asked and the hips a few centimetres ahead of them: the body is moved by its hips
            void Stand(Vector3 at, float facing) => body.ResetPose(at - Quaternion.Euler(0f, facing, 0f) * Flat(body.segments[0].startPosition), facing);
            Stand(hips, yaw);
            Assert.Less(Apart(body.Root.position, hips), 0.002f, "the hips are where they were put");
            yield return new WaitForFixedUpdate();
            Roll(ballAt, velocity);
            agent.meetRollingBall = meet;
            agent.reaimRollingBall = reaim;
            agent.StartKick(target, 8f, 0f, true);
            var p = new Vector3[agent.Reference.clip.segmentCount];
            var r = new Quaternion[agent.Reference.clip.segmentCount];
            int steps = 0, released = -1;
            for (int i = 0; i < 600 && agent.Reference.Time < agent.Reference.clip.strikeTime; i++)
            {
                yield return new WaitForFixedUpdate();
                steps++;
                agent.ReleaseHoldIfNear();
                agent.ReaimIfDue();
                if (released < 0 && !agent.HoldReference) released = steps;
                Vector3 toward = agent.Reference.Positions[0];
                if (!agent.HoldReference)
                {
                    agent.Reference.clip.Sample(agent.Reference.clip.strikeTime, p, r);
                    toward = agent.Reference.ToWorld(p[0]);
                }
                Vector3 at = Vector3.MoveTowards(Flat(body.Root.position), Flat(toward), walk * Time.fixedDeltaTime);
                Stand(at, agent.Reference.Yaw);
                agent.StepImitation();
            }
            Assert.GreaterOrEqual(agent.Reference.Time, agent.Reference.clip.strikeTime, "the clip reached its strike");
            Debug.Log($"strike test: meet {meet}, reaim {reaim}, walking {walk}, released after {released * Time.fixedDeltaTime:0.00} s, struck after {steps * Time.fixedDeltaTime:0.00} s, "
                      + $"ball {ball.Position:F2}, strike point {agent.Reference.ToWorld(agent.Reference.clip.ballPosition):F2}");
            miss(Apart(ball.Position, agent.Reference.ToWorld(agent.Reference.clip.ballPosition)));
        }

        [UnityTest]
        public IEnumerator TheClipsStrike_MeetsARollingBall_AwayTowardAndAcross()
        {
            var report = new StringBuilder("strike miss (m), meeting point / today's placement:");
            foreach (var (name, velocity, ahead) in new[] { ("away", new Vector3(0f, 0f, 0.6f), 0f), ("toward", new Vector3(0f, 0f, -0.9f), 1.5f),
                                                             ("across", new Vector3(0.9f, 0f, 0f), 0f) })
            {
                float with = -1f, without = -1f;
                Vector3 ballAt = new Vector3(0f, BallRadius, ahead), target = new Vector3(0f, 0f, ahead + 15f);
                yield return Strike(ballAt, velocity, target, true, d => with = d);
                yield return Strike(ballAt, velocity, target, false, d => without = d);
                report.Append($"\n  {name}: {with:0.000} / {without:0.000}");
                Assert.Less(with, 0.15f, $"{name}: the ball is at the strike point; {report}");
                Assert.Greater(without, 0.4f, $"{name}: without it the ball has gone; {report}");
            }
            Debug.Log(report.ToString());
        }

        // ---- continued re-aiming after the release ----

        static readonly (string name, Vector3 velocity, float ahead)[] Rolls =
            { ("away", new Vector3(0f, 0f, 0.6f), 0f), ("toward", new Vector3(0f, 0f, -0.9f), 1.5f), ("across", new Vector3(0.9f, 0f, 0f), 0f) };

        [UnityTest]
        public IEnumerator TheReaimedClipsStrike_MeetsARollingBall_AlsoWhenTheBodyWalksFasterThanReckoned()
        {
            var report = new StringBuilder("re-aimed strike miss (m), walking as reckoned; then at 1.1 m/s, re-aimed / not:");
            foreach (var (name, velocity, ahead) in Rolls)
            {
                Vector3 ballAt = new Vector3(0f, BallRadius, ahead), target = new Vector3(0f, 0f, ahead + 15f);
                float reckoned = -1f, fast = -1f, plain = -1f;
                yield return Strike(ballAt, velocity, target, true, d => reckoned = d, true);
                yield return Strike(ballAt, velocity, target, true, d => fast = d, true, 1.1f);
                yield return Strike(ballAt, velocity, target, true, d => plain = d, false, 1.1f);
                report.Append($"\n  {name}: {reckoned:0.000}; {fast:0.000} / {plain:0.000}");
                Assert.Less(reckoned, 0.15f, $"{name}, as reckoned: {report}");
                Assert.Less(fast, 0.08f, $"{name}, walking faster: {report}");
                if (name == "across") Assert.Greater(plain, 0.08f, $"{name}: without re-aiming the faster body strikes beside the ball; {report}");
            }
            Debug.Log(report.ToString());
        }

        Vector3[] Pose() => (Vector3[])agent.Reference.Positions.Clone();

        bool Unmoved(Vector3[] pose)
        {
            for (int i = 0; i < pose.Length; i++)
                if (!pose[i].Equals(agent.Reference.Positions[i])) return false;
            return true;
        }

        /// <summary>A kick clip waiting at its start, its body (moved by hand) this far behind the kick spot: near enough to release it at once.</summary>
        void Released(Vector3 velocity, float behind, bool meet, bool reaim)
        {
            Vector3 ballAt = new Vector3(0f, BallRadius, 0f), target = new Vector3(0f, 0f, 15f);
            foreach (Segment s in body.segments) s.rb.isKinematic = true;
            Roll(ballAt, velocity);
            agent.meetRollingBall = meet;
            agent.reaimRollingBall = reaim;
            agent.StartKick(target, 8f, 0f, true);
            // while it waits the clip is placed by where the body is, so stand behind it again until it holds still
            for (int i = 0; i < 5 && agent.HoldReference; i++)
            {
                Stand(agent.Reference.Positions[0] - Quaternion.Euler(0f, agent.Reference.Yaw, 0f) * Vector3.forward * behind);
                agent.ReleaseHoldIfNear();
            }
            Assert.IsFalse(agent.HoldReference, "released");
        }

        void Stand(Vector3 hips) => body.ResetPose(Flat(hips) - Quaternion.Euler(0f, agent.Reference.Yaw, 0f) * Flat(body.segments[0].startPosition), agent.Reference.Yaw);

        [Test]
        public void Reaim_Off_OrWithoutAMeetingKick_TheClipStaysWhereTheReleasePutIt_AndOnItMovesUntilTheLimit()
        {
            Assert.IsFalse(agent.reaimRollingBall, "off by default");
            Assert.IsTrue(typeof(HumanoidKickAgent).GetField("reaimRollingBall").IsNotSerialized);
            Vector3 rolling = new Vector3(0.9f, 0f, 0f);
            foreach (var (meet, reaim, velocity) in new[] { (true, false, rolling), (false, true, rolling), (true, true, Vector3.zero) })
            {
                Released(velocity, 0.8f, meet, reaim);
                Vector3[] pose = Pose();
                agent.ReaimIfDue();
                Assert.IsTrue(Unmoved(pose), $"meet {meet}, reaim {reaim}, velocity {velocity}");
            }

            Released(rolling, 0.8f, true, true);
            Vector3[] released = Pose();
            float time = agent.Reference.Time, waited = agent.FlowWaited;
            float was = agent.Reference.ToWorld(agent.Reference.clip.ballPosition).x;
            Stand(body.Root.position - Vector3.forward * 0.4f);           // further behind than the release reckoned with
            agent.ReaimIfDue();
            Assert.IsFalse(Unmoved(released), "moved on with the ball");
            Assert.AreEqual(time, agent.Reference.Time, "its clip time stays");
            Assert.AreEqual(waited, agent.FlowWaited, "and the wait used");
            Vector3 strike = agent.Reference.ToWorld(agent.Reference.clip.ballPosition);
            Assert.Greater(strike.x, was + 0.1f, "further along the roll");
            Assert.Less(Mathf.Abs(strike.z), 0.01f, "on the ball's path");
            Assert.Less(Mathf.Abs(Mathf.DeltaAngle(agent.Reference.Yaw, Quaternion.LookRotation(Flat(agent.TargetPoint - strike)).eulerAngles.y)), 0.1f, "facing the target");

            // the ball about to arrive and the body on the kick spot: less than the limit is left, the clip stays for good
            Roll(new Vector3(strike.x, BallRadius, strike.z) - rolling * 0.13f, rolling);
            Stand(agent.Reference.Positions[0]);
            Vector3[] near = Pose();
            agent.ReaimIfDue();
            Assert.IsTrue(Unmoved(near), "under the limit");
            Stand(agent.Reference.Positions[0] - Vector3.forward * 0.8f);
            agent.ReaimIfDue();
            Assert.IsTrue(Unmoved(near), "and it is not taken up again");
        }

        [Test]
        public void Reaim_TheFlowLeadStillWaitsForTheBody_OnTheMovedLine_AndStillEndsAfterFlowMaxWait()
        {
            Released(new Vector3(0.9f, 0f, 0f), 0.6f, true, true);       // the body stays there: the clip has to give up waiting
            float time = agent.Reference.Time, waited = 0f;
            Vector3[] released = Pose();
            var spot = typeof(HumanoidKickAgent).GetField("flowSpot", BindingFlags.NonPublic | BindingFlags.Instance);
            var sample = new Vector3[agent.Reference.clip.segmentCount];
            var turns = new Quaternion[agent.Reference.clip.segmentCount];
            int steps = 0;
            for (; steps < 200 && agent.Reference.Time < agent.Reference.clip.strikeTime; steps++)
            {
                agent.ReaimIfDue();
                agent.StepImitation();
                Assert.GreaterOrEqual(agent.FlowWaited, waited, "re-aiming does not restart the wait");
                waited = agent.FlowWaited;
                if (waited <= HumanoidKickAgent.FlowMaxWait) Assert.AreEqual(time, agent.Reference.Time, "waiting");
                agent.Reference.clip.Sample(HumanoidKickAgent.FlowStartTime, sample, turns);
                Assert.Less(Apart((Vector3)spot.GetValue(agent), agent.Reference.ToWorld(sample[0])), 1e-4f, "the flow line moved with the clip");
            }
            Assert.IsFalse(Unmoved(released), "it was aimed on");
            Assert.GreaterOrEqual(agent.Reference.Time, agent.Reference.clip.strikeTime, "the clip reached its strike");
            Assert.Less(agent.FlowWaited, HumanoidKickAgent.FlowMaxWait + 2f * Time.fixedDeltaTime);
            Assert.Less(steps * Time.fixedDeltaTime, HumanoidKickAgent.FlowMaxWait + 0.3f);
        }

        // ---- training's rolling starts ----

        [Test]
        public void Parameters_RollTheBallInSoThatBodyAndBallMeet_AndOffLeaveTheEpisodeAlone()
        {
            agent.Commanded = false;
            Set("kick_imitation", 1e-9f);
            Set("kick_walk_in", 1f);
            Set("kick_walk_in_min", 0.3f);
            Set("kick_walk_in_max", 1.6f);
            Set("kick_walk_in_angle", 40f);

            // no share: the ball lies still, and not one random number more is drawn
            UnityEngine.Random.InitState(7);
            agent.OnEpisodeBegin();
            float next = UnityEngine.Random.value;
            Vector3 lay = ball.Position;
            Set("kick_ball_roll_max", 1.2f);
            UnityEngine.Random.InitState(7);
            agent.OnEpisodeBegin();
            Assert.AreEqual(next, UnityEngine.Random.value, "the same draws as before");
            Assert.IsTrue(lay.Equals(ball.Position));
            Assert.IsFalse(agent.RolledIn);
            Assert.AreEqual(0f, ball.Rb.linearVelocity.magnitude);

            Set("kick_ball_roll_share", 1f);
            for (int episode = 0; episode < 40; episode++)
            {
                agent.OnEpisodeBegin();
                Assert.IsTrue(agent.RolledIn);
                Vector3 v = ball.Rb.linearVelocity;
                Assert.That(v.magnitude, Is.InRange(0.3f - 1e-3f, 1.2f + 1e-3f));
                Assert.Less(Vector3.Distance(ball.Rb.angularVelocity, Vector3.Cross(Vector3.up, v) / BallRadius), 1e-2f, "matching spin");
                Assert.Greater(Apart(ball.Position, body.Root.position), 0.4f, "clear of the body");
                float time = HumanoidKickAgent.TimeToStrike(body.Root.position, agent.Reference.Positions[0], agent.Reference.clip, agent.Reference.Time);
                Vector3 strike = agent.Reference.ToWorld(agent.Reference.clip.ballPosition);
                Assert.Less(Apart(HumanoidKickAgent.BallAfter(ball.Position, v, time), strike), 0.02f, "rolled from there it is met at the strike");
                Vector3 toTarget = Flat(agent.TargetPoint - strike);
                Assert.Less(Mathf.Abs(Mathf.DeltaAngle(agent.Reference.Yaw, Quaternion.LookRotation(toTarget).eulerAngles.y)), 0.1f, "facing the target from there");
            }

            // re-aiming on: the same start, nothing more drawn
            UnityEngine.Random.InitState(11);
            agent.OnEpisodeBegin();
            var start = (ball.Position, ball.Rb.linearVelocity, body.Root.position, UnityEngine.Random.value);
            Set("kick_ball_roll_reaim", 1f);
            UnityEngine.Random.InitState(11);
            agent.OnEpisodeBegin();
            Assert.AreEqual(start, (ball.Position, ball.Rb.linearVelocity, body.Root.position, UnityEngine.Random.value));

            // the drill's comparison: the same roll, the clip left on the ball where the roll starts
            Set("kick_ball_roll_meet", 0f);
            agent.OnEpisodeBegin();
            Assert.Less(Apart(agent.Reference.ToWorld(agent.Reference.clip.ballPosition), ball.Position), 0.01f);
        }

        [Test]
        public void DrillSeed_GivesEveryKickersNthEpisodeTheSameStart()
        {
            agent.Commanded = false;
            Set("kick_imitation", 1e-9f);
            Set("kick_walk_in", 1f);
            Set("kick_ball_roll_share", 1f);
            Set("kick_ball_roll_max", 1.2f);
            Set("kick_drill_seed", 5f);
            FieldInfo number = typeof(HumanoidKickAgent).GetField("episodeNumber", BindingFlags.NonPublic | BindingFlags.Instance);
            (Vector3, Vector3, Vector3) Start(int episode, int scramble)
            {
                number.SetValue(agent, episode);
                UnityEngine.Random.InitState(scramble);
                agent.OnEpisodeBegin();
                return (ball.Position, ball.Rb.linearVelocity, body.Root.position);
            }
            var first = Start(0, 1);
            Assert.AreEqual(first, Start(0, 2), "whatever was drawn before");
            Assert.AreNotEqual(first, Start(1, 1), "another episode, another start");
        }

        // ---- the player's kick window, at the meeting point ----

        HumanoidPlayer MakePlayer()
        {
            var trained = agent;
            MotionClip[] motions = trained.motions;
            MotionClip stop = trained.stopMotion, pass = trained.passMotion, shot = trained.shotMotion;
            Object.DestroyImmediate(trained);
            Object.DestroyImmediate(root.GetComponent<BehaviorParameters>());

            var walkGo = new GameObject("Walk");
            walkGo.SetActive(false);
            walkGo.transform.SetParent(root.transform, false);
            var walker = walkGo.AddComponent<HumanoidAgent>();
            walker.body = body; walker.motions = motions; walker.stopMotion = stop; walker.Commanded = true;
            Policy(walkGo, HumanoidAgent.ObservationSize(body.segments.Count, body.JointedCount));

            var kickGo = new GameObject("Kick");
            kickGo.SetActive(false);
            kickGo.transform.SetParent(root.transform, false);
            var kicker = kickGo.AddComponent<HumanoidKickAgent>();
            kicker.body = body; kicker.motions = motions; kicker.ball = ball; kicker.passMotion = pass; kicker.shotMotion = shot; kicker.Commanded = true;
            Policy(kickGo, HumanoidKickAgent.KickObservationSize(body.segments.Count, body.JointedCount));
            agent = kicker;

            root.SetActive(false);                               // the fields first, then Awake
            var player = root.AddComponent<HumanoidPlayer>();
            player.body = body; player.walker = walker; player.kicker = kicker;
            root.SetActive(true);
            player.UseWalker();
            return player;
        }

        void Policy(GameObject go, int observations)
        {
            var bp = go.GetComponent<BehaviorParameters>();
            bp.BehaviorName = "RollTest";
            bp.BrainParameters.VectorObservationSize = observations;
            bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(body.ActionCount);
            bp.BehaviorType = BehaviorType.HeuristicOnly;
        }

        [UnityTest]
        public IEnumerator Player_JudgesTheKickWindowAtTheMeetingPoint_OnlyWithRollKickOn_AndKeepsTheKickWhileTheBallRolls()
        {
            HumanoidPlayer player = MakePlayer();
            player.walkInKicks = false;                          // the window at the clip's own start: within 0.8 m of the kick spot
            Vector3 ballAt = new Vector3(0f, BallRadius, 3f), velocity = new Vector3(1.2f, 0f, 0f), target = new Vector3(0f, 0f, 18f);
            MotionClip clip = player.kicker.ClipFor(8f);
            Vector3 SpotFor(Vector3 b) => HumanoidKickAgent.KickSpot(clip, b, Quaternion.LookRotation(Flat(target - b)).eulerAngles.y, 0f);

            // where the ball will be, met from there: solve once from a guess, then stand on that spot facing the kick
            Vector3 meet = ballAt;
            for (int i = 0; i < 20; i++) meet = HumanoidKickAgent.MeetingPoint(SpotFor(meet) - Vector3.forward * 0.7f, ballAt, velocity, target, clip, 0f);
            Vector3 hips = SpotFor(meet) - Vector3.forward * 0.7f;
            Assert.Greater(Apart(SpotFor(ballAt), hips), HumanoidPlayer.KickSpotTolerance, "the two kick spots are apart");
            body.ResetPose(hips, Quaternion.LookRotation(Flat(target - meet)).eulerAngles.y);
            Roll(ballAt, velocity);

            Assert.IsFalse(player.CanKick(ball.Position, target, 8f), "off: judged on the ball where it lies");
            Assert.IsFalse(player.TryMeet(ball.Position, velocity, target, 8f, out _), "off: no meeting point");
            player.rollKickMax = 1.3f;
            Assert.IsTrue(player.TryMeet(ball.Position, velocity, target, 8f, out Vector3 found));
            Assert.Less(Apart(found, meet), 0.05f);
            Assert.IsTrue(player.CanKick(ball.Position, target, 8f), "on: judged where they will meet");
            body.ResetPose(SpotFor(ballAt), Quaternion.LookRotation(Flat(target - ballAt)).eulerAngles.y);
            Assert.IsFalse(player.CanKick(ball.Position, target, 8f), "on: standing on the ball's present kick spot is not enough");
            ball.Rb.linearVelocity = Vector3.zero;
            Assert.IsFalse(player.TryMeet(ball.Position, Vector3.zero, target, 8f, out _));
            Assert.IsTrue(player.CanKick(ball.Position, target, 8f), "a still ball: as before");

            // the kick is not called off because its own ball rolls on; without rollkick it is
            HumanoidPlayer.FlowOut = false;
            foreach (Segment s in body.segments) s.rb.isKinematic = true;
            foreach (bool rolling in new[] { true, false })
            {
                player.rollKickMax = rolling ? 1.3f : 0f;
                player.rollReaim = true;
                body.ResetPose(new Vector3(-10f, 0f, -10f), 0f);
                yield return new WaitForFixedUpdate();
                Roll(ballAt, velocity);
                player.UseKicker(target, 8f, false);
                Assert.AreEqual(rolling, player.kicker.meetRollingBall);
                Assert.AreEqual(rolling, player.kicker.reaimRollingBall, "re-aiming only with rollkick");
                for (int i = 0; i < 75; i++) yield return new WaitForFixedUpdate();       // 1.5 s: the ball is 1.4 m on
                Assert.AreEqual(rolling, player.Kicking, $"rollkick {rolling}");
                player.UseWalker();
            }
        }

        // ---- one team ----

        /// <summary>A stub that meets a rolling ball at a given place.</summary>
        class RollingStub : StubPlayer, IMeetsRollingBall
        {
            public Vector3 MeetAt;
            public int Asked;
            public RollingStub(Team team, Vector3 at) : base(team, at) { }
            public bool TryMeet(Vector3 ball, Vector3 velocity, Vector3 target, float ballSpeed, out Vector3 point) { Asked++; point = MeetAt; return true; }
        }

        ScriptedFootballBrain Brain()
        {
            var go = new GameObject("RollMatch");
            made.Add(go);
            return go.AddComponent<HumanoidMatch>().Brain;
        }

        static RollingStub Attacking(ScriptedFootballBrain brain, Team team, Vector3 at, Vector3 ball, Vector3 velocity, Vector3 meet, bool canKick)
        {
            var p = new RollingStub(team, at) { MeetAt = meet, KickPossible = canKick };
            var plan = new ScriptedFootballBrain.KickPlan { target = Flat(ScriptedFootballBrain.GoalOf(team)).normalized * 8f, speed = 8f, pass = true };
            brain.Attack(p, plan, ball, velocity, new IFootballPlayer[] { p });
            return p;
        }

        [Test]
        public void OneTeam_AsksForARollingBall_AndApproachesItsMeetingPoint_TheOtherPlaysAsBefore()
        {
            foreach (Team with in new[] { Team.Blue, Team.Orange })
            {
                Team other = with.Other();
                ScriptedFootballBrain brain = Brain();
                brain.rollKick = 1.2f;
                brain.rollKickTeam = with;
                Assert.AreEqual(1.2f, brain.KickSpeedLimit(with), 1e-6f);
                Assert.AreEqual(brain.maxKickBallSpeed, brain.KickSpeedLimit(other));
                Assert.AreEqual(brain.maxKickBallSpeed, brain.WhatIfKickLimit(with), "not the what-if cheat");
                Vector3 ballAt = Vector3.zero, velocity = new Vector3(0.9f, 0f, 0f), meet = new Vector3(2f, 0f, 0f);
                Vector3 behind = -Flat(ScriptedFootballBrain.GoalOf(with)).normalized;
                Assert.AreEqual(1, Attacking(brain, with, ballAt + behind, ballAt, velocity, meet, true).Kicks, "the team with it kicks the rolling ball");
                Vector3 otherBehind = -Flat(ScriptedFootballBrain.GoalOf(other)).normalized;
                RollingStub without = Attacking(Brain(), other, ballAt + otherBehind, ballAt, velocity, meet, true);
                RollingStub theirs = Attacking(brain, other, ballAt + otherBehind, ballAt, velocity, meet, true);
                Assert.AreEqual(0, theirs.Kicks, "the other team does not");
                Assert.AreEqual(0, theirs.Asked, "and is not asked for a meeting point");
                Assert.AreEqual(without.SteeredTo, theirs.SteeredTo, "it moves as with rollkick off");

                // not yet in the window: it goes to the meeting point as to a still ball lying there
                Vector3 far = behind * 4f - new Vector3(1f, 0f, 0f);
                RollingStub walking = Attacking(brain, with, far, ballAt, velocity, meet, false);
                RollingStub still = Attacking(Brain(), with, far, meet, Vector3.zero, meet, false);
                Assert.Greater(walking.Asked, 0);
                Assert.IsNotNull(walking.SteeredTo);
                Assert.AreEqual(still.SteeredTo.Value, walking.SteeredTo.Value, 0.5f);
            }
        }

        [Test]
        public void Flags_SwitchRollKickOnForTheNamedTeamsPlayers_AndTheCheatStaysOnItsOwnLimit()
        {
            var go = new GameObject("RollFlags");
            made.Add(go);
            var match = go.AddComponent<HumanoidMatch>();
            var off = new GameObject("Players");
            off.SetActive(false);                                // no Awake: only what the flags read and write
            made.Add(off);
            foreach (Team team in new[] { Team.Blue, Team.Orange })
            {
                var holder = new GameObject(team.ToString());
                holder.transform.SetParent(off.transform);
                var player = holder.AddComponent<HumanoidPlayer>();
                player.team = team;
                match.players.Add(player);
            }
            HumanoidPlayer white = match.players[0], red = match.players[1];
            Assert.Zero(match.Brain.rollKick);
            MatchEvalRunner.ApplyFlags(match, "");
            Assert.Zero(white.rollKickMax + red.rollKickMax, "off by default");
            foreach (string field in new[] { "rollKickMax", "rollReaim" }) Assert.IsTrue(typeof(HumanoidPlayer).GetField(field).IsNotSerialized);
            MatchEvalRunner.ApplyFlags(match, "rollreaim");
            Assert.IsFalse(white.rollReaim || red.rollReaim, "nothing without rollkick");
            match.Brain.rollReaim = false;

            MatchEvalRunner.ApplyFlags(match, "rollkickteam=red,rollkick=1.2");
            Assert.AreEqual(0f, white.rollKickMax);
            Assert.AreEqual(1.2f, red.rollKickMax);
            Assert.AreEqual(match.Brain.maxKickBallSpeed, match.Brain.KickSpeedLimit(Team.Blue));
            Assert.AreEqual(1.2f, match.Brain.KickSpeedLimit(Team.Orange));
            Assert.AreEqual(match.Brain.maxKickBallSpeed, match.Brain.WhatIfKickLimit(Team.Orange));

            Assert.IsFalse(white.rollReaim || red.rollReaim, "rollkick alone does not re-aim");
            MatchEvalRunner.ApplyFlags(match, "rollkickteam=red,rollkick=1.2,rollreaim");
            Assert.IsFalse(white.rollReaim);
            Assert.IsTrue(red.rollReaim);

            match.Brain.rollKickTeam = null;
            MatchEvalRunner.ApplyFlags(match, "rollkick=0.9");
            Assert.AreEqual(0.9f, white.rollKickMax);
            Assert.AreEqual(0.9f, red.rollKickMax);
            Assert.Throws<ArgumentException>(() => MatchEvalRunner.ApplyFlags(match, "rollkickteam=blue"));
            match.players.Clear();
        }
    }
}
