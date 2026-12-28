using System.Collections.Generic;
using FootballArena.Motor;
using NUnit.Framework;
using Unity.MLAgents;
using UnityEngine;

namespace FootballArena.Tests
{
    /// <summary>The left-right mirror of the kicker (HumanoidMirror): observations, actions, clips, and the player's choice of foot. No training.</summary>
    public class HumanoidMirrorTests
    {
        const string PrefabPath = "Assets/Characters/Footballer/HumanoidKickWhite.prefab";
        GameObject root, ground, ballGo, playerGo;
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
            HumanoidPlayer.Feet = HumanoidPlayer.FootMode.Right;
            HumanoidPlayer.LeftHandOverPhaseShift = 0.5f;
            if (playerGo != null) Object.DestroyImmediate(playerGo);
            Object.DestroyImmediate(root);
            Object.DestroyImmediate(ground);
            Object.DestroyImmediate(ballGo);
        }

        static float[] RandomValues(int count, int seed, float low = -1f, float high = 1f)
        {
            var rng = new System.Random(seed);
            var v = new float[count];
            for (int i = 0; i < count; i++) v[i] = low + (float)rng.NextDouble() * (high - low);
            return v;
        }

        // ---------------------------------------------------------------------------------------------------- observations

        [Test]
        public void MirrorObservation_Twice_IsIdentity()
        {
            foreach (int size in new[] { HumanoidMirror.KickerObservations, HumanoidMirror.WalkerObservations })
            {
                float[] original = RandomValues(size, 11 + size);
                float[] o = (float[])original.Clone();
                HumanoidMirror.MirrorObservation(o);
                bool changed = false;
                for (int i = 0; i < size; i++) if (o[i] != original[i]) changed = true;
                Assert.IsTrue(changed, "one mirror changes the vector");
                HumanoidMirror.MirrorObservation(o);
                for (int i = 0; i < size; i++) Assert.AreEqual(original[i], o[i], 1e-6f, $"value {i} of {size}");
            }
            Assert.AreEqual(303, HumanoidMirror.KickerObservations);
            Assert.AreEqual(291, HumanoidMirror.WalkerObservations);
            Assert.AreEqual(HumanoidKickAgent.KickObservationSize(body.segments.Count, body.JointedCount), HumanoidMirror.KickerObservations);
            Assert.AreEqual(HumanoidAgent.ObservationSize(body.segments.Count, body.JointedCount), HumanoidMirror.WalkerObservations);
        }

        [Test]
        public void MirrorObservation_SwapsSides_NegatesTheLateralPart_AndKeepsScalars()
        {
            var o = new float[HumanoidMirror.KickerObservations];
            for (int i = 0; i < o.Length; i++) o[i] = i + 1f;
            float[] a = (float[])o.Clone();
            HumanoidMirror.MirrorObservation(o);

            Assert.AreEqual(-a[0], o[0], "target direction x"); Assert.AreEqual(a[1], o[1]); Assert.AreEqual(a[2], o[2]);
            Assert.AreEqual(a[3], o[3], "speed"); Assert.AreEqual(a[4], o[4], "stand flag");
            Assert.AreEqual(-a[5], o[5], "average velocity x"); Assert.AreEqual(a[8], o[8], "hips height");
            Assert.AreEqual(-a[9], o[9], "hips up x");

            int leftFoot = 12 + 15 * 6, rightFoot = 12 + 15 * 11;               // segments 6 and 11
            Assert.AreEqual(-a[leftFoot], o[rightFoot], "position x, left to right");
            Assert.AreEqual(a[leftFoot + 1], o[rightFoot + 1], "position y");
            Assert.AreEqual(-a[rightFoot], o[leftFoot], "position x, right to left");
            Assert.AreEqual(-a[leftFoot + 3], o[rightFoot + 3], "velocity x");
            Assert.AreEqual(a[leftFoot + 6], o[rightFoot + 6], "angular velocity x is kept");
            Assert.AreEqual(-a[leftFoot + 7], o[rightFoot + 7], "angular velocity y is negated");
            Assert.AreEqual(-a[leftFoot + 8], o[rightFoot + 8], "angular velocity z is negated");
            Assert.AreEqual(-a[leftFoot + 9], o[rightFoot + 9], "up x");
            Assert.AreEqual(-a[leftFoot + 12], o[rightFoot + 12], "forward x");
            Assert.AreEqual(-a[12], o[12], "the hips' own block: position x");

            int jointBase = 12 + 15 * 14;                                        // 222: joint j = segment - 1
            int leftKnee = jointBase + 5 * (5 - 1), rightKnee = jointBase + 5 * (10 - 1);
            Assert.AreEqual(a[leftKnee], o[rightKnee], "quaternion x is kept");
            Assert.AreEqual(-a[leftKnee + 1], o[rightKnee + 1], "quaternion y is negated");
            Assert.AreEqual(-a[leftKnee + 2], o[rightKnee + 2], "quaternion z is negated");
            Assert.AreEqual(a[leftKnee + 3], o[rightKnee + 3], "quaternion w is kept");
            Assert.AreEqual(a[leftKnee + 4], o[rightKnee + 4], "strength is kept");
            int spine = jointBase;
            Assert.AreEqual(a[spine], o[spine], "a centre part's quaternion x");
            Assert.AreEqual(-a[spine + 1], o[spine + 1], "a centre part's quaternion y");
            Assert.AreEqual(a[spine + 4], o[spine + 4], "a centre part's strength");

            Assert.AreEqual(a[288], o[287], "foot contacts swap"); Assert.AreEqual(a[287], o[288]);
            Assert.AreEqual(a[289], o[289], "phase sin"); Assert.AreEqual(a[290], o[290], "phase cos");
            Assert.AreEqual(-a[291], o[291], "ball position x"); Assert.AreEqual(a[292], o[292]);
            Assert.AreEqual(-a[294], o[294], "ball velocity x");
            Assert.AreEqual(-a[297], o[297], "shot direction x");
            Assert.AreEqual(a[300], o[300], "asked speed"); Assert.AreEqual(a[301], o[301], "touched"); Assert.AreEqual(a[302], o[302], "distance");
        }

        [Test]
        public void MirrorObservation_RefusesAnotherSize()
        {
            Assert.Throws<System.ArgumentException>(() => HumanoidMirror.MirrorObservation(new float[100]));
        }

        [Test]
        public void Segments_AreInTheOrderTheMirrorAssumes()
        {
            Assert.AreEqual(HumanoidMirror.Segments, body.segments.Count);
            Assert.AreEqual(HumanoidMirror.Jointed, body.JointedCount);
            Assert.IsNull(body.segments[0].joint, "only the hips have no joint, so joint j belongs to segment j + 1");
            for (int i = 0; i < body.segments.Count; i++)
            {
                string name = body.segments[i].name, other = body.segments[HumanoidMirror.Partner(i)].name;
                Assert.AreEqual(i, HumanoidMirror.Partner(HumanoidMirror.Partner(i)));
                if (name.StartsWith("Left")) Assert.AreEqual("Right" + name.Substring(4), other, name);
                else if (name.StartsWith("Right")) Assert.AreEqual("Left" + name.Substring(5), other, name);
                else Assert.AreEqual(name, other, "a centre part is its own partner");
            }
            Assert.AreEqual("LeftFoot", body.segments[6].name);
            Assert.AreEqual("RightFoot", body.segments[11].name);
            Assert.IsTrue(body.segments[6].isFoot && body.segments[11].isFoot);
            Assert.AreEqual(HumanoidMirror.KickerObservations, root.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().BrainParameters.VectorObservationSize);
        }

        // ---------------------------------------------------------------------------------------------------- actions

        [Test]
        public void MirrorAction_Twice_IsIdentity_WithinLimits()
        {
            for (int seed = 1; seed <= 20; seed++)
            {
                float[] original = RandomValues(body.ActionCount, seed);
                float[] a = (float[])original.Clone();
                HumanoidMirror.MirrorAction(a, body);
                HumanoidMirror.MirrorAction(a, body);
                for (int i = 0; i < a.Length; i++)
                {
                    // an action on the half of an axis that has no range (a knee bent backward, an elbow bent the wrong way) is 0 degrees: it comes back as 0
                    bool noEffect = Mathf.Abs(a[i]) < 1e-6f && Mathf.Abs(original[i]) > 1e-6f;
                    Assert.IsTrue(noEffect || Mathf.Abs(a[i] - original[i]) < 1e-4f, $"seed {seed}, action {i}: {original[i]} came back as {a[i]}");
                }
                float[] b = (float[])a.Clone();                  // after the first round trip, a second changes nothing
                HumanoidMirror.MirrorAction(b, body);
                HumanoidMirror.MirrorAction(b, body);
                for (int i = 0; i < a.Length; i++) Assert.AreEqual(a[i], b[i], 1e-4f);
            }
        }

        [Test]
        public void MirrorAction_SwapsSides_NegatesSidewaysAndTwist_KeepsBend_AndReversesTheElbow()
        {
            var a = new float[body.ActionCount];
            void Set(string part, int axis, float v) => a[HumanoidMirror.TargetIndex(body, part, axis)] = v;
            Set("LeftUpperLeg", 0, -0.4f); Set("LeftUpperLeg", 1, 0.3f); Set("LeftUpperLeg", 2, -0.2f);
            Set("LeftLowerArm", 0, 0.5f);
            Set("LeftLowerLeg", 0, 0.6f);
            Set("LeftFoot", 0, -0.7f); Set("LeftFoot", 2, 0.1f);
            Set("Spine", 0, 0.2f); Set("Spine", 1, 0.5f); Set("Spine", 2, -0.5f);
            a[HumanoidMirror.StrengthIndex(body, "LeftFoot")] = 0.7f;
            a[HumanoidMirror.StrengthIndex(body, "Chest")] = -0.3f;
            Assert.AreEqual(-1, HumanoidMirror.TargetIndex(body, "LeftFoot", 1), "the foot has no twist axis");

            HumanoidMirror.MirrorAction(a, body);
            float Get(string part, int axis) => a[HumanoidMirror.TargetIndex(body, part, axis)];
            Assert.AreEqual(-0.4f, Get("RightUpperLeg", 0), 1e-4f, "hip bend is kept");
            Assert.AreEqual(-0.3f, Get("RightUpperLeg", 1), 1e-4f, "hip twist is negated");
            Assert.AreEqual(0.2f, Get("RightUpperLeg", 2), 1e-4f, "hip sideways is negated");
            Assert.AreEqual(-0.5f, Get("RightLowerArm", 0), 1e-4f, "the elbow's limits are mirrored, so its action is negated");
            Assert.AreEqual(0.6f, Get("RightLowerLeg", 0), 1e-4f, "knee");
            Assert.AreEqual(-0.7f, Get("RightFoot", 0), 1e-4f, "ankle bend is kept");
            Assert.AreEqual(-0.1f, Get("RightFoot", 2), 1e-4f, "ankle sideways is negated");
            Assert.AreEqual(0.2f, Get("Spine", 0), 1e-4f, "spine bend");
            Assert.AreEqual(-0.5f, Get("Spine", 1), 1e-4f, "spine twist");
            Assert.AreEqual(0.5f, Get("Spine", 2), 1e-4f, "spine sideways");
            Assert.AreEqual(0f, Get("LeftUpperLeg", 0), 1e-6f, "the left leg now has the right leg's (zero) action");
            Assert.AreEqual(0f, Get("LeftLowerArm", 0), 1e-6f);
            Assert.AreEqual(0.7f, a[HumanoidMirror.StrengthIndex(body, "RightFoot")], 1e-6f, "strengths are swapped, not negated");
            Assert.AreEqual(0f, a[HumanoidMirror.StrengthIndex(body, "LeftFoot")], 1e-6f);
            Assert.AreEqual(-0.3f, a[HumanoidMirror.StrengthIndex(body, "Chest")], 1e-6f, "a centre part keeps its strength");
        }

        /// <summary>The same check through the muscles: the targets the body gets from a mirrored action are the other side's targets, reflected.</summary>
        [Test]
        public void MirrorAction_GivesTheOtherSideTheReflectedTargetAngles()
        {
            string[] limbs = { "UpperLeg", "LowerLeg", "Foot", "UpperArm", "LowerArm" };
            for (int seed = 1; seed <= 10; seed++)
            {
                float[] a = RandomValues(body.ActionCount, 100 + seed);
                body.SetActions(a);
                var before = new Dictionary<string, Vector3>();
                foreach (Segment s in body.segments) if (s.joint != null) before[s.name] = s.targetDegrees;
                float[] m = (float[])a.Clone();
                HumanoidMirror.MirrorAction(m, body);
                body.SetActions(m);
                foreach (string limb in limbs)
                {
                    Vector3 l = before["Left" + limb], r = before["Right" + limb];
                    Vector3 newLeft = body.Find("Left" + limb).targetDegrees, newRight = body.Find("Right" + limb).targetDegrees;
                    float x = limb == "LowerArm" ? -1f : 1f;                       // the elbow's hinge is vertical: a reflection reverses it
                    Assert.AreEqual(x * l.x, newRight.x, 1e-3f, $"seed {seed}, Right{limb} x");
                    Assert.AreEqual(-l.y, newRight.y, 1e-3f, $"seed {seed}, Right{limb} y");
                    Assert.AreEqual(-l.z, newRight.z, 1e-3f, $"seed {seed}, Right{limb} z");
                    Assert.AreEqual(x * r.x, newLeft.x, 1e-3f, $"seed {seed}, Left{limb} x");
                    Assert.AreEqual(-r.y, newLeft.y, 1e-3f, $"seed {seed}, Left{limb} y");
                    Assert.AreEqual(-r.z, newLeft.z, 1e-3f, $"seed {seed}, Left{limb} z");
                }
                foreach (string part in new[] { "Spine", "Chest", "Head" })
                {
                    Vector3 b = before[part], n = body.Find(part).targetDegrees;
                    Assert.AreEqual(b.x, n.x, 1e-3f, part + " x"); Assert.AreEqual(-b.y, n.y, 1e-3f, part + " y"); Assert.AreEqual(-b.z, n.z, 1e-3f, part + " z");
                }
            }
        }

        [Test]
        public void FromDegrees_IsTheInverseOfToDegrees()
        {
            foreach (var limits in new[] { (-100f, 30f), (0f, 140f), (-140f, 0f), (-30f, 50f), (-25f, 25f) })
                for (float a = -1f; a <= 1.001f; a += 0.125f)
                {
                    float d = HumanoidBody.ToDegrees(a, limits.Item1, limits.Item2);
                    float back = HumanoidMirror.FromDegrees(d, limits.Item1, limits.Item2);
                    bool dead = Mathf.Abs(d) < 1e-6f;           // the half of the range that does not exist
                    Assert.IsTrue(dead ? Mathf.Abs(back) < 1e-6f : Mathf.Abs(back - a) < 1e-5f, $"limits {limits}, action {a}: {d} degrees came back as {back}");
                }
        }

        // ---------------------------------------------------------------------------------------------------- clips

        [Test]
        public void MirroredClip_Twice_MatchesTheOriginal()
        {
            foreach (MotionClip clip in new[] { agent.passMotion, agent.shotMotion })
            {
                MotionClip once = HumanoidMirror.Mirrored(clip);
                Assert.AreNotSame(clip, once);
                Assert.AreSame(once, HumanoidMirror.Mirrored(clip), "built once and kept");
                MotionClip twice = HumanoidMirror.Mirrored(once);
                Assert.AreEqual(clip.segmentCount, twice.segmentCount);
                Assert.AreEqual(clip.positions.Length, twice.positions.Length);
                for (int i = 0; i < clip.positions.Length; i++)
                {
                    Assert.Less(Vector3.Distance(clip.positions[i], twice.positions[i]), 1e-6f, $"{clip.name} position {i}");
                    Quaternion q = clip.rotations[i], r = twice.rotations[i];
                    Assert.Less(Mathf.Abs(q.x - r.x) + Mathf.Abs(q.y - r.y) + Mathf.Abs(q.z - r.z) + Mathf.Abs(q.w - r.w), 1e-6f, $"{clip.name} rotation {i}");
                }
                Assert.Less(Vector3.Distance(clip.ballPosition, twice.ballPosition), 1e-6f);
                Assert.AreEqual(clip.strikeFoot, twice.strikeFoot);
                Assert.AreEqual(clip.strikeTime, twice.strikeTime);
                Assert.AreEqual(clip.frameRate, twice.frameRate);
                Assert.AreEqual(clip.loop, twice.loop);
                Assert.AreEqual(clip.isKick, twice.isKick);
            }
            Assert.IsNull(HumanoidMirror.Mirrored(null));
        }

        [Test]
        public void MirroredClip_StrikesWithTheLeftFoot()
        {
            foreach (MotionClip clip in new[] { agent.passMotion, agent.shotMotion })
            {
                Assert.AreEqual(11, clip.strikeFoot, clip.name + " strikes with the right foot");
                if (clip == agent.passMotion) Assert.Greater(clip.ballPosition.x, 0f, "the right foot's ball is to the right of the hips' start");
                MotionClip left = HumanoidMirror.Mirrored(clip);
                Assert.AreEqual(6, left.strikeFoot);
                Assert.AreEqual(body.segments[left.strikeFoot].name, "LeftFoot");
                if (clip == agent.passMotion) Assert.Less(left.ballPosition.x, 0f, "the left foot's ball is to the left");
                Assert.AreEqual(-clip.ballPosition.x, left.ballPosition.x, 1e-6f);
                Assert.AreEqual(clip.ballPosition.y, left.ballPosition.y); Assert.AreEqual(clip.ballPosition.z, left.ballPosition.z);
                Assert.IsTrue(left.isKick);
                Assert.AreEqual(clip.strikeTime, left.strikeTime);
                Assert.AreEqual(clip.Length, left.Length, 1e-6f);
            }
        }

        [Test]
        public void MirroredClip_PosesAreReflectedAndSwapped()
        {
            MotionClip clip = agent.passMotion, left = HumanoidMirror.Mirrored(clip);
            int n = clip.segmentCount;
            var p = new Vector3[n]; var q = new Quaternion[n]; var mp = new Vector3[n]; var mq = new Quaternion[n];
            foreach (float t in new[] { 0f, clip.strikeTime * 0.5f, clip.strikeTime, clip.Length })
            {
                clip.Sample(t, p, q);
                left.Sample(t, mp, mq);
                for (int s = 0; s < n; s++)
                {
                    int o = HumanoidMirror.Partner(s);
                    Assert.Less(Vector3.Distance(new Vector3(-p[s].x, p[s].y, p[s].z), mp[o]), 1e-5f, $"t {t}, part {s} position");
                    // the reflected rotation is the same rotation seen in a mirror: it turns a vector the way the mirror image of the original turns the mirror image
                    Vector3 v = new Vector3(0.3f, 0.5f, 0.8f), reflected = new Vector3(-v.x, v.y, v.z);
                    Vector3 expected = q[s] * v; expected.x = -expected.x;
                    Assert.Less(Vector3.Distance(mq[o] * reflected, expected), 1e-4f, $"t {t}, part {s} rotation");
                }
            }
        }

        /// <summary>
        /// The mirror's whole point: a body in the pass clip's pose, and a body in the mirrored clip's pose, are mirror images, so the observation of
        /// the first, mirrored, is the observation of the second. The skeleton need not be exactly symmetric for this: both poses come from the clip, which
        /// the mirrored clip reflects exactly, so only float rounding differs (expected error well under 1e-4; the tolerance is 1e-3). The foot contacts are left out:
        /// they come from the physics, which has not run.
        /// </summary>
        [Test]
        public void MirroredPose_ObservationsCorrespond()
        {
            MotionClip right = agent.passMotion, left = HumanoidMirror.Mirrored(right);
            foreach (float t in new[] { 0f, right.strikeTime * 0.5f, right.strikeTime })
            {
                float[] a = ObservationInPose(right, t), b = ObservationInPose(left, t);
                Assert.AreEqual(HumanoidMirror.KickerObservations, a.Length);
                HumanoidMirror.MirrorObservation(a);
                int jointBase = 12 + 15 * 14;
                for (int j = 0; j < 13; j++)                    // a quaternion and its negative are the same rotation
                {
                    int k = jointBase + 5 * j;
                    float dot = a[k] * b[k] + a[k + 1] * b[k + 1] + a[k + 2] * b[k + 2] + a[k + 3] * b[k + 3];
                    if (dot < 0f) for (int c = 0; c < 4; c++) b[k + c] = -b[k + c];
                }
                float worst = 0f;
                for (int i = 0; i < a.Length; i++)
                {
                    if (i == 287 || i == 288) continue;
                    worst = Mathf.Max(worst, Mathf.Abs(a[i] - b[i]));
                    Assert.AreEqual(a[i], b[i], 1e-3f, $"t {t}, observation {i}");
                }
                Debug.Log($"mirrored pose at t={t:0.00}: largest observation difference {worst:0.000000}");
            }
        }

        float[] ObservationInPose(MotionClip clip, float time)
        {
            var reference = new MotionReference(clip, Vector3.zero, 0f, time);
            body.SetPose(reference, 0f);
            agent.Reference = reference;
            Vector3 ballAt = reference.ToWorld(clip.ballPosition);
            ballAt.y = 0.11f;
            agent.PlaceBall(ballAt, ballAt + Vector3.forward * 15f);
            agent.DesiredBallSpeed = HumanoidKickAgent.PassSpeed;
            var o = new List<float>();
            agent.BuildObservations(o);
            return o.ToArray();
        }

        // ---------------------------------------------------------------------------------------------------- the kicker and the player

        [Test]
        public void StartKick_Left_UsesTheMirroredClip_StrikeOnTheBall()
        {
            agent.Commanded = true;
            Vector3 ballAt = new Vector3(3f, 0.11f, -2f), target = new Vector3(-7f, 0f, 8f);
            agent.PlaceBall(ballAt, target);
            ball.ForgetTouch(null);

            agent.StartKick(target, HumanoidKickAgent.PassSpeed);
            Assert.IsFalse(agent.Mirrored, "the default is the right foot");
            Assert.AreSame(agent.passMotion, agent.Reference.clip);

            agent.StartKick(target, HumanoidKickAgent.PassSpeed, 0f, false, true);
            Assert.IsTrue(agent.Mirrored);
            MotionReference r = agent.Reference;
            Assert.AreSame(HumanoidMirror.Mirrored(agent.passMotion), r.clip, "a left-foot pass: the mirrored pass clip");
            Vector3 strike = r.ToWorld(r.clip.ballPosition);
            Assert.Less(Vector3.Distance(new Vector3(strike.x, 0f, strike.z), new Vector3(ballAt.x, 0f, ballAt.z)), 1e-3f, "the mirrored clip's strike is on the ball");
            Assert.AreSame(HumanoidMirror.Mirrored(agent.shotMotion), agent.ClipFor(16f, true), "a left-foot shot");
            Assert.AreSame(agent.shotMotion, agent.ClipFor(16f), "the default is unchanged");

            agent.StartKick(target, HumanoidKickAgent.PassSpeed);
            Assert.IsFalse(agent.Mirrored, "the next right-foot kick is not mirrored");
        }

        /// <summary>A HumanoidPlayer around the test body: the kick agent on the body's root is its kicker, a walker (never switched on) holds the walk clip.</summary>
        HumanoidPlayer MakePlayer()
        {
            var walkGo = new GameObject("Walk");
            walkGo.SetActive(false);
            walkGo.transform.SetParent(root.transform, false);
            var walker = walkGo.AddComponent<HumanoidAgent>();
            walker.body = body;
            walker.motions = agent.motions;
            playerGo = new GameObject("Player");
            playerGo.SetActive(false);                       // the fields first, then Awake
            var player = playerGo.AddComponent<HumanoidPlayer>();
            player.body = body; player.walker = walker; player.kicker = agent;
            playerGo.SetActive(true);
            agent.Commanded = true;
            return player;
        }

        /// <summary>The body's parts against a reference's, the largest distance in metres.</summary>
        float Distance(MotionReference expected)
        {
            float worst = 0f;
            for (int i = 0; i < body.segments.Count; i++) worst = Mathf.Max(worst, Vector3.Distance(body.segments[i].rb.position, expected.Positions[i]));
            return worst;
        }

        [Test]
        public void UseKicker_WalkIn_LeftTakesTheMirroredWalkPoseHalfAStrideOn_RightKeepsTheWalkClip()
        {
            HumanoidPlayer player = MakePlayer();
            MotionClip walk = player.walker.WalkClip;
            Assert.IsNotNull(walk, "the kick prefab carries the walk clip");
            Assert.AreEqual(0.5f, HumanoidPlayer.LeftHandOverPhaseShift);
            MotionClip mirrored = HumanoidMirror.Mirrored(walk);
            Vector3 ballAt = new Vector3(0f, 0.11f, 3f), target = ballAt + Vector3.forward * 15f;
            agent.PlaceBall(ballAt, target);

            foreach (float phase in new[] { 0.15f, 0.7f })
            {
                // the walker walking: the body in the walk clip's pose at this moment of the stride
                var walking = new MotionReference(walk, new Vector3(1f, 0f, -1f), 30f, phase * walk.Length);
                body.SetPose(walking, 0f);
                player.walker.Reference = walking;
                Vector3 hips = player.Hips; float yaw = player.Yaw;

                player.UseKicker(target, HumanoidKickAgent.PassSpeed, true, true);
                var left = new MotionReference(mirrored, new Vector3(hips.x, 0f, hips.z), yaw, Mathf.Repeat(walking.Time + 0.5f * mirrored.Length, mirrored.Length));
                var own = new MotionReference(walk, new Vector3(hips.x, 0f, hips.z), yaw, walking.Time);
                Assert.Less(Distance(left), 1e-3f, $"phase {phase}: a left walk-in kick starts in the mirrored walk clip half a cycle on");
                Assert.Greater(Distance(own), 0.05f, $"phase {phase}: not in the walk clip's own pose any more");
                Assert.IsTrue(player.LastKickLeft);

                body.SetPose(walking, 0f);
                player.walker.Reference = walking;
                player.UseKicker(target, HumanoidKickAgent.PassSpeed, true, false);
                Assert.Less(Distance(own), 1e-3f, $"phase {phase}: a right walk-in kick keeps the walk clip's own pose");
                Assert.IsFalse(player.LastKickLeft);
            }
        }

        [Test]
        public void FeetDefault_IsRight()
        {
            Assert.AreEqual(HumanoidPlayer.FootMode.Right, HumanoidPlayer.Feet);
            Assert.AreEqual(3, System.Enum.GetValues(typeof(HumanoidPlayer.FootMode)).Length);
        }

        [Test]
        public void CanKickFrom_LeftClip_AcceptsTheMirroredSpot()
        {
            MotionClip right = agent.passMotion, left = HumanoidMirror.Mirrored(right);
            Vector3 ballAt = new Vector3(2f, 0f, 3f), target = ballAt + Vector3.forward * 15f;
            Vector3 rightSpot = HumanoidKickAgent.KickSpot(right, ballAt, 0f, 0f), leftSpot = HumanoidKickAgent.KickSpot(left, ballAt, 0f, 0f);
            Assert.AreEqual(rightSpot.z, leftSpot.z, 1e-3f, "same distance behind the ball");
            Assert.AreEqual(ballAt.x - rightSpot.x, leftSpot.x - ballAt.x, 1e-3f, "the left spot is the right spot mirrored about the line through the ball");

            Assert.IsTrue(HumanoidPlayer.CanKickFrom(rightSpot, 0f, right, ballAt, target, false), "the right foot from its own spot");
            Assert.IsTrue(HumanoidPlayer.CanKickFrom(leftSpot, 0f, left, ballAt, target, false), "the left foot from its own spot");
            if (Vector3.Distance(leftSpot, rightSpot) > HumanoidPlayer.KickSpotTolerance)
                Assert.IsFalse(HumanoidPlayer.CanKickFrom(leftSpot, 0f, right, ballAt, target, false), "from the left foot's spot the right foot is too far off");
            Debug.Log($"right spot {rightSpot}, left spot {leftSpot}, {Vector3.Distance(leftSpot, rightSpot):0.00} m apart (tolerance {HumanoidPlayer.KickSpotTolerance})");

            Vector3 backLeft = leftSpot - Vector3.forward * 1f;                 // a walk-in 1 m behind the left spot
            Assert.IsTrue(HumanoidPlayer.CanKickFrom(backLeft, 0f, left, ballAt, target, true), "a walk-in behind the left foot's spot");
        }
    }
}
