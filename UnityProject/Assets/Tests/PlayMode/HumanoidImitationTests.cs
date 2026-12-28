using System.Collections;
using System.Collections.Generic;
using FootballArena.Motor;
using NUnit.Framework;
using Unity.MLAgents;
using UnityEngine;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    /// <summary>The Mixamo clips baked as references, and the imitation reward (DeepMimic). No training.</summary>
    public class HumanoidImitationTests
    {
        const string PrefabPath = "Assets/Characters/Footballer/HumanoidWhite.prefab";
        const string Motions = "Assets/Characters/Footballer/Motions/";
        GameObject root, ground;
        HumanoidBody body;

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
            body.ResetPose(Vector3.zero, 0f);
        }

        [TearDown]
        public void TearDown()
        {
            Object.DestroyImmediate(root);
            Object.DestroyImmediate(ground);
        }

        [Test]
        public void Clips_AreBaked_WithTheSpeedsOfTheAnimations()
        {
            Assert.AreEqual(1.5f, Load("Walk").Speed, 0.15f, "walking, m/s");
            Assert.AreEqual(2.5f, Load("Jog").Speed, 0.25f, "jogging (the dribble clip), m/s");
            Assert.Less(Load("Idle").Speed, 0.1f, "idle stands still");
            foreach (string name in new[] { "Idle", "Walk", "Jog", "Pass", "Shot" })
            {
                MotionClip c = Load(name);
                Assert.AreEqual(14, c.segmentCount);
                Assert.Greater(c.FrameCount, 10, name);
                foreach (Vector3 p in c.positions) Assert.IsFalse(float.IsNaN(p.x) || float.IsNaN(p.y) || float.IsNaN(p.z), name);
            }
            Assert.IsTrue(Load("Walk").loop);
            Assert.IsFalse(Load("Shot").loop);
        }

        [Test]
        public void Kicks_HaveAStrike_WithTheBallInFrontOfTheKickingFoot()
        {
            foreach (string name in new[] { "Pass", "Shot" })
            {
                MotionClip c = Load(name);
                Assert.IsTrue(c.isKick, name);
                Assert.That(c.strikeTime, Is.InRange(0.1f, c.Length - 0.05f), name + ": strike inside the clip");
                Assert.IsTrue(body.segments[c.strikeFoot].isFoot, name + ": kicked with a foot");
                var pos = new Vector3[14]; var rot = new Quaternion[14];
                c.Sample(c.strikeTime, pos, rot);
                Vector3 fromHips = c.ballPosition - new Vector3(pos[0].x, 0f, pos[0].z);
                Assert.Greater(fromHips.z, 0f, name + ": the ball is in front of the body at the strike");
                Assert.Less(fromHips.magnitude, 1.2f, name + ": and within reach");
            }
        }

        [Test]
        public void ReferencePose_KeepsEveryJointTogether([Values("Idle", "Walk", "Jog", "Pass", "Shot")] string name)
        {
            // the bake maps bones onto parts correctly only if, in every frame, each joint's two halves coincide
            MotionClip c = Load(name);
            for (float t = 0f; t < c.Length; t += c.Length / 7f)
            {
                body.SetPose(new MotionReference(c, Vector3.zero, 0f, t), 0f);
                foreach (Segment s in body.segments)
                {
                    if (s.joint == null) continue;
                    Vector3 child = s.rb.transform.TransformPoint(s.joint.anchor);
                    Vector3 parent = s.joint.connectedBody.transform.TransformPoint(s.joint.connectedAnchor);
                    // The clip's skeleton has a collarbone that shrugs the shoulder a few cm; our body has none. (Its
                    // three spine bones for our two parts are handled by the bake, which aims each part at its child.)
                    float tolerance = s.name.EndsWith("UpperArm") ? 0.06f : 0.03f;
                    Assert.Less(Vector3.Distance(child, parent), tolerance, $"{name} at {t:0.00} s: {s.name} joint pulled apart");
                }
            }
        }

        [Test]
        public void ReferencePose_StandsOnItsFeet([Values("Idle", "Walk", "Jog", "Pass", "Shot")] string name)
        {
            MotionClip c = Load(name);
            for (float t = 0f; t < c.Length; t += c.Length / 9f)
            {
                body.SetPose(new MotionReference(c, Vector3.zero, 0f, t), 0f);
                Assert.IsFalse(body.Fallen, $"{name} at {t:0.00} s: a part other than a foot is on the ground");
                float lowestFoot = Mathf.Min(body.Find("LeftFoot").rb.GetComponent<Collider>().bounds.min.y,
                                             body.Find("RightFoot").rb.GetComponent<Collider>().bounds.min.y);
                Assert.Less(lowestFoot, 0.12f, $"{name} at {t:0.00} s: no foot near the ground");
            }
        }

        [Test]
        public void ImitationReward_IsNearOneInTheClipsPose_AndLowInAnotherPose()
        {
            MotionClip walk = Load("Walk");
            var reference = new MotionReference(walk, Vector3.zero, 30f, 0.3f);
            body.SetPose(reference, 0f);
            Imitation.Terms same = Imitation.Compute(body, reference);
            Assert.Greater(same.pose, 0.99f);
            Assert.Greater(same.ends, 0.99f);
            Assert.Greater(same.center, 0.95f);
            Assert.Greater(same.Total, 0.95f, "exactly in the clip's pose and motion");

            var halfCycleLater = new MotionReference(walk, Vector3.zero, 30f, 0.3f + walk.Length * 0.5f);   // the other leg forward
            Assert.Less(Imitation.Compute(body, halfCycleLater).Total, 0.6f, "the wrong moment of the stride");
            body.ResetPose(Vector3.zero, 30f);                                                              // the T-pose
            Assert.Less(Imitation.Compute(body, reference).Total, 0.3f, "not walking at all");
        }

        /// <summary>
        /// The first walking run (motor_walk_seed1) learned to ignore imitation: from the rest pose (arms out, 66-74 deg
        /// from the idle clip's) the pose and hands/feet terms were 0.000, so moving part of the way scored nothing.
        /// The terms must still give a signal there, and grow on the way to the clip.
        /// </summary>
        [Test]
        public void ImitationReward_GivesASignalFromTheRestPose_AndGrowsTowardTheClip()
        {
            var reference = new MotionReference(Load("Idle"), Vector3.zero, 0f, 0.5f);
            body.ResetPose(Vector3.zero, 0f);
            var restRotations = new List<Quaternion>();
            foreach (var s in body.segments) restRotations.Add(s.rb.rotation);
            Imitation.Terms rest = Imitation.Compute(body, reference);
            Assert.Greater(rest.pose, 0.05f, "the rest pose is far from idle, but not hopeless");
            Assert.Greater(rest.ends, 0.05f, "hands 80 cm off still count for something");

            body.SetPose(reference, 0f);
            for (int i = 0; i < body.segments.Count; i++)                     // halfway from the rest pose to the clip's
                body.segments[i].rb.rotation = Quaternion.Slerp(restRotations[i], body.segments[i].rb.rotation, 0.5f);
            Imitation.Terms halfway = Imitation.Compute(body, reference);
            Assert.Greater(halfway.pose, rest.pose + 0.2f, "half of the way scores clearly more");
        }

        /// <summary>
        /// The second walking run (motor_walk_seed2) learned to stop and stand during walk and jog episodes: standing
        /// in a walk clip's rough pose still earned about 0.28 per step for the whole episode, safer than walking.
        /// Falling behind the clip's hips now ends the episode, so the only way to keep scoring is to keep up.
        /// </summary>
        [Test]
        public void FallingBehindTheClip_EndsTheEpisode_StandingInPlaceDoesNot()
        {
            var agent = root.GetComponent<HumanoidAgent>();
            agent.MaxDrift = 0.6f;
            MotionClip walk = Load("Walk");
            agent.Reference = new MotionReference(walk, Vector3.zero, 0f, 0.3f);
            body.SetPose(agent.Reference, 0f);
            Assert.Less(agent.Drift, 0.01f, "starts on the clip");
            Assert.IsFalse(agent.FellBehind);

            agent.Reference.Advance(0.2f);                                  // the clip walks on 0.3 m, the body stays
            Assert.IsFalse(agent.FellBehind, "a little behind is fine");
            agent.Reference.Advance(0.4f);                                  // 0.9 m behind
            Assert.AreEqual(walk.Speed * 0.6f, agent.Drift, 0.15f, "drift is the distance on the ground to the clip's hips");
            Assert.IsTrue(agent.FellBehind, "standing still while the clip walks");
            agent.MaxDrift = 0f;
            Assert.IsFalse(agent.FellBehind, "0 = off");

            agent.MaxDrift = 0.6f;
            agent.Reference = new MotionReference(Load("Idle"), Vector3.zero, 0f, 0.3f);
            body.SetPose(agent.Reference, 0f);
            agent.Reference.Advance(5f);
            Assert.IsFalse(agent.FellBehind, "standing with the idle clip never falls behind");
            agent.Reference = null;
            Assert.IsFalse(agent.FellBehind, "no clip, no drift");
        }

        [Test]
        public void Observations_IncludeThePhase()
        {
            var agent = root.GetComponent<HumanoidAgent>();
            MotionClip walk = Load("Walk");
            agent.Reference = new MotionReference(walk, Vector3.zero, 0f, walk.Length * 0.25f);
            var obs = new List<float>();
            agent.BuildObservations(obs);
            Assert.AreEqual(HumanoidAgent.ObservationSize(body.segments.Count, body.JointedCount), obs.Count);
            Assert.AreEqual(1f, obs[obs.Count - 2], 1e-3f, "sin of a quarter cycle");
            Assert.AreEqual(0f, obs[obs.Count - 1], 1e-3f, "cos of a quarter cycle");
            agent.Reference = null;
            agent.BuildObservations(obs);
            Assert.AreEqual(0f, obs[obs.Count - 2]);
            Assert.AreEqual(0f, obs[obs.Count - 1]);
        }

        [UnityTest]
        public IEnumerator Prefabs_HaveTheirClips()
        {
            yield return null;
            var agent = root.GetComponent<HumanoidAgent>();
            Assert.AreEqual(3, agent.motions.Length);
            foreach (MotionClip m in agent.motions) Assert.IsNotNull(m);
        }
    }
}
