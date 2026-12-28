using System.Collections;
using System.Collections.Generic;
using FootballArena.Motor;
using NUnit.Framework;
using Unity.MLAgents.Actuators;
using Unity.MLAgents;
using UnityEngine;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    /// <summary>The physical humanoid: build, standing, joint directions, muscles, falls, skin, observations. No training.</summary>
    public class HumanoidTests
    {
        const string PrefabPath = "Assets/Characters/Footballer/HumanoidWhite.prefab";
        GameObject root, ground;
        HumanoidBody body;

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

        static IEnumerator Fixed(int n) { for (int i = 0; i < n; i++) yield return new WaitForFixedUpdate(); }

        Transform Part(string name) => body.Find(name).rb.transform;

        IEnumerator Pinned()
        {
            body.ResetPose(new Vector3(0f, 1f, 0f), 0f);     // in the air
            body.Root.isKinematic = true;                    // hips held still, so only the limbs move
            yield return Fixed(2);
        }

        [Test]
        public void Body_HasAllParts_AndSizesMatchTheBrain()
        {
            Assert.AreEqual(14, body.segments.Count);
            Assert.AreEqual(29, body.TargetCount, "moving joint axes");
            Assert.AreEqual(13, body.JointedCount, "one strength per jointed part");
            float mass = 0f;
            foreach (Segment s in body.segments) mass += s.rb.mass;
            Assert.That(mass, Is.EqualTo(109f).Within(0.5f), "the Walker's mass distribution");
            var bp = root.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            Assert.AreEqual(body.ActionCount, bp.BrainParameters.ActionSpec.NumContinuousActions);
            Assert.AreEqual(HumanoidAgent.ObservationSize(body.segments.Count, body.JointedCount), bp.BrainParameters.VectorObservationSize);
            Assert.AreEqual(2, body.segments.FindAll(s => s.isFoot).Count);
        }

        // The first (ArticulationBody) body failed this: its ankle motor gave a tiny fraction of its torque under load.
        // Note: a standing pose held rigidly is NOT expected to balance by itself (neither does ML-Agents' Walker); the
        // policy learns balance. What the policy needs is muscles that hold their targets under load.
        [UnityTest]
        public IEnumerator Muscles_HoldTheirTargets_AgainstGravity()
        {
            yield return Pinned();
            body.SetTarget("LeftUpperLeg", new Vector3(-90f, 0f, 0f));      // thigh straight out in front: ~100 N*m of load
            yield return Fixed(100);
            // Measured at the project-default solver iterations (6, 1), before HumanoidBody applied 12: the arm held within
            // about 8 degrees and the hip within about 11, and up to 22 depending on what ran before. The iterative solver gives a
            // chain of jointed parts some slack (a single drive on a fixed base holds within 0.14 degrees). The old body
            // delivered about 1/500 of its torque, so these bounds still separate working muscles from broken ones.
            float shoulder = Quaternion.Angle(body.LocalRotation(body.Find("RightUpperArm")), Quaternion.identity);
            Vector3 thigh = Part("LeftLowerLeg").position - Part("LeftUpperLeg").position;
            float lifted = Vector3.Angle(Vector3.down, thigh);
            Assert.Less(shoulder, 15f, $"the outstretched arm stays near level relative to the chest (off by {shoulder:F1})");
            Assert.That(lifted, Is.EqualTo(90f).Within(15f), $"the hip holds the whole leg out in front (at {lifted:F1})");
        }

        [UnityTest]
        public IEnumerator Limp_ItCollapses()
        {
            foreach (Segment s in body.segments) if (s.joint != null) body.SetStrength(s, 0f);
            yield return Fixed(150);
            Assert.IsTrue(body.Fallen, "with no muscle force the body falls: balance has to come from the muscles");
        }

        [UnityTest]
        public IEnumerator Knee_BendsTheShinBackward_AndReachesItsTarget()
        {
            yield return Pinned();
            body.SetTarget("LeftLowerLeg", new Vector3(90f, 0f, 0f));
            yield return Fixed(50);
            Vector3 thigh = Part("LeftLowerLeg").position - Part("LeftUpperLeg").position;
            Vector3 shin = Part("LeftFoot").position - Part("LeftLowerLeg").position;
            Assert.That(Vector3.Angle(thigh, shin), Is.EqualTo(90f).Within(12f), "the muscle should reach its target");
            Assert.Less(Part("LeftFoot").position.z, Part("LeftLowerLeg").position.z - 0.2f, "the foot swings behind the knee");
        }

        [UnityTest]
        public IEnumerator Hip_NegativeAngle_LiftsTheThighForward()
        {
            yield return Pinned();
            body.SetTarget("RightUpperLeg", new Vector3(-60f, 0f, 0f));
            yield return Fixed(50);
            Assert.Greater(Part("RightLowerLeg").position.z, Part("RightUpperLeg").position.z + 0.2f);
        }

        [UnityTest]
        public IEnumerator Elbows_FoldTheForearmForward([Values(true, false)] bool left)
        {
            yield return Pinned();
            string side = left ? "Left" : "Right";
            body.SetTarget(side + "LowerArm", new Vector3(left ? 90f : -90f, 0f, 0f));
            yield return Fixed(50);
            var fore = body.Find(side + "LowerArm");
            Vector3 tip = fore.rb.transform.TransformPoint(((CapsuleCollider)fore.rb.GetComponent<Collider>()).center * 2f);
            Assert.Greater(tip.z, Part(side + "LowerArm").position.z + 0.15f, "the hand ends up in front of the elbow");
        }

        [Test]
        public void Actions_MapOntoTheJointRanges_AndStrengths()
        {
            var actions = new List<float>(new float[body.ActionCount]);
            for (int i = 0; i < body.TargetCount; i++) actions[i] = 0f;
            for (int i = body.TargetCount; i < actions.Count; i++) actions[i] = 1f;
            body.SetActions(actions);
            Assert.AreEqual(0f, body.Find("LeftLowerLeg").targetDegrees.x, 1e-4f, "action 0 is the standing pose");
            Assert.AreEqual(1f, body.Find("LeftLowerLeg").strength, 1e-4f, "+1 is full strength");

            int knee = FirstTargetOf("LeftLowerLeg"), hip = FirstTargetOf("LeftUpperLeg");
            actions[knee] = 1f;
            actions[hip] = -1f;
            actions[body.TargetCount] = -1f;                  // the first jointed part (spine) limp
            body.SetActions(actions);
            Assert.AreEqual(140f, body.Find("LeftLowerLeg").targetDegrees.x, 1e-3f, "+1 is the top of the range");
            Assert.AreEqual(-100f, body.Find("LeftUpperLeg").targetDegrees.x, 1e-3f, "-1 is the bottom of the range");
            Assert.AreEqual(0f, body.Find("Spine").strength, 1e-4f, "-1 strength is limp");
            Assert.AreEqual(0f, body.Find("Spine").joint.slerpDrive.maximumForce, 1e-3f);

            actions[knee] = -1f;
            body.SetActions(actions);
            Assert.AreEqual(0f, body.Find("LeftLowerLeg").targetDegrees.x, 1e-4f, "a knee cannot bend backward: negative stays at 0");
        }

        int FirstTargetOf(string name)
        {
            int n = 0;
            foreach (Segment s in body.segments)
            {
                if (s.joint == null) continue;
                if (s.name == name) return n;
                n += (s.driveX ? 1 : 0) + (s.driveY ? 1 : 0) + (s.driveZ ? 1 : 0);
            }
            return -1;
        }

        [UnityTest]
        public IEnumerator StandingStart_IsNotAFall_ButLyingDownIs()
        {
            yield return Fixed(10);
            Assert.IsFalse(body.Fallen, "standing on its feet");
            Assert.IsTrue(body.FootOnGround(0) && body.FootOnGround(1), "both feet touch the ground");

            foreach (Segment s in body.segments) if (s.joint != null) body.SetStrength(s, 0f);
            body.ResetPose(Vector3.zero, 0f);
            foreach (Segment s in body.segments) if (s.joint != null) body.SetStrength(s, 0f);
            foreach (Segment s in body.segments)                      // tip it over: face down from 1 m
            {
                s.rb.position = new Vector3(s.startPosition.x, 1f - s.startPosition.z, s.startPosition.y);
                s.rb.rotation = Quaternion.Euler(90f, 0f, 0f);
            }
            yield return Fixed(150);
            Assert.IsTrue(body.Fallen, "lying on the ground is a fall");
        }

        // A match leaves a fallen body on the ground for GetUpAfter seconds while its agent is still asked for decisions. Measured before the
        // guard: 18.9 completed episodes per fall (each with the fall penalty), which also ruined fine-tuning inside matches.
        [UnityTest]
        public IEnumerator CommandedAgent_ReportsAFallOnce_NotOnEveryDecisionWhileDown()
        {
            var agent = root.GetComponent<HumanoidAgent>();
            foreach (Segment s in body.segments) if (s.joint != null) body.SetStrength(s, 0f);
            yield return Fixed(150);
            Assert.IsTrue(body.Fallen);
            var buffers = new ActionBuffers(new ActionSegment<float>(new float[body.ActionCount]), ActionSegment<int>.Empty);

            agent.Commanded = true;
            int before = agent.FallPenalties;
            for (int i = 0; i < 10; i++) agent.OnActionReceived(buffers);
            Assert.AreEqual(before + 1, agent.FallPenalties, "ten decisions while lying down: one penalty, not ten");

            agent.Commanded = false;                      // training scenes: a fall pays the penalty and the episode reset stands the body up again
            before = agent.FallPenalties;
            agent.OnActionReceived(buffers);
            Assert.AreEqual(before + 1, agent.FallPenalties);
        }

        [UnityTest]
        public IEnumerator Skin_FollowsTheBody()
        {
            yield return Pinned();
            body.SetTarget("LeftLowerLeg", new Vector3(90f, 0f, 0f));
            yield return Fixed(30);
            body.SyncSkin();
            var shin = body.Find("LeftLowerLeg");
            Assert.Less(Quaternion.Angle(shin.bone.rotation, shin.rb.transform.rotation * shin.boneRotationOffset), 0.5f);
            var hips = body.segments[0];
            Assert.Less(Vector3.Distance(hips.bone.position, hips.rb.transform.TransformPoint(hips.bonePositionOffset)), 0.01f);
        }

        [UnityTest]
        public IEnumerator Observations_HaveTheBrainsSize_AndAreFinite()
        {
            yield return Fixed(5);
            var agent = root.GetComponent<HumanoidAgent>();
            agent.TargetSpeed = HumanoidAgent.WalkSpeed;
            var obs = new List<float>();
            agent.BuildObservations(obs);
            Assert.AreEqual(HumanoidAgent.ObservationSize(body.segments.Count, body.JointedCount), obs.Count);
            foreach (float v in obs) Assert.That(v, Is.InRange(-5f, 5f));
        }

        [UnityTest]
        public IEnumerator Reward_IsHighestForMovingAtTheCommandedSpeed()
        {
            yield return Fixed(5);
            var agent = root.GetComponent<HumanoidAgent>();
            agent.TargetSpeed = 0f;
            float standingStill = agent.StepReward();
            Assert.Greater(standingStill, 0.8f, "standing upright and still, when asked to stand, is worth almost the maximum");
            agent.TargetSpeed = HumanoidAgent.WalkSpeed;
            Assert.Less(agent.StepReward(), 0.05f, "standing still when asked to walk is worth almost nothing");
        }

        [Test]
        public void Parts_UseTwelveSolverIterations_NotTheProjectDefault()
        {
            // Unity does not save solver iterations in a prefab; HumanoidBody.Awake applies them. Without that the body
            // ran at the project default (6, 1) and its muscles held their targets only loosely.
            foreach (Segment s in body.segments)
            {
                Assert.AreEqual(12, s.rb.solverIterations, s.name);
                Assert.AreEqual(12, s.rb.solverVelocityIterations, s.name);
            }
        }
    }
}
