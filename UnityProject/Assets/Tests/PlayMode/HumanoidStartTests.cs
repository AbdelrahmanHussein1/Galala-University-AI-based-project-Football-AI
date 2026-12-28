using FootballArena.Motor;
using NUnit.Framework;
using Unity.MLAgents;
using UnityEngine;

namespace FootballArena.Tests
{
    /// <summary>
    /// Episodes that start between standing and walking (HumanoidAgent.StartPaceMin, StartBrakeChance) and the linear
    /// speed term (SpeedLinear): all off by default, so training is as before unless a config asks. No training.
    /// </summary>
    public class HumanoidStartTests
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
            agent.CommandYaw = agent.GoalYaw = 0f;
        }

        [TearDown]
        public void TearDown()
        {
            Object.DestroyImmediate(root);
            Object.DestroyImmediate(ground);
        }

        /// <summary>What OnEpisodeBegin has set up when it hands over to StartFromReference.</summary>
        MotionClip Command(string name)
        {
            MotionClip clip = Load(name);
            agent.TargetSpeed = clip.Speed < 0.1f ? 0f : clip.Speed;
            agent.Reference = new MotionReference(clip, Vector3.zero, 0f, 0.4f);
            return clip;
        }

        float Speed => new Vector3(body.AverageVelocity.x, 0f, body.AverageVelocity.z).magnitude;

        float ClipSpeed(MotionReference m)
        {
            Vector3 v = Vector3.zero;
            for (int i = 0; i < body.segments.Count; i++) v += m.Velocity(i);
            v /= body.segments.Count;
            v.y = 0f;
            return v.magnitude;
        }

        [Test]
        public void TheSettings_AreOffByDefault_AndAnEpisodeStartReadsThemAsOff()
        {
            Assert.AreEqual(1f, agent.StartPaceMin);
            Assert.AreEqual(1f, agent.StartPaceMax);
            Assert.AreEqual(0f, agent.StartBrakeChance);
            Assert.AreEqual(0f, agent.StartPoseBlend);
            Assert.AreEqual(0f, agent.SpeedLinear);

            agent.StartPaceMin = 0.2f; agent.StartPaceMax = 0.5f; agent.StartBrakeChance = 1f; agent.SpeedLinear = 1f;
            agent.StartPoseBlend = 1f; agent.EpisodeSeconds = 5f; agent.StartStopChance = 1f;
            agent.OnEpisodeBegin();                                  // no trainer: every setting at its default
            Assert.AreEqual(1f, agent.StartPaceMin);
            Assert.AreEqual(1f, agent.StartPaceMax);
            Assert.AreEqual(0f, agent.StartBrakeChance);
            Assert.AreEqual(0f, agent.StartPoseBlend);
            Assert.AreEqual(0f, agent.EpisodeSeconds);
            Assert.AreEqual(0f, agent.StartStopChance);
            Assert.AreEqual(0f, agent.SpeedLinear);
        }

        [Test]
        public void EpisodeSeconds_CutsAnEpisodeOff_OnlyWhenSet()
        {
            Assert.IsFalse(agent.TimeUp(1000000), "0 = off: only MaxStep ends an episode");
            agent.EpisodeSeconds = 5f;
            int steps = Mathf.RoundToInt(5f / Time.fixedDeltaTime);
            Assert.IsFalse(agent.TimeUp(steps - 1));
            Assert.IsTrue(agent.TimeUp(steps));
        }

        [Test]
        public void AStopStart_PutsTheBodyIntoTheStopClip_ToldToStand()
        {
            Command("Walk");
            MotionClip stop = Load("Stop");
            agent.StartStopChance = 1f;
            agent.SwitchGrace = 2f;
            float from = stop.TimeAtSpeed(HumanoidAgent.WalkSpeed);
            for (int i = 0; i < 5; i++)
            {
                Random.InitState(i);
                agent.StartFromReference(Vector3.zero, 0f);
                Assert.AreSame(stop, agent.Reference.clip);
                Assert.AreEqual(0f, agent.TargetSpeed);
                Assert.That(agent.Reference.Time, Is.InRange(from, stop.Length));
                Assert.AreEqual(ClipSpeed(agent.Reference), Speed, 0.02f, "moving as the clip does at that moment");
                Assert.Less(agent.Drift, 0.05f);
                Assert.IsTrue(agent.InGrace);
            }
        }

        [Test]
        public void ABlendedStart_GoesFromTheStandingPoseToTheStride_WithThePartsStillJoined()
        {
            MotionReference idle = new MotionReference(Load("Idle"), Vector3.zero, 0f, 0f);
            MotionReference walk = new MotionReference(Load("Walk"), Vector3.zero, 0f, 0.4f);
            foreach (float blend in new[] { 0f, 0.5f, 1f })
            {
                body.SetPose(walk, idle, blend, 0f, blend);
                for (int i = 0; i < body.segments.Count; i++)
                {
                    Segment s = body.segments[i];
                    Vector3 at = s.rb.position;
                    if (blend == 1f) Assert.Less(Vector3.Distance(walk.Positions[i], at), 1e-3f, s.name + ": the stride");
                    if (blend == 0f) Assert.Less(Vector3.Distance(idle.Positions[i], at), 1e-3f, s.name + ": standing");
                    if (s.joint == null) continue;
                    Rigidbody parent = s.joint.connectedBody;
                    Vector3 mine = at + s.rb.rotation * Vector3.Scale(s.joint.anchor, s.rb.transform.lossyScale);
                    Vector3 theirs = parent.position + parent.rotation * Vector3.Scale(s.joint.connectedAnchor, parent.transform.lossyScale);
                    // the clips themselves leave up to 4 cm at the shoulders
                    Assert.Less(Vector3.Distance(mine, theirs), 0.06f, $"{s.name} at {blend}: joined to {parent.name}");
                }
                Assert.AreEqual(blend * ClipSpeed(walk), Speed, 0.02f, $"moving at {blend} of the stride's speed");
            }
        }

        [Test]
        public void WithBlendOn_AStartAtNoPace_IsAStandingBodyToldToWalk()
        {
            MotionClip walk = Command("Walk"), idle = Load("Idle");
            agent.StartPaceMin = agent.StartPaceMax = 0f;
            agent.StartPoseBlend = 1f;
            agent.SwitchGrace = 2f;
            agent.StartFromReference(Vector3.zero, 0f);
            Assert.AreSame(walk, agent.Reference.clip);
            Assert.AreEqual(walk.Speed, agent.TargetSpeed, 1e-4f);
            Assert.Less(Speed, 0.02f);
            var standing = new MotionReference(idle, Vector3.zero, 0f, 0f);
            for (int i = 0; i < body.segments.Count; i++)
                Assert.Less(Vector3.Distance(standing.Positions[i], body.segments[i].rb.position), 1e-3f, body.segments[i].name);
            Assert.IsTrue(agent.InGrace);
        }

        [Test]
        public void Off_AStartIsAsBefore_WithNoRandomDraw()
        {
            foreach (string name in new[] { "Walk", "Idle" })
            {
                MotionClip clip = Command(name);
                MotionReference reference = agent.Reference;
                Random.InitState(7);
                float next = Random.value;
                Random.InitState(7);
                agent.StartFromReference(Vector3.zero, 0f);
                Assert.AreEqual(next, Random.value, name + ": the random sequence is untouched");
                Assert.AreSame(reference, agent.Reference, name);
                Assert.AreSame(clip, agent.Reference.clip, name);
                Assert.IsFalse(agent.InGrace, name);
                for (int i = 0; i < body.segments.Count; i++)
                {
                    Assert.Less(Vector3.Distance(reference.Positions[i], body.segments[i].rb.position), 1e-3f, name);
                    Assert.Less(Vector3.Distance(reference.Velocity(i), body.segments[i].rb.linearVelocity), 1e-3f, name);
                }
            }
        }

        [Test]
        public void AWalkStartAtAQuarterPace_HasTheWalkPose_MovesSlowly_AndKeepsItsClipWithItDuringTheGrace()
        {
            MotionClip walk = Command("Walk");
            agent.StartPaceMin = agent.StartPaceMax = 0.25f;
            agent.SwitchGrace = 2f;
            agent.MaxDrift = 2f;
            agent.StartFromReference(Vector3.zero, 0f);

            Assert.AreSame(walk, agent.Reference.clip);
            Assert.AreEqual(walk.Speed, agent.TargetSpeed, 1e-4f, "told to walk at full speed");
            Assert.AreEqual(0.25f * ClipSpeed(agent.Reference), Speed, 0.02f, "but moving at a quarter of it");
            Assert.Less(Vector3.Distance(agent.Reference.Positions[0], body.segments[0].rb.position), 1e-3f, "in the clip's pose");
            Assert.IsTrue(agent.InGrace);

            float imitation = agent.StepImitation();
            Assert.That(imitation, Is.InRange(0.3f, 1f), "the pose matches; only the speeds lag");
            agent.Reference.Advance(1.5f);
            Assert.IsFalse(agent.FellBehind, "not during the grace");
            agent.FollowBody(0.02f);
            Assert.Less(agent.Drift, 0.01f, "the clip stays with the body");
        }

        [Test]
        public void ABrakeStart_IsAWalkingBodyToldToStand_AsASwitchMakesIt()
        {
            Command("Idle");
            MotionClip stop = Load("Stop"), idle = Load("Idle"), walk = Load("Walk");
            agent.StartBrakeChance = 1f;
            agent.SwitchGrace = 2f;
            agent.StartFromReference(Vector3.zero, 0f);

            Assert.AreSame(stop, agent.Reference.clip, "the stop clip, as Stand() from a walk");
            Assert.AreEqual(0f, agent.TargetSpeed, "told to stand");
            Assert.Greater(Speed, 0.7f * walk.Speed, "walking");
            Assert.IsTrue(agent.InGrace);
            Assert.Less(agent.Drift, 0.01f);
            Assert.GreaterOrEqual(agent.Reference.Time, stop.TimeAtSpeed(walk.Speed) - 1e-4f);

            agent.Reference.Advance(stop.Length);
            agent.UpdateCommand(0.02f);
            Assert.AreSame(idle, agent.Reference.clip, "then the idle clip");
        }

        [Test]
        public void ABrakeStartAtALowerPace_MovesMoreSlowly()
        {
            Command("Idle");
            MotionClip walk = Load("Walk");
            agent.StartBrakeChance = 1f;
            agent.StartPaceMin = 0.2f;
            Random.InitState(3);
            for (int i = 0; i < 5; i++)
            {
                Command("Idle");
                agent.StartFromReference(Vector3.zero, 0f);
                Assert.That(Speed, Is.InRange(0.1f * walk.Speed, 1.15f * walk.Speed));
                Assert.AreEqual(0f, agent.TargetSpeed);
            }
        }

        [Test]
        public void TheLinearSpeedTerm_GivesASlopeWhereTheUsualCurvesAreFlat()
        {
            float Reward(float linear, float command, float speed)
            {
                agent.SpeedLinear = linear;
                agent.TargetSpeed = command;
                foreach (var s in body.segments) s.rb.linearVelocity = Vector3.forward * speed;
                return agent.StepReward();
            }

            const float walk = HumanoidAgent.WalkSpeed;
            float full = Reward(0f, walk, walk);                      // speed match 1: facing x posture
            Assert.Greater(full, 0.5f);
            Assert.AreEqual(0.5625f * full, Reward(0f, walk, 0.5f * walk), 1e-3f, "the usual curve");
            Assert.AreEqual(0.5f * full, Reward(1f, walk, 0.5f * walk), 1e-3f, "linear");
            Assert.AreEqual(0.53125f * full, Reward(0.5f, walk, 0.5f * walk), 1e-3f, "half of each");
            Assert.AreEqual(0f, Reward(1f, walk, 0f), 1e-3f, "standing when told to walk");
            Assert.AreEqual(full, Reward(1f, 0f, 0f), 1e-3f, "standing when told to stand");
            Assert.AreEqual(0.5f * full, Reward(1f, 0f, 0.5f * walk), 1e-3f, "half way to a stop");
            Assert.AreEqual(Mathf.Exp(-2f * 0.5625f) * full, Reward(0f, 0f, 0.5f * walk), 1e-3f, "off: unchanged");
        }
    }
}
