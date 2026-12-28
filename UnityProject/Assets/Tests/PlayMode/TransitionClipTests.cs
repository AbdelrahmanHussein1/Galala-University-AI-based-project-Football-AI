using FootballArena.Motor;
using NUnit.Framework;
using UnityEngine;

/// <summary>The made start and stop clips, and the walker using them as its reference.</summary>
public class TransitionClipTests
{
    const string PrefabPath = "Assets/Characters/Footballer/HumanoidWhite.prefab";
    const string Motions = "Assets/Characters/Footballer/Motions/";
    GameObject root, ground;
    HumanoidBody body;
    HumanoidAgent agent;

    static MotionClip Source(string name)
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
        root = Object.Instantiate(prefab);
        body = root.GetComponent<HumanoidBody>();
        agent = root.GetComponent<HumanoidAgent>();
        Assert.AreEqual(2, agent.StartClips.Length, "run TransitionBaker.Bake() first");
        Assert.AreEqual(8, agent.StopClips.Length, "run TransitionBaker.Bake() first");
    }

    [TearDown]
    public void TearDown()
    {
        Object.DestroyImmediate(root);
        Object.DestroyImmediate(ground);
    }

    static Vector3[] Pose(MotionClip clip, float time, out Quaternion[] rotations)
    {
        var positions = new Vector3[clip.segmentCount];
        rotations = new Quaternion[clip.segmentCount];
        clip.Sample(time, positions, rotations);
        return positions;
    }

    /// <summary>The two poses are the same once their hips are over each other.</summary>
    static void AssertSamePose(MotionClip a, float timeA, MotionClip b, float timeB, float within, string what)
    {
        Vector3[] p = Pose(a, timeA, out Quaternion[] r), q = Pose(b, timeB, out Quaternion[] s);
        Vector3 shift = q[0] - p[0];
        shift.y = 0f;
        for (int i = 0; i < p.Length; i++)
        {
            Assert.Less(Vector3.Distance(p[i] + shift, q[i]), within, $"{what}: part {i} position");
            Assert.Less(Quaternion.Angle(r[i], s[i]), 2f, $"{what}: part {i} rotation");
        }
    }

    [Test]
    public void TheClips_RunFromStandingToWalkingAndBack_WithPartsJoinedAndAFootOnTheGround()
    {
        MotionClip idle = Source("Idle"), walk = Source("Walk");
        var all = new System.Collections.Generic.List<MotionClip>(agent.StartClips);
        all.AddRange(agent.StopClips);
        foreach (MotionClip clip in all)
        {
            Assert.IsTrue(clip.IsTransition, clip.name);
            bool starting = clip.name.StartsWith(TransitionClips.StartName);
            Assert.AreEqual(starting, clip.Starts, clip.name);
            Assert.AreEqual(starting ? 0f : 1f, clip.PaceAt(0f), 1e-3f, clip.name);
            Assert.AreEqual(starting ? 1f : 0f, clip.PaceAt(clip.Length), 1e-3f, clip.name);
            float end = starting ? clip.Length : 0f, still = starting ? 0f : clip.Length;
            AssertSamePose(clip, still, idle, 0f, 0.01f, clip.name + " standing end");
            AssertSamePose(clip, end, walk, clip.ObservedPhase(end) * walk.Length, 0.01f, clip.name + " walking end");
            for (int f = 0; f < clip.FrameCount; f++)
            {
                Vector3[] p = Pose(clip, f / clip.frameRate, out Quaternion[] r);
                float sole = TransitionClips.LowestSole(body, p, r);
                // as deep as the walk clip itself goes (5.3 cm), no deeper
                Assert.That(sole, Is.InRange(-0.06f, 0.01f), $"{clip.name} frame {f}: lowest sole");
                for (int i = 0; i < body.segments.Count; i++)
                {
                    var joint = body.segments[i].joint;
                    if (joint == null) continue;
                    int parent = body.Parent(i);
                    Vector3 mine = p[i] + r[i] * Vector3.Scale(joint.anchor, body.segments[i].rb.transform.lossyScale);
                    Vector3 theirs = p[parent] + r[parent] * Vector3.Scale(joint.connectedAnchor, body.segments[parent].rb.transform.lossyScale);
                    Assert.Less(Vector3.Distance(mine, theirs), 0.06f, $"{clip.name} frame {f}: {body.segments[i].name}");
                }
            }
        }
        Assert.AreNotEqual(agent.StartClips[0].gaitPhase[0], agent.StartClips[1].gaitPhase[0], "a left and a right start");
    }

    [Test]
    public void Entry_PicksTheStopThatMatchesTheStride()
    {
        for (int k = 0; k < 8; k++)
        {
            (MotionClip clip, float time) = TransitionClips.Entry(agent.StopClips, 1f, k / 8f + 0.02f, 0);
            Assert.AreEqual("WalkStop_" + k, clip.name);
            Assert.Less(time, 0.1f, "at its beginning (a frame on may be closer in phase)");
        }
        (MotionClip start, float at) = TransitionClips.Entry(agent.StartClips, 0f, 0.7f, 1);
        Assert.AreEqual("StartWalk_1", start.name, "from standing, pick chooses the foot");
        Assert.AreEqual(0f, at, 1e-4f);
        (_, float half) = TransitionClips.Entry(agent.StartClips, 0.5f, 0.2f, 0);
        Assert.AreEqual(TransitionClips.Ramp / 2f, half, 0.2f);
    }

    [Test]
    public void Off_CommandsGoStraightToTheWalkClip()
    {
        agent.BeginStanding();
        agent.Walk();
        Assert.IsFalse(agent.Reference.clip.IsTransition);
        Assert.AreSame(agent.WalkClip, agent.Reference.clip);
        Assert.AreEqual(agent.TargetSpeed, agent.RewardSpeed);
    }

    [Test]
    public void On_AWalkCommandGoesThroughAStartClip_ThenTheWalkClip()
    {
        agent.UseTransitions = true;
        agent.BeginStanding();
        agent.Walk();
        MotionClip start = agent.Reference.clip;
        Assert.IsTrue(start.Starts);
        Assert.AreEqual(agent.WalkClip.Speed, agent.TargetSpeed, 1e-4f, "the command says walk at once");
        Assert.Less(agent.RewardSpeed, 0.1f, "the reward asks for the clip's speed");
        agent.Reference.Advance(TransitionClips.Ramp / 2f);
        Assert.That(agent.RewardSpeed, Is.InRange(0.2f, 1.1f));
        agent.Reference.Advance(TransitionClips.Ramp / 2f + 0.05f);
        Assert.AreEqual(agent.TargetSpeed, agent.RewardSpeed, 1e-4f, "at walking pace the command's speed again");
        float phase = agent.Reference.Phase;
        agent.Reference.Advance(start.Length);
        phase = agent.Reference.Phase;
        agent.UpdateCommand(0.02f);
        Assert.AreSame(agent.WalkClip, agent.Reference.clip);
        Assert.AreEqual(0f, Mathf.DeltaAngle(phase * 360f, agent.Reference.Phase * 360f), 3f, "on in the same stride");
    }

    [Test]
    public void On_AStandCommandGoesThroughAStopClip_ThenTheIdleClip()
    {
        agent.UseTransitions = true;
        MotionClip walk = agent.WalkClip;
        agent.Reference = new MotionReference(walk, Vector3.zero, 0f, 0.6f * walk.Length);
        agent.TargetSpeed = walk.Speed;
        agent.Stand();
        MotionClip stop = agent.Reference.clip;
        Assert.IsTrue(stop.IsTransition);
        Assert.IsFalse(stop.Starts);
        Assert.AreEqual(0f, agent.TargetSpeed);
        Assert.AreEqual(0f, Mathf.DeltaAngle(0.6f * 360f, agent.Reference.Phase * 360f), 30f);
        Assert.AreEqual(walk.Speed, agent.RewardSpeed, 0.35f, "still walking as the stop begins");
        agent.Reference.Advance(stop.Length);
        Assert.Less(agent.RewardSpeed, 0.05f);
        agent.UpdateCommand(0.02f);
        Assert.AreSame(agent.IdleClip, agent.Reference.clip);
    }

    [Test]
    public void EpisodesCanStartAlongEitherClip()
    {
        agent.UseTransitions = true;
        agent.TransitionStartChance = 1f;
        agent.SwitchGrace = 2f;
        foreach (int kind in new[] { 1, 2 })
        {
            agent.TransitionKind = kind;
            for (int i = 0; i < 6; i++)
            {
                Random.InitState(i);
                agent.StartFromReference(Vector3.zero, 0f);
                MotionClip clip = agent.Reference.clip;
                Assert.IsTrue(clip.IsTransition);
                Assert.AreEqual(kind == 1, clip.Starts);
                Assert.AreEqual(kind == 1 ? agent.WalkClip.Speed : 0f, agent.TargetSpeed, 1e-4f);
                Assert.That(agent.Reference.Time, Is.InRange(0f, clip.Length));
                Assert.Less(Vector3.Distance(agent.Reference.Positions[0], body.Root.position), 1e-3f, "the body is in the clip's pose");
                Vector3 velocity = Vector3.zero;
                for (int s = 0; s < body.segments.Count; s++) velocity += agent.Reference.Velocity(s);
                velocity /= body.segments.Count;
                Vector3 mine = body.AverageVelocity;
                Assert.Less(Vector3.Distance(velocity, mine), 0.1f, "and moves as it does");
                Assert.IsTrue(agent.InGrace);
            }
        }
    }
}
