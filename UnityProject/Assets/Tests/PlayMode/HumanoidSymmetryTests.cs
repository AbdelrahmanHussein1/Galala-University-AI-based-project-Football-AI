using System.Collections;
using System.Collections.Generic;
using System.Text;
using FootballArena.Motor;
using NUnit.Framework;
using Unity.MLAgents;
using UnityEngine;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    /// <summary>
    /// Why does the mirrored (left-foot) kick score 0.13 against 0.68 for the right foot? Diagnostics, not regression tests: they log a readable report.
    ///   1. BodySymmetryReport: how far the built body is from a mirror image of itself (HumanoidMirror.SymmetryReport). Asserts nothing.
    ///   2. ActionMapping_*: physics free. Random actions a: the joint targets after SetActions(a), against the targets after SetActions(MirrorAction(a)),
    ///      which must be the reflection of the partner's (derived from the joints' own frames, HumanoidMirror.MirrorTarget). Reported per joint and axis, with
    ///      sign errors apart from clamping. This is the only check that asserts.
    ///   3. MirroredRollout_*: physics. A body in the pass clip's pose at 0.2 s and a body in the mirrored clip's pose, driven by random actions and their
    ///      mirror; the deviation of the mirrored trajectories at 0.1, 0.2, 0.5 and 1 s, with a control (the same body run twice, translated) for the noise
    ///      floor. The trained network is not run: inference needs a ModelAsset (Unity.InferenceEngine), which the test assembly does not reference.
    /// Run with the "Diagnostics" category.
    /// </summary>
    [Category("Diagnostics")]
    public class HumanoidSymmetryTests
    {
        const string PrefabPath = "Assets/Characters/Footballer/HumanoidKickWhite.prefab";
        GameObject prefab, ground;
        readonly List<GameObject> spawned = new List<GameObject>();
        MotionClip pass;

        [SetUp]
        public void SetUp()
        {
            prefab = null;
#if UNITY_EDITOR
            prefab = UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);
#endif
            Assert.IsNotNull(prefab, "run HumanoidBuilder.BuildAll() first");
            ground = GameObject.CreatePrimitive(PrimitiveType.Cube);
            ground.transform.localScale = new Vector3(120f, 1f, 40f);
            ground.transform.position = new Vector3(10f, -0.5f, 0f);
            ground.AddComponent<TrainingGround>();
        }

        [TearDown]
        public void TearDown()
        {
            foreach (GameObject go in spawned) if (go != null) Object.DestroyImmediate(go);
            spawned.Clear();
            Object.DestroyImmediate(ground);
        }

        /// <summary>A kicker body with its agent switched off (nothing but the test moves it), standing at a point.</summary>
        HumanoidBody Spawn(Vector3 at)
        {
            GameObject go = Object.Instantiate(prefab);
            foreach (var r in go.GetComponentsInChildren<DecisionRequester>()) Object.DestroyImmediate(r);
            var agent = go.GetComponent<HumanoidKickAgent>();
            pass = agent.passMotion;
            agent.enabled = false;
            spawned.Add(go);
            var body = go.GetComponent<HumanoidBody>();
            body.ResetPose(at, 0f);
            return body;
        }

        static string F(float f) => f.ToString("0.000", System.Globalization.CultureInfo.InvariantCulture);

        static float[] RandomActions(int count, int seed, float amplitude = 1f)
        {
            var rng = new System.Random(seed);
            var a = new float[count];
            for (int i = 0; i < count; i++) a[i] = amplitude * (float)(rng.NextDouble() * 2.0 - 1.0);
            return a;
        }

        // ------------------------------------------------------------------------------------------------------------ 1. static report

        [Test]
        public void BodySymmetryReport()
        {
            HumanoidBody body = Spawn(Vector3.zero);
            string report = HumanoidMirror.SymmetryReport(body);
            var sb = new StringBuilder(report);
            sb.Append("\nRest positions mirrored (T-pose x symmetry), left minus mirrored right, metres:\n");
            for (int i = 0; i < body.segments.Count; i++)
            {
                int p = HumanoidMirror.Partner(i);
                if (p < i) continue;
                Vector3 l = body.segments[i].startPosition, r = body.segments[p].startPosition;
                Vector3 d = new Vector3(-l.x - r.x, l.y - r.y, l.z - r.z);
                sb.Append("  ").Append(body.segments[i].name).Append(p == i ? " (own reflection)" : " / " + body.segments[p].name)
                  .Append(": dx ").Append(F(d.x)).Append(", dy ").Append(F(d.y)).Append(", dz ").Append(F(d.z)).Append('\n');
            }
            Debug.Log(sb.ToString());
            Assert.IsFalse(string.IsNullOrEmpty(report));
        }

        // ------------------------------------------------------------------------------------------------------------ 2. action mapping

        struct Target { public Quaternion rotation; public Vector3 degrees; public float strength; }

        static Target[] Targets(HumanoidBody body)
        {
            var t = new Target[body.segments.Count];
            for (int i = 0; i < t.Length; i++)
            {
                Segment s = body.segments[i];
                if (s.joint == null) continue;
                t[i] = new Target { rotation = s.joint.targetRotation, degrees = s.targetDegrees, strength = s.strength };
            }
            return t;
        }

        /// <summary>
        /// For random actions a: SetActions(a) gives every joint a target; SetActions(MirrorAction(a)) must give the partner joint the reflection of it
        /// (the joint's own frames decide the reflection: HumanoidMirror.MirrorLocal), and a centre joint the reflection of its own. Per joint and axis:
        /// "sign" = the mirrored target is minus the expected, "clamped" = the expected angle lies outside the other side's range (a limit that is not
        /// mirrored), "other" = anything else. Asserts that there are no sign or other errors, no mismatched strengths, and the same on the quaternions.
        /// </summary>
        [Test]
        public void ActionMapping_MirroredActionGivesThePartnerTheReflectedTarget()
        {
            HumanoidBody body = Spawn(Vector3.zero);
            var segs = body.segments;
            var sign = new SortedDictionary<string, int>(); var clamped = new SortedDictionary<string, int>(); var other = new SortedDictionary<string, int>();
            var worst = new SortedDictionary<string, float>();
            string[] axisName = { "x", "y", "z" };
            int checkedAxes = 0, quaternionFails = 0, strengthFails = 0, mixedAxes = 0;
            string firstProblem = null;

            void Count(SortedDictionary<string, int> counts, string name) { counts.TryGetValue(name, out int times); counts[name] = times + 1; }

            for (int seed = 1; seed <= 60; seed++)
            {
                float[] a = RandomActions(body.ActionCount, 1000 + seed);
                body.SetActions(a);
                Target[] before = Targets(body);
                float[] m = (float[])a.Clone();
                HumanoidMirror.MirrorAction(m, body);
                body.SetActions(m);
                Target[] after = Targets(body);

                for (int i = 0; i < segs.Count; i++)
                {
                    Segment s = segs[i];
                    if (s.joint == null) continue;
                    int p = HumanoidMirror.Partner(i);
                    Segment d = segs[p];

                    bool anyClamp = false;
                    Vector3 mapped = new Vector3(HumanoidMirror.MirrorLocal(Vector3.right, s, d).x, HumanoidMirror.MirrorLocal(Vector3.up, s, d).y, HumanoidMirror.MirrorLocal(Vector3.forward, s, d).z);
                    bool diagonal = (HumanoidMirror.MirrorLocal(Vector3.right, s, d) - new Vector3(mapped.x, 0f, 0f)).magnitude < 1e-3f
                                    && (HumanoidMirror.MirrorLocal(Vector3.up, s, d) - new Vector3(0f, mapped.y, 0f)).magnitude < 1e-3f
                                    && (HumanoidMirror.MirrorLocal(Vector3.forward, s, d) - new Vector3(0f, 0f, mapped.z)).magnitude < 1e-3f;
                    if (!diagonal) mixedAxes++;
                    for (int axis = 0; axis < 3 && diagonal; axis++)
                    {
                        bool driven = axis == 0 ? s.driveX : axis == 1 ? s.driveY : s.driveZ;
                        if (!driven) continue;
                        checkedAxes++;
                        float expected = mapped[axis] * before[i].degrees[axis];
                        float actual = after[p].degrees[axis];
                        float low = axis == 0 ? d.lowX : axis == 1 ? -d.limitY : -d.limitZ, high = axis == 0 ? d.highX : axis == 1 ? d.limitY : d.limitZ;
                        string key = s.name + " -> " + d.name + " " + axisName[axis];
                        float error = Mathf.Abs(actual - expected);
                        worst.TryGetValue(key, out float w); worst[key] = Mathf.Max(w, error);
                        if (error <= 0.01f) continue;
                        if (expected < low - 0.01f || expected > high + 0.01f) { Count(clamped, key); anyClamp = true; }
                        else if (Mathf.Abs(actual + expected) <= 0.01f) { Count(sign, key); if (firstProblem == null) firstProblem = $"seed {seed}, {key}: expected {F(expected)}, got {F(actual)} (sign)"; }
                        else { Count(other, key); if (firstProblem == null) firstProblem = $"seed {seed}, {key}: expected {F(expected)}, got {F(actual)}"; }
                    }

                    Quaternion q = HumanoidMirror.MirrorTarget(before[i].rotation, s, d);
                    if (!anyClamp && Quaternion.Angle(q, after[p].rotation) > 0.05f)
                    {
                        quaternionFails++;
                        if (firstProblem == null) firstProblem = $"seed {seed}, {s.name} -> {d.name}: quaternion differs by {F(Quaternion.Angle(q, after[p].rotation))} degrees";
                    }
                    if (Mathf.Abs(after[p].strength - before[i].strength) > 1e-4f)
                    {
                        strengthFails++;
                        if (firstProblem == null) firstProblem = $"seed {seed}, {s.name} -> {d.name}: strength {F(before[i].strength)} became {F(after[p].strength)}";
                    }
                }
            }

            var sb = new StringBuilder();
            sb.Append("Action mapping: 60 random action vectors, ").Append(checkedAxes).Append(" joint axes compared (a target of the mirrored action against the reflected target of the partner).\n");
            sb.Append("Largest error in degrees per joint and axis:\n");
            foreach (var kv in worst) sb.Append("  ").Append(kv.Key).Append(": ").Append(F(kv.Value)).Append(kv.Value > 0.01f ? "   <-- " + (sign.ContainsKey(kv.Key) ? "SIGN " : "") + (other.ContainsKey(kv.Key) ? "OTHER " : "") + (clamped.ContainsKey(kv.Key) ? "CLAMPED " : "") : "").Append('\n');
            sb.Append("Sign errors: ").Append(sign.Count == 0 ? "none" : string.Join(", ", sign.Keys)).Append('\n');
            sb.Append("Other errors: ").Append(other.Count == 0 ? "none" : string.Join(", ", other.Keys)).Append('\n');
            sb.Append("Clamped (the expected angle is outside the other side's range): ").Append(clamped.Count == 0 ? "none" : string.Join(", ", clamped.Keys)).Append('\n');
            sb.Append("Quaternion mismatches (joints without clamping): ").Append(quaternionFails).Append(", strength mismatches: ").Append(strengthFails).Append(", joints whose axes mix: ").Append(mixedAxes).Append('\n');
            Debug.Log(sb.ToString());

            Assert.AreEqual(0, sign.Count + other.Count, "sign or other errors in the action mapping; first: " + firstProblem);
            Assert.AreEqual(0, quaternionFails, "target quaternions differ from the reflection; first: " + firstProblem);
            Assert.AreEqual(0, strengthFails, "strengths: " + firstProblem);
            Assert.AreEqual(0, mixedAxes, "the partner joints' frames mix the axes: a per-axis mirror is wrong");
            Assert.Greater(checkedAxes, 0);
        }

        // ------------------------------------------------------------------------------------------------------------ 3. dynamic rollout

        /// <summary>Largest distance (metres) and rotation difference (degrees) between body a and body b, each relative to its own origin; b is reflected (x negated, partner parts) when mirror.</summary>
        static void Deviation(HumanoidBody a, HumanoidBody b, Vector3 originA, Vector3 originB, bool mirror, out float metres, out float degrees, out string worstPart)
        {
            metres = degrees = 0f;
            worstPart = "";
            for (int s = 0; s < a.segments.Count; s++)
            {
                int p = mirror ? HumanoidMirror.Partner(s) : s;
                Vector3 pa = a.segments[s].rb.position - originA, pb = b.segments[p].rb.position - originB;
                Quaternion qb = b.segments[p].rb.rotation;
                if (mirror) { pb.x = -pb.x; qb = new Quaternion(qb.x, -qb.y, -qb.z, qb.w); }
                float d = (pa - pb).magnitude;
                if (d > metres) { metres = d; worstPart = a.segments[s].name; }
                degrees = Mathf.Max(degrees, Quaternion.Angle(a.segments[s].rb.rotation, qb));
            }
        }

        /// <summary>
        /// Body R in the pass clip's pose at 0.2 s, body L in the mirrored clip's pose (placed mirrored, 20 m away), and a control C in R's pose (translated).
        /// R and C get random actions a_t (a new one every 5 physics steps, as the agent decides), L gets MirrorAction(a_t). The deviation of the mirrored
        /// trajectories: a mapping error shows within 0.1 to 0.2 s; a limit that is not mirrored only when the actions reach it; the control's deviation is
        /// the noise floor (the same body, translated: float rounding and solver order only).
        /// </summary>
        [UnityTest]
        public IEnumerator MirroredRollout_RandomActions_DeviationCurve()
        {
            Vector3 oR = new Vector3(10f, 0f, 0f), oL = new Vector3(-10f, 0f, 0f), oC = new Vector3(30f, 0f, 0f);
            HumanoidBody right = Spawn(oR), left = Spawn(oL), control = Spawn(oC);
            MotionClip clip = pass, mirroredClip = HumanoidMirror.Mirrored(pass);
            int[] marks = { 5, 10, 25, 50 };
            string[] times = { "0.1 s", "0.2 s", "0.5 s", "1.0 s" };
            var sb = new StringBuilder("Mirrored rollout: pass clip at t = 0.2 s, 50 physics steps (1 s), a new random action every 5 steps. Deviation = largest distance (cm) / rotation (deg) over the 14 parts.\n");
            var meanMirror = new float[marks.Length]; var meanControl = new float[marks.Length];
            int cases = 0;

            foreach (float amplitude in new[] { 0f, 0.3f, 1f })
                foreach (int seed in new[] { 1, 2, 3 })
                {
                    right.SetPose(new MotionReference(clip, oR, 0f, 0.2f), 0f);
                    left.SetPose(new MotionReference(mirroredClip, oL, 0f, 0.2f), 0f);
                    control.SetPose(new MotionReference(clip, oC, 0f, 0.2f), 0f);
                    var rng = new System.Random(seed * 7 + (int)(amplitude * 10f));
                    float[] a = new float[right.ActionCount];
                    sb.Append("amplitude ").Append(amplitude.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture)).Append(", seed ").Append(seed).Append(":\n");
                    int mark = 0;
                    for (int step = 1; step <= 50; step++)
                    {
                        if ((step - 1) % 5 == 0)
                        {
                            int targets = right.TargetCount;
                            for (int i = 0; i < a.Length; i++)
                                a[i] = i < targets ? amplitude * (float)(rng.NextDouble() * 2.0 - 1.0) : (amplitude > 0f ? (float)(rng.NextDouble() * 0.5 + 0.5) : 1f);   // strengths: 0.75 to 1 of the maximum
                            float[] m = (float[])a.Clone();
                            HumanoidMirror.MirrorAction(m, left);
                            right.SetActions(a);
                            control.SetActions(a);
                            left.SetActions(m);
                        }
                        yield return new WaitForFixedUpdate();
                        if (mark < marks.Length && step == marks[mark])
                        {
                            Deviation(right, left, oR, oL, true, out float cm, out float deg, out string part);
                            Deviation(right, control, oR, oC, false, out float ccm, out float cdeg, out string cpart);
                            sb.Append("   ").Append(times[mark]).Append(": mirrored ").Append((cm * 100f).ToString("0.00", System.Globalization.CultureInfo.InvariantCulture)).Append(" cm / ")
                              .Append(deg.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture)).Append(" deg (worst: ").Append(part).Append("),  control ")
                              .Append((ccm * 100f).ToString("0.00", System.Globalization.CultureInfo.InvariantCulture)).Append(" cm / ").Append(cdeg.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture)).Append(" deg (worst: ").Append(cpart).Append(")\n");
                            meanMirror[mark] += cm; meanControl[mark] += ccm;
                            mark++;
                        }
                    }
                    sb.Append("   fallen after 1 s: R ").Append(right.Fallen).Append(", L ").Append(left.Fallen).Append(", control ").Append(control.Fallen).Append('\n');
                    cases++;
                }

            sb.Append("Mean over ").Append(cases).Append(" runs, largest part deviation (cm), mirrored pair against control:\n");
            for (int k = 0; k < marks.Length; k++)
                sb.Append("   ").Append(times[k]).Append(": ").Append((meanMirror[k] / cases * 100f).ToString("0.00", System.Globalization.CultureInfo.InvariantCulture)).Append(" against ")
                  .Append((meanControl[k] / cases * 100f).ToString("0.00", System.Globalization.CultureInfo.InvariantCulture)).Append('\n');
            Debug.Log(sb.ToString());
            Assert.Greater(cases, 0);
        }
    }
}
