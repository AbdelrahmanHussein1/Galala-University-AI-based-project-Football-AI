using System.Linq;
using System.Text;
using FootballArena.Motor;
using UnityEditor;
using UnityEngine;

namespace FootballArena.EditorTools
{
    /// <summary>
    /// Bakes the start and stop clips (TransitionClips) into Assets/Resources/Transitions and checks them: joint gaps,
    /// the height and sliding of the feet, and the hips' speed. Writes only its own assets.
    /// Command line: -executeMethod FootballArena.EditorTools.TransitionBaker.Bake (lines starting CLIPCHECK in the log).
    /// </summary>
    public static class TransitionBaker
    {
        const string AssetFolder = "Assets/Resources/" + TransitionClips.Folder;
        const int StopPhases = 8;

        [MenuItem("Football Arena/Humanoid/Bake start and stop clips")]
        public static void Bake()
        {
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(HumanoidBuilder.WhitePrefabPath);
            MotionClip Source(string name) => AssetDatabase.LoadAssetAtPath<MotionClip>($"{HumanoidBuilder.MotionsFolder}/{name}.asset");
            MotionClip idle = Source("Idle"), walk = Source("Walk");
            var instance = Object.Instantiate(prefab);
            try
            {
                var body = instance.GetComponent<HumanoidBody>();
                if (!AssetDatabase.IsValidFolder("Assets/Resources")) AssetDatabase.CreateFolder("Assets", "Resources");
                if (!AssetDatabase.IsValidFolder(AssetFolder)) AssetDatabase.CreateFolder("Assets/Resources", TransitionClips.Folder);
                var report = new StringBuilder();
                foreach (var root in new[] { TransitionClips.Root.PlantedFoot, TransitionClips.Root.ScaledWalk, TransitionClips.Root.Both })
                {
                    float left = TransitionClips.PhaseFootBehind(body, walk, true);
                    report.AppendLine("CLIPCHECK root " + root);
                    report.AppendLine(Check(body, TransitionClips.Make(body, idle, walk, left, true, root), "start"));
                    report.AppendLine(Check(body, TransitionClips.Make(body, idle, walk, 0f, false, root), "stop"));
                }
                for (int side = 0; side < 2; side++)
                    Save(body, TransitionClips.Make(body, idle, walk, TransitionClips.PhaseFootBehind(body, walk, side == 0), true),
                         TransitionClips.StartName + "_" + side, report);
                for (int k = 0; k < StopPhases; k++)
                    Save(body, TransitionClips.Make(body, idle, walk, k / (float)StopPhases, false), TransitionClips.StopName + "_" + k, report);
                foreach (string name in new[] { "Walk", "Idle", "Stop", "Shot", "Pass" })
                    report.AppendLine(Check(body, Source(name), name));
                AssetDatabase.SaveAssets();
                foreach (string line in report.ToString().Split('\n'))
                    if (line.Trim().Length > 0) Debug.Log(line.StartsWith("CLIPCHECK") ? line.TrimEnd() : "CLIPCHECK " + line.TrimEnd());
            }
            finally { Object.DestroyImmediate(instance); }
        }

        static void Save(HumanoidBody body, MotionClip clip, string name, StringBuilder report)
        {
            clip.name = name;
            report.AppendLine(Check(body, clip, name));
            string path = $"{AssetFolder}/{name}.asset";
            var existing = AssetDatabase.LoadAssetAtPath<MotionClip>(path);
            if (existing == null) { AssetDatabase.CreateAsset(clip, path); return; }
            EditorUtility.CopySerialized(clip, existing);
            EditorUtility.SetDirty(existing);
            Object.DestroyImmediate(clip);
        }

        /// <summary>One line of figures about a clip, frame by frame.</summary>
        public static string Check(HumanoidBody body, MotionClip clip, string name)
        {
            int n = clip.segmentCount;
            int[] feet = TransitionClips.Feet(body);
            float gap = 0f, low = float.MaxValue, high = float.MinValue, slid = 0f, weight = 0f, worst = 0f;
            var speeds = new StringBuilder();
            var soles = new Vector3[2];
            var pos = new Vector3[n];
            var rot = new Quaternion[n];
            for (int f = 0; f < clip.FrameCount; f++)
            {
                for (int i = 0; i < n; i++) { pos[i] = clip.positions[f * n + i]; rot[i] = clip.rotations[f * n + i]; }
                for (int i = 0; i < n; i++)
                {
                    var joint = body.segments[i].joint;
                    if (joint == null) continue;
                    int p = body.Parent(i);
                    Vector3 mine = pos[i] + rot[i] * Vector3.Scale(joint.anchor, body.segments[i].rb.transform.lossyScale);
                    Vector3 theirs = pos[p] + rot[p] * Vector3.Scale(joint.connectedAnchor, body.segments[p].rb.transform.lossyScale);
                    gap = Mathf.Max(gap, Vector3.Distance(mine, theirs));
                }
                for (int k = 0; k < 2; k++) soles[k] = TransitionClips.Sole(body, feet[k], pos[feet[k]], rot[feet[k]]);
                float sole = Mathf.Min(soles[0].y, soles[1].y);
                low = Mathf.Min(low, sole);
                high = Mathf.Max(high, sole);
                if (f > 0)
                {
                    // the planted foot (the lower one): the slowest of its sole's corners near the ground, so that a
                    // foot rolling from heel to toe does not count as sliding
                    int k = soles[0].y <= soles[1].y ? 0 : 1;
                    var box = body.segments[feet[k]].rb.GetComponent<BoxCollider>();
                    Vector3 half = box.size * 0.5f;
                    float slowest = float.MaxValue;
                    for (int x = -1; x <= 1; x += 2)
                        for (int z = -1; z <= 1; z += 2)
                        {
                            Vector3 corner = box.center + Vector3.Scale(half, new Vector3(x, -1f, z));
                            Vector3 now = pos[feet[k]] + rot[feet[k]] * corner;
                            Vector3 then = clip.positions[(f - 1) * n + feet[k]] + clip.rotations[(f - 1) * n + feet[k]] * corner;
                            if (now.y > sole + 0.02f) continue;
                            Vector3 d = now - then;
                            d.y = 0f;
                            slowest = Mathf.Min(slowest, d.magnitude * clip.frameRate);
                        }
                    if (slowest < float.MaxValue)
                    {
                        slid += slowest;
                        weight += 1f;
                        worst = Mathf.Max(worst, slowest);
                    }
                }
            }
            // hips speed, flat, over a fifth of a second around every 0.2 s
            for (float t = 0f; t <= clip.Length + 1e-3f; t += 0.2f)
            {
                var a = new Vector3[n]; var b = new Vector3[n];
                float from = Mathf.Max(0f, t - 0.1f), to = Mathf.Min(clip.Length, t + 0.1f);
                clip.Sample(from, a, rot);
                clip.Sample(to, b, rot);
                Vector3 d = b[0] - a[0];
                d.y = 0f;
                speeds.Append((d.magnitude / Mathf.Max(1e-3f, to - from)).ToString("0.00")).Append(' ');
            }
            return $"{name}: {clip.Length:0.00} s, widest joint gap {gap * 100f:0.0} cm, lowest sole {low * 100f:0.0} to {high * 100f:0.0} cm, " +
                   $"the planted foot slides {(weight > 0 ? slid / weight : 0f):0.00} m/s on average ({worst:0.00} at most), " +
                   $"hips m/s every 0.2 s: {speeds}";
        }
    }
}
