using System.Collections.Generic;
using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>
    /// Start and stop clips made from the idle and walk clips, so that a stand-to-walk or walk-to-stand command has a
    /// reference that leads through the transition. A pace goes smoothly between 0 and 1; the walk clip's phase is the
    /// integral of the pace (the steps slow down with it) and every joint is blended between the idle and the walk pose
    /// by it. The body travels as far as the walk clip does over that phase, times the pace (the stride being that much
    /// shorter too), so the hips' speed runs smoothly between 0 and the walk's.
    /// </summary>
    public static class TransitionClips
    {
        public const float Ramp = 1.1f;          // seconds from standing to walking pace, or back
        public const float StopHold = 0.2f;      // seconds of standing at the end of a stop
        public const string Folder = "Transitions";      // under Resources
        public const string StartName = "StartWalk", StopName = "WalkStop";

        /// <summary>How the body travels: keeping the planted foot still, the walk clip's travel scaled by the pace (the
        /// default), or one handing over to the other. The other two made the hips' speed dip and jump between the feet
        /// (TransitionBaker prints all three).</summary>
        public enum Root { PlantedFoot, ScaledWalk, Both }

        /// <summary>One transition. phase0: where in the walk cycle (0..1) the walking phase begins.</summary>
        public static MotionClip Make(HumanoidBody body, MotionClip idle, MotionClip walk, float phase0, bool starting, Root root = Root.ScaledWalk)
        {
            int n = walk.segmentCount;
            float fps = walk.frameRate, seconds = Ramp + (starting ? walk.Length : StopHold);
            int frames = Mathf.RoundToInt(seconds * fps) + 1;
            var clip = ScriptableObject.CreateInstance<MotionClip>();
            clip.frameRate = fps;
            clip.loop = false;
            clip.segmentCount = n;
            clip.positions = new Vector3[frames * n];
            clip.rotations = new Quaternion[frames * n];
            clip.gaitPhase = new float[frames];
            clip.gaitPace = new float[frames];
            clip.sourceFile = $"{idle.name} and {walk.name}, phase {phase0:0.000}, {root}";

            var standPos = new Vector3[n]; var standRot = new Quaternion[n];
            idle.Sample(0f, standPos, standRot);
            Vector3 standHips = Flat(standPos[0]);
            for (int i = 0; i < n; i++) standPos[i] -= standHips;
            float standSole = LowestSole(body, standPos, standRot);

            var walkPos = new Vector3[n]; var walkRot = new Quaternion[n];
            var pos = new Vector3[n]; var rot = new Quaternion[n];
            var soles = new Vector3[2]; var before = new Vector3[2];
            int[] feet = Feet(body);
            float phase = phase0;
            Vector3 travel = Vector3.zero;
            const int substeps = 8;
            for (int f = 0; f < frames; f++)
            {
                float pace = Pace(f / fps, starting), moved = 0f;
                if (f > 0)
                    for (int k = 0; k < substeps; k++)
                        moved += Pace((f - 1 + (k + 0.5f) / substeps) / fps, starting) / (substeps * fps * walk.Length);
                phase += moved;

                float at = Mathf.Repeat(phase, 1f) * walk.Length;
                walk.Sample(at, walkPos, walkRot);
                // the walk pose without the ground it has covered (its sway stays)
                Vector3 covered = Flat(walk.positions[0]) + walk.CycleOffset * (at / walk.Length);
                for (int i = 0; i < n; i++) walkPos[i] -= covered;
                float walkSole = LowestSole(body, walkPos, walkRot);

                body.Blend(standPos, standRot, walkPos, walkRot, pace, pos, rot);
                // the lowest foot as low as in the two clips
                float lift = Mathf.Lerp(standSole, walkSole, pace) - LowestSole(body, pos, rot);
                for (int i = 0; i < n; i++) pos[i].y += lift;

                for (int k = 0; k < 2; k++) soles[k] = Sole(body, feet[k], pos[feet[k]], rot[feet[k]]);
                if (f > 0)
                {
                    Vector3 walked = walk.CycleOffset * moved;
                    float low = Mathf.Min(soles[0].y, soles[1].y);
                    float a = Mathf.Exp(-(soles[0].y - low) / 0.01f), b = Mathf.Exp(-(soles[1].y - low) / 0.01f);
                    Vector3 planted = -(a * Flat(soles[0] - before[0]) + b * Flat(soles[1] - before[1])) / (a + b);
                    travel += root == Root.PlantedFoot ? planted
                            : root == Root.ScaledWalk ? walked * pace
                            : Vector3.Lerp(planted, walked, pace * pace);
                }
                before[0] = soles[0];
                before[1] = soles[1];

                for (int i = 0; i < n; i++)
                {
                    clip.positions[f * n + i] = pos[i] + travel;
                    clip.rotations[f * n + i] = rot[i];
                }
                clip.gaitPhase[f] = phase;
                clip.gaitPace[f] = pace;
            }
            return clip;
        }

        /// <summary>The pace at a time: a smooth step from 0 to 1 over Ramp seconds, or from 1 to 0.</summary>
        public static float Pace(float time, bool starting)
        {
            float x = Mathf.Clamp01(time / Ramp);
            float s = x * x * (3f - 2f * x);
            return starting ? s : 1f - s;
        }

        /// <summary>The walk phase (0..1) at which a foot is furthest behind the hips: that foot steps out next.</summary>
        public static float PhaseFootBehind(HumanoidBody body, MotionClip walk, bool left)
        {
            int n = walk.segmentCount, foot = Feet(body)[left ? 0 : 1];
            var pos = new Vector3[n]; var rot = new Quaternion[n];
            float best = float.MaxValue, phase = 0f;
            for (int k = 0; k < 64; k++)
            {
                walk.Sample(k / 64f * walk.Length, pos, rot);
                float z = pos[foot].z - pos[0].z;
                if (z < best) { best = z; phase = k / 64f; }
            }
            return phase;
        }

        static Vector3 Flat(Vector3 v) => new Vector3(v.x, 0f, v.z);

        /// <summary>The indices of the left and right foot.</summary>
        public static int[] Feet(HumanoidBody body) => new[]
        {
            body.segments.FindIndex(s => s.name == "LeftFoot"), body.segments.FindIndex(s => s.name == "RightFoot")
        };

        /// <summary>The middle of a foot's sole in a pose: x and z of the box's middle, y of its lowest corner.</summary>
        public static Vector3 Sole(HumanoidBody body, int foot, Vector3 position, Quaternion rotation)
        {
            var box = body.segments[foot].rb.GetComponent<BoxCollider>();
            Vector3 middle = position + rotation * box.center, half = box.size * 0.5f;
            float low = float.MaxValue;
            for (int x = -1; x <= 1; x += 2)
                for (int y = -1; y <= 1; y += 2)
                    for (int z = -1; z <= 1; z += 2)
                        low = Mathf.Min(low, (position + rotation * (box.center + Vector3.Scale(half, new Vector3(x, y, z)))).y);
            return new Vector3(middle.x, low, middle.z);
        }

        public static float LowestSole(HumanoidBody body, Vector3[] pos, Quaternion[] rot)
        {
            int[] feet = Feet(body);
            return Mathf.Min(Sole(body, feet[0], pos[feet[0]], rot[feet[0]]).y, Sole(body, feet[1], pos[feet[1]], rot[feet[1]]).y);
        }

        /// <summary>The baked clips from Resources, in name order; empty when none were baked.</summary>
        public static MotionClip[] Load(string name)
        {
            var found = new List<MotionClip>();
            foreach (MotionClip clip in Resources.LoadAll<MotionClip>(Folder))
                if (clip.name.StartsWith(name) && clip.IsTransition) found.Add(clip);
            found.Sort((a, b) => string.CompareOrdinal(a.name, b.name));
            return found.ToArray();
        }

        /// <summary>
        /// Where to take up a transition from a body going at pace (0..1) in phase (0..1) of its stride: the clip and time
        /// whose pace and phase are closest. From standing (pace 0) every clip's start is as good: pick chooses among ties.
        /// </summary>
        public static (MotionClip clip, float time) Entry(MotionClip[] clips, float pace, float phase, int pick)
        {
            MotionClip best = null;
            float time = 0f, cost = float.MaxValue;
            for (int c = 0; c < clips.Length; c++)
            {
                MotionClip clip = clips[(c + pick) % clips.Length];
                for (int f = 0; f < clip.FrameCount; f++)
                {
                    float d = Mathf.Abs(Mathf.Repeat(clip.gaitPhase[f] - phase + 0.5f, 1f) - 0.5f);
                    float e = clip.gaitPace[f] - pace;
                    float here = e * e + 4f * pace * d * d;
                    if (here < cost - 1e-6f) { cost = here; best = clip; time = f / clip.frameRate; }
                }
            }
            return (best, time);
        }
    }
}
