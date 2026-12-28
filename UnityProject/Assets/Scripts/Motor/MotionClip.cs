using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>
    /// A Mixamo animation baked into poses of the humanoid's 14 physics parts (HumanoidBuilder.BakeMotions): for every
    /// frame, every part's world position and rotation, with the character starting at the origin and facing +z. It is
    /// the reference for the imitation reward (DeepMimic): the policy is rewarded for moving its parts like the clip.
    /// Nothing here plays an animation; the clip is only data to compare against.
    /// </summary>
    public class MotionClip : ScriptableObject
    {
        public string sourceFile;
        public float frameRate = 30f;
        public bool loop;
        public int segmentCount;
        public Vector3[] positions;          // [frame * segmentCount + part]
        public Quaternion[] rotations;
        [Header("Kicks only")]
        public bool isKick;
        public float strikeTime;             // when the kicking foot moves fastest: the moment of contact
        public int strikeFoot = -1;          // part index of the kicking foot
        public Vector3 ballPosition;         // where the ball must lie for the clip's foot to hit it (y = 0)
        [Header("Start and stop clips only (TransitionClips), one value per frame")]
        public float[] gaitPhase;            // where in the walk cycle, in cycles (not wrapped)
        public float[] gaitPace;             // 0 = standing, 1 = walking

        /// <summary>A made start or stop clip: it knows its pace and walk phase at every moment.</summary>
        public bool IsTransition => gaitPace != null && gaitPace.Length > 0 && gaitPace.Length == FrameCount;
        /// <summary>A transition from standing to walking (not from walking to standing).</summary>
        public bool Starts => IsTransition && gaitPace[gaitPace.Length - 1] > gaitPace[0];

        float At(float[] values, float time)
        {
            float f = Mathf.Clamp(time * frameRate, 0f, FrameCount - 1);
            int a = Mathf.Min((int)f, FrameCount - 2);
            return Mathf.Lerp(values[a], values[a + 1], f - a);
        }

        public float PaceAt(float time) => At(gaitPace, time);

        /// <summary>The phase the walker is told: a transition's own walk phase, else Phase.</summary>
        public float ObservedPhase(float time) => IsTransition ? Mathf.Repeat(At(gaitPhase, time), 1f) : Phase(time);

        public int FrameCount => segmentCount > 0 && positions != null ? positions.Length / segmentCount : 0;
        public float Length => Mathf.Max(1e-3f, (FrameCount - 1) / frameRate);

        /// <summary>Hips movement over one play of the clip, flat. A loop repeats it every cycle.</summary>
        public Vector3 CycleOffset
        {
            get
            {
                Vector3 d = positions[(FrameCount - 1) * segmentCount] - positions[0];
                d.y = 0f;
                return d;
            }
        }

        /// <summary>The clip's ground speed in m/s (0 for standing clips).</summary>
        public float Speed => CycleOffset.magnitude / Length;

        /// <summary>The pose at a time in seconds. A loop keeps going (each cycle moves on by CycleOffset); others hold the last frame.</summary>
        public void Sample(float time, Vector3[] pos, Quaternion[] rot)
        {
            float t = time;
            int cycles = 0;
            if (loop)
            {
                cycles = Mathf.FloorToInt(time / Length);
                t = time - cycles * Length;
            }
            float f = Mathf.Clamp(t * frameRate, 0f, FrameCount - 1);
            int a = Mathf.Min((int)f, FrameCount - 2), b = a + 1;
            float w = f - a;
            Vector3 shift = CycleOffset * cycles;
            for (int s = 0; s < segmentCount; s++)
            {
                pos[s] = Vector3.Lerp(positions[a * segmentCount + s], positions[b * segmentCount + s], w) + shift;
                rot[s] = Quaternion.Slerp(rotations[a * segmentCount + s], rotations[b * segmentCount + s], w);
            }
        }

        /// <summary>
        /// The time in this clip whose pose is closest to another clip's pose at otherTime (the summed angle between
        /// every part's rotation; both clips face +z): where to pick this clip up when switching to it.
        /// </summary>
        public float ClosestTime(MotionClip other, float otherTime, float from = 0f)
        {
            var pos = new Vector3[segmentCount]; var rot = new Quaternion[segmentCount];
            var otherPos = new Vector3[other.segmentCount]; var otherRot = new Quaternion[other.segmentCount];
            other.Sample(otherTime, otherPos, otherRot);
            int n = Mathf.Min(segmentCount, other.segmentCount);
            float best = float.MaxValue, bestTime = from;
            for (int f = Mathf.CeilToInt(from * frameRate - 1e-3f); f < FrameCount; f++)
            {
                float t = f / frameRate;
                Sample(t, pos, rot);
                float cost = 0f;
                for (int s = 0; s < n; s++) cost += Quaternion.Angle(rot[s], otherRot[s]);
                if (cost < best) { best = cost; bestTime = t; }
            }
            return bestTime;
        }

        /// <summary>The first moment the hips move no faster than speed (m/s, flat), frame by frame; the end if never.</summary>
        public float TimeAtSpeed(float speed)
        {
            for (int f = 1; f < FrameCount; f++)
            {
                Vector3 d = positions[f * segmentCount] - positions[(f - 1) * segmentCount];
                d.y = 0f;
                if (d.magnitude * frameRate <= speed) return f / frameRate;
            }
            return Length;
        }

        /// <summary>Phase in [0, 1): how far through the clip (or through the current cycle of a loop).</summary>
        public float Phase(float time)
        {
            float p = time / Length;
            return loop ? p - Mathf.Floor(p) : Mathf.Clamp01(p);
        }
    }
}
