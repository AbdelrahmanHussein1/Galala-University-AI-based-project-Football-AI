using System.Collections.Generic;
using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>One rigid body part of the physical humanoid, its joint to its parent, and the skin bone that copies it.</summary>
    [System.Serializable]
    public class Segment
    {
        public string name;
        public Rigidbody rb;
        public ConfigurableJoint joint;        // to the parent part; null for the hips
        public GroundContact contact;
        public bool isFoot;
        public bool driveX, driveY, driveZ;     // which axes the policy moves
        public float lowX, highX, limitY, limitZ;   // range of motion, degrees (Y and Z are symmetric: +-limit)
        public Vector3 startPosition;          // build pose, relative to the HumanoidBody transform
        public Quaternion startRotation;
        public Transform bone;                 // the skin bone that follows this part (may be null)
        public Quaternion boneRotationOffset;  // bone rotation relative to the part, captured in the build pose
        public Vector3 bonePositionOffset;     // hips only: bone position in the part's frame
        [System.NonSerialized] public Vector3 targetDegrees;
        [System.NonSerialized] public float strength = 1f;   // 0..1 of the maximum muscle force
    }

    /// <summary>
    /// The physical humanoid: 14 rigid parts joined by motorized joints (the "muscles"), built on the recipe of
    /// ML-Agents' Walker example: Rigidbody parts, ConfigurableJoint slerp drives (spring 40000, damper 5000), and a
    /// per-part strength the policy controls (0 to 20000), so it can stiffen a leg to carry weight and relax it to
    /// swing. An earlier ArticulationBody version could not hold a standing pose: its ankle motor delivered a tiny
    /// fraction of its torque while the foot was on the ground (docs/MOTOR_SKILLS.md).
    /// Actions: one target angle per moving joint axis (0 = the standing pose), then one strength per jointed part.
    /// The character's skin copies the parts' rotations every frame and has no physics of its own.
    /// </summary>
    public class HumanoidBody : MonoBehaviour
    {
        public List<Segment> segments = new List<Segment>();
        public float standingHipsHeight = 0.93f;
        public float standingHeadHeight = 1.48f;
        public float maxSpring = 40000f, damper = 5000f, maxForce = 20000f;
        [Tooltip("Physics solver iterations for the body's parts, as in ML-Agents' Walker. Unity does not save these in a " +
                 "prefab (they are runtime-only), so they are applied here; the project default (6, 1) leaves the jointed " +
                 "chain slack under load.")]
        public int solverIterations = 12, solverVelocityIterations = 12;

        void Awake() => ApplySolverIterations();

        public void ApplySolverIterations()
        {
            foreach (Segment s in segments)
            {
                if (s.rb == null) continue;
                s.rb.solverIterations = solverIterations;
                s.rb.solverVelocityIterations = solverVelocityIterations;
            }
        }

        public Rigidbody Root => segments[0].rb;

        public int TargetCount
        {
            get
            {
                int n = 0;
                foreach (Segment s in segments) if (s.joint != null) n += (s.driveX ? 1 : 0) + (s.driveY ? 1 : 0) + (s.driveZ ? 1 : 0);
                return n;
            }
        }

        public int JointedCount { get { int n = 0; foreach (Segment s in segments) if (s.joint != null) n++; return n; } }
        public int ActionCount => TargetCount + JointedCount;

        /// <summary>Action to target angle: 0 -> 0 degrees (standing pose), +1 -> upper limit, -1 -> lower limit.</summary>
        public static float ToDegrees(float a, float lower, float upper) => a >= 0f ? a * Mathf.Max(upper, 0f) : -a * Mathf.Min(lower, 0f);

        /// <summary>Apply a full action vector: targets for every moving axis, then a strength for every jointed part.</summary>
        public void SetActions(IReadOnlyList<float> actions, int offset = 0)
        {
            int i = offset;
            foreach (Segment s in segments)
            {
                if (s.joint == null) continue;
                Vector3 t = Vector3.zero;
                if (s.driveX) t.x = ToDegrees(Clean(actions[i++]), s.lowX, s.highX);
                if (s.driveY) t.y = ToDegrees(Clean(actions[i++]), -s.limitY, s.limitY);
                if (s.driveZ) t.z = ToDegrees(Clean(actions[i++]), -s.limitZ, s.limitZ);
                SetTarget(s, t);
            }
            foreach (Segment s in segments)
            {
                if (s.joint == null) continue;
                SetStrength(s, (Clean(actions[i++]) + 1f) * 0.5f);
            }
        }

        static float Clean(float a) => float.IsNaN(a) || float.IsInfinity(a) ? 0f : Mathf.Clamp(a, -1f, 1f);

        /// <summary>Target joint angles in degrees about the joint's x, y, z axes (0 = standing pose).</summary>
        public void SetTarget(Segment s, Vector3 degrees)
        {
            s.targetDegrees = degrees;
            s.joint.targetRotation = Quaternion.Euler(degrees);
        }

        public void SetTarget(string part, Vector3 degrees) => SetTarget(Find(part), degrees);

        /// <summary>Muscle strength from 0 (limp) to 1 (maxForce).</summary>
        public void SetStrength(Segment s, float strength01)
        {
            s.strength = Mathf.Clamp01(strength01);
            s.joint.slerpDrive = new JointDrive { positionSpring = maxSpring, positionDamper = damper, maximumForce = s.strength * maxForce };
        }

        public Segment Find(string part) => segments.Find(s => s.name == part);

        /// <summary>The part's rotation relative to its parent, as a change from the standing pose (an observation).</summary>
        public Quaternion LocalRotation(Segment s)
        {
            Rigidbody parent = s.joint != null ? s.joint.connectedBody : null;
            Quaternion parentRotation = parent != null ? parent.rotation : transform.rotation;
            return Quaternion.Inverse(parentRotation) * s.rb.rotation;
        }

        /// <summary>Stand the body in its build pose with its feet at a point on the ground, turned by yaw degrees.</summary>
        public void ResetPose(Vector3 feetPosition, float yawDegrees)
        {
            Quaternion yaw = Quaternion.Euler(0f, yawDegrees, 0f);
            foreach (Segment s in segments)
            {
                Vector3 p = feetPosition + yaw * s.startPosition;
                Quaternion r = yaw * s.startRotation;
                s.rb.transform.SetPositionAndRotation(p, r);
                s.rb.position = p;
                s.rb.rotation = r;
                if (!s.rb.isKinematic)
                {
                    s.rb.linearVelocity = Vector3.zero;
                    s.rb.angularVelocity = Vector3.zero;
                }
                if (s.contact != null) s.contact.groundHeight = feetPosition.y;
                if (s.joint != null)
                {
                    SetTarget(s, Vector3.zero);
                    SetStrength(s, 1f);
                }
            }
            SyncSkin();
        }

        /// <summary>
        /// Reference state initialization (DeepMimic): put every part where a reference clip has it, moving as it moves,
        /// so an episode can start anywhere in the clip, mid-stride or mid-kick, instead of always from standing still.
        /// pace scales how fast the parts move (1 = as the clip, 0 = the same pose, still): a start part way into a
        /// walk or a stop (HumanoidAgent.StartPaceMin).
        /// </summary>
        public void SetPose(MotionReference m, float groundHeight, float pace = 1f) => Place(m, m.Positions, m.Rotations, groundHeight, pace);

        /// <summary>
        /// A pose between another reference's (blend 0) and this one's (blend 1), moving as this one does, scaled by
        /// pace: a body part way from standing into a stride. Joint by joint from the hips out, so the parts stay joined.
        /// </summary>
        public void SetPose(MotionReference m, MotionReference from, float blend, float groundHeight, float pace)
        {
            var positions = new Vector3[segments.Count];
            var rotations = new Quaternion[segments.Count];
            Blend(from.Positions, from.Rotations, m.Positions, m.Rotations, blend, positions, rotations);
            Place(m, positions, rotations, groundHeight, pace);
        }

        /// <summary>The pose between two (blend 0 the first, 1 the second), joint by joint from the hips out.</summary>
        public void Blend(Vector3[] fromPositions, Quaternion[] fromRotations, Vector3[] toPositions, Quaternion[] toRotations,
                          float blend, Vector3[] positions, Quaternion[] rotations)
        {
            for (int i = 0; i < segments.Count; i++)         // every part comes after its parent in the list
            {
                int p = Parent(i);
                if (p < 0)
                {
                    positions[i] = Vector3.Lerp(fromPositions[i], toPositions[i], blend);
                    rotations[i] = Quaternion.Slerp(fromRotations[i], toRotations[i], blend);
                    continue;
                }
                Segment s = segments[i];
                Vector3 anchor = Vector3.Scale(s.joint.anchor, s.rb.transform.lossyScale);
                // where the joint sits on the parent: nearly the same in every clip, but not quite (the shoulders move)
                Vector3 Pivot(Vector3[] at, Quaternion[] turn) => Quaternion.Inverse(turn[p]) * (at[i] + turn[i] * anchor - at[p]);
                Vector3 pivot = Vector3.Lerp(Pivot(fromPositions, fromRotations), Pivot(toPositions, toRotations), blend);
                rotations[i] = rotations[p] * Quaternion.Slerp(Quaternion.Inverse(fromRotations[p]) * fromRotations[i],
                                                               Quaternion.Inverse(toRotations[p]) * toRotations[i], blend);
                positions[i] = positions[p] + rotations[p] * pivot - rotations[i] * anchor;
            }
        }

        void Place(MotionReference m, Vector3[] positions, Quaternion[] rotations, float groundHeight, float pace)
        {
            for (int i = 0; i < segments.Count; i++)
            {
                Segment s = segments[i];
                s.rb.transform.SetPositionAndRotation(positions[i], rotations[i]);
                s.rb.position = positions[i];
                s.rb.rotation = rotations[i];
                if (!s.rb.isKinematic)
                {
                    s.rb.linearVelocity = m.Velocity(i) * pace;
                    s.rb.angularVelocity = m.AngularVelocity(i) * pace;
                }
                if (s.contact != null) s.contact.groundHeight = groundHeight;
                if (s.joint != null)
                {
                    SetTarget(s, Vector3.zero);
                    SetStrength(s, 1f);
                }
            }
            SyncSkin();
        }

        int[] parents;

        /// <summary>Index of the part's parent (the part its joint connects to), or -1 for the hips.</summary>
        public int Parent(int i)
        {
            if (parents == null || parents.Length != segments.Count)
            {
                parents = new int[segments.Count];
                for (int k = 0; k < segments.Count; k++)
                {
                    Rigidbody p = segments[k].joint != null ? segments[k].joint.connectedBody : null;
                    parents[k] = p == null ? -1 : segments.FindIndex(s => s.rb == p);
                }
            }
            return parents[i];
        }

        /// <summary>The hands and feet, compared with the clip's in the imitation reward.</summary>
        public static readonly string[] EndEffectors = { "LeftFoot", "RightFoot", "LeftLowerArm", "RightLowerArm" };

        /// <summary>
        /// The end point of a part in its own frame: a forearm's far end (the hand) or the middle of a foot.
        /// The same local point is used on the simulated part and on the clip's part.
        /// </summary>
        public static Vector3 EndPoint(Segment s)
        {
            Collider c = s.rb.GetComponent<Collider>();
            if (c is CapsuleCollider cap) return cap.center * 2f;   // the capsule runs from the pivot to the end
            if (c is BoxCollider box) return box.center;
            return Vector3.zero;
        }

        /// <summary>True when any part other than a foot touches the ground: a fall.</summary>
        public bool Fallen
        {
            get
            {
                foreach (Segment s in segments)
                    if (!s.isFoot && s.contact != null && s.contact.Touching) return true;
                return false;
            }
        }

        public bool FootOnGround(int which)
        {
            int n = 0;
            foreach (Segment s in segments)
                if (s.isFoot && n++ == which) return s.contact != null && s.contact.Touching;
            return false;
        }

        /// <summary>The average velocity of all parts (as in the Walker: smoother than the hips' velocity alone).</summary>
        public Vector3 AverageVelocity
        {
            get
            {
                Vector3 sum = Vector3.zero;
                foreach (Segment s in segments) sum += s.rb.linearVelocity;
                return sum / Mathf.Max(1, segments.Count);
            }
        }

        public Transform Head => Find("Head")?.rb.transform;
        public Transform Chest => Find("Chest")?.rb.transform;

        void LateUpdate() => SyncSkin();

        /// <summary>Make the skin bones copy the physics parts.</summary>
        public void SyncSkin()
        {
            foreach (Segment s in segments)
            {
                if (s.bone == null) continue;
                Transform t = s.rb.transform;
                s.bone.rotation = t.rotation * s.boneRotationOffset;
                if (s == segments[0]) s.bone.position = t.TransformPoint(s.bonePositionOffset);
            }
        }
    }
}
