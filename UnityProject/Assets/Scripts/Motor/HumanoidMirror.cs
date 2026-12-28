using System.Collections.Generic;
using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>
    /// Left-right mirror of the humanoid, so the one kicking network (trained with the right foot) can kick with the left: the
    /// observations are mirrored before the network sees them and its actions are mirrored before the muscles get them (HumanoidKickAgent.Mirrored),
    /// and the imitation reference is the mirrored clip (Mirrored(clip)).
    ///
    /// Why this works: every part is built aligned with the world in the T-pose (x = the character's right, y = up, z = forward; HumanoidBuilder),
    /// so reflecting the character across its own sagittal plane (x -> -x in the hips' heading frame, in which all observations are given) turns
    /// the left side into the right side with no change of part frame. A polar vector (position, velocity, up, forward, direction) changes sign in
    /// x; an axial vector (angular velocity, and the axis of a rotation) is (x, -y, -z); a local joint rotation as a quaternion (x, y, z, w) is
    /// (x, -y, -z, w); scalars stay. The same holds in a joint's own axes (j.axis = -x, secondary = y for every limb joint), so a joint target in
    /// degrees (x, y, z) mirrors to (x, -y, -z) on the other side. The one exception is the elbow, whose hinge axis is turned to the vertical
    /// (HumanoidBuilder.Layout): there a reflection reverses the angle, which is why its limits are mirrored (left 0..140, right -140..0).
    ///
    /// The observation layout (HumanoidAgent.BuildObservations, HumanoidKickAgent.BuildObservations), 303 values for the kicker, 291 for the walker:
    ///   0-2 target direction (polar)   3 speed   4 stand flag   5-7 average velocity (polar)   8 hips height   9-11 hips up (polar)
    ///   12 + 15 s (s = 0..13, the segment order of HumanoidBuilder.Layout): +0 position from the hips (polar), +3 velocity (polar),
    ///      +6 angular velocity (axial), +9 up (polar), +12 forward (polar)
    ///   222 + 5 j (j = segment - 1: every segment but the hips has a joint): local rotation x, y, z, w, then the strength
    ///   287 left foot on the ground, 288 right foot   289, 290 clip phase (sin, cos)
    ///   kicker only: 291-293 ball position (polar), 294-296 ball velocity (polar), 297-299 shot direction (polar), 300 asked speed, 301 touched, 302 distance
    /// </summary>
    public static class HumanoidMirror
    {
        public const int Segments = 14, Jointed = 13;
        public const int WalkerObservations = 12 + 15 * Segments + 5 * Jointed + 2 + 2;     // 291
        public const int KickerObservations = WalkerObservations + HumanoidKickAgent.ExtraObservations;   // 303
        const int SegmentBase = 12, JointBase = SegmentBase + 15 * Segments, ContactBase = JointBase + 5 * Jointed, ExtraBase = WalkerObservations;

        /// <summary>The segment on the other side of the body: 4..8 (left leg and arm) with 9..13 (right), the centre parts (0..3) with themselves.</summary>
        public static int Partner(int segment) => segment >= 4 && segment <= 8 ? segment + 5 : segment >= 9 && segment <= 13 ? segment - 5 : segment;

        static void Neg(IList<float> o, int i) => o[i] = -o[i];

        static void Swap(IList<float> o, int a, int b, int count)
        {
            for (int k = 0; k < count; k++) { float t = o[a + k]; o[a + k] = o[b + k]; o[b + k] = t; }
        }

        /// <summary>
        /// Mirror an observation vector in place (a walker's 291 values or a kicker's 303): the observation the mirrored body would have if its
        /// left and right were exchanged. Applying it twice gives the original back.
        /// </summary>
        public static void MirrorObservation(IList<float> o)
        {
            if (o.Count != WalkerObservations && o.Count != KickerObservations)
                throw new System.ArgumentException($"Expected {WalkerObservations} or {KickerObservations} observations, got {o.Count}.");

            Neg(o, 0); Neg(o, 5); Neg(o, 9);                                   // target direction, average velocity, hips up

            for (int s = 4; s <= 8; s++) Swap(o, SegmentBase + 15 * s, SegmentBase + 15 * Partner(s), 15);
            for (int s = 0; s < Segments; s++)
            {
                int b = SegmentBase + 15 * s;
                Neg(o, b); Neg(o, b + 3); Neg(o, b + 9); Neg(o, b + 12);        // polar: position, velocity, up, forward
                Neg(o, b + 7); Neg(o, b + 8);                                   // axial: angular velocity (x, -y, -z)
            }

            for (int s = 4; s <= 8; s++) Swap(o, JointBase + 5 * (s - 1), JointBase + 5 * (Partner(s) - 1), 5);
            for (int j = 0; j < Jointed; j++) { Neg(o, JointBase + 5 * j + 1); Neg(o, JointBase + 5 * j + 2); }   // quaternion (x, -y, -z, w)

            Swap(o, ContactBase, ContactBase + 1, 1);                           // the two feet's contacts
            if (o.Count == KickerObservations)
            {
                Neg(o, ExtraBase); Neg(o, ExtraBase + 3); Neg(o, ExtraBase + 6);   // ball position, ball velocity, shot direction
            }
        }

        // ---------------------------------------------------------------------------------------------------------------- actions

        /// <summary>Inverse of HumanoidBody.ToDegrees: the action in [-1, 1] that gives these degrees within [lower, upper] (0 where that side has no range).</summary>
        public static float FromDegrees(float degrees, float lower, float upper)
        {
            if (degrees >= 0f)
            {
                float u = Mathf.Max(upper, 0f);
                return u > 1e-6f ? Mathf.Clamp(degrees / u, 0f, 1f) : 0f;
            }
            float l = -Mathf.Min(lower, 0f);
            return l > 1e-6f ? Mathf.Clamp(degrees / l, -1f, 0f) : 0f;
        }

        static float Clean(float a) => float.IsNaN(a) || float.IsInfinity(a) ? 0f : Mathf.Clamp(a, -1f, 1f);

        /// <summary>The elbow's x angle is about the vertical axis in the T-pose, so a reflection reverses it; every other x angle is kept.</summary>
        static bool ReversesX(Segment s) => s.name.EndsWith("LowerArm");

        /// <summary>
        /// Index in the action vector of a part's target about an axis (0 = x, 1 = y, 2 = z), or -1 if that axis is not driven.
        /// The vector is laid out as HumanoidBody.SetActions reads it: the targets of each jointed part in segment order, then one strength per jointed part.
        /// </summary>
        public static int TargetIndex(HumanoidBody body, string part, int axis)
        {
            int i = 0;
            foreach (Segment s in body.segments)
            {
                if (s.joint == null) continue;
                bool x = s.driveX, y = s.driveY, z = s.driveZ;
                if (s.name == part)
                {
                    if (axis == 0) return x ? i : -1;
                    if (axis == 1) return y ? i + (x ? 1 : 0) : -1;
                    return z ? i + (x ? 1 : 0) + (y ? 1 : 0) : -1;
                }
                i += (x ? 1 : 0) + (y ? 1 : 0) + (z ? 1 : 0);
            }
            return -1;
        }

        /// <summary>Index in the action vector of a part's strength, or -1.</summary>
        public static int StrengthIndex(HumanoidBody body, string part)
        {
            int j = 0;
            foreach (Segment s in body.segments)
            {
                if (s.joint == null) continue;
                if (s.name == part) return body.TargetCount + j;
                j++;
            }
            return -1;
        }

        /// <summary>
        /// Mirror an action vector in place: what the muscles of the other side would do for a mirrored body. Left and right blocks are swapped; a target
        /// is converted to degrees with its own joint's limits, reflected (x kept, y and z negated; the elbow's x negated), and converted back with the
        /// other side's limits (the limits are not mirrored: HumanoidBuilder gives both sides the same hip, knee, foot and shoulder ranges and mirrors
        /// only the elbow). A target on the half of an axis that has no range (a knee bent backward) is 0 degrees, and stays 0 after mirroring: applying
        /// this twice gives the original back wherever the action had an effect. Strengths are swapped, not negated.
        /// </summary>
        public static void MirrorAction(float[] a, HumanoidBody body)
        {
            var segs = body.segments;
            if (segs.Count != Segments) throw new System.ArgumentException($"The mirror expects {Segments} segments, the body has {segs.Count}.");
            if (a.Length != body.ActionCount) throw new System.ArgumentException($"Expected {body.ActionCount} actions, got {a.Length}.");

            var source = (float[])a.Clone();
            int[] targetAt = new int[Segments], jointAt = new int[Segments];
            int targets = 0, joints = 0;
            for (int i = 0; i < Segments; i++)
            {
                targetAt[i] = jointAt[i] = -1;
                Segment s = segs[i];
                if (s.joint == null) continue;
                targetAt[i] = targets;
                targets += (s.driveX ? 1 : 0) + (s.driveY ? 1 : 0) + (s.driveZ ? 1 : 0);
                jointAt[i] = joints++;
            }

            for (int i = 0; i < Segments; i++)
            {
                Segment s = segs[i];
                if (s.joint == null) continue;
                int p = Partner(i);
                Segment d = segs[p];
                if (d.joint == null || s.driveX != d.driveX || s.driveY != d.driveY || s.driveZ != d.driveZ) continue;

                int si = targetAt[i], di = targetAt[p];
                if (s.driveX)
                {
                    float degrees = HumanoidBody.ToDegrees(Clean(source[si]), s.lowX, s.highX);
                    a[di] = FromDegrees(ReversesX(s) ? -degrees : degrees, d.lowX, d.highX);
                    si++; di++;
                }
                if (s.driveY)
                {
                    float degrees = HumanoidBody.ToDegrees(Clean(source[si]), -s.limitY, s.limitY);
                    a[di] = FromDegrees(-degrees, -d.limitY, d.limitY);
                    si++; di++;
                }
                if (s.driveZ)
                {
                    float degrees = HumanoidBody.ToDegrees(Clean(source[si]), -s.limitZ, s.limitZ);
                    a[di] = FromDegrees(-degrees, -d.limitZ, d.limitZ);
                }
                a[targets + jointAt[p]] = Clean(source[targets + jointAt[i]]);        // strength: swapped, not negated
            }
        }

        // ---------------------------------------------------------------------------------------------------------------- joint frames

        static Vector3 Mir(Vector3 v) => new Vector3(-v.x, v.y, v.z);

        /// <summary>A joint's frame in the body's rest pose (the axes ConfigurableJoint.axis and secondaryAxis define: x = axis, y = secondary made perpendicular, z = x cross y).</summary>
        static void Frame(Segment s, out Vector3 x, out Vector3 y, out Vector3 z)
        {
            x = (s.startRotation * s.joint.axis).normalized;
            Vector3 sec = s.startRotation * s.joint.secondaryAxis;
            y = (sec - Vector3.Dot(sec, x) * x).normalized;
            z = Vector3.Cross(x, y);
        }

        /// <summary>
        /// The rotation vector (the x, y, z of a target rotation quaternion, an axial vector) of a joint of segment `from`, reflected across x = 0, as the
        /// rotation vector of the partner joint `to`, both in their own joint frames. A reflection turns an axial vector w into -M w. With identical
        /// frames on both sides, as the builder gives them, this is (x, -y, -z) for a limb and (-x, y, -z) for the elbow (whose frame has x = vertical).
        /// </summary>
        public static Vector3 MirrorLocal(Vector3 v, Segment from, Segment to)
        {
            Frame(from, out Vector3 fx, out Vector3 fy, out Vector3 fz);
            Frame(to, out Vector3 tx, out Vector3 ty, out Vector3 tz);
            Vector3 m = Mir(v.x * fx + v.y * fy + v.z * fz);
            return -new Vector3(Vector3.Dot(tx, m), Vector3.Dot(ty, m), Vector3.Dot(tz, m));
        }

        /// <summary>The target rotation the partner joint must have to be the mirror image of this joint at `q` (see MirrorLocal).</summary>
        public static Quaternion MirrorTarget(Quaternion q, Segment from, Segment to)
        {
            Vector3 v = MirrorLocal(new Vector3(q.x, q.y, q.z), from, to);
            return new Quaternion(v.x, v.y, v.z, q.w);
        }

        // ---------------------------------------------------------------------------------------------------------------- symmetry report

        const float Tol = 1e-3f;

        static string F(float f) => f.ToString("0.0000", System.Globalization.CultureInfo.InvariantCulture);
        static string V(Vector3 v) => "(" + F(v.x) + ", " + F(v.y) + ", " + F(v.z) + ")";
        static bool Near(float a, float b) => Mathf.Abs(a - b) <= Tol;
        static bool Near(Vector3 a, Vector3 b) => (a - b).magnitude <= Tol;

        /// <summary>
        /// A text report of how far the built body is from a mirror image of itself, for each left/right pair of parts (a centre part is compared with its own
        /// reflection): mass, rest position, collider, joint anchors, joint frame, which axes move, angular limits per axis, drive strengths, and the ranges the
        /// action mapping uses. Every value that is not a mirror image within 1e-3 is marked FLAG. Limits are classed "mirrored" (low = -high of the other side),
        /// "identical" or "other"; with identical frames on both sides a bend about x keeps its sign, so identical x limits are the mirror image (except the elbow,
        /// whose frame turns x to the vertical, so its limits must be mirrored).
        /// </summary>
        public static string SymmetryReport(HumanoidBody body)
        {
            var sb = new System.Text.StringBuilder();
            int flags = 0;
            void Line(string text, bool ok) { if (!ok) flags++; sb.Append(ok ? "    ok    " : "    FLAG  ").Append(text).Append('\n'); }
            var segs = body.segments;
            sb.Append("Body symmetry report (tolerance 1e-3, mirror = x negated)\n");
            for (int i = 0; i < segs.Count; i++)
            {
                int p = Partner(i);
                if (p < i) continue;
                Segment a = segs[i], b = segs[p];
                bool self = p == i;
                sb.Append(self ? "[" + a.name + "] (centre part, against its own reflection)\n" : "[" + a.name + " / " + b.name + "]\n");

                Line($"mass {F(a.rb.mass)} / {F(b.rb.mass)}", Near(a.rb.mass, b.rb.mass));
                Line($"rest position {V(a.startPosition)} / {V(b.startPosition)} (mirrored left: {V(Mir(a.startPosition))}; off by {F((Mir(a.startPosition) - b.startPosition).magnitude)})",
                     Near(Mir(a.startPosition), b.startPosition));

                Collider ca = a.rb.GetComponent<Collider>(), cb = b.rb.GetComponent<Collider>();
                if (ca is CapsuleCollider ka && cb is CapsuleCollider kb)
                    Line($"capsule radius {F(ka.radius)} / {F(kb.radius)}, height {F(ka.height)} / {F(kb.height)}, direction {ka.direction} / {kb.direction}, centre {V(ka.center)} / {V(kb.center)} (mirrored left {V(Mir(ka.center))})",
                         Near(ka.radius, kb.radius) && Near(ka.height, kb.height) && ka.direction == kb.direction && Near(Mir(ka.center), kb.center));
                else if (ca is BoxCollider xa && cb is BoxCollider xb)
                    Line($"box size {V(xa.size)} / {V(xb.size)}, centre {V(xa.center)} / {V(xb.center)} (mirrored left {V(Mir(xa.center))})", Near(xa.size, xb.size) && Near(Mir(xa.center), xb.center));
                else if (ca is SphereCollider sa && cb is SphereCollider sb2)
                    Line($"sphere radius {F(sa.radius)} / {F(sb2.radius)}, centre {V(sa.center)} / {V(sb2.center)} (mirrored left {V(Mir(sa.center))})", Near(sa.radius, sb2.radius) && Near(Mir(sa.center), sb2.center));
                else Line($"collider types differ: {(ca != null ? ca.GetType().Name : "none")} / {(cb != null ? cb.GetType().Name : "none")}", false);

                if (a.joint == null || b.joint == null) continue;
                ConfigurableJoint ja = a.joint, jb = b.joint;
                Line($"anchor {V(ja.anchor)} / {V(jb.anchor)} (mirrored left {V(Mir(ja.anchor))}), connected anchor {V(ja.connectedAnchor)} / {V(jb.connectedAnchor)} (mirrored left {V(Mir(ja.connectedAnchor))})",
                     Near(Mir(ja.anchor), jb.anchor) && Near(Mir(ja.connectedAnchor), jb.connectedAnchor));

                Frame(a, out Vector3 ax, out Vector3 ay, out Vector3 az);
                Frame(b, out Vector3 bx, out Vector3 bYaxis, out Vector3 bz);
                bool identical = Near(ax, bx) && Near(ay, bYaxis), reflected = Near(Mir(ax), bx) && Near(Mir(ay), bYaxis);
                string frame = identical ? "identical" : reflected ? "mirrored" : "other";
                Line($"joint frame (rest pose, world): axis {V(ax)} / {V(bx)}, secondary {V(ay)} / {V(bYaxis)} -> {frame}", identical || reflected);
                Vector3 n = new Vector3(MirrorLocal(Vector3.right, a, b).x, MirrorLocal(Vector3.up, a, b).y, MirrorLocal(Vector3.forward, a, b).z);
                Vector3 offX = MirrorLocal(Vector3.right, a, b) - new Vector3(n.x, 0f, 0f), offY = MirrorLocal(Vector3.up, a, b) - new Vector3(0f, n.y, 0f), offZ = MirrorLocal(Vector3.forward, a, b) - new Vector3(0f, 0f, n.z);
                bool diagonal = offX.magnitude < Tol && offY.magnitude < Tol && offZ.magnitude < Tol;
                sb.Append("          target rotation of a joint maps to the partner's as (x, y, z) -> (" + F(n.x) + " x, " + F(n.y) + " y, " + F(n.z) + " z)" + (diagonal ? "" : " (NOT a sign change: the axes are mixed)") + "\n");
                if (!diagonal) flags++;

                Line($"axes driven (x, y, z) {a.driveX}, {a.driveY}, {a.driveZ} / {b.driveX}, {b.driveY}, {b.driveZ}; joint motion {ja.angularXMotion}, {ja.angularYMotion}, {ja.angularZMotion} / {jb.angularXMotion}, {jb.angularYMotion}, {jb.angularZMotion}",
                     a.driveX == b.driveX && a.driveY == b.driveY && a.driveZ == b.driveZ && ja.angularXMotion == jb.angularXMotion && ja.angularYMotion == jb.angularYMotion && ja.angularZMotion == jb.angularZMotion);

                float la = ja.lowAngularXLimit.limit, ha = ja.highAngularXLimit.limit, lb = jb.lowAngularXLimit.limit, hb = jb.highAngularXLimit.limit;
                bool xIdentical = Near(la, lb) && Near(ha, hb), xMirrored = Near(la, -hb) && Near(ha, -lb);
                string xClass = xIdentical && xMirrored ? "identical (a symmetric range: also mirrored)" : xIdentical ? "identical" : xMirrored ? "mirrored" : "other";
                string wanted = n.x < 0f ? "mirrored" : "identical";
                bool xOk = self || (wanted == "identical" ? xIdentical : xMirrored);
                Line($"angular x limits [{F(la)}, {F(ha)}] / [{F(lb)}, {F(hb)}] -> {xClass} (the mirror image needs: {wanted})", xOk);
                Line($"angular y limit +-{F(ja.angularYLimit.limit)} / +-{F(jb.angularYLimit.limit)} -> {(Near(ja.angularYLimit.limit, jb.angularYLimit.limit) ? "identical (symmetric range, so also mirrored)" : "other")}",
                     Near(ja.angularYLimit.limit, jb.angularYLimit.limit));
                Line($"angular z limit +-{F(ja.angularZLimit.limit)} / +-{F(jb.angularZLimit.limit)} -> {(Near(ja.angularZLimit.limit, jb.angularZLimit.limit) ? "identical (symmetric range, so also mirrored)" : "other")}",
                     Near(ja.angularZLimit.limit, jb.angularZLimit.limit));
                Line($"action ranges (x low/high, y, z) [{F(a.lowX)}, {F(a.highX)}], +-{F(a.limitY)}, +-{F(a.limitZ)} / [{F(b.lowX)}, {F(b.highX)}], +-{F(b.limitY)}, +-{F(b.limitZ)}; same as the joint limits: {Near(a.lowX, la) && Near(a.highX, ha) && Near(b.lowX, lb) && Near(b.highX, hb)}",
                     Near(a.lowX, la) && Near(a.highX, ha) && Near(b.lowX, lb) && Near(b.highX, hb) && (!a.driveY || Near(a.limitY, ja.angularYLimit.limit)) && (!a.driveZ || Near(a.limitZ, ja.angularZLimit.limit))
                     && (!b.driveY || Near(b.limitY, jb.angularYLimit.limit)) && (!b.driveZ || Near(b.limitZ, jb.angularZLimit.limit)));
                JointDrive da = ja.slerpDrive, db = jb.slerpDrive;
                Line($"slerp drive spring {F(da.positionSpring)} / {F(db.positionSpring)}, damper {F(da.positionDamper)} / {F(db.positionDamper)}, max force {F(da.maximumForce)} / {F(db.maximumForce)}",
                     Near(da.positionSpring, db.positionSpring) && Near(da.positionDamper, db.positionDamper) && Near(da.maximumForce, db.maximumForce));
            }
            sb.Append(flags == 0 ? "No pair differs from a mirror image beyond the tolerance.\n" : flags + " value(s) are not mirror images (FLAG lines).\n");
            return sb.ToString();
        }

        // ---------------------------------------------------------------------------------------------------------------- clips

        static readonly Dictionary<MotionClip, MotionClip> mirrored = new Dictionary<MotionClip, MotionClip>();

        /// <summary>Forget the mirrored clips (after re-baking the source clips with domain reload off).</summary>
        public static void ClearCache()
        {
            foreach (MotionClip m in mirrored.Values) if (m != null) Object.DestroyImmediate(m);
            mirrored.Clear();
        }

        /// <summary>
        /// The clip as the other foot would play it. A clip stores, for every frame, each part's world position and world rotation (character at the
        /// origin facing +z, parts aligned with the world in the T-pose, so identity = T-pose), so reflecting across x = 0 gives: position (-x, y, z),
        /// rotation (x, -y, -z, w), and the left and right parts exchange places. The ball position's x is negated, the strike foot changes side
        /// (RightFoot 11 to LeftFoot 6); everything else (rate, loop, strike time, kick flag) is copied. Velocities are not stored (MotionReference
        /// differences consecutive samples), so they mirror with the poses. Built once per source clip and kept; null gives null.
        /// </summary>
        public static MotionClip Mirrored(MotionClip clip)
        {
            if (clip == null) return null;
            if (mirrored.TryGetValue(clip, out MotionClip done) && done != null) return done;
            int n = clip.segmentCount;
            if (n != Segments) throw new System.ArgumentException($"The mirror expects {Segments} segments, clip '{clip.name}' has {n}.");

            var m = ScriptableObject.CreateInstance<MotionClip>();
            m.hideFlags = HideFlags.HideAndDontSave;
            m.name = clip.name + " (mirrored)";
            m.sourceFile = clip.sourceFile;
            m.frameRate = clip.frameRate;
            m.loop = clip.loop;
            m.segmentCount = n;
            m.isKick = clip.isKick;
            m.strikeTime = clip.strikeTime;
            m.strikeFoot = clip.strikeFoot >= 0 && clip.strikeFoot < n ? Partner(clip.strikeFoot) : clip.strikeFoot;
            m.ballPosition = new Vector3(-clip.ballPosition.x, clip.ballPosition.y, clip.ballPosition.z);
            if (clip.positions != null)
            {
                m.positions = new Vector3[clip.positions.Length];
                m.rotations = new Quaternion[clip.rotations.Length];
                for (int f = 0; f < clip.FrameCount; f++)
                    for (int s = 0; s < n; s++)
                    {
                        Vector3 p = clip.positions[f * n + s];
                        Quaternion r = clip.rotations[f * n + s];
                        m.positions[f * n + Partner(s)] = new Vector3(-p.x, p.y, p.z);
                        m.rotations[f * n + Partner(s)] = new Quaternion(r.x, -r.y, -r.z, r.w);
                    }
            }
            mirrored[clip] = m;
            return m;
        }
    }
}
