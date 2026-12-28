using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>
    /// A MotionClip placed in the world for one episode: its hips start over the humanoid's start point, turned to
    /// face the episode's direction, and it plays on in time with the physics. Gives the clip's pose now and a moment
    /// later (for velocities).
    /// </summary>
    public class MotionReference
    {
        public const float Delta = 0.02f;            // seconds between the two samples used for velocities (one physics step)

        public readonly MotionClip clip;
        public float Time;                           // seconds into the clip
        public readonly Vector3[] Positions, NextPositions;
        public readonly Quaternion[] Rotations, NextRotations;

        readonly Vector3 anchor;
        Vector3 origin;
        Quaternion yaw;
        readonly Vector3[] p;
        readonly Quaternion[] r;

        /// <param name="feetPosition">where the clip's hips (at startTime) are placed, on the ground</param>
        public MotionReference(MotionClip clip, Vector3 feetPosition, float yawDegrees, float startTime)
        {
            this.clip = clip;
            int n = clip.segmentCount;
            Positions = new Vector3[n]; NextPositions = new Vector3[n];
            Rotations = new Quaternion[n]; NextRotations = new Quaternion[n];
            p = new Vector3[n]; r = new Quaternion[n];
            clip.Sample(startTime, p, r);
            anchor = new Vector3(p[0].x, 0f, p[0].z);
            origin = feetPosition;
            yaw = Quaternion.Euler(0f, yawDegrees, 0f);
            Time = startTime;
            Evaluate();
        }

        /// <summary>Put the clip somewhere else: as if it had been made at this place and heading, at the same clip time.</summary>
        public void Place(Vector3 feetPosition, float yawDegrees)
        {
            origin = feetPosition;
            yaw = Quaternion.Euler(0f, yawDegrees, 0f);
            Evaluate();
        }

        /// <summary>A point of the clip (character at the origin facing +z) in the world.</summary>
        public Vector3 ToWorld(Vector3 clipPoint) => origin + yaw * (clipPoint - anchor);
        public Quaternion ToWorld(Quaternion clipRotation) => yaw * clipRotation;

        /// <summary>Move the whole clip by a flat offset (HumanoidAgent.FollowBody).</summary>
        public void Shift(Vector3 offset)
        {
            offset.y = 0f;
            origin += offset;
            Evaluate();
        }

        /// <summary>The height of the ground the clip stands on.</summary>
        public float Ground => origin.y;

        /// <summary>The direction the clip faces in the world, degrees about +y.</summary>
        public float Yaw => yaw.eulerAngles.y;

        /// <summary>
        /// Turn the clip to face yawDegrees, about its hips as they are now: the hips do not jump and the phase does not
        /// change, so the clip walks on from where it is in the new direction (steering, for the football stage).
        /// </summary>
        public void TurnTo(float yawDegrees)
        {
            clip.Sample(Time, p, r);
            Vector3 hipsClip = new Vector3(p[0].x, 0f, p[0].z);
            Vector3 hipsWorld = ToWorld(hipsClip);
            yaw = Quaternion.Euler(0f, yawDegrees, 0f);
            origin = hipsWorld - yaw * (hipsClip - anchor);
            Evaluate();
        }

        /// <summary>Move on by dt seconds and recompute the pose.</summary>
        public void Advance(float dt)
        {
            Time += dt;
            Evaluate();
        }

        public void Evaluate()
        {
            Fill(Time, Positions, Rotations);
            Fill(Time + Delta, NextPositions, NextRotations);
        }

        void Fill(float t, Vector3[] pos, Quaternion[] rot)
        {
            clip.Sample(t, p, r);
            for (int i = 0; i < p.Length; i++) { pos[i] = ToWorld(p[i]); rot[i] = ToWorld(r[i]); }
        }

        public float Phase => clip.ObservedPhase(Time);
        public Vector3 Velocity(int i) => (NextPositions[i] - Positions[i]) / Delta;
        public Vector3 AngularVelocity(int i) => Imitation.RotationRate(Rotations[i], NextRotations[i], Delta);
    }

    /// <summary>
    /// The imitation reward of DeepMimic (Peng et al. 2018), in [0, 1]: how closely the simulated body moves like the
    /// reference clip right now.
    ///     0.65 x pose        exp(-0.5  x sum over joints of (angle between simulated and clip joint rotation)^2)
    ///     0.10 x velocity    exp(-0.02 x sum over joints of |joint spin - clip joint spin|^2)
    ///     0.15 x hands/feet  exp(-2    x sum over hands and feet of |position from the hips - clip's|^2)
    ///     0.10 x body speed  exp(-10   x |average velocity - clip's|^2)
    /// The scales are gentler than DeepMimic's (2, 0.1, 40): with those, the body's rest pose (arms out, about 70 deg
    /// from the clips') scored 0.000 on pose and hands/feet, so moving part of the way toward the clip earned nothing
    /// and the first walking run (motor_walk_seed1) learned to stand and ignore imitation. Now the rest pose scores
    /// about 0.16 on pose and 0.07 on hands/feet, and every degree closer scores more.
    /// Joint rotations are relative to the parent part and positions relative to the hips' heading, so the reward is
    /// about the motion's form, not about standing on the exact spot the clip would be.
    /// </summary>
    public static class Imitation
    {
        public const float PoseWeight = 0.65f, VelocityWeight = 0.1f, EndWeight = 0.15f, CenterWeight = 0.1f;
        public const float PoseScale = 0.5f, VelocityScale = 0.02f, EndScale = 2f, CenterScale = 10f;

        public struct Terms
        {
            public float pose, velocity, ends, center;
            public float Total => PoseWeight * pose + VelocityWeight * velocity + EndWeight * ends + CenterWeight * center;
        }

        /// <summary>Angular velocity (rad/s) that turns rotation a into b in dt seconds, in the frame a and b are given in.</summary>
        public static Vector3 RotationRate(Quaternion a, Quaternion b, float dt)
        {
            (b * Quaternion.Inverse(a)).ToAngleAxis(out float degrees, out Vector3 axis);
            if (degrees > 180f) degrees -= 360f;
            if (float.IsNaN(axis.x) || float.IsInfinity(axis.x)) return Vector3.zero;
            return axis * (degrees * Mathf.Deg2Rad / dt);
        }

        static Quaternion Heading(Quaternion hips)
        {
            Vector3 f = hips * Vector3.forward;
            f.y = 0f;
            return f.sqrMagnitude < 1e-8f ? Quaternion.identity : Quaternion.LookRotation(f.normalized);
        }

        public static Terms Compute(HumanoidBody body, MotionReference m)
        {
            var segs = body.segments;
            float poseErr = 0f, velErr = 0f, endErr = 0f;
            for (int i = 0; i < segs.Count; i++)
            {
                int parent = body.Parent(i);
                if (parent < 0) continue;
                Quaternion simParent = segs[parent].rb.rotation, simChild = segs[i].rb.rotation;
                Quaternion simLocal = Quaternion.Inverse(simParent) * simChild;
                Quaternion refLocal = Quaternion.Inverse(m.Rotations[parent]) * m.Rotations[i];
                float angle = Quaternion.Angle(simLocal, refLocal) * Mathf.Deg2Rad;
                poseErr += angle * angle;

                Vector3 simSpin = Quaternion.Inverse(simParent) * (segs[i].rb.angularVelocity - segs[parent].rb.angularVelocity);
                Quaternion refLocalNext = Quaternion.Inverse(m.NextRotations[parent]) * m.NextRotations[i];
                Vector3 refSpin = RotationRate(refLocal, refLocalNext, MotionReference.Delta);
                velErr += (simSpin - refSpin).sqrMagnitude;
            }

            Quaternion simHeading = Quaternion.Inverse(Heading(segs[0].rb.rotation));
            Quaternion refHeading = Quaternion.Inverse(Heading(m.Rotations[0]));
            foreach (string name in HumanoidBody.EndEffectors)
            {
                int i = segs.FindIndex(s => s.name == name);
                if (i < 0) continue;
                Vector3 local = HumanoidBody.EndPoint(segs[i]);
                Vector3 sim = simHeading * (segs[i].rb.position + segs[i].rb.rotation * local - segs[0].rb.position);
                Vector3 refp = refHeading * (m.Positions[i] + m.Rotations[i] * local - m.Positions[0]);
                endErr += (sim - refp).sqrMagnitude;
            }

            Vector3 refVelocity = Vector3.zero;
            for (int i = 0; i < segs.Count; i++) refVelocity += m.Velocity(i);
            refVelocity /= segs.Count;
            Vector3 centerErr = simHeading * body.AverageVelocity - refHeading * refVelocity;

            return new Terms
            {
                pose = Mathf.Exp(-PoseScale * poseErr),
                velocity = Mathf.Exp(-VelocityScale * velErr),
                ends = Mathf.Exp(-EndScale * endErr),
                center = Mathf.Exp(-CenterScale * centerErr.sqrMagnitude),
            };
        }
    }
}
