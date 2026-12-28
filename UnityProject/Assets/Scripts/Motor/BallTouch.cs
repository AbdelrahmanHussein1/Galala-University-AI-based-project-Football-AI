using System;
using System.Collections.Generic;
using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>
    /// On the kick-training ball: records which body part of its humanoid touched the ball first, and when.
    /// Rigidbody-against-Rigidbody collision events are reliable (unlike the old articulation body's ground contacts),
    /// and a fast foot can push the ball 20 cm in one physics step, so a distance check after the step would miss it.
    /// </summary>
    [RequireComponent(typeof(Rigidbody))]
    public class BallTouch : MonoBehaviour
    {
        public HumanoidBody body;

        public Segment FirstPart { get; private set; }
        public float FirstTime { get; private set; }
        /// <summary>Where the ball was at the first touch: the shot's direction is measured from here.</summary>
        public Vector3 FirstPosition { get; private set; }
        public bool Touched => FirstPart != null;
        public Rigidbody Rb { get; private set; }
        /// <summary>Where the ball is in the physics simulation. Unlike transform.position, which the ball's Rigidbody interpolation moves between physics steps
        /// (so it lags by up to a step when a frame was rendered), this does not depend on the frame rate.</summary>
        public Vector3 Position => usePhysicsPose && Rb != null ? Rb.position : transform.position;
        /// <summary>Off reads the interpolated transform as before (for the A/B that checked the change).</summary>
        public static bool usePhysicsPose = true;

        void Awake()
        {
            Rb = GetComponent<Rigidbody>();
            Rb.maxAngularVelocity = 60f;      // the default 7 rad/s makes a fast ball slide instead of roll
        }

        /// <summary>Put the ball at rest at a point and forget the last touch.</summary>
        public void ResetTo(Vector3 position)
        {
            if (Rb == null) Awake();
            transform.SetPositionAndRotation(position, Quaternion.identity);
            Rb.position = position;
            Rb.rotation = Quaternion.identity;
            Rb.linearVelocity = Vector3.zero;
            Rb.angularVelocity = Vector3.zero;
            FirstPart = null;
        }

        /// <summary>Forget the last touch and record the next one by this body (in a match, whoever kicks next).</summary>
        public void ForgetTouch(HumanoidBody kicker)
        {
            body = kicker;
            FirstPart = null;
        }

        /// <summary>Raised when any humanoid body starts touching the ball (a match: last toucher, passes, possession).</summary>
        public event Action<HumanoidBody> AnyTouch;
        readonly Dictionary<Rigidbody, HumanoidBody> owners = new Dictionary<Rigidbody, HumanoidBody>();

        void OnCollisionEnter(Collision c)
        {
            Record(c);
            if (AnyTouch == null || c.rigidbody == null) return;
            if (!owners.TryGetValue(c.rigidbody, out HumanoidBody owner)) owners[c.rigidbody] = owner = c.rigidbody.GetComponentInParent<HumanoidBody>();
            if (owner != null) AnyTouch(owner);
        }

        void OnCollisionStay(Collision c) => Record(c);

        void Record(Collision c)
        {
            if (FirstPart != null || body == null || c.rigidbody == null) return;
            foreach (Segment s in body.segments)
            {
                if (s.rb != c.rigidbody) continue;
                FirstPart = s;
                FirstTime = Time.fixedTime;
                FirstPosition = Position;
                return;
            }
        }
    }
}
