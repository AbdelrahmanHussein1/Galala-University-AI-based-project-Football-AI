using UnityEngine;

namespace FootballArena
{
    /// <summary>
    /// The only way a player moves or kicks. Learned agents, scripted opponents, the random baseline and the
    /// keyboard all drive this same component, so every controller has the same limits.
    /// Action space: forward/back, sideways, turn, kick, each in [-1, 1].
    /// </summary>
    [RequireComponent(typeof(PlayerBody))]
    public class PlayerActuator : MonoBehaviour
    {
        // Limits shared by every controller
        public const float MaxSpeed = 6f;                 // m/s, running forward: the fastest direction
        public const float SidewaysSpeed = 4f;            // m/s, side-stepping
        public const float BackwardSpeed = 3f;            // m/s, backpedalling
        public const float MaxAcceleration = 40f;         // m/s^2
        public const float MaxTurnRate = 5f;              // rad/s
        // A kick action above 0 tries to kick. ML-Agents sends clamp(sample, -3, 3) / 3, so a higher threshold
        // would need a sample far out in the tail: at 0.5 the policy almost never kicked (docs/CURRICULUM.md).
        public const float KickThreshold = 0f;
        public const float KickImpulse = 5f;              // N*s at full strength (about 11 m/s for a 0.45 kg ball)
        public const float KickCooldown = 0.5f;           // seconds, after any attempt, hit or miss
        public const float ContactRadius = PitchDimensions.PlayerRadius + PitchDimensions.BallRadius + 0.3f;
        public const float KickHalfAngleDegrees = 70f;    // the ball must be in front
        public const float BallMaxSpeed = 25f;            // only used to normalize observations

        public MatchManager manager;

        public float RecentKickWindow = 0.5f;

        PlayerBody body;
        float forward, sideways, turn, kick;
        bool kickPending;
        float lastKickTime = -100f;      // last kick that touched the ball
        float lastAttemptTime = -100f;   // last kick off cooldown, hit or miss: starts the cooldown

        /// <summary>Kicks that actually touched the ball (for later reward and evaluation code).</summary>
        public int KicksOnBall { get; private set; }
        /// <summary>Kick attempts, including ones that missed or were on cooldown.</summary>
        public int KickAttempts { get; private set; }

        public bool RecentlyKicked => Time.time - lastKickTime <= RecentKickWindow;

        /// <summary>Raised when a kick actually connects with the ball.</summary>
        public event System.Action<PlayerBody> KickedBall;

        /// <summary>Raised when a kick is attempted off cooldown but the ball is out of reach or not in front.
        /// A miss also starts the cooldown, so it can happen at most once per cooldown.</summary>
        public event System.Action<PlayerBody> KickMissed;

        void Awake()
        {
            body = GetComponent<PlayerBody>();
        }

        /// <summary>Set the action to hold until the next call. Values are clamped to [-1, 1]; a kick is one shot per call.</summary>
        public void SetAction(float forwardBack, float sidewaysRight, float turnRight, float kickAction)
        {
            forward = Sanitize(forwardBack);
            sideways = Sanitize(sidewaysRight);
            turn = Sanitize(turnRight);
            kick = Sanitize(kickAction);
            if (kick > KickThreshold) kickPending = true;
        }

        public void ClearAction()
        {
            forward = sideways = turn = kick = 0f;
            kickPending = false;
        }

        static float Sanitize(float v)
        {
            if (float.IsNaN(v) || float.IsInfinity(v)) return 0f;
            return Mathf.Clamp(v, -1f, 1f);
        }

        void FixedUpdate()
        {
            Rigidbody rb = body.Body;
            if (rb == null) return;

            // Move: desired velocity in the player's own frame. Forward is fastest, sideways slower, backwards slowest,
            // like a real player, so the quickest way to the ball is to face it (and only a ball in front can be kicked).
            Vector2 input = new Vector2(sideways, forward);
            if (input.sqrMagnitude > 1f) input.Normalize();
            float along = input.y * (input.y >= 0f ? MaxSpeed : BackwardSpeed);
            float across = input.x * SidewaysSpeed;
            Vector3 desired = transform.forward * along + transform.right * across;

            Vector3 v = rb.linearVelocity;
            Vector3 horizontal = new Vector3(v.x, 0f, v.z);
            horizontal = Vector3.MoveTowards(horizontal, desired, MaxAcceleration * Time.fixedDeltaTime);
            rb.linearVelocity = new Vector3(horizontal.x, v.y, horizontal.z);

            // Turn
            rb.angularVelocity = new Vector3(0f, turn * MaxTurnRate, 0f);

            if (kickPending)
            {
                kickPending = false;
                TryKick(rb);
            }
        }

        void TryKick(Rigidbody rb)
        {
            KickAttempts++;
            if (manager == null || manager.ball == null) return;
            if (Time.time - lastAttemptTime < KickCooldown) return;
            lastAttemptTime = Time.time;

            Rigidbody ballBody = manager.ball.Body;
            Vector3 toBall = manager.ball.transform.position - transform.position;
            toBall.y = 0f;
            bool inReach = toBall.magnitude <= ContactRadius;
            bool inFront = toBall.sqrMagnitude <= 1e-6f || Vector3.Angle(transform.forward, toBall) <= KickHalfAngleDegrees;
            if (!inReach || !inFront)
            {
                KickMissed?.Invoke(body);
                return;
            }

            float strength = Mathf.Lerp(0.3f, 1f, Mathf.InverseLerp(KickThreshold, 1f, kick));
            Vector3 direction = (transform.forward + Vector3.up * 0.12f).normalized;
            ballBody.AddForce(direction * (KickImpulse * strength), ForceMode.Impulse);

            lastKickTime = Time.time;
            KicksOnBall++;
            KickedBall?.Invoke(body);
        }
    }
}
