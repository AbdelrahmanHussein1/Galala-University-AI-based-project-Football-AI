using System;
using UnityEngine;

namespace FootballArena
{
    /// <summary>How a kick ended, for the match statistics.</summary>
    public struct KickOutcome
    {
        /// <summary>The kicker touched the ball and the kick was measured (KickScore).</summary>
        public bool touched;
        /// <summary>Accuracy x power, 0 to 1 (0 when not touched).</summary>
        public float score;
        public bool pass;
        /// <summary>A soft touch to put the ball in a better place, not a pass or a shot (HumanoidPlayer.TouchKicks): the match does not count it as a kick.</summary>
        public bool soft;
        /// <summary>The kick was made with the left foot (the mirrored kicker, HumanoidPlayer.Feet).</summary>
        public bool left;
        public Vector3 target;
        /// <summary>The ball, when the kick was measured: position and velocity (zero when not touched).</summary>
        public Vector3 ballPosition, ballVelocity;
    }

    /// <summary>
    /// A player that can kick a rolling ball (rollkick): where it would meet the ball, for the brain to approach and aim from.
    /// </summary>
    public interface IMeetsRollingBall
    {
        /// <summary>False when rollkick is off for this player or the ball lies still; else where it would meet the ball.</summary>
        bool TryMeet(Vector3 ball, Vector3 velocity, Vector3 target, float ballSpeed, out Vector3 point);
    }

    /// <summary>
    /// A football player as a football brain sees it, whatever its body (a physical humanoid, or a capsule with the
    /// humanoid's limits): where it is and what it is doing, and the commands it takes. The body keeps its own limits:
    /// Steer only says where the player wants to head, the body turns there the way it can.
    /// </summary>
    public interface IFootballPlayer
    {
        Team Team { get; }
        string Name { get; }
        /// <summary>On the ground (y = 0).</summary>
        Vector3 Position { get; }
        float Yaw { get; }
        /// <summary>Flat, metres per second.</summary>
        Vector3 Velocity { get; }
        /// <summary>Kicking (commands other than a new kick are ignored until the kick ends).</summary>
        bool Busy { get; }
        /// <summary>Kicking, and the kick is a pass (its touch starts a pass for the statistics).</summary>
        bool Passing { get; }
        /// <summary>On the ground after a fall (commands are ignored until it stands again).</summary>
        bool Down { get; }

        /// <summary>Head toward yawDegrees (the body turns at its own pace and within its own limits).</summary>
        void Steer(float yawDegrees);
        void Walk();
        void Stand();
        /// <summary>From where the player is now, could it kick the ball at ballPosition toward target at this speed?</summary>
        bool CanKick(Vector3 ballPosition, Vector3 target, float ballSpeed);
        /// <summary>Kick the ball toward target at ballSpeed (pass: a pass, for the statistics).</summary>
        void Kick(Vector3 target, float ballSpeed, bool pass);
        /// <summary>Stand at feet facing yawDegrees, ready to play (kick-offs).</summary>
        void Place(Vector3 feet, float yawDegrees);

        /// <summary>Raised when a kick ends (made, missed, or by a fall).</summary>
        event Action<IFootballPlayer, KickOutcome> KickEnded;
    }
}
