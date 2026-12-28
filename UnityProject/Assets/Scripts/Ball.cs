using UnityEngine;

namespace FootballArena
{
    [RequireComponent(typeof(Rigidbody), typeof(SphereCollider))]
    public class Ball : MonoBehaviour
    {
        public Rigidbody Body { get; private set; }

        /// <summary>Raised when a player's body bumps into the ball (kicks are reported by the actuator).</summary>
        public event System.Action<PlayerBody> TouchedByPlayer;

        void OnCollisionEnter(Collision collision)
        {
            if (TouchedByPlayer == null) return;
            var player = collision.collider.GetComponentInParent<PlayerBody>();
            if (player != null) TouchedByPlayer(player);
        }

        void Awake()
        {
            Body = GetComponent<Rigidbody>();
            Body.maxAngularVelocity = 60f;   // default 7 rad/s would make a fast ball slide instead of roll
        }

        /// <summary>Teleport to a world position at rest.</summary>
        public void ResetTo(Vector3 worldPosition)
        {
            if (Body == null) Body = GetComponent<Rigidbody>();
            transform.SetPositionAndRotation(worldPosition, Quaternion.identity);
            Body.position = worldPosition;
            Body.rotation = Quaternion.identity;
            Body.linearVelocity = Vector3.zero;
            Body.angularVelocity = Vector3.zero;
        }
    }
}
