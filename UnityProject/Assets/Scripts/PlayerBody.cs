using UnityEngine;

namespace FootballArena
{
    /// <summary>The physical body of one player: a capsule with a Rigidbody. Agents drive it in later weeks.</summary>
    [RequireComponent(typeof(Rigidbody), typeof(CapsuleCollider))]
    public class PlayerBody : MonoBehaviour
    {
        public Team team;
        [Tooltip("0 or 1 within the team")] public int index;

        public Rigidbody Body { get; private set; }

        /// <summary>"Blue 1", "Orange 2": how players are named in the journal and the HUD.</summary>
        public string DisplayName => team + " " + (index + 1);

        void Awake()
        {
            Body = GetComponent<Rigidbody>();
        }

        /// <summary>Teleport to a world position and heading, at rest.</summary>
        public void ResetTo(Vector3 worldPosition, Quaternion rotation)
        {
            if (Body == null) Body = GetComponent<Rigidbody>();
            transform.SetPositionAndRotation(worldPosition, rotation);
            Body.position = worldPosition;
            Body.rotation = rotation;
            Body.linearVelocity = Vector3.zero;
            Body.angularVelocity = Vector3.zero;
        }
    }
}
