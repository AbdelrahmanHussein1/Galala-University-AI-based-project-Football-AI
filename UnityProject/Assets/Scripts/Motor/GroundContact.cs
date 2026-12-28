using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>Marks the surface the humanoid trains on (the builder puts it on the ground).</summary>
    public class TrainingGround : MonoBehaviour { }

    /// <summary>
    /// Whether this body part touches the ground: its lowest point is within a few centimetres of the ground's height.
    /// A geometric check rather than collision events, which proved unreliable for articulation parts (a body lying
    /// on the ground reported no contacts). The training ground is flat, so the height check is exact.
    /// </summary>
    public class GroundContact : MonoBehaviour
    {
        public const float Tolerance = 0.03f;   // metres
        public float groundHeight;              // set by HumanoidBody.ResetPose
        Collider own;

        public bool Touching
        {
            get
            {
                if (own == null) own = GetComponent<Collider>();
                return own != null && own.bounds.min.y <= groundHeight + Tolerance;
            }
        }
    }
}
