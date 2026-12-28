using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>Keeps the camera beside a moving target (the first humanoid's hips), smoothly.</summary>
    public class FollowCamera : MonoBehaviour
    {
        public Transform target;
        public Vector3 offset = new Vector3(4f, 1.6f, -3f);
        public float smoothing = 4f;

        void LateUpdate()
        {
            if (target == null) return;
            Vector3 focus = new Vector3(target.position.x, 1f, target.position.z);
            transform.position = Vector3.Lerp(transform.position, focus + offset, 1f - Mathf.Exp(-smoothing * Time.unscaledDeltaTime));
            transform.LookAt(focus);
        }
    }
}
