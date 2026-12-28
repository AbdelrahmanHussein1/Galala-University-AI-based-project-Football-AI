using UnityEngine;
using UnityEngine.InputSystem;

namespace FootballArena.Motor
{
    /// <summary>
    /// A TV-style camera for the humanoid match: from the side of the pitch, it follows the ball along the pitch
    /// (smoothly, and no further than the pitch's ends allow) and looks a little toward it across. C switches to the
    /// fixed overview of the whole pitch and back.
    /// </summary>
    public class BroadcastCamera : MonoBehaviour
    {
        public Transform ball;
        public bool overview;
        public float sideDistance = 9f;            // metres beyond the touch line
        public float height = 9f;
        public float endMargin = 7f;               // the camera's aim stops this far from each goal line
        public float followTime = 0.7f;            // seconds (SmoothDamp)
        public Vector3 overviewPosition = new Vector3(-25f, 17.5f, 0f);   // keeps both goals and the pitch in view at 16:9 and 16:10 (about 10% and 5% margin)

        float z, zVelocity;
        Vector3 velocity;

        void LateUpdate()
        {
            Keyboard keyboard = Keyboard.current;
            if (keyboard != null && keyboard.cKey.wasPressedThisFrame) overview = !overview;
            float dt = Time.unscaledDeltaTime;

            Vector3 position, look;
            if (overview || ball == null)
            {
                position = overviewPosition;
                look = Vector3.zero;
            }
            else
            {
                float limit = HumanoidPitch.HalfLength - endMargin;
                z = Mathf.SmoothDamp(z, Mathf.Clamp(ball.position.z, -limit, limit), ref zVelocity, followTime, Mathf.Infinity, dt);
                position = new Vector3(-(HumanoidPitch.HalfWidth + sideDistance), height, z);
                look = new Vector3(Mathf.Clamp(ball.position.x, -HumanoidPitch.HalfWidth, HumanoidPitch.HalfWidth) * 0.35f, 0f, z);
            }
            transform.position = Vector3.SmoothDamp(transform.position, position, ref velocity, 0.5f, Mathf.Infinity, dt);
            Quaternion want = Quaternion.LookRotation(look - transform.position);
            transform.rotation = Quaternion.Slerp(transform.rotation, want, 1f - Mathf.Exp(-6f * dt));
        }
    }
}
