using UnityEngine;

namespace FootballArena
{
    /// <summary>
    /// Trigger volume behind a goal line. It starts one ball diameter past the line, so it only
    /// fires once the whole ball has crossed. The manager ignores repeats, so one goal counts once.
    /// </summary>
    [RequireComponent(typeof(BoxCollider))]
    public class GoalTrigger : MonoBehaviour
    {
        [Tooltip("The team that defends this goal. The other team scores in it.")]
        public Team defendingTeam;
        public MatchManager manager;

        void OnTriggerEnter(Collider other)
        {
            if (manager != null && other.GetComponentInParent<Ball>() != null)
                manager.NotifyGoal(defendingTeam);
        }
    }
}
