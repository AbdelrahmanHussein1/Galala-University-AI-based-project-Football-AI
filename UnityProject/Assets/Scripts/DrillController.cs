using System.Collections.Generic;
using Unity.MLAgents;
using UnityEngine;

namespace FootballArena
{
    /// <summary>Which exercise an arena runs. Values match the "drill" environment parameter in the training YAML.</summary>
    public enum DrillKind
    {
        Match = 0,      // the normal 2-vs-2 match
        Approach = 1,   // curriculum stage 1: one player reaches a still ball
        Shoot = 2,      // curriculum stage 2: one player scores into an open goal
    }

    /// <summary>Results over all arenas since the last <see cref="Reset"/>. Used for the curriculum gates.</summary>
    public static class DrillResults
    {
        public static int Episodes;
        public static int Successes;
        public static double SuccessSeconds;   // summed time to success
        public static readonly List<float> SuccessTimes = new List<float>();
        public static readonly List<int> SeedsPlayed = new List<int>();

        public static float SuccessRate => Episodes > 0 ? (float)Successes / Episodes : 0f;
        public static float MeanSecondsToSuccess => Successes > 0 ? (float)(SuccessSeconds / Successes) : 0f;

        /// <summary>Share of all episodes that succeeded within the given time (the gate).</summary>
        public static float SuccessRateWithin(float seconds)
        {
            if (Episodes == 0) return 0f;
            int n = 0;
            foreach (float t in SuccessTimes) if (t <= seconds) n++;
            return (float)n / Episodes;
        }

        public static void Reset()
        {
            Episodes = 0;
            Successes = 0;
            SuccessSeconds = 0;
            SuccessTimes.Clear();
            SeedsPlayed.Clear();
        }
    }

    /// <summary>
    /// Turns an arena into a curriculum drill (docs/CURRICULUM.md). The drill is read from the trainer's "drill"
    /// environment parameter at the start of every episode, so one training scene serves every stage.
    /// Drills keep only the learner (Blue 1): the others are switched off and appear absent in its observations.
    /// </summary>
    [RequireComponent(typeof(MatchManager))]
    public class DrillController : MonoBehaviour
    {
        public const string ParameterName = "drill";
        public const float ApproachSeconds = 30f;   // episode length; the stage 1 gate still counts reaching the ball within 10 s
        public const float ApproachGateSeconds = 10f;
        public const float ShootGateSeconds = 15f;
        public const float ShootSeconds = 15f;
        public const float ApproachMinDistance = 3f;
        public const float WallMargin = 1f;
        /// <summary>Evaluation seeds start here; training seeds stay far below it, so gate checks use unseen starts.</summary>
        public const int EvaluationSeedBase = 900_000_000;

        [Tooltip("Used when the trainer does not set the 'drill' environment parameter.")]
        public DrillKind drill = DrillKind.Match;
        [Tooltip("The player that learns in a drill. 0 = Blue 1.")]
        public int learnerIndex = 0;

        public DrillKind Active { get; private set; } = DrillKind.Match;
        public PlayerBody Learner => manager.players[learnerIndex];

        MatchManager manager;
        float matchSeconds;          // the match rules in force before a drill changed them
        int scoreLimit;
        bool rulesOverridden;
        bool subscribed;

        void Awake()
        {
            manager = GetComponent<MatchManager>();
        }

        void OnEnable()
        {
            if (subscribed) return;
            manager.MatchStarted += OnMatchStarted;
            manager.KickoffStarted += OnKickoff;
            manager.MatchEnded += OnMatchEnded;
            subscribed = true;
        }

        void OnDisable()
        {
            if (!subscribed) return;
            manager.MatchStarted -= OnMatchStarted;
            manager.KickoffStarted -= OnKickoff;
            manager.MatchEnded -= OnMatchEnded;
            subscribed = false;
        }

        DrillKind ReadDrill()
        {
            float fallback = (float)drill;
            float value = Academy.IsInitialized ? Academy.Instance.EnvironmentParameters.GetWithDefault(ParameterName, fallback) : fallback;
            int n = Mathf.RoundToInt(value);
            return n == 1 ? DrillKind.Approach : n == 2 ? DrillKind.Shoot : DrillKind.Match;
        }

        // ---------------------------------------------------------------- episode flow

        void OnMatchStarted()
        {
            Active = ReadDrill();
            if (Active != DrillKind.Match)
            {
                if (!rulesOverridden)   // remember the match rules once, before the first drill changes them
                {
                    matchSeconds = manager.matchSeconds;
                    scoreLimit = manager.scoreLimit;
                    rulesOverridden = true;
                }
                manager.matchSeconds = Active == DrillKind.Approach ? ApproachSeconds : ShootSeconds;
                manager.scoreLimit = 1;
                SetPlayersActive(true);
            }
            else if (rulesOverridden)   // back from a drill: restore the match rules and bring everyone back
            {
                manager.matchSeconds = matchSeconds;
                manager.scoreLimit = scoreLimit;
                rulesOverridden = false;
                SetPlayersActive(false);
            }
        }

        void SetPlayersActive(bool learnerOnly)
        {
            for (int i = 0; i < manager.players.Length; i++)
            {
                GameObject player = manager.players[i].gameObject;
                bool keep = !learnerOnly || i == learnerIndex;
                if (player.activeSelf != keep) player.SetActive(keep);
            }
        }

        void OnKickoff()
        {
            if (Active == DrillKind.Match) return;
            var rng = new System.Random(unchecked(manager.Seed * 7919 + manager.KickoffCount * 104729 + 17));
            Vector3 learner, ball;
            if (Active == DrillKind.Approach) PlaceApproach(rng, out learner, out ball);
            else PlaceShoot(rng, Learner.team, out learner, out ball);

            float yaw = (float)rng.NextDouble() * 360f;
            Learner.ResetTo(manager.transform.TransformPoint(learner), manager.transform.rotation * Quaternion.Euler(0f, yaw, 0f));
            manager.ball.ResetTo(manager.transform.TransformPoint(ball));
            Physics.SyncTransforms();
        }

        static float Range(System.Random rng, float min, float max) => Mathf.Lerp(min, max, (float)rng.NextDouble());

        /// <summary>Learner and ball anywhere on the pitch, at least 3 m apart.</summary>
        public static void PlaceApproach(System.Random rng, out Vector3 learner, out Vector3 ball)
        {
            float xMax = PitchDimensions.HalfWidth - WallMargin, zMax = PitchDimensions.HalfLength - WallMargin;
            learner = new Vector3(Range(rng, -xMax, xMax), 0f, Range(rng, -zMax, zMax));
            ball = learner;
            for (int attempt = 0; attempt < 100; attempt++)
            {
                ball = new Vector3(Range(rng, -xMax, xMax), PitchDimensions.BallRadius, Range(rng, -zMax, zMax));
                if (Horizontal(ball - learner) >= ApproachMinDistance) return;
            }
            ball = new Vector3(-learner.x, PitchDimensions.BallRadius, -learner.z);   // the mirror point is always far enough
        }

        /// <summary>Ball somewhere in the half the learner attacks; learner 2 to 5 m from it, in any direction.</summary>
        public static void PlaceShoot(System.Random rng, Team team, out Vector3 learner, out Vector3 ball)
        {
            float side = team == Team.Blue ? 1f : -1f;
            float xBall = PitchDimensions.HalfWidth - 1.5f;
            ball = new Vector3(Range(rng, -xBall, xBall), PitchDimensions.BallRadius, side * Range(rng, 2f, PitchDimensions.HalfLength - 2.5f));

            float xMax = PitchDimensions.HalfWidth - WallMargin, zMax = PitchDimensions.HalfLength - WallMargin;
            learner = ball;
            for (int attempt = 0; attempt < 100; attempt++)
            {
                float angle = Range(rng, 0f, 2f * Mathf.PI), distance = Range(rng, 2f, 5f);
                var p = new Vector3(ball.x + Mathf.Sin(angle) * distance, 0f, ball.z + Mathf.Cos(angle) * distance);
                if (Mathf.Abs(p.x) <= xMax && Mathf.Abs(p.z) <= zMax)
                {
                    learner = p;
                    return;
                }
            }
            learner = new Vector3(ball.x, 0f, ball.z - side * 3f);   // behind the ball, always inside
        }

        static float Horizontal(Vector3 v) => new Vector2(v.x, v.z).magnitude;

        void FixedUpdate()
        {
            if (Active != DrillKind.Approach || manager.State != MatchState.Playing) return;
            if (Horizontal(manager.ball.transform.position - Learner.transform.position) > PlayerActuator.ContactRadius) return;

            var agent = Learner.GetComponent<SoccerAgent>();
            if (agent != null) agent.GiveReward(1f, "reached the ball");
            manager.EndMatch(MatchEndReason.DrillSuccess);
        }

        bool IsSuccess(MatchResult result)
        {
            if (Active == DrillKind.Approach) return result.Reason == MatchEndReason.DrillSuccess;
            if (Active == DrillKind.Shoot) return result.Reason == MatchEndReason.ScoreLimit && result.Winner == Learner.team;
            return false;
        }

        void OnMatchEnded(MatchResult result)
        {
            if (Active == DrillKind.Match) return;
            DrillResults.Episodes++;
            DrillResults.SeedsPlayed.Add(manager.Seed);
            if (IsSuccess(result))
            {
                DrillResults.Successes++;
                float seconds = manager.matchSeconds - manager.TimeRemaining;
                DrillResults.SuccessSeconds += seconds;
                DrillResults.SuccessTimes.Add(seconds);
            }
        }

        // ---------------------------------------------------------------- evaluation

        /// <summary>
        /// Restart every drill arena on held-out seeds (EvaluationSeedBase + 100,000 per arena) and clear the results.
        /// The model should already be loaded and the agents in inference mode.
        /// </summary>
        public static void BeginEvaluation()
        {
            DrillResults.Reset();
            var arenas = FindObjectsByType<DrillController>();
            System.Array.Sort(arenas, (a, b) => string.CompareOrdinal(a.name, b.name));
            for (int i = 0; i < arenas.Length; i++)
            {
                arenas[i].manager.autoRestart = true;
                arenas[i].manager.BeginMatch(EvaluationSeedBase + i * 100_000);
            }
        }
    }
}
