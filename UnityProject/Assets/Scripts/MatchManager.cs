using System;
using UnityEngine;

namespace FootballArena
{
    public enum MatchState { NotStarted, Playing, Finished }

    /// <summary>
    /// Why a match ended. TimeLimit is a truncation (the game did not really end), the others are terminal.
    /// </summary>
    public enum MatchEndReason { None, ScoreLimit, TimeLimit, InvalidState, DrillSuccess }

    public readonly struct MatchResult
    {
        public readonly MatchEndReason Reason;
        public readonly int BlueScore;
        public readonly int OrangeScore;

        public MatchResult(MatchEndReason reason, int blue, int orange)
        {
            Reason = reason;
            BlueScore = blue;
            OrangeScore = orange;
        }

        /// <summary>Null for a draw.</summary>
        public Team? Winner => BlueScore == OrangeScore ? (Team?)null : (BlueScore > OrangeScore ? Team.Blue : Team.Orange);
    }

    /// <summary>
    /// Owns the rules of one arena: score, clock, kickoffs, resets and the end of the match.
    ///
    /// Rules (see docs/RULES.md):
    ///  - The pitch is enclosed by walls, so there is no out of bounds. A ball outside the arena is an invalid state and ends the match.
    ///  - A goal resets the ball and all players to a fresh kickoff and the match continues. The conceding team kicks off.
    ///  - The match ends at the score limit, at the time limit, or on an invalid state.
    ///  - Everything is in the arena's local space, so many arenas can run side by side.
    /// </summary>
    [DisallowMultipleComponent]
    public class MatchManager : MonoBehaviour
    {
        [Header("Scene references")]
        public Ball ball;
        [Tooltip("Blue 0, Blue 1, Orange 0, Orange 1")] public PlayerBody[] players = new PlayerBody[4];

        [Header("Rules")]
        public float matchSeconds = 60f;
        public int scoreLimit = 5;

        [Header("Startup")]
        public bool beginOnStart = true;
        public int startSeed = 1;
        [Tooltip("Start a new match right after one ends (training and the demo). The next seed is the previous one plus one.")]
        public bool autoRestart = true;
        [Tooltip("Advance the clock in FixedUpdate. Tests turn this off and call Tick themselves.")]
        public bool driveWithFixedUpdate = true;

        const float MinSpawnSeparation = 2f * PitchDimensions.PlayerRadius + 0.6f;

        public MatchState State { get; private set; } = MatchState.NotStarted;
        public MatchEndReason EndReason { get; private set; } = MatchEndReason.None;
        public int Seed { get; private set; }
        public int KickoffCount { get; private set; }
        public Team KickingTeam { get; private set; }
        public float TimeRemaining { get; private set; }
        public int BlueScore { get; private set; }
        public int OrangeScore { get; private set; }

        public event Action MatchStarted;
        public event Action<Team> GoalScored;          // the team that scored
        public event Action KickoffStarted;
        public event Action<MatchResult> MatchEnded;

        public int GetScore(Team team) => team == Team.Blue ? BlueScore : OrangeScore;

        void Start()
        {
            if (beginOnStart) BeginMatch(startSeed);
        }

        void FixedUpdate()
        {
            if (driveWithFixedUpdate) Tick(Time.fixedDeltaTime);
        }

        /// <summary>Start a fresh match. The seed fixes the first kicking team and every kickoff layout.</summary>
        public void BeginMatch(int seed)
        {
            Seed = seed;
            KickoffCount = 0;
            BlueScore = 0;
            OrangeScore = 0;
            EndReason = MatchEndReason.None;
            MatchStarted?.Invoke();   // listeners (a drill) may set the rules for this match first
            TimeRemaining = matchSeconds;
            KickingTeam = (seed & 1) == 0 ? Team.Blue : Team.Orange;
            State = MatchState.Playing;
            ApplyKickoff();
        }

        /// <summary>End the match now for a reason decided outside the rules, e.g. a drill's goal reached.</summary>
        public void EndMatch(MatchEndReason reason)
        {
            if (State == MatchState.Playing) End(reason);
        }

        /// <summary>Advance the match clock and check the end conditions.</summary>
        public void Tick(float deltaTime)
        {
            if (State != MatchState.Playing) return;

            if (!BallIsValid())
            {
                End(MatchEndReason.InvalidState);
                return;
            }

            TimeRemaining -= deltaTime;
            if (TimeRemaining <= 0f)
            {
                TimeRemaining = 0f;
                End(MatchEndReason.TimeLimit);
            }
        }

        /// <summary>
        /// Called by a goal trigger. Returns true if a goal was counted. Repeats are ignored once the
        /// match is not in play, and a goal resets the ball away from the trigger the moment it counts.
        /// </summary>
        public bool NotifyGoal(Team defendingTeam)
        {
            if (State != MatchState.Playing) return false;
            if (!BallIsBehindGoalLine(defendingTeam)) return false;   // a repeat after the reset, or a call too early

            Team scorer = defendingTeam.Other();
            if (scorer == Team.Blue) BlueScore++; else OrangeScore++;
            GoalScored?.Invoke(scorer);

            if (GetScore(scorer) >= scoreLimit)
            {
                End(MatchEndReason.ScoreLimit);
            }
            else
            {
                KickingTeam = defendingTeam;   // the conceding team kicks off
                ApplyKickoff();
            }
            return true;
        }

        void End(MatchEndReason reason)
        {
            State = MatchState.Finished;
            EndReason = reason;
            MatchEnded?.Invoke(new MatchResult(reason, BlueScore, OrangeScore));

            // listeners (agents) have ended their episodes by now, so the next match can start clean
            if (autoRestart) BeginMatch(unchecked(Seed + 1));
        }

        /// <summary>True once the whole ball is past the goal line the given team defends (small tolerance for physics steps).</summary>
        bool BallIsBehindGoalLine(Team defendingTeam)
        {
            if (ball == null) return false;
            float z = transform.InverseTransformPoint(ball.transform.position).z;
            float needed = PitchDimensions.HalfLength + PitchDimensions.BallRadius - 0.05f;
            return defendingTeam == Team.Blue ? z <= -needed : z >= needed;
        }

        bool BallIsValid()
        {
            if (ball == null) return false;
            Vector3 p = transform.InverseTransformPoint(ball.transform.position);
            if (float.IsNaN(p.x) || float.IsNaN(p.y) || float.IsNaN(p.z)) return false;
            if (float.IsInfinity(p.x) || float.IsInfinity(p.y) || float.IsInfinity(p.z)) return false;
            return Mathf.Abs(p.x) <= PitchDimensions.HalfWidth + 0.5f
                && Mathf.Abs(p.z) <= PitchDimensions.HalfLength + PitchDimensions.GoalDepth + 0.5f
                && p.y >= -0.5f && p.y <= PitchDimensions.ColliderHeight;
        }

        void ApplyKickoff()
        {
            var rng = new System.Random(unchecked(Seed * 7919 + KickoffCount * 104729));
            Vector3[] spawns = SampleSpawns(rng);

            for (int i = 0; i < players.Length && i < 4; i++)
            {
                PlayerBody p = players[i];
                if (p == null) continue;
                float yaw = p.team == Team.Blue ? 0f : 180f;   // each team faces the goal it attacks
                p.ResetTo(transform.TransformPoint(spawns[i]), transform.rotation * Quaternion.Euler(0f, yaw, 0f));
            }
            if (ball != null)
                ball.ResetTo(transform.TransformPoint(new Vector3(0f, PitchDimensions.BallRadius, 0f)));

            KickoffCount++;
            Physics.SyncTransforms();
            KickoffStarted?.Invoke();
        }

        /// <summary>
        /// Legal kickoff positions in local space, order Blue 0, Blue 1, Orange 0, Orange 1.
        /// Each team stays in its own half, outside the center circle and the goal area,
        /// clear of the walls and of every other player. Same RNG, same layout.
        /// </summary>
        public static Vector3[] SampleSpawns(System.Random rng)
        {
            const float xLimit = PitchDimensions.HalfWidth - PitchDimensions.PlayerRadius - 0.5f;
            const float zNear = PitchDimensions.CenterCircleRadius + PitchDimensions.PlayerRadius + 0.2f;
            const float zFar = PitchDimensions.HalfLength - PitchDimensions.GoalAreaDepth - 0.5f;

            var result = new Vector3[4];
            for (int i = 0; i < 4; i++)
            {
                float side = i < 2 ? -1f : 1f;
                bool placed = false;
                for (int attempt = 0; attempt < 200 && !placed; attempt++)
                {
                    float x = Mathf.Lerp(-xLimit, xLimit, (float)rng.NextDouble());
                    float z = side * Mathf.Lerp(zNear, zFar, (float)rng.NextDouble());
                    var candidate = new Vector3(x, 0f, z);

                    bool clear = true;
                    for (int j = 0; j < i; j++)
                        if ((result[j] - candidate).sqrMagnitude < MinSpawnSeparation * MinSpawnSeparation) { clear = false; break; }

                    if (clear) { result[i] = candidate; placed = true; }
                }
                if (!placed)   // practically unreachable; fixed fallback keeps the layout legal
                    result[i] = new Vector3(i % 2 == 0 ? -3f : 3f, 0f, side * 5f);
            }
            return result;
        }
    }
}
