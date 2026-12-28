using System;
using System.Collections.Generic;
using System.IO;
using FootballArena.Motor;
using UnityEngine;

namespace FootballArena.EditorTools
{
    [Serializable]
    public class ReplayMatch
    {
        public int whiteGoals, redGoals;
        /// <summary>Goals as pairs (time in tenths of a second, 0 = white, 1 = red).</summary>
        public List<int> goals = new List<int>();
        /// <summary>One sample every 0.1 s: tenths of a second, ball x, z (cm), then per player x, z (cm), yaw (degrees) and state (0 up, 1 down, 2 kicking).</summary>
        public List<string> diagnostics = new List<string>();
        public List<int> frames = new List<int>();
    }

    [Serializable]
    public class ReplayFile
    {
        public string title, models;
        public int stride, players;
        public float halfWidth, halfLength, goalWidth;
        public List<int> teams = new List<int>();      // per player: 0 white, 1 red
        public List<ReplayMatch> matches = new List<ReplayMatch>();
        public string utc;
    }

    public class ArenaReplaySampler : MonoBehaviour
        {
            public HumanoidMatch match; public ReplayFile file; public ReplayMatch current;
            float nextAt; int lastWhite, lastRed; float t0;

            void FixedUpdate()
            {
                if (match == null || file == null) return;
                if (current == null) { Begin(); }
                float t = Time.fixedTime - t0;
                if (match.Phase == MatchPhase.FullTime) return;
                if (t < nextAt) return;
                nextAt = t + 0.1f;
                HumanoidMatchStats s = match.Stats;
                if (s.whiteGoals > lastWhite) { current.goals.Add(Mathf.RoundToInt(t * 10f)); current.goals.Add(0); lastWhite = s.whiteGoals; }
                if (s.redGoals > lastRed) { current.goals.Add(Mathf.RoundToInt(t * 10f)); current.goals.Add(1); lastRed = s.redGoals; }
                current.frames.Add(Mathf.RoundToInt(t * 10f));
                Vector3 b = match.ball.Position;
                current.frames.Add(Mathf.RoundToInt(b.x * 100f)); current.frames.Add(Mathf.RoundToInt(b.z * 100f));
                foreach (IFootballPlayer p in match.Roster)
                {
                    if ((current.frames.Count / file.stride) % 5 == 0)
                        current.diagnostics.Add($"{t:F1} {match.Brain.Describe(p)}");
                    Vector3 q = p.Position;
                    current.frames.Add(Mathf.RoundToInt(q.x * 100f)); current.frames.Add(Mathf.RoundToInt(q.z * 100f));
                    current.frames.Add(Mathf.RoundToInt(Mathf.Repeat(p.Yaw, 360f)));
                    current.frames.Add(p.Down ? 1 : p.Busy ? 2 : 0);
                }
            }

            public void Begin()
            {
                current = new ReplayMatch();
                file.matches.Add(current);
                t0 = Time.fixedTime; nextAt = 0f; lastWhite = 0; lastRed = 0;
            }

            public void Finished(HumanoidMatchStats stats)
            {
                if (current != null) { current.whiteGoals = stats.whiteGoals; current.redGoals = stats.redGoals; }
                current = null;
            }
        }

}
