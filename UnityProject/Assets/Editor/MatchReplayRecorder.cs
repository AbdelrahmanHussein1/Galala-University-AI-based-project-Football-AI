using System;
using System.Collections.Generic;
using System.IO;
using FootballArena.Motor;
using UnityEngine;

namespace FootballArena.EditorTools
{
    /// <summary>
    /// Records whole matches for the project website (website/replay.json): in Play mode with the HumanoidMatch scene,
    ///   Begin(3, 4)   plays 3 matches of 180 s at time scale 4 and samples every 0.1 s of match time
    ///   Progress()    matches finished so far
    ///   Save("website/replay.json", "models text")
    /// </summary>
    public static class MatchReplayRecorder
    {
        static ArenaReplaySampler sampler;
        static ReplayFile file;

        public static string Begin(int matches = 3, float timeScale = 4f)
        {
            if (!Application.isPlaying) return "Enter Play mode with the HumanoidMatch scene first.";
            var match = UnityEngine.Object.FindAnyObjectByType<HumanoidMatch>();
            if (match == null) return "No HumanoidMatch in the open scene.";
            file = new ReplayFile { title = "Final match", stride = 3 + 4 * 4, players = match.Roster.Count, halfWidth = HumanoidPitch.HalfWidth, halfLength = HumanoidPitch.HalfLength, goalWidth = PitchDimensions.GoalWidth, utc = DateTime.UtcNow.ToString("o") };
            foreach (IFootballPlayer p in match.Roster) file.teams.Add(p.Team == Team.Blue ? 0 : 1);
            sampler = new GameObject("MatchReplaySampler").AddComponent<ArenaReplaySampler>();
            sampler.match = match; sampler.file = file;
            match.MatchFinished += sampler.Finished;
            return HumanoidMatchEvaluation.Begin(matches, timeScale, 180f);
        }

        public static string Progress() => file == null ? "Not started." : $"{file.matches.FindAll(m => m.whiteGoals + m.redGoals >= 0 && m.frames.Count > 0).Count} matches sampled, {(sampler != null && sampler.current != null ? "one in progress" : "idle")}; " + HumanoidMatchEvaluation.Progress();

        public static string Save(string relativePath, string models)
        {
            if (file == null) return "Nothing recorded.";
            file.models = models;
            string path = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", relativePath));
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            File.WriteAllText(path, JsonUtility.ToJson(file));
            return $"Wrote {path}: {file.matches.Count} matches.";
        }
    }
}
