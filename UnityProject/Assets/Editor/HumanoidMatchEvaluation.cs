using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using FootballArena.Motor;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEngine;

namespace FootballArena.EditorTools
{
    /// <summary>
    /// The football stage's acceptance check (docs/MOTOR_SKILLS.md, step 5). In Play mode with the HumanoidMatch scene:
    ///   Begin(20)          plays 20 matches back to back at time scale 4 (autoRestart)
    ///   Progress()         matches so far
    ///   Report("label")    writes experiments/humanoid_match/&lt;label&gt;_eval.json (every match and the summary)
    /// </summary>
    public static class HumanoidMatchEvaluation
    {
        public const float TouchGate = 0.8f, ScoreGate = 0.6f, GoalGate = 1f, FallGate = 0.5f, StuckGate = 21f;
        const string Rule = "Over the matches: kicks that touch the ball >= 80% of kicks, mean kick score (accuracy x power) >= 0.6, "
                          + ">= 1 goal per match, falls <= 0.5 per player-minute, the ball never left untouched longer than the drop-ball limit (20 s): the match never stalls.";

        static readonly List<HumanoidMatchStats> results = new List<HumanoidMatchStats>();
        static HumanoidMatch match;
        static int target;
        static float scale;

        public static string Begin(int matches = 20, float timeScale = 4f, float matchSeconds = 180f)
        {
            if (!Application.isPlaying) return "Enter Play mode with the HumanoidMatch scene first.";
            match = UnityEngine.Object.FindAnyObjectByType<HumanoidMatch>();
            if (match == null) return "No HumanoidMatch in the open scene.";
            results.Clear();
            KickFlow.Reset();                            // the kick-flow totals count this run only
            target = matches;
            scale = timeScale;
            match.MatchFinished -= OnFinished;
            match.MatchFinished += OnFinished;
            match.autoRestart = true;
            match.endAtFullTime = false;                 // stay in Play mode after the last match (Report)
            match.fullTimeHold = 1f;
            match.matchSeconds = matchSeconds;
            Time.timeScale = timeScale;
            match.NewMatch();
            return $"Evaluating {matches} matches of {matchSeconds} s at time scale {timeScale}.";
        }

        static void OnFinished(HumanoidMatchStats stats)
        {
            results.Add(stats);
            if (ArenaSession.Active != null) ArenaSession.Checkpoint(stats);
            if (results.Count < target) return;
            match.autoRestart = false;
            Time.timeScale = 1f;
        }

        public static string Progress()
        {
            if (match == null) return "Not started.";
            int goals = 0;
            foreach (HumanoidMatchStats s in results) goals += s.whiteGoals + s.redGoals;
            return $"{results.Count}/{target} matches, {goals} goals; current match {match.Stats.match}: {match.TimeRemaining:0} s left, WHITE {match.BlueScore} - {match.OrangeScore} RED";
        }

        public static string ModelOf(string skill)
        {
            foreach (var bp in UnityEngine.Object.FindObjectsByType<BehaviorParameters>(FindObjectsInactive.Include))
                if (bp.gameObject.name == skill && bp.Model != null)
                {
                    // steadyActions plays a run-time copy of the asset (HumanoidMatch.UseMeanActions): no path of its own, the same name
                    string path = AssetDatabase.GetAssetPath(bp.Model);
                    return path.Length > 0 ? path : "Assets/Models/" + bp.Model.name + ".onnx";
                }
            return "";
        }

        public static string Report(string label)
        {
            if (results.Count == 0) return "No finished matches yet: " + Progress();
            var r = ArenaReport.Build(results,label,ArenaSession.Active,ModelOf("Walk"),ModelOf("Kick"),scale,match != null ? match.matchSeconds : 0);
            string dir = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "experiments", "humanoid_match"));
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, label + "_eval.json");
            File.WriteAllText(path, JsonUtility.ToJson(r, true));
            string F(float x) => x.ToString("0.00", CultureInfo.InvariantCulture);
            string Styles(float[] s) => $"{s[0]:0}/{s[1]:0}/{s[2]:0}";
            string styles = r.whiteStyleSeconds[0] + r.whiteStyleSeconds[1] + r.whiteStyleSeconds[2] + r.redStyleSeconds[0] + r.redStyleSeconds[1] + r.redStyleSeconds[2] > 0f
                ? $", style seconds (support/cautious/press) WHITE {Styles(r.whiteStyleSeconds)} RED {Styles(r.redStyleSeconds)}" : "";
            return (r.passed ? "PASSED" : "NOT PASSED") + $": {r.matches} matches, open play {r.openPlayCompleted}/{r.openPlayAttempts}, drops/match {F(r.dropBallsPerMatch)}, goals/match {F(r.goalsPerMatch)} ({(r.goalGate ? "ok" : "low")}), "
                 + $"kicks touched {F(r.kickTouchRate)} of {r.kicks} ({(r.touchGate ? "ok" : "low")}), kick score {F(r.meanKickScore)} ({(r.scoreGate ? "ok" : "low")}), "
                 + $"falls/player-min {F(r.fallsPerPlayerMinute)} ({(r.fallGate ? "ok" : "high")}), drop balls {r.dropBalls}, longest untouched {F(r.longestWithoutTouch)} s ({(r.stuckGate ? "ok" : "stuck")}), "
                 + $"passes {r.passesCompleted}/{r.passes}, shots on target {r.shotsOnTarget}/{r.shots}, kick-offs {r.kickOffs}: passes {r.kickOffPasses}, completed {r.kickOffPassesCompleted} ({F(r.kickOffPassCompletion)}), own goals {r.ownGoals} (kick-off {r.kickOffOwnGoals}), carries {r.carriesTouched}/{r.carries}, wall passes {r.wallPasses}, shots blocked {r.shotsBlocked}, seconds outside {F(r.secondsOutside)}, falls near the edge {r.fallsNearEdge}/{r.falls}, left-foot kicks touched {r.leftFootKicksTouched}/{r.leftFootKicks} (score {F(r.meanLeftKickScore)}){styles}, "
                 + $"kick flow ({r.kickFlowKicks} kicks): speed {F(r.kickFlowMeanSpeed)} m/s, slowest {F(r.kickFlowMinSpeed)}, slow {F(r.kickFlowSlowSeconds)} s, to walking {F(r.kickFlowSecondsToWalk)} s, pose snaps {r.poseSnaps} ({F(r.poseSnapsPerKick)}/kick). Saved {path}";
        }
    }
}
