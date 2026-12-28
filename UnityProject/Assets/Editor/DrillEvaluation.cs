using System;
using System.Globalization;
using System.IO;
using Unity.InferenceEngine;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEngine;

namespace FootballArena.EditorTools
{
    [Serializable]
    public class DrillEvaluationReport
    {
        public string stage;
        public string runId;
        public string model;
        public int episodes;
        public int successes;
        public float successRate;              // within the whole episode
        public float successRateWithinGateTime; // what the gate is judged on
        public float gateSeconds;
        public float episodeSeconds;
        public float meanSecondsToSuccess;
        public float gate;
        public bool passed;
        public int arenas;
        public int firstSeed;
        public int lastSeed;
        public float timeScale;
        public string utc;
        public string unity;
        public string rule;
    }

    /// <summary>
    /// Curriculum gate checks (docs/CURRICULUM.md). In Play mode with the Training scene and no trainer:
    ///   Begin(drill, "Assets/Models/x.onnx")  loads the model into every player, runs the drill on held-out seeds
    ///   Report(...)                            writes experiments/&lt;stage&gt;/&lt;runId&gt;_eval.json once enough episodes ran
    /// </summary>
    public static class DrillEvaluation
    {
        public static float GateFor(DrillKind drill) => drill == DrillKind.Approach ? 0.8f : drill == DrillKind.Shoot ? 0.6f : 0f;
        public static float GateSecondsFor(DrillKind drill) => drill == DrillKind.Approach ? DrillController.ApproachGateSeconds : DrillController.ShootGateSeconds;

        static string RuleFor(DrillKind drill) => drill == DrillKind.Approach
            ? "Reach the ball within 10 s (episodes last 30 s), on held-out starts. Gate: at least 80% of episodes."
            : "Score into the open goal within 15 s, on held-out starts. Gate: at least 60% of episodes.";

        public static string Begin(int drill, string modelPath, float timeScale = 20f)
        {
            if (!Application.isPlaying) return "Enter Play mode with the Training scene first.";
            var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(modelPath);
            if (model == null) return "No model at " + modelPath;

            foreach (var controller in UnityEngine.Object.FindObjectsByType<DrillController>()) controller.drill = (DrillKind)drill;
            int agents = 0;
            foreach (var agent in UnityEngine.Object.FindObjectsByType<SoccerAgent>(FindObjectsInactive.Include))
            {
                var behavior = agent.GetComponent<BehaviorParameters>();
                behavior.Model = model;
                behavior.BehaviorType = BehaviorType.InferenceOnly;   // never fall back to the keyboard
                agent.SetModel(behavior.BehaviorName, model, InferenceDevice.Default);
                agents++;
            }
            Time.timeScale = timeScale;
            DrillController.BeginEvaluation();
            return "Evaluating " + (DrillKind)drill + " with " + modelPath + " on " + agents + " players at time scale " + timeScale + ".";
        }

        public static string Progress() =>
            DrillResults.Episodes + " episodes, " + DrillResults.Successes + " successes (" + (DrillResults.SuccessRate * 100f).ToString("0.0", CultureInfo.InvariantCulture) + "%)";

        /// <summary>Write the result; returns the summary. Call once at least minEpisodes have finished.</summary>
        public static string Report(int drill, string runId, string modelPath, int minEpisodes = 200)
        {
            if (DrillResults.Episodes < minEpisodes) return "Not enough episodes yet: " + Progress();
            var kind = (DrillKind)drill;
            int first = int.MaxValue, last = int.MinValue;
            foreach (int s in DrillResults.SeedsPlayed) { first = Math.Min(first, s); last = Math.Max(last, s); }
            var report = new DrillEvaluationReport
            {
                stage = kind == DrillKind.Approach ? "stage1_approach" : "stage2_shoot",
                runId = runId,
                model = modelPath,
                episodes = DrillResults.Episodes,
                successes = DrillResults.Successes,
                successRate = DrillResults.SuccessRate,
                successRateWithinGateTime = DrillResults.SuccessRateWithin(GateSecondsFor(kind)),
                gateSeconds = GateSecondsFor(kind),
                episodeSeconds = kind == DrillKind.Approach ? DrillController.ApproachSeconds : DrillController.ShootSeconds,
                meanSecondsToSuccess = DrillResults.MeanSecondsToSuccess,
                gate = GateFor(kind),
                passed = DrillResults.SuccessRateWithin(GateSecondsFor(kind)) >= GateFor(kind),
                arenas = UnityEngine.Object.FindObjectsByType<DrillController>().Length,
                firstSeed = first,
                lastSeed = last,
                timeScale = Time.timeScale,
                utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
                unity = Application.unityVersion,
                rule = RuleFor(kind),
            };
            string dir = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "experiments", report.stage));
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, runId + "_eval.json");
            File.WriteAllText(path, JsonUtility.ToJson(report, true));
            return (report.passed ? "PASSED" : "NOT PASSED") + ": " + (report.successRateWithinGateTime * 100f).ToString("0.0", CultureInfo.InvariantCulture) + "% within " + report.gateSeconds + " s; " + Progress() + " within the episode, gate " + (report.gate * 100f).ToString("0", CultureInfo.InvariantCulture)
                + "%, mean time to success " + report.meanSecondsToSuccess.ToString("0.00", CultureInfo.InvariantCulture) + " s. Saved " + path;
        }
    }
}
