using System;
using System.Collections.Generic;
using System.IO;
using FootballArena.Motor;
using UnityEngine;

namespace FootballArena.EditorTools
{
    [Serializable]
    public class ApproachDrillReport
    {
        public string label;
        public int seed, starts;
        public float timeScale, cap;
        public float kickedRate, touchedRate, circlingRate, timedOutRate, fallsPerStart, meanKickScore;
        public float touchesPerStart, touchesMovedShare;
        /// <summary>By foot (HumanoidPlayer.Feet): kicks made with the left foot and how many of them touched the ball, with the mean score of the touched ones for each foot (0 when none); run_drill_feet.sh compares the feet.</summary>
        public int leftKicks, leftTouched, rightKicks, rightTouched;
        public float meanLeftKickScore, meanRightKickScore;
        public string feet;
        /// <summary>Pass drill: starts where the brain chose a pass, how many of those kicks touched the ball, and how many brought the ball within 1.5 m (and 3 m) of the standing teammate.</summary>
        public int passesPlanned, passesTouched, passesWithin1p5, passesWithin3;
        /// <summary>Of those, the passes that were wall passes (pass drill with blockLane, noShotOwnHalf and wallPasses on), and how many of them brought the ball within 1.5 m (and 3 m) of the teammate.</summary>
        public int wallsPlanned, wallsWithin1p5, wallsWithin3;
        /// <summary>Seconds to the kick launch with the time cap counted for starts that never kicked (failures stay in).</summary>
        public float meanTimeToKick, medianTimeToKick;
        public List<DrillResult> results = new List<DrillResult>();
        public string utc, unity;
    }

    /// <summary>
    /// The approach drill's controller (see ApproachDrillRunner). In Play mode with the HumanoidMatch scene:
    ///   Begin(20, 8, 1)    starts 5 zones x 20 seeded starts at time scale 8
    ///   Progress()         starts done so far
    ///   Report("label")    writes experiments/humanoid_match/drill_&lt;label&gt;.json (every start and the summary)
    /// </summary>
    public static class ApproachDrill
    {
        static ApproachDrillRunner runner;
        static float timeScale, cap;
        static int seed;

        public static string Begin(int perZone = 20, float scale = 8f, int startSeed = 1)
        {
            if (!Application.isPlaying) return "Enter Play mode with the HumanoidMatch scene first.";
            var match = UnityEngine.Object.FindAnyObjectByType<HumanoidMatch>();
            if (match == null) return "No HumanoidMatch in the open scene.";
            if (runner == null)
            {
                runner = UnityEngine.Object.FindAnyObjectByType<ApproachDrillRunner>();
                if (runner == null) runner = new GameObject("ApproachDrillRunner").AddComponent<ApproachDrillRunner>();
            }
            seed = startSeed; timeScale = scale; cap = runner.cap;
            Time.timeScale = scale;
            runner.Begin(match, ApproachDrillRunner.MakeStarts(perZone, startSeed));
            return $"Drill: {runner.starts.Count} starts, seed {startSeed}, time scale {scale}.";
        }

        /// <summary>The pass drill (blockLane: an opponent standing on the direct lane, for the wall-pass drill): count seeded starts with the ball in the own half and a standing teammate ahead; the brain chooses pass or shot, and for passes the report gives how close the ball came to the teammate.</summary>
        public static string BeginPass(int count = 200, float scale = 8f, int startSeed = 1, bool blockLane = false)
        {
            if (!Application.isPlaying) return "Enter Play mode with the HumanoidMatch scene first.";
            var match = UnityEngine.Object.FindAnyObjectByType<HumanoidMatch>();
            if (match == null) return "No HumanoidMatch in the open scene.";
            if (runner == null)
            {
                runner = UnityEngine.Object.FindAnyObjectByType<ApproachDrillRunner>();
                if (runner == null) runner = new GameObject("ApproachDrillRunner").AddComponent<ApproachDrillRunner>();
            }
            seed = startSeed; timeScale = scale; cap = runner.cap;
            Time.timeScale = scale;
            runner.Begin(match, ApproachDrillRunner.MakePassStarts(count, startSeed, blockLane));
            return $"{(blockLane ? "Wall-pass drill (an opponent on the direct lane)" : "Pass drill")}: {runner.starts.Count} starts, seed {startSeed}, time scale {scale}.";
        }

        public static string Progress() => runner == null ? "Not started." : $"{runner.Done}/{runner.starts.Count} starts" + (runner.Finished ? " (finished)" : "");

        public static string Report(string label)
        {
            if (runner == null || runner.results.Count == 0) return "No finished starts yet: " + Progress();
            var r = new ApproachDrillReport { label = label, seed = seed, starts = runner.results.Count, timeScale = timeScale, cap = cap, utc = DateTime.UtcNow.ToString("o"), unity = Application.unityVersion };
            r.results.AddRange(runner.results);
            int kicked = 0, touched = 0, circling = 0, timedOut = 0, falls = 0;
            float scoreSum = 0f, leftScoreSum = 0f, rightScoreSum = 0f; int touchSum = 0, touchMoved = 0;
            var times = new List<float>();
            r.feet = HumanoidPlayer.Feet.ToString();
            foreach (DrillResult d in r.results)
            {
                if (d.kicked) kicked++;
                if (d.touched) { touched++; scoreSum += d.kickScore; }
                if (d.kicked && d.left) { r.leftKicks++; if (d.touched) { r.leftTouched++; leftScoreSum += d.kickScore; } }
                else if (d.kicked) { r.rightKicks++; if (d.touched) { r.rightTouched++; rightScoreSum += d.kickScore; } }
                if (d.circling) circling++;
                if (d.timedOut) timedOut++;
                falls += d.falls;
                touchSum += d.touches; touchMoved += d.touchesMoved;
                times.Add(d.kicked ? d.kickAt : cap);
            }
            foreach (DrillResult d in r.results)
                if (d.passPlanned)
                {
                    r.passesPlanned++;
                    if (d.touched) r.passesTouched++;
                    if (d.passClosest >= 0f && d.passClosest <= 1.5f) r.passesWithin1p5++;
                    if (d.passClosest >= 0f && d.passClosest <= 3f) r.passesWithin3++;
                    if (d.wallPlanned)
                    {
                        r.wallsPlanned++;
                        if (d.passClosest >= 0f && d.passClosest <= 1.5f) r.wallsWithin1p5++;
                        if (d.passClosest >= 0f && d.passClosest <= 3f) r.wallsWithin3++;
                    }
                }
            int n = r.results.Count;
            times.Sort();
            r.kickedRate = kicked / (float)n; r.touchedRate = kicked > 0 ? touched / (float)kicked : 0f;
            r.circlingRate = circling / (float)n; r.timedOutRate = timedOut / (float)n;
            r.touchesPerStart = touchSum / (float)n; r.touchesMovedShare = touchSum > 0 ? touchMoved / (float)touchSum : 0f;
            r.fallsPerStart = falls / (float)n; r.meanKickScore = touched > 0 ? scoreSum / touched : 0f;
            r.meanLeftKickScore = r.leftTouched > 0 ? leftScoreSum / r.leftTouched : 0f;
            r.meanRightKickScore = r.rightTouched > 0 ? rightScoreSum / r.rightTouched : 0f;
            float sum = 0f; foreach (float t in times) sum += t;
            r.meanTimeToKick = sum / n; r.medianTimeToKick = times[n / 2];
            string dir = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "experiments", "humanoid_match"));
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, "drill_" + label + ".json");
            File.WriteAllText(path, JsonUtility.ToJson(r, true));
            if (r.passesPlanned > 0)
                return $"{n} starts: {r.passesPlanned} passes chosen, touched {r.passesTouched}, ball within 1.5 m of the teammate {r.passesWithin1p5}, within 3 m {r.passesWithin3}; wall passes {r.wallsPlanned}: within 1.5 m {r.wallsWithin1p5}, within 3 m {r.wallsWithin3}; falls {r.fallsPerStart:0.00}/start. Wrote {path}";
            return $"{n} starts: kicked {r.kickedRate:P0}, touched {r.touchedRate:P0} of kicks, circling {r.circlingRate:P0}, timed out {r.timedOutRate:P0}, " +
                   $"time to kick mean {r.meanTimeToKick:0.0} s / median {r.medianTimeToKick:0.0} s (cap {cap:0} s), falls {r.fallsPerStart:0.00}/start, touches {r.touchesPerStart:0.00}/start (moved the ball {r.touchesMovedShare:P0}), kick score {r.meanKickScore:0.00}, feet {r.feet}: left {r.leftTouched}/{r.leftKicks} touched (score {r.meanLeftKickScore:0.00}), right {r.rightTouched}/{r.rightKicks} (score {r.meanRightKickScore:0.00}). Wrote {path}";
        }
    }
}
