using System.IO;
using FootballArena.Motor;
using UnityEngine;

namespace FootballArena.EditorTools
{
    /// <summary>
    /// Controller of the isolated left/right kick trial (see KickTrialFeetRunner). In Play mode with the HumanoidMatch scene:
    ///   Begin(30, 4)   runs 30 kicks per condition (A right clip start, B left clip start, C right walk-in, D left walk-in) at time scale 4
    ///   Progress()     where it is
    ///   Report()       writes experiments/humanoid_match/kicktrial_feet.txt, resets Time.timeScale and HumanoidPlayer.Feet
    /// </summary>
    public static class KickTrialFeet
    {
        static KickTrialFeetRunner runner;

        public static string Begin(int perCondition = 30, float scale = 4f, string only = "")
        {
            if (!Application.isPlaying) return "Enter Play mode with the HumanoidMatch scene first.";
            var match = Object.FindAnyObjectByType<HumanoidMatch>();
            if (match == null) return "No HumanoidMatch in the open scene.";
            if (runner == null) runner = Object.FindAnyObjectByType<KickTrialFeetRunner>();
            if (runner == null) runner = new GameObject("KickTrialFeetRunner").AddComponent<KickTrialFeetRunner>();
            Time.timeScale = scale;
            runner.only = only;
            runner.Begin(match, perCondition);
            return $"Kick trial: {perCondition} per condition at time scale {scale}.";
        }

        public static string Progress() => runner == null ? "Not started." : runner.Status;

        public static string Report(string file = "kicktrial_feet.txt")
        {
            if (runner == null || !runner.Finished) return "Not finished: " + Progress();
            Time.timeScale = 1f;
            HumanoidPlayer.Feet = HumanoidPlayer.FootMode.Right;
            string path = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "experiments", "humanoid_match", file));
            File.WriteAllText(path, runner.ReportText);
            return runner.ReportText + "\nWrote " + path;
        }
    }
}
