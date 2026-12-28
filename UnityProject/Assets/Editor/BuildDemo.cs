using UnityEditor;
using UnityEditor.Build.Reporting;

namespace FootballArena.EditorTools
{
    /// <summary>Command-line build of the humanoid match demo: unity build --target StandaloneWindows64 --execute-method FootballArena.EditorTools.BuildDemo.Build</summary>
    public static class BuildDemo
    {
        public static void Build() => BuildTo("Builds/HumanoidMatchDemo/HumanoidMatchDemo.exe");
        public static void BuildSeeded() => BuildTo("Builds/ArenaSeeded/ArenaSeeded.exe");
        public static void BuildArena() => BuildTo("Builds/ArenaCandidate/ArenaCandidate.exe");
        static void BuildTo(string output)
        {
            var opts = new BuildPlayerOptions
            {
                scenes = new[] { "Assets/Scenes/HumanoidMatch.unity" },
                locationPathName = output,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None
            };
            BuildReport r = BuildPipeline.BuildPlayer(opts);
            if (r.summary.result != BuildResult.Succeeded) throw new System.Exception("Build failed: " + r.summary.result);
        }
    }
}
