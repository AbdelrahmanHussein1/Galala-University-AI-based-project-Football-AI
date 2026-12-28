using System;
using System.Collections.Generic;
using System.IO;
using FootballArena.EditorTools;
using FootballArena.Motor;
using UnityEngine;
using Unity.MLAgents.Policies;

namespace FootballArena
{
    // A separate player per block bounds memory use. No switches means ordinary demo behavior.
    public class ArenaBatch : MonoBehaviour
    {
        /// <summary>The models the match scene plays (Assets/Models, without .onnx).</summary>
        public const string WalkModel = "motor_steer_forever_r0035", KickModel = "motor_kick_forever_r0065";
        public static int Seed { get; private set; }
        // Keep the trained kickoff and receiver geometry unchanged. Vary only the
        // defending pair at the opening whistle, identically in each arm.
        public static float StartOffset(int seed) =>
            (float)(new System.Random(seed).NextDouble() * .8 - .4);

        public static bool Running { get; private set; }
        HumanoidMatch match;
        readonly List<HumanoidMatchStats> results = new List<HumanoidMatchStats>();
        string label, settings, prefix, control;
        int limit;
        float nextCheck;
        ArenaReplaySampler sampler;
        public static void Configure(HumanoidMatch match)
        {
            var args=Environment.GetCommandLineArgs();
            int i=Array.IndexOf(args,"-arena");
            if (i<0)
            {
                int demo=Array.IndexOf(args,"-arenaDemo");
                if (demo>=0 && demo+1<args.Length) ArenaOptions.Apply(match,args[demo+1]);
                return;
            }
            Running=true;
            Seed=int.Parse(args[i+5]);
            var run=match.gameObject.AddComponent<ArenaBatch>();
            run.match=match;
            run.prefix=Path.GetFullPath(args[i+1]);
            run.label=Path.GetFileName(run.prefix);
            run.control=run.prefix+".control";
            run.settings=args[i+2];
            run.limit=int.Parse(args[i+3]);
            match.matchSeconds=int.Parse(args[i+4]);
            match.autoRestart=true; match.endAtFullTime=false; match.fullTimeHold=1;
            ArenaOptions.Apply(match,run.settings);
            Application.runInBackground=true;
            Time.timeScale=0;
            if (match.Roster.Count!=4 || run.settings.Contains("v2")) { Application.Quit(2); return; }
            foreach (var bp in UnityEngine.Object.FindObjectsByType<BehaviorParameters>(FindObjectsInactive.Include))
            {
                string expected=bp.name=="Walk"?WalkModel:bp.name=="Kick"?KickModel:null;
                if (expected!=null && (bp.Model==null || bp.Model.name!=expected))
                { Debug.LogError("Unexpected policy for "+bp.name); Application.Quit(3); return; }
            }
            if (Array.IndexOf(args,"-recordArena")>=0)
            {
                run.sampler=match.gameObject.AddComponent<ArenaReplaySampler>();
                run.sampler.match=match;
                var file=run.sampler.file=new ReplayFile {title=run.label,models=run.settings,stride=19,players=4,
                    halfWidth=HumanoidPitch.HalfWidth,halfLength=HumanoidPitch.HalfLength,goalWidth=PitchDimensions.GoalWidth,
                    utc=DateTime.UtcNow.ToString("o")};
                foreach (var p in match.Roster) file.teams.Add(p.Team==Team.Blue?0:1);
            }
            match.MatchFinished+=run.Save;
        }
        void Update()
        {
            if (Time.realtimeSinceStartup<nextCheck) return;
            nextCheck=Time.realtimeSinceStartup+1;
            try
            {
                string action=File.ReadAllText(control);
                if (action=="stop") { Application.Quit(); return; }
                Time.timeScale=action=="go" && (DateTime.UtcNow-File.GetLastWriteTimeUtc(control)).TotalSeconds<30 ? 4 : 0;
                File.WriteAllText(prefix+".progress",$"{results.Count}/{limit} {match.TimeRemaining:F0}");
            }
            catch (IOException) { Time.timeScale=0; }
        }
        void Save(HumanoidMatchStats stats)
        {
            results.Add(stats);
            if (sampler!=null) sampler.Finished(stats);
            File.WriteAllText(prefix+"_"+results.Count+".json",JsonUtility.ToJson(stats));
            if (results.Count<limit) return;
            Time.timeScale=0;
            var report=ArenaReport.Build(results,label,settings,"Assets/Models/"+WalkModel+".onnx",
                "Assets/Models/"+KickModel+".onnx",4,match.matchSeconds);
            if (sampler!=null) File.WriteAllText(prefix+"_replay.json",JsonUtility.ToJson(sampler.file));
            File.WriteAllText(prefix+"_eval.json",JsonUtility.ToJson(report,true));
            Application.Quit();
        }
    }
}
