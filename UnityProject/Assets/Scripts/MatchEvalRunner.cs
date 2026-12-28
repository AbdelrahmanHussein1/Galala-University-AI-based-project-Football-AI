using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using FootballArena.EditorTools;
using FootballArena.Motor;
using Unity.MLAgents;
using Unity.MLAgents.Policies;
using UnityEngine;

namespace FootballArena
{
    /// <summary>The matches one headless player played (one part of an evaluation), with the kick-flow totals ArenaReport reads.</summary>
    [Serializable]
    public class MatchEvalPart
    {
        public bool complete;
        public int seed;
        public float matchSeconds;
        public string settings;
        public int kickFlowKicks, poseSnaps;
        public double sumMeanSpeed, sumMinSpeed, sumSlowSeconds, sumSecondsToWalk;
        public List<HumanoidMatchStats> matches = new List<HumanoidMatchStats>();
    }

    /// <summary>
    /// The official match evaluation without the Editor, for any checkpoint: this component exists only in MatchEvalPlayer
    /// (HeadlessBuild.BuildMatchEval), whose walkers and kickers take their actions from the program that runs it
    /// (experiments/continuous/evaluate_match.py). It plays as HumanoidMatchEvaluation.Begin does in the Editor (matches back to back,
    /// the same settings) and reports with the same ArenaReport.Build.
    ///   -matchEval part.json matches seconds seed                        play, rewriting part.json after every match
    ///   -matchEvalMerge out.json label walk kick timeScale part.json...  one report from the parts, then quit
    ///   -kickOffDrill out.csv trials seed [seconds]                      only kick-offs (KickOffDrill), then quit; with seconds, play on that long
    /// </summary>
    public class MatchEvalRunner : MonoBehaviour
    {
        public HumanoidMatch match;
        MatchEvalPart part;
        string path;
        int target;
        string flags = "";
        bool drill;

        void Awake()
        {
            string[] args = Environment.GetCommandLineArgs();
            int i = Array.IndexOf(args, "-matchEvalMerge");
            if (i >= 0)
            {
                match.enabled = false;
                try { Merge(args, i + 1); Application.Quit(0); }
                catch (Exception error) { Debug.LogError("Match evaluation merge failed: " + error); Application.Quit(4); }
                return;
            }
            i = Array.IndexOf(args, "-kickOffDrill");
            if (i >= 0)
            {
                Official();
                match.matchSeconds = 1e7f;                    // never full time: the drill ends it
                match.startSeed = int.Parse(args[i + 3], CultureInfo.InvariantCulture);
                if (!Flagged(args)) return;
                KickOffDrill run = gameObject.AddComponent<KickOffDrill>();
                run.match = match;
                run.path = Path.GetFullPath(args[i + 1]);
                run.trials = int.Parse(args[i + 2], CultureInfo.InvariantCulture);
                if (args.Length > i + 4 && float.TryParse(args[i + 4], NumberStyles.Float, CultureInfo.InvariantCulture, out float on)) run.runOn = on;
                run.finished = () => Application.Quit(0);
                drill = true;
                return;
            }
            i = Array.IndexOf(args, "-matchEval");
            if (i < 0) return;
            path = Path.GetFullPath(args[i + 1]);
            target = int.Parse(args[i + 2], CultureInfo.InvariantCulture);
            match.matchSeconds = float.Parse(args[i + 3], CultureInfo.InvariantCulture);
            Official();
            part = new MatchEvalPart { seed = int.Parse(args[i + 4], CultureInfo.InvariantCulture), matchSeconds = match.matchSeconds };
            match.startSeed = part.seed;                      // only used with the flag "steady"
            if (!Flagged(args)) { part = null; return; }
            match.MatchFinished += OnFinished;
        }

        /// <summary>The official run-time settings (experiments/humanoid_match/run_kickside_ab.sh); the scene copy has smoothPlay off.</summary>
        void Official()
        {
            match.autoRestart = true; match.endAtFullTime = false; match.fullTimeHold = 1f;
            match.editorStarts = true;                        // no random kick-off team or position jitter, as in the Editor
            HumanoidPlayer.FlowOut = true;
            HumanoidKickAgent.FlowKick = true;
            HumanoidPlayer.TouchKicks = false;
            HumanoidPlayer.Feet = HumanoidPlayer.FootMode.Right;
            match.kickOffPass = true; match.kickOffSide = true;
            Application.runInBackground = true;
            KickFlow.Reset();
        }

        /// <summary>-matchFlags applied; false (and the player quits) when they cannot be read.</summary>
        bool Flagged(string[] args)
        {
            int f = Array.IndexOf(args, "-matchFlags");
            if (f < 0) return true;
            try { flags = args[f + 1]; ApplyFlags(match, flags); return true; }
            catch (Exception error)
            {
                Debug.LogError("Match evaluation: " + error.Message);
                Application.Quit(5);
                return false;
            }
        }

        /// <summary>
        /// The opt-in changes of one run, comma separated: steady, shots=margin, reaim=0|1, passinstead, patience=seconds, nearonly, walkon=0|1,
        /// close=slack/stop, smooth (smoothPlay), soft=speed (softStart), recv[=pace/delay/reach/margin/stop/late] (timedReceive),
        /// kospot=x/z, koaim=z, kospeed=v, koface=degrees (the side kick-off's receiver spot, aim, ball speed and the way the receiver waits),
        /// rest[=metres] and restteam (restApproach), tight[=metres] and tightteam (tightLoop); a team is white or red.
        /// rollkick=max speed and rollkickteam (a kick of a rolling ball, its clip placed where the ball will be; the ball is not touched by code),
        /// What-if measurements (they cheat with the ball, never a game feature): whatif=dead|place:metres|ahead:speed and whatifteam (HumanoidMatch.whatIf),
        /// kickroll=speed and kickrollteam (ScriptedFootballBrain.whatIfKickRoll).
        /// guard=theirs|always and guardteam (the player who is not the attacker waits in front of its own goal, ScriptedFootballBrain.guard).
        /// Before the match's Start. An empty string changes nothing.
        /// </summary>
        public static void ApplyFlags(HumanoidMatch match, string list)
        {
            float Number(string s) => float.Parse(s, CultureInfo.InvariantCulture);
            foreach (string flag in list.Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries))
            {
                string[] kv = flag.Split('=');
                switch (kv[0])
                {
                    case "steady": match.steadyActions = true; break;
                    case "smooth": match.smoothPlay = true; break;
                    case "soft": match.softStart = Number(kv[1]); break;
                    case "recv":
                        match.timedReceive = true;
                        if (kv.Length < 2) break;
                        string[] values = kv[1].Split('/');
                        ScriptedFootballBrain.ReceiveModel model = match.Brain.receiveModel;
                        model.pace = Number(values[0]);
                        if (values.Length > 1) model.delay = Number(values[1]);
                        if (values.Length > 2) model.reach = Number(values[2]);
                        if (values.Length > 3) model.margin = Number(values[3]);
                        if (values.Length > 4) model.stop = Number(values[4]);
                        if (values.Length > 5) model.late = Number(values[5]);
                        match.Brain.receiveModel = model;
                        break;
                    case "recvteam": match.Brain.timedReceiveTeam = Named(kv); break;
                    case "rest":
                        match.Brain.restApproach = true;
                        if (kv.Length > 1) match.Brain.restBack = Number(kv[1]);
                        break;
                    case "restteam": match.Brain.restApproachTeam = Named(kv); break;
                    case "tight":
                        match.Brain.tightLoop = true;
                        if (kv.Length > 1) match.Brain.tightBack = Number(kv[1]);
                        break;
                    case "tightteam": match.Brain.tightLoopTeam = Named(kv); break;
                    case "guard":
                        string guarded = kv.Length > 1 ? kv[1] : "";
                        match.Brain.guard = guarded == "theirs" ? ScriptedFootballBrain.GuardMode.Theirs : guarded == "always" ? ScriptedFootballBrain.GuardMode.Always
                                            : throw new ArgumentException("guard is theirs or always, not " + flag);
                        break;
                    case "guardteam": match.Brain.guardTeam = Named(kv); break;
                    case "split": SplitTeams(match); break;
                    case "rollkick": match.Brain.rollKick = Number(kv[1]); break;
                    case "rollkickteam": match.Brain.rollKickTeam = Named(kv); break;
                    case "rollreaim": match.Brain.rollReaim = kv.Length < 2 || kv[1] != "0"; break;
                    // what-if measurements: they cheat with the ball (experiments/continuous/close_control.md), never a game feature
                    case "whatif":
                        string[] what = kv[1].Split(':');
                        match.whatIf = what[0] == "dead" ? HumanoidMatch.WhatIf.Dead : what[0] == "place" ? HumanoidMatch.WhatIf.Place
                                       : what[0] == "ahead" ? HumanoidMatch.WhatIf.Ahead : throw new ArgumentException("whatif is dead, place:m or ahead:v, not " + kv[1]);
                        if (match.whatIf != HumanoidMatch.WhatIf.Dead) match.whatIfValue = Number(what[1]);
                        break;
                    case "whatifteam": match.whatIfTeam = Named(kv); break;
                    case "kickroll": match.Brain.whatIfKickRoll = Number(kv[1]); break;
                    case "kickrollteam": match.Brain.whatIfKickRollTeam = Named(kv); break;
                    case "kospot":
                        string[] spot = kv[1].Split('/');
                        match.kickOffSideX = Number(spot[0]);
                        match.kickOffSideZ = Number(spot[1]);
                        break;
                    case "koaim": match.kickOffAimZ = Number(kv[1]); break;
                    case "kospeed": match.kickOffSpeed = Number(kv[1]); break;
                    case "koface": match.kickOffFace = Number(kv[1]); break;
                    case "shots": match.shotsInsideGoal = true; match.Brain.shotMargin = Number(kv[1]); break;
                    case "reaim": match.Brain.shotReaim = kv[1] != "0"; break;
                    case "passinstead": match.Brain.shotPassInstead = true; break;
                    case "patience": match.Brain.shotPatience = Number(kv[1]); break;
                    case "nearonly": match.Brain.shotNearOnly = true; break;
                    case "walkon": match.Brain.shotWalkOn = kv.Length < 2 || kv[1] != "0"; break;
                    case "close":
                        match.closeReceive = true;
                        string[] two = kv[1].Split('/');
                        match.Brain.closeSlack = Number(two[0]);
                        match.Brain.closeStop = Number(two[1]);
                        break;
                    default: throw new ArgumentException("unknown match flag " + flag);
                }
            }
            if (match.Brain.rollKick > 0f)                     // after the loop: rollkickteam may come before or after rollkick
                foreach (HumanoidPlayer p in match.players)
                {
                    p.rollKickMax = match.Brain.RollKickFor(p.team);
                    p.rollReaim = match.Brain.rollReaim && p.rollKickMax > 0f;
                }
        }

        /// <summary>The team a flag like recvteam=red names.</summary>
        static Team Named(string[] kv) => kv[1] == "white" ? Team.Blue : kv[1] == "red" ? Team.Orange
                                          : throw new ArgumentException(kv[0] + " is white or red, not " + kv[1]);

        /// <summary>The red team's walkers and kickers ask as team 1 (behaviour "...?team=1"), so that the program that serves the policies can
        /// give them another checkpoint than the white team's (match_arms.py --red-walker, --red-kicker).</summary>
        static void SplitTeams(HumanoidMatch match)
        {
            foreach (HumanoidPlayer p in match.players)
            {
                if (p.team != Team.Orange) continue;
                foreach (Component agent in new Component[] { p.walker, p.kicker })
                {
                    var policy = agent.GetComponent<BehaviorParameters>();
                    policy.TeamId = 1;
                    policy.BehaviorName = policy.BehaviorName;       // a policy already made is made again, under the new name
                }
            }
        }

        void Start()
        {
            // without the program that serves the policies the agents would play on the scene's own models: never report that as the checkpoint
            if ((part != null || drill) && !Academy.Instance.IsCommunicatorOn)
            {
                Debug.LogError("Match evaluation: no trainer connection");
                match.MatchFinished -= OnFinished;
                Application.Quit(3);
            }
        }

        void OnFinished(HumanoidMatchStats stats)
        {
            if (part.matches.Count >= target) return;
            stats.scenarioSeed = part.seed;
            part.matches.Add(stats);
            if (part.matches.Count >= target)
            {
                match.autoRestart = false;
                part.complete = true;
            }
            var brain = match.Brain;
            part.settings = $"smoothPlay {match.smoothPlay} brain {brain.dynamicSupport}/{brain.breakOrbit}/{brain.shortPass}/{brain.meetPass}/{brain.receiving}/{brain.interceptPass}/{brain.precisePass} "
                          + $"kickOffPass {match.kickOffPass} kickOffSide {match.kickOffSide} FlowOut {HumanoidPlayer.FlowOut} FlowKick {HumanoidKickAgent.FlowKick} TouchKicks {HumanoidPlayer.TouchKicks} Feet {HumanoidPlayer.Feet}"
                          + (flags.Length > 0 ? " flags " + flags : "");
            part.kickFlowKicks = KickFlow.Kicks; part.poseSnaps = KickFlow.PoseSnaps;
            part.sumMeanSpeed = KickFlow.SumMeanSpeed; part.sumMinSpeed = KickFlow.SumMinSpeed;
            part.sumSlowSeconds = KickFlow.SumSlowSeconds; part.sumSecondsToWalk = KickFlow.SumSecondsToWalk;
            Write(path, JsonUtility.ToJson(part));
        }

        static void Merge(string[] args, int i)
        {
            string output = Path.GetFullPath(args[i]), label = args[i + 1], walk = args[i + 2], kick = args[i + 3];
            float scale = float.Parse(args[i + 4], CultureInfo.InvariantCulture), seconds = 0f;
            var results = new List<HumanoidMatchStats>();
            KickFlow.Reset();
            for (int p = i + 5; p < args.Length && !args[p].StartsWith("-"); p++)
            {
                var part = JsonUtility.FromJson<MatchEvalPart>(File.ReadAllText(args[p]));
                if (!part.complete) throw new Exception("Unfinished part " + args[p]);
                seconds = part.matchSeconds;
                foreach (HumanoidMatchStats s in part.matches) { s.match = results.Count + 1; results.Add(s); }
                KickFlow.Kicks += part.kickFlowKicks; KickFlow.PoseSnaps += part.poseSnaps;
                KickFlow.SumMeanSpeed += part.sumMeanSpeed; KickFlow.SumMinSpeed += part.sumMinSpeed;
                KickFlow.SumSlowSeconds += part.sumSlowSeconds; KickFlow.SumSecondsToWalk += part.sumSecondsToWalk;
            }
            if (results.Count == 0) throw new Exception("No matches to report");
            Write(output, JsonUtility.ToJson(ArenaReport.Build(results, label, "", walk, kick, scale, seconds), true));
        }

        /// <summary>Whole or not at all: the program reading it may look at any moment.</summary>
        static void Write(string file, string text)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(file));
            File.WriteAllText(file + ".tmp", text);
            if (File.Exists(file)) File.Delete(file);
            File.Move(file + ".tmp", file);
        }
    }
}
