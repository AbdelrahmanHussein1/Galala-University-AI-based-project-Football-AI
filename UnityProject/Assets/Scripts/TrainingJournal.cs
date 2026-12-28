using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using Unity.MLAgents;
using UnityEngine;

namespace FootballArena
{
    // ------------------------------------------------------------------ records written to disk (JSON)

    [Serializable]
    public class MilestoneRecord
    {
        public string type = "milestone";
        public int order;            // 1 = first milestone of the session
        public string id;            // catalog id, e.g. first_goal
        public string key;           // id plus team, e.g. first_goal_Blue
        public string title;
        public string category;
        public string team;          // "Blue", "Orange" or "" for session-wide milestones
        public string detail;        // what happened, in words
        public long decisions;       // agent decisions so far, both teams (see docs/TRAINING_JOURNAL.md)
        public long decisionsBlue;
        public long decisionsOrange;
        public long academyStep;
        public double realSeconds;   // wall-clock time since the session started
        public double simSeconds;    // simulated time since the session started
        public int match;            // the match it happened in (1-based, counted over all arenas)
        public int arena;
        public string utc;
    }

    [Serializable]
    public class MatchRecord
    {
        public string type = "match";
        public int index;
        public int arena;
        public int seed;
        public string reason;
        public int blue;
        public int orange;
        public string winner;        // "Blue", "Orange" or "Draw"
        public string drill;         // "Match", or the curriculum drill this episode was
        public float seconds;        // simulated match length
        public MatchStats stats;
        public long decisions;
        public double realSeconds;
        public double simSeconds;
    }

    [Serializable]
    public class SnapshotRecord
    {
        public string type = "snapshot";
        public int index;
        public bool final;
        public int matchesTotal;
        public int windowMatches;
        public float[] goalsPerMatch = new float[2];
        public float[] passesPerMatch = new float[2];
        public float[] shotsPerMatch = new float[2];
        public float[] onTargetRate = new float[2];
        public float[] interceptionsPerMatch = new float[2];
        public float[] blocksPerMatch = new float[2];
        public float[] ownGoalsPerMatch = new float[2];
        public float[] winRate = new float[2];
        public float drawRate;
        public float timeLimitRate;
        public float scoreLimitRate;
        public float invalidRate;
        public float drillSuccessRate;   // approach drill: share of episodes where the ball was reached
        public float avgMatchSeconds;
        public float[] rewardPerAgentPerMatch = new float[2];
        public long decisions;
        public long decisionsBlue;
        public long decisionsOrange;
        public long academyStep;
        public double realSeconds;
        public double simSeconds;
        public string utc;
    }

    [Serializable]
    public class JournalTotals
    {
        public int matches;
        public int draws;
        public int[] wins = new int[2];
        public int[] goals = new int[2];
        public int[] ownGoals = new int[2];
        public int[] passes = new int[2];
        public int[] shots = new int[2];
        public int[] onTarget = new int[2];
        public int[] interceptions = new int[2];
        public int[] blocks = new int[2];
        public int[] touches = new int[2];
        public int[] kicks = new int[2];
        public float[] reward = new float[2];
        public long[] decisions = new long[2];
        public int[] endReasons = new int[System.Enum.GetValues(typeof(MatchEndReason)).Length];   // indexed by MatchEndReason
    }

    [Serializable]
    public class SessionHeader
    {
        public int schema = 1;
        public string sessionId;
        public string mode;             // "training" (a trainer is connected) or "practice"
        public bool recording;
        public string startedUtc;
        public string endedUtc;
        public string unityVersion;
        public string mlAgentsPackage = "com.unity.ml-agents 3.0.0 (release_22, patched for Unity 6000.6)";
        public string scene;
        public int arenas;
        public float matchSeconds;
        public int scoreLimit;
        public int decisionPeriod;
        public float fixedDeltaTime;
        public float timeScale;
        public int observationSize = SoccerAgent.ObservationSize;
        public int actionSize = SoccerAgent.ActionSize;
        public string behaviorName = "Football";
        public int snapshotEveryMatches;
        public int milestonesUnlocked;
        public int milestonesTotal;
        public double realSeconds;
        public double simSeconds;
        public long academyStep;
        public JournalTotals totals;
        public MilestoneDefinition[] catalog;
    }

    [Serializable]
    class MilestoneFile
    {
        public MilestoneRecord[] milestones;
    }

    /// <summary>
    /// The training journal: one per scene. Collects football events from every arena, unlocks milestones the
    /// first time something happens, and saves the whole session (milestones, every match, a summary every
    /// <see cref="snapshotEveryMatches"/> matches) under training_logs/. See docs/TRAINING_JOURNAL.md.
    /// </summary>
    [DefaultExecutionOrder(-100)]   // exists before the arenas register in Start
    public class TrainingJournal : MonoBehaviour
    {
        public enum RecordMode { TrainingOnly, Always, Never }

        [Tooltip("When to save to disk. TrainingOnly = only while a trainer (mlagents-learn) is connected.")]
        public RecordMode recordToDisk = RecordMode.TrainingOnly;
        [Tooltip("Empty = training_logs next to the project (Editor) or next to the game (build). Command line: -journal-dir <path>")]
        public string directoryOverride = "";
        [Min(1)] public int snapshotEveryMatches = 25;

        public static TrainingJournal Instance { get; private set; }

        public event Action<MilestoneRecord> MilestoneUnlocked;

        public IReadOnlyList<MilestoneRecord> Milestones => milestones;
        public JournalTotals Totals { get; private set; } = new JournalTotals();
        public string Mode { get; private set; } = "practice";
        public bool Recording { get; private set; }
        public string SessionId { get; private set; }
        public string SessionDirectory { get; private set; }
        public int ArenaCount => arenas.Count;

        static readonly int[] GoalThresholds = { 10, 100, 1000, 10000 };
        static readonly int[] PassThresholds = { 10, 100, 1000, 10000 };
        static readonly int[] MatchThresholds = { 100, 1000, 10000 };

        readonly List<MilestoneRecord> milestones = new List<MilestoneRecord>();
        readonly HashSet<string> unlocked = new HashSet<string>();
        readonly List<BallContactTracker> arenas = new List<BallContactTracker>();
        StreamWriter events;
        bool started;
        double startReal, startSim;
        int snapshotCount;
        SnapshotWindow window = new SnapshotWindow();

        class SnapshotWindow
        {
            public int matches, draws, timeLimit, scoreLimit, invalid, drillSuccess;
            public float seconds;
            public int[] wins = new int[2], goals = new int[2], passes = new int[2], shots = new int[2], onTarget = new int[2];
            public int[] interceptions = new int[2], blocks = new int[2], ownGoals = new int[2];
            public float[] reward = new float[2];
        }

        // ---------------------------------------------------------------- lifetime

        void Awake()
        {
            if (Instance != null && Instance != this)
            {
                Debug.LogWarning("More than one TrainingJournal in the scene; only the first is used.");
                enabled = false;
                return;
            }
            Instance = this;
        }

        void Start()
        {
            EnsureSession();
        }

        void OnDestroy()
        {
            if (Instance != this) return;
            CloseSession();
            Instance = null;
        }

        void OnApplicationQuit()
        {
            CloseSession();
        }

        static bool TrainerConnected => Academy.IsInitialized && Academy.Instance.IsCommunicatorOn;

        /// <summary>Opens the session the first time anything needs it (Start, or the first event).</summary>
        public void EnsureSession()
        {
            if (started) return;
            started = true;
            startReal = Time.realtimeSinceStartupAsDouble;
            startSim = Time.timeAsDouble;
            Mode = TrainerConnected ? "training" : "practice";
            Recording = recordToDisk == RecordMode.Always || (recordToDisk == RecordMode.TrainingOnly && Mode == "training");
            SessionId = DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture) + "_" + Mode;

            if (!Recording) return;
            try
            {
                SessionDirectory = Path.Combine(ResolveRoot(), SessionId);
                Directory.CreateDirectory(SessionDirectory);
                events = new StreamWriter(Path.Combine(SessionDirectory, "events.jsonl"), false) { AutoFlush = true };
                WriteSessionFile(false);
                WriteMilestoneFile();
            }
            catch (Exception e)
            {
                Debug.LogError("Training journal could not open " + SessionDirectory + ": " + e.Message);
                Recording = false;
                events = null;
            }
        }

        string ResolveRoot()
        {
            if (!string.IsNullOrEmpty(directoryOverride)) return directoryOverride;
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
                if (args[i] == "-journal-dir") return args[i + 1];
            // Editor: <repo>/training_logs (Assets/../..). Build: training_logs next to the game.
            string parent = Application.isEditor ? Path.Combine(Application.dataPath, "..", "..") : Path.Combine(Application.dataPath, "..");
            return Path.GetFullPath(Path.Combine(parent, "training_logs"));
        }

        void CloseSession()
        {
            if (!started || events == null) return;
            if (window.matches > 0) WriteSnapshot(true);
            WriteSessionFile(true);
            events.Dispose();
            events = null;
        }

        // ---------------------------------------------------------------- inputs

        /// <summary>Connect an arena. Safe to call twice.</summary>
        public void Register(BallContactTracker tracker)
        {
            if (arenas.Contains(tracker)) return;
            tracker.ArenaIndex = arenas.Count;
            arenas.Add(tracker);
            tracker.Event += e => OnArenaEvent(tracker, e);
            EnsureSession();
        }

        public static void CountDecision(Team team)
        {
            if (Instance != null) Instance.Totals.decisions[(int)team]++;
        }

        /// <summary>milestone = false for shaping (small rewards every step): counted in the totals, never a "first".</summary>
        public static void ReportReward(Team team, float value, string reason, bool milestone = true)
        {
            if (Instance == null || value == 0f) return;
            var j = Instance;
            j.EnsureSession();
            j.Totals.reward[(int)team] += value;
            j.window.reward[(int)team] += value;
            string text = (value > 0 ? "+" : "") + value.ToString("0.00", CultureInfo.InvariantCulture) + " for " + reason;
            if (milestone) j.Unlock(value > 0 ? "first_positive_reward" : "first_penalty", team, text, -1);
        }

        void OnArenaEvent(BallContactTracker arena, ArenaEvent e)
        {
            EnsureSession();
            int a = arena.ArenaIndex;
            int t = (int)e.team;
            switch (e.kind)
            {
                case ArenaEventKind.Touch:
                    Totals.touches[t]++;
                    Unlock("first_touch", e.team, Name(e.player) + " bumped into the ball", a);
                    break;

                case ArenaEventKind.Kick:
                    Totals.touches[t]++;
                    Totals.kicks[t]++;
                    Unlock("first_touch", e.team, Name(e.player) + " kicked the ball", a);
                    Unlock("first_kick", e.team, Name(e.player) + " kicked the ball", a);
                    break;

                case ArenaEventKind.Pass:
                    Totals.passes[t]++;
                    Unlock("first_pass", e.team, Name(e.player) + " to " + Name(e.partner) + ", " + Meters(e.distance), a);
                    if (e.oneTwo) Unlock("first_one_two", e.team, Name(e.partner) + " and " + Name(e.player) + " played a one-two", a);
                    if (e.count >= 3) Unlock("first_passing_move", e.team, e.count + " passes in a row, last " + Name(e.player) + " to " + Name(e.partner), a);
                    CheckThresholds("passes_", Totals.passes[0] + Totals.passes[1], PassThresholds, a);
                    break;

                case ArenaEventKind.Interception:
                    Totals.interceptions[t]++;
                    Unlock("first_interception", e.team, Name(e.player) + " cut out a kick by " + Name(e.partner), a);
                    break;

                case ArenaEventKind.Shot:
                    Totals.shots[t]++;
                    if (e.onTarget) Totals.onTarget[t]++;
                    Unlock("first_shot", e.team, Name(e.player) + " from " + Meters(e.distance) + (e.onTarget ? ", on target" : ", off target"), a);
                    if (e.onTarget) Unlock("first_shot_on_target", e.team, Name(e.player) + " from " + Meters(e.distance), a);
                    break;

                case ArenaEventKind.Block:
                    Totals.blocks[t]++;
                    Unlock("first_block", e.team, Name(e.player) + " stopped a shot by " + Name(e.partner), a);
                    break;

                case ArenaEventKind.Goal:
                    OnGoal(e, a);
                    break;

                case ArenaEventKind.MatchEnded:
                    OnMatchEnded(arena, e, a);
                    break;
            }
        }

        void OnGoal(ArenaEvent e, int a)
        {
            int t = (int)e.team;
            Totals.goals[t]++;
            if (e.ownGoal)
            {
                Team culprit = e.player.team;
                Totals.ownGoals[(int)culprit]++;
                Unlock("first_own_goal", culprit, Name(e.player) + " put it in their own goal", a);
            }
            else
            {
                string who = e.player != null ? Name(e.player) : "Unknown player";
                string from = e.distance > 0f ? " from " + Meters(e.distance) : "";
                string assist = e.assisted ? ", assisted by " + Name(e.partner) : "";
                Unlock("first_goal", e.team, who + " scored" + from + assist, a);
                if (e.assisted) Unlock("first_assisted_goal", e.team, Name(e.partner) + " set up " + who, a);
                if (e.quick) Unlock("first_quick_strike", e.team, who + " scored within " + BallContactTracker.QuickStrikeTime.ToString("0", CultureInfo.InvariantCulture) + " s of kickoff", a);
                if (e.longRange) Unlock("first_long_range_goal", e.team, who + " scored" + from, a);
                if (e.counter) Unlock("first_counter_goal", e.team, who + " scored right after winning the ball", a);
            }
            CheckThresholds("goals_", Totals.goals[0] + Totals.goals[1], GoalThresholds, a);
        }

        void OnMatchEnded(BallContactTracker arena, ArenaEvent e, int a)
        {
            MatchResult r = e.result;
            MatchStats s = e.stats ?? new MatchStats();
            Totals.matches++;
            Totals.endReasons[(int)r.Reason]++;

            string winner = r.Winner.HasValue ? r.Winner.Value.ToString() : "Draw";
            bool realMatch = e.drill == DrillKind.Match;   // a drill episode is not a match: no match milestones
            if (r.Winner.HasValue)
            {
                Team w = r.Winner.Value;
                Totals.wins[(int)w]++;
                window.wins[(int)w]++;
                int conceded = w == Team.Blue ? r.OrangeScore : r.BlueScore;
                string score = r.BlueScore + "-" + r.OrangeScore;
                if (realMatch) Unlock("first_win", w, "Won " + score + " (" + ReasonText(r.Reason) + ")", a);
                if (realMatch && conceded == 0) Unlock("first_clean_sheet_win", w, "Won " + score + " (" + ReasonText(r.Reason) + ")", a);
            }
            else
            {
                Totals.draws++;
                window.draws++;
            }

            float seconds = arena.Manager.matchSeconds - arena.Manager.TimeRemaining;
            window.matches++;
            window.seconds += seconds;
            if (r.Reason == MatchEndReason.TimeLimit) window.timeLimit++;
            else if (r.Reason == MatchEndReason.ScoreLimit) window.scoreLimit++;
            else if (r.Reason == MatchEndReason.InvalidState) window.invalid++;
            else if (r.Reason == MatchEndReason.DrillSuccess) window.drillSuccess++;
            for (int t = 0; t < 2; t++)
            {
                window.goals[t] += s.goals[t];
                window.passes[t] += s.passes[t];
                window.shots[t] += s.shots[t];
                window.onTarget[t] += s.onTarget[t];
                window.interceptions[t] += s.interceptions[t];
                window.blocks[t] += s.blocks[t];
                window.ownGoals[t] += s.ownGoals[t];
            }

            WriteLine(new MatchRecord
            {
                index = Totals.matches,
                arena = a,
                seed = arena.Manager.Seed,
                reason = r.Reason.ToString(),
                blue = r.BlueScore,
                orange = r.OrangeScore,
                winner = winner,
                drill = e.drill.ToString(),
                seconds = seconds,
                stats = s,
                decisions = Decisions,
                realSeconds = RealSeconds,
                simSeconds = SimSeconds,
            });

            CheckThresholds("matches_", Totals.matches, MatchThresholds, a);
            if (window.matches >= snapshotEveryMatches) WriteSnapshot(false);
        }

        // ---------------------------------------------------------------- milestones

        void CheckThresholds(string prefix, int value, int[] thresholds, int arena)
        {
            foreach (int n in thresholds)
                if (value == n) Unlock(prefix + n, null, n.ToString("N0", CultureInfo.InvariantCulture) + " reached", arena);
        }

        void Unlock(string id, Team? team, string detail, int arena)
        {
            string key = MilestoneCatalog.Key(id, team);
            if (!unlocked.Add(key)) return;

            MilestoneDefinition def = MilestoneCatalog.Find(id);
            var record = new MilestoneRecord
            {
                order = milestones.Count + 1,
                id = id,
                key = key,
                title = def.title,
                category = def.category,
                team = team.HasValue ? team.Value.ToString() : "",
                detail = detail,
                decisions = Decisions,
                decisionsBlue = Totals.decisions[0],
                decisionsOrange = Totals.decisions[1],
                academyStep = AcademyStep,
                realSeconds = RealSeconds,
                simSeconds = SimSeconds,
                match = Totals.matches + 1,
                arena = arena,
                utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            };
            milestones.Add(record);
            WriteLine(record);
            WriteMilestoneFile();
            MilestoneUnlocked?.Invoke(record);
        }

        public bool IsUnlocked(string id, Team? team) => unlocked.Contains(MilestoneCatalog.Key(id, team));

        // ---------------------------------------------------------------- files

        public long Decisions => Totals.decisions[0] + Totals.decisions[1];
        long AcademyStep => Academy.IsInitialized ? Academy.Instance.TotalStepCount : 0;
        public double RealSeconds => started ? Time.realtimeSinceStartupAsDouble - startReal : 0;
        double SimSeconds => started ? Time.timeAsDouble - startSim : 0;

        void WriteLine(object record)
        {
            if (events == null) return;
            events.WriteLine(JsonUtility.ToJson(record));
        }

        void WriteSnapshot(bool final)
        {
            var w = window;
            float m = Mathf.Max(1, w.matches);
            var s = new SnapshotRecord
            {
                index = ++snapshotCount,
                final = final,
                matchesTotal = Totals.matches,
                windowMatches = w.matches,
                drawRate = w.draws / m,
                timeLimitRate = w.timeLimit / m,
                scoreLimitRate = w.scoreLimit / m,
                invalidRate = w.invalid / m,
                drillSuccessRate = w.drillSuccess / m,
                avgMatchSeconds = w.seconds / m,
                decisions = Decisions,
                decisionsBlue = Totals.decisions[0],
                decisionsOrange = Totals.decisions[1],
                academyStep = AcademyStep,
                realSeconds = RealSeconds,
                simSeconds = SimSeconds,
                utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            };
            for (int t = 0; t < 2; t++)
            {
                s.goalsPerMatch[t] = w.goals[t] / m;
                s.passesPerMatch[t] = w.passes[t] / m;
                s.shotsPerMatch[t] = w.shots[t] / m;
                s.onTargetRate[t] = w.shots[t] > 0 ? (float)w.onTarget[t] / w.shots[t] : 0f;
                s.interceptionsPerMatch[t] = w.interceptions[t] / m;
                s.blocksPerMatch[t] = w.blocks[t] / m;
                s.ownGoalsPerMatch[t] = w.ownGoals[t] / m;
                s.winRate[t] = w.wins[t] / m;
                s.rewardPerAgentPerMatch[t] = w.reward[t] / (m * 2f);   // two agents per team
            }
            WriteLine(s);
            window = new SnapshotWindow();
            WriteSessionFile(false);
        }

        void WriteMilestoneFile()
        {
            if (SessionDirectory == null || !Recording) return;
            var file = new MilestoneFile { milestones = milestones.ToArray() };
            File.WriteAllText(Path.Combine(SessionDirectory, "milestones.json"), JsonUtility.ToJson(file, true));
        }

        void WriteSessionFile(bool ended)
        {
            if (SessionDirectory == null || !Recording) return;
            MatchManager anyArena = arenas.Count > 0 ? arenas[0].Manager : FindAnyObjectByType<MatchManager>();
            DecisionRequester requester = FindAnyObjectByType<DecisionRequester>();
            var header = new SessionHeader
            {
                sessionId = SessionId,
                mode = Mode,
                recording = Recording,
                startedUtc = DateTime.UtcNow.AddSeconds(-RealSeconds).ToString("o", CultureInfo.InvariantCulture),
                endedUtc = ended ? DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture) : "",
                unityVersion = Application.unityVersion,
                scene = gameObject.scene.name,
                arenas = arenas.Count,
                matchSeconds = anyArena != null ? anyArena.matchSeconds : 0f,
                scoreLimit = anyArena != null ? anyArena.scoreLimit : 0,
                decisionPeriod = requester != null ? requester.DecisionPeriod : 0,
                fixedDeltaTime = Time.fixedDeltaTime,
                timeScale = Time.timeScale,
                snapshotEveryMatches = snapshotEveryMatches,
                milestonesUnlocked = milestones.Count,
                milestonesTotal = MilestoneCatalog.TotalUnlockable,
                realSeconds = RealSeconds,
                simSeconds = SimSeconds,
                academyStep = AcademyStep,
                totals = Totals,
                catalog = MilestoneCatalog.All,
            };
            File.WriteAllText(Path.Combine(SessionDirectory, "session.json"), JsonUtility.ToJson(header, true));
        }

        // ---------------------------------------------------------------- text

        static string Name(PlayerBody p) => p != null ? p.DisplayName : "?";
        static string Meters(float d) => d.ToString("0.0", CultureInfo.InvariantCulture) + " m";

        static string ReasonText(MatchEndReason reason)
        {
            switch (reason)
            {
                case MatchEndReason.ScoreLimit: return "score limit";
                case MatchEndReason.TimeLimit: return "time limit";
                case MatchEndReason.InvalidState: return "invalid state";
                case MatchEndReason.DrillSuccess: return "drill completed";
                default: return "ended";
            }
        }
    }
}
