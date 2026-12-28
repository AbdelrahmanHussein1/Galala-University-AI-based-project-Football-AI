using System;
using System.Collections.Generic;
using Unity.InferenceEngine;
using Unity.MLAgents;
using Unity.MLAgents.Policies;
using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>One team's share of a match's counts (HumanoidMatchStats.white, red): to judge something one team has and the other has not by
    /// how each did. goals: scored or put in by the other side. ownGoals: goals it put into its own goal (its own last touch).
    /// kickOffOwnGoals: goals it conceded off its own kick-off before the other team touched the ball. The rest as the totals.</summary>
    [Serializable]
    public class TeamStats
    {
        public int goals, ownGoals, kickOffOwnGoals;
        public int kickOffPasses, kickOffPassesCompleted, passes, passesCompleted;
        public int kicks, kicksTouched, shots, shotsOnTarget, carries, falls;
        public float kickScoreSum, playerMinutes;
        // first touches: a body touch that completes a pass, or the team's first after the other's or after a restart. Counted once 8 s have
        // passed or play has stopped (not those a kick-off or full time cut short). Of them: firstTouchKicks: the team kicked the ball within
        // those 8 s; firstTouchKept: the next touch was its own; firstTouchOnFor / OnAgainst: it had / conceded a shot on target or a goal within 20 s.
        public int firstTouches, firstTouchKicks, firstTouchKept, firstTouchOnFor, firstTouchOnAgainst;
        // the same first touches followed longer, each counted once 15 s have passed or play has stopped: firstTouchKicks15: the team
        // kicked the ball within those 15 s.
        public int firstTouches15, firstTouchKicks15;
        // what-if measurements only (HumanoidMatch.whatIf, ScriptedFootballBrain.whatIfKickRoll; all 0 with them off). whatIfs: the ball was
        // given the perfect result; whatIfSpeed: the sum of its horizontal speed one physics step later. whatIfDropped: not given, as someone
        // else touched the ball, a kick started or play stopped first. whatIfCut / whatIfCutOwn: the placed roll ended early at a contact of
        // another player / of the first toucher itself. rollingKicks: kicks started on a ball too fast for the game (kickroll);
        // rollingKickSpeed: the sum of its speed before it was stopped, rollingKickAfter: one physics step after.
        public int whatIfs, whatIfDropped, whatIfCut, whatIfCutOwn, rollingKicks;
        public float whatIfSpeed, rollingKickSpeed, rollingKickAfter;
        // to see the price of a way of moving: metres walked while the ball is in play, seconds the two players are within 1.5 m of each
        // other, seconds the brain sends both within 1.5 m of the same point, seconds of circling a still ball (PlayMetrics.circlingSeconds).
        public float walked, together, sameTarget, circling;
    }

    /// <summary>The statistics of one match (HumanoidMatch; HumanoidMatchEvaluation writes them to experiments/humanoid_match/).</summary>
    [Serializable]
    public class HumanoidMatchStats
    {
        public PlayMetrics play = new PlayMetrics();
        public WalkStartStats walkStart = new WalkStartStats();
        public int match;
        public int scenarioSeed;
        public float defenderOffset;
        public float seconds;                       // of playing time
        public int whiteGoals, redGoals;
        public int kicks, kicksTouched, kicksMissed;
        // kicks made with the left foot (HumanoidPlayer.Feet Left or Both; all 0 with Right): how many, how many touched the ball, and the sum of their scores
        public int leftFootKicks, leftFootKicksTouched;
        public float leftKickScoreSum;
        public int softTouches, softTouchesMoved;   // touches that put the ball in a better place (HumanoidPlayer.TouchKicks): not counted as kicks
        public float kickScoreSum, meanKickScore;   // accuracy x power of the kicks that touched the ball
        public int passes, passesTouched, passesCompleted;
        // kick-off pass (HumanoidMatch.kickOffPass; all 0 with it off). kickOffs: kick-offs taken with the rule on. kickOffPasses: kick-off kicks
        // started by the kick-off team (a kick that misses the ball and is asked again counts again). kickOffPassesCompleted: the first touch
        // by anyone other than that kicker, after its kick, is by its teammate (an opponent's, or a ball that left play first, is not).
        public int kickOffs, kickOffPasses, kickOffPassesCompleted;
        // statistics only. passesFollowed: completed passes judged HumanoidMatch.PassKeptSeconds later (not those the match ended on).
        // passesKept: of them, the receiving team kicked the ball before that, scored, or had the player on its feet nearest the ball at that
        // time, and no opponent had touched it, it had not left play and no drop ball had been given.
        public int passesFollowed, passesKept;
        // ScriptedFootballBrain.shotsInsideGoal (both 0 with it off), counted per kick asked: shots re-aimed into the mouth, passes made instead.
        public int shotsReaimed, passesInsteadOfShots;
        // ownGoals: goals the conceding team touched last. kickOffOwnGoals: goals the kick-off team concedes before any opponent has touched
        // the ball since that kick-off. Both counted with kickOffPass and kickOffSide on or off.
        public int ownGoals, kickOffOwnGoals;
        // no shot from the own half (ScriptedFootballBrain.noShotOwnHalf; all 0 with it off). carries: kicks that are not passes, started in the
        // kicker's own half while the rule is on (they are carries, not shots: not in shots), carriesTouched: those that touched the ball.
        // wallPasses: wall-pass kicks the brain asked for (ScriptedFootballBrain.WallPassKicksAsked, counted per think; a kick that misses the
        // ball and is asked again counts again). Wall passes are also in passes (they are passes to the teammate, off the board).
        public int carries, carriesTouched, wallPasses;
        public int shots, shotsTouched, shotsOnTarget;
        // shots blocked: a touch by a player of the defending team while a shot threat is latched (HumanoidMatch: the last toucher's team had the
        // ball moving faster than 2 m/s toward the goal mouth it attacks). Counted with ScriptedFootballBrain.defendShots on or off.
        public int shotsBlocked;
        // leaving the pitch (ScriptedFootballBrain.runOff; counted with it on or off). secondsOutside: the sum over the players, per physics step of
        // the Playing phase, of the step's length for a player whose position is beyond a line (|x| > HalfWidth or |z| > HalfLength).
        // fallsNearEdge: falls (as in falls) whose player's position is within 2 m of the boards (ScriptedFootballBrain.BoardDistance < 2).
        public float secondsOutside;
        public int fallsNearEdge;
        public int touches, outOfPlay, dropBalls;
        public float possessionWhite, possessionRed;   // seconds with that team last to touch the ball
        public float longestWithoutTouch;
        public int falls;
        public float playerMinutes, fallsPerPlayerMinute;
        public List<string> fallActivities = new List<string>();
        public List<int> fallCounts = new List<int>();
        // adaptive tactics (ScriptedFootballBrain.SetAdaptive; empty / 0 with it off). styleLog: "t=30 WHITE Press" for the style a team starts with
        // and at every window change; *StyleSeconds: playing time spent in each TeamStyle (Support, Cautious, Press) by that team.
        public List<string> styleLog = new List<string>();
        public float[] whiteStyleSeconds = new float[3], redStyleSeconds = new float[3];
        public TeamStats white = new TeamStats(), red = new TeamStats();       // white is Team.Blue, red is Team.Orange

        public TeamStats Of(Team team) => team == Team.Blue ? white : red;

        public void AddFall(string activity)
        {
            falls++;
            int i = fallActivities.IndexOf(activity);
            if (i < 0) { fallActivities.Add(activity); fallCounts.Add(1); }
            else fallCounts[i]++;
        }

        public void Finish(int players)
        {
            meanKickScore = kicksTouched > 0 ? kickScoreSum / kicksTouched : 0f;
            playerMinutes = players * seconds / 60f;
            fallsPerPlayerMinute = playerMinutes > 0f ? falls / playerMinutes : 0f;
            white.playerMinutes = red.playerMinutes = playerMinutes * 0.5f;    // the teams are the same size
            white.circling = play.whiteCircling;
            red.circling = play.redCircling;
        }
    }

    public enum MatchPhase { KickOff, Playing, Goal, FullTime }

    /// <summary>
    /// A 2-vs-2 match of physical humanoids (the football stage, docs/MOTOR_SKILLS.md, step 5). A hand-written football
    /// brain (ScriptedFootballBrain) commands both teams every DecisionInterval seconds; each player's learned skills
    /// carry the commands out (HumanoidPlayer: the walker and the kicker).
    ///
    /// The match: MatchSeconds of playing time (the clock stops for kick-offs and goals). A kick-off puts the ball on
    /// the centre spot and both teams in their own half, then counts down KickOffDelay seconds; the other team keeps
    /// RestartDistance away until the ball is touched. A goal (the whole ball over the goal line between the posts)
    /// pauses GoalPause seconds, then the conceding team kicks off. Boards round the pitch (HumanoidMatchBuilder, `boards`)
    /// bounce the ball back into play; the players pass through them (playersHitBoards), and the brain keeps them BoardClearance inside. A ball that still leaves (over the boards) is put
    /// back 1 m inside at rest, and the team that did not touch it last restarts (the other keeps away). A ball nobody
    /// has touched for UntouchedLimit seconds is dropped a little nearer the centre spot (stopped, everyone may play it). A fallen player
    /// stands up only with nobody within 1.5 m. White (Team.Blue) attacks +Z, Red (Team.Orange) -Z.
    /// </summary>
    public partial class HumanoidMatch : MonoBehaviour
    {
        public BallTouch ball;
        [Tooltip("The boards round the pitch (HumanoidMatchBuilder): the ball bounces off them.")]
        public List<Collider> boards = new List<Collider>();
        [Tooltip("Off: players' bodies pass through the boards (only the ball bounces off them). On, the walker (trained in open space) fell on contact: in 8 minutes of play, 36 falls (28 by a board) against 13, with fewer kicks and more drop balls.")]
        public bool playersHitBoards;
        [Tooltip("Low ramps at the foot of the boards (HumanoidMatchBuilder): a ball at rest against a board rolls back out. Only the ball hits them.")]
        public List<Collider> ramps = new List<Collider>();
        [Tooltip("Without AutoRestart: at full time everything stops, the final score shows for FullTimeHold seconds, then the match ends (Play mode stops in the Editor; a built player quits).")]
        public bool endAtFullTime;
        [Tooltip("The goal posts and crossbars (HumanoidMatchBuilder): the ball hits them, the players' bodies pass through them (the walker got stuck on them).")]
        public List<Collider> goalFrame = new List<Collider>();
        [Tooltip("The pitch (HumanoidPitch), metres along Z and along X. The scene's boards, lines and goals are built for these.")]
        public float pitchLength = HumanoidPitch.DefaultLength, pitchWidth = HumanoidPitch.DefaultWidth;
        public List<HumanoidPlayer> players = new List<HumanoidPlayer>();
        public float decisionInterval = 0.2f;
        public float matchSeconds = 180f;
        public float kickOffDelay = 2f;
        public float goalPause = 2f;
        public float untouchedLimit = 20f;               // walking players need 16 s to cross the pitch
        public float dropBallShift = 3f;                 // metres a drop ball moves toward the centre spot
        public float restartTimeout = 10f;               // a restart no one takes is opened to everyone
        [Tooltip("At full time, start the next match after FullTimeHold seconds (the evaluation runs many matches).")]
        public bool autoRestart;
        public float fullTimeHold = 4f;
        /// <summary>Built player: start matches as the Editor does (no random first kick-off team, no position jitter). Set by MatchEvalRunner.</summary>
        [NonSerialized] public bool editorStarts;
        [Tooltip("Off: players' bodies pass through each other (the ball still hits them). The walker never trained with others around: in matches most falls came with another player within 1.3 m.")]
        public bool playersCollide = false;
        [Tooltip("Off: every kick is a shot.")]
        public bool allowPasses = true;
        [Tooltip("Experimental. Enable before Play for wider recovery turns and short passes to available teammates.")]
        public bool smoothPlay;
        [Tooltip("Ball speed of a shot. 10 or less uses the pass clip, the only kick the kicker makes from a walk: the shot clip's run-up starts jogging 1.9 m back, and handed over from a walk the body stood while the clip ran away.")]
        public float shotSpeed = 10f;
        [Tooltip("Kick-off as a pass: the kick-off team's kicker stands beyond the ball facing its own half (back to the goal it attacks) and passes to its teammate, 7 m back in its own half, instead of shooting. Off: the old kick-off (a shot from the centre spot). On by default since the kick-off pass A/B (passes +53 per block, kick score +0.11, gates 6/6 blocks vs 2/6).")]
        public bool kickOffPass = true;
        [Tooltip("Seconds after the whistle during which the kick-off team plays the kick-off pass (until the first touch); after that, normal play.")]
        public float kickOffPassWindow = 6f;
        [Tooltip("With the kick-off pass on: the receiver stands out to one side in its own half (the side alternates per kick-off), the pass is aimed 1.5 m in front of it, never at its body, and after the kick it goes to meet the ball. Off: the receiver on the line from the centre spot to its own goal, where a pass it misses is a shot on that goal. On by default since its A/B (3 pairs of 12 matches): kick-off own goals 45 -> 0, kick-off pass completion 69% in both arms.")]
        public bool kickOffSide = true;
        // ---- match changes with a switch of their own (the Inspector; in the headless evaluation players MatchEvalRunner's -matchFlags) ----
        [Tooltip("Walkers and kickers play their policy's mean action instead of a sample, and every kick-off places the players a few centimetres and degrees off their spots, so that matches still differ. On by default since its test together with shotsInsideGoal and the models r0041 and r0035 (320 matches against 320, experiments/continuous/adopt_check.md): falls 0.193 -> 0.084 per player-minute, own goals 0.203 -> 0.141 per match, goals 2.60 -> 3.39.")]
        public bool steadyActions = true;
        [Tooltip("A shot is released only when its line crosses the goal line inside the mouth (ScriptedFootballBrain.shotsInsideGoal). On by default since the same test: on target per shot or carry 0.35 -> 0.50. With smoothPlay on, many held-back shots become carries, so the on-target rate alone flatters it.")]
        public bool shotsInsideGoal = true;
        [Tooltip("A receiver walks closer onto the ball's path (ScriptedFootballBrain.closeReceive).")]
        public bool closeReceive;
        [Tooltip("A receiver waits until it is time to walk onto the ball's path, and judges its reach with the measured walk and roll (ScriptedFootballBrain.timedReceive). On by default since 320 matches of one team with it against one without: 153 won, 103 lost, kick-off passes 0.56 -> 0.85, own goals 42 -> 23. With both teams using it fewer goals fall (about 3.5 -> 2.7 a match): fewer gifts after lost kick-offs.")]
        public bool timedReceive = true;
        [Tooltip("The side kick-off's geometry, metres from the centre spot: the receiver stands kickOffSideX to the side and kickOffSideZ into its own half, and the pass is aimed at the same x, kickOffAimZ into the half (in front of the receiver, never at it).")]
        public float kickOffSideX = KickOffSideX, kickOffSideZ = KickOffSideZ, kickOffAimZ = KickOffAimZ;
        [Tooltip("Ball speed asked for the side kick-off pass (0: the pass speed for its length), and the degrees its receiver waits turned from up-field toward the middle.")]
        public float kickOffSpeed, kickOffFace;
        [Tooltip("Above 0: a walk from (nearly) standing starts part way into a made start clip, where its hips move this fast (m/s), instead of at full walking pose (HumanoidPlayer.softStart). 0: off.")]
        public float softStart;
        // ---- WHAT-IF MEASUREMENTS, NEVER A GAME FEATURE: these cheat with the ball, to see what a perfect skill would be worth before one is
        // trained (experiments/continuous/close_control.md). Off by default; set only by MatchEvalRunner.ApplyFlags in the evaluation players.
        /// <summary>What the ball is given WhatIfDelay seconds after a counted first touch: Dead stops it where it is; Place rolls it toward the
        /// opponents' goal to stop whatIfValue metres on; Ahead sends it toward that goal at whatIfValue m/s and leaves it to the physics.</summary>
        public enum WhatIf { None, Dead, Place, Ahead }
        [NonSerialized] public WhatIf whatIf;
        [NonSerialized] public float whatIfValue;
        /// <summary>Only the first touches of this team (null: both).</summary>
        [NonSerialized] public Team? whatIfTeam;
        /// <summary>Seconds after the touch; the deceleration of a placed ball (m/s^2); how far inside the lines its resting place is kept.</summary>
        public const float WhatIfDelay = 0.1f, WhatIfRollDecel = 1f, WhatIfPitchMargin = 1f;
        /// <summary>The touch a what-if replaces is over: for this long (the time within which contacts count as one touch), and until the two
        /// are clear of each other, the first toucher's own body does not act on the ball. Without it the walking legs that are still at the ball
        /// kick the perfect result away (drill, 20 kick-offs: 7 in 10 placed rolls ended at once).</summary>
        public const float WhatIfOwnBodySeconds = 0.5f;
        /// <summary>The colliders of a player's body (tests; null: the humanoid's).</summary>
        [NonSerialized] public Func<IFootballPlayer, Collider[]> whatIfBody;
        /// <summary>steadyActions: seeds the start differences (MatchEvalRunner: the part's seed); null: different in every run.</summary>
        [NonSerialized] public int? startSeed;
        public const float StartJitterMetres = 0.03f, StartJitterDegrees = 1.5f;
        /// <summary>A completed pass counts as kept or lost this many seconds later (HumanoidMatchStats.passesKept).</summary>
        public const float PassKeptSeconds = 2f;

        /// <summary>The kick-off pass's receiver stands this far from the centre spot, in its own half.</summary>
        public const float KickOffReceiverDistance = 7f;
        /// <summary>The kicker starts this much beyond its kick spot, inside the walk-in window (HumanoidPlayer.WalkInMin to WalkInMax).</summary>
        public const float KickOffRunUp = 1f;
        /// <summary>kickOffSide: the receiver stands this far to the side of the centre line, and this far into its own half ...</summary>
        public const float KickOffSideX = 5.5f, KickOffSideZ = 4.5f;
        /// <summary>... the pass is aimed at the same x, this far into its own half (in front of the receiver) ...</summary>
        public const float KickOffAimZ = 3f;
        /// <summary>... and after the kick the receiver goes to meet the ball until it or an opponent touches it, at most this many seconds.</summary>
        public const float KickOffReceiveTime = 3f;

        public ScriptedFootballBrain Brain { get; } = new ScriptedFootballBrain();

        /// <summary>
        /// Optional learned tactical controllers (FootballArena.Tactics). A team with a policy is commanded by a TacticalBrain, otherwise by
        /// the scripted Think; a policy that fails or chooses an illegal action falls back to the scripted decision for that tick.
        /// </summary>
        public Tactics.TacticalBrain BlueTactics { get; private set; }
        public Tactics.TacticalBrain OrangeTactics { get; private set; }
        /// <summary>Give the tactical brains the current score and clock (before a Reset, so a goal's reward reaches the open options).</summary>
        void SyncTactics()
        {
            if (BlueTactics != null) { BlueTactics.TimeRemaining = TimeRemaining / matchSeconds; BlueTactics.ScoreDiff = BlueScore - OrangeScore; }
            if (OrangeTactics != null) { OrangeTactics.TimeRemaining = TimeRemaining / matchSeconds; OrangeTactics.ScoreDiff = OrangeScore - BlueScore; }
        }

        public void UseTactics(Team team, Tactics.ITacticalPolicy policy)
        {
            var brain = policy == null ? null : new Tactics.TacticalBrain(policy, Brain);
            if (team == Team.Blue) BlueTactics = brain; else OrangeTactics = brain;
        }
        public IReadOnlyList<IFootballPlayer> Roster => roster;
        public MatchPhase Phase { get; private set; } = MatchPhase.KickOff;
        public float TimeRemaining { get; private set; }
        /// <summary>Seconds until the kick-off whistle (KickOff), or until the restart after a goal (Goal).</summary>
        public float PhaseRemaining => Mathf.Max(0f, phaseEnd - Time.fixedTime);
        public float PhaseElapsed => Time.fixedTime - phaseStart;
        public int BlueScore { get; private set; }
        public int OrangeScore { get; private set; }
        public Team LastScorer { get; private set; }
        /// <summary>The team taking a restart (kick-off or throw-in): the other keeps away until the ball is touched.</summary>
        public Team? RestartTeam { get; private set; }
        public IFootballPlayer LastToucher { get; private set; }
        public HumanoidMatchStats Stats { get; private set; } = new HumanoidMatchStats();
        public int MatchesPlayed { get; private set; }

        /// <summary>Raised at full time with the match's statistics.</summary>
        public event Action<HumanoidMatchStats> MatchFinished;

        public static string TeamName(Team team) => team == Team.Blue ? "WHITE" : "RED";
        public const float RestartDistance = 3.5f;
        /// <summary>A ball faster than this (m/s) heading at the goal mouth of the last toucher's opponents is a shot threat (shotsBlocked).</summary>
        public const float ShotThreatSpeed = 2f;

        readonly List<IFootballPlayer> roster = new List<IFootballPlayer>();
        readonly HashSet<IFootballPlayer> wasDown = new HashSet<IFootballPlayer>();
        float nextThink, phaseStart, phaseEnd, lastTouchTime, restartSince;
        Team kickOffTeam = Team.Blue;
        float kickOffWhistle;                            // when the kick-off turned to play
        bool kickOffUntouched;                           // from the kick-off until the first touch
        IFootballPlayer kickOffKicker;                   // its kick-off pass is on its way (statistics)
        bool kickOffOpponentTouched;                     // an opponent of the kick-off team has touched the ball since the kick-off (statistics)
        float kickOffNextSide = 1f;                      // kickOffSide: the side (x sign) of the next side receiver
        float receiveUntil;                              // kickOffSide: the receive phase ends at this time at the latest
        /// <summary>kickOffSide: where this kick-off's pass is aimed; null for a kick-off without a side receiver.</summary>
        public Vector3? KickOffAim { get; private set; }
        /// <summary>kickOffSide: the player meeting the kick-off pass (from the kick until it or an opponent touches the ball, at most KickOffReceiveTime).</summary>
        public IFootballPlayer KickOffReceiver { get; private set; }
        IFootballPlayer passer;                          // a pass on its way: the next touch by a teammate completes it
        Team? followTeam;                                // a completed pass being followed for passesKept: the receiving team ...
        float followUntil;                               // ... and when it is judged
        System.Random startRandom;                       // steadyActions: the start differences of this match
        Team? shotThreatBy;                              // a shot by this team is on its way (ball > 2 m/s, toward the goal it attacks): a touch by the other team blocks it
        bool started;

        float BallRadius => ball.GetComponent<SphereCollider>().radius * ball.transform.lossyScale.x;
        /// <summary>For the approach drill, which places the ball itself.</summary>
        public float BallRadiusPublic => BallRadius;

        /// <summary>Play with these players instead of the humanoids in `players` (tests). Call before Start.</summary>
        public void UseRoster(IEnumerable<IFootballPlayer> list)
        {
            roster.Clear();
            roster.AddRange(list);
        }

        void Awake()
        {
            HumanoidPitch.Set(pitchLength, pitchWidth);
#if !UNITY_EDITOR
            // the packaged demo: "-timescale 4" plays the match faster and "-continuous" plays match after match (a preview, or a measurement); without them, one match at normal speed
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i + 1 < args.Length; i++)
                if (args[i] == "-timescale" && float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float scale) && scale > 0f)
                    Time.timeScale = scale;
            foreach (string a in args)
                if (a == "-continuous") { autoRestart = true; endAtFullTime = false; }       // match after match (measurements)
            for (int i = 0; i + 1 < args.Length; i++)
                if (args[i] == "-ballinterp" && ball != null && ball.Rb != null) ball.Rb.interpolation = args[i + 1] == "0" ? RigidbodyInterpolation.None : RigidbodyInterpolation.Interpolate;   // diagnosis
#endif
        }

        void Start()
        {
            if (roster.Count == 0) roster.AddRange(players);
            foreach (IFootballPlayer p in roster)
            {
                p.KickEnded += OnKickEnded;
                if (p is HumanoidPlayer human) human.StrikeStarted += StrikeStarted;
                if (p is HumanoidPlayer hp) { hp.MayStandUp = MayStandUp; hp.softStart = softStart; }
            }
            ball.AnyTouch += OnBodyTouch;
            if (!playersCollide) IgnorePlayerCollisions();
            if (!playersHitBoards) IgnoreForPlayers(boards);
            IgnoreForPlayers(ramps);
            IgnoreForPlayers(goalFrame.Count > 0 ? goalFrame : FindGoalFrame());
            if (smoothPlay) Brain.EnableSmoothPlay();
            if (shotsInsideGoal) Brain.shotsInsideGoal = true;
            if (closeReceive) Brain.closeReceive = true;
            if (timedReceive) Brain.timedReceive = true;
            Brain.kickOffSpeed = kickOffSpeed;
            Brain.kickOffFace = kickOffFace;
            started = true;
#if !UNITY_EDITOR
            ArenaBatch.Configure(this);
#endif
            if (steadyActions) UseMeanActions();
            NewMatch();
        }

        /// <summary>
        /// steadyActions in the game: every walker's and kicker's exported model gives its mean action (its deterministic output) instead of its
        /// sample. ML-Agents keeps one model runner per model asset, whichever way it was first asked for, so the players get a copy of the asset.
        /// With a program connected (MatchEvalPlayer2) the actions come from it, and it sends the means itself.
        /// </summary>
        void UseMeanActions()
        {
            if (players.Count == 0 || Academy.Instance.IsCommunicatorOn) return;
            var copies = new Dictionary<ModelAsset, ModelAsset>();
            foreach (HumanoidPlayer p in players)
                foreach (Agent agent in new Agent[] { p.walker, p.kicker })
                {
                    var policy = agent.GetComponent<BehaviorParameters>();
                    if (policy == null || policy.Model == null) continue;
                    if (!copies.TryGetValue(policy.Model, out ModelAsset copy))
                    {
                        copy = Instantiate(policy.Model);
                        copy.name = policy.Model.name;
                        copies.Add(policy.Model, copy);
                    }
                    policy.DeterministicInference = true;          // read when the policy is made: set before the model
                    policy.Model = copy;
                }
        }

        /// <summary>No collisions between different players' bodies (each still collides with the ground and the ball).</summary>
        void IgnorePlayerCollisions()
        {
            for (int i = 0; i < players.Count; i++)
                for (int j = i + 1; j < players.Count; j++)
                    foreach (Collider a in players[i].GetComponentsInChildren<Collider>(true))
                        foreach (Collider b in players[j].GetComponentsInChildren<Collider>(true))
                            Physics.IgnoreCollision(a, b, true);
        }

        /// <summary>Players walk through these colliders; only the ball hits them.</summary>
        void IgnoreForPlayers(List<Collider> colliders)
        {
            foreach (HumanoidPlayer p in players)
                IgnoreCollisions(p.GetComponentsInChildren<Collider>(true), colliders);
        }

        /// <summary>No collisions between any collider of a and any of b (null entries are skipped).</summary>
        public static void IgnoreCollisions(IEnumerable<Collider> a, IEnumerable<Collider> b)
        {
            foreach (Collider x in a)
                foreach (Collider y in b)
                    if (x != null && y != null) Physics.IgnoreCollision(x, y, true);
        }

        /// <summary>Scenes built before goalFrame existed: the posts and crossbars HumanoidMatchBuilder named "Post" and "Crossbar".</summary>
        static List<Collider> FindGoalFrame()
        {
            var found = new List<Collider>();
            foreach (Collider c in FindObjectsByType<Collider>(FindObjectsInactive.Include))
                if (c.gameObject.name == "Post" || c.gameObject.name == "Crossbar") found.Add(c);
            return found;
        }

        bool showAI;
        void OnGUI()
        {
            if (Event.current.type == EventType.KeyDown && Event.current.keyCode == KeyCode.F3) showAI = !showAI;
            if (!showAI) return;
            int y = 95;
            foreach (var p in roster)
            {
                GUI.Box(new Rect(10,y,480,25),Brain.Describe(p));
                y += 26;
            }
        }

        void OnDestroy()
        {
            foreach (IFootballPlayer p in roster)
            {
                p.KickEnded -= OnKickEnded;
                if (p is HumanoidPlayer human) human.StrikeStarted -= StrikeStarted;
            }
            if (ball != null) ball.AnyTouch -= OnBodyTouch;
        }

        /// <summary>Score 0-0, the full clock, statistics from zero; the kick-off alternates between matches.</summary>
        public void NewMatch()
        {
            if (!started) return;
            BlueScore = OrangeScore = 0;
            TimeRemaining = matchSeconds;
            Stats = new HumanoidMatchStats { match = MatchesPlayed + 1 };
            if (ArenaBatch.Running)
            {
                Stats.scenarioSeed = ArenaBatch.Seed + MatchesPlayed;
                Stats.defenderOffset = ArenaBatch.StartOffset(Stats.scenarioSeed);
            }
            Brain.metrics = Stats.play;
            foreach (IFootballPlayer p in roster)
                if (p is HumanoidPlayer hp) { hp.ForgetStart(); hp.StartStats = Stats.walkStart; }
            kickOffNextSide = 1f;
            startRandom = new System.Random(startSeed.HasValue ? unchecked(startSeed.Value * 7919 + MatchesPlayed) : Guid.NewGuid().GetHashCode());
            foreach (Team t in new[] { Team.Blue, Team.Orange })        // adaptive tactics start every match from nothing
            {
                AdaptiveTeam a = Brain.AdaptiveOf(t);
                if (a == null) continue;
                a.Reset();
                LogStyle(t, a);
            }
            Team first = MatchesPlayed % 2 == 0 ? Team.Blue : Team.Orange;
#if !UNITY_EDITOR
            // the packaged demo is deterministic (the same match every launch): start it differently each time. The Editor runs, which the
            // measurements use, are unchanged.
            if (!ArenaBatch.Running && !editorStarts && MatchesPlayed == 0) first = UnityEngine.Random.value < 0.5f ? Team.Blue : Team.Orange;
#endif
            KickOff(first);
        }

        /// <summary>
        /// Where the kick-off kicker stands for a pass to the receiver: on the far side of the ball from the receiver, on the line of the kick,
        /// KickOffRunUp beyond its kick spot (the spot for the pass at that distance: its kick clip's, or 0.6 m behind the ball), facing the
        /// ball. Returns the hips on the ground; yaw is the heading toward the ball.
        /// </summary>
        public static Vector3 KickOffKickerSpot(IFootballPlayer kicker, Vector3 ball, Vector3 receiver, out float yaw, float passSpeed = 0f)
        {
            ball = ScriptedFootballBrain.Flat(ball);
            receiver = ScriptedFootballBrain.Flat(receiver);
            Vector3 d = receiver - ball;
            d = d.sqrMagnitude < 1e-6f ? Vector3.forward : d.normalized;
            float speed = passSpeed > 0f ? passSpeed : ScriptedFootballBrain.PassSpeed(Vector3.Distance(ball, receiver));
            Vector3 spot = ball - d * 0.6f;
            if (kicker is HumanoidPlayer hp && hp.kicker != null)
            {
                MotionClip clip = hp.kicker.ClipFor(speed);
                if (clip != null) spot = HumanoidKickAgent.KickSpot(clip, ball, ScriptedFootballBrain.YawOf(d), HumanoidKickAgent.WalkInStartTime);
            }
            Vector3 back = ScriptedFootballBrain.Flat(spot - ball);
            float length = back.magnitude;
            back = length < 1e-4f ? -d : back / length;
            Vector3 hips = ball + back * (length + KickOffRunUp);
            hips.y = 0f;
            yaw = ScriptedFootballBrain.YawOf(ball - hips);
            return hips;
        }

        /// <summary>Place a player for a kick-off; with steadyActions a little off the spot, so that matches differ without action noise.</summary>
        void PlaceAtKickOff(IFootballPlayer p, Vector3 at, float yaw)
        {
            if (steadyActions)
            {
                startRandom ??= new System.Random(startSeed ?? Guid.NewGuid().GetHashCode());
                float Within(float most) => (float)(startRandom.NextDouble() * 2.0 - 1.0) * most;
                float dx = Within(StartJitterMetres), dz = Within(StartJitterMetres);
                at += new Vector3(dx, 0f, dz);
                yaw += Within(StartJitterDegrees);
            }
            p.Place(at, yaw);
        }

        /// <summary>Ball on the centre spot, both teams in their own half, the kick-off team nearer the ball; the countdown starts.</summary>
        public void KickOff(Team team)
        {
            kickOffTeam = team;
            ball.ResetTo(new Vector3(0f, BallRadius, 0f));
            kickOffUntouched = true;
            kickOffKicker = null;
            kickOffOpponentTouched = false;
            KickOffAim = null;
            shotThreatBy = null;
            // the kick-off pass: the kicker beyond the ball facing its own half, the receiver 7 m back (everyone else placed as below)
            bool pass = kickOffPass;
            float teamSide = team == Team.Blue ? -1f : 1f;
            Vector3 receiverAt = new Vector3(0f, 0f, teamSide * KickOffReceiverDistance), kickerAt = Vector3.zero;
            float kickerYaw = 0f;
            if (pass)
            {
                IFootballPlayer kickOffFirst = null;
                foreach (IFootballPlayer q in roster) if (q.Team == team) { kickOffFirst = q; break; }
                pass = kickOffFirst != null;
                if (pass)
                {
                    Vector3 aimAt = receiverAt;
                    if (kickOffSide)
                    {
                        receiverAt = new Vector3(kickOffNextSide * kickOffSideX, 0f, teamSide * kickOffSideZ);
                        aimAt = new Vector3(receiverAt.x, 0f, teamSide * kickOffAimZ);
                        KickOffAim = aimAt;
                        kickOffNextSide = -kickOffNextSide;
                    }
                    kickerAt = KickOffKickerSpot(kickOffFirst, Vector3.zero, aimAt, out kickerYaw, kickOffSide ? kickOffSpeed : 0f);
                    Stats.kickOffs++;
                }
            }
            int blue = 0, orange = 0;
            foreach (IFootballPlayer p in roster)
            {
                bool isBlue = p.Team == Team.Blue;
                int i = isBlue ? blue++ : orange++;
                float side = isBlue ? -1f : 1f;                                  // own half
                bool first = i == 0;
                float z = side * (first ? (p.Team == team ? 2.5f : 4.5f) : HumanoidPitch.HalfLength * (8f / 12f));
                float x = first ? 0f : (isBlue ? 1f : -1f) * HumanoidPitch.HalfWidth * 0.5f;
#if !UNITY_EDITOR
                if (!ArenaBatch.Running && !editorStarts) x += UnityEngine.Random.Range(-0.4f, 0.4f);                       // the packaged demo only (see NewMatch)
#endif
                if (pass && p.Team == team && first) { PlaceAtKickOff(p, kickerAt, kickerYaw); continue; }
                // the receiver faces the ball; out at the side it faces up-field (kickOffFace: turned toward the middle), ready to walk onto the pass
                if (pass && p.Team == team && i == 1) { PlaceAtKickOff(p, receiverAt, ScriptedFootballBrain.YawOf(KickOffAim.HasValue ? ScriptedFootballBrain.KickOffFacing(team, receiverAt.x, kickOffFace) : -receiverAt)); continue; }
                if (ArenaBatch.Running && p.Team != team && Stats.kickOffs == 1)
                    x += (first ? 1f : -1f) * Stats.defenderOffset;
                if (pass && p.Team != team && first)
                {
                    // the kicker stands nearer the centre than the old kick-off: keep the opponents 2 m from it (and, at 4.5 m, RestartDistance from the ball)
                    Vector3 at = new Vector3(x, 0f, z);
                    while (Vector3.Distance(at, kickerAt) < 2f && Mathf.Abs(at.z) < HumanoidPitch.HalfLength - 2f) at.z += side * 0.5f;
                    z = at.z;
                }
                PlaceAtKickOff(p, new Vector3(x, 0f, z), isBlue ? 0f : 180f);
            }
            wasDown.Clear();
            ResetPlay(); Brain.Reset();
            SyncTactics();
            BlueTactics?.Reset();
            OrangeTactics?.Reset();
            passer = null;
            followTeam = null;
            LastToucher = null;
            firstTouches.Clear();
            StopWhatIf();
            restarted = false;
            RestartTeam = team;
            SetPhase(MatchPhase.KickOff, kickOffDelay);
            lastTouchTime = restartSince = phaseEnd;
        }

        void SetPhase(MatchPhase phase, float seconds)
        {
            Phase = phase;
            phaseStart = Time.fixedTime;
            phaseEnd = Time.fixedTime + seconds;
            nextThink = phaseEnd;
        }

        void FixedUpdate()
        {
            if (!started) return;
            float now = Time.fixedTime;
            WatchFalls();
            switch (Phase)
            {
                case MatchPhase.KickOff:
                    if (now >= phaseEnd) { Phase = MatchPhase.Playing; kickOffWhistle = now; }
                    return;
                case MatchPhase.Goal:
                    if (now < phaseEnd) return;
                    if (TimeRemaining <= 0f) EndMatch(); else KickOff(kickOffTeam);
                    return;
                case MatchPhase.FullTime:
                    if (now < phaseEnd) return;
                    if (autoRestart) NewMatch();
                    else if (endAtFullTime && !ended) { ended = true; EndGame(); }
                    return;
            }

            if (KickOffReceiver != null && now >= receiveUntil) EndReceive();
            if (followTeam.HasValue && now >= followUntil) JudgePass(TeamNearestOnFeet(ball.Position) == followTeam);
            float dt = Time.fixedDeltaTime;
            TimeRemaining = Mathf.Max(0f, TimeRemaining - dt);
            Stats.seconds += dt;
            stationary.Step(ball.Position,dt,Stats.play);
            Brain.stationarySeconds=stationary.Seconds;
            if (LastToucher != null)
            {
                if (LastToucher.Team == Team.Blue) Stats.possessionWhite += dt; else Stats.possessionRed += dt;
            }
            foreach (IFootballPlayer p in roster)
            {
                Vector3 at = p.Position;
                if (Mathf.Abs(at.x) > HumanoidPitch.HalfWidth || Mathf.Abs(at.z) > HumanoidPitch.HalfLength) Stats.secondsOutside += dt;
            }
            TickAdaptive(dt);
            CountMovement(dt);
            TickFirstTouches(now);
            if (CheckBall()) return;
            if (whatIf != WhatIf.None || Brain.whatIfKickRoll > 0f) TickWhatIf(now);
            if (LastToucher != null && ball.Rb.linearVelocity.magnitude > ShotThreatSpeed && OnTarget(ball.Position, ball.Rb.linearVelocity, LastToucher.Team))
                shotThreatBy = LastToucher.Team;
            if (TimeRemaining <= 0f) { EndMatch(); return; }
            if (RestartTeam.HasValue && now - restartSince > restartTimeout) RestartTeam = null;
            if (now - lastTouchTime > untouchedLimit) DropBall();
            if (now < nextThink) return;
            nextThink = now + decisionInterval;
            Vector3 b = ball.Position, v = ball.Rb.linearVelocity;
            Brain.allowPasses = allowPasses;
            Brain.shotSpeed = shotSpeed;
            SyncTactics();
            playEvents.Expire(Stats.play, now);
            bool kickOffMode = InKickOffMode(now);
            ThinkTeam(Team.Blue, BlueTactics, b, v, kickOffMode);
            ThinkTeam(Team.Orange, OrangeTactics, b, v, kickOffMode);
        }

        /// <summary>The kick-off pass is being played: the rule is on, play has started from a kick-off nobody has touched, within kickOffPassWindow of the whistle.</summary>
        bool InKickOffMode(float now) => kickOffPass && Phase == MatchPhase.Playing && RestartTeam == kickOffTeam && kickOffUntouched && now - kickOffWhistle < kickOffPassWindow;

        /// <summary>One team's decision: the kick-off pass (instead of its tactics and its normal think) while it is the kick-off team's, else the tactics or the scripted brain.</summary>
        void ThinkTeam(Team team, Tactics.TacticalBrain tactics, Vector3 b, Vector3 v, bool kickOffMode)
        {
            int wallAsked = Brain.WallPassKicksAsked, reaimed = Brain.ShotsReaimed, passedInstead = Brain.ShotsPassed;
            if (kickOffMode && team == kickOffTeam)
            {
                int asked = Brain.KickOffPassesAsked;
                Brain.ThinkKickOff(team, roster, b, v, KickOffAim);
                if (Brain.KickOffPassesAsked > asked && kickOffKicker == null) { kickOffKicker = Brain.LastKickOffKicker; Stats.kickOffPasses++; Stats.Of(kickOffKicker.Team).kickOffPasses++; }
            }
            else if (tactics != null && KickOffReceiver?.Team != team) tactics.Think(team, roster, b, v, RestartTeam == team.Other());
            else Brain.Think(team, roster, b, v, RestartTeam == team.Other());
            Stats.wallPasses += Brain.WallPassKicksAsked - wallAsked;
            Stats.shotsReaimed += Brain.ShotsReaimed - reaimed;
            Stats.passesInsteadOfShots += Brain.ShotsPassed - passedInstead;
        }

        /// <summary>Adaptive teams: the time in their style, and their bandit's clock (the ball's z in each team's own frame: Blue's own, Orange's negated).</summary>
        void TickAdaptive(float dt)
        {
            float z = ball.Position.z;
            AdaptiveTeam white = Brain.AdaptiveOf(Team.Blue), red = Brain.AdaptiveOf(Team.Orange);
            if (white != null)
            {
                Stats.whiteStyleSeconds[(int)white.bandit.Current] += dt;
                if (white.bandit.Tick(dt, z)) LogStyle(Team.Blue, white);
            }
            if (red != null)
            {
                Stats.redStyleSeconds[(int)red.bandit.Current] += dt;
                if (red.bandit.Tick(dt, -z)) LogStyle(Team.Orange, red);
            }
        }

        void LogStyle(Team team, AdaptiveTeam a) => Stats.styleLog.Add($"t={Stats.seconds:0} {TeamName(team)} {a.bandit.Current} lastReward={a.bandit.LastReward:F3} score={BlueScore}-{OrangeScore} remaining={TimeRemaining:F0}");

        /// <summary>A goal, or the ball out of play. True when play stopped.</summary>
        bool CheckBall()
        {
            Vector3 b = ball.Position;
            float halfL = HumanoidPitch.HalfLength, halfW = HumanoidPitch.HalfWidth, r = BallRadius;
            if (Mathf.Abs(b.z) > halfL + r && Mathf.Abs(b.x) < PitchDimensions.GoalWidth * 0.5f && b.y < PitchDimensions.GoalHeight)
            {
                Team scorer = b.z > 0f ? Team.Blue : Team.Orange;
                JudgePass(scorer == followTeam);
                FirstTouchShot(scorer);                              // a goal is on target, though its kick may not have ended yet
                StopFirstTouches();
                if (LastToucher != null && LastToucher.Team != scorer) { Stats.ownGoals++; Stats.Of(LastToucher.Team).ownGoals++; }
                if (scorer != kickOffTeam && !kickOffOpponentTouched) { Stats.kickOffOwnGoals++; Stats.Of(kickOffTeam).kickOffOwnGoals++; }
                Stats.Of(scorer).goals++;
                if (scorer == Team.Blue) { BlueScore++; Stats.whiteGoals++; } else { OrangeScore++; Stats.redGoals++; }
                LastScorer = scorer;
                Brain.AdaptiveOf(scorer)?.bandit.GoalFor();
                Brain.AdaptiveOf(scorer.Other())?.bandit.GoalAgainst();
                shotThreatBy = null;
                Debug.Log($"Goal for {TeamName(scorer)}: WHITE {BlueScore} - {OrangeScore} RED");
                kickOffTeam = scorer.Other();
                passer = null;
                SetPhase(MatchPhase.Goal, goalPause);
                foreach (IFootballPlayer p in roster) p.Stand();
                return true;
            }
            if (Mathf.Abs(b.x) > halfW + r || Mathf.Abs(b.z) > halfL + r)
            {
                Stats.outOfPlay++;
                JudgePass(false);
                StopFirstTouches();
                restarted = true;
                ball.ResetTo(new Vector3(Mathf.Clamp(b.x, -halfW + 1f, halfW - 1f), r, Mathf.Clamp(b.z, -halfL + 1f, halfL - 1f)));
                RestartTeam = LastToucher != null ? LastToucher.Team.Other() : NearestTeam(ball.Position).Other();
                restartSince = lastTouchTime = Time.fixedTime;
                passer = null;
                shotThreatBy = null;
                kickOffUntouched = false;
                kickOffKicker = null;
                ResetPlay(); Brain.Reset();
            SyncTactics();
            BlueTactics?.Reset();
            OrangeTactics?.Reset();
                return true;
            }
            return false;
        }

        /// <summary>The team of the player on its feet that is nearest to the point; null when everyone is down.</summary>
        Team? TeamNearestOnFeet(Vector3 at)
        {
            Team? best = null;
            float bestDistance = float.MaxValue;
            foreach (IFootballPlayer p in roster)
            {
                if (p.Down) continue;
                float d = Vector3.Distance(ScriptedFootballBrain.Flat(p.Position), ScriptedFootballBrain.Flat(at));
                if (d < bestDistance) { bestDistance = d; best = p.Team; }
            }
            return best;
        }

        /// <summary>The followed pass (if any) is judged: kept or lost. Statistics only.</summary>
        void JudgePass(bool kept)
        {
            if (!followTeam.HasValue) return;
            Stats.passesFollowed++;
            if (kept) Stats.passesKept++;
            followTeam = null;
        }

        Team NearestTeam(Vector3 at)
        {
            IFootballPlayer best = null;
            float bestDistance = float.MaxValue;
            foreach (IFootballPlayer p in roster)
            {
                float d = Vector3.Distance(p.Position, ScriptedFootballBrain.Flat(at));
                if (d < bestDistance) { bestDistance = d; best = p; }
            }
            return best != null ? best.Team : Team.Blue;
        }

        /// <summary>
        /// Nobody has touched the ball for UntouchedLimit seconds: stop it DropBallShift metres nearer the centre spot,
        /// open to everyone. Balls left alone sat on a goal line or 1 m inside a touch line, where slow-turning walkers
        /// circled them; dropped where they lay, the same thing happened again.
        /// </summary>
        /// <summary>Diagnostics: one CSV line per drop ball (see DropLogHeader), shared by all matches; cleared by the caller.</summary>
        public static readonly List<string> DropLog = new List<string>();
        public const string DropLogHeader = "ballX,ballZ,ballSpeed,edgeDist,secsUntouched,lastToucher,p1Team,p1Dist,p1Activity,p1Speed,p2Team,p2Dist,p2Activity,p2Speed,p3Dist,p3Activity,p4Dist,p4Activity";

        void LogDropBall(Vector3 b)
        {
            var players = new List<IFootballPlayer>(roster);
            players.Sort((x, y) => Vector3.Distance(x.Position, b).CompareTo(Vector3.Distance(y.Position, b)));
            string Info(int i, bool full)
            {
                if (i >= players.Count) return full ? ",,," : ",";
                IFootballPlayer p = players[i];
                string act = p is HumanoidPlayer h ? h.Activity : "-";
                string d = Vector3.Distance(p.Position, b).ToString("0.0");
                return full ? $"{(p.Team == Team.Blue ? "W" : "R")},{d},{act},{p.Velocity.magnitude:0.0}" : $"{d},{act}";
            }
            float edge = Mathf.Min(HumanoidPitch.HalfWidth - Mathf.Abs(b.x), HumanoidPitch.HalfLength - Mathf.Abs(b.z));
            string last = LastToucher == null ? "-" : LastToucher.Team == Team.Blue ? "W" : "R";
            DropLog.Add($"{b.x:0.0},{b.z:0.0},{ball.Rb.linearVelocity.magnitude:0.00},{edge:0.0},{Time.fixedTime - lastTouchTime:0.0},{last},{Info(0, true)},{Info(1, true)},{Info(2, false)},{Info(3, false)}");
        }

        public void DropBall()
        {
            Vector3 b = ball.Position;
            LogDropBall(b);
            Stats.dropBalls++; passer = null;
            JudgePass(false);
            StopFirstTouches();
            restarted = true;
            Stats.longestWithoutTouch = Mathf.Max(Stats.longestWithoutTouch, Time.fixedTime - lastTouchTime);
            Vector3 flat = Vector3.MoveTowards(new Vector3(b.x, 0f, b.z), Vector3.zero, dropBallShift);
            ball.ResetTo(new Vector3(flat.x, BallRadius, flat.z));
            lastTouchTime = Time.fixedTime;
            RestartTeam = null;
            shotThreatBy = null;
            kickOffUntouched = false;
            kickOffKicker = null;
            ResetPlay(); Brain.Reset();
            SyncTactics();
            BlueTactics?.Reset();
            OrangeTactics?.Reset();
        }

        bool ended;

        /// <summary>Full time without AutoRestart and with EndAtFullTime: the game is over.</summary>
        static void EndGame()
        {
#if UNITY_EDITOR
            UnityEditor.EditorApplication.ExitPlaymode();
#else
            Application.Quit();
#endif
        }

        void EndMatch()
        {
            SetPhase(MatchPhase.FullTime, fullTimeHold);
            followTeam = null;                                       // the match ended before the pass could be judged
            firstTouches.Clear();
            StopWhatIf();
            foreach (IFootballPlayer p in roster) p.Stand();
            if (!autoRestart) ball.ResetTo(ball.Position);   // the ball stops at the whistle
            Stats.longestWithoutTouch = Mathf.Max(Stats.longestWithoutTouch, Time.fixedTime - lastTouchTime);
            Stats.play.Finish(Stats);
            Stats.Finish(roster.Count);
            MatchesPlayed++;
            Debug.Log($"Full time: WHITE {BlueScore} - {OrangeScore} RED (kicks {Stats.kicks}, touched {Stats.kicksTouched}, touches {Stats.touches}, falls {Stats.falls}, longest without touch {Stats.longestWithoutTouch:0.0} s)");
            MatchFinished?.Invoke(Stats);
        }

        void OnBodyTouch(HumanoidBody body)
        {
            foreach (IFootballPlayer p in roster)
                if (p is HumanoidPlayer hp && hp.body == body) { ReportTouch(p); return; }
        }

        /// <summary>A player touched the ball (BallTouch.AnyTouch for the humanoids; tests call it directly).</summary>
        public void ReportTouch(IFootballPlayer p)
        {
            if (Phase != MatchPhase.Playing) return;
            float now = Time.fixedTime;
            if (p.Team != kickOffTeam) kickOffOpponentTouched = true;
            if (playEvents.Touch(Stats.play, p, now)) Brain.Launch(playEvents.receiver, p, now);
            Brain.Contact(p, now);
            if (followTeam.HasValue && p.Team != followTeam) JudgePass(false);
            else if (followTeam.HasValue && p.Busy) JudgePass(true);      // the team that received the pass kicks the ball
            if (p.Busy) FirstTouchKicked(p.Team, now);
            if (whatIf != WhatIf.None) WhatIfContact(p);
            if (p == LastToucher && now - lastTouchTime < 0.5f) { lastTouchTime = now; return; }   // the same touch, still in contact
            if (shotThreatBy.HasValue && p.Team != shotThreatBy.Value) Stats.shotsBlocked++;      // a player of the defending team got to the shot
            shotThreatBy = null;                                                                  // every touch ends the threat (a new shot latches again)
            Stats.touches++;
            foreach (Team t in new[] { Team.Blue, Team.Orange })        // an adaptive team learns where the other team touches the ball in its half
                if (t != p.Team) Brain.AdaptiveOf(t)?.model.RecordOpponentTouch(ball.Position, ScriptedFootballBrain.InOwnHalf(ball.Position, t));
            Stats.longestWithoutTouch = Mathf.Max(Stats.longestWithoutTouch, now - lastTouchTime);
            lastTouchTime = now;
            NoteFirstTouch(p, now);
            if (KickOffReceiver != null && (p == KickOffReceiver || p.Team != KickOffReceiver.Team)) EndReceive();
            if (KickOffAim.HasValue && kickOffUntouched && p == kickOffKicker) BeginReceive(p, now);   // the kick-off pass is struck
            kickOffUntouched = false;
            if (kickOffKicker != null && p != kickOffKicker)
            {
                if (p.Team == kickOffKicker.Team) { Stats.kickOffPassesCompleted++; Stats.Of(p.Team).kickOffPassesCompleted++; }
                kickOffKicker = null;
            }
            if (passer != null && p != passer)
            {
                if (p.Team == passer.Team)
                {
                    Stats.passesCompleted++;
                    Stats.Of(p.Team).passesCompleted++;
                    JudgePass(true);                                 // an earlier one still followed: the team passed it on
                    followTeam = p.Team;
                    followUntil = now + PassKeptSeconds;
                    if (p.Busy) JudgePass(true);                     // taken with a kick
                }
                passer = null;
            }
            if (p.Passing) passer = p;
            LastToucher = p;
            RestartTeam = null;
        }

        void BeginReceive(IFootballPlayer kicker, float now)
        {
            KickOffReceiver = roster.Find(q => q != kicker && q.Team == kicker.Team);
            receiveUntil = now + KickOffReceiveTime;
            if (KickOffReceiver != null) Brain.BeginReceive(KickOffReceiver, now);
        }

        void EndReceive()
        {
            KickOffReceiver = null;
            Brain.EndReceive();
        }

        void OnKickEnded(IFootballPlayer p, KickOutcome k)
        {
            playEvents.Miss(p); // clear any unconsumed request, including a contact that never reached ReportTouch
            if (k.soft) { Stats.softTouches++; if (k.touched) Stats.softTouchesMoved++; return; }
            if (p == kickOffKicker && !k.touched) kickOffKicker = null;     // the kick-off kick missed the ball: no pass on its way
            Brain.AdaptiveOf(p.Team.Other())?.model.RecordOpponentKick(k.pass, p is HumanoidPlayer kicker ? kicker.KickFrom : k.ballPosition);
            Stats.kicks++;
            TeamStats own = Stats.Of(p.Team);
            own.kicks++;
            if (k.touched) { own.kicksTouched++; own.kickScoreSum += k.score; }
            if (k.touched) { Stats.kicksTouched++; Stats.kickScoreSum += k.score; } else Stats.kicksMissed++;
            if (k.left)
            {
                Stats.leftFootKicks++;
                if (k.touched) { Stats.leftFootKicksTouched++; Stats.leftKickScoreSum += k.score; }
            }
            if (k.pass)
            {
                Stats.passes++; own.passes++;
                if (k.touched) Stats.passesTouched++;
            }
            else if ((p is HumanoidPlayer carrier && carrier.CarryIntent) || (Brain.noShotOwnHalf && ScriptedFootballBrain.InOwnHalf(p is HumanoidPlayer hp ? hp.KickFrom : k.ballPosition, p.Team)))
            {
                Stats.carries++; own.carries++;
                if (k.touched) Stats.carriesTouched++;
            }
            else
            {
                Stats.shots++; own.shots++;
                if (k.touched) Stats.shotsTouched++;
                if (k.touched && OnTarget(k.ballPosition, k.ballVelocity, p.Team)) { Stats.shotsOnTarget++; own.shotsOnTarget++; FirstTouchShot(p.Team); }
            }
        }

        // ---- what follows a first touch, and how the players move: statistics only (TeamStats) ----
        public const float FirstTouchKickWithin = 8f, FirstTouchShotWithin = 20f, TogetherDistance = 1.5f;
        public const float FirstTouchLongKickWithin = 15f;

        class FirstTouch
        {
            public Team team;
            public IFootballPlayer by;
            public float at;
            public bool kicked, nextSeen, kept, onFor, onAgainst, counted;
            public bool kicked15, counted15;
        }

        readonly List<FirstTouch> firstTouches = new List<FirstTouch>();
        readonly Dictionary<IFootballPlayer, Vector3> walkedFrom = new Dictionary<IFootballPlayer, Vector3>();
        bool restarted;                                  // the ball was put back: whoever touches it next touches it first

        /// <summary>A new touch (LastToucher, passer and kickOffKicker still the touch before's).</summary>
        void NoteFirstTouch(IFootballPlayer p, float now)
        {
            foreach (FirstTouch f in firstTouches)
                if (!f.nextSeen) { f.nextSeen = true; f.kept = p.Team == f.team; if (f.counted && f.kept) Stats.Of(f.team).firstTouchKept++; }   // (a touch still in contact never gets here)
            bool received = (kickOffKicker != null && p != kickOffKicker && p.Team == kickOffKicker.Team)
                            || (passer != null && p != passer && p.Team == passer.Team);
            bool won = restarted || (LastToucher != null && LastToucher.Team != p.Team);
            restarted = false;
            if (!p.Busy && (received || won))
            {
                firstTouches.Add(new FirstTouch { team = p.Team, by = p, at = now });
                if (whatIf != WhatIf.None && (whatIfTeam ?? p.Team) == p.Team) { whatIfBy = p; whatIfAt = now + WhatIfDelay; }
            }
        }

        void FirstTouchKicked(Team team, float now)
        {
            foreach (FirstTouch f in firstTouches)
            {
                if (!f.counted && f.team == team && now - f.at <= FirstTouchKickWithin) f.kicked = true;
                if (!f.counted15 && f.team == team && now - f.at <= FirstTouchLongKickWithin) f.kicked15 = true;
            }
        }

        void FirstTouchShot(Team team)
        {
            foreach (FirstTouch f in firstTouches)
            {
                if (Time.fixedTime - f.at > FirstTouchShotWithin) continue;
                if (f.team == team && !f.onFor) { f.onFor = true; if (f.counted) Stats.Of(f.team).firstTouchOnFor++; }
                else if (f.team != team && !f.onAgainst) { f.onAgainst = true; if (f.counted) Stats.Of(f.team).firstTouchOnAgainst++; }
            }
        }

        /// <summary>A first touch is counted only once its 8 s are over, kicked or not, so that one cut short counts neither way.</summary>
        void Count(FirstTouch f)
        {
            if (f.counted) return;
            f.counted = true;
            TeamStats s = Stats.Of(f.team);
            s.firstTouches++;
            if (f.kicked) s.firstTouchKicks++;
            if (f.kept) s.firstTouchKept++;
            if (f.onFor) s.firstTouchOnFor++;
            if (f.onAgainst) s.firstTouchOnAgainst++;
        }

        /// <summary>The longer window's count, its own so that the 8 s counts keep their meaning.</summary>
        void CountLong(FirstTouch f)
        {
            if (f.counted15) return;
            f.counted15 = true;
            TeamStats s = Stats.Of(f.team);
            s.firstTouches15++;
            if (f.kicked15) s.firstTouchKicks15++;
        }

        void TickFirstTouches(float now)
        {
            foreach (FirstTouch f in firstTouches)
            {
                if (now - f.at > FirstTouchKickWithin) Count(f);
                if (now - f.at > FirstTouchLongKickWithin) CountLong(f);
            }
            firstTouches.RemoveAll(f => now - f.at > FirstTouchShotWithin);
        }

        /// <summary>A goal, the ball out or a drop ball: what had not happened yet will not.</summary>
        void StopFirstTouches()
        {
            foreach (FirstTouch f in firstTouches) { Count(f); CountLong(f); f.nextSeen = true; }
            StopWhatIf();
        }

        // ---- the what-if measurements (whatIf, ScriptedFootballBrain.whatIfKickRoll): they cheat with the ball, never a game feature ----
        IFootballPlayer whatIfBy;                        // the first touch still waiting for its what-if (null: none)
        float whatIfAt;
        IFootballPlayer rollFor;                         // Place: the first toucher while the ball rolls (null: not rolling)
        Vector3 rollDirection;
        float rollSpeed, rollStart;
        Team? whatIfMeasure, kickRollMeasure;            // whose statistics get the ball's speed one physics step after

        static float HorizontalSpeed(Vector3 v) => ScriptedFootballBrain.Flat(v).magnitude;

        /// <summary>A pending what-if is dropped and a placed roll ends: play stopped, or a kick started.</summary>
        void StopWhatIf()
        {
            if (whatIfBy != null) Stats.Of(whatIfBy.Team).whatIfDropped++;
            whatIfBy = rollFor = null;
            whatIfMeasure = kickRollMeasure = null;
            StopLettingThrough();
        }

        Collider[] letThrough;                           // the body the ball passes through for now (null: none)
        float letThroughUntil;

        void LetBallThrough(IFootballPlayer by, float now)
        {
            StopLettingThrough();
            letThrough = whatIfBody != null ? whatIfBody(by) : by is HumanoidPlayer hp ? hp.GetComponentsInChildren<Collider>(true) : null;
            if (letThrough == null) return;
            IgnoreBall(true);
            letThroughUntil = now + WhatIfOwnBodySeconds;
        }

        void StopLettingThrough()
        {
            if (letThrough == null) return;
            IgnoreBall(false);
            letThrough = null;
        }

        void IgnoreBall(bool ignore)
        {
            var mine = ball.GetComponent<Collider>();
            foreach (Collider c in letThrough)
                if (c != null && c.enabled && c.gameObject.activeInHierarchy) Physics.IgnoreCollision(mine, c, ignore);
        }

        bool BallInside(Collider[] body)
        {
            Vector3 at = ball.Position;
            float reach = BallRadius + 0.02f;
            foreach (Collider c in body)
                if (c != null && c.enabled && c.gameObject.activeInHierarchy && !c.isTrigger && (c.ClosestPoint(at) - at).sqrMagnitude < reach * reach) return true;
            return false;
        }

        /// <summary>A contact with the ball: another player's drops the pending what-if; any contact ends a placed roll, so that the ball is never
        /// driven into a body.</summary>
        void WhatIfContact(IFootballPlayer p)
        {
            if (rollFor != null)
            {
                TeamStats s = Stats.Of(rollFor.Team);
                if (p == rollFor) s.whatIfCutOwn++; else s.whatIfCut++;
                rollFor = null;
            }
            if (whatIfBy != null && p != whatIfBy)
            {
                Stats.Of(whatIfBy.Team).whatIfDropped++;
                whatIfBy = null;
            }
        }

        void TickWhatIf(float now)
        {
            if (whatIfMeasure.HasValue) { Stats.Of(whatIfMeasure.Value).whatIfSpeed += HorizontalSpeed(ball.Rb.linearVelocity); whatIfMeasure = null; }
            if (kickRollMeasure.HasValue) { Stats.Of(kickRollMeasure.Value).rollingKickAfter += HorizontalSpeed(ball.Rb.linearVelocity); kickRollMeasure = null; }
            if (letThrough != null && now >= letThroughUntil && !BallInside(letThrough)) StopLettingThrough();
            if (whatIfBy != null && now >= whatIfAt - 1e-4f)
            {
                IFootballPlayer by = whatIfBy;
                whatIfBy = null;
                GiveBall(by, now);
            }
            else if (rollFor != null) Roll(now);
        }

        void GiveBall(IFootballPlayer by, float now)
        {
            Stats.Of(by.Team).whatIfs++;
            whatIfMeasure = by.Team;
            rollFor = null;
            LetBallThrough(by, now);
            Vector3 at = ScriptedFootballBrain.Flat(ball.Position);
            Vector3 toGoal = (ScriptedFootballBrain.GoalOf(by.Team) - at).normalized;
            if (whatIf == WhatIf.Dead) { ball.Rb.linearVelocity = ball.Rb.angularVelocity = Vector3.zero; return; }
            if (whatIf == WhatIf.Ahead) { RollBall(toGoal * whatIfValue); return; }
            Vector3 rest = at + toGoal * whatIfValue;
            float halfW = HumanoidPitch.HalfWidth - WhatIfPitchMargin, halfL = HumanoidPitch.HalfLength - WhatIfPitchMargin;
            rest = new Vector3(Mathf.Clamp(rest.x, -halfW, halfW), 0f, Mathf.Clamp(rest.z, -halfL, halfL));
            float distance = Vector3.Distance(at, rest);
            if (distance < 0.01f) { ball.Rb.linearVelocity = ball.Rb.angularVelocity = Vector3.zero; return; }
            rollFor = by;
            rollDirection = (rest - at) / distance;
            rollSpeed = Mathf.Sqrt(2f * WhatIfRollDecel * distance);      // the speed that stops there
            rollStart = now;
            RollBall(rollDirection * rollSpeed);
        }

        void Roll(float now)
        {
            float speed = rollSpeed - WhatIfRollDecel * (now - rollStart);
            if (speed <= 0f) { speed = 0f; rollFor = null; }
            RollBall(rollDirection * speed);
        }

        /// <summary>The ball rolling with this velocity over the ground (no upward speed), spinning to match.</summary>
        void RollBall(Vector3 velocity)
        {
            ball.Rb.linearVelocity = new Vector3(velocity.x, Mathf.Min(0f, ball.Rb.linearVelocity.y), velocity.z);
            ball.Rb.angularVelocity = Vector3.Cross(Vector3.up, velocity) / BallRadius;
        }

        /// <summary>A kick is starting. The ball is the kicker's from here (no what-if after it), and kickroll: a ball too fast for the game to
        /// kick stops in this same physics step, so that the kick runs as a kick of a still ball.</summary>
        void WhatIfKickStarts(Team team)
        {
            float speed = ball.Rb.linearVelocity.magnitude;
            StopWhatIf();
            if (Brain.WhatIfKickLimit(team) <= Brain.maxKickBallSpeed || speed < Brain.maxKickBallSpeed) return;
            ball.Rb.linearVelocity = ball.Rb.angularVelocity = Vector3.zero;
            Stats.Of(team).rollingKicks++;
            Stats.Of(team).rollingKickSpeed += speed;
            kickRollMeasure = team;
        }

        /// <summary>rollkick: count this team's kicks of a ball still rolling faster than the game's own limit (nothing is changed).</summary>
        void CountRollingKick(Team team)
        {
            float speed = ball.Rb.linearVelocity.magnitude;
            if (Brain.RollKickFor(team) <= 0f || speed < Brain.maxKickBallSpeed) return;
            Stats.Of(team).rollingKicks++;
            Stats.Of(team).rollingKickSpeed += speed;
        }

        void CountMovement(float dt)
        {
            for (int i = 0; i < roster.Count; i++)
            {
                IFootballPlayer p = roster[i];
                Vector3 at = ScriptedFootballBrain.Flat(p.Position);
                if (walkedFrom.TryGetValue(p, out Vector3 was))
                {
                    float step = Vector3.Distance(at, was);
                    if (step < 0.2f) Stats.Of(p.Team).walked += step;       // more in one physics step is a placement, not a walk
                }
                walkedFrom[p] = at;
                for (int j = i + 1; j < roster.Count; j++)
                {
                    IFootballPlayer q = roster[j];
                    if (q.Team != p.Team || p.Down || q.Down) continue;
                    if (Vector3.Distance(at, ScriptedFootballBrain.Flat(q.Position)) < TogetherDistance) Stats.Of(p.Team).together += dt;
                    if (!p.Busy && !q.Busy && Brain.targets.TryGetValue(p, out Vector3 mine) && Brain.targets.TryGetValue(q, out Vector3 theirs)
                        && Vector3.Distance(mine, theirs) < TogetherDistance) Stats.Of(p.Team).sameTarget += dt;
                }
            }
        }

        /// <summary>A ball at position moving at velocity heads between the posts of the goal `attacking` attacks.</summary>
        public static bool OnTarget(Vector3 position, Vector3 velocity, Team attacking)
            => ScriptedFootballBrain.HeadsIntoGoal(position, velocity, ScriptedFootballBrain.GoalOf(attacking).z);

        void WatchFalls()
        {
            foreach (IFootballPlayer p in roster)
            {
                if (p.Down && wasDown.Add(p))
                {
                    if (Phase != MatchPhase.FullTime)
                    {
                        if (Brain.RoleOf(p) == FootballRole.Defender) Stats.play.defensiveFalls++;
                        Stats.AddFall(p is HumanoidPlayer hp ? hp.LastFallActivity : "-");
                        Stats.Of(p.Team).falls++;
                        if (ScriptedFootballBrain.BoardDistance(ScriptedFootballBrain.Flat(p.Position)) < 2f) Stats.fallsNearEdge++;
                    }
                }
                else if (!p.Down) wasDown.Remove(p);
            }
        }

        bool MayStandUp(HumanoidPlayer p)
        {
            foreach (IFootballPlayer q in roster)
                if (q != (IFootballPlayer)p && Vector3.Distance(q.Position, p.Position) < HumanoidPlayer.StandUpClearance) return false;
            return true;
        }
    }
}
