using System;
using UnityEngine;

namespace FootballArena
{
    public enum ArenaEventKind { Touch, Kick, Pass, Interception, Shot, Block, Goal, MatchEnded }

    /// <summary>Counts for one match, indexed by team (0 = Blue, 1 = Orange).</summary>
    [Serializable]
    public class MatchStats
    {
        public int[] touches = new int[2];
        public int[] kicks = new int[2];
        public int[] passes = new int[2];
        public int[] shots = new int[2];
        public int[] onTarget = new int[2];
        public int[] interceptions = new int[2];
        public int[] blocks = new int[2];
        public int[] goals = new int[2];
        public int[] ownGoals = new int[2];   // own goals committed by the team
    }

    /// <summary>One football event in one arena. Which fields matter depends on <see cref="kind"/>.</summary>
    public struct ArenaEvent
    {
        public ArenaEventKind kind;
        public Team team;            // the team the event belongs to (passer, shooter, scorer, interceptor...)
        public PlayerBody player;    // who did it (for an own goal: the player who touched it last)
        public PlayerBody partner;   // pass receiver, assisting passer, the kicker who was intercepted, the blocked shooter
        public float distance;       // pass length, shot distance to the goal
        public int count;            // pass: passes in a row so far
        public bool onTarget, oneTwo, ownGoal, assisted, counter, quick, longRange;
        public float time;
        public MatchResult result;   // MatchEnded only
        public MatchStats stats;     // MatchEnded only
        public DrillKind drill;      // MatchEnded only: the drill that was running (Match = a real match)
    }

    /// <summary>
    /// Watches the ball in one arena and turns raw touches into football events: passes, interceptions,
    /// shots, blocks and goals with their context (assist, counter-attack, quick strike, long range, own goal).
    /// The rules are documented in docs/TRAINING_JOURNAL.md. All times come from <see cref="Clock"/>.
    /// </summary>
    [RequireComponent(typeof(MatchManager))]
    public class BallContactTracker : MonoBehaviour
    {
        public const float PassMaxTime = 4f;            // kick to teammate receipt
        public const float PassMinDistance = 3f;        // ball travel from kick to receipt
        public const float ContactMergeTime = 0.2f;     // repeated bumps by the same player count as one touch
        public const float ShotMinSpeed = 4f;           // m/s toward the goal
        public const float ShotMaxDistance = 20f;       // from the goal center
        public const float ShotWideMargin = 1.5f;       // a kick missing the mouth by more than this is not a shot
        public const float BlockWindow = 3f;            // shot on target to defender touch
        public const float CounterWindow = 6f;          // interception to goal
        public const float QuickStrikeTime = 5f;        // kickoff to goal
        public const float LongRangeDistance = 12f;     // shot distance

        /// <summary>Time source. Tests replace it to control time exactly.</summary>
        public Func<float> Clock = () => Time.time;

        public event Action<ArenaEvent> Event;

        public MatchManager Manager { get; private set; }
        public int ArenaIndex { get; set; } = -1;
        public MatchStats Stats { get; private set; } = new MatchStats();

        struct PendingPass { public bool active; public PlayerBody from; public float time; public Vector3 position; }
        struct LastPass { public PlayerBody from, to; }

        PlayerBody lastToucher;
        float lastTouchTime = -100f;
        PendingPass pendingPass;
        bool hasPossession;
        Team possessionTeam;
        int chainCount;
        LastPass chainLast;
        PlayerBody lastPasser, lastReceiver;              // the last completed pass of the team in possession
        readonly float[] lastInterceptionTime = { -100f, -100f };
        bool shotOnTargetPending;
        Team shotOnTargetTeam;
        PlayerBody shotOnTargetPlayer;
        float shotOnTargetTime;
        PlayerBody lastShooter;
        float lastShotDistance;
        float kickoffTime;
        PlayerBody kickToEvaluate;
        float kickFixedTime;
        bool subscribed;

        void Awake()
        {
            Manager = GetComponent<MatchManager>();
        }

        void OnEnable()
        {
            Subscribe();
        }

        void OnDisable()
        {
            if (!subscribed) return;
            Manager.MatchStarted -= OnMatchStarted;
            Manager.KickoffStarted -= OnKickoff;
            Manager.GoalScored -= OnGoalScored;
            Manager.MatchEnded -= OnMatchEnded;
            if (Manager.ball != null) Manager.ball.TouchedByPlayer -= OnBumped;
            foreach (PlayerBody p in Manager.players)
                if (p != null && p.TryGetComponent(out PlayerActuator a)) a.KickedBall -= OnKicked;
            subscribed = false;
        }

        void Subscribe()
        {
            if (subscribed || Manager == null) return;
            Manager.MatchStarted += OnMatchStarted;
            Manager.KickoffStarted += OnKickoff;
            Manager.GoalScored += OnGoalScored;
            Manager.MatchEnded += OnMatchEnded;
            if (Manager.ball != null) Manager.ball.TouchedByPlayer += OnBumped;
            foreach (PlayerBody p in Manager.players)
                if (p != null && p.TryGetComponent(out PlayerActuator a)) a.KickedBall += OnKicked;
            subscribed = true;
        }

        void Start()
        {
            if (TrainingJournal.Instance != null) TrainingJournal.Instance.Register(this);
        }

        void FixedUpdate()
        {
            // The kick impulse is applied during the physics step after the kick, so judge it one step later.
            if (kickToEvaluate != null && Time.fixedTime > kickFixedTime)
            {
                PlayerBody kicker = kickToEvaluate;
                kickToEvaluate = null;
                Rigidbody rb = Manager.ball.Body;
                EvaluateShot(kicker, BallLocal(), Manager.transform.InverseTransformDirection(rb.linearVelocity));
            }
        }

        Vector3 BallLocal() => Manager.transform.InverseTransformPoint(Manager.ball.transform.position);

        void Raise(ArenaEvent e)
        {
            e.time = Clock();
            Event?.Invoke(e);
        }

        // ---------------------------------------------------------------- match flow

        void OnMatchStarted()
        {
            Stats = new MatchStats();
            lastInterceptionTime[0] = lastInterceptionTime[1] = -100f;
        }

        void OnKickoff()
        {
            kickoffTime = Clock();
            lastToucher = null;
            lastTouchTime = -100f;
            pendingPass.active = false;
            hasPossession = false;
            ResetChain();
            shotOnTargetPending = false;
            lastShooter = null;
            kickToEvaluate = null;
        }

        void ResetChain()
        {
            chainCount = 0;
            chainLast = default;
            lastPasser = lastReceiver = null;
        }

        void OnMatchEnded(MatchResult result)
        {
            var drillController = GetComponent<DrillController>();
            Raise(new ArenaEvent { kind = ArenaEventKind.MatchEnded, result = result, stats = Stats, drill = drillController != null ? drillController.Active : DrillKind.Match });
        }

        // ---------------------------------------------------------------- touches

        void OnBumped(PlayerBody player) => HandleTouch(player, false, BallLocal());

        void OnKicked(PlayerBody player)
        {
            HandleTouch(player, true, BallLocal());
            kickToEvaluate = player;
            kickFixedTime = Time.fixedTime;
        }

        /// <summary>
        /// A touch by a player. kick = a deliberate kick that connected; otherwise a body contact.
        /// ballLocal = ball position in arena space at the moment of the touch.
        /// </summary>
        public void HandleTouch(PlayerBody player, bool kick, Vector3 ballLocal)
        {
            float now = Clock();
            int t = (int)player.team;

            bool repeatBump = !kick && player == lastToucher && now - lastTouchTime < ContactMergeTime;
            if (repeatBump)
            {
                lastTouchTime = now;
                return;
            }

            Stats.touches[t]++;
            if (kick) Stats.kicks[t]++;
            Raise(new ArenaEvent { kind = kick ? ArenaEventKind.Kick : ArenaEventKind.Touch, team = player.team, player = player });

            if (lastToucher != null && player != lastToucher)
            {
                if (pendingPass.active && now - pendingPass.time <= PassMaxTime)
                {
                    if (player.team == pendingPass.from.team)
                    {
                        float length = Vector2.Distance(new Vector2(pendingPass.position.x, pendingPass.position.z), new Vector2(ballLocal.x, ballLocal.z));
                        if (length >= PassMinDistance) CompletePass(pendingPass.from, player, length);
                    }
                    else
                    {
                        Stats.interceptions[t]++;
                        lastInterceptionTime[t] = now;
                        Raise(new ArenaEvent { kind = ArenaEventKind.Interception, team = player.team, player = player, partner = pendingPass.from });
                    }
                }
                pendingPass.active = false;

                if (player.team != lastToucher.team)
                {
                    if (shotOnTargetPending && shotOnTargetTeam != player.team && now - shotOnTargetTime <= BlockWindow)
                    {
                        Stats.blocks[t]++;
                        Raise(new ArenaEvent { kind = ArenaEventKind.Block, team = player.team, player = player, partner = shotOnTargetPlayer });
                    }
                    shotOnTargetPending = false;
                    ResetChain();
                    hasPossession = true;
                    possessionTeam = player.team;
                }
            }
            else if (player == lastToucher)
            {
                pendingPass.active = false;   // the kicker reached the ball again: they kept it, it was not a pass
            }

            // Any later touch means the previous shot is no longer in flight (a shot from this kick is judged next step).
            lastShooter = null;
            if (shotOnTargetPending && player.team == shotOnTargetTeam) shotOnTargetPending = false;

            if (!hasPossession)
            {
                hasPossession = true;
                possessionTeam = player.team;
            }

            if (kick)
            {
                pendingPass = new PendingPass { active = true, from = player, time = now, position = ballLocal };
            }

            lastToucher = player;
            lastTouchTime = now;
        }

        void CompletePass(PlayerBody from, PlayerBody to, float length)
        {
            int t = (int)from.team;
            Stats.passes[t]++;
            bool oneTwo = chainCount > 0 && chainLast.from == to && chainLast.to == from;
            chainCount++;
            chainLast = new LastPass { from = from, to = to };
            lastPasser = from;
            lastReceiver = to;
            Raise(new ArenaEvent { kind = ArenaEventKind.Pass, team = from.team, player = from, partner = to, distance = length, count = chainCount, oneTwo = oneTwo });
        }

        // ---------------------------------------------------------------- shots

        /// <summary>
        /// Decide whether a kick was a shot: moving toward the attacked goal at 4 m/s or more, from within 20 m, on a
        /// straight-line path that crosses the goal line no more than 1.5 m wide of the mouth. On target if it crosses
        /// inside the mouth. Positions and velocity are in arena space.
        /// </summary>
        public void EvaluateShot(PlayerBody kicker, Vector3 ballLocal, Vector3 velocityLocal)
        {
            float direction = kicker.team == Team.Blue ? 1f : -1f;
            float goalZ = direction * PitchDimensions.HalfLength;
            var velocity = new Vector2(velocityLocal.x, velocityLocal.z);
            if (velocity.magnitude < ShotMinSpeed || velocityLocal.z * direction <= 0f) return;

            float distance = Vector2.Distance(new Vector2(ballLocal.x, ballLocal.z), new Vector2(0f, goalZ));
            if (distance > ShotMaxDistance) return;

            float timeToLine = (goalZ - ballLocal.z) / velocityLocal.z;
            float crossX = ballLocal.x + velocityLocal.x * timeToLine;
            float halfMouth = PitchDimensions.GoalWidth * 0.5f;
            if (Mathf.Abs(crossX) > halfMouth + ShotWideMargin) return;

            bool onTarget = Mathf.Abs(crossX) <= halfMouth - PitchDimensions.BallRadius;
            int t = (int)kicker.team;
            Stats.shots[t]++;
            if (onTarget)
            {
                Stats.onTarget[t]++;
                shotOnTargetPending = true;
                shotOnTargetTeam = kicker.team;
                shotOnTargetPlayer = kicker;
                shotOnTargetTime = Clock();
            }
            lastShooter = kicker;
            lastShotDistance = distance;
            Raise(new ArenaEvent { kind = ArenaEventKind.Shot, team = kicker.team, player = kicker, distance = distance, onTarget = onTarget });
        }

        // ---------------------------------------------------------------- goals

        void OnGoalScored(Team scorer)
        {
            float now = Clock();
            int t = (int)scorer;
            Stats.goals[t]++;

            var e = new ArenaEvent { kind = ArenaEventKind.Goal, team = scorer, quick = now - kickoffTime <= QuickStrikeTime };
            if (lastToucher != null && lastToucher.team != scorer)
            {
                e.ownGoal = true;
                e.player = lastToucher;
                Stats.ownGoals[(int)lastToucher.team]++;
            }
            else if (lastToucher != null)
            {
                e.player = lastToucher;
                e.assisted = hasPossession && possessionTeam == scorer && lastReceiver == lastToucher && lastPasser != null;
                if (e.assisted) e.partner = lastPasser;
                e.counter = now - lastInterceptionTime[t] <= CounterWindow;
                if (lastShooter == lastToucher)
                {
                    e.distance = lastShotDistance;
                    e.longRange = lastShotDistance >= LongRangeDistance;
                }
            }
            Raise(e);
        }
    }
}
