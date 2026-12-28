using System.Collections.Generic;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>
    /// Learns to move the humanoid's muscles: stand, walk, jog and run at a commanded speed and direction, without
    /// falling. Each decision it sets a target angle for every joint axis and a strength for every jointed part
    /// (HumanoidBody.SetActions).
    ///
    /// Reward per physics step (OnActionReceived runs every step, since actions repeat between decisions; 5 steps per
    /// decision), each factor in [0, 1], so the best possible is 1 per step (a short, multiplicative reward, as in
    /// ML-Agents' Walker; research on humanoid locomotion finds velocity tracking does most of the work):
    ///     speed match  x  facing the target  x  posture (upright chest, head at standing height)
    /// Multiplying means no factor can be ignored: running fast while bent over or facing away earns little.
    /// Falling (any part but a foot touching the ground) gives -1 and ends the episode (early termination, one of the
    /// most important ingredients in DeepMimic's ablations). A small energy cost on large joint targets discourages
    /// flailing. Weights and limits come from the training YAML (environment_parameters), read each episode.
    ///
    /// Imitation (motor_imitation > 0, DeepMimic): each episode follows one of the reference clips (idle, walk, jog,
    /// baked from the Mixamo animations). The commanded speed is the clip's speed, the episode starts at a random
    /// moment of the clip with the body in the clip's pose and moving as the clip moves (reference state
    /// initialization), the policy sees the clip's phase, and the reward per step becomes
    ///     (1 - w) x the task reward above  +  w x the imitation reward (Imitation.cs),   w = motor_imitation
    /// so the gait looks like the clips rather than whatever trial and error finds first. Falling more than
    /// motor_max_drift metres behind (or beside) the clip's hips ends the episode like a fall (FellBehind).
    /// </summary>
    public class HumanoidAgent : Agent
    {
        public HumanoidBody body;
        [Tooltip("Where episodes start; its forward axis is the direction to move in.")]
        public Transform startPoint;
        public bool randomizeHeading = true;
        [Tooltip("Reference clips for the imitation reward (idle, walk, jog), baked by HumanoidBuilder.BakeMotions.")]
        public MotionClip[] motions;
        [Tooltip("Played when told to stand while walking (Mixamo's Run To Stop), from where it has slowed to the walking " +
                 "speed; then the idle clip. Without it, standing switches straight to the idle clip.")]
        public MotionClip stopMotion;

        public const float WalkSpeed = 1.5f, JogSpeed = 3f, RunSpeed = 6f;

        public float TargetSpeed { get; set; }
        /// <summary>In a match: after the stop clip ends, keep its last pose until the body moves slower than this (m/s), for at most StopHoldMax seconds,
        /// before the idle clip takes over (0: switch at once). Idle falls came 1 to 5 s after the hand-over at about 1.4 m/s (docs/MOTOR_SKILLS.md).</summary>
        public static float StopHoldBelowSpeed = 0f, StopHoldMax = 1.5f;
        /// <summary>
        /// The direction to move and face: CommandYaw. Each episode starts along the start point's forward axis;
        /// steering turns it (Steer). The kick agent points it at the ball instead.
        /// </summary>
        public virtual Vector3 TargetDirection => Quaternion.Euler(0f, CommandYaw, 0f) * Vector3.forward;

        /// <summary>The commanded heading, degrees about +y. Steer turns it toward GoalYaw at TurnRate.</summary>
        public float CommandYaw { get; set; }
        /// <summary>The heading the command is turning to (set by the football brain, or at random in training).</summary>
        public float GoalYaw { get; set; }
        /// <summary>Degrees per second the command turns (motor_turn_rate).</summary>
        public float TurnRate { get; set; } = 90f;
        /// <summary>
        /// Seconds over which the clip eases back toward the body (motor_drift_memory; 0 = never). The walker does not
        /// see where its clip is, so an offset it cannot notice (0.8 m beside the clip after a slightly wider turn, or
        /// 1 m behind after walking 0.08 m/s slow for 12 s) ended 93% of motor_steer_seed1's episodes. With this, old
        /// offsets fade and Drift measures recent lag, which the walker can feel through its own speed and heading.
        /// Standing still while the clip walks still falls behind: the gap settles at clip speed x this (4.5 m at 3 s).
        /// </summary>
        public float DriftMemory { get; set; }
        /// <summary>
        /// Seconds after a clip switch during which the clip stays with the body, so falling behind cannot end the
        /// episode (motor_switch_grace; 0 = none). seed1 did not learn to start or stop: with switches only, episodes
        /// lasted about the time to the first switch plus 2 s, and 97 to 98% ended behind the clip, whichever way the
        /// switch went. During the grace the speed and imitation rewards teach the start or the stop; afterwards the
        /// usual limit applies, counted from where the body is.
        /// </summary>
        public float SwitchGrace { get; set; }
        float graceUntil = -1f, switchCheckAt = -1f;

        /// <summary>
        /// Episodes that start between standing and walking (all off at these defaults). A walker starts every training
        /// episode already in its command's motion (reference state initialization), and by 2026-12 none had learned the
        /// way from one to the other: a still body told to walk stayed still, a walking one told to stop walked on.
        /// Walk episodes: the walk pose moving at a share of the clip's speed drawn from [StartPaceMin, StartPaceMax]
        /// (motor_start_pace_min, motor_start_pace_max). Stand episodes: with chance StartBrakeChance
        /// (motor_start_brake_chance) the body starts walking, at a share drawn from [StartPaceMin, 1], and is told to
        /// stand, as a walk-to-stand switch does.
        /// </summary>
        public float StartPaceMin { get; set; } = 1f;
        public float StartPaceMax { get; set; } = 1f;
        public float StartBrakeChance { get; set; }
        /// <summary>
        /// Chance that an in-between start also takes its POSE from between standing and the stride, by the same share
        /// (motor_start_blend; 0 = the walk pose). From the walk pose at under 0.3 m/s a walker already got going 1 in 4
        /// times, from the standing pose never: this joins the two.
        /// </summary>
        public float StartPoseBlend { get; set; }
        /// <summary>
        /// Seconds after which a training episode is cut off, as at the time limit: the value of where it got to still
        /// counts (motor_episode_seconds; 0 = only the agent's own MaxStep). Short episodes give far more starts to
        /// learn from: at 45 s an episode, the in-between starts are under a tenth of the experience.
        /// </summary>
        public float EpisodeSeconds { get; set; }
        /// <summary>
        /// Chance that a training episode starts part way through the stop clip, the body in that pose and moving as it
        /// does (motor_start_stop_chance; 0 = never): DeepMimic's reference state initialization for stopping, so the
        /// end of a stop is met, and learned, before its beginning.
        /// </summary>
        public float StartStopChance { get; set; }
        /// <summary>
        /// Stand-to-walk commands go through a made start clip and walk-to-stand through a made stop clip
        /// (TransitionClips), and the speed the reward asks for is the clip's own while it lasts (motor_start_clips;
        /// off by default). The command the policy sees is unchanged: it says walk or stand from the first moment.
        /// </summary>
        public bool UseTransitions { get; set; }
        /// <summary>Chance that a training episode starts part way through one of those clips (motor_transition_start_chance).</summary>
        public float TransitionStartChance { get; set; }
        /// <summary>Which: 0 either, 1 only start clips, 2 only stop clips (motor_transition_kind; for measuring).</summary>
        public int TransitionKind { get; set; }

        MotionClip[] startClips, stopClips;
        public MotionClip[] StartClips { get => startClips ??= TransitionClips.Load(TransitionClips.StartName); set => startClips = value; }
        public MotionClip[] StopClips { get => stopClips ??= TransitionClips.Load(TransitionClips.StopName); set => stopClips = value; }

        /// <summary>The reference is a start or stop clip still on its way (not yet walking pace at the end of a start).</summary>
        bool InTransition => Reference != null && Reference.clip.IsTransition && Reference.clip.PaceAt(Reference.Time) < 0.999f;

        /// <summary>
        /// The speed the reward asks for now: the command's, or a transition clip's own speed (the mean of its parts)
        /// while one is on its way.
        /// </summary>
        public float RewardSpeed
        {
            get
            {
                if (!InTransition) return TargetSpeed;
                Vector3 v = Vector3.zero;
                for (int i = 0; i < Reference.Positions.Length; i++) v += Reference.Velocity(i);
                v.y = 0f;
                return v.magnitude / Reference.Positions.Length;
            }
        }
        /// <summary>
        /// Share of the speed-match reward that is linear, 1 - (distance from the commanded velocity) / walking speed, not
        /// the usual curves, which are nearly flat around "stands when told to walk" and "walks when told to stand"
        /// (motor_speed_linear; 0 = the usual curves).
        /// </summary>
        public float SpeedLinear { get; set; }

        /// <summary>
        /// Motor/Switch survived (share of stand/walk switches): 1 if the episode is still going 2 s after the grace
        /// ends, 0 if it ended (fall or behind) before then.
        /// </summary>
        void SwitchOutcome(bool survived)
        {
            if (switchCheckAt <= 0f) return;
            Academy.Instance.StatsRecorder.Add("Motor/Switch survived", survived ? 1f : 0f);
            switchCheckAt = -1f;
        }
        /// <summary>True during the grace after a clip switch.</summary>
        public bool InGrace => Time.fixedTime < graceUntil;

        float maxSpeed = RunSpeed, standChance = 0.15f;
        float turnInterval, maxTurn = 90f, switchInterval;
        protected float fallPenalty = 1f, energyCost = 0.002f;
        protected float imitationWeight;

        /// <summary>The clip being imitated this episode, placed in the world; null when not imitating.</summary>
        public MotionReference Reference { get; set; }
        /// <summary>The last step's imitation terms (for tests and statistics).</summary>
        public Imitation.Terms LastImitation { get; private set; }
        /// <summary>Metres the hips may be from the clip's hips, on the ground, before the episode ends (motor_max_drift; 0 = off).</summary>
        public float MaxDrift { get; set; }

        /// <summary>Distance on the ground from the hips to the clip's hips (0 without a clip).</summary>
        public float Drift
        {
            get
            {
                if (Reference == null) return 0f;
                Vector3 d = body.Root.position - Reference.Positions[0];
                d.y = 0f;
                return d.magnitude;
            }
        }

        /// <summary>
        /// Too far from the clip: ends the episode like a fall (DeepMimic-style early termination when tracking fails).
        /// Without it the second walking run (motor_walk_seed2) learned to stop and stand during walk and jog episodes:
        /// standing in the walk clip's rough pose still earned about 0.28 per step for the whole minute, safer than
        /// walking. Idle episodes are unaffected: that clip stays in place.
        /// </summary>
        public bool FellBehind => MaxDrift > 0f && Drift > MaxDrift && !InGrace;

        /// <summary>12 command and whole-body values, 15 per part, 5 per jointed part (rotation + strength), 2 feet, 2 phase.</summary>
        public static int ObservationSize(int segmentCount, int jointedCount) => 12 + 15 * segmentCount + 5 * jointedCount + 2 + 2;

        public override void Initialize()
        {
            if (body == null) body = GetComponentInChildren<HumanoidBody>();
            CommandYaw = GoalYaw = StartYaw;
        }

        float StartYaw => Quaternion.LookRotation(Flat(startPoint != null ? startPoint.forward : Vector3.forward)).eulerAngles.y;

        float imitationSum, turnErrorSum;
        int imitationSteps, turnSteps;
        bool endedBehind, endedFall, fallReported;
        /// <summary>How many times the fall penalty has been applied (one per fall in a match; one per fallen decision in training).</summary>
        public int FallPenalties { get; private set; }

        /// <summary>Turn the command toward GoalYaw, the short way round, by at most TurnRate x dt; the clip turns with it.</summary>
        public void Steer(float dt)
        {
            float step = Mathf.Clamp(Mathf.DeltaAngle(CommandYaw, GoalYaw), -TurnRate * dt, TurnRate * dt);
            if (step == 0f) return;
            CommandYaw = Mathf.Repeat(CommandYaw + step, 360f);
            Reference?.TurnTo(CommandYaw);
        }

        /// <summary>
        /// Ease the clip toward the body's hips by dt / DriftMemory of the gap (nothing when DriftMemory is 0); during
        /// the grace after a switch, all the way.
        /// </summary>
        public void FollowBody(float dt)
        {
            if (Reference == null) return;
            float share = InGrace ? 1f : DriftMemory > 0f ? Mathf.Min(1f, dt / DriftMemory) : 0f;
            if (share > 0f) Reference.Shift((body.Root.position - Reference.Positions[0]) * share);
        }

        /// <summary>
        /// Follow another clip from now on (standing to walking or back): it starts at the body's hips, facing the
        /// command, at the moment of the new clip closest to the old clip's pose, and its speed becomes the command.
        /// </summary>
        public void SwitchClip(MotionClip clip, float from = 0f)
        {
            float startTime = Reference != null ? clip.ClosestTime(Reference.clip, Reference.Time, from) : from;
            Follow(clip, startTime);
            TargetSpeed = clip.loop && clip.Speed >= 0.1f ? clip.Speed : 0f;     // the stop clip: the command is to stand
            graceUntil = Time.fixedTime + SwitchGrace;
            switchCheckAt = graceUntil + 2f;
        }

        /// <summary>The reference becomes this clip from this time, at the body's hips, facing the command.</summary>
        void Follow(MotionClip clip, float time)
        {
            float ground = Reference != null ? Reference.Ground : (startPoint != null ? startPoint.position : transform.position).y;
            Vector3 at = new Vector3(body.Root.position.x, ground, body.Root.position.z);
            Reference = new MotionReference(clip, at, CommandYaw, time);
        }

        /// <summary>
        /// Take up a start or stop clip where its pace and walk phase are closest to the reference's now, and give the
        /// command: walk for a start, stand for a stop.
        /// </summary>
        void SwitchTransition(MotionClip[] clips, bool starting)
        {
            MotionClip now = Reference != null ? Reference.clip : null;
            float pace = 0f, phase = 0f;
            if (now != null && now.IsTransition) { pace = now.PaceAt(Reference.Time); phase = Reference.Phase; }
            else if (now != null && now.loop && now.Speed >= 0.1f) { pace = 1f; phase = Reference.Phase; }
            (MotionClip clip, float time) = TransitionClips.Entry(clips, pace, phase, pace > 0f ? 0 : Random.Range(0, clips.Length));
            Follow(clip, time);
            TargetSpeed = starting ? WalkClip.Speed : 0f;
            graceUntil = Time.fixedTime + SwitchGrace;
            switchCheckAt = graceUntil + 2f;
        }

        /// <summary>
        /// Command: stand. From a walk, through the stop clip (from where it has slowed to the walking speed) when there
        /// is one, then the idle clip (UpdateCommand moves on when the stop clip ends); otherwise the idle clip at once.
        /// </summary>
        public void Stand() => Stand(TargetSpeed);

        /// <summary>The same for a body going at speed: the stop clip from where it has slowed to that.</summary>
        void Stand(float speed)
        {
            if (TargetSpeed <= 0f) return;
            if (UseTransitions && Reference != null && StopClips.Length > 0) SwitchTransition(StopClips, false);
            else if (stopMotion != null && Reference != null)
                SwitchClip(stopMotion, stopMotion.TimeAtSpeed(Mathf.Max(speed, 0.5f)));
            else
            {
                MotionClip idle = ChooseClip(stand: true);
                if (idle != null) SwitchClip(idle);
            }
        }

        /// <summary>Command: walk, with the slowest moving clip (in the direction of CommandYaw, turning toward GoalYaw).</summary>
        public void Walk()
        {
            if (TargetSpeed > 0f) return;
            MotionClip walk = WalkClip;
            if (walk == null) return;
            if (UseTransitions && Reference != null && StartClips.Length > 0) SwitchTransition(StartClips, true);
            else SwitchClip(walk);
        }

        /// <summary>The slowest moving loop clip (the walk clip), or null.</summary>
        public MotionClip WalkClip
        {
            get
            {
                MotionClip walk = null;
                if (motions != null)
                    foreach (MotionClip m in motions)
                        if (m != null && m.loop && m.Speed >= 0.1f && (walk == null || m.Speed < walk.Speed)) walk = m;
                return walk;
            }
        }

        /// <summary>While true the reference clip does not move on (a kick clip waiting for a walk-in to arrive).</summary>
        public bool HoldReference { get; set; }

        /// <summary>
        /// Each physics step: in training (motor_turn_interval, motor_switch_interval > 0) new headings and stand/walk
        /// switches at random moments, on average once per interval, so the walker learns to follow commands that
        /// change. Then: the stop clip, once over, gives way to the idle clip; the command turns toward its goal (also
        /// when the football brain sets the goal); the clip eases toward the body.
        /// </summary>
        public void UpdateCommand(float dt)
        {
            if (turnInterval > 0f && Random.value < dt / turnInterval)
                GoalYaw = Mathf.Repeat(CommandYaw + Random.Range(-maxTurn, maxTurn), 360f);
            if (switchInterval > 0f && Reference != null && Random.value < dt / switchInterval)
            {
                if (TargetSpeed > 0f) Stand(); else Walk();
            }
            if (Reference != null && stopMotion != null && Reference.clip == stopMotion && Reference.Time >= stopMotion.Length
                && (!Commanded || StopHoldBelowSpeed <= 0f || body.AverageVelocity.magnitude < StopHoldBelowSpeed || Reference.Time >= stopMotion.Length + StopHoldMax))
            {
                MotionClip idle = ChooseClip(stand: true);
                if (idle != null) SwitchClip(idle);
            }
            if (Reference != null && Reference.clip.IsTransition && Reference.Time >= Reference.clip.Length)
            {
                if (Reference.clip.Starts)
                {
                    MotionClip walk = WalkClip;                 // on in the same stride
                    if (walk != null) Follow(walk, Reference.Phase * walk.Length);
                }
                else
                {
                    MotionClip idle = ChooseClip(stand: true);
                    if (idle != null) SwitchClip(idle);
                }
            }
            Steer(dt);
            FollowBody(dt);
            turnErrorSum += Mathf.Abs(Mathf.DeltaAngle(Heading.eulerAngles.y, CommandYaw));
            turnSteps++;
        }

        /// <summary>
        /// In a match (HumanoidMatch): the football brain gives the commands, so an episode start resets nothing and
        /// reads no training settings, and nothing ends an episode but a fall (which the match handles).
        /// </summary>
        public bool Commanded { get => commanded; set => commanded = value; }
        [SerializeField, Tooltip("In a match: the football brain commands this skill; episodes reset nothing.")]
        bool commanded;

        /// <summary>A standing clip (the idle clip), or null.</summary>
        public MotionClip IdleClip => ChooseClip(stand: true);

        /// <summary>Stand where the body is, facing where the hips face: the idle clip, from its start.</summary>
        public void BeginStanding()
        {
            CommandYaw = GoalYaw = Heading.eulerAngles.y;
            MotionClip idle = ChooseClip(stand: true);
            Vector3 at = body.Root.position;
            float ground = body.segments[0].contact != null ? body.segments[0].contact.groundHeight : 0f;
            Reference = idle != null ? new MotionReference(idle, new Vector3(at.x, ground, at.z), CommandYaw, 0f) : null;
            TargetSpeed = 0f;
        }

        public override void OnEpisodeBegin()
        {
            if (Commanded)
            {
                // fine-tuning inside a match: only these two reward settings are read (the defaults, 0 and 1, are what a plain match
                // uses, so nothing changes unless a trainer sends them). Everything else stays under the football brain.
                var cp = Academy.Instance.EnvironmentParameters;
                imitationWeight = cp.GetWithDefault("motor_imitation", 0f);
                fallPenalty = cp.GetWithDefault("motor_fall_penalty", 1f);
                // turn pacing of the match controller (HumanoidPlayer statics); unchanged unless the trainer sends them
                HumanoidPlayer.PauseBetweenTurns = cp.GetWithDefault("motor_match_pause", HumanoidPlayer.PauseBetweenTurns);
                TrainedTurns.Settle = cp.GetWithDefault("motor_match_settle", TrainedTurns.Settle);
                HumanoidPlayer.MaxTurn = cp.GetWithDefault("motor_match_max_turn", HumanoidPlayer.MaxTurn);
                HumanoidPlayer.TurnRate = cp.GetWithDefault("motor_match_turn_rate", HumanoidPlayer.TurnRate);
                return;
            }
            if (imitationSteps > 0)     // how closely the last episode moved like its clip, 0 to 1 (progress line, TensorBoard)
            {
                Academy.Instance.StatsRecorder.Add("Motor/Imitation", imitationSum / imitationSteps);
                Academy.Instance.StatsRecorder.Add("Motor/Fell behind", endedBehind ? 1f : 0f);   // share of episodes
                Academy.Instance.StatsRecorder.Add("Motor/Fell", endedFall ? 1f : 0f);            // share of episodes, a real fall
                Academy.Instance.StatsRecorder.Add("Motor/Seconds", imitationSteps * Time.fixedDeltaTime);   // episode length
            }
            if (turnSteps > 0 && turnInterval > 0f)   // degrees between where the hips face and the command, on average
                Academy.Instance.StatsRecorder.Add("Motor/Turn error", turnErrorSum / turnSteps);
            imitationSum = turnErrorSum = 0f;
            imitationSteps = turnSteps = 0;
            endedBehind = endedFall = false;
            var p = Academy.Instance.EnvironmentParameters;
            MaxDrift = p.GetWithDefault("motor_max_drift", 0f);
            maxSpeed = p.GetWithDefault("motor_max_speed", RunSpeed);
            standChance = p.GetWithDefault("motor_stand_chance", 0.15f);
            fallPenalty = p.GetWithDefault("motor_fall_penalty", 1f);
            energyCost = p.GetWithDefault("motor_energy_cost", 0.002f);
            imitationWeight = p.GetWithDefault("motor_imitation", 0f);
            turnInterval = p.GetWithDefault("motor_turn_interval", 0f);
            maxTurn = p.GetWithDefault("motor_max_turn", 90f);
            TurnRate = p.GetWithDefault("motor_turn_rate", 90f);
            switchInterval = p.GetWithDefault("motor_switch_interval", 0f);
            DriftMemory = p.GetWithDefault("motor_drift_memory", 0f);
            SwitchGrace = p.GetWithDefault("motor_switch_grace", 0f);
            StartPaceMin = p.GetWithDefault("motor_start_pace_min", 1f);
            StartPaceMax = p.GetWithDefault("motor_start_pace_max", 1f);
            StartBrakeChance = p.GetWithDefault("motor_start_brake_chance", 0f);
            StartPoseBlend = p.GetWithDefault("motor_start_blend", 0f);
            EpisodeSeconds = p.GetWithDefault("motor_episode_seconds", 0f);
            StartStopChance = p.GetWithDefault("motor_start_stop_chance", 0f);
            UseTransitions = p.GetWithDefault("motor_start_clips", 0f) > 0f;
            TransitionStartChance = p.GetWithDefault("motor_transition_start_chance", 0f);
            TransitionKind = Mathf.RoundToInt(p.GetWithDefault("motor_transition_kind", 0f));
            SpeedLinear = p.GetWithDefault("motor_speed_linear", 0f);
            graceUntil = switchCheckAt = -1f;        // a switch cut off by the time limit counts neither way
            Vector3 start = startPoint != null ? startPoint.position : transform.position;
            CommandYaw = GoalYaw = StartYaw;

            MotionClip clip = imitationWeight > 0f ? ChooseClip(stand: Random.value < standChance) : null;
            if (clip != null)
            {
                // follow the clip: its speed is the command, and the episode starts anywhere in it, already moving
                TargetSpeed = clip.Speed < 0.1f ? 0f : clip.Speed;
                float faceTarget = Quaternion.LookRotation(TargetDirection).eulerAngles.y;
                Reference = new MotionReference(clip, start, faceTarget, Random.Range(0f, clip.Length));
                StartFromReference(start, faceTarget);
                return;
            }
            Reference = null;
            TargetSpeed = Random.value < standChance ? 0f : Random.Range(Mathf.Min(0.5f, maxSpeed), maxSpeed);
            float yaw = Quaternion.LookRotation(TargetDirection).eulerAngles.y + (randomizeHeading ? Random.Range(-180f, 180f) : 0f);
            body.ResetPose(start, yaw);
        }

        /// <summary>
        /// Put the body where the episode's reference (Reference, TargetSpeed) starts: in its pose, moving as it moves,
        /// unless the in-between starts (StartPaceMin, StartBrakeChance) say otherwise. Off, it draws no random number,
        /// so an episode is what it was before they existed.
        /// </summary>
        public void StartFromReference(Vector3 start, float faceTarget)
        {
            if (UseTransitions && TransitionStartChance > 0f && StartClips.Length > 0 && StopClips.Length > 0
                && Random.value < TransitionStartChance)
            {
                bool starting = TransitionKind == 0 ? Random.value < 0.5f : TransitionKind == 1;
                MotionClip[] clips = starting ? StartClips : StopClips;
                MotionClip clip = clips[Random.Range(0, clips.Length)];
                Reference = new MotionReference(clip, start, faceTarget, Random.Range(0f, clip.Length));
                TargetSpeed = starting ? WalkClip.Speed : 0f;
                body.SetPose(Reference, start.y);
                graceUntil = Time.fixedTime + SwitchGrace;
                return;
            }
            if (stopMotion != null && StartStopChance > 0f && Random.value < StartStopChance)
            {
                // from where the clip has slowed to a walk (Stand switches to it no earlier) to its end
                float time = Random.Range(stopMotion.TimeAtSpeed(WalkSpeed), stopMotion.Length);
                Reference = new MotionReference(stopMotion, start, faceTarget, time);
                TargetSpeed = 0f;
                body.SetPose(Reference, start.y);
                graceUntil = Time.fixedTime + SwitchGrace;
                return;
            }
            if (TargetSpeed <= 0f)
            {
                MotionClip walk = WalkClip;
                if (walk != null && StartBrakeChance > 0f && Random.value < StartBrakeChance)
                {
                    // a walking body told to stop: the switch a walk-to-stand command makes, at the body's own pace
                    float pace = StartPaceMin < 1f ? Random.Range(StartPaceMin, 1f) : 1f;
                    MotionReference standing = Reference;
                    Reference = new MotionReference(walk, start, faceTarget, Random.Range(0f, walk.Length));
                    TargetSpeed = walk.Speed;
                    if (pace < 1f && StartPoseBlend > 0f && Random.value < StartPoseBlend)
                        body.SetPose(Reference, standing, pace, start.y, pace);
                    else body.SetPose(Reference, start.y, pace);
                    Stand(walk.Speed * pace);
                    return;
                }
                body.SetPose(Reference, start.y);
                return;
            }
            float share = StartPaceMin < 1f ? Random.Range(StartPaceMin, Mathf.Clamp(StartPaceMax, StartPaceMin, 1f)) : 1f;
            MotionClip idle = share < 1f && StartPoseBlend > 0f && Random.value < StartPoseBlend ? IdleClip : null;
            if (idle != null) body.SetPose(Reference, new MotionReference(idle, start, faceTarget, 0f), share, start.y, share);
            else body.SetPose(Reference, start.y, share);
            // the clip stays with the body while it gets up to speed, as after a switch
            if (share < 1f) graceUntil = Time.fixedTime + SwitchGrace;
        }

        /// <summary>Whether an episode that has run this many physics steps is over by EpisodeSeconds.</summary>
        public bool TimeUp(int steps) => EpisodeSeconds > 0f && steps * Time.fixedDeltaTime >= EpisodeSeconds - 1e-4f;

        /// <summary>A standing clip, or a moving clip no faster than motor_max_speed (whichever there is, if not both).</summary>
        MotionClip ChooseClip(bool stand)
        {
            if (motions == null || motions.Length == 0) return null;
            var standing = new List<MotionClip>();
            var moving = new List<MotionClip>();
            foreach (MotionClip m in motions)
            {
                if (m == null) continue;
                if (m.Speed < 0.1f) standing.Add(m);
                else if (m.Speed <= maxSpeed + 0.01f) moving.Add(m);
            }
            if (moving.Count == 0) stand = true;
            if (standing.Count == 0) stand = false;
            var pool = stand ? standing : moving;
            return pool.Count > 0 ? pool[Random.Range(0, pool.Count)] : null;
        }

        /// <summary>How far the reference clip moves on this physics step: dt, the clip's own speed. A kicker overrides it to make the clip wait for the body (HumanoidKickAgent.FlowKick).</summary>
        protected virtual float ReferenceStep(float dt) => dt;

        /// <summary>Move the reference on by one physics step; returns the imitation reward in [0, 1] (0 without one).</summary>
        public float StepImitation()
        {
            if (Reference == null) return 0f;
            if (!HoldReference) Reference.Advance(ReferenceStep(Time.fixedDeltaTime));
            LastImitation = Imitation.Compute(body, Reference);
            imitationSum += LastImitation.Total;
            imitationSteps++;
            return LastImitation.Total;
        }

        /// <summary>The direction the hips face, flattened: observations are given in this frame.</summary>
        protected Quaternion Heading => Quaternion.LookRotation(Flat(body.Root.transform.forward));

        protected static Vector3 Flat(Vector3 v)
        {
            v.y = 0f;
            return v.sqrMagnitude < 1e-8f ? Vector3.forward : v.normalized;
        }

        readonly List<float> observation = new List<float>();

        public override void CollectObservations(VectorSensor sensor)
        {
            BuildObservations(observation);
            foreach (float v in observation) sensor.AddObservation(v);
        }

        protected static void Add(List<float> o, Vector3 v) { o.Add(v.x); o.Add(v.y); o.Add(v.z); }

        /// <summary>The observation vector (ObservationSize values), in the hips' heading frame.</summary>
        public virtual void BuildObservations(List<float> o)
        {
            o.Clear();
            Quaternion toLocal = Quaternion.Inverse(Heading);
            Transform hips = body.Root.transform;

            // the command and the whole body (12)
            Add(o, toLocal * TargetDirection);                       // 3
            o.Add(TargetSpeed / RunSpeed);                           // 1
            o.Add(TargetSpeed <= 0f ? 1f : 0f);                      // 1: stand still
            Add(o, toLocal * body.AverageVelocity / RunSpeed);       // 3
            o.Add(hips.position.y / body.standingHipsHeight - 1f);   // 1
            Add(o, toLocal * hips.up);                               // 3: tilt of the hips

            // every part, relative to the hips, in the heading frame (15 each)
            foreach (Segment s in body.segments)
            {
                Transform t = s.rb.transform;
                Add(o, toLocal * (t.position - hips.position));
                Add(o, toLocal * s.rb.linearVelocity / 10f);
                Add(o, toLocal * s.rb.angularVelocity / 20f);
                Add(o, toLocal * t.up);
                Add(o, toLocal * t.forward);
            }

            // every joint: its rotation relative to the parent part, and its current strength (5 each)
            foreach (Segment s in body.segments)
            {
                if (s.joint == null) continue;
                Quaternion q = body.LocalRotation(s);
                o.Add(q.x); o.Add(q.y); o.Add(q.z); o.Add(q.w);
                o.Add(s.strength);
            }

            o.Add(body.FootOnGround(0) ? 1f : 0f);
            o.Add(body.FootOnGround(1) ? 1f : 0f);
            // where in the reference clip we are (0, 0 without one): the imitation reward depends on it
            float phase = Reference != null ? Reference.Phase * 2f * Mathf.PI : 0f;
            o.Add(Reference != null ? Mathf.Sin(phase) : 0f);
            o.Add(Reference != null ? Mathf.Cos(phase) : 0f);
            Clean(o);
        }

        protected static void Clean(List<float> o)
        {
            for (int i = 0; i < o.Count; i++) if (float.IsNaN(o[i]) || float.IsInfinity(o[i])) o[i] = 0f;
        }

        public override void OnActionReceived(ActionBuffers actions)
        {
            float energy = Move(actions);
            if (body.Fallen)
            {
                // In a match the body lies there until the match stands it up (HumanoidPlayer: GetUpAfter 1.5 s or more), and this agent keeps
                // being asked for decisions. Without this guard every one of them ended a 1-step episode with the fall penalty: measured, 18.9
                // completed episodes per fall, so a fall was punished about 19 times and most training "episodes" were flat-on-the-ground states.
                if (Commanded && fallReported) return;
                fallReported = true;
                FallPenalties++;
                SwitchOutcome(false);
                endedFall = true;
                AddReward(-fallPenalty);
                EndEpisode();                       // a real ending: no value is bootstrapped after a fall
                return;
            }
            fallReported = false;                   // upright again: the next fall counts
            if (FellBehind)
            {
                SwitchOutcome(false);
                endedBehind = true;
                AddReward(-fallPenalty);
                EndEpisode();
                return;
            }
            if (switchCheckAt > 0f && Time.fixedTime >= switchCheckAt) SwitchOutcome(true);
            UpdateCommand(Time.fixedDeltaTime);
            float reward = StepReward();
            if (Reference != null) reward = (1f - imitationWeight) * reward + imitationWeight * StepImitation();
            AddReward(reward - energy);
            if (!Commanded && TimeUp(StepCount)) EpisodeInterrupted();
        }

        /// <summary>Send the action to the muscles. Returns its energy cost: energyCost x the mean squared joint target.</summary>
        protected float Move(ActionBuffers actions)
        {
            IReadOnlyList<float> a = MapActions(new ActionList(actions.ContinuousActions));
            body.SetActions(a);
            float energy = 0f;
            int targets = body.TargetCount;
            for (int i = 0; i < targets; i++) energy += a[i] * a[i];
            return energyCost * energy / Mathf.Max(1, targets);
        }

        /// <summary>What the muscles get for the policy's action vector: the same numbers (the kicker overrides this to mirror them when it kicks with the left foot).</summary>
        protected virtual IReadOnlyList<float> MapActions(IReadOnlyList<float> actions) => actions;

        /// <summary>The per-decision reward in [0, 1]: speed match x facing x posture.</summary>
        public float StepReward()
        {
            Vector3 v = body.AverageVelocity;
            v.y = 0f;
            float speedMatch;
            float target = RewardSpeed;
            if (InTransition) speedMatch = Mathf.Exp(-2f * (v - TargetDirection * target).sqrMagnitude);   // smooth from 0 up
            else if (target <= 0f) speedMatch = Mathf.Exp(-2f * v.sqrMagnitude);           // standing: any drift costs
            else
            {
                // as in ML-Agents' Walker: the whole velocity vector, so sideways drift counts too
                float delta = Mathf.Clamp(Vector3.Distance(v, TargetDirection * target), 0f, target);
                speedMatch = Mathf.Pow(1f - Mathf.Pow(delta / target, 2f), 2f);
            }
            if (SpeedLinear > 0f)
            {
                float off = Vector3.Distance(v, TargetDirection * Mathf.Max(0f, target));
                speedMatch = Mathf.Lerp(speedMatch, Mathf.Clamp01(1f - off / WalkSpeed), SpeedLinear);
            }
            Transform head = body.Head != null ? body.Head : body.Root.transform;
            float facing = (Vector3.Dot(Flat(head.forward), TargetDirection) + 1f) * 0.5f;
            return speedMatch * facing * Posture();
        }

        /// <summary>Posture in [0, 1]: chest upright x head at its standing height. Bent over or crouched scores low.</summary>
        public float Posture()
        {
            Transform head = body.Head != null ? body.Head : body.Root.transform;
            Transform chest = body.Chest != null ? body.Chest : body.Root.transform;
            float upright = Mathf.Clamp01(Vector3.Dot(chest.up, Vector3.up));
            float ground = body.segments[0].contact != null ? body.segments[0].contact.groundHeight : 0f;
            float headHeight = Mathf.Clamp01((head.position.y - ground) / body.standingHeadHeight);
            return upright * headHeight;
        }

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            var a = actionsOut.ContinuousActions;
            for (int i = 0; i < a.Length; i++) a[i] = i < body.TargetCount ? 0f : 1f;   // hold the standing pose, full strength
        }

        /// <summary>Adapts ML-Agents' ActionSegment to IReadOnlyList without copying.</summary>
        readonly struct ActionList : IReadOnlyList<float>
        {
            readonly ActionSegment<float> s;
            public ActionList(ActionSegment<float> s) { this.s = s; }
            public float this[int i] => s[i];
            public int Count => s.Length;
            public IEnumerator<float> GetEnumerator() { for (int i = 0; i < s.Length; i++) yield return s[i]; }
            System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
        }
    }
}
