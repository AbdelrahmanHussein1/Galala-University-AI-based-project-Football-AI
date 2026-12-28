using System;
using System.Collections.Generic;
using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>How far the body jumped when it was put into a pose, summed over n times: per time, the mean and the largest joint rotation change (degrees),
    /// the largest part position change (cm) and the change of the hips' speed on the ground (m/s).</summary>
    [Serializable]
    public class PoseJumps
    {
        public int n;
        public float sumMeanJoint, sumMaxJoint, maxJoint, sumMaxPart, maxPart, sumSpeedStep;

        public void Add(float meanJoint, float mostJoint, float mostPart, float speedStep)
        {
            n++;
            sumMeanJoint += meanJoint; sumMaxJoint += mostJoint; sumMaxPart += mostPart; sumSpeedStep += speedStep;
            maxJoint = Mathf.Max(maxJoint, mostJoint); maxPart = Mathf.Max(maxPart, mostPart);
        }
    }

    /// <summary>One match's walk starts (HumanoidPlayer.Walk), counted with softStart on or off. starts: all of them. start.n: those of a body slower than
    /// snapWalkBelowSpeed (the ones a pose snap or a soft start moves), and only those are followed: checkedStarts (not cut off by a kick-off), of them
    /// walkingAfter (on its feet and over WalkInMinSpeed StartCheckSeconds later), fellWithin, stoodBy and kickedBy (told to stand, or kicking, by then).
    /// soft: started in the start clip. fallbacks (jumps in fallback): soft starts snapped after all. kicksFromStartClip: kicks taken over while the start
    /// clip was still on.</summary>
    [Serializable]
    public class WalkStartStats
    {
        public int starts, soft, fallbacks, checkedStarts, walkingAfter, fellWithin, stoodBy, kickedBy, kicksFromStartClip;
        public PoseJumps start = new PoseJumps(), fallback = new PoseJumps();
    }

    /// <summary>
    /// Heading changes the way the walker was trained to turn (motor_steer): one turn at a time, at most MaxTurn
    /// degrees, then Pause seconds of no turning (training gave a new heading about every 3 s). Steering straight at
    /// the ball every decision asked for continuous turns of 180 degrees and more, which training never did: 6 of 10
    /// walking falls in the first matches came in the middle of such a turn. A new turn also waits until the body
    /// heads within Settle degrees of the command: paced by the command alone, the command ran up to 170 degrees ahead
    /// of a lagging body. The body's heading is where it moves (TravelYaw), not where the hips face: the hips swing 15 to
    /// 20 degrees with every stride, and judged by them turns almost never started (players walked off the field).
    /// </summary>
    public class TrainedTurns
    {
        public float maxTurn, pause, settle = Settle;
        /// <summary>Degrees the body may trail the command before a new turn starts (static so the approach drill can screen other values).</summary>
        public static float Settle = 30f;
        float doneAt = float.NegativeInfinity;

        public TrainedTurns(float maxTurn, float pause) { this.maxTurn = maxTurn; this.pause = pause; }

        public void Reset() => doneAt = float.NegativeInfinity;

        /// <summary>No new turn for Pause seconds from now (a walk just started).</summary>
        public void Hold(float now) => doneAt = now;

        /// <summary>The walker's next goal heading to head toward wantYaw, or null to leave it as it is.</summary>
        public float? Next(float commandYaw, float goalYaw, float wantYaw, float now, float bodyYaw = float.NaN)
        {
            if (Mathf.Abs(Mathf.DeltaAngle(commandYaw, goalYaw)) > 1f) { doneAt = now; return null; }   // finish this turn
            if (now - doneAt < pause) return null;
            if (!float.IsNaN(bodyYaw) && Mathf.Abs(Mathf.DeltaAngle(bodyYaw, commandYaw)) > settle) return null;   // let the body catch up
            float want = Mathf.DeltaAngle(commandYaw, wantYaw);
            if (Mathf.Abs(want) < 2f) return null;
            return Mathf.Repeat(commandYaw + Mathf.Clamp(want, -maxTurn, maxTurn), 360f);
        }
    }

    /// <summary>
    /// One physical player in a match (HumanoidMatch): a humanoid body with two learned skills on child objects, the
    /// walker (motor_steer: walk, turn, start, stop) and the kicker (motor_kick: pass, shoot). One skill runs at a
    /// time. The football brain commands it through IFootballPlayer; the player keeps the skills inside what they were
    /// trained for (TrainedTurns; a kick only from where kick training started, CanKick) and runs a kick to its end.
    /// There is no learned get-up yet: a player down for GetUpAfter seconds is stood back up where it lies, in the
    /// idle clip's pose, once nobody is within StandUpClearance (or after MaxDownTime).
    /// </summary>
    public class HumanoidPlayer : MonoBehaviour, IFootballPlayer, IMeetsRollingBall
    {
        public HumanoidBody body;
        public HumanoidAgent walker;
        public HumanoidKickAgent kicker;
        [Tooltip("End a kick that is still untouched HumanoidKickAgent.NoTouchWindow seconds after it began (otherwise it waits for the 7 s timeout).")]
        public bool endStuckKicks = true;
        public Team team;
        [Tooltip("The kicker takes over from a walk (motor_kick_seed7 and later); off: only from the kick clip's own start (seed6).")]
        public bool walkInKicks = true;

        public const float GetUpAfter = 1.5f;
        public const float MaxDownTime = 6f;
        public const float StandUpClearance = 1.5f;
        public const float WalkerDriftMemory = 3f, WalkerSwitchGrace = 2f;
        public static float TurnRate = 60f;               // degrees per second, as in training (motor_steer.yaml)
        public static float MaxTurn = 90f;                // degrees per turn, as in training (motor_max_turn)
        /// <summary>A heading change of more than BigTurnAngle degrees may start after only BigTurnPause seconds, with the body BigTurnSettle degrees behind (0 angle: off).
        /// Small corrections keep PauseBetweenTurns: turning again soon after every correction cost kick accuracy (docs/MOTOR_SKILLS.md, "Which part costs the kick quality").</summary>
        public static float BigTurnAngle = 0f, BigTurnPause = 0.5f, BigTurnSettle = 30f;
        public static float PauseBetweenTurns = 0.5f;     // with the body caught up (TrainedTurns.Settle)
        public const float KickTimeout = 7f;             // seconds: a walk-in of 4 m, the kick and the balance after it
        public const float KickAbandonDistance = 1f;     // metres the ball may move (someone else's touch) before the kick is off
        // where a kick may start (HumanoidKickAgent): the kick clip's own start ...
        public const float KickSpotTolerance = 0.8f, KickHeadingTolerance = 45f;
        // ... or a walk-in, as in motor_kick_seed7's training (kick_walk_in_min/max/angle: 0.3 to 1.2 m, 30 degrees,
        // facing the ball +-30 degrees), with a little margin
        public const float WalkInMin = 0.3f, WalkInMax = 1.6f, WalkInAngle = 40f, WalkInFacing = 35f;
        /// <summary>Soft touches (an asked ball speed under TouchSpeedMax) may start from a wider window, the one motor_kick_touch_v1 trained on.
        /// Off by default: with TouchKicks false nothing asks for or counts one.</summary>
        public static bool TouchKicks = false;
        /// <summary>Which foot a kick may use: Right (the trained one), Left (the same network mirrored, HumanoidMirror), or Both: the right foot if it can kick from where
        /// the player is, otherwise the left. Right until the left foot has been measured (experiments/humanoid_match/run_drill_feet.sh).</summary>
        public enum FootMode { Right, Left, Both }
        public static FootMode Feet = FootMode.Right;
        public const float TouchSpeedMax = 4.5f;
        /// <summary>
        /// Walk on after a kick instead of standing: with FlowOut on a kick ends FlowOutDelay seconds after the kicker has measured its score (so
        /// EvaluateAfter + FlowOutDelay after the first touch, not EvaluateAfter + 1.5 s of balancing), and the walker takes over already walking
        /// (UseWalkerMoving) instead of standing in the idle clip. On by default (adopted 2026-12-21 after the official 3x20 passed every gate with FlowKick and
        /// motor_kick_flow_v1). Set it false to get the old ending: the kick then ends as before, with the player standing.
        /// </summary>
        public static bool FlowOut = true;
        /// <summary>Seconds after the score is measured (HumanoidKickAgent.EvaluateAfter past the first touch) that a FlowOut kick ends: long enough that the kicker's own
        /// decisions (every 5th step, 0.1 s) have measured the kick first, short enough that the body is still moving.</summary>
        public static float FlowOutDelay = 0.3f;
        public static float TouchWalkInMax = 2.2f, TouchWalkInAngle = 55f, TouchWalkInFacing = 70f;
        // ... and only while walking: every walk-in in training started at walking speed. Kicks started standing next to
        // the ball (the clip-start rule) bumped it (score 0) or fell in the match.
        public const float WalkInMinSpeed = 0.8f;

        /// <summary>The rolling-ball kick (rollkick): the fastest roll this player is asked to kick; 0 (default): off, as before. On, its kick window is
        /// judged at, and its kick clip placed on, the point where it will meet the ball (HumanoidKickAgent.MeetingPoint).</summary>
        [System.NonSerialized] public float rollKickMax;
        /// <summary>With rollKickMax above 0: the kick clip is also aimed again after its release (HumanoidKickAgent.reaimRollingBall). Off by default.</summary>
        [System.NonSerialized] public bool rollReaim;
        Vector3 rollingAtKick;                              // the ball's velocity when a meeting-point kick started; zero otherwise

        /// <summary>rollkick on and the ball rolling: where this player would meet it, kicking it toward target at ballSpeed.</summary>
        public bool TryMeet(Vector3 ballPosition, Vector3 velocity, Vector3 target, float ballSpeed, out Vector3 point)
        {
            point = ballPosition;
            velocity.y = 0f;
            if (rollKickMax <= 0f || velocity.magnitude < HumanoidKickAgent.RollStillSpeed) return false;
            MotionClip clip = kicker.ClipFor(ballSpeed, Feet == FootMode.Left);
            if (clip == null) return false;
            point = HumanoidKickAgent.MeetingPoint(Hips, ballPosition, velocity, target, clip, walkInKicks ? HumanoidKickAgent.WalkInStartTime : 0f);
            return true;
        }

        public bool Kicking => kicker != null && kicker.gameObject.activeSelf;
        public bool Down => downSince >= 0f;
        /// <summary>Falls in this match (for the match statistics).</summary>
        public int Falls { get; private set; }
        /// <summary>Falls by what the player was doing: "Kick", or the walker's clip ("Walk", "Idle", "Stop").</summary>
        public readonly Dictionary<string, int> FallsDuring = new Dictionary<string, int>();
        /// <summary>Where the ball lay when the current kick started.</summary>
        public Vector3 KickFrom { get; private set; }
        /// <summary>Set by the match: may this fallen player stand up now? (Not with someone right next to it.)</summary>
        public Func<HumanoidPlayer, bool> MayStandUp;

        public event Action<IFootballPlayer, KickOutcome> KickEnded;

        readonly TrainedTurns turns = new TrainedTurns(MaxTurn, PauseBetweenTurns);
        readonly KickFlowRecorder flow = new KickFlowRecorder();   // hip speed around each kick (KickFlow)
        float downSince = -1f;
        bool kickIsPass, captured;
        Vector3 capturedPosition, capturedVelocity;
        public event Action<HumanoidPlayer, bool, bool> StrikeStarted;
        public bool SelectedLeft => Feet == FootMode.Left || (Feet == FootMode.Both && chosenLeft);
        bool? preferredFoot;
        public void ForgetFoot() => preferredFoot = null;
        bool chosenLeft;          // the foot CanKick last accepted (Feet == Both); Kick uses it
        /// <summary>The current (or last) kick used the left foot.</summary>
        public bool LastKickLeft { get; private set; }

        public Vector3 Hips { get { Vector3 h = body.Root.position; h.y = 0f; return h; } }
        public float Yaw { get { Vector3 f = body.Root.transform.forward; f.y = 0f; return Quaternion.LookRotation(f.sqrMagnitude < 1e-6f ? Vector3.forward : f).eulerAngles.y; } }

        Team IFootballPlayer.Team => team;
        public string Name => name;
        public Vector3 Position => Hips;
        /// <summary>The direction the body moves in while walking (steadier than the hips, which swing with each stride); the hips' heading when slow.</summary>
        public float TravelYaw { get { Vector3 v = Velocity; return v.magnitude > 0.5f ? Quaternion.LookRotation(v).eulerAngles.y : Yaw; } }
        public Vector3 Velocity { get { Vector3 v = body.AverageVelocity; v.y = 0f; return v; } }
        public bool Busy => Kicking;
        public Vector3 StrikeTarget { get; private set; }
        public bool CarryIntent { get; set; }
        public bool Passing => Kicking && kickIsPass;
        /// <summary>What the player was doing at its last fall: "Kick", or the walker's clip.</summary>
        public string LastFallActivity { get; private set; } = "-";

        /// <summary>Diagnostics: one line per fall, "activity, seconds since this player last got up (-1 = never), seconds in the current clip, previous clip,
        /// speed (m/s) when the clip switched, distance to the ball". Shared by all players; cleared by the caller.</summary>
        public static readonly List<string> FallLog = new List<string>();
        /// <summary>What the player is doing now: "Kick", "Down", or the walker's clip ("Walk", "Idle", "Stop").</summary>
        public string Activity => Kicking ? "Kick" : Down ? "Down" : clipNow;
        float lastGetUp = -1f;
        string clipNow = "-", clipBefore = "-";
        float clipSince, speedAtSwitch;

        void Awake()
        {
            walker.Commanded = true;
            kicker.Commanded = true;
            walker.TurnRate = TurnRate;
            // as in motor_steer.yaml: the walk clip eases back toward the body over 3 s, and stays with it for 2 s after a
            // stand/walk switch. A commanded walker reads no training settings, and without these the clip ran away from
            // the body: in the match, walkers walked in place facing up to 90 degrees off their command, and fell.
            walker.DriftMemory = WalkerDriftMemory;
            walker.SwitchGrace = WalkerSwitchGrace;
            walker.MaxStep = 0;
            kicker.MaxStep = 0;
        }

        /// <summary>Put the player standing at a point, facing yawDegrees, walking skill on.</summary>
        public void Place(Vector3 feet, float yawDegrees)
        {
            if (Kicking) kicker.gameObject.SetActive(false);
            flow.Cancel();                                  // a teleport is not part of a kick's flow
            ForgetStart();
            StandAt(feet, yawDegrees);
            downSince = -1f;
            UseWalker();
        }

        /// <summary>
        /// Stand the body up in the idle clip's pose, as every training episode started (reference state
        /// initialization). The build pose (ResetPose) is one the walker never saw: placed in it, players fell
        /// within seconds, were stood up in it again, and fell again.
        /// </summary>
        void StandAt(Vector3 feet, float yawDegrees)
        {
            MotionClip idle = walker.IdleClip;
            if (idle != null) body.SetPose(new MotionReference(idle, feet, yawDegrees, 0f), feet.y);
            else body.ResetPose(feet, yawDegrees);
        }

        /// <summary>Switch to the walking skill, standing where the body is.</summary>
        public void UseWalker()
        {
            lastSwitch = float.NegativeInfinity;
            kicker.gameObject.SetActive(false);
            walker.gameObject.SetActive(true);
            walker.BeginStanding();
            turns.Reset();
        }

        /// <summary>
        /// Switch to the walking skill straight from a kick, already walking (FlowOut): the walk clip is picked up at the moment closest to the kick clip's
        /// pose, facing where the body travels, at walking speed, and the body is put into that pose only when it has slowed below snapWalkBelowSpeed (the
        /// rule Walk uses, counted as a pose snap). A body still moving just keeps going and the clip follows it (SwitchGrace). Without a walk clip: UseWalker.
        /// WalkStarts is not counted: it counts walks started from standing, and this player never stood.
        /// </summary>
        public void UseWalkerMoving()
        {
            MotionClip walk = walker.WalkClip;
            if (walk == null) { UseWalker(); return; }
            MotionReference kick = kicker.Reference;          // the pose the body is in: SwitchClip takes the walk clip from the moment closest to it
            kicker.gameObject.SetActive(false);
            walker.gameObject.SetActive(true);
            if (kick != null) walker.Reference = kick;
            walker.CommandYaw = walker.GoalYaw = TravelYaw;   // where the body moves (the hips' heading when slow), as Walk uses the body's heading
            turns.Hold(Time.fixedTime);                       // the next turn after a pause
            walker.SwitchClip(walk);                          // TargetSpeed becomes the walking speed, so the brain's Stand works after MinDwell
            if (Velocity.magnitude < snapWalkBelowSpeed) { body.SetPose(walker.Reference, walker.Reference.Ground); KickFlow.PoseSnaps++; }
            lastSwitch = Time.fixedTime;                      // no Stand (or Walk) within MinDwell, as after any other switch
        }

        /// <summary>How far on (fraction of the walk clip's length) the mirrored walk clip is when a left walk-in kick takes over: half a cycle, as the legs swap
        /// over half a stride, so the mirrored pose is the one closest to the body's own. In the kick trial the left hand-over from the walker's own walk pose
        /// scored 0.33 (angle error 62 deg) against 0.80 for the right one; the left foot in the mirrored walk pose scored 0.85 (E0, phase as C0).</summary>
        public static float LeftHandOverPhaseShift = 0.5f;

        /// <summary>Switch to the kicking skill: kick the ball toward target at ballSpeed (walkIn: from a walk, as in seed7's training).</summary>
        public void UseKicker(Vector3 target, float ballSpeed, bool walkIn = false, bool left = false)
        {
            LastKickLeft = left;
            flow.Cancel();                                  // a window still open belongs to the previous kick
            MotionReference walking = walker.Reference;
            softAt = -1f;
            // a start clip still on is a walk too (softStart: without it the old rule had the walk clip here from the first moment)
            bool starting = walking != null && walking.clip.IsTransition && walking.clip.Starts;
            if (walkIn && walking != null && (walking.clip == walker.WalkClip || starting))
            {
                // the walk clip's pose at this moment of the stride, here, facing where the body faces: kick training's
                // walk-in start (PlaceWalkIn). Handed over from the walker's own gait, the kicker walked past the spot and
                // stood beside the ball.
                float ground = walking.Ground;
                MotionClip clip = walker.WalkClip;
                float time = starting ? walking.Phase * clip.Length : walking.Time;
                if (starting) StartStats.kicksFromStartClip++;
                if (left)
                {
                    // the left kicker sees the mirror image of the body, and the mirror image of the walker's own walk pose is a pose the network never
                    // trained on (the clip is not symmetric: kick trial, kicktrial_feet.txt D 0.33 / D0 0.45 / F0 0.32 against C 0.80 / C0 0.81 / E0 0.85).
                    // So the body goes into the mirrored walk clip, half a stride on (the legs swap), the nearest pose to the one it is in.
                    clip = HumanoidMirror.Mirrored(clip);
                    time = Mathf.Repeat(time + LeftHandOverPhaseShift * clip.Length, clip.Length);
                }
                body.SetPose(new MotionReference(clip, new Vector3(Hips.x, ground, Hips.z), Yaw, time), ground);
                KickFlow.PoseSnaps++;
            }
            walker.gameObject.SetActive(false);
            kicker.gameObject.SetActive(true);
            KickFrom = kicker.ball.Position;
            captured = false;
            kicker.meetRollingBall = rollKickMax > 0f;
            kicker.reaimRollingBall = kicker.meetRollingBall && rollReaim;
            rollingAtKick = Vector3.zero;
            if (rollKickMax > 0f)
            {
                Vector3 v = kicker.ball.Rb.linearVelocity;
                v.y = 0f;
                if (v.magnitude >= HumanoidKickAgent.RollStillSpeed) rollingAtKick = v;
            }
            kicker.StartKick(target, ballSpeed, 0f, walkIn, left);
        }

        // ---- IFootballPlayer commands (ignored while kicking or down) ----

        public void Steer(float yawDegrees)
        {
            if (Busy || Down) return;
            turns.maxTurn = MaxTurn; turns.pause = PauseBetweenTurns; turns.settle = TrainedTurns.Settle;
            if (BigTurnAngle > 0f && Mathf.Abs(Mathf.DeltaAngle(walker.CommandYaw, yawDegrees)) > BigTurnAngle) { turns.pause = BigTurnPause; turns.settle = BigTurnSettle; }
            walker.TurnRate = TurnRate;
            float? goal = turns.Next(walker.CommandYaw, walker.GoalYaw, yawDegrees, Time.fixedTime, TravelYaw);
            if (goal.HasValue) walker.GoalYaw = goal.Value;
        }

        /// <summary>
        /// Walk. From standing, the body is put straight into the walk clip's pose (at the moment of the stride closest
        /// to its current pose, facing where it faces, moving at walking speed), as every moving training episode
        /// started: the steering walker rarely gets going from the idle clip by itself (in the match, 3 of 4 standing
        /// players told to walk stood still while the clip walked away; started mid-stride, all 4 walked at 1.5 m/s).
        /// </summary>
        public void Walk()
        {
            if (Busy || Down || walker.TargetSpeed > 0f || Time.fixedTime - lastSwitch < MinDwell) return;
            lastSwitch = Time.fixedTime;
            MotionClip walk = walker.WalkClip;
            if (walk == null) { walker.Walk(); return; }
            walker.CommandYaw = walker.GoalYaw = Yaw;             // the body's heading; the next turn after a pause
            turns.Hold(Time.fixedTime);
            walker.SwitchClip(walk);
            softAt = -1f;
            if (startCheckAt >= 0f) FinishStartCheck(false);        // the last start, cut short by a stand
            StartStats.starts++;
            if (Velocity.magnitude < snapWalkBelowSpeed)
            {
                RememberPose();
                if (softStart > 0f && SoftStart()) { StartStats.soft++; softAt = Time.fixedTime; }
                else body.SetPose(walker.Reference, walker.Reference.Ground);
                KickFlow.PoseSnaps++;
                AddJump(StartStats.start);
                startCheckAt = Time.fixedTime + StartCheckSeconds;
                stoodSince = kickedSince = false;
            }
            WalkStarts++;
        }

        // ---- the softer walk start (HumanoidMatch.softStart), and what every walk start does to the body ----

        /// <summary>
        /// Above 0: a body Walk would snap into the walk pose goes instead into a made start clip (TransitionClips: StartWalk, the one of the two whose pose is
        /// nearer the body's), at the first moment of it where the clip's hips move this fast (m/s), moving as the clip moves; the walk clip takes over at its
        /// end (HumanoidAgent.UpdateCommand). The walker is commanded to walk at once, as in the clips' training. 0: off.
        /// </summary>
        [NonSerialized] public float softStart;
        /// <summary>A soft start still slower than SoftFallbackSpeed (m/s) after SoftFallbackSeconds gets one ordinary snap.</summary>
        public const float SoftFallbackSpeed = 0.4f, SoftFallbackSeconds = 1.5f, StartCheckSeconds = 2f;
        /// <summary>Where this player's walk starts are counted (the match's statistics, HumanoidMatchStats.walkStart).</summary>
        [NonSerialized] public WalkStartStats StartStats = new WalkStartStats();
        float softAt = -1f, startCheckAt = -1f, speedBefore;
        bool stoodSince, kickedSince;
        readonly List<Vector3> partsBefore = new List<Vector3>();
        readonly List<Quaternion> turnsBefore = new List<Quaternion>();

        /// <summary>The first moment of a clip at which its hips move at least this fast on the ground, or -1.</summary>
        public static float TimeAtHipSpeed(MotionClip clip, float speed)
        {
            var now = new Vector3[clip.segmentCount]; var next = new Vector3[clip.segmentCount];
            var turns = new Quaternion[clip.segmentCount];
            for (int f = 0; f < clip.FrameCount; f++)
            {
                float time = f / clip.frameRate;
                clip.Sample(time, now, turns);
                clip.Sample(time + MotionReference.Delta, next, turns);
                Vector3 moved = next[0] - now[0];
                moved.y = 0f;
                if (moved.magnitude >= speed * MotionReference.Delta) return time;
            }
            return -1f;
        }

        bool SoftStart()
        {
            float ground = walker.Reference.Ground;
            Vector3 at = new Vector3(Hips.x, ground, Hips.z);
            MotionReference nearest = null;
            float least = float.MaxValue;
            foreach (MotionClip clip in walker.StartClips)
            {
                float time = TimeAtHipSpeed(clip, softStart);
                if (time < 0f) continue;
                var pose = new MotionReference(clip, at, walker.CommandYaw, time);
                float cost = 0f;
                for (int i = 0; i < body.segments.Count; i++)
                {
                    int p = body.Parent(i);
                    if (p < 0) continue;
                    float angle = Quaternion.Angle(Quaternion.Inverse(body.segments[p].rb.rotation) * body.segments[i].rb.rotation,
                                                   Quaternion.Inverse(pose.Rotations[p]) * pose.Rotations[i]);
                    cost += angle * angle;
                }
                if (cost < least) { least = cost; nearest = pose; }
            }
            if (nearest == null) return false;
            walker.Reference = nearest;
            body.SetPose(nearest, ground);
            return true;
        }

        float HipSpeed { get { Vector3 v = body.segments[0].rb.linearVelocity; v.y = 0f; return v.magnitude; } }

        void RememberPose()
        {
            partsBefore.Clear(); turnsBefore.Clear();
            foreach (Segment s in body.segments) { partsBefore.Add(s.rb.position); turnsBefore.Add(s.rb.rotation); }
            speedBefore = HipSpeed;
        }

        void AddJump(PoseJumps into)
        {
            float sum = 0f, mostJoint = 0f, mostPart = 0f;
            int joints = 0;
            for (int i = 0; i < body.segments.Count; i++)
            {
                mostPart = Mathf.Max(mostPart, Vector3.Distance(partsBefore[i], body.segments[i].rb.position));
                int p = body.Parent(i);
                if (p < 0) continue;
                float angle = Quaternion.Angle(Quaternion.Inverse(turnsBefore[p]) * turnsBefore[i],
                                               Quaternion.Inverse(body.segments[p].rb.rotation) * body.segments[i].rb.rotation);
                sum += angle;
                mostJoint = Mathf.Max(mostJoint, angle);
                joints++;
            }
            into.Add(sum / Mathf.Max(1, joints), mostJoint, mostPart * 100f, Mathf.Abs(HipSpeed - speedBefore));
        }

        void WatchStart()
        {
            if (body.Fallen)
            {
                softAt = -1f;
                if (startCheckAt >= 0f) FinishStartCheck(true);
                return;
            }
            if (startCheckAt >= 0f)
            {
                if (Kicking) kickedSince = true;
                else if (walker.TargetSpeed <= 0f) stoodSince = true;
                if (Time.fixedTime >= startCheckAt - 1e-4f) FinishStartCheck(false);
            }
            if (softAt >= 0f && Time.fixedTime - softAt >= SoftFallbackSeconds - 1e-4f)
            {
                softAt = -1f;
                if (Kicking || Down || walker.TargetSpeed <= 0f || Velocity.magnitude >= SoftFallbackSpeed) return;
                RememberPose();
                walker.CommandYaw = walker.GoalYaw = Yaw;           // one ordinary snap, as Walk does it
                turns.Hold(Time.fixedTime);
                walker.SwitchClip(walker.WalkClip);
                body.SetPose(walker.Reference, walker.Reference.Ground);
                KickFlow.PoseSnaps++;
                lastSwitch = Time.fixedTime;
                StartStats.fallbacks++;
                AddJump(StartStats.fallback);
            }
        }

        void FinishStartCheck(bool fell)
        {
            startCheckAt = -1f;
            StartStats.checkedStarts++;
            if (fell) StartStats.fellWithin++;
            else if (Velocity.magnitude > WalkInMinSpeed) StartStats.walkingAfter++;
            if (stoodSince) StartStats.stoodBy++;
            if (kickedSince) StartStats.kickedBy++;
        }

        /// <summary>A teleport (a kick-off): what was being followed is over, uncounted.</summary>
        public void ForgetStart() => softAt = startCheckAt = -1f;

        /// <summary>
        /// A walk start snaps the body into the walk clip's pose only when it moves slower than this (m/s); a body still moving
        /// (a stop that has not finished) just switches clip and keeps going. Infinity = always snap (the original rule). 0.8 adopted: 6 interleaved
        /// block pairs of 12 matches, kick score +0.053 [+0.012, +0.084], goals +1.7 [+0.43, +3.2], walk falls 273 -> 216 (ab_snap_*).
        /// Why: 29 of 48 walk falls came within 2 s of a walk start, with the body still moving at a median 1.5 m/s (fall_log2.csv).
        /// </summary>
        public static float snapWalkBelowSpeed = 0.8f;

        /// <summary>Times this player was put into a walk from standing (for the match statistics).</summary>
        public int WalkStarts { get; private set; }
        /// <summary>Stand (from a walk: the stop clip, then the idle clip). Not within MinDwell seconds of starting to walk.</summary>
        public void Stand()
        {
            if (Busy || Down || walker.TargetSpeed <= 0f || Time.fixedTime - lastSwitch < MinDwell) return;
            walker.Stand();
            lastSwitch = Time.fixedTime;
        }

        /// <summary>
        /// Seconds a player keeps walking or standing before it switches again. Training switched about every 10 s; a
        /// brain blocked one decision and clear the next switched every 0.2 s, and every switch risks a fall.
        /// </summary>
        public const float MinDwell = 1f;
        float lastSwitch = float.NegativeInfinity;

        /// <summary>Diagnostics (off by default): for a player within 3 m of the ball that asks CanKick, which checks failed ("slow", "tooClose", "tooFar",
        /// "offLine", "facing", joined with +; "ok" when none). GateReasons counts every such call, GateReasonsStuck those after the player has
        /// been within 3 m of the ball for over 6 s without a kick. Shared by all players; cleared by the caller.</summary>
        public static bool TraceGate;
        public static readonly Dictionary<string, int> GateReasons = new Dictionary<string, int>();
        public static readonly Dictionary<string, int> GateReasonsStuck = new Dictionary<string, int>();
        /// <summary>One CSV line per stuck check (at most 6000): "facingDeg,offLineDeg,extraMetres,speed,ballDist,distToBackSpot".</summary>
        public static readonly List<string> GateSamples = new List<string>();
        float nearSince = -1f, nearLast = -1f;

        /// <summary>
        /// Could this player kick from where it is? Which clip's kick spot counts follows Feet: the right foot's (as always), the left foot's (the mirrored
        /// clip), or Both: the right foot's first, then the left's. The foot that passed is remembered (chosenLeft) for the Kick that follows.
        /// The gate trace (TraceGate) stays about the right foot's spot.
        /// </summary>
        public bool CanKick(Vector3 ballPosition, Vector3 target, float ballSpeed)
        {
            MotionClip clip = kicker.ClipFor(ballSpeed);
            bool touch = TouchKicks && ballSpeed < TouchSpeedMax;
            bool free = !Busy && !Down && (!walkInKicks || Velocity.magnitude >= WalkInMinSpeed);
            bool ok = false;
            chosenLeft = false;
            // rollkick: each foot's window is judged where its clip would meet the ball; off (or a still ball): where the ball was given
            Vector3 At(MotionClip c)
            {
                if (rollKickMax <= 0f || c == null) return ballPosition;
                Vector3 v = kicker.ball.Rb.linearVelocity;
                v.y = 0f;
                if (v.magnitude < HumanoidKickAgent.RollStillSpeed) return ballPosition;
                return HumanoidKickAgent.MeetingPoint(Hips, kicker.ball.Position, v, target, c, walkInKicks ? HumanoidKickAgent.WalkInStartTime : 0f);
            }
            if (free)
            {
                if (Feet != FootMode.Left) ok = CanKickFrom(Hips, Yaw, clip, At(clip), target, walkInKicks, touch);
                if (Feet != FootMode.Right)
                {
                    MotionClip left = kicker.ClipFor(ballSpeed, true);
                    bool leftOK = CanKickFrom(Hips, Yaw, left, At(left), target, walkInKicks, touch);
                    float Cost(MotionClip c)
                    {
                        Vector3 at = At(c);
                        Vector3 spot = HumanoidKickAgent.KickSpot(c, at, Quaternion.LookRotation(target - at).eulerAngles.y, HumanoidKickAgent.WalkInStartTime);
                        Vector3 delta = spot - Hips; delta.y = 0;
                        return delta.magnitude + Vector3.Angle(Quaternion.Euler(0, Yaw, 0) * Vector3.forward, delta) / 90f
                            + Vector3.Angle(at - Hips, target - spot) / 180f;
                    }
                    chosenLeft = leftOK && (!ok || (preferredFoot ?? (left != null && clip != null && Cost(left) + 0.15f < Cost(clip))));
                    ok |= leftOK;
                    if (ok) preferredFoot = chosenLeft;
                }
            }
            if (TraceGate && !Busy && !Down) TraceKickGate(clip, ballPosition, target, ok);
            return ok;
        }

        void TraceKickGate(MotionClip clip, Vector3 ball, Vector3 target, bool ok)
        {
            float now = Time.fixedTime;
            if (Vector3.Distance(Hips, new Vector3(ball.x, 0f, ball.z)) >= 3f || ok) { nearSince = -1f; if (!ok) return; }
            if (nearSince < 0f || now - nearLast > 1f) nearSince = now;
            nearLast = now;
            var flags = new List<string>();
            if (walkInKicks && Velocity.magnitude < WalkInMinSpeed) flags.Add("slow");
            Vector3 hips = Hips, bl = new Vector3(ball.x, 0f, ball.z), tg = new Vector3(target.x, 0f, target.z);
            Vector3 kickDirection = (tg - bl).sqrMagnitude > 1e-6f ? (tg - bl).normalized : Vector3.forward;
            float kickYaw = Quaternion.LookRotation(kickDirection).eulerAngles.y;
            Vector3 spot = clip != null ? HumanoidKickAgent.KickSpot(clip, bl, kickYaw, HumanoidKickAgent.WalkInStartTime) : bl - kickDirection;
            Vector3 back = spot - bl, offset = hips - bl;
            float extra = offset.magnitude - back.magnitude;
            if (extra < WalkInMin) flags.Add("tooClose"); else if (extra > WalkInMax) flags.Add("tooFar");
            float lineAngle = Vector3.Angle(offset, back.sqrMagnitude > 1e-6f ? back : -kickDirection);
            float facingAngle = Mathf.Abs(Mathf.DeltaAngle(Yaw, Quaternion.LookRotation(-offset).eulerAngles.y));
            if (lineAngle > WalkInAngle) flags.Add("offLine");
            if (facingAngle > WalkInFacing) flags.Add("facing");
            if (!ok && now - nearSince > 6f && GateSamples.Count < 6000)
                GateSamples.Add($"{facingAngle:0},{lineAngle:0},{extra:0.0},{Velocity.magnitude:0.0},{offset.magnitude:0.0},{Vector3.Distance(hips, spot):0.0}");
            string key = flags.Count == 0 ? "ok" : string.Join("+", flags);
            GateReasons[key] = (GateReasons.TryGetValue(key, out int n) ? n : 0) + 1;
            if (!ok && now - nearSince > 6f) GateReasonsStuck[key] = (GateReasonsStuck.TryGetValue(key, out int m) ? m : 0) + 1;
        }

        public void Kick(Vector3 target, float ballSpeed, bool pass)
        {
            if (Busy || Down) return;
            kickIsPass = pass;
            StrikeTarget = target;
            StrikeStarted?.Invoke(this, pass, TouchKicks && ballSpeed < TouchSpeedMax);
            ForgetFoot();
            // the foot CanKick accepted (the brain asks CanKick just before every Kick); with Feet == Left always the left
            UseKicker(target, ballSpeed, walkInKicks, Feet == FootMode.Left || (Feet == FootMode.Both && chosenLeft));
        }

        /// <summary>
        /// Could a player with its hips at hips, facing yaw, kick a ball lying at ball toward target with this clip?
        /// Without walkIn: near the kick spot facing the kick direction (the kick clip's own start, seed6). With walkIn:
        /// where motor_kick_seed7 started its walk-in episodes: WalkInMin to WalkInMax metres further back than the
        /// kick spot, up to WalkInAngle degrees off the kick line, facing the ball within WalkInFacing degrees.
        /// </summary>
        public static bool CanKickFrom(Vector3 hips, float yaw, MotionClip clip, Vector3 ball, Vector3 target, bool walkIn, bool touch = false)
        {
            hips.y = 0f; ball.y = 0f; target.y = 0f;
            Vector3 kickDirection = (target - ball).sqrMagnitude > 1e-6f ? (target - ball).normalized : Vector3.forward;
            float kickYaw = Quaternion.LookRotation(kickDirection).eulerAngles.y;
            Vector3 spot = clip != null ? HumanoidKickAgent.KickSpot(clip, ball, kickYaw, walkIn ? HumanoidKickAgent.WalkInStartTime : 0f) : ball - kickDirection;
            if (!walkIn) return Vector3.Distance(hips, spot) < KickSpotTolerance && Mathf.Abs(Mathf.DeltaAngle(yaw, kickYaw)) < KickHeadingTolerance;
            Vector3 back = spot - ball, offset = hips - ball;
            float extra = offset.magnitude - back.magnitude;
            if (extra < WalkInMin || extra > (touch ? TouchWalkInMax : WalkInMax)) return false;
            if (Vector3.Angle(offset, back.sqrMagnitude > 1e-6f ? back : -kickDirection) > (touch ? TouchWalkInAngle : WalkInAngle)) return false;
            float toBall = Quaternion.LookRotation(-offset).eulerAngles.y;
            return Mathf.Abs(Mathf.DeltaAngle(yaw, toBall)) <= (touch ? TouchWalkInFacing : WalkInFacing);
        }

        void FixedUpdate()
        {
            bool struck = Kicking && kicker.ball.Touched && kicker.ball.body == body;
            flow.Sample(Time.fixedTime, Velocity.magnitude, Time.fixedDeltaTime, Kicking, struck, struck ? kicker.ball.FirstTime : 0f);
            WatchStart();
            if (!body.Fallen)
            {
                string clip = Kicking ? "Kick" : walker.Reference != null ? walker.Reference.clip.name : "-";
                if (clip != clipNow) { clipBefore = clipNow; clipNow = clip; clipSince = Time.fixedTime; speedAtSwitch = Velocity.magnitude; }
                downSince = -1f;
                if (Kicking) WatchKick();
                return;
            }
            if (!Down)
            {
                downSince = Time.fixedTime;
                Falls++;
                string doing = Kicking ? "Kick" : walker.Reference != null ? walker.Reference.clip.name : "-";
                FallsDuring[doing] = (FallsDuring.TryGetValue(doing, out int n) ? n : 0) + 1;
                LastFallActivity = doing;
                var inv = System.Globalization.CultureInfo.InvariantCulture;
                Vector3 ballAt = kicker.ball.Position; ballAt.y = 0f;
                FallLog.Add(string.Join(",", doing, (lastGetUp < 0f ? -1f : Time.fixedTime - lastGetUp).ToString("0.00", inv),
                    (Time.fixedTime - clipSince).ToString("0.00", inv), clipBefore, speedAtSwitch.ToString("0.00", inv),
                    Vector3.Distance(ballAt, Hips).ToString("0.00", inv)));
                if (Kicking) EndKick();
                return;
            }
            float down = Time.fixedTime - downSince;
            if (down < GetUpAfter) return;
            if (down < MaxDownTime && MayStandUp != null && !MayStandUp(this)) return;
            StandAt(ScriptedFootballBrain.ClampToField(Hips), Yaw);   // no get-up skill yet: stand back up where it lies (on the field)
            downSince = -1f;
            lastGetUp = Time.fixedTime;
            UseWalker();
        }

        void WatchKick()
        {
            BallTouch ball = kicker.ball;
            if (!captured && kicker.KickMeasured)
            {
                captured = true;
                capturedPosition = ball.Position;
                capturedVelocity = ball.Rb.linearVelocity;
            }
            bool touched = ball.Touched && ball.body == body;
            // rollkick: the ball is meant to roll on; it has moved only when it is away from where it would have rolled to
            Vector3 b = ball.Position, from = rollingAtKick == Vector3.zero ? KickFrom : HumanoidKickAgent.BallAfter(KickFrom, rollingAtKick, kicker.KickTime);
            b.y = from.y = 0f;
            bool moved = !touched && Vector3.Distance(b, from) > KickAbandonDistance;
            // FlowOut: once the kicker has measured the score (at EvaluateAfter) and FlowOutDelay has passed, the kick is over; the balance second that follows
            // (KickOver) is the player standing still. Waiting for KickMeasured keeps the score: it is read in EndKick.
            bool flowDone = FlowOut && touched && kicker.KickMeasured && Time.fixedTime - ball.FirstTime >= HumanoidKickAgent.EvaluateAfter + FlowOutDelay;
            if (flowDone || kicker.KickOver || kicker.KickTime > KickTimeout || moved || (endStuckKicks && kicker.StuckWithoutTouch)) EndKick();
        }

        void EndKick()
        {
            BallTouch ball = kicker.ball;
            var outcome = new KickOutcome
            {
                touched = ball.Touched && ball.body == body,
                score = kicker.KickMeasured ? Mathf.Max(0f, kicker.LastKickScore) : 0f,
                pass = kickIsPass,
                soft = TouchKicks && kicker.DesiredBallSpeed < TouchSpeedMax,
                left = LastKickLeft,
                target = kicker.TargetPoint,
                ballPosition = captured ? capturedPosition : Vector3.zero,
                ballVelocity = captured ? capturedVelocity : Vector3.zero,
            };
            if (FlowOut && !body.Fallen) UseWalkerMoving();       // a fallen player is stood up by FixedUpdate as always
            else UseWalker();
            KickEnded?.Invoke(this, outcome);
        }
    }
}
