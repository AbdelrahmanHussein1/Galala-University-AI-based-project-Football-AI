using System.Collections.Generic;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>
    /// Motor skills step 4: the humanoid walks to a ball and kicks it toward a target with its own leg muscles.
    /// One policy learns both the pass and the shot: each episode asks for a ball speed (about 8 m/s is a pass,
    /// 20 m/s a shot), and that speed is part of its input, just as the walking speed is.
    ///
    /// Episode: the ball lies 0.6 to 2.5 m ahead (a little to either side), a target 15 m beyond it.
    ///   1. Approach (every physics step): kick_approach_weight x the metres gained toward the ball in that step x
    ///      posture (upright chest x head height). Progress, not time: walking around near the ball earns nothing,
    ///      so the reward cannot be farmed by never touching it (the total is at most weight x the start distance).
    ///   2. The kick (once): 0.2 s after the first touch, if that touch was a FOOT,
    ///          kick_reward x accuracy x power
    ///      accuracy = 1 straight at the target, falling to 0 at 45 degrees off; power = ball speed / asked speed,
    ///      falling off again if the ball goes much faster than asked. A touch with any other part earns nothing.
    ///   3. Balance (1.5 s): kick_balance_weight x BalanceReward() per physics step: upright posture x facing the
    ///      target x a mild cost on speed. Then the episode ends. (Not the standing reward: it asks for speed 0, and
    ///      right after a kick the body still moves at 1 to 1.5 m/s, so it paid about 0 for staying up and the first
    ///      two kick runs fell about 0.5 s after every kick.)
    /// Falling at any time: -kick_fall_penalty and the episode ends, so diving at the ball does not pay.
    /// The same body and action as walking (42 numbers), and the walking observations plus 12 about the ball, so it
    /// can start from the walking network (ppo_trainer.py --init widens the first layer for the new inputs).
    ///
    /// Imitation (kick_imitation > 0): the episode follows the Mixamo pass clip (asked speed below 14 m/s) or the
    /// running shot clip (above). The ball is put where that clip's foot strikes, the body starts in the clip's pose
    /// a little before the strike, and every physics step adds kick_imitation x the imitation reward (Imitation.cs),
    /// so the kick is shaped like a footballer's: plant foot, swing, follow-through. With FlowKick (kick_flow) every episode uses the shot clip,
    /// and the balance phase is the flow phase: walk on at WalkSpeed (FlowReward) instead of standing.
    ///
    /// Walk-in episodes (kick_walk_in): while the kick clip waits at its start for the body to arrive, the imitation
    /// reward follows the walk clip instead (WalkImitation), and the body must reach the kick spot by a deadline (the
    /// distance at kick_walk_in_min_speed, plus kick_walk_in_slack seconds) or the episode ends. The first seed7 run
    /// imitated the held kick clip's first frame: standing still in that pose paid every step (imitation has no
    /// position term), and after 1M steps 13 of 16 walk-in bodies stood frozen 1.3 to 4.4 m from the ball.
    /// </summary>
    public class HumanoidKickAgent : HumanoidAgent
    {
        public BallTouch ball;
        public Transform targetMarker;
        [Tooltip("Reference clips for the imitation reward, baked by HumanoidBuilder.BakeMotions.")]
        public MotionClip passMotion, shotMotion;

        public const float PassSpeed = 8f, ShotSpeed = 20f;
        public const float EvaluateAfter = 0.2f;        // seconds after the first touch: the ball has left the foot
        public const float MaxAngle = 45f;               // degrees off target at which accuracy reaches 0
        public const int ExtraObservations = 12;
        public const float BalanceSpeedCost = 0.2f;       // balance: x exp(-this x speed^2): 0.75 at 1.2 m/s, 0.04 at 4
        public const float FlowSpeedCost = 0.5f;          // flow: x exp(-this x (distance of the velocity from walking on)^2): 0.78 at 0.7 m/s off, 0.37 at 1.4 off, 0.32 standing still (1.5 off)

        /// <summary>
        /// Kick out of a jog and walk on (training: env parameter kick_flow, read only while a trainer is connected; matches use this default).
        /// On by default (adopted 2026-12-21 after the official 3x20 passed every gate with FlowOut and motor_kick_flow_v1; that model expects it).
        /// Set it false for an older kicker (motor_kick_match_v6 and before). Off, every behaviour and observation is as
        /// before: a match kick is the standing pass clip (below 14 m/s) or the jog shot clip, and after the touch the kicker stands (balance reward).
        /// On, ClipFor always gives the jog shot clip, because the pass clip is a standing pass: the player slowed to a stop at the kick spot and the
        /// stop was in the imitation target. And after the touch the command is to walk on (TargetSpeed = WalkSpeed) and FlowReward replaces
        /// BalanceReward, because the balance reward paid for standing still and so taught the body to brake right after the strike.
        /// Static: a training run and a match set one value for every kicker.
        /// </summary>
        public static bool FlowKick = true;

        /// <summary>
        /// Clip time at which a FlowKick walk-in starts and holds the shot clip. Measured: the shot clip's root lunges 2.3 to 4 m/s in its first 0.3 s,
        /// and its frame 0 is 1.93 m behind the ball; a walking body (1 to 1.5 m/s) cannot keep up with that, the strike passed untouched and training
        /// episodes ended (only 20% kicked). From 0.3 s the ball is 1.0 m ahead and the clip moves at about 2 m/s, a pace a jogging body can match.
        /// </summary>
        public const float FlowStartTime = 0.3f;

        /// <summary>Where a walk-in kick starts (and holds) its clip: FlowStartTime with FlowKick, else the clip's start (0 s, as every earlier kicker trained).</summary>
        public static float WalkInStartTime => FlowKick ? FlowStartTime : 0f;

        /// <summary>
        /// FlowKick: how far (metres, along the kick line) the reference root may be ahead of the body before the reference waits. Measured: the jog clip's
        /// root moves about 2 m/s and the walk-in bodies 1 to 1.5 m/s; with the clip running free, released kickers had a reference time of 0.4 to 1.4 s
        /// (past the 0.43 s strike) while their hips hovered about 1.0 m from the ball, and only 20% of walk-in episodes touched it. 0.1 m is about
        /// 0.05 s of clip, so the reference is never visibly ahead (the imitation reward still sees a body just behind it) but a slow body is not left behind.
        /// </summary>
        public const float FlowLeadLag = 0.1f;

        /// <summary>
        /// FlowKick: the most seconds, in total for one kick, that the reference may wait for the body. A body that never arrives (fallen over, blocked,
        /// standing frozen) must still let the clip reach its strike, so that MissedStrike ends the training episode; 1 s is more than the 0.3 to 0.5 s a
        /// jogging body needs to catch up 0.5 m and well under the 10 s episode limit.
        /// </summary>
        public const float FlowMaxWait = 1f;

        // The reference's lead-in for the current kick reference (rebuilt when Reference is a new object): where its root is at FlowStartTime (the kick spot,
        // the same point KickSpot gives), the flat unit direction it travels from there to the strike, and scratch arrays to sample the clip without
        // touching the reference (one allocation per kick, none per step).
        MotionReference flowFor;
        Vector3 flowSpot, flowDirection;
        Vector3[] flowPositions;
        Quaternion[] flowRotations;
        float flowWaited;

        /// <summary>Seconds the reference has waited for the body in this kick (FlowKick); never above FlowMaxWait plus one step.</summary>
        public float FlowWaited => flowWaited;

        /// <summary>The clip's hips at clip time t, in the world (flat), through the reference's own mapping, without moving the reference.</summary>
        Vector3 ReferenceRootAt(float t)
        {
            Reference.clip.Sample(t, flowPositions, flowRotations);
            Vector3 w = Reference.ToWorld(flowPositions[0]);
            w.y = 0f;
            return w;
        }

        /// <summary>
        /// Set up the lead-in measure for this kick reference: spot = the reference root at FlowStartTime (where a walk-in releases the hold); direction = the
        /// flat line from there to the reference root at the strike, i.e. the clip's own way through the kick (the ball lies 0.7 m ahead of that point and a bit
        /// to the kicking foot's side, so the ball line would measure a sideways drift as progress). If that line is under 5 cm (a standing clip) the spot-to-ball
        /// line is used, else the reference's facing.
        /// </summary>
        void PrepareFlowLead()
        {
            if (flowFor == Reference) return;
            flowFor = Reference;
            flowWaited = 0f;
            int n = Reference.clip.segmentCount;
            if (flowPositions == null || flowPositions.Length != n) { flowPositions = new Vector3[n]; flowRotations = new Quaternion[n]; }
            SetFlowLine();
        }

        /// <summary>The line of the reference where it stands now; also after the reference is moved (re-aiming), the wait used so far being kept.</summary>
        void SetFlowLine()
        {
            flowSpot = ReferenceRootAt(FlowStartTime);
            Vector3 d = ReferenceRootAt(Reference.clip.strikeTime) - flowSpot;
            if (d.magnitude < 0.05f)
            {
                d = Reference.ToWorld(Reference.clip.ballPosition) - flowSpot;
                d.y = 0f;
            }
            flowDirection = d.sqrMagnitude > 1e-6f ? d.normalized : Quaternion.Euler(0f, Reference.Yaw, 0f) * Vector3.forward;
        }

        /// <summary>
        /// Under FlowKick the kick reference waits for the body until the strike: it moves on by dt only if the body's progress along the kick line
        /// (hips minus the kick spot) is at least the reference root's progress at the next step minus FlowLeadLag; else 0. After the touch, from the
        /// strike on, with FlowKick off, or once the wait has used FlowMaxWait, it moves on at the clip's own speed.
        /// </summary>
        protected override float ReferenceStep(float dt)
        {
            if (!FlowKick || Reference == null || !Reference.clip.isKick || (ball != null && ball.Touched)
                || Reference.Time >= Reference.clip.strikeTime) return dt;
            PrepareFlowLead();
            if (flowWaited > FlowMaxWait) return dt;
            Vector3 hips = Hips;
            hips.y = 0f;
            float bodyAlong = Vector3.Dot(hips - flowSpot, flowDirection);
            float referenceAlong = Vector3.Dot(ReferenceRootAt(Reference.Time + dt) - flowSpot, flowDirection);
            if (bodyAlong >= referenceAlong - FlowLeadLag) return dt;
            flowWaited += dt;
            return 0f;
        }

        // ---- the rolling-ball kick (rollkick), off by default: experiments/continuous/close_control.md, step 3 ----

        /// <summary>
        /// On: a kick started on a ball moving at RollStillSpeed or faster places the clip's strike where the ball will be at the strike
        /// (MeetingPoint), not where it lies when the kick starts; while the clip waits for the body it is moved there every physics step. Off, or with a
        /// slower ball, the clip is placed on the ball as before. No code touches the ball. A match sets it (rollkick), training by kick_ball_roll_share.
        /// </summary>
        [System.NonSerialized] public bool meetRollingBall;
        public const float RollStillSpeed = 0.05f;        // m/s: under this the ball counts as lying still
        /// <summary>
        /// The walking speed the time to the strike is reckoned with (m/s): what the kicker measures over the last metre, not the command (WalkSpeed, 1.5).
        /// k0065 in the kick drill, 2,048 still balls: the touch comes about 1.2 s after the hold is released 0.9 m short of the kick spot, the body
        /// slowing to set the strike up; 0.9 / 0.85 + the clip's 0.13 s. At 1.5 m/s a ball rolling at 1 m/s would be reckoned 0.5 m short of where it goes.
        /// </summary>
        public const float MeetWalkSpeed = 0.85f;
        const float RollClearance = 0.45f;                // training: a rolling ball starts at least this far from the hips

        /// <summary>
        /// On (with meetRollingBall, or in a rolled-in training episode by kick_ball_roll_reaim): a meeting-point clip is aimed again after its release,
        /// every physics step, so that it strikes where the ball will be after the real time still left (ReaimIfDue); until that time is under ReaimLimit,
        /// the clip has passed its strike, or the ball is touched. Off (default), the clip stays where the release put it.
        /// </summary>
        [System.NonSerialized] public bool reaimRollingBall;
        public const float ReaimLimit = 0.15f;            // seconds of real time before the strike from which the clip stays put
        bool reaimEpisodes, reaimOver;                    // training's switch (kick_ball_roll_reaim); this kick's clip stays put now
        float meetStartTime;                              // the clip time a meeting-point kick starts and waits at
        bool meeting;                                     // this kick's clip is placed at the meeting point
        bool rolled, meetMissRecorded;                    // training: this episode's ball was rolled in
        int episodeNumber;                                // the drill's seeding (kick_drill_seed)

        // The training and match ball (0.43 kg, 22 cm): its dampings (HumanoidBuilder.AddBallAndTarget, HumanoidMatchBuilder.MakeBall).
        const float BallLinearDamping = 0.2f, BallAngularDamping = 0.8f;

        /// <summary>
        /// Where a ball rolling on the pitch at this velocity will be after this many seconds. Each physics step damps the ball's speed and its spin
        /// separately, and rolling without slip shares the two out: a solid ball keeps (1 - linear x dt + 0.4 x (1 - angular x dt)) / 1.4 of its speed.
        /// Checked against the physics (RollKickTests). The brain's RestingPlace and RollDistance were fitted to match logs and are further off.
        /// </summary>
        public static Vector3 BallAfter(Vector3 position, Vector3 velocity, float seconds)
        {
            velocity.y = 0f;
            if (seconds <= 0f) return position;
            float dt = Time.fixedDeltaTime;
            float kept = (1f - BallLinearDamping * dt + 0.4f * (1f - BallAngularDamping * dt)) / 1.4f;
            float left = Mathf.Pow(kept, seconds / dt);
            return position + velocity * (dt * kept * (1f - left) / (1f - kept));
        }

        /// <summary>
        /// Seconds until a waiting kick clip strikes: the walk to the kick spot, then the clip from startTime to its strike. The flow lead holds the
        /// clip until the body has walked that far, also after the hold is released (at HoldRadius), so the walk still counts at the release.
        /// </summary>
        public static float TimeToStrike(Vector3 hips, Vector3 spot, MotionClip clip, float startTime)
        {
            hips.y = spot.y = 0f;
            return Vector3.Distance(hips, spot) / MeetWalkSpeed + Mathf.Max(0f, clip.strikeTime - startTime);
        }

        /// <summary>
        /// Where the ball will be when a clip, waiting for a body with its hips here and turned to face the target from that place, strikes it. The walk
        /// is to the kick spot of that very place, so time and place are solved together: the earliest time by which the body can be there (looked for
        /// every quarter second, then by bisection).
        /// </summary>
        public static Vector3 MeetingPoint(Vector3 hips, Vector3 ball, Vector3 velocity, Vector3 target, MotionClip clip, float startTime)
        {
            Vector3 offset = KickSpot(clip, Vector3.zero, 0f, startTime);      // the kick spot from the ball, for a kick facing +z
            bool Late(float time)                                              // the body cannot be at the strike by then
            {
                Vector3 meet = BallAfter(ball, velocity, time);
                Vector3 spot = meet + Quaternion.Euler(0f, Quaternion.LookRotation(Flat(target - meet)).eulerAngles.y, 0f) * offset;
                return TimeToStrike(hips, spot, clip, startTime) > time;
            }
            return BallAfter(ball, velocity, Earliest(Late));
        }

        /// <summary>The earliest time, to under a millisecond, at which late turns false: every quarter second up to 15 s, then by bisection.</summary>
        static float Earliest(System.Func<float, bool> late)
        {
            float low = 0f, high = 0.25f;
            while (high < 15f && late(high)) { low = high; high += 0.25f; }
            for (int i = 0; i < 14; i++)
            {
                float time = 0.5f * (low + high);
                if (late(time)) low = time;
                else high = time;
            }
            return high;
        }

        /// <summary>Move the waiting clip (still at its start) so that it strikes where the ball will be, facing the target from there.</summary>
        void PlaceAtMeeting()
        {
            meetStartTime = Reference.Time;
            Vector3 meet = MeetingPoint(Hips, ball.Position, ball.Rb.linearVelocity, TargetPoint, Reference.clip, Reference.Time);
            float yaw = Quaternion.LookRotation(Flat(TargetPoint - meet)).eulerAngles.y;
            Vector3 spot = KickSpot(Reference.clip, meet, yaw, Reference.Time);
            Reference.Place(new Vector3(spot.x, Reference.Ground, spot.z), yaw);
        }

        /// <summary>
        /// Continued re-aiming (reaimRollingBall), for one physics step after the release. The real time left to the strike is what TimeToStrike reckons,
        /// carried on: the walk still to do along the flow line to the kick spot, at MeetWalkSpeed, plus the clip time left. The clip is turned and moved
        /// so that it strikes where the ball will be after that time, facing the target from there; time and place are solved together, as in
        /// MeetingPoint. Its clip time and the wait it has used stay; its flow line moves with it.
        /// </summary>
        public void ReaimIfDue()
        {
            if (reaimOver || !meeting || !(reaimRollingBall || reaimEpisodes) || HoldReference || Reference == null || (ball != null && ball.Touched)) return;
            if (Reference.Time >= Reference.clip.strikeTime) { reaimOver = true; return; }
            PrepareFlowLead();
            // the kick spot and the flow line as seen from the strike point, for a kick facing +z
            Quaternion back = Quaternion.Inverse(Quaternion.Euler(0f, Reference.Yaw, 0f));
            Vector3 spot = back * Flat2(ReferenceRootAt(meetStartTime) - Reference.ToWorld(Reference.clip.ballPosition));
            Vector3 way = back * flowDirection;
            Vector3 hips = Flat2(Hips), position = ball.Position, velocity = ball.Rb.linearVelocity, target = TargetPoint;
            float clipLeft = Reference.clip.strikeTime - Reference.Time;
            float left = Earliest(time =>
            {
                Vector3 meet = BallAfter(position, velocity, time);
                Quaternion turn = Quaternion.LookRotation(Flat(target - meet));
                float walk = Vector3.Dot(Flat2(meet) + turn * spot - hips, turn * way);
                return Mathf.Max(0f, walk) / MeetWalkSpeed + clipLeft > time;
            });
            if (left < ReaimLimit) { reaimOver = true; return; }
            Vector3 to = BallAfter(position, velocity, left);
            Reference.TurnTo(Quaternion.LookRotation(Flat(target - to)).eulerAngles.y);
            Reference.Shift(to - Reference.ToWorld(Reference.clip.ballPosition));
            SetFlowLine();
        }

        /// <summary>
        /// Training (kick_ball_roll_share): make the episode just set up, its ball lying where it is to be struck, a rolling one. The ball is put back
        /// along a random heading so that, rolled from there with matching spin, it gets to that point when a body walking normally gets its strike in,
        /// as in a match. meet false (the drill's comparison only): the clip is placed on the ball where the roll starts, facing the target from there,
        /// as a kick is placed without rollkick. No heading that starts clear of the body in 8 draws: the ball stays still.
        /// </summary>
        public void RollIn(float speed, bool meet, float ground)
        {
            Vector3 at = ball.Position;
            float startTime = Reference.Time;
            float yaw = Quaternion.LookRotation(Flat(TargetPoint - at)).eulerAngles.y;
            float time = TimeToStrike(Hips, KickSpot(Reference.clip, at, yaw, startTime), Reference.clip, startTime);
            Vector3 velocity, from;
            for (int draws = 0; ; draws++)
            {
                if (draws == 8) return;
                velocity = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f) * Vector3.forward * speed;
                from = at - BallAfter(Vector3.zero, velocity, time);
                if (Vector3.Distance(Flat2(from), Flat2(Hips)) >= RollClearance) break;
            }
            PlaceBall(from, TargetPoint);
            ball.Rb.linearVelocity = velocity;
            ball.Rb.angularVelocity = Vector3.Cross(Vector3.up, velocity) / BallRadius;
            Vector3 on = meet ? at : from;
            yaw = Quaternion.LookRotation(Flat(TargetPoint - on)).eulerAngles.y;
            Vector3 spot = KickSpot(Reference.clip, on, yaw, startTime);
            Reference.Place(new Vector3(spot.x, ground, spot.z), yaw);
            meeting = meet;
            meetStartTime = startTime;
            reaimOver = false;
            rolled = true;
            if (walkIn) holdDeadline = Time.fixedTime + Vector3.Distance(Flat2(Hips), Flat2(spot)) / Mathf.Max(0.1f, walkInMinSpeed) + walkInSlack;
            else body.SetPose(Reference, ground);
            lastDistance = BallDistance;
        }

        /// <summary>This episode's ball was rolled in (training).</summary>
        public bool RolledIn => rolled;

        public static int KickObservationSize(int segmentCount, int jointedCount) => ObservationSize(segmentCount, jointedCount) + ExtraObservations;

        /// <summary>
        /// Kick with the left foot: the one network is used mirrored (HumanoidMirror). Its observations are mirrored before it sees them, its actions
        /// before the muscles get them, and the imitation reference is the mirrored clip (ClipFor). Set by StartKick (matches) and by OnEpisodeBegin
        /// (training, kick_mirror_chance). The walker does not have this: it is on the kicker only.
        /// </summary>
        public bool Mirrored { get; set; }

        public float DesiredBallSpeed { get; set; } = PassSpeed;
        public Vector3 TargetPoint { get; set; }
        /// <summary>The score of the last kick (accuracy x power, 0 to 1); -1 before it is measured.</summary>
        public float LastKickScore { get; private set; } = -1f;
        public bool KickMeasured { get; private set; }

        float minBallSpeed = 6f, maxBallSpeed = 10f, ballDistance = 2.5f, spread = 25f, targetDistance = 15f;
        float approachSpeed = WalkSpeed, approachWeight = 1f, balanceWeight = 0.02f, kickReward = 10f, balanceTime = 1.5f;
        float kickImitation, underPowerExponent = 1f;
        // training extras, off by default (experiments/continuous): a reward for any foot touch (the held-out evaluation
        // reads foot contact from it) and sharper aim / pace terms in the kick reward
        float footReward, accuracyBonusWeight, accuracyBonusAngle = 5f, speedBonusWeight, speedBonusWidth = 0.1f;
        float lastDistance;                               // hips to ball, flat, at the previous physics step
        bool walkIn, episodeStarted, episodeFell, episodeKicked;
        MotionReference walkReference;                    // a walk-in's imitation target until the kick clip starts
        float holdDeadline = float.PositiveInfinity;      // a walk-in must reach the kick spot by then (training only)
        float walkInMinSpeed = 1f, walkInSlack = 1.5f, walkInApproachWeight = 3f, missGrace = 1f;

        // metres from the kick spot at which a held kick clip starts (0.6 at first: in matches, walk-ins passed 0.62 to
        // 0.66 m from the spot and never kicked; training and matches use the same radius)
        public const float HoldRadius = 0.9f;
        /// <summary>The radius actually used (HoldRadius is what the kicker trained with); a match can tighten it to start the strike nearer the spot.</summary>
        public float holdRadius = HoldRadius;

        /// <summary>This episode (or match kick) starts from a walk (kick_walk_in), not in the kick clip's pose.</summary>
        public bool WalkIn => walkIn;

        /// <summary>
        /// A walk-in start (motor_kick_seed7, for matches: the kicker takes over from the walker). The kick clip
        /// (Reference) and the ball are already placed, the clip at its start. The body is put in the walk clip's
        /// pose, moving at walking speed, `distance` metres further back than the kick spot (measured from the ball,
        /// along the kick line turned by `angle` degrees), facing the ball turned by `facing` degrees. The kick clip
        /// is held at its start (HoldReference) until the hips reach the kick spot.
        /// </summary>
        public void PlaceWalkIn(float distance, float angle, float facing, float walkPhase, float ground)
        {
            Vector3 b = ball.Position;
            b.y = 0f;
            Vector3 spot = Reference.Positions[0];
            spot.y = 0f;
            Vector3 back = spot - b;
            float spotDistance = back.magnitude;
            back = Quaternion.Euler(0f, angle, 0f) * (back.sqrMagnitude > 1e-6f ? back.normalized : Vector3.back);
            Vector3 at = b + back * (spotDistance + distance);
            float yaw = Quaternion.LookRotation(b - at).eulerAngles.y + facing;
            MotionClip walk = WalkClip;
            walkReference = walk != null ? new MotionReference(walk, new Vector3(at.x, ground, at.z), yaw, walkPhase * walk.Length) : null;
            if (walkReference != null) body.SetPose(walkReference, ground);
            else body.ResetPose(new Vector3(at.x, ground, at.z), yaw);
            holdDeadline = Time.fixedTime + Vector3.Distance(at, spot) / Mathf.Max(0.1f, walkInMinSpeed) + walkInSlack;
            walkIn = true;
            HoldReference = true;
            lastDistance = BallDistance;
        }

        /// <summary>Start the held kick clip once the hips are within HoldRadius of the kick spot (or the ball is touched).</summary>
        public void ReleaseHoldIfNear()
        {
            if (!HoldReference || Reference == null) return;
            if (meeting && !(ball != null && ball.Touched)) PlaceAtMeeting();      // the last of these, at the release, is where the clip stays
            Vector3 d = body.Root.position - Reference.Positions[0];
            d.y = 0f;
            if (d.magnitude <= holdRadius || (ball != null && ball.Touched)) { HoldReference = false; walkReference = null; flowWaited = 0f; }
        }

        public override void OnEpisodeBegin()
        {
            if (ball == null || Commanded) { base.OnEpisodeBegin(); return; }   // ML-Agents starts an episode on enable, before a ball is assigned
            if (episodeStarted)          // how the last episode went, by kind of start (share of episodes)
            {
                string kind = walkIn ? "walk-in" : "clip start";
                Academy.Instance.StatsRecorder.Add("Kick/Fell " + kind, episodeFell ? 1f : 0f);
                Academy.Instance.StatsRecorder.Add("Kick/Kicked " + kind, episodeKicked ? 1f : 0f);
            }
            episodeStarted = true;
            episodeFell = episodeKicked = false;
            HoldReference = false;
            walkReference = null;
            flowWaited = 0f;
            holdDeadline = float.PositiveInfinity;
            meeting = rolled = meetMissRecorded = reaimOver = false;
            var p = Academy.Instance.EnvironmentParameters;
            walkInMinSpeed = p.GetWithDefault("kick_walk_in_min_speed", 1f);
            walkInSlack = p.GetWithDefault("kick_walk_in_slack", 1.5f);
            walkInApproachWeight = p.GetWithDefault("kick_walk_in_approach_weight", 3f);
            missGrace = p.GetWithDefault("kick_miss_grace", 1f);
            minBallSpeed = p.GetWithDefault("kick_min_ball_speed", 6f);
            maxBallSpeed = p.GetWithDefault("kick_max_ball_speed", 10f);
            ballDistance = p.GetWithDefault("kick_ball_distance", 2.5f);
            spread = p.GetWithDefault("kick_spread", 25f);
            targetDistance = p.GetWithDefault("kick_target_distance", 15f);
            approachSpeed = p.GetWithDefault("kick_approach_speed", WalkSpeed);
            approachWeight = p.GetWithDefault("kick_approach_weight", 1f);
            balanceWeight = p.GetWithDefault("kick_balance_weight", 0.02f);
            kickReward = p.GetWithDefault("kick_reward", 10f);
            balanceTime = p.GetWithDefault("kick_balance_time", 1.5f);
            fallPenalty = p.GetWithDefault("kick_fall_penalty", 1f);
            energyCost = p.GetWithDefault("motor_energy_cost", 0.002f);
            kickImitation = p.GetWithDefault("kick_imitation", 0f);
            underPowerExponent = p.GetWithDefault("kick_under_power_exponent", 1f);   // 1 = power term linear below the asked speed; 2 = a 16% under-hit costs 30%
            footReward = p.GetWithDefault("kick_foot_reward", 0f);
            accuracyBonusWeight = p.GetWithDefault("kick_accuracy_bonus_weight", 0f);
            accuracyBonusAngle = p.GetWithDefault("kick_accuracy_bonus_angle", 5f);
            speedBonusWeight = p.GetWithDefault("kick_speed_bonus_weight", 0f);
            speedBonusWidth = p.GetWithDefault("kick_speed_bonus_width", 0.1f);
            // rolling balls (rollkick), both 0 by default: the share of episodes whose ball is rolled in, and the fastest roll (m/s).
            // For the drill's comparison only: the slowest roll, whether the clip goes to the meeting point, and a seed that gives every
            // kicker's n-th episode the same start whatever the order the episodes end in.
            float rollShare = p.GetWithDefault("kick_ball_roll_share", 0f), rollMax = p.GetWithDefault("kick_ball_roll_max", 0f);
            float rollMin = p.GetWithDefault("kick_ball_roll_min", 0.3f);
            bool rollMeet = p.GetWithDefault("kick_ball_roll_meet", 1f) > 0.5f;
            int drillSeed = (int)p.GetWithDefault("kick_drill_seed", 0f);
            reaimEpisodes = p.GetWithDefault("kick_ball_roll_reaim", 0f) > 0.5f;     // rolled-in balls: aim on after the release
            if (drillSeed > 0)
            {
                Vector3 here = startPoint != null ? startPoint.position : transform.position;
                Random.InitState(unchecked(drillSeed * 486187739 + Mathf.RoundToInt(here.x * 100f) * 7919
                                           + Mathf.RoundToInt(here.z * 100f) * 31 + episodeNumber++ * 1000003));
            }
            float mirrorChance = p.GetWithDefault("kick_mirror_chance", 0f);       // share of left-foot episodes (a later fine-tune; 0 = all right-footed)
            Mirrored = mirrorChance > 0f && Random.value < mirrorChance;
            // Only a training run sets the flag from its config (jog clip for every kick, and walk on after the touch); a match keeps the static default, so a
            // config without kick_flow trains with FlowKick off as before, and a match is not reset to off whenever a kicker episode begins.
            if (Academy.Instance.IsCommunicatorOn) FlowKick = p.GetWithDefault("kick_flow", 0f) > 0.5f;

            DesiredBallSpeed = Random.Range(minBallSpeed, Mathf.Max(minBallSpeed, maxBallSpeed));
            Vector3 start = startPoint != null ? startPoint.position : transform.position;
            Vector3 forward = Flat(startPoint != null ? startPoint.forward : Vector3.forward);
            Quaternion R(float range) => Quaternion.Euler(0f, Random.Range(-range, range), 0f);

            MotionClip clip = ClipFor(DesiredBallSpeed, Mirrored);
            if (kickImitation > 0f && clip != null && clip.isKick)
            {
                // the clip decides where the ball lies; the whole set-up is turned by a random angle
                float yawClip = Quaternion.LookRotation(R(spread) * forward).eulerAngles.y;
                walkIn = Random.value < p.GetWithDefault("kick_walk_in", 0f);
                // a walk-in holds the kick clip at its start until the body arrives; otherwise start a little in
                Reference = new MotionReference(clip, start, yawClip, walkIn ? WalkInStartTime : Random.Range(0f, clip.strikeTime * 0.5f));
                Vector3 onClip = Reference.ToWorld(clip.ballPosition) + new Vector3(Random.Range(-0.05f, 0.05f), 0f, Random.Range(-0.05f, 0.05f));
                onClip.y = start.y + BallRadius;
                Vector3 aim = Quaternion.Euler(0f, yawClip, 0f) * (R(spread) * Vector3.forward);
                PlaceBall(onClip, onClip + aim * targetDistance);
                if (walkIn)
                {
                    float near = p.GetWithDefault("kick_walk_in_min", 1.5f), far = p.GetWithDefault("kick_walk_in_max", 4f);
                    float angle = p.GetWithDefault("kick_walk_in_angle", 60f);
                    float facing = p.GetWithDefault("kick_walk_in_facing", 30f);
                    PlaceWalkIn(Random.Range(near, Mathf.Max(near, far)), Random.Range(-angle, angle), Random.Range(-facing, facing), Random.value, start.y);
                }
                else body.SetPose(Reference, start.y);
                TargetSpeed = approachSpeed;
                lastDistance = BallDistance;
                // drawn after everything else, and only with a share above 0, so that other episodes stay as they were
                if (rollShare > 0f && rollMax >= RollStillSpeed && Random.value < rollShare)
                    RollIn(Random.Range(Mathf.Min(rollMin, rollMax), rollMax), rollMeet, start.y);
                return;
            }
            Reference = null;
            walkIn = false;

            Vector3 ballPosition = start + R(spread) * forward * Random.Range(0.6f, Mathf.Max(0.6f, ballDistance));
            ballPosition.y = start.y + BallRadius;
            Vector3 shotDirection = R(spread) * forward;
            PlaceBall(ballPosition, ballPosition + shotDirection * targetDistance);

            // start roughly facing the ball, so the walking it already knows gets it there
            float yaw = Quaternion.LookRotation(Flat(ballPosition - start)).eulerAngles.y + Random.Range(-spread, spread);
            body.ResetPose(start, yaw);
            TargetSpeed = approachSpeed;
            lastDistance = BallDistance;
        }

        /// <summary>A walk-in's imitation reward while the kick clip waits: the walk clip, moving on with time.</summary>
        public float WalkImitation()
        {
            walkReference.Advance(Time.fixedDeltaTime);
            return Imitation.Compute(body, walkReference).Total;
        }

        /// <summary>
        /// Training only: the kick clip is playing, its strike was more than kick_miss_grace seconds ago, and the ball is
        /// untouched. Without this, seed7's walk-ins that missed the strike stood at the spot copying the clip's last
        /// pose until the 10 s limit (sampled at 1M steps: most released walk-ins, clip time 4 to 9 s, no touch).
        /// </summary>
        public bool MissedStrike => !Commanded && !HoldReference && Reference != null && Reference.clip.isKick
                                    && Reference.Time > Reference.clip.strikeTime + missGrace && !(ball != null && ball.Touched);

        /// <summary>Seconds after the kick starts beyond which an untouched ball means the kick is dead (see StuckWithoutTouch).</summary>
        public const float NoTouchWindow = 3.5f;

        /// <summary>
        /// In a match: the hold is over, the kick began more than NoTouchWindow seconds ago and the ball is still untouched. Measured over 106 match
        /// kicks (experiments/humanoid_match/kick_traces.csv): the first touch comes a median 1.5 s after the kick starts, at most 3.0 s; the 16 timed-out
        /// kicks all reached the kick spot in 1 to 2.6 s, came to rest by about 1.9 s and stood there until the 7 s timeout. An earlier rule, "1 s after
        /// the clip's strike", also cut off kicks that went on to touch the ball (completed kicks fell 68 to 52), so the window is set from the data.
        /// </summary>
        public bool StuckWithoutTouch => !HoldReference && KickTime > NoTouchWindow && !(ball != null && ball.Touched);

        /// <summary>Seconds left for a walk-in to reach the kick spot (infinite outside walk-in training).</summary>
        public float HoldTimeLeft => holdDeadline - Time.fixedTime;

        /// <summary>Hips to ball, flat, in metres.</summary>
        public float BallDistance => Vector3.Distance(Flat2(Hips), Flat2(ball.Position));

        float BallRadius => ball != null ? ball.GetComponent<SphereCollider>().radius * ball.transform.lossyScale.x : 0.11f;

        /// <summary>Put the ball and the target (also used by the tests).</summary>
        public void PlaceBall(Vector3 ballPosition, Vector3 target)
        {
            ball.ResetTo(ballPosition);
            TargetPoint = new Vector3(target.x, ballPosition.y - BallRadius, target.z);
            if (targetMarker != null) targetMarker.position = TargetPoint + Vector3.up * 0.01f;
            LastKickScore = -1f;
            KickMeasured = false;
        }

        Vector3 Hips => body.Root.position;

        /// <summary>
        /// The clip for a kick at this ball speed: the pass clip below halfway to a shot, else the shot clip; for the left foot, its mirror (HumanoidMirror.Mirrored).
        /// With FlowKick, always the shot clip (a kick out of a jog), whatever the speed: the pass clip is a standing pass.
        /// </summary>
        public MotionClip ClipFor(float ballSpeed, bool left = false)
        {
            MotionClip clip = !FlowKick && ballSpeed < (PassSpeed + ShotSpeed) * 0.5f ? passMotion : shotMotion;
            return left ? HumanoidMirror.Mirrored(clip) : clip;
        }

        /// <summary>
        /// Where the hips must be (on the ground) for a kick clip, started at startTime and turned to yawDegrees, to
        /// strike a ball lying at ballPosition: training placed the ball at the clip's strike, so a match places the
        /// clip around the ball the same way, and the walker brings the player to this spot first.
        /// </summary>
        public static Vector3 KickSpot(MotionClip clip, Vector3 ballPosition, float yawDegrees, float startTime)
        {
            var reference = new MotionReference(clip, Vector3.zero, yawDegrees, startTime);
            Vector3 spot = ballPosition - reference.ToWorld(clip.ballPosition);
            spot.y = 0f;
            return spot;
        }

        /// <summary>
        /// In a match: kick the ball (where it lies now) toward targetPoint at ballSpeed. The kick clip is placed as in
        /// training, its strike on the ball and facing the target, from startTime; the ball records this body's touch.
        /// walkIn: the player is still walking toward the kick spot (as in motor_kick_seed7's walk-in episodes): the
        /// clip waits at its start until the hips reach the spot.
        /// left: kick with the left foot (the mirrored network, observations, actions and clip).
        /// </summary>
        public void StartKick(Vector3 targetPoint, float ballSpeed, float startTime = 0f, bool walkIn = false, bool left = false)
        {
            Mirrored = left;
            this.walkIn = walkIn;
            HoldReference = walkIn;
            walkReference = null;                          // a match: no deadline, no walk imitation (inference only)
            flowWaited = 0f;                               // a new kick: the reference has not waited yet
            holdDeadline = float.PositiveInfinity;
            if (walkIn) startTime = WalkInStartTime;
            Vector3 b = ball.Position;
            float ground = b.y - BallRadius;
            float yaw = Quaternion.LookRotation(Flat(targetPoint - b)).eulerAngles.y;
            DesiredBallSpeed = ballSpeed;
            MotionClip clip = ClipFor(ballSpeed, left);
            if (clip != null)
            {
                Vector3 spot = KickSpot(clip, b, yaw, startTime);
                Reference = new MotionReference(clip, new Vector3(spot.x, ground, spot.z), yaw, startTime);
            }
            ball.ForgetTouch(body);
            TargetPoint = new Vector3(targetPoint.x, ground, targetPoint.z);
            rolled = reaimOver = false;
            meeting = meetRollingBall && clip != null && Flat2(ball.Rb.linearVelocity).magnitude >= RollStillSpeed;
            if (meeting) PlaceAtMeeting();
            LastKickScore = -1f;
            KickMeasured = false;
            TargetSpeed = approachSpeed;
            lastDistance = BallDistance;
            kickStartTime = Time.fixedTime;
        }

        float kickStartTime;
        /// <summary>Seconds since StartKick.</summary>
        public float KickTime => Time.fixedTime - kickStartTime;

        /// <summary>The kick and the balance after it are over (in training the episode would end here).</summary>
        public bool KickOver => ball.Touched && ball.body == body && Time.fixedTime - ball.FirstTime >= EvaluateAfter + balanceTime;

        /// <summary>
        /// The balance-phase reward in [0, 1]: posture (upright chest x head at standing height) x facing the target x
        /// exp(-BalanceSpeedCost x speed^2). Staying up pays while the kick's momentum runs out; running off does not.
        /// </summary>
        public float BalanceReward()
        {
            Vector3 v = body.AverageVelocity;
            v.y = 0f;
            Transform head = body.Head != null ? body.Head : body.Root.transform;
            float facing = (Vector3.Dot(Flat(head.forward), TargetDirection) + 1f) * 0.5f;
            return Posture() * facing * Mathf.Exp(-BalanceSpeedCost * v.sqrMagnitude);
        }

        /// <summary>The flow factor in (0, 1]: exp(-FlowSpeedCost x ((along - WalkSpeed)^2 + side^2)), 1 when walking on along the shot at WalkSpeed with no sideways drift.</summary>
        public static float FlowSpeedFactor(float along, float side)
        {
            float off = along - WalkSpeed;
            return Mathf.Exp(-FlowSpeedCost * (off * off + side * side));
        }

        /// <summary>
        /// The flow-phase reward in [0, 1] (FlowKick, after the touch): posture x facing the target (as BalanceReward) x FlowSpeedFactor of the body's
        /// flat velocity split along the shot direction and across it. Walking on at WalkSpeed pays most; standing still pays about a third, and
        /// running off or drifting sideways pays less, so the strike's momentum is kept but the body is not rewarded for stopping.
        /// </summary>
        public float FlowReward()
        {
            Vector3 v = body.AverageVelocity;
            v.y = 0f;
            Vector3 along = ShotDirection;
            float speedAlong = Vector3.Dot(v, along);
            float speedSide = Vector3.Dot(v, Vector3.Cross(Vector3.up, along));
            Transform head = body.Head != null ? body.Head : body.Root.transform;
            float facing = (Vector3.Dot(Flat(head.forward), TargetDirection) + 1f) * 0.5f;
            return Posture() * facing * FlowSpeedFactor(speedAlong, speedSide);
        }

        public Vector3 ShotDirection => Flat(TargetPoint - (ball.Touched ? ball.FirstPosition : ball.Position));

        /// <summary>Before the touch: toward the ball. After it: face the target and stand.</summary>
        public override Vector3 TargetDirection => ball == null ? base.TargetDirection : ball.Touched ? ShotDirection : Flat(ball.Position - Hips);

        readonly List<float> mirroredObservation = new List<float>();
        float[] mirroredActions;

        /// <summary>Left foot: the observation the policy sees is the mirrored one (BuildObservations stays the body's own, for tests and statistics).</summary>
        public override void CollectObservations(VectorSensor sensor)
        {
            if (!Mirrored) { base.CollectObservations(sensor); return; }
            BuildObservations(mirroredObservation);
            HumanoidMirror.MirrorObservation(mirroredObservation);
            foreach (float v in mirroredObservation) sensor.AddObservation(v);
        }

        /// <summary>Left foot: the muscles get the mirrored action.</summary>
        protected override IReadOnlyList<float> MapActions(IReadOnlyList<float> actions)
        {
            if (!Mirrored) return actions;
            if (mirroredActions == null || mirroredActions.Length != actions.Count) mirroredActions = new float[actions.Count];
            for (int i = 0; i < mirroredActions.Length; i++) mirroredActions[i] = actions[i];
            HumanoidMirror.MirrorAction(mirroredActions, body);
            return mirroredActions;
        }

        public override void BuildObservations(List<float> o)
        {
            base.BuildObservations(o);
            if (ball == null) { for (int i = 0; i < ExtraObservations; i++) o.Add(0f); return; }
            Quaternion toLocal = Quaternion.Inverse(Heading);
            Add(o, toLocal * (ball.Position - Hips));                    // 3: where the ball is
            Add(o, toLocal * ball.Rb.linearVelocity / 10f);                         // 3: how it moves
            Add(o, toLocal * ShotDirection);                                        // 3: where it should go
            o.Add(DesiredBallSpeed / ShotSpeed);                                    // 1: how hard: pass or shot
            o.Add(ball.Touched ? 1f : 0f);                                          // 1: kicked already
            o.Add(Vector3.Distance(Flat2(ball.Position), Flat2(TargetPoint)) / 20f);   // 1
            Clean(o);
        }

        static Vector3 Flat2(Vector3 v) => new Vector3(v.x, 0f, v.z);

        public override void OnActionReceived(ActionBuffers actions)
        {
            if (ball == null) { base.OnActionReceived(actions); return; }
            float energy = Move(actions);
            if (body.Fallen)
            {
                episodeFell = true;
                AddReward(-fallPenalty);
                EndEpisode();
                return;
            }

            // training, a rolled-in ball: how far it is from the clip's strike point when the clip strikes (or at an earlier touch)
            if (rolled && !meetMissRecorded && Reference != null && (ball.Touched || Reference.Time >= Reference.clip.strikeTime))
            {
                meetMissRecorded = true;
                Vector3 struck = ball.Touched ? ball.FirstPosition : ball.Position;
                Academy.Instance.StatsRecorder.Add("Kick/Meet miss", Vector3.Distance(Flat2(struck), Flat2(Reference.ToWorld(Reference.clip.ballPosition))));
            }

            if (!ball.Touched)
            {
                ReleaseHoldIfNear();
                ReaimIfDue();
                if (HoldReference && Time.fixedTime > holdDeadline)
                {
                    EndEpisode();                      // too slow to the kick spot (counted as not kicked)
                    return;
                }
                if (MissedStrike)
                {
                    EndEpisode();                      // the clip's strike came and went without a touch
                    return;
                }
                float distance = BallDistance;
                float imitation = HoldReference && walkReference != null ? WalkImitation() : StepImitation();
                float approach = HoldReference ? walkInApproachWeight : approachWeight;   // a walk-in: walking in must pay more than standing safe
                AddReward(approach * (lastDistance - distance) * Posture() + kickImitation * imitation - energy);
                lastDistance = distance;
                TargetSpeed = approachSpeed;   // the command the policy sees: go to the ball
                return;
            }

            float since = Time.fixedTime - ball.FirstTime;
            if (!KickMeasured && since >= EvaluateAfter)
            {
                KickMeasured = true;
                LastKickScore = ball.FirstPart.isFoot ? KickScore(ball.Rb.linearVelocity, ShotDirection, DesiredBallSpeed) : 0f;
                bool foot = ball.FirstPart.isFoot;
                AddReward(foot ? footReward + kickReward * KickRewardScore(ball.Rb.linearVelocity, ShotDirection, DesiredBallSpeed, underPowerExponent,
                                                                           accuracyBonusWeight, accuracyBonusAngle, speedBonusWeight, speedBonusWidth) : 0f);
                if (foot && DesiredBallSpeed > 0f) Academy.Instance.StatsRecorder.Add("Kick/Speed ratio", Flat2(ball.Rb.linearVelocity).magnitude / DesiredBallSpeed);
                Academy.Instance.StatsRecorder.Add("Kick/Score", LastKickScore);
                Academy.Instance.StatsRecorder.Add(walkIn ? "Kick/Score walk-in" : "Kick/Score clip start", LastKickScore);
                episodeKicked = true;
                Academy.Instance.StatsRecorder.Add("Kick/Foot first", ball.FirstPart.isFoot ? 1f : 0f);
                Academy.Instance.StatsRecorder.Add("Kick/Ball speed", Flat2(ball.Rb.linearVelocity).magnitude);
            }
            if (FlowKick)
            {
                TargetSpeed = WalkSpeed;                                              // walk on: the player does not stop after the strike
                AddReward(balanceWeight * FlowReward() + kickImitation * StepImitation() - energy);
            }
            else
            {
                TargetSpeed = 0f;                                                     // stay on your feet
                AddReward(balanceWeight * BalanceReward() + kickImitation * StepImitation() - energy);
            }
            if (since >= EvaluateAfter + balanceTime) EndEpisode();
        }

        /// <summary>
        /// The training reward's version of KickScore: under the asked speed the power term is (speed / asked)^underExponent,
        /// so with 2 a 16% under-hit costs 30% instead of 16%. Above the asked speed, and with exponent 1, it equals KickScore.
        /// accuracyWeight blends the linear accuracy with exp(-(angle / accuracyAngle)^2), and speedWeight the power with
        /// exp(-((speed / asked - 1) / speedWidth)^2): linear accuracy pays only 0.045 for going from 3 degrees to 1, with
        /// weight 0.5 at 5 degrees it pays 0.15. Both weights 0 (the default) leave the reward as before.
        /// Matches and reports measure with KickScore, not this.
        /// </summary>
        public static float KickRewardScore(Vector3 ballVelocity, Vector3 toTarget, float desiredSpeed, float underExponent,
                                            float accuracyWeight = 0f, float accuracyAngle = 5f, float speedWeight = 0f, float speedWidth = 0.1f)
        {
            Vector3 v = Flat2(ballVelocity);
            float speed = v.magnitude;
            if (speed < 0.1f || desiredSpeed <= 0f) return 0f;
            float angle = Vector3.Angle(v, Flat2(toTarget));
            float accuracy = Mathf.Clamp01(1f - angle / MaxAngle);
            if (accuracyWeight > 0f)
                accuracy = Mathf.Lerp(accuracy, Mathf.Exp(-Mathf.Pow(angle / Mathf.Max(0.1f, accuracyAngle), 2f)), accuracyWeight);
            float power = speed <= desiredSpeed ? Mathf.Pow(speed / desiredSpeed, underExponent)
                                                : Mathf.Exp(-Mathf.Pow((speed - desiredSpeed) / (0.5f * desiredSpeed), 2f));
            if (speedWeight > 0f)
                power = Mathf.Lerp(power, Mathf.Exp(-Mathf.Pow((speed / desiredSpeed - 1f) / Mathf.Max(0.01f, speedWidth), 2f)), speedWeight);
            return accuracy * power;
        }

        /// <summary>
        /// How good a kick is, 0 to 1: accuracy x power.
        /// accuracy: 1 straight at the target, 0 at MaxAngle degrees off or more.
        /// power: ball speed / asked speed up to the asked speed (any kick earns something, a harder one more), then
        /// exp(-((speed - asked) / (asked / 2))^2) above it, so a hard shot is not what a pass asked for.
        /// </summary>
        public static float KickScore(Vector3 ballVelocity, Vector3 toTarget, float desiredSpeed)
        {
            Vector3 v = Flat2(ballVelocity);
            float speed = v.magnitude;
            if (speed < 0.1f || desiredSpeed <= 0f) return 0f;
            float accuracy = Mathf.Clamp01(1f - Vector3.Angle(v, Flat2(toTarget)) / MaxAngle);
            float power = speed <= desiredSpeed ? speed / desiredSpeed
                                                : Mathf.Exp(-Mathf.Pow((speed - desiredSpeed) / (0.5f * desiredSpeed), 2f));
            return accuracy * power;
        }
    }
}
