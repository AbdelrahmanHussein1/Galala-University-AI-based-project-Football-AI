using System;
using System.Collections.Generic;
using UnityEngine;

namespace FootballArena.Motor
{
    [Serializable]
    public class DrillStart
    {
        public string zone;
        public float ballX, ballZ, attackerX, attackerZ, yaw;
        /// <summary>Pass drill: the teammate stands here (otherwise it stands in a far corner).</summary>
        public bool hasMate;
        public float mateX, mateZ;
        /// <summary>Wall-pass variant of the pass drill (MakePassStarts blockLane): one opponent stands still here, on the direct line from the ball to the teammate.</summary>
        public bool hasBlocker;
        public float blockerX, blockerZ;
    }

    [Serializable]
    public class DrillResult
    {
        public string zone;
        public float ballX, ballZ, attackerX, attackerZ, yaw;
        /// <summary>Seconds from the start of play to the first time the attacker was within 3 m of the ball (-1: never).</summary>
        public float firstNear = -1f;
        /// <summary>Seconds from the start of play to the kick launch (-1: no kick before the time cap).</summary>
        public float kickAt = -1f;
        public bool kicked, touched, circling, timedOut;
        /// <summary>The kick was made with the left foot (HumanoidPlayer.Feet Left or Both).</summary>
        public bool left;
        /// <summary>Seconds within 3 m of the ball before the kick, and the signed bearing change around it (degrees).</summary>
        public float nearSeconds, bearingChange;
        public int falls;
        public float kickScore;
        /// <summary>Soft touches made before the kick (HumanoidPlayer.TouchKicks), and how many moved the ball.</summary>
        public int touches, touchesMoved;
        /// <summary>Pass drill: the brain chose a pass for this kick, and how close the ball came to the standing teammate within 6 s of the launch (-1: no pass).</summary>
        public bool passPlanned;
        public float passClosest = -1f;
        /// <summary>Pass drill: the pass the brain chose for this kick was a wall pass (off the touch-line board; ScriptedFootballBrain.wallPasses).</summary>
        public bool wallPlanned;
    }

    /// <summary>
    /// The approach drill (docs/MOTOR_SKILLS.md): one attacker, a ball at rest, the other three players standing far away.
    /// The brain's own ChooseKick and Attack drive the attacker every decision interval, exactly as in a match, until it
    /// launches a kick (then until the kick ends) or the time cap passes. Starts are given (seeded by the editor
    /// controller), so every variant of the controller is compared on identical starts. The match is disabled meanwhile.
    /// </summary>
    public class ApproachDrillRunner : MonoBehaviour
    {
        public HumanoidMatch match;
        public readonly List<DrillStart> starts = new List<DrillStart>();
        public readonly List<DrillResult> results = new List<DrillResult>();
        public float cap = 12f, settle = 1f, kickTimeout = 7.5f, decisionInterval = 0.2f;
        public bool Finished => index >= starts.Count && state == State.Idle;

        enum State { Idle, Settle, Run, Kick }
        State state = State.Idle;
        int index;
        float stateSince, nextThink, runSince, kickSince;
        HumanoidPlayer attacker;
        IFootballPlayer mate;
        readonly List<IFootballPlayer> opponents = new List<IFootballPlayer>(), others = new List<IFootballPlayer>();
        DrillResult current;
        int fallsAtStart;
        float lastBearing;
        bool bearingValid;
        KickOutcome outcome;
        bool kickEnded, lastPlanPass, lastPlanWall;
        Vector3 matePlaced;

        public int Done => results.Count;

        /// <summary>perZone seeded starts in each of 5 zones (centre, side board, end board, corner, loose): the ball at rest, the attacker 1.5 to 5 m away facing any way. The same seed gives the same list.</summary>
        public static List<DrillStart> MakeStarts(int perZone, int seed)
        {
            var rng = new System.Random(seed);
            float R(float a, float b) => a + (float)rng.NextDouble() * (b - a);
            float S() => rng.Next(2) == 0 ? -1f : 1f;
            var list = new List<DrillStart>();
            string[] zones = { "centre", "side", "end", "corner", "loose" };
            float k = HumanoidPitch.HalfLength / 12f;   // the starts were designed for a 24 m pitch: those near the goal lines keep their distance from them
            foreach (string zone in zones)
                for (int i = 0; i < perZone; i++)
                {
                    float bx, bz;
                    switch (zone)
                    {
                        case "centre": bx = R(-2f, 2f); bz = R(-3f, 3f); break;
                        case "side": bx = S() * R(4.5f, 5.5f); bz = R(-6f, 6f); break;
                        case "end": bx = R(-4f, 4f); bz = S() * R(8.5f, 9.5f) * k; break;
                        case "corner": bx = S() * R(4.5f, 5.5f); bz = S() * R(8f, 9.5f) * k; break;
                        default: bx = R(-5.5f, 5.5f); bz = R(-9f, 9f); break;
                    }
                    float ax = 0f, az = 0f;
                    for (int tries = 0; tries < 20; tries++)
                    {
                        float angle = R(0f, 360f) * Mathf.Deg2Rad, dist = R(1.5f, 5f);
                        ax = bx + Mathf.Sin(angle) * dist; az = bz + Mathf.Cos(angle) * dist;
                        if (Mathf.Abs(ax) <= 7f && Mathf.Abs(az) <= 11f * k) break;
                        ax = Mathf.Clamp(ax, -7f, 7f); az = Mathf.Clamp(az, -11f * k, 11f * k);
                    }
                    list.Add(new DrillStart { zone = zone, ballX = bx, ballZ = bz, attackerX = ax, attackerZ = az, yaw = R(0f, 360f) });
                }
            return list;
        }


        /// <summary>
        /// Pass drill starts: the ball in the own half (more than 12 m from the goal, so the brain may pass), the attacker 1.5 to 3 m behind it facing it,
        /// the teammate 6 to 10 m ahead toward the goal. With blockLane, one opponent also stands still halfway along the direct line from the ball to the
        /// teammate, so a brain with ScriptedFootballBrain.noShotOwnHalf and wallPasses on has to pass off the board (or carry). The balls, attackers and
        /// teammates are the same with and without it (same seed, same random draws), and the blocker is placed without drawing any.
        /// </summary>
        public static List<DrillStart> MakePassStarts(int count, int seed, bool blockLane = false)
        {
            var rng = new System.Random(seed);
            float R(float a, float b) => a + (float)rng.NextDouble() * (b - a);
            var list = new List<DrillStart>();
            float goalZ = HumanoidPitch.HalfLength;
            for (int i = 0; i < count; i++)
            {
                float bx = R(-5f, 5f), bz = R(-goalZ + 2f, goalZ - 13f);
                float back = R(1.5f, 3f), side = R(-60f, 60f) * Mathf.Deg2Rad;
                float ax = Mathf.Clamp(bx - Mathf.Sin(side) * back, -7f, 7f), az = Mathf.Clamp(bz - Mathf.Cos(side) * back, -goalZ + 0.5f, goalZ - 0.5f);
                float yaw = Mathf.Atan2(bx - ax, bz - az) * Mathf.Rad2Deg;
                float d = R(6f, 10f), ang = R(-50f, 50f) * Mathf.Deg2Rad;
                float mx = Mathf.Clamp(bx + Mathf.Sin(ang) * d, -6.5f, 6.5f), mz = Mathf.Clamp(bz + Mathf.Cos(ang) * d, bz + 4f, goalZ - 1f);
                list.Add(new DrillStart { zone = blockLane ? "wallpass" : "pass", ballX = bx, ballZ = bz, attackerX = ax, attackerZ = az, yaw = yaw, hasMate = true, mateX = mx, mateZ = mz,
                                          hasBlocker = blockLane, blockerX = (bx + mx) * 0.5f, blockerZ = (bz + mz) * 0.5f });
            }
            return list;
        }

        public void Begin(HumanoidMatch m, IEnumerable<DrillStart> list)
        {
            match = m;
            starts.Clear(); starts.AddRange(list);
            results.Clear();
            index = 0;
            state = State.Idle;
            match.enabled = false;
            Next();
        }

        void Next()
        {
            if (attacker != null) attacker.KickEnded -= OnKickEnded;
            if (index >= starts.Count) { state = State.Idle; return; }
            DrillStart s = starts[index];
            attacker = null; mate = null; opponents.Clear(); others.Clear();
            foreach (IFootballPlayer p in match.Roster)
            {
                if (p.Team == Team.Blue)
                {
                    if (attacker == null && p is HumanoidPlayer hp) attacker = hp; else mate = p;
                }
                else opponents.Add(p);
            }
            Vector3 ball = new Vector3(s.ballX, 0f, s.ballZ);
            // the three others stand in the corners farthest from the ball
            float spotZ = 10f * HumanoidPitch.HalfLength / 12f;
            var spots = new List<Vector3> { new Vector3(-6f, 0f, -spotZ), new Vector3(6f, 0f, -spotZ), new Vector3(-6f, 0f, spotZ), new Vector3(6f, 0f, spotZ) };
            spots.Sort((a, b) => Vector3.Distance(b, ball).CompareTo(Vector3.Distance(a, ball)));
            int k = 0;
            if (mate != null)
            {
                if (s.hasMate) { matePlaced = new Vector3(s.mateX, 0f, s.mateZ); mate.Place(matePlaced, 180f); }
                else { matePlaced = spots[k++]; mate.Place(matePlaced, 0f); }
            }
            bool blockerPlaced = false;
            foreach (IFootballPlayer o in opponents)
            {
                if (s.hasBlocker && !blockerPlaced)      // on the lane, facing the ball; it stands still like the others
                {
                    blockerPlaced = true;
                    o.Place(new Vector3(s.blockerX, 0f, s.blockerZ), ScriptedFootballBrain.YawOf(ball - new Vector3(s.blockerX, 0f, s.blockerZ)));
                    continue;
                }
                o.Place(spots[Mathf.Min(k++, spots.Count - 1)], 180f);
            }
            others.Clear();
            if (mate != null) others.Add(mate);
            others.AddRange(opponents);
            match.ball.ResetTo(new Vector3(s.ballX, match.BallRadiusPublic, s.ballZ));
            match.Brain.Reset();
            match.Brain.allowPasses = match.allowPasses;
            match.Brain.shotSpeed = match.shotSpeed;
            attacker.Place(new Vector3(s.attackerX, 0f, s.attackerZ), s.yaw);
            attacker.KickEnded += OnKickEnded;
            fallsAtStart = attacker.Falls;
            lastPlanPass = false;
            lastPlanWall = false;
            current = new DrillResult { zone = s.zone, ballX = s.ballX, ballZ = s.ballZ, attackerX = s.attackerX, attackerZ = s.attackerZ, yaw = s.yaw };
            bearingValid = false;
            kickEnded = false;
            state = State.Settle;
            stateSince = Time.fixedTime;
        }

        void OnKickEnded(IFootballPlayer p, KickOutcome o)
        {
            if (o.soft)    // a touch, not the kick: the attacker goes on approaching the moved ball
            {
                current.touches++;
                if (o.touched) current.touchesMoved++;
                softEnded = true;
                return;
            }
            outcome = o; kickEnded = true;
        }
        bool softEnded;

        void FixedUpdate()
        {
            if (state == State.Idle) return;
            float now = Time.fixedTime;
            foreach (IFootballPlayer o in others) o.Stand();
            Vector3 ball = match.ball.Position;
            switch (state)
            {
                case State.Settle:
                    attacker.Stand();
                    if (now - stateSince >= settle) { state = State.Run; runSince = now; nextThink = now; }
                    return;
                case State.Run:
                    Track(ball, now);
                    if (softEnded && !attacker.Busy) softEnded = false;
                    if (attacker.Busy && !IsSoftNow()) { current.kicked = true; current.left = attacker.LastKickLeft; current.passPlanned = lastPlanPass; current.wallPlanned = lastPlanPass && lastPlanWall; current.kickAt = now - runSince; kickSince = now; kickEnded = false; state = State.Kick; return; }
                    if (now - runSince > cap) { current.timedOut = true; Finish(); return; }
                    if (now >= nextThink)
                    {
                        nextThink = now + decisionInterval;
                        ScriptedFootballBrain brain = match.Brain;
                        var plan = brain.ChooseKick(Team.Blue, mate, opponents, ball);
                        lastPlanPass = plan.pass;
                        lastPlanWall = plan.wall;
                        brain.Attack(attacker, plan, ball, match.ball.Rb.linearVelocity, match.Roster);
                    }
                    return;
                case State.Kick:
                    if (current.passPlanned)
                    {
                        float dm = Vector3.Distance(new Vector3(ball.x, 0f, ball.z), matePlaced);
                        if (current.passClosest < 0f || dm < current.passClosest) current.passClosest = dm;
                        if (now - kickSince < 6f) return;
                    }
                    if (kickEnded) { current.touched = outcome.touched; current.kickScore = outcome.score; Finish(); return; }
                    if (now - kickSince > kickTimeout) Finish();
                    return;
            }
        }

        /// <summary>The attacker's current kick is a soft touch (asked speed under HumanoidPlayer.TouchSpeedMax).</summary>
        bool IsSoftNow() => HumanoidPlayer.TouchKicks && attacker.kicker.DesiredBallSpeed < HumanoidPlayer.TouchSpeedMax;

        /// <summary>Time near the ball and the bearing change around it, until the kick starts.</summary>
        void Track(Vector3 ball, float now)
        {
            Vector3 d = attacker.Position - ball; d.y = 0f;
            float dist = d.magnitude;
            if (dist < 3f)
            {
                if (current.firstNear < 0f) current.firstNear = now - runSince;
                current.nearSeconds += Time.fixedDeltaTime;
                float bearing = Mathf.Atan2(d.x, d.z) * Mathf.Rad2Deg;
                if (bearingValid && dist > 0.2f) current.bearingChange += Mathf.DeltaAngle(lastBearing, bearing);
                lastBearing = bearing; bearingValid = dist > 0.2f;
                if (!current.circling && current.nearSeconds >= 2f && Mathf.Abs(current.bearingChange) >= 180f) current.circling = true;
            }
            else bearingValid = false;
        }

        void Finish()
        {
            current.falls = attacker.Falls - fallsAtStart;
            results.Add(current);
            index++;
            Next();
        }
    }
}
