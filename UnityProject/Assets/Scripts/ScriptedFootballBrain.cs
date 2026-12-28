using System.Collections.Generic;
using UnityEngine;

namespace FootballArena
{
    public enum FootballRole { Attacker, Supporter, Defender }

    /// <summary>
    /// The hand-written football brain (docs/MOTOR_SKILLS.md, step 5): every decision it gives each player of a team
    /// a role and the commands for it. It sees players only through IFootballPlayer, so the same brain runs the
    /// physical humanoids (HumanoidMatch) and capsules with the humanoid's limits.
    ///
    ///  - Attacker: the team's player nearest the ball (a 1 m margin keeps the choice from flickering; a kicking
    ///    player keeps it). It passes when its teammate, led by its velocity over the ball's travel time, is 3 to
    ///    14 m away, at least 3 m nearer the goal, and no opponent is within 1 m of the pass line; otherwise, and
    ///    always within ShotRange of the goal, it shoots at the point of the goal farthest from the opponents' lines.
    ///    It walks round the ball to behind it on the kick line and toward it; the player's kicking skill takes over
    ///    as soon as the player can kick from where it is (IFootballPlayer.CanKick).
    ///  - Defender (the other player, when the opponents have the ball: nearer to it, or kicking): goal-side, on the
    ///    line from its own goal to the ball, 40% of the way out; it waits there facing the ball.
    ///  - Supporter (otherwise): 5 m ahead of the ball toward the goal, on the far side, facing the ball.
    /// Everyone steers away from players just ahead (Separation) and stops when one is right in front.
    /// While the other team restarts play (keepAway) the team stays RestartDistance from the ball.
    /// </summary>
    public partial class ScriptedFootballBrain
    {
        public bool allowPasses = true;
        public float shotSpeed = 10f;                  // the pass clip's top speed: the kick the kicker makes from a walk
        public float shotRange = 12f;
        public float passMin = 3f, passMax = 14f, passGain = 3f;
        public float laneClearance = 1f;
        public float separation = 2f;                  // metres: steer away from a player this close ahead ...
        public float blockedDistance = 1f;             // ... and stop for one this close in front
        public float avoidCone = 60f;                  // degrees either side of the heading that count as ahead
        public float avoidTurn = 70f;                  // degrees to turn away (most match falls came with another player within 1.3 m)
        public float restartDistance = 3.5f;
        public float maxKickBallSpeed = 0.3f;          // kick only a (nearly) still ball. 1 m/s before: measured over 105 match kicks, a ball moving
                                                       // 0.3 to 1 m/s was touched in 2 of 10 kicks (8 abandoned), a still one in 65% (kick_diagnostics.csv)
        // WHAT-IF MEASUREMENT, NEVER A GAME FEATURE (experiments/continuous/close_control.md, "kickroll"): above 0, a ball of up to this speed
        // may be kicked, as if the kicker could (HumanoidMatch stops it as the kick starts). Set only by MatchEvalRunner.ApplyFlags.
        [System.NonSerialized] public float whatIfKickRoll;
        /// <summary>Only this team (null: both).</summary>
        [System.NonSerialized] public Team? whatIfKickRollTeam;
        /// <summary>The fastest ball this team's players may kick: maxKickBallSpeed, unless the what-if above raises it.</summary>
        public float WhatIfKickLimit(Team team) => whatIfKickRoll > maxKickBallSpeed && (whatIfKickRollTeam ?? team) == team ? whatIfKickRoll : maxKickBallSpeed;

        // ---- the rolling-ball kick (rollkick), off by default: a real feature candidate, the ball is never touched by code ----
        /// <summary>The fastest rolling ball a kick is asked of (m/s); 0: off.</summary>
        [System.NonSerialized] public float rollKick;
        /// <summary>Only this team kicks a rolling ball (null: both).</summary>
        [System.NonSerialized] public Team? rollKickTeam;
        /// <summary>The players with rollKick also aim their kick clip on after its release (match flag rollreaim).</summary>
        [System.NonSerialized] public bool rollReaim;
        public float RollKickFor(Team team) => rollKick > 0f && (rollKickTeam ?? team) == team ? rollKick : 0f;
        /// <summary>A ball slower than this may be kicked by this team.</summary>
        public float KickSpeedLimit(Team team) => Mathf.Max(WhatIfKickLimit(team), RollKickFor(team));

        /// <summary>
        /// Team style "cautious": the player who is not the attacker always defends (goal-side of the ball) instead of supporting ahead of it
        /// when its team has the ball. Found in the calibrated simulation (docs/COURSE_CONCEPTS.md): +0.4 goals per match against the default
        /// brain; whether it holds in the real match is measured in docs/MOTOR_SKILLS.md.
        /// </summary>
        public bool SupporterDefends(Team team) => supporterDefends.Contains(team);
        public void SetSupporterDefends(Team team, bool on) { if (on) supporterDefends.Add(team); else supporterDefends.Remove(team); }
        readonly HashSet<Team> supporterDefends = new HashSet<Team>();

        public bool yieldContestedBall = true;         // an opponent clearly nearer the ball: hold off instead of walking into a contest ...
        public float contestMargin = 0.3f;             // ... nearer than this player by more than this many metres ...
        public float contestRadius = 3f;               // ... and within this distance of the ball (18 of 105 kicks were abandoned because
                                                       // another player knocked the ball away)
        public float holdOffDistance = 2f;             // metres from the ball while an opponent kicks it (no walking into the kicker)
        public float approachBack = 3.5f;              // metres behind the ball on the kick line: where the approach aims

        public const float AttackerMargin = 1f;
        public static readonly float[] ShotOffsets = { -1.6f, -0.8f, 0f, 0.8f, 1.6f };

        readonly Dictionary<Team, IFootballPlayer> attacker = new Dictionary<Team, IFootballPlayer>();
        readonly Dictionary<IFootballPlayer, FootballRole> roles = new Dictionary<IFootballPlayer, FootballRole>();

        /// <summary>Forget the attackers (kick-offs, restarts).</summary>
        public void Reset() { attacker.Clear(); roles.Clear(); commits.Clear(); ClearDecisions(); }

        public IFootballPlayer AttackerOf(Team team) => attacker.TryGetValue(team, out IFootballPlayer p) ? p : null;
        public FootballRole RoleOf(IFootballPlayer p) => roles.TryGetValue(p, out FootballRole r) ? r : FootballRole.Supporter;

        /// <summary>The centre of the goal a team attacks (Blue attacks +Z).</summary>
        public static Vector3 GoalOf(Team attacking) => new Vector3(0f, 0f, attacking == Team.Blue ? HumanoidPitch.HalfLength : -HumanoidPitch.HalfLength);

        public static Vector3 Flat(Vector3 v) { v.y = 0f; return v; }
        public static float YawOf(Vector3 direction) => Quaternion.LookRotation(direction.sqrMagnitude < 1e-6f ? Vector3.forward : direction.normalized).eulerAngles.y;

        /// <summary>One decision for every player of a team.</summary>
        public void Think(Team team, IReadOnlyList<IFootballPlayer> all, Vector3 ball, Vector3 ballVelocity, bool keepAway = false)
        {
            ball = Flat(ball);
            ballVelocity = Flat(ballVelocity);
            var mine = new List<IFootballPlayer>();
            var theirs = new List<IFootballPlayer>();
            foreach (IFootballPlayer p in all) (p.Team == team ? mine : theirs).Add(p);

            IFootballPlayer lead = ChooseAttacker(team, mine, ball);
            bool defend = OpponentsHaveBall(mine, theirs, ball);
            if (!keepAway) lead = AdjustLead(team,mine,theirs,lead,ball,defend);
            bool cautious = Style(team) == TeamStyle.Cautious;               // adaptive tactics (SetAdaptive): the style chosen for this window
            IFootballPlayer blocker = null;
            Vector3 blockPoint = Vector3.zero;
            if ((defendShots || GuardOn(team)) && ChooseBlocker(team, mine, ball, ballVelocity, out blocker, out blockPoint)) ShotBlocksAttempted++;
            bool guarding = Guards(team, ball, defend, keepAway);           // the player who is not the attacker waits in front of the own goal
            foreach (IFootballPlayer p in mine)
            {
                FootballRole role = p == lead ? FootballRole.Attacker : defend || guarding || SupporterDefends(team) || cautious ? FootballRole.Defender : FootballRole.Supporter;
                if (p == blocker) role = FootballRole.Defender;               // a shot is coming: the blocker's role this tick, whatever the roles above say
                roles[p] = role;
                if (p.Down || p.Busy) continue;
                decisions.Remove(p);
                if (!keepAway && blocker != p && SpecialMove(p,ball,ballVelocity,theirs,all,defend)) continue;
                if (p == blocker) { GoTo(p, blockPoint, ball, 0.3f, all); continue; }
                IFootballPlayer mate = mine.Find(m => m != p);
                if (role == FootballRole.Attacker)
                {
                    if (!keepAway && mate != null && !mate.Busy && !mate.Down)
                    {
                        metrics.laneChecks++;
                        if (LaneClear(ball,Flat(mate.Position),theirs,laneClearance)) metrics.openLanes++;
                    }
                    if (keepAway) GoTo(p, KeepAwayPoint(ball, team), ball, 0.8f, all);
                    else if (OpponentKickingNear(theirs, ball) || (yieldContestedBall && ContestedByNearerOpponent(p, theirs, ball)))
                        GoTo(p, OutsideRadius(p.Position, ball, holdOffDistance), ball, 0.5f, all);
                    else Attack(p, mate, theirs, ball, ballVelocity, all);
                }
                else
                {
                    Vector3 point = guarding ? KeeperPoint(ball, team, guardDistance)
                                    : role == FootballRole.Defender ? DefenderPoint(team, ball, theirs, defend) : dynamicSupport ? OpenSpace(p, ball, theirs) : SupportPoint(ball, team);
                    if (keepAway) point = OutsideRadius(point, ball, restartDistance);
                    GoTo(p, point, ball, guarding ? 0.3f : role == FootballRole.Defender ? 1.2f : 1.5f, all);
                }
            }
        }

        // ---- adaptive tactics (opt-in, per team) ----
        // A team switched on with SetAdaptive learns about its opponent during the match (AdaptiveTeam.model, fed by HumanoidMatch) and a bandit
        // picks its style in windows of 30 s (AdaptiveTeam.bandit; TeamStyle): Cautious makes the second player always defend, Press sends it to
        // PressPoint while the opponents have the ball. The defender's point (DefenderPoint) is shaded toward the side the opponent attacks down and,
        // against a passing opponent, put on the lane between their ball carrier and their other player. Off by default; a team that is not
        // adaptive is commanded exactly as before.
        readonly Dictionary<Team, AdaptiveTeam> adaptive = new Dictionary<Team, AdaptiveTeam>();

        public const float SideShade = 1.5f;           // metres of shading per unit of SideBias, once the side is trusted
        public const float LaneCoverShare = 0.35f;     // the opponent's pass share above which the defender covers the pass lane ...
        public const float LaneCoverFraction = 0.4f;   // ... standing this far along the lane from their ball carrier
        public const float PressDistance = 2.5f;       // PressPoint: metres from the ball toward the own goal ...
        public const float PressCut = 1.5f;            // ... then this far toward the opponents' second player

        public bool IsAdaptive(Team team) => adaptive.ContainsKey(team);
        /// <summary>Switch a team's adaptive tactics on (a fresh AdaptiveTeam, unless it is already on) or off.</summary>
        public void SetAdaptive(Team team, bool on)
        {
            if (!on) adaptive.Remove(team);
            else if (!adaptive.ContainsKey(team)) adaptive[team] = new AdaptiveTeam(team);
        }
        /// <summary>The team's model and bandit; null when it is not adaptive.</summary>
        public AdaptiveTeam AdaptiveOf(Team team) => adaptive.TryGetValue(team, out AdaptiveTeam a) ? a : null;

        /// <summary>
        /// Where the defending player of a team stands. Not adaptive: the keeper point (defendShots on, ball in the own half) or the 40% point.
        /// Adaptive, in this order: the keeper point (same condition); while the opponents have the ball, the press point (style Press), else
        /// the pass lane (their pass share above LaneCoverShare); else the 40% point. The keeper and 40% points are shifted sideways by
        /// SideShade x SideBias metres once the opponent's side is trusted (the keeper's within the goal mouth). The shot block (ChooseBlocker)
        /// is decided by Think before any of this.
        /// </summary>
        public Vector3 DefenderPoint(Team team, Vector3 ball, IReadOnlyList<IFootballPlayer> theirs, bool opponentsHaveBall)
        {
            ball = Flat(ball);
            bool keeper = defendShots && InOwnHalf(ball, team);
            AdaptiveTeam ad = AdaptiveOf(team);
            if (Style(team) == TeamStyle.Press && !keeper && opponentsHaveBall) return PressPoint(ball,team,theirs);
            Vector3 point = keeper ? KeeperPoint(ball, team, keeperDistance) : DefendPoint(ball, team);
            if (coordinated && !keeper && opponentsHaveBall && LaneCoverPoint(ball,theirs,out var cut)) point = Vector3.Lerp(point,cut,.4f);
            if (ad == null) return point;
            if (!keeper && opponentsHaveBall)
            {
                if (ad.bandit.Current == TeamStyle.Press) return PressPoint(ball, team, theirs);
                if (ad.model.PassShare > LaneCoverShare && LaneCoverPoint(ball, theirs, out Vector3 lane)) return lane;
            }
            if (ad.model.SideTrusted)
            {
                point.x += SideShade * ad.model.SideBias;
                if (keeper) point.x = Mathf.Clamp(point.x, -PitchDimensions.GoalWidth * 0.5f, PitchDimensions.GoalWidth * 0.5f);
                point = ClampToField(point);
            }
            return point;
        }

        /// <summary>The opponent nearest the ball (the carrier) and the next nearest (the player the ball would be passed to); players who are down are skipped, the second may be null.</summary>
        static IFootballPlayer NearestTwo(IReadOnlyList<IFootballPlayer> opponents, Vector3 ball, out IFootballPlayer second)
        {
            IFootballPlayer first = null;
            second = null;
            float d1 = float.MaxValue, d2 = float.MaxValue;
            foreach (IFootballPlayer o in opponents)
            {
                if (o.Down) continue;
                float d = Vector3.Distance(Flat(o.Position), ball);
                if (d < d1) { second = first; d2 = d1; first = o; d1 = d; }
                else if (d < d2) { second = o; d2 = d; }
            }
            return first;
        }

        /// <summary>The pressing point: PressDistance from the ball toward the own goal, then PressCut toward the opponents' second player, kept inside the boards.</summary>
        public static Vector3 PressPoint(Vector3 ball, Team team, IReadOnlyList<IFootballPlayer> opponents)
        {
            ball = Flat(ball);
            Vector3 toOwn = Flat(GoalOf(team.Other()) - ball);
            Vector3 point = toOwn.sqrMagnitude < 1e-6f ? ball : ball + toOwn.normalized * PressDistance;
            NearestTwo(opponents, ball, out IFootballPlayer second);
            if (second != null)
            {
                Vector3 cut = Flat(second.Position) - point;
                if (cut.sqrMagnitude > 1e-6f) point += cut.normalized * PressCut;
            }
            return ClampToField(point);
        }

        /// <summary>The pass lane: LaneCoverFraction of the way from the opponent nearest the ball to their other player. False when they have fewer than two players up.</summary>
        public static bool LaneCoverPoint(Vector3 ball, IReadOnlyList<IFootballPlayer> opponents, out Vector3 point)
        {
            point = Vector3.zero;
            IFootballPlayer carrier = NearestTwo(opponents, Flat(ball), out IFootballPlayer other);
            if (carrier == null || other == null) return false;
            Vector3 from = Flat(carrier.Position);
            point = ClampToField(from + (Flat(other.Position) - from) * LaneCoverFraction);
            return true;
        }

        // ---- defending shots (opt-in) ----
        // A shot heading into the own goal mouth (HeadsIntoGoal, faster than shotThreatSpeed): the own player that can reach the ball's path in
        // time steps onto it (ChooseBlocker), and with the ball in the own half the defender keeps a keeper position (KeeperPoint) instead of
        // the 40% point. Off by default; switched on after A/B tests.
        public bool defendShots = false;
        public float shotThreatSpeed = 2f;             // m/s: a slower ball is no shot
        public float blockReaction = 0.3f;             // s: the player needs this long to start walking
        public float keeperDistance = 2f;              // m: the keeper position's distance from the own goal centre
        public float walkSpeed = 1.4f;                 // m/s: how fast a player gets to the path
        /// <summary>Decisions in which a blocker was assigned (the brain decides every 0.2 s: one shot makes several).</summary>
        public int ShotBlocksAttempted;
        public const float BlockStep = 0.1f;           // s between the instants ChooseBlocker tries

        /// <summary>
        /// A ball at position moving at velocity heads between the posts of the goal on the line z = goalZ (the goal mouth is PitchDimensions.GoalWidth
        /// wide, centred on x = 0): it is moving toward the line (at least 0.1 m/s along Z) and crosses it between the posts.
        /// </summary>
        public static bool HeadsIntoGoal(Vector3 position, Vector3 velocity, float goalZ)
        {
            float toLine = goalZ - position.z;
            if (velocity.z * Mathf.Sign(toLine) < 0.1f) return false;
            float x = position.x + velocity.x * (toLine / velocity.z);
            return Mathf.Abs(x) < PitchDimensions.GoalWidth * 0.5f;
        }

        /// <summary>
        /// The player that blocks a shot, and where. False when there is no shot (the ball is slower than ShotThreatSpeed or does not head into the
        /// team's own goal mouth) or no player is free (up and not kicking). The ball is taken to fly straight at constant speed (on the grass it slows,
        /// so it arrives later than this and a player that reaches a point in time here reaches it in time in the match: the estimate is conservative).
        /// For t = 0, 0.1, ... up to the ball's crossing of the goal line, q is where the ball is at t (inside the pitch's Z range), and a player can
        /// block at q when Distance / WalkSpeed + BlockReaction &lt;= t. The blocker is the free player with the earliest such t (the nearest to q if
        /// several); when nobody can reach any point, the free player nearest the crossing point goes to it anyway.
        /// </summary>
        public bool ChooseBlocker(Team team, IReadOnlyList<IFootballPlayer> mine, Vector3 ball, Vector3 ballVelocity, out IFootballPlayer blocker, out Vector3 point)
        {
            blocker = null;
            point = Vector3.zero;
            ball = Flat(ball);
            ballVelocity = Flat(ballVelocity);
            float goalZ = GoalOf(team.Other()).z;
            if (ballVelocity.magnitude <= shotThreatSpeed || !HeadsIntoGoal(ball, ballVelocity, goalZ)) return false;
            float cross = Mathf.Max(0f, (goalZ - ball.z) / ballVelocity.z);          // seconds until the ball is on the goal line
            int steps = Mathf.CeilToInt(cross / BlockStep);
            float halfLength = HumanoidPitch.HalfLength;
            for (int i = 0; i <= steps; i++)
            {
                float t = Mathf.Min(i * BlockStep, cross);
                Vector3 q = ball + ballVelocity * t;
                q.z = Mathf.Clamp(q.z, -halfLength, halfLength);
                IFootballPlayer best = null;
                float bestDistance = float.MaxValue;
                foreach (IFootballPlayer p in mine)
                {
                    if (p.Down || p.Busy) continue;
                    float d = Vector3.Distance(Flat(p.Position), q);
                    if (d / walkSpeed + blockReaction <= t && d < bestDistance) { bestDistance = d; best = p; }
                }
                if (best != null) { blocker = best; point = q; return true; }
            }
            Vector3 crossing = new Vector3(ball.x + ballVelocity.x * cross, 0f, goalZ);
            float nearest = float.MaxValue;
            foreach (IFootballPlayer p in mine)
            {
                if (p.Down || p.Busy) continue;
                float d = Vector3.Distance(Flat(p.Position), crossing);
                if (d < nearest) { nearest = d; blocker = p; }
            }
            point = crossing;
            return blocker != null;
        }

        /// <summary>The keeper position: on the line from the own goal centre to the ball, distance metres out (kept inside the boards).</summary>
        public static Vector3 KeeperPoint(Vector3 ball, Team team, float distance = 2f)
        {
            Vector3 own = GoalOf(team.Other());
            return ClampToField(own + Flat(ball - own).normalized * distance);
        }

        // ---- guarding the goal (opt-in) ----
        // When a shot on target leaves the foot, the nearest defender is a median 6.6 m from the spot 2 m in front of the goal. With the guard
        // on, the player who is not the attacker waits at that spot (KeeperPoint, guardDistance out) while the ball is guardNear to guardFar
        // from the own goal centre, and its team blocks shots as with defendShots. Theirs: only while the opponents have the ball; Always:
        // whoever has it. While the other team restarts play, only with the spot restartDistance or more from the ball. Off by default;
        // untested in matches so far.
        public enum GuardMode { Off, Theirs, Always }
        public GuardMode guard = GuardMode.Off;
        public Team? guardTeam;                        // only this team guards (null: both)
        public float guardDistance = 2f, guardNear = 3f, guardFar = 22f;

        public bool GuardOn(Team team) => guard != GuardMode.Off && (guardTeam ?? team) == team;

        /// <summary>The team's player who is not the attacker goes to the guard spot.</summary>
        public bool Guards(Team team, Vector3 ball, bool opponentsHaveBall, bool keepAway = false)
        {
            if (!GuardOn(team) || (guard != GuardMode.Always && !opponentsHaveBall)) return false;
            float distance = Vector3.Distance(Flat(ball), GoalOf(team.Other()));
            return distance >= guardNear && distance <= guardFar && (!keepAway || distance >= guardDistance + restartDistance);
        }

        /// <summary>Kick-off passes the brain asked a player to kick (ThinkKickOff), for the tests and the diagnostics.</summary>
        public int KickOffPassesAsked;
        /// <summary>The player ThinkKickOff last asked to kick.</summary>
        public IFootballPlayer LastKickOffKicker { get; private set; }

        /// <summary>The kick-off pass to a side receiver (HumanoidMatch.kickOffSpeed, kickOffFace): the ball speed asked (0: PassSpeed of its
        /// length) and the degrees the receiver waits turned from up-field toward the middle.</summary>
        public float kickOffSpeed, kickOffFace;

        /// <summary>The way a side receiver at x waits: up-field, turned degrees toward the middle of the pitch.</summary>
        public static Vector3 KickOffFacing(Team team, float x, float degrees)
        {
            Vector3 up = team == Team.Blue ? Vector3.forward : Vector3.back;
            if (degrees == 0f) return up;
            float turn = degrees * Mathf.Deg2Rad;
            return up * Mathf.Cos(turn) + (x > 0f ? Vector3.left : Vector3.right) * Mathf.Sin(turn);
        }

        /// <summary>
        /// The kick-off of a team that passes (HumanoidMatch.kickOffPass): the team's player nearest the ball is the kicker and passes to
        /// the other, who stands facing the ball. Never a shot. The kicker walks toward the ball (it starts inside the walk-in
        /// window, HumanoidMatch.KickOffKickerSpot) and kicks as soon as it can (IFootballPlayer.CanKick).
        /// With an aim (HumanoidMatch.kickOffSide) the pass goes there, not at the receiver, which stands facing up-field.
        /// </summary>
        public void ThinkKickOff(Team team, IReadOnlyList<IFootballPlayer> all, Vector3 ball, Vector3 ballVelocity, Vector3? aim = null)
        {
            ball = Flat(ball);
            var mine = new List<IFootballPlayer>();
            foreach (IFootballPlayer p in all) if (p.Team == team) mine.Add(p);
            IFootballPlayer kicker = null;
            float best = float.MaxValue;
            foreach (IFootballPlayer p in mine)
            {
                float d = Vector3.Distance(Flat(p.Position), ball);
                if (d < best) { best = d; kicker = p; }
            }
            IFootballPlayer receiver = kicker == null ? null : mine.Find(m => m != kicker);
            if (kicker == null || receiver == null) { Think(team, all, ball, ballVelocity); return; }   // nobody to pass to
            attacker[team] = kicker;
            roles[kicker] = FootballRole.Attacker;
            roles[receiver] = FootballRole.Supporter;
            if (!receiver.Down && !receiver.Busy)
            {
                // the side receiver holds, open up-field, until the pass is struck (the receive phase then walks it onto the ball): walking
                // from the start of the kick it got past the ball's path before the ball did
                receiver.Steer(YawOf(aim.HasValue ? KickOffFacing(team, receiver.Position.x, kickOffFace) : ball - Flat(receiver.Position)));
                receiver.Stand();
            }
            if (kicker.Down || kicker.Busy) return;
            Vector3 target = aim ?? Flat(receiver.Position);
            float speed = aim.HasValue && kickOffSpeed > 0f ? kickOffSpeed : PassSpeed(Vector3.Distance(ball, target));
            if (kicker.CanKick(ball, target, speed))
            {
                kicker.Kick(target, speed, true);
                KickOffPassesAsked++;
                LastKickOffKicker = kicker;
            }
            else
            {
                kicker.Steer(YawOf(ball - Flat(kicker.Position)));
                kicker.Walk();
            }
        }

        IFootballPlayer ChooseAttacker(Team team, List<IFootballPlayer> mine, Vector3 ball)
        {
            attacker.TryGetValue(team, out IFootballPlayer current);
            if (current != null && current.Busy && mine.Contains(current)) return current;
            IFootballPlayer best = null;
            float bestDistance = float.MaxValue;
            foreach (IFootballPlayer p in mine)
            {
                if (p.Down) continue;
                float d = Vector3.Distance(p.Position, ball) - (p == current ? AttackerMargin : 0f);
                if (d < bestDistance) { bestDistance = d; best = p; }
            }
            if (best == null) best = current != null && mine.Contains(current) ? current : null;   // everyone is down
            attacker[team] = best;
            return best;
        }

        /// <summary>The opponents have the ball: one of them is kicking, or their nearest player is nearer than ours.</summary>
        public static bool OpponentsHaveBall(List<IFootballPlayer> mine, List<IFootballPlayer> theirs, Vector3 ball)
        {
            float ours = float.MaxValue, them = float.MaxValue;
            foreach (IFootballPlayer p in mine) if (!p.Down) ours = Mathf.Min(ours, Vector3.Distance(p.Position, ball));
            foreach (IFootballPlayer p in theirs)
            {
                if (p.Busy) return true;
                if (!p.Down) them = Mathf.Min(them, Vector3.Distance(p.Position, ball));
            }
            return them < ours - 0.5f;
        }

        /// <summary>An opponent is kicking the ball (within 3 m of it): wait, do not walk into the kick.</summary>
        static bool OpponentKickingNear(List<IFootballPlayer> theirs, Vector3 ball)
        {
            foreach (IFootballPlayer o in theirs) if (o.Busy && Vector3.Distance(o.Position, ball) < 3f) return true;
            return false;
        }

        /// <summary>An opponent that is up, within ContestRadius of the ball and nearer to it than this player by more than ContestMargin.</summary>
        public bool ContestedByNearerOpponent(IFootballPlayer p, List<IFootballPlayer> theirs, Vector3 ball)
        {
            float mine = Vector3.Distance(Flat(p.Position), Flat(ball));
            foreach (IFootballPlayer o in theirs)
            {
                if (o.Down) continue;
                float d = Vector3.Distance(Flat(o.Position), Flat(ball));
                if (d < contestRadius && d < mine - contestMargin) return true;
            }
            return false;
        }

        void Attack(IFootballPlayer p, IFootballPlayer mate, List<IFootballPlayer> opponents, Vector3 ball, Vector3 ballVelocity, IReadOnlyList<IFootballPlayer> all)
        {
            // A reachable pass can be taken in stride even if a shot would require a full turn.
            if (shortPass && !utility && allowPasses && mate != null && !mate.Down && !mate.Busy
                && ballVelocity.magnitude < KickSpeedLimit(p.Team) && Flat(p.Position - ball).magnitude < 3.5f)
            {
                Vector3 goal = GoalOf(p.Team);
                Vector3 target = ClampToField(Flat(mate.Position) + Vector3.ClampMagnitude(Flat(mate.Velocity), 1.2f));
                float range = Vector3.Distance(ball, target);
                float goalDistance = Vector3.Distance(ball, goal);
                float speed = Mathf.Min(10f, PassSpeed(range) * 1.2f);
                if (range >= passMin && range <= Mathf.Min(passMax, 10f) && goalDistance > 7f
                    && Vector3.Distance(target, goal) < goalDistance + 1f
                    && !HeadsIntoGoal(ball, target - ball, GoalOf(p.Team.Other()).z)
                    && LaneClear(ball, target, opponents, laneClearance)
                    && p.CanKick(ball, target, speed))
                {
                    if (p is Motor.HumanoidPlayer human) human.CarryIntent = false;
                    p.Kick(target, speed, true);
                    return;
                }
            }
            Attack(p, utility ? Decide(p,mate,opponents,ball) : ChooseKick(p.Team, mate, opponents, ball), ball, ballVelocity, all);
        }

        public bool shortPass, breakOrbit;

        public void EnableSmoothPlay()
        {
            dynamicSupport = breakOrbit = shortPass = meetPass = receiving = interceptPass = precisePass = true;
        }

        // Walk out of an infeasible turn on one stable tangent. Never stop the walker
        // at the ball or relax the kick model's physical hand-over conditions.
        bool ExitOrbit(IFootballPlayer p, Vector3 ball, IReadOnlyList<IFootballPlayer> all)
        {
            var a = tracks[p];
            float now = Time.fixedTime;
            Vector3 toBall = Flat(ball - p.Position);
            float distance = toBall.magnitude;
            float error = Mathf.Abs(Mathf.DeltaAngle(p.Yaw, YawOf(toBall)));
            if (Flat(ball - a.exitBall).magnitude > .4f)
                a.exitUntil = 0;
            if (now >= a.exitUntil)
            {
                if (distance > 3.6f || error < 60f || a.stalled < 2f) return false;
                Vector3 forward = Quaternion.Euler(0, p.Yaw, 0) * Vector3.forward;
                Vector3 side = Vector3.Cross(Vector3.up, forward);
                if (Vector3.Dot(side, toBall) > 0) side = -side;
                a.exitPoint = ClampToField(Flat(p.Position) + forward * 3.5f + side * 1f);
                if (Flat(a.exitPoint - p.Position).magnitude < 2f) return false;
                a.exitBall = ball;
                a.exitUntil = now + 1.4f;
            }
            decisions[p] = "Widen turn";
            GoTo(p, a.exitPoint, ball, 0f, all, ignoreOpponents:true);
            return true;
        }

        // ---- wide approach (opt-in) ----
        // The walker turns at about 60 degrees/s in single turns, so at 1.4 m/s it cannot turn onto a target inside about 2.3 m: with the body
        // heading far from the ball it spirals around it (docs/MOTOR_SKILLS.md, "Why attackers circle a ball at rest"). With closeRadius > 0 the
        // straight-at-the-ball shortcut (FlexKick) is refused for a player within closeRadius of the ball whose heading is more than
        // closeHeading degrees off it, and the go-round waypoint is goRoundBack behind and goRoundSide beside the ball (2 and 2 before).
        // On by default: 6 interleaved block pairs, drop balls -7.3 per 12 matches (-28%, 6 of 6 pairs), kicks +22, goals +1.0; official 3 x 20 all gates
        // (docs/MOTOR_SKILLS.md, "Wide approach"). closeRadius 0 and 2/2 restore the old approach.
        public float closeRadius = 4.5f, closeHeading = 45f;   // 2.5 / 60 before "wide2" (docs/MOTOR_SKILLS.md): +18 kicks, +19 points of pass completion per 12 matches
        public float goRoundBack = 5f, goRoundSide = 5f;

        // ---- approach diagnostics (opt-in) ----
        /// <summary>Tallies, for an attacker within 3 m of a still ball: "branch|what GoTo did", for every such decision ("all") and after 6 s near the
        /// ball without a kick ("stuck"). Branches: flex, wrongSide, staging, direct. GoTo flags: clamped (waypoint pulled into the pitch), avoid (heading
        /// turned away from a player ahead), blocked, board (heading changed by the boards), then stand/walk.</summary>
        public bool traceApproach;
        public readonly Dictionary<string, int> ApproachAll = new Dictionary<string, int>(), ApproachStuck = new Dictionary<string, int>();
        string lastBranch = "", lastGo = "";
        readonly Dictionary<IFootballPlayer, float> nearSince = new Dictionary<IFootballPlayer, float>(), nearLast = new Dictionary<IFootballPlayer, float>();

        void TallyApproach(IFootballPlayer p, Vector3 ball, bool still)
        {
            if (!traceApproach || !still) return;
            float now = Time.fixedTime;
            if (Vector3.Distance(Flat(p.Position), Flat(ball)) >= 3f) { nearSince.Remove(p); return; }
            if (!nearSince.TryGetValue(p, out float since) || now - nearLast[p] > 1f) since = nearSince[p] = now;
            nearLast[p] = now;
            string key = lastBranch + "|" + lastGo;
            ApproachAll[key] = (ApproachAll.TryGetValue(key, out int n) ? n : 0) + 1;
            if (now - since > 6f) ApproachStuck[key] = (ApproachStuck.TryGetValue(key, out int m) ? m : 0) + 1;
        }

        // ---- committed approach (opt-in) ----
        // The plan is re-chosen every decision (0.2 s): the shot offset flips with the opponents' positions, a pass replaces a shot, and the side
        // the attacker goes round the ball on is recomputed from where it is. With the aim turning a few degrees each tick the attacker can be sent
        // round the ball again and again (73 drop balls in 40 matches: the nearest player was walking, at a median 1.4 m/s and 2.3 m from a ball
        // at rest, in 71 of them: drop_trace_*.csv). With the flag on, a still ball keeps one aim and one side for a bounded time.
        public bool commitApproach = false;
        public float commitShotSeconds = 8f;          // how long a shot's aim and go-round side are kept ...
        public float commitPassSeconds = 2f;          // ... a pass's target (led for a moving teammate) goes stale sooner
        public float commitBallMoved = 0.5f;          // the commitment ends when the ball has moved this far (someone touched it)
        sealed class Commitment { public Vector3 ball, target; public float speed; public bool pass; public float side; public float since, last; }
        readonly Dictionary<IFootballPlayer, Commitment> commits = new Dictionary<IFootballPlayer, Commitment>();
        /// <summary>Diagnostics: commitments started, and ended by their time limit (the side is then flipped).</summary>
        public int CommitsStarted, CommitsTimedOut;

        Commitment Commit(IFootballPlayer p, KickPlan plan, Vector3 ball)
        {
            float now = Time.fixedTime;
            if (commits.TryGetValue(p, out Commitment c))
            {
                bool gone = now - c.last > 1f;                                                       // the player was doing something else
                bool moved = Vector3.Distance(Flat(ball), Flat(c.ball)) > commitBallMoved;
                bool expired = now - c.since > (c.pass ? commitPassSeconds : commitShotSeconds);
                if (!gone && !moved && !expired) { c.last = now; return c; }
                commits.Remove(p);
                if (expired && !gone && !moved)
                {
                    CommitsTimedOut++;
                    Commitment next = NewCommitment(p, plan, ball, now);
                    next.side = -c.side;                                                             // a stalled approach tries the other side
                    commits[p] = next;
                    return next;
                }
            }
            Commitment fresh = NewCommitment(p, plan, ball, now);
            commits[p] = fresh;
            return fresh;
        }

        Commitment NewCommitment(IFootballPlayer p, KickPlan plan, Vector3 ball, float now)
        {
            CommitsStarted++;
            Vector3 dir = Flat(plan.target - ball).normalized;
            Vector3 cross = Vector3.Cross(Vector3.up, dir);
            return new Commitment { ball = Flat(ball), target = plan.target, speed = plan.speed, pass = plan.pass, since = now, last = now,
                                    side = Vector3.Dot(p.Position - ball, cross) < 0f ? -1f : 1f };
        }

        /// <summary>Approach and kick with a given plan (used by the tactical layer, which chooses the kind of kick itself).</summary>
        // ---- shots only inside the mouth (opt-in) ----
        // A kick meant as a shot (neither a pass nor a carry) is released only when its line, after any flex, crosses the goal line inside the
        // mouth, shotMargin metres or more inside each post. When the way the player is going would send it wide, in this order: the kick the
        // plan asks for (inside the mouth); shotReaim: the direction inside the mouth nearest the player's way, if the kick gate accepts it from
        // here; shotPassInstead: a pass, if one is on and can be kicked from here; else the player walks on (shotWalkOn). Off by default.
        // Waiting for the angle costs drop balls, so it can be bounded: shotPatience: once the ball has lain still this long (s), shots are
        // released as with the change off (0: no limit). shotNearOnly: only shots from within shotRange are held to the mouth.
        // shotWalkOn (on unless switched off): the approach is left as it was: a player that would have walked onto the ball for a kick that goes
        // wide still walks onto it (and may nudge it), only the wide kick is not released; without it that player goes round to the ball's far
        // side first, which in the built matches gave more shots on target and more drop balls.
        public bool shotsInsideGoal;
        public bool shotWalkOn = true;
        public float shotPatience;
        public bool shotNearOnly;
        public float shotMargin = 0.25f;
        public bool shotReaim = true;
        public bool shotPassInstead;
        /// <summary>Kicks asked (a kick that misses the ball and is asked again counts again): shots re-aimed, passes made instead of a shot.</summary>
        public int ShotsReaimed, ShotsPassed;

        /// <summary>A ball kicked from ball along direction crosses the goal line z = goalZ at least margin metres inside each post.</summary>
        public static bool IntoMouth(Vector3 ball, Vector3 direction, float goalZ, float margin)
        {
            float toLine = goalZ - ball.z;
            if (direction.z * toLine <= 0f) return false;
            float x = ball.x + direction.x * (toLine / direction.z);
            return Mathf.Abs(x) <= PitchDimensions.GoalWidth * 0.5f - margin + 1e-3f;
        }

        /// <summary>The unit direction from the ball that is IntoMouth and nearest in angle to direction (direction itself when it is).</summary>
        public static Vector3 NearestIntoMouth(Vector3 ball, Vector3 direction, float goalZ, float margin)
        {
            direction = Flat(direction).normalized;
            if (IntoMouth(ball, direction, goalZ, margin)) return direction;
            float half = PitchDimensions.GoalWidth * 0.5f - margin;
            Vector3 one = Flat(new Vector3(-half, 0f, goalZ) - ball).normalized, other = Flat(new Vector3(half, 0f, goalZ) - ball).normalized;
            return Vector3.Angle(direction, one) <= Vector3.Angle(direction, other) ? one : other;
        }

        /// <summary>A pass made because no shot could be: to a teammate that is up and free, nearer the goal, in range, the lane clear, from here.</summary>
        bool TryPassInstead(IFootballPlayer p, Vector3 ball, IReadOnlyList<IFootballPlayer> all)
        {
            if (!allowPasses) return false;
            IFootballPlayer mate = null;
            var theirs = new List<IFootballPlayer>();
            foreach (IFootballPlayer q in all)
                if (q.Team != p.Team) theirs.Add(q);
                else if (q != p) mate = q;
            if (mate == null || mate.Down || mate.Busy) return false;
            Vector3 goal = GoalOf(p.Team);
            Vector3 target = LeadTarget(ball, mate.Position, mate.Velocity, out float speed);
            float range = Vector3.Distance(Flat(ball), target);
            if (range < passMin || range > passMax || Vector3.Distance(target, goal) >= Vector3.Distance(Flat(ball), goal)
                || !LaneClear(ball, target, theirs, laneClearance) || !p.CanKick(ball, target, speed)) return false;
            if (p is Motor.HumanoidPlayer human) human.CarryIntent = false;
            p.Kick(target, speed, true);
            ShotsPassed++;
            return true;
        }

        /// <summary>shotsInsideGoal, the flexed kick goes wide: the shot the plan asks for if the gate accepts it, else ReaimOrPass.</summary>
        bool ShootAnotherWay(IFootballPlayer p, Vector3 ball, KickPlan plan, float goalZ, IReadOnlyList<IFootballPlayer> all)
        {
            if (p.CanKick(ball, plan.target, plan.speed)) { p.Kick(plan.target, plan.speed, false); return true; }
            return ReaimOrPass(p, ball, plan, goalZ, all);
        }

        bool ReaimOrPass(IFootballPlayer p, Vector3 ball, KickPlan plan, float goalZ, IReadOnlyList<IFootballPlayer> all)
        {
            if (shotReaim)
            {
                Vector3 reaimed = Flat(ball) + NearestIntoMouth(ball, ball - p.Position, goalZ, shotMargin) * Flat(plan.target - ball).magnitude;
                if (p.CanKick(ball, reaimed, plan.speed)) { p.Kick(reaimed, plan.speed, false); ShotsReaimed++; return true; }
            }
            return shotPassInstead && TryPassInstead(p, ball, all);
        }

        public void Attack(IFootballPlayer p, KickPlan plan, Vector3 ball, Vector3 ballVelocity, IReadOnlyList<IFootballPlayer> all)
        {
            bool still = ballVelocity.magnitude < KickSpeedLimit(p.Team);
            float stalled = Track(p,ball,plan,still);
            bool escapeNow = escape && still && stationarySeconds >= 6f;
            if (escapeNow || (RecoveryReady && stalled >= 6f))
            {
                commits.Remove(p);
                Vector3 ahead=Flat(ball-p.Position).normalized;
                Vector3 destination=ClampToField(ball+ahead*4);
                // Never push a trapped ball back towards our own goal mouth.
                if (Flat(destination-ball).magnitude>1.5f &&
                    !HeadsIntoGoal(ball,destination-ball,GoalOf(p.Team.Other()).z))
                {
                    plan = new KickPlan { target=destination, speed=PassSpeed(4), carry=true };
                    decisions[p]="Escape";
                }
            }
            // rollkick: a rolling ball that may be kicked is approached, and aimed from, where the player will meet it
            if (still && RollKickFor(p.Team) > 0f && p is IMeetsRollingBall roller && roller.TryMeet(ball, ballVelocity, plan.target, plan.speed, out Vector3 meet))
            {
                ball = meet;
                ballVelocity = Vector3.zero;
            }
            bool wallKick = plan.wall;                                   // the commitment below keeps only the target, speed and pass flag
            Commitment commit = null;
            if (commitApproach && still)
            {
                commit = Commit(p, plan, ball);
                plan = new KickPlan { target = commit.target, speed = commit.speed, pass = commit.pass };
            }
            bool shot = shotsInsideGoal && !plan.pass && !plan.carry
                        && (shotPatience <= 0f || stationarySeconds < shotPatience)
                        && (!shotNearOnly || Vector3.Distance(ball, GoalOf(p.Team)) <= shotRange);
            float goalZ = GoalOf(p.Team).z;
            if (shot && !IntoMouth(ball, plan.target - ball, goalZ, shotMargin))
                plan.target = Flat(ball) + NearestIntoMouth(ball, plan.target - ball, goalZ, shotMargin) * Flat(plan.target - ball).magnitude;
            // coming at the ball from a good enough side: kick the way the player is going, turned toward the target
            if (p is Motor.HumanoidPlayer human) human.CarryIntent=plan.carry;
            bool tooCloseToTurn = closeRadius > 0f && Vector3.Distance(Flat(p.Position), Flat(ball)) < closeRadius
                                  && Mathf.Abs(Mathf.DeltaAngle(p.Yaw, YawOf(Flat(ball) - Flat(p.Position)))) > closeHeading;
            if (breakOrbit && still && tooCloseToTurn && ExitOrbit(p, ball, all)) return;
            bool replan = !escapeNow && RecoveryReady && still && tracks[p].replanUntil > Time.fixedTime;
            if (still && !escapeNow && !replan && !(RecoveryReady && stalled >= 6) && !(recoveryTouch && stalled >= 3) && !tooCloseToTurn && FlexKick(p, ball, plan, out Vector3 flexTarget)
                && (!shot || shotWalkOn || IntoMouth(ball, flexTarget - ball, goalZ, shotMargin)))
            {
                bool wide = shot && !IntoMouth(ball, flexTarget - ball, goalZ, shotMargin);      // only with shotWalkOn: not to be released
                if (!wide && p.CanKick(ball, flexTarget, plan.speed)) { p.Kick(flexTarget, plan.speed, plan.pass); if (wallKick) WallPassKicksAsked++; return; }
                if (wide && ShootAnotherWay(p, ball, plan, goalZ, all)) return;
                if (breakOrbit && !plan.pass && TryOutlet(p, ball)) return;
                lastBranch = "flex";
                GoTo(p, ball, ball, 0f, all, ignoreOpponents: true, turnFirstNear: ball);
                TallyApproach(p, ball, still);
                return;
            }
            if (still && p.CanKick(ball, plan.target, plan.speed))
            {
                p.Kick(plan.target, plan.speed, plan.pass);
                if (wallKick) WallPassKicksAsked++;
                return;
            }
            if (shot && still && !escapeNow && ReaimOrPass(p, ball, plan, goalZ, all)) return;
            if (breakOrbit && still && (stalled >= 1f || stationarySeconds >= 4f) && TryOutlet(p, ball)) return;
            if (touchApproach && (!recoveryTouch || stalled >= 3) && still && TouchTarget(p, ball, plan, out Vector3 touchTarget) && p.CanKick(ball, touchTarget, touchSpeed))
            {
                TouchesAsked++;
                p.Kick(touchTarget, touchSpeed, false);
                return;
            }
            if (replan && (steadyRecovery || stalled < 3) && Flat(tracks[p].recoveryPoint-p.Position).magnitude > .8f)
            {
                decisions[p]="Reposition";
                GoTo(p,tracks[p].recoveryPoint,ball,0f,all,ignoreOpponents:true,turnFirstNear:ball);
                return;
            }
            if (escapeNow && plan.carry)
            {
                // A single straight run-up prevents switching sides at every decision.
                GoTo(p,ball,ball,0f,all,ignoreOpponents:true,turnFirstNear:ball);
                return;
            }
            bool ours = OurBodyTouch(p.Team);
            if (!still && ours && restApproach && (restApproachTeam ?? p.Team) == p.Team)
            {
                GoBehindRest(p, plan, ball, ballVelocity, all);
                return;
            }
            float back = goRoundBack, beside = goRoundSide, staging = approachBack;
            if (tightLoop && (tightLoopTeam ?? p.Team) == p.Team && ours && Time.fixedTime - touchedAt <= TightSeconds)
            {
                back = staging = tightBack;
                beside = TightAside * tightBack;
            }
            // a moving ball: head for where it will be in a moment
            Vector3 b = ball + ballVelocity * Mathf.Min(1.5f, Vector3.Distance(p.Position, ball) / 1.5f);
            Vector3 kickDirection = Flat(plan.target - b).normalized;
            Vector3 offset = p.Position - b;
            Vector3 waypoint;
            if (Vector3.Dot(offset, kickDirection) > -0.5f)
            {
                // on the wrong side of the ball: go round it, to a point behind it on the side the player is on
                Vector3 side = Vector3.Cross(Vector3.up, kickDirection);
                if (commit != null) side *= commit.side;
                else if (Vector3.Dot(offset, side) < 0f) side = -side;
                waypoint = b - kickDirection * back + side * beside;
                lastBranch = "wrongSide";
            }
            else if (Vector3.Angle(offset, -kickDirection) > 30f && Vector3.Distance(p.Position, b - kickDirection * staging) > 1f)
            { waypoint = b - kickDirection * staging; lastBranch = "staging"; }   // onto the kick line, behind the ball
            else { waypoint = b; lastBranch = "direct"; }                              // on the kick line: walk at the ball
            // the go-round, staging and direct waypoints are approach waypoints: with runOff and the ball by a line they may lie outside it
            GoTo(p, waypoint, b, 0f, all, ignoreOpponents: true, turnFirstNear: b, allowRunOff: runOff && BoardDistance(Flat(ball)) < runOffBallDistance);
            TallyApproach(p, ball, still);
        }

        bool TryOutlet(IFootballPlayer p, Vector3 ball)
        {
            Vector3 way = Flat(ball - p.Position);
            if (way.sqrMagnitude > 12.25f || way.sqrMagnitude < .01f) return false;
            Vector3 aim = Flat(GoalOf(p.Team) - ball).normalized;
            Vector3 dir = Vector3.RotateTowards(way.normalized, aim, 22f * Mathf.Deg2Rad, 0f);
            Vector3 target = ball + dir * 4f;
            if (Vector3.Dot(dir, aim) < .1f || HeadsIntoGoal(ball, dir, GoalOf(p.Team.Other()).z)
                || Flat(ClampToField(target) - target).magnitude > 1f || !p.CanKick(ball, target, 6.7f)) return false;
            if (p is Motor.HumanoidPlayer human) human.CarryIntent = true;
            p.Kick(target, 6.7f, false);
            return true;
        }

        // Soft touches (HumanoidPlayer.TouchKicks, off): a player near a ball it cannot kick yet, facing it within the touch window, nudges it
        // along its own way to the ball, turned up to touchFlex degrees toward the aim, instead of orbiting it.
        public bool touchApproach = false;
        public float touchSpeed = 3f, touchRadius = 2.5f, touchFlex = 45f, touchAimLimit = 70f;
        public int TouchesAsked { get; private set; }

        /// <summary>The target of a soft touch from here, or false when the player is too far or the ball would not go the right way.</summary>
        public bool TouchTarget(IFootballPlayer p, Vector3 ball, KickPlan plan, out Vector3 target)
        {
            target = plan.target;
            Vector3 way = Flat(ball - p.Position), aim = Flat(plan.target - ball);
            if (way.magnitude > touchRadius || way.sqrMagnitude < 1e-4f || aim.sqrMagnitude < 1e-4f) return false;
            Vector3 kick = Vector3.RotateTowards(way.normalized, aim.normalized, touchFlex * Mathf.Deg2Rad, 0f);
            if (Vector3.Angle(kick, aim) > touchAimLimit) return false;
            target = Flat(ball) + kick * 6f;
            return true;
        }

        /// <summary>
        /// A kick. wall: a pass off the touch-line board (target is the teammate's mirror image across that board; the ball bounces back to
        /// the teammate). carry: a short kick upfield in the own half, when no shot is allowed there and no pass is possible.
        /// </summary>
        public struct KickPlan { public Vector3 target; public float speed; public bool pass; public bool wall; public bool carry; }

        public float lineFlex = 35f;          // degrees the kick may turn away from the player's way to the ball ...
        public float farShotFlex = 75f;       // ... ending this close to the aim: far from goal, any kick upfield helps
        public float nearShotFlex = 35f;      // within ShotRange: toward the goal (12 at first: slow walkers rarely lined up that well)
        public float edgeMargin = 2.5f;       // metres from a line within which any kick back toward the middle will do (FarShotFlex)
        public float passFlex = 20f;

        /// <summary>
        /// The walker turns slowly (one turn at a time, then a pause), so lining up exactly on the kick line takes long
        /// loops. Instead, when the player's way to the ball is close enough to the aim, kick along that way turned up to
        /// LineFlex degrees toward the aim (the kicker takes over within 30 degrees of the kick line): a dribble upfield
        /// far from goal, a shot only when it still points at the goal mouth, a pass only roughly at the teammate.
        /// </summary>
        public bool FlexKick(IFootballPlayer p, Vector3 ball, KickPlan plan, out Vector3 target)
        {
            target = plan.target;
            Vector3 way = Flat(ball - p.Position);
            Vector3 aim = Flat(plan.target - ball);
            if (way.sqrMagnitude < 1e-4f || aim.sqrMagnitude < 1e-4f) return false;
            Vector3 kick = Vector3.RotateTowards(way.normalized, aim.normalized, lineFlex * Mathf.Deg2Rad, 0f);
            float toGoal = Vector3.Distance(Flat(ball), GoalOf(p.Team));
            bool nearEdge = Mathf.Abs(ball.x) > HumanoidPitch.HalfWidth - edgeMargin || Mathf.Abs(ball.z) > HumanoidPitch.HalfLength - edgeMargin;
            float flex = plan.pass ? passFlex : toGoal > shotRange || nearEdge ? farShotFlex : nearShotFlex;
            // Limit planned lateral miss at the receiver to 0.8 m on precision trials.
            if (precisePass && plan.pass && !plan.wall)
                flex=Mathf.Min(flex,Mathf.Atan2(.8f,aim.magnitude)*Mathf.Rad2Deg);
            if (Vector3.Angle(kick, aim) > flex) return false;
            target = Flat(ball) + kick * aim.magnitude;
            return true;
        }

        /// <summary>Pass to the teammate (led) when that is possible and useful, else shoot.</summary>
        public KickPlan ChooseKick(Team team, IFootballPlayer mate, List<IFootballPlayer> opponents, Vector3 ball)
        {
            Vector3 goal = GoalOf(team);
            float toGoal = Vector3.Distance(ball, goal);
            if (noShotOwnHalf && InOwnHalf(ball, team)) return ChooseOwnHalfKick(team, mate, opponents, ball, goal, toGoal);
            if (allowPasses && toGoal > shotRange && mate != null && !mate.Down && !mate.Busy)
            {
                Vector3 target = LeadTarget(ball, mate.Position, mate.Velocity, out float speed);
                float d = Vector3.Distance(ball, target);
                if (d >= passMin && d <= passMax && Vector3.Distance(target, goal) < toGoal - passGain && LaneClear(ball, target, opponents, laneClearance))
                    return new KickPlan { target = target, speed = speed, pass = true };
            }
            return new KickPlan { target = goal + new Vector3(BestShotOffset(ball, goal, opponents), 0f, 0f), speed = shotSpeed, pass = false };
        }

        // ---- no shot from the own half (opt-in) ----
        // Rule (the user's): a player may not shoot at the goal from before the half line; the best play is a pass to the teammate, then a
        // pass off the board (a "wall pass", wallPasses), and otherwise a short carry upfield. Both off by default; switched on after A/B tests.
        public bool noShotOwnHalf = false;
        /// <summary>With noShotOwnHalf: when the direct pass is not possible, try a pass off the touch-line board (nearer board first).</summary>
        public bool wallPasses = false;
        /// <summary>A wall pass is kicked this much faster than a direct pass of the same total path (the board takes some speed off the ball), at most 10 m/s.</summary>
        public float wallPassSpeedGain = 1.15f;
        /// <summary>The longest wall pass, ball to board plus board to teammate, in metres.</summary>
        public float wallPassMaxPath = 18f;
        /// <summary>Plans ChooseKick returned (decisions, not kicks: the brain decides every 0.2 s): wall passes and carries.</summary>
        public int WallPassesChosen, CarriesChosen;
        /// <summary>Wall-pass kicks the brain asked a player to make (Attack, at the p.Kick call; a kick that misses the ball and is asked again counts again).</summary>
        public int WallPassKicksAsked;

        /// <summary>The ball is in the team's own half (Blue defends -Z, Orange +Z). The half line itself belongs to neither.</summary>
        public static bool InOwnHalf(Vector3 ball, Team team) => team == Team.Blue ? ball.z < 0f : ball.z > 0f;

        /// <summary>The kick from the own half with noShotOwnHalf on: a pass to the teammate, else a wall pass (wallPasses), else a carry. Never a shot.</summary>
        KickPlan ChooseOwnHalfKick(Team team, IFootballPlayer mate, List<IFootballPlayer> opponents, Vector3 ball, Vector3 goal, float toGoal)
        {
            if (allowPasses && mate != null && !mate.Down && !mate.Busy)
            {
                Vector3 target = LeadTarget(ball, mate.Position, mate.Velocity, out float speed);
                float d = Vector3.Distance(ball, target);
                // passGain is 0 here: any pass that gains ground on the goal will do from the own half
                bool ahead = Vector3.Distance(target, goal) < toGoal;
                if (d >= passMin && d <= passMax && ahead && LaneClear(ball, target, opponents, laneClearance))
                    return new KickPlan { target = target, speed = speed, pass = true };
                if (wallPasses && ahead)
                {
                    float first = ball.x >= 0f ? 1f : -1f;
                    for (int i = 0; i < 2; i++)
                    {
                        float side = i == 0 ? first : -first;
                        if (!WallPassTarget(ball, target, side, opponents, laneClearance, out Vector3 aim, out Vector3 bounce)) continue;
                        float path = Vector3.Distance(Flat(ball), bounce) + Vector3.Distance(bounce, Flat(target));
                        if (path > wallPassMaxPath) continue;
                        WallPassesChosen++;
                        return new KickPlan { target = aim, speed = Mathf.Min(10f, PassSpeed(path) * wallPassSpeedGain), pass = true, wall = true };
                    }
                }
            }
            CarriesChosen++;
            Vector3 ahead4 = ClampToField(Flat(ball) + Flat(goal - ball).normalized * 4f);
            return new KickPlan { target = ahead4, speed = PassSpeed(4f), pass = false, carry = true };
        }

        /// <summary>
        /// A pass off the touch-line board on one side (side &gt;= 0: the +X board, else -X). The boards' inner faces are on the touch lines
        /// (x = side x HalfWidth), so a ball kicked at target's mirror image across that line, aim, meets the board at bounce and comes back to
        /// target. False when the ball or the target is not inside that board, the bounce is in a corner cut (more than HalfLength - CornerCut - 1
        /// from the middle), or either leg (ball to bounce, bounce to target) has an opponent within clearance. The path length and whether the
        /// target is upfield are the caller's to check.
        /// </summary>
        public static bool WallPassTarget(Vector3 ball, Vector3 target, float side, IEnumerable<IFootballPlayer> opponents, float clearance,
                                          out Vector3 aim, out Vector3 bounce)
        {
            ball = Flat(ball); target = Flat(target);
            float s = side >= 0f ? 1f : -1f, wall = s * HumanoidPitch.HalfWidth;
            aim = bounce = Vector3.zero;
            if ((wall - ball.x) * s < 0f || (wall - target.x) * s < 0f) return false;        // on the board's far side
            aim = new Vector3(2f * wall - target.x, 0f, target.z);
            float run = aim.x - ball.x;
            if (Mathf.Abs(run) < 1e-4f) return false;
            float t = (wall - ball.x) / run;
            if (t < 0f || t > 1f) return false;
            bounce = new Vector3(wall, 0f, ball.z + (aim.z - ball.z) * t);
            if (Mathf.Abs(bounce.z) >= HumanoidPitch.HalfLength - CornerCut - 1f) return false;
            return LaneClear(ball, bounce, opponents, clearance) && LaneClear(bounce, target, opponents, clearance);
        }

        /// <summary>A pass's speed for its length: 6 to 10 m/s (the kicker's pass range).</summary>
        public static float PassSpeed(float distance) => Mathf.Clamp(5f + 0.35f * distance, 6f, 10f);

        /// <summary>
        /// Where to pass to a moving teammate: where it will be when the ball arrives (the ball slows on the grass,
        /// so it travels at about 80% of its kick speed on average), and the pass speed for that length.
        /// </summary>
        public static Vector3 LeadTarget(Vector3 ball, Vector3 mate, Vector3 mateVelocity, out float speed)
        {
            ball = Flat(ball); mate = Flat(mate); mateVelocity = Flat(mateVelocity);
            Vector3 target = mate;
            speed = PassSpeed(Vector3.Distance(ball, target));
            for (int i = 0; i < 2; i++)
            {
                float travel = Vector3.Distance(ball, target) / (0.8f * speed);
                target = mate + mateVelocity * travel;
                speed = PassSpeed(Vector3.Distance(ball, target));
            }
            return target;
        }

        /// <summary>No opponent within clearance metres of the line from a to b.</summary>
        public static bool LaneClear(Vector3 a, Vector3 b, IEnumerable<IFootballPlayer> opponents, float clearance)
        {
            foreach (IFootballPlayer o in opponents)
                if (DistanceToSegment(o.Position, a, b) < clearance) return false;
            return true;
        }

        public static float DistanceToSegment(Vector3 p, Vector3 a, Vector3 b)
        {
            p = Flat(p); a = Flat(a); b = Flat(b);
            Vector3 ab = b - a;
            float t = ab.sqrMagnitude < 1e-6f ? 0f : Mathf.Clamp01(Vector3.Dot(p - a, ab) / ab.sqrMagnitude);
            return Vector3.Distance(p, a + ab * t);
        }

        /// <summary>Across the goal mouth, the aim point whose line from the ball passes farthest from every opponent (the centre when it is clear).</summary>
        public static float BestShotOffset(Vector3 ball, Vector3 goal, IEnumerable<IFootballPlayer> opponents)
        {
            float best = 0f, bestScore = float.MinValue;
            foreach (float x in ShotOffsets)
            {
                Vector3 aim = goal + new Vector3(x, 0f, 0f);
                float clear = 3f;                                         // beyond 3 m an opponent does not matter
                foreach (IFootballPlayer o in opponents) if (!o.Down) clear = Mathf.Min(clear, DistanceToSegment(o.Position, ball, aim));
                float score = clear - 0.1f * Mathf.Abs(x);                // the centre forgives an inaccurate kick
                if (score > bestScore) { bestScore = score; best = x; }
            }
            return best;
        }

        public static Vector3 DefendPoint(Vector3 ball, Team team)
        {
            Vector3 own = GoalOf(team.Other());
            Vector3 toBall = Flat(ball - own);
            float d = toBall.magnitude;
            if (d < 1e-3f) return own;
            return own + toBall / d * Mathf.Clamp(d * 0.4f, Mathf.Min(2f, d), Mathf.Max(0f, d - 2f));
        }

        public static Vector3 SupportPoint(Vector3 ball, Team team)
        {
            Vector3 point = ball + Flat(GoalOf(team) - ball).normalized * 5f;
            point.x = (ball.x > 0f ? -1f : 1f) * HumanoidPitch.HalfWidth * 0.5f;                                // the far side
            point.x = Mathf.Clamp(point.x, -HumanoidPitch.HalfWidth + 1f, HumanoidPitch.HalfWidth - 1f);
            point.z = Mathf.Clamp(point.z, -HumanoidPitch.HalfLength + 1f, HumanoidPitch.HalfLength - 1f);
            return point;
        }

        /// <summary>RestartDistance from the ball, toward the team's own goal.</summary>
        public Vector3 KeepAwayPoint(Vector3 ball, Team team) => Flat(ball) + Flat(GoalOf(team.Other()) - ball).normalized * restartDistance;

        static Vector3 OutsideRadius(Vector3 point, Vector3 center, float radius)
        {
            Vector3 d = Flat(point - center);
            if (d.magnitude >= radius) return point;
            return Flat(center) + (d.sqrMagnitude < 1e-6f ? Vector3.back : d.normalized) * radius;
        }

        /// <summary>
        /// The humanoid pitch has boards round it, their inner faces on the lines, with the corners cut CornerCut metres
        /// (HumanoidMatchBuilder). Players pass through them in the match (HumanoidMatch.playersHitBoards: on contact the
        /// walker fell), but should look as if they do not: no one is sent nearer than BoardClearance to them, a player
        /// walking toward one within BoardSteer slides along it instead, and within BoardClearance turns back in
        /// (SteerOffBoards); a player whose target was pulled in from the boards stops ClampedStandWithin from it.
        /// </summary>
        public const float CornerCut = 1.5f;
        public const float BoardClearance = 1.2f;
        public const float BoardSteer = 2f;
        public const float ClampedStandWithin = 0.6f;   // metres from a target pulled in from the boards at which a player stops

        // ---- running off the pitch (opt-in) ----
        // Going round a ball near a line with every target kept 1.2 m inside the lines forces a tight orbit (the walker can only settle on a
        // circle of about 2.3 m), which is where circling and falls come from. With runOff on, the approach waypoints (Attack: the go-round, the
        // staging and the direct one) of a ball within runOffBallDistance of a line may lie up to runOffAllowance metres outside the lines
        // (ClampToRunOff; never behind a goal), the boards are taken that much farther out while the player is on such an approach, and a
        // player outside the lines on any other errand turns back in by turns of at most 90 degrees (GentleReturn). Every other target keeps
        // the clamp. Off by default; switched on after A/B tests.
        public bool runOff = false;
        public float runOffAllowance = 1.5f;           // metres beyond the lines an approach waypoint may lie
        public float runOffBallDistance = 3f;          // the ball is this near a line (BoardDistance) for the approach to run off
        public const float GentleTurn = 90f;           // degrees: the most a returning player's heading differs from its yaw (the walker's trained turns)

        /// <summary>The point, kept BoardClearance inside the boards (corner cuts included).</summary>
        public static Vector3 ClampToField(Vector3 point)
        {
            float w = HumanoidPitch.HalfWidth - BoardClearance, l = HumanoidPitch.HalfLength - BoardClearance;
            float x = Mathf.Clamp(point.x, -w, w), z = Mathf.Clamp(point.z, -l, l);
            // a corner cut: the sum of the distances to the two lines must be at least CornerCut + BoardClearance x sqrt 2
            float sx = Mathf.Sign(x), sz = Mathf.Sign(z);
            float sum = (HumanoidPitch.HalfWidth - sx * x) + (HumanoidPitch.HalfLength - sz * z);
            float need = CornerCut + BoardClearance * Mathf.Sqrt(2f);
            if (sum < need) { x -= sx * (need - sum) * 0.5f; z -= sz * (need - sum) * 0.5f; }
            return new Vector3(x, 0f, z);
        }

        /// <summary>
        /// Like ClampToField, but the limits are the lines plus allowance (and the corner cut moved out by the same amount) instead of
        /// BoardClearance inside them, except behind a goal: for |x| below half the goal width plus 1 m the z limit stays BoardClearance inside
        /// the goal line (nobody is sent into a goal).
        /// </summary>
        public static Vector3 ClampToRunOff(Vector3 point, float allowance)
        {
            float w = HumanoidPitch.HalfWidth + allowance, l = HumanoidPitch.HalfLength + allowance;
            float x = Mathf.Clamp(point.x, -w, w);
            if (Mathf.Abs(x) < HumanoidPitch.GoalWidth * 0.5f + 1f) l = HumanoidPitch.HalfLength - BoardClearance;
            float z = Mathf.Clamp(point.z, -l, l);
            // the corner cut, allowance outside it: the sum of the distances to the two lines must be at least CornerCut - allowance x sqrt 2
            float sx = Mathf.Sign(x), sz = Mathf.Sign(z);
            float sum = (HumanoidPitch.HalfWidth - sx * x) + (HumanoidPitch.HalfLength - sz * z);
            float need = CornerCut - allowance * Mathf.Sqrt(2f);
            if (sum < need) { x -= sx * (need - sum) * 0.5f; z -= sz * (need - sum) * 0.5f; }
            return new Vector3(x, 0f, z);
        }

        /// <summary>The wanted yaw, but at most maxTurn degrees from the current yaw (a player outside the lines comes back in by turns the walker was trained for).</summary>
        public static float GentleReturn(float currentYaw, float wantedYaw, float maxTurn = GentleTurn)
            => Mathf.Repeat(currentYaw + Mathf.Clamp(Mathf.DeltaAngle(currentYaw, wantedYaw), -maxTurn, maxTurn), 360f);

        /// <summary>With runOff, a player outside the lines that is not on an allowed approach steers by GentleReturn.</summary>
        float ReturnYaw(IFootballPlayer p, float yaw, bool onApproach)
            => runOff && !onApproach && BoardDistance(Flat(p.Position)) < 0f ? GentleReturn(p.Yaw, yaw) : yaw;

        /// <summary>Metres from the point to the nearest board's inner face (touch lines, goal lines, corner cuts); negative beyond it.</summary>
        public static float BoardDistance(Vector3 p)
        {
            float w = HumanoidPitch.HalfWidth, l = HumanoidPitch.HalfLength;
            float d = Mathf.Min(Mathf.Min(w - p.x, w + p.x), Mathf.Min(l - p.z, l + p.z));
            float corners = Mathf.Min(w - Mathf.Abs(p.x) + l - Mathf.Abs(p.z) - CornerCut, float.MaxValue) / Mathf.Sqrt(2f);
            return Mathf.Min(d, corners);
        }

        /// <summary>
        /// The wanted heading, with any part toward a board within BoardSteer taken out (the player slides along it),
        /// and within BoardClearance turned in, the more the nearer. With an allowance every board is taken that many metres farther out (a
        /// player on a run-off approach slides and is pushed back near the run-off limit, not at the line).
        /// </summary>
        public static float SteerOffBoards(Vector3 position, float yaw, float allowance = 0f)
        {
            Vector3 h = Quaternion.Euler(0f, yaw, 0f) * Vector3.forward, pushed = Vector3.zero;
            float x = position.x, z = position.z, w = HumanoidPitch.HalfWidth, l = HumanoidPitch.HalfLength;
            void Board(Vector3 outward, float distance)
            {
                if (distance > BoardSteer) return;
                float d = Vector3.Dot(h, outward);
                if (d > 0f) h -= outward * d;
                if (distance >= BoardClearance) return;
                float push = 1f - Mathf.Max(0f, distance) / BoardClearance;
                pushed -= outward;
                h -= outward * push;
            }
            Board(Vector3.right, w - x + allowance);
            Board(Vector3.left, w + x + allowance);
            Board(Vector3.forward, l - z + allowance);
            Board(Vector3.back, l + z + allowance);
            float r2 = Mathf.Sqrt(2f);
            foreach (float sx in new[] { -1f, 1f })
                foreach (float sz in new[] { -1f, 1f })
                    Board(new Vector3(sx, 0f, sz) / r2, ((w - sx * x) + (l - sz * z) - CornerCut) / r2 + allowance);
            if (h.sqrMagnitude < 0.05f) h = pushed;                     // straight at the board: turn back in
            return h.sqrMagnitude < 1e-6f ? yaw : YawOf(h);
        }

        /// <summary>Walk to point (kept near the pitch); within standWithin of it, stand facing lookAt.</summary>
        // turn on the spot within turnFirstRadius of the ball when the heading is turnFirstAngle off: off (0), since
        // stopping to turn cost more falls (stop and idle) than the orbits it saved
        public float turnFirstRadius = 0f;
        public float turnFirstAngle = 60f;             // ... when its heading is this far off: slow walking turns orbit the ball
        // hysteresis: a player this brain stood (within standWithin) walks again only when the point is standWithin + restartMargin away.
        // Every walk start snaps the body into the walk clip's pose, and 29 of 48 walk falls came within 2 s of one (fall_log2.csv)
        public float restartMargin = 0f;
        readonly HashSet<IFootballPlayer> standing = new HashSet<IFootballPlayer>();
        /// <summary>Diagnostics: GoTo calls that told a walking player to stand, by reason.</summary>
        public int StandsInRadius, StandsBlocked, StandsTurnFirst;

        /// <summary>Walk to a point with the brain's separation and board rules (for the tactical layer).</summary>
        public void MoveTo(IFootballPlayer p, Vector3 point, Vector3 lookAt, float standWithin, IReadOnlyList<IFootballPlayer> all)
            => GoTo(p, point, lookAt, standWithin, all);

        void GoTo(IFootballPlayer p, Vector3 point, Vector3 lookAt, float standWithin, IReadOnlyList<IFootballPlayer> all, bool ignoreOpponents = false, Vector3? turnFirstNear = null, bool allowRunOff = false)
        {
            Vector3 wanted = Flat(point);
            point = allowRunOff ? ClampToRunOff(point, runOffAllowance) : ClampToField(point);
            targets[p] = point;
            string go = traceApproach && Vector3.Distance(wanted, point) > 0.1f ? "clamped," : "";
            // a target by the boards (a ball against one): stop where it was pulled in to and wait facing it, rather than
            // walk on through it to the board (the ramps roll a ball at rest by a board back out)
            if (Vector3.Distance(wanted, point) > 0.1f) standWithin = Mathf.Max(standWithin, ClampedStandWithin);
            Vector3 to = Flat(point - p.Position);
            if (to.magnitude <= standWithin || (standing.Contains(p) && to.magnitude <= standWithin + restartMargin))
            {
                p.Steer(ReturnYaw(p, YawOf(lookAt - p.Position), allowRunOff));
                if (traceApproach) lastGo = go + "standInRadius";
                if (!standing.Contains(p)) StandsInRadius++;
                p.Stand();
                standing.Add(p);
                return;
            }
            standing.Remove(p);
            float avoidedYaw = Avoid(p, YawOf(to), all, ignoreOpponents, out bool blocked);
            float yaw = ReturnYaw(p, SteerOffBoards(p.Position, avoidedYaw, allowRunOff ? runOffAllowance : 0f), allowRunOff);
            p.Steer(yaw);
            if (traceApproach)
            {
                if (Mathf.Abs(Mathf.DeltaAngle(YawOf(to), avoidedYaw)) > 1f) go += "avoid,";
                if (blocked) go += "blocked,";
                if (Mathf.Abs(Mathf.DeltaAngle(avoidedYaw, yaw)) > 5f) go += "board,";
            }
            bool turnFirst = turnFirstNear.HasValue && Vector3.Distance(p.Position, Flat(turnFirstNear.Value)) < turnFirstRadius
                             && Mathf.Abs(Mathf.DeltaAngle(p.Yaw, yaw)) > turnFirstAngle;
            if (blocked || turnFirst)
            {
                if (blocked) StandsBlocked++; else StandsTurnFirst++;
                p.Stand();
                if (traceApproach) lastGo = go + "stand";
            }
            else { p.Walk(); if (traceApproach) lastGo = go + "walk"; }
        }

        /// <summary>
        /// Steer clear of others: a player within Separation metres and within AvoidCone degrees of the wanted heading
        /// turns the heading AvoidTurn degrees away from it; one within BlockedDistance in front blocks the way (stand).
        /// </summary>
        public float Avoid(IFootballPlayer p, float wishYaw, IReadOnlyList<IFootballPlayer> all, bool ignoreOpponents, out bool blocked)
        {
            blocked = false;
            Vector3 heading = Quaternion.Euler(0f, wishYaw, 0f) * Vector3.forward;
            float nearest = float.MaxValue, turn = 0f;
            foreach (IFootballPlayer q in all)
            {
                if (q == p) continue;
                Vector3 d = Flat(q.Position - p.Position);
                float distance = d.magnitude;
                if (distance > separation || distance < 1e-3f) continue;
                float angle = Vector3.SignedAngle(heading, d, Vector3.up);        // > 0: the other is to the right
                if (Mathf.Abs(angle) > avoidCone) continue;
                if (distance < blockedDistance) blocked = true;                    // anyone right in front: stop
                if (ignoreOpponents && q.Team != p.Team) continue;                 // an attacker goes for the ball past opponents
                if (distance < nearest) { nearest = distance; turn = angle >= 0f ? -avoidTurn : avoidTurn; }
            }
            return Mathf.Repeat(wishYaw + turn, 360f);
        }
    }
}
