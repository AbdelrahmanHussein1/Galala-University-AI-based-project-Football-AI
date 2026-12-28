using System.Collections.Generic;
using FootballArena.Motor;
using UnityEngine;

namespace FootballArena
{
    public partial class ScriptedFootballBrain
    {
        public string Describe(IFootballPlayer p)
        {
            targets.TryGetValue(p,out var dest);
            decisions.TryGetValue(p,out var choice);
            return $"{p.Team} {RoleOf(p)} {choice} -> {dest.x:F1},{dest.z:F1} {(p is HumanoidPlayer hp && hp.SelectedLeft ? "L":"R")}";
        }
        public float stationarySeconds;
        public bool escape, steadyRecovery, interceptPass;
        public bool RecoveryReady => recovery && (!steadyRecovery || stationarySeconds >= 4f);

        // ---- close receive (opt-in) ----
        // A receiver is taken to reach a point of the ball's path when it can get within ReceiveSlack of it in time, and it stops within
        // ReceiveStop of the point it was sent to: 0.6 and 0.55 m, so it can stand watching the ball pass just out of reach. closeReceive uses
        // closeSlack and closeStop instead. Off by default.
        public bool closeReceive;
        public float closeSlack = 0.15f, closeStop = 0.15f;
        public const float ReceiveSlack = .6f, ReceiveStop = .55f;

        // If the ball outruns the receiver, minimize the remaining gap instead
        // of sending the player to the last sample, often at the opposite board.
        public static Vector3 ReceivePoint(Vector3 player, Vector3 ball, Vector3 velocity, float slack = ReceiveSlack)
        {
            Vector3 best=ball;
            float bestGap=float.PositiveInfinity;
            for (int step=1;step<=20;step++)
            {
                float t=step*.1f;
                Vector3 point=ClampToField(ball+velocity*t/(1+.25f*t));
                float gap=Flat(point-player).magnitude-1.5f*t-slack;
                if (gap<=0) return point;
                if (gap<bestGap) { best=point; bestGap=gap; }
            }
            return best;
        }

        // ---- after our own touch (both opt-in) ----
        // A first touch sends the ball 2 to 4 m and it takes 4 to 6 s to slow to one that can be kicked; the attacker spends them chasing
        // it, and when it can be kicked is behind it, facing it and a run-up away in 1 case in 10 (experiments/continuous/passes/
        // after_touch.py). Both changes apply only after a body touch of our own team: not after a kick, nor with a pass of ours on its way.
        /// <summary>While such a ball rolls, the attacker walks behind where it will stop and waits there facing it.</summary>
        public bool restApproach;
        /// <summary>Only this team does (null: both).</summary>
        public Team? restApproachTeam;
        public float restBack = 2.5f;                  // metres behind the resting place, on the kick line
        /// <summary>The attacker goes round and stages tightBack from such a ball instead of goRoundBack / goRoundSide and approachBack.</summary>
        public bool tightLoop;
        public Team? tightLoopTeam;
        public float tightBack = 2.5f;
        public const float TightSeconds = 10f;         // the tighter loop lasts this long after the touch
        public const float TightAside = 0.8f;          // its way round passes this times tightBack to the side
        /// <summary>A free ball slows at about this times its speed (m/s^2), measured in matches from 0.3 to 4 m/s. Used by restApproach only:
        /// the timed receive keeps its own roll (RollConstant), with which it was tuned and tested.</summary>
        public const float FreeRollPerSpeed = 0.31f;
        public const float RestLine = 1.5f;            // a resting place this near a line is not trusted: the boards send the ball back
        public const float RestStand = 0.5f;           // metres from the waiting spot at which the player stands

        /// <summary>Where a free ball will have slowed to stillSpeed; the ball itself when it already has.</summary>
        public static Vector3 RestingPlace(Vector3 ball, Vector3 velocity, float stillSpeed)
        {
            float speed = velocity.magnitude;
            return speed <= stillSpeed ? ball : ball + velocity / speed * ((speed - stillSpeed) / FreeRollPerSpeed);
        }

        /// <summary>The ball was last touched by this team's body, not by a kick, and no pass of ours is on its way.</summary>
        public bool OurBodyTouch(Team team) => owner != null && owner.Team == team && !ownerKicked
                                               && (receiver == null || receiver.Team != team || Time.fixedTime - flight > 4f);

        /// <summary>restApproach: to restBack behind where the ball will stop (where it is now when that is near a line), on the kick line,
        /// and wait there facing it. From the wrong side of that place by way of a point restBack out to the player's side, so as not to
        /// walk through the ball's way.</summary>
        void GoBehindRest(IFootballPlayer p, KickPlan plan, Vector3 ball, Vector3 ballVelocity, IReadOnlyList<IFootballPlayer> all)
        {
            Vector3 rest = RestingPlace(ball, Flat(ballVelocity), KickSpeedLimit(p.Team));
            if (BoardDistance(rest) < RestLine) rest = ball;
            Vector3 kickDirection = Flat(plan.target - rest).normalized;
            Vector3 offset = Flat(p.Position - rest), waypoint = rest - kickDirection * restBack;
            float standWithin = RestStand;
            if (Vector3.Dot(offset, kickDirection) > -0.5f)
            {
                Vector3 side = Vector3.Cross(Vector3.up, kickDirection);
                waypoint += side * (Vector3.Dot(offset, side) < 0f ? -restBack : restBack);
                standWithin = 0f;
            }
            decisions[p] = "Behind the rest";
            GoTo(p, waypoint, rest, standWithin, all, ignoreOpponents: true);
        }

        // ---- timed receive (opt-in) ----
        // ReceivePoint sends the receiver 1.5 m/s at once, takes the ball as v t / (1 + 0.25 t) and counts a point 0.6 m short as reached.
        // Measured in the match (experiments/continuous/passes/pass_diagnosis.py): a standing receiver covers 1.38 (t - 0.13) m in t seconds,
        // it cannot stop again, and the ball rolls with deceleration 0.29 + 0.345 v at 0.5 to 1.1 of the speed asked. 64% of the kick-off
        // passes that failed were lost because the receiver walked past the ball's line before a slow ball got there. timedReceive keeps a
        // standing receiver where it is until it is time to walk onto the line, and judges reach with the measured walk and roll.
        // Off by default.
        public bool timedReceive;
        /// <summary>Only this team receives that way (null: both), to play the one against the other.</summary>
        public Team? timedReceiveTeam;
        public ReceiveModel receiveModel = ReceiveModel.Measured;
        /// <summary>The ball's deceleration on the pitch: RollConstant + RollPerSpeed x speed (m/s^2).</summary>
        public const float RollConstant = 0.29f, RollPerSpeed = 0.345f;

        /// <summary>How the receiver is taken to move: pace (m/s), delay before it moves off from standing (s), reach (how far from its hips it
        /// still touches the ball, m), margin (s it starts early by; 0 did best in the kick-off drill, 0.15 and -0.15 worse), the distance
        /// from its target at which it stops (m) and how late (s) it may be to the crossing and still try it straight on.</summary>
        public struct ReceiveModel
        {
            public float pace, delay, reach, margin, stop, late;
            public static ReceiveModel Measured => new ReceiveModel { pace = 1.38f, delay = 0.2f, reach = 0.3f, margin = 0f, stop = 0.2f, late = 0.25f };
        }

        /// <summary>Metres a ball moving at speed has rolled t seconds later (it stops, it does not roll back).</summary>
        public static float RollDistance(float speed, float t)
        {
            float a = RollConstant / RollPerSpeed;
            t = Mathf.Min(t, Mathf.Log(1f + speed / a) / RollPerSpeed);
            return (speed + a) * (1f - Mathf.Exp(-RollPerSpeed * t)) / RollPerSpeed - a * t;
        }

        /// <summary>Seconds a ball moving at speed takes to roll this far; infinity when it stops short.</summary>
        public static float RollTime(float speed, float distance)
        {
            float a = RollConstant / RollPerSpeed, low = 0f, high = Mathf.Log(1f + speed / a) / RollPerSpeed;
            if (distance > RollDistance(speed, high)) return float.PositiveInfinity;
            for (int i = 0; i < 24; i++)
            {
                float mid = 0.5f * (low + high);
                if (RollDistance(speed, mid) < distance) low = mid; else high = mid;
            }
            return high;
        }

        /// <summary>
        /// Where a receiver should go for a rolling ball, and whether it should set off now (false: stand and wait). heading is the way it
        /// faces (standing) or moves. First choice: walk straight on and meet the ball where its line crosses that way, setting off when the
        /// walk takes as long as the ball needs (a walker cannot wait once it has started). Otherwise the first point of the ball's path it
        /// can turn and walk to in time (60 degrees a second), else the point it misses by least.
        /// </summary>
        public static bool TimedReceive(Vector3 player, Vector3 heading, bool standing, Vector3 ball, Vector3 velocity, ReceiveModel m, out Vector3 point)
        {
            player = Flat(player); ball = Flat(ball); heading = Flat(heading).normalized; velocity = Flat(velocity);
            float speed = velocity.magnitude;
            point = ball;
            if (speed < 1e-3f) return true;
            Vector3 way = velocity / speed, to = player - ball;
            float delay = standing ? m.delay : 0f;
            float cross = way.x * heading.z - way.z * heading.x;
            if (Mathf.Abs(cross) > 0.34f)                                   // not (nearly) along the ball's line: 20 degrees or more
            {
                float along = (to.x * heading.z - to.z * heading.x) / cross;  // metres the ball rolls to the crossing ...
                float walk = (to.x * way.z - to.z * way.x) / cross;           // ... and metres the player walks straight on to it
                Vector3 meet = ball + way * along;
                if (along > 0f && walk > -m.reach && walk < 4f && Flat(ClampToField(meet) - meet).magnitude < 0.5f)
                {
                    float ballTime = RollTime(speed, along), walkTime = delay + Mathf.Max(0f, walk - m.reach) / m.pace;
                    bool early = ballTime - walkTime > (standing ? m.margin : 0.4f);
                    if (!float.IsPositiveInfinity(ballTime) && walkTime - ballTime <= m.late && (standing || !early))
                    {
                        point = early ? meet : ClampToField(meet + heading);   // early: wait; else walk on through the line
                        return !early;
                    }
                }
            }
            float bestGap = float.PositiveInfinity;
            for (int step = 1; step <= 30; step++)
            {
                float t = step * 0.1f;
                Vector3 at = ClampToField(ball + way * RollDistance(speed, t)), path = Flat(at - player);
                float turn = path.sqrMagnitude < 1e-4f ? 0f : Vector3.Angle(heading, path);
                float gap = delay + Mathf.Max(0f, turn - 10f) / 60f + Mathf.Max(0f, path.magnitude - m.reach) / m.pace - t;
                if (gap <= 0f) { point = at; return true; }
                if (gap < bestGap) { bestGap = gap; point = at; }
            }
            return true;
        }
        public bool recovery, recoveryTouch, takeover, dynamicSupport, receiving, utility, giveAndGo, coordinated;
        public PlayMetrics metrics = new PlayMetrics();
        public readonly Dictionary<Team, TeamStyle> fixedStyles = new Dictionary<Team, TeamStyle>();
        TeamStyle Style(Team t) => fixedStyles.TryGetValue(t,out var v) ? v : AdaptiveOf(t)?.bandit.Current ?? TeamStyle.Support;
        public readonly Dictionary<IFootballPlayer,Vector3> targets = new Dictionary<IFootballPlayer,Vector3>();
        public readonly Dictionary<IFootballPlayer,string> decisions = new Dictionary<IFootballPlayer,string>();
        class Approach
        {
            public float last, progress, distance, angle, stalled, bearing;
            public Vector3 ball;
            public bool counted;
            public Vector3 recoveryPoint;
            public float replanUntil;
            public float exitUntil;
            public Vector3 exitPoint, exitBall;
        }
        readonly Dictionary<IFootballPlayer,Approach> tracks = new Dictionary<IFootballPlayer,Approach>();
        readonly Dictionary<Team,(IFootballPlayer player,float until)> locks = new Dictionary<Team,(IFootballPlayer,float)>();
        readonly Dictionary<IFootballPlayer,(Vector3 point,float until)> space = new Dictionary<IFootballPlayer,(Vector3,float)>();
        IFootballPlayer receiver, runner, owner;
        float flight, touchedAt;
        bool ownerKicked;
        public bool meetPass, precisePass;
        readonly Dictionary<Team,(IFootballPlayer passer,IFootballPlayer mate,Vector3 point,float until)> preparations =
            new Dictionary<Team,(IFootballPlayer,IFootballPlayer,Vector3,float)>();

        public void PreparePass(IFootballPlayer passer,IFootballPlayer mate,Vector3 point,float now)
        {
            if (!meetPass || mate==null || mate.Busy || mate.Down || mate.Team!=passer.Team) return;
            // Use the committed physical kick direction, including any flex applied by the motor gate.
            Vector3 target=ClampToField(Flat(point));
            if (Flat(mate.Position-target).magnitude>4f) return;
            preparations[passer.Team]=(passer,mate,target,now+3f);
        }

        bool MeetCommittedPass(IFootballPlayer p,Vector3 ball,IReadOnlyList<IFootballPlayer> all)
        {
            if (!preparations.TryGetValue(p.Team,out var prep) || prep.mate!=p) return false;
            if (!prep.passer.Passing || Time.fixedTime>prep.until || prep.passer.Down)
            {
                preparations.Remove(p.Team);
                return false;
            }
            decisions[p]="Meet pass";
            GoTo(p,prep.point,ball,.65f,all);
            return true;
        }
        void ClearDecisions()
        {
            preparations.Clear(); tracks.Clear(); locks.Clear(); space.Clear(); targets.Clear(); decisions.Clear();
            receiver = runner = owner = kickOffMeet = null;
        }
        // the receive phase of a side kick-off (HumanoidMatch.kickOffSide): the receiver meets the ball as after any pass to it (AdjustLead,
        // SpecialMove), whatever `receiving` says, and by ReceivePoint
        IFootballPlayer kickOffMeet;
        public void BeginReceive(IFootballPlayer mate,float now)
        {
            receiver = kickOffMeet = mate; flight = now;
            commits.Remove(mate); tracks.Remove(mate);
        }
        public void EndReceive()
        {
            if (receiver == kickOffMeet) receiver = null;
            kickOffMeet = null;
        }
        public void Launch(IFootballPlayer mate, IFootballPlayer passer, float now)
        {
            preparations.Remove(passer.Team);
            flight = now;
            receiver = receiving ? mate : null;
            runner = giveAndGo ? passer : null;
            if (receiver != null) { commits.Remove(receiver); tracks.Remove(receiver); }
        }
        public void Contact(IFootballPlayer p,float now)
        {
            preparations.Remove(p.Team.Other());
            if (owner != null && owner.Team != p.Team) locks.Clear();
            owner = p;
            ownerKicked = p.Busy;
            touchedAt = now;
            if (locks.TryGetValue(p.Team,out var l) && l.player == p && now <= l.until && takeover)
            { metrics.successfulTakeovers++; locks.Remove(p.Team); }
            if (receiver != null && (p == receiver || receiver.Team != p.Team)) receiver = null;
            if (runner != null && runner.Team != p.Team) runner = null;
            tracks.Remove(p);
        }
        float Track(IFootballPlayer p,Vector3 ball,KickPlan plan,bool still)
        {
            float now = Time.fixedTime;
            Vector3 dir = Flat(plan.target-ball).normalized;
            Vector3 offset = Flat(ball-p.Position);
            float d = (offset - .65f*dir).magnitude;
            float bearing = YawOf(offset);
            float angle = Mathf.Abs(Mathf.DeltaAngle(p.Yaw,bearing));
            if (!still) { tracks.Remove(p); return 0; }
            if (!tracks.TryGetValue(p,out var a) || now-a.last > .8f)
            {
                metrics.approaches++;
                a = tracks[p] = new Approach { last=now, progress=now, distance=d, angle=angle, ball=ball, bearing=bearing };
            }
            float dt = now-a.last;
            metrics.approachSeconds += dt;
            if (d <= a.distance-.25f || (offset.magnitude < 3 && angle <= a.angle-15) || Vector3.Dot(ball-a.ball,dir) > .3f)
            {
                a.progress=now; a.distance=Mathf.Min(a.distance,d); a.angle=Mathf.Min(a.angle,angle);
                if ((ball-a.ball).magnitude>.3f) { a.distance=d; a.angle=angle; }
                a.ball=ball; a.counted=false;
            }
            a.stalled = now-a.progress;
            if (a.stalled >= 2)
            {
                if (offset.magnitude < 4 && Mathf.Abs(Mathf.DeltaAngle(bearing,a.bearing)) > .5f)
                {
                    metrics.circlingSeconds += dt;
                    if (p.Team == Team.Blue) metrics.whiteCircling += dt; else metrics.redCircling += dt;
                }
                if (!a.counted) { metrics.stalls++; a.counted=true; }
                if (RecoveryReady && a.replanUntil<=a.progress && (!steadyRecovery || offset.magnitude<4.5f))
                {
                        // Hold one reachable re-entry waypoint even with approach commitments disabled.
                        Vector3 side=Vector3.Cross(Vector3.up,dir);
                        Vector3 spot=ball-dir*approachBack;
                        Vector3 left=ClampToField(spot-side*2.5f), right=ClampToField(spot+side*2.5f);
                        float Cost(Vector3 q) => Flat(q-p.Position).magnitude +
                            Mathf.Abs(Mathf.DeltaAngle(p.Yaw,YawOf(q-Flat(p.Position))))/45f;
                        a.recoveryPoint=Cost(left)<Cost(right)?left:right;
                        a.replanUntil=now+1.5f;
                        commits.Remove(p);
                        if (p is HumanoidPlayer hp) hp.ForgetFoot();
                        if (commitApproach) { var c=NewCommitment(p,plan,ball,now); c.side *= -1; commits[p]=c; }
                }
                if (a.stalled >= 4 && now-dt-a.progress < 4) metrics.failedApproaches++;
            }
            a.last=now; a.bearing=bearing;
            return a.stalled;
        }
        IFootballPlayer AdjustLead(Team team,List<IFootballPlayer> mine,List<IFootballPlayer> theirs,IFootballPlayer lead,Vector3 ball,bool defend)
        {
            if (lead == null || lead.Busy) return lead;
            float now = Time.fixedTime;
            if (locks.TryGetValue(team,out var l))
            {
                if (now < l.until && !l.player.Down && !l.player.Busy) return attacker[team]=l.player;
                locks.Remove(team);
            }
            var mate=mine.Find(q=>q!=lead && !q.Down && !q.Busy);
            if (receiver!=null && receiver.Team==team && !receiver.Down && !receiver.Busy && now-flight<=4)
                return attacker[team]=receiver;
            if (mate==null) return lead;
            float Cost(IFootballPlayer q)
            {
                Vector3 delta=Flat(ball-q.Position);
                return delta.magnitude/1.4f + Mathf.Abs(Mathf.DeltaAngle(q.Yaw,YawOf(delta)))/90f
                    + (defend ? .08f*Vector3.Distance(q.Position,GoalOf(team.Other())) : 0);
            }
            bool stuck=takeover && tracks.TryGetValue(lead,out var a) && now-a.last<.8f && a.stalled>=4;
            if (stuck && Cost(mate)<Cost(lead))
            {
                metrics.takeovers++; tracks.Remove(lead); commits.Remove(lead);
                locks[team]=(mate,now+3); return attacker[team]=mate;
            }
            if (coordinated && defend && Cost(mate)+.5f<Cost(lead))
                return attacker[team]=mate;
            return lead;
        }
        bool SpecialMove(IFootballPlayer p,Vector3 ball,Vector3 v,List<IFootballPlayer> opp,IReadOnlyList<IFootballPlayer> all,bool defend)
        {
            if (meetPass && MeetCommittedPass(p,ball,all)) return true;
            float age=Time.fixedTime-flight;
            if (receiver==p)
            {
                if (age>4 || (age>.3f && v.magnitude<.2f)) receiver=null;
                else if (v.magnitude>.2f)
                {
                    Vector3 point=ball;
                    float slack=closeReceive ? closeSlack : ReceiveSlack;
                    if (timedReceive && (timedReceiveTeam ?? p.Team)==p.Team)
                    {
                        bool standing=Flat(p.Velocity).magnitude<.5f;
                        Vector3 heading=standing ? Quaternion.Euler(0f,p.Yaw,0f)*Vector3.forward : p.Velocity;
                        decisions[p]="Receive";
                        if (TimedReceive(p.Position,heading,standing,ball,v,receiveModel,out point)) GoTo(p,point,ball,receiveModel.stop,all);
                        else { targets[p]=point; p.Stand(); }
                        return true;
                    }
                    if (interceptPass || p==kickOffMeet) point=ReceivePoint(p.Position,ball,v,slack);
                    else for (float t=.1f;t<=2;t+=.1f)
                    {
                        point=ClampToField(ball+v*t/(1+.25f*t));
                        if (Flat(point-p.Position).magnitude<=1.5f*t+slack) break;
                    }
                    decisions[p]="Receive"; GoTo(p,point,ball,closeReceive ? closeStop : ReceiveStop,all); return true;
                }
            }
            if (runner==p)
            {
                Vector3 point=ClampToField(Flat(p.Position)+Flat(GoalOf(p.Team)-ball).normalized*3);
                if (age>3 || defend || !LaneClear(ball,point,opp,laneClearance)) runner=null;
                else { decisions[p]="Return run"; GoTo(p,point,ball,.5f,all); return true; }
            }
            return false;
        }
        public Vector3 OpenSpace(IFootballPlayer p,Vector3 ball,List<IFootballPlayer> opp)
        {
            float now=Time.fixedTime;
            Vector3 goal=GoalOf(p.Team);
            float Score(Vector3 x)
            {
                float d=Vector3.Distance(x,ball), gap=8;
                foreach(var q in opp) gap=Mathf.Min(gap,Flat(q.Position-x).magnitude);
                if (gap<1.5f || d<passMin || d>passMax) return -1;
                float forward=Mathf.Sign(goal.z)*(x.z-ball.z);
                return (LaneClear(ball,x,opp,laneClearance)?.30f:0f)+.2f*Mathf.Clamp01(gap/5)
                    +.15f*Mathf.Clamp01((forward+2)/7)+.15f*Mathf.Clamp01(1-Flat(x-p.Position).magnitude/10)
                    +.1f*Mathf.Clamp01(1-Vector3.Distance(x,goal)/20)+.1f*Mathf.Clamp01(1-forward/6);
            }
            bool valid=space.TryGetValue(p,out var old) && Score(old.point)>=0;
            if (valid && now<old.until) return old.point;
            Vector3 best=SupportPoint(ball,p.Team); float top=-1;
            foreach(int z in new[]{-2,2,5}) for(int x=-4;x<=4;x+=4)
            {
                Vector3 v=ClampToField(ball+new Vector3(x,0,z*Mathf.Sign(goal.z)));
                float score=Score(v);
                if(score>top) { top=score; best=v; }
            }
            if(valid && top<Score(old.point)+.12f) best=old.point;
            space[p]=(best,now+.5f); return best;
        }
        KickPlan Decide(IFootballPlayer p,IFootballPlayer mate,List<IFootballPlayer> opp,Vector3 ball)
        {
            Vector3 goal=GoalOf(p.Team), aim=goal+Vector3.right*BestShotOffset(ball,goal,opp);
            Vector3 carry=ClampToField(ball+Flat(goal-ball).normalized*4);
            float dist=Vector3.Distance(ball,goal);
            float shot=noShotOwnHalf && InOwnHalf(ball,p.Team) ? -1 :
                .5f*Mathf.Clamp01(1-dist/18)+.3f*(LaneClear(ball,aim,opp,laneClearance)?1:0)
                +.2f*Mathf.Clamp01(1-Mathf.Abs(Mathf.DeltaAngle(p.Yaw,YawOf(aim-ball)))/120);
            float run=LaneClear(ball,carry,opp,laneClearance) ? .42f : .12f;
            float pass=-1, speed=0; Vector3 target=ball;
            if(allowPasses && mate!=null && !mate.Down && !mate.Busy)
            {
                target=LeadTarget(ball,mate.Position,mate.Velocity,out speed);
                float d=Vector3.Distance(ball,target);
                if(d>=passMin && d<=passMax && LaneClear(ball,target,opp,laneClearance))
                    pass=.36f+.28f*Mathf.Clamp01((dist-Vector3.Distance(target,goal)+2)/7)+.15f*(1-d/passMax);
            }
            bool send=pass>shot && pass>run;
            decisions[p]=$"{(send?"Pass":shot>=run?"Shot":"Carry")} S{shot:F2} P{pass:F2} C{run:F2}";
            if(send) return new KickPlan {target=target,speed=speed,pass=true};
            if(shot>=run) return new KickPlan {target=aim,speed=shotSpeed};
            return new KickPlan {target=carry,speed=PassSpeed(4),carry=true};
        }
    }
}
