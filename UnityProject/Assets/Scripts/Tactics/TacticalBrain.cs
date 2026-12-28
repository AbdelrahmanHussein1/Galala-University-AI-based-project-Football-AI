using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using FootballArena.Motor;
using UnityEngine;

namespace FootballArena.Tactics
{
    /// <summary>
    /// Drives one team with a learned tactical policy instead of ScriptedFootballBrain.Think. Each player holds an option (a tactical
    /// action) until it ends: a kick was made, the target was reached, or MaxOptionSeconds passed (the 2 s of the Python simulation).
    /// Movement and kicking reuse the scripted brain, so board, separation and kick-line rules are unchanged. Only one controller commands
    /// a player at a time (a team uses either this or the scripted Think), and any failure falls back to the scripted decision.
    /// </summary>
    public class TacticalBrain
    {
        public const float MaxOptionSeconds = 2f, ArriveDistance = 0.8f;

        class Option { public TacticalAction action; public float start; public bool kicking; public int ticks; }

        public readonly ITacticalPolicy policy;
        readonly ScriptedFootballBrain scripted;
        readonly Dictionary<IFootballPlayer, Option> options = new Dictionary<IFootballPlayer, Option>();

        /// <summary>Set by the match before each Think: the fraction of the match left, and this team's goals minus the opponents' (DQN features).</summary>
        public float TimeRemaining = 1f, ScoreDiff;

        /// <summary>
        /// Learning from the real match: with Record on, every finished option becomes a transition (state vector, legal mask, action, the team's goal
        /// difference accumulated over the option discounted by Gamma per 0.2 s tick, ticks k, next state, terminal flag); Epsilon makes a decision a random
        /// legal action with that probability. Dump appends the transitions as JSON lines for training/tactics/real_data.py.
        /// </summary>
        public bool Record;
        public float Epsilon, Gamma = 0.99f;

        /// <summary>
        /// Off by default. On: the policy is asked on every think (0.2 s), like the scripted brain, instead of holding an option for up to
        /// MaxOptionSeconds; the held action is kept (same option object) while the policy still chooses it. The brain's rules played through the
        /// option layer lose 0.50 goals per match to the native brain (docs/COURSE_CONCEPTS.md), because the options go stale (a support walk goes on
        /// after the player has become the one nearest the ball).
        /// </summary>
        public static bool ReDecideEveryTick = false;
        readonly System.Random explore = new System.Random(12345);

        class Pending { public float[] s; public bool[] mask; public int action, k; public float reward; }
        readonly Dictionary<IFootballPlayer, Pending> pending = new Dictionary<IFootballPlayer, Pending>();
        readonly StringBuilder transitions = new StringBuilder();
        public int TransitionCount { get; private set; }
        float lastScoreDiff;

        public int Decisions, Fallbacks, IllegalChoices;
        public readonly int[] ActionCounts = new int[TacticalState.ActionCount];
        /// <summary>Decision ticks (0.2 s each) spent executing each action: the time share, not the decision count (a Hold is one tick, a kick several seconds).</summary>
        public readonly int[] ActionTicks = new int[TacticalState.ActionCount];

        public TacticalBrain(ITacticalPolicy policy, ScriptedFootballBrain scripted)
        {
            this.policy = policy;
            this.scripted = scripted;
        }

        public void Reset()
        {
            if (Record) FinishPending(true);      // a goal or restart: end every open option (a goal's reward is already in ScoreDiff)
            options.Clear();
            lastScoreDiff = ScoreDiff;
        }

        void AccumulateReward()
        {
            float delta = ScoreDiff - lastScoreDiff;
            lastScoreDiff = ScoreDiff;
            foreach (Pending p in pending.Values)
            {
                p.reward += Mathf.Pow(Gamma, p.k) * delta;
                p.k++;
            }
        }

        static void AppendVector(StringBuilder sb, float[] v)
        {
            sb.Append('[');
            for (int i = 0; i < v.Length; i++) { if (i > 0) sb.Append(','); sb.Append(v[i].ToString("0.####", CultureInfo.InvariantCulture)); }
            sb.Append(']');
        }

        void Emit(Pending p, float[] next, bool[] nextMask, bool terminal)
        {
            if (p.k < 1) return;
            transitions.Append("{\"s\":"); AppendVector(transitions, p.s);
            transitions.Append(",\"m\":["); for (int i = 0; i < p.mask.Length; i++) { if (i > 0) transitions.Append(','); transitions.Append(p.mask[i] ? 1 : 0); }
            transitions.Append("],\"a\":").Append(p.action).Append(",\"R\":").Append(p.reward.ToString("0.######", CultureInfo.InvariantCulture)).Append(",\"k\":").Append(p.k);
            transitions.Append(",\"s2\":"); AppendVector(transitions, next ?? p.s);
            transitions.Append(",\"m2\":["); for (int i = 0; i < p.mask.Length; i++) { if (i > 0) transitions.Append(','); transitions.Append(((nextMask ?? p.mask)[i]) ? 1 : 0); }
            transitions.Append("],\"d\":").Append(terminal ? 1 : 0).Append("}\n");
            TransitionCount++;
        }

        void FinishPending(bool terminal)
        {
            AccumulateReward();
            foreach (Pending p in pending.Values) Emit(p, null, null, terminal);
            pending.Clear();
        }

        /// <summary>Append the recorded transitions to a JSON-lines file and forget them.</summary>
        public int Dump(string path)
        {
            int n = TransitionCount;
            if (n > 0) File.AppendAllText(path, transitions.ToString());
            transitions.Clear();
            TransitionCount = 0;
            return n;
        }

        /// <summary>One decision tick for a team. Returns false when it fell back to the scripted brain for this tick.</summary>
        public bool Think(Team team, IReadOnlyList<IFootballPlayer> all, Vector3 ball, Vector3 ballVelocity, bool keepAway)
        {
            try
            {
                var mine = new List<IFootballPlayer>();
                var theirs = new List<IFootballPlayer>();
                foreach (IFootballPlayer p in all) (p.Team == team ? mine : theirs).Add(p);
                if (Record) AccumulateReward();
                IFootballPlayer nearest = null;
                float nearestD = float.MaxValue;
                foreach (IFootballPlayer p in all)
                {
                    float d = Vector3.Distance(p.Position, ball);
                    if (d < nearestD) { nearestD = d; nearest = p; }
                }
                foreach (IFootballPlayer p in mine)
                {
                    if (p.Down) { options.Remove(p); continue; }
                    options.TryGetValue(p, out Option option);
                    if (option != null && p.Busy) option.kicking = true;
                    if (p.Busy) continue;                                           // a kick in progress: leave it alone
                    IFootballPlayer mate = mine.Find(m => m != p);
                    IFootballPlayer o0 = theirs.Count > 0 ? theirs[0] : null, o1 = theirs.Count > 1 ? theirs[1] : null;
                    TacticalState s = TacticalState.Build(p, mate, o0, o1, ball, ballVelocity, keepAway, nearest, 1.2f, TimeRemaining, ScoreDiff);
                    bool[] mask = s.LegalMask();
                    // an ongoing option continues only while it is still legal now (a restart restriction, or a ball that
                    // moved out of reach, ends it); otherwise the policy is asked again
                    if (!ReDecideEveryTick && option != null && mask[(int)option.action] && !Ended(p, option, ball, team, keepAway)) { Execute(p, mate, theirs, option.action, ball, ballVelocity, keepAway, all); option.ticks++; ActionTicks[(int)option.action]++; continue; }
                    int a = policy.Choose(s, mask);
                    if (Epsilon > 0f && explore.NextDouble() < Epsilon)
                    {
                        var legal = new List<int>();
                        for (int i = 0; i < mask.Length; i++) if (mask[i]) legal.Add(i);
                        a = legal[explore.Next(legal.Count)];
                    }
                    Decisions++;
                    if (a < 0 || a >= TacticalState.ActionCount || !mask[a]) { IllegalChoices++; throw new InvalidOperationException($"illegal tactical action {a}"); }
                    ActionCounts[a]++;
                    if (ReDecideEveryTick && !Record && option != null && (int)option.action == a && !Ended(p, option, ball, team, keepAway))
                    {
                        Execute(p, mate, theirs, option.action, ball, ballVelocity, keepAway, all);
                        option.ticks++; ActionTicks[a]++;
                        continue;
                    }
                    if (Record)
                    {
                        float[] vec = s.ToVector();
                        if (pending.TryGetValue(p, out Pending done)) Emit(done, vec, mask, false);
                        pending[p] = new Pending { s = vec, mask = (bool[])mask.Clone(), action = a };
                    }
                    option = new Option { action = (TacticalAction)a, start = Time.fixedTime };
                    options[p] = option;
                    Execute(p, mate, theirs, option.action, ball, ballVelocity, keepAway, all);
                    option.ticks++; ActionTicks[(int)option.action]++;
                }
                return true;
            }
            catch (Exception e)
            {
                Fallbacks++;
                Debug.LogWarning($"Tactical brain fell back to the scripted decision: {e.Message}");
                options.Clear();
                scripted.Think(team, all, ball, ballVelocity, keepAway);
                return false;
            }
        }

        bool Ended(IFootballPlayer p, Option o, Vector3 ball, Team team, bool keepAway)
        {
            if (Time.fixedTime - o.start >= MaxOptionSeconds) return true;
            switch (o.action)
            {
                case TacticalAction.Hold: return o.ticks >= 1;
                case TacticalAction.Support: return Vector3.Distance(p.Position, Vector3Of(ScriptedFootballBrain.SupportPoint(ball, team), keepAway, ball)) <= ArriveDistance;
                case TacticalAction.Defend: return Vector3.Distance(p.Position, Vector3Of(ScriptedFootballBrain.DefendPoint(ball, team), keepAway, ball)) <= ArriveDistance;
                default: return o.kicking;                                              // a kick option ends once the kick has run
            }
        }

        static Vector3 Vector3Of(Vector3 point, bool keepAway, Vector3 ball)
            => keepAway ? Outside(point, ball, HumanoidMatch.RestartDistance) : point;

        static Vector3 Outside(Vector3 point, Vector3 center, float radius)
        {
            Vector3 d = ScriptedFootballBrain.Flat(point - center);
            if (d.magnitude >= radius) return point;
            return ScriptedFootballBrain.Flat(center) + (d.sqrMagnitude < 1e-6f ? Vector3.back : d.normalized) * radius;
        }

        void Execute(IFootballPlayer p, IFootballPlayer mate, List<IFootballPlayer> theirs, TacticalAction action, Vector3 ball, Vector3 ballVelocity, bool keepAway, IReadOnlyList<IFootballPlayer> all)
        {
            Vector3 flatBall = ScriptedFootballBrain.Flat(ball);
            switch (action)
            {
                case TacticalAction.Hold:
                    p.Steer(ScriptedFootballBrain.YawOf(flatBall - p.Position));
                    p.Stand();
                    return;
                case TacticalAction.Support:
                    scripted.MoveTo(p, Vector3Of(ScriptedFootballBrain.SupportPoint(ball, p.Team), keepAway, ball), flatBall, 1.5f, all);
                    return;
                case TacticalAction.Defend:
                    scripted.MoveTo(p, Vector3Of(ScriptedFootballBrain.DefendPoint(ball, p.Team), keepAway, ball), flatBall, 1.2f, all);
                    return;
            }
            var plan = PlanFor(action, p, mate, theirs, flatBall);
            scripted.Attack(p, plan, flatBall, ScriptedFootballBrain.Flat(ballVelocity), all);
        }

        /// <summary>The kick for a tactical kick action: a shot at the best part of the goal, a led pass to the teammate, or a short carry toward goal.</summary>
        public ScriptedFootballBrain.KickPlan PlanFor(TacticalAction action, IFootballPlayer p, IFootballPlayer mate, List<IFootballPlayer> theirs, Vector3 ball)
        {
            Vector3 goal = ScriptedFootballBrain.GoalOf(p.Team);
            switch (action)
            {
                case TacticalAction.Pass when mate != null:
                    Vector3 target = ScriptedFootballBrain.LeadTarget(ball, mate.Position, mate.Velocity, out float speed);
                    return new ScriptedFootballBrain.KickPlan { target = target, speed = speed, pass = true };
                case TacticalAction.Dribble:
                    Vector3 ahead = ball + ScriptedFootballBrain.Flat(goal - ball).normalized * 4f;
                    return new ScriptedFootballBrain.KickPlan { target = ScriptedFootballBrain.ClampToField(ahead), speed = ScriptedFootballBrain.PassSpeed(4f), pass = false };
                default:
                    float x = ScriptedFootballBrain.BestShotOffset(ball, goal, theirs);
                    return new ScriptedFootballBrain.KickPlan { target = goal + new Vector3(x, 0f, 0f), speed = scripted.shotSpeed, pass = false };
            }
        }
    }
}
