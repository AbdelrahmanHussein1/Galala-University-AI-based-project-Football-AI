using System;
using System.Globalization;
using System.IO;
using FootballArena.Motor;
using UnityEngine;

namespace FootballArena
{
    /// <summary>
    /// Only the kick-off, over and over (MatchEvalRunner: -kickOffDrill out.csv trials seed): from the whistle until the pass is completed,
    /// lost or Limit seconds have passed, then the next one. Both teams play as in a match. The kick-off team goes Blue, Blue, Orange,
    /// Orange while the match alternates the side, so all four come up alike. One CSV row per kick-off, then "DONE".
    /// With runOn, each kick-off is instead played on for that many seconds (or to a goal), to see what follows the first touches: one row
    /// per kick-off with both teams' counts over it (TeamStats).
    /// </summary>
    public class KickOffDrill : MonoBehaviour
    {
        public const float Limit = 6f;
        public const string Header = "trial,team,side,asked,contact,speed,outcome,seconds,receiverFell,ownThreat,ownGoals,kickOffOwnGoals";
        public HumanoidMatch match;
        public string path;
        public int trials = 100;
        /// <summary>Seconds each kick-off is played on (0: only the kick-off pass).</summary>
        public float runOn;
        public static readonly string[] RunOnFields = { "firstTouches", "firstTouchKicks", "firstTouchKept", "firstTouchOnFor", "firstTouchOnAgainst",
                                                        "walked", "together", "sameTarget", "circling", "kicks", "shotsOnTarget", "goals", "ownGoals", "falls",
                                                        "firstTouches15", "firstTouchKicks15", "whatIfs", "whatIfSpeed", "whatIfDropped", "whatIfCut", "whatIfCutOwn",
                                                        "rollingKicks", "rollingKickSpeed", "rollingKickAfter" };
        float[] atStart;
        /// <summary>Called after the last row (the player quits).</summary>
        public Action finished;
        public bool Done { get; private set; }

        StreamWriter log;
        int trial, asked, completed, outOfPlay, ownGoals, kickOffOwnGoals;
        float whistle = -1f, struck = -1f, speed, side;
        bool fell, threat;
        Team team;

        public static Team TeamOf(int trial) => trial % 4 < 2 ? Team.Blue : Team.Orange;

        void FixedUpdate()
        {
            if (Done || match == null || match.Roster.Count == 0) return;
            if (log == null) Open();
            if (runOn > 0f) { RunOn(); return; }
            if (match.Phase == MatchPhase.KickOff)
            {
                if (match.RestartTeam.HasValue) team = match.RestartTeam.Value;
                if (match.KickOffAim.HasValue) side = Mathf.Sign(match.KickOffAim.Value.x);
                return;
            }
            float now = Time.fixedTime;
            if (whistle < 0f) whistle = now;
            HumanoidMatchStats s = match.Stats;
            int kicks = s.kickOffPasses - asked;
            IFootballPlayer kicker = kicks > 0 ? match.Brain.LastKickOffKicker : null;
            IFootballPlayer toucher = match.LastToucher;
            if (kicker != null && struck < 0f && toucher == kicker) struck = now;
            Vector3 velocity = ScriptedFootballBrain.Flat(match.ball.Rb.linearVelocity);
            if (struck >= 0f)
            {
                if (speed == 0f && now - struck >= 0.2f) speed = velocity.magnitude;
                threat |= velocity.magnitude > HumanoidMatch.ShotThreatSpeed && HumanoidMatch.OnTarget(match.ball.Position, velocity, team.Other());
                foreach (IFootballPlayer p in match.Roster) fell |= p.Team == team && p != kicker && p.Down;
            }
            string outcome = null;
            if (match.Phase == MatchPhase.Goal) outcome = match.LastScorer == team ? "goal" : "owngoal";
            else if (s.kickOffPassesCompleted > completed) outcome = "completed";
            else if (s.outOfPlay > outOfPlay) outcome = "out";
            else if (kicker != null && toucher != null && toucher != kicker && toucher.Team != team) outcome = "lost";
            else if (now - whistle >= Limit) outcome = kicker == null ? "nokick" : "timeout";
            if (outcome == null) return;

            var inv = CultureInfo.InvariantCulture;
            log.WriteLine(string.Join(",", trial.ToString(inv), team.ToString(), side.ToString("0", inv), kicks.ToString(inv),
                (struck < 0f ? -1f : struck - whistle).ToString("0.00", inv), speed.ToString("0.00", inv), outcome, (now - whistle).ToString("0.00", inv),
                fell ? "1" : "0", threat ? "1" : "0", (s.ownGoals - ownGoals).ToString(inv), (s.kickOffOwnGoals - kickOffOwnGoals).ToString(inv)));
            if (++trial >= trials)
            {
                log.WriteLine("DONE");
                log.Dispose();
                Done = true;
                finished?.Invoke();
                return;
            }
            Next();
            match.KickOff(TeamOf(trial));
        }

        void Open()
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path)));
            log = new StreamWriter(path, false) { AutoFlush = true };
            log.WriteLine(runOn > 0f ? RunOnHeader : Header);
            Next();
        }

        public static string RunOnHeader => "trial,team,seconds," + string.Join(",", Array.ConvertAll(RunOnFields, f => "white_" + f))
                                            + "," + string.Join(",", Array.ConvertAll(RunOnFields, f => "red_" + f));

        void RunOn()
        {
            if (match.Phase == MatchPhase.KickOff) { if (match.RestartTeam.HasValue) team = match.RestartTeam.Value; return; }
            float now = Time.fixedTime;
            if (whistle < 0f) whistle = now;
            if (match.Phase != MatchPhase.Goal && now - whistle < runOn) return;
            float[] counts = Counts();
            var inv = CultureInfo.InvariantCulture;
            log.WriteLine(trial.ToString(inv) + "," + team + "," + (now - whistle).ToString("0.00", inv) + ","
                          + string.Join(",", System.Linq.Enumerable.Select(counts, (v, i) => (v - atStart[i]).ToString("0.##", inv))));
            if (++trial >= trials)
            {
                log.WriteLine("DONE");
                log.Dispose();
                Done = true;
                finished?.Invoke();
                return;
            }
            Next();
            match.KickOff(TeamOf(trial));
        }

        float[] Counts()
        {
            HumanoidMatchStats s = match.Stats;
            var all = new float[2 * RunOnFields.Length];
            for (int side = 0; side < 2; side++)
            {
                TeamStats t = side == 0 ? s.white : s.red;
                float[] mine = { t.firstTouches, t.firstTouchKicks, t.firstTouchKept, t.firstTouchOnFor, t.firstTouchOnAgainst, t.walked, t.together,
                                 t.sameTarget, side == 0 ? s.play.whiteCircling : s.play.redCircling, t.kicks, t.shotsOnTarget, t.goals, t.ownGoals, t.falls,
                                 t.firstTouches15, t.firstTouchKicks15, t.whatIfs, t.whatIfSpeed, t.whatIfDropped, t.whatIfCut, t.whatIfCutOwn,
                                 t.rollingKicks, t.rollingKickSpeed, t.rollingKickAfter };
                mine.CopyTo(all, side * RunOnFields.Length);
            }
            return all;
        }

        /// <summary>What has been counted so far is not the next kick-off's.</summary>
        void Next()
        {
            HumanoidMatchStats s = match.Stats;
            asked = s.kickOffPasses; completed = s.kickOffPassesCompleted; outOfPlay = s.outOfPlay;
            ownGoals = s.ownGoals; kickOffOwnGoals = s.kickOffOwnGoals;
            whistle = struck = -1f; speed = 0f; fell = threat = false;
            atStart = Counts();
        }

        void OnDestroy() => log?.Dispose();
    }
}
