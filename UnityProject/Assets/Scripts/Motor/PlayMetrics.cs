using System;
using UnityEngine;

namespace FootballArena.Motor
{
    [Serializable]
    public class PlayMetrics
    {
        public int openPlayAttempts, openPlayCompleted, kickOffAttempts, kickOffCompleted, longestChain, giveAndGo;
        public int interceptions, recoveries, turnovers, retainedSoftTouches, defensiveFalls;
        public int approaches, failedApproaches, stalls, takeovers, successfulTakeovers, laneChecks, openLanes;
        public int rightAttempts, rightContacts;
        public float rightScore, approachSeconds, circlingSeconds;
        public float whiteCircling, redCircling;        // circlingSeconds by team
        public float longestStationary, stationaryExcess;
        public int stationaryEpisodes;
        public void Finish(HumanoidMatchStats s)
        {
            rightAttempts = s.kicks - s.leftFootKicks;
            rightContacts = s.kicksTouched - s.leftFootKicksTouched;
            rightScore = (s.kickScoreSum - s.leftKickScoreSum) / Mathf.Max(1,rightContacts);
        }
    }

    // An attempt starts before the animation. A pass in flight starts on contact.
    public class PlayEvents
    {
        readonly System.Collections.Generic.Dictionary<IFootballPlayer,(IFootballPlayer mate,bool kickoff,bool soft)> pending =
            new System.Collections.Generic.Dictionary<IFootballPlayer,(IFootballPlayer,bool,bool)>();
        IFootballPlayer from, last, previous, softOwner;
        public IFootballPlayer receiver { get; private set; }
        bool flightKickoff;
        float launched, previousLaunch, softAt;
        int chain;
        public void Start(PlayMetrics m, IFootballPlayer p, IFootballPlayer mate, bool restart, bool soft)
        {
            pending[p]=(mate,restart,soft);
            if (soft) return;
            if (restart) m.kickOffAttempts++; else m.openPlayAttempts++;
        }
        public void Miss(IFootballPlayer p)
        {
            if (pending.Remove(p)) BreakChain();
        }
        void BreakChain() { previous = null; chain = 0; }
        public void Expire(PlayMetrics m, float now)
        {
            if (from != null && now - launched > 4) { from = receiver = null; BreakChain(); }
            if (softOwner != null && now - softAt > 4) softOwner = null;
        }
        public bool Touch(PlayMetrics m, IFootballPlayer p, float now)
        {
            Expire(m,now);
            if (last != null && last.Team != p.Team) { m.turnovers++; m.recoveries++; BreakChain(); }
            last = p;
            if (softOwner != null && (p != softOwner || now - softAt > .5f))
            {
                if (p.Team == softOwner.Team) m.retainedSoftTouches++;
                softOwner = null;
            }
            
            if (from != null && p != from)
            {
                if (p == receiver)
                {
                    if (flightKickoff) { m.kickOffCompleted++; BreakChain(); }
                    else
                    {
                        m.openPlayCompleted++;
                        m.longestChain = Mathf.Max(m.longestChain, ++chain);
                        if (previous == p && now - previousLaunch <= 6) m.giveAndGo++;
                        previous = from; previousLaunch = launched;
                    }
                }
                else { m.interceptions++; BreakChain(); }
                from = receiver = null;
            }
            if (!pending.TryGetValue(p,out var attempt)) return false;
            pending.Remove(p);
            if (attempt.soft) { softOwner=p; softAt=now; return false; }
            from = p; receiver = attempt.mate; launched = now; flightKickoff = attempt.kickoff;
            return !flightKickoff && receiver != null;
        }
    }

    // Foot/body contact without displacement must not restart this clock.
    public sealed class StationaryBall
    {
        Vector3 anchor;
        bool initialized;
        public float Seconds { get; private set; }
        public void Reset() { initialized=false; Seconds=0; }
        public void Step(Vector3 position,float dt,PlayMetrics m)
        {
            position.y=0;
            if (!initialized || (position-anchor).sqrMagnitude >= .25f*.25f)
            {
                initialized=true; anchor=position; Seconds=0;
            }
            float previous=Seconds;
            Seconds+=dt;
            if (previous<6 && Seconds>=6) m.stationaryEpisodes++;
            m.stationaryExcess+=Mathf.Max(0,Seconds-6)-Mathf.Max(0,previous-6);
            m.longestStationary=Mathf.Max(m.longestStationary,Seconds);
        }
    }

    public partial class HumanoidMatch
    {
        readonly StationaryBall stationary = new StationaryBall();
        PlayEvents playEvents = new PlayEvents();
        void ResetPlay()
        {
            stationary.Reset(); Brain.stationarySeconds=0;
            playEvents = new PlayEvents();
            KickOffReceiver = null;                  // the brain's side of it is cleared by Brain.Reset
            foreach (var p in roster) if (p is HumanoidPlayer hp) hp.ForgetFoot();
        }
        void StrikeStarted(HumanoidPlayer p, bool pass, bool soft)
        {
            if (!soft && (whatIf != WhatIf.None || Brain.whatIfKickRoll > 0f)) WhatIfKickStarts(((IFootballPlayer)p).Team);
            if (!soft && Brain.rollKick > 0f) CountRollingKick(((IFootballPlayer)p).Team);
            if (!pass && !soft) return;
            var team = ((IFootballPlayer)p).Team;
            var mate=roster.Find(q => !ReferenceEquals(q,p) && q.Team==team);
            bool restart=InKickOffMode(Time.fixedTime) && team==kickOffTeam;
            if (pass && !soft && !restart) Brain.PreparePass(p,mate,p.StrikeTarget,Time.fixedTime);
            playEvents.Start(Stats.play,p,mate,restart,soft);
        }
    }
}
