using UnityEngine;

namespace FootballArena
{
    /// <summary>
    /// A team's style (ScriptedFootballBrain.SetAdaptive), chosen during the match by a StyleBandit.
    ///  - Support: the default brain (the second player supports ahead of the ball when its team has it, defends when the opponents have it).
    ///  - Cautious: the second player always defends, even with the team's ball.
    ///  - Press: with the opponents on the ball, the second player stands 2.5 m from it toward the own goal, leaning toward the opponents'
    ///    other player (cutting the pass); with the team's ball, as Support.
    /// </summary>
    public enum TeamStyle { Support = 0, Cautious = 1, Press = 2 }

    /// <summary>
    /// What one team learns about its opponent during a match (exponentially weighted or simple counts; Reset at every new match).
    /// Fed by HumanoidMatch: the opponent's touches (RecordOpponentTouch) and kicks (RecordOpponentKick).
    /// </summary>
    public class OpponentModel
    {
        /// <summary>Touches in our half before SideBias is trusted.</summary>
        public const int MinSideObservations = 5;
        /// <summary>Each new touch keeps this fraction of the weight of the older ones.</summary>
        public const float SideDecay = 0.9f;
        /// <summary>A touch within this many metres of x = 0 has no side.</summary>
        public const float SideDeadZone = 0.25f;
        /// <summary>The prior of the pass share, Beta(1, 3): one pass in four kicks before any evidence.</summary>
        public const float PassPriorPasses = 1f, PassPriorOthers = 3f;

        /// <summary>The centre of the goal the observing team defends (the distance of their shots is measured to it).</summary>
        public Vector3 ourGoal;

        float sideSum, sideWeight;
        int passes, kicks, shots;
        float shotXSum, shotDistanceSum;

        public OpponentModel() : this(new Vector3(0f, 0f, -HumanoidPitch.HalfLength)) { }
        public OpponentModel(Vector3 ourGoal) { this.ourGoal = ourGoal; }

        /// <summary>Touches by the opponent in our half so far.</summary>
        public int SideObservations { get; private set; }
        /// <summary>The side of the pitch (world x) the opponent touches the ball on in our half: -1 (all on the -X side) to +1; 0 without observations.</summary>
        public float SideBias => sideWeight > 1e-6f ? Mathf.Clamp(sideSum / sideWeight, -1f, 1f) : 0f;
        public bool SideTrusted => SideObservations >= MinSideObservations;
        /// <summary>Kicks by the opponent so far, and how many of them were passes.</summary>
        public int OpponentKicks => kicks;
        public int OpponentPasses => passes;
        /// <summary>The share of the opponent's kicks that are passes: (passes + 1) / (kicks + 4).</summary>
        public float PassShare => (passes + PassPriorPasses) / (kicks + PassPriorPasses + PassPriorOthers);
        /// <summary>Shots (kicks that are not passes) by the opponent so far; the mean world x they were taken from and the mean distance to our goal (0 without shots).</summary>
        public int OpponentShots => shots;
        public float ShotX => shots > 0 ? shotXSum / shots : 0f;
        public float ShotDistance => shots > 0 ? shotDistanceSum / shots : 0f;

        public void Reset()
        {
            sideSum = sideWeight = 0f;
            SideObservations = 0;
            passes = kicks = shots = 0;
            shotXSum = shotDistanceSum = 0f;
        }

        /// <summary>The opponent touched the ball at this position; only touches in our half say where they attack.</summary>
        public void RecordOpponentTouch(Vector3 ball, bool inOurHalf)
        {
            if (!inOurHalf) return;
            float side = Mathf.Abs(ball.x) < SideDeadZone ? 0f : Mathf.Sign(ball.x);
            sideSum = sideSum * SideDecay + side;
            sideWeight = sideWeight * SideDecay + 1f;
            SideObservations++;
        }

        /// <summary>The opponent kicked the ball from a position: a pass, or a shot.</summary>
        public void RecordOpponentKick(bool pass, Vector3 from)
        {
            kicks++;
            if (pass) { passes++; return; }
            shots++;
            shotXSum += from.x;
            shotDistanceSum += Vector3.Distance(new Vector3(from.x, 0f, from.z), new Vector3(ourGoal.x, 0f, ourGoal.z));
        }
    }

    /// <summary>
    /// UCB1 over the three styles, in windows of WindowSeconds of playing time. A window's reward is the goal difference in it (ours minus
    /// theirs) plus TerritoryWeight x the mean of the ball's team-frame z over the window divided by HumanoidPitch.HalfLength (the opponents'
    /// goal is +1). Every style is tried once first (Support, Cautious, Press), then the next is the one with the highest
    /// mean + C x sqrt(2 ln n / n_i). No randomness: the same inputs give the same styles; ties go to the lowest index. A window that has not
    /// ended when the match does is dropped (Reset).
    /// </summary>
    public class StyleBandit
    {
        public const float WindowSeconds = 30f;
        public const int StyleCount = 3;
        /// <summary>The exploration constant of UCB1 (tunable).</summary>
        public float c = 1f;
        /// <summary>The weight of the territory term (the ball's mean team-frame z over half the pitch length) in a window's reward.</summary>
        public float territoryWeight = 0.1f;

        readonly int[] counts = new int[StyleCount];
        readonly float[] sums = new float[StyleCount];
        float windowTime, zSum, windowDifference;

        public StyleBandit() { Reset(); }

        public float LastReward { get; private set; }
        public TeamStyle Current { get; private set; }
        /// <summary>Finished windows.</summary>
        public int Windows { get; private set; }
        /// <summary>Goals for minus goals against in the window that is running.</summary>
        public float WindowGoalDifference => windowDifference;
        /// <summary>Windows played per style (a copy).</summary>
        public int[] Counts => (int[])counts.Clone();
        /// <summary>The mean reward per style, 0 for one not tried (a copy).</summary>
        public float[] Means
        {
            get
            {
                var m = new float[StyleCount];
                for (int i = 0; i < StyleCount; i++) m[i] = counts[i] > 0 ? sums[i] / counts[i] : 0f;
                return m;
            }
        }

        public void Reset()
        {
            for (int i = 0; i < StyleCount; i++) { counts[i] = 0; sums[i] = 0f; }
            windowTime = zSum = windowDifference = 0f;
            Windows = 0;
            LastReward = 0;
            Current = TeamStyle.Support;
        }

        public void GoalFor() => windowDifference += 1f;
        public void GoalAgainst() => windowDifference -= 1f;

        /// <summary>
        /// dt seconds of playing time with the ball at team-frame z (the team attacks +z in its own frame: Blue's is the world z, Orange's its negative).
        /// True when this ended a window (the style may have changed).
        /// </summary>
        public bool Tick(float dt, float ballZTeamFrame)
        {
            if (dt <= 0f) return false;
            windowTime += dt;
            zSum += ballZTeamFrame * dt;
            if (windowTime < WindowSeconds - 1e-4f) return false;
            float territory = Mathf.Clamp(zSum / windowTime / HumanoidPitch.HalfLength, -1f, 1f);
            int played = (int)Current;
            counts[played]++;
            LastReward = windowDifference + territoryWeight * territory;
            sums[played] += LastReward;
            Windows++;
            windowTime = zSum = windowDifference = 0f;
            Current = (TeamStyle)Select();
            return true;
        }

        int Select()
        {
            for (int i = 0; i < StyleCount; i++) if (counts[i] == 0) return i;
            float logN = Mathf.Log(Mathf.Max(1, Windows));
            int best = 0;
            float bestScore = float.NegativeInfinity;
            for (int i = 0; i < StyleCount; i++)
            {
                float score = sums[i] / counts[i] + c * Mathf.Sqrt(2f * logN / counts[i]);
                if (score > bestScore) { bestScore = score; best = i; }
            }
            return best;
        }
    }

    /// <summary>What an adaptive team carries through a match: the model of its opponent and the bandit that picks its style.</summary>
    public class AdaptiveTeam
    {
        public OpponentModel model = new OpponentModel();
        public StyleBandit bandit = new StyleBandit();

        public AdaptiveTeam() { }
        /// <summary>The team's own goal is the one the other team attacks.</summary>
        public AdaptiveTeam(Team team) { model.ourGoal = ScriptedFootballBrain.GoalOf(team.Other()); }

        public void Reset() { model.Reset(); bandit.Reset(); }
    }
}
