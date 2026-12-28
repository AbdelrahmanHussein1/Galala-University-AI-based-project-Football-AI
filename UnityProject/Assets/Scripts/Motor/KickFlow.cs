using System.Collections.Generic;
using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>
    /// How smoothly players move through a kick (measurement only; nothing here changes what a player does). Over the window from
    /// Before seconds ahead of the strike to After seconds after it, each player's hip speed is recorded: a player that brakes to
    /// kick and stands for a second afterwards shows a long slow stretch and a late return to walking. The totals are static, summed
    /// over every player (like HumanoidPlayer.GateReasons); HumanoidMatchEvaluation resets them at Begin and ArenaReport.Build
    /// writes them to the report.
    /// </summary>
    public static class KickFlow
    {
        /// <summary>Kicks that touched the ball and whose whole window was recorded.</summary>
        public static int Kicks;
        /// <summary>Sums over those kicks of: the window's mean speed, its slowest speed, seconds below SlowSpeed, seconds to walk (see SecondsToWalk).</summary>
        public static double SumMeanSpeed, SumMinSpeed, SumSlowSeconds, SumSecondsToWalk;
        /// <summary>Times a body was put into a clip's pose by hand-over (UseKicker from a walk-in, Walk from standing, UseWalkerMoving when slow).</summary>
        public static int PoseSnaps;
        /// <summary>Raised by Reset: a window still open for an earlier run is dropped instead of counted into the next.</summary>
        public static int Generation;

        public static void Reset()
        {
            Kicks = 0;
            SumMeanSpeed = SumMinSpeed = SumSlowSeconds = SumSecondsToWalk = 0.0;
            PoseSnaps = 0;
            Generation++;
        }

        public static float MeanSpeed => Kicks > 0 ? (float)(SumMeanSpeed / Kicks) : 0f;
        public static float MeanMinSpeed => Kicks > 0 ? (float)(SumMinSpeed / Kicks) : 0f;
        public static float MeanSlowSeconds => Kicks > 0 ? (float)(SumSlowSeconds / Kicks) : 0f;
        public static float MeanSecondsToWalk => Kicks > 0 ? (float)(SumSecondsToWalk / Kicks) : 0f;
    }

    /// <summary>One player's recorder for KickFlow: a short history of hip speeds, and the window around the strike of the current kick.</summary>
    public class KickFlowRecorder
    {
        /// <summary>The window: seconds before the strike (the walk-in) and after it.</summary>
        public const float Before = 1f, After = 2f;
        /// <summary>How long a speed is kept, so the second before a strike is there when the strike is seen (a little over Before).</summary>
        public const float History = 1.5f;
        /// <summary>Below this speed (m/s) the player counts as standing still; from this speed, as walking again.</summary>
        public const float SlowSpeed = 0.5f, WalkingSpeed = 0.8f;
        /// <summary>
        /// Seconds to walking again: from the strike to the first step at or above WalkingSpeed with the player no longer kicking (the
        /// kicker is rewarded for standing, so a speed above WalkingSpeed while it still kicks is the walk-in's momentum, not a return to
        /// walking). A player that has not walked again by the end of the window (strike + After) is recorded as NeverWalked, a value
        /// beyond anything measurable, so the mean stays a plain average and a late return still shows in it.
        /// </summary>
        public const float NeverWalked = 3f;

        readonly Queue<KeyValuePair<float, float>> recent = new Queue<KeyValuePair<float, float>>();   // (time, speed)
        bool active, walked;
        int generation, count, slowSteps;
        float strike, lastStrike = float.NegativeInfinity, step, minSpeed, secondsToWalk;
        double speedSum;

        /// <summary>
        /// Once per physics step. kicking: the kicker is the active skill. struck: it is, and this player's body has touched the ball
        /// (strikeTime: when first). A window that the player's next kick (or a teleport) cuts short is dropped, not counted.
        /// </summary>
        public void Sample(float now, float speed, float dt, bool kicking, bool struck, float strikeTime)
        {
            recent.Enqueue(new KeyValuePair<float, float>(now, speed));
            while (recent.Count > 0 && recent.Peek().Key < now - History) recent.Dequeue();
            step = dt;

            if (active && generation != KickFlow.Generation) active = false;
            if (!active)
            {
                if (!kicking || !struck || strikeTime == lastStrike) return;
                active = true; walked = false;
                generation = KickFlow.Generation;
                strike = lastStrike = strikeTime;
                count = slowSteps = 0; speedSum = 0.0; minSpeed = float.MaxValue; secondsToWalk = NeverWalked;
                foreach (KeyValuePair<float, float> s in recent)
                    if (s.Key >= strike - Before) Add(s.Key, s.Value, true);   // before the strike: the walk-in (and this very step)
            }
            else
            {
                Add(now, speed, kicking);
                if (now < strike + After) return;
                Finish();
            }
        }

        void Add(float t, float speed, bool kicking)
        {
            speedSum += speed;
            count++;
            if (speed < minSpeed) minSpeed = speed;
            if (speed < SlowSpeed) slowSteps++;
            if (!walked && t > strike && !kicking && speed >= WalkingSpeed) { walked = true; secondsToWalk = t - strike; }
        }

        void Finish()
        {
            active = false;
            if (count == 0) return;
            KickFlow.Kicks++;
            KickFlow.SumMeanSpeed += speedSum / count;
            KickFlow.SumMinSpeed += minSpeed;
            KickFlow.SumSlowSeconds += Mathf.Min(slowSteps * step, Before + After);
            KickFlow.SumSecondsToWalk += secondsToWalk;
        }

        /// <summary>Drop the open window (a new kick started, or the player was placed).</summary>
        public void Cancel() => active = false;
    }
}
