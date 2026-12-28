using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using FootballArena.Motor;
using Unity.MLAgents.Policies;

using UnityEngine;

namespace FootballArena.EditorTools
{
    [Serializable]
    public class HumanoidMatchEvaluationReport
    {
        public int schemaVersion = 2;
        public int openPlayAttempts, openPlayCompleted, kickOffAttempts;
        public float openPlayCompletion, dropBallsPerMatch;
        public bool sufficientPassSample, releaseReady;
        public string configuration;
        public string label;
        public string walkModel, kickModel;
        public int matches;
        public float matchSeconds, timeScale;
        public float goalsPerMatch, kickTouchRate, meanKickScore, fallsPerPlayerMinute;
        public float passCompletion, shotsOnTargetRate, longestWithoutTouch;
        public int kickOffs, kickOffPasses, kickOffPassesCompleted;   // with HumanoidMatch.kickOffPass on (0 otherwise)
        public int passesFollowed, passesKept;                        // HumanoidMatchStats.passesFollowed / passesKept over the matches
        public float kickOffPassCompletion;
        public int ownGoals, kickOffOwnGoals;                         // HumanoidMatchStats.ownGoals / kickOffOwnGoals over the matches
        public int carries, carriesTouched, wallPasses;               // with ScriptedFootballBrain.noShotOwnHalf / wallPasses on (0 otherwise)
        public int shotsBlocked;                                      // touches by the defending team while a shot was on its way (counted with defendShots on or off)
        public float secondsOutside;                                  // player-seconds beyond a line (counted with runOff on or off)
        public int fallsNearEdge;                                     // falls within 2 m of the boards
        public int leftFootKicks, leftFootKicksTouched;               // with HumanoidPlayer.Feet Left or Both (0 otherwise); also counted in kicks
        public float meanLeftKickScore;                               // of the left-foot kicks that touched the ball
        // how smoothly players move through a kick (KickFlow; HumanoidPlayer.FlowOut on or off). Over each kick that touched the ball, hip speed (m/s) from 1 s before the
        // strike to 2 s after it: kickFlowKicks kicks measured, their mean speed, mean of the slowest speed, mean seconds below 0.5 m/s, mean seconds from the strike until
        // walking again at 0.8 m/s with the kick over (KickFlowRecorder.NeverWalked = 3 when it never did); poseSnaps: bodies put into a clip's pose by hand-over, in all
        // (kicks started, walks started, flowing hand-overs), poseSnapsPerKick over the kicks in kicks.
        public int kickFlowKicks, poseSnaps;
        public float kickFlowMeanSpeed, kickFlowMinSpeed, kickFlowSlowSeconds, kickFlowSecondsToWalk, poseSnapsPerKick;
        public float[] whiteStyleSeconds = new float[3], redStyleSeconds = new float[3];   // adaptive tactics (all 0 with them off): playing seconds per TeamStyle (Support, Cautious, Press)
        public int kicks, kicksTouched, passes, passesCompleted, shots, shotsOnTarget, goals, falls, dropBalls, outOfPlay;
        public List<string> fallActivities = new List<string>();
        public List<int> fallCounts = new List<int>();
        public bool touchGate, scoreGate, goalGate, fallGate, stuckGate, passed;
        public string utc, unity, rule;
        public List<HumanoidMatchStats> perMatch = new List<HumanoidMatchStats>();
    }

    public static class ArenaReport
    {
        public const float TouchGate = 0.8f, ScoreGate = 0.6f, GoalGate = 1f, FallGate = 0.5f, StuckGate = 21f;
        const string Rule = "Over the matches: kicks that touch the ball >= 80% of kicks, mean kick score (accuracy x power) >= 0.6, "
                          + ">= 1 goal per match, falls <= 0.5 per player-minute, the ball never left untouched longer than the drop-ball limit (20 s): the match never stalls.";

        public static HumanoidMatchEvaluationReport Build(List<HumanoidMatchStats> results, string label, string settings, string walk, string kick, float scale, float seconds)
        {
            var r = new HumanoidMatchEvaluationReport
            {
                configuration = settings, label = label, walkModel = walk, kickModel = kick,
                matches = results.Count, matchSeconds = seconds, timeScale = scale,
                utc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture), unity = Application.unityVersion, rule = Rule,
            };
            float scoreSum = 0f, leftScoreSum = 0f, playerMinutes = 0f;
            foreach (HumanoidMatchStats s in results)
            {
                r.perMatch.Add(s);
                r.openPlayAttempts += s.play.openPlayAttempts;
                r.openPlayCompleted += s.play.openPlayCompleted;
                r.kickOffAttempts += s.play.kickOffAttempts;
                r.goals += s.whiteGoals + s.redGoals;
                r.kicks += s.kicks; r.kicksTouched += s.kicksTouched; scoreSum += s.kickScoreSum;
                r.passes += s.passes; r.passesCompleted += s.passesCompleted;
                r.kickOffs += s.kickOffs; r.kickOffPasses += s.kickOffPasses; r.kickOffPassesCompleted += s.kickOffPassesCompleted;
                r.passesFollowed += s.passesFollowed; r.passesKept += s.passesKept;
                r.ownGoals += s.ownGoals; r.kickOffOwnGoals += s.kickOffOwnGoals;
                r.carries += s.carries; r.carriesTouched += s.carriesTouched; r.wallPasses += s.wallPasses;
                r.shots += s.shots; r.shotsOnTarget += s.shotsOnTarget; r.shotsBlocked += s.shotsBlocked;
                r.secondsOutside += s.secondsOutside; r.fallsNearEdge += s.fallsNearEdge;
                r.leftFootKicks += s.leftFootKicks; r.leftFootKicksTouched += s.leftFootKicksTouched; leftScoreSum += s.leftKickScoreSum;
                for (int i = 0; i < 3; i++) { r.whiteStyleSeconds[i] += s.whiteStyleSeconds[i]; r.redStyleSeconds[i] += s.redStyleSeconds[i]; }
                r.falls += s.falls; r.dropBalls += s.dropBalls; r.outOfPlay += s.outOfPlay;
                playerMinutes += s.playerMinutes;
                r.longestWithoutTouch = Mathf.Max(r.longestWithoutTouch, s.longestWithoutTouch);
                for (int i = 0; i < s.fallActivities.Count; i++)
                {
                    int j = r.fallActivities.IndexOf(s.fallActivities[i]);
                    if (j < 0) { r.fallActivities.Add(s.fallActivities[i]); r.fallCounts.Add(s.fallCounts[i]); }
                    else r.fallCounts[j] += s.fallCounts[i];
                }
            }
            r.goalsPerMatch = (float)r.goals / r.matches;
            r.kickTouchRate = r.kicks > 0 ? (float)r.kicksTouched / r.kicks : 0f;
            r.meanKickScore = r.kicksTouched > 0 ? scoreSum / r.kicksTouched : 0f;
            r.meanLeftKickScore = r.leftFootKicksTouched > 0 ? leftScoreSum / r.leftFootKicksTouched : 0f;
            r.fallsPerPlayerMinute = playerMinutes > 0f ? r.falls / playerMinutes : 0f;
            r.kickFlowKicks = KickFlow.Kicks;
            r.kickFlowMeanSpeed = KickFlow.MeanSpeed; r.kickFlowMinSpeed = KickFlow.MeanMinSpeed;
            r.kickFlowSlowSeconds = KickFlow.MeanSlowSeconds; r.kickFlowSecondsToWalk = KickFlow.MeanSecondsToWalk;
            r.poseSnaps = KickFlow.PoseSnaps;
            r.poseSnapsPerKick = r.kicks > 0 ? (float)r.poseSnaps / r.kicks : 0f;
            r.passCompletion = r.passes > 0 ? (float)r.passesCompleted / r.passes : 0f;
            r.kickOffPassCompletion = r.kickOffPasses > 0 ? (float)r.kickOffPassesCompleted / r.kickOffPasses : 0f;
            r.shotsOnTargetRate = r.shots > 0 ? (float)r.shotsOnTarget / r.shots : 0f;
            r.touchGate = r.kickTouchRate >= TouchGate;
            r.scoreGate = r.meanKickScore >= ScoreGate;
            r.goalGate = r.goalsPerMatch >= GoalGate;
            r.fallGate = r.fallsPerPlayerMinute <= FallGate;
            r.stuckGate = r.longestWithoutTouch <= StuckGate;
            r.passed = r.touchGate && r.scoreGate && r.goalGate && r.fallGate && r.stuckGate;

            r.dropBallsPerMatch = (float)r.dropBalls / r.matches;
            r.sufficientPassSample = r.openPlayAttempts >= 30;
            r.openPlayCompletion = (float)r.openPlayCompleted / Mathf.Max(1, r.openPlayAttempts);
            r.releaseReady = r.passed && r.dropBallsPerMatch <= 0.6f && r.kickTouchRate >= .93f && r.meanKickScore >= .65f
                && r.openPlayAttempts >= 2*r.matches && r.openPlayCompleted >= r.matches && r.sufficientPassSample
                && r.openPlayCompletion >= .45f && r.shotsOnTargetRate >= .45f && r.fallsPerPlayerMinute <= .3f
                && r.goalsPerMatch >= 2 && r.goalsPerMatch <= 6;
            return r;
        }
    }
}
