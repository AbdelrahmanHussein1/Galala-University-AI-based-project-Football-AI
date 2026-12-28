using System;
using System.Collections.Generic;
using UnityEngine;

namespace FootballArena.Tactics
{
    /// <summary>The six tactical options (docs/AI_Football_Arena_Master_Implementation_Plan.md, contract v1). Same order as the Python TacticalAction.</summary>
    public enum TacticalAction { Shoot = 0, Pass = 1, Dribble = 2, Support = 3, Defend = 4, Hold = 5 }

    /// <summary>
    /// One player's view in the team frame (every team attacks +z; x, z in metres as Vector2(x, z)), and the discretiser and legality mask
    /// of the Python layer (training/tactics/state.py, actions.py). Fixture tests pin the two implementations together.
    /// </summary>
    public struct TacticalState
    {
        public const string SchemaVersion = "tactics-state-v1";
        public const int ActionCount = 6, BinCount = 96;
        public const float HalfLength = 12f, GoalHalfWidth = 2.5f;
        public const float PassMin = 3f, PassMax = 14f, KickReach = 7f, KickBallMaxSpeed = 8f;
        public const float PressureDistance = 3f, OpenRadius = 2.5f, LaneClearance = 1f;
        public static readonly Vector2 Goal = new Vector2(0f, HalfLength);

        public Vector2 ball, ballVel, self, selfVel, mate, opp0, opp1;
        public int possession;          // 0 self, 1 team, 2 opponent, 3 free
        public bool restricted;         // the other team's restart: this team may not touch the ball
        public float timeRemaining, scoreDiff;   // fraction of the match left; own goals minus the opponents' (only the DQN's features use them)
        public bool matePresent;        // false when the player has no teammate (Python teammate_present): never 'open', never a pass target

        /// <summary>
        /// World position (or velocity) into the team frame. The trained DQN, the Q-table and the Python layer know a 24 x 16 m pitch (HalfLength 12,
        /// PosX 8), so the humanoid pitch (HumanoidPitch, 30 x 20 now) is scaled into that frame: x by 8 / HalfWidth, z by 12 / HalfLength. On a
        /// 24 x 16 pitch the scaling is the identity (the parity fixtures run there).
        /// </summary>
        public static Vector2 ToTeamFrame(Vector3 world, Team team)
        {
            float x = world.x * (PosX / HumanoidPitch.HalfWidth), z = world.z * (HalfLength / HumanoidPitch.HalfLength);
            return team == Team.Blue ? new Vector2(x, z) : new Vector2(-x, -z);
        }

        public float BallDistance => Vector2.Distance(ball, self);
        public float PassDistance => Vector2.Distance(self, mate);

        /// <summary>
        /// No shot from the own half (ScriptedFootballBrain.noShotOwnHalf): with this on, Shoot is legal only with the ball at or beyond the
        /// half line (team-frame z, ball.y, at least 0). Off by default (static, so the Python parity fixtures stay valid); same rule as the
        /// Python compute_legal_mask(ball_z=, no_shot_own_half=).
        /// </summary>
        public static bool NoShotOwnHalf = false;

        /// <summary>Legal actions: kicks need an unrestricted player and a reachable slow ball; a pass also a teammate 3-14 m away; Hold is always legal. Shoot also needs the ball upfield of the half line when NoShotOwnHalf is on.</summary>
        public bool[] LegalMask()
        {
            bool canKick = !restricted && BallDistance <= KickReach && ballVel.magnitude <= KickBallMaxSpeed;
            var m = new bool[ActionCount];
            m[(int)TacticalAction.Shoot] = canKick && (!NoShotOwnHalf || ball.y >= 0f);
            m[(int)TacticalAction.Dribble] = canKick;
            m[(int)TacticalAction.Pass] = canKick && matePresent && PassDistance >= PassMin && PassDistance <= PassMax;
            m[(int)TacticalAction.Support] = true;
            m[(int)TacticalAction.Defend] = true;
            m[(int)TacticalAction.Hold] = true;
            return m;
        }

        /// <summary>ball zone (3) x possession (4) x teammate open (2) x pressure (2) x shot lane (2) = 96 bins; identical to state.discretize.</summary>
        public int Discretize()
        {
            int zone = ball.y < -4f ? 0 : ball.y < 4f ? 1 : 2;
            bool open = matePresent && Vector2.Distance(opp0, mate) > OpenRadius && Vector2.Distance(opp1, mate) > OpenRadius;
            bool pressure = Vector2.Distance(opp0, self) < PressureDistance || Vector2.Distance(opp1, self) < PressureDistance;
            bool lane = DistanceToSegment(opp0, ball, Goal) >= LaneClearance && DistanceToSegment(opp1, ball, Goal) >= LaneClearance;
            int idx = zone;
            idx = idx * 4 + possession;
            idx = idx * 2 + (open ? 1 : 0);
            idx = idx * 2 + (pressure ? 1 : 0);
            idx = idx * 2 + (lane ? 1 : 0);
            return idx;
        }

        const float PosX = 8f, PosZ = 12f, VelScale = 10f;

        /// <summary>
        /// The 33 network inputs, in the order and scaling of the Python TacticalState.to_vector: ball, ball velocity, self, self velocity, teammate,
        /// two opponents (positions /(8,12), velocities /10), the goal offset, possession one-hot, time left, score difference /5, busy, down,
        /// presence flags and the legal mask; clipped to +-1.5. Absent entities are zeros. The toy (and so this port) has no busy/down player here.
        /// </summary>
        public float[] ToVector()
        {
            var v = new List<float>(33);
            void P(Vector2 p) { v.Add(p.x / PosX); v.Add(p.y / PosZ); }
            void V(Vector2 p) { v.Add(p.x / VelScale); v.Add(p.y / VelScale); }
            P(ball); V(ballVel); P(self); V(selfVel);
            P(matePresent ? mate : Vector2.zero); P(opp0); P(opp1);
            v.Add((Goal.x - self.x) / PosX); v.Add((Goal.y - self.y) / (2f * PosZ));
            for (int i = 0; i < 4; i++) v.Add(possession == i ? 1f : 0f);
            v.Add(timeRemaining); v.Add(scoreDiff / 5f); v.Add(0f); v.Add(0f);                  // busy, down
            v.Add(matePresent ? 1f : 0f); v.Add(1f); v.Add(1f);                                  // teammate, both opponents present
            foreach (bool b in LegalMask()) v.Add(b ? 1f : 0f);
            for (int i = 0; i < v.Count; i++) v[i] = Mathf.Clamp(v[i], -1.5f, 1.5f);
            return v.ToArray();
        }

        public static float DistanceToSegment(Vector2 p, Vector2 a, Vector2 b)
        {
            Vector2 ab = b - a;
            float l2 = ab.sqrMagnitude;
            float t = l2 == 0f ? 0f : Mathf.Clamp01(Vector2.Dot(p - a, ab) / l2);
            return Vector2.Distance(p, a + ab * t);
        }

        /// <summary>Build one player's state. <paramref name="restricted"/>: the other team is restarting play.</summary>
        public static TacticalState Build(IFootballPlayer p, IFootballPlayer mate, IFootballPlayer opp0, IFootballPlayer opp1,
                                          Vector3 ball, Vector3 ballVelocity, bool restricted, IFootballPlayer nearestToBall = null, float possessionRadius = 1.2f,
                                          float timeRemaining = 1f, float scoreDiff = 0f)
        {
            Team t = p.Team;
            var s = new TacticalState
            {
                ball = ToTeamFrame(ball, t), ballVel = ToTeamFrame(ballVelocity, t), self = ToTeamFrame(p.Position, t), selfVel = ToTeamFrame(p.Velocity, t),
                mate = mate != null ? ToTeamFrame(mate.Position, t) : ToTeamFrame(p.Position, t), matePresent = mate != null, restricted = restricted, timeRemaining = timeRemaining, scoreDiff = scoreDiff
            };
            // the Python layer orders the two opponents by distance to the player
            Vector2 a = opp0 != null ? ToTeamFrame(opp0.Position, t) : new Vector2(1e3f, 1e3f);
            Vector2 b = opp1 != null ? ToTeamFrame(opp1.Position, t) : new Vector2(1e3f, 1e3f);
            if (Vector2.Distance(b, s.self) < Vector2.Distance(a, s.self)) { var tmp = a; a = b; b = tmp; }
            s.opp0 = a; s.opp1 = b;
            s.possession = 3;
            if (nearestToBall != null && Vector3.Distance(nearestToBall.Position, ball) < possessionRadius)
                s.possession = nearestToBall == p ? 0 : nearestToBall.Team == p.Team ? 1 : 2;
            return s;
        }
    }
}
