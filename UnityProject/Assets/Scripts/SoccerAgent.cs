using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;
using UnityEngine.InputSystem;

namespace FootballArena
{
    /// <summary>
    /// One learning player. Observations are a fixed 31 values in a team-normalized frame (every team attacks
    /// toward +Z, so one shared policy can control both sides). Actions are 4 continuous values handed to
    /// <see cref="PlayerActuator"/>. Rewards are documented in docs/OBSERVATIONS_AND_ACTIONS.md and
    /// docs/CURRICULUM.md; their weights come from the trainer's environment parameters.
    /// </summary>
    [RequireComponent(typeof(PlayerBody), typeof(PlayerActuator))]
    public class SoccerAgent : Agent
    {
        public const int ObservationSize = 31;
        public const int ActionSize = 4;
        /// <summary>
        /// Limit on the potential change paid per decision. The fastest ball (25 m/s) covers 2.5 m in one decision, a change of
        /// about 0.104, so this only catches glitches and teleports, never real play.
        /// </summary>
        public const float ShapingClip = 0.15f;

        [Tooltip("Heuristic mode only: drive this player from the keyboard. Others stand still.")]
        public bool humanControlled;

        public PlayerBody Body { get; private set; }
        public PlayerActuator Actuator { get; private set; }
        public MatchManager Manager { get; private set; }
        public DrillController Drill { get; private set; }

        // Reward weights. Set per training run in the YAML (environment_parameters); read at each episode start.
        public float ProgressWeight { get; private set; } = 0.02f;
        public float ApproachWeight { get; private set; } = 0.5f;
        public float ShotBonus { get; private set; } = 0.03f;
        public float MissPenalty { get; private set; } = 0.01f;
        public float TimePenalty { get; private set; }
        /// <summary>
        /// Discount used inside the shaping term. 1 makes it a plain difference. With 0.99 and a negative potential
        /// (approach), standing still pays (1 - gamma) * |phi| every decision, which taught stage 1 run 1 to stay away
        /// from the ball (docs/CURRICULUM.md).
        /// </summary>
        public float ShapingGamma { get; private set; } = 1f;

        PlayerBody teammate;
        PlayerBody[] opponents;   // ordered by index, so the observation order never changes
        BallContactTracker tracker;
        bool subscribed;
        bool needsBaseline = true;    // the next observation starts a new potential (after a kickoff or reset)
        bool terminalPending;         // the episode is ending for real: the next potential is 0
        float previousProgress, previousApproach;

        // ---------------------------------------------------------------- setup

        public override void Initialize()
        {
            Body = GetComponent<PlayerBody>();
            Actuator = GetComponent<PlayerActuator>();
            Manager = GetComponentInParent<MatchManager>();
            Drill = Manager.GetComponent<DrillController>();
            tracker = Manager.GetComponent<BallContactTracker>();
            Actuator.manager = Manager;

            ResolveOtherPlayers();
            ReadRewardSettings();
            Subscribe();
        }

        void ResolveOtherPlayers()
        {
            opponents = new PlayerBody[2];
            foreach (PlayerBody p in Manager.players)
            {
                if (p == Body) continue;
                if (p.team == Body.team) teammate = p;
                else opponents[p.index] = p;
            }
        }

        void Subscribe()
        {
            if (subscribed || Manager == null) return;
            Manager.GoalScored += OnGoalScored;
            Manager.MatchEnded += OnMatchEnded;
            Manager.KickoffStarted += OnKickoff;
            Actuator.KickMissed += OnKickMissed;
            if (tracker != null) tracker.Event += OnArenaEvent;
            subscribed = true;
        }

        protected override void OnEnable()
        {
            base.OnEnable();   // initializes on first enable
            Subscribe();       // a drill may switch this player off and on again
        }

        protected override void OnDisable()
        {
            if (subscribed && Manager != null)
            {
                Manager.GoalScored -= OnGoalScored;
                Manager.MatchEnded -= OnMatchEnded;
                Manager.KickoffStarted -= OnKickoff;
                Actuator.KickMissed -= OnKickMissed;
                if (tracker != null) tracker.Event -= OnArenaEvent;
            }
            subscribed = false;
            base.OnDisable();
        }

        void ReadRewardSettings()
        {
            if (!Academy.IsInitialized) return;
            EnvironmentParameters p = Academy.Instance.EnvironmentParameters;
            ProgressWeight = p.GetWithDefault("reward_progress", 0.02f);
            ApproachWeight = p.GetWithDefault("reward_approach", 0.5f);
            ShotBonus = p.GetWithDefault("reward_shot", 0.03f);
            MissPenalty = p.GetWithDefault("reward_miss", 0.01f);
            TimePenalty = p.GetWithDefault("reward_time", 0f);
            ShapingGamma = p.GetWithDefault("shaping_gamma", 1f);
        }

        public override void OnEpisodeBegin()
        {
            ReadRewardSettings();
            needsBaseline = true;
            terminalPending = false;
        }

        // ---------------------------------------------------------------- event rewards

        /// <summary>Every reward goes through here, so the training journal sees each one. Shaping does not unlock milestones.</summary>
        public void GiveReward(float value, string reason, bool milestone = true)
        {
            if (value == 0f) return;
            AddReward(value);
            TrainingJournal.ReportReward(Body.team, value, reason, milestone);
        }

        /// <summary>Goal and concession, once per teammate: +1 for scoring, -1 for conceding.</summary>
        void OnGoalScored(Team scorer)
        {
            if (scorer == Body.team) GiveReward(1f, "goal");
            else GiveReward(-1f, "conceded");
        }

        /// <summary>+0.03 to the shooter, once per shot on target.</summary>
        void OnArenaEvent(ArenaEvent e)
        {
            if (e.kind == ArenaEventKind.Shot && e.onTarget && e.player == Body) GiveReward(ShotBonus, "shot on target");
        }

        /// <summary>-0.01 for a kick that found no ball (cooldown permitting), so kicking stays deliberate.</summary>
        void OnKickMissed(PlayerBody player)
        {
            if (player == Body) GiveReward(-MissPenalty, "missed kick", false);
        }

        void OnKickoff()
        {
            needsBaseline = true;   // the ball and players were teleported: that movement must not pay
        }

        /// <summary>
        /// A score limit, an invalid state or a completed drill is a real end, so the episode is terminal (the final
        /// potential is 0). A time limit is a truncation: the trainer bootstraps the value instead.
        /// </summary>
        void OnMatchEnded(MatchResult result)
        {
            if (result.Reason == MatchEndReason.TimeLimit)
            {
                EpisodeInterrupted();
                return;
            }
            terminalPending = true;
            EndEpisode();
            terminalPending = false;
        }

        // ---------------------------------------------------------------- shaping

        /// <summary>How far the ball is toward the goal this agent attacks: 0 at its own goal line, 1 at the opponent's.</summary>
        public float ProgressPotential()
        {
            float z = Manager.transform.InverseTransformPoint(Manager.ball.transform.position).z;
            float flip = Body.team == Team.Blue ? 1f : -1f;
            return Mathf.Clamp01((flip * z + PitchDimensions.HalfLength) / PitchDimensions.Length);
        }

        /// <summary>Minus the distance to the ball, in pitch lengths (approach drill only).</summary>
        public float ApproachPotential()
        {
            Vector3 d = Manager.ball.transform.position - transform.position;
            d.y = 0f;
            return -d.magnitude / PitchDimensions.Length;
        }

        /// <summary>
        /// Potential-based shaping, F = w * (shaping_gamma * phi(s') - phi(s)), paid for the transition that just happened.
        /// Called from CollectObservations, which ML-Agents runs before it reads the reward, so the reward is
        /// credited to the action that caused it.
        /// </summary>
        void ApplyShaping()
        {
            bool approach = Drill != null && Drill.Active == DrillKind.Approach;
            float progress = terminalPending ? 0f : ProgressPotential();
            float near = terminalPending ? 0f : ApproachPotential();

            if (needsBaseline && !terminalPending)
            {
                previousProgress = progress;
                previousApproach = near;
                needsBaseline = false;
                return;
            }

            float r = -TimePenalty;
            if (approach) r += ApproachWeight * Mathf.Clamp(ShapingGamma * near - previousApproach, -ShapingClip, ShapingClip);
            else r += ProgressWeight * Mathf.Clamp(ShapingGamma * progress - previousProgress, -ShapingClip, ShapingClip);
            previousProgress = progress;
            previousApproach = near;
            GiveReward(r, "shaping", false);
        }

        // ---------------------------------------------------------------- observations

        public override void CollectObservations(VectorSensor sensor)
        {
            ApplyShaping();
            var buffer = new float[ObservationSize];
            BuildObservations(buffer);
            for (int i = 0; i < buffer.Length; i++) sensor.AddObservation(buffer[i]);
        }

        /// <summary>
        /// Fill 31 values, all in [-1, 1], in the player's OWN frame (x = its right, z = its forward), as the project
        /// guide asks. Actions are body-relative too, so "ball ahead and to the right" maps straight onto
        /// "forward + right". Both teams see the game the same way, so one policy can play either side.
        /// self velocity (2) + attacking direction (2) | ball relative position (2), velocity (2), height (1) |
        /// attack goal (2) + defended goal (2) relative |
        /// teammate, opponent 0, opponent 1: present flag (1), relative position (2), velocity (2) each |
        /// time remaining (1), score difference (1), recent kick (1).
        /// Positions are divided by the pitch length (one scale for both axes, so rotating does not distort them).
        /// </summary>
        public void BuildObservations(float[] o)
        {
            int i = 0;
            Transform arena = Manager.transform;
            float attack = Body.team == Team.Blue ? 1f : -1f;   // Blue attacks the arena's +Z, Orange its -Z
            Vector3 self = transform.position;

            // self: own velocity, and which way the goal it attacks lies (a unit vector, as seen by the player)
            Vector3 velocity = Local(Body.Body.linearVelocity);
            Vector3 attackDirection = Local(arena.TransformDirection(new Vector3(0f, 0f, attack)));
            o[i++] = Norm(velocity.x, PlayerActuator.MaxSpeed);
            o[i++] = Norm(velocity.z, PlayerActuator.MaxSpeed);
            o[i++] = Norm(attackDirection.x, 1f);
            o[i++] = Norm(attackDirection.z, 1f);

            // ball
            Transform ball = Manager.ball.transform;
            Vector3 toBall = Local(ball.position - self);
            Vector3 ballVelocity = Local(Manager.ball.Body.linearVelocity);
            o[i++] = Norm(toBall.x, PitchDimensions.Length);
            o[i++] = Norm(toBall.z, PitchDimensions.Length);
            o[i++] = Norm(ballVelocity.x, PlayerActuator.BallMaxSpeed);
            o[i++] = Norm(ballVelocity.z, PlayerActuator.BallMaxSpeed);
            o[i++] = Mathf.Clamp01(Sanitize(arena.InverseTransformPoint(ball.position).y - PitchDimensions.BallRadius) / 3f);

            // goals: the one it attacks, then the one it defends (centers of the goal lines)
            Vector3 toAttackGoal = Local(arena.TransformPoint(new Vector3(0f, 0f, attack * PitchDimensions.HalfLength)) - self);
            Vector3 toOwnGoal = Local(arena.TransformPoint(new Vector3(0f, 0f, -attack * PitchDimensions.HalfLength)) - self);
            o[i++] = Norm(toAttackGoal.x, PitchDimensions.Length);
            o[i++] = Norm(toAttackGoal.z, PitchDimensions.Length);
            o[i++] = Norm(toOwnGoal.x, PitchDimensions.Length);
            o[i++] = Norm(toOwnGoal.z, PitchDimensions.Length);

            // other players: teammate, then opponent 0 and 1. An absent player (switched off by a drill) is all zeros.
            i = WritePlayer(o, i, teammate, self);
            i = WritePlayer(o, i, opponents[0], self);
            i = WritePlayer(o, i, opponents[1], self);

            // match
            o[i++] = Mathf.Clamp01(Manager.TimeRemaining / Mathf.Max(0.01f, Manager.matchSeconds));
            o[i++] = Norm(Manager.GetScore(Body.team) - Manager.GetScore(Body.team.Other()), Mathf.Max(1, Manager.scoreLimit));
            o[i++] = Actuator.RecentlyKicked ? 1f : 0f;
        }

        /// <summary>A world-space vector as the player sees it: x = its right, z = its forward.</summary>
        Vector3 Local(Vector3 worldVector) => transform.InverseTransformDirection(worldVector);

        int WritePlayer(float[] o, int i, PlayerBody other, Vector3 self)
        {
            if (other == null || !other.gameObject.activeInHierarchy)
            {
                for (int k = 0; k < 5; k++) o[i++] = 0f;
                return i;
            }
            Vector3 toOther = Local(other.transform.position - self);
            Vector3 velocity = Local(other.Body.linearVelocity);
            o[i++] = 1f;
            o[i++] = Norm(toOther.x, PitchDimensions.Length);
            o[i++] = Norm(toOther.z, PitchDimensions.Length);
            o[i++] = Norm(velocity.x, PlayerActuator.MaxSpeed);
            o[i++] = Norm(velocity.z, PlayerActuator.MaxSpeed);
            return i;
        }

        static float Sanitize(float v)
        {
            return float.IsNaN(v) || float.IsInfinity(v) ? 0f : v;
        }

        /// <summary>Divide by a scale and clamp to [-1, 1]; a bad reading becomes 0.</summary>
        static float Norm(float value, float scale)
        {
            return Mathf.Clamp(Sanitize(value) / scale, -1f, 1f);
        }

        // ---------------------------------------------------------------- actions

        public override void OnActionReceived(ActionBuffers actions)
        {
            var a = actions.ContinuousActions;
            Actuator.SetAction(a[0], a[1], a[2], a[3]);
            TrainingJournal.CountDecision(Body.team);
        }

        /// <summary>Keyboard: W/S forward and back, D/A sideways, Right/Left arrows turn, Space kick.</summary>
        public override void Heuristic(in ActionBuffers actionsOut)
        {
            var a = actionsOut.ContinuousActions;
            a[0] = a[1] = a[2] = a[3] = 0f;
            if (!humanControlled) return;

            Keyboard k = Keyboard.current;
            if (k == null) return;
            a[0] = Axis(k.wKey.isPressed, k.sKey.isPressed);
            a[1] = Axis(k.dKey.isPressed, k.aKey.isPressed);
            a[2] = Axis(k.rightArrowKey.isPressed, k.leftArrowKey.isPressed);
            a[3] = k.spaceKey.isPressed ? 1f : 0f;
        }

        static float Axis(bool positive, bool negative)
        {
            return (positive ? 1f : 0f) - (negative ? 1f : 0f);
        }
    }
}
