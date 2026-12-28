namespace FootballArena
{
    public enum Team
    {
        Blue = 0,   // defends the -Z goal, attacks +Z
        Orange = 1  // defends the +Z goal, attacks -Z
    }

    public static class TeamExtensions
    {
        public static Team Other(this Team team)
        {
            return team == Team.Blue ? Team.Orange : Team.Blue;
        }
    }

    /// <summary>All arena sizes in meters, in the arena's local space (length along Z, width along X).</summary>
    public static class PitchDimensions
    {
        public const float Length = 24f;
        public const float Width = 16f;
        public const float HalfLength = Length * 0.5f;
        public const float HalfWidth = Width * 0.5f;

        public const float GoalWidth = 5f;
        public const float GoalDepth = 1.5f;
        public const float GoalHeight = 2.2f;

        public const float WallThickness = 0.5f;
        public const float WallHeight = 1.2f;       // visible wall
        public const float ColliderHeight = 8f;     // invisible containment, keeps the ball in play

        public const float BallRadius = 0.25f;
        public const float PlayerRadius = 0.4f;
        public const float PlayerHeight = 1.6f;

        public const float CenterCircleRadius = 1.8f;
        public const float GoalAreaWidth = 8f;
        public const float GoalAreaDepth = 3f;

        /// <summary>
        /// A goal counts once the whole ball is behind the goal line. The trigger starts one ball
        /// diameter past the line, because a trigger fires when the ball's leading surface touches it.
        /// </summary>
        public const float GoalTriggerStartZ = HalfLength + 2f * BallRadius;
    }
}
