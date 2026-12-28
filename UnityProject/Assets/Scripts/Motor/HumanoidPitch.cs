namespace FootballArena
{
    /// <summary>
    /// The humanoid match's pitch, in metres (length along Z, width along X). Separate from PitchDimensions, which the older capsule
    /// game keeps at 24 x 16. Mutable so the scene (HumanoidMatch.pitchLength/pitchWidth, applied in Awake), the builder and tests can
    /// set it. Goal sizes are the capsule game's (PitchDimensions).
    /// </summary>
    public static class HumanoidPitch
    {
        public const float DefaultLength = 30f, DefaultWidth = 20f;
        public static float Length = DefaultLength, Width = DefaultWidth;

        public static float HalfLength => Length * 0.5f;
        public static float HalfWidth => Width * 0.5f;
        public static float GoalWidth => PitchDimensions.GoalWidth;
        public static float GoalDepth => PitchDimensions.GoalDepth;
        public static float GoalHeight => PitchDimensions.GoalHeight;

        public static void Set(float length, float width)
        {
            Length = length;
            Width = width;
        }
    }
}
