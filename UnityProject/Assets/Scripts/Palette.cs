using UnityEngine;

namespace FootballArena
{
    /// <summary>
    /// Art bible, single source of every color in the project.
    /// Style: flat-shaded night-match arena, clean saturated team colors on striped turf, readable from above.
    /// Mood: cool floodlights from above and one side, deep blue-green shadow bounce, nothing pure white or black.
    /// </summary>
    public static class Palette
    {
        static Color Hex(string hex)
        {
            return ColorUtility.TryParseHtmlString(hex, out var c) ? c : Color.magenta;
        }

        public static readonly Color TurfLight = Hex("#35915A");   // floor, light stripe
        public static readonly Color TurfDark = Hex("#2E7D4F");    // floor, dark stripe
        public static readonly Color Lines = Hex("#E8F0E8");       // pitch markings
        public static readonly Color Bounds = Hex("#1B2A3A");      // walls
        public static readonly Color GoalFrame = Hex("#E8ECEF");   // posts and crossbar
        public static readonly Color GoalBack = Hex("#3A4A5C");    // goal pocket
        public static readonly Color TeamBlue = Hex("#19A7F0");    // character-primary, team 0
        public static readonly Color TeamOrange = Hex("#F05A28");  // character-primary, team 1
        public static readonly Color Ball = Hex("#F5F2E8");        // ball
        public static readonly Color Shadow = Hex("#0E1A12");      // deep shadow and ball patches
        public static readonly Color Accent = Hex("#F7D84B");      // facing marker
        public static readonly Color Night = Hex("#0B1220");       // background

        // Lighting (scene-lighting reference: key tinted from the palette, gradient ambient)
        public static readonly Color KeyLight = Hex("#E6F0FF");
        public static readonly Color AmbientSky = Hex("#5B7FA6");
        public static readonly Color AmbientEquator = Hex("#3A4A5C");
        public static readonly Color AmbientGround = Hex("#16241C");

        public static Color TeamColor(Team team)
        {
            return team == Team.Blue ? TeamBlue : TeamOrange;
        }
    }
}
