using System;
using UnityEngine;

namespace FootballArena.Visual
{
    /// <summary>
    /// The switch of the stadium look (sunny afternoon, striped grass, stands with a crowd; built by Football Arena > Build Stadium Look).
    /// The look is purely visual: nothing under the "Stadium" root has a collider, and its layer collides with nothing.
    /// When <see cref="Enabled"/> is false the scene looks as it did before: solid dark background, flat turf, no stands, no crowd.
    ///
    /// Domain reload is off in this project, so this static survives Play sessions. StadiumLookController applies the current value
    /// when the scene loads and whenever <see cref="Refresh"/> is called (setting Enabled calls it), so a session that wants the look
    /// off (or on) sets it after Play starts and puts it back to true when it ends, like HumanoidPlayer.FlowOut.
    /// </summary>
    public static class StadiumLook
    {
        public const string LayerName = "Stadium";

        static bool enabled = true;

        /// <summary>Default true.</summary>
        public static bool Enabled
        {
            get { return enabled; }
            set { enabled = value; Refresh(); }
        }

        /// <summary>Raised when the look must be (re)applied.</summary>
        public static event Action Changed;

        public static void Refresh()
        {
            if (Changed != null) Changed();
        }

        /// <summary>The "Stadium" layer, or -1 when the project has none.</summary>
        public static int Layer { get { return LayerMask.NameToLayer(LayerName); } }

        /// <summary>Fans drawn by the last frame: 0 when the look is off.</summary>
        public static int CrowdInstances { get { return CrowdRenderer.DrawnInstances; } }
    }
}
