using TMPro;
using UnityEngine;

namespace FootballArena
{
    /// <summary>Shows the score and the match clock. Reads the manager every frame; only rewrites text when it changes.</summary>
    public class ScoreboardHud : MonoBehaviour
    {
        public MatchManager manager;
        public TMP_Text blueText;
        public TMP_Text orangeText;
        public TMP_Text timeText;

        int lastBlue = -1, lastOrange = -1, lastSeconds = -1;

        void Update()
        {
            if (manager == null) return;

            if (manager.BlueScore != lastBlue)
            {
                lastBlue = manager.BlueScore;
                if (blueText != null) blueText.text = "BLUE  " + lastBlue;
            }
            if (manager.OrangeScore != lastOrange)
            {
                lastOrange = manager.OrangeScore;
                if (orangeText != null) orangeText.text = lastOrange + "  ORANGE";
            }

            int seconds = Mathf.CeilToInt(manager.TimeRemaining);
            if (seconds != lastSeconds)
            {
                lastSeconds = seconds;
                if (timeText != null) timeText.text = (seconds / 60) + ":" + (seconds % 60).ToString("00");
            }
        }
    }
}
