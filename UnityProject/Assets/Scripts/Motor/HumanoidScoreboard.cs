using TMPro;
using UnityEngine;

namespace FootballArena.Motor
{
    /// <summary>
    /// The humanoid match's HUD: WHITE and RED scores and the clock at the top, and a banner in the middle for the
    /// kick-off countdown, a goal (with a short punch-in) and full time. Reads the match every frame; rewrites text
    /// only when it changes.
    /// </summary>
    public class HumanoidScoreboard : MonoBehaviour
    {
        public HumanoidMatch match;
        public TMP_Text whiteText, redText, clockText;
        public CanvasGroup banner;
        public TMP_Text bannerTitle, bannerDetail;

        int lastWhite = -1, lastRed = -1, lastSeconds = -1;
        string lastTitle, lastDetail, lastWhiteStyle = "", lastRedStyle = "";

        /// <summary>The team's current adaptive style ("Press"), or "" when its adaptive tactics are off.</summary>
        string StyleLabel(Team team)
        {
            AdaptiveTeam a = match.Brain.AdaptiveOf(team);
            return a == null ? "" : a.bandit.Current.ToString();
        }

        void Update()
        {
            if (match == null) return;
            string whiteStyle = StyleLabel(Team.Blue), redStyle = StyleLabel(Team.Orange);      // "" unless that team's adaptive tactics are on
            if (match.BlueScore != lastWhite || whiteStyle != lastWhiteStyle) { lastWhite = match.BlueScore; lastWhiteStyle = whiteStyle; whiteText.text = "WHITE  " + lastWhite + (whiteStyle.Length > 0 ? "  (" + whiteStyle + ")" : ""); }
            if (match.OrangeScore != lastRed || redStyle != lastRedStyle) { lastRed = match.OrangeScore; lastRedStyle = redStyle; redText.text = (redStyle.Length > 0 ? "(" + redStyle + ")  " : "") + lastRed + "  RED"; }
            int seconds = Mathf.CeilToInt(match.TimeRemaining);
            if (seconds != lastSeconds) { lastSeconds = seconds; clockText.text = (seconds / 60) + ":" + (seconds % 60).ToString("00"); }

            Banner(out string title, out string detail, out float punch);
            bool show = title.Length > 0;
            if (show && title != lastTitle) { lastTitle = title; bannerTitle.text = title; }
            if (show && detail != lastDetail) { lastDetail = detail; bannerDetail.text = detail; }
            if (banner == null) return;
            banner.alpha = Mathf.MoveTowards(banner.alpha, show ? 1f : 0f, Time.unscaledDeltaTime * 4f);
            banner.transform.localScale = Vector3.one * (1f + punch);
        }

        void Banner(out string title, out string detail, out float punch)
        {
            title = detail = "";
            punch = 0f;
            string score = "WHITE  " + match.BlueScore + "  -  " + match.OrangeScore + "  RED";
            switch (match.Phase)
            {
                case MatchPhase.KickOff:
                    title = Mathf.Max(1, Mathf.CeilToInt(match.PhaseRemaining)).ToString();
                    detail = (match.RestartTeam.HasValue ? HumanoidMatch.TeamName(match.RestartTeam.Value) : "") + " KICK OFF";
                    break;
                case MatchPhase.Goal:
                    title = "GOAL!";
                    detail = HumanoidMatch.TeamName(match.LastScorer) + " SCORES      " + score;
                    punch = 0.3f * Mathf.Exp(-5f * match.PhaseElapsed);
                    break;
                case MatchPhase.FullTime:
                    title = "FULL TIME";
                    detail = score;
                    break;
            }
        }
    }
}
