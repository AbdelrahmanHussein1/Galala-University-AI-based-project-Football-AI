using System;
using System.Collections.Generic;
using System.Globalization;
using TMPro;
using UnityEngine;
using UnityEngine.InputSystem;

namespace FootballArena
{
    [Serializable]
    public class JournalRowView
    {
        public GameObject root;
        public UnityEngine.UI.Image bar;
        public TMP_Text title;
        public TMP_Text meta;
    }

    /// <summary>
    /// The on-screen training journal: live counters, the latest milestones (newest first) and a banner each time a
    /// milestone unlocks. Display only. J shows or hides the panel. Animations use unscaled time, so they look the
    /// same while training runs the game faster than real time.
    /// </summary>
    public class JournalPanel : MonoBehaviour
    {
        public TrainingJournal journal;

        [Header("Panel")]
        public CanvasGroup panel;
        public UnityEngine.UI.Image modePill;
        public TMP_Text modeText;
        public TMP_Text matchesValue;
        public TMP_Text goalsValue;
        public TMP_Text passesValue;
        public TMP_Text onTargetValue;
        public JournalRowView[] rows;
        public TMP_Text emptyText;
        public TMP_Text footerText;
        public TMP_Text savingText;

        [Header("Banner")]
        public CanvasGroup toast;
        public UnityEngine.UI.Image toastBar;
        public TMP_Text toastTitle;
        public TMP_Text toastDetail;
        public float toastSeconds = 3.5f;

        const float Fade = 0.25f;
        static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

        readonly Queue<MilestoneRecord> queue = new Queue<MilestoneRecord>();
        MilestoneRecord showing;
        float showingFor, showingTime;
        bool rowsDirty = true;
        float statsTimer;
        bool hidden;
        string lastMode;

        void OnEnable()
        {
            if (journal != null) journal.MilestoneUnlocked += OnUnlocked;
            if (toast != null) toast.alpha = 0f;
            rowsDirty = true;
        }

        void OnDisable()
        {
            if (journal != null) journal.MilestoneUnlocked -= OnUnlocked;
        }

        void OnUnlocked(MilestoneRecord record)
        {
            queue.Enqueue(record);
            rowsDirty = true;
        }

        void Update()
        {
            Keyboard keyboard = Keyboard.current;
            if (keyboard != null && keyboard.jKey.wasPressedThisFrame)
            {
                hidden = !hidden;
                if (panel != null) panel.alpha = hidden ? 0f : 1f;
            }

            if (journal == null) return;

            statsTimer -= Time.unscaledDeltaTime;
            if (statsTimer <= 0f)
            {
                statsTimer = 0.25f;
                RefreshStats();
                RefreshHeader();
            }
            if (rowsDirty)
            {
                rowsDirty = false;
                RefreshRows();
            }
            UpdateToast(Time.unscaledDeltaTime);
        }

        // ---------------------------------------------------------------- panel

        void RefreshHeader()
        {
            if (journal.Mode == lastMode && savingText != null && savingText.text.Length > 0) return;
            lastMode = journal.Mode;
            bool training = journal.Mode == "training";
            if (modeText != null) modeText.text = training ? "TRAINING" : "PRACTICE";
            if (modePill != null) modePill.color = training ? Palette.TurfLight : Palette.GoalBack;
            if (savingText != null)
                savingText.text = journal.Recording
                    ? "Saving to training_logs/" + journal.SessionId
                    : "Practice session, not saved. Training sessions are saved.";
        }

        void RefreshStats()
        {
            JournalTotals t = journal.Totals;
            if (matchesValue != null) matchesValue.text = t.matches.ToString("N0", Inv);
            if (goalsValue != null) goalsValue.text = Colored(t.goals[0].ToString(Inv), Palette.TeamBlue) + "<color=#8A96A3>-</color>" + Colored(t.goals[1].ToString(Inv), Palette.TeamOrange);
            if (passesValue != null) passesValue.text = (t.passes[0] + t.passes[1]).ToString("N0", Inv);
            if (onTargetValue != null) onTargetValue.text = (t.onTarget[0] + t.onTarget[1]).ToString("N0", Inv);
            if (footerText != null) footerText.text = journal.Milestones.Count + " of " + MilestoneCatalog.TotalUnlockable + " milestones   ·   J hides this panel";
        }

        void RefreshRows()
        {
            IReadOnlyList<MilestoneRecord> list = journal.Milestones;
            if (emptyText != null) emptyText.gameObject.SetActive(list.Count == 0);
            for (int i = 0; i < rows.Length; i++)
            {
                int index = list.Count - 1 - i;   // newest first
                JournalRowView row = rows[i];
                if (index < 0)
                {
                    row.root.SetActive(false);
                    continue;
                }
                MilestoneRecord r = list[index];
                row.root.SetActive(true);
                row.bar.color = ColorFor(r);
                row.title.text = TitleFor(r);
                row.meta.text = MetaFor(r);
            }
        }

        // ---------------------------------------------------------------- banner

        void UpdateToast(float dt)
        {
            if (toast == null) return;
            if (showing == null)
            {
                if (queue.Count == 0) return;
                showing = queue.Dequeue();
                showingTime = 0f;
                // a burst of milestones (the first seconds of training) moves faster, so the banner never falls behind
                showingFor = queue.Count > 2 ? 1.2f : toastSeconds;
                toastBar.color = ColorFor(showing);
                toastTitle.text = TitleFor(showing);
                toastDetail.text = showing.detail + "   ·   " + MetaFor(showing);
            }

            showingTime += dt;
            float alpha = Mathf.Min(1f, showingTime / Fade, (showingFor - showingTime) / Fade);
            toast.alpha = Mathf.Clamp01(alpha);
            if (showingTime >= showingFor)
            {
                showing = null;
                toast.alpha = 0f;
            }
        }

        // ---------------------------------------------------------------- formatting

        static Color ColorFor(MilestoneRecord r)
        {
            if (r.team == "Blue") return Palette.TeamBlue;
            if (r.team == "Orange") return Palette.TeamOrange;
            return Palette.Accent;
        }

        static string Colored(string text, Color c) => "<color=#" + ColorUtility.ToHtmlStringRGB(c) + ">" + text + "</color>";

        static string TitleFor(MilestoneRecord r)
        {
            if (string.IsNullOrEmpty(r.team)) return r.title;
            return Colored(r.team.ToUpperInvariant(), ColorFor(r)) + "  " + r.title;
        }

        public static string MetaFor(MilestoneRecord r)
        {
            return "Decision " + r.decisions.ToString("N0", Inv) + "   ·   " + Clock(r.realSeconds) + "   ·   Match " + r.match.ToString("N0", Inv);
        }

        static string Clock(double seconds)
        {
            var span = TimeSpan.FromSeconds(Math.Max(0, seconds));
            return span.TotalHours >= 1
                ? ((int)span.TotalHours).ToString(Inv) + ":" + span.Minutes.ToString("00", Inv) + ":" + span.Seconds.ToString("00", Inv)
                : span.Minutes.ToString("00", Inv) + ":" + span.Seconds.ToString("00", Inv);
        }
    }
}
