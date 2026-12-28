using System;
using System.Collections.Generic;
using System.IO;
using NUnit.Framework;
using UnityEngine;
using static FootballArena.PitchDimensions;

namespace FootballArena.Tests
{
    /// <summary>Ball contact rules (passes, interceptions, shots, blocks, goals) and the training journal.</summary>
    public class JournalTests : ArenaTestBase
    {
        BallContactTracker tracker;
        float now;
        readonly List<ArenaEvent> seen = new List<ArenaEvent>();
        TrainingJournal journal;
        string journalDir;

        PlayerBody Blue0 => m.players[0];
        PlayerBody Blue1 => m.players[1];
        PlayerBody Orange0 => m.players[2];

        [SetUp]
        public void SetUpTracker()
        {
            tracker = root.GetComponent<BallContactTracker>();
            now = 10f;
            tracker.Clock = () => now;
            seen.Clear();
            tracker.Event += e => seen.Add(e);
            m.BeginMatch(2);   // kickoff at t = 10
        }

        [TearDown]
        public void TearDownJournal()
        {
            if (journal != null) UnityEngine.Object.DestroyImmediate(journal.gameObject);   // closes the files
            journal = null;
            if (journalDir != null && Directory.Exists(journalDir)) Directory.Delete(journalDir, true);
            journalDir = null;
        }

        void Touch(PlayerBody p, bool kick, float z, float at, float x = 0f)
        {
            now = at;
            tracker.HandleTouch(p, kick, new Vector3(x, BallRadius, z));
        }

        List<ArenaEvent> Of(ArenaEventKind kind) => seen.FindAll(e => e.kind == kind);

        void ScoreInPlusZ(float at)   // Blue scores (Orange defends +Z)
        {
            now = at;
            PlaceBall(0f, BallRadius, HalfLength + 0.6f);
            Assert.IsTrue(m.NotifyGoal(Team.Orange));
        }

        // ------------------------------------------------------------ passes

        [Test]
        public void Pass_IsCounted_WhenATeammateReceivesFarEnoughAndInTime()
        {
            Touch(Blue0, true, 0f, 10f);
            Touch(Blue1, false, 5f, 11f);

            List<ArenaEvent> passes = Of(ArenaEventKind.Pass);
            Assert.AreEqual(1, passes.Count);
            Assert.AreEqual(Team.Blue, passes[0].team);
            Assert.AreEqual(Blue0, passes[0].player);
            Assert.AreEqual(Blue1, passes[0].partner);
            Assert.That(passes[0].distance, Is.EqualTo(5f).Within(1e-4f));
            Assert.AreEqual(1, passes[0].count);
            Assert.AreEqual(1, tracker.Stats.passes[0]);
        }

        [Test]
        public void ShortTap_IsNotAPass()
        {
            Touch(Blue0, true, 0f, 10f);
            Touch(Blue1, false, 2f, 11f);   // only 2 m
            Assert.AreEqual(0, Of(ArenaEventKind.Pass).Count);
        }

        [Test]
        public void SlowReceipt_IsNotAPass()
        {
            Touch(Blue0, true, 0f, 10f);
            Touch(Blue1, false, 6f, 14.5f);   // 4.5 s later
            Assert.AreEqual(0, Of(ArenaEventKind.Pass).Count);
            Assert.AreEqual(0, Of(ArenaEventKind.Interception).Count);
        }

        [Test]
        public void Kicker_ReachingTheBallAgain_EndsThePass()
        {
            Touch(Blue0, true, 0f, 10f);
            Touch(Blue0, false, 2f, 10.5f);   // dribbles after it
            Touch(Blue1, false, 5f, 11f);
            Assert.AreEqual(0, Of(ArenaEventKind.Pass).Count);
        }

        [Test]
        public void OpponentTouch_AfterAKick_IsAnInterception()
        {
            Touch(Blue0, true, 0f, 10f);
            Touch(Orange0, false, 4f, 11f);

            List<ArenaEvent> cut = Of(ArenaEventKind.Interception);
            Assert.AreEqual(1, cut.Count);
            Assert.AreEqual(Team.Orange, cut[0].team);
            Assert.AreEqual(Orange0, cut[0].player);
            Assert.AreEqual(Blue0, cut[0].partner);
            Assert.AreEqual(0, Of(ArenaEventKind.Pass).Count);
        }

        [Test]
        public void PassChain_DetectsOneTwo_AndPassingMove()
        {
            Touch(Blue0, true, 0f, 10f);
            Touch(Blue1, false, 5f, 11f);     // pass 1
            Touch(Blue1, true, 5f, 11.5f);
            Touch(Blue0, false, 10f, 12.5f);  // pass 2, straight back: a one-two
            Touch(Blue0, true, 10f, 13f);
            Touch(Blue1, false, 15f, 14f);    // pass 3: a passing move

            List<ArenaEvent> passes = Of(ArenaEventKind.Pass);
            Assert.AreEqual(3, passes.Count);
            Assert.IsFalse(passes[0].oneTwo);
            Assert.IsTrue(passes[1].oneTwo);
            Assert.AreEqual(2, passes[1].count);
            Assert.AreEqual(3, passes[2].count);
        }

        [Test]
        public void LosingTheBall_ResetsThePassChain()
        {
            Touch(Blue0, true, 0f, 10f);
            Touch(Blue1, false, 5f, 11f);     // pass 1
            Touch(Orange0, false, 6f, 12f);   // Orange wins it
            Touch(Blue0, false, 6.5f, 12.5f); // Blue wins it back
            Touch(Blue0, true, 6.5f, 13f);
            Touch(Blue1, false, 11f, 14f);    // a new pass

            List<ArenaEvent> passes = Of(ArenaEventKind.Pass);
            Assert.AreEqual(2, passes.Count);
            Assert.AreEqual(1, passes[1].count, "a new chain starts at 1");
        }

        // ------------------------------------------------------------ shots and blocks

        [Test]
        public void Shot_OnTarget_OffTarget_AndNotAShot()
        {
            var at = new Vector3(0f, BallRadius, 6f);   // 6 m from the +Z goal
            tracker.EvaluateShot(Blue0, at, new Vector3(0f, 0f, 10f));    // straight at goal
            tracker.EvaluateShot(Blue0, at, new Vector3(5f, 0f, 10f));    // crosses at x = 3.0: off target, still a shot
            tracker.EvaluateShot(Blue0, at, new Vector3(10f, 0f, 10f));   // crosses at x = 6: wide, not a shot
            tracker.EvaluateShot(Blue0, at, new Vector3(0f, 0f, -10f));   // away from goal
            tracker.EvaluateShot(Blue0, at, new Vector3(0f, 0f, 3f));     // too slow
            tracker.EvaluateShot(Blue0, new Vector3(0f, BallRadius, -10f), new Vector3(0f, 0f, 20f));   // 22 m out
            tracker.EvaluateShot(Orange0, new Vector3(0f, BallRadius, -6f), new Vector3(0f, 0f, -10f)); // Orange attacks -Z

            List<ArenaEvent> shots = Of(ArenaEventKind.Shot);
            Assert.AreEqual(3, shots.Count);
            Assert.IsTrue(shots[0].onTarget);
            Assert.That(shots[0].distance, Is.EqualTo(6f).Within(1e-4f));
            Assert.IsFalse(shots[1].onTarget);
            Assert.AreEqual(Team.Orange, shots[2].team);
            Assert.IsTrue(shots[2].onTarget);
            Assert.AreEqual(2, tracker.Stats.shots[0]);
            Assert.AreEqual(1, tracker.Stats.onTarget[0]);
        }

        [Test]
        public void DefenderTouch_AfterAShotOnTarget_IsABlock()
        {
            Touch(Blue0, true, 6f, 10f);
            tracker.EvaluateShot(Blue0, new Vector3(0f, BallRadius, 6f), new Vector3(0f, 0f, 10f));
            Touch(Orange0, false, 9f, 11f);

            List<ArenaEvent> blocks = Of(ArenaEventKind.Block);
            Assert.AreEqual(1, blocks.Count);
            Assert.AreEqual(Team.Orange, blocks[0].team);
            Assert.AreEqual(Blue0, blocks[0].partner);
        }

        // ------------------------------------------------------------ goals

        [Test]
        public void Goal_FromAPass_IsAssisted_AndQuick()
        {
            Touch(Blue0, true, 0f, 10f);
            Touch(Blue1, false, 6f, 11f);
            ScoreInPlusZ(12f);

            ArenaEvent goal = Of(ArenaEventKind.Goal)[0];
            Assert.AreEqual(Team.Blue, goal.team);
            Assert.AreEqual(Blue1, goal.player);
            Assert.IsTrue(goal.assisted);
            Assert.AreEqual(Blue0, goal.partner);
            Assert.IsFalse(goal.ownGoal);
            Assert.IsTrue(goal.quick, "2 s after kickoff");
        }

        [Test]
        public void Goal_AfterTheOpponentTouchedLast_IsAnOwnGoal()
        {
            Touch(Orange0, false, 11f, 20f);
            ScoreInPlusZ(21f);

            ArenaEvent goal = Of(ArenaEventKind.Goal)[0];
            Assert.AreEqual(Team.Blue, goal.team, "the goal still counts for Blue");
            Assert.IsTrue(goal.ownGoal);
            Assert.AreEqual(Orange0, goal.player);
            Assert.IsFalse(goal.quick);
            Assert.AreEqual(1, tracker.Stats.ownGoals[1]);
        }

        [Test]
        public void Goal_SoonAfterAnInterception_IsACounterAttack()
        {
            Touch(Orange0, true, 0f, 20f);
            Touch(Blue0, false, 2f, 21f);   // interception
            ScoreInPlusZ(25f);

            ArenaEvent goal = Of(ArenaEventKind.Goal)[0];
            Assert.IsTrue(goal.counter);
            Assert.IsFalse(goal.assisted);
        }

        [Test]
        public void Goal_FromFarAway_IsLongRange()
        {
            Touch(Blue0, true, -1f, 20f);
            tracker.EvaluateShot(Blue0, new Vector3(0f, BallRadius, -1f), new Vector3(0f, 0f, 15f));   // 13 m out
            ScoreInPlusZ(21f);

            ArenaEvent goal = Of(ArenaEventKind.Goal)[0];
            Assert.IsTrue(goal.longRange);
            Assert.That(goal.distance, Is.EqualTo(13f).Within(1e-4f));
        }

        // ------------------------------------------------------------ journal

        TrainingJournal MakeJournal(TrainingJournal.RecordMode mode, int snapshotEvery = 25)
        {
            journalDir = Path.Combine(Application.temporaryCachePath, "journal-tests", Guid.NewGuid().ToString("N"));
            var go = new GameObject("Test Journal");
            var j = go.AddComponent<TrainingJournal>();
            j.recordToDisk = mode;
            j.directoryOverride = journalDir;
            j.snapshotEveryMatches = snapshotEvery;
            j.EnsureSession();
            j.Register(tracker);
            journal = j;
            return j;
        }

        static string[] ReadLines(string path)
        {
            using (var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
            using (var reader = new StreamReader(stream))
                return reader.ReadToEnd().Split(new[] { '\n' }, StringSplitOptions.RemoveEmptyEntries);
        }

        [Serializable]
        class MilestoneFileForTest { public MilestoneRecord[] milestones; }

        [Test]
        public void Milestones_UnlockOnce_InOrder_AndAreSaved()
        {
            TrainingJournal j = MakeJournal(TrainingJournal.RecordMode.Always);

            Touch(Blue0, true, 0f, 10f);
            Touch(Blue1, false, 6f, 11f);     // first pass
            Touch(Blue1, true, 6f, 11.5f);
            Touch(Blue0, false, 11f, 12.5f);  // second pass, also a one-two
            ScoreInPlusZ(13f);                // Blue 1 assisted goal, rewards +1 Blue and -1 Orange

            foreach (string id in new[] { "first_touch", "first_kick", "first_pass", "first_one_two", "first_goal", "first_assisted_goal", "first_quick_strike", "first_positive_reward" })
                Assert.IsTrue(j.IsUnlocked(id, Team.Blue), id + " Blue");
            Assert.IsTrue(j.IsUnlocked("first_penalty", Team.Orange));
            Assert.IsFalse(j.IsUnlocked("first_goal", Team.Orange));
            Assert.AreEqual(1, new List<MilestoneRecord>(j.Milestones).FindAll(r => r.key == "first_pass_Blue").Count, "unlocked once");

            for (int i = 0; i < j.Milestones.Count; i++) Assert.AreEqual(i + 1, j.Milestones[i].order);
            // display names are 1-based: players[0] is "Blue 1", players[1] is "Blue 2"
            MilestoneRecord goal = new List<MilestoneRecord>(j.Milestones).Find(r => r.key == "first_goal_Blue");
            StringAssert.Contains("Blue 1 scored", goal.detail);
            StringAssert.Contains("assisted by Blue 2", goal.detail);

            // files
            string[] lines = ReadLines(Path.Combine(j.SessionDirectory, "events.jsonl"));
            var saved = new List<MilestoneRecord>();
            foreach (string line in lines)
                if (line.Contains("\"type\":\"milestone\"")) saved.Add(JsonUtility.FromJson<MilestoneRecord>(line));
            Assert.AreEqual(j.Milestones.Count, saved.Count);
            Assert.AreEqual("first_goal_Blue", saved.Find(r => r.id == "first_goal").key);

            var file = JsonUtility.FromJson<MilestoneFileForTest>(File.ReadAllText(Path.Combine(j.SessionDirectory, "milestones.json")));
            Assert.AreEqual(j.Milestones.Count, file.milestones.Length);

            var header = JsonUtility.FromJson<SessionHeader>(File.ReadAllText(Path.Combine(j.SessionDirectory, "session.json")));
            Assert.AreEqual("practice", header.mode, "no trainer is connected in tests");
            Assert.AreEqual(MilestoneCatalog.All.Length, header.catalog.Length);
            Assert.AreEqual(SoccerAgent.ObservationSize, header.observationSize);
        }

        [Test]
        public void Matches_AreLogged_AndSummarized()
        {
            TrainingJournal j = MakeJournal(TrainingJournal.RecordMode.Always, snapshotEvery: 2);
            m.scoreLimit = 1;
            ScoreInPlusZ(12f);   // match 1: Blue wins 1-0
            m.BeginMatch(3);
            ScoreInPlusZ(30f);   // match 2: Blue wins 1-0

            Assert.AreEqual(2, j.Totals.matches);
            Assert.AreEqual(2, j.Totals.wins[0]);
            Assert.IsTrue(j.IsUnlocked("first_win", Team.Blue));
            Assert.IsTrue(j.IsUnlocked("first_clean_sheet_win", Team.Blue));
            Assert.IsFalse(j.IsUnlocked("first_win", Team.Orange));

            string[] lines = ReadLines(Path.Combine(j.SessionDirectory, "events.jsonl"));
            var matches = new List<MatchRecord>();
            SnapshotRecord snapshot = null;
            foreach (string line in lines)
            {
                if (line.Contains("\"type\":\"match\"")) matches.Add(JsonUtility.FromJson<MatchRecord>(line));
                if (line.Contains("\"type\":\"snapshot\"")) snapshot = JsonUtility.FromJson<SnapshotRecord>(line);
            }
            Assert.AreEqual(2, matches.Count);
            Assert.AreEqual("ScoreLimit", matches[0].reason);
            Assert.AreEqual("Blue", matches[0].winner);
            Assert.AreEqual(1, matches[0].stats.goals[0]);
            Assert.IsNotNull(snapshot, "a summary after every 2 matches");
            Assert.AreEqual(2, snapshot.windowMatches);
            Assert.AreEqual(1f, snapshot.goalsPerMatch[0]);
            Assert.AreEqual(1f, snapshot.winRate[0]);
            Assert.AreEqual(1f, snapshot.rewardPerAgentPerMatch[0], 1e-4f, "+1 per goal per agent");
        }

        [Test]
        public void TenthGoal_UnlocksTheVolumeMilestone_ExactlyThen()
        {
            TrainingJournal j = MakeJournal(TrainingJournal.RecordMode.Never);
            m.scoreLimit = 100;
            for (int i = 1; i <= 10; i++)
            {
                ScoreInPlusZ(10f + i);
                Assert.AreEqual(i >= 10, j.IsUnlocked("goals_10", null), "after goal " + i);
            }
        }

        [Test]
        public void PracticeSession_IsNotSaved_WhenRecordingTrainingOnly()
        {
            TrainingJournal j = MakeJournal(TrainingJournal.RecordMode.TrainingOnly);
            ScoreInPlusZ(12f);
            Assert.IsFalse(j.Recording);
            Assert.IsTrue(j.IsUnlocked("first_goal", Team.Blue), "milestones still show on screen");
            Assert.IsFalse(Directory.Exists(journalDir), "nothing written to disk");
        }
    }
}
