using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;

namespace FootballArena.Tests
{
    /// <summary>
    /// The goal guard (ScriptedFootballBrain.guard): off by default; on, the player who is not the attacker waits in front of its own goal
    /// and its team blocks shots. Blue defends -Z: its goal centre is (0, 0, -15).
    /// </summary>
    public class GoalGuardTests
    {
        static readonly Vector3 Ball = new Vector3(0f, 0f, -5f);
        static readonly Vector3 Spot = new Vector3(0f, 0f, -13f);          // 2 m in front of the goal, on the line to a ball straight ahead

        StubPlayer a, b, o1, o2;

        [SetUp]
        public void SetUp()
        {
            HumanoidPitch.Set(HumanoidPitch.DefaultLength, HumanoidPitch.DefaultWidth);
            a = new StubPlayer(Team.Blue, Vector3.zero, "a");                     // the attacker at Ball
            b = new StubPlayer(Team.Blue, new Vector3(6f, 0f, -9f), "b");
            o1 = new StubPlayer(Team.Orange, new Vector3(0f, 0f, -4f), "o1");     // nearest the ball: the opponents have it
            o2 = new StubPlayer(Team.Orange, new Vector3(3f, 0f, 8f), "o2");
        }

        List<IFootballPlayer> All() => new List<IFootballPlayer> { a, b, o1, o2 };

        static ScriptedFootballBrain Guarding(ScriptedFootballBrain.GuardMode mode = ScriptedFootballBrain.GuardMode.Theirs)
            => new ScriptedFootballBrain { guard = mode };

        static void AssertAt(Vector3 expected, Vector3 actual) => Assert.Less(Vector3.Distance(expected, actual), 0.01f, $"{actual}, not {expected}");

        /// <summary>Orange far from the ball: Blue has it.</summary>
        void WeHaveTheBall()
        {
            o1.Position = new Vector3(0f, 0f, 14f);
            o2.Position = new Vector3(3f, 0f, 14f);
        }

        [Test]
        public void Guard_IsOffByDefault()
        {
            var brain = new ScriptedFootballBrain();
            Assert.AreEqual(ScriptedFootballBrain.GuardMode.Off, brain.guard);
            Assert.IsNull(brain.guardTeam);
            Assert.IsFalse(brain.GuardOn(Team.Blue));
            Assert.IsFalse(brain.Guards(Team.Blue, Ball, true));
        }

        [Test]
        public void Theirs_SendsTheSecondPlayerInFrontOfTheGoal()
        {
            var brain = Guarding();
            brain.Think(Team.Blue, All(), Ball, Vector3.zero);
            Assert.AreSame(a, brain.AttackerOf(Team.Blue));
            AssertAt(Spot, brain.targets[b]);
            Assert.AreEqual(FootballRole.Defender, brain.RoleOf(b));
        }

        [Test]
        public void Theirs_DoesNothingWhenWeHaveTheBall()
        {
            WeHaveTheBall();
            var off = new ScriptedFootballBrain();
            off.Think(Team.Blue, All(), Ball, Vector3.zero);
            var brain = Guarding();
            brain.Think(Team.Blue, All(), Ball, Vector3.zero);
            AssertAt(off.targets[b], brain.targets[b]);
            Assert.AreEqual(off.RoleOf(b), brain.RoleOf(b));
            Assert.AreEqual(FootballRole.Supporter, brain.RoleOf(b));
        }

        [Test]
        public void Always_GuardsThenToo()
        {
            WeHaveTheBall();
            var brain = Guarding(ScriptedFootballBrain.GuardMode.Always);
            brain.Think(Team.Blue, All(), Ball, Vector3.zero);
            AssertAt(Spot, brain.targets[b]);
            Assert.AreEqual(FootballRole.Defender, brain.RoleOf(b));
        }

        [Test]
        public void NearAndFarBalls_AreLeftToTodaysRules()
        {
            var brain = Guarding();
            Assert.IsFalse(brain.Guards(Team.Blue, new Vector3(0f, 0f, -13f), true), "2 m out");
            Assert.IsFalse(brain.Guards(Team.Blue, new Vector3(0f, 0f, 9f), true), "24 m out");
            Assert.IsTrue(brain.Guards(Team.Blue, new Vector3(0f, 0f, -11.9f), true), "3.1 m out");
            Assert.IsTrue(brain.Guards(Team.Blue, new Vector3(0f, 0f, 6.9f), true), "21.9 m out");
        }

        [Test]
        public void OnlyTheNamedTeam()
        {
            var named = Guarding();
            named.guardTeam = Team.Orange;
            Assert.IsFalse(named.Guards(Team.Blue, Ball, true));
            Assert.IsTrue(named.Guards(Team.Orange, -Ball, true), "Orange's goal is at +Z");

            var off = new ScriptedFootballBrain();
            var random = new System.Random(7);
            Vector3 Anywhere() => new Vector3((float)random.NextDouble() * 18f - 9f, 0f, (float)random.NextDouble() * 28f - 14f);
            for (int i = 0; i < 200; i++)
            {
                Vector3 ball = Anywhere();
                Vector3 velocity = i % 2 == 0 ? Vector3.zero : new Vector3(0f, 0f, -6f);      // every other one moves toward Blue's goal
                foreach (StubPlayer p in new[] { a, b, o1, o2 }) p.Position = Anywhere();
                off.Think(Team.Blue, All(), ball, velocity);
                named.Think(Team.Blue, All(), ball, velocity);
                foreach (StubPlayer p in new[] { a, b })
                {
                    Assert.AreEqual(off.targets.TryGetValue(p, out Vector3 expected), named.targets.TryGetValue(p, out Vector3 actual), $"{i} {p.Name}");
                    Assert.AreEqual(expected, actual, $"{i} {p.Name}");
                    Assert.AreEqual(off.RoleOf(p), named.RoleOf(p), $"{i} {p.Name}");
                }
            }
            Assert.AreEqual(0, named.ShotBlocksAttempted);
        }

        [Test]
        public void RestartDistance_IsKept()
        {
            b.Position = new Vector3(6f, 0f, 0f);          // from (6, 0, -9) b would be nearer than a to the balls below, and so the attacker
            var near = new Vector3(0f, 0f, -9f);           // 6 m out: the spot is 4 m from the ball
            var nearer = new Vector3(0f, 0f, -11f);        // 4 m out: the spot would be 2 m from the ball

            var brain = Guarding();
            brain.Think(Team.Blue, All(), near, Vector3.zero, true);
            Assert.AreSame(a, brain.AttackerOf(Team.Blue));
            AssertAt(Spot, brain.targets[b]);

            Assert.IsTrue(brain.Guards(Team.Blue, nearer, true), "in open play");
            Assert.IsFalse(brain.Guards(Team.Blue, nearer, true, true), "at the other team's restart");
            foreach (ScriptedFootballBrain.GuardMode mode in new[] { ScriptedFootballBrain.GuardMode.Theirs, ScriptedFootballBrain.GuardMode.Always })
            {
                if (mode == ScriptedFootballBrain.GuardMode.Always) WeHaveTheBall();   // off, b then goes ahead of the ball: a guard would show
                var off = new ScriptedFootballBrain();
                off.Think(Team.Blue, All(), nearer, Vector3.zero, true);
                var on = Guarding(mode);
                on.Think(Team.Blue, All(), nearer, Vector3.zero, true);
                AssertAt(off.targets[b], on.targets[b]);
            }
        }

        [Test]
        public void ADownTeammate_LeavesTheOtherOnTheBall()
        {
            a.Down = true;
            var brain = Guarding();
            brain.Think(Team.Blue, All(), Ball, Vector3.zero);
            Assert.AreSame(b, brain.AttackerOf(Team.Blue));
            Assert.AreEqual(FootballRole.Attacker, brain.RoleOf(b));
            Assert.Greater(Vector3.Distance(Spot, brain.targets[b]), 1f, "not the guard spot");
        }

        [Test]
        public void Guard_AlsoBlocksShots()
        {
            b.Position = new Vector3(1f, 0f, -12f);                                 // can get onto the ball's path in time
            var velocity = new Vector3(0f, 0f, -6f);                                // at Blue's goal centre
            var brain = Guarding();
            Assert.IsFalse(brain.defendShots);
            Assert.IsTrue(brain.ChooseBlocker(Team.Blue, new List<IFootballPlayer> { a, b }, Ball, velocity, out IFootballPlayer blocker, out Vector3 point));
            Assert.AreSame(b, blocker);
            brain.Think(Team.Blue, All(), Ball, velocity);
            Assert.AreEqual(1, brain.ShotBlocksAttempted);
            AssertAt(point, brain.targets[blocker]);                                // the path comes before the guard spot
            Assert.Greater(Vector3.Distance(Spot, point), 1f);

            var other = Guarding();
            other.guardTeam = Team.Orange;
            other.Think(Team.Blue, All(), Ball, velocity);
            Assert.AreEqual(0, other.ShotBlocksAttempted);
        }
    }
}
