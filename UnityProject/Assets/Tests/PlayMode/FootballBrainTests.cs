using System;
using System.Collections;
using System.Collections.Generic;
using FootballArena.Motor;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    /// <summary>A body-free player: it records the brain's commands and moves only when a test places it.</summary>
    public class StubPlayer : IFootballPlayer
    {
        public Team Team { get; set; }
        public string Name { get; set; }
        public Vector3 Position { get; set; }
        public float Yaw { get; set; }
        public Vector3 Velocity { get; set; }
        public bool Busy { get; set; }
        public bool Passing { get; set; }
        public bool Down { get; set; }
        public bool KickPossible { get; set; }

        public float? SteeredTo;
        public string Last = "";
        public Vector3 KickTarget;
        public float KickSpeed;
        public bool KickWasPass;
        public int Kicks;

        public event Action<IFootballPlayer, KickOutcome> KickEnded;

        public StubPlayer(Team team, Vector3 at, string name = "stub") { Team = team; Position = at; Name = name; }

        public void Steer(float yawDegrees) => SteeredTo = yawDegrees;
        public void Walk() => Last = "Walk";
        public void Stand() => Last = "Stand";
        public bool CanKick(Vector3 ballPosition, Vector3 target, float ballSpeed) => KickPossible;
        public void Kick(Vector3 target, float ballSpeed, bool pass) { Last = "Kick"; KickTarget = target; KickSpeed = ballSpeed; KickWasPass = pass; Kicks++; }
        public void Place(Vector3 feet, float yawDegrees) { Position = new Vector3(feet.x, 0f, feet.z); Yaw = yawDegrees; Last = "Place"; }
        public void EndKick(KickOutcome outcome) => KickEnded?.Invoke(this, outcome);
    }

    /// <summary>The scripted football brain (roles, passes, shots, steering) and the humanoid match's rules, with stub players.</summary>
    public class FootballBrainTests
    {
        static float HeadingTo(Vector3 from, Vector3 to) => ScriptedFootballBrain.YawOf(to - from);

        // ---- the brain ----

        [TestCase(true, false, false, true)]
        [TestCase(false, false, false, false)]
        [TestCase(true, true, false, false)]
        [TestCase(true, false, true, false)]
        public void ShortPass_RequiresOpenLaneAndAvailableReceiver(bool enabled, bool blocked, bool busy, bool expected)
        {
            var brain = new ScriptedFootballBrain { shortPass = enabled };
            var passer = new StubPlayer(Team.Blue, Vector3.back * 2f) { KickPossible = true };
            var mate = new StubPlayer(Team.Blue, new Vector3(4f, 0f, 2f)) { Busy = busy };
            var all = new List<IFootballPlayer> { passer, mate };
            if (blocked) all.Add(new StubPlayer(Team.Orange, mate.Position * .5f));
            brain.Think(Team.Blue, all, Vector3.zero, Vector3.zero);
            Assert.AreEqual(expected, passer.KickWasPass);
            if (expected)
            {
                Assert.AreEqual(mate.Position, passer.KickTarget);
                Assert.AreEqual(1, passer.Kicks);
            }
        }

        [TestCase(false, 0f)]
        [TestCase(true, 1f)]
        public void Approach_DoesNotBypassKickGate(bool ready, float speed)
        {
            var brain = new ScriptedFootballBrain { shortPass = true, breakOrbit = true, stationarySeconds = 5f };
            var p = new StubPlayer(Team.Blue, Vector3.back * 2f) { KickPossible = ready };
            var mate = new StubPlayer(Team.Blue, new Vector3(4f, 0f, 2f));
            brain.Think(Team.Blue, new IFootballPlayer[] { p, mate }, Vector3.zero, Vector3.forward * speed);
            Assert.Zero(p.Kicks);
        }

        [UnityTest]
        public IEnumerator StalledTurn_HoldsExitThenReleasesOnAlignment()
        {
            var brain = new ScriptedFootballBrain { breakOrbit = true };
            var p = new StubPlayer(Team.Blue, Vector3.back * 2f) { Yaw = 110f };
            var all = new IFootballPlayer[] { p };
            var plan = new ScriptedFootballBrain.KickPlan { target = Vector3.forward * 10f, speed = 8f };
            for (int i = 0; i < 12; i++)
            {
                brain.Attack(p, plan, Vector3.zero, Vector3.zero, all);
                yield return new WaitForSeconds(.2f);
            }
            Assert.AreEqual("Widen turn", brain.decisions[p]);
            var exit = brain.targets[p];
            p.Yaw = 94f;
            brain.Attack(p, plan, Vector3.zero, Vector3.zero, all);
            Assert.AreEqual(exit, brain.targets[p]);
            p.Yaw = 0;
            p.KickPossible = true;
            brain.Attack(p, plan, Vector3.zero, Vector3.zero, all);
            Assert.AreEqual(1, p.Kicks);
        }

        [Test]
        public void Attacker_IsTheNearestToTheBall_AndKeepsTheRoleWithinAMetre()
        {
            var brain = new ScriptedFootballBrain();
            var a = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -3f));
            var b = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -6f));
            var all = new List<IFootballPlayer> { a, b };
            brain.Think(Team.Blue, all, Vector3.zero, Vector3.zero);
            Assert.AreSame(a, brain.AttackerOf(Team.Blue));
            Assert.AreEqual(FootballRole.Supporter, brain.RoleOf(b));
            b.Position = new Vector3(0f, 0f, -2.5f);                     // nearer, but by less than the margin
            brain.Think(Team.Blue, all, Vector3.zero, Vector3.zero);
            Assert.AreSame(a, brain.AttackerOf(Team.Blue));
            b.Position = new Vector3(0f, 0f, -1f);
            brain.Think(Team.Blue, all, Vector3.zero, Vector3.zero);
            Assert.AreSame(b, brain.AttackerOf(Team.Blue));
        }

        [Test]
        public void CommittedApproach_KeepsOneAim_WhileTheBallIsStill_AndEndsWhenItMoves()
        {
            var brain = new ScriptedFootballBrain { commitApproach = true };
            var p = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -4f)) { KickPossible = true };
            var all = new List<IFootballPlayer> { p };
            var ball = new Vector3(0f, 0f, 0f);
            var first = new ScriptedFootballBrain.KickPlan { target = new Vector3(-1.6f, 0f, HumanoidPitch.HalfLength), speed = 10f };
            var other = new ScriptedFootballBrain.KickPlan { target = new Vector3(1.6f, 0f, HumanoidPitch.HalfLength), speed = 10f };
            brain.Attack(p, first, ball, Vector3.zero, all);
            Assert.Less(Vector3.Distance(first.target, p.KickTarget), 0.01f, "the first plan is carried out");
            brain.Attack(p, other, ball, Vector3.zero, all);
            Assert.Less(Vector3.Distance(first.target, p.KickTarget), 0.01f, "a different plan on the next tick does not change the aim of a still ball");
            brain.Attack(p, other, new Vector3(0f, 0f, 1f), Vector3.zero, all);
            Assert.Less(Vector3.Distance(other.target, p.KickTarget), 0.01f, "the ball moved: the commitment ended and the new plan is used");
            Assert.AreEqual(2, brain.CommitsStarted);
        }

        [Test]
        public void CommittedApproach_IsOffByDefault_AndFollowsEveryNewPlan()
        {
            var brain = new ScriptedFootballBrain();
            var p = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -4f)) { KickPossible = true };
            var all = new List<IFootballPlayer> { p };
            var first = new ScriptedFootballBrain.KickPlan { target = new Vector3(-1.6f, 0f, HumanoidPitch.HalfLength), speed = 10f };
            var other = new ScriptedFootballBrain.KickPlan { target = new Vector3(1.6f, 0f, HumanoidPitch.HalfLength), speed = 10f };
            brain.Attack(p, first, Vector3.zero, Vector3.zero, all);
            brain.Attack(p, other, Vector3.zero, Vector3.zero, all);
            Assert.Less(Vector3.Distance(other.target, p.KickTarget), 0.01f);
            Assert.AreEqual(0, brain.CommitsStarted);
        }

        [Test]
        public void WallPassDrill_StartsAreDeterministic_KeepThePassDrillsStarts_AndPutOneBlockerOnTheLane()
        {
            var plain = ApproachDrillRunner.MakePassStarts(100, 3);
            var a = ApproachDrillRunner.MakePassStarts(100, 3, true);
            var b = ApproachDrillRunner.MakePassStarts(100, 3, true);
            Assert.AreEqual(plain.Count, a.Count);
            var brain = new ScriptedFootballBrain();
            for (int i = 0; i < a.Count; i++)
            {
                Assert.IsFalse(plain[i].hasBlocker, "the existing pass drill has no blocker");
                Assert.AreEqual(plain[i].ballX, a[i].ballX);
                Assert.AreEqual(plain[i].ballZ, a[i].ballZ);
                Assert.AreEqual(plain[i].attackerX, a[i].attackerX);
                Assert.AreEqual(plain[i].mateX, a[i].mateX);
                Assert.AreEqual(plain[i].mateZ, a[i].mateZ);
                Assert.AreEqual(a[i].blockerX, b[i].blockerX);
                Assert.AreEqual(a[i].blockerZ, b[i].blockerZ);
                Assert.IsTrue(a[i].hasBlocker);
                var ball = new Vector3(a[i].ballX, 0f, a[i].ballZ);
                var mate = new Vector3(a[i].mateX, 0f, a[i].mateZ);
                var blocker = new StubPlayer(Team.Orange, new Vector3(a[i].blockerX, 0f, a[i].blockerZ));
                Assert.Less(ScriptedFootballBrain.DistanceToSegment(blocker.Position, ball, mate), 0.01f, "the blocker is on the direct line");
                Assert.IsFalse(ScriptedFootballBrain.LaneClear(ball, mate, new[] { blocker }, brain.laneClearance), "so the direct pass lane is blocked");
                Assert.Greater(Vector3.Distance(blocker.Position, ball), 1.9f, "and not on the ball (the teammate is at least 4 m ahead)");
            }
        }

        [Test]
        public void WideApproach_IsOnByDefault_AndRefusesTheShortcutForAPlayerCloseToTheBallFacingAway()
        {
            // the ball is 2 m west of the player, which faces east (180 degrees off it); the aim is the goal, far upfield
            StubPlayer Player() => new StubPlayer(Team.Blue, new Vector3(2f, 0f, -2f)) { Yaw = 90f, KickPossible = false };
            var plan = new ScriptedFootballBrain.KickPlan { target = new Vector3(0f, 0f, HumanoidPitch.HalfLength), speed = 10f };
            var ball = new Vector3(0f, 0f, -2f);
            float toBall = 270f;

            var old = Player();
            new ScriptedFootballBrain { closeRadius = 0f, goRoundBack = 2f, goRoundSide = 2f }.Attack(old, plan, ball, Vector3.zero, new List<IFootballPlayer> { old });
            Assert.AreEqual(0f, Mathf.Abs(Mathf.DeltaAngle(old.SteeredTo.Value, toBall)), 5f, "the old approach sends the player straight at the ball");

            var wide = Player();
            var brain = new ScriptedFootballBrain();
            Assert.AreEqual(4.5f, brain.closeRadius, "on by default");
            brain.Attack(wide, plan, ball, Vector3.zero, new List<IFootballPlayer> { wide });
            Assert.Greater(Mathf.Abs(Mathf.DeltaAngle(wide.SteeredTo.Value, toBall)), 20f, "the wide approach goes round instead of spiralling at the ball");

            var far = new StubPlayer(Team.Blue, new Vector3(5f, 0f, -2f)) { Yaw = 90f };
            new ScriptedFootballBrain().Attack(far, plan, ball, Vector3.zero, new List<IFootballPlayer> { far });
            Assert.AreEqual(0f, Mathf.Abs(Mathf.DeltaAngle(far.SteeredTo.Value, toBall)), 5f, "outside the radius the shortcut is still used");
        }

        [Test]
        public void PassDrill_StartsAreDeterministic_PutTheBallOutOfShotRange_AndTheMateAhead()
        {
            var a = ApproachDrillRunner.MakePassStarts(100, 3);
            var b = ApproachDrillRunner.MakePassStarts(100, 3);
            var goal = new Vector3(0f, 0f, HumanoidPitch.HalfLength);
            var brain = new ScriptedFootballBrain();
            for (int i = 0; i < a.Count; i++)
            {
                Assert.AreEqual(a[i].mateX, b[i].mateX);
                Assert.IsTrue(a[i].hasMate);
                Assert.Greater(goal.z - a[i].ballZ, brain.shotRange, "the ball is outside the shot range, so the brain may pass");
                Assert.GreaterOrEqual(a[i].mateZ - a[i].ballZ, 3.99f, "the teammate is ahead of the ball");
                Assert.LessOrEqual(Mathf.Abs(a[i].mateX), 6.5f);
            }
        }

        [Test]
        public void ApproachDrill_StartsAreDeterministicPerSeed_InsideThePitch_AndSpreadOverZones()
        {
            var a = ApproachDrillRunner.MakeStarts(20, 1);
            var b = ApproachDrillRunner.MakeStarts(20, 1);
            var c = ApproachDrillRunner.MakeStarts(20, 2);
            Assert.AreEqual(100, a.Count);
            for (int i = 0; i < a.Count; i++)
            {
                Assert.AreEqual(a[i].ballX, b[i].ballX);
                Assert.AreEqual(a[i].yaw, b[i].yaw);
                Assert.LessOrEqual(Mathf.Abs(a[i].ballX), HumanoidPitch.HalfWidth - 2f);
                Assert.LessOrEqual(Mathf.Abs(a[i].ballZ), HumanoidPitch.HalfLength - 2f);
                Assert.LessOrEqual(Mathf.Abs(a[i].attackerX), 7f);
                Assert.LessOrEqual(Mathf.Abs(a[i].attackerZ), 11f * HumanoidPitch.HalfLength / 12f);
            }
            Assert.AreNotEqual(a[0].ballX, c[0].ballX, "another seed gives other starts");
            Assert.AreEqual(5, new HashSet<string>(a.ConvertAll(s => s.zone)).Count);
        }

        // ---- measured match failures (docs/MOTOR_SKILLS.md, "Why kicks miss in a match") ----

        static List<IFootballPlayer> Two(StubPlayer a, StubPlayer b, params StubPlayer[] others)
        {
            var l = new List<IFootballPlayer> { a, b };
            l.AddRange(others);
            return l;
        }

        [Test]
        public void MovingBall_IsNotKicked_ButAStillBallIs()
        {
            var brain = new ScriptedFootballBrain();
            var a = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -1f)) { KickPossible = true };
            var b = new StubPlayer(Team.Blue, new Vector3(4f, 0f, -9f));
            var all = Two(a, b);
            brain.Think(Team.Blue, all, Vector3.zero, new Vector3(0.6f, 0f, 0f));           // moving at 0.6 m/s: head for where it will be
            Assert.AreNotEqual("Kick", a.Last);
            brain.Think(Team.Blue, all, Vector3.zero, Vector3.zero);                         // at rest: kick
            Assert.AreEqual("Kick", a.Last);
        }

        [Test]
        public void ContestedBall_AnOpponentClearlyNearer_MakesTheAttackerHoldOff_UnlessDisabled()
        {
            var brain = new ScriptedFootballBrain();
            var a = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -2.2f)) { KickPossible = true };
            var b = new StubPlayer(Team.Blue, new Vector3(4f, 0f, -9f));
            var o = new StubPlayer(Team.Orange, new Vector3(0f, 0f, 1.2f));                  // 1.2 m from the ball, 1 m nearer than a
            var all = Two(a, b, o);
            brain.Think(Team.Blue, all, Vector3.zero, Vector3.zero);
            Assert.AreNotEqual("Kick", a.Last, "does not walk into the contest");
            Assert.AreEqual(0, a.Kicks);

            brain.yieldContestedBall = false;                                                // the old behaviour: go for it
            brain.Think(Team.Blue, all, Vector3.zero, Vector3.zero);
            Assert.AreEqual("Kick", a.Last);
        }

        [Test]
        public void ContestedBall_AnOpponentFartherAwayOrDown_DoesNotStopAKick()
        {
            var brain = new ScriptedFootballBrain();
            var a = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -1f)) { KickPossible = true };
            var b = new StubPlayer(Team.Blue, new Vector3(4f, 0f, -9f));
            var far = new StubPlayer(Team.Orange, new Vector3(0f, 0f, 3.5f));                // outside the contest radius
            brain.Think(Team.Blue, Two(a, b, far), Vector3.zero, Vector3.zero);
            Assert.AreEqual("Kick", a.Last);
            var near = new StubPlayer(Team.Orange, new Vector3(0f, 0f, 0.5f)) { Down = true };   // nearer but down
            a.Last = "";
            brain.Think(Team.Blue, Two(a, b, near), Vector3.zero, Vector3.zero);
            Assert.AreEqual("Kick", a.Last);
        }

        [Test]
        public void SupporterDefends_OnlyForTheTeamThatChoseIt()
        {
            var brain = new ScriptedFootballBrain();
            brain.SetSupporterDefends(Team.Blue, true);
            var a = new StubPlayer(Team.Blue, new Vector3(0f, 0f, 1f));
            var b = new StubPlayer(Team.Blue, new Vector3(3f, 0f, 6f));
            var x = new StubPlayer(Team.Orange, new Vector3(0f, 0f, 9f));
            var y = new StubPlayer(Team.Orange, new Vector3(-3f, 0f, 8f));
            var all = new List<IFootballPlayer> { a, b, x, y };
            // our team has the ball (the opponents are far): by default the second player supports, with the style it defends
            brain.Think(Team.Blue, all, new Vector3(0f, 0f, 2f), Vector3.zero);
            Assert.AreEqual(FootballRole.Defender, brain.RoleOf(b));
            Assert.IsFalse(brain.SupporterDefends(Team.Orange), "the style belongs to one team");
            brain.SetSupporterDefends(Team.Blue, false);
            Assert.IsFalse(brain.SupporterDefends(Team.Blue));
            brain.Think(Team.Blue, all, new Vector3(0f, 0f, 2f), Vector3.zero);
            Assert.AreEqual(FootballRole.Supporter, brain.RoleOf(b));
        }

        [Test]
        public void Attacker_KeepsTheRoleWhileKicking_AndADownPlayerIsNeverChosen()
        {
            var brain = new ScriptedFootballBrain();
            var a = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -3f));
            var b = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -6f));
            var all = new List<IFootballPlayer> { a, b };
            brain.Think(Team.Blue, all, Vector3.zero, Vector3.zero);
            a.Busy = true;
            b.Position = new Vector3(0f, 0f, -0.5f);
            brain.Think(Team.Blue, all, Vector3.zero, Vector3.zero);
            Assert.AreSame(a, brain.AttackerOf(Team.Blue));
            a.Busy = false;
            a.Down = true;
            brain.Think(Team.Blue, all, Vector3.zero, Vector3.zero);
            Assert.AreSame(b, brain.AttackerOf(Team.Blue));
        }

        [Test]
        public void TheOtherPlayer_DefendsGoalSide_WhenTheOpponentsAreNearerTheBall()
        {
            var brain = new ScriptedFootballBrain();
            var ball = new Vector3(2f, 0f, 0f);
            var attacker = new StubPlayer(Team.Blue, new Vector3(2f, 0f, -5f));
            var other = new StubPlayer(Team.Blue, new Vector3(-6f, 0f, 2f));
            var opponent = new StubPlayer(Team.Orange, new Vector3(2f, 0f, 1f));
            var all = new List<IFootballPlayer> { attacker, other, opponent };
            brain.Think(Team.Blue, all, ball, Vector3.zero);
            Assert.AreEqual(FootballRole.Defender, brain.RoleOf(other));
            Vector3 point = ScriptedFootballBrain.DefendPoint(ball, Team.Blue);
            Vector3 ownGoal = ScriptedFootballBrain.GoalOf(Team.Orange);
            Assert.Less(Vector3.Distance(point, ownGoal), Vector3.Distance(ball, ownGoal), "between the ball and its own goal");
            Assert.Less(ScriptedFootballBrain.DistanceToSegment(point, ownGoal, ball), 0.01f, "on the line from goal to ball");
            Assert.AreEqual(HeadingTo(other.Position, point), other.SteeredTo.Value, 0.5f);
            Assert.AreEqual("Walk", other.Last);

            opponent.Position = new Vector3(2f, 0f, 9f);                  // now Blue is nearer: support
            brain.Think(Team.Blue, all, ball, Vector3.zero);
            Assert.AreEqual(FootballRole.Supporter, brain.RoleOf(other));
        }

        [Test]
        public void LeadTarget_IsWhereTheTeammateWillBe_WhenTheBallArrives()
        {
            Vector3 still = ScriptedFootballBrain.LeadTarget(Vector3.zero, new Vector3(0f, 0f, 8f), Vector3.zero, out float speed);
            Assert.AreEqual(new Vector3(0f, 0f, 8f), still);
            Assert.AreEqual(ScriptedFootballBrain.PassSpeed(8f), speed, 1e-4f);

            Vector3 led = ScriptedFootballBrain.LeadTarget(Vector3.zero, new Vector3(0f, 0f, 8f), new Vector3(1.5f, 0f, 0f), out speed);
            float travel = Vector3.Distance(Vector3.zero, led) / (0.8f * speed);
            Assert.Greater(led.x, 1f, "led in the direction it walks");
            Assert.AreEqual(1.5f * travel, led.x, 0.1f, "by its speed times the ball's travel time");
            Assert.That(speed, Is.InRange(6f, 10f));
        }

        [Test]
        public void LaneClear_IsFalseWithAnOpponentWithinAMetreOfTheLine()
        {
            var near = new StubPlayer(Team.Orange, new Vector3(0.6f, 0f, 5f));
            var far = new StubPlayer(Team.Orange, new Vector3(1.6f, 0f, 5f));
            var beyond = new StubPlayer(Team.Orange, new Vector3(0f, 0f, 12f));
            Assert.IsFalse(ScriptedFootballBrain.LaneClear(Vector3.zero, new Vector3(0f, 0f, 10f), new[] { near }, 1f));
            Assert.IsTrue(ScriptedFootballBrain.LaneClear(Vector3.zero, new Vector3(0f, 0f, 10f), new[] { far, beyond }, 1f));
        }

        [Test]
        public void ChooseKick_Passes_ToAFreeTeammateAhead_ShootsWhenTheLaneIsBlocked_OrInRange()
        {
            var brain = new ScriptedFootballBrain();
            var mate = new StubPlayer(Team.Blue, new Vector3(3f, 0f, 2f));
            var ball = new Vector3(0f, 0f, -7f);                                   // 19 m from the goal Blue attacks
            var opponents = new List<IFootballPlayer> { new StubPlayer(Team.Orange, new Vector3(-6f, 0f, 6f)) };
            var plan = brain.ChooseKick(Team.Blue, mate, opponents, ball);
            Assert.IsTrue(plan.pass);
            Assert.That(plan.speed, Is.InRange(6f, 10f));

            opponents.Add(new StubPlayer(Team.Orange, new Vector3(1.5f, 0f, -2.5f)));   // on the pass line
            plan = brain.ChooseKick(Team.Blue, mate, opponents, ball);
            Assert.IsFalse(plan.pass);
            Assert.AreEqual(brain.shotSpeed, plan.speed);
            Assert.AreEqual(HumanoidPitch.HalfLength, plan.target.z, 1e-4f);

            plan = brain.ChooseKick(Team.Blue, mate, new List<IFootballPlayer>(), new Vector3(0f, 0f, 3f));   // 9 m out
            Assert.IsFalse(plan.pass, "within shooting range: shoot");
        }

        // ---- no shot from the own half (noShotOwnHalf) and the wall pass (wallPasses) ----
        // The default 30 x 20 pitch: half length 15, half width 10. Blue defends -Z, so its own half is z < 0.

        [Test]
        public void NoShotOwnHalf_IsOffByDefault()
        {
            var brain = new ScriptedFootballBrain();
            Assert.IsFalse(brain.noShotOwnHalf);
            Assert.IsFalse(brain.wallPasses);
            var plan = brain.ChooseKick(Team.Blue, null, new List<IFootballPlayer>(), new Vector3(0f, 0f, -8f));
            Assert.IsFalse(plan.carry);
            Assert.IsFalse(plan.wall);
            Assert.AreEqual(HumanoidPitch.HalfLength, plan.target.z, 1e-4f, "off: a shot from the own half, as before");
        }

        [Test]
        public void InOwnHalf_BlueDefendsMinusZ_OrangePlusZ_AndTheHalfLineIsNeither()
        {
            Assert.IsTrue(ScriptedFootballBrain.InOwnHalf(new Vector3(0f, 0f, -0.1f), Team.Blue));
            Assert.IsFalse(ScriptedFootballBrain.InOwnHalf(new Vector3(0f, 0f, 0.1f), Team.Blue));
            Assert.IsTrue(ScriptedFootballBrain.InOwnHalf(new Vector3(0f, 0f, 0.1f), Team.Orange));
            Assert.IsFalse(ScriptedFootballBrain.InOwnHalf(new Vector3(0f, 0f, -0.1f), Team.Orange));
            Assert.IsFalse(ScriptedFootballBrain.InOwnHalf(Vector3.zero, Team.Blue));
            Assert.IsFalse(ScriptedFootballBrain.InOwnHalf(Vector3.zero, Team.Orange));
        }

        [Test]
        public void NoShotOwnHalf_OwnHalfWithoutPass_Carries()
        {
            var brain = new ScriptedFootballBrain { noShotOwnHalf = true };
            var ball = new Vector3(0f, 0f, -8f);
            var plan = brain.ChooseKick(Team.Blue, null, new List<IFootballPlayer>(), ball);   // no teammate
            Assert.IsTrue(plan.carry);
            Assert.IsFalse(plan.pass);
            Assert.IsFalse(plan.wall);
            Assert.Greater(plan.target.z, ball.z, "upfield");
            Assert.Greater(Vector3.Distance(plan.target, ScriptedFootballBrain.GoalOf(Team.Blue)), 5f, "never at the goal");
            Assert.AreEqual(ScriptedFootballBrain.PassSpeed(4f), plan.speed, 1e-4f);
            Assert.AreEqual(1, brain.CarriesChosen);

            // a teammate whose lane is blocked (no wall passes): a carry too
            var mate = new StubPlayer(Team.Blue, new Vector3(3f, 0f, -2f));
            var opponents = new List<IFootballPlayer> { new StubPlayer(Team.Orange, new Vector3(1.5f, 0f, -5f)) };
            plan = brain.ChooseKick(Team.Blue, mate, opponents, ball);
            Assert.IsTrue(plan.carry);
            Assert.IsFalse(plan.pass);

            // a teammate who is not ahead of the ball: no pass
            var behind = new StubPlayer(Team.Blue, new Vector3(3f, 0f, -13f));
            plan = brain.ChooseKick(Team.Blue, behind, new List<IFootballPlayer>(), ball);
            Assert.IsTrue(plan.carry);
        }

        [Test]
        public void NoShotOwnHalf_OwnHalfWithoutPass_CarriesUpfieldForOrangeToo()
        {
            var brain = new ScriptedFootballBrain { noShotOwnHalf = true };
            var ball = new Vector3(0f, 0f, 8f);                                    // Orange defends +Z
            var plan = brain.ChooseKick(Team.Orange, null, new List<IFootballPlayer>(), ball);
            Assert.IsTrue(plan.carry);
            Assert.IsFalse(plan.pass);
            Assert.Less(plan.target.z, ball.z, "upfield for Orange is toward -Z");
            Assert.Greater(Vector3.Distance(plan.target, ScriptedFootballBrain.GoalOf(Team.Orange)), 5f);
        }

        [Test]
        public void NoShotOwnHalf_ClearLane_Passes()
        {
            var brain = new ScriptedFootballBrain { noShotOwnHalf = true };
            var mate = new StubPlayer(Team.Blue, new Vector3(3f, 0f, -2f));
            var opponents = new List<IFootballPlayer> { new StubPlayer(Team.Orange, new Vector3(-6f, 0f, 6f)) };
            var plan = brain.ChooseKick(Team.Blue, mate, opponents, new Vector3(0f, 0f, -8f));
            Assert.IsTrue(plan.pass);
            Assert.IsFalse(plan.wall);
            Assert.IsFalse(plan.carry);
            Assert.That(plan.speed, Is.InRange(6f, 10f));
            Assert.Less(Vector3.Distance(plan.target, mate.Position), 0.01f, "a still teammate: the pass goes to it");
            Assert.AreEqual(0, brain.CarriesChosen);
        }

        [Test]
        public void NoShotOwnHalf_OpponentHalf_StillShoots()
        {
            var brain = new ScriptedFootballBrain { noShotOwnHalf = true, wallPasses = true };
            var plan = brain.ChooseKick(Team.Blue, null, new List<IFootballPlayer>(), new Vector3(0f, 0f, 3f));   // 12 m out: within shotRange
            Assert.IsFalse(plan.pass);
            Assert.IsFalse(plan.carry);
            Assert.AreEqual(HumanoidPitch.HalfLength, plan.target.z, 1e-4f);
            Assert.AreEqual(brain.shotSpeed, plan.speed);
            // Orange, in the opponents' half too (z < 0 is Blue's half)
            plan = brain.ChooseKick(Team.Orange, null, new List<IFootballPlayer>(), new Vector3(0f, 0f, -3f));
            Assert.IsFalse(plan.carry);
            Assert.AreEqual(-HumanoidPitch.HalfLength, plan.target.z, 1e-4f);
        }

        [Test]
        public void WallPassTarget_ReflectsAcrossTheTouchLine()
        {
            var ball = new Vector3(0f, 0f, -8f);
            var target = new Vector3(4f, 0f, -3f);
            float w = HumanoidPitch.HalfWidth;
            Assert.IsTrue(ScriptedFootballBrain.WallPassTarget(ball, target, 1f, new IFootballPlayer[0], 1f, out Vector3 aim, out Vector3 bounce));
            Assert.AreEqual(2f * w - target.x, aim.x, 1e-3f, "the mirror image across x = W");
            Assert.AreEqual(target.z, aim.z, 1e-3f);
            Assert.AreEqual(w, bounce.x, 1e-3f, "the bounce is on the touch line");
            Vector3 toBounce = bounce - ball, back = target - bounce;
            Assert.Less(Vector3.Distance(Vector3.Cross(toBounce, aim - ball), Vector3.zero), 1e-2f, "the bounce is on the straight line from the ball to the mirror image");
            Assert.AreEqual(toBounce.z / toBounce.x, back.z / -back.x, 1e-3f, "equal angles at the board");

            Assert.IsTrue(ScriptedFootballBrain.WallPassTarget(ball, target, -1f, new IFootballPlayer[0], 1f, out aim, out bounce));
            Assert.AreEqual(-2f * w - target.x, aim.x, 1e-3f, "the other board");
            Assert.AreEqual(-w, bounce.x, 1e-3f);
        }

        [Test]
        public void WallPassTarget_RefusedWhenALegIsBlocked()
        {
            var ball = new Vector3(0f, 0f, -8f);
            var target = new Vector3(4f, 0f, -3f);                                  // bounce (10, -4.875); legs have slope 0.3125
            var onFirstLeg = new StubPlayer(Team.Orange, new Vector3(5f, 0f, -6.4375f));
            var onSecondLeg = new StubPlayer(Team.Orange, new Vector3(7f, 0f, -3.9375f));
            var beside = new StubPlayer(Team.Orange, new Vector3(-6f, 0f, 6f));
            Assert.IsFalse(ScriptedFootballBrain.WallPassTarget(ball, target, 1f, new[] { onFirstLeg }, 1f, out _, out _));
            Assert.IsFalse(ScriptedFootballBrain.WallPassTarget(ball, target, 1f, new[] { onSecondLeg }, 1f, out _, out _));
            Assert.IsTrue(ScriptedFootballBrain.WallPassTarget(ball, target, 1f, new[] { beside }, 1f, out _, out _));
        }

        [Test]
        public void WallPassTarget_RefusedInTheCornerCut()
        {
            var ball = new Vector3(0f, 0f, -13f);
            var target = new Vector3(4f, 0f, -14f);                                 // the bounce would be near z = -13.6, in the corner cut
            Assert.IsFalse(ScriptedFootballBrain.WallPassTarget(ball, target, 1f, new IFootballPlayer[0], 1f, out _, out _));
            // the same pass further from the goal line is fine
            Assert.IsTrue(ScriptedFootballBrain.WallPassTarget(new Vector3(0f, 0f, -8f), new Vector3(4f, 0f, -9f), 1f, new IFootballPlayer[0], 1f, out _, out _));
        }

        [Test]
        public void NoShotOwnHalf_DirectLaneBlocked_UsesTheWall()
        {
            var brain = new ScriptedFootballBrain { noShotOwnHalf = true, wallPasses = true };
            var ball = new Vector3(0f, 0f, -8f);
            var mate = new StubPlayer(Team.Blue, new Vector3(4f, 0f, -3f));
            var blocker = new StubPlayer(Team.Orange, new Vector3(2f, 0f, -5.5f));   // on the direct line, off both legs of the bounce
            var opponents = new List<IFootballPlayer> { blocker };
            Assert.IsFalse(ScriptedFootballBrain.LaneClear(ball, mate.Position, opponents, brain.laneClearance), "the direct lane is blocked");
            var plan = brain.ChooseKick(Team.Blue, mate, opponents, ball);
            Assert.IsTrue(plan.wall);
            Assert.IsTrue(plan.pass);
            Assert.IsFalse(plan.carry);
            Assert.AreEqual(2f * HumanoidPitch.HalfWidth - mate.Position.x, plan.target.x, 1e-3f, "aimed at the mirror image, the board returns it");
            Assert.AreEqual(mate.Position.z, plan.target.z, 1e-3f);
            Assert.That(plan.speed, Is.InRange(6f, 10f));
            Assert.AreEqual(1, brain.WallPassesChosen);

            // too long a path: no wall pass, a carry
            brain.wallPassMaxPath = 12f;
            plan = brain.ChooseKick(Team.Blue, mate, opponents, ball);
            Assert.IsFalse(plan.wall);
            Assert.IsTrue(plan.carry);

            // wall passes off: a carry as well
            brain.wallPassMaxPath = 18f;
            brain.wallPasses = false;
            Assert.IsTrue(brain.ChooseKick(Team.Blue, mate, opponents, ball).carry);
        }

        [Test]
        public void NoShotOwnHalf_WallPass_IsCountedWhenTheKickIsAsked()
        {
            var brain = new ScriptedFootballBrain();
            var p = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -11f)) { KickPossible = true };
            var ball = new Vector3(0f, 0f, -8f);
            var wall = new ScriptedFootballBrain.KickPlan { target = new Vector3(16f, 0f, -3f), speed = 10f, pass = true, wall = true };
            brain.Attack(p, wall, ball, Vector3.zero, new List<IFootballPlayer> { p });
            Assert.AreEqual(1, p.Kicks);
            Assert.AreEqual(1, brain.WallPassKicksAsked);
            var plain = new ScriptedFootballBrain.KickPlan { target = new Vector3(0f, 0f, -4f), speed = 6f, pass = false, carry = true };
            brain.Attack(p, plain, ball, Vector3.zero, new List<IFootballPlayer> { p });
            Assert.AreEqual(2, p.Kicks);
            Assert.AreEqual(1, brain.WallPassKicksAsked, "a carry is not a wall pass");
        }

        [Test]
        public void BestShotOffset_AimsAwayFromTheOpponentInGoal()
        {
            Vector3 goal = ScriptedFootballBrain.GoalOf(Team.Blue);
            var keeper = new StubPlayer(Team.Orange, goal + new Vector3(1f, 0f, -1f));
            Assert.AreEqual(0f, ScriptedFootballBrain.BestShotOffset(Vector3.zero, goal, new IFootballPlayer[0]));
            Assert.Less(ScriptedFootballBrain.BestShotOffset(Vector3.zero, goal, new[] { keeper }), 0f);
        }

        [Test]
        public void FlexKick_KicksTheWayThePlayerComes_TurnedTowardTheAim_OnlyIfCloseEnough()
        {
            var brain = new ScriptedFootballBrain();
            var ball = new Vector3(0f, 0f, -5f);                                    // 17 m out: any kick upfield helps
            var p = new StubPlayer(Team.Blue, new Vector3(2f, 0f, -8f));             // coming 34 degrees off the goal line
            var plan = brain.ChooseKick(Team.Blue, null, new List<IFootballPlayer>(), ball);
            Assert.IsTrue(brain.FlexKick(p, ball, plan, out Vector3 target));
            Vector3 way = ball - p.Position, kick = target - ball;
            Assert.LessOrEqual(Vector3.Angle(way, kick), brain.lineFlex + 0.01f, "within the kicker's reach of the way it comes");
            Assert.Less(Vector3.Angle(kick, plan.target - ball), Vector3.Angle(way, plan.target - ball), "turned toward the goal");

            var near = new Vector3(0f, 0f, 6f);                                     // 6 m out: only at the goal mouth
            var q = new StubPlayer(Team.Blue, new Vector3(5f, 0f, 7f));              // coming from the side, 101 degrees off
            Assert.IsFalse(brain.FlexKick(q, near, brain.ChooseKick(Team.Blue, null, new List<IFootballPlayer>(), near), out _));
        }

        [Test]
        public void Attacker_KicksWhenItCan_AndOnlyAStillBall()
        {
            var brain = new ScriptedFootballBrain();
            var a = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -3f)) { KickPossible = true };
            var all = new List<IFootballPlayer> { a };
            brain.Think(Team.Blue, all, Vector3.zero, new Vector3(0f, 0f, 3f));
            Assert.AreEqual(0, a.Kicks, "the ball is rolling");
            brain.Think(Team.Blue, all, Vector3.zero, Vector3.zero);
            Assert.AreEqual(1, a.Kicks);
        }

        [Test]
        public void Attacker_GoesRoundTheBall_WhenOnTheWrongSide()
        {
            var brain = new ScriptedFootballBrain();
            var a = new StubPlayer(Team.Blue, new Vector3(0.5f, 0f, 4.5f));    // between the ball and the goal it attacks (beyond turn-first range)
            brain.Think(Team.Blue, new List<IFootballPlayer> { a }, Vector3.zero, Vector3.zero);
            Assert.AreEqual("Walk", a.Last);
            float straight = HeadingTo(a.Position, Vector3.zero);
            Assert.Greater(Mathf.Abs(Mathf.DeltaAngle(straight, a.SteeredTo.Value)), 15f, "not straight through the ball");
        }

        [Test]
        public void ClampToField_KeepsPointsClearOfTheBoards_CornersIncluded()
        {
            float w = HumanoidPitch.HalfWidth, l = HumanoidPitch.HalfLength, c = ScriptedFootballBrain.BoardClearance;
            Assert.AreEqual(new Vector3(1f, 0f, 2f), ScriptedFootballBrain.ClampToField(new Vector3(1f, 0f, 2f)), "inside: unchanged");
            Assert.AreEqual(w - c, ScriptedFootballBrain.ClampToField(new Vector3(20f, 0f, 0f)).x, 1e-4f);
            Assert.AreEqual(-(l - c), ScriptedFootballBrain.ClampToField(new Vector3(0f, 0f, -30f)).z, 1e-4f);
            Vector3 corner = ScriptedFootballBrain.ClampToField(new Vector3(20f, 0f, 30f));
            float toCut = ((w - corner.x) + (l - corner.z) - ScriptedFootballBrain.CornerCut) / Mathf.Sqrt(2f);
            Assert.AreEqual(c, toCut, 1e-3f, "BoardClearance from the corner cut");
            Assert.AreEqual(c, ScriptedFootballBrain.BoardDistance(corner), 1e-3f);
            Assert.AreEqual(w, ScriptedFootballBrain.BoardDistance(Vector3.zero), 1e-4f, "the centre spot: the touch lines are nearest");
            Assert.AreEqual(-0.5f, ScriptedFootballBrain.BoardDistance(new Vector3(0f, 0f, l + 0.5f)), 1e-4f, "beyond a goal line: negative");
        }

        [Test]
        public void SteerOffBoards_SlidesAlongABoard_AndTurnsBackFromOneStraightAhead()
        {
            float w = HumanoidPitch.HalfWidth;
            Assert.AreEqual(45f, ScriptedFootballBrain.SteerOffBoards(Vector3.zero, 45f), 1e-3f, "mid-pitch: unchanged");
            float between = (ScriptedFootballBrain.BoardClearance + ScriptedFootballBrain.BoardSteer) * 0.5f;
            Vector3 nearTouchLine = new Vector3(w - between, 0f, 0f);
            Assert.AreEqual(0f, Mathf.DeltaAngle(0f, ScriptedFootballBrain.SteerOffBoards(nearTouchLine, 45f)), 1e-3f, "slides along it (+Z)");
            Vector3 byTouchLine = new Vector3(w - 0.5f, 0f, 0f);
            float yaw = Mathf.DeltaAngle(0f, ScriptedFootballBrain.SteerOffBoards(byTouchLine, 45f));
            Assert.Less(yaw, -10f, "within BoardClearance: turned back in (-X)");
            Assert.AreEqual(270f, ScriptedFootballBrain.SteerOffBoards(byTouchLine, 90f), 1e-3f, "straight at it: back in");
            Assert.AreEqual(270f, ScriptedFootballBrain.SteerOffBoards(byTouchLine, 270f), 1e-3f, "walking away: unchanged");
        }

        [Test]
        public void Avoid_TurnsAwayFromAPlayerAhead_AndStopsForOneRightInFront()
        {
            var brain = new ScriptedFootballBrain();
            var p = new StubPlayer(Team.Blue, Vector3.zero);
            var q = new StubPlayer(Team.Blue, new Vector3(0.3f, 0f, 1.2f));     // ahead, a little to the right
            var all = new List<IFootballPlayer> { p, q };
            float yaw = brain.Avoid(p, 0f, all, false, out bool blocked);
            Assert.IsFalse(blocked);
            Assert.AreEqual(-brain.avoidTurn, Mathf.DeltaAngle(0f, yaw), 0.01f, "turns left, away from it");
            q.Position = new Vector3(0f, 0f, 0.6f);
            brain.Avoid(p, 0f, all, false, out blocked);
            Assert.IsTrue(blocked);
            q.Position = new Vector3(0f, 0f, -1f);                              // behind: no matter
            Assert.AreEqual(0f, brain.Avoid(p, 0f, all, false, out blocked));
        }

        [Test]
        public void KeepAway_HoldsTheTeamOffTheBall_DuringTheOthersRestart()
        {
            var brain = new ScriptedFootballBrain();
            var a = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -1f)) { KickPossible = true };
            brain.Think(Team.Blue, new List<IFootballPlayer> { a }, Vector3.zero, Vector3.zero, keepAway: true);
            Assert.AreEqual(0, a.Kicks);
            Vector3 hold = brain.KeepAwayPoint(Vector3.zero, Team.Blue);
            Assert.AreEqual(brain.restartDistance, hold.magnitude, 1e-3f);
            Assert.Less(hold.z, 0f, "toward its own goal");
        }

        [Test]
        public void TrainedTurns_AtMostMaxTurn_OneTurnAtATime_ThenAPause()
        {
            var turns = new TrainedTurns(90f, 1f);
            Assert.AreEqual(90f, turns.Next(0f, 0f, 180f, 10f).Value, 1e-3f);
            Assert.IsNull(turns.Next(30f, 90f, 180f, 10.5f), "mid-turn: no new goal");
            Assert.IsNull(turns.Next(90f, 90f, 180f, 10.6f), "the turn just ended: pause");
            Assert.AreEqual(180f, turns.Next(90f, 90f, 180f, 11.7f).Value, 1e-3f);
            Assert.AreEqual(270f, turns.Next(0f, 0f, -120f, 20f).Value, 1e-3f, "the short way round, clamped");
            Assert.IsNull(turns.Next(270f, 270f, 0f, 30f, bodyYaw: 310f), "the body is still 40 degrees behind the command");
            Assert.AreEqual(0f, Mathf.Repeat(turns.Next(270f, 270f, 0f, 30f, bodyYaw: 280f).Value, 360f), 1e-3f, "caught up: the next turn");
        }

        [Test]
        public void SoftTouches_AreOffByDefault_TheTouchWindowIsWider_AndTheTargetIsAlongTheWayToTheBall()
        {
            Assert.IsFalse(HumanoidPlayer.TouchKicks);
            Assert.IsFalse(new ScriptedFootballBrain().touchApproach);
            Vector3 ball = Vector3.zero, target = new Vector3(0f, 0f, 10f);
            Vector3 hips = ball + Quaternion.Euler(0f, 50f, 0f) * Vector3.back * 2f;      // 50 degrees off the line, 2 m back
            float yaw = ScriptedFootballBrain.YawOf(ball - hips) + 55f;                   // 55 degrees off facing the ball
            Assert.IsFalse(HumanoidPlayer.CanKickFrom(hips, yaw, null, ball, target, true), "a kick needs the narrow window");
            Assert.IsTrue(HumanoidPlayer.CanKickFrom(hips, yaw, null, ball, target, true, touch: true), "a touch takes the wider one");
            var brain = new ScriptedFootballBrain { touchRadius = 2.5f, touchFlex = 45f };
            var p = new StubPlayer(Team.Blue, new Vector3(2f, 0f, 0f), "toucher") { Yaw = 270f };
            var plan = new ScriptedFootballBrain.KickPlan { target = target, speed = 10f };
            Assert.IsTrue(brain.TouchTarget(p, ball, plan, out Vector3 t));
            Vector3 dir = (t - ball).normalized;
            Assert.Less(Vector3.Angle(dir, Vector3.forward), 70f, "toward the aim");
            Assert.Less(Vector3.Angle(dir, Vector3.left), 46f, "no more than touchFlex away from the way to the ball");
            p.Position = new Vector3(4f, 0f, 0f);
            Assert.IsFalse(brain.TouchTarget(p, ball, plan, out _), "too far for a touch");
        }

        [Test]
        public void TurnPacing_DefaultsAreTheTrainedOnes_AndBigTurnPacingIsOff()
        {
            Assert.AreEqual(0.5f, HumanoidPlayer.PauseBetweenTurns);
            Assert.AreEqual(60f, HumanoidPlayer.TurnRate);
            Assert.AreEqual(90f, HumanoidPlayer.MaxTurn);
            Assert.AreEqual(30f, TrainedTurns.Settle);
            Assert.AreEqual(0f, HumanoidPlayer.BigTurnAngle, "off: every turn is paced the same");
            var turns = new TrainedTurns(90f, 1f);
            turns.settle = 60f;
            Assert.IsNotNull(turns.Next(270f, 270f, 0f, 30f, bodyYaw: 310f), "a looser body-lag allowance starts the turn");
        }

        [Test]
        public void CanKickFrom_TheKickSpot_OrAWalkInBehindTheBall_NotFromInFrontOrSideOn()
        {
            Vector3 ball = Vector3.zero, target = new Vector3(0f, 0f, 10f);
            Vector3 spot = ball - Vector3.forward;                 // no clip: the spot is 1 m behind (CanKickFrom's fallback)
            Assert.IsTrue(HumanoidPlayer.CanKickFrom(spot, 0f, null, ball, target, walkIn: false));
            Assert.IsFalse(HumanoidPlayer.CanKickFrom(spot, 90f, null, ball, target, walkIn: false), "facing away from the kick");
            Vector3 back3 = ball - Vector3.forward * 2f;
            Assert.IsFalse(HumanoidPlayer.CanKickFrom(back3, 0f, null, ball, target, walkIn: false), "a walk-in needs walkIn");
            Assert.IsTrue(HumanoidPlayer.CanKickFrom(back3, 0f, null, ball, target, walkIn: true));
            Vector3 angled = ball + Quaternion.Euler(0f, 25f, 0f) * Vector3.back * 1.8f;
            Assert.IsTrue(HumanoidPlayer.CanKickFrom(angled, ScriptedFootballBrain.YawOf(ball - angled), null, ball, target, true), "25 degrees off the line, facing the ball");
            Vector3 wide = ball + Quaternion.Euler(0f, 65f, 0f) * Vector3.back * 1.8f;
            Assert.IsFalse(HumanoidPlayer.CanKickFrom(wide, ScriptedFootballBrain.YawOf(ball - wide), null, ball, target, true), "65 degrees off the line");
            Assert.IsFalse(HumanoidPlayer.CanKickFrom(angled, ScriptedFootballBrain.YawOf(ball - angled) + 60f, null, ball, target, true), "not facing the ball");
            Vector3 side = ball + Vector3.right * 1.8f;
            Assert.IsFalse(HumanoidPlayer.CanKickFrom(side, 270f, null, ball, target, true), "side-on");
            Vector3 front = ball + Vector3.forward * 1.8f;
            Assert.IsFalse(HumanoidPlayer.CanKickFrom(front, 180f, null, ball, target, true), "in front of the ball");
            Vector3 tooFar = ball - Vector3.forward * 3f;
            Assert.IsFalse(HumanoidPlayer.CanKickFrom(tooFar, 0f, null, ball, target, true));
        }

        [Test]
        public void OnTarget_BetweenThePostsOnly_AndTowardTheRightGoal()
        {
            Assert.IsTrue(HumanoidMatch.OnTarget(new Vector3(0f, 0.1f, 2f), new Vector3(0.5f, 0f, HumanoidPitch.HalfLength), Team.Blue));
            Assert.IsFalse(HumanoidMatch.OnTarget(new Vector3(0f, 0.1f, 2f), new Vector3(4f, 0f, HumanoidPitch.HalfLength), Team.Blue), "wide");
            Assert.IsFalse(HumanoidMatch.OnTarget(new Vector3(0f, 0.1f, 2f), new Vector3(0f, 0f, -HumanoidPitch.HalfLength), Team.Blue), "the wrong way");
            Assert.IsTrue(HumanoidMatch.OnTarget(new Vector3(0f, 0.1f, 2f), new Vector3(0f, 0f, -HumanoidPitch.HalfLength), Team.Orange));
        }

        // ---- the humanoid pitch (30 x 20 m) and the goal frame ----

        [Test]
        public void HumanoidPitch_DefaultsTo30x20()
        {
            Assert.AreEqual(30f, HumanoidPitch.Length);
            Assert.AreEqual(20f, HumanoidPitch.Width);
            Assert.AreEqual(15f, HumanoidPitch.HalfLength);
            Assert.AreEqual(10f, HumanoidPitch.HalfWidth);
            Assert.AreEqual(PitchDimensions.GoalWidth, HumanoidPitch.GoalWidth, "goal sizes are the arena's");
            Assert.AreEqual(24f, PitchDimensions.Length, "the capsule game keeps its pitch");
            Assert.AreEqual(16f, PitchDimensions.Width);
        }

        [Test]
        public void HumanoidPitch_Set_ChangesTheHalves_AndTheBrainFollows()
        {
            try
            {
                HumanoidPitch.Set(24f, 16f);
                Assert.AreEqual(12f, HumanoidPitch.HalfLength);
                Assert.AreEqual(8f, HumanoidPitch.HalfWidth);
                Assert.AreEqual(12f, ScriptedFootballBrain.GoalOf(Team.Blue).z);
            }
            finally { HumanoidPitch.Set(HumanoidPitch.DefaultLength, HumanoidPitch.DefaultWidth); }
            Assert.AreEqual(15f, ScriptedFootballBrain.GoalOf(Team.Blue).z);
            Assert.AreEqual(-15f, ScriptedFootballBrain.GoalOf(Team.Orange).z);
        }

        [Test]
        public void ClampToField_And_BoardDistance_Use30x20()
        {
            float c = ScriptedFootballBrain.BoardClearance;
            Assert.AreEqual(10f - c, ScriptedFootballBrain.ClampToField(new Vector3(9.5f, 0f, 0f)).x, 1e-4f, "9.5 is inside the clearance of the 10 m touch line: pulled in to 8.8");
            Assert.AreEqual(15f - c, ScriptedFootballBrain.ClampToField(new Vector3(0f, 0f, 14.5f)).z, 1e-4f);
            Assert.AreEqual(10f, ScriptedFootballBrain.BoardDistance(Vector3.zero), 1e-4f, "the touch lines (10 m) are nearer than the goal lines (15 m)");
            Assert.AreEqual(1f, ScriptedFootballBrain.BoardDistance(new Vector3(0f, 0f, 14f)), 1e-4f);
            // (9, 14): 1 m from each line, but the corner cut (1.5 m) is nearer: (1 + 1 - 1.5) / sqrt 2
            Assert.AreEqual(0.5f / Mathf.Sqrt(2f), ScriptedFootballBrain.BoardDistance(new Vector3(9f, 0f, 14f)), 1e-4f);
            Assert.AreEqual(5f, ScriptedFootballBrain.SupportPoint(new Vector3(-3f, 0f, 0f), Team.Blue).x, 1e-4f, "the far side is half the half-width over");
        }

        [Test]
        public void IgnoreCollisions_LetsAPlayerThroughTheGoalFrame_ButNotTheBall()
        {
            var player = new GameObject("player body").AddComponent<CapsuleCollider>();
            var post = GameObject.CreatePrimitive(PrimitiveType.Cube).GetComponent<Collider>();
            var bar = GameObject.CreatePrimitive(PrimitiveType.Cube).GetComponent<Collider>();
            var ballCollider = GameObject.CreatePrimitive(PrimitiveType.Sphere).GetComponent<Collider>();
            try
            {
                Assert.IsFalse(Physics.GetIgnoreCollision(player, post), "before: they collide");
                HumanoidMatch.IgnoreCollisions(new Collider[] { player }, new List<Collider> { post, null, bar });
                Assert.IsTrue(Physics.GetIgnoreCollision(player, post));
                Assert.IsTrue(Physics.GetIgnoreCollision(player, bar));
                Assert.IsFalse(Physics.GetIgnoreCollision(ballCollider, post), "the ball still hits the post");
                Assert.IsFalse(Physics.GetIgnoreCollision(ballCollider, bar), "and the crossbar");
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(player.gameObject);
                UnityEngine.Object.DestroyImmediate(post.gameObject);
                UnityEngine.Object.DestroyImmediate(bar.gameObject);
                UnityEngine.Object.DestroyImmediate(ballCollider.gameObject);
            }
        }

        // ---- the match, with stub players ----

        GameObject ballGo, matchGo;
        HumanoidMatch match;
        StubPlayer blue1, blue2, orange1, orange2;

        [TearDown]
        public void TearDown()
        {
            if (matchGo != null) UnityEngine.Object.DestroyImmediate(matchGo);
            if (ballGo != null) UnityEngine.Object.DestroyImmediate(ballGo);
        }

        void MakeMatch(float seconds = 60f, float kickOff = 0.2f, float goalPause = 0.2f, float untouched = 15f)
        {
            ballGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            ballGo.transform.localScale = Vector3.one * 0.22f;
            var rb = ballGo.AddComponent<Rigidbody>();
            rb.useGravity = false;                                     // no ground in these tests
            var ball = ballGo.AddComponent<BallTouch>();
            matchGo = new GameObject("Match");
            match = matchGo.AddComponent<HumanoidMatch>();
            match.ball = ball;
            match.matchSeconds = seconds;
            match.kickOffDelay = kickOff;
            match.goalPause = goalPause;
            match.untouchedLimit = untouched;
            match.kickOffPass = false;                                 // the tests state their own kick-off (the default is on): the old centre-spot shot unless a test turns the pass on
            match.steadyActions = match.shotsInsideGoal = match.timedReceive = false;       // exact spots and the plain shot rules (MatchFlagTests covers both)
            blue1 = new StubPlayer(Team.Blue, Vector3.zero, "b1");
            blue2 = new StubPlayer(Team.Blue, Vector3.zero, "b2");
            orange1 = new StubPlayer(Team.Orange, Vector3.zero, "o1");
            orange2 = new StubPlayer(Team.Orange, Vector3.zero, "o2");
            match.UseRoster(new IFootballPlayer[] { blue1, blue2, orange1, orange2 });
        }

        static IEnumerator Seconds(float s)
        {
            float end = Time.fixedTime + s;
            while (Time.fixedTime < end) yield return new WaitForFixedUpdate();
        }

        void PutBall(Vector3 at)
        {
            match.ball.ResetTo(at);
        }

        [UnityTest]
        public IEnumerator KickOff_PlacesTeamsInTheirHalves_CountsDown_ThenPlays_AndTheClockRuns()
        {
            MakeMatch();
            yield return null;                                          // Start
            Assert.AreEqual(MatchPhase.KickOff, match.Phase);
            Assert.AreEqual(Team.Blue, match.RestartTeam);
            Assert.Less(blue1.Position.z, 0f); Assert.Less(blue2.Position.z, 0f);
            Assert.Greater(orange1.Position.z, 0f); Assert.Greater(orange2.Position.z, 0f);
            Assert.Less(blue1.Position.magnitude, orange1.Position.magnitude, "the kick-off team nearer the ball");
            Assert.GreaterOrEqual(orange1.Position.magnitude, HumanoidMatch.RestartDistance);
            Assert.AreEqual(60f, match.TimeRemaining, 1e-3f, "the clock waits for the kick-off");
            yield return Seconds(0.5f);
            Assert.AreEqual(MatchPhase.Playing, match.Phase);
            Assert.Less(match.TimeRemaining, 60f);
            Assert.AreEqual(0, orange1.Kicks + orange2.Kicks, "the other team keeps away until the kick-off is taken");
        }

        [UnityTest]
        public IEnumerator FullTime_EndsTheMatch_WithItsStatistics()
        {
            MakeMatch(seconds: 0.5f);
            HumanoidMatchStats finished = null;
            match.MatchFinished += s => finished = s;
            yield return Seconds(1.2f);
            Assert.AreEqual(MatchPhase.FullTime, match.Phase);
            Assert.IsNotNull(finished);
            Assert.AreEqual(0.5f, finished.seconds, 0.05f);
            Assert.AreEqual(4 * finished.seconds / 60f, finished.playerMinutes, 1e-4f);
        }

        [UnityTest]
        public IEnumerator Goal_Counts_Pauses_ThenTheConcedingTeamKicksOff()
        {
            MakeMatch();
            yield return Seconds(0.4f);
            PutBall(new Vector3(0f, 0.11f, HumanoidPitch.HalfLength + 0.5f));
            yield return new WaitForFixedUpdate();
            yield return new WaitForFixedUpdate();
            Assert.AreEqual(1, match.BlueScore);
            Assert.AreEqual(MatchPhase.Goal, match.Phase);
            Assert.AreEqual(Team.Blue, match.LastScorer);
            yield return Seconds(0.3f);
            Assert.AreEqual(MatchPhase.KickOff, match.Phase);
            Assert.AreEqual(Team.Orange, match.RestartTeam);
            Assert.Less(match.ball.transform.position.magnitude, 0.2f, "on the centre spot");
        }

        [UnityTest]
        public IEnumerator OutOfPlay_BallBackOneMetreInside_TheOtherTeamOfTheLastToucherRestarts()
        {
            MakeMatch();
            yield return Seconds(0.4f);
            match.ReportTouch(blue1);
            PutBall(new Vector3(HumanoidPitch.HalfWidth + 0.5f, 0.11f, 3f));
            yield return new WaitForFixedUpdate();
            yield return new WaitForFixedUpdate();
            Vector3 b = match.ball.transform.position;
            Assert.AreEqual(HumanoidPitch.HalfWidth - 1f, b.x, 1e-3f);
            Assert.AreEqual(3f, b.z, 1e-3f);
            Assert.AreEqual(Team.Orange, match.RestartTeam);
            Assert.AreEqual(1, match.Stats.outOfPlay);
            match.ReportTouch(orange1);
            Assert.IsNull(match.RestartTeam, "taken");
        }

        [UnityTest]
        public IEnumerator DropBall_AfterTheUntouchedLimit()
        {
            MakeMatch(untouched: 0.3f);
            yield return Seconds(0.3f);
            PutBall(new Vector3(4f, 0.11f, 4f));
            float giveUp = Time.fixedTime + 1f;
            while (match.Stats.dropBalls == 0 && Time.fixedTime < giveUp) yield return new WaitForFixedUpdate();
            Assert.AreEqual(1, match.Stats.dropBalls);
            Assert.IsNull(match.RestartTeam);
            Vector3 dropped = match.ball.transform.position;
            Assert.AreEqual(new Vector2(4f, 4f).magnitude - match.dropBallShift, new Vector2(dropped.x, dropped.z).magnitude, 1e-2f, "moved toward the centre spot");
            Assert.AreEqual(dropped.x, dropped.z, 1e-3f, "along the line to the centre");
        }

        [UnityTest]
        public IEnumerator Statistics_KicksPassesCompletedAndShotsOnTarget()
        {
            MakeMatch();
            yield return Seconds(0.4f);
            blue1.Busy = blue1.Passing = true;
            match.ReportTouch(blue1);
            blue1.Busy = blue1.Passing = false;
            match.ReportTouch(blue2);
            blue1.EndKick(new KickOutcome { touched = true, score = 0.8f, pass = true });
            orange1.EndKick(new KickOutcome { touched = true, score = 0.6f, pass = false, ballPosition = new Vector3(0f, 0.1f, 0f), ballVelocity = new Vector3(0f, 0f, -12f) });
            orange2.EndKick(new KickOutcome { touched = false });
            HumanoidMatchStats s = match.Stats;
            Assert.AreEqual(3, s.kicks);
            Assert.AreEqual(2, s.kicksTouched);
            Assert.AreEqual(1, s.kicksMissed);
            Assert.AreEqual(1.4f, s.kickScoreSum, 1e-4f);
            Assert.AreEqual(1, s.passes);
            Assert.AreEqual(1, s.passesCompleted);
            Assert.AreEqual(2, s.shots);
            Assert.AreEqual(1, s.shotsOnTarget);
            Assert.AreEqual(2, s.touches);
        }

        // ---- the kick-off pass (HumanoidMatch.kickOffPass) ----

        [Test]
        public void KickOffPass_IsOnByDefault()
        {
            var go = new GameObject("DefaultMatch");
            try { Assert.IsTrue(go.AddComponent<HumanoidMatch>().kickOffPass); }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }

        [UnityTest]
        public IEnumerator KickOffPass_Off_KeepsTheCentreSpotShot()
        {
            MakeMatch();
            match.kickOffPass = false;
            yield return null;                                          // Start: the old kick-off placement
            Assert.AreEqual(-2.5f, blue1.Position.z, 1e-3f, "the kicker where it always stood");
            Assert.AreEqual(0, match.Stats.kickOffs);
        }

        [UnityTest]
        public IEnumerator KickOffPass_PlacesKickerFacingOwnHalf_ReceiverInOwnHalf()
        {
            MakeMatch();
            match.kickOffPass = true;
            match.kickOffSide = false;                                  // the straight kick-off; the side receiver (the default) has its own tests
            yield return null;
            match.KickOff(Team.Blue);
            Assert.Less(blue2.Position.z, 0f, "the receiver in its own half");
            Assert.AreEqual(0f, blue2.Position.x, 1e-3f);
            Assert.AreEqual(-HumanoidMatch.KickOffReceiverDistance, blue2.Position.z, 1e-3f);
            Assert.Greater(blue1.Position.z, 0f, "the kicker beyond the ball, just inside the opponents' half");
            Assert.Less(Mathf.Abs(Mathf.DeltaAngle(blue1.Yaw, 180f)), 45f, "facing its own half, its back to the goal it attacks");
            Assert.GreaterOrEqual(orange1.Position.magnitude, HumanoidMatch.RestartDistance);
            Assert.GreaterOrEqual(orange2.Position.magnitude, HumanoidMatch.RestartDistance);
            Assert.GreaterOrEqual(Vector3.Distance(orange1.Position, blue1.Position), 2f);
            Assert.GreaterOrEqual(match.Stats.kickOffs, 1);

            match.KickOff(Team.Orange);                                 // mirrored
            Assert.Greater(orange2.Position.z, 0f);
            Assert.AreEqual(0f, orange2.Position.x, 1e-3f);
            Assert.Less(orange1.Position.z, 0f);
            Assert.Less(Mathf.Abs(Mathf.DeltaAngle(orange1.Yaw, 0f)), 45f);
            Assert.GreaterOrEqual(blue1.Position.magnitude, HumanoidMatch.RestartDistance);
            Assert.GreaterOrEqual(blue2.Position.magnitude, HumanoidMatch.RestartDistance);
            Assert.GreaterOrEqual(Vector3.Distance(blue1.Position, orange1.Position), 2f);
        }

        [Test]
        public void KickOffKickerSpot_IsInsideTheWalkInWindow()
        {
            var stub = new StubPlayer(Team.Blue, Vector3.zero);
            Vector3 receiver = new Vector3(0f, 0f, -HumanoidMatch.KickOffReceiverDistance);
            Vector3 hips = HumanoidMatch.KickOffKickerSpot(stub, Vector3.zero, receiver, out float yaw);
            // the stub has no kick clip: the fallback kick spot is 0.6 m behind the ball, the kicker KickOffRunUp (1 m) beyond it
            Assert.AreEqual(0f, hips.x, 1e-4f);
            Assert.AreEqual(0.6f + HumanoidMatch.KickOffRunUp, hips.z, 1e-4f);
            Assert.AreEqual(0f, Mathf.DeltaAngle(yaw, 180f), 1e-2f, "facing the ball");
            Assert.IsTrue(HumanoidPlayer.CanKickFrom(hips, yaw, null, Vector3.zero, receiver, true), "inside the walk-in window");

            Vector3 orangeHips = HumanoidMatch.KickOffKickerSpot(stub, Vector3.zero, -receiver, out float orangeYaw);
            Assert.AreEqual(-(0.6f + HumanoidMatch.KickOffRunUp), orangeHips.z, 1e-4f);
            Assert.AreEqual(0f, Mathf.DeltaAngle(orangeYaw, 0f), 1e-2f);
        }

        [Test]
        public void ThinkKickOff_PassesToTeammate_NeverShoots()
        {
            var brain = new ScriptedFootballBrain();
            var kicker = new StubPlayer(Team.Blue, new Vector3(0f, 0f, 1.6f), "kicker") { KickPossible = true };
            var receiver = new StubPlayer(Team.Blue, new Vector3(0f, 0f, -7f), "receiver");
            var o1 = new StubPlayer(Team.Orange, new Vector3(0f, 0f, 4.5f));
            var o2 = new StubPlayer(Team.Orange, new Vector3(-4f, 0f, 8f));
            var all = new List<IFootballPlayer> { kicker, receiver, o1, o2 };
            brain.ThinkKickOff(Team.Blue, all, Vector3.zero, Vector3.zero);
            Assert.AreEqual(1, kicker.Kicks);
            Assert.IsTrue(kicker.KickWasPass);
            Assert.Less(Vector3.Distance(kicker.KickTarget, receiver.Position), 0.01f, "at the teammate");
            Assert.Greater(Vector3.Distance(kicker.KickTarget, ScriptedFootballBrain.GoalOf(Team.Blue)), 10f, "not at the goal");
            Assert.AreEqual("Stand", receiver.Last);
            Assert.AreEqual(0f, Mathf.DeltaAngle(receiver.SteeredTo.Value, 0f), 1e-2f, "the receiver faces the ball");
            Assert.AreEqual(1, brain.KickOffPassesAsked);
            Assert.AreSame(kicker, brain.LastKickOffKicker);
            Assert.AreSame(kicker, brain.AttackerOf(Team.Blue));
            Assert.AreEqual(0, o1.Kicks + o2.Kicks, "only the kick-off team is commanded");

            kicker.KickPossible = false;                                // cannot kick yet: walk toward the ball
            brain.ThinkKickOff(Team.Blue, all, Vector3.zero, Vector3.zero);
            Assert.AreEqual(1, kicker.Kicks);
            Assert.AreEqual("Walk", kicker.Last);
            Assert.AreEqual(0f, Mathf.DeltaAngle(kicker.SteeredTo.Value, 180f), 1e-2f);
            Assert.AreEqual(1, brain.KickOffPassesAsked);
        }

        [UnityTest]
        public IEnumerator KickOffMode_EndsAfterTheFirstTouch()
        {
            MakeMatch();
            match.kickOffPass = true;
            blue1.KickPossible = true;
            yield return Seconds(0.6f);                                 // the whistle at 0.2 s, then the kick-off think
            Assert.AreEqual(MatchPhase.Playing, match.Phase);
            int asked = match.Brain.KickOffPassesAsked;
            Assert.Greater(asked, 0, "the kick-off team plays the kick-off pass");
            Assert.AreEqual(1, match.Stats.kickOffPasses);
            match.ReportTouch(blue1);                                   // the kick touches the ball
            asked = match.Brain.KickOffPassesAsked;
            yield return Seconds(0.6f);
            Assert.AreEqual(asked, match.Brain.KickOffPassesAsked, "after the first touch the normal think runs");
            match.ReportTouch(blue2);                                   // the teammate takes it
            Assert.AreEqual(1, match.Stats.kickOffPassesCompleted);
            Assert.AreEqual(1, match.Stats.kickOffs);
        }

        [UnityTest]
        public IEnumerator KickOffMode_EndsAfterTheWindow_AndThenTheTeamShoots()
        {
            MakeMatch();
            match.kickOffPass = true;
            match.kickOffPassWindow = 0.5f;
            blue1.KickPossible = true;
            yield return Seconds(0.45f);
            Assert.Greater(match.Brain.KickOffPassesAsked, 0);
            Assert.IsTrue(blue1.KickWasPass);
            yield return Seconds(0.9f);                                 // well past the window (the whistle at 0.2 s, plus 0.5 s)
            int asked = match.Brain.KickOffPassesAsked;
            yield return Seconds(0.6f);
            Assert.AreEqual(asked, match.Brain.KickOffPassesAsked, "no more kick-off passes after the window");
            Assert.IsFalse(blue1.KickWasPass, "the normal think shoots from here");
        }

        // ---- the side receiver (HumanoidMatch.kickOffSide) and the own-goal counters ----

        [Test]
        public void KickOffSide_IsOnByDefault()
        {
            var go = new GameObject("DefaultMatch");
            try { Assert.IsTrue(go.AddComponent<HumanoidMatch>().kickOffSide); }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }

        [UnityTest]
        public IEnumerator KickOffSide_Off_KeepsTheReceiverOnTheCentreLine()
        {
            MakeMatch();
            match.kickOffPass = true;
            match.kickOffSide = false;
            yield return null;
            foreach (Team team in new[] { Team.Blue, Team.Orange, Team.Blue })
            {
                match.KickOff(team);
                StubPlayer receiver = team == Team.Blue ? blue2 : orange2;
                float side = team == Team.Blue ? -1f : 1f;
                Assert.AreEqual(0f, receiver.Position.x, 1e-3f);
                Assert.AreEqual(side * HumanoidMatch.KickOffReceiverDistance, receiver.Position.z, 1e-3f);
                Assert.AreEqual(0f, Mathf.DeltaAngle(receiver.Yaw, HeadingTo(receiver.Position, Vector3.zero)), 1e-2f, "facing the ball");
                Assert.IsNull(match.KickOffAim);
            }
        }

        [UnityTest]
        public IEnumerator KickOffSide_PutsTheReceiverAtTheSide_Alternating_ForBothTeams()
        {
            MakeMatch();
            match.kickOffPass = match.kickOffSide = true;
            yield return null;                                          // Start: the first kick-off (Blue), side +1
            Assert.AreEqual(HumanoidMatch.KickOffSideX, blue2.Position.x, 1e-3f);
            float x = 1f;
            foreach (Team team in new[] { Team.Blue, Team.Blue, Team.Orange, Team.Orange })
            {
                x = -x;
                match.KickOff(team);
                StubPlayer kicker = team == Team.Blue ? blue1 : orange1, receiver = team == Team.Blue ? blue2 : orange2;
                float side = team == Team.Blue ? -1f : 1f, upField = team == Team.Blue ? 0f : 180f;
                Assert.AreEqual(x * HumanoidMatch.KickOffSideX, receiver.Position.x, 1e-3f);
                Assert.AreEqual(side * HumanoidMatch.KickOffSideZ, receiver.Position.z, 1e-3f);
                Assert.AreEqual(0f, Mathf.DeltaAngle(receiver.Yaw, upField), 1e-2f, "facing up-field");
                Vector3 aim = match.KickOffAim.Value;
                Assert.AreEqual(receiver.Position.x, aim.x, 1e-3f);
                Assert.AreEqual(side * HumanoidMatch.KickOffAimZ, aim.z, 1e-3f);
                Assert.AreEqual(1.5f, Vector3.Distance(aim, receiver.Position), 1e-3f, "in front of the receiver");
                Assert.Less(Vector3.Distance(aim, ScriptedFootballBrain.GoalOf(team)), Vector3.Distance(receiver.Position, ScriptedFootballBrain.GoalOf(team)), "toward the goal the team attacks");
                Assert.Less(Vector3.Dot(kicker.Position, aim), 0f, "the kicker beyond the ball from the aim");
                Assert.IsTrue(HumanoidPlayer.CanKickFrom(kicker.Position, kicker.Yaw, null, Vector3.zero, aim, true), "inside the walk-in window");
                StubPlayer other1 = team == Team.Blue ? orange1 : blue1, other2 = team == Team.Blue ? orange2 : blue2;
                Assert.GreaterOrEqual(other1.Position.magnitude, HumanoidMatch.RestartDistance);
                Assert.GreaterOrEqual(other2.Position.magnitude, HumanoidMatch.RestartDistance);
                Assert.GreaterOrEqual(Vector3.Distance(other1.Position, kicker.Position), 2f);
            }
        }

        [UnityTest]
        public IEnumerator KickOffSide_PassesToTheAim_TheReceiverHoldsUntilThePassIsStruck()
        {
            MakeMatch();
            match.kickOffPass = match.kickOffSide = true;
            blue1.KickPossible = true;
            yield return Seconds(0.3f);                                 // the whistle at 0.2 s, then the kick-off think
            Vector3 aim = match.KickOffAim.Value;
            Assert.Greater(blue1.Kicks, 0);
            Assert.IsTrue(blue1.KickWasPass);
            Assert.Less(Vector3.Distance(blue1.KickTarget, aim), 0.01f, "at the aim, not at the receiver");
            Assert.AreEqual("Stand", blue2.Last, "holding");
            Assert.AreEqual(0f, Mathf.DeltaAngle(blue2.SteeredTo.Value, 0f), 1e-2f, "open up-field");
            blue1.Busy = true;                                          // the kick is started, the ball not yet struck
            yield return Seconds(0.3f);
            Assert.AreEqual("Stand", blue2.Last, "still holding");
        }

        [UnityTest]
        public IEnumerator KickOffSide_AimNeverHeadsIntoTheOwnGoal_EvenTwentyDegreesOff()
        {
            MakeMatch();
            match.kickOffPass = match.kickOffSide = true;
            yield return null;
            var sides = new HashSet<string>();
            foreach (Team team in new[] { Team.Blue, Team.Blue, Team.Orange, Team.Orange })
            {
                match.KickOff(team);
                Vector3 aim = match.KickOffAim.Value;
                sides.Add(team + " " + Mathf.Sign(aim.x));
                for (int error = -20; error <= 20; error++)
                    Assert.IsFalse(ScriptedFootballBrain.HeadsIntoGoal(Vector3.zero, Quaternion.Euler(0f, error, 0f) * aim, ScriptedFootballBrain.GoalOf(team.Other()).z), $"{team} {aim} {error} degrees");
            }
            Assert.AreEqual(4, sides.Count, "both teams, both sides");
        }

        [UnityTest]
        public IEnumerator KickOffSide_ReceivePhase_StartsAtTheKick_AndEndsAtATouchOrInTime()
        {
            MakeMatch();
            match.kickOffPass = match.kickOffSide = true;
            blue1.KickPossible = true;
            foreach (string end in new[] { "receiver", "opponent", "time" })
            {
                match.KickOff(Team.Blue);
                yield return Seconds(0.45f);
                Assert.IsNull(match.KickOffReceiver, "not before the kick");
                Vector3 aim = match.KickOffAim.Value;
                match.ReportTouch(blue1);                               // the kick touches the ball ...
                match.ball.Rb.linearVelocity = aim.normalized * 7f;     // ... and sends it to the aim
                Assert.AreSame(blue2, match.KickOffReceiver);
                blue2.Last = "";
                yield return Seconds(0.25f);
                Assert.AreEqual("Walk", blue2.Last, "to meet the ball");
                Assert.AreSame(blue2, match.Brain.AttackerOf(Team.Blue));
                Vector3 meet = ScriptedFootballBrain.ReceivePoint(blue2.Position, ScriptedFootballBrain.Flat(match.ball.Position), ScriptedFootballBrain.Flat(match.ball.Rb.linearVelocity));
                Assert.Less(Mathf.Abs(Mathf.DeltaAngle(blue2.SteeredTo.Value, HeadingTo(blue2.Position, meet))), 25f, "toward the ball's path");
                match.ball.ResetTo(match.ball.Position);
                if (end == "receiver") match.ReportTouch(blue2);
                else if (end == "opponent") match.ReportTouch(orange1);
                else
                {
                    yield return Seconds(HumanoidMatch.KickOffReceiveTime - 0.5f);
                    Assert.IsNotNull(match.KickOffReceiver, "still inside the time");
                    yield return Seconds(0.5f);
                }
                Assert.IsNull(match.KickOffReceiver, end);
            }
            match.kickOffSide = false;                                  // without the side receiver: no receive phase
            match.KickOff(Team.Blue);
            yield return Seconds(0.45f);
            match.ReportTouch(blue1);
            Assert.IsNull(match.KickOffReceiver);
        }

        [UnityTest]
        public IEnumerator OwnGoals_AndKickOffOwnGoals_AreCounted()
        {
            MakeMatch(seconds: 600f);
            IEnumerator Goal(float z, params StubPlayer[] touches)
            {
                while (match.Phase != MatchPhase.Playing) yield return new WaitForFixedUpdate();
                foreach (StubPlayer p in touches) match.ReportTouch(p);
                PutBall(new Vector3(0f, 0.11f, z));
                yield return new WaitForFixedUpdate();
                yield return new WaitForFixedUpdate();
            }
            float blueGoal = -HumanoidPitch.HalfLength - 0.5f, orangeGoal = -blueGoal;
            yield return null;
            yield return Goal(blueGoal, blue1);                         // Blue kicked off and put it in its own goal
            Assert.AreEqual(1, match.Stats.ownGoals);
            Assert.AreEqual(1, match.Stats.kickOffOwnGoals);
            yield return Goal(blueGoal, orange1, blue1);                // Blue kicks off again; Orange has touched it
            Assert.AreEqual(2, match.Stats.ownGoals);
            Assert.AreEqual(1, match.Stats.kickOffOwnGoals);
            yield return Goal(blueGoal, blue1, orange1);                // an ordinary goal by Orange
            Assert.AreEqual(2, match.Stats.ownGoals);
            Assert.AreEqual(1, match.Stats.kickOffOwnGoals);
            yield return Goal(orangeGoal, orange1);                     // Blue kicks off; Orange (not the kick-off team) scores on itself
            Assert.AreEqual(3, match.Stats.ownGoals);
            Assert.AreEqual(1, match.Stats.kickOffOwnGoals);
        }

        // ---- defending shots (ScriptedFootballBrain.defendShots) ----

        static readonly Vector3 ShotBall = new Vector3(0f, 0f, -5f);               // Blue defends -Z: a ball 10 m from its goal line (z = -15)

        static List<IFootballPlayer> Mine(params StubPlayer[] players) => new List<IFootballPlayer>(players);

        [Test]
        public void DefendShots_IsOffByDefault()
        {
            var brain = new ScriptedFootballBrain();
            Assert.IsFalse(brain.defendShots);
            var a = new StubPlayer(Team.Blue, new Vector3(5f, 0f, -4f));
            var b = new StubPlayer(Team.Blue, new Vector3(1f, 0f, -12f));
            var all = Two(a, b, new StubPlayer(Team.Orange, new Vector3(0f, 0f, 5f)), new StubPlayer(Team.Orange, new Vector3(-4f, 0f, 8f)));
            brain.Think(Team.Blue, all, ShotBall, new Vector3(0f, 0f, -6f));
            Assert.AreEqual(0, brain.ShotBlocksAttempted, "a shot is not answered with the flag off");
        }

        [Test]
        public void HeadsIntoGoal_BetweenThePostsOnly()
        {
            Assert.IsTrue(ScriptedFootballBrain.HeadsIntoGoal(ShotBall, new Vector3(0f, 0f, -6f), -HumanoidPitch.HalfLength));
            Assert.IsFalse(ScriptedFootballBrain.HeadsIntoGoal(ShotBall, new Vector3(3f, 0f, -6f), -HumanoidPitch.HalfLength), "wide: crosses the line at x = 5");
            Assert.IsFalse(ScriptedFootballBrain.HeadsIntoGoal(ShotBall, new Vector3(0f, 0f, 6f), -HumanoidPitch.HalfLength), "the other way");
            Assert.IsTrue(ScriptedFootballBrain.HeadsIntoGoal(-ShotBall, new Vector3(0f, 0f, 6f), HumanoidPitch.HalfLength), "the other goal");
        }

        [Test]
        public void ShotBlocker_ReachablePlayerIsSentOntoThePath()
        {
            var brain = new ScriptedFootballBrain();
            var far = new StubPlayer(Team.Blue, new Vector3(8f, 0f, 5f));
            var near = new StubPlayer(Team.Blue, new Vector3(1f, 0f, -12f));
            Vector3 velocity = new Vector3(0f, 0f, -6f);                           // at the goal centre
            Assert.IsTrue(brain.ChooseBlocker(Team.Blue, Mine(far, near), ShotBall, velocity, out IFootballPlayer blocker, out Vector3 point));
            Assert.AreSame(near, blocker);
            Vector3 goal = ScriptedFootballBrain.GoalOf(Team.Orange);               // Blue's own goal centre
            Assert.Less(ScriptedFootballBrain.DistanceToSegment(point, ShotBall, goal), 1e-3f, "on the ball's path");
            Assert.Less(point.z, ShotBall.z, "between the ball ...");
            Assert.GreaterOrEqual(point.z, goal.z - 1e-3f, "... and the goal line");
            float t = (point.z - ShotBall.z) / velocity.z;
            Assert.LessOrEqual(Vector3.Distance(near.Position, point) / brain.walkSpeed + brain.blockReaction, t + 1e-3f, "the player gets there in time");

            near.Busy = true;                                                      // a busy player is not free: nobody can block, the free one goes to the crossing
            Assert.IsTrue(brain.ChooseBlocker(Team.Blue, Mine(far, near), ShotBall, velocity, out blocker, out point));
            Assert.AreSame(far, blocker);
            Assert.AreEqual(goal.z, point.z, 1e-3f);
        }

        [Test]
        public void ShotBlocker_NobodyCanReach_TheNearestToTheCrossingPointGoesThere()
        {
            var brain = new ScriptedFootballBrain();
            var a = new StubPlayer(Team.Blue, new Vector3(8f, 0f, 0f));
            var b = new StubPlayer(Team.Blue, new Vector3(-8f, 0f, -2f));
            Assert.IsTrue(brain.ChooseBlocker(Team.Blue, Mine(a, b), ShotBall, new Vector3(0f, 0f, -12f), out IFootballPlayer blocker, out Vector3 point));
            Assert.AreSame(b, blocker, "b is nearer the crossing point (0, -15)");
            Assert.AreEqual(0f, point.x, 1e-3f);
            Assert.AreEqual(-HumanoidPitch.HalfLength, point.z, 1e-3f);
        }

        [Test]
        public void ShotBlocker_WideShot_NoBlocker()
        {
            var brain = new ScriptedFootballBrain();
            var near = new StubPlayer(Team.Blue, new Vector3(1f, 0f, -12f));
            Assert.IsFalse(brain.ChooseBlocker(Team.Blue, Mine(near), ShotBall, new Vector3(3f, 0f, -6f), out IFootballPlayer blocker, out _));
            Assert.IsNull(blocker);
            Assert.IsFalse(brain.ChooseBlocker(Team.Blue, Mine(near), ShotBall, new Vector3(0f, 0f, 6f), out blocker, out _), "a ball going away from the own goal");
        }

        [Test]
        public void ShotBlocker_SlowBall_NoBlocker()
        {
            var brain = new ScriptedFootballBrain();
            var near = new StubPlayer(Team.Blue, new Vector3(1f, 0f, -12f));
            Assert.IsFalse(brain.ChooseBlocker(Team.Blue, Mine(near), ShotBall, new Vector3(0f, 0f, -1.5f), out IFootballPlayer blocker, out _), "1.5 m/s is below the 2 m/s threat speed");
            Assert.IsNull(blocker);
            Assert.IsTrue(brain.ChooseBlocker(Team.Blue, Mine(near), ShotBall, new Vector3(0f, 0f, -2.5f), out blocker, out _), "2.5 m/s is a shot");
        }

        [Test]
        public void KeeperPoint_LiesOnTheBallGoalLine_KeeperDistanceOut()
        {
            foreach (Team team in new[] { Team.Blue, Team.Orange })
            {
                Vector3 own = ScriptedFootballBrain.GoalOf(team.Other());
                float upfield = own.z < 0f ? 1f : -1f;
                Vector3 ball = new Vector3(3f, 0f, own.z + upfield * 6f);
                Vector3 keeper = ScriptedFootballBrain.KeeperPoint(ball, team);
                Assert.AreEqual(2f, Vector3.Distance(keeper, own), 1e-3f, "keeperDistance (2 m) from the own goal centre");
                Assert.AreEqual(1f, Vector3.Dot((keeper - own).normalized, (ball - own).normalized), 1e-4f, "on the line from the goal centre to the ball");
                Assert.AreEqual(2f, new ScriptedFootballBrain().keeperDistance);
            }
        }

        [Test]
        public void Think_WithDefendShots_TheDefenderKeepsTheKeeperPointInTheOwnHalf()
        {
            Vector3 ball = new Vector3(0f, 0f, -7f);
            StubPlayer Blue1() => new StubPlayer(Team.Blue, new Vector3(2f, 0f, -8f));
            StubPlayer Defender() => new StubPlayer(Team.Blue, new Vector3(4f, 0f, -12f));
            var opponent = new StubPlayer(Team.Orange, new Vector3(0f, 0f, -6f));      // nearer the ball: the opponents have it, so the other Blue defends

            var withFlag = Defender();
            new ScriptedFootballBrain { defendShots = true }.Think(Team.Blue, Two(Blue1(), withFlag, opponent), ball, Vector3.zero);
            Vector3 keeper = ScriptedFootballBrain.KeeperPoint(ball, Team.Blue);
            Assert.Less(Mathf.Abs(Mathf.DeltaAngle(withFlag.SteeredTo.Value, HeadingTo(withFlag.Position, keeper))), 1f, "heads for the keeper point");

            var without = Defender();
            new ScriptedFootballBrain().Think(Team.Blue, Two(Blue1(), without, opponent), ball, Vector3.zero);
            Vector3 defend = ScriptedFootballBrain.DefendPoint(ball, Team.Blue);
            Assert.Less(Mathf.Abs(Mathf.DeltaAngle(without.SteeredTo.Value, HeadingTo(without.Position, defend))), 1f, "with the flag off, the old defend point");
        }

        [Test]
        public void Think_WithDefendShots_ShotIncoming_TheBlockerIsSteeredToThePathPoint()
        {
            var brain = new ScriptedFootballBrain { defendShots = true };
            var attacker = new StubPlayer(Team.Blue, new Vector3(5f, 0f, -4f));
            var blocker = new StubPlayer(Team.Blue, new Vector3(1f, 0f, -12f));
            var o1 = new StubPlayer(Team.Orange, new Vector3(0f, 0f, 5f));
            var o2 = new StubPlayer(Team.Orange, new Vector3(-4f, 0f, 8f));
            Vector3 velocity = new Vector3(0f, 0f, -6f);
            Assert.IsTrue(brain.ChooseBlocker(Team.Blue, Mine(attacker, blocker), ShotBall, velocity, out IFootballPlayer expected, out Vector3 point));
            Assert.AreSame(blocker, expected);

            brain.Think(Team.Blue, Two(attacker, blocker, o1, o2), ShotBall, velocity);
            Assert.AreEqual(1, brain.ShotBlocksAttempted);
            Assert.AreEqual(FootballRole.Defender, brain.RoleOf(blocker));
            Assert.AreEqual("Walk", blocker.Last);
            Assert.Less(Mathf.Abs(Mathf.DeltaAngle(blocker.SteeredTo.Value, HeadingTo(blocker.Position, point))), 1f, "steered at the point on the path");

            brain.Think(Team.Blue, Two(attacker, blocker, o1, o2), ShotBall, Vector3.zero);   // the ball stopped: no shot, no block
            Assert.AreEqual(1, brain.ShotBlocksAttempted);
        }

        [UnityTest]
        public IEnumerator ShotsBlocked_CountsATouchByTheDefendingTeam_WhileAShotIsOnItsWay()
        {
            MakeMatch();
            yield return Seconds(0.4f);
            match.ReportTouch(orange1);                                  // Orange shoots at the goal at z = -15 ...
            PutBall(new Vector3(0f, 0.11f, -5f));
            match.ball.Rb.linearVelocity = new Vector3(0f, 0f, -6f);
            yield return new WaitForFixedUpdate();
            yield return new WaitForFixedUpdate();
            match.ReportTouch(orange2);                                  // ... its teammate touches the ball: not a block
            Assert.AreEqual(0, match.Stats.shotsBlocked);
            yield return new WaitForFixedUpdate();
            yield return new WaitForFixedUpdate();                       // the ball still flies at the goal: the threat is latched again
            match.ReportTouch(blue1);
            Assert.AreEqual(1, match.Stats.shotsBlocked);
            match.ReportTouch(blue2);                                    // the touch ended the threat
            Assert.AreEqual(1, match.Stats.shotsBlocked);
        }

        // ---- leaving the pitch (ScriptedFootballBrain.runOff) ----

        [Test]
        public void RunOff_IsOffByDefault()
        {
            var brain = new ScriptedFootballBrain();
            Assert.IsFalse(brain.runOff);
            Assert.AreEqual(1.5f, brain.runOffAllowance);
            Assert.AreEqual(3f, brain.runOffBallDistance);
            // with it off a player outside the lines turns straight back in (no limit on the turn): at (11, 0), facing 45, the way to (0, 0) is 270
            var p = new StubPlayer(Team.Blue, new Vector3(11f, 0f, 0f)) { Yaw = 45f };
            brain.MoveTo(p, Vector3.zero, Vector3.zero, 0.5f, new List<IFootballPlayer> { p });
            Assert.AreEqual(270f, p.SteeredTo.Value, 1e-2f);
        }

        [Test]
        public void ClampToRunOff_NeverBehindTheGoal()
        {
            float w = HumanoidPitch.HalfWidth, l = HumanoidPitch.HalfLength, c = ScriptedFootballBrain.BoardClearance, a = 1.5f;
            Assert.AreEqual(new Vector3(1f, 0f, 2f), ScriptedFootballBrain.ClampToRunOff(new Vector3(1f, 0f, 2f), a), "inside: unchanged");
            Assert.AreEqual(w + a, ScriptedFootballBrain.ClampToRunOff(new Vector3(20f, 0f, 0f), a).x, 1e-4f, "beside the pitch: the line plus the allowance");
            Assert.AreEqual(-(w + a), ScriptedFootballBrain.ClampToRunOff(new Vector3(-20f, 0f, 0f), a).x, 1e-4f);
            Assert.AreEqual(l + a, ScriptedFootballBrain.ClampToRunOff(new Vector3(6f, 0f, 30f), a).z, 1e-4f, "beyond a goal line, away from the goal: the line plus the allowance");
            Assert.AreEqual(l - c, ScriptedFootballBrain.ClampToRunOff(new Vector3(0f, 0f, 30f), a).z, 1e-4f, "behind the goal: stays BoardClearance inside");
            Assert.AreEqual(-(l - c), ScriptedFootballBrain.ClampToRunOff(new Vector3(0f, 0f, -30f), a).z, 1e-4f);
            float edge = PitchDimensions.GoalWidth * 0.5f + 0.9f;
            Assert.AreEqual(l - c, ScriptedFootballBrain.ClampToRunOff(new Vector3(edge, 0f, 30f), a).z, 1e-4f, "still behind the goal (less than 1 m outside the posts)");
            Vector3 corner = ScriptedFootballBrain.ClampToRunOff(new Vector3(20f, 0f, 30f), a);
            Assert.AreEqual(-a, ScriptedFootballBrain.BoardDistance(corner), 1e-3f, "the corner cut, allowance outside it");
            Assert.Greater(ScriptedFootballBrain.ClampToRunOff(new Vector3(9.5f, 0f, 0f), a).x, ScriptedFootballBrain.ClampToField(new Vector3(9.5f, 0f, 0f)).x);
        }

        [Test]
        public void RunOff_BallNearTouchLine_GoRoundWaypointMayLieOutside()
        {
            // the ball is 0.5 m inside the +x touch line, the attacker (facing +z) is beside it on the wrong side: the go-round waypoint lies far outside
            // the line (5 m back and 5 m beside the ball), so it is clamped: 1.2 m inside the line, or with runOff 1.5 m outside it
            Vector3 ball = new Vector3(HumanoidPitch.HalfWidth - 0.5f, 0f, 0f);
            var plan = new ScriptedFootballBrain.KickPlan { target = ScriptedFootballBrain.GoalOf(Team.Blue), speed = 10f };
            Vector3 waypoint = new Vector3(16.4f, 0f, -1.55f);          // the go-round waypoint for this start (b - d x 5 + side x 5)
            Assert.Greater(ScriptedFootballBrain.ClampToRunOff(waypoint, 1.5f).x, HumanoidPitch.HalfWidth, "may lie beyond the touch line");
            Assert.Less(ScriptedFootballBrain.ClampToField(waypoint).x, HumanoidPitch.HalfWidth, "the old clamp keeps it inside");

            StubPlayer Attacker() => new StubPlayer(Team.Blue, new Vector3(9.3f, 0f, 2f)) { Yaw = 0f };
            var attackerOff = Attacker();
            new ScriptedFootballBrain().Attack(attackerOff, plan, ball, Vector3.zero, new List<IFootballPlayer> { attackerOff });
            Assert.Less(Mathf.Sin(attackerOff.SteeredTo.Value * Mathf.Deg2Rad), 0f, "runOff off: the way round is kept inside the line (heading -x)");

            var attackerOn = Attacker();
            new ScriptedFootballBrain { runOff = true }.Attack(attackerOn, plan, ball, Vector3.zero, new List<IFootballPlayer> { attackerOn });
            Assert.Greater(Mathf.Sin(attackerOn.SteeredTo.Value * Mathf.Deg2Rad), 0.3f, "runOff on: the way round goes outside the line (heading +x)");
            Assert.AreEqual("Walk", attackerOn.Last);

            var far = Attacker();                                       // the ball is mid-pitch: the ordinary approach
            new ScriptedFootballBrain { runOff = true }.Attack(far, plan, new Vector3(0f, 0f, 0f), Vector3.zero, new List<IFootballPlayer> { far });
            Assert.AreEqual("Walk", far.Last);
        }

        [Test]
        public void RunOff_SupportAndDefendTargetsStayInside()
        {
            float w = HumanoidPitch.HalfWidth, l = HumanoidPitch.HalfLength;
            foreach (Team team in new[] { Team.Blue, Team.Orange })
                foreach (float bx in new[] { -9.5f, 0f, 9.5f })
                    foreach (float bz in new[] { -14f, -6f, 0f, 6f, 14f })
                    {
                        Vector3 ball = new Vector3(bx, 0f, bz);
                        foreach (Vector3 target in new[] { ScriptedFootballBrain.SupportPoint(ball, team), ScriptedFootballBrain.DefendPoint(ball, team), ScriptedFootballBrain.KeeperPoint(ball, team) })
                        {
                            Assert.LessOrEqual(Mathf.Abs(target.x), w, "inside the touch lines");
                            Assert.LessOrEqual(Mathf.Abs(target.z), l, "inside the goal lines");
                        }
                    }
            // and GoTo still pulls them 1.2 m in with runOff on: a player 0.1 m from the clamped point of a target beyond the line stands there
            var brain = new ScriptedFootballBrain { runOff = true };
            var p = new StubPlayer(Team.Blue, new Vector3(w - ScriptedFootballBrain.BoardClearance - 0.1f, 0f, 0f));
            brain.MoveTo(p, new Vector3(w + 3f, 0f, 0f), new Vector3(0f, 0f, 5f), 0f, new List<IFootballPlayer> { p });
            Assert.AreEqual("Stand", p.Last, "the target is pulled in to 1.2 m inside the line, not run out to 1.5 m outside it");
        }

        [Test]
        public void GentleReturn_LimitsTheTurnTo90Degrees()
        {
            Assert.AreEqual(90f, ScriptedFootballBrain.GentleReturn(0f, 170f), 1e-3f, "a U-turn wanted: 90 degrees to the right");
            Assert.AreEqual(270f, ScriptedFootballBrain.GentleReturn(0f, 200f), 1e-3f, "-160 wanted: 90 degrees to the left");
            Assert.AreEqual(45f, ScriptedFootballBrain.GentleReturn(0f, 45f), 1e-3f, "a small turn is kept");
            Assert.AreEqual(80f, ScriptedFootballBrain.GentleReturn(350f, 169f), 1e-3f, "across 360: 350 + 90 = 80 (the wanted 169 is 179 degrees away)");
            Assert.AreEqual(30f, ScriptedFootballBrain.GentleReturn(350f, 30f), 1e-3f, "across 360, within the limit");

            // in GoTo: outside the line, facing 45 degrees, the way back in is 270 (135 degrees to the left): turned 90 only, to 315
            var brain = new ScriptedFootballBrain { runOff = true };
            var p = new StubPlayer(Team.Blue, new Vector3(11f, 0f, 0f)) { Yaw = 45f };
            brain.MoveTo(p, Vector3.zero, Vector3.zero, 0.5f, new List<IFootballPlayer> { p });
            Assert.AreEqual(315f, p.SteeredTo.Value, 1e-2f);
            p.Yaw = 315f;                                               // the next decision: another 45 degrees
            brain.MoveTo(p, Vector3.zero, Vector3.zero, 0.5f, new List<IFootballPlayer> { p });
            Assert.AreEqual(270f, p.SteeredTo.Value, 1e-2f);

            var inside = new StubPlayer(Team.Blue, new Vector3(5f, 0f, 0f)) { Yaw = 45f };      // inside the lines: no limit
            brain.MoveTo(inside, Vector3.zero, Vector3.zero, 0.5f, new List<IFootballPlayer> { inside });
            Assert.AreEqual(270f, inside.SteeredTo.Value, 1e-2f);
        }

        [Test]
        public void SteerOffBoards_WithZeroAllowance_IsUnchanged()
        {
            float w = HumanoidPitch.HalfWidth;
            var cases = new[]
            {
                (new Vector3(0f, 0f, 0f), 45f), (new Vector3(w - 1.6f, 0f, 0f), 45f), (new Vector3(w - 0.5f, 0f, 0f), 45f), (new Vector3(w - 0.5f, 0f, 0f), 90f),
                (new Vector3(w - 0.5f, 0f, 0f), 270f), (new Vector3(w - 1f, 0f, 0f), 0f), (new Vector3(w - 1f, 0f, 14f), 30f), (new Vector3(-w + 0.3f, 0f, -14.2f), 200f),
            };
            foreach ((Vector3 position, float yaw) in cases)
                Assert.AreEqual(ScriptedFootballBrain.SteerOffBoards(position, yaw), ScriptedFootballBrain.SteerOffBoards(position, yaw, 0f), 1e-4f);
            // a few known outputs
            Assert.AreEqual(45f, ScriptedFootballBrain.SteerOffBoards(Vector3.zero, 45f, 0f), 1e-3f);
            Assert.AreEqual(270f, ScriptedFootballBrain.SteerOffBoards(new Vector3(w - 0.5f, 0f, 0f), 90f, 0f), 1e-3f);
            Assert.AreEqual(350.54f, ScriptedFootballBrain.SteerOffBoards(new Vector3(w - 1f, 0f, 0f), 0f, 0f), 0.05f, "1 m from the touch line, walking along it: turned in a little");

            // with an allowance the boards are that much farther out: 1 m inside the line is then 2.5 m from the (moved) board, beyond BoardSteer
            Assert.AreEqual(0f, Mathf.DeltaAngle(0f, ScriptedFootballBrain.SteerOffBoards(new Vector3(w - 1f, 0f, 0f), 0f, 1.5f)), 1e-3f);
            Assert.AreEqual(90f, ScriptedFootballBrain.SteerOffBoards(new Vector3(w - 1f, 0f, 0f), 90f, 1.5f), 1e-3f, "walking out through the line is not turned yet");
            Assert.AreEqual(0f, Mathf.DeltaAngle(0f, ScriptedFootballBrain.SteerOffBoards(new Vector3(w + 0.2f, 0f, 0f), 45f, 1.5f)), 1e-3f, "0.2 m outside: 1.3 m from the moved board, so it slides along it (+Z)");
        }

        [UnityTest]
        public IEnumerator SecondsOutside_CountsPlayersBeyondALine_PerPhysicsStep()
        {
            MakeMatch();
            yield return Seconds(0.4f);
            float before = match.Stats.secondsOutside;
            Assert.AreEqual(0f, before, 1e-4f, "everyone starts inside");
            blue1.Position = new Vector3(HumanoidPitch.HalfWidth + 1f, 0f, 0f);
            orange1.Position = new Vector3(0f, 0f, -HumanoidPitch.HalfLength - 1f);
            yield return Seconds(0.5f);
            Assert.AreEqual(2f * 0.5f, match.Stats.secondsOutside - before, 0.15f, "two players outside for half a second");
            blue1.Position = new Vector3(HumanoidPitch.HalfWidth - 0.1f, 0f, 0f);       // back inside
            orange1.Position = Vector3.zero;
            float now = match.Stats.secondsOutside;
            yield return Seconds(0.3f);
            Assert.AreEqual(now, match.Stats.secondsOutside, 0.05f);
        }

        [UnityTest]
        public IEnumerator FallsNearEdge_CountsFallsWithin2MetresOfTheBoards()
        {
            MakeMatch();
            yield return Seconds(0.4f);
            blue1.Position = new Vector3(HumanoidPitch.HalfWidth - 0.5f, 0f, 0f);
            blue1.Down = true;
            yield return new WaitForFixedUpdate();
            yield return new WaitForFixedUpdate();
            Assert.AreEqual(1, match.Stats.falls);
            Assert.AreEqual(1, match.Stats.fallsNearEdge);
            orange2.Position = new Vector3(0f, 0f, 0f);                  // the middle: 10 m from the nearest board
            orange2.Down = true;
            yield return new WaitForFixedUpdate();
            yield return new WaitForFixedUpdate();
            Assert.AreEqual(2, match.Stats.falls);
            Assert.AreEqual(1, match.Stats.fallsNearEdge, "a fall in the middle is not near the edge");
        }

        // ---- adaptive tactics (AdaptiveTactics.cs, ScriptedFootballBrain.SetAdaptive) ----

        [Test]
        public void Adaptive_IsOffByDefault()
        {
            var brain = new ScriptedFootballBrain();
            Assert.IsFalse(brain.IsAdaptive(Team.Blue));
            Assert.IsFalse(brain.IsAdaptive(Team.Orange));
            Assert.IsNull(brain.AdaptiveOf(Team.Blue));
            brain.SetAdaptive(Team.Blue, true);
            Assert.IsTrue(brain.IsAdaptive(Team.Blue));
            Assert.IsFalse(brain.IsAdaptive(Team.Orange), "the switch belongs to one team");
            Assert.IsNotNull(brain.AdaptiveOf(Team.Blue));
            Assert.AreEqual(TeamStyle.Support, brain.AdaptiveOf(Team.Blue).bandit.Current, "the first style tried is Support");
            Assert.AreEqual(-HumanoidPitch.HalfLength, brain.AdaptiveOf(Team.Blue).model.ourGoal.z, 1e-4f, "Blue defends the -Z goal");
            brain.SetAdaptive(Team.Blue, false);
            Assert.IsNull(brain.AdaptiveOf(Team.Blue));
        }

        [Test]
        public void OpponentModel_SideBias_FollowsTheTouches()
        {
            var m = new OpponentModel();
            Assert.AreEqual(0f, m.SideBias);
            Assert.IsFalse(m.SideTrusted);
            for (int i = 0; i < 4; i++) m.RecordOpponentTouch(new Vector3(5f, 0f, -5f), true);
            Assert.IsFalse(m.SideTrusted, "4 touches are too few");
            m.RecordOpponentTouch(new Vector3(-5f, 0f, 5f), false);        // not in our half: no evidence
            Assert.AreEqual(4, m.SideObservations);
            for (int i = 0; i < 6; i++) m.RecordOpponentTouch(new Vector3(5f, 0f, -5f), true);
            Assert.IsTrue(m.SideTrusted);
            Assert.Greater(m.SideBias, 0.5f);
            for (int i = 0; i < 20; i++) m.RecordOpponentTouch(new Vector3(-5f, 0f, -5f), true);
            Assert.Less(m.SideBias, -0.5f, "the model follows the opponent to the other side");
            Assert.GreaterOrEqual(m.SideBias, -1f);
            m.Reset();
            Assert.AreEqual(0f, m.SideBias);
            Assert.IsFalse(m.SideTrusted);
            Assert.AreEqual(0, m.SideObservations);
        }

        [Test]
        public void OpponentModel_PassShare_HasAPrior_AndMoves()
        {
            var m = new OpponentModel(new Vector3(0f, 0f, -15f));
            Assert.AreEqual(0.25f, m.PassShare, 1e-5f, "Beta(1, 3): one pass in four before any kick");
            for (int i = 0; i < 10; i++) m.RecordOpponentKick(true, Vector3.zero);
            Assert.AreEqual(11f / 14f, m.PassShare, 1e-5f);
            Assert.AreEqual(0, m.OpponentShots);
            for (int i = 0; i < 20; i++) m.RecordOpponentKick(false, new Vector3(3f, 0f, -6f));
            Assert.AreEqual(11f / 34f, m.PassShare, 1e-5f);
            Assert.AreEqual(3f, m.ShotX, 1e-4f);
            Assert.AreEqual(Mathf.Sqrt(9f + 81f), m.ShotDistance, 1e-3f, "the distance to our goal centre");
            m.Reset();
            Assert.AreEqual(0.25f, m.PassShare, 1e-5f);
            Assert.AreEqual(0, m.OpponentKicks);
        }

        [Test]
        public void StyleBandit_TriesEveryStyleOnce_ThenPrefersTheBest()
        {
            var b = new StyleBandit();
            Assert.AreEqual(TeamStyle.Support, b.Current);
            Assert.IsFalse(b.Tick(10f, 0f), "a window is 30 s");
            Assert.IsFalse(b.Tick(10f, 0f));
            Assert.IsTrue(b.Tick(10f, 0f));
            Assert.AreEqual(TeamStyle.Cautious, b.Current);
            Assert.IsTrue(b.Tick(StyleBandit.WindowSeconds, 0f));
            Assert.AreEqual(TeamStyle.Press, b.Current);
            Assert.AreEqual(new[] { 1, 1, 0 }, b.Counts);

            b = new StyleBandit();
            for (int w = 0; w < 30; w++)
            {
                if (b.Current == TeamStyle.Press) b.GoalFor();          // Press windows are the good ones
                b.Tick(StyleBandit.WindowSeconds, 0f);
            }
            int[] counts = b.Counts;
            Assert.AreEqual(30, counts[0] + counts[1] + counts[2]);
            Assert.AreEqual(30, b.Windows);
            Assert.GreaterOrEqual(counts[0], 1);
            Assert.GreaterOrEqual(counts[1], 1);
            Assert.Greater(counts[2], counts[0]);
            Assert.Greater(counts[2], counts[1]);
            Assert.Greater(b.Means[2], b.Means[0]);
        }

        [Test]
        public void StyleBandit_RewardIsTheGoalDifference_PlusTenthOfTheTerritory()
        {
            var b = new StyleBandit();
            b.GoalFor();
            b.GoalFor();
            b.GoalAgainst();
            Assert.AreEqual(1f, b.WindowGoalDifference);
            b.Tick(StyleBandit.WindowSeconds, 0.5f * HumanoidPitch.HalfLength);          // the ball half way to the opponents' goal all window
            Assert.AreEqual(1f + 0.1f * 0.5f, b.Means[0], 1e-4f);
            Assert.AreEqual(0f, b.WindowGoalDifference, "the next window starts from nothing");
        }

        [Test]
        public void StyleBandit_IsDeterministic()
        {
            var a = new StyleBandit();
            var b = new StyleBandit();
            for (int w = 0; w < 25; w++)
            {
                float z = Mathf.Sin(w) * 8f;
                if (w % 4 == 1) { a.GoalFor(); b.GoalFor(); }
                if (w % 5 == 2) { a.GoalAgainst(); b.GoalAgainst(); }
                a.Tick(StyleBandit.WindowSeconds, z);
                b.Tick(StyleBandit.WindowSeconds, z);
                Assert.AreEqual(a.Current, b.Current);
            }
            Assert.AreEqual(a.Counts, b.Counts);
            Assert.AreEqual(a.Means, b.Means);
            a.Reset();
            Assert.AreEqual(0, a.Windows);
            Assert.AreEqual(TeamStyle.Support, a.Current);
            Assert.AreEqual(new[] { 0, 0, 0 }, a.Counts);
        }

        /// <summary>Blue's second player far from the ball, the opponents on the ball: a defending situation in Blue's own half.</summary>
        void DefendingSituation(out StubPlayer attacker, out StubPlayer defender, out StubPlayer carrier, out StubPlayer other, out List<IFootballPlayer> all)
        {
            attacker = new StubPlayer(Team.Blue, new Vector3(2f, 0f, -5f));
            defender = new StubPlayer(Team.Blue, new Vector3(-3f, 0f, -10f));
            carrier = new StubPlayer(Team.Orange, new Vector3(4f, 0f, -5f));
            other = new StubPlayer(Team.Orange, new Vector3(-4f, 0f, 5f));
            all = Two(attacker, defender, carrier, other);
        }
        static readonly Vector3 DefendingBall = new Vector3(4f, 0f, -6f);

        [Test]
        public void Adaptive_DefenderShading_MovesTowardTheAttackedSide()
        {
            var brain = new ScriptedFootballBrain();
            brain.SetAdaptive(Team.Blue, true);
            DefendingSituation(out _, out StubPlayer defender, out _, out _, out List<IFootballPlayer> all);
            var theirs = new List<IFootballPlayer> { all[2], all[3] };
            Vector3 plain = brain.DefenderPoint(Team.Blue, DefendingBall, theirs, true);
            Assert.Less(Vector3.Distance(plain, ScriptedFootballBrain.DefendPoint(DefendingBall, Team.Blue)), 1e-4f, "no trusted side: the 40% point");

            var model = brain.AdaptiveOf(Team.Blue).model;
            for (int i = 0; i < 10; i++) model.RecordOpponentTouch(new Vector3(5f, 0f, -5f), true);
            Assert.IsTrue(model.SideTrusted);
            Assert.AreEqual(1f, model.SideBias, 1e-4f);
            Vector3 shaded = brain.DefenderPoint(Team.Blue, DefendingBall, theirs, true);
            Assert.AreEqual(plain.x + ScriptedFootballBrain.SideShade, shaded.x, 1e-3f, "1.5 m toward +X");
            Assert.AreEqual(plain.z, shaded.z, 1e-3f);

            brain.Think(Team.Blue, all, DefendingBall, Vector3.zero);
            Assert.AreEqual(HeadingTo(defender.Position, shaded), defender.SteeredTo.Value, 1f, "Think sends the defender to the shaded point");

            model.Reset();
            for (int i = 0; i < 10; i++) model.RecordOpponentTouch(new Vector3(-5f, 0f, -5f), true);
            Assert.AreEqual(plain.x - ScriptedFootballBrain.SideShade, brain.DefenderPoint(Team.Blue, DefendingBall, theirs, true).x, 1e-3f, "and toward -X for the other side");
        }

        [Test]
        public void Adaptive_KeeperPointIsShadedWithinTheGoalMouth()
        {
            var brain = new ScriptedFootballBrain { defendShots = true };
            brain.SetAdaptive(Team.Blue, true);
            Vector3 ball = new Vector3(4f, 0f, -9f);                       // own half
            var model = brain.AdaptiveOf(Team.Blue).model;
            for (int i = 0; i < 10; i++) model.RecordOpponentTouch(new Vector3(5f, 0f, -5f), true);
            Vector3 plain = ScriptedFootballBrain.KeeperPoint(ball, Team.Blue, brain.keeperDistance);
            Vector3 shaded = brain.DefenderPoint(Team.Blue, ball, new List<IFootballPlayer>(), true);
            Assert.Greater(shaded.x, plain.x);
            Assert.LessOrEqual(shaded.x, PitchDimensions.GoalWidth * 0.5f + 1e-4f, "kept in front of the goal mouth");
        }

        [Test]
        public void Adaptive_PassLaneCover_AgainstAPassingOpponent_AfterTheShotBlockAndKeeper()
        {
            var brain = new ScriptedFootballBrain();
            brain.SetAdaptive(Team.Blue, true);
            Vector3 ball = new Vector3(2f, 0f, -6.5f);
            var carrier = new StubPlayer(Team.Orange, new Vector3(2f, 0f, -6f));
            var other = new StubPlayer(Team.Orange, new Vector3(6f, 0f, -2f));
            var theirs = new List<IFootballPlayer> { carrier, other };
            var model = brain.AdaptiveOf(Team.Blue).model;
            Vector3 plain = ScriptedFootballBrain.DefendPoint(ball, Team.Blue);
            Assert.Less(Vector3.Distance(brain.DefenderPoint(Team.Blue, ball, theirs, true), plain), 1e-4f, "the prior (0.25) is below 0.35: no lane cover yet");
            for (int i = 0; i < 10; i++) model.RecordOpponentKick(true, Vector3.zero);
            Assert.Greater(model.PassShare, 0.35f);
            Vector3 lane = brain.DefenderPoint(Team.Blue, ball, theirs, true);
            Assert.Less(Vector3.Distance(lane, new Vector3(3.6f, 0f, -4.4f)), 1e-3f, "40% of the way from their carrier to their other player");
            Assert.Less(Vector3.Distance(brain.DefenderPoint(Team.Blue, ball, theirs, false), plain), 1e-4f, "only while the opponents have the ball");
            brain.defendShots = true;
            Assert.Less(Vector3.Distance(brain.DefenderPoint(Team.Blue, ball, theirs, true), ScriptedFootballBrain.KeeperPoint(ball, Team.Blue, brain.keeperDistance)), 1e-4f,
                        "the keeper position (own half, defendShots) comes before the lane");
        }

        [Test]
        public void Adaptive_Cautious_NonAttackerDefendsEvenWithTheBall()
        {
            var brain = new ScriptedFootballBrain();
            brain.SetAdaptive(Team.Blue, true);
            var a = new StubPlayer(Team.Blue, new Vector3(0f, 0f, 1f));
            var b = new StubPlayer(Team.Blue, new Vector3(3f, 0f, 6f));
            var x = new StubPlayer(Team.Orange, new Vector3(0f, 0f, 9f));
            var y = new StubPlayer(Team.Orange, new Vector3(-3f, 0f, 8f));
            var all = new List<IFootballPlayer> { a, b, x, y };
            Vector3 ball = new Vector3(0f, 0f, 2f);                         // our ball: the opponents are far
            brain.Think(Team.Blue, all, ball, Vector3.zero);
            Assert.AreEqual(FootballRole.Supporter, brain.RoleOf(b), "Support, the first style: today's behaviour");
            Assert.IsTrue(brain.AdaptiveOf(Team.Blue).bandit.Tick(StyleBandit.WindowSeconds, 0f));
            Assert.AreEqual(TeamStyle.Cautious, brain.AdaptiveOf(Team.Blue).bandit.Current);
            brain.Think(Team.Blue, all, ball, Vector3.zero);
            Assert.AreEqual(FootballRole.Defender, brain.RoleOf(b));
            Assert.AreEqual(FootballRole.Attacker, brain.RoleOf(a));
        }

        [Test]
        public void Adaptive_Press_SendsTheSecondPlayerToThePressPoint_WhileTheOpponentsHaveTheBall()
        {
            var brain = new ScriptedFootballBrain();
            brain.SetAdaptive(Team.Blue, true);
            var bandit = brain.AdaptiveOf(Team.Blue).bandit;
            bandit.Tick(StyleBandit.WindowSeconds, 0f);
            bandit.Tick(StyleBandit.WindowSeconds, 0f);
            Assert.AreEqual(TeamStyle.Press, bandit.Current);
            DefendingSituation(out StubPlayer attacker, out StubPlayer defender, out StubPlayer carrier, out StubPlayer other, out List<IFootballPlayer> all);
            Vector3 press = ScriptedFootballBrain.PressPoint(DefendingBall, Team.Blue, new List<IFootballPlayer> { carrier, other });
            Assert.Less(Vector3.Distance(press, DefendingBall), 4.01f, "2.5 m back and 1.5 m across");
            Assert.Less(press.z, DefendingBall.z, "goal-side of the ball");
            Assert.Less(press.x, ScriptedFootballBrain.PressPoint(DefendingBall, Team.Blue, new List<IFootballPlayer> { carrier }).x, "leaning toward their other player (at -X)");
            brain.Think(Team.Blue, all, DefendingBall, Vector3.zero);
            Assert.AreEqual(FootballRole.Defender, brain.RoleOf(defender));
            Assert.AreEqual(HeadingTo(defender.Position, press), defender.SteeredTo.Value, 1f);

            // with the team's ball Press plays as Support
            var a = new StubPlayer(Team.Blue, new Vector3(0f, 0f, 1f));
            var b = new StubPlayer(Team.Blue, new Vector3(3f, 0f, 6f));
            var x = new StubPlayer(Team.Orange, new Vector3(0f, 0f, 9f));
            var y = new StubPlayer(Team.Orange, new Vector3(-3f, 0f, 8f));
            brain.Think(Team.Blue, new List<IFootballPlayer> { a, b, x, y }, new Vector3(0f, 0f, 2f), Vector3.zero);
            Assert.AreEqual(FootballRole.Supporter, brain.RoleOf(b));
        }

        [Test]
        public void Adaptive_OtherTeamUnchanged()
        {
            var plain = new ScriptedFootballBrain();
            var adaptive = new ScriptedFootballBrain();
            adaptive.SetAdaptive(Team.Orange, true);                       // only the other team adapts
            var a = adaptive.AdaptiveOf(Team.Orange);
            for (int i = 0; i < 10; i++) { a.model.RecordOpponentTouch(new Vector3(5f, 0f, 5f), true); a.model.RecordOpponentKick(true, Vector3.zero); }
            a.bandit.Tick(StyleBandit.WindowSeconds, 0f);
            a.bandit.Tick(StyleBandit.WindowSeconds, 0f);                  // Orange now presses
            DefendingSituation(out StubPlayer p1, out StubPlayer p2, out StubPlayer p3, out StubPlayer p4, out List<IFootballPlayer> allPlain);
            DefendingSituation(out StubPlayer q1, out StubPlayer q2, out StubPlayer q3, out StubPlayer q4, out List<IFootballPlayer> allAdaptive);
            plain.Think(Team.Blue, allPlain, DefendingBall, Vector3.zero);
            adaptive.Think(Team.Blue, allAdaptive, DefendingBall, Vector3.zero);
            Assert.AreEqual(p1.SteeredTo, q1.SteeredTo);
            Assert.AreEqual(p2.SteeredTo, q2.SteeredTo);
            Assert.AreEqual(p1.Last, q1.Last);
            Assert.AreEqual(p2.Last, q2.Last);
            Assert.AreEqual(plain.RoleOf(p2), adaptive.RoleOf(q2));
            Assert.AreEqual(plain.RoleOf(p1), adaptive.RoleOf(q1));
        }

        [UnityTest]
        public IEnumerator Adaptive_MatchFeedsTheModelAndTheBandit_AndKeepsTheStyleSeconds()
        {
            MakeMatch();
            yield return Seconds(0.4f);
            match.Brain.SetAdaptive(Team.Orange, true);
            match.Brain.SetAdaptive(Team.Blue, true);
            AdaptiveTeam orange = match.Brain.AdaptiveOf(Team.Orange), blue = match.Brain.AdaptiveOf(Team.Blue);
            PutBall(new Vector3(5f, 0.11f, 6f));                            // in Orange's half
            match.ReportTouch(blue1);                                       // Blue touches it there: Orange learns
            Assert.AreEqual(1, orange.model.SideObservations);
            Assert.Greater(orange.model.SideBias, 0f);
            Assert.AreEqual(0, blue.model.SideObservations, "Blue learns only from Orange's touches");
            match.ReportTouch(orange1);
            Assert.AreEqual(0, blue.model.SideObservations, "Orange touching the ball in its own half teaches Blue nothing (it is not in Blue's half)");
            Assert.AreEqual(1, orange.model.SideObservations, "and its own touch teaches Orange nothing");
            blue1.EndKick(new KickOutcome { pass = true, touched = true, ballPosition = new Vector3(5f, 0f, 6f) });
            Assert.AreEqual(1, orange.model.OpponentKicks);
            Assert.AreEqual(1, orange.model.OpponentPasses);
            Assert.AreEqual(0, blue.model.OpponentKicks);
            yield return Seconds(0.3f);
            Assert.Greater(match.Stats.whiteStyleSeconds[0], 0.2f, "Blue plays Support");
            Assert.Greater(match.Stats.redStyleSeconds[0], 0.2f);
            Assert.AreEqual(0f, match.Stats.whiteStyleSeconds[1] + match.Stats.whiteStyleSeconds[2]);
            PutBall(new Vector3(0f, 0.11f, HumanoidPitch.HalfLength + 0.5f));      // Blue scores
            yield return new WaitForFixedUpdate();
            yield return new WaitForFixedUpdate();
            Assert.AreEqual(1, match.BlueScore);
            Assert.AreEqual(1f, blue.bandit.WindowGoalDifference);
            Assert.AreEqual(-1f, orange.bandit.WindowGoalDifference);
        }

        [UnityTest]
        public IEnumerator Adaptive_ResetsAtNewMatch()
        {
            MakeMatch();
            yield return Seconds(0.4f);
            match.Brain.SetAdaptive(Team.Blue, true);
            AdaptiveTeam a = match.Brain.AdaptiveOf(Team.Blue);
            a.model.RecordOpponentKick(true, Vector3.zero);
            a.model.RecordOpponentTouch(new Vector3(5f, 0f, -5f), true);
            a.bandit.GoalFor();
            a.bandit.Tick(StyleBandit.WindowSeconds, 3f);
            Assert.AreEqual(1, a.bandit.Windows);
            Assert.AreEqual(TeamStyle.Cautious, a.bandit.Current);
            match.NewMatch();
            Assert.AreSame(a, match.Brain.AdaptiveOf(Team.Blue), "the team stays adaptive");
            Assert.AreEqual(0, a.bandit.Windows);
            Assert.AreEqual(TeamStyle.Support, a.bandit.Current);
            Assert.AreEqual(0, a.model.OpponentKicks);
            Assert.AreEqual(0, a.model.SideObservations);
            Assert.AreEqual(0f, a.bandit.WindowGoalDifference);
            Assert.AreEqual(1, match.Stats.styleLog.Count, "the style a team starts the match with");
            StringAssert.Contains("WHITE Support", match.Stats.styleLog[0]);
        }
    }
}
