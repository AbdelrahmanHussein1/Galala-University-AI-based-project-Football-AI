using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using FootballArena.Motor;
using NUnit.Framework;
using Unity.MLAgents.Policies;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    /// <summary>
    /// The opt-in match changes (steadyActions, shotsInsideGoal, closeReceive, timedReceive, the side kick-off's geometry), the kick-off
    /// drill and the passesKept statistic: with a flag off the game behaves as before, with it on as the flag says.
    /// </summary>
    public class MatchFlagTests
    {
        /// <summary>A stub whose kick gate depends on where the kick is aimed.</summary>
        class GatedPlayer : StubPlayer, IFootballPlayer
        {
            public Func<Vector3, bool> Gate = _ => true;
            public GatedPlayer(Team team, Vector3 at) : base(team, at) { }
            bool IFootballPlayer.CanKick(Vector3 ballPosition, Vector3 target, float ballSpeed) => Gate(target);
        }

        readonly List<GameObject> made = new List<GameObject>();
        HumanoidMatch match;
        StubPlayer blue1, blue2, orange1, orange2;

        [TearDown]
        public void Destroy()
        {
            foreach (GameObject go in made) if (go != null) UnityEngine.Object.DestroyImmediate(go);
            made.Clear();
            match = null;
        }

        void MakeMatch()
        {
            var ballGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            ballGo.transform.localScale = Vector3.one * 0.22f;
            ballGo.AddComponent<Rigidbody>().useGravity = false;          // no ground in these tests
            var ball = ballGo.AddComponent<BallTouch>();
            var matchGo = new GameObject("Match");
            made.Add(ballGo);
            made.Add(matchGo);
            match = matchGo.AddComponent<HumanoidMatch>();
            match.ball = ball;
            match.matchSeconds = 60f;
            match.kickOffDelay = 0.2f;
            match.goalPause = 0.2f;
            match.untouchedLimit = 30f;
            match.kickOffPass = false;
            match.steadyActions = match.shotsInsideGoal = match.timedReceive = false;          // each test switches on what it tests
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

        [Test]
        public void TheAdoptedFlags_AreOnByDefault_TheOthersOff()
        {
            var go = new GameObject("DefaultMatch");
            made.Add(go);
            var fresh = go.AddComponent<HumanoidMatch>();
            Assert.IsTrue(fresh.steadyActions, "adopted 2026-12-26");
            Assert.IsTrue(fresh.shotsInsideGoal, "adopted 2026-12-26");
            Assert.IsTrue(fresh.timedReceive, "adopted 2026-12-26");
            Assert.IsNull(fresh.Brain.timedReceiveTeam, "for both teams");
            Assert.IsFalse(fresh.closeReceive);
            var brain = new ScriptedFootballBrain();
            Assert.IsTrue(brain.shotWalkOn, "the form shotsInsideGoal takes once switched on");
            Assert.IsFalse(brain.shotsInsideGoal);
            Assert.IsFalse(brain.closeReceive);
            brain.EnableSmoothPlay();
            Assert.IsFalse(brain.shotsInsideGoal, "smoothPlay does not switch them on");
            Assert.IsFalse(brain.closeReceive);
        }

        [Test]
        public void MatchFlags_SwitchWhatTheyName_AndNothingElse()
        {
            var go = new GameObject("Flags");
            made.Add(go);
            var m = go.AddComponent<HumanoidMatch>();
            m.steadyActions = m.shotsInsideGoal = m.timedReceive = false;                  // as HeadlessBuild makes the evaluation players
            MatchEvalRunner.ApplyFlags(m, "");
            Assert.IsFalse(m.steadyActions || m.shotsInsideGoal || m.timedReceive || m.closeReceive || m.smoothPlay);
            MatchEvalRunner.ApplyFlags(m, "steady,shots=0.5,reaim=0,passinstead,patience=6,nearonly,walkon,close=0.2/0.3,smooth");
            Assert.IsTrue(m.Brain.shotWalkOn);
            Assert.AreEqual(6f, m.Brain.shotPatience, 1e-6f);
            Assert.IsTrue(m.Brain.shotNearOnly);
            Assert.IsTrue(m.steadyActions && m.shotsInsideGoal && m.closeReceive && m.smoothPlay);
            MatchEvalRunner.ApplyFlags(m, "walkon=0");
            Assert.IsFalse(m.Brain.shotWalkOn);
            Assert.AreEqual(0.5f, m.Brain.shotMargin, 1e-6f);
            Assert.IsFalse(m.Brain.shotReaim);
            Assert.IsTrue(m.Brain.shotPassInstead);
            Assert.AreEqual(0.2f, m.Brain.closeSlack, 1e-6f);
            Assert.AreEqual(0.3f, m.Brain.closeStop, 1e-6f);
            Assert.Throws<ArgumentException>(() => MatchEvalRunner.ApplyFlags(m, "stedy"));
        }

        [Test]
        public void MatchFlags_Guard_SetsTheModeAndTheTeam()
        {
            var go = new GameObject("GuardFlags");
            made.Add(go);
            var m = go.AddComponent<HumanoidMatch>();
            MatchEvalRunner.ApplyFlags(m, "");
            Assert.AreEqual(ScriptedFootballBrain.GuardMode.Off, m.Brain.guard);
            Assert.IsNull(m.Brain.guardTeam);
            MatchEvalRunner.ApplyFlags(m, "guard=always,guardteam=red");
            Assert.AreEqual(ScriptedFootballBrain.GuardMode.Always, m.Brain.guard);
            Assert.AreEqual(Team.Orange, m.Brain.guardTeam);
            MatchEvalRunner.ApplyFlags(m, "guard=theirs");
            Assert.AreEqual(ScriptedFootballBrain.GuardMode.Theirs, m.Brain.guard);
            Assert.Throws<ArgumentException>(() => MatchEvalRunner.ApplyFlags(m, "guard=maybe"));
            Assert.Throws<ArgumentException>(() => MatchEvalRunner.ApplyFlags(m, "guard"));
        }

        // ---- steadyActions: the start differences ----

        Vector4[] Placements(bool steady, int seed)
        {
            Destroy();
            MakeMatch();
            match.steadyActions = steady;
            match.startSeed = seed;
            match.gameObject.SetActive(true);
            match.SendMessage("Start");
            return new[] { blue1, blue2, orange1, orange2 }.Select(p => new Vector4(p.Position.x, p.Position.z, p.Yaw, 0f)).ToArray();
        }

        [Test]
        public void SteadyActions_Off_PlacesAsBefore_On_AddsASmallSeededDifference()
        {
            Vector4[] off = Placements(false, 5);
            CollectionAssert.AreEqual(off, Placements(false, 6), "off: the seed changes nothing");
            Assert.AreEqual(0f, off[0].x, 1e-6f);
            Assert.AreEqual(-2.5f, off[0].y, 1e-6f, "the kicker where it always stood");

            Vector4[] on = Placements(true, 5), again = Placements(true, 5), other = Placements(true, 6);
            CollectionAssert.AreEqual(on, again, "the same seed, the same match");
            CollectionAssert.AreNotEqual(on, other);
            CollectionAssert.AreNotEqual(off, on);
            for (int i = 0; i < 4; i++)
            {
                Assert.LessOrEqual(Mathf.Abs(on[i].x - off[i].x), HumanoidMatch.StartJitterMetres + 1e-5f);
                Assert.LessOrEqual(Mathf.Abs(on[i].y - off[i].y), HumanoidMatch.StartJitterMetres + 1e-5f);
                Assert.LessOrEqual(Mathf.Abs(Mathf.DeltaAngle(on[i].z, off[i].z)), HumanoidMatch.StartJitterDegrees + 1e-3f);
            }
        }

        // ---- shotsInsideGoal ----

        // the ball 8 m out in front of the Blue goal; the attacker 1.5 m from it, its way to the ball 55 degrees right of the goal: the flex turns
        // the kick 35 degrees back, so it goes 20 degrees right of the goal centre and crosses the line 2.9 m from the middle, outside the post.
        static Vector3 ShotBall => new Vector3(0f, 0f, HumanoidPitch.HalfLength - 8f);
        static Vector3 Way => Quaternion.Euler(0f, 55f, 0f) * Vector3.forward;
        static ScriptedFootballBrain.KickPlan Shot => new ScriptedFootballBrain.KickPlan { target = new Vector3(0f, 0f, HumanoidPitch.HalfLength), speed = 7f };
        static GatedPlayer Shooter() => new GatedPlayer(Team.Blue, ShotBall - Way * 1.5f) { Yaw = 55f };
        static bool Inside(Vector3 target, float margin) => ScriptedFootballBrain.IntoMouth(ShotBall, target - ShotBall, HumanoidPitch.HalfLength, margin);

        [Test]
        public void IntoMouth_KeepsTheMarginInsideEachPost()
        {
            float z = HumanoidPitch.HalfLength, half = PitchDimensions.GoalWidth * 0.5f;
            Vector3 ball = new Vector3(0f, 0f, z - 10f), nearPost = new Vector3(half - 0.1f, 0f, 10f);
            Assert.IsTrue(ScriptedFootballBrain.IntoMouth(ball, nearPost, z, 0f));
            Assert.IsFalse(ScriptedFootballBrain.IntoMouth(ball, nearPost, z, 0.25f));
            Assert.IsFalse(ScriptedFootballBrain.IntoMouth(ball, Vector3.back, z, 0f), "away from the goal");
            Assert.IsFalse(ScriptedFootballBrain.IntoMouth(ball, Vector3.right, z, 0f), "along the line");
            foreach (float margin in new[] { 0f, 0.25f, 0.5f })
                foreach (float angle in new[] { -170f, -40f, 0f, 25f, 90f })
                {
                    Vector3 wanted = Quaternion.Euler(0f, angle, 0f) * Vector3.forward, got = ScriptedFootballBrain.NearestIntoMouth(ball, wanted, z, margin);
                    Assert.IsTrue(ScriptedFootballBrain.IntoMouth(ball, got, z, margin), $"{angle} {margin}");
                    if (ScriptedFootballBrain.IntoMouth(ball, wanted, z, margin)) Assert.Less(Vector3.Angle(wanted, got), 0.1f);
                }
        }

        [Test]
        public void ShotsInsideGoal_Off_ReleasesTheWideKick_On_ReleasesOnlyIntoTheMouth()
        {
            var off = new ScriptedFootballBrain();
            var p = Shooter();
            off.Attack(p, Shot, ShotBall, Vector3.zero, new IFootballPlayer[] { p });
            Assert.AreEqual(1, p.Kicks);
            Assert.IsFalse(Inside(p.KickTarget, 0f), "as before: the flexed kick goes wide");

            var on = new ScriptedFootballBrain { shotsInsideGoal = true, shotReaim = false };
            var q = Shooter();
            on.Attack(q, Shot, ShotBall, Vector3.zero, new IFootballPlayer[] { q });
            Assert.AreEqual(1, q.Kicks, "the plan's own aim is inside the mouth and the gate takes it");
            Assert.IsTrue(Inside(q.KickTarget, 0.25f));

            var held = new ScriptedFootballBrain { shotsInsideGoal = true, shotReaim = false, shotWalkOn = false };
            var r = Shooter();
            r.Gate = target => !Inside(target, 0f);                       // only the wide kick is possible from here
            held.Attack(r, Shot, ShotBall, Vector3.zero, new IFootballPlayer[] { r });
            Assert.Zero(r.Kicks, "held");
            Assert.AreEqual("Walk", r.Last, "going round the ball");
        }

        [Test]
        public void ShotsInsideGoal_Reaim_TakesTheNearestDirectionInTheMouth_WhenTheGateAcceptsIt()
        {
            Vector3 edge = ScriptedFootballBrain.NearestIntoMouth(ShotBall, Way, HumanoidPitch.HalfLength, 0.25f);
            foreach (bool reaim in new[] { true, false })
            {
                var brain = new ScriptedFootballBrain { shotsInsideGoal = true, shotReaim = reaim };
                var p = Shooter();
                p.Gate = target => Vector3.Angle(target - ShotBall, edge) < 0.5f;
                brain.Attack(p, Shot, ShotBall, Vector3.zero, new IFootballPlayer[] { p });
                Assert.AreEqual(reaim ? 1 : 0, p.Kicks);
                Assert.AreEqual(reaim ? 1 : 0, brain.ShotsReaimed);
                if (reaim) Assert.IsTrue(Inside(p.KickTarget, 0.25f));
            }
        }

        [Test]
        public void ShotsInsideGoal_PassInstead_PassesWhenNoShotCanBeReleased()
        {
            Vector3 mateAt = new Vector3(-3f, 0f, HumanoidPitch.HalfLength - 4f);        // 5 m from the ball, 3 m nearer the goal line
            foreach (var setup in new[] { (on: true, pass: true), (on: true, pass: false), (on: false, pass: true) })
            {
                var brain = new ScriptedFootballBrain { shotsInsideGoal = setup.on, shotReaim = true, shotPassInstead = setup.pass };
                var p = Shooter();
                var mate = new StubPlayer(Team.Blue, mateAt);
                p.Gate = target => Vector3.Distance(target, mateAt) < 0.1f;
                brain.Attack(p, Shot, ShotBall, Vector3.zero, new IFootballPlayer[] { p, mate });
                bool passes = setup.on && setup.pass;
                Assert.AreEqual(passes ? 1 : 0, p.Kicks, $"{setup.on} {setup.pass}");
                Assert.AreEqual(passes, p.KickWasPass);
                Assert.AreEqual(passes ? 1 : 0, brain.ShotsPassed);
            }
        }

        [Test]
        public void ShotsInsideGoal_PatienceAndNearOnly_ReleaseAsWithTheChangeOff()
        {
            foreach (var setup in new[] { (patience: 6f, still: 5f, near: false, range: 12f, wide: false), (patience: 6f, still: 7f, near: false, range: 12f, wide: true),
                                          (patience: 0f, still: 60f, near: false, range: 12f, wide: false), (patience: 0f, still: 0f, near: true, range: 12f, wide: false),
                                          (patience: 0f, still: 0f, near: true, range: 7f, wide: true) })       // the ball is 8 m out
            {
                var brain = new ScriptedFootballBrain { shotsInsideGoal = true, shotReaim = false, shotPatience = setup.patience,
                                                        stationarySeconds = setup.still, shotNearOnly = setup.near, shotRange = setup.range };
                var p = Shooter();
                brain.Attack(p, Shot, ShotBall, Vector3.zero, new IFootballPlayer[] { p });
                Assert.AreEqual(1, p.Kicks, setup.ToString());
                Assert.AreEqual(!setup.wide, Inside(p.KickTarget, 0.25f), setup.ToString());
            }
        }

        [Test]
        public void ShotsInsideGoal_WalkOn_WalksOntoTheBallAsBefore_ButHoldsTheWideKick()
        {
            foreach (bool walkOn in new[] { false, true })
            {
                var brain = new ScriptedFootballBrain { shotsInsideGoal = true, shotReaim = false, shotWalkOn = walkOn };
                var p = Shooter();
                p.Gate = target => !Inside(target, 0f);                  // only the wide kick is possible from here
                brain.Attack(p, Shot, ShotBall, Vector3.zero, new IFootballPlayer[] { p });
                Assert.Zero(p.Kicks, "held either way");
                Assert.AreEqual("Walk", p.Last);
                bool onto = Vector3.Distance(brain.targets[p], ShotBall) < 0.01f;
                Assert.AreEqual(walkOn, onto, "walking onto the ball, or round it");
            }
            var taken = new ScriptedFootballBrain { shotsInsideGoal = true, shotReaim = false, shotWalkOn = true };
            var q = Shooter();                                           // any kick possible: the plan's shot, inside the mouth
            taken.Attack(q, Shot, ShotBall, Vector3.zero, new IFootballPlayer[] { q });
            Assert.AreEqual(1, q.Kicks);
            Assert.IsTrue(Inside(q.KickTarget, 0.25f));
        }

        [Test]
        public void ShotsInsideGoal_LeavesPassesAndCarriesAlone()
        {
            foreach (bool pass in new[] { true, false })
            {
                var brain = new ScriptedFootballBrain { shotsInsideGoal = true };
                var p = Shooter();
                var plan = Shot;
                plan.pass = pass;
                plan.carry = !pass;
                plan.target = ShotBall + Quaternion.Euler(0f, 40f, 0f) * Vector3.forward * 6f;       // well wide of the goal
                brain.Attack(p, plan, ShotBall, Vector3.zero, new IFootballPlayer[] { p });
                Assert.AreEqual(1, p.Kicks, $"pass {pass}");
                Assert.IsFalse(Inside(p.KickTarget, 0f));
            }
        }

        // ---- closeReceive ----

        [Test]
        public void CloseReceive_ReceivePoint_LeavesTheSlackAsBeforeByDefault_AndGoesFartherDownThePathWithLess()
        {
            Vector3 player = new Vector3(0.7f, 0f, 0.3f), velocity = Vector3.forward * 3f;
            Vector3 before = ScriptedFootballBrain.ReceivePoint(player, Vector3.zero, velocity);
            Assert.AreEqual(before, ScriptedFootballBrain.ReceivePoint(player, Vector3.zero, velocity, 0.6f));
            Vector3 close = ScriptedFootballBrain.ReceivePoint(player, Vector3.zero, velocity, 0.15f);
            Assert.Greater(close.z, before.z + 0.1f);
        }

        [Test]
        public void CloseReceive_TheReceiverWalksOnToTheBallsPath()
        {
            // a slow ball along x = 0 past a receiver 0.4 m to the side
            foreach (bool on in new[] { false, true })
            {
                var brain = new ScriptedFootballBrain { closeReceive = on };
                var receiver = new StubPlayer(Team.Blue, new Vector3(0.4f, 0f, 0f));
                brain.BeginReceive(receiver, Time.fixedTime);
                brain.Think(Team.Blue, new IFootballPlayer[] { receiver }, new Vector3(0f, 0f, -0.3f), new Vector3(0f, 0f, 0.5f));
                Assert.AreEqual("Receive", brain.decisions[receiver]);
                Assert.AreEqual(on ? "Walk" : "Stand", receiver.Last);
            }
        }

        // ---- timedReceive and the side kick-off's settings ----

        [Test]
        public void PassSettings_DefaultToTheGameAsItWas()
        {
            var go = new GameObject("PassDefaults");
            made.Add(go);
            var fresh = go.AddComponent<HumanoidMatch>();
            Assert.AreEqual(HumanoidMatch.KickOffSideX, fresh.kickOffSideX);
            Assert.AreEqual(HumanoidMatch.KickOffSideZ, fresh.kickOffSideZ);
            Assert.AreEqual(HumanoidMatch.KickOffAimZ, fresh.kickOffAimZ);
            Assert.Zero(fresh.kickOffSpeed);
            Assert.Zero(fresh.kickOffFace);
            var brain = new ScriptedFootballBrain();
            Assert.IsFalse(brain.timedReceive);
            Assert.Zero(brain.kickOffSpeed);
            Assert.Zero(brain.kickOffFace);
            brain.EnableSmoothPlay();
            Assert.IsFalse(brain.timedReceive, "smoothPlay does not switch it on");
            Assert.AreEqual(Vector3.forward, ScriptedFootballBrain.KickOffFacing(Team.Blue, 5f, 0f));
            Assert.AreEqual(Vector3.back, ScriptedFootballBrain.KickOffFacing(Team.Orange, -5f, 0f));
            foreach (float x in new[] { -5f, 5f })
                Assert.Less(ScriptedFootballBrain.KickOffFacing(Team.Orange, x, 30f).x * x, 0f, "turned toward the middle");
        }

        [Test]
        public void PassFlags_SwitchWhatTheyName()
        {
            var go = new GameObject("PassFlags");
            made.Add(go);
            var m = go.AddComponent<HumanoidMatch>();
            m.timedReceive = false;                                        // on in the game: here the flag must do it
            MatchEvalRunner.ApplyFlags(m, "recv");
            Assert.IsTrue(m.timedReceive);
            Assert.AreEqual(ScriptedFootballBrain.ReceiveModel.Measured, m.Brain.receiveModel);
            Assert.Zero(m.Brain.receiveModel.margin, "recv alone is what was tested: the drill's best margin");
            MatchEvalRunner.ApplyFlags(m, "recv=1.2/0.3/0.4/0.05/0.1,kospot=5/4,koaim=2.5,kospeed=8,koface=20");
            Assert.AreEqual(1.2f, m.Brain.receiveModel.pace, 1e-6f);
            Assert.AreEqual(0.3f, m.Brain.receiveModel.delay, 1e-6f);
            Assert.AreEqual(0.4f, m.Brain.receiveModel.reach, 1e-6f);
            Assert.AreEqual(0.05f, m.Brain.receiveModel.margin, 1e-6f);
            Assert.AreEqual(0.1f, m.Brain.receiveModel.stop, 1e-6f);
            Assert.AreEqual(5f, m.kickOffSideX, 1e-6f);
            Assert.AreEqual(4f, m.kickOffSideZ, 1e-6f);
            Assert.AreEqual(2.5f, m.kickOffAimZ, 1e-6f);
            Assert.AreEqual(8f, m.kickOffSpeed, 1e-6f);
            Assert.AreEqual(20f, m.kickOffFace, 1e-6f);
        }

        // ---- one team against the other ----

        [Test]
        public void TimedReceive_ForOneTeamOnly_TheOtherReceivesAsBefore()
        {
            var fresh = new ScriptedFootballBrain();
            Assert.IsNull(fresh.timedReceiveTeam, "both teams by default");
            Vector3 at = new Vector3(5.5f, 0f, -1.5f), velocity = Vector3.right * 4f;
            foreach (Team team in new[] { Team.Blue, Team.Orange })
            {
                var brain = new ScriptedFootballBrain { timedReceive = true, timedReceiveTeam = Team.Blue };
                var receiver = new StubPlayer(team, at);
                brain.BeginReceive(receiver, Time.fixedTime);
                brain.Think(team, new IFootballPlayer[] { receiver }, Vector3.zero, velocity);
                Assert.AreEqual(team == Team.Blue ? "Stand" : "Walk", receiver.Last, team.ToString());
            }
        }

        [Test]
        public void TeamFlags_RecvTeam_NamesOneTeam_AndSplitGivesTheRedPoliciesTheirOwnName()
        {
            var go = new GameObject("TeamFlags");
            made.Add(go);
            var m = go.AddComponent<HumanoidMatch>();
            MatchEvalRunner.ApplyFlags(m, "recv");
            Assert.IsNull(m.Brain.timedReceiveTeam);
            MatchEvalRunner.ApplyFlags(m, "recvteam=red");
            Assert.AreEqual(Team.Orange, m.Brain.timedReceiveTeam);
            MatchEvalRunner.ApplyFlags(m, "recvteam=white");
            Assert.AreEqual(Team.Blue, m.Brain.timedReceiveTeam);
            Assert.Throws<ArgumentException>(() => MatchEvalRunner.ApplyFlags(m, "recvteam=blue"));

            var off = new GameObject("Players");
            off.SetActive(false);                                       // no Awake: only the parts the flag reads
            made.Add(off);
            foreach (Team team in new[] { Team.Blue, Team.Orange })
            {
                var holder = new GameObject(team.ToString());
                holder.transform.SetParent(off.transform);               // before AddComponent, or Awake runs
                var player = holder.AddComponent<HumanoidPlayer>();
                player.team = team;
                var walk = new GameObject("Walk");
                var kick = new GameObject("Kick");
                walk.transform.SetParent(player.transform);
                kick.transform.SetParent(player.transform);
                player.walker = walk.AddComponent<HumanoidAgent>();
                player.kicker = kick.AddComponent<HumanoidKickAgent>();
                m.players.Add(player);
            }
            Func<HumanoidPlayer, int[]> ids = p => new[] { p.walker.GetComponent<BehaviorParameters>().TeamId,
                                                          p.kicker.GetComponent<BehaviorParameters>().TeamId };
            MatchEvalRunner.ApplyFlags(m, "recv,steady");
            CollectionAssert.AreEqual(new[] { 0, 0 }, ids(m.players[1]), "without split nobody changes");
            MatchEvalRunner.ApplyFlags(m, "split");
            CollectionAssert.AreEqual(new[] { 0, 0 }, ids(m.players[0]));
            CollectionAssert.AreEqual(new[] { 1, 1 }, ids(m.players[1]));
            m.players.Clear();
        }

        [UnityTest]
        public IEnumerator TeamCounts_ShareTheMatchCountsBetweenTheTeams()
        {
            MakeMatch();
            match.kickOffPass = match.kickOffSide = true;
            blue1.KickPossible = true;
            yield return Seconds(0.45f);
            match.ReportTouch(blue1);
            match.ReportTouch(blue2);                                    // the white kick-off pass, completed
            Passed(orange1, orange2);
            var kicked = typeof(HumanoidMatch).GetMethod("OnKickEnded", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            kicked.Invoke(match, new object[] { orange2, new KickOutcome { touched = true, pass = true, score = 0.5f } });
            kicked.Invoke(match, new object[] { orange2, new KickOutcome { touched = true, score = 0.25f, ballVelocity = Vector3.back * 7f } });
            blue1.Down = true;
            yield return Seconds(0.1f);
            blue1.Down = false;
            yield return Seconds(0.6f);
            match.ReportTouch(orange1);                                  // red puts it into its own goal (white attacks +z)
            match.ball.ResetTo(new Vector3(0f, 0.11f, HumanoidPitch.HalfLength + 0.5f));
            yield return Seconds(0.1f);

            HumanoidMatchStats s = match.Stats;
            Assert.AreEqual(new[] { 1, 0, 0, 1 }, new[] { s.white.goals, s.red.goals, s.white.ownGoals, s.red.ownGoals });
            Assert.AreEqual(new[] { 1, 1, 0, 0 }, new[] { s.white.kickOffPasses, s.white.kickOffPassesCompleted, s.red.kickOffPasses, s.red.kickOffPassesCompleted });
            Assert.AreEqual(new[] { 0, 1 }, new[] { s.white.passesCompleted, s.red.passesCompleted });
            Assert.AreEqual(new[] { 2, 2, 1, 1 }, new[] { s.red.kicks, s.red.kicksTouched, s.red.passes, s.red.shots });
            Assert.AreEqual(1, s.red.shotsOnTarget, "toward -z, red's side to attack");
            Assert.AreEqual(0.75f, s.red.kickScoreSum, 1e-6f);
            Assert.AreEqual(new[] { 1, 0 }, new[] { s.white.falls, s.red.falls });
            Assert.AreEqual(s.whiteGoals, s.white.goals);
            Assert.AreEqual(s.ownGoals, s.white.ownGoals + s.red.ownGoals);
            Assert.AreEqual(s.passesCompleted, s.white.passesCompleted + s.red.passesCompleted);
            Assert.AreEqual(s.kicks, s.white.kicks + s.red.kicks);
            Assert.AreEqual(s.shots, s.white.shots + s.red.shots);
            Assert.AreEqual(s.falls, s.white.falls + s.red.falls);
        }

        [Test]
        public void RollDistance_AndRollTime_AreEachOthersInverse_AndTheBallStops()
        {
            foreach (float speed in new[] { 2f, 5f, 8f })
            {
                float far = ScriptedFootballBrain.RollDistance(speed, 100f);
                Assert.AreEqual(far, ScriptedFootballBrain.RollDistance(speed, 50f), 1e-4f, "at rest");
                foreach (float share in new[] { 0.1f, 0.5f, 0.9f })
                    Assert.AreEqual(share * far, ScriptedFootballBrain.RollDistance(speed, ScriptedFootballBrain.RollTime(speed, share * far)), 1e-3f);
                Assert.IsTrue(float.IsPositiveInfinity(ScriptedFootballBrain.RollTime(speed, far + 0.1f)));
                Assert.Less(ScriptedFootballBrain.RollDistance(speed, 1f), speed);
            }
        }

        [Test]
        public void TimedReceive_AStandingReceiverWaitsForASlowBall_AndWalksForAFastOne()
        {
            // the receiver 5.5 m along the ball's line and 1.5 m to the side, facing across it
            Vector3 at = new Vector3(5.5f, 0f, -1.5f);
            var model = ScriptedFootballBrain.ReceiveModel.Measured;
            Assert.IsFalse(ScriptedFootballBrain.TimedReceive(at, Vector3.forward, true, Vector3.zero, Vector3.right * 4f, model, out Vector3 meet), "slow: wait");
            Assert.AreEqual(5.5f, meet.x, 1e-3f);
            Assert.AreEqual(0f, meet.z, 1e-3f, "where the line crosses its way");
            Assert.IsTrue(ScriptedFootballBrain.TimedReceive(at, Vector3.forward, true, Vector3.zero, Vector3.right * 7.2f, model, out Vector3 through), "fast: go");
            Assert.AreEqual(5.5f, through.x, 1e-3f, "straight on");
            Assert.Greater(through.z, 0.5f, "through the line");
            // already walking, it cannot wait: it is sent farther down the path
            Assert.IsTrue(ScriptedFootballBrain.TimedReceive(at, Vector3.forward, false, Vector3.zero, Vector3.right * 4f, model, out Vector3 turned));
            Assert.AreEqual(0f, turned.z, 1e-3f, "onto the ball's line");
            // a ball that stops short: walk to it
            Assert.IsTrue(ScriptedFootballBrain.TimedReceive(at, Vector3.forward, true, Vector3.zero, Vector3.right * 2f, model, out Vector3 rest));
            Assert.Less(rest.x, 5f);
        }

        [Test]
        public void TimedReceive_Off_ChangesNothing_On_HoldsTheReceiver()
        {
            Vector3 at = new Vector3(5.5f, 0f, -1.5f), velocity = Vector3.right * 4f;
            foreach (bool on in new[] { false, true })
            {
                var brain = new ScriptedFootballBrain { timedReceive = on };
                var receiver = new StubPlayer(Team.Blue, at);
                brain.BeginReceive(receiver, Time.fixedTime);
                brain.Think(Team.Blue, new IFootballPlayer[] { receiver }, Vector3.zero, velocity);
                Assert.AreEqual("Receive", brain.decisions[receiver]);
                Assert.AreEqual(on ? "Stand" : "Walk", receiver.Last);
                if (!on) Assert.Less(Vector3.Distance(brain.targets[receiver], ScriptedFootballBrain.ReceivePoint(at, Vector3.zero, velocity)), 1e-3f, "as before");
            }
        }

        [UnityTest]
        public IEnumerator KickOffSettings_MoveTheReceiverAndTheAim_AndAskTheSpeed()
        {
            MakeMatch();
            match.kickOffPass = match.kickOffSide = true;
            match.kickOffSideX = 5f; match.kickOffSideZ = 4f; match.kickOffAimZ = 2.5f; match.kickOffSpeed = 8f; match.kickOffFace = 30f;
            yield return null;                                          // Start: the first kick-off (Blue), side +1
            Assert.AreEqual(5f, blue2.Position.x, 1e-3f);
            Assert.AreEqual(-4f, blue2.Position.z, 1e-3f);
            Assert.AreEqual(-30f, Mathf.DeltaAngle(0f, blue2.Yaw), 1e-2f, "turned toward the middle");
            Assert.AreEqual(new Vector3(5f, 0f, -2.5f), match.KickOffAim.Value);
            blue1.KickPossible = true;
            yield return Seconds(0.3f);
            Assert.AreEqual(8f, blue1.KickSpeed, 1e-3f);
            Assert.AreEqual(-30f, Mathf.DeltaAngle(0f, blue2.SteeredTo.Value), 1e-2f);
        }

        [UnityTest]
        public IEnumerator KickOffDrill_PlaysKickOffAfterKickOff_AndWritesHowEachEnded()
        {
            MakeMatch();
            match.kickOffPass = match.kickOffSide = true;
            blue1.KickPossible = true;
            var drill = match.gameObject.AddComponent<KickOffDrill>();
            drill.match = match;
            drill.path = Path.Combine(Application.temporaryCachePath, "kickoff_drill_test.csv");
            drill.trials = 3;
            yield return Seconds(0.45f);
            match.ReportTouch(blue1);
            match.ReportTouch(blue2);                                   // completed
            yield return Seconds(0.1f);
            Assert.AreEqual(MatchPhase.KickOff, match.Phase, "the next one");
            yield return Seconds(0.45f);
            match.ReportTouch(blue1);
            match.ReportTouch(orange1);                                 // lost
            yield return Seconds(0.55f);
            yield return Seconds(KickOffDrill.Limit + 0.3f);            // the third (Orange, whose players cannot kick): nobody asked
            Assert.IsTrue(drill.Done);
            string[] rows = File.ReadAllLines(drill.path);
            File.Delete(drill.path);
            Assert.AreEqual(KickOffDrill.Header, rows[0]);
            Assert.AreEqual(5, rows.Length);
            Assert.AreEqual("DONE", rows[4]);
            string[] first = rows[1].Split(','), second = rows[2].Split(','), third = rows[3].Split(',');
            Assert.AreEqual(new[] { "Blue", "1", "1", "completed" }, new[] { first[1], first[2], first[3], first[6] });
            Assert.AreEqual(new[] { "Blue", "-1", "1", "lost" }, new[] { second[1], second[2], second[3], second[6] });
            Assert.AreEqual(new[] { "Orange", "1", "0", "nokick" }, new[] { third[1], third[2], third[3], third[6] });
        }

        // ---- after our own touch: restApproach, tightLoop, and the first-touch counts ----

        static ScriptedFootballBrain.KickPlan North() => new ScriptedFootballBrain.KickPlan { target = new Vector3(0f, 0f, 20f), speed = 5f };

        /// <summary>Where the brain sends a player after `toucher` (the player itself when null) touched the ball.</summary>
        static Vector3 SentTo(ScriptedFootballBrain brain, Team team, Vector3 at, Vector3 ball, Vector3 velocity, IFootballPlayer toucher = null)
        {
            var p = new StubPlayer(team, at);
            brain.Contact(toucher ?? p, Time.fixedTime);
            brain.Attack(p, North(), ball, velocity, new IFootballPlayer[] { p });
            return brain.targets[p];
        }

        [Test]
        public void RestingPlace_IsWhereAFreeBallSlowsEnoughToBeKicked()
        {
            Vector3 rest = ScriptedFootballBrain.RestingPlace(Vector3.zero, Vector3.forward * 2f, 0.3f);
            Assert.AreEqual(1.7f / ScriptedFootballBrain.FreeRollPerSpeed, rest.z, 1e-3f);
            Assert.AreEqual(Vector3.one, ScriptedFootballBrain.RestingPlace(Vector3.one, Vector3.forward * 0.2f, 0.3f));
        }

        [Test]
        public void OurBodyTouch_IsATouchOfOurOwnTeam_NotAKick()
        {
            var brain = new ScriptedFootballBrain();
            var p = new StubPlayer(Team.Blue, Vector3.zero);
            brain.Contact(p, Time.fixedTime);
            Assert.IsTrue(brain.OurBodyTouch(Team.Blue));
            Assert.IsFalse(brain.OurBodyTouch(Team.Orange));
            p.Busy = true;
            brain.Contact(p, Time.fixedTime);
            Assert.IsFalse(brain.OurBodyTouch(Team.Blue), "a kick");
        }

        [Test]
        public void RestApproach_WaitsBehindWhereTheBallWillStop_ForTheTeamSwitchedOnOnly()
        {
            var fresh = new ScriptedFootballBrain();
            Assert.IsFalse(fresh.restApproach || fresh.tightLoop, "off by default");
            Vector3 at = new Vector3(0f, 0f, -4f), velocity = Vector3.forward * 2.5f;
            float rest = 2.2f / ScriptedFootballBrain.FreeRollPerSpeed;
            foreach (Team team in new[] { Team.Blue, Team.Orange })
            {
                Vector3 plain = SentTo(new ScriptedFootballBrain(), team, at, Vector3.zero, velocity);
                var brain = new ScriptedFootballBrain { restApproach = true, restApproachTeam = Team.Blue };
                Vector3 sent = SentTo(brain, team, at, Vector3.zero, velocity);
                if (team == Team.Blue) Assert.AreEqual(rest - brain.restBack, sent.z, 1e-3f);
                else Assert.AreEqual(plain, sent, "the other team walks as before");
                var theirs = new StubPlayer(team.Other(), Vector3.zero);
                Assert.AreEqual(plain, SentTo(brain, team, at, Vector3.zero, velocity, theirs), "not after an opponent's touch");
            }
        }

        [Test]
        public void TightLoop_GoesRoundCloserAfterOurTouch_ForTheTeamSwitchedOnOnly()
        {
            Vector3 at = new Vector3(1f, 0f, 6f), velocity = Vector3.forward * 0.5f;          // beyond the ball: the wrong side
            foreach (Team team in new[] { Team.Blue, Team.Orange })
            {
                var brain = new ScriptedFootballBrain { tightLoop = true, tightLoopTeam = Team.Blue };
                Vector3 sent = SentTo(brain, team, at, Vector3.zero, velocity);
                float back = team == Team.Blue ? brain.tightBack : brain.goRoundBack;
                float aside = team == Team.Blue ? ScriptedFootballBrain.TightAside * brain.tightBack : brain.goRoundSide;
                Assert.AreEqual(0.75f - back, sent.z, 1e-3f, team.ToString());
                Assert.AreEqual(aside, sent.x, 1e-3f, team.ToString());
            }
        }

        [Test]
        public void RestAndTightFlags_SwitchWhatTheyName()
        {
            var go = new GameObject("TouchFlags");
            made.Add(go);
            var m = go.AddComponent<HumanoidMatch>();
            MatchEvalRunner.ApplyFlags(m, "rest=3,restteam=red,tight");
            Assert.IsTrue(m.Brain.restApproach && m.Brain.tightLoop);
            Assert.AreEqual(3f, m.Brain.restBack, 1e-6f);
            Assert.AreEqual(Team.Orange, m.Brain.restApproachTeam);
            Assert.IsNull(m.Brain.tightLoopTeam);
            MatchEvalRunner.ApplyFlags(m, "tight=3.5,tightteam=white");
            Assert.AreEqual(3.5f, m.Brain.tightBack, 1e-6f);
            Assert.AreEqual(Team.Blue, m.Brain.tightLoopTeam);
            Assert.Throws<ArgumentException>(() => MatchEvalRunner.ApplyFlags(m, "restteam=blue"));
        }

        [UnityTest]
        public IEnumerator FirstTouchCounts_CountWhatFollows_OnceTheirEightSecondsAreOver()
        {
            MakeMatch();
            yield return Seconds(0.4f);
            Passed(blue1, blue2);                                        // white's first touch: a completed pass
            yield return Seconds(0.6f);
            blue2.Busy = true;
            match.ReportTouch(blue2);                                    // and its own kick after it, on target
            blue2.Busy = false;
            var kicked = typeof(HumanoidMatch).GetMethod("OnKickEnded", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            kicked.Invoke(match, new object[] { blue2, new KickOutcome { touched = true, ballVelocity = Vector3.forward * 7f } });
            match.ReportTouch(orange1);                                  // red's first touch: the ball won, nothing follows
            Assert.AreEqual(0, match.Stats.white.firstTouches, "not counted before its 8 s");
            yield return Seconds(HumanoidMatch.FirstTouchKickWithin + 0.3f);
            TeamStats w = match.Stats.white, r = match.Stats.red;
            Assert.AreEqual(new[] { 1, 1, 1, 1, 0 }, new[] { w.firstTouches, w.firstTouchKicks, w.firstTouchKept, w.firstTouchOnFor, w.firstTouchOnAgainst });
            Assert.AreEqual(new[] { 1, 0, 0, 0 }, new[] { r.firstTouches, r.firstTouchKicks, r.firstTouchKept, r.firstTouchOnFor });

            match.ReportTouch(blue1);                                    // white wins it back ...
            match.DropBall();                                            // ... and play stops: a kick after that is not its sequel
            yield return Seconds(0.6f);
            blue1.Busy = true;
            match.ReportTouch(blue1);
            blue1.Busy = false;
            Assert.AreEqual(new[] { 2, 1 }, new[] { w.firstTouches, w.firstTouchKicks });
        }

        [UnityTest]
        public IEnumerator MovementCounts_AddUpWalkedMetres_AndTeamMatesTogether()
        {
            MakeMatch();
            yield return Seconds(0.4f);
            blue1.Position = new Vector3(0f, 0f, -5f);
            blue2.Position = new Vector3(1f, 0f, -5f);
            yield return Seconds(0.1f);
            float walked = match.Stats.white.walked, together = match.Stats.white.together, apart = match.Stats.red.together;
            blue1.Position += new Vector3(0.1f, 0f, 0f);
            blue2.Position += new Vector3(3f, 0f, 0f);                   // a placement, not a walk
            yield return Seconds(0.2f);
            Assert.AreEqual(0.1f, match.Stats.white.walked - walked, 1e-3f);
            Assert.Greater(together, 0f);
            Assert.AreEqual(apart, match.Stats.red.together, 1e-6f, "red's two stand apart");
        }

        // ---- the what-if measurements (they cheat with the ball, never a game feature) and the 15 s first-touch count ----

        /// <summary>A match in play, with these flags; the ball at `at`.</summary>
        IEnumerator InPlay(string flags, Vector3 at)
        {
            MakeMatch();
            MatchEvalRunner.ApplyFlags(match, flags);
            yield return Seconds(0.4f);
            Assert.AreEqual(MatchPhase.Playing, match.Phase);
            match.ball.ResetTo(at);
        }

        /// <summary>Orange touches, then `by` wins the ball: its counted first touch. The ball then rolls with this velocity.</summary>
        void WinsBall(StubPlayer by, Vector3 velocity)
        {
            match.ReportTouch(by.Team == Team.Blue ? orange1 : blue1);
            match.ReportTouch(by);
            match.ball.Rb.linearVelocity = velocity;
        }

        Vector3 Velocity => match.ball.Rb.linearVelocity;
        static Vector3 Spot => new Vector3(0f, 0.11f, 0f);

        [Test]
        public void WhatIfs_AreOffByDefault_AndNotSerialized_AndTheFlagsSwitchWhatTheyName()
        {
            var go = new GameObject("WhatIfFlags");
            made.Add(go);
            var m = go.AddComponent<HumanoidMatch>();
            Assert.AreEqual(HumanoidMatch.WhatIf.None, m.whatIf);
            Assert.IsNull(m.whatIfTeam);
            Assert.Zero(m.Brain.whatIfKickRoll);
            Assert.IsNull(m.Brain.whatIfKickRollTeam);
            foreach (Team team in new[] { Team.Blue, Team.Orange }) Assert.AreEqual(0.3f, m.Brain.KickSpeedLimit(team), 1e-6f);
            foreach (string field in new[] { "whatIf", "whatIfValue", "whatIfTeam" })
                Assert.IsTrue(typeof(HumanoidMatch).GetField(field).IsNotSerialized, field);
            MatchEvalRunner.ApplyFlags(m, "recv,smooth");
            Assert.AreEqual(HumanoidMatch.WhatIf.None, m.whatIf, "no other flag switches them on");
            Assert.Zero(m.Brain.whatIfKickRoll);

            MatchEvalRunner.ApplyFlags(m, "whatif=dead");
            Assert.AreEqual(HumanoidMatch.WhatIf.Dead, m.whatIf);
            MatchEvalRunner.ApplyFlags(m, "whatif=place:2,whatifteam=red");
            Assert.AreEqual(HumanoidMatch.WhatIf.Place, m.whatIf);
            Assert.AreEqual(2f, m.whatIfValue, 1e-6f);
            Assert.AreEqual(Team.Orange, m.whatIfTeam);
            MatchEvalRunner.ApplyFlags(m, "whatif=ahead:1,kickroll=1.2,kickrollteam=white");
            Assert.AreEqual(HumanoidMatch.WhatIf.Ahead, m.whatIf);
            Assert.AreEqual(1f, m.whatIfValue, 1e-6f);
            Assert.AreEqual(1.2f, m.Brain.KickSpeedLimit(Team.Blue), 1e-6f);
            Assert.AreEqual(0.3f, m.Brain.KickSpeedLimit(Team.Orange), 1e-6f);
            Assert.Throws<ArgumentException>(() => MatchEvalRunner.ApplyFlags(m, "whatif=stop"));
            Assert.Throws<ArgumentException>(() => MatchEvalRunner.ApplyFlags(m, "whatifteam=blue"));
            Assert.Throws<ArgumentException>(() => MatchEvalRunner.ApplyFlags(m, "kickrollteam=blue"));
        }

        [UnityTest]
        public IEnumerator WhatIfs_Off_LeaveTheBallAlone()
        {
            yield return InPlay("", Spot);
            WinsBall(blue1, Vector3.right * 0.8f);
            yield return Seconds(0.3f);
            Assert.AreEqual(Vector3.right * 0.8f, Velocity);
            StrikeStarts(Team.Blue);
            Assert.AreEqual(Vector3.right * 0.8f, Velocity, "a kick start changes nothing either");
            TeamStats w = match.Stats.white;
            Assert.AreEqual(new[] { 0, 0, 0, 0, 0 }, new[] { w.whatIfs, w.whatIfDropped, w.whatIfCut, w.whatIfCutOwn, w.rollingKicks });
        }

        [UnityTest]
        public IEnumerator RollKick_LeavesTheBallAlone_AndCountsItsKicksOfARollingBall_AlsoBesideTheCheat()
        {
            yield return InPlay("rollkick=1.2,rollkickteam=white,kickroll=1.2,kickrollteam=red", Spot);
            match.ball.Rb.linearVelocity = Vector3.right * 0.8f;
            StrikeStarts(Team.Blue);
            Assert.AreEqual(Vector3.right * 0.8f, Velocity, "rollkick never touches the ball");
            Assert.AreEqual(1, match.Stats.white.rollingKicks);
            Assert.AreEqual(0.8f, match.Stats.white.rollingKickSpeed, 1e-4f);
            match.ball.Rb.linearVelocity = Vector3.right * 0.2f;
            StrikeStarts(Team.Blue);
            Assert.AreEqual(1, match.Stats.white.rollingKicks, "a ball the game would have kicked anyway is not counted");
            match.ball.Rb.linearVelocity = Vector3.right * 0.8f;
            StrikeStarts(Team.Orange);
            Assert.AreEqual(Vector3.zero, Velocity, "the other team's what-if cheat still stops the ball");
        }

        [UnityTest]
        public IEnumerator WhatIfDead_StopsTheBallATenthOfASecondAfterTheFirstTouch_Once()
        {
            yield return InPlay("whatif=dead", Spot);
            WinsBall(blue1, Vector3.right * 1.5f);
            yield return Seconds(HumanoidMatch.WhatIfDelay - 0.04f);
            Assert.AreEqual(1.5f, Velocity.magnitude, 1e-4f, "not yet");
            yield return Seconds(0.1f);
            Assert.AreEqual(0f, Velocity.magnitude, 1e-4f);
            Assert.AreEqual(0f, match.ball.Rb.angularVelocity.magnitude, 1e-4f);
            match.ball.Rb.linearVelocity = Vector3.right;
            yield return Seconds(0.3f);
            Assert.AreEqual(1f, Velocity.magnitude, 1e-4f, "once per first touch");
            Assert.AreEqual(1, match.Stats.white.whatIfs);
            Assert.AreEqual(0f, match.Stats.white.whatIfSpeed, 1e-3f);
        }

        [UnityTest]
        public IEnumerator WhatIfPlace_RollsTowardTheOpponentsGoal_AndStopsTwoMetresOn()
        {
            foreach (Team team in new[] { Team.Blue, Team.Orange })
            {
                Destroy();
                Vector3 from = new Vector3(3f, 0.11f, 1f);
                yield return InPlay("whatif=place:2", from);
                Vector3 toGoal = ScriptedFootballBrain.Flat(ScriptedFootballBrain.GoalOf(team) - from).normalized;
                WinsBall(team == Team.Blue ? blue1 : orange1, Vector3.right);
                yield return Seconds(HumanoidMatch.WhatIfDelay + 0.06f);
                Assert.Greater(Vector3.Dot(Velocity.normalized, toGoal), 0.999f, team.ToString());
                Assert.AreEqual(1.95f, Velocity.magnitude, 0.06f);
                Assert.Greater(Vector3.Dot(match.ball.Rb.angularVelocity, Vector3.Cross(Vector3.up, toGoal)), 10f, "spinning as it rolls");
                yield return Seconds(1f);
                Assert.AreEqual(0.95f, Velocity.magnitude, 0.08f, "1 m/s slower each second");
                yield return Seconds(1.2f);
                Assert.AreEqual(0f, Velocity.magnitude, 1e-3f);
                Vector3 moved = ScriptedFootballBrain.Flat(match.ball.Rb.position - from);
                Assert.AreEqual(2f, moved.magnitude, 0.1f);
                Assert.Greater(Vector3.Dot(moved.normalized, toGoal), 0.999f);
            }
        }

        [UnityTest]
        public IEnumerator WhatIfPlace_KeepsTheRestingPlaceAMetreInsideTheLines()
        {
            Vector3 from = new Vector3(0f, 0.11f, HumanoidPitch.HalfLength - 1.5f);
            yield return InPlay("whatif=place:2", from);
            WinsBall(blue1, Vector3.zero);
            yield return Seconds(1.6f);
            Assert.AreEqual(0f, Velocity.magnitude, 1e-3f);
            Assert.AreEqual(HumanoidPitch.HalfLength - HumanoidMatch.WhatIfPitchMargin, match.ball.Rb.position.z, 0.05f);
        }

        [UnityTest]
        public IEnumerator WhatIfAhead_SendsTheBallOnAtOneMetreASecond_AndLeavesIt()
        {
            yield return InPlay("whatif=ahead:1", Spot);
            WinsBall(orange1, Vector3.right * 2f);
            yield return Seconds(HumanoidMatch.WhatIfDelay + 0.06f);
            Assert.AreEqual(1f, Velocity.magnitude, 1e-3f);
            Assert.AreEqual(-1f, Velocity.z, 1e-3f, "red attacks -z");
            match.ball.Rb.linearVelocity = Vector3.right * 0.5f;
            yield return Seconds(0.3f);
            Assert.AreEqual(Vector3.right * 0.5f, Velocity, "left to the physics");
        }

        [UnityTest]
        public IEnumerator WhatIf_IsDropped_WhenAnotherTouchesOrPlayStopsFirst_AndARollEndsAtATouch()
        {
            yield return InPlay("whatif=place:2", Spot);
            WinsBall(blue1, Vector3.right);
            match.ReportTouch(blue2);                                   // someone else, before the 0.1 s
            yield return Seconds(0.3f);
            Assert.AreEqual(Vector3.right, Velocity, "dropped");
            Assert.AreEqual(1, match.Stats.white.whatIfDropped);
            Assert.Zero(match.Stats.white.whatIfs);

            WinsBall(blue1, Vector3.right);
            match.DropBall();                                           // a restart before the 0.1 s
            yield return Seconds(0.3f);
            Assert.AreEqual(0f, Velocity.magnitude, 1e-4f);
            Assert.AreEqual(2, match.Stats.white.whatIfDropped);

            yield return Seconds(0.3f);
            WinsBall(blue1, Vector3.right);
            match.ball.ResetTo(new Vector3(HumanoidPitch.HalfWidth + 1f, 0.11f, 0f));       // out before the 0.1 s
            yield return Seconds(0.3f);
            Assert.AreEqual(0f, Velocity.magnitude, 1e-4f);
            Assert.AreEqual(3, match.Stats.white.whatIfDropped);

            yield return Seconds(0.3f);
            WinsBall(blue1, Vector3.right);
            yield return Seconds(0.3f);
            match.ReportTouch(blue2);                                   // a touch during the roll
            match.ball.Rb.linearVelocity = Vector3.right * 0.5f;
            yield return Seconds(0.3f);
            Assert.AreEqual(Vector3.right * 0.5f, Velocity, "the roll has ended");
            Assert.AreEqual(1, match.Stats.white.whatIfs);
            Assert.AreEqual(1, match.Stats.white.whatIfCut);
        }

        [UnityTest]
        public IEnumerator WhatIfTeam_LeavesTheOtherTeamsTouchesAlone()
        {
            yield return InPlay("whatif=dead,whatifteam=red", Spot);
            WinsBall(blue1, Vector3.right);
            yield return Seconds(0.3f);
            Assert.AreEqual(Vector3.right, Velocity, "white as before");
            WinsBall(orange1, Vector3.right);
            yield return Seconds(0.3f);
            Assert.AreEqual(0f, Velocity.magnitude, 1e-4f);
            Assert.AreEqual(new[] { 0, 1 }, new[] { match.Stats.white.whatIfs, match.Stats.red.whatIfs });
        }

        [UnityTest]
        public IEnumerator WhatIf_TheFirstTouchersOwnBodyDoesNotActOnTheBall_UntilItIsClear()
        {
            yield return InPlay("whatif=dead", Spot);
            var go = new GameObject("Leg");
            made.Add(go);
            go.transform.position = new Vector3(5f, 0.11f, 0f);
            var leg = go.AddComponent<BoxCollider>();
            leg.size = Vector3.one * 0.3f;
            var mine = match.ball.GetComponent<Collider>();
            match.whatIfBody = p => p == blue1 ? new Collider[] { leg } : null;
            WinsBall(blue1, Vector3.right);
            Assert.IsFalse(Physics.GetIgnoreCollision(mine, leg), "not before the what-if");
            yield return Seconds(HumanoidMatch.WhatIfDelay + 0.1f);
            Assert.IsTrue(Physics.GetIgnoreCollision(mine, leg));
            go.transform.position = match.ball.Rb.position;              // the leg walks over the ball
            yield return Seconds(HumanoidMatch.WhatIfOwnBodySeconds + 0.2f);
            Assert.IsTrue(Physics.GetIgnoreCollision(mine, leg), "not restored inside the ball");
            Assert.AreEqual(0f, Velocity.magnitude, 1e-4f, "and the ball is not pushed");
            go.transform.position = new Vector3(5f, 0.11f, 0f);
            yield return Seconds(0.1f);
            Assert.IsFalse(Physics.GetIgnoreCollision(mine, leg), "restored once clear");

            foreach (bool kick in new[] { false, true })                 // a stoppage and a kick start restore it at once
            {
                WinsBall(blue1, Vector3.right);
                yield return Seconds(HumanoidMatch.WhatIfDelay + 0.1f);
                Assert.IsTrue(Physics.GetIgnoreCollision(mine, leg));
                if (kick) StrikeStarts(Team.Blue); else match.DropBall();
                Assert.IsFalse(Physics.GetIgnoreCollision(mine, leg), kick ? "kick" : "drop ball");
                yield return Seconds(0.6f);
            }
        }

        /// <summary>The match's own handler of a kick starting, as a humanoid of this team raises it.</summary>
        void StrikeStarts(Team team)
        {
            var go = new GameObject("Striker");
            go.SetActive(false);                                        // no Awake: only its team is read
            made.Add(go);
            var p = go.AddComponent<HumanoidPlayer>();
            p.team = team;
            typeof(HumanoidMatch).GetMethod("StrikeStarted", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
                .Invoke(match, new object[] { p, false, false });
        }

        [Test]
        public void KickRoll_LetsTheBrainKickARollingBall_UpToItsSpeed_ForTheTeamNamedOnly()
        {
            var plan = new ScriptedFootballBrain.KickPlan { target = new Vector3(0f, 0f, 20f), speed = 5f };
            foreach (var setup in new[] { (roll: 0f, only: (Team?)null, team: Team.Blue, speed: 0.8f, kicks: 0), (roll: 0f, only: (Team?)null, team: Team.Blue, speed: 0.2f, kicks: 1),
                                          (roll: 1.2f, only: (Team?)null, team: Team.Blue, speed: 0.8f, kicks: 1), (roll: 1.2f, only: (Team?)null, team: Team.Orange, speed: 1.3f, kicks: 0),
                                          (roll: 1.2f, only: (Team?)Team.Blue, team: Team.Blue, speed: 0.8f, kicks: 1), (roll: 1.2f, only: (Team?)Team.Blue, team: Team.Orange, speed: 0.8f, kicks: 0) })
            {
                var brain = new ScriptedFootballBrain { whatIfKickRoll = setup.roll, whatIfKickRollTeam = setup.only };
                var p = new StubPlayer(setup.team, new Vector3(0f, 0f, -2f)) { KickPossible = true };
                brain.Attack(p, plan, Vector3.zero, Vector3.right * setup.speed, new IFootballPlayer[] { p });
                Assert.AreEqual(setup.kicks, p.Kicks, setup.ToString());
            }
        }

        [UnityTest]
        public IEnumerator KickRoll_StopsTheBallAsTheKickStarts_ForTheTeamNamedOnly()
        {
            yield return InPlay("kickroll=1.2,kickrollteam=white", Spot);
            match.ball.Rb.linearVelocity = Vector3.right * 0.8f;
            StrikeStarts(Team.Orange);
            Assert.AreEqual(Vector3.right * 0.8f, Velocity, "the other team");
            match.ball.Rb.angularVelocity = Vector3.back * 7f;
            StrikeStarts(Team.Blue);
            Assert.AreEqual(Vector3.zero, Velocity, "in the same step");
            Assert.AreEqual(Vector3.zero, match.ball.Rb.angularVelocity);
            yield return Seconds(0.1f);
            TeamStats w = match.Stats.white;
            Assert.AreEqual(1, w.rollingKicks);
            Assert.AreEqual(0.8f, w.rollingKickSpeed, 1e-3f);
            Assert.AreEqual(0f, w.rollingKickAfter, 1e-3f);
            Assert.Zero(match.Stats.red.rollingKicks);
            match.ball.Rb.linearVelocity = Vector3.right * 0.2f;        // one the game may kick as it is
            StrikeStarts(Team.Blue);
            Assert.AreEqual(Vector3.right * 0.2f, Velocity);
            Assert.AreEqual(1, w.rollingKicks);
        }

        [UnityTest]
        public IEnumerator FirstTouchKickWithin15Seconds_IsCountedBeside_The8SecondCount()
        {
            Assert.AreEqual(15f, HumanoidMatch.FirstTouchLongKickWithin);
            yield return InPlay("", Spot);
            float was = Time.timeScale;
            Time.timeScale = 5f;
            try
            {
                WinsBall(blue1, Vector3.zero);                          // white's first touch, kicked 11 s later
                yield return Seconds(11f);
                TeamStats w = match.Stats.white;
                Assert.AreEqual(new[] { 1, 0, 0, 0 }, new[] { w.firstTouches, w.firstTouchKicks, w.firstTouches15, w.firstTouchKicks15 }, "the 8 s are over, the 15 not");
                blue1.Busy = true;
                match.ReportTouch(blue1);
                blue1.Busy = false;
                yield return Seconds(HumanoidMatch.FirstTouchLongKickWithin - 11f + 0.3f);
                Assert.AreEqual(new[] { 1, 0, 1, 1 }, new[] { w.firstTouches, w.firstTouchKicks, w.firstTouches15, w.firstTouchKicks15 });

                match.ReportTouch(orange1);                             // red wins it and play stops at once: counted, not kicked
                match.DropBall();
                Assert.AreEqual(new[] { 1, 1, 0 }, new[] { match.Stats.red.firstTouches, match.Stats.red.firstTouches15, match.Stats.red.firstTouchKicks15 });
                Assert.AreEqual(1, w.firstTouches15, "none counted twice");
            }
            finally { Time.timeScale = was; }
        }

        // ---- passesKept (statistics only) ----

        void Passed(StubPlayer from, StubPlayer to)
        {
            from.Busy = from.Passing = true;
            match.ReportTouch(from);
            from.Busy = from.Passing = false;
            match.ReportTouch(to);
        }

        void Around(StubPlayer nearest)
        {
            Vector3 ball = ScriptedFootballBrain.Flat(match.ball.Position);
            foreach (StubPlayer p in new[] { blue1, blue2, orange1, orange2 }) p.Position = ball + new Vector3(p == nearest ? 1f : 4f, 0f, 0f);
        }

        [UnityTest]
        public IEnumerator PassesKept_CountsTheBallKeptFor2Seconds_OrKicked_AndChangesNoOtherCount()
        {
            MakeMatch();
            yield return Seconds(0.4f);

            Passed(blue1, blue2);                                        // 1: the receiver stays nearest
            Around(blue2);
            yield return Seconds(HumanoidMatch.PassKeptSeconds - 0.2f);
            Assert.AreEqual(0, match.Stats.passesFollowed, "not judged yet");
            yield return Seconds(0.4f);
            Assert.AreEqual(1, match.Stats.passesFollowed);
            Assert.AreEqual(1, match.Stats.passesKept);

            Passed(blue1, blue2);                                        // 2: an opponent is nearer the ball 2 s later
            Around(orange1);
            yield return Seconds(HumanoidMatch.PassKeptSeconds + 0.2f);
            Assert.AreEqual(2, match.Stats.passesFollowed);
            Assert.AreEqual(1, match.Stats.passesKept);

            Passed(blue1, blue2);                                        // 3: an opponent touches it
            match.ReportTouch(orange1);
            Assert.AreEqual(3, match.Stats.passesFollowed);
            Assert.AreEqual(1, match.Stats.passesKept);

            yield return Seconds(0.6f);
            Passed(blue1, blue2);                                        // 4: the receiver kicks it
            blue2.Busy = true;
            match.ReportTouch(blue2);
            blue2.Busy = false;
            Assert.AreEqual(4, match.Stats.passesFollowed);
            Assert.AreEqual(2, match.Stats.passesKept);
            Assert.AreEqual(4, match.Stats.passesCompleted, "completion is counted as before");
        }

#if UNITY_EDITOR
        // ---- steadyActions: the game's own inference, in the match scene ----

        [Serializable]
        class Pair { public string behavior; public float[] observation; public float[] action; }
        [Serializable]
        class Recording { public List<Pair> pairs = new List<Pair>(); }

        /// <summary>
        /// The match scene with steadyActions on: every walker and kicker has deterministic inference, and what they see and do is written to
        /// Library/steady_actions.json, to be compared with the mean action of the same checkpoint in Python. Off: the scene is as saved.
        /// </summary>
        [UnityTest]
        public IEnumerator SteadyActions_InTheMatchScene_UseDeterministicInference()
        {
            var recording = new Recording();
            foreach (bool on in new[] { false, true })
            {
                UnityEngine.Events.UnityAction<Scene, LoadSceneMode> set = (scene, mode) =>
                {
                    var found = UnityEngine.Object.FindAnyObjectByType<HumanoidMatch>();
                    if (found != null) found.steadyActions = on;              // after Awake, before Start
                };
                SceneManager.sceneLoaded += set;
                var load = UnityEditor.SceneManagement.EditorSceneManager.LoadSceneInPlayMode("Assets/Scenes/HumanoidMatch.unity", new LoadSceneParameters(LoadSceneMode.Single));
                yield return load;
                SceneManager.sceneLoaded -= set;
                yield return null;
                var loaded = UnityEngine.Object.FindAnyObjectByType<HumanoidMatch>();
                Assert.AreEqual(on, loaded.steadyActions);
                var policies = loaded.players.SelectMany(p => new[] { p.walker.GetComponent<BehaviorParameters>(), p.kicker.GetComponent<BehaviorParameters>() }).ToList();
                Assert.AreEqual(8, policies.Count);
                foreach (BehaviorParameters policy in policies) Assert.AreEqual(on, policy.DeterministicInference, policy.name);
                if (!on) continue;

                float before = Time.timeScale;
                Time.timeScale = 8f;
                var seen = new Dictionary<Unity.MLAgents.Agent, (float[] o, float[] a)>();
                float end = Time.fixedTime + 90f;
                int kicks = 0;
                while (Time.fixedTime < end && (recording.pairs.Count < 1500 || kicks < 150))
                {
                    yield return new WaitForFixedUpdate();
                    foreach (HumanoidPlayer p in loaded.players)
                        foreach (Unity.MLAgents.Agent agent in new Unity.MLAgents.Agent[] { p.walker, p.kicker })
                        {
                            if (!agent.isActiveAndEnabled) continue;
                            float[] o = agent.GetObservations().ToArray();
                            var stored = agent.GetStoredActionBuffers().ContinuousActions;
                            var a = new float[stored.Length];
                            for (int i = 0; i < a.Length; i++) a[i] = stored[i];
                            if (o.Length == 0 || a.All(v => v == 0f)) continue;
                            bool had = seen.TryGetValue(agent, out var last);
                            if (had && (last.o.SequenceEqual(o) || last.a.SequenceEqual(a))) continue;       // no new decision
                            seen[agent] = (o, a);
                            if (!had) continue;                                  // the first one seen may be half old
                            string behavior = agent.GetComponent<BehaviorParameters>().BehaviorName;
                            if (behavior == "HumanoidKick") kicks++;
                            else if (recording.pairs.Count > 2500) continue;
                            recording.pairs.Add(new Pair { behavior = behavior, observation = o, action = a });
                        }
                }
                Time.timeScale = before;
                Assert.Greater(recording.pairs.Count(r => r.behavior == "Humanoid"), 200);
                File.WriteAllText("Library/steady_actions.json", JsonUtility.ToJson(recording));
                Debug.Log($"steady actions: {recording.pairs.Count} pairs, {kicks} of them kicks");
            }
            // leave no match scene behind for the tests that follow
            Scene empty = SceneManager.CreateScene("AfterSteadyActions");
            Scene matchScene = SceneManager.GetSceneByPath("Assets/Scenes/HumanoidMatch.unity");
            SceneManager.SetActiveScene(empty);
            yield return SceneManager.UnloadSceneAsync(matchScene);
        }
#endif
    }
}
