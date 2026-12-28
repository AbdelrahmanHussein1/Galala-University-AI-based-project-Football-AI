using NUnit.Framework;
using UnityEngine;
using FootballArena.Motor;

namespace FootballArena.Tests
{
    public class ArenaPlayTests
    {
        StubPlayer a,b,c;
        PlayMetrics stats;
        PlayEvents events;
        [SetUp] public void Setup()
        {
            a=new StubPlayer(Team.Blue,Vector3.zero,"a");
            b=new StubPlayer(Team.Blue,Vector3.forward*5,"b");
            c=new StubPlayer(Team.Orange,Vector3.zero,"c");
            stats=new PlayMetrics(); events=new PlayEvents();
        }
        [Test] public void MatchedStartsAreBoundedAndDistinct()
        {
            var offsets=new System.Collections.Generic.HashSet<float>();
            for (int i=41;i<113;i++)
            {
                float x=ArenaBatch.StartOffset(i);
                Assert.AreEqual(x,ArenaBatch.StartOffset(i));
                Assert.LessOrEqual(Mathf.Abs(x),.4f);
                Assert.IsTrue(offsets.Add(x));
            }
        }
        [Test] public void StationaryClockIgnoresVerticalBouncesAndResetsOnProgress()
        {
            var clock=new StationaryBall();
            clock.Step(Vector3.zero,5,stats);
            clock.Step(new Vector3(.1f,1,0),3,stats);
            Assert.AreEqual(1,stats.stationaryEpisodes);
            Assert.AreEqual(2f,stats.stationaryExcess);
            clock.Step(Vector3.right,.2f,stats);
            Assert.AreEqual(.2f,clock.Seconds);
            clock.Reset();
            Assert.Zero(clock.Seconds);
            Assert.AreEqual(8,stats.longestStationary);
        }
        [Test] public void EscapeAvoidsOwnGoal()
        {
            var brain=new ScriptedFootballBrain {escape=true,stationarySeconds=7};
            a.Position=Vector3.forward*2;
            a.KickPossible=true;
            var plan=new ScriptedFootballBrain.KickPlan {target=Vector3.forward*10,speed=9};
            brain.Attack(a,plan,Vector3.zero,Vector3.zero,new[]{a,b,c});
            Assert.IsTrue(a.Kicks==0 || a.KickTarget.z>=0);
        }
        [Test] public void StalledPlayerCanEscapeTowardsClearSpace()
        {
            var brain=new ScriptedFootballBrain {escape=true,stationarySeconds=7};
            a.Position=-Vector3.right*2;
            a.KickPossible=true;
            var plan=new ScriptedFootballBrain.KickPlan {target=Vector3.forward*10,speed=9};
            brain.Attack(a,plan,Vector3.zero,Vector3.zero,new[]{a,b,c});
            Assert.AreEqual(1,a.Kicks);
            Assert.Greater(a.KickTarget.x,2);
            Assert.IsFalse(a.KickWasPass);
        }
        [Test] public void RecoveryWaitsForStationaryBall()
        {
            var brain=new ScriptedFootballBrain {recovery=true,steadyRecovery=true,stationarySeconds=3.9f};
            Assert.IsFalse(brain.RecoveryReady);
            brain.stationarySeconds=4;
            Assert.IsTrue(brain.RecoveryReady);
        }
        [Test] public void ReceiverDoesNotChaseFarEndpointOfUnreachablePass()
        {
            var point=ScriptedFootballBrain.ReceivePoint(Vector3.left*3,Vector3.zero,Vector3.right*8);
            Assert.Less(point.x,1f);
            Assert.Greater(point.x,0);
        }
        [Test] public void PassPreparationReleasesOnOpponentTouchAndReset()
        {
            var brain=new ScriptedFootballBrain {meetPass=true};
            a.Busy=true; a.Passing=true;
            var players=new[]{a,b,c};
            brain.PreparePass(a,b,b.Position,Time.fixedTime);
            brain.Think(Team.Blue,players,Vector3.zero,Vector3.zero);
            Assert.AreEqual("Meet pass",brain.decisions[b]);
            brain.Contact(c,Time.fixedTime);
            brain.Think(Team.Blue,players,Vector3.zero,Vector3.zero);
            Assert.IsFalse(brain.decisions.ContainsKey(b));
            brain.PreparePass(a,b,b.Position,Time.fixedTime);
            brain.Reset();
            brain.Think(Team.Blue,players,Vector3.zero,Vector3.zero);
            Assert.IsFalse(brain.decisions.ContainsKey(b));
        }
        [Test] public void PrecisionLimitsCrossTrackErrorOnlyForPasses()
        {
            var brain=new ScriptedFootballBrain();
            a.Position=Quaternion.Euler(0,45,0)*Vector3.back;
            var plan=new ScriptedFootballBrain.KickPlan {pass=true,target=Vector3.forward*10};
            Assert.IsTrue(brain.FlexKick(a,Vector3.zero,plan,out _));
            brain.precisePass=true;
            Assert.IsFalse(brain.FlexKick(a,Vector3.zero,plan,out _));
            plan.pass=false;
            Assert.IsTrue(brain.FlexKick(a,Vector3.zero,plan,out _));
        }
        [Test] public void RestartExcluded()
        {
            events.Start(stats,a,b,true,false); events.Touch(stats,a,0); events.Touch(stats,b,1);
            Assert.AreEqual(0,stats.openPlayAttempts); Assert.AreEqual(1,stats.kickOffCompleted);
        }
        [Test] public void MissOnce()
        {
            events.Start(stats,a,b,false,false); events.Miss(a); events.Miss(a);
            events.Touch(stats,a,0); events.Touch(stats,b,1);
            Assert.AreEqual(1,stats.openPlayAttempts); Assert.Zero(stats.openPlayCompleted);
        }
        [Test] public void Intercept()
        {
            events.Start(stats,a,b,false,false); events.Touch(stats,a,0); events.Touch(stats,c,1); events.Touch(stats,b,2);
            Assert.AreEqual(1,stats.interceptions); Assert.Zero(stats.openPlayCompleted);
        }
        [Test] public void OneTwo()
        {
            events.Start(stats,a,b,false,false); events.Touch(stats,a,0); events.Touch(stats,a,.1f); events.Touch(stats,b,1);
            events.Start(stats,b,a,false,false); events.Touch(stats,b,2); events.Touch(stats,a,4);
            Assert.AreEqual(2,stats.longestChain); Assert.AreEqual(1,stats.giveAndGo);
        }
        [Test] public void Expire()
        {
            events.Start(stats,a,b,false,false); events.Touch(stats,a,0); events.Touch(stats,b,5);
            Assert.Zero(stats.openPlayCompleted);
        }
        [Test] public void ReceiverClearsOnInterception()
        {
            var brain=new ScriptedFootballBrain {receiving=true};
            brain.Launch(b,a,Time.fixedTime);
            brain.Think(Team.Blue,new[]{a,b,c},Vector3.zero,Vector3.forward);
            Assert.AreEqual("Receive",brain.decisions[b]);
            brain.Contact(c,Time.fixedTime);
            brain.Think(Team.Blue,new[]{a,b,c},Vector3.zero,Vector3.forward);
            Assert.IsFalse(brain.decisions.ContainsKey(b));
            brain.Reset(); Assert.Zero(brain.targets.Count);
        }
        [Test] public void SupportAvoidsOpponent()
        {
            var brain=new ScriptedFootballBrain();
            c.Position=Vector3.forward*5;
            var target=brain.OpenSpace(b,Vector3.zero,new System.Collections.Generic.List<IFootballPlayer>{c});
            Assert.Greater(Vector3.Distance(target,c.Position),1.49f);
        }
    }
}

