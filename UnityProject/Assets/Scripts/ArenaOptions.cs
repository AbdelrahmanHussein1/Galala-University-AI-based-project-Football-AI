using System;
using System.Linq;
using FootballArena.Motor;

namespace FootballArena
{
    public static class ArenaOptions
    {
        public static void Apply(HumanoidMatch m,string settings)
        {
            string[] keys=settings.Split(',');
            bool Has(string key)=>keys.Contains(key);
            var b=m.Brain;
            m.kickOffPass=true; m.allowPasses=true;
            b.wallPasses=false; b.noShotOwnHalf=!Has("long");
            HumanoidPlayer.Feet=Has("both")?HumanoidPlayer.FootMode.Both:HumanoidPlayer.FootMode.Right;
            b.meetPass=Has("meet"); b.precisePass=Has("precise");
            b.steadyRecovery=Has("steady");
            b.interceptPass=Has("intercept");
            b.escape=Has("escape"); b.runOff=Has("edge"); b.recovery=Has("recover") || b.steadyRecovery; b.takeover=Has("swap");
            b.recoveryTouch=Has("adjust");
            HumanoidPlayer.TouchKicks=b.touchApproach=Has("touch") || b.recoveryTouch;
            b.dynamicSupport=Has("space"); b.receiving=Has("receive") || b.interceptPass; b.utility=Has("utility");
            b.breakOrbit=Has("break");
            b.shortPass=Has("short");
            if (b.shortPass) b.meetPass=b.receiving=b.interceptPass=b.precisePass=true;
            b.giveAndGo=Has("return"); b.coordinated=Has("defend");
            foreach (Team t in new[]{Team.Blue,Team.Orange})
            {
                m.UseTactics(t,null);
                b.SetAdaptive(t,Has("adaptive"));
                foreach (TeamStyle style in Enum.GetValues(typeof(TeamStyle)))
                    if (Has(t.ToString()+style)) b.fixedStyles[t]=style;
            }
        }
    }
}
