using UnityEngine;

namespace FootballArena.Tactics
{
    /// <summary>
    /// The scripted brain's tactical choice as an ITacticalPolicy (the C# twin of training/tactics/scripted.py ScriptedPolicy): the attacker (the teammate
    /// nearer the ball) passes when the ball is beyond ShotRange from goal and a teammate is PassGain nearer it with a clear lane, otherwise dribbles
    /// upfield (or shoots inside ShotRange); the other player defends when the opponents have the ball, else supports. It is the control for the
    /// tactical layer: a policy that makes the brain's own choices, played through the layer, shows what the layer itself costs
    /// (docs/COURSE_CONCEPTS.md, "The tactical layer itself").
    /// </summary>
    public class ScriptedTacticalPolicy : ITacticalPolicy
    {
        public float shotRange = 12f, passGain = 3f, ownershipMargin = 0.5f;

        public int Choose(TacticalState s, bool[] mask)
        {
            bool kickLegal = mask[(int)TacticalAction.Shoot] || mask[(int)TacticalAction.Dribble];
            float dSelf = Vector2.Distance(s.self, s.ball), dMate = Vector2.Distance(s.mate, s.ball);
            bool attacker = !s.matePresent || dSelf < dMate;
            if (attacker)
            {
                if (kickLegal)
                {
                    if (Vector2.Distance(s.ball, TacticalState.Goal) > shotRange)
                        return (int)(PassViable(s, mask) ? TacticalAction.Pass : TacticalAction.Dribble);
                    return (int)TacticalAction.Shoot;
                }
                if (dSelf <= 7f) return (int)TacticalAction.Hold;
                return (int)(s.ball.y < 0f ? TacticalAction.Defend : TacticalAction.Support);
            }
            float ours = Mathf.Min(dSelf, dMate);
            float theirs = Mathf.Min(Vector2.Distance(s.opp0, s.ball), Vector2.Distance(s.opp1, s.ball));
            return (int)(theirs < ours - ownershipMargin ? TacticalAction.Defend : TacticalAction.Support);
        }

        bool PassViable(TacticalState s, bool[] mask)
        {
            if (!s.matePresent || !mask[(int)TacticalAction.Pass]) return false;
            float gain = Vector2.Distance(s.ball, TacticalState.Goal) - Vector2.Distance(s.mate, TacticalState.Goal);
            if (gain < passGain) return false;
            return TacticalState.DistanceToSegment(s.opp0, s.ball, s.mate) >= TacticalState.LaneClearance
                && TacticalState.DistanceToSegment(s.opp1, s.ball, s.mate) >= TacticalState.LaneClearance;
        }
    }
}
