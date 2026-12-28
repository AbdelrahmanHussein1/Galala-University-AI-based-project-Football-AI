# Close control: which skill is worth training? (the user said yes to building it, 2026-12-26 22:1x)

## What stands between a first touch and the next kick (from the code and 648 recorded first touches)
* The ball leaves the first touch at a median 1.9 m/s and is 1.9 / 3.1 / 4.8 m from the player after 1 / 2 / 4 s, beside or behind them.
* `ScriptedFootballBrain.maxKickBallSpeed` = 0.3 m/s: only an almost still ball may be kicked. The kicker only ever trained on a still one; an earlier one touched
  a ball rolling at 0.3 to 1 m/s in 2 of 10 kicks. Waiting for the ball takes about 6 s.
* `HumanoidPlayer.CanKickFrom`: the player must come walking (0.8 m/s or more) from 0.3 to 1.6 m behind the kick spot, itself about 1 m behind the ball, within 40
  degrees of the kick line. So a ball stopped dead at the feet cannot be kicked either before the player has walked round it.
Two skills could shorten this: (T) a better first touch, (R) kicking a rolling ball. Training either costs days; first the most each could give.

## Step 1: what perfect skill would be worth ("what-if" flags, evaluation player only, never in the game)
At a counted first touch the ball is given the result of a perfect skill, 0.1 s after the touch:
* `whatif=dead`: it stops where it is.
* `whatif=place:2`: it rolls toward the opponents' goal and stops 2 m on (2 m/s, slowing 1 m/s each second), the best place for a walk-in kick.
* `whatif=ahead:1`: it rolls toward the opponents' goal at 1 m/s and is then left to the physics.
* `kickroll=1.2`: a ball of up to 1.2 m/s may be kicked, and stops when the kick starts, as if the kicker could do it. (every kick, not only after a first touch)
Drill: kick-offs played on for 40 s, 400 an arm, the same seeds, k0065 + w0035, the game's flags with recv, both teams alike.
Arms: base; dead; place:2; kickroll; ahead:1 + kickroll.
**Measure**: share of counted first touches followed by the same team's own kick within 15 s (the 8 s one cut off just where kicks happen; both are reported).
Also: our / the opponents' shot on target or goal within 20 s, kicks and goals and own goals and falls a minute.

## Rules, written before any of it is played
1. Only an arm whose measure is clearly higher than base (95% interval over kick-offs) goes on.
2. The best one or two arms play one team with it against one without: 160 matches on seeds 95000001+, each seed both ways round.
3. A skill is worth training only if its perfect version wins by 0.5 goals a match or more, 95% interval excluding 0: a trained skill reaches perhaps half of that.
4. If none does, close control is dropped and the training time goes back to the kicker and the walker.

## Step 1 results, 2026-12-27 01:10 (400 kick-offs an arm, MatchEvalPlayer7, k0065 + w0035; all 381 PlayMode tests pass; Player7 = Player6 in 20 of 20 matches)
Own kick within 15 s of a first touch, seeds 55000001+: base .239; dead .131 (-.108, clearly worse); place:2 .297 (+.058 [+.006, +.11]); kickroll .274 (+.034 [-.019, +.087]);
ahead:1 + kickroll .319 (+.080 [+.027, +.13]). Fresh seeds 56000001+: base .233; ahead:1 + kickroll .310 (+.077 [+.023, +.13]); place:2 .273 (+.040 [-.015, +.093]).
One change to the what-ifs after the first smoke test: the first toucher's own body does not act on the ball for 0.5 s after it, or their legs kicked the perfect result away.
**Rule 1**: ahead:1 + kickroll goes on. place:2 did not repeat and does not.
**Rule 2 is played with k0065** (the game's kicker), seeds 95000001+, 80 seeds both ways round: arms cc_white, cc_red.

## Rule 2 result, 2026-12-27 01:30: PASSED
One team with ahead:1 + kickroll against one without, 160 matches (80 seeds from 95000001, both ways round, k0065 + w0035): goal difference **+0.956 a match [+0.650, +1.256]**,
won/drew/lost 93/31/36, better on white (+1.26) and on red (+0.65). Goals 332 / 179, own goals 0 / 20, shots on target 2.24 / 1.34 a match, falls .080 / .106 (within chance).
It is the ceiling of a perfect skill, and a generous one: every counted first touch, whatever the ball's speed, sends it straight toward the goal. 574 nudges and 238 rolling-ball kicks in 160 matches.

## Step 2: which half to train (written before it is played)
Each half alone, one team with it against one without, the same 80 seeds both ways round, k0065 + w0035: `kickroll=1.2` (arms kr_white, kr_red) and `whatif=ahead:1` (ah_white, ah_red).
* A half is worth training alone if it wins by 0.5 goals a match or more, interval excluding 0.
* If both are, or neither is (then the two are needed together): the rolling-ball kick is trained first. It is an extension of the kicker, which already sees the ball's velocity;
  the first touch needs a new agent, scene and hand-over.
* If only the nudge is: the first-touch skill is built.

## Step 2 result, 2026-12-27 02:04: BOTH halves pass, so the rolling-ball kick is trained first
160 matches each, one team with it against one without: kickroll **+0.656 a match [+0.331, +0.969]** (82/29/49); ahead:1 **+0.594 [+0.287, +0.900]** (84/28/48); both together were +0.956.

## Step 3: the rolling-ball kick (`rollkick`), design and rules, written before any code
**Cause to remove first.** `StartKick` and `OnEpisodeBegin` place the kick clip on the ball where it lies at that moment. On a rolling ball the clip strikes where the ball was.
**Meeting point.** With the flag on, the clip's strike is placed where the ball will be at the strike:
* waiting for the body (HoldReference): time to go = hips-to-spot distance / walking speed (at least 0) + the clip's time from its start to its strike; the reference is moved every
  physics step to the ball's predicted place after that time, facing the target from there. At the release it is placed a last time (time to go = clip only) and stays.
* prediction: the ball's real slowing (linear damping 0.2, angular damping 0.8, contact), measured in the physics and checked against it, not the undamped v x t.
* a ball under 0.05 m/s: exactly today's placement, bit for bit. Flag off: everything exactly as today.
**In training**: `kick_ball_roll_share` (0) and `kick_ball_roll_max` (0) m/s: that share of episodes has a ball rolling at 0.3 to max, any direction, set so that body and ball meet as in a match.
**In a match**: `rollkick=1.2` (+ `rollkickteam`): the brain may ask for a kick of a ball up to that speed, plans the walk-in to the meeting point, and CanKickFrom is judged there.
The observations stay as they are (303): ball position, ball velocity and shot direction are already in them.

**Test A, no training**: k0065 in a held-out drill, 2,000 kicks a cell, same starts: still ball; rolling 0.3-0.6, 0.6-0.9, 0.9-1.2 m/s, each with today's placement and with the meeting point,
split by direction (away, toward, across). Measures: foot touched, kick score, on target, fell.
**Training**: starts from the best kicker that passed its match check, flow3 values, half the episodes rolling, max 1.2 m/s; still-ball skill is kept by the other half.
**Drill rule before any match**: rolling 0.3-1.2 m/s: foot touched >= 0.90 and kick score >= 0.65; on still balls kick score not worse than its start kicker (z > -2.5) and falls not worse.
If k0065 meets this in test A already, matches come first and training is a bonus.
**Match rule**: one team with rollkick (and its kicker) against one without (the game's kicker), 320 matches on fresh seeds, both ways round: goal difference above 0 with the 95% interval
excluding 0, kicks touched >= 0.95, kick-off own goals not more, falls not worse (z > -2.5). Then all tests and the 3 x 20 Editor gates, then the user is asked.

### Step 3, code reviewed (2026-12-27 05:0x)
390/390 PlayMode tests with rollkick in the tree, off by default; `MotorKickRoll32` and `MatchEvalPlayer8` built. Accepted, with one change from the design: the walk still counts in the
time to the strike at the release, because the flow lead keeps the clip waiting until the body has walked the last 0.9 m; walking speed for that reckoning 0.85 m/s, measured on k0065's
still-ball kicks. The ball is never touched by code. Next: test A (after the k0074 check), then the builds' identity with the flags off.

### Step 3, test A and identity (2026-12-27 05:40)
Match identity: MatchEvalPlayer8 = MatchEvalPlayer7 in 20 of 20 matches, flags off. Test A, rolling 0.3-1.2 m/s, 6,144 kicks an arm: k0065 foot .856 -> .964, kick score .290 -> .420 with
the meeting point; k0070 .867 -> .951, .311 -> .423. The drill rule (.90 / .65) is not met by either on kick score, so the kick is trained. Worst: balls rolling across (.33), best: away (.62).
The strike misses by .13 / .21 / .30 m by speed band. Not a fixed delay: the touch time spreads by 0.37 s around the reckoned one, on still balls as well. Continued re-aiming after the
release (`kick_ball_roll_reaim`, `rollreaim`, off by default) is written; it goes into the training build only if, untrained, it raises the rolling kick score of k0070 (z >= 2) with foot
touched not lower (z > -2) on the same starts.

### Step 3, re-aiming: NOT used (2026-12-27 06:30)
k0070 untrained, 12,288 rolling kicks an arm, same starts: the clip strikes nearer the ball (miss .126/.212/.299 -> .074/.140/.214 m) but kick score .4255 -> .4132 (z -2.7) and foot touched
.958 -> .951 (z -2.7): the rule fails. Code stays, off by default. MatchEvalPlayer9 = Player8 in 20 of 20 matches with flags off and 6 of 6 with rollkick; 393/393 PlayMode tests.
**Training starts** from k0070 as a supervisor round (recipe `roll`, MotorKickRoll32, 12M steps, rate 2e-4 falling to 0, flow3 values), half the balls rolling. One change from the design:
from 0.05 m/s, not 0.3, since 27% of match kicks start on a ball at 0.05 to 0.3 m/s. The drill rule and the match rule above stand.
