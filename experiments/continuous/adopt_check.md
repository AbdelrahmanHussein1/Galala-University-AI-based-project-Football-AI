# Adoption check, rules written before the run (2026-12-26 11:10)

Models: kicker forever_kicker_r0041, walker forever_walker_r0035. smoothPlay ON (the user's setting). 160 matches per arm, seeds 9700001+.
Arms: ad_smooth = smooth; ad_steady = smooth,steady; ad_shots = smooth,steady,shots=0.25

steadyActions goes in if, against ad_smooth: falls clearly lower or kick score clearly higher, and none of goals, on-target shots per match,
kick score, touch rate, pass completion clearly worse, drop balls / own goals / falls not clearly higher.
shotsInsideGoal goes in if, against ad_steady: on-target rate clearly up AND on target per (shots + carries) not lower (point estimate), and none of
goals, on-target shots per match, kicks, pass completion clearly lower, drop balls / own goals / falls not clearly higher.
The on-target rate alone is not enough: held-back shots become carries when smoothPlay is on.
closeReceive: rejected already (goals and on-target clearly worse, passes not better).
"Clearly" = the 95% bootstrap interval of the difference excludes zero.

## Result (11:41) and the second test (rules written 11:45, before it ran)
ad_shots against ad_steady: passes every rule. ad_steady against ad_smooth: FAILS on own goals, 0.125 -> 0.219 per match [+0.012, +0.181].
Earlier independent matches say the opposite (sampled det_base+det_base2 31 in 120; mean actions det_both+det_both2 15 in 120). Pooled: 51/280 against 50/280.
So: one larger test on fresh seeds, judged on its own, not pooled. 320 matches per arm, seeds 12000001+, smoothPlay on.
 pk_now = the game as it is today (original kicker and walker, sampled actions); pk_new = k0041 + w0035, steady, shots=0.25.
The package goes in if ALL hold: falls clearly lower; on target per (shots + carries) and kick score clearly higher; own goals not clearly higher AND the
interval's upper end under +0.10 per match; kick-off own goals not clearly higher; goals, on-target shots per match, kicks, pass completion not clearly
lower; drop balls not clearly higher; every gate passes in every 20-match block. If own goals fail again, steadyActions stays out.

## Result of the second test (12:43): passes every rule, installed
arm_pk_now -> arm_pk_new, 320 matches each: falls 0.193 -> 0.084 [-0.144, -0.082]; own goals 0.203 -> 0.141 [-0.122, 0.000]; goals 2.60 -> 3.39 *;
kick score 0.686 -> 0.766 *; on target per (shots + carries) 0.348 -> 0.495 *; on target per match 2.89 -> 4.01 *; kicks 12.5 -> 12.9 *;
passes completed 0.615 -> 0.598 [-0.054, +0.021]; drop balls 1.11 -> 1.14; kick-off own goals 2 -> 3 in 320. All 16 blocks pass the gates. (* = clear)

## Editor gates (13:51): final_package_20_r1..r3 all passed in the real Editor, 0 kick-off own goals in 60 matches; no measure clearly differs from arm_pk_new.

## Kicker k0054 instead of k0041 in the game (rules written 14:10, before the run)
The supervisor promoted k0054 (drill on_target +4.6 z) and warned about its matches without flags: drop balls 1.10 -> 1.63.
Test: arm_pk_k54, the game as installed but with k0054, 320 matches on the seeds of arm_pk_new (12000001+), compared with arm_pk_new.
It replaces k0041 in the game only if at least one of kick score, on target per (shots + carries), goals, pass completion is clearly higher and none of
them is clearly lower, and drop balls, falls, own goals, kick-off own goals are not clearly higher, and every 20-match block passes the gates.

### Result (14:34): k0054 REFUSED. 320 vs 320: pass completion 0.598 -> 0.536 [-0.095, -0.027], kick score 0.766 -> 0.750 [-0.027, -0.004], own goals 0.141 -> 0.250
[+0.044, +0.175]; drop balls 1.14 -> 0.98 (better); the rest unclear. The game keeps k0041. The drill had called k0054 better (on_target +4.6 z).

## Timed receive `recv` (margin 0), 2026-12-26
**By the original rules it FAILED** (60 vs 60, seeds 61000001+): goals 3.53 -> 2.68, shots on target 4.10 -> 2.87, both clear. That result stands.
Why (80 vs 80 recorded matches, recounted by me): per 100 kick-offs the kicking-off team scores 6.2 -> 4.9 (unclear) and concedes 16.7 -> 8.8. The lost
goals were gifts to the opponents after a failed kick-off pass. Total goals in a match of the game against itself cannot tell better play from worse here.
**New test, a different question, rules written 16:15 before any such match was played: one team with recv against one without.**
320 matches on seeds 81000001+, recv on white in half and on red in the other half of the matches, the same scenario seed played both ways round.
recv is the better play only if ALL hold: (1) its team's goal difference per match is above 0, 95% interval over scenario pairs excluding 0;
(2) its kick-off pass completion is clearly higher; (3) its falls and its own goals (kick-off own goals too) are not clearly higher; (4) every 20-match block
passes the official gates. Passing this does not install it: both teams using it means fewer goals to watch (about 3.5 -> 2.7 a match), which is the user's choice.

### Result (17:26): recv PASSES all four rules (`arm_h2h_white`, `arm_h2h_red`; I recounted the reports)
Goal difference for the team with recv +0.566 a match [0.328, 0.803]; won/drew/lost 153/64/103; kick-off passes 469/550 = .853 against 404/728 = .555;
falls 154 against 148; own goals 23 against 42; all 16 blocks pass the gates. All the pass gain is at kick-offs. NOT installed: fewer goals to watch
(one team with it 3.10 a match, both 2.68, none 3.39 to 3.53), so the user decides.

### Installed 2026-12-26 17:40 (the user: "Put it in"), for both teams
`HumanoidMatch.timedReceive = true` by default. 362/362 PlayMode tests; official Editor gates `final_recv_20_r1..r3`: 3 of 3 PASSED, scene and settings
unchanged. All 60 matches against the 60 of `final_package_20`: kick-off passes .629 -> .830 (clear), goals 3.30 -> 3.10, shots on target 3.95 -> 3.50,
own goals .133 -> .100 (kick-off 0 -> 0), falls per player-minute .081 -> .089, drop balls .93 -> 1.00 (none of these clear).
**Cost: kick score .780 -> .742 (z -2.8)**, real but small on larger samples: .764 without (480 matches), .737 with it on one team (320). Cause not known.
The frame cap of 20 used here is not it: these matches agree with the uncapped player (.748). Set 1 was followed by a script stop (Unity missed the close
request while reloading); sets 2 and 3 were run after the script was fixed, set 1 was kept.

## Ball control after a first touch (rules written 17:45, before any match of it)
The user asked for better ball control after a pass is received. Found in 80 recorded matches (passes/after_touch.py): after a first touch the same team
kicks within 8 s in 7% of the cases; the ball takes 5 to 6 s to slow to one that can be kicked, and when it has, the nearer player is in place to kick it
in 1 case in 10. Fixes, off by default, tried in the drill first (kick-offs played on): restApproach (walk behind where the ball will stop) and tightLoop
(go round a ball the team just touched more closely). If no drill arm clearly raises the measure below, no matches are played.
**Measure** (new per-team counts in the match report, MatchEvalPlayer6 on): a first touch is a body touch, not a kick, that completes a pass, or is the
team's first after the other team's touch or after the ball went out or was dropped. "Own kick within 8 s" = that team touches the ball with a kick within
8 s of it, before any goal, ball out or drop ball. Share = firstTouchKicks / firstTouches, a team's sums; first touches that a kick-off or full time cut
short are not counted.
**Test: one team with the fix against one without**, 320 matches on seeds 91000001+, the fix on white in half and on red in the other half, the same scenario
seed both ways round, recv on both teams, k0041 + w0035 even if another kicker is promoted meanwhile. The fix goes in only if ALL hold:
(1) the goal difference of the team with it is above 0, 95% interval over scenario pairs excluding 0; (2) its share of first touches followed by its own kick
within 8 s is clearly higher than the other team's; (3) its falls and own goals (kick-off own goals too) are not clearly higher; (4) every 20-match block
passes the official gates.

## Kicker k0065 (`steady_after_k0062`), 2026-12-26 20:32: PROMOTED in training, not yet in the game
Continued from the refused k0062 with more reward for balance after the kick. Match gate b2, 320 a side, the game's settings (recv on), against k0041
(recounted from the reports): kick score .757 -> .805 (z +7.8), passes .748 -> .782 (+2.2), kick-off passes .819 -> .844 (+1.7), on target a match
3.56 -> 3.84 (+2.2), goals 3.15 -> 3.41 (+2.2), own goals .194 -> .159, falls per player-minute .088 -> .092 (z 0.5; k0062 had .132). While walking 88 falls
against 110. Still to do before it is in the game: export, model constants, scene links, PlayMode suite, 3 official Editor gates.

## Ball control after a first touch, result (2026-12-26 21:0x): NOT adopted, no matches played
Agent-reported. 7 arms x 400 kick-offs: no arm clearly raises "own kick within 8 s" (base .020; best tight25 .029, +.009 [-.011, +.027]). Fresh seeds, 800
each: base .021, tight25 .012: the lead was luck. The code stays in the tree, off by default. MatchEvalPlayer6 replays 20 of 20 of `arm_pa_recv`'s matches.
Weakness of the measure: a ball is kickable only about 6 s after the touch and the kicks start at a median 7.6 s, so an 8 s window catches few of them;
another test of this needs a longer window, fixed beforehand. Not the measure, not repeated: rest arms gave about 0.2 more kicks a minute (base 4.04).
**For a trained close-control skill** (648 first touches in 80 recorded matches; `passes/close_control.py`), medians: player walking at 1.4 m/s; kick-off
receives arrive at 3.6 m/s from 65 degrees to the side and leave at 2.4 m/s; the ball is 1.9 / 3.1 / 4.8 m away after 1 / 2 / 4 s, beside or behind the player.

### k0065 installed 2026-12-26 20:46 (the user: "Put it in")
`motor_kick_forever_r0065.onnx`, 4 scene links, `ArenaBatch.KickModel`, `DEFAULT_KICKER` in the dashboard test. Scene sha 0d703977da7a. 369/369 PlayMode tests; official
Editor gates `final_k0065_20_r1..r3`: 3 of 3 PASSED. All 60 matches against k0041's 60 (`final_recv_20`): kick score .742 -> .798 (z +3.8, clear); not clear:
goals 3.10 -> 3.62, on target a match 3.50 -> 3.88, passes .746 -> .759, kick-off passes .830 -> .810, falls per player-minute .089 -> .101, own goals
.100 -> .133 (kick-off 0 -> 0), drop balls 1.00 -> 1.13.

## Kicker k0067 (`long`), 2026-12-26 23:05: REFUSED in matches, and why
From k0065 with the old balance terms (weight 0.1, 0.8 s, fall penalty 1). Better in every drill (z +4 to +14) and worse in 320 matches: kick score .801 -> .755
(z -7.5), passes .780 -> .742, falls .086 -> .132, all of it while walking (117 -> 243). Same pattern as k0062. The held-out drill ends the kick at the
strike and does not see how the body is handed to the walker. From here every kicker recipe uses config/motor_kick_flow3.yaml (0.3, 1.5 s, 3), as k0065 did.

## Kicker k0070 (`steady_match_pace`), 2026-12-27 00:35: promoted in training, NOT to be installed before this check
Block 4, 320 matches a side against k0065: kick score .793 -> .809 (z +2.6), goals 3.25 -> 3.37, falls .082 -> .090 (z -1.1), and passes .789 -> .753 (z -2.4, limit -2.5).
Recounted by hand: kick-off passes .850 (1301) -> .802 (1333), z -3.3; every other pass is a small rest. Seen after the fact among many measures, so it needs fresh matches.
Its recipe trained on asked speeds 6.5 to 7.5 m/s only (was 6.5 to 9.5).
**Check, written before it is run**: k0065 and k0070, w0035, the game's flags with recv, 320 matches a side on fresh seeds 96000001+, both the same seeds.
* kickOffPassesCompleted / kickOffPasses lower with z <= -2: k0070 is not installed, k0065 becomes the training champion again, and later kicker recipes keep the wide speed range.
* Otherwise k0070 stays champion, and is offered to the user only if kick score or on-target per shot is better with z >= 2 on these matches as well.
Run when the close-control agent has finished its matches (load limit), whatever the later rounds bring.

**Result, 2026-12-27 03:00** (320 matches a side, the same seeds 96000001+, arms k65check / k70check): kick-off passes .834 (1391) -> .823 (1381), z -0.8: the drop did not repeat.
k0070 stays training champion. Kick score .806 -> .813 (z +1.2), on target per shot or carry .475 -> .492 (z under 2), all passes .779 -> .769 (z -0.7), falls 400 -> 334 (z -1.6), own goals 59 -> 53.
Nothing clearly better, so by the rule it is NOT offered for the game: k0065 stays installed. The rolling-ball training starts from k0070.

## Why kickers win the drill and lose the matches (2026-12-27 03:20)
Rounds 67, 71, 72: clearly better in the held-out drill, clearly worse kick score in 320 matches. Kick score touched in the drill at 7 m/s (shots) / in matches (own block):
k0065 .803 / .801, k0070 .814 / .813, refused: k0067 .824 / .755, k0071 .823 / .792, k0072 .814 / .780.
* **Not the asked speed**: k0070 trained on 6.5-7.5 m/s and the refused ones on 6.5-9.5, but at 7 m/s the refused ones are as good or better in the drill.
* **Suspect, not shown yet: the start.** The drill and the training start every walk-in in the walk clip's pose; a match hands over the walker's own pose, speed and swing.
  Longer or bigger-step training can fit the clip's pose better and the walker's worse.
**Test before changing training**: record the bodies' state at the hand-over in matches (k0070 + w0035), play the five kickers above from those states, 2,000 kicks each.
The suspicion holds if that drill puts the three refused kickers below k0070 (each z <= -2). Then training starts a share of its episodes from recorded states, and the
match-like drill is added beside the present one (which stays as it is: the 98% measures are not redefined).
Order: after the rollkick code is finished (same file), before the rolling-ball training, which would meet the same gap.

## Kicker k0074 (`steady`), 2026-12-27 04:27: promoted in training, check written before it is run
Block 7, 320 matches a side against k0070: kick score .806 -> .792 (z -2.3, limit -2.5), the rest level; against all of k0070's gate matches .809 -> .792 (z -2.8, the
supervisor's warning). In the drill it was better (foot touched z +3.3, on target +3.2). The same drill-up, matches-down pattern as k0067, k0071 and k0072.
**Check**: k0074 + w0035 on seeds 96000001+, 320 matches, MatchEvalPlayer7, the game's flags with recv, against k0070's 320 on the same seeds (arm k70check, played 03:00).
* Kick score lower with z <= -2: k0070 becomes the training champion again (rounds trained from k0074 meanwhile are dropped).
* Otherwise k0074 stays champion. It is offered for the game only if kick score or on-target per shot is better with z >= 2 here, which its own gate makes unlikely.

**k0074, result 2026-12-27 05:16: REFUSED, k0070 is the training champion again.** 320 matches on the same seeds as k70check: kick score .813 -> .793 (z -3.5), on target per shot
or carry .492 -> .462 (z -2.1), goals 3.49 -> 3.25, passes .769 -> .770, falls per player-minute .087 -> .097 (z -1.3). Round 75, trained from k0074, is dropped at its gate, undecided.
Fourth kicker in a row that wins the drill and loses the matches (k0067, k0071, k0072, k0074): add k0074 to the five of the hand-over test above (it should fall below k0070 as well).

### The start-pose suspicion is WRONG (2026-12-27 05:40), and what really differs
`HumanoidPlayer.UseKicker` puts the body into the walk clip's pose when a match kick starts, as training does (its own comment says so; I had not read it). No states are recorded.
What does differ, from 14,625 match kicks in the old logs (`*_kicks.csv`): the ball is 1.85 to 2.04 m away in the middle half of the kicks (the drill: even over a 1.3 m range); 27% start
on a ball still rolling at 0.05 to 0.3 m/s (the drill: none); the clip faces the target exactly (the drill: the target is up to 25 degrees off the clip, `kick_spread`).
**Match-like drill, rule written before it is run** (settings only, `MotorKickRoll32`): kick_spread 0, ball 1.85 to 2.05 m away, asked 6.7 to 7.2 m/s, target 12 m, 27% of the balls rolling at
0.05 to 0.3 m/s with today's placement. k0065, k0070, k0067, k0071, k0072, k0074, 6,144 kicks each from the same starts. It explains the matches if the four refused are each below k0070 in
kick score with z <= -2 and k0065 is not above k0070 (z < 2). Then this drill is added to the supervisor as a gate before the matches, and the recipes train on these starts for a share of the
episodes. If not, it is dropped and the present drill and the match gate stay as they are. The 98% measures do not change either way.

### Match-like drill: REJECTED as the explanation (2026-12-27 05:44)
k0067, refused after its matches (kick score .755 against k0065's .801), scores .785 against k0070's .753 in it (6,144 kicks each, z +6.0): the rule fails, the drill is not added.
Neither the asked speed, the start pose, nor distance / direction / a slightly rolling ball explains it. No more guesses: **the kicks themselves are compared.** The kicker's 303 observations are seen
by Python at every decision, in matches and in the drill. Record them for k0070 and k0067 in both (the same flags as the gate, 40 matches each) and answer, in this order:
1. which observations at a kick's first decision, and at the last one before the touch, lie outside what the drill shows (per feature: match mean and spread against the drill's);
2. where in matches k0067 loses its score against k0070: by asked speed, pass / shot / carry, kick-off or not, ball distance, another player within 1 m, wall near, time since that player last fell or stood;
3. whether the match score is taken from the same moment and formula as the drill's.
A cause counts as found only if it accounts for at least half of the .046 difference, and if a drill with that one thing changed puts k0067 below k0070 (z <= -2).
All six in that drill: k0065 .739, k0070 .753, k0067 .785 (z +6.0), k0071 .765 (+2.1), k0072 .760 (+1.2), k0074 .763 (+1.8): none of the refused is below k0070.
By-product: a ball rolling at only 0.05 to 0.3 m/s costs every kicker .03 to .07 kick score with today's placement (k0070 .773 still, .700 rolling), and 27% of match kicks start on one.

### k0077 (`steady_sharp` from k0070): set aside at its match gate, undecided (2026-12-27 06:37)
Won the drill and the fresh seeds; its 320 matches were stopped at the start so that the rolling-ball training could begin. To judge it later: `"consider": ["forever_kicker_r0077"]` in state.json.
