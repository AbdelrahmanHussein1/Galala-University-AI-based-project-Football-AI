# Kick-off pass A/B: decision

`HumanoidMatch.kickOffPass` (the kick-off team's kicker faces its own half and passes to its teammate 7 m back) against the old kick-off (a shot from the centre spot).
6 interleaved pairs x 12 matches x 180 s at 4x time scale, `HumanoidMatch.unity`, `run_kickoff_ab.sh`. Arms: `shot` (kickOffPass false), `pass` (kickOffPass true). Everything else identical.

## Per block

| pair | arm | goals/match | passes | kick score | falls/player-min | drop balls | kick-off passes completed | passed |
|---|---|---|---|---|---|---|---|---|
| 1 | shot | 4.83 | 5 | 0.629 | 0.312 | 16 | - | yes |
| 1 | pass | 2.42 | 44 | 0.657 | 0.181 | 17 | 32/39 | yes |
| 2 | shot | 3.67 | 11 | 0.643 | 0.264 | 32 | - | yes |
| 2 | pass | 4.33 | 69 | 0.708 | 0.236 | 10 | 39/61 | yes |
| 3 | shot | 5.08 | 7 | 0.577 | 0.167 | 15 | - | no |
| 3 | pass | 3.92 | 62 | 0.732 | 0.257 | 27 | 33/53 | yes |
| 4 | shot | 6.25 | 3 | 0.581 | 0.222 | 14 | - | no |
| 4 | pass | 4.33 | 69 | 0.720 | 0.306 | 13 | 38/61 | yes |
| 5 | shot | 4.92 | 5 | 0.584 | 0.187 | 19 | - | no |
| 5 | pass | 3.00 | 52 | 0.709 | 0.243 | 15 | 36/46 | yes |
| 6 | shot | 4.42 | 5 | 0.555 | 0.187 | 22 | - | no |
| 6 | pass | 3.50 | 59 | 0.683 | 0.146 | 18 | 35/54 | yes |

Gates passed: pass 6/6 blocks, shot 2/6 blocks (the shot arm fails the kick score gate, mean kick score >= 0.6, in blocks 3 to 6).
Kick-off passes completed (the first touch after the kick is the teammate's): 213/314 = 0.68.

## Paired differences (pass minus shot, per block of 12 matches)

Mean of the 6 paired differences; 95% CI is a percentile bootstrap over the 6 pairs (20000 resamples).

| measure | pass minus shot | 95% CI |
|---|---|---|
| passes | +53 | [+46, +60] |
| kick score | +0.107 | [+0.069, +0.140] |
| goals/match | -1.28 | [-2.0, -0.39] |
| falls/player-min | +0.005 | [-0.064, +0.064] |
| drop balls | -3 | [-12, +4.5] |

## Decision

Adopted. The pass kick-off adds about 53 passes per 12 matches and raises the mean kick score by 0.11 (both CIs clear zero), with no change in falls or drop balls (CIs straddle zero). It costs about 1.3 goals per match, because the old kick-off was a free shot from the centre spot; the gate of at least 1 goal per match still holds in every block (lowest 2.42). All gates passed in 6/6 blocks against 2/6 for the shot kick-off.
`HumanoidMatch.kickOffPass` now defaults to true (field initializer and the `HumanoidMatch.unity` / `HumanoidMatch_24x16.unity` scenes). The next A/B scripts compare against this default; the play-mode tests that need the old kick-off set `kickOffPass = false` in `MakeMatch`.
