# Smooth Play experiment

In the HumanoidMatch scene, select **Humanoid Match**, check **Smooth Play** on the match component before pressing Play, and use F3 to see decisions. Leave it unchecked for the original controller. Do not switch settings during a recorded comparison.

The football brain tries an open short pass from an already reachable strike position. It leads the teammate by at most 1.2 m, requests 20% more speed capped at 10 m/s, and enables the existing support, pass preparation, interception and precision options. A stalled attacker within 3.6 m that is facing at least 60 degrees off the ball can take a wider path for up to 1.4 seconds. A forward clearance still requires the usual motor checks. All contacts remain physical.

## Flow V1 screening results

Each game lasted 120 simulated seconds in Unity Play Mode. Each pair used the same starting defender offset. Screening used accelerated time (requested 16x) and the existing 0.02 s physics step. The short trials do not replace the official match evaluation. See [per-game results](smooth_play_screen.csv).

| Five fresh starts per controller, seeds 6–10 | Baseline | Smooth Play |
|---|---:|---:|
| Total tracked circling seconds | 36.24 | 25.22 |
| Stationary seconds beyond six seconds per episode | 48.90 | 23.38 |
| Failed approaches | 18 | 10 |
| Drop balls | 5 | 2 |
| Physical kick contacts | 50/50 | 56/56 |
| Open-play passes completed | 0/1 | 1/1 |
| Falls | 6 | 8 |
| Goals | 17 | 20 |

Seeds 1–5 were used for tuning. The earlier short-turn configuration recorded 21.96 s of circling against 40.30 s, with eight falls against three. A longer, earlier turn produced 11 falls and was rejected. The final version adds a guard against aiming a short pass toward the team's own goal. The fresh starts used the final controller.

The nine-second passing drills used eight stationary starting targets at x = ±2, ±3, ±4 or ±5 m and z = 6 m, with opponents placed wide. The kickoff pass rule was disabled. The normal controller completed 6/8 and Smooth Play completed 5/8. These controlled starts do not measure open-play pass selection. More falls and uncertain reception are reasons to keep this experimental.

## Repeat a longer comparison

Use a newly built ArenaSeeded player from this revision and run the existing experiment runner from the repository root. The long option retains the original own-half shooting rule in both arms. The break option enables turn recovery and clearance, short enables the pass and receiver logic, and space enables dynamic support.

```powershell
.venv\Scripts\python.exe experiments\arena_runner.py smooth_play_01 long long,break,short,space --player --matches 24 --record
```

Evaluate open-play completions separately from kickoffs. Review falls, failed approaches and stationary time alongside circling. Repeat for a new motor model before promoting the controller.
