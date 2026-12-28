# AI Football Arena validation

## Demo

The original Windows build lives in UnityProject/Builds/HumanoidMatchDemo. Keep that build available until a replacement has passed the full comparison and visual review. The experimental executable is UnityProject/Builds/ArenaSeeded/ArenaSeeded.exe. It requires the neighboring data, runtime and DLL files. Rebuild in a clean HumanoidMatch editor with FootballArena.EditorTools.BuildDemo.BuildSeeded.

Run commands from the project root in PowerShell. Launch without arguments for the original scene defaults. The following launches the experimental baseline at normal speed. F3 toggles decision diagnostics.

```powershell
& .\UnityProject\Builds\ArenaSeeded\ArenaSeeded.exe -arenaDemo base -continuous
```

Use a single comma-separated setting string. The baseline enables kickoff passing and prohibits own-half shooting. Wall passes, tactical DQN and adaptive styles are off. The learned walker and kicker supply motor control. The tactical rules choose an action and its target. The optional bandit updates the team's style from match experience. No new neural training is involved.

| Switch | Behavior |
|---|---|
| base | Reference configuration |
| both | Accept either foot and score reachable spots |
| edge | Allow controlled run-off on boundary approaches |
| meet | Move toward the committed pass target during the kicking animation, releasing on contact, interruption or timeout |
| precise | Limit the planned sideways error of flexible open-play passes to 0.8 m |
| steady | Limit recovery replanning to nearby attackers when the ball has remained still for at least four seconds |
| intercept | If a pass cannot be reached, minimize the predicted gap to the receiver |
| escape | Straight approach after six seconds without 25 cm of ball movement |
| recover | Replan stalled approaches and simplify late kicks |
| swap | Transfer a stalled approach to an available teammate |
| v2 | Load the touch-compatible motor model in the editor |
| touch or adjust | Enable normal or delayed soft touches with v2 |
| space | Score nine support candidates |
| receive | Predict the receiving point from the ball velocity |
| utility | Compare shooting, passing and carrying |
| long | Remove the own-half shooting restriction |
| return | Forward run after a pass |
| defend | Coordinate pressure and lane coverage |
| adaptive | Enable the existing team bandits |

## Experiment procedure

Use Windows Python with psutil, Unity CLI for editor work and nvidia-smi. Keep the laptop plugged in. Use one runner at a time. Keep source files, model versions and experiment settings unchanged for a given ID. The seeded player alternates kickoffs and varies the two defending players' opening lateral positions within 40 cm. Each experiment ID and block selects a new seed range. Arms share a seed per match. The editor and earlier runs including movement01 use unvaried opening positions. Do not pool those reports with seeded matches. Do not claim identical trajectories or independent samples from a repeated deterministic match.

```powershell
python experiments/test_arena_runner.py
python experiments/arena_runner.py feet_seeded01 base both --player --matches 6 --record
python experiments/arena_review.py feet_seeded01 drops --confirm
```

The review permits a 24-match-per-arm confirmation only when the screening metric improves and scoring, contact, falls and drop balls remain within bounds. It never changes the scene defaults. Read the review and individual blocks before adopting a configuration. Preserve the reference when the evidence is inconclusive. Do not combine several untested changes.

The default runner uses a clean open HumanoidMatch editor. The --player option uses an isolated headless candidate process per block. Keep both arms on the same backend. Editor-only drills use the existing five-zone approach drill, 10 starts per zone on each of two seeds. Check the raw zone positions before extrapolating to the pitch edge. Use the editor for v2 model experiments.

```powershell
python experiments/arena_drills.py feet01 base both
python experiments/arena_drills.py touch01 base v2 v2,touch v2,adjust
```

Screen in this order, adding one option to the latest accepted control. Use a fresh ID for every change. For example, if both feet qualify, compare both against both,edge. Run the touch-model control separately before enabling soft touches. Then evaluate recover, swap, space, receive, utility, return and defend. Check decision diagnostics and possession loss before interpreting aggregate statistics. Hold adaptive tactics aside until the fixed styles have shown distinct behavior.

Use 4 matches for smoke, 6 per arm for screening, 24 for confirmation and 72 for final validation. The runner reverses order every 12-match block pair. Each match has 180 seconds of playing time at 4×. A separate 12-second plumbing check is available through --seconds 12. Never cite those short games as gameplay evidence.

## Evidence and monitoring

Each experiment has its own directory under experiments/arena_runs with a manifest, sensor readings, validated blocks, summary.json and comparison.html. Raw player checkpoints and logs sit one level above. Avoid distributing raw logs, which may contain local paths and Unity account details. Open comparison.html locally and use its replay links. The offline viewer also accepts a raw replay JSON through its file picker. The replay is a top-down reconstruction from sampled positions. Check actual humanoid movement in Unity before release.

- Stationary excess counts playing seconds after the first six seconds within 25 cm of the ball anchor. Incidental contact does not reset it. Week-one automation uses this to screen escape and recovery separately.
- Legacy passes count finished kick animations. The new attempts count accepted kick starts, even when an animation is interrupted. A receiver must be the next distinct contact within four seconds. Restarts clear pending events. Do not subtract kickoff requests from the legacy total.
- Several players can approach at the same time. Approach and circling seconds are player-seconds. Turnovers count transitions of the last touching team and include contested touches. Use replays to distinguish settled possessions.
- Legacy passed records the original criteria. Use the consolidated releaseReady field in summary.json for the 72-match criteria. Under 30 open-play attempts, treat completion rates as exploratory. The comparison uses 1,000 matched-pair resampling draws for seeded runs and independent draws for historical runs and reports candidate minus control. It does not correct for dependence across repeated starting conditions.
- Create an empty experiments/arena_runs/STOP file to stop subsequent monitoring loops. Remove that flag before a deliberate restart. Reuse the same command and ID to resume at a validated block boundary. Partial files remain for diagnosis. A missing heartbeat pauses the player within 30 seconds or the editor within 60 seconds. A process left paused after an abrupt controller exit must be checked before resuming.
- Monitoring samples the first NVIDIA GPU, AC state, available physical RAM and Windows commit pressure. It suspends at 87°C or after 60 seconds at 85°C, and resumes after three minutes below 78°C. Three thermal pauses in an hour end a session. Below 1.5 GiB free, or on battery, the runner pauses. Below 3 GiB or above 90% commit, it recycles the managed process. A failed sensor stops unattended work. Only use the editor runner in a dedicated clean scene.

## Current experiment series

The December 16 right-foot reference produced five drop balls across six matches. The both-feet and boundary run-off arms each produced seven. Both options stay off for the next series. The second reference reproduced the first six-match reference exactly. Treat that as one reference sample. Its first match also held the ball within 25 cm of one location for 41.5 seconds despite contacts.

The seeded build measures the actual stationary interval during active play. Run the isolated escape, recovery, support, receiving and passing screens in order. Each promising arm gets a separate confirmation with fresh starts. Run the following only when there is no other controller or candidate process.

```powershell
python experiments/arena_overnight.py seeded01
```

Inspect each review.json and summary.json. Favor reductions in stationary excess and drop balls while protecting kick quality, contact, scoring and falls. An increase in available passing lanes alone is insufficient. Verify the completion counts and watch the replays. Do not treat repeated starting positions, paired samples from different builds or partial blocks as independent evidence.

The seeded01 series completed five screens. Recovery reduced excess stationary time from 23.06 to 9.63 seconds per match, but raised falls from 10 to 18 across six matches. No feature qualified. Utility raised attempts from four to fourteen while both arms completed one. Receiving completed one per arm. In the revision series use `python experiments/arena_overnight.py seeded02 --revision` for isolated steady recovery, interception and role handoff screens. Check for any active runner before launching.

The seeded02 handoff screen triggered a single takeover with no successful follow-up touch. Stationary excess increased by 2.18 seconds per match. Interception produced zero completions on five open-play attempts, compared with zero on one for the control. The next two isolated tests use `python experiments/arena_overnight.py seeded03 --passing`. Compare completed passes and attempts together. Do not infer reliable completion rates from these small samples.

## Tournament and final handoff

```powershell
python experiments/arena_tournament.py styles01 base
```

Replace base with the validated settings, excluding adaptive. The tournament maps Support, Press and Cautious to balanced, aggressive and defensive play. Each distinct pairing gets 12 matches per color assignment. payoff.json reports mean goal difference averaged across colors, best responses, pure equilibria and a zero-sum distribution. The diagonal is zero by symmetry. Treat the result as a finite-sample estimate.

Before release, inspect five consecutive normal-speed matches, retain original and candidate replays, verify the Windows build, document every missed gate and freeze the best stable version. The DQN parity fixture corresponds to the local r3-iter5 policy. Preserve the matching network and fixture together when moving between checkouts.

