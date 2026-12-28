# Training journal

The journal records what happens during training: the first time each team earns a reward, touches the ball,
scores, completes a pass or shows a tactic, plus every match and a summary every 25 matches.
It shows live in the game and saves everything to disk. A report turns a saved session into one HTML page.

## Using it

| What | How |
|---|---|
| See it live | Open `Assets/Scenes/Pitch.unity` and press Play. The panel is on the right; **J** hides it. A banner announces each new milestone. |
| Save a session | Train as usual (`mlagents-learn ...`, then Play). Sessions are saved **only while a trainer is connected**. The panel says whether the current session is being saved. |
| Where it goes | `training_logs/<date-time>_training/` in the project root (ignored by git). In a built game, `training_logs/` next to the game, or `-journal-dir <path>`. |
| Make the report | `.venv\Scripts\python.exe analysis\export_journal.py` (latest session; finds the matching `results/<run-id>` by time). Options: `--session`, `--run`, `--no-trainer`. Writes `report.html` into the session folder. |
| Open the report | Double-click `report.html`. It needs no internet. `analysis/journal_report_template.html` also opens alone: drop `session.json` and `events.jsonl` on it (no trainer curves that way). |

Change when it saves with `recordToDisk` on the **Training Journal** object: `TrainingOnly` (default), `Always`, `Never`.

## Files in a session folder

| File | Contents |
|---|---|
| `session.json` | Settings (Unity version, match length, decision period, time scale...), running totals, and the full milestone catalog. Rewritten as the session goes, so it is current even after a crash. |
| `events.jsonl` | One JSON object per line: `milestone`, `match` (every match, with its counts) and `snapshot` (averages over the last 25 matches). |
| `milestones.json` | Every unlocked milestone, in order. |
| `report.html` | Made by the exporter. |

## Steps

Each milestone records **agent decisions**: decisions made by all agents in the session so far.
This is the same number as the trainer's step count. Checked: a 60k-step run ended at trainer step 60,512
with 30,262 decisions per team. It also records wall-clock time, simulated time and the match number.

## How events are detected (`BallContactTracker`)

| Event | Rule |
|---|---|
| Touch | A kick that connects, or a player's body bumping the ball. Bumps by the same player within 0.2 s count once. |
| Pass | A kick, then the next touch is by a teammate within 4 s, after the ball traveled at least 3 m, with no one else touching it in between. If the kicker touches it again first, it was not a pass. |
| Interception | A kick, then the next touch (by anyone else) is by an opponent, within 4 s. |
| Shot | Judged one physics step after a kick: moving toward the attacked goal at 4 m/s or more, from within 20 m of it, on a straight-line path that crosses the goal line no more than 1.5 m wide of the mouth. |
| Shot on target | A shot whose path crosses inside the mouth (allowing for the ball's radius). |
| Block | An opponent touches the ball within 3 s of a shot on target. |
| Goal | Credited to the last player to touch the ball. If that player was on the defending team, it is an **own goal**. |
| Assisted goal | Scored by the receiver of a completed pass, before the opponent touched the ball. |
| Counter-attack goal | Scored within 6 s of the scoring team's interception. |
| Quick strike | Scored within 5 s of a kickoff. |
| Long-range goal | The scorer's last touch was a shot taken 12 m or more from the goal. |

Limits worth stating in the report:
- A shot's path is a straight line, ignoring height, bounces and spin.
- With two players per team, any two passes in a row are a one-two.
- **Tactics are detectable behaviors, used as evidence of a tactic. They do not prove the agents intended one.**

## Milestones (49)

Each team milestone is tracked separately for Blue and Orange (19 × 2 = 38), plus 11 session-wide ones.

| Category | Milestones |
|---|---|
| Reward | First reward earned, first penalty |
| Ball | First touch, first kick |
| Attack | First shot, first shot on target, first goal (own goals by the opponent do not count) |
| Teamwork | First completed pass, first team goal (assisted) |
| Tactic | First one-two, first passing move (3 passes in a row), first quick strike, first long-range goal, first counter-attack goal |
| Defense | First interception, first block |
| Match | First match won, first win without conceding |
| Mishap | First own goal |
| Session-wide | 10 / 100 / 1,000 / 10,000 goals; 10 / 100 / 1,000 / 10,000 passes; 100 / 1,000 / 10,000 matches |

The exact wording of every rule is in `MilestoneCatalog.cs`, and the report shows it next to each milestone.

## Tests

`Assets/Tests/PlayMode/JournalTests.cs` (17 tests) covers:
- every detection rule above, including the edge cases (short taps, slow passes, the kicker retouching, losing the ball);
- once-only unlocking;
- the saved files;
- the summaries;
- not saving practice sessions.
