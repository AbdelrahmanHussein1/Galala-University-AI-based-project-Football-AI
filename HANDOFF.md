# Handoff: AI Football Arena

Where the project stands, where everything is, and how to pick it up. Last updated 24 November 2026.

## Where it stands

| Plan week | Item | Status |
|---|---|---|
| 1 | Setup: Unity 6000.6.10f1, ML-Agents Release 22 (patched for Unity 6.6), Python 3.10 + PyTorch CUDA | Done |
| 2 | Pitch, ball, goals, four players, rules, Stage 0 tests | Done |
| 3 | Agents: observations, actions, keyboard control, scoreboard | Done |
| extra | Training journal: milestones, live panel, saved sessions, HTML report | Done |
| 4 | Curriculum stage 1 (approach) | **Done, gate passed**: 99.2% within 10 s on 3,786 held-out episodes |
| 4 | Curriculum stage 2 (shoot) | **In progress**: three runs, best 30.7% on held-out starts (gate 60%). Cause found: players never face the ball. Fixed by slower backwards/sideways running; stages 1 and 2 need retraining (docs/CURRICULUM.md) |
| extra | Our own PPO trainer, one readable file | **Done**: stage 1 reached 99.8 to 100% in training, like mlagents-learn (docs/PPO_TRAINER.md) |
| stretch | Physical humanoid that learns its own muscles (walk, jog, run, kick: pass and shoot), shaped by your Mixamo clips (DeepMimic imitation) | **Ready to train** (you): body, rewards, imitation, tests, configs done. Kicking (`MotorKick.unity`, `motor_kick.yaml`) starts from the walking network. See docs/MOTOR_SKILLS.md |
| 5 to 12 | Passing, scripted opponents, 2v2, self-play, experiments, polish, report | Not started |

Tests: **108 Play Mode tests, all passing** (`Assets/Tests/PlayMode`). Run them filtered to the `FootballArena.Tests`
assembly; the embedded ML-Agents tests also run otherwise and print expected errors.

**Watching:** every training scene shows all 16 arenas or humanoids in a grid (G: grid / single, Tab or 1-9: follow
one, P: snapshot) and saves a snapshot every 5 minutes to `training_snapshots/` (docs/MOTOR_SKILLS.md, "Watching a
training").

**Next steps:**
- **Motor skills (you run it, hours):** open `Assets/Scenes/MotorSkills.unity`, then
  `.venv\Scripts\python.exe training\ppo_trainer.py config\motor_walk.yaml --run-id motor_walk_seed1 --seed 1` and press
  Play. Full instructions and what to watch: `docs/MOTOR_SKILLS.md`. Kicking comes after walking, in
  `Assets/Scenes/MotorKick.unity` with `config/motor_kick.yaml --init results\motor_walk_seed1\checkpoint.pt`.
- **Football:** retrain stage 1 under the new running speeds, then stage 2 (`config/stage1_approach.yaml`,
  `config/stage2_shoot.yaml`), with `mlagents-learn` or our trainer.

## Where everything is

| Path | What |
|---|---|
| `docs/AI_Football_Arena_Project_Guide.md`, `.pdf` | The original plan |
| `docs/RULES.md` | Match rules as implemented |
| `docs/OBSERVATIONS_AND_ACTIONS.md` | The 31-value observation, 4 actions, every reward, and where they differ from the guide and why |
| `docs/CURRICULUM.md` | Stages, gates, every stage 1 run, and what went wrong (three real bugs, with evidence) |
| `docs/TRAINING_JOURNAL.md` | The milestone journal: rules, files, report |
| `config/` | Training YAMLs: `stage1_approach.yaml`, `stage2_shoot.yaml`, `football_ppo_smoke.yaml` |
| `experiments/stage1_approach/` | Held-out evaluation results (JSON) for every stage 1 run, and run 1's config |
| `experiments/stage2_shoot/` | Stage 2 run configs and training-progress tables |
| `analysis/export_journal.py` | Builds the offline HTML training report from a `training_logs/` session plus the trainer's logs |
| `analysis/journal_report_template.html` | The report page (also opens on its own: drop in `session.json` and `events.jsonl`) |
| `training/ppo_trainer.py` | Our own PPO trainer, one readable file (see docs/PPO_TRAINER.md) |
| `docs/MOTOR_SKILLS.md`, `docs/PPO_TRAINER.md` | The physical humanoid and our trainer, explained (with research sources) |
| `config/motor_walk.yaml`, `config/motor_run.yaml`, `config/motor_kick.yaml` | Humanoid training: walk, run, kick |
| `UnityProject/Assets/Characters/Footballer/` | The two Mixamo characters and five clips, textures, URP materials, humanoid prefabs, baked `Motions/` |
| `UnityProject/Assets/Scripts/Motor/` | The humanoid: body, walking agent and kicking agent (rewards, falls), imitation reward and baked clips, ball touch, ground contact, camera |
| `UnityProject/Assets/Scripts/TrainingViewer.cs` | The grid of cameras and the snapshots in every training scene |
| `UnityProject/Assets/Editor/HumanoidBuilder.cs` | Builds the humanoid prefabs, `Assets/Scenes/MotorSkills.unity` and `MotorKick.unity` (menu Football Arena) |
| `analysis/drill_progress.py` | Drill success rate and kicks over training, from a journal session |
| `analysis/export_checkpoint.py` | Exports a trainer checkpoint to ONNX; also checks an export holds trained weights |
| `requirements-lock.txt` | Exact Python packages |
| `UnityProject/` | The Unity project (open with Unity 6000.6.10f1) |
| `UnityProject/Assets/Scenes/Pitch.unity` | One arena, HUD, journal panel: watch and play (Blue 1 on the keyboard) |
| `UnityProject/Assets/Scenes/Training.unity` | 16 arenas for training and gate checks |
| `UnityProject/Assets/Scripts/` | Game code (below) |
| `UnityProject/Assets/Editor/PitchBuilder.cs` | Rebuilds the arena prefab, both scenes, materials and textures from code (menu: **Football Arena**) |
| `UnityProject/Assets/Editor/DrillEvaluation.cs` | Curriculum gate checks on held-out seeds |
| `UnityProject/Assets/Models/` | Trained policies: `stage1_approach_v4_seed1.onnx` (current), `stage1_approach_v3_seed1_fixed.onnx` |
| `UnityProject/Packages/com.unity.ml-agents/` | ML-Agents 3.0.0, embedded and patched for Unity 6000.6 (Sentis to InferenceEngine) |
| `training_logs/` (not in git) | Journal sessions, written while a trainer is connected |
| `results/` (not in git) | Trainer output: checkpoints, TensorBoard logs |

### Game code (`UnityProject/Assets/Scripts/`)

| File | Role |
|---|---|
| `MatchManager.cs` | Rules: score, clock, seeded kickoffs, goals, end reasons (terminal vs time-limit truncation), auto restart |
| `PlayerActuator.cs` | The only way a player moves or kicks; limits shared by every controller |
| `SoccerAgent.cs` | The ML-Agents agent: observations (player's own frame), actions, rewards and shaping |
| `DrillController.cs` | Curriculum drills (Match, Approach, Shoot), held-out evaluation seeds |
| `BallContactTracker.cs` | Turns touches into passes, interceptions, shots, blocks and goal context |
| `TrainingJournal.cs`, `MilestoneCatalog.cs` | Milestones and saved sessions |
| `JournalPanel.cs`, `ScoreboardHud.cs` | On-screen journal and scoreboard |
| `Ball.cs`, `PlayerBody.cs`, `GoalTrigger.cs`, `Palette.cs`, `PitchDimensions.cs` | Building blocks |

## Setting it up on another machine

1. **Unity:** install Editor **6000.6.10f1** (Unity Hub, or the Unity CLI: `unity install 6000.6.10f1`). Open `UnityProject/`.
   - The ML-Agents package is inside the project, already patched. Nothing to clone for Unity.
   - TextMeshPro essentials are committed.
2. **Python:** use Python **3.10** (3.10.1 to 3.10.12):

       py -3.10 -m venv .venv
       .venv\Scripts\python.exe -m pip install -r requirements-lock.txt

   (Installs ML-Agents 1.1.0 and PyTorch 2.6 with CUDA 12.4.)
3. **Check:** open `Training.unity`, run `mlagents-learn config\football_ppo_smoke.yaml --run-id smoke`, press Play.

## Things to know before changing anything

- **The character files** come from Mixamo; see `UnityProject/Assets/Characters/README.md`.
- **Football players run 6 m/s forward, 4 sideways, 3 backwards.** Models trained before this change do not match the game.
- **Keep every player on team id 0** until self-play. Two team ids make ML-Agents 1.1.0 export an untrained policy.
  Always check a new export against its checkpoint (`analysis/export_checkpoint.py`).
- **Shaping uses `shaping_gamma` 1.** The guide's 0.99 pays idle players when the potential is negative.
- **Observations are 31 values in the player's own frame.** The guide says "27"; its own sum is 28, plus 3 absent-player
  flags. Changing the observation invalidates every trained model.
- **The kick acts when its action is above 0.** ML-Agents divides the network's output by 3, so a higher threshold
  stops the policy kicking. A miss also starts the 0.5 s cooldown.
- **Approach episodes last 30 s**; the stage 1 gate still counts success within 10 s (as in the guide).
- **The UHD Game view setting** (menu Football Arena, Set Game View To UHD) is per session and may need reapplying after
  restarting the Editor.
- **The rendering quality** (4x MSAA, 4096 shadows) is set on the project's URP asset, so it applies to every scene.
- **Training-journal sessions** are only saved while a trainer is connected. Make the report with
  `.venv\Scripts\python.exe analysis\export_journal.py`.
