<div align="center">

# AI Football Arena

**Physics-simulated humanoids that learned to walk and kick from motion clips with reinforcement learning, playing 2-vs-2 football in Unity.**

![Unity](https://img.shields.io/badge/Unity-6000.6.10f1-black?logo=unity&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![ML-Agents](https://img.shields.io/badge/ML--Agents-1.1.0-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-EE4C2C?logo=pytorch&logoColor=white)
![Python tests](https://img.shields.io/badge/Python%20tests-296%20passing-brightgreen)
![Unity PlayMode tests](https://img.shields.io/badge/Unity%20PlayMode%20tests-403-brightgreen)
![Platform](https://img.shields.io/badge/platform-Windows-0078D6?logo=windows&logoColor=white)

<br>

<img src="dashboard/screenshots/live_stream.png" alt="The control dashboard showing a live match stream" width="900">

<sub>The local control dashboard playing a live match from the Unity Editor (real video stream, 73 to 74 fps measured).</sub>

</div>

A university project for **AIE314 AI Based Programming**. Four players, two per team, are physical bodies made of
rigid parts and joint motors. No animation plays: the legs move only because a neural network, trained with PPO,
drives the muscles. A scripted football brain decides where to go and when to pass or shoot, and the learned
**walker** and **kicker** carry that out. The repository also holds our own PPO trainer, a local control dashboard
that runs the Unity project from a web page, and a Python implementation of the course's algorithms.

---

## Table of contents

1. [Overview](#overview)
2. [Highlights and key results](#highlights-and-key-results)
3. [Screenshots](#screenshots)
4. [Architecture](#architecture)
5. [Repository structure](#repository-structure)
6. [Getting started](#getting-started)
7. [Usage](#usage)
8. [How it works](#how-it-works)
9. [Testing](#testing)
10. [Results and experiments](#results-and-experiments)
11. [Documentation index](#documentation-index)
12. [Known limitations and roadmap](#known-limitations-and-roadmap)
13. [Acknowledgements](#acknowledgements)
14. [License](#license)

---

## Overview

**The problem.** Football with learned players is usually done with simple sliding capsules. Here the players are
articulated humanoids (14 rigid parts, 13 joints, 29 moving axes) that must balance, walk, turn, stand still and kick
a ball with the same muscles, then play a match without falling over or stalling.

**The approach.** The project builds the player in layers, each one trained or written on top of the last:

1. **Imitation.** A walker and a kicker are trained with PPO to track Mixamo clips (a DeepMimic-style imitation
   reward). The clips are data to compare against and are never played.
2. **Skills.** The walker follows steering commands (turn, walk, stop); the kicker walks up to a ball and passes or shoots.
3. **Match.** A scripted football brain gives each player a role (attacker, defender, supporter) and switches
   between the two learned skills inside a 2-vs-2 match with rules, a clock and statistics.
4. **Evaluation.** Every change is judged with fixed gates on whole matches: interleaved A/B blocks, then three
   official runs of 20 matches.
5. **Course work.** In parallel, the Python side implements the algorithms of the course (agents, search,
   Q-learning, DQN, game theory, coalitions, game trees, multi-agent learning) with tests that reproduce the
   lecture and lab numbers, plus a learned tactical layer for the match.

**What was achieved.**

- Physics humanoids that walk, turn, stop and kick by imitating motion clips, with a kicker that kicks out of a
  jog and a walker that walks on after the strike ("kicks in one movement").
- A 2-vs-2 humanoid match that passes every acceptance gate in all three official 20-match runs
  (see [Highlights](#highlights-and-key-results)).
- Our own PPO trainer in one readable file ([`training/ppo_trainer.py`](training/ppo_trainer.py)) that trains both
  the humanoid skills and the capsule football players.
- A local web dashboard that opens Unity, plays a match with a live video stream, runs evaluations and tests, and
  browses results ([`dashboard/`](dashboard/README.md)).
- 296 passing Python tests and 403 Unity PlayMode tests.

---

## Highlights and key results

### Current default models

| Role | Model file (`UnityProject/Assets/Models/`) | What it is |
|---|---|---|
| Walker | `motor_steer_forever_r0035.onnx` | Steering walker from continuous training, started from `motor_steer_stand_v1` |
| Kicker | `motor_kick_forever_r0065.onnx` | Flow kicker from continuous training, started from `motor_kick_flow_v2`: more accurate, and steadier after the kick |
| Brain | `ScriptedFootballBrain` | Hand-written decisions; the tactical DQN exists but is off by default |

`FlowOut` (the walker takes over again right after the strike) and `FlowKick` (the kicker kicks from the jog clip)
are on by default. The model files are `.onnx` and run inside Unity with the Inference Engine; no Python is needed
to play a match.

### Official result of the adopted setup (3 runs x 20 matches)

Each run is 20 matches of 180 s at 4x speed with Unity restarted before the run. All three runs pass every gate
(`passed: true` in each report). Source:
[`final_k0065_20_r1_eval.json`](experiments/humanoid_match/final_k0065_20_r1_eval.json),
[`r2`](experiments/humanoid_match/final_k0065_20_r2_eval.json),
[`r3`](experiments/humanoid_match/final_k0065_20_r3_eval.json).

| Run | Goals / match | Kicks touching ball | Mean kick score | Falls / player-min | Passes completed | Shots on target | Slow seconds around a kick |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 3.45 | 96.9% | 0.802 | 0.083 | 75 / 94 | 76 / 101 | 0.001 |
| r2 | 3.45 | 98.5% | 0.780 | 0.100 | 65 / 99 | 80 / 109 | 0.007 |
| r3 | 3.95 | 98.2% | 0.811 | 0.121 | 84 / 102 | 77 / 101 | 0.006 |

Pooled over the 60 matches, against the setup before it (kicker `motor_kick_flow_v2`, `final_flowv2_20_r1` to `r3`):

| Pooled over 3 x 20 | before (flow v2) | now (r0065) |
|---|---:|---:|
| Goals / match | 4.07 | 3.62 |
| Kick score | 0.693 | 0.798 |
| Falls / player-min | 0.185 | 0.101 |
| Passes completed | 0.672 | 0.759 |
| Shots on target | 0.445 | 0.749 |
| Slow seconds around a kick | 0.036 | 0.005 |

The gain is the whole setup's, not the kicker's alone: the kick-off pass now goes to a receiver at the side, walkers
and kickers play their mean action, a shot is released only when it is aimed inside the goal, and receivers time their
run. Part of the better shots-on-target rate comes from holding back badly aimed shots. Goals per match are lower
mainly because fewer lost kick-off passes hand the other team a goal. The rules and tests behind each change are in
[`experiments/continuous/adopt_check.md`](experiments/continuous/adopt_check.md).

### The acceptance gates

A run passes only if all five hold (the `rule` field of every evaluation report):

| Gate | Condition |
|---|---|
| Touch | At least 80% of the kicks touch the ball |
| Kick score | Mean kick score (accuracy x power) of at least 0.6 |
| Goals | At least 1 goal per match |
| Falls | At most 0.5 falls per player-minute |
| No stall | The ball is never left untouched longer than the drop-ball limit (20 s) |

### Kicks in one movement

Players used to brake before every kick and stand still after it. The measure `KickFlow` records the hip speed from
1 s before the first touch to 2 s after it. Interleaved A/B blocks of 12 matches
(`docs/MOTOR_SKILLS.md`):

| | Standing kicks | FlowOut | FlowOut + FlowKick v1 |
|---|---:|---:|---:|
| Seconds below 0.5 m/s around a kick | 1.51 | 0.21 | 0.04 |
| Seconds until walking again | 2.03 | 0.54 | 0.55 |
| Slowest speed around a kick (m/s) | 0.02 | 0.20 | 0.56 |

Flow kicker v2 then fixed passes that left the foot too softly: the median ratio of pass speed to asked speed went
from 0.75 to 0.86 (`ab_flowv2.txt`, three blocks of 12 matches).

---

## Screenshots

The page "How it learned" shows the project to a visitor in six short, moving chapters: the recorded body from its first
falls to its kicks, the architecture, a PPO that learns live, the trained DQN, the training rounds and the results.

<img src="dashboard/screenshots/learning.png" alt="The How it learned page: the recorded body walking after its first falls, above the training curves" width="900">

The dashboard pages (all in [`dashboard/screenshots/`](dashboard/screenshots)):

| | |
|---|---|
| **Home** | **Live match** |
| <img src="dashboard/screenshots/home.png" alt="Dashboard home page" width="440"> | <img src="dashboard/screenshots/live.png" alt="Dashboard live match page" width="440"> |
| **Evaluations** | **Results** |
| <img src="dashboard/screenshots/evaluations.png" alt="Dashboard evaluations page" width="440"> | <img src="dashboard/screenshots/results.png" alt="Dashboard results page" width="440"> |
| **Tests and tools** | **Live stream** |
| <img src="dashboard/screenshots/tools.png" alt="Dashboard tests and tools page" width="440"> | <img src="dashboard/screenshots/live_stream.png" alt="Dashboard live stream" width="440"> |

### Stadium look

<img src="dashboard/screenshots/stadium_broadcast.png" alt="The match in the stadium look: striped pitch, LED boards and a crowd in the stands" width="900">

- A sunny afternoon: a low warm sun with soft shadows, a sky, and ACES tone mapping with light bloom and a vignette.
- A striped, textured pitch with markings, goal nets, goal-mouth wear and LED advertising boards.
- Tiered stands on all four sides with a crowd of about 3,300 instanced fans, drawn in one call; they cheer after a goal.
- Looks only: `StadiumLook.Enabled` (default on) or the dashboard's "Stadium look" switch on the Live page turns it off and
  restores the plain scene.
- Evidence: no colliders were added (92 before and after), a 6-match quick check passes all gates with the look on and
  off, and the live stream stays at 74 to 75 fps at 1x, 2x and 4x.

Details and measurements: [`docs/STADIUM_LOOK.md`](docs/STADIUM_LOOK.md).

---

## Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser"]
        UI["Dashboard page<br/>(static HTML, CSS, JS)"]
    end

    subgraph Py["Python (.venv)"]
        Srv["dashboard/server.py<br/>127.0.0.1:8765"]
        Bridge["unity_bridge.py<br/>whitelisted jobs"]
        PPO["training/ppo_trainer.py<br/>custom PPO"]
        Tac["training/tactics<br/>Q-learning, DQN, league"]
    end

    subgraph Unity["Unity 6000.6.10f1"]
        Ed["Editor"]
        Scene["HumanoidMatch scene<br/>HumanoidMatch + 4 HumanoidPlayer"]
        Brain["ScriptedFootballBrain<br/>roles, passes, shots"]
        Walk["Walker<br/>(HumanoidAgent)"]
        Kick["Kicker<br/>(HumanoidKickAgent)"]
        Inf["Inference Engine<br/>runs the ONNX models"]
        LS["LiveStream<br/>MJPEG 127.0.0.1:8766"]
    end

    Models[("ONNX models<br/>Assets/Models")]

    UI <-->|"HTTP + server-sent events"| Srv
    Srv --> Bridge
    Bridge -->|"unity CLI<br/>(open, script eval, test run)"| Ed
    Ed --- Scene
    Scene --> Brain
    Brain -->|"steer / stand / kick commands"| Walk
    Brain --> Kick
    Walk --> Inf
    Kick --> Inf
    Models --> Inf
    Scene --> LS
    LS -->|"MJPEG video"| UI

    PPO <-->|"ML-Agents communicator<br/>observations, rewards, actions"| Scene
    PPO -->|"exports"| Models
    Tac -->|"exports network"| Scene
```

| Layer | What it does | Where |
|---|---|---|
| **Unity scene** | Physics, ball, pitch, rules, statistics, camera and the four humanoid players | `UnityProject/Assets/Scenes/HumanoidMatch.unity`, `Assets/Scripts/Motor/` |
| **Motor skills** | Two ML-Agents agents per player: the walker (`HumanoidAgent`) and the kicker (`HumanoidKickAgent`). One runs at a time; each has its own ONNX model | `Assets/Scripts/Motor/` |
| **Football brain** | `ScriptedFootballBrain` sees a player only through the `IFootballPlayer` interface and gives it steer, stand, walk and kick commands every 0.2 s | `Assets/Scripts/ScriptedFootballBrain.cs`, `FootballPlayerCommands.cs` |
| **PPO trainer** | One Python file that connects to Unity over the ML-Agents communicator, trains, and writes `.pt` checkpoints and `.onnx` models | `training/ppo_trainer.py` |
| **Inference** | Trained actors run inside Unity with the Inference Engine (`com.unity.ai.inference`), so a match needs no Python | `Assets/Models/` |
| **Tactical layer** | An optional learned tactical policy (tabular Q or DQN, trained in a toy simulation and the real match) exported to C#; off by default | `training/tactics/`, `Assets/Scripts/Tactics/` |
| **Dashboard** | A local web server that drives the Unity Editor through the `unity` command line tool with fixed, validated jobs, and serves the page | `dashboard/` |
| **Live stream** | `LiveStream` renders the match camera into a `RenderTexture`, reads it back asynchronously, encodes JPEG on a worker thread and serves MJPEG on loopback | `Assets/Scripts/Dashboard/LiveStream.cs` |

---

## Repository structure

An annotated view of the important parts (not every file).

```text
.
├── README.md                     this file
├── HANDOFF.md                    older status and setup notes (history; some numbers are out of date)
├── requirements-lock.txt         exact Python packages (Python 3.10, CUDA 12.4 PyTorch)
├── config/                       training YAMLs
│   ├── motor_walk.yaml, motor_steer*.yaml, motor_run.yaml
│   ├── motor_kick*.yaml          kicker rounds, motor_kick_flow1.yaml, motor_kick_flow2.yaml
│   ├── stage1_approach.yaml, stage2_shoot.yaml, football_ppo_smoke.yaml   capsule football
│   └── tactics/                  Q-learning, DQN, self-play and evaluation settings
├── training/
│   ├── ppo_trainer.py            our own PPO trainer (one readable file)
│   └── tactics/                  toy 2v2 simulation, Q-learning, DQN, replay, self-play, league, Unity export
├── analysis/
│   ├── export_checkpoint.py      checkpoint (.pt) to ONNX, and a check that an export holds trained weights
│   ├── export_journal.py         training-journal HTML report
│   └── tactics/                  game theory, coalitions, game trees, tic-tac-toe, course report
├── tests/                        Python tests (course algorithms, DQN, game theory, MARL, ...)
├── dashboard/                    local control room (server, Unity bridge, static page, tests, screenshots)
├── experiments/
│   ├── humanoid_match/           evaluation reports (*_eval.json), A/B scripts (run_*.sh), logs, analysis scripts
│   ├── tactics/                  tactical-layer results (league_*.json, course_report.md) and helper scripts
│   ├── stage1_approach/, stage2_shoot/   capsule curriculum results
│   └── arena_*.py, pass_search*.py       arena experiments and their tests
├── docs/                         guides, rules, research notes and results (see the documentation index)
├── main_python_project/          presentation notebook (see its README)
└── UnityProject/                 the Unity project (open with 6000.6.10f1)
    ├── Assets/
    │   ├── Scenes/               HumanoidMatch, HumanoidMatchTrain, HumanoidMatch_24x16, MotorSkills,
    │   │                         MotorKick, Pitch, Training
    │   ├── Scripts/              capsule game: MatchManager, SoccerAgent, PlayerActuator, DrillController, ...
    │   │   ├── Motor/            humanoid: HumanoidBody, HumanoidAgent, HumanoidKickAgent, HumanoidPlayer,
    │   │   │                     HumanoidMatch, KickFlow, Imitation, MotionClip, BroadcastCamera, ...
    │   │   ├── Tactics/          TacticalBrain, DqnPolicy, ScriptedTacticalPolicy
    │   │   ├── Dashboard/        LiveStream (MJPEG video for the dashboard)
    │   │   └── ScriptedFootballBrain.cs
    │   ├── Editor/               HumanoidBuilder, HumanoidMatchBuilder, HumanoidMatchEvaluation, PitchBuilder, ...
    │   ├── Models/               trained ONNX policies
    │   ├── Characters/Footballer/   Mixamo characters and clips, baked motions
    │   └── Tests/PlayMode/       Unity PlayMode tests (assembly FootballArena.Tests)
    └── Packages/com.unity.ml-agents/   ML-Agents, embedded and patched for Unity 6000.6
```

Not in git: `results/` (trainer output), `training_logs/` (journal sessions), `training_snapshots/`, `.venv/`.

---

## Getting started

### Prerequisites

| Need | Version / note |
|---|---|
| OS | Windows (the dashboard, the `.bat` launcher and `pywin32` in the lock file are Windows-specific) |
| Unity Editor | **6000.6.10f1** (Unity Hub, or the Unity CLI: `unity install 6000.6.10f1`) |
| Python | **3.10** (3.10.1 to 3.10.12, as ML-Agents Release 22 requires) |
| Mixamo files | The two characters and six clips; see `UnityProject/Assets/Characters/README.md` |
| GPU | An NVIDIA GPU helps for training; not required |
| Unity CLI | The `unity` command on the PATH, only for the dashboard and the scripts in `experiments/` |

### Mixamo files (needed before opening Unity)

This public copy leaves out the raw Mixamo character and animation files, which may not be redistributed. Add them first,
as described in [`UnityProject/Assets/Characters/README.md`](UnityProject/Assets/Characters/README.md). The Python side
and the documents work without them.

### Install

```powershell
git clone https://github.com/AbdelrahmanHussein1/Galala-University-AI-based-project-Football-AI.git
cd Galala-University-AI-based-project-Football-AI

# Python environment (installs ML-Agents 1.1.0 and PyTorch 2.6 with CUDA 12.4)
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

Then open the folder `UnityProject/` with Unity 6000.6.10f1. The ML-Agents package is inside the project and already
patched, and the TextMeshPro essentials are committed, so there is nothing else to clone for Unity.

### Quick start

**Option A: play a match in the Editor.**
Open `Assets/Scenes/HumanoidMatch.unity` and press **Play**. No trainer is needed; the models are assigned in the
scene. The match is 2 vs 2 (White against Red), shows a scoreboard, and stops Play mode at full time. Press **C** in
the Game view to switch between the follow camera and the whole-pitch overview.

**Option B: use the dashboard.**
Double-click `dashboard/run_dashboard.bat`, or from the project root:

```powershell
.venv\Scripts\python.exe dashboard\server.py --open
```

Then use <http://127.0.0.1:8765>. The Editor is opened for you when a button needs it.

**Option C: check the Python side.**

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```

---

## Usage

### The control dashboard

A small Python server (standard library only) plus plain HTML, CSS and JavaScript. Nothing is installed and nothing
is loaded from the internet. Full reference: [`dashboard/README.md`](dashboard/README.md).

| Page | What it does |
|---|---|
| Home | Editor status, defaults, last official result, recent jobs; "Open Unity" starts the Editor |
| Live match | Starts with the best tested setup. Pick the kicker, Flow, Soft touches, Smooth play, speed (1x, 2x, 4x) and video size (720p or 540p), then Play match. Live video with score, clock and counters. The speed buttons work while the match plays |
| Evaluations | Quick check (2, 6 or 10 matches), Official 3x20, A/B (two kickers, blocks of 12), with progress, ETA, live log and a gate table per report |
| Results | Every `*_eval.json` in `experiments/humanoid_match`, filterable, with details, a side-by-side compare, training curves and the models |
| Tests and tools | Python tests, Unity PlayMode tests, the walkthrough notebook and the docs |

**Live video.** The picture is a real MJPEG stream from inside Unity (127.0.0.1:8766), not screenshots. Measured on
the development PC (720p, JPEG quality 75, target 75 fps, headless Chrome as the viewer): 73 to 74 fps rendered and
delivered at 1x, 2x and 4x, with an encode time of about 7 to 10 ms a frame. Other programs on the PC lower this
a little (62 to 70 fps was seen). If the stream cannot start, the dashboard falls back to screenshots.

**Safety.**

- The server listens on 127.0.0.1 only and rejects other Host or Origin headers; anything that changes state is a JSON `POST`.
- There is no endpoint for shell commands or C#. Jobs are fixed sequences with validated values: a model name must
  be an existing `UnityProject/Assets/Models/<name>.onnx` of a kicker, a label must match `^[a-z0-9_]{1,40}$` and
  must not overwrite a report.
- One Editor job at a time. If an evaluation that the dashboard did not start is running, it says so and refuses.
- It never edits game code, scenes or configs. At the end of a job it resets the flags and the time scale, stops
  Play and reopens the scene from disk without saving.

### Play a match

In the Editor, open `HumanoidMatch.unity` and press Play, or use the dashboard's Live match page. A match is 3
minutes of playing time (the clock stops for kick-offs and goals), with a 2 s kick-off countdown. Match rules and
statistics are described in [`docs/MOTOR_SKILLS.md`](docs/MOTOR_SKILLS.md) ("The match, played properly"). The
capsule game's rules are in [`docs/RULES.md`](docs/RULES.md).

### Run evaluations

`HumanoidMatchEvaluation` (an Editor class) plays N matches back to back and writes
`experiments/humanoid_match/<label>_eval.json`. The easiest way is the dashboard's Evaluations page. The same steps
run from the shell scripts, which drive the open Editor through `experiments/tactics/uc.sh`:

| Preset | What it is | Script |
|---|---|---|
| Official 3x20 | Three Editor restarts of 20 matches each (about 50 minutes), labels `<label>_r1` to `_r3` | `experiments/humanoid_match/run_final_flowv2.sh` |
| A/B | Interleaved blocks of 12 matches, A then B in odd blocks and B then A in even blocks | `experiments/humanoid_match/run_flowv2_ab.sh` (flow v1 against v2) |
| Quick check | One run of a few matches | the dashboard's Quick check |

<details>
<summary>Commands (from the project root, Git Bash or any POSIX shell)</summary>

```sh
# official 3 x 20 for the flow v2 setup
sh experiments/humanoid_match/run_final_flowv2.sh

# interleaved A/B of flow v1 against flow v2: blocks 1 to 3
sh experiments/humanoid_match/run_flowv2_ab.sh 1 3

# analysis of that A/B
.venv/Scripts/python.exe experiments/humanoid_match/analyse_flowv2_ab.py
```

Inside Play mode of `HumanoidMatch.unity`, the evaluation entry points used by the scripts are:

```text
FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(20, 4f, 180f)   // matches, time scale, seconds per match
FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()
FootballArena.EditorTools.HumanoidMatchEvaluation.Report("my_label")    // writes <label>_eval.json
```

The diagnostics script `run_flowv2_ab.sh` overwrites the tracked `kick_diagnostics.csv` and `kick_traces.csv`;
its header says to `git checkout` them afterwards.

</details>

### Train a motor skill

Training uses [`training/ppo_trainer.py`](training/ppo_trainer.py) with a YAML from [`config/`](config). Open the
matching scene in the Editor, start the trainer, and press Play when it prints "Waiting for Unity". Each config's
header has the exact command for its run. Stop with Ctrl+C: it saves `results\<run-id>\checkpoint.pt` and the `.onnx`.

<details>
<summary>Commands from the config headers</summary>

```powershell
# 1. Walker (scene MotorSkills.unity)
.venv\Scripts\python.exe training\ppo_trainer.py config\motor_walk.yaml --run-id motor_walk_seed1 --seed 1

# 2. Steering walker, starting from the walker (scene MotorSkills.unity)
.venv\Scripts\python.exe training\ppo_trainer.py config\motor_steer.yaml --run-id motor_steer_seed1 --seed 1 --init results\motor_walk_seed5\checkpoint.pt

# 3. Kicker, starting from the walking network (scene MotorKick.unity)
.venv\Scripts\python.exe training\ppo_trainer.py config\motor_kick.yaml --run-id motor_kick_seed1 --seed 1 --init results\motor_walk_seed5\checkpoint.pt --fresh-critic

# 4. Walker that stands still and starts and stops (13 minutes at time scale 20)
.venv\Scripts\python.exe training\ppo_trainer.py config\motor_steer_stand.yaml --run-id motor_steer_stand_v1 --seed 1 --init results\motor_steer_seed4_s05\checkpoint.pt --time-scale 20

# 5. Flow kicker v1: 3M steps from the match kicker v6 (scene MotorKick.unity)
.venv/Scripts/python.exe training/ppo_trainer.py config/motor_kick_flow1.yaml --run-id motor_kick_flow_v1 --seed 1 --init results/motor_kick_match_v6/checkpoint.pt --time-scale 20

# 6. Flow kicker v2: 2M steps from flow v1 (about 29 minutes)
.venv/Scripts/python.exe training/ppo_trainer.py config/motor_kick_flow2.yaml --run-id motor_kick_flow_v2 --seed 1 --init results/motor_kick_flow_v1/checkpoint.pt --time-scale 20
```

TensorBoard: `.venv\Scripts\tensorboard.exe --logdir results`. The first runs started from the project's own seeds and
checkpoints in `results/`, which is not in git; the trained policies themselves are in `UnityProject/Assets/Models/`.

</details>

The capsule football stages use the same trainer (`config\stage1_approach.yaml`) or `mlagents-learn`.

### Export and use a model

The trainer writes `Humanoid.onnx` (and `Humanoid-<steps>.onnx` every 500,000 steps) to `results\<run-id>\`. To use
one: copy it into `UnityProject/Assets/Models/`, select the players' skill objects in the scene, set
**Behavior Parameters > Model** to it, and press Play without a trainer. For a checkpoint that must be exported
again, or an export that must be checked for trained weights:

```powershell
.venv\Scripts\python.exe analysis\export_checkpoint.py results\<run-id>\Football\checkpoint.pt out.onnx
```

(options `--hidden`, `--layers`, `--obs`, `--actions` must match the run; see the script's header).

### The walkthrough notebook

[`main_python_project/AI_Football_Arena_Walkthrough.ipynb`](main_python_project/AI_Football_Arena_Walkthrough.ipynb)
walks through how the humanoid was trained: environment and rewards, actor, critic and PPO, a small continuous-control
exercise using the project's real PPO code, the training curriculum and commands, results and deployment, and the
tactical Q-learning and DQN demo. See [`main_python_project/README.md`](main_python_project/README.md).

```powershell
.venv\Scripts\python.exe -m pip install -r main_python_project/requirements.txt
.venv\Scripts\python.exe -m jupyter notebook main_python_project/AI_Football_Arena_Walkthrough.ipynb
```

---

## How it works

### Motor skills: a body that moves its own muscles

Details: [`docs/MOTOR_SKILLS.md`](docs/MOTOR_SKILLS.md).

**The body.** Built from the footballer character's own skeleton (Mixamo, 1.8 m) by `HumanoidBuilder` and driven by
`HumanoidBody`: 14 rigid parts, 13 `ConfigurableJoint`s with human ranges and 29 moving axes, each with a drive whose
strength the policy sets at every decision. A first version with Unity `ArticulationBody` joints could not hold a
standing pose (the ankle motor delivered about 1/500 of its torque), so the body follows the recipe of the ML-Agents
Walker example.

**Learning problem.** Ten decisions per second; 42 actions (29 joint targets and 13 strengths); the walker observes
289 values (291 with the clip phase) and the kicker adds 12 ball inputs (303). A fall ends the episode with a reward
of -1.

**Imitation reward** (`Imitation.cs`, `MotionClip.cs`): each Mixamo clip is baked into the poses of the 14 parts and
compared per physics step, as in DeepMimic:

`0.65 exp(-0.5 sum joint angle errors^2) + 0.1 exp(-0.02 sum joint spin errors^2) + 0.15 exp(-2 sum hand/foot position errors^2) + 0.1 exp(-10 body velocity error^2)`

Episodes start at a random moment of the clip, in its pose and already moving. The walker's reward mixes the task
reward and the imitation reward (`motor_imitation: 0.7`); falling behind the clip ends the episode.

**Walker versus kicker.**

| | Walker (`HumanoidAgent`) | Kicker (`HumanoidKickAgent`) |
|---|---|---|
| Job | Stand, walk, turn, stop on command (heading and speed) | Walk up to the ball and pass or shoot at an asked ball speed |
| Reward | Speed match x facing x posture x head height, plus imitation | Approach (progress to the ball), then 10 x accuracy x power once, 0.2 s after a foot first touches the ball; then a balance (or, with `FlowKick`, flow) phase; -1 for a fall |
| Starts from | Idle, walk and jog clips | The walking network (`--init`, 12 new inputs start at weight 0, `--fresh-critic`) |
| Clips | Idle, Walking, Dribble (the jog) | Soccer Pass, Strike Foward Jog |

The kick reward is only paid if a **foot** touches first, and it is a product of accuracy (1 at the target, 0 at 45
degrees off) and power (ball speed against asked speed), so a pass at shot speed scores low. Mixamo clips used are
in `UnityProject/Assets/Characters/Footballer/`.

### The custom PPO trainer

[`training/ppo_trainer.py`](training/ppo_trainer.py) is the whole learning algorithm in one file, written for this
project and documented in [`docs/PPO_TRAINER.md`](docs/PPO_TRAINER.md): an actor and a critic, generalized advantage
estimation, the clipped PPO objective, running observation normalization, and an ONNX export that Unity loads like an
ML-Agents model. It reads the same YAML configs as `mlagents-learn`. Details that mattered for the 42-dimension
humanoid: the probability ratio is per action dimension (`ratio: per_dimension`), and the entropy bonus is averaged
over dimensions, because the summed version made exploration noise grow instead of narrow.

### Training journey and model lineage

Each row continues from the one before it (`--init`). Numbers are from `docs/MOTOR_SKILLS.md`.

| Step | Models | Key change | Result |
|---|---|---|---|
| Walk | `motor_walk_seed1` to `seed5` | Imitation reward, gentler scales than DeepMimic, walking ends when the body falls 1 m behind the clip, then idle and walk first | seed4: steady 1.50 m/s walker; seed5: best walker, no jog |
| Steer | `motor_steer_seed2` to `seed4` | The command changes during an episode (turn, start, stop) | `seed4` walks whole matches |
| Kick | `motor_kick_seed1`, `seed3` to `seed7` | Pass and shot are one policy keyed by the asked speed; a posture-based balance reward after the kick | `seed6`: passes about 0.95, shots about 0.72 at 14 to 17 m/s |
| Match kicker | `motor_kick_match_v1` to `v6` | Fine-tune on exactly the walk-ins and speeds the match asks for, then a larger kick reward (10 to 20) | v6 meets the kick-score gate: 0.621 mean over 3 x 20 |
| Stand-still walker | `motor_steer_stand_v1` | Half of the episodes stand, stand/walk switch every 3 s | Falls -0.10 per player-minute; adopted |
| Flow kicker v1 | `motor_kick_flow_v1` | `FlowKick`: kick from the jog clip, reference waits for the body, walk on after the touch | Walk-ins kicked 97.3% in training; slow time around a kick 0.04 s; passes too soft (0.72x asked) |
| Flow kicker v2 | `motor_kick_flow_v2` | `kick_under_power_exponent` 2: a 16% under-hit costs 30% | Pass speed 0.75x to 0.86x of asked; pooled kick score 0.639 to 0.693; adopted |

The match was also tuned without retraining: a wider approach (`4.5 m / 45 degrees / 5 m`) adopted, a walk-start
snap fix, and several ideas measured and left off because they did not pay (committed approach, stopping to turn,
a looser pass rule, a faster-turning walker).

### The scripted brain and the rules

`ScriptedFootballBrain` decides every 0.2 s per team. It reaches the players only through `IFootballPlayer`, so the
same brain can drive other bodies and serve as the opponent a learned brain is compared with.

- **Attacker** (the player nearest the ball): passes when the teammate is 3 to 14 m away and at least 3 m nearer the
  goal with no opponent on the pass line; otherwise shoots at the point of the goal mouth farthest from the opponents.
  It kicks the way it is already walking when that ends close enough to the aim (`FlexKick`).
- **Defender**: goal-side, on the line from its own goal to the ball.
- **Supporter**: 5 m ahead of the ball toward the goal, on the far side.
- Avoidance of other players and of the boards.

The body keeps its skills inside what they were trained for (`HumanoidPlayer`): turns of at most 90 degrees at a
time, a kick only while walking and close to the kick spot, each stand or walk at least 1 s. The match
(`HumanoidMatch`) keeps statistics (goals, kicks, kick score, passes, shots, falls by activity, drop balls, longest
time untouched, kick flow) that the evaluation writes to JSON. A ball untouched for 20 s is dropped nearer the
centre spot. Optional behaviours (`smoothPlay`, soft touches, adaptive tactics and others) are flags and are off
unless a document says otherwise.

### Kicks in one movement (FlowOut and FlowKick)

Three causes made players stop around a kick: the match kick clip is a standing pass, the kicker was rewarded for
standing still for 1.5 s after the touch, and the hand-over back to the walker snapped the pose.

- **`FlowOut`** (`HumanoidPlayer.FlowOut`): the kick ends 0.3 s after the score is measured and the walker takes
  over already walking, starting at the moment of its clip closest to the kick pose.
- **`FlowKick`** (`HumanoidKickAgent.FlowKick`): every kick uses the jog shot clip; after the touch the command is to
  walk on at 1.5 m/s and `FlowReward` replaces the balance reward. Training found that the released clip ran ahead
  of a walking body, so the kick reference now waits for the body until the strike.
- **`KickFlow`** is the measure: hip speed from 1 s before the touch to 2 s after; the slow time fell from 1.51 s to
  0.04 s (see [Highlights](#highlights-and-key-results)).

Both flags are on by default; the match kicker is `motor_kick_forever_r0065`, trained on from `motor_kick_flow_v2`.

### Evaluation methodology

- **Gates on whole matches** (see [the gates](#the-acceptance-gates)). Training scores are never the adoption test.
- **Interleaved A/B.** Two variants are played in alternating blocks of 12 matches (A, B, then B, A) so that drift in
  the machine or the Editor cancels; results are compared pairwise with bootstrap intervals.
- **Official 3x20.** Three runs of 20 matches of 180 s at 4x, with Unity restarted before each run.
- **Adoption rule.** A change becomes the default only if the official 3 x 20 passes every gate in every run; single
  A/B blocks are screening. Changes that did not meet this stay behind flags and are recorded as null results.
- **Reports.** Each run writes one JSON with the totals, the five gate flags, a `passed` flag and a `perMatch` list.

### Course algorithms (Python side)

All of it is offline Python on a toy 2-vs-2 simulation plus the course's own worked examples. Every row of the
mapping in [`docs/COURSE_CONCEPTS.md`](docs/COURSE_CONCEPTS.md) names the code and the test that pins it to the
lecture or lab numbers.

| Topic | Modules | Tests |
|---|---|---|
| Intelligent agents (PEAS, reflex, model-based, goal-based, utility, learning) and search (BFS, DFS, A*) | `training/tactics/agents.py`, `search.py` | `tests/test_lecture1_agents.py` |
| MDP, Q-learning, epsilon-greedy, decay, parameter sweeps, Lab 3 traces | `training/tactics/q_learning.py`, `gridworlds.py`, `sweeps.py` | `tests/test_q_learning_course.py` |
| DQN (replay, target network, masks) | `training/tactics/dqn.py`, `replay.py` | `tests/test_dqn.py`, `tests/test_export_dqn.py` |
| Game theory: normal form, dominance, Nash, mixed equilibria, zero-sum games | `analysis/tactics/payoff_matrix.py`, `equilibria.py` | `tests/test_game_theory.py` |
| Coalitions: Shapley value and the core | `analysis/tactics/coalition.py` | `tests/test_game_theory.py` |
| Game trees: backward induction, minimax, alpha-beta, tic-tac-toe | `analysis/tactics/game_tree.py`, `tictactoe.py` | `tests/test_game_tree_lab05.py`, `tests/test_tictactoe.py` |
| Multi-agent learning: independent Q-learning, self-play, league | `training/tactics/marl.py`, `league.py` | `tests/test_marl.py` |
| Toy football simulation, scripted policy, Unity export and parity | `training/tactics/toy_env.py`, `scripted.py`, `export_unity.py`, `export_dqn_unity.py` | `tests/test_toy_env.py`, `tests/test_policy_ties.py`, `tests/test_unity_profile.py`, `tests/test_real_data.py` |

What the learned tactical layer showed ([`docs/COURSE_CONCEPTS.md`](docs/COURSE_CONCEPTS.md)): on the toy simulation
the DQN beats the scripted policy (+1.05 goals per match, pooled) but fails the pre-set no-collapse test, and
self-play with an opponent pool did not help (reported as a negative result). Trained from the real match, the DQN
was still slightly behind the scripted brain (-0.42 goals per match [-0.74, -0.12] over 144 matches per arm), so it
stays deployed, tested against parity fixtures and **off by default**.

---

## Testing

| Suite | Count | Command |
|---|---:|---|
| Python: course algorithms, DQN, game theory, MARL, Unity profile, trainer | 251 | `.venv\Scripts\python.exe -m pytest tests -q` |
| Python: dashboard (validation, results parsing, job manager, routes with Unity mocked) | 30 | `.venv\Scripts\python.exe -m pytest dashboard/tests -q` |
| Python: experiment helpers | 15 | `.venv\Scripts\python.exe -m pytest experiments/test_arena_runner.py experiments/test_pass_search.py experiments/test_pass_search_v2.py -q` |
| Unity PlayMode (`FootballArena.Tests`) | 403 | Dashboard "Tests and tools", or the Unity Test Runner (PlayMode, filter `FootballArena.Tests`) |

The three Python suites together are **296 passed**, and the Unity suite **403 passed** (2026-12-27). The Unity
tests cover the capsule game (rules, agents, drills, journal), the humanoid body, imitation, kicking, steering,
symmetry and mirroring, flow, the football brain and the tactical layer. The embedded ML-Agents tests also run
unless filtered and print expected errors.

From the shell, with the Editor open: `unity test run --mode playmode --filter FootballArena.Tests` and
`unity test status` (what the dashboard runs).

---

## Results and experiments

| Where | What |
|---|---|
| `experiments/humanoid_match/*_eval.json` | One report per evaluation run: official runs (`final_*`), A/B blocks (`ab_*`), diagnostics |
| `experiments/humanoid_match/run_*.sh` and `*.log` | The exact script behind each result and its log |
| `experiments/humanoid_match/ab_flowv2.txt` | Pooled summary of the flow v1 against v2 A/B |
| `experiments/humanoid_match/*_kicks.csv` | Per-kick diagnostics behind the A/B analyses |
| `experiments/humanoid_match/SMOOTH_PLAY.md` | Screening results of the opt-in Smooth Play controller |
| `experiments/tactics/` | League results and `course_report.md` for the course algorithms |
| `experiments/stage1_approach/`, `stage2_shoot/` | Capsule curriculum evaluations |
| `docs/MOTOR_SKILLS.md` | The narrative of every round, with the evidence and the decision |

**Reading an evaluation report.** The top-level fields are the totals over the matches: `goalsPerMatch`,
`kickTouchRate`, `meanKickScore`, `fallsPerPlayerMinute`, `longestWithoutTouch`, `passes` and `passesCompleted`,
`shots` and `shotsOnTarget`, and the kick-flow measures (`kickFlowSlowSeconds`, `kickFlowMinSpeed`,
`kickFlowSecondsToWalk`). The gate flags are `touchGate`, `scoreGate`, `goalGate`, `fallGate` and `stuckGate`,
`passed` is their conjunction, `rule` states them in words, and `walkModel`, `kickModel`, `label`, `unity` and `utc`
record what produced it. `perMatch` has the same measures per match.

---

## Documentation index

| Document | What it is |
|---|---|
| [`docs/AI_Football_Arena_Project_Report.pdf`](docs/AI_Football_Arena_Project_Report.pdf) | The final project report |
| [`docs/AI_Football_Arena_Presentation.pptx`](docs/AI_Football_Arena_Presentation.pptx) | The presentation |
| [`LINKS.md`](LINKS.md) | Repositories, data, tools and papers |
| [`HANDOFF.md`](HANDOFF.md) | Early status, file map and setup notes (history; its test counts and plan status are out of date) |
| [`docs/AI_Football_Arena_Project_Guide.md`](docs/AI_Football_Arena_Project_Guide.md) | The original project plan and motivation |
| [`docs/AI_Football_Arena_Master_Implementation_Plan.md`](docs/AI_Football_Arena_Master_Implementation_Plan.md) | Implementation roadmap for the course work and the Unity integration |
| [`docs/COURSE_CONCEPTS.md`](docs/COURSE_CONCEPTS.md) | Course concepts mapped to Python modules and tests, with the tactical-layer results |
| [`docs/CURRICULUM.md`](docs/CURRICULUM.md) | Capsule football stages, gates, runs and the bugs found |
| [`docs/MOTOR_SKILLS.md`](docs/MOTOR_SKILLS.md) | The humanoid: body, imitation, walking, kicking, the match, every tuning round and its result |
| [`docs/PPO_TRAINER.md`](docs/PPO_TRAINER.md) | Our PPO trainer, section by section, and how it differs from ML-Agents |
| [`docs/OBSERVATIONS_AND_ACTIONS.md`](docs/OBSERVATIONS_AND_ACTIONS.md) | The capsule agent's 31 observations, 4 actions and rewards |
| [`docs/RULES.md`](docs/RULES.md) | Match rules of the capsule game as implemented |
| [`docs/TRAINING_JOURNAL.md`](docs/TRAINING_JOURNAL.md) | The milestone journal: events, saved sessions and the HTML report |
| [`docs/ARENA_VALIDATION.md`](docs/ARENA_VALIDATION.md) | The seeded demo build and the arena experiment switches |
| [`docs/RESEARCH_IDEAS.md`](docs/RESEARCH_IDEAS.md) | Related research and what to try next |
| [`docs/HUMANOID_BALL_APPROACH_RESEARCH.md`](docs/HUMANOID_BALL_APPROACH_RESEARCH.md) | Notes on training the humanoid's ball approach and strike |
| [`docs/HUMANOID_MATCH_LIVE_OBSERVATIONS.md`](docs/HUMANOID_MATCH_LIVE_OBSERVATIONS.md) | Timestamped observations of a live match and follow-up steps |
| [`docs/STADIUM_LOOK.md`](docs/STADIUM_LOOK.md) | The stadium look: what it adds, how to switch it off, collider and frame-rate checks |
| [`dashboard/README.md`](dashboard/README.md) | The control dashboard in full |
| [`main_python_project/README.md`](main_python_project/README.md) | The walkthrough notebook |
| [`experiments/humanoid_match/SMOOTH_PLAY.md`](experiments/humanoid_match/SMOOTH_PLAY.md) | The Smooth Play experiment |

---

## Known limitations and roadmap

Everything here is stated in the repository's own documents.

**Open or opt-in behaviour**

- **Soft touches stay opt-in** (`HumanoidPlayer.TouchKicks`, `ScriptedFootballBrain.touchApproach`, kicker
  `motor_kick_touch_v1`). On the stand-still walker they pass every gate in the official runs, but drop balls fall
  only 25% and the falls margin shrinks, so they are not the default. See `docs/MOTOR_SKILLS.md`, "Soft touches in
  real matches".
- **Smooth Play is on in the match scene and on the dashboard's Live page, and off in the official evaluations**
  (`HumanoidMatch.smoothPlay`). In its first screening, with the older models, it cut circling time
  (36.24 s to 25.22 s) but had more falls (8 against 6), and the controlled passing drill completed 5 of 8 against 6 of
  8 for the normal controller (`experiments/humanoid_match/SMOOTH_PLAY.md`).
- **Pass speed was still under the ask with flow v2**: the median was 0.86x the asked speed (the earlier non-flow
  kicker reached about 1.08x).
- **Guarding the goal is built and off** (`ScriptedFootballBrain.guard`): over 160 matches the team with it was
  0.11 goals a match better [-0.26, +0.48], which is within chance.
- **The tactical DQN** is slightly worse than the scripted brain in the real match and is off by default.

**Simplifications in the match**

- Players' bodies do not collide with each other (`playersCollide` off) and pass through the boards
  (`playersHitBoards` off), because the walker was trained in open space.
- There is no learned get-up skill: fallen players are stood back up by the match rules.
- The walker's top speed is about 1.5 m/s; running is postponed for lack of a plain running clip.
- The falls gate has a run-to-run spread, so a single 20-match run does not always pass it; the adopted setup does
  in all three official runs.

**Engineering notes**

- **Domain reload is off in this project**, so static flags survive Play sessions. The dashboard resets every flag to
  the code default before a run; do the same in your own scripts.
- Keep every capsule football player on team id 0 until self-play, and check a new export against its checkpoint
  (`analysis/export_checkpoint.py`).
- The dashboard needs Windows, the `unity` command line tool and the project's `.venv`, and runs one Editor job at a time.
- The capsule football models were deleted at the owner's request; only the humanoid models are trained now. The
  capsule scripts, scenes, configs and result tables are kept as history (`docs/CURRICULUM.md`).

**Roadmap** (`docs/RESEARCH_IDEAS.md`, in its own priority order)

1. Multiple critics in `ppo_trainer.py`, aimed at the falls gate.
2. A reward-weight population search for the kicker.
3. Observation noise in kicker training.
4. Self-play for the tactical layer once the motor skills are settled (`training/tactics/marl.py` already has it for the toy simulation).

---

## Acknowledgements

- **Unity ML-Agents**: the Python communicator (`mlagents` 1.1.0) and the Unity package (embedded, patched for Unity 6000.6).
- **Unity Inference Engine** (`com.unity.ai.inference`) for running the ONNX models, and the Universal Render Pipeline.
- **PyTorch** and **ONNX** for training and export.
- **Mixamo** for the character and the animation clips used as imitation references.
- **DeepMimic** (Peng et al.) for the imitation reward design, and the research listed in
  [`docs/RESEARCH_IDEAS.md`](docs/RESEARCH_IDEAS.md), including DeepMind's work on humanoid football.
- **Proximal Policy Optimization** (Schulman et al., 2017) and **Generalized Advantage Estimation**
  (Schulman et al., 2016), as implemented in the custom trainer.
- The lecture and lab material of AIE314 AI Based Programming for the algorithms in `training/tactics` and `analysis/tactics`.

## License

No license file yet. Until one is added, all rights are reserved by default. The embedded ML-Agents package keeps its
own license in [`UnityProject/Packages/com.unity.ml-agents/LICENSE.md`](UnityProject/Packages/com.unity.ml-agents/LICENSE.md).
