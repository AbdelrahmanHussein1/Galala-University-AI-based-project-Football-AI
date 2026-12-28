# Arena control room

A local website that runs the AI Football Arena from one page: open Unity, watch a match live, run evaluations against the acceptance gates, browse past results and run the tests.

It is a small Python server (standard library only) plus plain HTML, CSS and JavaScript. Nothing is installed and nothing is loaded from the internet.

## Start it

Double-click `dashboard/run_dashboard.bat`, or from the project root:

```
.venv\Scripts\python.exe dashboard\server.py --open
```

Then use http://127.0.0.1:8765. Close the window (or press Ctrl+C) to stop the server. `server.py --port N` starts a copy on another port (the Unity stream is told which origin to allow).

Needs the `unity` command line tool on the PATH and the project's `.venv`. The Unity Editor is opened for you when a button needs it.

## Pages

| Page | What it does |
| --- | --- |
| Home | Editor status, defaults, last official result, recent jobs. "Open Unity" starts the Editor. |
| How it learned | Six short chapters for showing the project to someone: the recorded body from its first falls to walking and kicking, the architecture, a small PPO that learns in the browser, the trained DQN on a pitch you can rearrange, the rounds of continuous training, and the official results before and now. Arrow keys or Next change the chapter. |
| Live match | Starts with the best tested setup (the project's own kicker and walker, Flow and Smooth play on, Soft touches off); "Use best setup" brings it back after a change, and a kicker remembered from before the project's kicker changed is dropped. Pick the kicker, Flow, Soft touches, Smooth play, Stadium look (sunny-afternoon stands and crowd, on by default, looks only; see `docs/STADIUM_LOOK.md`), speed (1x, 2x, 4x) and video size (720p or 540p), press Play match. Shows the live video from the Unity camera with score, clock and counters. The speed buttons stay active while the match plays and change `Time.timeScale` at once. Stop ends it. |
| Evaluations | Quick check (2, 6 or 10 matches), Official 3x20, A/B (two kickers, blocks of 12). Progress ring, ETA, live log, then the gate table of each report. |
| Results | Every `*_eval.json` in `experiments/humanoid_match`, filterable, with details, a side by side compare, the training curves (kicker v6, flow v1, flow v2, then the continuous rounds up to the kicker in the game) and the models. |
| Tests and tools | Python tests, Unity PlayMode tests, the walkthrough notebook (local Jupyter) and the project docs. |

## What each button runs

All of it is a fixed, whitelisted sequence. The same steps as `experiments/humanoid_match/run_final_flowv2.sh`:

1. Start the Editor (`unity open`) and wait until it is ready and not compiling. An official run restarts it before each repeat.
2. Open `Assets/Scenes/HumanoidMatch.unity`, swap the kicker model **in memory** on every player, set `HumanoidMatch.smoothPlay`.
3. Enter Play, then set the static flags: `StadiumLook.Enabled` (the Stadium look switch, default on), `HumanoidPlayer.FlowOut`, `HumanoidKickAgent.FlowKick`, and for soft touches `TouchKicks`, `TouchWalkInFacing/Angle/Max` = 55 / 45 / 2.0 and `Brain.touchApproach` (the settings of `run_final_touchstand.sh`). Every other flag is first put back to the code's default, because the Editor keeps statics between Play sessions.
4. Live match: set `Time.timeScale`, start the video stream (below), then poll the `HumanoidMatch` stats (`BlueScore`, `OrangeScore`, `TimeRemaining`, `Stats.kicks`, ...) about three times a second. If the stream cannot start, it falls back to `capture game_view` screenshots.
5. Evaluation: `HumanoidMatchEvaluation.Begin(n, 4, 180)`, wait on `Progress()`, then `Report(label)` writes `experiments/humanoid_match/<label>_eval.json`. The gate table shows that report's own `passed` and gate flags; nothing is recomputed.
6. At the end (or on Stop or Cancel): reset the flags and time scale, stop Play and reopen the scene from disk. Nothing is saved.

Presets: Smooth play is off in every preset unless switched on, as in all official runs so far. The Editor draws at most 20 frames a second during an evaluation, so that the PC stays cool. Quick check = one run of 2, 6 or 10 matches. Official 3x20 = three Editor restarts of 20 matches (labels `<label>_r1` to `_r3`, about 50 minutes). A/B = blocks of 12 matches, A then B in odd blocks and B then A in even blocks (labels `<label>_a_1`, `<label>_b_1`, ...).

Python tests run `python -m pytest tests` (or `dashboard/tests`) in the venv and stream the output. Unity tests run `test run --mode playmode --filter FootballArena.Tests` and poll `test status`.

## Live video and speed

The picture is a real video stream from inside Unity, not screenshots. `UnityProject/Assets/Scripts/Dashboard/LiveStream.cs` (compiled in the Editor and development builds only) renders the match camera into its own `RenderTexture` every frame up to a target rate, reads it back with `AsyncGPUReadback`, encodes JPEG on a worker thread and serves it as MJPEG (`multipart/x-mixed-replace`) from a `TcpListener` bound to 127.0.0.1:8766:

* `GET /stream` is the video, `GET /status` is JSON (clients, frames sent, render and encode fps, encode ms, dropped frames, time scale).
* Every client gets the newest frame; stale frames are skipped, nothing is queued. CORS answers only the dashboard's own origin.
* The dashboard starts it right after Play (`LiveStream.Start(8766, 1280, 720, 75, 75)`, or 960x540 for the 540p choice) and stops it first when the match ends. While it runs `Application.runInBackground`, `vSyncCount` and `targetFrameRate` are set for speed and put back on stop. Stop also runs when Play mode exits, so the port is always released.
* The page reads the stream with `fetch`, decodes the newest frame with `createImageBitmap` and draws it on a canvas, so it can show the true delivered rate. The corner label reads "stream fps, render fps, encode ms". If `fetch` is refused it uses a plain `<img>`; if Unity cannot start the stream it uses screenshots.

The speed segment calls `POST /api/match/scale` `{"scale": 1|2|4}`. It only works while the live match is playing (otherwise 409), sets `Time.timeScale` in the Editor, logs the change and updates the job.

Measured on the development PC (720p, JPEG quality 75, target 75 fps, headless Chrome as the viewer): 73 to 74 fps rendered and delivered at 1x, 2x and 4x, encode about 7 to 10 ms a frame. Other programs on the PC lower this a little (62 to 70 fps was seen).

## Safety

* The server listens on 127.0.0.1 only and rejects other Host or Origin headers. Requests that change anything must be JSON `POST`s.
* There is no endpoint for shell commands or C#. The C# is built from fixed text plus validated values: a model name must be an existing `UnityProject/Assets/Models/<name>.onnx` of a kicker, a label must match `^[a-z0-9_]{1,40}$` and must not overwrite a report, counts and time scales come from fixed lists.
* One Editor job at a time (match, evaluation, Unity tests, open). Python jobs can run next to it.
* Before taking the Editor it checks whether it is already in Play mode. If an evaluation that this dashboard did not start is running (Codex or a script), it says so and refuses.
* It never edits game code, scenes or configs. Fallback screenshots go to `dashboard/.cache/` (ignored by git). The stream listens on loopback only.

## Files

* `server.py` - routes, job manager, server-sent events.
* `unity_bridge.py` - Unity CLI wrappers, match (with the stream), evaluation and test routines.
* `results.py` - reads reports, logs and models.
* `build_journey.py` - writes the numbers of "How it learned" (`static/journey.json`, `static/dqn.json`) from the training logs, the round history and the official reports; about 2 seconds.
* `record_motion.py` - records how the saved networks move the real body (`static/motion.json`) in the small training players; about a minute, no training and no matches.
* `static/` - the interface (near-black monochrome glass, one ice-blue accent used for primary actions, the active page, focus and live indicators; Bahnschrift numerals; no external fonts or images).
* `tests/test_dashboard.py` - `python -m pytest dashboard/tests -q` (validation, results parsing on the real reports, job manager, routes with Unity mocked).

## Endpoints

`GET /api/status`, `/api/results[?category=official|ab|diag|other]`, `/api/results/<name>`, `/api/models`, `/api/training`, `/api/label?base=`, `/api/docs`, `/api/docs/<key>`, `/api/match/frame.png` (fallback only), `/api/jobs`, `/api/jobs/<id>`, `/api/jobs/<id>/events` (SSE).

`POST /api/editor/open`, `/api/match/start`, `/api/match/scale`, `/api/match/stop`, `/api/eval/start`, `/api/tests/python`, `/api/tests/unity`, `/api/notebook/start`, `/api/jobs/<id>/cancel`.
