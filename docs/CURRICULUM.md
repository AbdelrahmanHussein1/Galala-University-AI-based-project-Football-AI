# Curriculum

> **Model cleanup (2026-12-07).** The capsule models (`stage1_approach_v3_seed1_fixed.onnx`, `stage1_approach_v4_seed1.onnx`) and the local
> `results/stage1_*`, `results/stage2_*` checkpoints were deleted at the owner's request: from now on only the humanoid models are trained.
> The capsule scripts, scenes, configs and result tables stay as history, and the models remain recoverable from git history (before this
> commit). Last check of the approach model on the then-current code: 80.2% within 10 s on 506 episodes (gate 80%, was 99.2% under the old movement;
> `experiments/stage1_approach/stage1_approach_v4_seed1_current_code_eval.json`). Stage 2 (shooting) was not retrained.


The stages and gates come from the project guide, section 9. Each stage is a drill run by `DrillController` in
`Assets/Scenes/Training.unity` (16 arenas). It is chosen by the `drill` environment parameter in the stage's YAML under `config/`.

## Status

| Stage | Drill | Status |
|---|---|---|
| 1 | Approach | **Gate passed**: 99.2% of 3,786 held-out episodes reached the ball within 10 s (gate 80%). Model: `UnityProject/Assets/Models/stage1_approach_v4_seed1.onnx` |
| 2 | Shoot | **In progress, gate not reached**: best run 30.7% on held-out starts (gate 60%). Three runs; see "Stage 2 runs". |
| 3 to 6 | Passing, 1v1, 2v1/2v2, self-play | Not started |

## Stages implemented

| Stage | Drill | Episode | Success | Gate (held-out starts) |
|---|---|---|---|---|
| 1 | Approach: Blue 1 alone, ball still, both anywhere on the pitch at least 3 m apart | **30 s** | the ball within reach (0.95 m) | at least 80% **within 10 s** |
| 2 | Shoot: Blue 1 alone, ball in the half it attacks, player 2 to 5 m from the ball, open goal | 15 s | a goal | at least 60% within 15 s |

- Approach episodes last 30 s (changed from 10 s on request). The gate still follows the guide and counts reaching the
  ball within 10 s. Reports show both numbers.
- Only the learner plays a drill. The other three players are switched off and appear absent (all zeros) in its observations.
- **Every player has team id 0**, so the trainer sees one shared policy. Self-play (stage 6) will give Orange team id 1.
- Starts are seeded. Training arena *i* uses seeds from 1 + *i* x 1,000,000 upward. Gate checks use seeds from
  **900,000,000** upward, which training never reaches.

## How to train and check a stage

1. Open `Assets/Scenes/Training.unity`. Run `.venv\Scripts\mlagents-learn.exe config\<stage>.yaml --run-id <run-id> --seed 1`,
   then press Play.
2. Copy `results/<run-id>/Football.onnx` to `UnityProject/Assets/Models/<run-id>.onnx`.
3. Press Play again, with no trainer connected. Run
   `FootballArena.EditorTools.DrillEvaluation.Begin(<drill>, "Assets/Models/<run-id>.onnx")`. This loads the model into
   every player (inference, sampling as in training) and restarts all 16 arenas on held-out seeds at 20x speed.
4. After at least 200 episodes, run `DrillEvaluation.Report(<drill>, "<run-id>", "Assets/Models/<run-id>.onnx")`. This
   writes `experiments/<stage>/<run-id>_eval.json`.

To check that an exported `.onnx` holds the trained weights, or to rescue a checkpoint, use
`analysis/export_checkpoint.py results/<run-id>/Football/checkpoint.pt <out>.onnx`.

The guide also asks for three independent training seeds before calling a method reliable. That comes in week 9;
every run here uses seed 1.

## Stage 1 runs

All runs use the guide's hyperparameters (PPO, batch 1024, buffer 10240, learning rate 3e-4, 2 x 128, 3 epochs,
gamma 0.99), seed 1 and 16 arenas.

| Run | Change from the previous run | Steps | Held-out result | Notes |
|---|---|---|---|---|
| `stage1_approach_seed1` | first run: shaping discount 0.99 (as in the guide), observations in the pitch's frame, 10 s episodes | 300k | 0.9% * | training showed no learning |
| `stage1_approach_v2_seed1` | shaping discount 1 | 300k | 0.8% * | training showed little learning |
| `stage1_approach_v3_seed1` | observations in the player's own frame | 500k | 0.6% *, then **90.0%** from the checkpoint | learned (episode length 99 to 42 decisions) |
| `stage1_approach_v4_seed1` | 30 s episodes; one shared policy (team id 0) | 500k | **99.2% within 10 s**, 100% within 30 s, mean 3.47 s, 3,786 episodes | **gate passed**; export verified |

\* These numbers measured the **untrained** network, not the trained one (see "The export bug" below). Runs 1 and 2 cannot be
re-evaluated from their checkpoints, because they were trained with the old pitch-frame observations, which the game no
longer produces. Their conclusions rest on their training curves.

### What went wrong, and what was learned

**1. The guide's shaping formula paid for idling (run 1).**
- With F = gamma x phi(s') - phi(s), gamma = 0.99 and phi = -distance / 24 (negative), standing still earns
  (1 - gamma) x |phi| every decision. That is about 0.25 per episode for idling 12 m away.
- In training, episode length stayed at about 97 of 100 decisions, so successes were almost never seen. Meanwhile the
  reward rose from 0.14 to 0.30: the policy was being paid for distance.
- Fix: use 1 inside the shaping term (`shaping_gamma`, default 1). A regression test checks that standing still pays nothing.

**2. Observations must be in the player's own frame (runs 2 and 3).**
- Run 2 still learned almost nothing: entropy stayed at 1.41, which is a Gaussian with sigma 1 on 4 actions.
- Its observations used the pitch's axes, while its actions are relative to the player's body. Moving toward the ball
  needed the network to rotate one into the other.
- Run 3 put every vector in the player's own frame, as the guide asks, and learned within about 250k steps.

**3. The export bug: ML-Agents exported the wrong policy (runs 1 to 3).**
- Blue and Orange had different team ids. The game connects before the trainer's `drill` setting arrives, so the first
  episode runs as a normal match and registers Orange's policy too. In the drills Orange is switched off and never trains.
- ML-Agents 1.1.0 exports the **first** policy it registered, but saves the **last** one in `checkpoint.pt`. Every
  `.onnx` therefore held the untrained Orange network: byte-identical across runs and checkpoints. Meanwhile
  `checkpoint.pt` held the trained Blue one.
- The trainer had warned about this: "Trainer has multiple policies, but default behavior only saves the first".
- How it was found: three different models gave the same actions. The ONNX weights were identical, and the checkpoint's
  differed by up to 0.995.
- Fix: every player uses team id 0, so one shared policy (run 4 connected exactly one: `Football?team=0`). Run 4's
  `.onnx` matches its checkpoint exactly and differs from the untrained network.
- `analysis/export_checkpoint.py` re-exports a checkpoint. That is how run 3 was recovered (90.0%).

## Stage 2 runs

Both runs start from `stage1_approach_v4_seed1` (`--initialize-from`), with the guide's hyperparameters, seed 1, 16 arenas
and 15 s episodes. Success rates below are from training episodes (`analysis/drill_progress.py`). No held-out
evaluation was run, since neither came near the gate. Tables: `experiments/stage2_shoot/`.

| Run | Change | Steps | Training success | Kicks on the ball per episode |
|---|---|---|---|---|
| `stage2_shoot_seed1` | first run | 2M | 7% rising to **26%**, levelling off | 0.007 at the start, 0.000 at the end |
| `stage2_shoot_v2_seed1` | kick acts above 0 (was 0.5); a miss starts the cooldown | 0.76M * | 8% rising to 22% (run 1 had about 18% at the same point) | 0.25 at the start, 0.01 by 4,000 episodes |
| `stage2_shoot_v3_seed1` | `reward_progress` 0.02 -> 0.5 | 2M | 10% rising to **37%**, then 28.5% at the end; **30.7% on 926 held-out episodes** | 0.19 at the start, 0.00 from 8,000 episodes |

\* Stopped by the machine running low on memory, not by a training error. The checkpoint is saved.

**What was found.**
- **The policy could hardly kick.** ML-Agents 1.1.0 sends clamp(sample, -3, 3) / 3 to the game (`action_model.py`), so a
  kick threshold of 0.5 needed a raw sample above 1.5 standard deviations. Run 1 scored only by running the ball in.
  Fixed for run 2 (`PlayerActuator.KickThreshold` = 0, with tests). A missed kick now also starts the cooldown; before,
  the -0.01 miss penalty could be paid on every decision. The stage 1 model was trained under the old rule; its gate
  result still stands, because approach success is counted the moment the ball is in reach, before any kick can land.
- **The policy still learns not to kick.** In run 2 kicks started at 0.25 per episode, then fell to almost none. An unaimed
  kick usually sends the ball somewhere useless, and nothing rewards an aimed one until the ball is in the net.
- **Stage 2 is effectively a sparse-reward task.** The ball-progress potential goes from 0 (own goal line) to 1 (opponent's),
  so with the guide's weight of 0.02 carrying the ball the whole pitch is worth 0.02, against 1 for the goal.

**Run 3: why the kicks still never land.** With the run 3 model in the drill (no trainer):
- **0 of 646 kick attempts touched the ball.** Yet the policy wants to kick: probing it with the ball 0.7 m ahead gives a
  30 to 40% chance of a kick per decision.
- In 12 of 16 arenas the ball was **behind** the player, which was backing into it at full speed.
- The cause is the movement model: a player runs **6 m/s in every direction**, backwards and sideways included. Facing
  the ball has no cost and no benefit, so neither stage taught the player to face it. A kick needs the ball in front
  (within 70 degrees).
- Turning was checked and works (`Turn_RotatesThePlayer_AtTheTurnRate`). The commanded turn flips sign between
  decisions (sampling noise), which made it look stuck at first.

**Proposed next change** (not made yet): slower backwards and sideways running, as for a real player, so the fastest
way to the ball is to face it. Stage 1 would then need retraining under the new movement.

Why run 3 raised `reward_progress`: the guide gives its weights as "proposed initial weights, not universal defaults",
and a potential-based term does not change which policy is best. It helped (26% to 37% in training) but did not fix
the kicking.

## Verifying inference (done once, after patching ML-Agents)

Unity's inference was compared with the same ONNX model run in Python (the `onnx` reference evaluator):
- three fixed states, deterministic mode;
- Unity and Python agreed to 6 x 10^-9 on all four actions;
- repeating a decision gave identical actions.

So the patched Sentis-to-InferenceEngine path computes the network correctly. The earlier 3DBall check could not show
this: an almost untrained 3DBall policy and a do-nothing one score about the same.

The re-exported run 3 policy also behaves sensibly in plain terms:
- ball ahead: forward +0.39;
- ball behind: back -0.17 and turns;
- ball right: right +0.19;
- ball left: left -0.22;
- it does not kick while approaching.
