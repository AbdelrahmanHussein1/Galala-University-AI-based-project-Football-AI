# Our PPO trainer (`training/ppo_trainer.py`)

The whole learning algorithm in one Python file of about 450 lines, written for this project. It trains both the
football players (`config/stage*.yaml`) and the physical humanoid's muscles (`config/motor_*.yaml`). The Unity game sends
observations and rewards and receives actions. Everything that learns is in this file.

`mlagents-learn` (the ML-Agents trainer package) does the same job across many files. Both read the same YAML configs
and produce models the game runs the same way. This file exists so the learning can be read and explained line by line.

## How to run it

Open `Assets/Scenes/Training.unity` in the Editor, then from the project root:

    .venv\Scripts\python.exe training\ppo_trainer.py config\stage1_approach.yaml --run-id own_stage1 --seed 1

Press Play. The trainer prints a line every 20,000 steps. It writes the following to `results/<run-id>/`:
- `checkpoint.pt`
- `Football-<steps>.onnx` every 100,000 steps
- `Football.onnx` at the end
- TensorBoard logs (`tensorboard --logdir results`)

Curriculum: start the next stage from this one with `--init results/<run-id>/checkpoint.pt`.

## What is where

| Section in the file | What it does | Key idea |
|---|---|---|
| 1. Settings | Reads `behaviors.Football` and `environment_parameters` from the YAML | Same hyperparameters as the project guide, section 10 |
| 2. Networks | `Actor`: obs -> mean of a Gaussian over 4 actions, plus a learned std. `Critic`: obs -> V(s) | Two separate 2 x 128 networks with Swish activations |
| 3. Experience | Each agent's steps are kept in a `Segment`, cut at the episode end or at 128 steps, then turned into advantages | Generalized Advantage Estimation |
| 4. PPO update | 3 passes over 10,240 samples in minibatches of 1,024 | The clipped surrogate objective |
| 5. Export | Wraps the actor in the input and output names Unity looks for, saves ONNX (opset 9) | The game cannot tell which trainer made the model |
| 6. Main loop | Connect, act for every agent asking for a decision, collect, update, log, save | 16 arenas run in parallel; all players share one policy |

## The algorithm in five lines

1. **Act.** For each agent that asks for a decision, sample a ~ N(mu(s), sigma) from the actor. Store s, a, log pi(a|s)
   and V(s).
2. **Reward.** At its next decision the game reports the reward for that action. When the episode ends, or after 128
   steps, the agent's segment is closed.
3. **Advantage (GAE).** Going backward through the segment:
   - delta_t = r_t + gamma V(s_t+1) - V(s_t)
   - A_t = delta_t + gamma lambda A_t+1
   - The value after the last step is 0 if the episode truly ended (a goal), and V(s) if it was only cut (time limit or
     128 steps). A time limit is not a real ending.
4. **Update (PPO).** With r = pi_new(a|s) / pi_old(a|s):
   - loss = -min(r A, clip(r, 1 - eps, 1 + eps) A) + 0.5 (return - V)^2 - beta x entropy
   - The clip stops one batch from moving the policy far.
5. **Repeat** until `max_steps` agent decisions. The learning rate, beta and eps decay linearly to the end.

## Details worth knowing

- **Actions are squashed as ML-Agents does:** the game receives clamp(sample, -3, 3) / 3. PPO learns from the raw
  sample. This is why the kick acts above 0 (see `OBSERVATIONS_AND_ACTIONS.md`).
- **Truncation vs termination:** the game marks a time limit as "interrupted". The trainer then bootstraps with V(s)
  instead of 0. This matches `EndEpisode` vs `EpisodeInterrupted` in `SoccerAgent.cs`.
- **Advantages are normalized** over the whole buffer before each update, so the reward scale does not change the step size.
- **Value clipping:** the value loss is also clipped around the old estimate, as in ML-Agents and the PPO paper's code.
- **Entropy is averaged over action dimensions**, as in ML-Agents (`distributions.py`), whose `beta` value we use.
  An earlier version summed it. That made the bonus 42 times stronger for the humanoid, and its exploration noise
  grew from 1.0 to 1.54 in 1M steps instead of narrowing.
- **Observation normalization** (`normalize: true`):
  - running mean and variance (Welford's method), x -> clip((x - mean) / std, -5, 5);
  - updated after each PPO update, saved in the checkpoint, and built into the exported ONNX;
  - used for the humanoid, as in ML-Agents' Walker. The football observations are already scaled by hand.
- **The probability ratio** (`ratio:` under hyperparameters):
  - `joint`, the default and the PPO paper's form: one ratio per sample, from the whole action's probability;
  - `per_dimension`, ML-Agents' form: one ratio per action dimension, each clipped on its own;
  - the humanoid has 42 action dimensions. With `joint`, the product over 42 dimensions swung so much that the
    clip fraction climbed to 25% within 850k steps and exploration grew instead of narrowing, so its configs use
    `per_dimension`.
- **Steps** are agent decisions summed over all agents, as ML-Agents counts them, so step counts compare directly.
- **Starting from a network with fewer inputs** (`--init`, `load_widened`): the kick task adds 12 ball inputs at the end
  of the walking observation. The first layer's weights for the old inputs are copied, and the new ones start at 0, so
  the new network first computes exactly what the old one did. The normalizer keeps the old inputs' statistics and
  forgets its sample count down to one buffer, so it adapts to the new task quickly.
- **Game statistics:** values the game reports through ML-Agents' `StatsRecorder` (for example `Kick/Score`) are
  averaged per summary, printed on the progress line, and written to TensorBoard.

## Differences from ML-Agents' PPO

| | Ours | ML-Agents 1.1.0 |
|---|---|---|
| Probability ratio | `joint` (PPO paper) by default; `per_dimension` as an option, used for the humanoid | One ratio per action dimension |
| Observation normalization | optional (`normalize`), built into the ONNX | optional (`normalize`) |
| Code | 1 file | the `mlagents.trainers` package (trainer, buffer, optimizer, policy, networks, settings, export) |
| Extra features | none | curiosity, self-play, recurrent memory, multi-behavior, resume |

The ML-Agents features we do not have are not used by this project yet. Self-play (stage 6) would need them added here.

## References

- Schulman, Wolski, Dhariwal, Radford, Klimov (2017). *Proximal Policy Optimization Algorithms.* arXiv:1707.06347.
- Schulman, Moritz, Levine, Jordan, Abbeel (2016). *High-Dimensional Continuous Control Using Generalized Advantage
  Estimation.* arXiv:1506.02438.
