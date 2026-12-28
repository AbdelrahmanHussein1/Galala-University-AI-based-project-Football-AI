# Motor skills: a physical humanoid that learns to move its own muscles

The project guide's stretch goal: the players learn to balance, walk, run and kick with joint motors, instead of
playing animations. The character's legs move only because the learned policy drives its joints. No animation
clip plays.

## How to train it (you)

1. Open `UnityProject` in Unity 6000.6.10f1 and open `Assets/Scenes/MotorSkills.unity` (16 humanoids).
2. In a terminal at the project root:

       .venv\Scripts\python.exe training\ppo_trainer.py config\motor_walk.yaml --run-id motor_walk_seed1 --seed 1

3. When it prints "Waiting for Unity", press **Play**. The screen shows all 16 humanoids at once (see "Watching a
   training" below).
4. Leave it running. Progress prints every 50,000 steps. Look at:
   - **length**: decisions per episode, 10 per second. It starts near 17 (1.7 s before falling) and should climb as
     balance is learned, toward 600 (a full 60 s episode).
   - **reward** per episode.
5. Stop at any time with Ctrl+C. It saves `results\motor_walk_seed1\checkpoint.pt` and `Humanoid.onnx`. It also
   saves `Humanoid-<steps>.onnx` every 500,000 steps.
6. Step 2, running, starts from the walking network:

       .venv\Scripts\python.exe training\ppo_trainer.py config\motor_run.yaml --run-id motor_run_seed1 --seed 1 --init results\motor_walk_seed1\checkpoint.pt

7. Step 4, kicking (shoot and pass), starts from the walking (or running) network. Open
   `Assets/Scenes/MotorKick.unity` instead, then:

       .venv\Scripts\python.exe training\ppo_trainer.py config\motor_kick.yaml --run-id motor_kick_seed1 --seed 1 --init results\motor_walk_seed5\checkpoint.pt --fresh-critic

   The progress line adds `Kick/Score` (0 to 1), `Kick/Foot first` (share of touches made with a foot) and
   `Kick/Ball speed`. See "Step 4: kicking" below.
8. Watch a trained model: copy the `.onnx` into `UnityProject/Assets/Models/`, select the humanoids in the scene,
   set **Behavior Parameters > Model** to it, and press Play without a trainer running.
9. TensorBoard: `.venv\Scripts\tensorboard.exe --logdir results`.

Time: ML-Agents' Walker, the same kind of body, trains for **30 million steps**. Here that is roughly 5 hours at
about 1,700 steps per second, more with other programs open. Close memory-heavy programs first: one earlier run was
stopped when free memory fell below 2 GB.

## Watching a training (`Assets/Scripts/TrainingViewer.cs`)

Every training scene (football `Training.unity`, `MotorSkills.unity`, `MotorKick.unity`) opens in a **grid**: one
small numbered camera per humanoid or arena, all 16 on screen.

| Key | |
|---|---|
| G | grid / single view |
| Tab, 1 to 9, 0 | follow one full screen (0 is the 10th); football: the scoreboard follows it too |
| P | save a snapshot now |

While a trainer is connected, the screen is also saved every 5 minutes to `training_snapshots/<scene>_<start time>/`
(project root, not in git), named by minutes and Academy step. A run leaves a picture of how it learned.

The grid is redrawn 5 times a second into one image, not every frame. Drawing all 16 views every frame slowed training
by about 40% (238 against 394 physics steps per second); redrawn 5 times a second it costs nothing measurable.

## The body (`Assets/Editor/HumanoidBuilder.cs`, `Assets/Scripts/Motor/HumanoidBody.cs`)

Built from the footballer character's own skeleton (Mixamo, T-pose, 1.8 m). Rebuild it from the menu
**Football Arena > Build Humanoid and Motor Skills Scene**.

| | |
|---|---|
| Parts | 14 Rigidbodies: hips, spine, chest, head, and per side thigh, shin, foot, upper arm, forearm |
| Joints | 13 ConfigurableJoints with human ranges, 29 moving axes in all: hip 3 (bend -100 to 30 degrees, sideways, twist), knee 1 (0 to 140), ankle 2, spine 3, chest 3, neck 3, shoulder 3, elbow 1 |
| Muscles | each joint has a slerp drive: spring 40,000, damper 5,000, and a strength from 0 to 20,000 that the policy sets each decision |
| Mass | 109 kg in the Walker's distribution: heavy legs and feet (thigh 14, shin 7, foot 5 kg) |
| Physics | solver iterations 12 (position) and 12 (velocity) on these parts only, applied by `HumanoidBody.Awake`. Football physics is unchanged. |
| Skin | the character mesh copies the parts' rotations every frame. It has no physics of its own. |

Both characters (white footballer, red mannequin) are skins on the same body, so one policy drives either.

### Why it looks like this: the first body did not work

The first version used Unity's ArticulationBody joints. It could not even hold a standing pose:
- Training ran 1 million steps with episode length flat at about 1.4 s.
- Measured directly, the ankle motor delivered about **1/500** of its configured torque while the foot was on the
  ground. Stiffer, more damped, stronger, hinge-type, smaller time steps: every version fell. Welding the ankles
  solid, or welding the whole body, stood.

So the body was rebuilt on the recipe of ML-Agents' Walker example, which is known to learn to walk:
- Rigidbody parts with ConfigurableJoint slerp drives.
- A per-part strength the policy controls, so it can stiffen a leg to carry weight and relax it to swing.
- The Walker's masses and joint projection. A 1.2 kg foot under the whole body let the iterative solver stretch the
  ankle apart.
- Solver iterations of 12/12.

Three Unity quirks found and fixed along the way, all covered by tests:
- **Solver iterations are not saved in a prefab.** The builder set 12/12, but every part ran at the project default
  (6 position, 1 velocity), including the 1.5M-step check below. The muscles held their targets only loosely (8 to 22
  degrees off under load, depending on what had run before). `HumanoidBody.Awake` now applies them.
- **ConfigurableJoint turns the opposite way** about its axis to the right-hand rule: a +90 degree knee target
  bent the knee forward. The joint axes are reversed.
- **Action 0 is the standing pose** (0 degrees on every joint). Mapping it to the middle of each range made the
  "rest" pose a deep crouch.

## The learning problem (`Assets/Scripts/Motor/HumanoidAgent.cs`)

- **Action (42 numbers per decision, 10 decisions per second):**
  - 29 joint targets: 0 is the standing pose, +1 and -1 the two ends of the range;
  - 13 strengths, one per jointed part: -1 is limp, +1 is full strength.
- **Observation (289 numbers):**
  - the command (direction and speed);
  - the average body velocity, hips height and tilt;
  - for each of the 14 parts: position, velocity, spin and orientation relative to the hips;
  - for each joint: its rotation relative to the parent part, and its strength;
  - which feet touch the ground.
  - The trainer also normalizes every observation with running statistics (`normalize: true`), as the Walker does.
- **Reward per physics step, at most 1** (5 physics steps per decision, so at most 5 per decision; a full
  60 s episode could earn up to 3,000):
  - **speed match x facing the target x upright chest x head height**;
  - speed match is the Walker's formula on the whole velocity vector, so sideways drift counts too;
  - multiplying means no factor can be ignored: fast but bent over, or facing away, earns little (the posture penalty);
  - when the command is "stand" (speed 0), any drift costs.
- **Falling:** any part except a foot touching the ground gives **-1** and ends the episode at once.
- **Energy:** a small cost (0.002) on large joint targets discourages flailing.
- **Commanded speed per episode:** 0 (stand) 15% of the time, otherwise random up to `motor_max_speed`. Walking is
  about 1.5 m/s, jogging 3, running 6. One policy learns them all because the speed is part of its input.

### What the research says, and how it is applied

| Finding | Source | Here |
|---|---|---|
| Velocity tracking does most of the work; extensive reward shaping (often 20+ terms) is not needed | humanoid locomotion literature, e.g. [arXiv 2512.01996](https://arxiv.org/pdf/2512.01996) | 4 multiplied factors, velocity first |
| Early termination on a fall is one of the most important ingredients | DeepMimic ablations, [arXiv 1804.02717](https://arxiv.org/pdf/1804.02717) | -1 and the episode ends |
| Geometric (multiplied) reward: speed match x look-at-target | ML-Agents Walker | same, plus posture |
| Natural-looking motion comes from imitating reference clips: pose 0.65, velocity 0.1, hands/feet 0.15, centre of mass 0.1 | DeepMimic | step 3: the imitation reward, same weights |
| Starting episodes from states sampled along the reference clip helps reach good states early | DeepMimic (reference state initialization) | step 3: every imitation episode starts at a random moment of its clip |
| A style or motion prior makes training less sensitive to reward weights | [arXiv 2606.06944](https://arxiv.org/pdf/2606.06944) | same idea as the clips |

Pure trial and error finds a gait that maximizes the reward, which may not look human. The fix is the imitation
reward (step 3 below), from the Mixamo clips.

## Step 3: moving like the Mixamo clips (`Assets/Scripts/Motor/Imitation.cs`, `MotionClip.cs`)

The clips are used as **data to compare against**, never played. The humanoid still moves only with its muscles.

| Clip (file) | As | Length | Speed |
|---|---|---|---|
| Idle (`Idle.fbx`) | standing | 10.6 s loop | 0 |
| Walk (`Ch38_nonPBR@Walking.fbx`) | walking | 1.03 s loop | 1.5 m/s |
| Jog (`Ch38_nonPBR@Dribble.fbx`) | jogging | 1.73 s loop | 2.5 m/s |
| Pass (`Ch38_nonPBR@Soccer Pass.fbx`) | the kick stage, asked speed under 14 m/s | 1.6 s | standing pass |
| Shot (`Ch38_nonPBR@Strike Foward Jog.fbx`) | the kick stage, asked speed 14 m/s and up | 1.3 s | run-up and shot, 2.15 m/s |

- **Baking** (`HumanoidBuilder.BakeMotions`, run by Build): each clip is sampled on the character, frame by frame, and
  turned into the pose of the 14 physics parts (`Assets/Characters/Footballer/Motions/*.asset`). The clip's skeleton
  has bones our body does not (three spine bones for our two parts, collarbones), so each spine and limb part is aimed
  at its child's joint. Every joint then stays together within 3 cm in every frame (6 cm at the shoulders), which a
  test checks for all five clips. For a kick the bake also finds the strike: the frame where a toe moves fastest along
  the ground, and the ball position just in front of it.
- **Imitation reward per physics step, 0 to 1:**
  `0.65 exp(-0.5 sum joint angle errors^2) + 0.1 exp(-0.02 sum joint spin errors^2) + 0.15 exp(-2 sum hand/foot position errors^2) + 0.1 exp(-10 body velocity error^2)`.
  Joint rotations are compared relative to the parent part and positions relative to the hips' heading, so it scores
  the form of the motion, not standing on the exact spot.
- **Why gentler scales than DeepMimic's (2, 0.1, 40):** the first long walking run (`motor_walk_seed1`, 15M steps,
  25 November) used DeepMimic's. It learned to stand (episodes 9 to about 140 decisions) but `Motor/Imitation` fell
  from 0.033 to 0.026, and the snapshots show the arms held out like a tightrope walker. Loading the final model and
  recording each term showed why: after the first 0.2 s the pose and hand/foot terms were 0.000 for every clip, with or
  without exploration noise. The muscles' zero is the rest pose the body was built in, arms out 66 to 74 degrees from the
  idle clip's, which scored 0.0006 on pose. Moving an arm halfway down still scored zero, so the policy had nothing to
  follow and learned only the task reward. With the gentler scales the rest pose scores 0.16 on pose and 0.07 on hands
  and feet, and halfway to the clip scores clearly more (a test checks both). A wrong pose still scores low: half a
  stride off is under 0.6, the rest pose against walking under 0.3.
- **Falling behind ends the episode** (`motor_max_drift`, first 0.6, now 1.0): the hips more than that many metres
  (on the ground) from the clip's hips count as a fall, -1 and the end. Why: the second run (`motor_walk_seed2`, 15M steps, with the gentler scales)
  stood naturally with the arms down (imitation 0.29, episodes 359 decisions) but did not walk. Measured per clip, walk
  and jog episodes started at the clip's speed, then slowed to 0.08 m/s and stood for the rest of the minute: standing
  in the walk clip's rough pose still earned about 0.28 per step (pose 0.46, hands and feet 0.6), with no risk of
  falling. The clip's hips keep moving at its speed, so stopping now ends the episode within about 0.4 s; idle episodes
  are unaffected. Tracking-failure termination of this kind is standard in DeepMimic-style motion tracking. The
  progress line shows `Motor/Fell behind`: the share of episodes that ended this way.
- **Idle and walk first, jog later** (`motor_max_speed: 1.6`, `motor_max_drift: 1.0`): the third run
  (`motor_walk_seed3`, 15M steps, drift 0.6, all three clips) was the first to walk: filmed at 0.1 s per frame, the
  feet alternate at 1.0 to 1.5 m/s (the clip's 1.5) with the arms swinging. But walking lasted only 2 to 6 s: it fell a
  little behind, leaned forward to rush back to the clip, and fell (65% of episodes ended behind). The jog reached the
  clip's speed but not its form (pose 0.04; the clip is Mixamo's dribble, bent over an imaginary ball) and fell within
  2 s. So the next run continues from it with the jog left out, and with 1 m of room so it can catch up gradually
  (standing still still ends a walk episode within about 0.7 s):

      .venv\Scripts\python.exe training\ppo_trainer.py config\motor_walk.yaml --run-id motor_walk_seed4 --seed 1 --init results\motor_walk_seed3\checkpoint.pt

  Result (`motor_walk_seed4`, 15M steps): a steady walker. Episodes 489 decisions on average (seed3: 88), imitation
  0.46 (0.27), fell behind 40% (65%). Measured over 10 minutes with the training rules: walk episodes hold 1.50 m/s
  (the clip's 1.50, sd 0.14), over half of them last the full minute and the rest 8 to 48 s (seed3: 2 to 6 s); idle
  episodes all last the minute. Filmed at 0.1 s per frame: upright, right foot 0.4 s, both feet briefly, left foot
  0.4 s, a steady 1 s stride, never more than 0.18 m from the clip. Still visible: the arms swing out to the side in
  part of each stride (the rest pose's arms-out), and the knees lift a little high.
- **Then the jog** (`motor_max_speed: 2.6` again), from the steady walker (`motor_walk_seed5`, 15M steps, `--init`
  from seed4). Result: the best walker so far, but no jog. Episodes 336 decisions, imitation 0.35 (the averages now
  include jog episodes). Measured over 12 minutes: walk 1.50 m/s, 65% of walk episodes last the full minute (seed4:
  about 55%), none under 10 s; idle 92% the full minute. Every jog episode ended within about 2 s. Filmed: it does not
  fall, it power-walks upright, always one foot on the ground, at 1.6 to 2.0 m/s against the clip's 2.5, so it falls
  1 m behind in about 2 s. Its pose scored 0.03 to 0.09: the jog clip is Mixamo's dribble, bent over an imaginary
  ball, nothing like an upright stride, so the pose term gave no direction, and because the episodes were so short
  jogging was only a few percent of the practice. Training stayed flat from 2M to 15M steps.
  Running is postponed: it needs a plain Mixamo "Jogging" or "Running" clip (an upright stride is close to what the
  walker already does). `motor_max_speed` is back to 1.6, the recipe that works. Kicking starts from seed5.
- **Walking** (`motor_imitation: 0.7` in `motor_walk.yaml`): each episode follows idle, walk or jog. The commanded speed
  is the clip's. The reward is `0.3 x the task reward + 0.7 x the imitation reward`, as in DeepMimic. The episode starts
  at a random moment of the clip, in the clip's pose and already moving (reference state initialization). The policy
  sees the clip's phase (sin and cos: 2 more observations, 291 in all).
- **Kicking** (`kick_imitation: 0.05` in `motor_kick.yaml`): the pass or shot clip, chosen by the asked ball speed. The
  ball is placed where that clip's foot strikes, the body starts in the clip's pose a little before the strike, and
  each physics step adds 0.05 x the imitation reward on top of the kick rewards. Checked by eye: posed at the strike,
  the foot meets the ball (screenshot in Play mode).
- **Running** above 2.5 m/s has no clip, so `motor_run.yaml` trains without imitation, starting from the walker.
- The progress line shows `Motor/Imitation`: the average imitation score per episode, 0 to 1.

## First training check (1.5M steps, our trainer, `motor_walk.yaml`)

Three short runs, about 15 minutes each, to confirm the body and trainer can learn before the long run. Logs are in
`experiments/motor_skills/`.

| Run | Trainer setting | Result |
|---|---|---|
| check 1 | PPO ratio over the whole 42-number action | reward 4.0 to 15.8 in 850k steps, length flat, clip fraction rising to 25%, exploration noise rising |
| check 2 | per-dimension ratio | clip fraction about 1%, but exploration noise 1.0 to 1.54: the entropy bonus was summed over 42 actions |
| check 3 | per-dimension ratio, entropy averaged (as ML-Agents) | **reward 4.8 to 32.8, exploration narrowing (std 0.96), and episodes starting to get longer (16.7 to 17.5 decisions, with fewer episodes per 150k steps)** |

Check 3's trainer settings are the ones in the configs. Falling less comes before walking; the real gains take
millions of steps. All three checks ran before imitation and at the old solver iterations (6/1, see "Three Unity
quirks"), so for the real run **start fresh** with the command at the top. Its checkpoint
(`results\motor_walk_check3\checkpoint.pt`, not in git) would still load with `--init`, but it learned different physics.

## Step 4: kicking (`Assets/Scripts/Motor/HumanoidKickAgent.cs`)

The same body and the same 42 actions as walking. Pass and shot are one policy: each episode asks for a ball speed,
and the policy sees that number, just as it sees the walking speed.

- **Scene** `MotorKick.unity`: 16 humanoids, 25 m apart. Each has a ball (0.43 kg, 22 cm, bouncy) and a target disc.
  Each episode the ball lies 0.6 to 2.5 m ahead, the target 15 m beyond it, both up to 25 degrees to either side, and
  the humanoid starts roughly facing the ball. Ten seconds at most.
- **Observation: 303 numbers.** The 291 walking ones (with "move" pointed at the ball) plus 12 about the ball:
  - where the ball is, and how it moves;
  - where it should go, and how hard (the asked speed);
  - whether it has been kicked, and the distance from the ball to the target.
- **Reward, in three phases:**

  | Phase | Reward | Why this form |
  |---|---|---|
  | approach | 1 per metre gained toward the ball, x posture | Progress, not time: a per-step reward could be farmed by circling near the ball and never kicking |
  | the kick, once, 0.2 s after the first touch | 10 x accuracy x power if a **foot** touched first; 0 for any other part | accuracy: 1 straight at the target, 0 at 45 degrees off. power: ball speed / asked speed, then falling off above it, so a pass that goes at shot speed scores low |
  | balance, 1.5 s | 0.1 (`kick_balance_weight`) x posture x facing the target x exp(-0.2 x speed^2), per physics step | A kick that ends on the ground is not a kick |
  | falling, any time | -1, the episode ends | Diving at the ball does not pay |

- **Starting from walking:** the kick network has 12 more inputs than the walking network. `--init` copies the walking
  weights and gives the new inputs weight 0 (`load_widened` in `ppo_trainer.py`). At the start it walks exactly as
  before, toward the ball, and learns from there what the ball inputs mean. `--fresh-critic` copies only the policy:
  the walking value network expects hundreds of reward per 60 s walk, a kick episode earns about 0 to 10 in 2 s. In a
  100k-step smoke run with the copied critic the value loss was 30,000 to 68,000 and the reward slid (0.48 to -0.34);
  with a fresh critic the value loss was under 1 and the reward recovered (-0.20 to 0.01). Walking into the ball already gives a
  small kick score, so the first rewards come early.
- **Curriculum:** passes first (`kick_min_ball_speed` 6, `kick_max_ball_speed` 10). Then staying up after the pass,
  then shots: set `kick_max_ball_speed` to 22 and continue with `--init` from the previous run.
- **First pass run** (`motor_kick_seed1`, 10M steps from `motor_walk_seed5`, `--fresh-critic`, balance weight 0.02):
  kick score 0.93, 99.8% of first touches with a foot, ball 8.1 m/s for an asked 6 to 10. But every episode lasted
  about 1 s: filmed, it walks up, kicks on one foot (7.8 m/s, score 0.90 for an asked 7.1), then the hips sink from
  0.86 to 0.50 m within 0.4 s and it falls. A kick that stays up lasts about 20 decisions (2 s), so the episode
  length shows it.
- **Staying up after the kick, first try** (`motor_kick_seed2`, from the pass run, `kick_balance_weight` 0.1 instead
  of 0.02): episode length crept from 11.4 to only 13.0 in 2M steps, the kick unchanged (score 0.94). Read live in
  Unity: the balance term pays `kick_balance_weight x StepReward`, and after a kick StepReward was 0.00 to 0.04 for
  every agent, even those standing tall (hips 0.85 to 0.92 m). StepReward is speed match x facing x posture, and after
  the touch the commanded speed is 0, so speed match is exp(-2 x speed^2): with the body still moving at 1 to 1.5 m/s
  from the kick that is 0.01 to 0.13. So staying up paid almost nothing at any weight, which is also why the pass run
  fell. The fix to make: reward posture (upright chest, head at standing height) after the kick, not standing still.
- **The fix** (`BalanceReward` in `HumanoidKickAgent.cs`): after the touch each physics step pays
  `kick_balance_weight x posture x facing x exp(-0.2 x speed^2)`. The speed factor is mild (0.75 at 1.2 m/s, 0.04 at
  4 m/s): the kick's momentum may run out, running off does not pay. Read live in a 100k-step smoke run from seed2:
  upright agents after a kick now earn 0.25 to 0.50 per step (the old term 0.00 to 0.04 for the same agents), falling
  ones 0 to 0.12; reward 9.7 to 10.8, value loss 0.2 to 0.5, so seed2's critic carries over.
- **Result** (`motor_kick_seed3`, 5M steps from seed2): it kicks and stays up. Episode length 14.4 to 22.7 decisions
  (the most a kick plus 1.5 s standing lasts, about 22), passing 20 by 1M steps; kick score dipped to 0.92 while it
  learned to stand, then recovered to 0.95; 100% of first touches with a foot; ball 8.0 m/s; reward 9.7 to 19.6.
  Filmed at 0.1 s per frame (asked 9.0 m/s): it steps up, kicks with a small hop (both feet briefly off the ground),
  the ball leaves at 10.5 m/s and scores 0.97, the hips dip to 0.82 m and come back to 0.90 within 0.3 s, then it
  stands on both feet, hips steady at 0.88 to 0.90 m, until the episode ends. The pass stage is done; next, shots.
- **Shots** (`motor_kick_seed4`, 10M steps from seed3, `kick_max_ball_speed` 22: about half the episodes ask for 14
  to 22 m/s and follow the shot clip, with a short jogging run-up). Overall the numbers moved slowly: kick score 0.74
  to 0.79, ball 8.1 to 10.6 m/s, episode length 14.6 to 16.1. The averages hid what happened, so kicks were read live
  in Unity and split by asked speed:

  | steps | shots among the measured kicks | shot score | pass score |
  |---|---|---|---|
  | 1M | 7% | 0.26 | 0.88 |
  | 3.75M | 6% | 0.43 | 0.89 |
  | 9.85M | 30% | 0.58 | 0.93 |

  For most of the run nearly every shot episode fell in the run-up before the kick; late in the run most got through.
  Filmed (asked 20.6 and 19.4 m/s): a run-up with a small hop, then the ball at 11.9 and 16.8 m/s (scores 0.41 and
  0.68), then a fall forward 0.4 to 1 s later. Passes still end standing. Next: continue from seed4
  (`motor_kick_seed5`, command in `motor_kick.yaml`) for shots to get harder and to stay up after them.
  Lesson for watching: with two kinds of episode in one run, track each kind; the combined average looked flat while
  shots went from falling before the kick to kicking.
- **Shots, continued** (`motor_kick_seed5`, 10M steps from seed4, same settings), split live every 1M steps:

  | steps | shots among the measured kicks | shot score | shooters upright | pass score |
  |---|---|---|---|---|
  | 0.05M | 19% | 0.62 | 13 of 21 | 0.93 |
  | 4M | 38% | 0.59 | 39 of 43 | 0.93 |
  | 9.9M | 46% | 0.57 | 48 of 53 | 0.95 |

  Nearly every shot episode now reaches the kick and ends standing; episode length 16.1 to 19.3. The shot score
  stayed near 0.6 the whole run. Ball speed measured just after the touch: shots median 13.2 m/s, fastest tenth 15.4
  and up, top 17.7, for asks of 14 to 22 (18 on average); so power alone held the score near 13 / 18. The leg cannot
  kick much harder, so `kick_max_ball_speed` is now 17: shots ask 14 to 17 m/s (`motor_kick_seed6`, 5M steps from
  seed5, command in `motor_kick.yaml`).
- **Shots at 14 to 17 m/s** (`motor_kick_seed6`, 5M steps from seed5): shot score 0.72 at the start, 0.65 at 1M,
  0.72 at 2M (22 shots, 20 upright), pass score 0.96. The overall kick score stayed at 0.88 from 1M to 5M; reward
  (18.4 to 18.9) and episode length (21.0 to 21.6) rose a little, so it stays up after the kick slightly more often.
  The kick has reached what this body can do: **`motor_kick_seed6` is the final kicker** (passes about 0.95, shots
  about 0.72 at 14 to 17 m/s, about 90% upright after a shot). Kicking is done.
- **Tests** (`HumanoidKickTests.cs`):
  - sizes: 303 observations, 42 actions;
  - the kick score's direction and speed terms;
  - a ball rolled into the foot counts as a foot touch, and a ball dropped on the head does not;
  - "move" points at the ball, then at the target after the touch;
  - observations finite; posture high standing, low lying down;
  - the balance reward: high standing still, still above 0.5 upright at 1.2 m/s (where the standing reward is under
    0.1), low running off at 4 m/s, low lying down.

## Step 5: the football stage

The goal: the physical humanoids play football. A football brain decides, for each player, where to go, how fast, and
when to pass or shoot; the learned walking and kicking carry it out (the project guide's "hierarchical high-level
football policy", section 11). The plan, in order:

1. **Steering** (now): the walker follows commands that change during an episode. Until now every walking episode
   was a straight line at one speed, so the walker never learned to turn or to start and stop.
2. **A demo match**: a hand-written football brain (go to the ball, line up behind it, pass or shoot) on the
   steering walker and the kicker (`motor_kick_seed6`), each player switching between the two policies.
3. **Later**: the learned football brain (`docs/CURRICULUM.md`, stages 3 to 6) in place of the hand-written one, once
   it plays well with the capsule players. Its players run at 6 m/s; these walk at 1.5 m/s, so it will need limits that
   match the humanoids, or the running clip.

### Steering (`config/motor_steer.yaml`, `HumanoidAgent.Steer` and `SwitchClip`)

- **Turning.** The command has a heading (`CommandYaw`) that turns toward a goal heading (`GoalYaw`) at
  `motor_turn_rate` degrees per second. The reference clip turns with it, about its own hips
  (`MotionReference.TurnTo`), so the clip walks on from where it is in the new direction, with no jump and no change
  of phase. In training a new goal comes on average every `motor_turn_interval` seconds, up to `motor_max_turn`
  degrees either way; in a match the football brain sets it.
- **Starting and stopping.** `SwitchClip` changes between the idle and walk clips: the new clip starts at the body's
  hips, facing the command, at the moment of the new clip whose pose is closest to the old clip's
  (`MotionClip.ClosestTime`). In training this happens on average every `motor_switch_interval` seconds.
- **New statistic**: `Motor/Turn error`, the average angle between where the hips face and the command.
- With all four steering parameters at 0 (as in `motor_walk.yaml`) nothing changes: a 60k-step check from seed5
  gave episodes of about 520 decisions, as before.
- **What seed5 does with steering, before training** (short checks of 40k to 60k steps each):

  | Commands | Allowed lag behind the clip | Episode length (decisions) | Episodes ending behind the clip |
  |---|---|---|---|
  | turns only | 1 m | 83 | 58% |
  | turns only | 2 m | 100 to 106 | 12 to 15% |
  | stand/walk switches only | 1 m | 72 | 99% |
  | stand/walk switches only | 2 m | 88 | 98% |
  | both (the config: 2 m, a switch every 10 s on average) | 2 m | 64 to 69 | 45%; turn error 16 degrees |

  Seed5 follows a turn reasonably well once it has 2 m of room. It does not start or stop when told to: it never had
  to, since every walking episode kept one clip. So the config allows 2 m and switches less often than it turns.
  (The last column is the share of episode endings, not of switches: with switches only, episodes lasted about the
  time to the first switch plus 1 to 2 s, so most switches, not all, ended the episode.)
- **First run** (`motor_steer_seed1`, 10M steps from `motor_walk_seed5`): episode length rose from 68 to about 100
  decisions by 1.5M steps and stayed there (118 at 10M); 93% of episodes ended behind the clip; turn error about 15
  degrees throughout. Two causes, found by reading the live humanoids and by short checks from its checkpoint:
  - **Offsets the walker cannot see.** Those more than 1 m off their clip were on average 1 m behind it (walking
    1.42 m/s against the clip's 1.5) and 0.8 m beside it (a slightly wider or tighter curve after a turn). The walker
    observes the command and the clip's phase, not where the clip is, so it was cut off for errors it could not
    detect. Fix: `motor_drift_memory` (3 s), the clip eases back toward the body, so old offsets fade; standing still
    while the clip walks still ends 2 m behind in about 1.8 s. With it, seed1 with **turns only** lasts 540
    decisions and 3% of episodes end behind the clip: **turning is learned**.
  - **Starting and stopping is not.** With switches only, either way round (all episodes starting standing, or all
    walking), episodes lasted about 13 s, about the first switch plus 2 s. Fix: `motor_switch_grace` (2 s), after a
    switch the clip stays with the body, so the start or stop is learned from the speed and imitation rewards instead
    of the episode ending. New statistic `Motor/Switch survived`: the share of switches after which the episode is
    still going 2 s after the grace. seed1 with both fixes, before more training: 0.47, episode length 166.
- Continue from seed1 (MotorSkills.unity, 10M steps):

      .venv\Scripts\python.exe training\ppo_trainer.py config\motor_steer.yaml --run-id motor_steer_seed2 --seed 1 --init results\motor_steer_seed1\checkpoint.pt

  Watch: `Motor/Switch survived` rising from 0.47 toward 1, episode length rising from about 166 toward 600.
- **Second run** (`motor_steer_seed2`, 10M steps from seed1, both fixes):

  | steps | switches survived | episode length | turn error |
  |---|---|---|---|
  | 0.1M | 0.50 | 184 | 17 deg |
  | 1M to 3.5M | 0.42 to 0.51 | 168 to 191 | 15 to 18 deg |
  | 4M to 7M | 0.53 to 0.58 | 167 to 202 | 15 to 18 deg |
  | 8M to 10M | 0.61 to 0.69 | 171 to 204 | 16 to 18 deg |

  Read live at 1M steps: after a switch to walking, the body reaches walking speed within the grace (starting
  works); after a switch to standing, 42 of 44 samples during the grace still walked at about 1.4 m/s, and after it
  0.7 m/s on average (stopping does not). Stopping from 1.5 m/s takes a couple of braking steps, and nothing shows
  how: the idle clip is a still pose. By 10M steps it survives about 2 in 3 switches, learning slowly.
  **`motor_steer_seed2` is the steering walker for now**: turns, starts from standing, stops unreliably.
  Next for stopping: a Mixamo clip of a walk coming to a stop, played on every walk-to-stand switch, so there is a
  braking motion to imitate.
- **The stop clip** (Mixamo's Run To Stop, baked as `Motions/Stop.asset`, the walkers' `stopMotion`): 0.9 s, from
  2.8 m/s to a stop through a braking crouch (hips down from 0.80 to 0.68 m, then back up). `Stand()` from a walk
  plays it from the moment it has slowed to the walking speed (`MotionClip.TimeAtSpeed`, about 0.25 s in), then the
  idle clip; `Walk()` switches to the slowest moving clip. The random training switches use the same two commands,
  as will the football brain. seed2 with the stop clip, before training on it: switches survived 0.64 to 0.67,
  episode length 177 to 225 (60k steps). Continue from seed2:

      .venv\Scripts\python.exe training\ppo_trainer.py config\motor_steer.yaml --run-id motor_steer_seed3 --seed 1 --init results\motor_steer_seed2\checkpoint.pt

  Result (`motor_steer_seed3`, 10M steps): switches survived 0.67 on average over the first tenth of the run, 0.75
  over the last fifth (best reading 0.79); episode length about 195; turn error about 17 degrees. The stop clip helps,
  slowly; stopping is still the walker's weakest command, so the match brain stands a player still only when it must
  wait. **`motor_steer_seed3` is the match's walker.**
- **Tests** (`HumanoidSteeringTests.cs`): turning the clip keeps its hips in place and turns where it walks; the
  command turns at the turn rate, the short way round, and stops at its goal; switching clips sets the speed and
  starts the new clip at the hips; the closest pose of a clip to itself is the same moment; the clip eases back
  toward the body (37% of an offset left after one memory time) but standing still during a walk clip still falls
  2 m behind; during the grace after a switch, falling behind cannot end the episode; standing from a walk plays the
  stop clip from walking speed, then the idle clip, and walking switches to the walk clip.

### The demo match (`Assets/Scenes/HumanoidMatch.unity`, `HumanoidMatch.cs`, `HumanoidPlayer.cs`)

(The first version, kept as a record; the match as it is now: *The match, played properly*, below.)

Build it with Football Arena > Build Humanoid Match Scene (`HumanoidMatchBuilder.Build()`); press Play (no trainer).
2 vs 2 on the arena's pitch (24 x 16 m, 5 m goals), the size-5 ball of kick training. Each player is a humanoid body
with two skills on child objects, each with its own model: **Walk** (`motor_steer_seed3`) and **Kick**
(`motor_kick_seed6`); one runs at a time, in "commanded" mode (an episode start resets nothing). The football brain
(`HumanoidMatch`, every 0.2 s, per team):
- the attacker is the player nearest the ball; it passes to its teammate when the teammate is at least 3 m nearer
  the goal and 3 to 14 m away (`allowPasses`), otherwise it shoots (16 m/s, aimed up to 1.5 m off the goal's centre);
- it walks to the **kick spot**: where the kick clip's hips start when the clip's strike is on the ball, facing the
  target, as in kick training (`HumanoidKickAgent.KickSpot`, `StartKick`), going round the ball first if it is on
  the wrong side; within 0.8 m and 45 degrees the kicker takes over, and after the kick and balance (or 4 s, or the
  ball moving away) the walker takes over again;
- the other player walks to a support point 5 m from the ball toward the goal, on the far side, and stands there;
- a player down for 1.5 s is stood back up where it lies (no get-up skill yet).

What playing it showed (Play mode, measured with the match counters):

| Change | Falls | Notes |
|---|---|---|
| first version | 47 in 88 s (walking 39, kicking 6, standing 2) | 7 shots, no goals |
| players placed and stood up in the idle clip's pose, not the build pose | 17 in 90 s (walking 16, kicking 1) | the build pose is one the walker never saw: placed in it, players fell, were stood up in it again, fell again |
| turns as in training: at most 90 degrees, then 1 s without turning | 12 in 118 s (walking 10, kicking 2) | 6 of 10 walking falls had come in the middle of a turn: chasing the ball asked for continuous turns of 180 degrees and more |

**Kicks do not work yet.** Over several matches the kicker touched the ball in none of the kicks it started (6 in
3 min with passes, 4 in 3 min shots only), and kicks started rarely: the walker turns slowly (60 degrees/s, one turn
at a time) and seldom arrives at the kick spot facing the target. Two reasons, both about what the kicker trained on:
- **Passes**: the pass clip starts nearly standing (0.2 m/s) with its hips 0.55 m behind the ball, strike after
  0.47 s. A walking player (1.5 m/s) handed over near that spot walks into the ball.
- **Shots**: the shot clip starts jogging (2.3 to 4 m/s) 1.9 m behind the ball. Every training episode started
  exactly in the clip's pose at its spot; handed over from a walk, up to 0.8 m and 45 degrees off, the kicker did not
  reach the ball within 4 s.

### Kicking from a walk (`kick_walk_in`, `HumanoidKickAgent.PlaceWalkIn`)

So the brain can hand over early and the walker need not line up precisely, 60% of kick episodes now start from a
walk: the ball and the kick clip are placed as before (the clip's strike on the ball), but the body starts in the
walk clip's pose, moving at walking speed, 1.5 to 4 m further back than the kick spot and up to 60 degrees off the
kick line, facing the ball within 30 degrees. The kick clip **waits at its start** (`HoldReference`) until the hips
are within 0.6 m of the kick spot, so its phase input is as in training when the kick really begins. In a match,
`StartKick(…, walkIn: true)` does the same. New statistics, by kind of start: `Kick/Score walk-in` and
`Kick/Score clip start`, `Kick/Kicked …` and `Kick/Fell …` (share of episodes).

seed6 before training on it (100k steps): clip starts kicked in 96% of episodes (score 0.87, 9 to 11% fell);
**walk-in starts fell in 89 to 91% and kicked in 0.3 to 0.4%**, the match's failure measured directly. Train
(MotorKick.unity, 10M steps):

    .venv\Scripts\python.exe training\ppo_trainer.py config\motor_kick.yaml --run-id motor_kick_seed7 --seed 1 --init results\motor_kick_seed6\checkpoint.pt

Watch `Kick/Kicked walk-in` rise and `Kick/Fell walk-in` fall, while `Kick/Score clip start` stays near 0.87. Gate
for the match: walk-in score at least 0.8 for passes and 0.65 for shots, upright 85% of walk-in episodes.

Two false starts, kept in `results/` as a record:
- **`motor_kick_seed7_frozen`** (stopped at 1.2M): while the kick clip waited, the imitation reward compared the
  body with the clip's *first frame*. Imitation has no position term, so standing still in that pose paid every step
  (about 15 over a 10 s episode, against about 22 for walking in and kicking, most of it seconds away and
  discounted). Walk-in falls dropped from 89% to 43%, but kicks stayed at 0.5%: sampled in the scene, 13 of 16
  walk-in bodies stood frozen 1.3 to 4.4 m from the ball. Fix: until the kick clip starts, a walk-in imitates the
  **walk clip** (`WalkImitation`), and must reach the kick spot by a deadline (distance at 1 m/s plus 1.5 s,
  `kick_walk_in_min_speed`, `kick_walk_in_slack`) or the episode ends.
- **`motor_kick_seed7_stopshort`** (stopped at 0.65M, by a memory shortage): bodies now walked for a second, then
  slowed and stopped 1 to 3 m out, standing safe until the deadline; walk-in falls 55%, kicks 1%. Fix: while
  walking in, the approach reward is 3 per metre (`kick_walk_in_approach_weight`) instead of 1. seed7 continues
  from this run's 500k checkpoint.
- **`motor_kick_seed7_longwalk`** (stopped at 0.3M more): still 2% kicked, bodies 0.8 to 3.6 m from the kick spot,
  moving slowly. The kicker never learned to walk, and learning it here would take many millions of steps, while the
  walker already walks. So the walker now brings the player close (the brain walks along the kick line), and walk-ins
  start only **0.3 to 1.2 m** behind the kick spot, up to 30 degrees off the line: the kicker learns the transition
  from a walk into the kick, not walking.

Then, trained in segments (below), passes only:
- **`motor_kick_seed7_short`** (1M): with walk-ins 0.3 to 1.2 m back, 46 to 53% kicked at once. But sampled at 1M,
  most walk-ins that missed the strike stood at the kick spot copying the clip's last pose until the 10 s limit.
  Fix: an episode ends when the clip's strike is more than `kick_miss_grace` (1 s) past with no touch
  (`MissedStrike`).
- **segments `s01` to `s08`** (`config/motor_kick_segment.yaml`, 450k steps each at a constant learning rate, each
  from the last one's checkpoint; a long run could not stay alive on the training machine, twice stopped by memory
  shortage): `kick_max_ball_speed` 10 (the match kicks only with the pass clip: handed over from a walk, the shot
  clip's run-up ran away from a body that stood still), 80% walk-ins. From `s06` the walk-in window is wider (up to
  1.6 m back, 50 degrees off the line, facing the ball within 40 degrees, `kick_walk_in_facing`), so the slow-turning
  walker need not line up exactly; from `s08` the held clip starts within 0.9 m of the spot (`HoldRadius`, 0.6
  before: in matches, walk-ins passed 0.62 to 0.66 m from the spot and never kicked). `s08`: walk-ins kick 79% of the
  time and fall 5%; clip starts still score 0.92. Walk-in kicks are soft (ball about 3 to 5 m/s, score about 0.25):
  in the match they are dribbles toward goal rather than shots.

### Walking for whole matches (`config/motor_steer_segment.yaml`, `motor_steer_seed4`)

seed3 was trained with episodes that ended 2 m behind the clip; 89% of them ended that way after about 19 s, so long
walks were never practised, and a match is one long walk. seed4 continues seed3 in segments with `motor_max_drift` 5
(in practice only a fall ends an episode), turns every 2.5 s and stand/walk switches every 6 s (the match turns and
stops more than seed3's 3 s and 10 s), learning rate 1e-4. New statistics: `Motor/Fell` (share of episodes ending in a
fall) and `Motor/Seconds`. Training numbers barely moved (40 to 50% of 45 to 48 s episodes end in a fall), but under
training's own command process in the match scene, falls per player-minute went 1.00 (seed3), 1.00 (`s01`), 0.75
(`s03`), 0.33 (`s05` = `motor_steer_seed4.onnx`).

### The match, played properly (`ScriptedFootballBrain.cs`, `HumanoidMatch.cs`, `HumanoidPlayer.cs`)

The brain is separate from the bodies: it sees a player only through **`IFootballPlayer`**
(`Assets/Scripts/FootballPlayerCommands.cs`: position, heading, velocity, team, busy/down; `Steer`, `Walk`, `Stand`,
`CanKick`, `Kick`, `Place`), so the same brain will later run capsules with the humanoid's limits and be the
opponent a learned brain is compared against. The body keeps its skills inside what they were trained for
(`HumanoidPlayer`): turns as trained (`TrainedTurns`: at most 90 degrees at a time, 0.5 s apart, and only once the
body moves within 30 degrees of the command); a kick only while walking (at least 0.8 m/s), 0.3 to 1.6 m behind the
kick spot, up to 40 degrees off the kick line, facing the ball within 35 degrees; a walk from standing starts in the
walk clip's pose; each stand or walk lasts at least 1 s. The player runs a kick to its end (7 s at most, or the ball
moved by someone else) and reports how it went.

**The brain** (`ScriptedFootballBrain`, every 0.2 s, per team):
- **attacker**: the player nearest the ball (1 m margin; a kicking player keeps the role). Passes when the teammate,
  led by its velocity over the ball's travel time, is 3 to 14 m away, at least 3 m nearer the goal, and no opponent
  is within 1 m of the pass line; otherwise shoots (10 m/s, the pass clip) at the point across the goal mouth
  farthest from the opponents' reach. It kicks the way it is already walking, turned up to 35 degrees toward the
  aim, when that ends close enough to the aim (`FlexKick`: 75 degrees far from goal or near a line, 35 within 12 m of
  goal, 20 for a pass); otherwise it walks round the ball to the kick line. It waits 2 m off while an opponent kicks;
- **defender** (the other player when the opponents have the ball: nearer to it or kicking): goal-side, on the line
  from its own goal to the ball, 40% of the way out, facing the ball;
- **supporter** (otherwise): 5 m ahead of the ball toward the goal, on the far side, facing the ball;
- everyone turns 70 degrees away from a player within 2 m and 60 degrees of its heading, and stops for one within
  1 m; no one is sent within 1.2 m of the boards
  (`BoardClearance`, the cut corners included; a player whose target was pulled in stops 0.6 m from it and waits),
  and a player walking toward a board within 2 m slides along it, within 1.2 m turns back in (`SteerOffBoards`).

**The match** (`HumanoidMatch`): 3 minutes of playing time (the clock stops for kick-offs and goals); a kick-off
puts the ball on the centre spot and the teams in their own halves, counts down 2 s, and the other team keeps 3.5 m
away until the ball is touched; a goal pauses 2 s, then the conceding team kicks off; boards round the pitch (0.9 m tall, colliders
to 3 m and above the goals, corners cut 1.5 m so the ball does not sit in them, a pocket behind each goal) bounce the
ball back into play; low ramps at their foot (0.8 m wide, rising 12 cm, only the ball hits them) roll a ball at
rest against a board back out. The players pass through the boards (`playersHitBoards`, off): the walker was trained
in open space and fell on contact (in 8 minutes of play, 36 falls, 28 of them by a board, against 13 passing
through, with 21 kicks against 29); a
ball that still leaves is put back 1 m inside and the team that did not touch it last restarts (the other keeps away); a ball untouched for 20 s (a
walker needs 16 s to cross the pitch) is dropped 3 m nearer the centre spot (left alone, balls sat on a goal line or
just inside a touch line, where slow-turning walkers circled them); a fallen player stands up, on the field, only with
nobody within 1.5 m (or after 6 s). Players' bodies do not collide with each other (`playersCollide`, off): the walker
never trained with anyone around, and with collisions most match falls came with another player within 1.3 m. The
HUD (`HumanoidScoreboard`) shows WHITE and RED, the clock, the kick-off countdown, a GOAL banner and the full-time
score. At full time the players stand and the ball stops; the final score shows for 6 s, then the match
ends: Play mode stops in the Editor (`endAtFullTime`; the evaluation's `autoRestart` plays the next match instead). The camera (`BroadcastCamera`) follows the ball from the side, and **C** switches to the whole-pitch overview.

**What it took to make the match work**, each found by measuring in the match scene (probes in Play mode):

| Finding | Fix |
|---|---|
| A commanded walker reads no training settings: the walk clip never eased back to the body, and walkers walked in place facing up to 90 degrees off their command | `DriftMemory` 3 s and `SwitchGrace` 2 s, as in `motor_steer.yaml` |
| 3 of 4 standing players told to walk stood still while the clip walked away (started mid-stride, 4 of 4 walked) | a walk from standing starts in the walk clip's pose |
| Players walked off the ground and, stood up below it, fell forever | ground 20 m beyond the lines; targets and stand-ups kept on the field |
| Every kick was a shot: the shot clip's run-up ran away from a body handed over from a walk | shots at 10 m/s with the pass clip |
| Handed over from the walker's own gait, the kicker walked past the spot and stood beside the ball | the handover sets the walk clip's pose at the stride's moment, as training's walk-ins start |
| Kicks started standing next to the ball bumped it or fell | kicks only while walking |
| Turns paced by where the hips face (they swing 15 to 20 degrees a stride) almost never started | turns paced by the direction of travel |
| Attackers orbited the ball, unable to line up exactly | kick the way the player walks, turned toward the aim (`FlexKick`), and a wider walk-in window |
| Most falls came with another player within 1.3 m | stronger avoidance; bodies do not collide |

**Statistics and the acceptance check.** Each match keeps `HumanoidMatchStats` (goals, kicks started and touching
the ball, mean kick score, passes and completed passes, shots and shots on target, touches, out of play, drop balls,
possession, longest time untouched, falls by activity, falls per player-minute). `HumanoidMatchEvaluation` (Editor)
plays N matches back to back and writes them, with a summary, to `experiments/humanoid_match/<label>_eval.json`. In
Play mode with HumanoidMatch.unity:

    unity command script eval --code "return FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(10, 4f);"
    unity command script eval --code "return FootballArena.EditorTools.HumanoidMatchEvaluation.Progress();"
    unity command script eval --code "return FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"scripted_seed7\");"

**Result** (`experiments/humanoid_match/scripted_seed7_eval.json`: 10 matches of 3 minutes, walker
`motor_steer_seed4`, kicker `motor_kick_seed7` = `s08`):

| | Result | Gate |
|---|---|---|
| Goals per match | 0.8 (WHITE 4, RED 4) | at least 1 |
| Kicks touching the ball | 59% of 94 | at least 80% |
| Mean kick score (accuracy x power) | 0.16 | at least 0.6 |
| Falls per player-minute | 0.59 (walking 41, kicking 18, standing 10, stopping 2) | at most 0.5 |
| Longest time the ball is left untouched | 20 s (the drop ball; 3.6 drop balls per match) | the match never stalls |
| Console errors | 0 | 0 |

Before the fixes above, a match had 21 falls in 2 minutes (2.6 per player-minute), no kick touched the ball, and
there were no goals. Every match now plays through: kick-offs, walking, kicks, goals for both teams, restarts.
What remains is skill: walk-in kicks are soft (score about 0.25), and slow-turning walkers take long to line up
(about 9 kicks per match, 59% of them touching the ball). Both are training, not rules. In 5-match checks during the
work the same set-up scored 0.6 to 1.4 goals per match: small samples vary a lot.

**With boards** (`experiments/humanoid_match/boards_pass_seed7_eval.json`, 10 matches, players passing through the
boards): 1.0 goals per match, 107 kicks (61% touching the ball), 0.49 falls per player-minute (the goal and fall gates
now pass), no ball out of play (34 before), 27 drop balls (36 before), no console errors. Kick score (0.21) and touch
rate stay below their gates: the kicks themselves are unchanged. A match now ends by itself: at full time the final
score shows for 6 s, then Play mode stops (`endAtFullTime`).

## Training plan

| Step | Config | What it learns | Starts from |
|---|---|---|---|
| 1 | `config/motor_walk.yaml` | stand and walk, 0 to 2 m/s | random |
| 2 | `config/motor_run.yaml` | add jog and run, up to 6 m/s | step 1 |
| 3 | built into steps 1 and 4 (`motor_imitation`, `kick_imitation`) | move like the Mixamo clips | |
| 4 | `config/motor_kick.yaml` | kick: pass (6 to 10 m/s), then shoot (14 to 17 m/s), toward a target; done, `motor_kick_seed6` | step 1 or 2 |
| 5a | `config/motor_steer.yaml` | follow commands that change: turn, start, stop | step 1 (`motor_walk_seed5`) |
| 5 | | the football brain gives the commands (where to go, how fast, when to kick); hand-written first | steps 4 and 5a |

Hyperparameters follow the Walker: networks 3 x 256, batch 2,048, buffer 20,480, gamma 0.995, horizon 1,000,
normalized observations.

## Tests (`Assets/Tests/PlayMode/HumanoidTests.cs`)

- The body has 14 parts, 29 joint axes, 13 strengths and 109 kg. The brain's sizes match (42 actions, 289 observations).
- Muscles hold under load: with the hips pinned, an outstretched arm and a thigh held straight out stay near target.
  Measured: within about 8 and 11 degrees. The old body managed about 1/500 of its torque.
- Limp (strength 0), the body collapses: balance has to come from the muscles.
- Each joint bends the right way: knee back, hip forward, both elbows forward.
- Actions map onto joint ranges and strengths.
- Standing on both feet is not a fall. Lying face down is.
- The skin follows the body. Observations have the right size and stay finite.
- The reward is near 1 for standing still when asked to stand, and near 0 for standing still when asked to walk.
- Every part runs at 12/12 solver iterations.
- Imitation (`HumanoidImitationTests.cs`): the clips bake with their real speeds; the kick clips have a strike with the
  ball in front of the kicking foot; every clip pose keeps the joints together and stands on its feet; the imitation
  reward is near 1 in the clip's own pose and low half a stride off or in the T-pose; the phase is observed.
- Kicking (`HumanoidKickTests.cs`): also the walk-in start (distance, angle, walking toward the ball), the kick clip
  waiting until the body arrives, the arrival deadline, the walk imitation while waiting, and the missed strike.
- The football stage (`FootballBrainTests.cs`, 21 tests, with body-free stub players): the attacker choice and its
  margin, defender versus supporter, the pass lead and lane check, pass or shot, the shot's aim, kicking the way the
  player walks (`FlexKick`), only a still ball, going round the ball, avoidance, keeping away during the other team's
  restart, the trained turns (one at a time, paced by the body), where a kick may start, shots on target; and the
  match rules: kick-off positions and countdown, the clock, full time with statistics, a goal and the conceding
  team's kick-off, out of play and the restart, the drop ball, kick and pass statistics.

## References

- Peng, Abbeel, Levine, van de Panne (2018). *DeepMimic: Example-Guided Deep Reinforcement Learning of
  Physics-Based Character Skills.* ACM TOG 37(4). [arXiv 1804.02717](https://arxiv.org/pdf/1804.02717)
- Heess et al. (2017). *Emergence of Locomotion Behaviours in Rich Environments.* arXiv:1707.02286.
- Juliani et al. (2018). *Unity: A General Platform for Intelligent Agents.* [arXiv 1809.02627](https://arxiv.org/pdf/1809.02627)
  (ML-Agents, including the Walker).
- Unity ML-Agents Walker example: `ml-agents/Project/Assets/ML-Agents/Examples/Walker`.

### Fine-tuning the walker inside full matches (`config/motor_steer_match.yaml`, `HumanoidMatchTrain.unity`)

Idea: the walker (`motor_steer_seed4` = `s05`) fell 0.33 times per player-minute under training's command process but about 0.55 in real
matches, and most match falls are in the Walk state (82 of 135), so train it where it is used. `HumanoidMatchTrain.unity` is a copy of
`HumanoidMatch.unity` with the four walkers trainable (kickers in inference, scripted brain unchanged); in commanded (match) mode
`HumanoidAgent.OnEpisodeBegin` also reads `motor_imitation` and `motor_fall_penalty` from the trainer. Runs: 1M steps from
`results/motor_steer_seed4_s05/checkpoint.pt`, learning rate 5e-5, about 35 minutes each.

**What ended the episodes (found by measuring).** The first run (`v1`) saw training "episodes" of only 65 to 120 decisions although a real fall
happens about every 100 s. Cause: a fallen player lies on the ground for `GetUpAfter` (1.5 s) or longer until the match stands it up, and its walker
agent is still asked for decisions; each one hit `body.Fallen` and paid -1 and `EndEpisode()`. Measured in a live match: **18.9 completed walker
episodes per real fall** (359 episodes, 19 falls), so a fall was punished about 19 times and most of the data was flat-on-the-ground states.
v1 consequently did not help (falls 0.62 per player-minute, Walk falls 113).

**Fix** (`HumanoidAgent.OnActionReceived`, commanded mode only): report a fall once and ignore decisions until the body is upright again; the
count of penalties applied is exposed as `FallPenalties` and pinned by `CommandedAgent_ReportsAFallOnce_NotOnEveryDecisionWhileDown`. Verified live:
**1.00 penalty per fall, 11 episodes for 11 falls**. Training scenes (not commanded) are unchanged. With the fix, mean episode length in training is
about 450 decisions (was about 65).

**Results**, 20 matches of 3 minutes, scripted brains on both sides, exploratory (not paired: no recorded seeds or side swaps):

| Walker | Falls per player-min | Walk falls | Goals/match | Kicks touched | Kick score | Passes |
|---|---|---|---|---|---|---|
| `motor_steer_seed4`, run 1 | 0.56 | 82 | 1.50 | 55% | 0.27 | 1/11 |
| `motor_steer_seed4`, run 2 | 0.53 | 83 | 0.95 | 60% | 0.25 | 1/5 |
| `v1` (episodes bug) | 0.62 | 113 | 0.95 | 59% | 0.24 | 1/6 |
| `motor_steer_match_v2`, run 1 | 0.49 | 80 | 1.75 | 62% | 0.23 | 4/11 |
| `motor_steer_match_v2`, run 2 | 0.46 | 60 | 1.80 | 67% | 0.27 | 2/6 |

v2 is consistently somewhat better (falls 0.475 vs 0.545 on average, both runs under the 0.5 gate and both original runs over), but two 20-match
runs per walker is a small sample and the difference is within what run-to-run noise could plausibly produce. Kick touch (62 to 67% vs gate 80%) and
kick score (0.23 to 0.27 vs 0.6) still fail for everyone. **Status: candidate, opt-in.** `Assets/Models/motor_steer_match_v2.onnx` is available;
the scene still uses `motor_steer_seed4` (the safe backup). To try it: set the four `Walk` behaviors' model to `motor_steer_match_v2`.

### Why kicks miss in a match (`Assets/Editor/KickDiagnostics.cs`, `experiments/humanoid_match/kick_diagnostics.csv`)

12 matches of 3 minutes with the original walker, 105 kicks (exploratory, one run). Fine-tuning the kicker inside matches was considered next but not
started: a match has about 10 kicks, one kicker active at a time, so 1M kick steps would take about 10 hours in one arena, and the misses turned out
to have causes a retrained kicker would not fix.

| Outcome of the 105 kicks | Kicks | Touched |
|---|---|---|
| Ran to completion (`over`) | 62 | 100% |
| Abandoned: the ball moved more than 1 m without this player's touch | 18 | 0% |
| Timed out after 7 s | 15 | 0% |
| Player fell during the kick | 10 | 20% |

- Every kick is a walk-in; 100 of 105 are shots at about 10 m/s and only 5 are passes (so completed passes are rare because passes are rare).
- Moving balls are the worst starts: a ball already moving at 0.3 to 1 m/s at the start was touched in 2 of 10 kicks (8 abandoned) against 65% for a still ball.
- Touched is not scored: 40% of touched kicks score 0 (first contact not by a foot, or more than 45 degrees off the target), so the mean kick score of
  touched kicks is 0.22 (gate 0.6).
- The 18 abandoned kicks are most likely contested balls (both teams' attackers converge on one ball; players pass through each other and the ball
  is knocked away by another player). This is a brain/rules question, not a skill the kicker can learn.

Order of likely payoff, cheapest first: (1) brain: avoid starting a kick on a moving or contested ball, and allow passes more often; (2) kick timeouts
(15 kicks sat 7 s without striking: the walk-in never arrived); (3) kick quality (score 0 on touched kicks); only then kicker retraining.

#### Brain change 1 (`ScriptedFootballBrain`: `maxKickBallSpeed` 1 -> 0.3 m/s, `yieldContestedBall`) - measured

A kick is no longer started on a ball moving faster than 0.3 m/s, and an attacker holds off (2 m from the ball) while an up opponent within 3 m of the
ball is nearer to it than the attacker by more than 0.3 m (`ContestedByNearerOpponent`; `contestMargin`, `contestRadius`, `yieldContestedBall` are
public so the old behaviour is one flag away). Three tests in `FootballBrainTests`; full suite 244/244.

12 matches of 3 minutes each, original walker, same recorder (`kick_diagnostics_before_brain_v2.csv` against `kick_diagnostics.csv`,
`brain_v2_scripted_12_eval.json`; exploratory, one run each, about 104 kicks):

| | Kicks | Touched | Completed | Abandoned (ball moved) | Timeout | Fell | Mean score of touched | Drop balls per match |
|---|---|---|---|---|---|---|---|---|
| before | 105 | 61% | 62 | 18 | 15 | 10 | 0.21 | 3.5 |
| brain change 1 | 103 | 73% | 68 | 5 | 18 | 12 | 0.18 | 2.6 |

The targeted cause fell sharply (abandoned 18 -> 5) and the touch rate rose from 61% to 73% (still below the 80% gate; the difference between two single
runs of about 100 kicks is suggestive, not conclusive). Not helped: timeouts (15 -> 18), falls (10 -> 12) and the kick score (0.18; the gate is 0.6).
Timeouts start from the same conditions as completed kicks (ball about 2 m away, walking about 1.3 m/s), so the cause is during the walk-in (the hips
never reach the kick spot within `HoldRadius` 0.9 m, and there is no deadline in a match: it waits for `KickTimeout` 7 s); a position trace is the
next step.

#### Kick timeouts: traced, and the dead kick ended after 3.5 s (`HumanoidKickAgent.StuckWithoutTouch`, `HumanoidPlayer.endStuckKicks`)

Position traces of every kick (`KickDiagnostics`, `kick_traces.csv`, 106 kicks) showed what the 16 timed-out kicks do: they reach the kick spot in 1 to 2.6 s, the hold
ends correctly, then the player **stands still for the rest of the 7 s timeout** with the ball 0.7 to 1.3 m away and never touches it. (The training-only
`MissedStrike` check that ends such walk-ins is switched off in matches.) The first touch of a successful kick comes a median 1.5 s after the kick starts and never
later than 3.0 s, so a kick still untouched 3.5 s after it began (hold over) is dead and now ends then. A first rule ("1 s after the clip's strike") was measured and
**rejected**: it also ended kicks that would have touched the ball (completed kicks 68 to 52).

Interleaved A/B in the real match, 3 blocks of 12 matches per variant, order alternating (`ab_stuck_*`, `run_stuck_ab.sh`):

| | Kicks | Touched | Falls during a kick | Seconds spent in untouched kicks | Goals/match |
|---|---|---|---|---|---|
| rule on | 300 | 69.7% | 23 | 297 | 1.42 |
| rule off | 291 | 70.4% | 40 | 434 | 1.33 |

The rule does **not** change the touch rate (difference -0.8%, z = -0.21), as expected: it ends dead kicks, it does not rescue them. It saves about 3.8 s per 3-minute
match of standing around, and falls during kicks fell from 40 to 23 (z = -2.4; plausibly a body holding a static kick pose topples less when released earlier; the
cause was not isolated). Kept on by default; the switch is `HumanoidPlayer.endStuckKicks`.

#### Why the kick score is low, and the "touch rate" overstates real kicks (`kick_score_diagnostics.csv`, `kick_maxspeed_diagnostics.csv`)

Recorded at the instant a kick is scored (12 matches, 68 scored kicks): the first contact is **always a foot** (100%), so that is not the cause. Score = accuracy x power:
- **Power** 0.40 on average: the brain asks for 10 m/s (the pass clip's top speed) and the ball leaves at a median 3.7 m/s (scoring kicks: median 7.1 m/s).
- **Accuracy** 0.34 on average: median angle error 20 degrees (13 for the kicks that score), 21% of kicks go 45 degrees or more off the target line (accuracy 0).
- **46% of the scored kicks score exactly zero**: 22 of the 68 left the ball essentially still, 9 went at least 45 degrees off the line.

**The still ones are not kicks.** Re-recording the *maximum ball speed during the whole kick* (97 kicks, `kick_maxspeed_diagnostics.csv`): of 68 "touched" kicks, 22 never moved the
ball at all (max ball speed 0.0 m/s; 20 stayed under 1 m/s, 1 reached 2 m/s). They are foot contacts without a strike, so the project's "kick touch rate" (70 to 73% in these runs)
overstates real kicks: in that single run the ball reached 2 m/s or more in only 46% of kicks (45 of 97). That run was low; pooled over the 620 kicks of the hold-radius A/B below the
real-kick rate is **about 59%** against a touch rate of about 73%, i.e. roughly one kick in seven is a nudge. The acceptance rule's "kicks that touch the ball >= 80%" counts
these nudges as successes, so real kicks (ball >= 2 m/s) are the number to improve.

**Hold radius A/B (null result).** The strike clip is released when the hips are within `HoldRadius` of the kick spot (0.9 m as trained; now the field `holdRadius`). Interleaved
A/B, 3 blocks of 12 matches per variant (`ab_hold_*`, `run_hold_ab.sh`):

| Hold radius | Kicks | Touched | Real kicks (ball >= 2 m/s) | Nudges (touched, ball < 1 m/s) | Falls in kicks | Mean score of touched |
|---|---|---|---|---|---|---|
| 0.9 m (trained) | 304 | 71.4% | 58.6% | 42 | 20 | 0.27 |
| 0.5 m | 316 | 75.0% | 58.9% | 55 | 18 | 0.27 |

No effect on real kicks (+0.3%, z = 0.08). The default stays 0.9 m. What limits real kicks is the kicker's own skill from a walk-in (about 59% of attempts reach 2 m/s, the median
ball speed of a good kick is about 7 m/s, the typical accuracy 13 to 20 degrees), which needs kicker training rather than a brain or geometry tweak. The score is also capped by the
request: the brain asks for 10 m/s and the walk-in kick delivers 4 to 7, so the score gate of 0.6 is not reachable at the current request even with perfect accuracy (power 0.4 to 0.7).

### Kicker fine-tuned for what the match asks (`config/motor_kick_match.yaml`, `motor_kick_match_v1`) - adopted

Why: the kicker (`motor_kick_seed7` = `s08`) trained on a mix the match never uses (27% shots of 14 to 17 m/s, 40% non-walk-in starts), while every match kick is a walk-in asking
6.7 to 10 m/s. Fine-tune: from `results/motor_kick_seed7_s08/checkpoint.pt`, asked speed 6 to 10.5 m/s, 100% walk-ins, learning rate 1e-4 constant, 3M steps in `MotorKick.unity`
(about 45 minutes, 16 agents). In training the scored-kick score rose from 0.30 to 0.48 and the ball speed from 4.1 to 5.5 m/s (`experiments/humanoid_match/motor_kick_match_v1_train.log`).

Real-match A/B, new kicker against the current one, interleaved blocks of 12 matches, **6 blocks per variant (about 1,245 kicks)**, walker `motor_steer_seed4` in both
(`ab_kicker_*`, `run_kicker_ab.sh`, `run_kicker_ab2.sh`):

| Kicker | Kicks | Touched | Real kicks (ball >= 2 m/s) | Median ball speed | Median angle error | Falls in kicks | Falls per player-min | Goals/match |
|---|---|---|---|---|---|---|---|---|
| `motor_kick_seed7` (old) | 636 | 69.7% | 49.5% | 3.5 m/s | 23 deg | 9.1% | 0.54 | 1.51 |
| `motor_kick_match_v1` (new) | 609 | 75.0% | **54.8%** | 4.2 m/s | 19 deg | 8.4% | 0.44 | 1.46 |

Real kicks +5.3 points (z = 1.88), the new kicker ahead in 5 of 6 paired blocks, and every kick measure moves the same way; the mean score of touched kicks is unchanged
(0.25 to 0.26). Modest, not conclusive on its own, but consistent with the training gain and cheap to reverse. Combined check of the new walker and kicker pair against the current
pair (3 blocks each, `ab_combo_*`): real kicks 58.1% vs 53.0% (3 of 3 blocks), touched 79% vs 68%, goals per match 2.08 vs 1.42, but falls per player-minute 0.58 vs 0.50, so the new
**walker's** earlier fall advantage (0.475 vs 0.545 in 40 matches) was not confirmed (pooled over all its runs about 0.51 vs 0.53: no difference).

Decision: **`HumanoidMatch.unity` now uses `motor_kick_match_v1` for the four kickers and keeps `motor_steer_seed4` for the walkers** (scene diff: four model references and the new
`holdRadius: 0.9` default). `motor_steer_match_v2` stays an unused option. The old kicker remains as `motor_kick_seed7.onnx` (the backup). Still failing the old acceptance rule: real
kicks are about 55% (touch 75% against the 80% gate), and the score gate (0.6) is out of reach at the current request: the brain asks for 10 m/s and the walk-in kick delivers 4 to 5.

#### Kicker round 2 (`config/motor_kick_match2.yaml`, `motor_kick_match_v2`) - adopted, a large gain

Round 1 was still improving when it stopped, so it was continued: 6M more steps from `motor_kick_match_v1` (about 90 minutes). Training score 0.48 -> 0.62, ball speed 5.5 -> 6.5 m/s
(`motor_kick_match_v2_train.log`). Real-match A/B against the adopted v1, interleaved, 6 blocks of 12 matches per variant (`ab_kicker2_*`, `run_kicker_ab3.sh`):

| Kicker | Kicks | Touched | Real kicks (ball >= 2 m/s) | Score of touched | Median ball speed | Median angle error | Falls in kicks | Goals/match | Falls per player-min |
|---|---|---|---|---|---|---|---|---|---|
| `motor_kick_match_v1` | 624 | 75.8% | 51.4% | 0.24 | 3.6 m/s | 18 deg | 7.7% | 1.39 | 0.48 |
| `motor_kick_match_v2` | 681 | **86.6%** | **69.8%** | **0.36** | **5.6 m/s** | **12 deg** | **5.6%** | **2.33** | 0.52 |

Real kicks +18.3 points (z = 6.8), v2 ahead in 6 of 6 paired blocks. Compared with the original `motor_kick_seed7` (49.5% real kicks, 69.7% touched), the kick touch rate now clears the 80% gate. The
kick score (0.36 against the 0.6 gate) and falls per player-minute (0.52 against 0.5, unchanged within noise) do not. **`HumanoidMatch.unity` now uses `motor_kick_match_v2`** (scene diff: the four kicker
model references). `motor_kick_match_v1` and `motor_kick_seed7` remain as backups.

#### The ball speed the brain asks for: 10 -> 7 m/s (`HumanoidMatch.shotSpeed`) - adopted

The kick score compares the ball's speed with the speed *asked*, and the brain asked for 10 m/s, the edge of the 6 to 10.5 m/s range the kicker trains on. Interleaved A/B, kicker
`motor_kick_match_v2`, 3 blocks of 12 matches per variant (`ab_ask_*`, `run_ask_ab.sh`):

| Asked speed | Kicks | Touched | Real kicks | Score of touched | Median ball speed of real kicks | Goals/match | Falls per player-min |
|---|---|---|---|---|---|---|---|
| 10 m/s | 315 | 87.0% | 67.3% | 0.34 | 7.5 m/s | 1.75 | 0.45 |
| **7 m/s** | 355 | 89.6% | **78.0%** | **0.49** | 6.3 m/s | **3.50** | 0.50 |

Real kicks +10.7 points (z = 3.1); the kicker does better at a request inside its trained range, and goals double. `HumanoidMatch.unity` now has `shotSpeed: 7` (a one-line scene change).

**Official acceptance check of the adopted setup** (kicker `motor_kick_match_v2`, walker `motor_steer_seed4`, asked speed 7, scripted brains, 20 matches of 3 minutes, `adopted_setup_20_eval.json`):

| Gate | Result | |
|---|---|---|
| goals per match >= 1 | 3.40 | pass |
| kicks touching the ball >= 80% | 87.9% | pass |
| mean kick score >= 0.6 | 0.49 | **fail** |
| falls per player-minute <= 0.5 | 0.50 | pass (at the limit) |
| longest untouched <= 21 s | 20.0 s | pass |

Also: passes 4 of 10, shots on target 77 of 188 (41%, from about 11%), drop balls 49. Four of five gates; the kick score is the one left (0.49), and falls sit exactly on their limit
(86 of 119 falls are in the Walk state, so the walker is the next lever).

#### Kicker round 3 (`config/motor_kick_match3.yaml`, `motor_kick_match_v3`) - adopted; asked speed 6 vs 7 (null)

Round 3: 6M-step run from `motor_kick_match_v2` with the asked speed narrowed to 6 to 8 m/s (the match now asks 7). The training score plateaued at about 0.66 from 2.2M steps, so the 3M snapshot was used
(`motor_kick_match_v3_train.log`; the run was stopped there). Real-match A/B against v2 at asked speed 7, 6 interleaved blocks each (`ab_kicker3_*`, `run_kicker_ab4.sh`; 1,397 kicks):

| Kicker | Touched | Real kicks | Mean kick score (per-block eval) | Falls per player-min (per block) | Goals/match |
|---|---|---|---|---|---|
| `motor_kick_match_v2` | 92.1% | 78.6% | 0.472 | 0.530 (0.45 to 0.66) | 3.15 |
| `motor_kick_match_v3` | 91.0% | 77.6% | **0.515** | **0.436** (0.38 to 0.49) | 3.43 |

Real kicks are unchanged (-1.1%, z = -0.5). Paired over the six block pairs: kick score +0.043 (95% bootstrap interval [-0.004, +0.090]), falls per player-minute **-0.094 ([-0.186, -0.006])**, goals +0.28
(interval [-0.83, +1.33], noise). **`HumanoidMatch.unity` now uses `motor_kick_match_v3`.** Asked speed 6 against 7 with v3 (`ab_ask2_*`, 3 blocks each, 707 kicks): real kicks 75.9% vs 77.7%, score 0.526 vs 0.521,
goals 3.28 vs 3.53: no difference, so 7 stays.

**Where the kick score stands.** Real kicks (ball >= 2 m/s) already score about 0.62 on average (median angle error 6 to 8 degrees, power about 0.9). The mean over touched kicks is 0.52 because roughly 15% of
touched kicks are nudges that never strike the ball (score 0). The gate of 0.6 therefore depends on cutting nudges, not on accuracy or power; the hold radius (0.9 vs 0.5 m) and the asked speed (10, 7, 6 m/s)
were tested and are not the lever. Not found yet.

### Final state of the humanoid match against the acceptance rule (2026-12-08)

Final setup: walker `motor_steer_seed4`, kicker `motor_kick_match_v3`, asked ball speed 7 m/s, brain with the moving/contested-ball rules, dead kicks ended after 3.5 s, scripted brains on both sides.
Three official runs of 20 matches of 3 minutes, no diagnostics attached (`final_setup_20_eval.json`, `_r2_`, `_r3_`):

| Run | Goals/match | Kicks touching the ball | Mean kick score | Falls per player-min | Longest untouched | Passes | Shots on target |
|---|---|---|---|---|---|---|---|
| 1 | 4.15 | 93.0% | 0.55 | 0.65 | 20.0 s | 2/6 | 46% |
| 2 | 2.70 | 89.2% | 0.47 | 0.46 | 20.0 s | 4/11 | 37% |
| 3 | 2.10 | 90.8% | 0.50 | 0.49 | 20.0 s | 1/8 | 35% |
| **Mean (60 matches)** | **2.98** | **91.0%** | **0.50** | **0.53** (0.46 to 0.65) | 20.0 s | 7/25 | 39% |

| Gate | Gate value | Final | Before this work (original models, brain v1; 20 matches) |
|---|---|---|---|
| goals per match | >= 1 | **2.98 pass** | 0.95 to 1.50 |
| kicks touching the ball | >= 80% | **91.0% pass** | 55 to 60% |
| longest untouched | <= 21 s | **20.0 s pass** | 20.0 s |
| falls per player-minute | <= 0.5 | 0.53 (2 of 3 runs pass; spread 0.46 to 0.65) | 0.53 to 0.56 |
| mean kick score | >= 0.6 | **0.50 fail** | 0.25 to 0.27 |

Real kicks (ball >= 2 m/s) are about 78% of kicks (from about 49%); shots on target went from about 11% to about 39%. Open: the kick score (nudges: about 15% of kicks touch the ball without striking it) and the fall
rate, which sits on its limit with a large run-to-run spread (most falls, 99 of 156 in run 1, are in the Walk state). Passes remain rare (7 of 25).

### Round 4: train the kicker on the start conditions the match actually triggers (`config/motor_kick_match4.yaml`, `motor_kick_match_v4`) - adopted

**Findings that led here** (16 matches with first-touch context, `kick_touch_context.csv`): with the round-3 kicker, 21% of scored kicks scored exactly zero: 13 nudges and 17 wrong-way kicks (ball 49 to 155 degrees off the line, slow). Wrong-way kicks have the hips further
from the kick spot when the foot arrives (median 0.32 m against 0.21 m for good kicks). The tighter hold radius that might fix this was tested again with the current kicker (0.9 vs 0.4 m, 12 blocks, `ab_hold2_*`): **no effect** (score 0.509 vs 0.527, wrong-way kicks 16.1% vs 13.6%).
The clue was elsewhere: the match triggers a walk-in kick from up to **1.6 m** behind the kick spot, **40 degrees** off the kick line and **35 degrees** off-facing (`HumanoidPlayer.WalkInMin/Max/Angle/Facing`), while the kicker had trained on 1.2 m / 30 / 30. At those
wider starts the round-3 kicker scored only 0.58 in training (0.66 on the narrow ones).

**Round 4**: continue `motor_kick_match_v3` with the match's own ranges (`kick_walk_in_max` 1.6, `kick_walk_in_angle` 40, `kick_walk_in_facing` 35), 2M steps (the score plateaued at about 0.59 on the wider starts; run stopped at the 2M snapshot).
Real-match A/B against v3, interleaved, 6 blocks per variant (`ab_kicker4_*`, `run_kicker_ab5.sh`; 1,491 kicks):

| Kicker | Touched | Real kicks | Mean kick score (per-block eval) | Falls per player-min | Goals/match |
|---|---|---|---|---|---|
| `motor_kick_match_v3` | 90.3% | 79.6% | 0.532 | 0.557 | 3.47 |
| `motor_kick_match_v4` | **98.5%** | **92.7%** | **0.610** | 0.514 | **5.49** |

Paired over six block pairs, v4 higher in 6 of 6 for touch rate (+0.082, 95% CI [+0.063, +0.113]), kick score (+0.078, [+0.038, +0.122]) and goals (+2.0, [+1.2, +2.9]); falls per player-minute -0.043 ([-0.194, +0.052], noise). Real kicks +13.1 points (z = 7.4).
**`HumanoidMatch.unity` now uses `motor_kick_match_v4`** (scene diff: the four kicker model references).

**Official acceptance check of the final setup** (walker `motor_steer_seed4`, kicker `motor_kick_match_v4`, asked speed 7, scripted brains, 3 runs x 20 matches of 3 minutes, `final_setup2_20_r{1,2,3}_eval.json`):

| Run | Goals/match | Kicks touching the ball | Mean kick score | Falls per player-min | Longest untouched | Passes | Shots on target | All gates |
|---|---|---|---|---|---|---|---|---|
| 1 | 5.10 | 99.1% | 0.53 | 0.42 | 20.0 s | 3/6 | 54% | no (score) |
| 2 | 5.90 | 96.5% | 0.60 | 0.45 | 20.0 s | 1/5 | 58% | **yes** |
| 3 | 5.25 | 95.1% | 0.60 | 0.54 | 20.0 s | 0/2 | 50% | no (falls) |
| **Mean (60 matches)** | **5.42** | **96.9%** | **0.576** | **0.474** (0.42 to 0.54) | 20.0 s | 4/13 | 54% | |

| Gate | Needed | Final mean | Before this work |
|---|---|---|---|
| goals per match | >= 1 | **5.42 pass** | 0.95 to 1.50 |
| kicks touching the ball | >= 80% | **96.9% pass** | 55 to 60% |
| longest untouched | <= 21 s | **20.0 s pass** | 20.0 s |
| falls per player-minute | <= 0.5 | **0.474 pass** (one run of three above 0.5) | 0.53 to 0.56 |
| mean kick score | >= 0.6 | 0.576 (**just short**; two runs at 0.60, one at 0.53) | 0.25 to 0.27 |

One of three official runs passes every gate; the means pass four of five and the kick score is 0.024 short. Passes remain rare (4 of 13 completed). The earlier models remain as backups: `motor_kick_match_v3`, `_v2`, `_v1`, `motor_kick_seed7`.

### Round 5: lower learning rate, 2M more steps on the match's start conditions (`config/motor_kick_match5.yaml`, `motor_kick_match_v5`) - adopted, small gain

Continued `motor_kick_match_v4` at learning rate 5e-5 (half) for 2M steps (about 20 minutes at time scale 20). Training kick score on the match's own start ranges rose from 0.61 to 0.63 (v4 had plateaued at about 0.59).
Real-match interleaved A/B, 6 blocks of 12 matches per variant (`ab_kicker5_{A5=v4,B5=v5}_*`, `run_kicker_ab6.sh`), paired over blocks: kick score **+0.022** (95% CI [+0.008, +0.037], v5 higher in 5 of 6 blocks),
goals per match +0.74 ([+0.04, +1.51]), touch rate +0.011 ([-0.001, +0.021]), falls per player-minute +0.019 ([-0.050, +0.087], noise).
**Official 3 x 20 check with v5** (`final_setup3_20_r{1,2,3}_eval.json`): kick score 0.54 / 0.58 / 0.63 (mean **0.580**, v4: 0.576), falls 0.60 / 0.40 / 0.46 (mean **0.486**, v4: 0.474), touch 98.4% (v4 96.9%), goals 4.57 (v4 5.42).
So the A/B gain is real but small, and the official check cannot tell the two apart: **the kick-score gate (0.6) is still not met on the mean (0.58; one of three runs reaches 0.63) and the falls gate is met on the mean (0.486) but not in every run.**
`HumanoidMatch.unity` now uses v5 (the four kicker model references). Training has plateaued around 0.6 with this reward and network; closing the rest would need a different reward or a larger network rather than more steps.

### Round 6: a larger kick reward (`config/motor_kick_match6.yaml`, `motor_kick_match_v6`) - adopted, kick-score gate now met

Continued `motor_kick_match_v5` for 2M steps with `kick_reward` 10 -> 20 (everything else as round 5). Training kick score on the match's start ranges: 0.63 -> 0.66 (v5 plateau 0.63).
Real-match interleaved A/B against v5, 6 blocks of 12 matches per variant (`ab_kicker6_{A6=v5,B6=v6}_*`, `run_kicker_ab7.sh`), paired over blocks: kick score **+0.033** (95% CI [+0.009, +0.063], v6 higher in **6 of 6** blocks; 0.585 -> 0.618),
goals +0.60 ([-0.29, +1.32], not significant), touch rate -0.001, falls per player-minute -0.007 ([-0.060, +0.057], noise).
**Official 3 x 20 check with v6** (`final_setup4_20_r{1,2,3}_eval.json`, walker `motor_steer_seed4`, asked speed 7, scripted brains):

| Kicker | Goals/match | Touch | Kick score (runs) | Falls per player-min (runs) | Runs passing all gates |
|---|---|---|---|---|---|
| v4 | 5.42 | 96.9% | 0.576 (0.53, 0.60, 0.60) | 0.474 (0.42, 0.45, 0.54) | 1 of 3 |
| v5 | 4.57 | 98.4% | 0.580 (0.54, 0.58, 0.63) | 0.486 (0.60, 0.40, 0.46) | 0 of 3 (all missed kick score or falls) |
| **v6** | **5.65** | 97.8% | **0.621 (0.61, 0.63, 0.63)** | 0.503 (0.42, 0.45, 0.64) | **2 of 3** |

The kick-score gate (0.6) is now met in every run and on the mean. Falls: 0.503 on the mean (gate 0.5), 0.64 in the third run, which is the only gate that run misses. Passes remain rare (6 of 14 completed).
`HumanoidMatch.unity` now uses v6 (the four kicker model references).

**Six official runs of the final setup (kicker v6; `final_setup4_20_r{1,2,3}` and `final_setup5_20_r{1,2,3}`, 120 matches of 3 minutes):**
goals per match 5.94, kick touch 98%, **kick score 0.628 (every run 0.61 to 0.66, gate 0.6)**, **falls per player-minute 0.493** (runs 0.42, 0.45, 0.64, 0.56, 0.41, 0.47; standard error 0.036, gate 0.5), longest untouched 20.02 s in every run (gate 21 s).
**4 of 6 runs pass every gate**; the other two miss only the falls gate (0.64 and 0.56). All five gates therefore pass on the pooled mean, but not in every individual 20-match run: the falls rate has a run-to-run spread of about 0.1, so a single 20-match run passes it about two times in three.
Passes: 14 of 36 attempted were completed (39%); the scripted brain attempts few passes (about 6 per 20 matches), which the pass-gain rule, not the motors, decides.

### Walker round 3: fall penalty 3 in full matches (`config/motor_steer_match3.yaml`, `motor_steer_match_v3`) - not adopted

**Why the walker:** of 710 falls in the six official runs with kicker v6, 66% happen while walking, 29% while standing idle, 4% while stopping and only 1% while kicking,
so the walker decides the falls gate. `HumanoidMatchTrain.unity` was regenerated from the current `HumanoidMatch.unity` (it still had the old kicker, asked speed 10 and no stuck-kick end);
only the four walkers' behavior type differs (and auto-restart). v3 continued `motor_steer_match_v2` for 1M steps with `motor_fall_penalty` 1 -> 3 (about 35 minutes).

Real-match interleaved A/B/C, 4 blocks of 12 matches per walker, order rotated (`ab_walker_{s4,v2,v3}_*`, `run_walker_ab.sh`), paired per block against the current walker `motor_steer_seed4`:

| Walker | Falls per player-min (blocks) | Falls vs seed4 | Kick score | Goals/match | Touch |
|---|---|---|---|---|---|
| `motor_steer_seed4` (current) | 0.486 (0.42, 0.44, 0.48, 0.60) | | 0.662 | 6.31 | 99.2% |
| `motor_steer_match_v2` | 0.448 (0.43, 0.38, 0.45, 0.53) | -0.038 [-0.066, -0.010], lower in 3 of 4 | 0.616 (-0.046 [-0.066, -0.026], lower in 4 of 4) | 5.54 (-0.77 [-1.46, -0.10]) | 97.6% |
| `motor_steer_match_v3` (penalty 3) | 0.467 (0.53, 0.52, 0.44, 0.38) | -0.019 [-0.142, +0.090], noise | 0.629 | 6.27 | 99.2% |

**Result:** a three times larger fall penalty does not reduce falls (v3 is noise against seed4). v2 falls slightly less but costs kick quality: its kick score drops by 0.046 in every block,
enough to put the kick-score gate back below 0.6, and it scores fewer goals. Neither is adopted; **the scene keeps `motor_steer_seed4`**.
A larger fall penalty is not the lever. The ideas left are a separate critic for the fall term, and training the stand-still behaviour explicitly (idle falls are 29% and were not reduced by either fine-tune).

### Why falls happen, and the walk-start snap fix (adopted): every official run now passes all gates

**Diagnosis** (`HumanoidPlayer.FallLog`, `fall_log.csv`, `fall_log2.csv`, two blocks of 12 matches): falls are not repeat falls after a get-up (0 of 73 within 2 s of getting up).
They follow gait switches while the body is still moving: 29 of 48 walk falls came within 2 s of a walk start, with the body still moving at a median 1.5 m/s, and most idle falls came 1 to 5 s after the stop clip handed over to idle at about 1.4 m/s.
Players start walking about 8 times per player-minute, and every start put the body straight into the walk clip's pose (`HumanoidPlayer.Walk`, written for a standing start), even for a body that was still moving.
A 0.75 m restart margin in the brain (`ScriptedFootballBrain.restartMargin`) did not reduce walk starts (1 block pair); it stays off.

**Fix:** snap into the walk pose only when the body moves slower than `HumanoidPlayer.snapWalkBelowSpeed` (0.8 m/s); a body still moving just switches clip and keeps going.
Interleaved A/B, 6 block pairs of 12 matches (`ab_snap_{always,below08}_*`, `run_snap_ab2.sh`; the first attempt overlapped another script and was set aside in `contaminated_snap_ab/`, then rerun cleanly):

| | Snap always (before) | Snap below 0.8 m/s | Paired difference (95% CI) |
|---|---|---|---|
| Kick score | 0.622 | **0.674** | +0.053 [+0.012, +0.084] |
| Goals per match | 5.63 | **7.36** | +1.74 [+0.43, +3.21] |
| Falls per player-minute | 0.509 | 0.470 | -0.039 [-0.093, +0.025], lower in 5 of 6 blocks, within noise |
| Walk falls (total) | 273 | 216 | |
| Touch rate | 98.0% | 98.1% | +0.000 |

**Official 3 x 20 check with the fix** (`final_setup6_20_r{1,2,3}_eval.json`, Unity restarted before each run):

| Run | Goals/match | Touch | Kick score | Falls per player-min | All gates |
|---|---|---|---|---|---|
| 1 | 6.00 | 97% | 0.61 | 0.40 | pass |
| 2 | 7.40 | 98% | 0.65 | 0.41 | pass |
| 3 | 5.35 | 99% | 0.61 | 0.47 | pass |
| mean | 6.25 | 98.2% | 0.623 | 0.426 | **3 of 3 runs pass** |

Earlier setups passed 1 of 3 (v4), 0 of 3 (v5) and 2 of 3 (v6, snap always) runs; across all six v6 runs without the fix the falls mean was 0.493 with two runs over the gate.
Passes are still rare (4 of 17 completed): that is the brain's pass rule, not the motors.

### A looser pass rule is a null result: more passes, fewer goals (kept: passGain 3, shotRange 12, passMin 3)

Passes were rare (4 of 17 completed in the official runs), so the brain's pass rule was loosened: `passGain` 3 to 1 m, `shotRange` 12 to 9 m, `passMin` 3 to 2.5 m.
Interleaved A/B, 6 block pairs of 12 matches (`ab_pass_{current,passy}_*`, `run_pass_ab.sh`, same models, snap fix on):

| | Current rule | Looser rule | Paired difference (95% CI) |
|---|---|---|---|
| Passes attempted / completed (total) | 20 / 8 (40%) | 49 / 12 (24%) | |
| Goals per match | 6.61 | 5.93 | -0.68 [-1.01, -0.35], lower in 6 of 6 pairs |
| Kick score | 0.635 | 0.672 | +0.037 [+0.010, +0.067] |
| Falls per player-minute | 0.432 | 0.416 | -0.016 [-0.067, +0.046] |
| Touch rate | 98.5% | 97.7% | -0.008 [-0.026, +0.004] |
| Drop balls per 12 matches | 26.0 | 25.3 | -0.7 [-5.2, +6.2] |
| Shots on target (total) | 515 | 462 | |

Passing more does not help here: attempts rise 2.5x, but the completion rate falls from 40% to 24% and goals per match drop in every pair, because each lost pass is a lost shot.
The pass rule stays as it is. Passes are not an acceptance gate; the rate is limited by how accurately the kicker places a pass, not by the brain's rule.

### Drop-ball trace: what the nearest players do during a 20-second gap (`drop_trace_{1,2}.csv`)

`HumanoidMatch.DropLog` writes one line per drop ball: where the ball lay, its distance to the boards, and what the four nearest players were doing (`run_drop_trace.sh`, `analyse_drop_trace.py`; 2 runs of 20 matches, final setup with the snap fix).
Run 1 missed the falls gate (0.50), run 2 passed (0.39): the same run-to-run spread as before.

- 73 drop balls in 40 matches (1.8 per match); in every one the ball was at rest.
- **The nearest player was walking in 71 of 73** (kicking in 2), at a median 1.40 m/s and none slower than 0.3 m/s, at a median 2.3 m from the ball (22 within 2 m, 4 within 1 m). They are not stopped; they keep moving around a ball they do not kick.
- The boards are a smaller part of it than assumed: the median ball-to-board distance is 3.0 m, 19% lie within 2 m of a board and 59% within 3.5 m; none were in a corner.
- The second-nearest player is usually idle or walking (teammate holding position), and the last toucher is the nearest player's team in 40 of 73.

This supports the replanning-loop explanation over a stand-still or a corner trap: the aim (shot offset, pass vs shot) and the side to go round the ball on are recomputed every 0.2 s.
`ScriptedFootballBrain.commitApproach` (off by default) keeps one aim and one side for a still ball (8 s for a shot, 2 s for a pass, ended by a ball move of 0.5 m; a timed-out commitment tries the other side). A/B below.

### Stale DQN parity fixtures (fixed)

`StreamingAssets/Tactics/dqn_fixtures.json` still held the Q values of the simulation-trained network after the real-match loop replaced `dqn_net.json` (commits a6e93cd, ab0fa64), so `Dqn_FeaturesQValuesAndActions_MatchPython` had been failing since then.
The fixtures were regenerated from `dqn_policy_iter32.pt` (the exported weights equal the shipped `dqn_net.json` exactly); the Unity suite is 252 of 252.

### Committed approach is a null result: the replanning jitter is not what holds the ball back (kept off)

`ScriptedFootballBrain.commitApproach` keeps one aim and one go-round side for a still ball (8 s for a shot, 2 s for a pass; a timed-out commitment tries the other side).
Interleaved A/B, 6 block pairs of 12 matches, same models, snap fix on (`ab_commit_{current,commit}_*`, `run_commit_ab.sh`):

| | Current | Committed | Paired difference (95% CI) |
|---|---|---|---|
| Drop balls per 12 matches | 24.3 | 24.5 | +0.2 [-2.0, +2.0] (the target was 30% fewer) |
| Goals per match | 6.86 | 6.10 | -0.76 [-1.28, -0.13], lower in 5 of 6 pairs |
| Kick score | 0.658 | 0.631 | -0.027 [-0.052, +0.003] |
| Falls per player-minute | 0.373 | 0.420 | +0.047 [-0.007, +0.102] |
| Touch rate | 98.7% | 97.7% | -0.010 [-0.016, -0.004], lower in 6 of 6 |
| Passes attempted / completed | 21 / 8 | 10 / 3 | |

It does not reduce drop balls and it costs goals (a held aim goes stale as the opponents move), so the flag stays off.
Aim and side flipping is therefore not the cause of the loops. What remains: the walker cannot make the turns the approach needs (it turns at 60 degrees/s, one turn at a time with a pause), or the approach ends outside the kick window.
Next: a tally of which kick-gate check fails for an attacker within 3 m of a still ball (`HumanoidPlayer.TraceGate`).

### Why attackers circle a ball at rest: the walker cannot turn fast enough to reach a target inside about 2.3 m

Three traces over the final setup (kicker v6, walker `motor_steer_seed4`, snap fix), at 4x; `run_gate_trace.sh`, `HumanoidPlayer.TraceGate`, `ScriptedFootballBrain.traceApproach` (both off by default).

**1. Which kick-gate check fails** (`gate_trace_{1,2}.csv`, 40 matches, every `CanKick` check by an attacker within 3 m of a still ball): 13,676 checks, 512 passed (3.7%).
In the failures: facing the ball within 35 degrees failed in 81%, being on the kick line (within 40 degrees) in 67%, the 0.3 to 1.6 m distance window in 53% (too far 45%, too close 8%), and the minimum walking speed in 4%.
After 6 s near the ball without a kick (529 checks) facing fails in 99%, the kick line in 73%, speed in 4%.

**2. How far off** (`gate_samples_3.csv`, 289 stuck checks, 20 matches): the body's heading is a median 95 degrees from the direction to the ball (25th to 75th percentile 82 to 114); only 3% are within 35 to 50 degrees (a near miss that a looser gate would catch) and 57% are over 90 degrees.
The player is moving at a median 1.4 m/s, a median 2.0 m from the ball (hips), with the ball a median 86 degrees off its kick line.
So the gate is not too strict and the players are not slow: they move at full speed around the ball.

**3. Which branch of the approach** (`approach_trace_4.csv`, 20 matches, 6,681 decisions within 3 m of a still ball, 189 of them after 6 s): stuck decisions are in the go-round-the-ball branch (`wrongSide`, 50%) or the straight-at-the-ball branch (`flex`, 49%); the staging branch is 2%.
Every one of them is a walk command. Teammate avoidance (1%), board steering (4%), a waypoint pulled into the pitch (1%) and blocking (0%) barely occur while stuck, so none of them is the cause.

**Reading:** the body is told to face the ball and does, but it keeps moving at 1.4 m/s while it turns at about 60 degrees/s in single turns with a 0.5 s pause (`HumanoidPlayer.TurnRate`, `PauseBetweenTurns`).
A walker that moves at v and can turn at omega settles on a circle of radius v/omega around a target it cannot turn onto: 1.4 m/s at 35 to 40 degrees/s effective is 2.0 to 2.3 m, the measured distance.
Replanning jitter (committed approach, null above) and the pass rule (null above) are therefore not the cause; the options left are to stop and turn before entering that radius (`turnFirstRadius`, switched off earlier when it cost falls, before the walk-start snap fix), to approach on a path that arrives pointing at the ball, or to train the walker to turn faster.

### Stopping to turn near the ball is a null result (kept off)

`turnFirstRadius` 2.5 m with a 50 degree trigger (stand and turn on the spot when the heading is more than 50 degrees off and the ball is within 2.5 m), against off, with the walk-start snap fix on.
Interleaved A/B, 6 block pairs of 12 matches (`ab_turn_{current,turn}_*`, `run_turn_ab.sh`):

| | Off | Stop and turn | Paired difference (95% CI) |
|---|---|---|---|
| Drop balls per 12 matches | 25.3 | 23.8 | -1.5 [-5.8, +2.7] |
| Goals per match | 7.13 | 6.24 | -0.89 [-2.25, +0.56] |
| Kick score | 0.661 | 0.621 | -0.039 [-0.095, +0.011] |
| Falls per player-minute | 0.387 | 0.436 | +0.050 [+0.019, +0.080], higher in 5 of 6 |
| Falls in the stop clip / all | 7 / 334 | 19 / 377 | |

Stopping removes no loops and adds falls, so even after the snap fix the standing turn is no cheaper than the orbit.
Why the earlier variants miss: 49% of stuck decisions are in the straight-at-the-ball branch, which `FlexKick` allows for a ball up to about 110 degrees off the aim far from goal, so the brain walks at a ball beside it with the body heading far off; and the go-round waypoint is 2.8 m from the ball, inside the 2.3 m circle the walker can turn on.

### Wide approach: 28% fewer drop balls and 14% more kicks, at a possible cost in falls

Option: `ScriptedFootballBrain.closeRadius` 2.5 m and `closeHeading` 60 degrees (refuse the straight-at-the-ball shortcut for a player within 2.5 m of the ball whose heading is more than 60 degrees off it) and a go-round waypoint 3.5 m behind and 3.5 m beside the ball (`goRoundBack`, `goRoundSide`; 2 and 2 before), aimed at the orbit found above.
Interleaved A/B, 6 block pairs of 12 matches (`ab_wide_{current,wide}_*`, `run_wide_ab.sh`), snap fix on:

| | Current | Wide approach | Paired difference (95% CI) |
|---|---|---|---|
| Drop balls per 12 matches | 26.3 | **19.0** | **-7.3 [-10.2, -5.2], lower in 6 of 6 pairs** |
| Kicks per 12 matches | 149.7 | 171.3 | +21.7 [+7.5, +35.3] |
| Goals per match | 6.65 | 7.64 | +0.99 [-0.44, +2.32] |
| Shots on target per 12 matches | 87.3 | 102.8 | +15.5 [-0.5, +29.0] |
| Kick score | 0.655 | 0.644 | -0.010 [-0.055, +0.026] |
| Touch rate | 98.2% | 97.8% | -0.004 [-0.015, +0.006] |
| Falls per player-minute | 0.413 | 0.473 | +0.060 [-0.008, +0.134], higher in 4 of 6 |
| Falls: idle / walk / stop / kick | 139 / 202 / 13 / 3 | 184 / 210 / 12 / 3 | |
| Passes attempted / completed | 23 / 5 | 39 / 17 | |

The orbit diagnosis is confirmed: widening the approach removes 28% of the drop balls (the target was 30%) and the players spend the time on kicks.
The falls rise is not significant but leans the wrong way (mostly idle falls) and the mean 0.473 is near the 0.5 gate, so the setting is checked on the official 3 x 20 runs before it is adopted.

### Wide approach adopted: official 3 x 20 passes every gate in every run

Official check with the wide approach switched on (`final_setup7_20_r{1,2,3}_eval.json`, `run_final_repeats7.sh`, Unity restarted before each run), against the snap fix alone (`final_setup6_*`):

| | Snap fix only | + wide approach |
|---|---|---|
| Goals per match | 6.25 | **8.20** (9.35, 8.40, 6.85) |
| Kicks per 20 matches | 243 | 288 |
| Kick touch rate | 98.2% | 97.7% |
| Kick score | 0.623 | **0.647** (0.67, 0.67, 0.60) |
| Falls per player-minute | 0.426 | 0.443 (0.49, 0.46, 0.37) |
| Drop balls per 20 matches | 38.7 | 30.0 (35, 29, 26) |
| Passes completed | 4 of 17 | 10 of 31 |
| Runs passing all gates | 3 of 3 | **3 of 3** |

It is now the default (`closeRadius` 2.5, `closeHeading` 60, `goRoundBack` 3.5, `goRoundSide` 3.5; `closeRadius` 0 with 2 and 2 restores the old approach). The falls rate is the one to watch: run 1 is at 0.49 against the 0.50 limit.
Variants that did not help, all against the same baseline: a looser pass rule (more passes, fewer goals), a committed aim and side (no change in drop balls, fewer goals) and stopping to turn near the ball (no fewer drop balls, more falls).

### Does the speed of play change the match? (packaged demo, `demo_timescale.csv`)

The demo is a player build; `-timescale N` plays at N times speed and `-continuous` plays match after match (both player builds only; the Editor runs are unchanged).
Ten launches per setting, one match each: at normal speed 4.4 goals (1 to 8) and 10.7 kicks; at 4x 6.4 goals (1 to 13) and 13.2 kicks; the difference is +2.0 goals [-0.5, +4.5] and +2.5 kicks [-0.5, +5.5], not significant.
The Editor evaluations (4x, mean 7.4 goals, 14 kicks per match, 132 matches) agree with the 4x demo, so the build matches the Editor; whether real-time play is somewhat less productive (a trend of about 30%) is not settled by 10 launches per arm.
A single demo match varies a lot (1 to 8 goals); the packaged demo now opens differently on each launch (random first kick-off team, about 0.4 m of start jitter), where it used to show the same match every time.

### The ball is read from its physics pose (frame-rate independence), and why real-time play scored fewer goals

`transform.position` of an interpolating Rigidbody lags the physics pose by up to a step when a frame was rendered, so a controller that reads it in `FixedUpdate` behaves slightly differently at real-time frame rates than in a fast Editor run, where several physics steps pass between rendered frames. The ball's Rigidbody interpolates (`PitchBuilder`), and the match, kicker and player read `ball.transform.position`.
All reads now use `BallTouch.Position` (the Rigidbody's physics position; `BallTouch.usePhysicsPose = false` restores the old read).

Evidence that real-time play differed: packaged demo, one match per launch (`demo_timescale.csv`), 20 launches per setting: normal speed 4.4 goals (sd 2.8) and 11.5 kicks, 4x 6.7 goals and 13.4 kicks; the difference is +2.3 goals [+0.5, +4.1].
With the ball's interpolation switched off in the build (`-ballinterp 0`, `demo_ballinterp.csv`, 10 launches each, normal speed): 7.3 goals against 5.9 as built (+1.4 [-1.3, +4.0], not significant; this batch's as-built mean was higher than the earlier one, so the batches are noisy). The physics-pose read replaces that switch.

Check that the change does no harm in the Editor (interleaved A/B, 6 block pairs of 12 matches, `ab_pose_{legacy,pose}_*`, `run_pose_ab.sh`): falls -0.025 [-0.068, +0.016] per player-minute, goals -0.08 [-1.75, +1.64], kick score +0.005, touch rate -0.002, drop balls -2.0 per 12 matches [-6.8, +2.7].
The official 3 x 20 run right after the change (`final_setup8_20_r*`: falls 0.59, 0.40, 0.56; 2 of 3 runs over the 0.50 gate) was run-to-run noise: both arms of this A/B sit at 0.37 to 0.40 in the same session.
Pooled falls with the wide approach over all 264 matches of the setting (official runs and A/B blocks): 0.449 per player-minute. The falls gate is met on the mean with a thin margin and a single run can miss it (spread about 0.06 to 0.07 between 12 to 20-match runs).


### Approach drill, turn pacing and a walker fine-tuned for faster turns (`ApproachDrill.cs`, `config/motor_steer_turn.yaml`)

Idea (from the user): instead of looping around a ball, turn in smaller steps, or touch the ball to improve its position. Both need a fast way to compare controllers, and a match A/B takes 2.5 hours, so there is now an **approach drill**: one attacker, a ball at rest, three others standing far away, the brain's own `ChooseKick`/`Attack` every 0.2 s, until the kick launches or 12 s pass. 100 seeded starts (5 zones x 20: centre, side board, end board, corner, loose; attacker 1.5 to 5 m away, any heading), the same starts for every variant, about 3 minutes per run at time scale 8 (`run_drill.sh`, `drill_*.json`).

**Baseline (current controller, shipped walker):** 39 and 40 of 100 starts reach a kick within 12 s (two runs of the same starts), 24 to 31% circle (at least 2 s within 3 m and 180 degrees around the ball), 60% time out, and the players spent 4.2 s on average within 3 m of the ball. So the drill shows the match finding.

**Pacing, no training** (`run_drill_pacing.sh`; same starts; kicks in 12 s / falls per attacker-minute, falls are 3 to 11 events per run so noisy):

| Pause / body lag / max turn / rate | Kicked | Falls per attacker-min |
|---|---|---|
| 0.5 s / 30 / 90 / 60 (now) | 39, 40 | 0.52, 0.35 |
| 0.2 s / 30 / 90 / 60 | 49 | 0.31 |
| 0.2 / 45 / 90 / 60 | 52 | 0.57 |
| 0.2 / 45 / 90 / 90 | 58 | 0.47 |
| 0.2 / 45 / **45** / 60 | 45 | 0.18 |
| 0 / 60 / 90 / 90 | 69 | 0.77 |

Half-size turns (max 45 degrees) help a little (45 vs 40) and fall least, but the gain is mostly from shorter pauses and a faster command, as the turn-rate arithmetic said: the walker cannot turn onto a target within about 2.3 m at 1.4 m/s because the command turns at 60 degrees per second and waits 0.5 s between turns. The cost is falls (0.77): the walker was trained for a new heading every 2.5 to 3 s at 60 degrees per second.

**Walker round 4** (`motor_steer_turn_v1`, 1M steps in `HumanoidMatchTrain.unity`, 24 minutes, from `motor_steer_seed4_s05`, learning rate 5e-5, fall penalty 3): the trainer sends the match controller's turn settings (`motor_match_pause/settle/max_turn/turn_rate` read in `HumanoidAgent.OnEpisodeBegin`), here 0 s / 60 degrees / 90 / 90, so it learns inside matches with the faster turning. On the drill (two start sets, 100 starts each):

| Walker and pacing | Kicked (set 1, set 2) | Falls per attacker-min (set 1, set 2) |
|---|---|---|
| shipped, current pacing | 39, 41 | 0.52 (0.35 repeat), 0.29 |
| shipped, fast pacing | 69, 63 | 0.77, 0.41 |
| `turn_v1`, fast pacing | 66, 69 | 0.57, 0.43 |
| `turn_v1`, current pacing | 37, 39 | 0.29, 0.17 |

Faster turning raises the kicks reached in 12 s by about 60% (40 to about 66 of 100); the fine-tuned walker is at least as stable at the fast pacing (mean 0.50 vs 0.59) and no worse at the old one, but the falls differences are within the noise of 5 to 11 falls per run. Circling falls only from 24 to 21%: players still reach the ball slowly and some still orbit. Whether this holds in matches (falls gate 0.5 per player-minute, drop balls, goals) is the next A/B: `run_fastturn_ab.sh` (`ab_fast_{current,fast}_*`).

**Match A/B of faster turning** (`run_fastturn_ab.sh`, `ab_fast_{current,fast}_*`; 6 interleaved pairs of 12 matches; "fast" = `motor_steer_turn_v1` with no pause between turns, 60 degrees of body lag and 90 degrees per second):

| | current | fast | difference (95% bootstrap) |
|---|---|---|---|
| Drop balls per 12 matches | 17.7 | 5.2 | **-12.5** [-15.0, -10.5], lower in 6 of 6 |
| Falls per player-minute | 0.472 | 0.487 | +0.015 [-0.078, +0.132] |
| Goals per match | 7.75 | 4.97 | **-2.78** [-3.76, -1.61], lower in 6 of 6 |
| Mean kick score | 0.652 | 0.480 | **-0.172** [-0.21, -0.13], lower in 6 of 6 |
| Kick touch rate | 0.981 | 0.978 | -0.003 [-0.011, +0.004] |
| Kicks | 168.7 | 167.2 | -1.5 [-15, +12] |

Faster turning removes the loops (drop balls -71%, the user's target was -30%) without more falls, but the kicks it produces are worse: shots on target 617 of 985 became 414 of 960, goals fell by a third, and the kick score gate (0.6) fails. The drill did not show it (kick score 0.66 to 0.69 for both, with a still ball), so the damage is in match play (moving balls, opponents, shots rather than approaches). **Not adopted.** Next: a three-arm split (`run_mix_ab.sh`) to see whether the walker or the pacing causes the kick damage.

**Which part costs the kick quality?** (`run_mix_ab.sh`, `ab_mix_*`; 4 rounds of three arms, 12 matches each, order rotated; differences from `current` with 95% bootstrap intervals)

| Arm | Falls per player-min | Goals per match | Kick score | Drop balls per 12 |
|---|---|---|---|---|
| current (shipped walker, 0.5 s / 30 / 60 deg/s) | 0.432 | 7.25 | 0.667 | 18.5 |
| `turn_v1`, pause 0.2 s, lag 30, **90 deg/s** | 0.368 (-0.06 [-0.15, +0.01]) | 4.46 (-2.8 [-5.0, -1.1]) | 0.485 (-0.18 [-0.23, -0.14]) | 13.8 (-4.8 [-10.8, -0.5]) |
| shipped walker, pause 0, lag 60, **90 deg/s** | 0.748 (+0.32 [+0.26, +0.39]) | 5.04 (-2.2 [-3.5, -0.9]) | 0.498 (-0.17 [-0.23, -0.13]) | 7.3 (-11.3 [-16.0, -6.5]) |

Two findings. (1) The retrained walker is what keeps falls down: the same fast pacing on the shipped walker falls 0.75 per player-minute, on `turn_v1` 0.49 (the earlier A/B). (2) Every arm with the 90 degrees per second command loses 0.17 of kick score and about a third of its goals, whatever the pause: the common factor is the turn rate, so the walk-in kicker (trained and handed over with a command that turns at 60 degrees per second) probably gets a body still turning faster than it was trained for. Next: the turn-rate dose response with the retrained walker (`run_rate_ab.sh`: pause 0, lag 60, 60 and 75 degrees per second).

**Turn-rate dose response** (`run_rate_ab.sh`, `ab_rate_*`; 4 rounds of three arms; retrained walker, pause 0, 60 degrees of body lag): at 60 degrees per second, kick score 0.502 vs 0.630 for current (-0.127 [-0.184, -0.083]), goals -2.5, drop balls -8.3, falls +0.005; at 75 degrees per second, kick score 0.531 (-0.098 [-0.147, -0.061]), goals -1.4, drop balls -11.8 (19.0 to 7.3), falls +0.000, shots on target 46% vs 59%. So the 90 degrees per second command is *not* what costs the kick quality: it stays 0.1 to 0.13 lower at 60 and 75 degrees per second too. With the previous split (pause 0.2 and pause 0 both lose 0.17, the shipped walker too), the common factor is **turning again soon after the last turn**: short pauses make the final approach a series of corrections, and the kick starts from a body that is still adjusting. The 0.5 s pause is doing real work near the ball.
Next, **big-turn pacing** (`HumanoidPlayer.BigTurnAngle/BigTurnPause/BigTurnSettle`, off by default): only a heading change of more than 60 degrees may start after no pause and with 60 degrees of body lag; smaller corrections keep 0.5 s / 30 degrees (`run_big_ab.sh`, `ab_big_*`).

**Big-turn pacing** (`run_big_ab.sh`, `ab_big_*`; 4 rounds of three arms, retrained walker, big turns > 60 degrees after no pause and 60 degrees of body lag, small corrections as now): not useful. At 60 degrees per second: drop balls +1.5 [-2.0, +6.0] (no fewer loops), goals -2.3 [-4.0, -0.6], kick score -0.052 [-0.088, -0.016], kicks -30; at 75 degrees per second: drop balls -1.3 [-5.0, +1.5], goals -1.6, kick score -0.069, shots on target 52% vs 61%, falls -0.094 [-0.160, -0.028]. The loops only went away with the short pauses on *small* corrections too (the earlier arms), so big-turn pacing keeps the kick loss without the loop gain. Since the kick score is lower in every arm that uses `turn_v1`, the retrained walker itself is suspected: control A/B `run_turnv1_ab.sh` (`ab_walker_{current,turnv1}_*`): `turn_v1` with the current pacing against current.

**Control: the retrained walker alone** (`run_turnv1_ab.sh`, `ab_walker_{current,turnv1}_*`; 6 interleaved pairs of 12 matches, current pacing for both): falls **-0.088** [-0.160, -0.022] per player-minute (lower in 5 of 6), but goals -1.61 [-3.64, -0.33], kick score -0.055 [-0.098, -0.026] (lower in 6 of 6), shots on target 55% vs 60%, kicks -12 [-34, +4], drop balls -0.2 [-6.3, +5.8] (no effect on loops), pass completion 33.5% vs 39.5% (n.s.). So the fine-tune in matches with the faster command made the walker steadier (fewer falls) but its arrival at the ball is worse for the kicker, and it needs the faster pacing to do anything about loops, which costs more kick quality.

**Summary of the half-turn / faster-turn idea (all measured on the same matches):**

| Variant | Drop balls per 12 | Falls | Goals | Kick score | Verdict |
|---|---|---|---|---|---|
| current | 16 to 19 | 0.41 to 0.47 | 7.1 to 7.8 | 0.63 to 0.67 | adopted |
| `turn_v1`, fast pacing (0 s, lag 60, 90 deg/s) | **5.2** (-71%) | 0.49 | 5.0 | 0.48 | fails kick gate |
| `turn_v1`, pause 0.2, 90 deg/s | 13.8 | 0.37 | 4.5 | 0.49 | fails |
| `turn_v1`, pause 0, 60 / 75 deg/s | 10.8 / 7.3 | 0.40 / 0.39 | 4.6 / 5.7 | 0.50 / 0.53 | fails |
| shipped walker, fast pacing | 7.3 | **0.75** | 5.0 | 0.50 | fails falls and kick gates |
| `turn_v1`, big turns only fast | 17.5 / 14.8 | 0.40 / 0.33 | 5.5 / 6.3 | 0.60 / 0.58 | no loop gain |
| `turn_v1`, current pacing | 18.8 | **0.32** | 6.0 | 0.59 | fewer falls, worse kicks |

**Status: not adopted** (`Assets/Models/motor_steer_turn_v1.onnx` is kept as a candidate; the scene still uses `motor_steer_seed4`; the pacing switches stay at their trained defaults). Loops can be removed by turning faster, but the kicker then starts from worse alignments: the kick-score gate (0.6) and goals fall in every arm that removes loops. The remaining route to fewer loops without that loss is to change what the player does when the heading is wrong near the ball, which is the second half of the user's idea: touch the ball to put it where the player can kick it (next).

### Small touches instead of orbiting (`config/motor_kick_touch1.yaml`, `motor_kick_touch_v1`)

The second half of the idea: when a player is near a ball it cannot kick yet, nudge the ball along its own way to the ball (turned up to 45 degrees toward the aim) at 3 m/s, so that the next approach starts from a better place. No touch clip exists (`Dribble.fbx` is a jog), so the kicker itself learns gentle kicks: asked speeds 2 to 8 m/s (the reward is accuracy x power, power = ball speed / asked speed), the pass clip as reference, and a wider walk-in window.

- **Training** (`motor_kick_touch_v1`, 3M steps from `motor_kick_match_v6`, 41 minutes): kick score 0.41 at the start of the wide window and 0.46 at the end, walk-ins that kick 75% to 89%, falls in the walk-in 7% to 2.5%.
- **Code** (all off by default): `HumanoidPlayer.TouchKicks` (soft touches below 4.5 m/s use the wider window `TouchWalkInMax/Angle/Facing`, and are *not counted* as kicks, shots or passes in the match statistics: `KickOutcome.soft`, `softTouches`, `softTouchesMoved`), `ScriptedFootballBrain.touchApproach` (`TouchTarget`, `touchSpeed`, `touchRadius`, `touchFlex`, `touchAimLimit`), pinned by `SoftTouches_AreOffByDefault_...`.
- **Drill, round 1** (`run_drill_touch.sh`, 100 starts, two start sets; touch kicker with the rule off vs on):

| | kicked in 12 s | circling | touches per start (moved the ball) | falls per start |
|---|---|---|---|---|
| set 1, touches off | 34 | 33% | 0 | 0.03 |
| set 1, touches on | 36 | 16% | 0.33 (94%) | 0.08 |
| set 2, touches off | 45 | 24% | 0 | 0.08 |
| set 2, touches on | 37 | 13% | 0.25 (96%) | 0.06 |

The touch kicker with touches off kicks as often as the shipped kicker (34 and 45 against 39 to 41), so it can be dropped in without loss. Touches almost halve the flagged circling but do not bring the kick forward: a touched ball is rolling (the brain kicks only a ball under 0.3 m/s), and the player's orbit (facing 82 to 114 degrees off the ball) lies outside the 70-degree window the kicker was trained on, so only 0.3 touches happen per start. Round 2 trains the kicker on facing up to 110 degrees and 70 degrees off the line (`config/motor_kick_touch2.yaml`).

**Round 2** (`motor_kick_touch_v2`, 3M steps from v1, 43 minutes; facing up to 110 degrees, 70 degrees off the line, 0.3 to 2.4 m back; walk-ins that kick 75% to 83%, score 0.44; `run_drill_touch2.sh`, `drill_touch2_*`):

| | kicked in 12 s | circling | touches per start (moved the ball) |
|---|---|---|---|
| set 1, touches off | 38 | 28% | 0 |
| set 1, touches on | **32** | 18% | 0.43 (86%) |
| set 2, touches off | 41 | 28% | 0 |
| set 2, touches on | **30** | 20% | 0.43 (88%) |

**Result: soft touches do not help, and the wider window makes them worse.** The flagged circling falls by a third to a half and about 0.4 touches happen per start, but the player reaches a kick *less* often (-6 and -11 of 100). A touched ball rolls (3 m/s decays over several metres) so the next approach starts from a ball that is farther away and moving, and the brain waits until it is nearly still before it may kick again. A touch made from a body that is not facing the ball gives a poor direction too. **Not adopted** (`touchApproach` and `TouchKicks` stay off; `Assets/Models/motor_kick_touch_v{1,2}.onnx` are kept as candidates; the shipped kicker is unchanged). No match A/B was run: the drill, which the plan names as the screen, shows no gain.

### Conclusion of the "half-turn and small touch" idea
Both halves were built and measured with the same drill and, for turning, interleaved match A/Bs:
- **Turning faster** (shorter pauses, faster command) removes the loops (drop balls -71%, falls unchanged with the retrained walker) but kick score falls from 0.65 to 0.48 to 0.53 and goals by a third in every variant, so the kick gates fail.
- **Half-size turns** alone are a small gain (45 vs 40 kicks of 100 on the drill) and **big-turn-only fast pacing** keeps the kick loss without removing the loops.
- **Soft touches** halve the flagged circling but make players reach their kick less often.
The current controller (wide approach, shipped walker and kicker, 0.5 s pauses) stays: the loops it still has are the price of kick quality that passes the gates.

### A wider approach ("wide2"): adopted (`run_drill_wide.sh`, `run_wide2_ab.sh`, `final_setup9_20_r*`)

The turn-pacing and touch ideas above both traded loops for kick quality. The wide approach has no such cost because it only changes where the brain sends the player, so I made it wider: the straight-at-the-ball shortcut is refused within **4.5 m** of the ball (was 2.5) when the heading is more than **45 degrees** off it (was 60), and the go-round waypoint is **5 m** back and 5 m beside (was 3.5 and 3.5).

- **Drill** (two start sets, 200 starts per setting): kicks reached 73 (old) / 72 (radius 3.5) / 80 / 78 / **88** (4.5 m, 45 degrees, 5 m); flagged circling 57 / 56 / 53 / 53 / **42**; seconds within 3 m of the ball 4.2 / 4.1 / 4.0 / 4.0 / 3.6.
- **Match A/B** (`ab_wide2_{current,wide2}_*`, 6 interleaved pairs of 12 matches):

| | current (2.5 / 60 / 3.5) | wide2 | difference (95% bootstrap) |
|---|---|---|---|
| Kicks | 156.5 | 174.5 | **+18.0** [+4, +32], higher in 4 of 6 |
| Pass completion | 26.4% | 45.6% | **+19.2 points** [+5.8, +31.7] |
| Falls per player-minute | 0.409 | 0.382 | -0.027 [-0.075, +0.020] |
| Goals per match | 6.78 | 8.06 | +1.28 [-0.29, +2.78] |
| Drop balls per 12 | 20.5 | 18.2 | -2.3 [-6.8, +3.3] |
| Kick score | 0.658 | 0.673 | +0.016 [-0.029, +0.057] |
| Kick touch rate | 0.984 | 0.975 | -0.009 [-0.023, +0.003] |
| Shots on target | 60.6% | 63.1% | +2.5 points [-3.8, +7.0] |

Drop balls fall less than the drill suggested (-11%, not significant): the gain is in how many kicks and completed passes the same players make, with no cost in kick quality or falls. That is why it is adopted although it does not meet the loop target (-30% drop balls) by itself; only the faster-turning variants did, at the price of the kick gates.
- **Official 3 x 20 with the new defaults** (`final_setup9_20_r{1,2,3}`): **every gate passes in all three runs**: goals 7.05 / 8.10 / 7.80 per match (gate 1), kick touch 98.2% / 98.3% / 99.3% (80%), kick score 0.666 / 0.666 / 0.641 (0.6), falls **0.375 / 0.383 / 0.425** per player-minute (0.5), longest untouched 20.02 s (21). Passes 27 attempted, 8 completed.

### Real-time demo after the ball-pose fix and wide2 (`demo_timescale2.csv`, `demo_nographics.csv`)

The packaged demo was rebuilt with the physics-pose ball read and the wider approach (`BuildDemo.Build`: success; a headless run plays whole matches without exceptions) and measured again, one match per launch, alternating speeds:

| Build mode | Normal speed goals / kicks / falls | 4x goals / kicks / falls | 4x minus 1x goals |
|---|---|---|---|
| Rendered 640 x 360 (10 launches each) | 4.3 / 10.8 / 4.5 | 6.1 / 13.6 / 4.8 | +1.8 [-0.9, +4.6] |
| Headless `-batchmode -nographics` (8 launches each) | 6.4 / 12.0 / 4.5 | 5.4 / 11.4 / 4.3 | -1.0 [-4.5, +2.4] |

The gap that was +2.3 goals [+0.5, +4.1] over 20 launches before the fix is now +1.8 and its interval includes zero (the sample is smaller: 10 per arm); without rendering there is no gap at all. So the simulation itself does not depend on the playback speed (the headless runs show that: a physics step is the same at any speed), and what remains is a rendered-mode effect that I could not isolate at this sample size (the headless runs have the frame rate of an uncapped loop, the rendered ones 60 fps with vsync). Whatever it is, the demo plays full, scoring matches at normal speed (4.3 goals, 10.8 kicks per match).

### Soft touches in real matches (`run_touch_ab.sh`, `ab_touch_*`; `run_final_touch.sh`, `final_touch_20_r*`)

The drill said soft touches do not help; **the matches say the opposite on loops**. 6 interleaved pairs of 12 matches, shipped kicker (touches off) against `motor_kick_touch_v1` with `TouchKicks` and `touchApproach` on (about 57 to 76 touches asked per block of 12 matches):

| | current | touches | difference (95% bootstrap) |
|---|---|---|---|
| Drop balls per 12 | 16.7 | **5.0** | **-11.7** [-16.7, -7.3] (-70%) |
| Falls per player-minute | 0.427 | 0.456 | +0.029 [-0.003, +0.069] |
| Goals per match | 7.11 | 6.22 | -0.89 [-1.72, -0.04] |
| Kick score | 0.653 | 0.644 | -0.009 [-0.041, +0.017] |
| Kick touch rate | 0.977 | 0.986 | +0.009 [-0.003, +0.020] |
| Shots on target | 59.6% | 60.1% | +0.5 points [-4.2, +4.4] |
| Kicks (counted without the touches) | 162.0 | 133.3 | -28.7 [-34.0, -24.3] |
| Passes attempted / completed (all 72 matches) | 18 / 11 | 22 / 8 | too few to compare |

This is the first change that meets the loop target (drop balls -30%) with the kick score gate intact. Official 3 x 20 with touches on (`final_touch_20_r{1,2,3}`): goals 7.15 / 7.85 / 7.70, kick touch 99.6% / 98.7% / 99.3%, kick score 0.681 / 0.702 / 0.619, longest untouched 20.02 s, drop balls **16 in 60 matches** (75 with wide2 alone: -79%), but **falls 0.504 / 0.542 / 0.454 per player-minute (mean 0.500): two of three runs fail the falls gate.** The extra falls are in the kick itself (falls during Kick 0.05 to 0.43 per match in the official runs, 0.11 to 0.58 in the A/B); Walk and Idle falls match the baseline in the A/B.
So touches are not adopted yet; they stay behind the flags (`HumanoidPlayer.TouchKicks`, `ScriptedFootballBrain.touchApproach`, the kicker model not wired into the scene). Next: a narrower touch window (facing 55 degrees, 45 degrees off the line, 2.0 m) to cut the kick falls (`run_touchn_ab.sh`, `ab_touchn_*`).

**Narrow touch window** (`run_touchn_ab.sh`, `ab_touchn_*`; touch window facing 55 degrees, 45 degrees off the line, 2.0 m; 6 interleaved pairs of 12 matches; 21 to 31 touches asked per block):

| | current | touches (narrow) | difference (95% bootstrap) |
|---|---|---|---|
| Drop balls per 12 | 19.2 | 12.2 | **-7.0** [-9.5, -4.5] (-37%) |
| Falls per player-minute | 0.399 | 0.404 | +0.005 [-0.061, +0.084] |
| Goals per match | 7.65 | 5.99 | -1.67 [-2.90, -0.75] |
| Kick score | 0.665 | 0.632 | -0.034 [-0.070, -0.002] |
| Shots on target | 63.4% | 59.2% | -4.2 points [-9.1, -0.7] |
| Kicks counted | 165.7 | 138.3 | -27.3 [-37.2, -17.2] |

Falls per match: 4.79 (Kick 0.07) against 4.85 (Kick 0.19). Official 3 x 20 (`final_touchn_20_r{1,2,3}`): goals 6.80 / 5.70 / 6.55, kick score 0.635 / 0.627 / 0.642, kick touch 97.5% / 100% / 99.2%, longest untouched 20.02 s, falls **0.533 / 0.412 / 0.421** (mean 0.456), drop balls 46 in 60 matches (75 with wide2 alone, -39%). **One run in three fails the falls gate (0.533)**, and the goals fall by about 20%.

**Decision: soft touches stay an opt-in** (`HumanoidPlayer.TouchKicks`, `ScriptedFootballBrain.touchApproach`, kicker `motor_kick_touch_v1`, window `TouchWalkIn*`), not the default. The default (wide2) passes every gate in all three official runs (falls 0.375 to 0.425). Touches trade fewer loops for goals and for a falls margin that single 20-match runs sometimes lose; the wide window removes the most loops (drop balls -70% in the A/B, -79% in the official runs) but fails the falls gate in two of three runs, the narrow window keeps falls at baseline in the A/B but costs a fifth of the goals and is still not safe in a single run. To try one: set the kicker model of the four players to `motor_kick_touch_v1` and run `HumanoidPlayer.TouchKicks = true; Brain.touchApproach = true;` (as `run_final_touchn.sh` does).

### Holding the stop pose until the body has slowed: worse (`run_stophold_ab.sh`, `ab_hold_{current,hold}_*`)

Idea, from the fall diagnosis above (most idle falls come 1 to 5 s after the stop clip hands over to idle at about 1.4 m/s): keep the stop clip's last pose until the body moves slower than 0.4 m/s (at most 1.5 s) before the idle clip takes over (`HumanoidAgent.StopHoldBelowSpeed`, `StopHoldMax`; off by default, match mode only). 6 interleaved pairs of 12 matches:

| | current | hold | difference (95% bootstrap) |
|---|---|---|---|
| Falls per player-minute | 0.453 | 0.588 | **+0.135** [+0.071, +0.186] |
| Falls per match: Idle / Stop / Walk | 2.25 / 0.26 / 2.85 | 2.25 / **1.28** / 3.47 | |
| Goals per match | 8.14 | 8.29 | +0.15 [-0.54, +0.94] |
| Kick score | 0.652 | 0.670 | +0.018 [-0.005, +0.042] |
| Drop balls per 12 | 16.3 | 16.7 | +0.3 [-2.2, +2.3] |

Idle falls do not change (2.25 per match in both arms), and the hold *adds* falls in the Stop phase: the walker was trained to stand from the stop clip's end into the idle pose, not to hold the stop pose. **So the idle falls are not caused by the clip hand-over**; the option stays off. What is left (idle falls are about 40% of falls) is the stand-still behaviour itself: the idle pose is a still clip, and training it explicitly (the idea left in the walker-fine-tune section) is the only lever not tried.

### Stand-still training for the walker: adopted (`config/motor_steer_stand.yaml`, `motor_steer_stand_v1`, `run_stand_ab.sh`, `final_stand_20_r*`)

Idle falls are about 40% of match falls and none of the earlier fine-tunes reduced them; holding the stop pose did not either (above). The one lever left was to train the stand-still behaviour itself: `motor_steer_stand_v1` continues `motor_steer_seed4` (= `s05`) for 1M steps (13 minutes, learning rate 5e-5) in `MotorSkills.unity` with half of the episodes standing (`motor_stand_chance` 0.5, was 0.15) and a stand/walk switch every 3 s (was 6), so it practises stopping, standing and starting. The share of training episodes ending in a fall went from about 0.29 to about 0.24.

**Match A/B** (6 interleaved pairs of 12 matches, shipped walker against `motor_steer_stand_v1`, current pacing for both):

| | current | stand-still walker | difference (95% bootstrap) |
|---|---|---|---|
| Falls per player-minute | 0.470 | **0.369** | **-0.101** [-0.141, -0.057], lower in 6 of 6 |
| Falls per match: Walk / Idle / Stop / Kick | 3.17 / 2.19 / 0.17 / 0.11 | 1.94 / 2.14 / 0.28 / 0.07 | |
| Goals per match | 7.26 | 7.35 | +0.08 [-0.58, +0.72] |
| Kick score | 0.651 | 0.635 | -0.017 [-0.043, +0.008] |
| Kick touch rate | 97.8% | 99.2% | +1.4 points [+0.2, +2.9] |
| Drop balls per 12 | 16.5 | 15.7 | -0.8 [-3.7, +2.0] |
| Kicks / shots on target | 164.5 / 60.2% | 164.7 / 59.7% | no change |

The falls it removes are *walk* falls (3.17 to 1.94 per match; the extra standing and switching practice made the walk starts and stops steadier), not idle falls (2.19 to 2.14), but the total falls are down by a fifth. **Adopted**: the walker model in `HumanoidMatch.unity`, `HumanoidMatchTrain.unity` and `HumanoidMatchBuilder.WalkModelPath` is now `motor_steer_stand_v1.onnx` (`motor_steer_seed4.onnx` stays as the backup). Suite 256 of 256. **Official 3 x 20** (`final_stand_20_r{1,2,3}`; wide2 approach): goals 9.65 / 7.40 / 8.50, kick touch 99.4% / 98.9% / 98.6%, kick score 0.657 / 0.643 / 0.697, longest untouched 20.02 s, falls **0.329 / 0.312 / 0.392** (mean 0.344; 0.394 before): every gate passes in all three runs, with a falls margin of 0.11 to 0.19 instead of 0.08 to 0.13.

**Touches on top of the stand-still walker** (`run_final_touchstand.sh`, `final_touchstand_20_r{1,2,3}`; narrow window 55 / 45 / 2.0, kicker `motor_kick_touch_v1`): goals 9.45 / 7.50 / 7.80, kick touch 98.9% / 99.6% / 98.1%, kick score 0.687 / 0.678 / 0.655, falls **0.487 / 0.367 / 0.454** (mean 0.436), longest untouched 20.02 s: **every gate passes in all three runs**, but the falls margin of the first run is 0.013 and the loop gain is smaller than in the earlier A/B: drop balls 66 in 60 matches against 88 for the stand-still walker alone (-25%; the target is -30%). With the walker alone the falls are 0.31 to 0.39. **Touches stay an opt-in**: the combination meets the gates but not the loop target by itself, and it spends most of the falls margin the stand-still walker bought.

Current default (committed): wider approach + `motor_steer_stand_v1` walker + `motor_kick_match_v6` kicker, touches off. Official 3 x 20: falls 0.329 / 0.312 / 0.392, goals 7.4 to 9.65, kick score 0.64 to 0.70, every gate in every run.

The packaged demo (`UnityProject/Builds/HumanoidMatchDemo/`, git-ignored) was rebuilt with the stand-still walker (`FootballArena.EditorTools.BuildDemo.Build`; `experiments/build_demo.log`); a headless run plays matches (goals scored, no exceptions).

### Pooled official runs: loop target against the start of the work, and pass completion

All official 3 x 20 runs pooled by configuration (`final_*_20_r*_eval.json`; 60 matches each, the first 40):

| configuration | drop balls / match | falls / player-min | passes completed / attempted |
|---|---|---|---|
| `final_setup` (first official runs) | 2.80 | 0.475 | 5 / 19 |
| `final_setup2` to `final_setup5` (before the wide approach) | 2.25 to 2.48 | 0.474 to 0.503 | 29 / 70 (41%) |
| `final_setup9` (wide2 + ball pose) | 1.25 | 0.394 | 8 / 27 |
| `final_stand` (**current default**) | 1.47 | 0.344 | 3 / 19 |
| `final_touchn`, `final_touchstand` (touches opt-in) | 0.77, 1.10 | 0.456, 0.436 | 6 / 21, 4 / 14 |

- **Loop target.** Measured against where the work started (2.25 to 2.80 drop balls per match), the current default has **1.47: 37% to 48% fewer** (setup9 alone 1.25, 44% to 55% fewer), which meets the 30% target without touches and with every gate passing. The "about 11%" quoted earlier was only the last step (wide2 against the previous wide approach). The difference between `final_setup9` (1.25) and `final_stand` (1.47) is within the run-to-run spread (1.0 to 1.7 per match; 26, 33 and 29 drop balls per 20 matches), and the walker was adopted for falls, not for loops. Touches add a further 25% to 50% fewer but cost goals and falls margin, so they stay opt-in.
- **Pass completion.** Over 13 official configurations (about 750 matches) a team attempts 0.3 passes per match. Completion is 16% to 52% per configuration with 14 to 31 attempts each, and pooled across the two default-approach configurations 11 / 46 (24%); the spread between configurations is the sampling noise of such small counts (a 95% interval for 11 / 46 is 13% to 39%), so no change in this work can be shown to move it. The scripted brain rarely chooses a pass (the football brain prefers dribbling and shooting), which is why the counts stay small; raising them would be a brain change, not a motor one, and is outside the acceptance gates.

### The real-time demo gap is not there (`run_demo_timescale3.sh`, `demo_timescale3.csv`)

The earlier rendered measurements (10 launches per speed) showed 4.3 goals at normal speed against 6.1 at 4x, which was not significant and was left open. Rebuilt with the stand-still walker, 20 more rendered launches per speed (640 x 360 window, one match per launch, alternating speeds):

| per match | 1x (n=20) | 4x (n=20) | difference (95% bootstrap) |
|---|---|---|---|
| Goals | 7.25 | 6.85 | +0.40 [-1.85, +2.70] |
| Falls | 3.65 | 4.35 | -0.70 [-1.95, +0.55] |
| Kicks | 13.85 | 13.15 | +0.70 [-1.90, +3.30] |

Pooled with the 10 + 10 of the second measurement: goals 6.27 against 6.60 (-0.33 [-2.13, +1.53], n = 30 each). The earlier gap was sampling noise (single 3-minute matches have a standard deviation of about 3 goals), not a rendered-mode effect: the packaged demo plays at normal speed as it does in the evaluation at 4x, and the rendered demo also scores about 7 goals per match.

### Pass drill: pass quality measured on 226 passes instead of 46 (`ApproachDrill.BeginPass`, `drill_pass_default.json`)

Pooled official matches give only 14 to 31 pass attempts per configuration (above), so pass quality could not be compared. The **pass drill** (`ApproachDrillRunner.MakePassStarts`) replaces the match: 300 seeded starts (seed 11) with the ball in the own half (more than 12 m from the goal), the attacker 1.5 to 3 m behind it facing it, and the teammate standing 6 to 10 m ahead toward the goal; the brain's own `ChooseKick` and `Attack` drive the attacker (so it chooses pass or shot exactly as in a match), and the report gives how close the ball came to the teammate within 6 s of the launch. The current default (wide approach, stand-still walker, kicker v6):

| | passes (n = 226 chosen of 300 starts) | 95% Wilson interval |
|---|---|---|
| Kick touched the ball | 226 of 226 (100%) | |
| Ball came within 1.5 m of the teammate | 149 (66%) | [60%, 72%] |
| Ball came within 3 m of the teammate | 187 (83%) | [77%, 87%] |

Falls 0.03 per start. So a chosen pass is delivered to a standing receiver two times in three, and to its neighbourhood five times in six; the match completion rate (24%, 11 of 46) is lower because in a match the receiver walks, opponents contest the ball, and the brain chooses a pass only about 0.3 times per match. The drill gives later pass changes a baseline with a half-width of about 6 points (the match could not). Test: `PassDrill_StartsAreDeterministic_...`; suite 257 of 257.

### Falls margin of the default, pooled (132 matches)

All matches played with the current default (stand-still walker, wide approach, touches off): the 3 official runs of 20 and the 6 A/B blocks of 12 (`final_stand_20_r*`, `ab_stand_stand_*`), 132 matches in 9 blocks. Falls per player-minute: **0.358, 95% bootstrap interval [0.336, 0.383]** (blocks 0.31 to 0.42; the standard deviation of the 20-match runs is 0.034). The gate is 0.5, so the default is 0.12 to 0.16 under it with 95% confidence; the single-run spread is not a risk to the gate (a 20-match run would need to be about 4 standard deviations above the mean to fail).

### Pass funnel pooled over every match with the default approach (468 matches, 173 passes)

Pooling the per-match records of all evaluation files with the wide2 approach or later (`final_setup9`, `final_stand`, the `ab_wide2`, `ab_stand` and later A/B blocks; 33 files, 468 matches) gives a pass sample that single configurations could not (14 to 31 per configuration):

| step | count | share |
|---|---|---|
| Kicks that are passes | 173 of 6,478 | 2.7% (0.37 per match) |
| Pass kick touched the ball | 167 of 173 | 97% |
| Pass completed (next touch is a teammate) | 53 of 173 | **31%** (Wilson 95%: 25% to 38%) |

The loss is **after the kick**, not in it: 97% of pass kicks reach the ball and the drill shows 66% of chosen passes arrive within 1.5 m of a standing receiver, but only 31% end with a teammate's touch, so the rest are intercepted by an opponent, or the ball ends with no touch before a drop ball or restart. The earlier 24% (11 of 46) was the same quantity from a smaller sample. Raising completion is therefore a receiver or lane-choice change in the brain (the brain only checks a 1 m lane clearance and a 3 m gain), not a kicker change; passes are 2.7% of kicks, so even a doubled completion would move goals by little, and no acceptance gate depends on it.

### Kicks in one movement: walk on after the strike (FlowOut) and a kicker that kicks out of a jog (FlowKick, `motor_kick_flow_v1`, then `motor_kick_flow_v2`)

Watching matches, players stopped walking or jogging to kick, pass or touch the ball and then started again. Three causes in the code:

1. Walk-ins hold the kick clip at its first frame until the hips reach the kick spot, and the match kick clip is the pass clip, Mixamo "Soccer Pass", a standing pass (clip speed 0.00 m/s; only the shot clip "Strike Foward Jog" moves, at 2.15 m/s).
2. After the touch the kicker was rewarded for standing still for 1.5 s (`BalanceReward` = exp(-0.2 speed^2), `TargetSpeed` 0).
3. Then `EndKick` -> `UseWalker` -> idle clip, and the next `Walk()` snaps the body back into the walk clip.

**New measure: kick flow** (`KickFlow.cs`, in every evaluation report): hip speed from 1 s before the first touch to 2 s after it: mean, slowest, seconds below 0.5 m/s, seconds until walking again (speed >= 0.8 m/s and no longer kicking; 3 = not within the window), and pose snaps.

**FlowOut** (`HumanoidPlayer.FlowOut`, `FlowOutDelay` 0.3 s, off by default): the kick ends 0.3 s after the score is measured (`EvaluateAfter`, 0.2 s after the touch) and `UseWalkerMoving()` hands over to the walker already walking: the walk clip starts at the moment closest to the kick pose, the heading is the travel direction, and there is no pose snap above 0.8 m/s.

**FlowKick** (`HumanoidKickAgent.FlowKick`, environment parameter `kick_flow`, off by default): every kick uses the jog shot clip; after the touch the command is to walk at 1.5 m/s and `FlowReward` = posture x facing x exp(-0.5((along-1.5)^2 + side^2)) replaces `BalanceReward`; balance time 0.8 s (`config/motor_kick_flow1.yaml`). Two problems were found in training and fixed:

- The first run (clip started at time 0) kicked in only 18% to 23% of walk-ins over 350k steps. The jog clip's root lunges at 2.3 to 4 m/s in its first 0.3 s and frame 0 is 1.93 m behind the ball, so the released clip outran the walking body and the strike passed untouched (`MissedStrike`).
- Starting the clip at 0.3 s (`FlowStartTime`, `WalkInStartTime`; ball 1.0 m ahead, clip about 2 m/s) did not fix it (19% to 23% over 250k steps). Sampled released kickers had the reference at 0.4 to 1.4 s while the hips hovered about 1 m from the ball; at the strike the jog clip's hips are 0.73 m from the ball (the pass clip's: 0.45 m). The fix: under FlowKick the kick reference waits for the body until the strike (`ReferenceStep` override; it advances only while the body's progress along the clip's travel line is within `FlowLeadLag` 0.1 m of the reference's, with `FlowMaxWait` 1 s as a safety). Walk-ins then kicked 89% at 50k steps.

**Training `motor_kick_flow_v1`:** 3M steps from `motor_kick_match_v6`, 43 minutes at time scale 20, `MotorKick.unity`. Walk-ins kicked **97.3%**, kick score 0.691, falls in walk-ins 0.9%, ball speed 5.9 m/s (`experiments/humanoid_match/motor_kick_flow_v1_train.log`; aborted attempts `motor_kick_flow_v1_startat0_aborted.log`, `motor_kick_flow_v1_start03_aborted.log`).

**A/B** (four interleaved blocks of 12 matches each, scripted brains, stand-still walker; `ab_flowout_{off,on}_1_eval.json`, `ab_flowkick_{out,flow}_1_eval.json`; scripts `run_flowout_ab.sh`, `run_flowout_ab_cont.sh`, `run_flowkick_ab.sh`):

| | current (standing) | FlowOut | FlowOut (2nd block) | FlowOut + FlowKick (`flow_v1`) |
|---|---|---|---|---|
| Mean speed around the kick (m/s) | 0.60 | 1.15 | 1.17 | 1.16 |
| Slowest speed around the kick (m/s) | 0.02 | 0.20 | 0.22 | 0.56 |
| Seconds below 0.5 m/s | 1.51 | 0.21 | 0.20 | 0.04 |
| Seconds to walking again | 2.03 | 0.54 | 0.54 | 0.55 |
| Kick score | 0.66 | 0.72 | 0.71 | 0.67 |
| Touch | 97% | 99% | 96% | 99% |
| Falls / player-min | 0.34 | 0.18 | 0.17 | 0.20 |
| Goals / match | 4.67 | 4.42 | 3.83 | 3.92 |
| Passes completed / attempted | 36 / 62 | 50 / 73 | 46 / 65 | 30 / 63 |
| Shots on target | 38 / 93 | 34 / 79 | 33 / 80 | 45 / 80 |
| Drop balls | 11 | 16 | 23 | 16 |

Every gate passed in all four blocks.

- **FlowOut** removes the stand after the kick: slow time -86%, back to walking in 0.5 s instead of 2.0 s. It also halves the falls in this block (the standing balance phases were where falls happened; one block only).
- **The flow kicker** removes the brake before the strike: the slowest speed around a kick rises from 0.2 to 0.56 m/s and the slow time falls to 0.04 s, so the player never comes to a stop. Kick score stays above the gate (0.67), but pass completion is lower (30 / 63 against 46 / 65 in the same pair) and shots on target higher (45 against 33): the jog clip suits shots better than short passes.

**Status after the first A/B (superseded below):** both switches were off by default and not adopted; single blocks are not the adoption test, the official 3 x 20 (every gate in every run) is. Tests: `HumanoidFlowTests` (16).

**Official 3 x 20 for the full flow with `flow_v1`** (`run_final_flow.sh`, `final_flow_20_r1..3_eval.json`; FlowOut + FlowKick on, kicker `motor_kick_flow_v1` on all players, 20 matches of 180 s at 4x per run): **all three runs passed every gate.**

| run | goals/match | kicks touched | kick score | falls/player-min | longest untouched | passes completed | shots on target | slow seconds | slowest speed |
|---|---|---|---|---|---|---|---|---|---|
| r1 | 4.05 | 0.979 | 0.640 | 0.242 | 20.0 s | 62 / 97 | 61 / 136 | 0.064 | 0.550 |
| r2 | 4.60 | 0.949 | 0.649 | 0.237 | 20.0 s | 63 / 116 | 68 / 138 | 0.057 | 0.545 |
| r3 | 4.50 | 0.977 | 0.629 | 0.204 | 20.0 s | 71 / 112 | 70 / 154 | 0.063 | 0.545 |

**Adopted as the default (commit 586ab52):** `HumanoidPlayer.FlowOut` and `HumanoidKickAgent.FlowKick` default to true, the scene, `HumanoidMatchBuilder`, `ArenaBatch` and `ArenaSession` use the flow kicker. `HumanoidKickAgent.OnEpisodeBegin` reads `kick_flow` only while a trainer is connected, so a match is never reset to off.

**Diagnosis: the flow kicker passes too softly** (`diag_flow_vs_v6.txt`, per-kick diagnostics, 8 matches each; flow = FlowKick on with `flow_v1`, v6 = `motor_kick_match_v6`):

| passes | flow_v1 | v6 |
|---|---|---|
| Speed out / asked, median (mean) | 0.72 (0.65) | 1.08 (1.04) |
| Passes below 0.75x the asked speed | 58% | 8% |
| Pass score >= 0.5 | 73% | 94% |
| Direction error, median | 1.8 deg | 2.5 deg |

The direction is as good as v6's; only the speed is low. Cause: in training Kick/Ball speed plateaued at about 5.9 m/s for asks of 6 to 8 m/s, because the reward's power term `speed / asked` costs only 16% for a 16% under-hit, which is not worth the effort of striking harder.

**Training `motor_kick_flow_v2`** (`config/motor_kick_flow2.yaml`, log `motor_kick_flow_v2_train.log`): `kick_under_power_exponent` 2 (below the asked speed the power term is `(speed / asked)^2`: a 16% under-hit costs 30%; above it and in every match/report measure, `KickScore`, nothing changes), asks narrowed to what the match asks (`kick_min_ball_speed` 6.5, `kick_max_ball_speed` 9.5), 2M steps from `flow_v1` (29 minutes). Kick/Ball speed 5.8 -> 6.8 m/s, Kick/Speed ratio 0.79 -> 0.85, Kick/Score 0.67, kicked walk-in 97.4%, fell walk-in 0.6%.

**A/B `flow_v1` against `flow_v2`** (3 interleaved blocks of 12 matches each, FlowOut + FlowKick on in both; `ab_flowv2.txt`, `ab_flowv2_*`, `analyse_flowv2_ab.py`): every block passed every gate (3/3 each).

| | flow_v1 | flow_v2 |
|---|---|---|
| Pass kick score / score >= 0.5 | 0.663 / 82.9% | 0.756 / 92.7% |
| Pass speed out / asked, median | 0.75 | 0.86 |
| Passes below 0.75x asked | 49.7% | 25.1% |
| Kick score (all kicks) | 0.633 | 0.686 |
| Passes completed / passes | 0.566 | 0.595 |
| Shots on target | 0.482 | 0.524 |
| Goals / match | 4.25 | 4.25 |
| Falls / player-min | 0.215 | 0.194 |
| Slow seconds around a kick | 0.047 | 0.028 |

**Official 3 x 20 for `flow_v2`** (`run_final_flowv2.sh`, `final_flowv2_20_r1..3_eval.json`; same setup as for `flow_v1`, but FlowOut and FlowKick are not set by the script, only printed: both were True; log `run_final_flowv2.log`): **all three runs passed every gate.**

| run | goals/match | kicks touched | kick score | falls/player-min | longest untouched | passes completed | shots on target | slow seconds | slowest speed |
|---|---|---|---|---|---|---|---|---|---|
| r1 | 4.05 | 0.988 | 0.682 | 0.221 | 20.0 s | 61 / 102 | 53 / 141 | 0.033 | 0.585 |
| r2 | 4.50 | 0.984 | 0.707 | 0.167 | 20.0 s | 82 / 114 | 66 / 135 | 0.043 | 0.584 |
| r3 | 3.65 | 0.978 | 0.687 | 0.167 | 20.0 s | 64 / 92 | 66 / 140 | 0.033 | 0.599 |

Pooled over the 3 x 20 matches, `flow_v1` against `flow_v2`: goals/match 4.38 / 4.07, kicks touched 0.968 / 0.983, kick score 0.639 / 0.693, falls/player-min 0.228 / 0.185, passes completed 0.603 / 0.672, shots on target 0.465 / 0.445, slow seconds 0.061 / 0.036, slowest speed 0.545 / 0.584. v2 hits the ball harder and more often, completes more passes, falls less and never slows more; goals per match are lower in this sample (4.07 against 4.38; r3 is 3.65), within the spread seen between runs of the same model (v1: 4.05 to 4.60), and the interleaved A/B had them equal (4.25 and 4.25).

**Status:** `motor_kick_flow_v2` is the match kicker now: the four kicker `BehaviorParameters` in `HumanoidMatch.unity`, `HumanoidMatchBuilder.KickModelPath`, `ArenaBatch` and `ArenaSession` use it; FlowOut and FlowKick stay on by default. `motor_kick_flow_v1` stays in `Assets/Models` for comparison. PlayMode tests: all of `FootballArena.Tests` pass (297).
