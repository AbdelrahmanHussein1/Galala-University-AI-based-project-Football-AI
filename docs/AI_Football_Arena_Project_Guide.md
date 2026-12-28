# AI Football Arena: 2-vs-2 Multi-Agent Reinforcement Learning

**Advanced Machine Learning | Academic project work plan | 23 November 2026**

**Status:** proposal and implementation guide. All values, schedules, and success thresholds below are proposed starting points, not measured outcomes. No model has been trained as part of this plan.

## 1. Project idea and motivation

Build a playable 3D football simulation with two teams of two autonomous agents. Each agent perceives the ball, teammates, opponents and field, makes decisions in real time, and learns to move, kick, score, defend and cooperate through reinforcement learning (RL). A Unity scene provides a visible stadium, rigged animated characters, ball physics, a scoreboard and match playback. A training pipeline uses many accelerated matches to improve the policies.

**Research question:** Can a curriculum-trained multi-agent policy learn useful teamwork and outperform random and scripted opponents in a 2-vs-2 3D football environment? A secondary question is whether self-play and a pass-related shaping reward improve teamwork under the same evaluation protocol.

**Core outcome:** team-level movement and kick decisions are learned; an animation controller drives a rigged character. The legs do not learn motor control merely because the character is animated. **Stretch outcome:** train physically articulated humanoids to balance, walk, run, recover and kick using joint actuators, with an additional low-level policy. This is a separate and considerably harder research task. Neither an animation clip nor moving a capsule proves learned walking.

## 2. Objectives and deliverables

1. Create a reproducible Unity pitch with two goals, four players, a physical ball, scoring, boundaries, match timer and episode reset.
2. Train individual ball approach, controlled contact, shooting and passing before competitive 2-vs-2.
3. Train PPO agents with shared behavior parameters and self-play; evaluate optional group-credit MA-POCA as a separate experiment, after validating configuration compatibility.
4. Deliver an executable game, training configuration, source code, model checkpoints, replay clips, experiment logs, academic report and demo video.
5. Report pass rate, goals, win/draw/loss rates, possession and failure cases across independent seeds and fixed evaluation opponents.
6. Stretch: demonstrate a physically simulated, joint-controlled player and measure falls, recovery and locomotion separately.

## 3. Literature and what to borrow

- **Liu et al. (2021), From Motor Control to Team Play in Simulated Humanoid Football.** A staged research system combines motion imitation, individual skills and multi-agent learning for articulated humanoids. It motivates hierarchy and curriculum, but its sophistication and resources should not be assumed achievable in one semester. https://arxiv.org/abs/2105.12196
- **Haarnoja et al. (2024), Learning agile soccer skills for a bipedal robot with deep reinforcement learning.** Studies 1-vs-1 miniature robots, including turning, kicking and fall recovery; it is relevant to the stretch goal, not proof of 2-vs-2 success here. https://deepmind.google/research/publications/31284/ ; https://arxiv.org/abs/2304.13653
- **Schulman et al. (2017), Proximal Policy Optimization Algorithms.** A policy-gradient method using multiple optimization passes on collected experience; suitable as the initial trainer. https://arxiv.org/abs/1707.06347
- **Unity ML-Agents Soccer example.** Official toy environment with two groups of two; inspect its rules, team setup, configurations and reward/reset logic before adaptation. https://unity-technologies.github.io/ml-agents/Learning-Environment-Examples/ ; https://github.com/Unity-Technologies/ml-agents
- **DeepMind dm_control soccer.** A research environment providing multi-agent soccer; its documented quickstart is 2-vs-2 BOXHEAD and sparse +1/-1 goals. The repository also accompanies humanoid research; the quickstart itself is not the humanoid system. https://github.com/google-deepmind/dm_control/blob/main/dm_control/locomotion/soccer/README.md
- **Robot soccer from egocentric vision.** An advanced reference for partially observed robot soccer, not a requirement for the initial state-vector baseline. https://arxiv.org/abs/2405.02425

## 4. Technology and version policy

| Component | Choice | Responsibility |
|---|---|---|
| Engine | Unity 6000.0 or later, subject to selected ML-Agents release | Scene, physics, display, scoring and runtime inference |
| Agent toolkit | Unity ML-Agents stable Release 22 | Agent API, PPO, self-play, training examples and model export |
| Languages | C# and Python 3.10.12 | Environment and training/analysis |
| ML | PyTorch and ML-Agents trainer | Neural network optimization |
| Visual assets | Blender plus appropriately licensed models/animations | Rigging, pitch and character assets |
| Tracking | TensorBoard, CSV, Python/Pandas/Matplotlib | Training diagnostics and independent evaluation |
| Versioning | Git and optional Git LFS | Code, configs, manifests; avoid committing giant logs |

The official installation page specifies Unity 6000.0+, Python 3.10.1-3.10.12 and a matching set of Unity/Python packages. Pin the chosen release/tag, Unity editor build, Python packages and PyTorch/CUDA combination in a lockfile or environment export; check its current docs before installation. Unity package 3.0.0 and Python 1.1.0 are listed for Release 22. Validate GPU drivers and hardware against PyTorch instructions rather than assuming all systems support CUDA. Sources: https://unity-technologies.github.io/ml-agents/Installation/ and https://unity-technologies.github.io/ml-agents/.

## 5. System architecture

```mermaid
flowchart TD
  A[Unity: pitch, ball, rules, physics] --> B[Agent observations]
  B --> C[Shared team policy]
  C --> D[Move, rotate, kick]
  D --> A
  A --> E[Rewards and transitions]
  E --> F[Python PPO trainer]
  F --> C
  F --> G[Checkpoints and TensorBoard]
  G --> H[Evaluation and game playback]
```

The arrows represent the proposed integration. Unity steps the environment at fixed physics intervals, collects observations and scores events; Python trains during development. At inference the exported model is loaded into Unity so a player can watch matches without the trainer. Use a headless build and parallel arena instances after correctness is established. One shared behavior policy can control all homogeneous players when observations are transformed to each team's attack direction; each agent still receives its own observations and chooses its own actions. Opponent policy snapshots and self-play configuration must follow the selected release's actual API. Optional centralized critic/group reward is a distinct experimental variant, not a property automatically granted by PPO.

## 6. Formal RL formulation

Use a partially observable stochastic game with state s, local observations o_i, actions a_i, transition P(s'|s,a_1,...,a_4), team rewards and discount gamma. A decentralized actor pi_theta(a_i|o_i) chooses each agent's action. State includes world positions/velocities, score, remaining time and contact status; observations expose only the intended subset. For a first baseline, privileged exact simulator positions are acceptable but must be explicitly reported; add sensing/noise and field-of-view restrictions only as a controlled extension. Reward optimization maximizes expected discounted team return E[sum_t gamma^t r_t]. PPO uses a clipped surrogate objective and an estimated advantage; refer to the original paper for derivation.

**Coordinate convention:** each agent receives vectors in its own local frame, and the target goal is always the attacking goal; normalize positions by field dimensions and velocities by chosen speed limits. Include a consistent teammate/opponent order, team side and normalized time. Clamp impossible or nonfinite readings. Specify a fixed decision interval and log it separately from the physics timestep.

### Observation vector: starting specification

| Feature | Values per agent | Purpose |
|---|---|---|
| Self | horizontal velocity (2), facing/heading (2) | Movement and orientation |
| Ball | relative position (2), velocity (2), height (1) | Approach and contact |
| Goals | relative attack and defense goal positions (4) | Orientation and planning |
| Other players | relative position and velocity for teammate + 2 opponents (12) | Coordination and defense |
| Match and contact | time remaining (1), score difference (1), recent kick/contact flag (1) | Context and cooldown |

This is an example 27-value vector: 4 + 5 + 4 + 12 + 3. Confirm exact implementation shape against Behavior Parameters. Add masks for absent players in curriculum phases so observation shape stays fixed. Never leak future state or opponents' hidden policy actions.

### Action space: simple learnable control

Continuous actions: forward/back speed, sideways speed, turning rate, and kick strength, each bounded in [-1,1]. Activate kick only above a threshold, within a contact radius, when facing/contact rules permit, and after cooldown. The game applies a bounded impulse to the ball; drive walking/running/kick animation from controller parameters. This is learned *movement and kick selection*, with physically simulated ball dynamics, not learned limb torques. Calibrate speed, impulse, collider sizes and decision period first. Random/scripted agents must use the same actuator limits.

## 7. Environment, episode and rules

- Start with a small rectangular enclosed pitch, two equal-width goals, a ball, visible touch/contact feedback, and four identical player bodies. Proposed match: 60 simulated seconds; match ends on time limit, score limit or a genuine invalid state. Score events may reset ball and players without ending the whole match; document which semantics are used.
- Randomize legal kickoff positions and starting team with a stored seed; prevent overlaps; constrain physics parameters to reasonable ranges. For symmetry, rotate or mirror observation/action coordinates consistently.
- Goal trigger fires once when the ball fully crosses the plane in the goal mouth. Attribute goal/concession to both teammates; reset touch and pass trackers. If using walls, do not describe wall contacts as out-of-bounds. Choose either walls or touchline restarts and state the rule.
- Implement stable scene reset, collision masks, kick cooldown, side-switching and time-limit handling. Distinguish true terminal goal/invalid events from time-limit truncation so value bootstrapping follows the selected trainer's semantics.
- Keep the visual skeleton and controller separate: collision body is the gameplay actuator; animation is synchronized with root motion. Enable physically driven skeleton only in the stretch pipeline.

## 8. Reward and penalty design

Numbers below are proposed initial weights per event, not universal defaults. During experiments log every component and total return. Team score is the main objective. Avoid awarding an unlimited reward every frame for proximity or ball touches.

| Event | Example | Recipient and rule |
|---|---:|---|
| Team goal | +1.0 | Each teammate once on scoring |
| Conceded goal | -1.0 | Each teammate once on conceding |
| Ball progress | 0.02 x clipped change | Team: potential-based term gamma*Phi(s')-Phi(s), with Phi normalized ball position toward opponent goal; handle resets and terminal states consistently |
| Valid pass completed | +0.05 | Team, once per qualifying pass; require teammate receipt after deliberate touch, no opponent interception, within fixed time and minimum separation |
| Shot on target | +0.03 | Kicking agent once on verified shot; do not award repeatedly while the ball travels |
| Unproductive kick | -0.01 | Kicking agent on attempted kick without valid ball contact, cooldown permitting |
| Time / energy | -0.0001 per decision | Optional individual cost; keep small and verify it does not reward ending early |
| Fall | -0.02 | Stretch physics humanoid only, once at transition to fallen state |
| Unsafe joint speed/torque | small clipped penalty | Stretch only, normalized by actuator limits |

The pass heuristic is an experiment and may reward pointless passes; compare it with a goal-only baseline. Ball progress must avoid repeatedly paying for oscillation: use discounted potential differences with zeroed/reset potential at terminal transitions, and inspect aggregate reward. Goal and concession are symmetric, while shaping can make the game non-zero-sum. Do not award distance progress to every player when a single team event already paid it unless deliberately tested. Tune by observing behavior and comparing independent evaluation metrics, not training return alone.

## 9. Curriculum and promotion gates

Values are provisional go/no-go gates on held-out starts; collect at least 100 episodes per checkpoint and per gate. Run at least three independent training seeds before calling a method reliable.

| Stage | Training scene | Proposed gate |
|---|---|---|
| 0 | Hand-controlled movement, collisions, score and reset | 100 deterministic rule/reset checks, no duplicate goals |
| 1 | 1 agent approaches stationary ball | At least 80% reach within 10 s |
| 2 | Agent kicks toward open goal from varied positions | At least 60% score within 15 s |
| 3 | Two teammates, no opponents; controlled passing | At least 50% valid pass completion in scripted pass scenarios |
| 4 | 1-vs-1 versus scripted defenders | At least 55% score-weighted win rate over held-out seeds |
| 5 | 2-vs-1 and 2-vs-2 versus scripted teams | At least 55% score-weighted win rate vs fixed scripted baseline |
| 6 | 2-vs-2 self-play, snapshots and side swapping | Maintain stage-5 performance while producing reproducible passes and non-zero goal scoring |

Win rate counts wins + 0.5 draws divided by games; report draws separately. Thresholds are teaching targets rather than claims or guaranteed outcomes. If a gate is not achieved, run error analysis and tune one variable before moving on; always preserve earlier checkpoints. Randomize initial positions, ball location and player sides; hold out fixed seeds and scenarios from training.

## 10. PPO training and self-play

1. Clone official ML-Agents Release 22 and run its untouched Soccer example first. Confirm example model training and inference before modifying its scene. Follow the release-specific install documentation.
2. Create a new project and isolate each curriculum scene. Add `Agent`, `Behavior Parameters`, decision scheduling, observations, actions and reward callbacks. Verify with human/heuristic controls.
3. Train PPO first against a stationary or scripted curriculum opponent; then add self-play and a diverse pool of earlier policy snapshots according to the selected release configuration. Self-play should mix older snapshots and current agents; evaluate separately against fixed opponents.
4. Use ML-Agents' shipped Soccer YAML as the valid reference. Proposed starting tuning budget: batch size 1,024; buffer size 10,240; learning rate 0.0003; discount 0.99; 2 hidden layers of 128 units; 3 optimization epochs. Confirm compatible keys for Release 22 and scale after measuring memory and throughput. These are hypotheses, not best parameters or a full drop-in configuration.
5. Begin with an initial 1-5 million environment steps per curriculum phase as a planning budget, not a performance promise. Record whether steps mean agent decisions or environment steps in trainer logs; estimate runtime from measured steps/s. Use early stopping and checkpoint selection on validation, never final test.
6. Export selected policies, run Unity inference, and keep checkpoint metadata: code commit, trainer config, environment version, seed, steps, observation/action schema and date.

Illustrative Windows PowerShell commands (run from the cloned release and adapt paths):

```powershell
git clone --branch release_22 https://github.com/Unity-Technologies/ml-agents.git
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install a compatible PyTorch build according to official instructions first.
python -m pip install ./ml-agents/ml-agents-envs
python -m pip install ./ml-agents/ml-agents
mlagents-learn --help
mlagents-learn config/your_soccer.yaml --run-id soccer_seed_001
# Press Play in the configured Unity Editor after the trainer requests it.
tensorboard --logdir results
```

Paths are illustrative; `config/your_soccer.yaml` must be created from the release example and run from the correct project directory. Some Windows configurations require activation policy adjustment or the VC++ redistributable. GPU is helpful but not a promise of practical runtime.

## 11. Stretch: physically learned humanoid locomotion

Create a physically simulated articulated skeleton with rigid bodies, joint constraints, actuator limits, collision shapes and sensors. A lower-level policy observes joint position/velocity, body orientation and foot contacts; it emits bounded joint targets or torques at a fixed higher control frequency. Train balance, commanded walking, turning, running, ball contact, kick and get-up in separate tasks; use a hierarchical high-level football policy to request movement/kick skills. Motion imitation and reference clips can help but add data/licensing and integration effort. Measure fall rate, distance before falling, command-tracking error and get-up success. Calibrate contact and motor parameters; fail gracefully if the locomotion policy is unstable. This ambitious module can be explored in a separate Unity scene or research framework; a MuJoCo training-to-Unity deployment bridge is additional engineering and is not assumed to exist.

## 12. Evaluation, experimental design and analysis

Freeze rules, action limits, seeds, episode count and metrics before evaluation. Benchmark at least: random legal controller; scripted ball-chasing/kicking controller; pre-self-play PPO; final PPO; optional no-pass-shaping and no-self-play ablations; optional MA-POCA separately if feasible. Use 3 independently trained seeds per method, 100 or more held-out matches per seed and opponent, mirrored sides, fixed opponent pool and no training during tests. Report seed-level means with spread; game-level intervals alone do not capture training-seed variation. Report goals for/against, win/draw/loss, pass attempts and completed passes, passes leading to shots, shots/on-target, possession time, ball progress, and time to score. Define possession by last controlled touch with a time/distance expiry; report its limitations. Pass attempts require an operational definition; use event logs and manually review a random sample of video clips. Record wall-clock time, hardware and frames/decisions per second.

Illustrative hypotheses: H1: final agent exceeds scripted baseline in score-weighted win rate; H2: self-play improves results against held-out snapshots; H3: pass shaping increases valid passes without reducing win rate. These are testable hypotheses, not guaranteed results. Show learning curves by seed, tables of mean and standard deviation, and observed failures. Never fabricate curves or numerical outcomes.

## 13. Twelve-week work breakdown

| Week | Work and deliverable |
|---|---|
| 1 | Literature, scope, version pinning, repository and untouched example |
| 2 | Pitch, ball, two goals, physics and unit-level rule checks |
| 3 | Agent observations/actions, keyboard heuristic and reset tests |
| 4 | Approach and shooting curriculum; first checkpoints |
| 5 | Passing drill and event instrumentation |
| 6 | 1-vs-1 scripted opponents and validation |
| 7 | 2-vs-1 and 2-vs-2 baseline |
| 8 | Self-play and checkpoint pool |
| 9 | Controlled experiments, ablations, multiple training seeds |
| 10 | Held-out tests, logs and statistical summaries |
| 11 | Rigging/animation polish, replay UI and desktop build |
| 12 | Report, source archive, model cards, recorded demonstration |

Stretch locomotion must run in parallel only if capacity allows; prioritize a reliable working baseline. Actual training durations depend on hardware, implementation, simulation throughput and research complexity.

## 14. Suggested project structure

```text
AI-Football-Arena/
  UnityProject/Assets/Scenes/       # drills, match and demo
  UnityProject/Assets/Scripts/     # Agent, MatchManager, rewards, UI
  UnityProject/Assets/Models/      # licensed rigs, animations, exported policies
  config/                          # pinned trainer and curriculum files
  experiments/                     # configs, seed manifest, tracked results
  analysis/                        # evaluation scripts and plots
  docs/                            # architecture, report and assets attribution
  tests/                           # score, reset, pass and reward checks
  README.md
```

Core classes: `SoccerAgent` (observations/actions), `MatchManager` (score, clock, resets), `BallContactTracker` (validated pass/shot events), `RewardCalculator` (auditable components), `TeamController` (side/snapshot setup), and `GameUI` (score, timer, replay). Keep training and evaluation code separate. Seed and version every config; ensure exported checkpoints match observation/action shapes.

## 15. Risk register and controls

| Risk | Consequence | Mitigation |
|---|---|---|
| Sparse rewards and weak exploration | No meaningful play | Curriculum, conservative shaping, scripted opponents, inspect event counts |
| Reward exploitation | Repeated touches or useless passes | Cap events, qualify passes, reward ablation, review videos |
| Self-play instability | Policy forgets old opponents | Frozen snapshots, fixed evaluation set, checkpoint comparisons |
| Joint-level learning too expensive | Semester overrun | Animated baseline first; separate stretch and explicit evidence |
| Environment bugs or leakage | Misleading success | Deterministic rule tests, symmetry checks, seeded held-out starts |
| Hardware/version mismatch | No training | Match Unity/Python release, smoke test, record CPU/GPU throughput |
| Unlicensed assets | Cannot distribute game | Verify and document licenses for models, clips, icons and source media |

## 16. Acceptance checklist

- [ ] Two autonomous teams play a complete 2-vs-2 match, score and reset correctly.
- [ ] At least one trained checkpoint plays in a standalone Unity build; display a label identifying the model and rules.
- [ ] Logs show which skills were learned and which motion is animation-driven; no claim that animation proves learned joint control.
- [ ] Reproducible experiments include configs, code revision, independent seeds, baseline comparisons and held-out match results.
- [ ] The final report presents methods, metrics, plots based on real data, limitations, citations, assets and an honest discussion of failed experiments.
- [ ] Stretch only: demonstrate measured joint-level walking and kicking with no animation-only substitution.

## 17. Complete resource index

### Core official resources

1. Unity ML-Agents repository: https://github.com/Unity-Technologies/ml-agents
2. Setup and compatibility: https://unity-technologies.github.io/ml-agents/Installation/
3. Official Soccer example: https://unity-technologies.github.io/ml-agents/Learning-Environment-Examples/
4. Agent observations/actions: https://unity-technologies.github.io/ml-agents/Learning-Environment-Design-Agents/
5. Training configuration and self-play: https://unity-technologies.github.io/ml-agents/Training-Configuration-File/
6. Unity examples repository: https://github.com/Unity-Technologies/ml-agents/tree/release_22/Project/Assets/ML-Agents/Examples
7. PyTorch installation and CUDA: https://pytorch.org/get-started/locally/
8. TensorBoard: https://www.tensorflow.org/tensorboard
9. Blender: https://www.blender.org/
10. DeepMind dm_control soccer: https://github.com/google-deepmind/dm_control/blob/main/dm_control/locomotion/soccer/README.md
11. MuJoCo Playground, possible stretch research: https://github.com/google-deepmind/mujoco_playground

### Research papers and visual references

12. Liu et al., *From Motor Control to Team Play in Simulated Humanoid Football* (2021): https://arxiv.org/abs/2105.12196 . Project video: https://youtu.be/KHMwq9pv7mg
13. Haarnoja et al., *Learning Agile Soccer Skills for a Bipedal Robot with Deep Reinforcement Learning* (2024): https://arxiv.org/abs/2304.13653 . Project overview and research imagery: https://deepmind.google/research/publications/31284/
14. Schulman et al., *Proximal Policy Optimization Algorithms* (2017): https://arxiv.org/abs/1707.06347
15. Tirumala et al., *Learning Robot Soccer from Egocentric Vision with Deep Reinforcement Learning*: https://arxiv.org/abs/2405.02425
16. DeepMind, *From motor control to embodied intelligence*: article and visual examples https://deepmind.google/blog/from-motor-control-to-embodied-intelligence/
17. DeepMind soccer visual reference in the source repository: https://github.com/google-deepmind/dm_control/blob/main/dm_control/locomotion/soccer/soccer.png

Research imagery remains owned by its respective rights holders. Access original figures/videos through the links above, check permissions before republication, and label them accurately. Diagrams made for this proposal are conceptual; no figure or model result should be presented as measured project evidence.
