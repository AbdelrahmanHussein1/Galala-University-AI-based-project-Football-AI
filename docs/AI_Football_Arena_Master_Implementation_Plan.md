# AI Football Arena — Master Implementation Plan

**Snapshot:** 5 December 2026. This document is a proposed implementation roadmap, not a claim that all features are complete. It covers AIE314 lectures 1–5, the available labs, the midterm, existing PPO, tactical value learning, game theory, search, multi-agent learning and optional generative/agent extensions.

**Revision (review pass):** the plan was checked against every course PDF. Corrections are listed in §2.1; work is split into **Phase A** (offline Python, implemented and tested — see `docs/COURSE_CONCEPTS.md`) and **Phase B** (Unity integration, still proposed). Phase A results come from a *toy* simulation and do not establish Unity match quality.

## 1. Evidence, scope and status

Implement core milestones in dependency order. Preserve the scripted baseline and existing motor models. The real match is simultaneous, continuous and multi-agent: matrix and turn-based games below are teaching abstractions, not exact solutions of football. **Confirmed** means supported by inspected code or a saved result, not freshly rerun. **Partial** means code or a limited experiment exists but end-to-end performance is unproven. **Proposed** means work to implement. **Optional** means stretch work. Proposed thresholds are project targets, not existing results or course requirements.

| Capability | Current evidence and status |
|---|---|
| Arena, four players, rules and ML-Agents | **Confirmed in source:** `UnityProject/Assets/Scripts/MatchManager.cs`, `SoccerAgent.cs`, `PlayerActuator.cs`, and scenes. File presence does not establish match quality. |
| PPO | **Confirmed in source:** `training/ppo_trainer.py`, the stage configs, and `docs/PPO_TRAINER.md`; ML-Agents training is also configured. |
| Approach | **Historical result:** `experiments/stage1_approach/stage1_approach_v4_seed1_eval.json`: 99.2% within 10 s over 3,786 held-out episodes; one training seed. Movement subsequently changed: rerun on current code. |
| Shooting | **Partial:** `docs/CURRICULUM.md` reports 30.7% on 926 held-out episodes, one seed, versus a 60% gate. Some historical wording predates later movement changes. |
| Humanoid and 2v2 | **Partial:** `Motor/HumanoidPlayer.cs`, `Motor/HumanoidMatch.cs`, `HumanoidMatch.unity` and model assets exist. Saved `experiments/humanoid_match/boards_pass_seed7_eval.json` reports 10 matches, 65/107 kick touches, 1/6 completed passes and 59 falls. This small run does not establish reliable play. |
| Tactical rules | **Confirmed scripted:** `ScriptedFootballBrain.cs` assigns attacker/supporter/defender roles and contains passing, shooting, avoidance and restart rules. `IFootballPlayer` commands compatible bodies. Scripted cooperation is not learned MARL. |
| Tactical Q-learning/DQN, Nash solvers, minimax, self-play training | **Phase A implemented (Python, toy environment only):** `training/tactics/`, `analysis/tactics/`, `tests/`. **Not connected to Unity** (Phase B). Evidence: `docs/COURSE_CONCEPTS.md`, `experiments/tactics/`. |
| Tests | `HANDOFF.md` reports 108 passing Play Mode tests for its dated snapshot; this plan did not rerun them. |

Preserve modified `UnityProject/ProjectSettings/TimeManager.asset`, untracked `UnityProject/AgentScripts/`, models, screenshots and evaluation files. Record `git status --short` first. Some checkpoints and `results/` are ignored by Git; archive their hashes and run manifests separately. Verify model assignments in the scenes before reproducing humanoid results.

## 2. Course traceability

Sources are the AIE314 lecture and lab files (not included). Page numbers refer to PDF pages. The project applications are proposed unless identified as existing; the files do not mandate these particular features.

| Source | Concepts | Project application / milestone |
|---|---|---|
| `Lecture1 AI Based Programming Intelligent Agents.pdf`, pp. 7–26 | Agent loop, PEAS, five agent types, utility weights, Lab 1 task (p. 26) | Existing scripted brain plus Python `agents.py`/`search.py`: reflex, model-based, goal-based (BFS/A*), utility-based, learning agents, PEAS, 10-step log (M0, M2). |
| `Lecture 2 Reinforcement Learning and Q_Learning.pdf`, pp. 5–8 and Q-learning sections | Agent/environment loop, MDP, reward, Q-learning | Existing PPO plus tactical Q table and worked TD update (M1, M3). |
| `Lecture3 Greedy concept and DQN.pdf`, pp. 5–24 | Bellman, TD, greedy, epsilon-greedy, DQN | Legal-action selection, exploration experiment, tabular Q and DQN (M3–M4). |
| `Lab_3_Bellman_and_Exploration.pdf`, pp. 3–15 | Terminal TD, valid actions, epsilon/alpha/gamma tuning, Q-matrix | Hand-calculation regression tests and controlled sweeps (M3). |
| `Lecture4 Game Theory for Multi Agent AI.pdf`, pp. 7–26 | Simultaneous choices, payoff pairs, best responses, pure/mixed Nash, cooperation, zero-sum, MARL | Empirical matrices, equilibrium checks and team learning (M5, M7). |
| `AiBasedProg_Lab_3_EXPLANATION.pdf`, pp. 3–13 | Coalitions, Shapley and core, noncooperative games, mixed strategies | Small coalition analysis and payoff fixtures (M5). This is a different document from the other Lab 3; independently verify its numerical examples. |
| `Lecture5 Game theory II- Tree Game.pdf`, pp. 3–17 (examples 3–4 on pp. 12–15) | Game trees, backward induction, SPNE, information, zero-sum | Complete contingent plans and separately defined zero-sum search (M6). |
| `AIE314 Lab 05 Backward Induction, Minimax and Alpha-Beta Pruning.pdf`, pp. 1–27 | Backward induction, minimax, alpha-beta and trace, practice 1–2 and variants, move-order sensitivity, random-tree experiment, tic-tac-toe | Reproduce root A/value 5, 8 minimax leaves and 5 alpha-beta leaves (pruned 9, 7, 4) in left-to-right order, Practice 2 (value 7, pruned 6, 3, 5), reversed-order counts, the 1000-random-tree average (~45 of 81 leaves) and tic-tac-toe node counts (M6). The handout also references Lecture 6; no independent Lecture 6 file was verified. |
| `last year mid Ai Based.pdf` (scanned, no answer key) | True/false and 20 MCQs on RL/DQN/game theory; warehouse Q-learning; backward-induction tree | Warehouse environment and tree as fixtures; MCQ 7 computes to 5.7 (none of its options) (M3, M6). |
| VAE assignment notebook | Related assignment (ConvVAE, FashionMNIST, beta 1 and 4) | Verify exact requirements before optional motion VAE (M9). |

Lab 1's task is on p. 26 of Lecture 1. No separate lab 2, lab 4 or independent later lecture handouts were located; obtain them for full-course verification rather than inventing their requirements. GAN, diffusion, LLM, RAG and tool use were included in the referenced conversation; they are optional extensions and are not attributed to lectures 1–5 by the evidence above.

### 2.1 Review findings and source discrepancies

- **Added to this plan:** Lecture 1 agents and PEAS code; an n×m zero-sum solver (rock–paper–scissors is 3×3); the course's own games (corridor, price, prisoner's dilemma, Netflix/Spotify, cyber attack/defence, data-centre coalition); independent Q-learning on matrix games; a Nash-vs-SPNE check via extensive→normal form; the lab ε schedule (0.90, ×0.988, floor 0.02) and the controlled ε/α/γ sweeps; midterm fixtures; tic-tac-toe and random-tree experiments.
- **Corrected:** Lab 05 spans 27 pages, not 20; Lecture 5 examples 3–4 were uncited.
- **Source errors found (do not copy into results):** the Game Theory Lab 3 key heads the cyber game value "+1/3" but its body and an independent computation give **1.5**; it prints player A's Shapley share as 30% (it is **33.3%**); Lecture 2's converged Q table is normalised (100/80/64/51) with no stated α/γ (reproduced here by value iteration at γ = 0.8, absorbing goal, rescaled to 100); midterm MCQ 7 has no matching option (**5.7**); Lecture 3's grid picture draws a path through a wall.
- **Unverified handout claim:** Lab 05 Practice 1 is described as having a Nash-but-not-SPNE profile (Top/Down at Z, Left/Left → (2,3)). With the printed payoffs, P1 gains by deviating to (Bottom, Up at Z), so full normal-form enumeration finds exactly one pure Nash equilibrium, the SPNE. Verify against the handout before citing it; market entry is the confirmed NE-vs-SPNE example.
- **Tooling:** pytest, scipy, matplotlib and pandas are not installed; Phase A uses `unittest`, numpy, torch and PyYAML only. `training/` and `analysis/` had no `__init__.py`; package files were added so `python -m training.tactics.train` works. Replay-buffer checkpoints are ~37 MB each and are git-ignored.

### Agent model and PEAS

- **Performance:** goals, wins/draws/losses, pass completion, ball reach, falls and violations. Training reward is a proxy and must be reported separately.
- **Environment:** pitch, ball, players, rules, clock and Unity physics. Dynamic, sequential, multi-agent and continuous. A policy with limited observations may face partial observability. Opponents, initial-state variation and sampling introduce uncertainty; physics need not be inherently random.
- **Actuators:** player commands and body controls. The documented capsule uses four continuous actions; the humanoid uses 42 motor actions. These are distinct interfaces.
- **Sensors:** relative player, ball and motion data, plus other entities and match state if provided. `docs/OBSERVATIONS_AND_ACTIONS.md` documents 31 capsule observations; do not assume that is the humanoid vector.
- A rule responding to a nearby ball illustrates reflex behavior; history enables model-based behavior; a declared target is goal-based; action scores permit utility-based choices; learned PPO/Q/DQN illustrate learning. Describe the actual implemented controller rather than assigning it a label by analogy alone.

## 3. Target architecture

```text
Unity physics, match rules, event tracking
  -> versioned team-relative state + legal action mask
  -> tactical policy: scripted | Q table | DQN | game analysis/search
  -> validated action executor -> IFootballPlayer commands
  -> existing humanoid walk/kick PPO or compatible capsule body
  -> versioned transitions and metrics -> Python training / analysis
```

The existing `ScriptedFootballBrain.Think(...)` issues commands directly. Extract a side-effect-free decision boundary incrementally and retain the original fallback until parity is tested. Only one controller may command a player at a time. Tactical changes must not silently change PPO observation dimensions, action shape or existing ONNX inputs.

### Phase A (offline Python) and Phase B (Unity)

- **Phase A — implemented:** discretiser, masks, toy 2v2 option-level simulation (`toy_env.py`, mirrors pitch/goal/clock/restart constants of the Unity project), scripted decision port, tabular Q, DQN, self-play pool, game-theory and search modules, evaluation league, tests and report. No Unity or ML-Agents process is required.
- **Phase B — partly implemented:** the C# tactical layer, table-policy deployment with scripted fallback, fixture parity and Play Mode tests are done (see `docs/COURSE_CONCEPTS.md`); online training, Unity DQN inference and the humanoid/shooting gates are not. Original scope: the side-effect-free tactical interface in C# (M2), a versioned side channel or standalone adapter for online Python–Unity training, Unity-side table/network inference with fixture parity (≤1e-4), M0/M1 reruns (tests, approach and shooting gates, humanoid baselines), and humanoid evaluation of any tactical policy. The Phase A model package (`model_meta.json`, `q_policy.json`, `dqn_policy.pt`, fixture export) is designed to be loaded there. Retain the team-id 0 guidance from `docs/CURRICULUM.md` until multi-policy export is verified.

### Proposed paths

```text
UnityProject/Assets/Scripts/Tactics/
  TacticalState.cs, TacticalStateBuilder.cs   # state, schema, masks
  TacticalAction.cs, ITacticalPolicy.cs       # discrete actions and policy
  ScriptedPolicyAdapter.cs, TacticalExecutor.cs
  QTablePolicy.cs, DqnPolicy.cs, TacticalEpisodeRecorder.cs
UnityProject/Assets/Tests/PlayMode/Tactics/   # Unity integration tests
training/tactics/
  env_adapter.py, state.py, q_learning.py, replay.py, dqn.py, train.py, evaluate.py
analysis/tactics/
  payoff_matrix.py, equilibria.py, coalition.py, game_tree.py, report.py
config/tactics/                               # Q, DQN, evaluation, self-play YAMLs
experiments/tactics/<run_id>/                 # manifest, config, metrics, checkpoints
```

All paths above are proposed. Offline game analysis can begin before Unity integration. Choose and implement a versioned ML-Agents side channel or compatible standalone environment for interactive Python–Unity training; recorded data alone does not provide online interaction. Python is not embedded in Unity. Deploy using a Unity-readable table or verified compatible inference adapter; exporting ONNX alone does not show compatibility with the existing ML-Agents model interface.

### Proposed tactical contract v1

- **Clock:** decide no faster than every 0.2 s; an option ends on success, invalidation, episode end or at a maximum 2 s. Never interrupt a busy kick. Log actual duration `k` and accumulated reward.
- **State:** `{schema_version, episode_id, tick, team_id, player_id, side, ball_pos_rel, ball_vel_rel, self_pos_rel, self_vel_rel, teammate_pos_rel, opponents_pos_rel[2], goal_rel, possession, time_remaining, score_diff, busy, down, legal_mask}`. Use bounded, normalized team-relative coordinates, explicit absent-entity masks, no NaN/Infinity and a shared attacking frame. Version any history or feature change. Provide only information available at execution.
- **Actions:** `SHOOT`, `PASS_TO_TEAMMATE`, `DRIBBLE_FORWARD`, `SUPPORT`, `DEFEND`, `HOLD`. Kicks require a reachable slow ball, a legal target, `CanKick` and no restart restriction. Contact/success is an outcome. Deterministic support and defense targets are specified and tested. Dribble is initially approach/carry, not ball teleportation. HOLD is always legal when controllable; busy/down players retain safe behavior.
- **Design API:** `TacticalDecision Choose(TacticalState s, IReadOnlyList<TacticalAction> valid)`; `ExecutionResult Execute(TacticalDecision d, IFootballPlayer p, TacticalState s)`; `Reset(episodeId)`. Revalidate actions and return `illegal`, `interrupted` or `timeout`; never silently credit a different fallback action.
- **Transition:** `(s, mask, a, R, s_next, next_mask, terminated, truncated, k, info)`. Include episode, side, seeds, reason and execution result. For per-tick discount, `R = sum_{j=0}^{k-1} gamma^j r_{t+j}`; bootstrap with `gamma^k`, zero only at true termination. A time limit bootstraps only if a valid final observation is preserved.
- **Model package:** weights/table, feature order, normalization, actions, mask rules, schema, build and hashes. On version mismatch, invalid output or timeout use the scripted fallback. Compare Python and Unity outputs on fixed fixtures before claiming successful deployment.

## 4. Mathematical specifications

### MDP, rewards and PPO

A single-agent abstraction is `M=(S,A,P,R,gamma)` with return `G_t=sum_{k>=0} gamma^k r_{t+k}`. Limited observations lead to a POMDP; joint actions and separate rewards make team football a partially observable Markov game. Other learning agents make each learner's environment non-stationary.

Proposed team reward: `+1 goal_for -1 goal_against +0.05 completed_pass -0.05 turnover`; add progress shaping only as a separately logged experiment. Define events and prevent duplicate credit. Compare task outcomes as well as training returns. Policy-invariant potential shaping has `F=gamma*Phi(s')-Phi(s)` under the relevant assumptions and consistent terminal potentials. `docs/CURRICULUM.md` describes the project's `shaping_gamma=1` workaround for idle reward; do not claim that this automatically preserves the original discounted objective.

Existing PPO uses actor, critic, GAE and clipping: `delta_t=r_t+gamma*V(s_{t+1})-V(s_t)`, `A_t=delta_t+gamma*lambda*A_{t+1}`, and `L_clip=E[min(ratio*A,clip(ratio,1-eps,1+eps)*A)]`, where `ratio=pi_new(a|s)/pi_old(a|s)`. Bootstrap on time-limit truncation if the final state is available. `docs/PPO_TRAINER.md` explains the actual joint/per-dimension ratio modes. PPO remains responsible for continuous motor skills.

### Bellman, Q-learning and exploration

`Q*(s,a)=E[r+gamma*max_{a' in A(s')}Q*(s',a')]`. Tabular update: `Q <- Q+alpha*(target-Q)`, with target `r` at true termination, otherwise `r+gamma*max_valid Q(s',a')`. For options use `R+gamma^k*max_valid Q(s',a')` from section 3. A nonterminal state must have a valid action such as HOLD.

Proposed discretization: ball zone `{defensive,middle,attacking}`, possession `{self,team,opponent,free}`, teammate open `{yes,no}`, pressure `{low,high}`, shot lane `{open,blocked}`: at most 96 bins and six actions. Store bin boundaries, masks and visit counts. Greedy selects an argmax over valid actions with seeded tie-breaking. Epsilon-greedy samples a uniformly random valid action with probability epsilon, otherwise greedy. For a unique best action and `n` legal actions, `P(best)=1-epsilon+epsilon/n`; ties alter this expression. Starting settings: `epsilon=max(0.02,1.0*0.995^episode)`, `alpha=0.1`, `gamma=0.99`; tune on validation only. Replicate the lab's controlled epsilon `{0,0.1,0.4}`, alpha `{0.05,0.3,0.9}` and gamma `{0.2,0.6,0.95}` comparisons. Evaluate with epsilon zero and disclosed tie handling. The lab's decay is `eps_t = max(0.02, 0.90 * 0.988^t)` (reaches the floor at t = 316). Independent Q-learning (each player treats the other as environment) has no guarantee of reaching a Nash equilibrium (Lecture 4 p. 26); measured behaviour on the course games is in `docs/COURSE_CONCEPTS.md`.

### DQN

Use `Q_theta(x)` with one output per discrete tactical action. Mask invalid actions for selection and next-state maximization. Proposed starting configuration: MLP 2×128 ReLU, Adam `3e-4`, replay capacity 100,000 transitions, warm-up 2,000, batch 64, target-network hard copy every 1,000 optimizer updates, gamma 0.99 per base tick, Huber loss and gradient norm limit 10. Record exact update-to-environment-step ratio. Save both networks, optimizer, replay state/RNG, epsilon, normalizer and counters for resumption.

For `(s,a,R,s',terminated,k)`, use `y=R+(1-terminated)*gamma^k*max_valid Q_target(s',a')`; stop gradient through `y` and minimize mean `Huber(Q_online(s,a)-y)`. Truncations bootstrap when a valid final observation exists. Double DQN is an optional ablation. Compare Q table, DQN, random and scripted using the same state, masks, executor, scenarios and environment-step budgets. High training reward alone is not a win.

### Normal-form games and coalitions

In a declared attacker/defender scenario, attacker chooses `{shoot,pass}` and defender `{block,intercept}` simultaneously. Estimate each payoff cell with matched held-out starts and record sample count, mean, variability and uncertainty. Keep separate `U_A,U_B` matrices for general-sum games; use `U_B=-U_A` only for a defined zero-sum utility. A pure Nash profile consists of mutual best responses, including ties. A mixed profile is `delta`-Nash when no player gains more than `delta` by unilateral deviation; report delta and sampling uncertainty. For the illustrative zero-sum matrix `[[1,-1],[-1,1]]`, each player's equilibrium mix is `(0.5,0.5)` and value is 0. General n×m zero-sum games are solved by support enumeration (no scipy dependency); the 2×2 indifference formula applies to general-sum fully mixed profiles and returns none for degenerate games. Course checks: robot corridor mixes Go with probability 2/7; cyber game attacker plays DB with probability 5/12, defender 1/2, value 1.5; rock–paper–scissors mixes 1/3 each. A result for a small abstraction is not a Nash equilibrium of the complete match.

For cooperative lab coverage, define `v(S)` as a specifically measured team's utility with coalition `S` and a documented replacement baseline. For `v(empty)=0`, compute `phi_i=sum_{S subset N\\{i}} |S|!(n-|S|-1)!/n! * [v(S union {i})-v(S)]`. Verify efficiency `sum_i phi_i=v(N)` and core inequalities `sum_{i in S} phi_i>=v(S)`. Shapley values are not necessarily in the core. This is an offline analysis, not a claim teammates make binding agreements.

### Sequential games and search

For general finite perfect-information games, backward induction propagates **payoff vectors**: at a node of player `i`, choose the child maximizing `u_i` and record choices even in off-path subgames. Nash equilibria are enumerated from the normal form of the tree (every strategy specifies a move at every node the player owns) and subgame perfection is checked node by node, so a non-credible threat such as (Stay Out, Fight) in the market-entry game is identified as Nash but not SPNE. The full contingent plan can be interpreted as SPNE under the model assumptions and stated tie-breaking. Perfect information concerns known previous moves; complete information concerns knowledge of the game/payoffs.

Separately, for deterministic, alternating, two-player zero-sum abstractions use `V(s)=max_a V(T(s,a))` at MAX, `min_a V(T(s,a))` at MIN, and `h(s)` at the horizon. Alpha-beta updates alpha at MAX, beta at MIN and prunes when `alpha>=beta`. Its root value matches minimax on the same tree; pruning counts depend on move order. Real Unity physics is simultaneous and continuous, so version the approximate state, transition, action legality, horizon and heuristic. Search a pure model or recorded tree, never mutate live physics; set a runtime budget and fallback.

## 5. Milestones, dependencies and acceptance

At each gate save: commit or dirty snapshot, exact build/versions, scene and model hashes, config, seeds, commands, test results, metrics, known limitations and a go/no-go decision. Fix thresholds before final test inspection. M0–M4 build foundations; M5–M6 can proceed offline after M0; M7 depends on M1–M4; M8 integrates completed work; M9 is optional.

### M0 — Freeze evidence and reproducibility

1. Inventory Git status, LFS, Python and Unity version (`ProjectSettings/ProjectVersion.txt`), assigned scene models, hashes and differences from handoff. Do not overwrite user work.
2. Run the existing `FootballArena.Tests` Play Mode assembly; record editor, counts, failures and logs. Smoke-test a capsule drill and a humanoid match if model assets load.
3. Check actual observation/action dimensions and termination/truncation semantics against the source. Record all missing assets and irreproducible claims.

**Gate:** baseline can be reopened or its blockers are recorded; tests and provenance are recorded; existing work is preserved. An unsuccessful baseline blocks comparable claims, but not offline exercises.

### M1 — Restore skill baselines

Rerun current approach and shooting using `docs/CURRICULUM.md` and verified exported models. The existing approach gate is >=80% within 10 s; shooting gate is >=60% goals within 15 s. Use >=200 held-out episodes per trained seed and aim for three independent training seeds; record 30 s approach success separately. Diagnose shooting with kick attempts, contacts, direction and goals, then retrain from a compatible approach checkpoint. Do not present training scores as held-out results.

Evaluate humanoid performance separately: kick touch, pass attempts/completions, shots, falls/player-minute, resets, collision settings and goals. Check event definitions and the existing last-touch possession proxy; select proposed humanoid targets after measuring baseline.

**Gate:** results include model hashes, seeds, counts and intervals; do not claim a drill passed until its threshold is met on current code. Unmet humanoid or shooting performance remains open while offline modules proceed.

### M2 — Tactical interface and scripted baseline

Implement section 3 on top of `IFootballPlayer`, `ScriptedFootballBrain` and `HumanoidMatch`, retaining fallback. Include a lightweight capsule harness where useful. Test side mirroring, absent players, masks, busy/down states, revalidation, duplicate event credit, kickoff/goal/restart resets, controller exclusivity and scripted adapter parity. Document PEAS and agent taxonomy.

**Gate:** fixed fixtures and Play Mode tests pass; one authority per player; no illegal kick/restart violations in 100 test episodes; fallback works; one full 2v2 match produces complete transitions. These are proposed engineering thresholds.

### M3 — Tabular Q and labs

First implement a deterministic toy football environment and the discretizer, masks, Q updates, epsilon-greedy, serialization and metrics. Reproduce the lab's `Q_old=8, r=5, max_next=30, alpha=0.5, gamma=0.9`: nonterminal new Q is 20 and terminal new Q is 6.5. Further fixtures: 78, 36, 27, 14.5, 19.6 and 5.7 worked updates; Lab 3 Problems 1 and 2 six-step traces and final matrices; the Lecture 2 room table and route 2→3→1→5; the warehouse paths (each worth 64 from room 0); safe-versus-long switching at γ = √0.3; and the ε-greedy probabilities 0.80/0.10/0.10 and 0.85/0.05. Run controlled sweeps versus random and scripted comparators. Connect to Unity using the option-aware transition target.

**Gate:** hand calculations, valid masks, terminal/truncation, ties, exploration and save/reload tests pass. Three independent seeds improve toy held-out task success over random. Unity integration completes 200 evaluation episodes per training seed without illegal actions or missing transition endings; report effects rather than unsupported superiority claims.

### M4 — Tactical DQN

Implement section 4 DQN, replay fixtures, checkpoint/resume and versioned Unity inference adapter. Smoke-test before running three training seeds. Compare against Q, random and scripted on matched scenarios, actions, motor models, steps and evaluation budgets. Freeze the final-evaluation manifest beforehand.

**Gate:** TD target and termination tests pass, model resume is documented, Python/Unity fixed-fixture outputs agree to `1e-4` absolute/relative tolerance where supported and masks match. Candidate promotion requires zero observed invalid actions in >=200 held-out episodes per seed and a prespecified positive paired improvement in the primary metric against scripted, with 95% CI excluding zero. Otherwise report DQN as an educational experiment; a scripted policy may legitimately win.

### M5 — Game theory and coalitions

Build general-sum matrix representation, best responses with ties, pure equilibria, a 2×2 zero-sum mixed solver including degenerate/boundary cases, and unilateral-deviation verification. Estimate scenario payoffs from frozen rollouts. Add coordination, prisoner's-dilemma, matching-pennies, rock–paper–scissors (3×3), price, corridor, Netflix/Spotify and cyber-game fixtures, plus the data-centre coalition exercise (Shapley 30,000/35,000/25,000, efficient, in the core) and a case where Shapley is not in the core. Provide an offline report; runtime policy use is optional.

**Gate:** known fixtures, tie cases and deviations are correct; probabilities sum to one; exact-fixture exploitability meets declared numerical tolerance. Empirical cells show counts and uncertainty. Label all assumptions and never claim full-match equilibrium from the abstract matrix.

### M6 — Backward induction and minimax

Implement proposed `analysis/tactics/game_tree.py`, separating general-payoff backward induction from zero-sum minimax/alpha-beta. Record full plans, principal variation, node/leaf counts, depth limit and deterministic ties. Build a documented pure football abstraction and compare with greedy decisions. A Unity bridge is optional.

**Gate:** lab tree gives root A, value 5; minimax visits 8 leaves and left-to-right alpha-beta visits 5, pruning 3. Random finite trees agree on root value, not necessarily intermediate bounds or pruning counts. Also check Practice 2 (value 7, 5 leaves, pruned 6, 3, 5), reversed-order leaf counts (6 and 8), the market-entry NE-versus-SPNE case, and tic-tac-toe (best move index 6; empty-board node counts 549,945 versus 30,709). General-payoff fixtures return complete plans including off-path moves. If integrated, propose <=20 ms per decision on the target machine with safe timeout fallback.

### M7 — Cooperation, MARL and self-play

1. Add passing/receiving and positioning drills with explicit teammate event definitions. Hold motor policies fixed for tactical comparisons.
2. Train a shared team policy against fixed scripted opponents first. Add a versioned opponent pool with current, older and scripted frozen checkpoints; use a declared snapshot cadence and sampling mixture. Keep held-out opponents out of training and tuning.
3. Randomize sides and starts. If centralized training uses extra information, identify precisely what remains available at execution. Log team and individual rewards separately. Claim MARL only when actual learning through multi-agent interaction is demonstrated.
4. Before changing team IDs, investigate the documented ML-Agents 1.1.0 multi-policy export hazard in `docs/CURRICULUM.md`; verify intended model weights and output for each side. Separate IDs alone do not guarantee correct export; retain the existing team-id 0 guidance until a verified replacement exists.

**Gate:** three independent training seeds, fixed evaluation league with scripted, old/frozen and unseen opponents, >=100 paired matches per seed for each key matchup, side swaps and recorded ties. Report outcomes, goal difference, pass completion, falls and per-seed results. Promote only for a prespecified positive paired primary-metric improvement over scripted with 95% CI excluding zero, no supported collapse versus held-out opponents, and no increased violations. A rising self-play reward or win rate alone is insufficient.

### M8 — Integration and academic delivery

Provide a reproducible build, actual available controller selector and labels, basic metrics, course mapping, and demonstration clips. Show a worked Q update, a payoff/best-response example, a game-tree trace, training curves and limitations. Include run manifests and commands actually tested on the machine.

**Gate:** clean launch, one full match without manual repair, accurate labels and repeatable core tests. Report failed or unmet targets. Offline teaching demos may demonstrate course concepts, but distinguish them from features running in the match.

### M9 — Optional generative models and LLM coach

**Data prerequisites:** verify clip license/consent, skeleton/retargeting, coordinate conventions, sample rates, split by source clip or subject, and near-duplicate leakage. Record provenance and hashes; use authorized clips only.

- **VAE / autoencoder:** proposed `training/generative/motion_vae.py`, `config/generative/vae.yaml`. Model `q_phi(z|x)=N(mu,diag(sigma²))` and decoder `p_theta(x|z)`; minimize reconstruction loss plus `beta*KL(q_phi(z|x)||N(0,I))`. Evaluate held-out reconstruction, joint limits, foot sliding, stability and diversity against existing reference clips. Visual realism is not established by loss alone.
- **GAN:** proposed `training/generative/motion_gan.py`; compare generated and reference motion on the same held-out split, diversity, physical feasibility and memorization. Monitor mode collapse.
- **Diffusion:** proposed `training/generative/motion_diffusion.py`; learn conditional denoising of motion windows under a fixed compute budget. Evaluate contact preservation, kinematics, downstream success and latency versus clips and VAE. Generated motion does not itself create a trained motor policy.
- **LLM/RAG coach:** proposed `coach/retrieve.py`, `coach/tools.py`, `coach/answer.py`, `coach/evaluate.py`. Index versioned project rules and run reports with document IDs; retrieve excerpts and cite them in each answer. Separate measured statistics from interpretation and abstain on unavailable data. Read-only tools such as `get_match_summary(run_id)` and `compare_runs(ids)` return validated structured data. Direct match changes or training actions require explicit authorization. Define retention and redact sensitive data before external model calls.

**Extension gate:** schedule each only when core priorities have resources. Use frozen held-out data, meaningful baselines, reproducible seeds, compute/latency budget, qualitative review and failure examples. For RAG, evaluate source-supported citations, retrieval recall, answerability and abstention on >=30 held-out questions; report unsupported-answer rate. These are proposed targets, not achieved results.

## 6. Evaluation and reproducibility

- **Separate causes of variation:** independently train seeds 1/2/3; reserve non-overlapping scenario seeds for train, tuning and final test; keep unseen opponents. The independently trained model is the unit of training variability. Thousands of episodes from one model do not equal many training seeds.
- **Pair comparisons:** use matched starts/opponents, side swaps and a frozen final manifest. Report per-training-seed effects. Use a paired match-level bootstrap clustered by trained seed where appropriate, while acknowledging that three seed clusters produce unstable intervals; publish raw per-seed values. For binary success give Wilson 95% intervals per model with episode counts. Define primary metric and thresholds before final tests.
- **Outcome metrics:** success within the time limit, goals/match, W/D/L, goal difference, completed/attempted passes, on-target/attempted shots, kick contacts/attempts, turnovers, falls/player-minute, rule violations, environment steps, wall time and inference latency. State denominators: one completed pass in six attempts is highly uncertain.
- **Controls/ablations:** random valid actions, scripted baseline, Q table and DQN; same physics, available information, motor models, executor and compute budgets. Compare shaping/no shaping and pool/no pool separately. Do not confuse simulation performance with general football intelligence.
- **Artifact manifest:** `{run_id, git_commit, dirty_diff_or_hash, unity_version, python_versions, hardware, scene, model_paths_and_sha256, config_hash, observation_schema, action_schema, trainer, train_seed, scenario_seed_ranges, opponent_versions, time_step, evaluation_policy_mode, checkpoint, timestamps, metric_definitions}`. Save config, JSON results, logs, curves, optional video and a concise decision report. Record location and hash for large checkpoints rather than assuming Git tracks them.
- **Existing PPO command:** `.venv\Scripts\python.exe training\ppo_trainer.py config\stage1_approach.yaml --run-id own_stage1 --seed 1`; open `Training.unity` and press Play as documented in `docs/PPO_TRAINER.md`. Verify environment first.
- **Illustrative commands after proposed modules exist:** `.venv\Scripts\python.exe -m training.tactics.train --config config/tactics/q_learning.yaml --seed 1 --run-id q_seed1` and `.venv\Scripts\python.exe -m training.tactics.evaluate --run experiments/tactics/q_seed1 --config config/tactics/evaluation.yaml`. These modules, configs and flags are design targets, not currently verified commands.

## 7. Final acceptance checklist

`[x]` done in Phase A with evidence in `docs/COURSE_CONCEPTS.md`; `[~]` partly done (toy environment only); `[ ]` not started. Unity audit, PPO reruns, deployment, the delivery build and optional M9 remain open.

- [~] Audit current implementation, preserve untracked work and link each status to evidence. *(Play Mode suite 247/247, Python 154, humanoid baselines and A/Bs recorded in `docs/MOTOR_SKILLS.md`; model hashes and a dirty-tree snapshot were not archived.)*
- [x] Document PEAS, environment assumptions, agents and observation/action schema. *(Phase A: `agents.py`, `state.py`; Unity vectors still to be reconciled.)*
- [~] Re-evaluate PPO approach and shooting on current code; record unmet gates. *(Approach re-measured: 80.2% within 10 s, barely over the 80% gate; shooting not retrained. The owner then asked for the capsule models to be deleted, so the capsule stages are closed, not passed.)*
- [x] Test tactical state, legality masks, executor, transition semantics and fallback. *(Toy executor and Unity `TacticalBrain`: 16 Play Mode tests, Python parity fixtures, fallback and per-tick legality recheck.)*
- [x] Implement Q-learning, greedy, epsilon-greedy and reproduce lab calculations and sweeps. *(`q_learning.py`, `gridworlds.py`, `sweeps.py`; 29 tests.)*
- [x] Implement and fairly evaluate DQN, including verified inference fixtures. *(Implemented, resumable, evaluated on the toy env; Unity `DqnPolicy` reproduces features, Q values and actions to 1e-4 on 300 fixtures; in the real match, on the final controller, it plays worse than the scripted brain (-1.00 [-1.53, -0.50] goal difference per match against the brain's own seat, 72 matches per arm; -0.69 [-1.14, -0.28] after 16 more real-match learning iterations on the final controller; the delivered network, learned and played under the re-deciding layer, is -0.42 [-0.74, -0.12] over 144 matches per arm; an earlier 24-match run on an older controller read -0.12 [-0.54, +0.21], which was too small a sample). Its toy promotion rule failed against a held-out opponent.)*
- [x] Demonstrate general-/zero-sum payoffs, best response, Nash, mixed strategies, coalition, Shapley and core with caveats.
- [x] Test backward induction/SPNE and minimax/alpha-beta on the supplied examples. *(One handout claim could not be reproduced; see §2.1.)*
- [~] Evaluate cooperation and self-play against frozen and unseen opponents across training seeds. *(Toy env, 3 seeds: self-play with a pool underperformed scripted. A Unity-calibrated profile, a role bit and a scripted warm start did not make a tabular policy beat the brain; a simulator-discovered style ("cautious") won +0.4 in simulation and lost -0.42 [-0.83, -0.04] in the real match.)*
- [~] Deliver reproducible build, manifests, tests, demo and course mapping with honest status labels. *(Tests, manifests, run scripts and the course mapping exist and are honest; no packaged build or demo clips. Humanoid match against the old acceptance rule (60 matches, 3 runs, final setup): goals 5.42, touch 96.9%, falls 0.474 per player-minute and no stalls pass; kick score 0.576 (gate 0.6) is just short, one of the three runs passes every gate. See `docs/MOTOR_SKILLS.md`.)*
- [ ] For each optional VAE/GAN/diffusion/LLM/RAG feature, provide its own data and evaluation evidence or mark it as future work. *(Not done by this work; another session's untracked `training/generative/`, `coach/` folders are not reviewed or committed here. Treat as future work.)*

## 8. Project references

- Existing documentation: `HANDOFF.md`, `docs/CURRICULUM.md`, `docs/OBSERVATIONS_AND_ACTIONS.md`, `docs/PPO_TRAINER.md`, `docs/MOTOR_SKILLS.md`, `docs/RULES.md`.
- Existing Unity: `UnityProject/Assets/Scripts/SoccerAgent.cs`, `PlayerActuator.cs`, `MatchManager.cs`, `BallContactTracker.cs`, `ScriptedFootballBrain.cs`, `FootballPlayerCommands.cs`, `Motor/HumanoidPlayer.cs`, `Motor/HumanoidMatch.cs`, `UnityProject/Assets/Editor/DrillEvaluation.cs`.
- Existing training/evidence: `training/ppo_trainer.py`, `analysis/export_checkpoint.py`, `config/stage1_approach.yaml`, `config/stage2_shoot.yaml`, `experiments/stage1_approach/stage1_approach_v4_seed1_eval.json`, `experiments/humanoid_match/boards_pass_seed7_eval.json`.
- The previous AI Lecture Properties conversation supplies scope, not proof of current behavior. Dated local source and saved artifacts take precedence. Course sources are listed in section 2.
