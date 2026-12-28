# Course concepts → Python implementation

Traceability for AIE314 *AI Based Programming* (lectures 1–5, Lab 1, Lab 3 ×2, Lab 05, midterm).
Sources: the AIE314 lecture and lab PDFs (not included). Page numbers are PDF page positions.
Every row names the code and the test that pins it to the course's own numbers. Run all tests with:

```
.venv\Scripts\python.exe -m unittest discover -s tests -t . 
```

Scope: this is **Phase A** — offline Python on a *toy* 2v2 simulation plus pure course examples. The Unity humanoid
match is not touched (Phase B in `AI_Football_Arena_Master_Implementation_Plan.md`).

## Lecture 1 — Intelligent agents (`training/tactics/agents.py`, `search.py`)

| Concept (page) | Python | Test | Football use |
|---|---|---|---|
| Agent = perception + decision + action (p7–9) | `ToyFootball.build_state` → policy `choose` → `begin_option` | `test_toy_env.EpisodeInvariants` | the tactical loop |
| PEAS (p12, p30) | `agents.PEAS`, `SHUTTLE_PEAS`, `FOOTBALL_PEAS` | `test_lecture1_agents.PEASTests` | football PEAS table |
| Simple reflex (p14) | `reflex_agent`, `ReflexAgent` | `ReflexAndRules` | rule on a nearby ball (scripted avoidance) |
| Model-based (p15) | `ModelBasedAgent` (remembers visited cells) | `test_model_based_agent_remembers_visited_cells` | history-aware roles (not in scripted brain) |
| Goal-based: state space, goal test, successors, BFS/A* (p16) | `GoalBasedAgent`, `search.bfs/dfs/a_star` | `test_bfs_and_astar_find_the_8_step_path` | pass-lane / path planning example |
| Utility-based, `U = Σ wₖ·scoreₖ` (p17, p31) | `UtilityAgent`, `ROUTES` | `UtilityAgentTests` (68 / 75.9 / 77.05; 67 / 77.4 / 76.9) | action scoring |
| Learning agent: performance element, critic, learning element, problem generator (p18) | `LearningAgent` | `LearningAgentTests` | `QTablePolicy`, `DQNPolicy` |
| Study-agent rule list (p23) | `study_agent` | `test_study_agent` | — |
| Lab 1: percept dict, rules, 10-step log (p26) | `simulate`, `PARKING_RULES`, `parking_percepts` | `test_lab1_ten_step_log` | — |

## Lectures 2–3 and Lab 3 (Bellman, Q-learning, exploration, DQN)

| Concept (page) | Python | Test | Notes |
|---|---|---|---|
| MDP `(S,A,P,R,γ)`, Markov property (L2 p8–9) | `gridworlds.RoomEnv` (deterministic `P`) | `RoomsAndWarehouse` | |
| Reward matrix and room graph (L2 p7, p15) | `gridworlds.LECTURE2_R`, `lecture2_rooms` | `test_lecture2_*` | goal 5, start 2 |
| Q-update `Q += α(r + γ·maxQ' − Q)` (L2 p12) | `q_learning.td_update`, `QTable.update` | `WorkedUpdates`: 78, 36, 27, 14.5, 19.6, 20 | option form `R + γᵏ·max` |
| Terminal update ignores the future (Lab 3 p4) | `td_update(..., terminated=True)` | `test_terminal_update_ignores_future` (6.5) | truncation bootstraps |
| Converged table 100/80/64/51, route 2→3→1→5 (L2 p22) | `gridworlds.lecture2_reference_table`, `greedy_route` | `test_lecture2_reference_table_reproduced`, `…finds_route_2_3_1_5` | γ = 0.8 absorbing goal, rescaled |
| α = 0 / 1, γ = 0 edge cases (L2 p13) | `td_update` | `test_alpha_and_gamma_edge_cases` | |
| Bellman optimality (L3 p7) | `q_learning.optimal_q` (value iteration) | `test_warehouse_optimal_paths_each_worth_64` | |
| Greedy and the greedy trap (L3 p11–12) | `greedy_action`, `gridworlds.greedy_trap` | `test_greedy_trap` | |
| ε-greedy and its probabilities 0.80/0.10, 0.85/0.05 (L3 p14–16) | `epsilon_greedy_action`, `epsilon_greedy_probs`, `exploration_roll` | `ActionSelection` (incl. masks, ties, empirical frequency) | valid-action masks |
| ε decay 0.90 × 0.988ᵗ, floor 0.02 (L3 p18, Lab 3 p6) | `epsilon_decay` | `test_decay_schedule` (0.269 at t = 100, floor at t = 316) | |
| Safe vs long route, γ switch at √0.3 (Lab 3 p7) | `gridworlds.safe_vs_long`, `long_route_value` | `test_safe_vs_long_switch` | |
| ε/α/γ sweeps `{0,.1,.4}`, `{.05,.3,.9}`, `{.2,.6,.95}` (Lab 3 p8) | `sweeps.run_sweeps` | `test_sweep_gamma_changes_learned_policy`, `experiments/tactics/sweeps.json` | greedy judging |
| Problem 1 and 2 six-step traces and final Q (Lab 3 p10–13) | `gridworlds.apply_trace`, `LAB3_P1_*`, `LAB3_P2_*` | `Lab3Traces` | |
| Midterm warehouse, MCQ 7 = 5.7 | `gridworlds.warehouse` | `test_warehouse_*`, `test_midterm_mcq7` | none of the printed options matches |
| Why DQN, `Q(s,a;θ)`, replay, target network (L3 p20–26) | `dqn.QNet`, `replay.ReplayBuffer`, `DQNAgent` | `test_dqn` (target formula, masks, ring buffer, hard sync, resume) | masked, option-aware target |

## Lecture 4 and Game Theory Lab 3 (simultaneous games, coalitions)

| Concept (page) | Python | Test | Notes |
|---|---|---|---|
| Normal form, best response, dominance (L4 p11–16) | `payoff_matrix.Game` | `PureEquilibria` | ties kept |
| Robot corridor (−10,−10)(5,0)(0,5)(1,1); NE (Go,Wait),(Wait,Go) | `robot_corridor` | `test_robot_corridor` | |
| Price game, Low dominant, NE (3,3) | `price_game` | `test_price_game_low_is_strictly_dominant` | |
| Prisoner's dilemma (years → −years) | `prisoners_dilemma` | `test_prisoners_dilemma` | |
| Netflix vs Spotify, not Pareto-optimal (Lab 3 p6–9) | `netflix_spotify`, `deviation_table`, `pareto_optimal` | `test_netflix_spotify` | |
| Rock–paper–scissors, mixed 1/3, value 0 (L4 p21–22) | `rock_paper_scissors`, `equilibria.solve_zero_sum` (n×m) | `test_rock_paper_scissors_uniform` | scipy not needed |
| Mixed NE of the corridor, 2/7 | `equilibria.mixed_2x2` | `test_robot_corridor_mixed_2_over_7` | |
| Cyber zero-sum: p = 5/12, q = 1/2, **value 1.5** (Lab 3 p10–13) | `cyber_attack_defence` | `test_cyber_game_value_and_mixes` | doc heading "+1/3" is a typo |
| δ-Nash / exploitability | `equilibria.exploitability`, `is_delta_nash` | `test_exploitability_detects_non_equilibrium` | |
| Empirical payoff cells with n, std, CI | `equilibria.estimate_cells` | `test_empirical_cells_report_counts_and_uncertainty` | for rollouts |
| Shapley, efficiency, core (Lab 3 p3–5) | `coalition.shapley_subsets/permutations`, `in_core` | `Coalitions` (30K/35K/25K; costs 70/85/55K) | doc misprints A's share |
| Shapley ≠ core (caveat) | majority game | `test_shapley_not_always_in_core` | |
| Independent Q-learning need not reach Nash (L4 p26) | `marl.independent_q_learning` | `test_marl.IndependentLearners` | PD ≥ 12/20, corridor ≥ 16/20, RPS 0/20 |

## Lecture 5 and Lab 05 (sequential games, search)

| Concept (page) | Python | Test | Notes |
|---|---|---|---|
| Backward induction on payoff vectors, full plans (L5 p6) | `game_tree.backward_induction` | `BackwardInduction` | ties keep first move |
| Examples 1–4, market entry, Practice 1 incl. (6,3) variant | `lecture5_example1/3/4`, `market_entry`, `practice1` | same | outcomes (4,2) (2,2) (1,10) (0,5) (4,2) (6,3) |
| Nash vs SPNE, non-credible threats (L5 p9) | `nash_equilibria`, `subgame_perfect_equilibria` | `NashVersusSPNE` | Practice 1 claim unverified |
| Minimax, PV, `best_move` (Lab 05 p9–11) | `minimax`, `principal_variation`, `best_move` | `Minimax` | lab tree: value 5, 8 leaves |
| Alpha-beta, prune on α ≥ β, bounds (Lab 05 p13–17) | `alphabeta` (trace, pruned, cuts) | `AlphaBeta`: 5 leaves, pruned [9,7,4]; Practice 2: [6,3,5] | |
| Move-ordering sensitivity | `reverse_all` | `test_move_order_changes_pruning_not_value` | 6 and 8 leaves |
| 1000 random trees, depth 4, branching 3 | `pruning_experiment` | `test_random_experiment_near_45_of_81` | |
| Tic-tac-toe | `tictactoe` | `test_tictactoe`: move 6; 549,945 vs 30,709 nodes | |
| Midterm Q3-B tree → (3,2) | `midterm_tree` | `test_midterm_tree` | |

## Football layer on the toy simulation (`training/tactics/`)

| Piece | File | Tested by |
|---|---|---|
| Six tactical actions, legality masks (HOLD always legal) | `actions.py` | `test_toy_env.MaskRules` |
| Versioned team-relative state (`tactics-state-v1`, 33 features), 96-bin discretiser | `state.py` | `StateSchema` |
| 2v2 option-level sim: 24×16 m, 5 m goal, 0.2 s clock, ≤2 s options, 3.5 m restart rule, reward +1/−1/±0.05, `(s,mask,a,R,s',mask',terminated,truncated,k)` | `toy_env.py` | `Kickoff`, `RewardsAndOptions`, `EpisodeInvariants` |
| Port of the scripted brain's decision rules | `scripted.py` | `test_scripted_beats_random_over_many_matches` |
| Unity bridge: `export_unity.py` (table + fixtures + tie fixtures) | `TacticalTests` (16), `tests/test_policy_ties.py` |
| Tabular Q / DQN / self-play pool / league | `q_learning.py`, `dqn.py`, `marl.py`, `league.py` | `test_dqn`, `test_marl` |
| Provenance: Wilson, paired bootstrap, clustered bootstrap, run manifest | `metrics.py` | used by every run |

## Reproduce

```
experiments\tactics\run_all.sh          # 3 seeds Q + 3 seeds DQN + final-test evaluation
.venv\Scripts\python.exe -m training.tactics.train --config config/tactics/selfplay.yaml --seed 1 --run-id sp_seed1
.venv\Scripts\python.exe -m training.tactics.league --group q --runs q_seed1 q_seed2 q_seed3
.venv\Scripts\python.exe -m training.tactics.sweeps
.venv\Scripts\python.exe -m analysis.tactics.report     # experiments/tactics/course_report.md
```

Scenario seeds: train 1,000,000+, tuning 800,000,000+, final test 900,000,000+ (never used for training or tuning).

## Results and limitations

All numbers: toy simulation, three independently trained seeds per algorithm, 200 matches per matchup per seed on the frozen
final-test seeds (900,000,000+), alternating kick-off and side, paired against the scripted policy on identical matches.
Raw values: `experiments/tactics/league_{q,dqn,selfplay}.json`; narrative tables: `experiments/tactics/course_report.md`.
The league rule below was fixed before the final-test seeds were inspected and was not changed afterwards.

| Policy (trained vs scripted unless noted) | Improvement over scripted, vs scripted opponent, per seed | Pooled (clustered 95% CI) | vs random (improvement) | vs held-out `always_shoot` (goal diff) | Promotion rule |
|---|---|---|---|---|---|
| Tabular Q (96 bins) | +0.48, +0.21, +0.08 | +0.26 [+0.03, +0.51] | −1.22 (much worse than scripted) | −1.41, +0.22, −0.38 | **pass**, narrowly |
| DQN (2×128, masked) | +1.11, +1.40, +0.66 | +1.05 [+0.68, +1.41] | −0.11 | −0.96, −0.19, −0.23 | **fail** (loses to `always_shoot`) |
| Q self-play with opponent pool | −0.53, −1.30, −0.61 | −0.81 [−1.27, −0.46] | −1.29 | −0.23, −0.18, −0.57 | **fail** |

How to read this:

- The Q-table "pass" is thin: with three trained seeds the pooled interval is unstable, two of the three seeds' own 95% intervals
  include zero, and it plays far worse than scripted against a random opponent (it over-specialised to its scripted training opponent).
- DQN is clearly stronger than scripted *against scripted*. It fails the pre-specified absolute no-collapse test because it loses to
  the held-out `always_shoot` heuristic; scripted loses to that heuristic too (about −0.3 goals), which says the toy scripted baseline
  is not strong. Relative to scripted, DQN is not significantly worse against it (−0.16 [−0.65, +0.18]).
- Self-play with the pool did **not** help: it ended below scripted in every seed. The no-pool Q run (`q_seed*`) is the ablation.
  This is reported as a negative result, not tuned until it passes.
- Zero illegal actions in every evaluated match (masks hold).
- Independent Q-learning on the matrix games (20 seeds, 4,000 steps): corridor 20/20 and coordination 20/20 settle on a pure Nash
  equilibrium; prisoner's dilemma 16/20; rock–paper–scissors and matching pennies 0/20 with the greedy action cycling, as Lecture 4 p. 26 warns.
- Lab 3 sweeps: γ = 0.2 selects the SAFE route and γ = 0.6, 0.95 the LONG route (flip at √0.3); α = 0.05 chose the optimal route in
  only 60% of 20 seeds after 300 episodes; ε = 0 still found the 8-step grid route but left Q far from Q* (mean abs error 60 vs 12 at ε = 0.4).

Limitations:

- These are results on a *toy* simulation with kinematic players and noisy kicks. They show the algorithms and the protocol work; they say
  nothing yet about the Unity humanoid match, whose saved evaluation (65/107 kick touches, 1/6 completed passes, 59 falls) is a separate,
  unsolved problem. The humanoid baselines, shooting gate (30.7% vs 60%) and Play Mode tests were **not rerun** in this pass.
- The scripted opponent is a port of `ScriptedFootballBrain`'s decision rules, not its motor behaviour.
- Phase B status. **Done:** the C# tactical layer (`UnityProject/Assets/Scripts/Tactics/`: state, legality mask, discretiser, Q-table policy,
  option-holding `TacticalBrain` with scripted fallback, hook `HumanoidMatch.UseTactics`) reproduces the Python discretiser, mask and greedy
  action exactly on 600 fixtures plus 400 tie fixtures; one tie rule everywhere (lowest legal index; seeded random ties only for
  exploration while training); 16 tactical Play Mode tests and the full suite (240/240) pass. **Not done:** online Python–Unity training
  (no side channel), Unity-side DQN inference (only the table policy is deployed; `dqn.export_fixtures` writes DQN fixtures for it), the
  Python-side humanoid evaluation harness, and the humanoid/shooting gates below.
- Unity humanoid match, *exploratory* 20-match runs at time scale 4 (not paired: `HumanoidMatchEvaluation` records no seeds, opponent ids
  or side swaps; Q played Blue only): scripted vs scripted 1.50 goals/match, kick-touch 55%, 72 drop balls, 0.56 falls per player-minute,
  1 of 11 passes; Q policy (seed 1, trained on the toy simulation) vs scripted 0.80 goals/match, kick-touch 68%, 3 of 12 passes,
  0 fallbacks and 0 illegal choices. The existing humanoid acceptance rule fails for both, and the toy-trained policy did not improve the real match.
- Practice 1's "Nash but not SPNE" claim could not be reproduced from the printed payoffs (see plan §2.1). The course PDFs were read by a
  separate reading pass (no PDF renderer is installed), so page numbers and fixtures were taken from that pass; the Lab 05 random-tree
  average reproduces the lab's 45.211 exactly, and tic-tac-toe reproduces its 549,945 / 30,709 node counts.

## Unity-calibrated tactics (2026-12-07): the learned policy in the real match, and why it does not beat the brain

**Observation (corrected).** An earlier version of this section said the Q policy "scored 0.58 goals per match against 1.00 for scripted" and was "passive (Hold 74%)".
Both statements were misleading: 0.58 was the *total* goals of both teams, and 74% was the share of *decisions* (a Hold is one 0.2 s tick; a kick or a walk to a point lasts
seconds). Measured properly (the learned policy plays Blue/white against the scripted team; goal difference of the policy's own team; 12 matches per run, two runs each,
`experiments/humanoid_match/{tactical_*,policy_*}_eval.json`, pooled over 24 matches, bootstrap 95% interval):

| Policy | Goal diff per match | 95% CI | W/D/L | Time share of actions (run 2) |
|---|---|---|---|---|
| Q table (toy-trained) | -0.38 | [-0.79, 0.00] | 4/11/9 | shoot 8%, pass 3%, dribble 8%, support 28%, defend 30%, hold 23% |
| DQN (toy-trained) | -0.12 | [-0.54, +0.21] | 5/14/5 | shoot 23%, pass 4%, dribble 28%, support 10%, defend 6%, hold 28% |
| scripted brain, same seat (1 run) | +0.17 | [-0.58, +0.83] | 5/5/2 | - |

The DQN is level with the brain within the noise; the Q table is probably somewhat worse (its two runs were +0.08 and -0.83, which also shows how little 12 matches resolve).
Both ran with 0 fallbacks and 0 illegal choices, and neither is passive in time: positioning and kicking fill most of it. The two policies are visibly different tactically
(the Q table positions: Support/Defend 58% of the time; the DQN attacks: shoot/dribble 51%). Neither beats the brain.

**Why.** The idealised toy (3.5 m/s players, every kick lands, Hold a free one-tick action) is not the real match (humanoids walk about 1.4 m/s, about
72% of kicks touch the ball, kicks are weak and inaccurate, on target about 11% of the time, a kick takes about 3.4 s).

**What was added** (`toy_env.Physics`, `UNITY_PHYSICS`, `config/tactics/q_unity*.yaml`, `tests/test_unity_profile.py`): a Unity-calibrated profile
(speed 1.4 m/s, 72% touch probability, aim noise fitted so shots on target are 13% against 11% measured and about 1 goal per 90 s, Hold = 1 s, options up to
7 s), an optional state version 2 that adds the scripted brain's role bit "I am the teammate nearest the ball" (192 bins), and an optional warm start that
seeds the table with the scripted brain's modal action per state. The default profile and state version 1 are unchanged, so earlier results stand.

**Result** (3 trained seeds each, 200 final-test matches per seed on the calibrated profile, goal difference against the scripted policy; negative = worse):

| Policy | Per seed | Mean |
|---|---|---|
| Q, calibrated, 96 bins | -0.48, -0.32, -0.51 | -0.44 |
| Q, calibrated, 192 bins (role bit) | -0.23, -0.43, -0.69 | -0.45 |
| Q, role bit + scripted warm start | -0.66, -0.57, -0.58 | -0.60 |

None beats the scripted policy in the calibrated simulation, and every seed's 95% interval is below zero. The learned tables lean defensive (Defend 40 to 82% in the calibrated world).
The likely reason is representation: the scripted brain decides from continuous geometry (pass lanes, ranges, distances) that a 96 or 192 bin table cannot
express, and in a world of weak, inaccurate kicks it wins by never letting go of the ball. Warm starting did not help: Q-learning overwrote the head start.

**Not done / what would be different.** A policy over continuous features (the DQN, which has no Unity deployment yet), a hybrid where the learned policy only
chooses a mode or the brain's parameters, or learning from real Unity match data. Until one of those beats the brain in the Unity match, the honest label is: the
tactical layer (Q table and DQN, both deployed and parity-tested) runs correctly in Unity and plays at about the brain's level, and the scripted brain remains the baseline.

### Hybrid "style" tactics (`training/tactics/styles.py`): what the simulator said, and what the real match said

Design: the scripted brain plays; a learned table picks a team **style** every 2 s (default, direct, build-up, cautious = "the second player always defends";
each is a setting of the brain's own knobs). Learned over 54 team-level situations in the calibrated simulation (3 seeds).

- The learner was not worse than the brain (paired +0.17, +0.11, +0.06 against scripted) but did not learn anything meaningful: the three seeds agree on
  the preferred style in only 2 of 54 situations (chance level), so the small edge is noise.
- Measuring each fixed style directly (400 calibrated matches each) showed the styles do differ: **cautious** beat the default brain by +0.39 (±0.08)
  against the scripted opponent, +0.09 against always-shoot (default: -0.41) and +0.46 against park-the-bus.
- **The real match disagrees.** Unity A/B, cautious team against the default brain, 12 matches per side swap
  (`experiments/humanoid_match/style_cautious_{Blue,Orange}_12_eval.json`): goal difference **-0.42** per match for the cautious team, 95% bootstrap
  interval [-0.83, -0.04] over 24 matches (4 wins, 10 draws, 10 losses). The tactic that wins in the simulator loses in the real match.
- Conclusion: tactics found in a simulator do not transfer here, because the simulator does not model what decides real matches (the
  humanoids' walk-ins, contested balls, weak kicks). The default scripted brain stays the baseline; `ScriptedFootballBrain.SetSupporterDefends` exists
  but is off. Learning tactics credibly needs data from the real match (hundreds of matches per comparison at about 80 matches per hour).

### Second calibration (2026-12-08): the simulator is fitted to the final match, the DQN wins there, and loses badly in the real match

After the kicker improved (touch 97%, shots on target 54%, about 5.4 goals per match) the simulator was refitted (`toy_env.UNITY2_PHYSICS`: aim noise 18 degrees, ball 6.3 m/s, 96% touch; the toy gives 46% on target and 2.9 goals per 90 s against the match's 54% and about 2.7).
Trained on it (`config/tactics/dqn_unity2.yaml`, `q_unity2.yaml`, 3 seeds each) and evaluated on the frozen final-test seeds (200 simulated matches per seed):

| Policy | Goal difference per match vs scripted, per seed | Mean |
|---|---|---|
| DQN (unity2 profile) | +1.25, +1.26, +1.28 (W/D/L about 150/38/9) | **+1.27** |
| Q v2 + scripted warm start | +0.15, +0.77, +0.16 | +0.36 |

In the real match (DQN seed 1, chosen before looking at results, parity-tested C# inference, 12 matches as Blue and 12 as Orange against the scripted team, `dqn2_{Blue,Orange}_12_eval.json`):
**-1.62 goals per match, 95% CI [-2.17, -1.12], 0 wins, 4 draws, 20 losses**; the scripted team in the same seat is -0.28 [-0.57, 0.00] (60 matches). It runs without fallbacks or illegal choices and plays plausibly
(94% of kicks touched, kick score 0.64, shots 24 to 29% of its time, Defend 35%), but it loses. This is the strongest sim-to-real gap so far: the simulator rewards the policy for exploiting its own port of the scripted brain, which the real brain does not allow.
Conclusion: refining a simulator does not fix this; the policy has to learn from real-match data. See the next section.

### Learning the tactical DQN from the REAL match (`training/tactics/real_data.py`, `TacticalBrain` recorder, `run_real_loop.sh`)

Since simulators kept misleading (the DQN that wins by +1.27 in the recalibrated simulator loses by -1.62 in the real match), the policy now learns from what the real match does.
**Recorder** (`TacticalBrain.Record`, `Epsilon`, `Dump`): every finished option is a transition `(s, mask, a, R, k, s', mask', terminal)` with R the team's goal difference discounted by 0.99 per 0.2 s tick; epsilon-greedy
exploration over legal actions; a goal or restart ends the open options as terminal. **Trainer** (`real_data.py`): start from the simulator network (a prior), add each batch of recorded transitions to a replay buffer, run 12,000 option-aware
TD updates (target `R + (1-d) 0.99^k max_legal Q_target(s',a')`, Huber loss, lr 1e-4), export `dqn_net.json` for `DqnPolicy`. **Loop**: each iteration 12 real matches as Blue against the scripted team
(about 7,000 transitions), then training on everything so far. 16 iterations: 105,000 transitions, about 3.3 hours.

Learning curve (DQN's goal difference per match with 10% random exploration still on): iterations 1 to 5 **-1.98**, 6 to 10 **-0.97**, 11 to 16 **-0.68**.
**Greedy evaluation of the final network, 12 matches as Blue and 12 as Orange against the scripted team** (`real16_{Blue,Orange}_12_eval.json`): Blue -0.50, Orange +0.42,
pooled **-0.04** (95% CI [-0.54, +0.42], W/D/L 9/5/10), against -1.62 [-2.17, -1.12] (0/4/20) for the simulator-trained network and -0.28 [-0.57, 0.00] for the scripted brain in the same seat.
It is level with the brain, not better. Its time spent per action: shoot 12 to 13%, pass 5 to 7% (5 of 8 passes completed as Blue), dribble 7 to 8%, support 16 to 20%, defend 12 to 14%, hold 41 to 45%;
no fallbacks and no illegal choices. Kick touch 91 to 94%, kick score 0.65 to 0.68, falls 0.58 and 0.71 per player-minute (noisy at 12 matches).


**Continued to 32 iterations (about 215,000 transitions).** The curve flattened: iterations 17 to 24 averaged -0.77 and iterations 25 to 32 stayed in the same band, with exploration on. Greedy evaluation of the 32-iteration network, 12 matches per seat
(`real32_{Blue,Orange}_12_eval.json`): Blue -0.42, Orange -0.08, pooled **-0.25** (95% CI [-0.63, +0.13], W/D/L 5/9/10). Pooled with the 16-iteration check, 48 matches: **-0.15** [-0.46, +0.17].
**Honest conclusion:** learning from the real match removed the whole simulator gap (-1.62 to about -0.15), and the network now plays legal, sensible tactics (no fallbacks, passes completed 5 of 7 as Blue),
but it only matches the scripted brain (-0.28 in the same seat). It does not beat it. The real-match reward (about 1 goal in 70 decisions) is too sparse and noisy at this data volume to find a better policy than the hand-written one.
Delivered `dqn_net.json` is the 32-iteration network. Raw `data_*.jsonl` recordings are git-ignored.

### Packaged demo
`UnityProject/Assets/Editor/BuildDemo.cs` builds the humanoid match as a Windows standalone player (161 MB, git-ignored):
`unity build <project> --target StandaloneWindows64 --execute-method FootballArena.EditorTools.BuildDemo.Build`. The build succeeds, ships the tactics files in `StreamingAssets/Tactics`, and a 40 s headless run of the player logs no exceptions.

**Demo build check (after the walk-start fix).** The standalone player was rebuilt and played a full match on its own: 7 goals alternating between the teams, FULL TIME WHITE 3 - 4 RED (13 kicks, all 13 touched the ball, 2 falls), then it quit by itself after 223 s of wall time, with no exceptions.
The wall time matches 1x speed: 180 s of match clock + about 2 s of kickoff and 2 s of goal pause for each of 7 goals + the 6 s full-time hold + about 7 s of start-up.
Nothing in the game scripts sets `Time.timeScale` and the project's time scale is 1; only the Editor evaluator (`HumanoidMatchEvaluation.Begin`, used for A/B runs at 4x) speeds a match up.
The earlier build, made before the fix, had finished a match 0 - 0 with only 6 kicks. The demo is deterministic: two runs gave the same result.

**Demo camera.** The scene now starts in the overview camera (`BroadcastCamera.overview`, C still switches to the follow camera).
At the old overview position (-21, 15, 0) the goal corners and players clipped at the screen edges (x from -0.01 to 1.01 at 16:9, -0.07 to 1.07 at 16:10, -0.18 to 1.18 at 4:3); the new position (-25, 17.5, 0) keeps the whole pitch, both goals and all players inside the frame with about a 10% margin at 16:9 and 5% at 16:10 (measured with `WorldToViewportPoint`, checked on a screenshot of the running build).

**Demo update (wide approach).** The demo was rebuilt with the wide approach on by default. A full match plays at normal speed and ends by itself after about 205 to 220 s of wall time.
A single match varies a lot (1 to 8 goals in ten launches at normal speed, mean 4.4; 4x preview mean 6.4), so one launch can look quiet; the opening now differs per launch. `HumanoidMatchDemo.exe -timescale 4` previews a match faster and `-continuous` plays match after match. See docs/MOTOR_SKILLS.md.


### DQN in the real match, on the final controller (72 matches per arm): worse than the brain (`run_dqn_ab.sh`, `ab_dqn_{brain,dqn}_*`)

The earlier real-match reading ("level with the brain", -0.12 [-0.54, +0.21], 24 matches) rested on a small sample and an older controller. Repeated on the current default (stand-still walker, wide approach), with 6 interleaved pairs of 12 matches (the same Blue seat played by the scripted brain or by the toy-trained DQN, against the scripted team; goal difference = Blue goals minus the opponent's):

| per match | brain | DQN | DQN - brain (95% bootstrap) | lower in |
|---|---|---|---|---|
| Goal difference | -0.26 | -1.26 | **-1.00** [-1.53, -0.50] | 6 of 6 pairs |
| Goals for | 3.92 | 2.78 | -1.14 [-1.96, -0.36] | 5 of 6 |
| Goals against | 4.18 | 4.04 | -0.14 [-0.61, +0.38] | 4 of 6 |
| Kicks | 169 | 132 | -37 [-48, -25] | 6 of 6 |
| Falls per player-minute | 0.397 | 0.425 | +0.028 [-0.019, +0.078] | |
| Wins / draws / losses over 72 matches | 22 / 18 / 32 | 12 / 16 / 44 | | |

So the toy-trained DQN, which wins the calibrated simulation, **loses to the scripted brain in the real match**: it scores a third fewer goals because it kicks 22% less (it spends more of its time positioning and holding), without conceding fewer. (The brain against its own copy is -0.26, the seat effect of the white side; the comparison above is within the same seat.) This is the result the plan allows for ("a scripted policy may legitimately win"), now with a sample that resolves it. The DQN stays deployed and parity-tested (`DqnPolicy`, 300 fixtures, zero invalid actions), is off by default, and the scripted brain is the default tactical layer. Fixing the gap would need training on real-match data rather than the toy.

**Retrained on the current controller (iterations 33 to 48, `run_real_loop.sh`, `real_iter_33..48_eval.json`, `run_dqn48_eval.sh`, `ab_dqn48_dqn_*`).** The network above was learned on the old walker and approach; on the current controller it had drifted from -0.42 (Blue seat, as measured when learned) to -1.26. The real-match loop was continued for 16 more iterations (12 matches each, 10% exploration, about 125,000 more transitions, replay 357,000): the goal difference with exploration on went from -1.35 (iterations 33 to 36) to -1.08 (45 to 48). Greedy evaluation of the 48-iteration network, same 6 pairs of 12 matches against the brain playing the same seat (`ab_dqn_brain_*`):

| per match | brain | DQN, old net (32 it.) | DQN, retrained (48 it.) | retrained - brain (95% bootstrap) |
|---|---|---|---|---|
| Goal difference | -0.26 | -1.26 | -0.96 | **-0.69** [-1.14, -0.28], lower in 6 of 6 |
| Goals for / against | 3.92 / 4.18 | 2.78 / 4.04 | 2.83 / 3.79 | -1.08 [-2.07, -0.15] / -0.39 [-1.08, +0.29] |
| Kicks | 169 | 132 | 137 | -32 [-49, -16] |
| Falls per player-minute | 0.397 | 0.425 | 0.493 | +0.096 [+0.058, +0.133] |
| W / D / L (72 matches) | 22 / 18 / 32 | 12 / 16 / 44 | 10 / 16 / 46 | |

Retraining on the current controller recovered about a third of the gap (-1.26 to -0.96; the old and new networks' intervals overlap, so this is a direction, not a proven gain), and the network is now the delivered one (`dqn_net.json`, fixtures regenerated, 300 parity fixtures, suite 257 of 257). It still plays worse than the brain, scores a quarter fewer goals, kicks 19% less, and its team falls more (0.49 per player-minute, a gate-level number for the DQN's own team). The shape of the real-match reward (about one goal in 70 decisions) is the limit, as before: at 16 more iterations the curve moved by 0.3 goals, so closing the rest would take several times this data and is not attempted.

**Plateau.** Sixteen more iterations (49 to 64, `run_real_loop_49_64.log`, replay about 470,000 transitions) did not move the curve: goal difference with exploration on -1.46, -1.12, -1.10, -1.23 for iterations 49 to 52, 53 to 56, 57 to 60, 61 to 64 (against -1.35, -1.35, -1.33, -1.08 for 33 to 48). The 48-iteration network, which has the greedy evaluation above, stays the delivered one (the 64-iteration export was not adopted). Real-match learning with this reward and network has reached its limit at about -0.7 to -1.0 against the brain; the scripted brain remains the tactical default.

### The tactical layer itself costs about half a goal (control: the brain's rules through the layer; distillation)

Two more arms on the same 6 pairs of 12 matches (same Blue seat, same brain blocks `ab_dqn_brain_*`), to separate "the DQN's tactics are worse" from "playing through the tactical layer is worse":

- **Control** (`ScriptedTacticalPolicy`, the C# twin of `scripted.py`; `run_scriptedlayer_eval.sh`, `ab_scriptedlayer_dqn_*`): the brain's own choice rules, evaluated every decision and executed by the tactical layer's option executor.
- **Distillation** (`training/tactics/distill.py`, `run_distill_eval.sh`, `ab_distill_dqn_*`): the network trained by cross-entropy on 489,000 real-match states labelled with the brain's choice (held-out agreement 94.9%), exported to Unity.

| per match | brain (native) | scripted rules via the layer | distilled network | trained DQN (48 it.) |
|---|---|---|---|---|
| Goal difference | -0.26 | -0.76 | -0.89 | -0.96 |
| ... minus brain (95% bootstrap) | | **-0.50** [-0.92, -0.17] | -0.63 [-1.19, -0.08] | -0.69 [-1.13, -0.29] |
| Goals for / against | 3.92 / 4.18 | 4.11 / 4.88 | 3.31 / 4.19 | 2.83 / 3.79 |
| Kicks | 169 | 185 | 169 | 137 |
| Falls per player-minute | 0.397 | 0.378 | 0.388 | 0.493 |
| W / D / L (72 matches) | 22 / 18 / 32 | 11 / 17 / 44 | 7 / 18 / 47 | 10 / 16 / 46 |

**Reading.** A policy that makes exactly the brain's decisions loses 0.50 goals per match (about 2 W/D/L points in 5) merely by acting through the layer: it scores as often (4.11 against 3.92) but concedes 0.69 more, because the layer commits to an option for several seconds and re-decides on its own schedule where the brain re-decides every 0.2 s. The trained DQN is 0.19 further behind that control (-0.96 against -0.76, not distinguishable at 6 pairs), and the distilled network is level with the control (-0.89, interval of the difference to the control includes zero). So about **three quarters of the DQN's gap to the brain is the tactical layer, not the learned tactics**; the DQN keeps its shape (it kicks 19% less, falls more) as the one real difference. The trained network stays the delivered one (the distilled export was evaluated and not adopted: it is no better than the control, and it is imitation, not learning). The scripted brain stays the default; closing the layer's own half goal would be a change to the option executor (re-decide when the ball moves, not on a fixed schedule), not to the policy.

### Re-deciding every tick halves the layer's cost (`TacticalBrain.ReDecideEveryTick`, opt-in; `run_redecide_eval.sh`, `run_redqn_eval.sh`, `ab_redecide_dqn_*`, `ab_redqn_dqn_*`)

The layer holds an option (a support walk, a defend walk, a kick plan) for up to 2 s while the native brain re-decides every 0.2 s, so options go stale (a support walk continues after the player has become the one nearest the ball). `TacticalBrain.ReDecideEveryTick` (default off) asks the policy on every think and keeps the held option only while the policy still chooses the same action. Same 6 pairs of 12 matches, same brain blocks, same Blue seat:

| goal difference per match | brain (native) | brain's rules, 2 s options | brain's rules, re-decide | trained DQN, 2 s options | trained DQN, re-decide |
|---|---|---|---|---|---|
| value | -0.26 | -0.76 | -0.49 | -0.96 | -0.78 |
| minus brain (95% bootstrap) | | -0.50 [-0.92, -0.17] | **-0.22 [-0.67, +0.22]** | -0.69 [-1.14, -0.28] | **-0.51 [-0.99, -0.04]** |
| W / D / L over 72 | 22 / 18 / 32 | 11 / 17 / 44 | 14 / 27 / 31 | 10 / 16 / 46 | 17 / 18 / 37 |
| Falls per player-minute | 0.397 | 0.378 | 0.398 | 0.493 | 0.514 |

With the brain's own rules, re-deciding every tick removes more than half of the layer's cost (from -0.50 to -0.22; the interval now includes zero and the losses are level with the brain's, 31 against 32). The trained DQN gains the same 0.18 goals (-0.69 to -0.51, 10 to 17 wins) but stays behind: its own tactical style is the remaining difference (it kicks 19% less, scores 1.0 fewer goals and its team falls 0.12 more per player-minute). The option is **opt-in**, not default: the Python simulator, the real-match learning loop (`Record`, which keeps the option semantics) and the parity fixtures all assume 2 s options, and the DQN is off by default anyway; the scripted brain, which never goes through the layer, remains the tactical default.

### Learning under the re-deciding layer: the DQN's gap to the brain is no longer significant (`run_real_loop_redecide.sh`, `redec_iter_65..80`, `run_redqn80_eval.sh`, `ab_redqn80_dqn_*`)

The real-match loop was continued for 16 iterations (65 to 80, about 300,000 more transitions: with the option layer re-deciding every tick, each tick is a one-step transition) with `ReDecideEveryTick` on, so the DQN learns the executor it plays through. The learning curve with 10% exploration stayed flat (-1.10, -1.29, -1.17, -1.08 for iterations 65 to 68, 69 to 72, 73 to 76, 77 to 80), but the greedy network is better than the one learned with 2 s options. Same 6 pairs of 12 matches, same Blue seat, same brain blocks:

| per match | brain (native) | DQN 48 it., 2 s options | DQN 48 it., re-decide layer | **DQN 80 it., learned and played under the re-decide layer** |
|---|---|---|---|---|
| Goal difference | -0.26 | -0.96 | -0.78 | **-0.64** |
| ... minus brain (95% bootstrap) | | -0.69 [-1.14, -0.28] | -0.51 [-0.99, -0.04] | **-0.38 [-0.85, +0.06]** |
| Goals for | 3.92 | 2.83 | 2.90 | 3.01 |
| Kicks | 169 | 137 | 138 | 142 |
| Falls per player-minute | 0.397 | 0.493 | 0.514 | 0.437 (+0.04 [-0.01, +0.09]) |
| W / D / L (72) | 22 / 18 / 32 | 10 / 16 / 46 | 17 / 18 / 37 | 16 / 22 / 34 |

This is the best DQN result in the real match: **its gap to the brain is -0.38 with an interval that includes zero, 16 wins against the brain's 22 (34 losses against 32), and its team no longer falls significantly more**. The two changes that got it here are the layer (re-deciding every tick took the brain's own rules from -0.50 to -0.22) and learning under that layer (a further 0.13). It does not beat the brain (point estimate -0.38, nothing in the data says it is better), so the label stays: a learned tactical policy, trained from the real match, level with the scripted brain within the noise of 72 matches.

**Delivered network and its pairing.** `dqn_net.json` is now the 80-iteration network (fixtures regenerated, 300 parity fixtures, suite 259 of 259). It was learned and evaluated with `TacticalBrain.ReDecideEveryTick = true`; use the two together (the flag is off by default, as is the DQN, so the default match is unchanged and the scripted brain remains the tactical default).

**Twelve pairs instead of six (`run_more_ab.sh`, `ab_more_*`): the gap is real but small.** The first six pairs gave -0.38 with an interval that included zero; six more interleaved pairs of the brain and the delivered network (with `ReDecideEveryTick`) give -0.46 [-0.89, -0.03], and the pooled 12 pairs (144 matches per arm) give:

| per match | brain | DQN (80 it., re-decide) | DQN - brain (95% bootstrap) | lower in |
|---|---|---|---|---|
| Goal difference | -0.29 | -0.71 | **-0.42 [-0.74, -0.12]** | 8 of 12 pairs |
| Goals for / against | 3.70 / 3.99 | 3.19 / 3.90 | -0.51 [-1.17, +0.09] / -0.10 [-0.61, +0.37] | |
| Kicks | 167 | 148 | -19 [-29, -9] | 11 of 12 |
| Falls per player-minute | 0.372 | 0.454 | +0.082 [+0.045, +0.116] | |
| W / D / L over 144 | 37 / 47 / 60 | 30 / 46 / 68 | | |

So the earlier reading "level within the noise" was the small sample: with twice the data the DQN is **0.4 goals per match behind the brain** (about one win in 18 fewer, its team falls 0.08 more per player-minute), a small but real gap. Stated plainly: the trained tactical DQN, in the real match, is slightly worse than the scripted brain. It stays deployed, parity-tested and off by default; the brain is the tactical default.

**The distilled network under the re-deciding layer (`run_distredec_eval.sh`, `ab_distredec_dqn_*`, 6 pairs).** Imitation of the brain's choices, played through the re-deciding layer, scores -0.49 against the brain's -0.26: **-0.22 [-0.63, +0.17]**, W/D/L 14/24/34 against 22/18/32, kicks +13 (n.s.), falls identical (0.397). That equals the scripted rules through the same layer (-0.22), as it should: the network reproduces the rules (95% agreement) and the layer costs what it costs. Six pairs resolve a gap of 0.4 only barely (the learned network's first six pairs read -0.38 [-0.85, +0.06] and the twelve-pair interval was -0.42 [-0.74, -0.12]), so "level" is not claimed for it either. It is **not delivered**: it is supervised imitation of the scripted rules, not a policy learned from the match, and the delivered network stays the 80-iteration reinforcement-learned one. Summary of the tactical layer, best to worst against the native brain (-0.26): brain's rules through the re-deciding layer -0.22 n.s., distilled network -0.22 n.s., trained DQN 80 it. -0.42 [-0.74, -0.12] (12 pairs), trained DQN with 2 s options -0.69.
