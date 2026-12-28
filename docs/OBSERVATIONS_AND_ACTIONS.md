# Observations, actions and rewards (as implemented)

Implemented in `SoccerAgent.cs` and `PlayerActuator.cs`. Tests: `AgentTests.cs` and `DrillTests.cs`.

## Changes from the project guide, and why

| Guide | Implemented | Why |
|---|---|---|
| "27-value vector: 4 + 5 + 4 + 12 + 3" | **31 values** | The guide's sum is really 28. The guide also asks for "masks for absent players in curriculum phases so observation shape stays fixed", which adds a present flag for each of the 3 other players: 28 + 3 = 31. |
| "each agent receives vectors in its own local frame" | Every vector in the **player's own frame** (x = its right, z = its forward) | The first implementation used the pitch's axes, which the first stage-1 runs showed the policy could not use (see CURRICULUM.md). |
| Ball progress "gamma*Phi(s') - Phi(s)" | Same form, but the discount inside the shaping term is a parameter, **1 by default** | With 0.99 and a negative potential (approach), standing still paid every step; it taught stage 1 run 1 to stay away from the ball. |

## Observation vector (31, every value in [-1, 1])

Positions are divided by the pitch length (24 m), one scale for both axes so turning does not distort them. Velocities
are divided by the top player speed (6 m/s; ball: 25 m/s). A NaN or infinite reading becomes 0.

| # | Values | Feature |
|---|---|---|
| 0-1 | 2 | own velocity (right, forward) |
| 2-3 | 2 | the direction the player attacks, as it sees it (a unit vector: (0, 1) = facing the goal it attacks) |
| 4-5 | 2 | ball position relative to the player |
| 6-7 | 2 | ball velocity |
| 8 | 1 | ball height above the ground (0 to 3 m) |
| 9-10 | 2 | the goal it attacks, relative to the player |
| 11-12 | 2 | the goal it defends, relative to the player |
| 13-17 | 5 | teammate: present (1/0), relative position (2), velocity (2) |
| 18-22 | 5 | opponent 1: same |
| 23-27 | 5 | opponent 2: same |
| 28 | 1 | time remaining, 0 to 1 |
| 29 | 1 | score difference (own minus opponent) divided by the score limit |
| 30 | 1 | 1 if this player kicked the ball in the last 0.5 s |

An absent player (switched off by a curriculum drill) is five zeros. The order never changes. Both teams see the game
the same way, so one policy can play either side.

## Actions (4 continuous, each clamped to [-1, 1])

| # | Meaning |
|---|---|
| 0 | forward (+) / backward (-) |
| 1 | sideways, right (+) / left (-) |
| 2 | turn right (+) / left (-) |
| 3 | kick; acts when above 0 |

Limits, the same for every controller (learned, scripted, random, keyboard) through `PlayerActuator`:

| Limit | Value |
|---|---|
| Top speed | forward 6 m/s, sideways 4 m/s, backwards 3 m/s (from stage 2 run 4; before, 6 m/s in every direction) |
| Acceleration | 40 m/s^2 |
| Turn rate | 5 rad/s |
| Kick reach | ball within 0.95 m of the player's center and within 70 degrees of where it faces |
| Kick strength | 0.3 to 1.0 of 5 N*s, scaled by the action from 0 to 1 |
| Kick cooldown | 0.5 s after any attempt, hit or miss |

One decision every 5 physics steps (0.1 s at 50 Hz); the actuator holds the last action between decisions.

**Why the kick acts above 0.** ML-Agents 1.1.0 does not send the network's sample as is: it sends
clamp(sample, -3, 3) / 3 (`action_model.py`). Until stage 2 run 1 the kick acted above 0.5, so the raw sample had to be
above 1.5 standard deviations. In practice the policy almost never kicked the ball: 0.007 kicks per episode at the start
of stage 2, and none by the end. It scored only by running the ball in. A miss now also starts the cooldown, so the
missed-kick penalty can apply at most twice a second. Before, it could apply on every decision.

## Rewards

Weights come from the training YAML (`environment_parameters`), read at the start of each episode.

| Reward | Default | To | When |
|---|---|---|---|
| Goal | +1 | each player of the scoring team | a goal |
| Conceded | -1 | each player of the conceding team | a goal against |
| Reached the ball | +1 | the learner | approach drill success |
| Ball progress (`reward_progress`) | 0.02 x change | each player | every decision, except in the approach drill; potential = how far the ball is toward the goal it attacks (0 to 1) |
| Approach (`reward_approach`) | 0.5 x change | the learner | every decision in the approach drill; potential = minus the distance to the ball in pitch lengths |
| Shot on target (`reward_shot`) | +0.03 | the shooter | once per shot on target |
| Missed kick (`reward_miss`) | -0.01 | the kicker | a kick off cooldown that finds no ball |
| Time (`reward_time`) | 0 (off) | each player | every decision |

Shaping details:
- The shaping is `w * (shaping_gamma * phi(s') - phi(s))` with `shaping_gamma` = 1. It is computed in
  `CollectObservations`, which ML-Agents runs before reading the reward, so it is credited to the action that caused it.
- After a kickoff or reset the next step only records the potential; a teleport never pays.
- At a terminal end the final potential is 0. At a time-limit end the trainer bootstraps instead.
- The change per decision is clipped to +-0.15. The fastest ball moves about 0.104 per decision, so the clip only
  catches glitches.
- Shaping never unlocks a training-journal milestone.

## Episodes

A match, or a drill attempt, is one episode.
- Score limit, invalid state and drill success are **terminal** (`EndEpisode`).
- The time limit is a **truncation** (`EpisodeInterrupted`), so the trainer bootstraps the value.

## Keyboard (Blue 1 only, when no model or trainer is attached)

W / S forward and back, D / A sideways, Right / Left arrows turn, Space kick.
