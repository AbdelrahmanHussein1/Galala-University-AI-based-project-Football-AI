# Arena rules (as implemented)

These are the rules `MatchManager` enforces today. Change them here and in the code together, and freeze them
before any evaluation run.

## Pitch (meters, arena local space, length along Z, width along X)

| Item | Value |
|---|---|
| Pitch | 24 long x 16 wide, enclosed by walls |
| Goal mouth | 5 wide, 2.2 high, 1.5 deep pocket behind each goal line |
| Ball | radius 0.25 |
| Player | capsule, radius 0.4, height 1.6 |
| Center circle | radius 1.8 |

Blue defends the **-Z** goal and attacks **+Z**. Orange defends **+Z** and attacks **-Z**.
Everything is in the arena's local space, so many arenas can run side by side or be moved and rotated.

## Match

- **No out of bounds.** Walls and an invisible roof enclose the pitch, so there are no throw-ins or touchline
  restarts. A ball outside the arena (or NaN) is an **invalid state** and ends the match.
- **Match length:** 60 simulated seconds, counted in fixed physics steps (not wall-clock time).
- **Score limit:** 5 goals ends the match.
- **A goal** counts once the whole ball is behind the goal line (the trigger starts one ball diameter past the line, and
  the manager also checks the ball's position). It is credited to both teammates (via the `GoalScored` event).
- **After a goal** the ball and all four players reset to a fresh kickoff and the match continues. The conceding team kicks off.
- **Duplicate goals are impossible:** a goal is ignored unless the match is in play and the ball is behind that goal line,
  and the reset moves the ball away at the moment the goal counts.

## Match end reasons

| Reason | Kind | Note for training |
|---|---|---|
| `ScoreLimit` | terminal | the game genuinely ended |
| `TimeLimit` | **truncation** | do not treat as a terminal state when bootstrapping values |
| `InvalidState` | terminal | should never happen in a healthy run; investigate |

## Kickoff

- Ball at the center, at rest.
- Each team starts in its own half, outside the center circle and the goal area, clear of the walls and at least
  1.4 m from every other player, facing the goal it attacks.
- Positions come from a seeded RNG: `seed` and the kickoff index fix the layout, so every run is reproducible.
  The seed's parity picks the first kicking team (even = Blue, odd = Orange).

## Verified by

`Assets/Tests/PlayMode/MatchRulesTests.cs` (Stage 0 gate of the project plan).
