# Stadium look

A sunny afternoon in a small stadium: striped, textured grass with markings, goal nets, LED advertising boards, tiered stands on all four sides with a crowd in about 3,300 seats (about four in five taken), dugouts, floodlight masts, a sun with soft shadows, a sky, fog and post-processing. It is **purely visual**: nothing in it has a collider, so match results do not depend on it.

## The switch

```csharp
FootballArena.Visual.StadiumLook.Enabled = false;   // default true
```

When it is off, the scene looks as it did before: the dark solid background, flat turf, plain lines and goal frames, the old key light and ambient light, no post-processing, no stands, no crowd. `StadiumLookController` (the "Stadium Look" object in the scene) keeps both sets of values and applies the current one when the scene loads and whenever `StadiumLook.Enabled` changes, so it can be flipped while a match is playing.

Domain reload is off in this project, so the static survives Play sessions. The dashboard sets it after Play starts (the **Stadium look** toggle on the Live page, `"stadium": true|false` in `POST /api/match/start` and `/api/eval/start`, default true) and puts it back to true when the session ends, like the other flags (`unity_bridge.set_stadium`, `reset_statics`).

## What is in the scene

| Part | How |
| --- | --- |
| Root | `Stadium`, layer `Stadium`, no colliders. Its layer is excluded from every collision in the Physics settings (`DynamicsManager`). |
| Pitch | A mown surface (`Pitch Surface`) 4 mm above the ground cube, UVs in metres: stripes 2.5 m wide, a fine grass detail map and normal map, markings (centre circle, penalty and goal areas, spots), worn patches in the goalmouths. The ground cube keeps its collider and physics material; only its material changes (darker unmown grass). Lines and goal frames get new materials. |
| Goals | Nets on thin double-sided quads with an alpha grid. |
| Boards | The pitch boards keep their colliders; LED advertising strips (ARENA, AIE314, ML-AGENTS, SELF-PLAY) sit 1.2 cm in front of their inner faces. |
| Stands | 12 tiers, 0.85 m tread, 0.42 m riser, mitred at the corners, 3.5 m behind the boards, a front wall with LED boards, a back wall. A roof covers the back four tiers of the far side and both ends. The near side (the broadcast camera's side) is open so the overview camera sees over it. |
| Crowd | `CrowdRenderer`: one low-poly seated fan (about 180 triangles), one instanced draw call (`Graphics.RenderMeshPrimitives`, shader `Stadium/CrowdInstanced`, per-instance data in a `StructuredBuffer`). White fans behind the Goal Blue end, red behind the other, mixed on the sides, 16% neutral colours. Some bob; after a goal everyone cheers for a few seconds (the scores are only read from `HumanoidMatch`). |
| Sun and sky | Key Light as the sun (38 degrees up, warm 1.7), a procedural sky, skybox ambient, light fog. The renderer is Deferred; the crowd uses a forward-only pass. |
| Post-processing | A global volume (`Assets/Settings/StadiumVolume.asset`): ACES, mild bloom, contrast, vignette; SMAA on the camera. SSAO was already on in the renderer. |
| Cameras | The broadcast camera is unchanged. The overview camera sits above the open near stand while the look is on (`BroadcastCamera.overviewPosition` is set by the controller and put back when it is off). |

## Performance

Measured on the development PC through `LiveStream.Status` (`/status` of the stream) with a client reading `/stream`: 1280x720, JPEG quality 75, target 75 fps, Editor in Play mode, 8 s samples after 3 s of settling. fps = frames per second, "stream" is what the client received.

| View | Look | Speed | Render fps | Stream fps | JPEG encode ms |
| --- | --- | --- | --- | --- | --- |
| Broadcast | on | 1x / 2x / 4x | 74.4 / 74.4 / 75.0 | 74.3 / 74.4 / 74.8 | 13.8 / 15.2 / 15.5 |
| Broadcast | off | 1x / 2x / 4x | 75.0 / 74.7 / 75.1 | 74.9 / 74.7 / 75.0 | 7.9 / 7.9 / 8.2 |
| Overview | on | 1x / 2x / 4x | 74.8 / 74.9 / 74.9 | 74.7 / 75.0 / 75.0 | 12.6 / 14.0 / 13.7 |
| Overview | off | 1x / 2x / 4x | 75.1 / 75.0 / 74.4 | 74.9 / 75.0 / 74.5 | 7.8 / 8.1 / 8.9 |

The renderer was never the limit (75 fps is the stream's own cap). The crowd and the grass make the picture more detailed, so one JPEG encode takes 13 to 16 ms instead of 8 ms; with a single encoder thread that capped the delivered rate at 63 fps in the broadcast view. `LiveStream` now encodes on two threads (frames are numbered as they are taken, so an older frame never replaces a newer one), which brings it back to the render rate. In the dashboard page (headless Chrome, 2x) the corner label read 73 fps stream, 72 render, 13.3 ms encode.

Final settings: nothing had to be cut. About 3,300 seats (12 tiers, 0.52 m between seats, 93% occupied in the front rows down to 68% at the back), one instanced draw call; the renderer's shadows are the project's own (`PC_RPAsset`: 50 m, 4 cascades, 4096 map, soft) and its SSAO feature were already on and are unchanged; stream resolution unchanged (720p, 540p).

## Rebuild

* Menu **Football Arena > Build Stadium Look** applies it to the open match scene and saves; **(regenerate textures)** also rewrites the generated textures in `Assets/Arena/Textures/Stadium`.
* From code: `FootballArena.EditorTools.StadiumBuilder.Apply(scene)` (idempotent: it deletes the `Stadium` root and the `Stadium Look` controller and builds them again, keeping the plain-look values it captured the first time). `HumanoidMatchBuilder.BuildScene` calls it, so rebuilt scenes keep the look.
* Textures are generated by code (`StadiumTextures`), no downloads. The stand, roof, wall, net and marking meshes are written to `Assets/Arena/Meshes/Stadium`.

## Checks

* `FootballArena.Tests.StadiumTests`: the Stadium layer collides with nothing, nothing under the root has a collider, switching off restores the old materials, light, ambient, fog and camera, the crowd is drawn only when the look is on, and the saved match scene has a collider-free Stadium root and a crowd.
* The collider list of the match scene is the same with and without the look (92 colliders).
* A 6-match quick check with the look on and off through the dashboard routines:

| | goals/match | kick touch rate | mean kick score | falls/player-min | longest untouched | pass completion | passes completed | gates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `stadium_quick_on` | 5.17 | 97.5% | 0.689 | 0.181 | 20.0 s | 56% | 22/39 | 5/5 pass |
| `stadium_quick_off` | 3.50 | 96.1% | 0.662 | 0.194 | 20.0 s | 65% | 20/31 | 5/5 pass |

Six matches are noisy (goals per match 3.5 to 5.2 is ordinary for 6 matches); both pass every gate and the kick score and falls are within noise. The look adds no colliders, so there is no mechanism for a difference. The reports are `experiments/humanoid_match/stadium_quick_on_eval.json` and `stadium_quick_off_eval.json`.
