# Player characters and motion clips (Mixamo)

The two characters and six motion clips come from [Mixamo](https://www.mixamo.com). Adobe lets them be used inside a
project, but not redistributed as raw files, so a public copy of this project leaves out the `.fbx` files and their
extracted textures. The submission zip has them.

If these files are missing, put them in `Footballer/` **before opening the project in Unity**. The `.meta` files next
to them hold their ids and import settings, and Unity deletes a `.meta` file whose asset is missing (undo that with
`git checkout -- UnityProject/Assets/Characters`).

| File in `Footballer/` | Mixamo item |
|---|---|
| `character_white.fbx`, `character_red.fbx` | The two characters |
| `Textures_character_white/*.png` | Textures extracted from the white character |
| `Idle.fbx` | Idle |
| `Ch38_nonPBR@Walking.fbx` | Walking |
| `Ch38_nonPBR@Dribble.fbx` | Dribble |
| `Ch38_nonPBR@Soccer Pass.fbx` | Soccer Pass |
| `Ch38_nonPBR@Strike Foward Jog.fbx` | Strike Foward Jog |
| `Ch38_nonPBR@Run To Stop.fbx` | Run To Stop |

The baked reference motions (`Footballer/Motions/`), the prefabs and the trained models are included.
