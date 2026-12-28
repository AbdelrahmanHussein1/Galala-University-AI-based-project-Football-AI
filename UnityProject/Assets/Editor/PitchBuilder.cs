using System.IO;
using TMPro;
using Unity.Cinemachine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using static FootballArena.PitchDimensions;

namespace FootballArena.EditorTools
{
    /// <summary>
    /// Builds the Arena prefab and the Pitch scene from code, so the whole arena is reproducible
    /// and every color comes from <see cref="Palette"/>. Safe to run again: it overwrites its own assets.
    /// </summary>
    public static class PitchBuilder
    {
        const string Root = "Assets/Arena";
        const string MaterialDir = Root + "/Materials";
        const string TextureDir = Root + "/Textures";
        const string PhysicsDir = Root + "/Physics";
        const string PrefabDir = Root + "/Prefabs";
        const string SettingsDir = Root + "/Settings";
        const string PrefabPath = PrefabDir + "/Arena.prefab";
        const string ScenePath = "Assets/Scenes/Pitch.unity";
        const string ProfilePath = SettingsDir + "/PitchVolume.asset";

        class Materials
        {
            public Material Turf, Bounds, GoalFrame, GoalBack, Blue, Orange, Ball, Accent;
        }

        class PhysicsMats
        {
            public PhysicsMaterial Floor, Wall, Ball, Player;
        }

        [MenuItem("Football Arena/Build Arena Prefab and Pitch Scene")]
        public static void BuildAllMenu()
        {
            Debug.Log(BuildAll());
        }

        public static string BuildAll()
        {
            EnsureFolder("Assets/Scenes");
            foreach (var d in new[] { Root, MaterialDir, TextureDir, PhysicsDir, PrefabDir, SettingsDir }) EnsureFolder(d);

            Materials mats = BuildMaterials();
            PhysicsMats phys = BuildPhysicsMaterials();
            GameObject prefab = BuildArenaPrefab(mats, phys);
            string sceneReport = BuildScene(prefab);
            sceneReport += " " + BuildTrainingScene(prefab);
            EditorSceneManager.OpenScene(ScenePath);   // leave the editor on the Pitch scene
            string qualityReport = ApplyUhdQuality();

            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            return "Built " + PrefabPath + " and " + ScenePath + ". " + sceneReport + " " + qualityReport;
        }

        /// <summary>
        /// Rendering quality for UHD output. This edits the project's active URP asset (project-wide, saved in
        /// ProjectSettings/Assets): 4x MSAA for clean edges on goal posts and lines, a 4096 shadow map.
        /// </summary>
        public static string ApplyUhdQuality()
        {
            var urp = UniversalRenderPipeline.asset;
            if (urp == null) return "No URP asset found, quality settings unchanged.";
            urp.msaaSampleCount = 4;
            urp.renderScale = 1f;
            urp.mainLightShadowmapResolution = 4096;
            EditorUtility.SetDirty(urp);
            QualitySettings.anisotropicFiltering = AnisotropicFiltering.ForceEnable;
            return "URP '" + urp.name + "': MSAA 4x, render scale 1, 4096 shadow map.";
        }

        /// <summary>
        /// Make the Game view render at 3840 x 2160, whatever size its window is. The window then shows it scaled
        /// down, which looks supersampled. Without this the Game view renders at the size of its panel.
        /// </summary>
        [MenuItem("Football Arena/Set Game View To UHD (3840x2160)")]
        public static void SetGameViewUhd()
        {
            PlayModeWindow.SetCustomRenderingResolution(3840, 2160, "UHD 3840x2160");
        }

        // ---------------------------------------------------------------- assets

        static void EnsureFolder(string path)
        {
            if (AssetDatabase.IsValidFolder(path)) return;
            string parent = Path.GetDirectoryName(path).Replace('\\', '/');
            if (!AssetDatabase.IsValidFolder(parent)) EnsureFolder(parent);
            AssetDatabase.CreateFolder(parent, Path.GetFileName(path));
        }

        static Material MakeMaterial(string name, Color color, float smoothness, Texture texture = null)
        {
            // Never Shader.Find("Standard"): that renders pink under URP.
            Shader lit = Shader.Find("Universal Render Pipeline/Lit");
            if (lit == null) throw new System.Exception("URP Lit shader not found. Is URP the active pipeline?");

            string path = MaterialDir + "/" + name + ".mat";
            var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (mat == null)
            {
                mat = new Material(lit);
                AssetDatabase.CreateAsset(mat, path);
            }
            mat.shader = lit;
            mat.SetColor("_BaseColor", texture != null ? Color.white : color);
            mat.SetTexture("_BaseMap", texture);
            mat.SetFloat("_Smoothness", smoothness);
            mat.SetFloat("_Metallic", 0f);
            EditorUtility.SetDirty(mat);
            return mat;
        }

        static Materials BuildMaterials()
        {
            Texture2D turfTex = SaveTexture("Turf", BuildTurfTexture(), FilterMode.Bilinear, true);
            Texture2D ballTex = SaveTexture("Ball", BuildBallTexture(), FilterMode.Point, false);
            return new Materials
            {
                Turf = MakeMaterial("Turf", Palette.TurfDark, 0.1f, turfTex),
                Bounds = MakeMaterial("Bounds", Palette.Bounds, 0.2f),
                GoalFrame = MakeMaterial("GoalFrame", Palette.GoalFrame, 0.35f),
                GoalBack = MakeMaterial("GoalBack", Palette.GoalBack, 0.15f),
                Blue = MakeMaterial("TeamBlue", Palette.TeamBlue, 0.3f),
                Orange = MakeMaterial("TeamOrange", Palette.TeamOrange, 0.3f),
                Ball = MakeMaterial("Ball", Palette.Ball, 0.45f, ballTex),
                Accent = MakeMaterial("Accent", Palette.Accent, 0.3f),
            };
        }

        static PhysicsMats BuildPhysicsMaterials()
        {
            return new PhysicsMats
            {
                Floor = MakePhysics("Floor", 0.6f, 0.6f, 0.1f),
                Wall = MakePhysics("Wall", 0.1f, 0.1f, 0.4f),
                Ball = MakePhysics("Ball", 0.4f, 0.4f, 0.55f),
                Player = MakePhysics("Player", 0.2f, 0.2f, 0f),
            };
        }

        static PhysicsMaterial MakePhysics(string name, float dynamicFriction, float staticFriction, float bounciness)
        {
            string path = PhysicsDir + "/" + name + ".physicMaterial";
            var m = AssetDatabase.LoadAssetAtPath<PhysicsMaterial>(path);
            if (m == null)
            {
                m = new PhysicsMaterial(name);
                AssetDatabase.CreateAsset(m, path);
            }
            m.dynamicFriction = dynamicFriction;
            m.staticFriction = staticFriction;
            m.bounciness = bounciness;
            EditorUtility.SetDirty(m);
            return m;
        }

        // Turf: 32 pixels per meter. Pixel (x, y) maps to local (x/32 - HalfWidth, y/32 - HalfLength).
        const int PixelsPerMeter = 128;                          // UHD-sharp: lines stay crisp at 3840 x 2160
        const float LineHalfWidthMeters = 0.0625f;                 // 12.5 cm painted lines
        const float LineHalfWidthPixels = LineHalfWidthMeters * PixelsPerMeter;

        static Texture2D BuildTurfTexture()
        {
            int w = (int)Width * PixelsPerMeter, h = (int)Length * PixelsPerMeter;
            var px = new Color32[w * h];
            int bandPixels = 3 * PixelsPerMeter;   // 8 mowing bands along the length
            for (int y = 0; y < h; y++)
            {
                Color32 c = (y / bandPixels) % 2 == 0 ? (Color32)Palette.TurfDark : (Color32)Palette.TurfLight;
                for (int x = 0; x < w; x++) px[y * w + x] = c;
            }

            Color32 line = Palette.Lines;
            float inset = 0.5f;
            float xs = HalfWidth - inset, zs = HalfLength - inset;
            DrawRect(px, w, h, -xs, -zs, xs, zs, line);
            DrawLine(px, w, h, -xs, 0f, xs, 0f, line);
            DrawCircle(px, w, h, 0f, 0f, CenterCircleRadius, line);
            DrawDisc(px, w, h, 0f, 0f, 0.15f * PixelsPerMeter, line);
            float ga = GoalAreaWidth * 0.5f;
            DrawRect(px, w, h, -ga, zs - GoalAreaDepth, ga, zs, line);
            DrawRect(px, w, h, -ga, -zs, ga, -zs + GoalAreaDepth, line);

            var tex = new Texture2D(w, h, TextureFormat.RGBA32, true);
            tex.SetPixels32(px);
            tex.Apply();
            return tex;
        }

        static Texture2D BuildBallTexture()
        {
            // 8 x 4 checker in palette colors: readable, and shows the ball spinning
            const int w = 1024, h = 512;
            var px = new Color32[w * h];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    px[y * w + x] = ((x / 128) + (y / 128)) % 2 == 0 ? (Color32)Palette.Ball : (Color32)Palette.Shadow;
            var tex = new Texture2D(w, h, TextureFormat.RGBA32, true);
            tex.SetPixels32(px);
            tex.Apply();
            return tex;
        }

        static Texture2D SaveTexture(string name, Texture2D generated, FilterMode filter, bool anisotropic)
        {
            string path = TextureDir + "/" + name + ".png";
            File.WriteAllBytes(path, generated.EncodeToPNG());
            Object.DestroyImmediate(generated);
            AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceUpdate);
            var importer = (TextureImporter)AssetImporter.GetAtPath(path);
            importer.textureType = TextureImporterType.Default;
            importer.sRGBTexture = true;
            importer.mipmapEnabled = true;
            importer.filterMode = filter;
            importer.anisoLevel = anisotropic ? 16 : 1;
            importer.maxTextureSize = 4096;                                  // default 2048 would shrink the turf
            importer.npotScale = TextureImporterNPOTScale.None;               // default stretches 512x768 to 512x1024 and distorts the markings
            importer.textureCompression = anisotropic ? TextureImporterCompression.CompressedHQ : TextureImporterCompression.Uncompressed;
            importer.wrapMode = TextureWrapMode.Clamp;
            importer.SaveAndReimport();
            return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
        }

        static void DrawRect(Color32[] px, int w, int h, float x0, float z0, float x1, float z1, Color32 c)
        {
            DrawLine(px, w, h, x0, z0, x1, z0, c);
            DrawLine(px, w, h, x1, z0, x1, z1, c);
            DrawLine(px, w, h, x1, z1, x0, z1, c);
            DrawLine(px, w, h, x0, z1, x0, z0, c);
        }

        static void DrawLine(Color32[] px, int w, int h, float x0, float z0, float x1, float z1, Color32 c)
        {
            float length = Mathf.Max(Mathf.Abs(x1 - x0), Mathf.Abs(z1 - z0)) * PixelsPerMeter;
            int steps = Mathf.Max(1, Mathf.CeilToInt(length));
            for (int i = 0; i <= steps; i++)
            {
                float t = (float)i / steps;
                DrawDisc(px, w, h, Mathf.Lerp(x0, x1, t), Mathf.Lerp(z0, z1, t), LineHalfWidthPixels, c);
            }
        }

        static void DrawCircle(Color32[] px, int w, int h, float cx, float cz, float radius, Color32 c)
        {
            int steps = Mathf.CeilToInt(2f * Mathf.PI * radius * PixelsPerMeter);
            for (int i = 0; i < steps; i++)
            {
                float a = 2f * Mathf.PI * i / steps;
                DrawDisc(px, w, h, cx + radius * Mathf.Cos(a), cz + radius * Mathf.Sin(a), LineHalfWidthPixels, c);
            }
        }

        static void DrawDisc(Color32[] px, int w, int h, float xMeters, float zMeters, float radiusPixels, Color32 c)
        {
            int cx = Mathf.RoundToInt((xMeters + HalfWidth) * PixelsPerMeter);
            int cy = Mathf.RoundToInt((zMeters + HalfLength) * PixelsPerMeter);
            int r = Mathf.CeilToInt(radiusPixels);
            for (int dy = -r; dy <= r; dy++)
                for (int dx = -r; dx <= r; dx++)
                {
                    if (dx * dx + dy * dy > radiusPixels * radiusPixels) continue;
                    int x = cx + dx, y = cy + dy;
                    if (x >= 0 && x < w && y >= 0 && y < h) px[y * w + x] = c;
                }
        }

        // ---------------------------------------------------------------- prefab

        static GameObject Visual(PrimitiveType type, string name, Transform parent, Vector3 pos, Vector3 scale, Material mat, Vector3 euler = default)
        {
            var go = GameObject.CreatePrimitive(type);
            go.name = name;
            go.transform.SetParent(parent, false);
            go.transform.localPosition = pos;
            go.transform.localEulerAngles = euler;
            go.transform.localScale = scale;
            Object.DestroyImmediate(go.GetComponent<Collider>());   // visuals never collide
            go.GetComponent<MeshRenderer>().sharedMaterial = mat;
            return go;
        }

        static void SolidBox(Transform parent, string name, Vector3 center, Vector3 size, PhysicsMaterial pm)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.transform.localPosition = center;
            var box = go.AddComponent<BoxCollider>();
            box.size = size;
            box.sharedMaterial = pm;
        }

        static GameObject BuildArenaPrefab(Materials m, PhysicsMats pm)
        {
            const float t = WallThickness;
            float fullZ = 2f * (HalfLength + GoalDepth + t);   // pitch + both goal pockets + wall thickness
            float sideX = HalfWidth + t * 0.5f;
            float roofY = ColliderHeight + 0.25f;

            var root = new GameObject("Arena");
            var manager = root.AddComponent<MatchManager>();
            root.AddComponent<BallContactTracker>();   // passes, shots, goals and their context, for the training journal
            root.AddComponent<DrillController>();      // curriculum drills; Match (the normal game) unless the trainer says otherwise
            var visuals = new GameObject("Visuals").transform; visuals.SetParent(root.transform, false);
            var colliders = new GameObject("Colliders").transform; colliders.SetParent(root.transform, false);
            var goals = new GameObject("Goals").transform; goals.SetParent(root.transform, false);
            var playersRoot = new GameObject("Players").transform; playersRoot.SetParent(root.transform, false);

            // --- turf
            Visual(PrimitiveType.Plane, "Turf", visuals, Vector3.zero, new Vector3(Width / 10f, 1f, Length / 10f), m.Turf);

            // --- visible walls (low) and goal pockets
            for (int s = -1; s <= 1; s += 2)
            {
                Visual(PrimitiveType.Cube, "SideWall", visuals, new Vector3(s * sideX, WallHeight * 0.5f, 0f), new Vector3(t, WallHeight, fullZ), m.Bounds);

                // end wall, two segments either side of the goal mouth
                float segWidth = HalfWidth - GoalWidth * 0.5f;
                float segX = GoalWidth * 0.5f + segWidth * 0.5f;
                for (int e = -1; e <= 1; e += 2)
                {
                    Visual(PrimitiveType.Cube, "EndWall", visuals, new Vector3(s * segX, WallHeight * 0.5f, e * (HalfLength + t * 0.5f)),
                        new Vector3(segWidth, WallHeight, t), m.Bounds);
                }
            }

            for (int e = -1; e <= 1; e += 2)
            {
                float zGoalLine = e * HalfLength;
                float zPost = e * (HalfLength + t * 0.5f);

                // posts and crossbar
                for (int s = -1; s <= 1; s += 2)
                    Visual(PrimitiveType.Cylinder, "Post", visuals, new Vector3(s * GoalWidth * 0.5f, GoalHeight * 0.5f, zPost),
                        new Vector3(0.14f, GoalHeight * 0.5f, 0.14f), m.GoalFrame);
                Visual(PrimitiveType.Cylinder, "Crossbar", visuals, new Vector3(0f, GoalHeight, zPost),
                    new Vector3(0.14f, GoalWidth * 0.5f, 0.14f), m.GoalFrame, new Vector3(0f, 0f, 90f));

                // pocket: floor, back wall, two side walls
                float pocketCenterZ = e * (HalfLength + (GoalDepth + t) * 0.5f);
                Visual(PrimitiveType.Cube, "GoalFloor", visuals, new Vector3(0f, -0.05f, pocketCenterZ),
                    new Vector3(GoalWidth, 0.1f, GoalDepth + t), m.GoalBack);
                Visual(PrimitiveType.Cube, "GoalBackWall", visuals, new Vector3(0f, GoalHeight * 0.5f, e * (HalfLength + GoalDepth + t * 0.5f)),
                    new Vector3(GoalWidth + 2f * t, GoalHeight, t), m.GoalBack);
                for (int s = -1; s <= 1; s += 2)
                    Visual(PrimitiveType.Cube, "GoalSideWall", visuals,
                        new Vector3(s * (GoalWidth * 0.5f + t * 0.5f), GoalHeight * 0.5f, e * (HalfLength + t + (GoalDepth - t) * 0.5f)),
                        new Vector3(t, GoalHeight, GoalDepth - t), m.GoalBack);
            }

            // --- invisible colliders: the closed room the ball can never leave
            SolidBox(colliders, "Floor", new Vector3(0f, -0.25f, 0f), new Vector3(Width + 2f * t, 0.5f, fullZ), pm.Floor);
            SolidBox(colliders, "Roof", new Vector3(0f, roofY, 0f), new Vector3(Width + 2f * t, 0.5f, fullZ), pm.Wall);
            for (int s = -1; s <= 1; s += 2)
            {
                SolidBox(colliders, "SideWall", new Vector3(s * sideX, ColliderHeight * 0.5f, 0f), new Vector3(t, ColliderHeight, fullZ), pm.Wall);
                float segWidth = HalfWidth - GoalWidth * 0.5f;
                float segX = GoalWidth * 0.5f + segWidth * 0.5f;
                for (int e = -1; e <= 1; e += 2)
                {
                    SolidBox(colliders, "EndWall", new Vector3(s * segX, ColliderHeight * 0.5f, e * (HalfLength + t * 0.5f)),
                        new Vector3(segWidth, ColliderHeight, t), pm.Wall);
                    SolidBox(colliders, "GoalSideWall", new Vector3(s * (GoalWidth * 0.5f + t * 0.5f), ColliderHeight * 0.5f, e * (HalfLength + t + (GoalDepth - t) * 0.5f)),
                        new Vector3(t, ColliderHeight, GoalDepth - t), pm.Wall);
                }
            }
            for (int e = -1; e <= 1; e += 2)
            {
                float headerHeight = ColliderHeight - GoalHeight;
                SolidBox(colliders, "GoalHeader", new Vector3(0f, GoalHeight + headerHeight * 0.5f, e * (HalfLength + t * 0.5f)),
                    new Vector3(GoalWidth, headerHeight, t), pm.Wall);
                SolidBox(colliders, "GoalBack", new Vector3(0f, ColliderHeight * 0.5f, e * (HalfLength + GoalDepth + t * 0.5f)),
                    new Vector3(GoalWidth + 2f * t, ColliderHeight, t), pm.Wall);
            }

            // --- goal triggers (Blue defends -Z, Orange defends +Z)
            foreach (Team defending in new[] { Team.Blue, Team.Orange })
            {
                float e = defending == Team.Blue ? -1f : 1f;
                float zStart = GoalTriggerStartZ;
                float zEnd = HalfLength + GoalDepth + t * 0.5f;      // up to the middle of the back wall
                var go = new GameObject("GoalTrigger_" + defending);
                go.transform.SetParent(goals, false);
                go.transform.localPosition = new Vector3(0f, GoalHeight * 0.5f, e * (zStart + zEnd) * 0.5f);
                var box = go.AddComponent<BoxCollider>();
                box.isTrigger = true;
                box.size = new Vector3(GoalWidth, GoalHeight, zEnd - zStart);
                var trigger = go.AddComponent<GoalTrigger>();
                trigger.defendingTeam = defending;
                trigger.manager = manager;
            }

            // --- ball
            var ballGo = new GameObject("Ball");
            ballGo.transform.SetParent(root.transform, false);
            ballGo.transform.localPosition = new Vector3(0f, BallRadius, 0f);
            var sphere = ballGo.AddComponent<SphereCollider>();
            sphere.radius = BallRadius;
            sphere.sharedMaterial = pm.Ball;
            var ballBody = ballGo.AddComponent<Rigidbody>();
            ballBody.mass = 0.45f;
            ballBody.linearDamping = 0.1f;
            ballBody.angularDamping = 0.4f;
            ballBody.interpolation = RigidbodyInterpolation.Interpolate;
            ballBody.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
            var ball = ballGo.AddComponent<Ball>();
            Visual(PrimitiveType.Sphere, "BallVisual", ballGo.transform, Vector3.zero, Vector3.one * (2f * BallRadius), m.Ball);

            // --- players: Blue 0, Blue 1, Orange 0, Orange 1
            var bodies = new PlayerBody[4];
            for (int i = 0; i < 4; i++)
            {
                Team team = i < 2 ? Team.Blue : Team.Orange;
                int index = i % 2;
                var p = new GameObject(team + "_" + index);
                p.transform.SetParent(playersRoot, false);
                p.transform.localPosition = new Vector3(index == 0 ? -3f : 3f, 0f, team == Team.Blue ? -5f : 5f);
                p.transform.localRotation = Quaternion.Euler(0f, team == Team.Blue ? 0f : 180f, 0f);

                var cap = p.AddComponent<CapsuleCollider>();
                cap.direction = 1;
                cap.radius = PlayerRadius;
                cap.height = PlayerHeight;
                cap.center = new Vector3(0f, PlayerHeight * 0.5f, 0f);
                cap.sharedMaterial = pm.Player;
                var rb = p.AddComponent<Rigidbody>();
                rb.mass = 1.5f;
                rb.linearDamping = 0f;
                rb.angularDamping = 0.05f;
                rb.constraints = RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;
                rb.interpolation = RigidbodyInterpolation.Interpolate;
                rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
                var body = p.AddComponent<PlayerBody>();
                body.team = team;
                body.index = index;
                bodies[i] = body;

                // the learning agent: 28 observations, 4 continuous actions, one decision every 5 physics steps
                var agent = p.AddComponent<SoccerAgent>();
                agent.humanControlled = team == Team.Blue && index == 0;   // keyboard player in heuristic mode
                var behavior = p.GetComponent<BehaviorParameters>();
                behavior.BehaviorName = "Football";
                behavior.TeamId = 0;   // one shared policy for both teams (egocentric observations are symmetric). Self-play (stage 6) will give Orange team id 1.
                                       // Two ids made ML-Agents export the wrong, untrained policy (docs/CURRICULUM.md).
                behavior.BrainParameters.VectorObservationSize = SoccerAgent.ObservationSize;
                behavior.BrainParameters.NumStackedVectorObservations = 1;
                behavior.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(SoccerAgent.ActionSize);
                behavior.BehaviorType = BehaviorType.Default;
                var requester = p.AddComponent<DecisionRequester>();
                requester.DecisionPeriod = 5;
                requester.TakeActionsBetweenDecisions = false;   // the actuator holds the last action itself
                p.GetComponent<PlayerActuator>().manager = manager;

                Material teamMat = team == Team.Blue ? m.Blue : m.Orange;
                float d = PlayerRadius * 2f;
                Visual(PrimitiveType.Capsule, "Body", p.transform, new Vector3(0f, PlayerHeight * 0.5f, 0f), new Vector3(d, PlayerHeight * 0.5f, d), teamMat);
                // visor: the facing marker, so heading is readable from above
                Visual(PrimitiveType.Cube, "Visor", p.transform, new Vector3(0f, PlayerHeight * 0.78f, PlayerRadius * 0.82f), new Vector3(0.5f, 0.2f, 0.3f), m.Accent);
            }

            manager.ball = ball;
            manager.players = bodies;

            // static visuals cast and receive shadows; mark them static for batching
            foreach (var r in visuals.GetComponentsInChildren<MeshRenderer>())
            {
                r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.On;
                r.receiveShadows = true;
                r.gameObject.isStatic = true;
            }

            var prefab = PrefabUtility.SaveAsPrefabAsset(root, PrefabPath);
            Object.DestroyImmediate(root);
            return prefab;
        }

        // ---------------------------------------------------------------- scene

        static string BuildScene(GameObject arenaPrefab)
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // arena
            var arena = (GameObject)PrefabUtility.InstantiatePrefab(arenaPrefab, scene);
            arena.name = "Arena";

            // key light: cool floodlight, soft shadows, angled across the play axis
            var lightGo = new GameObject("Key Light");
            var light = lightGo.AddComponent<Light>();
            light.type = LightType.Directional;
            light.color = Palette.KeyLight;
            light.intensity = 1.1f;
            light.shadows = LightShadows.Soft;
            lightGo.transform.rotation = Quaternion.Euler(50f, -30f, 0f);

            // ambient: gradient, so shadow sides stay alive
            RenderSettings.skybox = null;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = Palette.AmbientSky;
            RenderSettings.ambientEquatorColor = Palette.AmbientEquator;
            RenderSettings.ambientGroundColor = Palette.AmbientGround;
            RenderSettings.fog = false;

            // camera: Main Camera with a Cinemachine brain, one fixed overview rig that frames the whole pitch
            var camGo = new GameObject("Main Camera") { tag = "MainCamera" };
            var cam = camGo.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = Palette.Night;
            cam.nearClipPlane = 0.3f;
            cam.farClipPlane = 120f;
            camGo.AddComponent<AudioListener>();
            var camData = camGo.AddComponent<UniversalAdditionalCameraData>();
            camData.renderPostProcessing = true;
            camData.antialiasing = AntialiasingMode.None;   // MSAA on the URP asset does the edges; SMAA would soften the image
            camGo.AddComponent<CinemachineBrain>();

            var rigGo = new GameObject("Overview Camera");
            var rig = rigGo.AddComponent<CinemachineCamera>();
            rig.Lens.FieldOfView = 50f;
            rigGo.transform.position = new Vector3(0f, 22f, -18.5f);
            rigGo.transform.LookAt(new Vector3(0f, 0f, -1.5f));

            // post-processing: one global volume
            var urp = UniversalRenderPipeline.asset;
            bool hdr = urp != null && urp.supportsHDR;
            var profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>(ProfilePath);
            if (profile != null) AssetDatabase.DeleteAsset(ProfilePath);
            profile = ScriptableObject.CreateInstance<VolumeProfile>();
            AssetDatabase.CreateAsset(profile, ProfilePath);

            var tonemap = profile.Add<Tonemapping>(false);
            tonemap.mode.Override(TonemappingMode.Neutral);
            var bloom = profile.Add<Bloom>(false);
            bloom.threshold.Override(hdr ? 1.1f : 0.9f);
            bloom.intensity.Override(hdr ? 0.3f : 0.15f);
            bloom.scatter.Override(0.6f);
            var vignette = profile.Add<Vignette>(false);
            vignette.intensity.Override(0.22f);
            vignette.smoothness.Override(0.4f);
            var color = profile.Add<ColorAdjustments>(false);
            color.saturation.Override(10f);
            color.contrast.Override(8f);
            foreach (var comp in profile.components) AssetDatabase.AddObjectToAsset(comp, profile);
            EditorUtility.SetDirty(profile);

            var volGo = new GameObject("Global Volume");
            var volume = volGo.AddComponent<Volume>();
            volume.isGlobal = true;
            volume.sharedProfile = profile;

            var journalGo = new GameObject("Training Journal");
            var journal = journalGo.AddComponent<TrainingJournal>();
            BuildHud(arena.GetComponent<MatchManager>(), journal);

            EditorSceneManager.SaveScene(scene, ScenePath);
            return "HDR=" + hdr + ", post-processing profile at " + ProfilePath + ".";
        }

        const string TrainingScenePath = "Assets/Scenes/Training.unity";
        public const int TrainingArenas = 16;

        /// <summary>
        /// The scene mlagents-learn trains in: 16 arenas in a 4 x 4 grid, far enough apart never to interact. Each
        /// arena has its own seed range (arena i starts at 1 + i * 1,000,000), well below the evaluation seeds. The
        /// camera and HUD follow arena 1. No post-processing, to keep training fast.
        /// </summary>
        static string BuildTrainingScene(GameObject arenaPrefab)
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            float spacingX = Width + 2f * WallThickness + 12f;
            float spacingZ = Length + 2f * (GoalDepth + WallThickness) + 12f;
            MatchManager first = null;
            var arenas = new System.Collections.Generic.List<Transform>();
            for (int i = 0; i < TrainingArenas; i++)
            {
                var arena = (GameObject)PrefabUtility.InstantiatePrefab(arenaPrefab, scene);
                arena.name = "Arena " + (i + 1).ToString("00");
                arena.transform.position = new Vector3((i % 4) * spacingX, 0f, (i / 4) * spacingZ);
                var manager = arena.GetComponent<MatchManager>();
                manager.startSeed = 1 + i * 1_000_000;
                EditorUtility.SetDirty(manager);
                PrefabUtility.RecordPrefabInstancePropertyModifications(manager);
                if (i == 0) first = manager;
                arenas.Add(arena.transform);
            }

            var lightGo = new GameObject("Key Light");
            var light = lightGo.AddComponent<Light>();
            light.type = LightType.Directional;
            light.color = Palette.KeyLight;
            light.intensity = 1.1f;
            light.shadows = LightShadows.None;   // 16 arenas: shadows cost time and add nothing to learning
            lightGo.transform.rotation = Quaternion.Euler(50f, -30f, 0f);
            RenderSettings.skybox = null;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = Palette.AmbientSky;
            RenderSettings.ambientEquatorColor = Palette.AmbientEquator;
            RenderSettings.ambientGroundColor = Palette.AmbientGround;
            RenderSettings.fog = false;

            var camGo = new GameObject("Main Camera") { tag = "MainCamera" };
            var cam = camGo.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = Palette.Night;
            cam.fieldOfView = 50f;
            cam.farClipPlane = 120f;
            camGo.AddComponent<AudioListener>();
            var camData = camGo.AddComponent<UniversalAdditionalCameraData>();
            camData.renderPostProcessing = false;
            camGo.transform.position = new Vector3(0f, 22f, -18.5f);
            camGo.transform.LookAt(new Vector3(0f, 0f, -1.5f));

            // watch all 16 arenas at once (TrainingViewer), each from the touchline so the long pitch fills a wide cell
            var viewer = new GameObject("Training Viewer").AddComponent<TrainingViewer>();
            viewer.mainCamera = cam;
            viewer.targets = arenas;
            viewer.follow = false;
            viewer.offset = new Vector3(-13f, 16f, 0f);
            viewer.lookOffset = new Vector3(0f, -1f, 0f);

            var journalGo = new GameObject("Training Journal");
            var journal = journalGo.AddComponent<TrainingJournal>();
            BuildHud(first, journal);

            EditorSceneManager.SaveScene(scene, TrainingScenePath);
            return TrainingArenas + " arenas in " + TrainingScenePath + ".";
        }

        // ---------------------------------------------------------------- HUD (uGUI + TextMeshPro, display only)

        const int UiLayer = 5;

        static RectTransform NewRect(string name, Transform parent)
        {
            var go = new GameObject(name, typeof(RectTransform)) { layer = UiLayer };
            go.transform.SetParent(parent, false);
            return (RectTransform)go.transform;
        }

        static TextMeshProUGUI Label(string name, Transform parent, Vector2 anchorMin, Vector2 anchorMax, string text, float size, Color color)
        {
            RectTransform rt = NewRect(name, parent);
            rt.anchorMin = anchorMin;
            rt.anchorMax = anchorMax;
            rt.offsetMin = rt.offsetMax = Vector2.zero;
            var tmp = rt.gameObject.AddComponent<TextMeshProUGUI>();
            tmp.text = text;
            tmp.fontSize = size;
            tmp.fontStyle = FontStyles.Bold;
            tmp.characterSpacing = 3f;
            tmp.color = color;
            tmp.alignment = TextAlignmentOptions.Center;
            tmp.textWrappingMode = TextWrappingModes.NoWrap;
            tmp.raycastTarget = false;   // display only
            return tmp;
        }

        static void BuildHud(MatchManager manager, TrainingJournal journal)
        {
            var canvasGo = new GameObject("HUD") { layer = UiLayer };
            var canvas = canvasGo.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            var scaler = canvasGo.AddComponent<UnityEngine.UI.CanvasScaler>();
            scaler.uiScaleMode = UnityEngine.UI.CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1920f, 1080f);
            scaler.screenMatchMode = UnityEngine.UI.CanvasScaler.ScreenMatchMode.MatchWidthOrHeight;
            scaler.matchWidthOrHeight = 0.5f;
            // Nothing on the HUD is clickable, so there is no GraphicRaycaster and no EventSystem.

            // scoreboard, top center
            RectTransform panel = NewRect("Scoreboard", canvasGo.transform);
            panel.anchorMin = panel.anchorMax = new Vector2(0.5f, 1f);
            panel.pivot = new Vector2(0.5f, 1f);
            panel.sizeDelta = new Vector2(900f, 80f);
            panel.anchoredPosition = new Vector2(0f, -12f);
            var bg = panel.gameObject.AddComponent<UnityEngine.UI.Image>();
            bg.color = new Color(Palette.Bounds.r, Palette.Bounds.g, Palette.Bounds.b, 0.88f);
            bg.raycastTarget = false;

            TextMeshProUGUI blue = Label("BlueScore", panel, new Vector2(0f, 0f), new Vector2(0.38f, 1f), "BLUE  0", 42f, Palette.TeamBlue);
            TextMeshProUGUI time = Label("Time", panel, new Vector2(0.38f, 0f), new Vector2(0.62f, 1f), "1:00", 50f, Palette.Lines);
            TextMeshProUGUI orange = Label("OrangeScore", panel, new Vector2(0.62f, 0f), new Vector2(1f, 1f), "0  ORANGE", 42f, Palette.TeamOrange);

            // controls hint, bottom left
            var hintColor = new Color(Palette.Lines.r, Palette.Lines.g, Palette.Lines.b, 0.75f);
            TextMeshProUGUI hint = Label("ControlsHint", canvasGo.transform, Vector2.zero, Vector2.zero,
                "BLUE 1:  W A S D move    LEFT / RIGHT turn    SPACE kick    J journal", 26f, hintColor);
            RectTransform hintRect = hint.rectTransform;
            hintRect.pivot = Vector2.zero;
            hintRect.sizeDelta = new Vector2(1100f, 44f);
            hintRect.anchoredPosition = new Vector2(32f, 24f);
            hint.alignment = TextAlignmentOptions.MidlineLeft;

            var hud = canvasGo.AddComponent<ScoreboardHud>();
            hud.manager = manager;
            hud.blueText = blue;
            hud.orangeText = orange;
            hud.timeText = time;

            BuildJournalUi(canvasGo.transform, journal);
        }

        // ---------------------------------------------------------------- training journal UI

        static readonly Color Muted = new Color(Palette.Lines.r, Palette.Lines.g, Palette.Lines.b, 0.62f);

        /// <summary>A rect pinned to its parent's top-left corner: x to the right, y down, in reference pixels.</summary>
        static RectTransform Pinned(RectTransform rt, float x, float y, float width, float height)
        {
            rt.anchorMin = rt.anchorMax = new Vector2(0f, 1f);
            rt.pivot = new Vector2(0f, 1f);
            rt.anchoredPosition = new Vector2(x, -y);
            rt.sizeDelta = new Vector2(width, height);
            return rt;
        }

        static TextMeshProUGUI PinnedText(string name, Transform parent, float x, float y, float width, float height,
            string text, float size, Color color, bool bold, TextAlignmentOptions align = TextAlignmentOptions.MidlineLeft)
        {
            TextMeshProUGUI tmp = Label(name, parent, Vector2.zero, Vector2.zero, text, size, color);
            Pinned(tmp.rectTransform, x, y, width, height);
            tmp.fontStyle = bold ? FontStyles.Bold : FontStyles.Normal;
            tmp.characterSpacing = bold ? 2f : 1f;
            tmp.alignment = align;
            tmp.overflowMode = TextOverflowModes.Truncate;   // the built-in font has no ellipsis glyph; Ellipsis would warn and fall back to this anyway
            return tmp;
        }

        static UnityEngine.UI.Image Block(string name, Transform parent, float x, float y, float width, float height, Color color)
        {
            RectTransform rt = Pinned(NewRect(name, parent), x, y, width, height);
            var image = rt.gameObject.AddComponent<UnityEngine.UI.Image>();
            image.color = color;
            image.raycastTarget = false;
            return image;
        }

        static void BuildJournalUi(Transform canvas, TrainingJournal journal)
        {
            const float W = 440f, H = 700f, Pad = 20f, Inner = W - 2f * Pad;

            // ---- panel, top right
            RectTransform panelRect = NewRect("JournalPanel", canvas);
            panelRect.anchorMin = panelRect.anchorMax = new Vector2(1f, 1f);
            panelRect.pivot = new Vector2(1f, 1f);
            panelRect.sizeDelta = new Vector2(W, H);
            panelRect.anchoredPosition = new Vector2(-20f, -12f);
            var panelBg = panelRect.gameObject.AddComponent<UnityEngine.UI.Image>();
            panelBg.color = new Color(Palette.Bounds.r, Palette.Bounds.g, Palette.Bounds.b, 0.9f);
            panelBg.raycastTarget = false;
            var panelGroup = panelRect.gameObject.AddComponent<CanvasGroup>();
            panelGroup.interactable = false;
            panelGroup.blocksRaycasts = false;
            Transform p = panelRect;

            PinnedText("Title", p, Pad, 18f, 280f, 32f, "TRAINING JOURNAL", 22f, Palette.Lines, true);
            UnityEngine.UI.Image pill = Block("ModePill", p, W - Pad - 128f, 18f, 128f, 32f, Palette.GoalBack);
            TextMeshProUGUI modeText = PinnedText("ModeText", pill.transform, 0f, 0f, 128f, 32f, "PRACTICE", 15f, Palette.Lines, true, TextAlignmentOptions.Center);

            // ---- four counters
            string[] captions = { "MATCHES", "GOALS", "PASSES", "ON TARGET" };
            var values = new TextMeshProUGUI[4];
            float col = Inner / 4f;
            for (int i = 0; i < 4; i++)
            {
                values[i] = PinnedText(captions[i] + "Value", p, Pad + i * col, 66f, col, 38f, "0", 30f, Palette.Lines, true);
                PinnedText(captions[i] + "Caption", p, Pad + i * col, 104f, col, 20f, captions[i], 13f, Muted, false);
            }

            Block("Divider", p, Pad, 136f, Inner, 2f, new Color(Palette.Lines.r, Palette.Lines.g, Palette.Lines.b, 0.12f));
            PinnedText("MilestonesCaption", p, Pad, 146f, Inner, 22f, "MILESTONES, NEWEST FIRST", 13f, Muted, false);

            // ---- eight milestone rows
            const int RowCount = 8;
            const float RowTop = 176f, RowHeight = 57f;
            var rows = new JournalRowView[RowCount];
            for (int i = 0; i < RowCount; i++)
            {
                float y = RowTop + i * RowHeight;
                RectTransform rowRect = Pinned(NewRect("Row" + i, p), Pad, y, Inner, RowHeight - 7f);
                rows[i] = new JournalRowView
                {
                    root = rowRect.gameObject,
                    bar = Block("Bar", rowRect, 0f, 2f, 5f, RowHeight - 11f, Palette.Accent),
                    title = PinnedText("Title", rowRect, 16f, 0f, Inner - 16f, 27f, "", 21f, Palette.Lines, true),
                    meta = PinnedText("Meta", rowRect, 16f, 27f, Inner - 16f, 21f, "", 15f, Muted, false),
                };
                rowRect.gameObject.SetActive(false);
            }
            TextMeshProUGUI empty = PinnedText("EmptyText", p, Pad, RowTop, Inner, 60f,
                "No milestones yet. Each one appears here the moment it first happens.", 17f, Muted, false, TextAlignmentOptions.TopLeft);
            empty.textWrappingMode = TextWrappingModes.Normal;

            TextMeshProUGUI footer = PinnedText("Footer", p, Pad, H - 58f, Inner, 22f, "", 14f, Muted, false);
            TextMeshProUGUI saving = PinnedText("Saving", p, Pad, H - 34f, Inner, 22f, "", 13f, Muted, false);

            // ---- milestone banner, under the scoreboard
            RectTransform toastRect = NewRect("MilestoneBanner", canvas);
            toastRect.anchorMin = toastRect.anchorMax = new Vector2(0.5f, 1f);
            toastRect.pivot = new Vector2(0.5f, 1f);
            toastRect.sizeDelta = new Vector2(820f, 100f);
            toastRect.anchoredPosition = new Vector2(0f, -104f);
            var toastBg = toastRect.gameObject.AddComponent<UnityEngine.UI.Image>();
            toastBg.color = new Color(Palette.Bounds.r, Palette.Bounds.g, Palette.Bounds.b, 0.95f);
            toastBg.raycastTarget = false;
            var toastGroup = toastRect.gameObject.AddComponent<CanvasGroup>();
            toastGroup.alpha = 0f;
            toastGroup.interactable = false;
            toastGroup.blocksRaycasts = false;
            UnityEngine.UI.Image toastBar = Block("Bar", toastRect, 0f, 0f, 8f, 100f, Palette.Accent);
            PinnedText("Label", toastRect, 30f, 12f, 760f, 20f, "MILESTONE UNLOCKED", 14f, Muted, false);
            TextMeshProUGUI toastTitle = PinnedText("Title", toastRect, 30f, 32f, 770f, 36f, "", 28f, Palette.Lines, true);
            TextMeshProUGUI toastDetail = PinnedText("Detail", toastRect, 30f, 68f, 770f, 24f, "", 17f, Muted, false);

            var ui = panelRect.gameObject.AddComponent<JournalPanel>();
            ui.journal = journal;
            ui.panel = panelGroup;
            ui.modePill = pill;
            ui.modeText = modeText;
            ui.matchesValue = values[0];
            ui.goalsValue = values[1];
            ui.passesValue = values[2];
            ui.onTargetValue = values[3];
            ui.rows = rows;
            ui.emptyText = empty;
            ui.footerText = footer;
            ui.savingText = saving;
            ui.toast = toastGroup;
            ui.toastBar = toastBar;
            ui.toastTitle = toastTitle;
            ui.toastDetail = toastDetail;
        }
    }
}
