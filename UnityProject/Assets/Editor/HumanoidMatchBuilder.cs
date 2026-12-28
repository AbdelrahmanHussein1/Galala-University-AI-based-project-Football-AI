using System.Collections.Generic;
using FootballArena.Motor;
using TMPro;
using Unity.InferenceEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

namespace FootballArena.EditorTools
{
    /// <summary>
    /// Builds Assets/Scenes/HumanoidMatch.unity: a 2-vs-2 match of physical humanoids on the humanoid pitch (HumanoidPitch, 30 x 20 m,
    /// 5 m goals; BuildBaseline24x16 builds HumanoidMatch_24x16.unity on the old 24 x 16 m pitch), run by HumanoidMatch's hand-written football brain (ScriptedFootballBrain). Each player is a humanoid
    /// body with two learned skills on child objects: "Walk" (the steering walker) and "Kick" (the kicker), each with its
    /// own model; a HUD (HumanoidScoreboard) and a broadcast camera (BroadcastCamera, C for the overview).
    /// Run from the menu Football Arena > Build Humanoid Match Scene, or HumanoidMatchBuilder.Build().
    /// </summary>
    public static class HumanoidMatchBuilder
    {
        public const string ScenePath = "Assets/Scenes/HumanoidMatch.unity";
        public const string WalkModelPath = "Assets/Models/" + ArenaBatch.WalkModel + ".onnx";
        public const string BaselineScenePath = "Assets/Scenes/HumanoidMatch_24x16.unity";
        public const string KickModelPath = "Assets/Models/" + ArenaBatch.KickModel + ".onnx";
        /// <summary>The kick model learned to take over from a walk (motor_kick_seed7 and later, match_v6 included): HumanoidPlayer.walkInKicks.</summary>
        public const bool KickModelWalksIn = true;
        const string Motions = HumanoidBuilder.MotionsFolder + "/";

        [MenuItem("Football Arena/Build Humanoid Match Scene")]
        public static void BuildMenu() => Debug.Log(Build());

        [MenuItem("Football Arena/Build Humanoid Match Scene (24 x 16 baseline)")]
        public static void BuildBaselineMenu() => Debug.Log(BuildBaseline24x16());

        /// <summary>The same scene on the old 24 x 16 m pitch, to Assets/Scenes/HumanoidMatch_24x16.unity (for comparisons with the 30 x 20 pitch).</summary>
        public static string BuildBaseline24x16() => BuildAt(24f, 16f, BaselineScenePath);

        /// <summary>Assets/Scenes/HumanoidMatch.unity on the 30 x 20 m humanoid pitch.</summary>
        public static string Build() => BuildAt(HumanoidPitch.DefaultLength, HumanoidPitch.DefaultWidth, ScenePath);

        static string BuildAt(float length, float width, string path)
        {
            try
            {
                HumanoidPitch.Set(length, width);
                return BuildScene(path);
            }
            finally
            {
                HumanoidPitch.Set(HumanoidPitch.DefaultLength, HumanoidPitch.DefaultWidth);
            }
        }

        static string BuildScene(string path)
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            float halfL = HumanoidPitch.HalfLength, halfW = HumanoidPitch.HalfWidth;
            float scale = halfL / 12f;                      // positions chosen for the 24 m pitch (players, camera) grow with it

            var ground = GameObject.CreatePrimitive(PrimitiveType.Cube);
            ground.name = "Ground";
            ground.transform.localScale = new Vector3(HumanoidPitch.Width + 40f, 1f, HumanoidPitch.Length + 40f);   // 20 m beyond the lines: no one walks off
            ground.transform.position = new Vector3(0f, -0.5f, 0f);
            ground.AddComponent<TrainingGround>();
            ground.GetComponent<Renderer>().sharedMaterial = HumanoidBuilder.Lit("MotorGround", Palette.TurfDark, null, null, 0.1f);
            ground.GetComponent<Collider>().sharedMaterial =
                AssetDatabase.LoadAssetAtPath<PhysicsMaterial>(HumanoidBuilder.Folder + "/Materials/Grass.physicMaterial");

            Material lines = HumanoidBuilder.Lit("PitchLines", Palette.Lines, null, null, 0.1f);
            Line("Touch Line L", new Vector3(-halfW, 0f, 0f), new Vector3(0.08f, 0.01f, HumanoidPitch.Length - 2f * CornerCut), lines);
            Line("Touch Line R", new Vector3(halfW, 0f, 0f), new Vector3(0.08f, 0.01f, HumanoidPitch.Length - 2f * CornerCut), lines);
            Line("Goal Line Blue", new Vector3(0f, 0f, -halfL), new Vector3(HumanoidPitch.Width - 2f * CornerCut, 0.01f, 0.08f), lines);   // to the corner boards
            Line("Goal Line Orange", new Vector3(0f, 0f, halfL), new Vector3(HumanoidPitch.Width - 2f * CornerCut, 0.01f, 0.08f), lines);
            Line("Halfway Line", Vector3.zero, new Vector3(HumanoidPitch.Width, 0.01f, 0.08f), lines);

            Material frame = HumanoidBuilder.Lit("GoalFrame", Palette.GoalFrame, null, null, 0.4f);
            var goalFrame = new List<Collider>();
            Goal(-halfL, frame, goalFrame);
            Goal(halfL, frame, goalFrame);

            BallTouch ball = MakeBall();
            List<Collider> boards = Boards(out List<Collider> ramps);

            var matchGo = new GameObject("Humanoid Match");
            var match = matchGo.AddComponent<HumanoidMatch>();
            match.ball = ball;
            match.boards = boards;
            match.ramps = ramps;
            match.goalFrame = goalFrame;                   // players' bodies pass through the posts and crossbar, the ball hits them
            match.pitchLength = HumanoidPitch.Length;
            match.pitchWidth = HumanoidPitch.Width;
            match.shotSpeed = 7f;                          // as in the scene, set by hand: a shot at 7 m/s or less uses the pass clip (see HumanoidMatch.shotSpeed)
            match.endAtFullTime = true;
            match.fullTimeHold = 6f;                       // the final score on screen, then Play mode stops
            var white = AssetDatabase.LoadAssetAtPath<GameObject>(HumanoidBuilder.WhitePrefabPath);
            var red = AssetDatabase.LoadAssetAtPath<GameObject>(HumanoidBuilder.RedPrefabPath);
            var walkModel = AssetDatabase.LoadAssetAtPath<ModelAsset>(WalkModelPath);
            var kickModel = AssetDatabase.LoadAssetAtPath<ModelAsset>(KickModelPath);
            for (int i = 0; i < 4; i++)
            {
                Team team = i < 2 ? Team.Blue : Team.Orange;
                var player = MakePlayer(team == Team.Blue ? white : red, $"{team} {i % 2 + 1}", team, ball, walkModel, kickModel);
                player.transform.position = new Vector3(i * 3f - 4.5f, 0f, (team == Team.Blue ? -6f : 6f) * scale);
                player.walkInKicks = KickModelWalksIn;
                match.players.Add(player);
            }

            var lightGo = new GameObject("Key Light");
            var light = lightGo.AddComponent<Light>();
            light.type = LightType.Directional;
            light.color = Palette.KeyLight;
            light.intensity = 1.2f;
            light.shadows = LightShadows.Soft;
            lightGo.transform.rotation = Quaternion.Euler(50f, -30f, 0f);
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = Palette.AmbientSky;
            RenderSettings.ambientEquatorColor = Palette.AmbientEquator;
            RenderSettings.ambientGroundColor = Palette.AmbientGround;

            var camGo = new GameObject("Main Camera") { tag = "MainCamera" };
            var cam = camGo.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = Palette.Night;
            cam.fieldOfView = 45f;
            camGo.AddComponent<AudioListener>();
            camGo.AddComponent<UniversalAdditionalCameraData>().renderPostProcessing = false;
            camGo.transform.position = new Vector3(-21f, 15f, 0f) * scale;        // the overview: the whole pitch from the side
            camGo.transform.LookAt(new Vector3(0f, 0f, 0f));
            var broadcast = camGo.AddComponent<BroadcastCamera>();
            broadcast.ball = ball.transform;
            broadcast.overview = true;                                             // the demo starts in the overview (C switches)
            broadcast.overviewPosition *= scale;

            BuildHud(match);
            StadiumBuilder.Apply(scene);                                           // the sunny-afternoon stadium look (purely visual, off-switchable: StadiumLook.Enabled)

            EditorSceneManager.SaveScene(scene, path);
            string missing = (walkModel == null ? " Missing " + WalkModelPath + "." : "") + (kickModel == null ? " Missing " + KickModelPath + "." : "");
            return $"Built {path} ({HumanoidPitch.Length} x {HumanoidPitch.Width} m).{missing}";
        }

        const int UiLayer = 5;

        static TextMeshProUGUI Label(string name, Transform parent, Vector2 anchorMin, Vector2 anchorMax, string text, float size, Color color)
        {
            var go = new GameObject(name, typeof(RectTransform)) { layer = UiLayer };
            var rt = (RectTransform)go.transform;
            rt.SetParent(parent, false);
            rt.anchorMin = anchorMin;
            rt.anchorMax = anchorMax;
            rt.offsetMin = rt.offsetMax = Vector2.zero;
            var tmp = go.AddComponent<TextMeshProUGUI>();
            tmp.text = text;
            tmp.fontSize = size;
            tmp.fontStyle = FontStyles.Bold;
            tmp.characterSpacing = 3f;
            tmp.color = color;
            tmp.alignment = TextAlignmentOptions.Center;
            tmp.textWrappingMode = TextWrappingModes.NoWrap;
            tmp.raycastTarget = false;
            return tmp;
        }

        static RectTransform Panel(string name, Transform parent, Vector2 anchor, Vector2 size, Vector2 position, Color color)
        {
            var go = new GameObject(name, typeof(RectTransform)) { layer = UiLayer };
            var rt = (RectTransform)go.transform;
            rt.SetParent(parent, false);
            rt.anchorMin = rt.anchorMax = rt.pivot = anchor;
            rt.sizeDelta = size;
            rt.anchoredPosition = position;
            var image = go.AddComponent<UnityEngine.UI.Image>();
            image.color = color;
            image.raycastTarget = false;
            return rt;
        }

        /// <summary>Scoreboard (WHITE score, clock, RED score) at the top, the banner in the middle, the camera hint bottom left.</summary>
        static void BuildHud(HumanoidMatch match)
        {
            var canvasGo = new GameObject("HUD") { layer = UiLayer };
            canvasGo.AddComponent<Canvas>().renderMode = RenderMode.ScreenSpaceOverlay;
            var scaler = canvasGo.AddComponent<UnityEngine.UI.CanvasScaler>();
            scaler.uiScaleMode = UnityEngine.UI.CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1920f, 1080f);
            scaler.screenMatchMode = UnityEngine.UI.CanvasScaler.ScreenMatchMode.MatchWidthOrHeight;
            scaler.matchWidthOrHeight = 0.5f;
            var dark = new Color(Palette.Bounds.r, Palette.Bounds.g, Palette.Bounds.b, 0.88f);
            var red = new Color(0.86f, 0.2f, 0.2f);

            RectTransform board = Panel("Scoreboard", canvasGo.transform, new Vector2(0.5f, 1f), new Vector2(760f, 76f), new Vector2(0f, -12f), dark);
            TextMeshProUGUI white = Label("WhiteScore", board, new Vector2(0f, 0f), new Vector2(0.38f, 1f), "WHITE  0", 40f, Color.white);
            TextMeshProUGUI clock = Label("Clock", board, new Vector2(0.38f, 0f), new Vector2(0.62f, 1f), "3:00", 46f, Palette.Accent);
            TextMeshProUGUI redScore = Label("RedScore", board, new Vector2(0.62f, 0f), new Vector2(1f, 1f), "0  RED", 40f, red);

            RectTransform bannerRect = Panel("Banner", canvasGo.transform, new Vector2(0.5f, 0.62f), new Vector2(1000f, 190f), Vector2.zero, dark);
            var banner = bannerRect.gameObject.AddComponent<CanvasGroup>();
            banner.alpha = 0f;
            TextMeshProUGUI title = Label("Title", bannerRect, new Vector2(0f, 0.38f), new Vector2(1f, 1f), "", 92f, Palette.Accent);
            TextMeshProUGUI detail = Label("Detail", bannerRect, new Vector2(0f, 0.05f), new Vector2(1f, 0.4f), "", 34f, Palette.Lines);

            var hintColor = new Color(Palette.Lines.r, Palette.Lines.g, Palette.Lines.b, 0.7f);
            TextMeshProUGUI hint = Label("Hint", canvasGo.transform, Vector2.zero, Vector2.zero, "C  camera", 24f, hintColor);
            hint.rectTransform.pivot = Vector2.zero;
            hint.rectTransform.sizeDelta = new Vector2(400f, 40f);
            hint.rectTransform.anchoredPosition = new Vector2(32f, 24f);
            hint.alignment = TextAlignmentOptions.MidlineLeft;

            var hud = canvasGo.AddComponent<HumanoidScoreboard>();
            hud.match = match;
            hud.whiteText = white;
            hud.redText = redScore;
            hud.clockText = clock;
            hud.banner = banner;
            hud.bannerTitle = title;
            hud.bannerDetail = detail;
        }

        static void Line(string name, Vector3 center, Vector3 size, Material material)
        {
            var go = GameObject.CreatePrimitive(PrimitiveType.Cube);
            go.name = name;
            Object.DestroyImmediate(go.GetComponent<Collider>());
            go.transform.position = center + Vector3.up * 0.005f;
            go.transform.localScale = size;
            go.GetComponent<Renderer>().sharedMaterial = material;
        }

        public const float RampWidth = 0.8f, RampRise = 0.12f;   // the ball-only slope at the foot of the boards
        public const float BoardHeight = 0.9f, BoardThickness = 0.2f, BoardColliderHeight = 3f, CornerCut = ScriptedFootballBrain.CornerCut;

        /// <summary>
        /// Boards round the pitch, their inner faces on the lines, so the ball bounces back into play: along both touch
        /// lines, along the goal lines beside the goals, across the corners (cut CornerCut metres, so a ball does not
        /// sit in a square corner), and a pocket behind each goal. The visible boards are BoardHeight tall; their
        /// colliders reach BoardColliderHeight (and close the goal mouth above the crossbar). The players pass through
        /// them (HumanoidMatch.playersHitBoards: on contact the walker fell); the brain keeps them clear
        /// (ScriptedFootballBrain.BoardClearance). At the foot of
        /// each board (not across the goal mouths) an invisible ramp, RampWidth wide and rising RampRise to the board,
        /// rolls a ball that came to rest against the board back out (only the ball hits the ramps), so attackers need not
        /// go to the boards for it.
        /// </summary>
        static List<Collider> Boards(out List<Collider> ramps)
        {
            var root = new GameObject("Boards").transform;
            var colliders = new List<Collider>();
            var rampList = new List<Collider>();
            ramps = rampList;
            const string materialPath = HumanoidBuilder.Folder + "/Materials/Boards.physicMaterial";
            var bounce = AssetDatabase.LoadAssetAtPath<PhysicsMaterial>(materialPath);
            if (bounce == null)
            {
                bounce = new PhysicsMaterial("Boards") { bounciness = 0.6f, dynamicFriction = 0.2f, staticFriction = 0.2f,
                                                         bounceCombine = PhysicsMaterialCombine.Average, frictionCombine = PhysicsMaterialCombine.Minimum };
                AssetDatabase.CreateAsset(bounce, materialPath);
            }
            Material look = HumanoidBuilder.Lit("Boards", Palette.Bounds, null, null, 0.3f);
            Material pocket = HumanoidBuilder.Lit("GoalPocket", Palette.GoalBack, null, null, 0.2f);
            float halfL = HumanoidPitch.HalfLength, halfW = HumanoidPitch.HalfWidth, t = BoardThickness, c = CornerCut;
            float goalHalf = PitchDimensions.GoalWidth * 0.5f, depth = PitchDimensions.GoalDepth;

            void Board(string name, Vector3 center, float length, Quaternion rotation, float visible, Material material, float bottom = 0f)
            {
                // local x along the board, z through it; the collider from `bottom` up to BoardColliderHeight
                var go = new GameObject(name);
                go.transform.SetParent(root);
                go.transform.SetPositionAndRotation(new Vector3(center.x, 0f, center.z), rotation);
                if (visible > 0f)
                {
                    var face = GameObject.CreatePrimitive(PrimitiveType.Cube);
                    face.name = "Face";
                    Object.DestroyImmediate(face.GetComponent<Collider>());
                    face.transform.SetParent(go.transform, false);
                    face.transform.localPosition = new Vector3(0f, bottom + visible * 0.5f, 0f);
                    face.transform.localScale = new Vector3(length, visible, t);
                    face.GetComponent<Renderer>().sharedMaterial = material;
                }
                var box = go.AddComponent<BoxCollider>();
                box.center = new Vector3(0f, (bottom + BoardColliderHeight) * 0.5f, 0f);
                box.size = new Vector3(length, BoardColliderHeight - bottom, t);
                box.sharedMaterial = bounce;
                colliders.Add(box);
            }

            void Ramp(Vector3 onLine, float length, Vector3 outward)
            {
                // a thin box whose top rises from the ground RampWidth inside the line to RampRise at the line
                float angle = Mathf.Atan2(RampRise, RampWidth) * Mathf.Rad2Deg, thick = 0.1f;
                Quaternion rotation = Quaternion.LookRotation(outward) * Quaternion.Euler(-angle, 0f, 0f);
                Vector3 top = onLine - outward * (RampWidth * 0.5f) + Vector3.up * (RampRise * 0.5f);
                var go = new GameObject("Ramp");
                go.transform.SetParent(root);
                go.transform.SetPositionAndRotation(top - rotation * Vector3.up * (thick * 0.5f), rotation);
                var box = go.AddComponent<BoxCollider>();
                box.size = new Vector3(length, thick, Mathf.Sqrt(RampWidth * RampWidth + RampRise * RampRise));
                box.sharedMaterial = bounce;
                rampList.Add(box);
            }

            Quaternion alongZ = Quaternion.Euler(0f, 90f, 0f), alongX = Quaternion.identity;
            foreach (float s in new[] { -1f, 1f })
            {
                // touch lines, between the corner cuts
                Board("Touch Board", new Vector3(s * (halfW + t * 0.5f), 0f, 0f), HumanoidPitch.Length - 2f * c, alongZ, BoardHeight, look);
                Ramp(new Vector3(s * halfW, 0f, 0f), HumanoidPitch.Length - 2f * c, new Vector3(s, 0f, 0f));
                foreach (float e in new[] { -1f, 1f })
                {
                    // goal line from the corner cut to the post
                    float from = goalHalf, to = halfW - c;
                    Board("End Board", new Vector3(s * (from + to) * 0.5f, 0f, e * (halfL + t * 0.5f)), to - from, alongX, BoardHeight, look);
                    Ramp(new Vector3(s * (from + to) * 0.5f, 0f, e * halfL), to - from, new Vector3(0f, 0f, e));
                    // the corner: from (s(halfW - c), e halfL) to (s halfW, e(halfL - c)), its inner face on that line
                    Vector3 normal = new Vector3(s, 0f, e).normalized;
                    Vector3 middle = new Vector3(s * (halfW - c * 0.5f), 0f, e * (halfL - c * 0.5f)) + normal * (t * 0.5f);
                    Board("Corner Board", middle, c * Mathf.Sqrt(2f) + t, Quaternion.LookRotation(normal), BoardHeight, look);
                    Ramp(middle - normal * (t * 0.5f), c * Mathf.Sqrt(2f), normal);
                    // goal pocket side
                    Board("Goal Pocket Side", new Vector3(s * (goalHalf + t * 0.5f), 0f, e * (halfL + depth * 0.5f)), depth, alongZ, BoardHeight, pocket);
                }
            }
            foreach (float e in new[] { -1f, 1f })
            {
                Board("Goal Pocket Back", new Vector3(0f, 0f, e * (halfL + depth + t * 0.5f)), PitchDimensions.GoalWidth + 2f * t, alongX, BoardHeight, pocket);
                Board("Above Goal", new Vector3(0f, 0f, e * (halfL + t * 0.5f)), PitchDimensions.GoalWidth, alongX, 0f, null, PitchDimensions.GoalHeight);
            }
            return colliders;
        }

        /// <summary>Two posts and a crossbar on the goal line at z (colliders: the ball can hit the frame; HumanoidMatch.goalFrame lets the players through).</summary>
        static void Goal(float z, Material material, List<Collider> frameColliders)
        {
            var goal = new GameObject(z < 0f ? "Goal Blue" : "Goal Orange").transform;
            float half = PitchDimensions.GoalWidth * 0.5f, h = PitchDimensions.GoalHeight, t = 0.12f;
            foreach (float x in new[] { -half, half })
            {
                var post = GameObject.CreatePrimitive(PrimitiveType.Cube);
                post.name = "Post";
                post.transform.SetParent(goal);
                post.transform.position = new Vector3(x, h * 0.5f, z);
                post.transform.localScale = new Vector3(t, h, t);
                post.GetComponent<Renderer>().sharedMaterial = material;
                frameColliders.Add(post.GetComponent<Collider>());
            }
            var bar = GameObject.CreatePrimitive(PrimitiveType.Cube);
            bar.name = "Crossbar";
            bar.transform.SetParent(goal);
            bar.transform.position = new Vector3(0f, h, z);
            bar.transform.localScale = new Vector3(PitchDimensions.GoalWidth + t, t, t);
            bar.GetComponent<Renderer>().sharedMaterial = material;
            frameColliders.Add(bar.GetComponent<Collider>());
        }

        /// <summary>The kick-training ball: size 5 (0.43 kg, 22 cm).</summary>
        static BallTouch MakeBall()
        {
            var ballGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            ballGo.name = "Ball";
            ballGo.transform.localScale = Vector3.one * 0.22f;
            ballGo.transform.position = new Vector3(0f, 0.11f, 0f);
            ballGo.GetComponent<Renderer>().sharedMaterial = HumanoidBuilder.Lit("KickBall", Palette.Ball, null, null, 0.5f);
            ballGo.GetComponent<SphereCollider>().sharedMaterial =
                AssetDatabase.LoadAssetAtPath<PhysicsMaterial>(HumanoidBuilder.Folder + "/Materials/KickBall.physicMaterial");
            var rb = ballGo.AddComponent<Rigidbody>();
            rb.mass = 0.43f;
            rb.linearDamping = 0.2f;
            rb.angularDamping = 0.8f;
            rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
            return ballGo.AddComponent<BallTouch>();
        }

        /// <summary>
        /// A humanoid from the walker prefab, its training agent replaced by two skills on child objects, each with
        /// its own model: Walk (the steering walker, active) and Kick (the kicker, off until the brain asks for a kick).
        /// </summary>
        static HumanoidPlayer MakePlayer(GameObject prefab, string name, Team team, BallTouch ball, ModelAsset walkModel, ModelAsset kickModel)
        {
            var go = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
            PrefabUtility.UnpackPrefabInstance(go, PrefabUnpackMode.Completely, InteractionMode.AutomatedAction);
            go.name = name;
            var body = go.GetComponent<HumanoidBody>();
            var trained = go.GetComponent<HumanoidAgent>();
            MotionClip[] motions = trained.motions;
            MotionClip stop = trained.stopMotion;
            Object.DestroyImmediate(go.GetComponent<DecisionRequester>());
            Object.DestroyImmediate(trained);
            Object.DestroyImmediate(go.GetComponent<BehaviorParameters>());

            var walkGo = new GameObject("Walk");
            walkGo.transform.SetParent(go.transform, false);
            var walker = walkGo.AddComponent<HumanoidAgent>();
            walker.body = body;
            walker.motions = motions;
            walker.stopMotion = stop;
            walker.Commanded = true;
            Brain(walkGo, HumanoidBuilder.BehaviorName, HumanoidAgent.ObservationSize(body.segments.Count, body.JointedCount), body.ActionCount, walkModel);

            var kickGo = new GameObject("Kick");
            kickGo.transform.SetParent(go.transform, false);
            var kicker = kickGo.AddComponent<HumanoidKickAgent>();
            kicker.body = body;
            kicker.motions = motions;
            kicker.ball = ball;
            kicker.passMotion = AssetDatabase.LoadAssetAtPath<MotionClip>(Motions + "Pass.asset");
            kicker.shotMotion = AssetDatabase.LoadAssetAtPath<MotionClip>(Motions + "Shot.asset");
            kicker.Commanded = true;
            Brain(kickGo, HumanoidBuilder.KickBehaviorName, HumanoidKickAgent.KickObservationSize(body.segments.Count, body.JointedCount), body.ActionCount, kickModel);
            kickGo.SetActive(false);

            var player = go.AddComponent<HumanoidPlayer>();
            player.body = body;
            player.walker = walker;
            player.kicker = kicker;
            player.team = team;
            return player;
        }

        static void Brain(GameObject go, string behavior, int observations, int actions, ModelAsset model)
        {
            var bp = go.GetComponent<BehaviorParameters>();
            bp.BehaviorName = behavior;
            bp.BrainParameters.VectorObservationSize = observations;
            bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(actions);
            bp.Model = model;
            bp.BehaviorType = BehaviorType.InferenceOnly;
            var requester = go.AddComponent<DecisionRequester>();
            requester.DecisionPeriod = 5;                           // 10 decisions per second, as in training
            requester.TakeActionsBetweenDecisions = true;
        }
    }
}
