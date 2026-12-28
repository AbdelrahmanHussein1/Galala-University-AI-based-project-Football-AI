using System.Collections.Generic;
using System.IO;
using TMPro;
using Unity.MLAgents;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UI;

namespace FootballArena
{
    /// <summary>
    /// Watch a whole training at once. Every training scene has one (built by PitchBuilder and HumanoidBuilder).
    ///   Grid view: one small camera per arena or humanoid, all 16 on screen, numbered.
    ///   G toggles grid / single view; Tab or 1-9, 0 picks the one to follow full screen (0 = the 10th).
    ///   P saves a snapshot now.
    /// Snapshots: while a trainer is connected, the screen is saved every few minutes of real time to
    /// training_snapshots/&lt;scene&gt;_&lt;start time&gt;/ at the project root, named by minutes and Academy step, so a run
    /// leaves a visual record (for the report, and to look at without reading logs).
    /// The cameras only render; nothing here touches the simulation. The grid is drawn into one image a few times a
    /// second (gridFps), not every frame: drawing 16 views every frame slowed training by about 40%.
    /// </summary>
    public class TrainingViewer : MonoBehaviour
    {
        [Tooltip("The scene's existing camera: used for the single view.")]
        public Camera mainCamera;
        [Tooltip("What to watch: arena roots (fixed views) or humanoid hips (followed).")]
        public List<Transform> targets = new List<Transform>();
        [Tooltip("Camera position relative to the target.")]
        public Vector3 offset = new Vector3(4f, 1.6f, -3f);
        [Tooltip("Point looked at, relative to the target.")]
        public Vector3 lookOffset = new Vector3(0f, 1f, 0f);
        [Tooltip("Follow a moving target (humanoids), only along the ground; off = fixed views (arenas).")]
        public bool follow = true;
        public bool startInGrid = true;
        [Tooltip("Minutes of real time between snapshots while training; 0 = off.")]
        public float snapshotMinutes = 5f;
        [Tooltip("How often the grid is redrawn, per real second. Lower = faster training.")]
        public float gridFps = 5f;

        public bool InGrid { get; private set; }
        public int Selected { get; private set; }
        public string SnapshotFolder { get; private set; }

        readonly List<Camera> grid = new List<Camera>();
        readonly List<TextMeshProUGUI> labels = new List<TextMeshProUGUI>();
        Canvas canvas;
        TextMeshProUGUI help;
        RenderTexture gridImage;
        RawImage gridDisplay;
        int mainMask;
        float nextGridDraw;
        float nextSnapshot;
        float started;

        void Start()
        {
            if (mainCamera == null) mainCamera = Camera.main;
            var follower = mainCamera != null ? mainCamera.GetComponent<Motor.FollowCamera>() : null;
            if (follower != null) follower.enabled = false;            // this component places the camera now
            if (mainCamera != null) mainCamera.enabled = true;          // always on: in the grid it only clears the screen
            mainMask = mainCamera != null ? mainCamera.cullingMask : ~0;
            targets.RemoveAll(t => t == null);
            BuildGrid();
            started = Time.unscaledTime;
            nextSnapshot = started + 30f;                               // a first picture early on
            string scene = UnityEngine.SceneManagement.SceneManager.GetActiveScene().name;
            string root = Directory.GetParent(Application.dataPath).Parent.FullName;
            SnapshotFolder = Path.Combine(root, "training_snapshots", scene + "_" + System.DateTime.Now.ToString("yyyyMMdd_HHmmss"));
            SetGrid(startInGrid && targets.Count > 1);
        }

        void OnDestroy()
        {
            if (gridImage != null) { gridImage.Release(); Destroy(gridImage); }
        }

        void BuildGrid()
        {
            int n = targets.Count;
            int cols = Mathf.CeilToInt(Mathf.Sqrt(n)), rows = Mathf.CeilToInt(n / (float)Mathf.Max(1, cols));
            var canvasGo = new GameObject("Training Viewer Labels");
            canvasGo.transform.SetParent(transform, false);
            canvas = canvasGo.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = -10;                                  // under the scene's own HUD
            gridImage = new RenderTexture(1920, 1080, 24) { name = "Training Viewer Grid" };
            var displayGo = new GameObject("Grid Image", typeof(RectTransform));
            displayGo.transform.SetParent(canvas.transform, false);
            gridDisplay = displayGo.AddComponent<RawImage>();
            gridDisplay.texture = gridImage;
            gridDisplay.raycastTarget = false;
            var drt = gridDisplay.rectTransform;
            drt.anchorMin = Vector2.zero; drt.anchorMax = Vector2.one;
            drt.offsetMin = Vector2.zero; drt.offsetMax = Vector2.zero;
            for (int i = 0; i < n; i++)
            {
                var go = new GameObject("Grid Camera " + (i + 1).ToString("00"));
                go.transform.SetParent(transform, false);
                var cam = go.AddComponent<Camera>();
                if (mainCamera != null)
                {
                    cam.clearFlags = mainCamera.clearFlags;
                    cam.backgroundColor = mainCamera.backgroundColor;
                    cam.fieldOfView = mainCamera.fieldOfView;
                    cam.nearClipPlane = mainCamera.nearClipPlane;
                    cam.farClipPlane = mainCamera.farClipPlane;
                    cam.cullingMask = mainCamera.cullingMask;
                }
                int col = i % cols, row = i / cols;
                cam.rect = new Rect(col / (float)cols, 1f - (row + 1) / (float)rows, 1f / cols, 1f / rows);
                cam.depth = -5;
                cam.targetTexture = gridImage;                          // drawn into the grid image, not the screen
                cam.enabled = false;
                grid.Add(cam);

                var label = NewText("Label " + (i + 1), 22f, TextAlignmentOptions.TopLeft);
                var rt = label.rectTransform;
                rt.anchorMin = new Vector2(cam.rect.xMin, cam.rect.yMin);
                rt.anchorMax = new Vector2(cam.rect.xMax, cam.rect.yMax);
                rt.offsetMin = new Vector2(8f, 4f);
                rt.offsetMax = new Vector2(-8f, -4f);
                label.text = (i + 1).ToString();
                labels.Add(label);
            }
            help = NewText("Help", 16f, TextAlignmentOptions.BottomRight);
            help.rectTransform.anchorMin = Vector2.zero;
            help.rectTransform.anchorMax = Vector2.one;
            help.rectTransform.offsetMin = new Vector2(8f, 6f);
            help.rectTransform.offsetMax = new Vector2(-10f, -6f);
        }

        TextMeshProUGUI NewText(string name, float size, TextAlignmentOptions align)
        {
            var go = new GameObject(name, typeof(RectTransform));
            go.transform.SetParent(canvas.transform, false);
            var t = go.AddComponent<TextMeshProUGUI>();
            t.fontSize = size;
            t.alignment = align;
            t.color = new Color(1f, 1f, 1f, 0.85f);
            t.raycastTarget = false;
            return t;
        }

        /// <summary>Grid view (all targets) or single view (the selected one, full screen).</summary>
        public void SetGrid(bool on)
        {
            InGrid = on && grid.Count > 0;
            foreach (Camera c in grid) c.enabled = false;
            foreach (var l in labels) l.enabled = InGrid;
            if (gridDisplay != null) gridDisplay.enabled = InGrid;
            if (mainCamera != null) mainCamera.cullingMask = InGrid ? 0 : mainMask;   // grid: the main camera draws nothing
            nextGridDraw = 0f;                                                          // redraw at once
            help.text = InGrid ? "G single view   Tab / 1-9 follow one   P snapshot"
                               : $"following {Selected + 1}   G grid   Tab next   P snapshot";
        }

        public void Select(int index)
        {
            if (targets.Count == 0) return;
            Selected = ((index % targets.Count) + targets.Count) % targets.Count;
            // football: the scoreboard shows the arena being followed
            var match = targets[Selected].GetComponent<MatchManager>();
            var scoreboard = FindAnyObjectByType<ScoreboardHud>();
            if (match != null && scoreboard != null) scoreboard.manager = match;
            SetGrid(false);
        }

        void Update()
        {
            Keyboard k = Keyboard.current;
            if (k != null)
            {
                if (k.gKey.wasPressedThisFrame) SetGrid(!InGrid);
                if (k.tabKey.wasPressedThisFrame) Select(Selected + 1);
                Key[] digits = { Key.Digit1, Key.Digit2, Key.Digit3, Key.Digit4, Key.Digit5, Key.Digit6, Key.Digit7, Key.Digit8, Key.Digit9, Key.Digit0 };
                for (int i = 0; i < digits.Length && i < targets.Count; i++)
                    if (k[digits[i]].wasPressedThisFrame) Select(i);
                if (k.pKey.wasPressedThisFrame) Snapshot();
            }
            bool training = Academy.IsInitialized && Academy.Instance.IsCommunicatorOn;
            if (snapshotMinutes > 0f && training && Time.unscaledTime >= nextSnapshot)
            {
                nextSnapshot = Time.unscaledTime + snapshotMinutes * 60f;
                Snapshot();
            }
        }

        void LateUpdate()
        {
            for (int i = 0; i < grid.Count; i++) Place(grid[i].transform, targets[i]);
            // the grid cameras are switched on for one frame a few times a second; the image keeps the last drawing
            bool draw = InGrid && Time.unscaledTime >= nextGridDraw;
            if (draw) nextGridDraw = Time.unscaledTime + 1f / Mathf.Max(0.5f, gridFps);
            foreach (Camera c in grid) c.enabled = draw;
            if (mainCamera != null && !InGrid && targets.Count > 0) Place(mainCamera.transform, targets[Selected]);
        }

        /// <summary>Put a camera at the offset from its target, looking at it.</summary>
        void Place(Transform cam, Transform target)
        {
            if (target == null) return;
            Vector3 focus = target.position;
            if (follow) focus.y = 0f;                                   // follow along the ground, not up and down
            cam.position = focus + offset;
            cam.LookAt(focus + lookOffset);
        }

        /// <summary>Save what the Game view shows now (both views, with the HUD).</summary>
        public string Snapshot()
        {
            Directory.CreateDirectory(SnapshotFolder);
            int minutes = Mathf.RoundToInt((Time.unscaledTime - started) / 60f);
            long step = Academy.IsInitialized ? Academy.Instance.TotalStepCount : 0;
            string path = Path.Combine(SnapshotFolder, $"{minutes:0000}min_step{step:000000000}.png");
            ScreenCapture.CaptureScreenshot(path);
            return path;
        }
    }
}
