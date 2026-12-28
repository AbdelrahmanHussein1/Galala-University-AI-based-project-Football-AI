using System.Collections;
using NUnit.Framework;
using Unity.MLAgents;
using UnityEngine;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    /// <summary>Spawns a fresh Arena prefab for every test and removes it afterwards.</summary>
    public abstract class ArenaTestBase
    {
        protected const string PrefabPath = "Assets/Arena/Prefabs/Arena.prefab";

        protected GameObject root;
        protected MatchManager m;

        [SetUp]
        public void SetUp()
        {
            Spawn(Vector3.zero, Quaternion.identity);
        }

        [TearDown]
        public void TearDown()
        {
            if (root != null) Object.DestroyImmediate(root);
        }

        protected void Spawn(Vector3 position, Quaternion rotation)
        {
            if (root != null) Object.DestroyImmediate(root);
            GameObject prefab = null;
#if UNITY_EDITOR
            prefab = UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);   // Play Mode tests run inside the Editor
#endif
            Assert.IsNotNull(prefab, "Arena prefab missing at " + PrefabPath);
            root = Object.Instantiate(prefab, position, rotation);
            m = root.GetComponent<MatchManager>();
            m.beginOnStart = false;
            m.autoRestart = false;            // tests look at the final state of a match
            m.driveWithFixedUpdate = false;   // tests advance the clock themselves
            AddViewerCamera();
            // Agents only act when a test gives them an action. Disabling a DecisionRequester is not enough:
            // it subscribes to the Academy in Awake and only unsubscribes when destroyed.
            foreach (var requester in root.GetComponentsInChildren<DecisionRequester>()) Object.DestroyImmediate(requester);
        }

        /// <summary>
        /// Unity runs tests in an empty scene with no camera, so the Game view would say "No cameras rendering".
        /// A camera and a light under the arena let you watch the tests happen. They go away with the arena.
        /// </summary>
        void AddViewerCamera()
        {
            var camGo = new GameObject("Test Camera");
            camGo.transform.SetParent(root.transform, false);
            camGo.transform.localPosition = new Vector3(0f, 22f, -18.5f);
            camGo.transform.LookAt(root.transform.TransformPoint(new Vector3(0f, 0f, -1.5f)));
            var cam = camGo.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = Palette.Night;
            cam.fieldOfView = 50f;

            var lightGo = new GameObject("Test Light");
            lightGo.transform.SetParent(root.transform, false);
            lightGo.transform.localRotation = Quaternion.Euler(50f, -30f, 0f);
            var light = lightGo.AddComponent<Light>();
            light.type = LightType.Directional;
            light.color = Palette.KeyLight;
            light.intensity = 1.1f;
        }

        protected void PlaceBall(float x, float y, float z)
        {
            m.ball.ResetTo(m.transform.TransformPoint(new Vector3(x, y, z)));
        }

        protected static IEnumerator WaitFixed(int steps)
        {
            for (int i = 0; i < steps; i++) yield return new WaitForFixedUpdate();
        }

        protected Vector3 Local(Transform t) => m.transform.InverseTransformPoint(t.position);
    }
}
