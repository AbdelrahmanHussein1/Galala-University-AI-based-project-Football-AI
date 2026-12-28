using System.Collections;
using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    /// <summary>The training viewer: one camera per target in a grid, and a single view that follows one.</summary>
    public class TrainingViewerTests
    {
        readonly List<GameObject> made = new List<GameObject>();
        TrainingViewer viewer;
        Camera main;

        [SetUp]
        public void SetUp()
        {
            var camGo = new GameObject("Main");
            made.Add(camGo);
            main = camGo.AddComponent<Camera>();
            var targets = new List<Transform>();
            for (int i = 0; i < 16; i++)
            {
                var t = new GameObject("Target " + i);
                t.transform.position = new Vector3(i * 30f, 0f, 0f);
                made.Add(t);
                targets.Add(t.transform);
            }
            var v = new GameObject("Viewer");
            made.Add(v);
            viewer = v.AddComponent<TrainingViewer>();
            viewer.mainCamera = main;
            viewer.targets = targets;
            viewer.follow = false;
            viewer.offset = new Vector3(0f, 10f, -10f);
            viewer.lookOffset = Vector3.zero;
            viewer.snapshotMinutes = 0f;                    // no files from tests
        }

        [TearDown]
        public void TearDown()
        {
            foreach (var go in made) Object.DestroyImmediate(go);
            made.Clear();
        }

        [UnityTest]
        public IEnumerator Grid_HasOneCameraPerTarget_TilingTheScreen()
        {
            yield return null;
            Assert.IsTrue(viewer.InGrid);
            Assert.AreEqual(0, main.cullingMask, "in the grid the main camera draws nothing (it only keeps the screen alive)");
            var cams = viewer.GetComponentsInChildren<Camera>(true);
            Assert.AreEqual(16, cams.Length);
            float area = 0f;
            foreach (Camera c in cams) { Assert.IsNotNull(c.targetTexture, "drawn into the grid image"); area += c.rect.width * c.rect.height; }
            Assert.AreEqual(1f, area, 1e-4f, "4 x 4 cells cover the screen exactly");
            yield return null;
            Assert.Less(Vector3.Distance(cams[5].transform.position, new Vector3(150f, 10f, -10f)), 1e-3f, "cell 6 watches target 6");
        }

        [UnityTest]
        public IEnumerator Grid_IsRedrawnOnlyAFewTimesASecond()
        {
            viewer.gridFps = 5f;
            yield return null;
            int drawn = 0, frames = 0;
            float until = Time.unscaledTime + 1f;
            while (Time.unscaledTime < until)
            {
                yield return null;
                frames++;
                foreach (Camera c in viewer.GetComponentsInChildren<Camera>(true)) if (c.enabled) { drawn++; break; }
            }
            Assert.That(drawn, Is.InRange(3, 7), $"about 5 redraws in a second ({frames} frames)");
        }

        [UnityTest]
        public IEnumerator Select_FollowsOneTarget_FullScreen_AndGBringsTheGridBack()
        {
            yield return null;
            viewer.Select(5);
            yield return null;
            Assert.IsFalse(viewer.InGrid);
            Assert.IsTrue(main.enabled);
            Assert.AreNotEqual(0, main.cullingMask, "the single view draws the scene again");
            Assert.Less(Vector3.Distance(main.transform.position, new Vector3(150f, 10f, -10f)), 1e-3f);
            foreach (Camera c in viewer.GetComponentsInChildren<Camera>(true)) Assert.IsFalse(c.enabled, "grid cameras idle");
            viewer.Select(17);
            Assert.AreEqual(1, viewer.Selected, "wraps around");
            viewer.SetGrid(true);
            Assert.IsTrue(viewer.InGrid);
            Assert.AreEqual(0, main.cullingMask);
        }
    }
}
