using System.Collections;
using FootballArena.Visual;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.Rendering.Universal;
using UnityEngine.SceneManagement;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    /// <summary>
    /// The stadium look (sunny afternoon, stands, crowd) is purely visual and switchable: StadiumLook.Enabled.
    /// The first tests build a small scene in code (so they do not depend on the saved match scene); the last one checks the real scene.
    /// </summary>
    public class StadiumTests
    {
        GameObject lightGo, cameraGo, groundGo, root, controllerGo;
        Material plainMaterial, lookMaterial, crowdMaterial;
        static readonly Color PlainSun = new Color(0.9f, 0.94f, 1f);

        // the scene's render settings survive the tests (the controller changes them): put them back
        UnityEngine.Rendering.AmbientMode ambientMode; Color ambientSky, ambientEquator, ambientGround, fogColor; float ambientIntensity, fogDensity; bool fog; Material skybox; Light sunSetting;
        UnityEngine.FogMode fogMode;

        [SetUp]
        public void SetUp()
        {
            ambientMode = RenderSettings.ambientMode; ambientSky = RenderSettings.ambientSkyColor; ambientEquator = RenderSettings.ambientEquatorColor;
            ambientGround = RenderSettings.ambientGroundColor; ambientIntensity = RenderSettings.ambientIntensity; fog = RenderSettings.fog;
            fogColor = RenderSettings.fogColor; fogDensity = RenderSettings.fogDensity; fogMode = RenderSettings.fogMode; skybox = RenderSettings.skybox; sunSetting = RenderSettings.sun;
            StadiumLook.Enabled = true;
        }

        [TearDown]
        public void TearDown()
        {
            StadiumLook.Enabled = true;                                   // statics survive Play sessions: leave the default
            foreach (var go in new[] { lightGo, cameraGo, groundGo, root, controllerGo }) if (go != null) Object.DestroyImmediate(go);
            foreach (var m in new[] { plainMaterial, lookMaterial, crowdMaterial }) if (m != null) Object.DestroyImmediate(m);
            lightGo = cameraGo = groundGo = root = controllerGo = null;
            RenderSettings.ambientMode = ambientMode; RenderSettings.ambientSkyColor = ambientSky; RenderSettings.ambientEquatorColor = ambientEquator;
            RenderSettings.ambientGroundColor = ambientGround; RenderSettings.ambientIntensity = ambientIntensity; RenderSettings.fog = fog;
            RenderSettings.fogColor = fogColor; RenderSettings.fogDensity = fogDensity; RenderSettings.fogMode = fogMode; RenderSettings.skybox = skybox; RenderSettings.sun = sunSetting;
        }

        /// <summary>A key light, a camera, a ground and a Stadium root with a crowd, wired to a StadiumLookController.</summary>
        StadiumLookController Build()
        {
            lightGo = new GameObject("Key Light");
            var light = lightGo.AddComponent<Light>();
            light.type = LightType.Directional;
            light.color = PlainSun;
            light.intensity = 1.2f;
            light.shadows = LightShadows.Soft;
            lightGo.transform.rotation = Quaternion.Euler(50f, -30f, 0f);

            cameraGo = new GameObject("Main Camera") { tag = "MainCamera" };
            var cam = cameraGo.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = Palette.Night;
            cameraGo.AddComponent<UniversalAdditionalCameraData>().renderPostProcessing = false;

            plainMaterial = new Material(Shader.Find("Universal Render Pipeline/Lit")) { name = "plain" };
            lookMaterial = new Material(Shader.Find("Universal Render Pipeline/Lit")) { name = "look" };
            groundGo = GameObject.CreatePrimitive(PrimitiveType.Cube);
            groundGo.name = "Ground";
            groundGo.GetComponent<Renderer>().sharedMaterial = plainMaterial;

            root = new GameObject("Stadium");
            root.SetActive(false);                                        // like a scene being loaded: the fields are set before OnEnable
            var shader = Shader.Find("Stadium/CrowdInstanced");
            Assert.IsNotNull(shader, "The crowd shader is missing");
            crowdMaterial = new Material(shader);
            var crowdGo = new GameObject("Crowd");
            crowdGo.transform.SetParent(root.transform, false);
            var crowd = crowdGo.AddComponent<CrowdRenderer>();
            crowd.material = crowdMaterial;
            crowd.rows = new[]
            {
                new CrowdRenderer.SeatRow { start = new Vector3(-5f, 1f, 8f), end = new Vector3(5f, 1f, 8f), yawDegrees = 180f, tier = 0 },
                new CrowdRenderer.SeatRow { start = new Vector3(-5f, 1.4f, 8.85f), end = new Vector3(5f, 1.4f, 8.85f), yawDegrees = 180f, tier = 1 },
            };
            crowd.tiers = 2;

            controllerGo = new GameObject("Stadium Look");
            controllerGo.SetActive(false);
            var c = controllerGo.AddComponent<StadiumLookController>();
            c.stadium = root;
            c.sun = light;
            c.viewCamera = cam;
            c.swaps = new[] { new StadiumLookController.MaterialSwap { renderer = groundGo.GetComponent<Renderer>(), plain = plainMaterial, look = lookMaterial } };
            c.plainLight = new StadiumLookController.LightSet
            {
                sunColor = PlainSun, sunIntensity = 1.2f, sunEuler = new Vector3(50f, -30f, 0f), shadows = LightShadows.Soft, shadowStrength = 1f,
                ambientMode = UnityEngine.Rendering.AmbientMode.Trilight, ambientSky = Palette.AmbientSky, ambientEquator = Palette.AmbientEquator, ambientGround = Palette.AmbientGround,
                ambientIntensity = 1f, fog = false, fogColor = Color.gray, fogDensity = 0.01f,
            };
            c.lookLight = c.plainLight;
            c.lookLight.sunColor = new Color(1f, 0.93f, 0.82f);
            c.lookLight.sunIntensity = 1.7f;
            c.lookLight.sunEuler = new Vector3(38f, 52f, 0f);
            c.lookLight.ambientMode = UnityEngine.Rendering.AmbientMode.Trilight;
            c.lookLight.fog = true;
            c.plainCamera = new StadiumLookController.CameraSet { clearFlags = CameraClearFlags.SolidColor, background = Palette.Night, postProcessing = false, antialiasing = AntialiasingMode.None };
            c.lookCamera = new StadiumLookController.CameraSet { clearFlags = CameraClearFlags.Skybox, background = Palette.Night, postProcessing = true, antialiasing = AntialiasingMode.SubpixelMorphologicalAntiAliasing };
            controllerGo.SetActive(true);                                 // OnEnable applies the look: the root is switched on
            return c;
        }

        [Test]
        public void StadiumLayerCollidesWithNothing()
        {
            int layer = StadiumLook.Layer;
            Assert.GreaterOrEqual(layer, 0, "The project has no \"Stadium\" layer");
            for (int other = 0; other < 32; other++)
                Assert.IsTrue(Physics.GetIgnoreLayerCollision(layer, other), "Stadium layer collides with layer " + other + " (" + LayerMask.LayerToName(other) + ")");
        }

        [UnityTest]
        public IEnumerator SwitchingOffRestoresThePlainLook()
        {
            var c = Build();
            yield return null;
            Assert.IsTrue(root.activeSelf);
            Assert.AreSame(lookMaterial, groundGo.GetComponent<Renderer>().sharedMaterial);
            Assert.AreEqual(CameraClearFlags.Skybox, cameraGo.GetComponent<Camera>().clearFlags);
            Assert.IsTrue(cameraGo.GetComponent<UniversalAdditionalCameraData>().renderPostProcessing);
            Assert.AreEqual(1.7f, lightGo.GetComponent<Light>().intensity, 1e-4f);
            Assert.IsTrue(UnityEngine.RenderSettings.fog);

            StadiumLook.Enabled = false;
            yield return null;
            Assert.IsFalse(root.activeSelf, "the Stadium root must be off");
            Assert.AreSame(plainMaterial, groundGo.GetComponent<Renderer>().sharedMaterial, "the old ground material must come back");
            var cam = cameraGo.GetComponent<Camera>();
            Assert.AreEqual(CameraClearFlags.SolidColor, cam.clearFlags);
            Assert.AreEqual(Palette.Night, cam.backgroundColor);
            Assert.IsFalse(cameraGo.GetComponent<UniversalAdditionalCameraData>().renderPostProcessing, "no post-processing when off");
            var light = lightGo.GetComponent<Light>();
            Assert.AreEqual(1.2f, light.intensity, 1e-4f);
            Assert.AreEqual(PlainSun, light.color);
            Assert.AreEqual(Quaternion.Euler(50f, -30f, 0f).eulerAngles.y, light.transform.rotation.eulerAngles.y, 1e-3f);
            Assert.IsFalse(UnityEngine.RenderSettings.fog);
            Assert.AreEqual(UnityEngine.Rendering.AmbientMode.Trilight, UnityEngine.RenderSettings.ambientMode);

            StadiumLook.Enabled = true;                                  // and back on
            yield return null;
            Assert.IsTrue(root.activeSelf);
            Assert.AreSame(lookMaterial, groundGo.GetComponent<Renderer>().sharedMaterial);
            Assert.IsNotNull(c);
        }

        [UnityTest]
        public IEnumerator CrowdIsDrawnOnlyWhenTheLookIsOn()
        {
            Build();
            yield return null;
            int on = StadiumLook.CrowdInstances;
            Assert.Greater(on, 0, "no fans while the look is on");
            Assert.AreEqual(on, root.GetComponentInChildren<CrowdRenderer>().InstanceCount);
            StadiumLook.Enabled = false;
            yield return null;
            Assert.AreEqual(0, StadiumLook.CrowdInstances, "fans drawn while the look is off");
            StadiumLook.Enabled = true;
            yield return null;
            Assert.AreEqual(on, StadiumLook.CrowdInstances, "the crowd must come back the same");
        }

        [UnityTest]
        public IEnumerator NothingUnderTheStadiumHasACollider()
        {
            Build();
            yield return null;
            Assert.AreEqual(0, root.GetComponentsInChildren<Collider>(true).Length);
        }

#if UNITY_EDITOR
        /// <summary>The saved match scene itself: a Stadium root with no collider on the Stadium layer, a crowd, and the switch.</summary>
        [UnityTest]
        public IEnumerator MatchSceneHasAStadiumWithoutColliders()
        {
            var load = UnityEditor.SceneManagement.EditorSceneManager.LoadSceneInPlayMode("Assets/Scenes/HumanoidMatch.unity", new LoadSceneParameters(LoadSceneMode.Single));
            yield return load;
            yield return null;
            var stadium = GameObject.Find("Stadium");
            Assert.IsNotNull(stadium, "HumanoidMatch.unity has no Stadium root: run Football Arena > Build Stadium Look");
            Assert.AreEqual(StadiumLook.Layer, stadium.layer);
            Assert.AreEqual(0, stadium.GetComponentsInChildren<Collider>(true).Length, "the stadium look must not add colliders");
            Assert.IsNotNull(Object.FindAnyObjectByType<StadiumLookController>());
            Assert.Greater(StadiumLook.CrowdInstances, 1000, "a crowd of thousands");
            StadiumLook.Enabled = false;
            yield return null;
            Assert.IsFalse(stadium.activeSelf);
            Assert.AreEqual(0, StadiumLook.CrowdInstances);
            Assert.AreEqual(CameraClearFlags.SolidColor, Camera.main.clearFlags);
            StadiumLook.Enabled = true;
            yield return null;
            Assert.IsTrue(stadium.activeSelf);
            Assert.Greater(StadiumLook.CrowdInstances, 1000);
        }
#endif
    }
}
