using System;
using FootballArena.Motor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

namespace FootballArena.Visual
{
    /// <summary>
    /// Applies the stadium look, or the plain look that the match scene had before it, according to StadiumLook.Enabled: on scene load,
    /// when the component is enabled, and whenever StadiumLook.Refresh() is called. It is not under the "Stadium" root (that is switched
    /// off with the look), and it keeps both sets of values in the scene, so the plain look is restored exactly: the old materials of the
    /// ground, lines and goal frames, the key light, the ambient light, the fog, the skybox, and the camera's background and
    /// post-processing. Nothing here touches physics, the match or the players.
    /// </summary>
    public class StadiumLookController : MonoBehaviour
    {
        [Serializable]
        public struct MaterialSwap
        {
            public Renderer renderer;
            public Material plain, look;
        }

        [Serializable]
        public struct LightSet
        {
            public Color sunColor;
            public float sunIntensity;
            public Vector3 sunEuler;
            public LightShadows shadows;
            public float shadowStrength;
            public AmbientMode ambientMode;
            public Color ambientSky, ambientEquator, ambientGround;
            public float ambientIntensity;
            public Material skybox;
            public bool fog;
            public Color fogColor;
            public float fogDensity;
        }

        [Serializable]
        public struct CameraSet
        {
            public CameraClearFlags clearFlags;
            public Color background;
            public bool postProcessing;
            public AntialiasingMode antialiasing;
            public Vector3 overviewPosition;   // BroadcastCamera.overviewPosition: the look has stands round the pitch, so the overview camera sits above the open stand
        }

        public GameObject stadium;                 // the root "Stadium": stands, roofs, surfaces, crowd, volume
        public Light sun;                          // "Key Light"
        public Camera viewCamera;                  // "Main Camera"
        public MaterialSwap[] swaps = new MaterialSwap[0];
        public LightSet plainLight, lookLight;
        public CameraSet plainCamera, lookCamera;

        void OnEnable()
        {
            StadiumLook.Changed += Apply;
            Apply();
        }

        void OnDisable()
        {
            StadiumLook.Changed -= Apply;
        }

        public void Apply()
        {
            bool on = StadiumLook.Enabled;
            if (stadium != null && stadium.activeSelf != on) stadium.SetActive(on);
            foreach (MaterialSwap s in swaps)
            {
                if (s.renderer == null) continue;
                Material m = on ? s.look : s.plain;
                if (m != null && s.renderer.sharedMaterial != m) s.renderer.sharedMaterial = m;
            }

            LightSet l = on ? lookLight : plainLight;
            if (sun != null)
            {
                sun.color = l.sunColor;
                sun.intensity = l.sunIntensity;
                sun.transform.rotation = Quaternion.Euler(l.sunEuler);
                sun.shadows = l.shadows;
                sun.shadowStrength = l.shadowStrength;
                RenderSettings.sun = on ? sun : null;
            }
            RenderSettings.skybox = l.skybox;
            RenderSettings.ambientMode = l.ambientMode;
            RenderSettings.ambientSkyColor = l.ambientSky;
            RenderSettings.ambientEquatorColor = l.ambientEquator;
            RenderSettings.ambientGroundColor = l.ambientGround;
            RenderSettings.ambientIntensity = l.ambientIntensity;
            RenderSettings.fog = l.fog;
            RenderSettings.fogMode = FogMode.ExponentialSquared;
            RenderSettings.fogColor = l.fogColor;
            RenderSettings.fogDensity = l.fogDensity;
            if (on) DynamicGI.UpdateEnvironment();

            Camera cam = viewCamera != null ? viewCamera : Camera.main;
            if (cam != null)
            {
                CameraSet c = on ? lookCamera : plainCamera;
                cam.clearFlags = c.clearFlags;
                cam.backgroundColor = c.background;
                var data = cam.GetUniversalAdditionalCameraData();
                data.renderPostProcessing = c.postProcessing;
                data.antialiasing = c.antialiasing;
                var broadcast = cam.GetComponent<BroadcastCamera>();
                if (broadcast != null && c.overviewPosition != Vector3.zero) broadcast.overviewPosition = c.overviewPosition;
            }
        }
    }
}
