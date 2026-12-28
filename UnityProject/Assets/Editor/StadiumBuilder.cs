using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using FootballArena.Visual;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.SceneManagement;

namespace FootballArena.EditorTools
{
    /// <summary>
    /// Builds the stadium look into the open match scene (Football Arena > Build Stadium Look, or StadiumBuilder.Apply(scene)): striped,
    /// textured grass, markings, goal nets, advertising boards, four tiers of stands with a roof, dugouts, floodlight masts, a crowd, a
    /// sunny afternoon (sun, procedural sky, fog) and post-processing. It is idempotent: it deletes what it built before and builds it again.
    /// HumanoidMatchBuilder.BuildScene calls it at the end, so rebuilt scenes keep the look.
    ///
    /// The look is purely visual. Everything it adds is under one root, "Stadium" (layer "Stadium"), has no collider, and that layer is
    /// excluded from every collision. The ground, boards, ramps and goal frame keep their colliders and physics materials; only the
    /// materials of the ground, the lines and the goal frames are swapped (and swapped back by StadiumLookController when the look is off).
    /// </summary>
    public static class StadiumBuilder
    {
        public const string RootName = "Stadium", ControllerName = "Stadium Look";
        const string Arena = "Assets/Arena";
        const string MaterialFolder = Arena + "/Materials/Stadium", MeshFolder = Arena + "/Meshes/Stadium", ShaderPath = Arena + "/Shaders/StadiumCrowd.shader";
        const string VolumePath = "Assets/Settings/StadiumVolume.asset";

        // The sun of a sunny afternoon, from behind the broadcast camera's right shoulder: long soft shadows across the pitch.
        public static readonly Vector3 SunEuler = new Vector3(38f, 52f, 0f);
        public static readonly Color SunColor = new Color(1f, 0.93f, 0.82f);
        public const float SunIntensity = 1.7f;

        // The stands: tiers on all four sides, mitred at the corners; a wall below the first tier, a wall behind the last, a roof over the back.
        public const float StandGap = 3.5f, Tread = 0.85f, Riser = 0.42f, BaseHeight = 1.0f;
        public const int Tiers = 12, RoofFromTier = 8, NearSide = 1;   // NearSide: index of the side x < 0 in Corners()
        public const float RoofClearance = 3.8f, RoofOverhang = 1.5f, RoofRise = 1.3f;

        [MenuItem("Football Arena/Build Stadium Look")]
        public static void BuildMenu() { Debug.Log(BuildAndSave(false)); }

        [MenuItem("Football Arena/Build Stadium Look (regenerate textures)")]
        public static void BuildForceMenu() { Debug.Log(BuildAndSave(true)); }

        /// <summary>Applies the look to the open scene and saves it.</summary>
        public static string BuildAndSave(bool regenerateTextures)
        {
            Scene scene = EditorSceneManager.GetActiveScene();
            string result = Apply(scene, regenerateTextures);
            EditorSceneManager.SaveScene(scene);
            AssetDatabase.SaveAssets();
            return result + " Saved " + scene.path + ".";
        }

        // ------------------------------------------------------------------------------------------------------------------
        public static string Apply(Scene scene, bool regenerateTextures = false)
        {
            if (!scene.IsValid() || !scene.isLoaded) return "No open scene.";
            if (EditorSceneManager.GetActiveScene() != scene) EditorSceneManager.SetActiveScene(scene);
            int layer = EnsureStadiumLayer();

            var ground = FindIn(scene, "Ground");
            var camera = Camera.main != null && Camera.main.gameObject.scene == scene ? Camera.main : UnityEngine.Object.FindObjectsByType<Camera>().FirstOrDefault(c => c.gameObject.scene == scene);
            var sun = FindIn(scene, "Key Light");
            if (ground == null || camera == null || sun == null) return "The scene has no Ground, Key Light or camera: not a match scene.";
            var sunLight = sun.GetComponent<Light>();

            // what the scene looked like before: kept from an earlier build when there is one
            var oldController = scene.GetRootGameObjects().Select(g => g.GetComponent<StadiumLookController>()).FirstOrDefault(c => c != null);
            StadiumLookController.LightSet plainLight; StadiumLookController.CameraSet plainCamera;
            var plainMaterials = new Dictionary<Renderer, Material>();
            if (oldController != null)
            {
                plainLight = oldController.plainLight;
                plainCamera = oldController.plainCamera;
                foreach (var s in oldController.swaps) if (s.renderer != null) plainMaterials[s.renderer] = s.plain;
            }
            else
            {
                plainLight = CaptureLight(sunLight);
                var cameraData = camera.GetUniversalAdditionalCameraData();
                var bc = camera.GetComponent<FootballArena.Motor.BroadcastCamera>();
                plainCamera = new StadiumLookController.CameraSet { clearFlags = camera.clearFlags, background = camera.backgroundColor, postProcessing = cameraData.renderPostProcessing, antialiasing = cameraData.antialiasing, overviewPosition = bc != null ? bc.overviewPosition : Vector3.zero };
            }
            foreach (var go in scene.GetRootGameObjects().Where(g => g.name == RootName || g.name == ControllerName).ToList()) UnityEngine.Object.DestroyImmediate(go);

            Directory.CreateDirectory(MaterialFolder);
            Directory.CreateDirectory(MeshFolder);
            AssetDatabase.Refresh();
            var tex = StadiumTextures.Generate(regenerateTextures);
            var mats = MakeMaterials(tex);

            float halfW = HumanoidPitch.HalfWidth, halfL = HumanoidPitch.HalfLength;
            var root = new GameObject(RootName) { layer = layer };
            Transform parent = root.transform;

            // ---- the pitch
            Add(parent, "Pitch Surface", PitchSurfaceMesh(halfW, halfL), mats["Grass"], layer);
            Add(parent, "Pitch Markings", MarkingsMesh(halfW, halfL), mats["Lines"], layer, ShadowCastingMode.Off);
            foreach (float e in new[] { -1f, 1f })
            {
                foreach (float x in new[] { -1f, 1f })
                    Add(parent, "Goal Wear", Quad(new Vector3(x * 1.8f, 0.0065f, e * (halfL - 2.2f)), 3.4f, 3.0f), mats["Wear"], layer, ShadowCastingMode.Off);
                Add(parent, "Goal Net", NetMesh(e * halfL, e), mats["Net"], layer, ShadowCastingMode.Off, false);
            }
            Add(parent, "Outer Ground", Quad(new Vector3(0f, -0.06f, 0f), 700f, 700f, 175f), mats["Outer"], layer, ShadowCastingMode.Off);
            Add(parent, "Pitch Ads", PitchAdsMesh(scene), mats["Led"], layer, ShadowCastingMode.Off);

            // ---- the stands
            var rows = new List<CrowdRenderer.SeatRow>();
            Mesh standMesh = StandMesh(halfW, halfL, rows);
            Add(parent, "Stands", standMesh, new[] { mats["Concrete"], mats["Led"] }, layer);
            Add(parent, "Stand Walls", WallMesh(halfW, halfL), mats["WallConcrete"], layer);
            Add(parent, "Roof", RoofMesh(halfW, halfL), new[] { mats["RoofTop"], mats["RoofUnder"] }, layer, ShadowCastingMode.TwoSided);
            BuildDugouts(parent, halfW, mats, layer);
            BuildMasts(parent, halfW, halfL, mats, layer);

            // ---- the crowd
            var crowdGo = new GameObject("Crowd") { layer = layer };
            crowdGo.transform.SetParent(parent, false);
            var crowd = crowdGo.AddComponent<CrowdRenderer>();
            crowd.material = mats["Crowd"];
            crowd.rows = rows.ToArray();
            crowd.tiers = Tiers;
            crowd.halfLength = halfL;
            float outer = Mathf.Max(halfW, halfL) + StandGap + Tiers * Tread + RoofOverhang + 2f;
            crowd.bounds = new Bounds(new Vector3(0f, 6f, 0f), new Vector3(outer * 2f, 14f, outer * 2f));

            // ---- post-processing
            var volumeGo = new GameObject("Stadium Volume") { layer = 0 };   // on Default: the camera's volume mask sees it
            volumeGo.transform.SetParent(parent, false);
            var volume = volumeGo.AddComponent<Volume>();
            volume.isGlobal = true;
            volume.sharedProfile = MakeVolumeProfile();

            foreach (Transform t in root.GetComponentsInChildren<Transform>(true))
            {
                t.gameObject.layer = t == volumeGo.transform ? 0 : layer;
                if (t.GetComponent<MeshRenderer>() != null) GameObjectUtility.SetStaticEditorFlags(t.gameObject, StaticEditorFlags.BatchingStatic);
            }
            foreach (var c in root.GetComponentsInChildren<Collider>(true)) UnityEngine.Object.DestroyImmediate(c);   // there should be none

            // ---- the controller, with the plain look and the look
            var controllerGo = new GameObject(ControllerName);
            SceneManager.MoveGameObjectToScene(controllerGo, scene);
            var controller = controllerGo.AddComponent<StadiumLookController>();
            controller.stadium = root;
            controller.sun = sunLight;
            controller.viewCamera = camera;
            controller.plainLight = plainLight;
            controller.plainCamera = plainCamera;
            controller.lookLight = new StadiumLookController.LightSet
            {
                sunColor = SunColor, sunIntensity = SunIntensity, sunEuler = SunEuler, shadows = LightShadows.Soft, shadowStrength = 0.85f,
                ambientMode = UnityEngine.Rendering.AmbientMode.Skybox, ambientIntensity = 1.3f, skybox = mats["Sky"],
                ambientSky = plainLight.ambientSky, ambientEquator = plainLight.ambientEquator, ambientGround = plainLight.ambientGround,
                fog = true, fogColor = new Color(0.66f, 0.78f, 0.90f), fogDensity = 0.0035f,
            };
            controller.lookCamera = new StadiumLookController.CameraSet
            {
                clearFlags = CameraClearFlags.Skybox, background = plainCamera.background, postProcessing = true, antialiasing = AntialiasingMode.SubpixelMorphologicalAntiAliasing,
                overviewPosition = new Vector3(-(halfW + 14.5f), 16.5f, 0f) * (halfL / 15f),   // above the open near stand
            };
            var swaps = new List<StadiumLookController.MaterialSwap>();
            void Swap(Renderer r, Material look)
            {
                if (r == null) return;
                Material plain;
                if (!plainMaterials.TryGetValue(r, out plain)) plain = r.sharedMaterial;
                swaps.Add(new StadiumLookController.MaterialSwap { renderer = r, plain = plain, look = look });
            }
            Swap(ground.GetComponent<Renderer>(), mats["Surround"]);
            foreach (var r in scene.GetRootGameObjects().SelectMany(g => g.GetComponentsInChildren<Renderer>(true)))
            {
                string n = r.gameObject.name;
                if (n.StartsWith("Touch Line") || n.StartsWith("Goal Line") || n == "Halfway Line") Swap(r, mats["Lines"]);
                else if ((n == "Post" || n == "Crossbar") && r.transform.parent != null && r.transform.parent.name.StartsWith("Goal ")) Swap(r, mats["GoalFrame"]);
            }
            var boardsRoot = FindIn(scene, "Boards");
            if (boardsRoot != null)
                foreach (Transform board in boardsRoot.transform)
                    if (board.name.EndsWith(" Board") && !board.name.StartsWith("Goal Pocket") && board.Find("Face") != null) Swap(board.Find("Face").GetComponent<Renderer>(), mats["BoardBack"]);
            controller.swaps = swaps.ToArray();

            // the scene as it is saved shows the look in the editor too; at run time the controller decides
            controller.Apply();
            EditorSceneManager.MarkSceneDirty(scene);
            int standCount = rows.Count;
            return $"Stadium look built: {standCount} seat rows, {crowd.rows.Length} rows of fans, layer {LayerMask.LayerToName(layer)} ({layer}).";
        }

        static GameObject FindIn(Scene scene, string name)
        {
            return scene.GetRootGameObjects().FirstOrDefault(g => g.name == name);
        }

        static StadiumLookController.LightSet CaptureLight(Light sun)
        {
            return new StadiumLookController.LightSet
            {
                sunColor = sun.color, sunIntensity = sun.intensity, sunEuler = sun.transform.rotation.eulerAngles, shadows = sun.shadows, shadowStrength = sun.shadowStrength,
                ambientMode = RenderSettings.ambientMode, ambientSky = RenderSettings.ambientSkyColor, ambientEquator = RenderSettings.ambientEquatorColor,
                ambientGround = RenderSettings.ambientGroundColor, ambientIntensity = RenderSettings.ambientIntensity, skybox = RenderSettings.skybox,
                fog = RenderSettings.fog, fogColor = RenderSettings.fogColor, fogDensity = RenderSettings.fogDensity,
            };
        }

        // ------------------------------------------------------------------------------------------------------------------ layer + physics
        /// <summary>Creates the "Stadium" layer (the first free one from 8) and excludes it from collisions with every layer, in the project's Physics settings.</summary>
        public static int EnsureStadiumLayer()
        {
            int layer = LayerMask.NameToLayer(StadiumLook.LayerName);
            if (layer < 0)
            {
                var manager = new SerializedObject(AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/TagManager.asset")[0]);
                SerializedProperty layers = manager.FindProperty("layers");
                for (int i = 8; i < layers.arraySize; i++)
                {
                    if (string.IsNullOrEmpty(layers.GetArrayElementAtIndex(i).stringValue))
                    {
                        layers.GetArrayElementAtIndex(i).stringValue = StadiumLook.LayerName;
                        layer = i;
                        break;
                    }
                }
                manager.ApplyModifiedProperties();
                AssetDatabase.SaveAssets();
                if (layer < 0) throw new InvalidOperationException("No free layer for Stadium.");
            }
            for (int other = 0; other < 32; other++) Physics.IgnoreLayerCollision(layer, other, true);
            return layer;
        }

        // ------------------------------------------------------------------------------------------------------------------ materials
        static Shader Lit { get { return Shader.Find("Universal Render Pipeline/Lit"); } }

        static Material Mat(string name, Shader shader, Action<Material> setup)
        {
            string path = MaterialFolder + "/" + name + ".mat";
            var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (mat == null) { mat = new Material(shader); AssetDatabase.CreateAsset(mat, path); }
            mat.shader = shader;
            setup(mat);
            EditorUtility.SetDirty(mat);
            return mat;
        }

        static void Opaque(Material m, Color color, Texture2D map, float smoothness, float metallic = 0f)
        {
            m.SetColor("_BaseColor", color);
            m.SetTexture("_BaseMap", map);
            m.SetFloat("_Smoothness", smoothness);
            m.SetFloat("_Metallic", metallic);
        }

        static void Transparent(Material m, bool twoSided)
        {
            m.SetFloat("_Surface", 1f);
            m.SetFloat("_Blend", 0f);
            m.SetFloat("_SrcBlend", 5f);
            m.SetFloat("_DstBlend", 10f);
            m.SetFloat("_SrcBlendAlpha", 1f);
            m.SetFloat("_DstBlendAlpha", 10f);
            m.SetFloat("_ZWrite", 0f);
            m.SetFloat("_Cull", twoSided ? 0f : 2f);
            m.SetOverrideTag("RenderType", "Transparent");
            m.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
            m.renderQueue = (int)RenderQueue.Transparent;
            m.SetShaderPassEnabled("ShadowCaster", false);
        }

        static void Emission(Material m, Color color, Texture2D map = null)
        {
            m.EnableKeyword("_EMISSION");
            m.SetColor("_EmissionColor", color);
            m.SetTexture("_EmissionMap", map);
            m.globalIlluminationFlags = MaterialGlobalIlluminationFlags.None;
        }

        static Dictionary<string, Material> MakeMaterials(StadiumTextures.Set tex)
        {
            var m = new Dictionary<string, Material>();
            m["Grass"] = Mat("StadiumGrass", Lit, x =>
            {
                Opaque(x, Color.white, tex.grass, 0.12f);
                x.SetTextureScale("_BaseMap", new Vector2(1f / StadiumTextures.GrassTileX, 1f / StadiumTextures.GrassTileZ));   // UVs are metres
                x.SetTexture("_DetailAlbedoMap", tex.grassDetail);
                x.SetTexture("_DetailNormalMap", tex.grassNormal);
                x.SetFloat("_DetailAlbedoMapScale", 0.7f);
                x.SetFloat("_DetailNormalMapScale", 0.6f);
                x.SetTextureScale("_DetailAlbedoMap", new Vector2(StadiumTextures.GrassTileX / StadiumTextures.DetailTile, StadiumTextures.GrassTileZ / StadiumTextures.DetailTile));
                x.EnableKeyword("_DETAIL_MULX2");
            });
            m["Surround"] = Mat("StadiumSurround", Lit, x =>
            {
                Opaque(x, Color.white, tex.surround, 0.08f);
                x.SetTextureScale("_BaseMap", new Vector2(60f / StadiumTextures.SurroundTile, 50f / StadiumTextures.SurroundTile));   // the ground cube: UV 0..1 per face
                x.SetTexture("_DetailAlbedoMap", tex.grassDetail);
                x.SetTexture("_DetailNormalMap", tex.grassNormal);
                x.SetTextureScale("_DetailAlbedoMap", new Vector2(StadiumTextures.SurroundTile / StadiumTextures.DetailTile, StadiumTextures.SurroundTile / StadiumTextures.DetailTile));
                x.EnableKeyword("_DETAIL_MULX2");
            });
            m["Outer"] = Mat("StadiumOuterGround", Lit, x =>
            {
                Opaque(x, Color.white, tex.surround, 0.05f);
                x.SetColor("_BaseColor", new Color(0.8f, 0.85f, 0.7f));
            });
            m["BoardBack"] = Mat("StadiumBoardBack", Lit, x => Opaque(x, new Color(0.30f, 0.36f, 0.44f), null, 0.3f, 0.2f));
            m["Lines"] = Mat("StadiumLines", Lit, x => { Opaque(x, new Color(0.93f, 0.95f, 0.93f), null, 0.25f); Emission(x, new Color(0.10f, 0.10f, 0.10f)); });
            m["GoalFrame"] = Mat("StadiumGoalFrame", Lit, x => Opaque(x, new Color(0.93f, 0.94f, 0.95f), null, 0.6f, 0.15f));
            m["Net"] = Mat("StadiumNet", Lit, x =>
            {
                Opaque(x, new Color(0.95f, 0.95f, 0.95f, 0.9f), tex.net, 0.1f);
                x.SetTextureScale("_BaseMap", Vector2.one);   // UVs are in cells
                Transparent(x, true);
            });
            m["Wear"] = Mat("StadiumWear", Lit, x => { Opaque(x, Color.white, tex.wear, 0f); Transparent(x, false); });
            m["Led"] = Mat("StadiumLed", Lit, x =>
            {
                Opaque(x, Color.white, tex.led, 0.3f);
                Emission(x, new Color(0.85f, 0.85f, 0.85f), tex.led);
            });
            m["Concrete"] = Mat("StadiumConcrete", Lit, x => { Opaque(x, new Color(0.72f, 0.72f, 0.74f), tex.concrete, 0.1f); x.SetTextureScale("_BaseMap", Vector2.one / StadiumTextures.ConcreteTile); });
            m["WallConcrete"] = Mat("StadiumWall", Lit, x =>
            {
                Opaque(x, new Color(0.78f, 0.78f, 0.80f), tex.concrete, 0.05f);
                x.SetTextureScale("_BaseMap", Vector2.one / StadiumTextures.ConcreteTile);
                x.SetFloat("_Cull", 0f);
            });
            m["RoofTop"] = Mat("StadiumRoofTop", Lit, x => { Opaque(x, new Color(0.80f, 0.82f, 0.84f), null, 0.35f, 0.3f); x.SetFloat("_Cull", 0f); });
            m["RoofUnder"] = Mat("StadiumRoofUnder", Lit, x => { Opaque(x, new Color(0.30f, 0.32f, 0.36f), null, 0.15f, 0.2f); x.SetFloat("_Cull", 0f); });
            m["Dugout"] = Mat("StadiumDugout", Lit, x => Opaque(x, new Color(0.72f, 0.74f, 0.78f), null, 0.4f, 0.3f));
            m["DugoutGlass"] = Mat("StadiumDugoutGlass", Lit, x => { Opaque(x, new Color(0.25f, 0.38f, 0.45f, 0.35f), null, 0.9f); Transparent(x, true); });
            m["Bench"] = Mat("StadiumBench", Lit, x => Opaque(x, new Color(0.65f, 0.15f, 0.12f), null, 0.3f));
            m["Mast"] = Mat("StadiumMast", Lit, x => Opaque(x, new Color(0.55f, 0.58f, 0.62f), null, 0.4f, 0.6f));
            m["Lamp"] = Mat("StadiumLamp", Lit, x => { Opaque(x, new Color(0.9f, 0.9f, 0.85f), null, 0.4f); Emission(x, new Color(2.2f, 2.1f, 1.8f)); });
            m["Crowd"] = Mat("StadiumCrowd", AssetDatabase.LoadAssetAtPath<Shader>(ShaderPath) ?? Shader.Find("Stadium/CrowdInstanced"), x => { });
            m["Sky"] = Mat("StadiumSky", Shader.Find("Skybox/Procedural"), x =>
            {
                x.SetFloat("_SunSize", 0.045f);
                x.SetFloat("_SunSizeConvergence", 6f);
                x.SetFloat("_AtmosphereThickness", 0.9f);
                x.SetColor("_SkyTint", new Color(0.47f, 0.55f, 0.72f));
                x.SetColor("_GroundColor", new Color(0.52f, 0.58f, 0.52f));
                x.SetFloat("_Exposure", 1.25f);
            });
            AssetDatabase.SaveAssets();
            return m;
        }

        static VolumeProfile MakeVolumeProfile()
        {
            var profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>(VolumePath);
            if (profile == null)
            {
                profile = ScriptableObject.CreateInstance<VolumeProfile>();
                AssetDatabase.CreateAsset(profile, VolumePath);
            }
            foreach (var old in profile.components.ToList()) if (old != null) UnityEngine.Object.DestroyImmediate(old, true);
            profile.components.Clear();
            T Add<T>() where T : VolumeComponent
            {
                var c = profile.Add<T>(true);
                AssetDatabase.AddObjectToAsset(c, profile);
                return c;
            }
            Add<Tonemapping>().mode.Override(TonemappingMode.ACES);
            var bloom = Add<Bloom>(); bloom.threshold.Override(1.0f); bloom.intensity.Override(0.22f); bloom.scatter.Override(0.65f);
            var color = Add<ColorAdjustments>(); color.contrast.Override(10f); color.saturation.Override(0f); color.postExposure.Override(0.1f);
            var vignette = Add<Vignette>(); vignette.intensity.Override(0.26f); vignette.smoothness.Override(0.45f);
            EditorUtility.SetDirty(profile);
            AssetDatabase.SaveAssets();
            return profile;
        }

        // ------------------------------------------------------------------------------------------------------------------ meshes
        /// <summary>Quad-by-quad mesh builder: world coordinates, a normal per quad, and UVs in metres (divided by the caller's period).</summary>
        sealed class MeshBuilder
        {
            public readonly List<Vector3> v = new List<Vector3>(), n = new List<Vector3>();
            public readonly List<Vector2> uv = new List<Vector2>();
            readonly List<List<int>> tris = new List<List<int>> { new List<int>(), new List<int>() };

            /// <summary>A quad a, b, c, d going round (either way); drawn facing `facing` (flipped when needed). UVs a..d.</summary>
            public void Quad(int sub, Vector3 a, Vector3 b, Vector3 c, Vector3 d, Vector3 facing, Vector2 ua, Vector2 ub, Vector2 uc, Vector2 ud)
            {
                Vector3 normal = Vector3.Cross(b - a, c - a);
                if (normal.sqrMagnitude < 1e-12f) normal = Vector3.Cross(c - a, d - a);
                bool flip = Vector3.Dot(normal, facing) < 0f;
                normal = (flip ? -normal : normal).normalized;
                int i = v.Count;
                v.Add(a); v.Add(b); v.Add(c); v.Add(d);
                uv.Add(ua); uv.Add(ub); uv.Add(uc); uv.Add(ud);
                for (int k = 0; k < 4; k++) n.Add(normal);
                while (tris.Count <= sub) tris.Add(new List<int>());
                var t = tris[sub];
                if (!flip) { t.Add(i); t.Add(i + 1); t.Add(i + 2); t.Add(i); t.Add(i + 2); t.Add(i + 3); }
                else { t.Add(i); t.Add(i + 2); t.Add(i + 1); t.Add(i); t.Add(i + 3); t.Add(i + 2); }
            }

            public Mesh ToMesh(string name, int submeshes = 1)
            {
                var mesh = new Mesh { name = name, indexFormat = v.Count > 65000 ? IndexFormat.UInt32 : IndexFormat.UInt16 };
                mesh.SetVertices(v);
                mesh.SetNormals(n);
                mesh.SetUVs(0, uv);
                mesh.subMeshCount = submeshes;
                for (int s = 0; s < submeshes; s++) mesh.SetTriangles(tris[s], s);
                mesh.RecalculateBounds();
                return SaveMesh(mesh);
            }
        }

        static Mesh SaveMesh(Mesh mesh)
        {
            string path = MeshFolder + "/" + mesh.name.Replace(' ', '_') + ".asset";
            var existing = AssetDatabase.LoadAssetAtPath<Mesh>(path);
            if (existing == null) { AssetDatabase.CreateAsset(mesh, path); return mesh; }
            EditorUtility.CopySerialized(mesh, existing);
            UnityEngine.Object.DestroyImmediate(mesh);
            return existing;
        }

        static GameObject Add(Transform parent, string name, Mesh mesh, Material material, int layer, ShadowCastingMode shadows = ShadowCastingMode.On, bool receive = true)
        {
            return Add(parent, name, mesh, new[] { material }, layer, shadows, receive);
        }

        static GameObject Add(Transform parent, string name, Mesh mesh, Material[] materials, int layer, ShadowCastingMode shadows = ShadowCastingMode.On, bool receive = true)
        {
            var go = new GameObject(name) { layer = layer };
            go.transform.SetParent(parent, false);
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            var r = go.AddComponent<MeshRenderer>();
            r.sharedMaterials = materials;
            r.shadowCastingMode = shadows;
            r.receiveShadows = receive;
            r.lightProbeUsage = LightProbeUsage.Off;
            r.reflectionProbeUsage = ReflectionProbeUsage.Off;
            return go;
        }

        /// <summary>A horizontal quad centred at c, sizeX by sizeZ metres. UVs 0..1 (or in `uvScale` repeats).</summary>
        static Mesh Quad(Vector3 c, float sizeX, float sizeZ, float uvRepeat = 1f)
        {
            var b = new MeshBuilder();
            float hx = sizeX * 0.5f, hz = sizeZ * 0.5f;
            b.Quad(0, c + new Vector3(-hx, 0, -hz), c + new Vector3(-hx, 0, hz), c + new Vector3(hx, 0, hz), c + new Vector3(hx, 0, -hz), Vector3.up,
                   Vector2.zero, new Vector2(0, uvRepeat), new Vector2(uvRepeat, uvRepeat), new Vector2(uvRepeat, 0));
            return b.ToMesh("Quad_" + sizeX.ToString("0") + "x" + sizeZ.ToString("0") + "_" + Mathf.RoundToInt(c.x * 10) + "_" + Mathf.RoundToInt(c.z * 10) + "_" + Mathf.RoundToInt(c.y * 1000));
        }

        /// <summary>The mown surface: the pitch outline (rectangle with the board corner cuts), a few cm outside the boards' inner faces, UVs in world metres.</summary>
        static Mesh PitchSurfaceMesh(float halfW, float halfL)
        {
            float c = ScriptedFootballBrain.CornerCut, o = 0.2f, y = 0.004f;
            float ax = halfW + o, az = halfL + o, cut = c - 0.083f;
            var ring = new List<Vector3>
            {
                new Vector3(ax, y, -az + cut), new Vector3(ax, y, az - cut), new Vector3(ax - cut, y, az), new Vector3(-ax + cut, y, az),
                new Vector3(-ax, y, az - cut), new Vector3(-ax, y, -az + cut), new Vector3(-ax + cut, y, -az), new Vector3(ax - cut, y, -az),
            };
            var b = new MeshBuilder();
            // a fan from the centre: every triangle as a degenerate quad (d = c)
            for (int i = 0; i < ring.Count; i++)
            {
                Vector3 p0 = ring[i], p1 = ring[(i + 1) % ring.Count], centre = new Vector3(0f, y, 0f);
                b.Quad(0, centre, p0, p1, p1, Vector3.up, Metres(centre), Metres(p0), Metres(p1), Metres(p1));
            }
            return b.ToMesh("PitchSurface");
        }

        static Vector2 Metres(Vector3 p) { return new Vector2(p.x, p.z); }

        /// <summary>Centre circle and spot, penalty areas and spots, goal areas: thin quads just above the surface (and under the old line cubes' tops).</summary>
        static Mesh MarkingsMesh(float halfW, float halfL)
        {
            var b = new MeshBuilder();
            float y = 0.0075f, w = 0.08f;
            void Strip(Vector3 p0, Vector3 p1)
            {
                Vector3 dir = (p1 - p0).normalized, side = Vector3.Cross(Vector3.up, dir) * (w * 0.5f);
                Vector3 e0 = p0 - dir * (w * 0.5f), e1 = p1 + dir * (w * 0.5f);
                b.Quad(0, e0 - side, e0 + side, e1 + side, e1 - side, Vector3.up, Vector2.zero, Vector2.zero, Vector2.zero, Vector2.zero);
            }
            void Rect(float x0, float x1, float z0, float z1)
            {
                Strip(new Vector3(x0, y, z0), new Vector3(x1, y, z0)); Strip(new Vector3(x1, y, z0), new Vector3(x1, y, z1));
                Strip(new Vector3(x1, y, z1), new Vector3(x0, y, z1)); Strip(new Vector3(x0, y, z1), new Vector3(x0, y, z0));
            }
            void Disc(Vector3 c, float r)
            {
                const int n = 20;
                for (int i = 0; i < n; i++)
                {
                    float a0 = i * Mathf.PI * 2f / n, a1 = (i + 1) * Mathf.PI * 2f / n;
                    Vector3 p0 = c + new Vector3(Mathf.Cos(a0), 0, Mathf.Sin(a0)) * r, p1 = c + new Vector3(Mathf.Cos(a1), 0, Mathf.Sin(a1)) * r;
                    b.Quad(0, c, p0, p1, p1, Vector3.up, Vector2.zero, Vector2.zero, Vector2.zero, Vector2.zero);
                }
            }
            const int segments = 72;
            float circle = 2.5f;
            for (int i = 0; i < segments; i++)
            {
                float a0 = i * Mathf.PI * 2f / segments, a1 = (i + 1) * Mathf.PI * 2f / segments;
                Vector3 d0 = new Vector3(Mathf.Cos(a0), 0, Mathf.Sin(a0)), d1 = new Vector3(Mathf.Cos(a1), 0, Mathf.Sin(a1));
                b.Quad(0, new Vector3(0, y, 0) + d0 * (circle - w * 0.5f), new Vector3(0, y, 0) + d0 * (circle + w * 0.5f), new Vector3(0, y, 0) + d1 * (circle + w * 0.5f), new Vector3(0, y, 0) + d1 * (circle - w * 0.5f),
                       Vector3.up, Vector2.zero, Vector2.zero, Vector2.zero, Vector2.zero);
            }
            Disc(new Vector3(0, y, 0), 0.14f);
            float gw = PitchDimensions.GoalWidth;
            foreach (float e in new[] { -1f, 1f })
            {
                float zl = e * halfL;
                float pa = gw * 0.5f + 3.5f, pd = 4.5f, ga = gw * 0.5f + 1.4f, gd = 1.6f;
                Rect(-pa, pa, zl, zl - e * pd);
                Rect(-ga, ga, zl, zl - e * gd);
                Disc(new Vector3(0, y, zl - e * 3.2f), 0.12f);
            }
            return b.ToMesh("PitchMarkings");
        }

        /// <summary>The net behind a goal: back, two sides and top, one cell NetCell.</summary>
        static Mesh NetMesh(float z, float e)
        {
            var b = new MeshBuilder();
            float hw = PitchDimensions.GoalWidth * 0.5f, h = PitchDimensions.GoalHeight, d = PitchDimensions.GoalDepth;
            float zb = z + e * d;
            Vector2 U(float a, float c) { return new Vector2(a / StadiumTextures.NetCell, c / StadiumTextures.NetCell); }
            Vector3 front = Vector3.up;   // two-sided material: the facing only decides the winding
            b.Quad(0, new Vector3(-hw, 0, zb), new Vector3(-hw, h, zb), new Vector3(hw, h, zb), new Vector3(hw, 0, zb), new Vector3(0, 0, -e), U(0, 0), U(0, h), U(2 * hw, h), U(2 * hw, 0));
            foreach (float s in new[] { -1f, 1f })
                b.Quad(0, new Vector3(s * hw, 0, z), new Vector3(s * hw, h, z), new Vector3(s * hw, h, zb), new Vector3(s * hw, 0, zb), new Vector3(-s, 0, 0), U(0, 0), U(0, h), U(d, h), U(d, 0));
            b.Quad(0, new Vector3(-hw, h, z), new Vector3(-hw, h, zb), new Vector3(hw, h, zb), new Vector3(hw, h, z), front, U(0, 0), U(0, d), U(2 * hw, d), U(2 * hw, 0));
            return b.ToMesh("GoalNet" + (e < 0 ? "Blue" : "Orange"));
        }

        /// <summary>LED boards on the inner faces of the pitch boards (read from the scene), 0.9 m high, 1 cm in front of the boards.</summary>
        static Mesh PitchAdsMesh(Scene scene)
        {
            var b = new MeshBuilder();
            var boards = FindIn(scene, "Boards");
            if (boards != null)
            {
                foreach (Transform t in boards.transform)
                {
                    if (!t.name.EndsWith(" Board") || t.name.StartsWith("Goal Pocket")) continue;
                    var face = t.Find("Face");
                    if (face == null) continue;
                    Vector3 s = face.lossyScale;                       // x length, y height, z thickness
                    Vector3 inward = -new Vector3(t.position.x, 0f, t.position.z).normalized;
                    Vector3 axis = face.right;
                    Vector3 normal = Mathf.Abs(Vector3.Dot(face.forward, inward)) > 0.5f ? face.forward * Mathf.Sign(Vector3.Dot(face.forward, inward)) : inward;
                    if (Vector3.Dot(axis, Vector3.Cross(Vector3.up, -normal)) < 0f) axis = -axis;   // the text reads left to right for someone looking at the board
                    Vector3 centre = face.position + normal * (s.z * 0.5f + 0.012f);
                    float half = s.x * 0.5f, y0 = centre.y - s.y * 0.5f, y1 = centre.y + s.y * 0.5f;
                    float u0 = Vector3.Dot(centre - axis * half, axis) / StadiumTextures.AdPeriod, u1 = Vector3.Dot(centre + axis * half, axis) / StadiumTextures.AdPeriod;
                    Vector3 a = new Vector3(centre.x, y0, centre.z) - axis * half, c = new Vector3(centre.x, y0, centre.z) + axis * half;
                    b.Quad(0, a, new Vector3(a.x, y1, a.z), new Vector3(c.x, y1, c.z), c, normal, new Vector2(u0, 0), new Vector2(u0, 1), new Vector2(u1, 1), new Vector2(u1, 0));
                }
            }
            return b.ToMesh("PitchAds");
        }

        // ---- the stands
        static float TierA(float halfW, int i) { return halfW + StandGap + i * Tread; }
        static float TierB(float halfL, int i) { return halfL + StandGap + i * Tread; }
        static float TierY(int i) { return BaseHeight + i * Riser; }

        /// <summary>Four corners of a rectangle ring, counter-clockwise seen from above: (+a,+b), (-a,+b), (-a,-b), (+a,-b).</summary>
        static Vector3[] Corners(float a, float b, float y)
        {
            return new[] { new Vector3(a, y, b), new Vector3(-a, y, b), new Vector3(-a, y, -b), new Vector3(a, y, -b) };
        }

        static Mesh StandMesh(float halfW, float halfL, List<CrowdRenderer.SeatRow> seatRows)
        {
            var mb = new MeshBuilder();
            for (int i = 0; i < Tiers; i++)
            {
                float aIn = TierA(halfW, i), bIn = TierB(halfL, i), aOut = aIn + Tread, bOut = bIn + Tread, y = TierY(i);
                Vector3[] inner = Corners(aIn, bIn, y), outer = Corners(aOut, bOut, y);
                for (int k = 0; k < 4; k++)
                {
                    int k1 = (k + 1) % 4;
                    // tread: mitred trapezoid, UVs in metres
                    mb.Quad(0, inner[k], inner[k1], outer[k1], outer[k], Vector3.up, Metres(inner[k]), Metres(inner[k1]), Metres(outer[k1]), Metres(outer[k]));
                    // riser at the inner edge, from the previous tread (the ground for the first tier) up to this one, facing the pitch
                    float y0 = i == 0 ? 0f : TierY(i - 1);
                    Vector3 p0 = new Vector3(inner[k].x, y0, inner[k].z), p1 = new Vector3(inner[k1].x, y0, inner[k1].z);
                    Vector3 inward = -new Vector3(inner[k].x + inner[k1].x, 0f, inner[k].z + inner[k1].z).normalized;
                    float len = Vector3.Distance(p0, p1);
                    if (i == 0) mb.Quad(1, p0, inner[k], inner[k1], p1, inward, new Vector2(len / StadiumTextures.AdPeriod, 0), new Vector2(len / StadiumTextures.AdPeriod, 1), new Vector2(0, 1), new Vector2(0, 0));   // read from the pitch, against the ring's direction
                    else mb.Quad(0, p0, inner[k], inner[k1], p1, inward, Metres(p0) * 0f, new Vector2(0, (y - y0)), new Vector2(len, (y - y0)), new Vector2(len, 0));
                }
                // seat rows: straight, along each side, to the mitre
                float cx = aIn + Tread * 0.5f, cz = bIn + Tread * 0.5f, back = 0.17f, margin = 0.38f;
                void Row(Vector3 start, Vector3 end, Vector3 facing)
                {
                    seatRows.Add(new CrowdRenderer.SeatRow
                    {
                        start = start - facing * back, end = end - facing * back,
                        yawDegrees = Mathf.Atan2(facing.x, facing.z) * Mathf.Rad2Deg, tier = i,
                    });
                }
                Row(new Vector3(cx, y, -(cz - margin)), new Vector3(cx, y, cz - margin), Vector3.left);
                Row(new Vector3(-cx, y, -(cz - margin)), new Vector3(-cx, y, cz - margin), Vector3.right);
                Row(new Vector3(-(cx - margin), y, cz), new Vector3(cx - margin, y, cz), Vector3.back);
                Row(new Vector3(-(cx - margin), y, -cz), new Vector3(cx - margin, y, -cz), Vector3.forward);
            }
            return mb.ToMesh("Stands", 2);
        }

        static float RoofY(float t, float yIn) { return Mathf.Lerp(yIn, yIn + RoofRise, t); }

        static Mesh WallMesh(float halfW, float halfL)
        {
            var mb = new MeshBuilder();
            float a = TierA(halfW, Tiers), b = TierB(halfL, Tiers);
            float yIn = TierY(Tiers - 1) + RoofClearance;
            float aR = TierA(halfW, RoofFromTier) - 0.3f, aO = a + RoofOverhang;
            float top = RoofY((a - aR) / (aO - aR), yIn) - 0.25f;
            Vector3[] low = Corners(a, b, 0f);
            for (int k = 0; k < 4; k++)
            {
                int k1 = (k + 1) % 4;
                // the near side (x < 0, the broadcast camera's) is open: a low wall, no roof, so the overview camera behind it sees the whole pitch
                float h = k == NearSide ? TierY(Tiers - 1) + 1.0f : top;
                Vector3[] high = Corners(a, b, h);
                float len = Vector3.Distance(low[k], low[k1]);
                Vector3 outward = new Vector3(low[k].x + low[k1].x, 0f, low[k].z + low[k1].z).normalized;
                mb.Quad(0, low[k], high[k], high[k1], low[k1], -outward, new Vector2(0, 0), new Vector2(0, h), new Vector2(len, h), new Vector2(len, 0));   // inside
                mb.Quad(0, low[k1], high[k1], high[k], low[k], outward, new Vector2(0, 0), new Vector2(0, h), new Vector2(len, h), new Vector2(len, 0));   // outside
            }
            return mb.ToMesh("StandWalls");
        }

        /// <summary>The cantilever roof over the back tiers: a sloping ring (top and underside) with a fascia at its inner edge.</summary>
        static Mesh RoofMesh(float halfW, float halfL)
        {
            var mb = new MeshBuilder();
            float aR = TierA(halfW, RoofFromTier) - 0.3f, bR = TierB(halfL, RoofFromTier) - 0.3f;
            float aO = TierA(halfW, Tiers) + RoofOverhang, bO = TierB(halfL, Tiers) + RoofOverhang;
            float yIn = TierY(Tiers - 1) + RoofClearance, yOut = yIn + RoofRise;
            Vector3[] inner = Corners(aR, bR, yIn), outer = Corners(aO, bO, yOut);
            for (int k = 0; k < 4; k++)
            {
                if (k == NearSide) continue;
                int k1 = (k + 1) % 4;
                mb.Quad(0, inner[k], inner[k1], outer[k1], outer[k], Vector3.up, Metres(inner[k]) / 4f, Metres(inner[k1]) / 4f, Metres(outer[k1]) / 4f, Metres(outer[k]) / 4f);
                mb.Quad(1, inner[k], inner[k1], outer[k1], outer[k], Vector3.down, Metres(inner[k]) / 4f, Metres(inner[k1]) / 4f, Metres(outer[k1]) / 4f, Metres(outer[k]) / 4f);
                // fascia: a 0.5 m band down from the inner edge, and the outer edge
                Vector3 inward = -new Vector3(inner[k].x + inner[k1].x, 0f, inner[k].z + inner[k1].z).normalized;
                Vector3 d0 = inner[k] + Vector3.down * 0.5f, d1 = inner[k1] + Vector3.down * 0.5f;
                mb.Quad(0, d0, inner[k], inner[k1], d1, inward, Vector2.zero, Vector2.zero, Vector2.zero, Vector2.zero);
                Vector3 o0 = outer[k] + Vector3.down * 0.5f, o1 = outer[k1] + Vector3.down * 0.5f;
                mb.Quad(0, o0, outer[k], outer[k1], o1, -inward, Vector2.zero, Vector2.zero, Vector2.zero, Vector2.zero);
            }
            return mb.ToMesh("StadiumRoof", 2);
        }

        // ---- dugouts and masts (primitive meshes, colliders removed)
        static GameObject Box(Transform parent, string name, Vector3 centre, Vector3 size, Material material, int layer, PrimitiveType type = PrimitiveType.Cube)
        {
            var go = GameObject.CreatePrimitive(type);
            go.name = name;
            UnityEngine.Object.DestroyImmediate(go.GetComponent<Collider>());
            go.layer = layer;
            go.transform.SetParent(parent, false);
            go.transform.position = centre;
            go.transform.localScale = size;
            go.GetComponent<Renderer>().sharedMaterial = material;
            return go;
        }

        /// <summary>Two dugouts on the far touch line (x &gt; 0: the broadcast camera is on the other side and sees them across the pitch): a bench under a roof, open to the pitch.</summary>
        static void BuildDugouts(Transform parent, float halfW, Dictionary<string, Material> mats, int layer)
        {
            foreach (float z in new[] { -4.2f, 4.2f })
            {
                var dug = new GameObject("Dugout") { layer = layer };
                dug.transform.SetParent(parent, false);
                float x = halfW + 1.9f;
                Box(dug.transform, "Roof", new Vector3(x, 1.75f, z), new Vector3(1.5f, 0.07f, 4.4f), mats["Dugout"], layer);
                Box(dug.transform, "Back", new Vector3(x + 0.7f, 0.9f, z), new Vector3(0.06f, 1.7f, 4.4f), mats["DugoutGlass"], layer);
                Box(dug.transform, "Side A", new Vector3(x, 0.9f, z - 2.17f), new Vector3(1.5f, 1.7f, 0.06f), mats["DugoutGlass"], layer);
                Box(dug.transform, "Side B", new Vector3(x, 0.9f, z + 2.17f), new Vector3(1.5f, 1.7f, 0.06f), mats["DugoutGlass"], layer);
                Box(dug.transform, "Bench", new Vector3(x + 0.35f, 0.42f, z), new Vector3(0.45f, 0.08f, 3.8f), mats["Bench"], layer);
                Box(dug.transform, "Bench Back", new Vector3(x + 0.58f, 0.7f, z), new Vector3(0.06f, 0.5f, 3.8f), mats["Bench"], layer);
            }
        }

        /// <summary>Four floodlight masts outside the corners: silhouette and emissive lamp panels only, no extra lights.</summary>
        static void BuildMasts(Transform parent, float halfW, float halfL, Dictionary<string, Material> mats, int layer)
        {
            float x = TierA(halfW, Tiers) + RoofOverhang + 1.5f, z = TierB(halfL, Tiers) + RoofOverhang + 1.5f, h = 26f;
            foreach (float sx in new[] { -1f, 1f })
                foreach (float sz in new[] { -1f, 1f })
                {
                    var mast = new GameObject("Floodlight Mast") { layer = layer };
                    mast.transform.SetParent(parent, false);
                    Box(mast.transform, "Pole", new Vector3(sx * x, h * 0.5f, sz * z), new Vector3(0.7f, h * 0.5f, 0.7f), mats["Mast"], layer, PrimitiveType.Cylinder);
                    Vector3 toPitch = new Vector3(-sx, 0f, -sz).normalized;
                    var head = Box(mast.transform, "Lamp Bank", new Vector3(sx * x, h + 1.2f, sz * z) + toPitch * 0.6f, new Vector3(5.5f, 3.2f, 0.4f), mats["Lamp"], layer);
                    head.transform.rotation = Quaternion.LookRotation(toPitch, Vector3.up) * Quaternion.Euler(18f, 0f, 0f);
                    Box(mast.transform, "Lamp Frame", new Vector3(sx * x, h + 1.2f, sz * z) + toPitch * 0.9f, new Vector3(5.8f, 3.5f, 0.2f), mats["Mast"], layer).transform.rotation = head.transform.rotation;
                }
        }
    }
}
