using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using FootballArena.Motor;
using UnityEngine;
using UnityEngine.Rendering;

namespace FootballArena.Visual
{
    /// <summary>
    /// The crowd of the stadium look: thousands of seated fans drawn with one instanced call (Graphics.RenderMeshPrimitives, shader
    /// Stadium/CrowdInstanced, per-instance data in a StructuredBuffer). No GameObjects, no colliders, nothing on the CPU per fan per
    /// frame. The fans of the team whose goal is at one end sit behind it (white behind Goal Blue, red behind Goal Orange), the sides are
    /// mixed; a few wear neutral colours. A few of them bob; after a goal everybody stands and cheers for a few seconds (the scores are
    /// only read from HumanoidMatch, nothing is written to the match).
    /// </summary>
    [DefaultExecutionOrder(100)]
    public class CrowdRenderer : MonoBehaviour
    {
        /// <summary>Seats in a straight line: from start to end on one tread, every SeatSpacing metres, looking along yawDegrees.</summary>
        [Serializable]
        public struct SeatRow
        {
            public Vector3 start, end;
            public float yawDegrees;
            public int tier;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct Instance
        {
            public Vector3 position;
            public float yaw;
            public Vector4 color;   // rgb shirt, a 0 on an empty seat
            public Vector4 anim;    // phase, speed, scale, random
        }

        public Material material;                   // Stadium/CrowdInstanced (copied at run time: the asset stays as it is)
        public SeatRow[] rows = new SeatRow[0];
        public int tiers = 12;
        public float seatSpacing = 0.52f;
        public float aisleEvery = 8.2f, aisleWidth = 1.1f;
        public float halfLength = 15f;              // z of the goal lines: decides which end a fan supports
        public int seed = 7;
        public Bounds bounds = new Bounds(Vector3.zero, new Vector3(120f, 30f, 120f));

        /// <summary>Seats drawn right now by all enabled crowds: 0 when the stadium look is off.</summary>
        public static int DrawnInstances { get; private set; }

        public int InstanceCount { get { return count; } }

        static readonly int CrowdBuffer = Shader.PropertyToID("_Crowd");
        static readonly int CrowdTime = Shader.PropertyToID("_CrowdTime");
        static readonly int CrowdCheer = Shader.PropertyToID("_CrowdCheer");

        static readonly Color[] Neutrals =
        {
            new Color(0.10f, 0.12f, 0.20f), new Color(0.35f, 0.37f, 0.40f), new Color(0.06f, 0.06f, 0.07f),
            new Color(0.80f, 0.68f, 0.20f), new Color(0.15f, 0.30f, 0.45f), new Color(0.45f, 0.35f, 0.25f),
        };

        GraphicsBuffer buffer;
        Material runtimeMaterial;
        Mesh fan;
        int count;
        HumanoidMatch match;
        int lastScore = -1;
        float cheerStart = -100f, nextFind;

        void OnEnable()
        {
            Build();
            RenderPipelineManager.beginCameraRendering += OnBeginCamera;
            DrawnInstances += count;
        }

        void OnDisable()
        {
            RenderPipelineManager.beginCameraRendering -= OnBeginCamera;
            DrawnInstances = Mathf.Max(0, DrawnInstances - count);
            Release();
        }

        void Release()
        {
            if (buffer != null) { buffer.Release(); buffer = null; }
            if (runtimeMaterial != null) { Destroy(runtimeMaterial); runtimeMaterial = null; }
            if (fan != null) { Destroy(fan); fan = null; }
            count = 0;
        }

        void Build()
        {
            if (material == null || rows == null || rows.Length == 0) { count = 0; return; }
            var list = new List<Instance>(8192);
            var rng = new System.Random(seed);
            foreach (SeatRow row in rows)
            {
                Vector3 along = row.end - row.start;
                float length = along.magnitude;
                if (length < 0.01f) continue;
                Vector3 dir = along / length;
                float yaw = row.yawDegrees * Mathf.Deg2Rad;
                int n = Mathf.FloorToInt(length / seatSpacing) + 1;
                float occupancy = Mathf.Lerp(0.93f, 0.68f, tiers > 1 ? row.tier / (float)(tiers - 1) : 0f);
                for (int k = 0; k < n; k++)
                {
                    Vector3 p = row.start + dir * (k * seatSpacing);
                    float u = Vector3.Dot(p, dir) + 100f;
                    if (Mathf.Repeat(u, aisleEvery) < aisleWidth) continue;                      // a stairway: the same place on every tread
                    bool taken = rng.NextDouble() < occupancy;
                    Color shirt = Shirt(p.z, rng);
                    list.Add(new Instance
                    {
                        position = p + new Vector3((float)rng.NextDouble() - 0.5f, 0f, (float)rng.NextDouble() - 0.5f) * 0.03f,
                        yaw = yaw + ((float)rng.NextDouble() - 0.5f) * 0.14f,
                        color = new Vector4(shirt.r, shirt.g, shirt.b, taken ? 1f : 0f),
                        anim = new Vector4((float)rng.NextDouble() * 6.28f, 1.6f + (float)rng.NextDouble() * 2.2f, 0.92f + (float)rng.NextDouble() * 0.16f, (float)rng.NextDouble()),
                    });
                }
            }
            count = list.Count;
            if (count == 0) return;
            buffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, count, Marshal.SizeOf<Instance>());
            buffer.SetData(list);
            fan = BuildFanMesh();
            runtimeMaterial = new Material(material) { name = "Crowd (run time)" };
            runtimeMaterial.SetBuffer(CrowdBuffer, buffer);
        }

        Color Shirt(float z, System.Random rng)
        {
            float pWhite = Mathf.Clamp01(0.5f - 0.45f * Mathf.Clamp(z / (halfLength + 5f), -1f, 1f));   // white fans behind Goal Blue (z < 0)
            double r = rng.NextDouble();
            if (r < 0.16) return Neutrals[rng.Next(Neutrals.Length)];
            if (rng.NextDouble() < pWhite) return Color.Lerp(new Color(0.86f, 0.88f, 0.90f), Color.white, (float)rng.NextDouble());
            return Color.Lerp(new Color(0.62f, 0.07f, 0.09f), new Color(0.88f, 0.14f, 0.12f), (float)rng.NextDouble());
        }

        void Update()
        {
            if (runtimeMaterial == null) return;
            float cheer = 0f;
            if (match == null && Time.unscaledTime >= nextFind) { match = FindAnyObjectByType<HumanoidMatch>(); nextFind = Time.unscaledTime + 1f; }
            if (match != null)
            {
                int score = match.BlueScore + match.OrangeScore;
                if (lastScore >= 0 && score > lastScore) cheerStart = Time.unscaledTime;
                if (score < lastScore) cheerStart = -100f;                                 // a new match
                lastScore = score;
                float age = Time.unscaledTime - cheerStart;
                cheer = age < 0.4f ? age / 0.4f : Mathf.Clamp01(1f - (age - 0.4f) / 7f);
            }
            runtimeMaterial.SetFloat(CrowdTime, Time.unscaledTime);
            runtimeMaterial.SetFloat(CrowdCheer, cheer);
        }

        void OnBeginCamera(ScriptableRenderContext context, Camera camera)
        {
            if (buffer == null || runtimeMaterial == null || fan == null) return;
            if (camera.cameraType != CameraType.Game && camera.cameraType != CameraType.SceneView) return;
            var rp = new RenderParams(runtimeMaterial)
            {
                camera = camera,
                layer = gameObject.layer,
                worldBounds = bounds,
                shadowCastingMode = ShadowCastingMode.Off,
                receiveShadows = true,
            };
            Graphics.RenderMeshPrimitives(rp, fan, 0, count);
        }

        // ---------------------------------------------------------------------------------------------------- the fan
        /// <summary>One seated person on a seat, about 180 triangles. Origin on the tread under the seat, looking along +Z. See the shader for the vertex data.</summary>
        public static Mesh BuildFanMesh()
        {
            var v = new List<Vector3>(); var n = new List<Vector3>(); var c = new List<Color>(); var uv = new List<Vector3>(); var t = new List<int>();
            void Box(Vector3 center, Vector3 size, Color color, float a, float person, float arm, float upper)
            {
                Vector3 h = size * 0.5f;
                var faces = new (Vector3 normal, Vector3 right, Vector3 up)[]
                {
                    (Vector3.forward, Vector3.right, Vector3.up), (Vector3.back, Vector3.left, Vector3.up),
                    (Vector3.right, Vector3.back, Vector3.up), (Vector3.left, Vector3.forward, Vector3.up),
                    (Vector3.up, Vector3.right, Vector3.back), (Vector3.down, Vector3.right, Vector3.forward),
                };
                foreach (var f in faces)
                {
                    Vector3 fc = center + Vector3.Scale(f.normal, h);
                    Vector3 r = Vector3.Scale(f.right, h), u = Vector3.Scale(f.up, h);
                    int b = v.Count;
                    v.Add(fc - r - u); v.Add(fc + r - u); v.Add(fc + r + u); v.Add(fc - r + u);
                    for (int i = 0; i < 4; i++) { n.Add(f.normal); c.Add(new Color(color.r, color.g, color.b, a)); uv.Add(new Vector3(person, arm, upper)); }
                    t.Add(b); t.Add(b + 2); t.Add(b + 1); t.Add(b); t.Add(b + 3); t.Add(b + 2);   // wound so that the outside faces the viewer
                }
            }
            var seat = new Color(0.16f, 0.20f, 0.30f);
            var trousers = new Color(0.12f, 0.14f, 0.22f);
            var shoe = new Color(0.08f, 0.08f, 0.09f);
            var hair = new Color(0.10f, 0.07f, 0.05f);
            Box(new Vector3(0f, 0.40f, 0.02f), new Vector3(0.44f, 0.05f, 0.42f), seat, 0f, 0f, 0f, 0f);       // seat
            Box(new Vector3(0f, 0.64f, -0.21f), new Vector3(0.44f, 0.46f, 0.04f), seat, 0f, 0f, 0f, 0f);       // seat back
            Box(new Vector3(0f, 0.72f, -0.05f), new Vector3(0.40f, 0.50f, 0.22f), Color.white, 1f, 1f, 0f, 0.55f);   // torso (shirt)
            Box(new Vector3(0f, 1.09f, -0.03f), new Vector3(0.19f, 0.22f, 0.20f), Color.white, 0.5f, 1f, 0f, 1f);    // head (skin)
            Box(new Vector3(0f, 1.215f, -0.04f), new Vector3(0.205f, 0.06f, 0.215f), hair, 0f, 1f, 0f, 1f);          // hair
            for (int s = -1; s <= 1; s += 2)
            {
                Box(new Vector3(0.11f * s, 0.47f, 0.20f), new Vector3(0.15f, 0.13f, 0.38f), trousers, 0f, 1f, 0f, 0.1f);   // thigh
                Box(new Vector3(0.11f * s, 0.22f, 0.38f), new Vector3(0.14f, 0.40f, 0.14f), trousers, 0f, 1f, 0f, 0.05f);  // shin
                Box(new Vector3(0.11f * s, 0.04f, 0.43f), new Vector3(0.14f, 0.08f, 0.24f), shoe, 0f, 1f, 0f, 0f);         // shoe
                Box(new Vector3(0.25f * s, 0.76f, -0.04f), new Vector3(0.10f, 0.36f, 0.11f), Color.white, 1f, 1f, 1f, 0.55f);   // arm (sleeve)
                Box(new Vector3(0.25f * s, 0.52f, -0.04f), new Vector3(0.09f, 0.14f, 0.09f), Color.white, 0.5f, 1f, 1f, 0.55f); // hand (skin)
            }
            var mesh = new Mesh { name = "Fan" };
            mesh.SetVertices(v);
            mesh.SetNormals(n);
            mesh.SetColors(c);
            mesh.SetUVs(0, uv);
            mesh.SetTriangles(t, 0);
            mesh.bounds = new Bounds(new Vector3(0f, 0.8f, 0.1f), new Vector3(1f, 1.8f, 1f));
            mesh.UploadMeshData(true);
            return mesh;
        }
    }
}
