using System.Collections.Generic;
using FootballArena.Motor;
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
    /// Builds the physical humanoid from the footballer's skeleton (Assets/Characters/Footballer), and the MotorSkills
    /// training scene. Run from the menu Football Arena > Build Humanoid, or HumanoidBuilder.BuildAll().
    ///
    /// Body: 14 Rigidbody parts joined by ConfigurableJoints (the Walker recipe), placed at the character's bones in its T-pose, every part aligned with the world
    /// (x = the character's right, y = up, z = forward), so each joint axis means the same thing on every part:
    /// rotation about x bends forward/back, about z sideways, about y twists.
    /// </summary>
    public static class HumanoidBuilder
    {
        public const string Folder = "Assets/Characters/Footballer";
        public const string WhitePrefabPath = Folder + "/HumanoidWhite.prefab";
        public const string RedPrefabPath = Folder + "/HumanoidRed.prefab";
        public const string ScenePath = "Assets/Scenes/MotorSkills.unity";
        public const string KickPrefabPath = Folder + "/HumanoidKickWhite.prefab";
        public const string KickScenePath = "Assets/Scenes/MotorKick.unity";
        public const string BehaviorName = "Humanoid";
        public const string KickBehaviorName = "HumanoidKick";
        public const int TrainingBodies = 16;
        public const float Spacing = 8f;
        public const float KickSpacing = 25f;     // kicked balls must not reach the next lane in one episode


        [MenuItem("Football Arena/Build Humanoid and Motor Skills Scene")]
        public static void BuildAllMenu() => Debug.Log(BuildAll());

        public static string BuildAll()
        {
            motions = BakeMotions();
            var whiteMaterials = MakeWhiteMaterials();
            var white = BuildPrefab("character_white", WhitePrefabPath, whiteMaterials);
            BuildPrefab("character_red", RedPrefabPath, MakeRedMaterials());
            var kick = BuildPrefab("character_white", KickPrefabPath, whiteMaterials, kick: true);
            string scene = BuildScene(white, ScenePath, Spacing, false);
            string kickScene = BuildScene(kick, KickScenePath, KickSpacing, true);
            return $"Built {WhitePrefabPath}, {RedPrefabPath}, {KickPrefabPath}, {scene} and {kickScene}.";
        }

        // ------------------------------------------------------------------------------------------ motions

        public const string MotionsFolder = Folder + "/Motions";

        /// <summary>The Mixamo clips used as imitation references: file, asset name, loops, is a kick.</summary>
        static readonly (string file, string name, bool loop, bool kick)[] Clips =
        {
            ("Idle.fbx", "Idle", true, false),
            ("Ch38_nonPBR@Walking.fbx", "Walk", true, false),
            ("Ch38_nonPBR@Dribble.fbx", "Jog", true, false),
            ("Ch38_nonPBR@Soccer Pass.fbx", "Pass", false, true),
            ("Ch38_nonPBR@Strike Foward Jog.fbx", "Shot", false, true),
            ("Ch38_nonPBR@Run To Stop.fbx", "Stop", false, false),   // stopping: played on a walk-to-stand switch
        };

        static Dictionary<string, MotionClip> motions = new Dictionary<string, MotionClip>();

        static MotionClip Motion(string name) => motions != null && motions.TryGetValue(name, out var m) ? m : null;

        /// <summary>
        /// Bake every clip into poses of the 14 physics parts. The clips are Generic (raw bone curves, with root motion),
        /// so they are sampled on a copy of the character with its Animator removed. A part's pose is its bone's:
        /// position = the bone's position (each part's pivot is its bone), rotation = bone rotation x inverse(the bone's
        /// T-pose rotation), since every part has rotation identity in the T-pose the body was built in.
        /// </summary>
        public static Dictionary<string, MotionClip> BakeMotions()
        {
            var result = new Dictionary<string, MotionClip>();
            if (!AssetDatabase.IsValidFolder(MotionsFolder)) AssetDatabase.CreateFolder(Folder, "Motions");
            var source = AssetDatabase.LoadAssetAtPath<GameObject>(Folder + "/character_white.fbx");
            var instance = (GameObject)Object.Instantiate(source);
            instance.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            var animator = instance.GetComponent<Animator>();
            var parts = Layout(animator);
            int n = parts.Count;
            var bones = new Transform[n];
            var tpose = new Quaternion[n];
            for (int i = 0; i < n; i++) { bones[i] = animator.GetBoneTransform(parts[i].bone); tpose[i] = bones[i].rotation; }
            var leftToes = animator.GetBoneTransform(HumanBodyBones.LeftToes);
            var rightToes = animator.GetBoneTransform(HumanBodyBones.RightToes);
            Object.DestroyImmediate(animator);              // a Humanoid Animator stops Generic clips from sampling

            try
            {
                foreach (var c in Clips)
                {
                    AnimationClip anim = null;
                    foreach (Object o in AssetDatabase.LoadAllAssetsAtPath(Folder + "/" + c.file))
                        if (o is AnimationClip a && !a.name.StartsWith("__preview")) { anim = a; break; }
                    if (anim == null) { Debug.LogWarning($"No animation in {c.file}: skipped"); continue; }

                    int frames = Mathf.RoundToInt(anim.length * anim.frameRate) + 1;
                    var clip = ScriptableObject.CreateInstance<MotionClip>();
                    clip.name = c.name;
                    clip.sourceFile = c.file;
                    clip.frameRate = anim.frameRate;
                    clip.loop = c.loop;
                    clip.segmentCount = n;
                    clip.positions = new Vector3[frames * n];
                    clip.rotations = new Quaternion[frames * n];
                    var toes = new Vector3[frames, 2];
                    for (int f = 0; f < frames; f++)
                    {
                        anim.SampleAnimation(instance, Mathf.Min(f / anim.frameRate, anim.length));
                        for (int i = 0; i < n; i++)
                        {
                            Quaternion rot = bones[i].rotation * Quaternion.Inverse(tpose[i]);
                            // Aim the part at its child's joint. The clip's skeleton has bones our body does not (three
                            // spine bones for our two parts), so the bone's own rotation can leave the child's joint
                            // several cm away; turning the part the least amount that points it at the child keeps the
                            // reference a pose the jointed body can actually take.
                            int child = AimChild(parts, i);
                            if (child >= 0)
                            {
                                Vector3 rest = rot * (parts[child].pivot - parts[i].pivot);
                                Vector3 actual = bones[child].position - bones[i].position;
                                rot = Quaternion.FromToRotation(rest, actual) * rot;
                            }
                            clip.positions[f * n + i] = bones[i].position;
                            clip.rotations[f * n + i] = rot;
                        }
                        toes[f, 0] = leftToes.position;
                        toes[f, 1] = rightToes.position;
                    }

                    if (c.kick) FindStrike(clip, parts, toes, frames);

                    string path = MotionsFolder + "/" + c.name + ".asset";
                    var existing = AssetDatabase.LoadAssetAtPath<MotionClip>(path);
                    if (existing != null) { EditorUtility.CopySerialized(clip, existing); Object.DestroyImmediate(clip); clip = existing; }
                    else AssetDatabase.CreateAsset(clip, path);
                    EditorUtility.SetDirty(clip);
                    result[c.name] = clip;
                }
            }
            finally { Object.DestroyImmediate(instance); }
            AssetDatabase.SaveAssets();
            return result;
        }

        /// <summary>The part this part is aimed at when baking: the next part along a spine or limb chain, or -1.</summary>
        static int AimChild(List<Part> parts, int i)
        {
            string name = parts[i].name;
            string next = name == "Spine" ? "Chest" : name == "Chest" ? "Head"
                        : name.EndsWith("UpperLeg") ? name.Replace("UpperLeg", "LowerLeg")
                        : name.EndsWith("LowerLeg") ? name.Replace("LowerLeg", "Foot")
                        : name.EndsWith("UpperArm") ? name.Replace("UpperArm", "LowerArm") : null;
            return next == null ? -1 : parts.FindIndex(p => p.name == next);
        }

        /// <summary>
        /// The strike: the frame where a toe moves fastest along the ground is the moment of contact. The ball goes just
        /// in front of that toe (one ball radius along its motion), on the ground.
        /// </summary>
        static void FindStrike(MotionClip clip, List<Part> parts, Vector3[,] toes, int frames)
        {
            float best = -1f;
            for (int f = 1; f < frames; f++)
                for (int side = 0; side < 2; side++)
                {
                    Vector3 v = (toes[f, side] - toes[f - 1, side]) * clip.frameRate;
                    v.y = 0f;
                    if (v.magnitude <= best) continue;
                    best = v.magnitude;
                    clip.strikeTime = f / clip.frameRate;
                    clip.strikeFoot = parts.FindIndex(p => p.name == (side == 0 ? "LeftFoot" : "RightFoot"));
                    Vector3 ball = toes[f, side] + v.normalized * 0.11f;
                    clip.ballPosition = new Vector3(ball.x, 0f, ball.z);
                }
            clip.isKick = true;
        }

        // ------------------------------------------------------------------------------------------ materials

        internal static Material Lit(string name, Color color, Texture2D baseMap = null, Texture2D normal = null, float smoothness = 0.35f)
        {
            string path = Folder + "/Materials/" + name + ".mat";
            if (!AssetDatabase.IsValidFolder(Folder + "/Materials")) AssetDatabase.CreateFolder(Folder, "Materials");
            var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (mat == null) { mat = new Material(Shader.Find("Universal Render Pipeline/Lit")); AssetDatabase.CreateAsset(mat, path); }
            mat.shader = Shader.Find("Universal Render Pipeline/Lit");
            mat.SetColor("_BaseColor", color);
            mat.SetTexture("_BaseMap", baseMap);
            if (normal != null)
            {
                MarkNormalMap(normal);
                mat.SetTexture("_BumpMap", normal);
                mat.EnableKeyword("_NORMALMAP");
            }
            mat.SetFloat("_Smoothness", smoothness);
            mat.SetFloat("_Metallic", 0f);
            EditorUtility.SetDirty(mat);
            return mat;
        }

        static void MarkNormalMap(Texture2D tex)
        {
            var imp = (TextureImporter)AssetImporter.GetAtPath(AssetDatabase.GetAssetPath(tex));
            if (imp != null && imp.textureType != TextureImporterType.NormalMap) { imp.textureType = TextureImporterType.NormalMap; imp.SaveAndReimport(); }
        }

        static Texture2D Tex(string name) => AssetDatabase.LoadAssetAtPath<Texture2D>(Folder + "/Textures_character_white/" + name + ".png");

        static Dictionary<string, Material> MakeWhiteMaterials() => new Dictionary<string, Material>
        {
            ["Ch38_body"] = Lit("Footballer_Body", Color.white, Tex("Ch38_1001_Diffuse"), Tex("Ch38_1001_Normal"), 0.3f),
            ["Ch38_hair"] = Lit("Footballer_Hair", Color.white, Tex("Ch38_1002_Diffuse"), Tex("Ch38_1002_Normal"), 0.4f),
        };

        static Dictionary<string, Material> MakeRedMaterials() => new Dictionary<string, Material>
        {
            ["Beta_HighLimbsGeoSG3"] = Lit("Mannequin_Red", Palette.TeamOrange, null, null, 0.45f),
            ["Beta_Joints_MAT1"] = Lit("Mannequin_Joints", new Color(0.12f, 0.12f, 0.14f), null, null, 0.5f),
        };

        // ------------------------------------------------------------------------------------------ body

        enum Axis { X, Y, Z }

        class Part
        {
            public string name; public HumanBodyBones bone; public string parent;
            public Vector3 pivot; public Vector3 end;            // world positions in the T-pose
            public float radius; public float mass;
            public Vector3 twist, swingY, swingZ;                // (lower, upper, enabled 0/1) in degrees
            public bool revolute; public Quaternion anchor = Quaternion.identity;
            public bool foot;
        }

        static Vector3 L(float lower, float upper) => new Vector3(lower, upper, 1f);
        static readonly Vector3 Off = Vector3.zero;

        // Masses follow ML-Agents' Walker (109 kg, heavy legs and feet): a light 1.2 kg foot under a 72 kg body let the
        // iterative joint solver stretch the ankle apart and the shin tipped over the foot (docs/MOTOR_SKILLS.md).
        static List<Part> Layout(Animator a)
        {
            Vector3 P(HumanBodyBones b) => a.GetBoneTransform(b).position;
            var parts = new List<Part>
            {
                new Part { name = "Hips", bone = HumanBodyBones.Hips, pivot = P(HumanBodyBones.Hips), radius = 0.12f, mass = 15f },
                new Part { name = "Spine", bone = HumanBodyBones.Spine, parent = "Hips", pivot = P(HumanBodyBones.Spine), end = P(HumanBodyBones.UpperChest),
                           radius = 0.11f, mass = 10f, twist = L(-30, 45), swingY = L(-30, 30), swingZ = L(-25, 25) },
                new Part { name = "Chest", bone = HumanBodyBones.UpperChest, parent = "Spine", pivot = P(HumanBodyBones.UpperChest), end = P(HumanBodyBones.Neck),
                           radius = 0.12f, mass = 8f, twist = L(-20, 30), swingY = L(-25, 25), swingZ = L(-20, 20) },
                new Part { name = "Head", bone = HumanBodyBones.Neck, parent = "Chest", pivot = P(HumanBodyBones.Neck), radius = 0.11f, mass = 6f,
                           twist = L(-40, 40), swingY = L(-60, 60), swingZ = L(-30, 30) },
            };
            foreach (bool left in new[] { true, false })
            {
                string s = left ? "Left" : "Right";
                HumanBodyBones B(HumanBodyBones l, HumanBodyBones r) => left ? l : r;
                var upLeg = B(HumanBodyBones.LeftUpperLeg, HumanBodyBones.RightUpperLeg);
                var leg = B(HumanBodyBones.LeftLowerLeg, HumanBodyBones.RightLowerLeg);
                var foot = B(HumanBodyBones.LeftFoot, HumanBodyBones.RightFoot);
                var toes = B(HumanBodyBones.LeftToes, HumanBodyBones.RightToes);
                var arm = B(HumanBodyBones.LeftUpperArm, HumanBodyBones.RightUpperArm);
                var fore = B(HumanBodyBones.LeftLowerArm, HumanBodyBones.RightLowerArm);
                var hand = B(HumanBodyBones.LeftHand, HumanBodyBones.RightHand);
                float side = left ? -1f : 1f;
                // Rotation about +x swings a hanging limb backward, so hip flexion (thigh forward) is negative.
                parts.Add(new Part { name = s + "UpperLeg", bone = upLeg, parent = "Hips", pivot = P(upLeg), end = P(leg), radius = 0.075f, mass = 14f,
                                     twist = L(-100, 30), swingY = L(-30, 30), swingZ = L(-35, 35) });
                parts.Add(new Part { name = s + "LowerLeg", bone = leg, parent = s + "UpperLeg", pivot = P(leg), end = P(foot), radius = 0.055f, mass = 7f,
                                     revolute = true, twist = L(0, 140) });
                parts.Add(new Part { name = s + "Foot", bone = foot, parent = s + "LowerLeg", pivot = P(foot), end = P(toes), radius = 0.05f, mass = 5f,
                                     twist = L(-30, 50), swingY = Off, swingZ = L(-25, 25), foot = true });
                parts.Add(new Part { name = s + "UpperArm", bone = arm, parent = "Chest", pivot = P(arm), end = P(fore), radius = 0.05f, mass = 4f,
                                     twist = L(-60, 60), swingY = L(-90, 90), swingZ = L(-90, 90) });
                // Elbow: a hinge about the vertical axis in the T-pose; the forearm folds forward.
                parts.Add(new Part { name = s + "LowerArm", bone = fore, parent = s + "UpperArm", pivot = P(fore),
                                     end = P(hand) + (P(hand) - P(fore)).normalized * 0.18f, radius = 0.04f, mass = 5f,
                                     revolute = true, anchor = Quaternion.FromToRotation(Vector3.right, Vector3.up),
                                     twist = left ? L(0, 140) : L(-140, 0) });
            }
            return parts;
        }

        static GameObject BuildPrefab(string model, string prefabPath, Dictionary<string, Material> materials, bool kick = false)
        {
            var source = AssetDatabase.LoadAssetAtPath<GameObject>(Folder + "/" + model + ".fbx");
            if (source == null) throw new System.Exception($"Missing {Folder}/{model}.fbx");
            // the physics body is always built from the white footballer, so both skins share one body and one policy
            var bodySource = AssetDatabase.LoadAssetAtPath<GameObject>(Folder + "/character_white.fbx");

            var root = new GameObject(System.IO.Path.GetFileNameWithoutExtension(prefabPath));
            var layoutInstance = (GameObject)Object.Instantiate(bodySource);
            var parts = Layout(layoutInstance.GetComponent<Animator>());
            Object.DestroyImmediate(layoutInstance);

            var visual = (GameObject)PrefabUtility.InstantiatePrefab(source);
            visual.name = "Skin";
            visual.transform.SetParent(root.transform, false);
            var animator = visual.GetComponent<Animator>();
            animator.enabled = false;                      // the physics poses the skin, not animation
            foreach (var r in visual.GetComponentsInChildren<SkinnedMeshRenderer>())
            {
                var mats = r.sharedMaterials;
                for (int i = 0; i < mats.Length; i++) if (mats[i] != null && materials.TryGetValue(mats[i].name, out var m)) mats[i] = m;
                r.sharedMaterials = mats;
                r.updateWhenOffscreen = true;
            }

            var body = root.AddComponent<HumanoidBody>();
            var byName = new Dictionary<string, Rigidbody>();
            // All parts sit side by side under one plain parent and are joined only by ConfigurableJoints:
            // nesting Rigidbodies makes resets and transforms fight each other.
            Transform physics = new GameObject("Physics").transform;
            physics.SetParent(root.transform, false);
            foreach (Part p in parts)
            {
                var go = new GameObject(p.name);
                go.transform.SetParent(physics, false);
                go.transform.SetPositionAndRotation(p.pivot, Quaternion.identity);

                var rb = go.AddComponent<Rigidbody>();
                rb.mass = p.mass;
                rb.linearDamping = 0.05f;
                rb.angularDamping = 0.05f;
                rb.interpolation = RigidbodyInterpolation.None;
                rb.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;
                rb.solverIterations = 12;              // as in the Walker project; the project default (6, 1) is for the football
                rb.solverVelocityIterations = 12;
                rb.maxAngularVelocity = 50f;
                byName[p.name] = rb;

                AddCollider(go, p);
                var contact = go.AddComponent<GroundContact>();
                Transform bone = animator.GetBoneTransform(p.bone);
                var seg = new Segment
                {
                    name = p.name, rb = rb, contact = contact, isFoot = p.foot, bone = bone,
                    startPosition = p.pivot, startRotation = Quaternion.identity,
                    boneRotationOffset = bone != null ? bone.rotation : Quaternion.identity,   // the part's rotation is identity here
                    bonePositionOffset = bone != null && p.parent == null ? go.transform.InverseTransformPoint(bone.position) : Vector3.zero,
                };
                if (p.parent != null) seg.joint = Joint(go, byName[p.parent], p, seg);
                body.segments.Add(seg);
            }
            body.standingHipsHeight = parts[0].pivot.y;
            body.standingHeadHeight = parts.Find(p => p.name == "Head").pivot.y;   // the Head part's origin is the neck joint

            HumanoidAgent agent = kick ? root.AddComponent<HumanoidKickAgent>() : root.AddComponent<HumanoidAgent>();
            agent.body = body;
            agent.motions = new[] { Motion("Idle"), Motion("Walk"), Motion("Jog") };
            agent.stopMotion = Motion("Stop");
            if (agent is HumanoidKickAgent kicker) { kicker.passMotion = Motion("Pass"); kicker.shotMotion = Motion("Shot"); }
            agent.MaxStep = kick ? 500 : 3000;                      // 10 s to reach and kick the ball; 60 s of walking (50 Hz)
            var bp = root.GetComponent<BehaviorParameters>();
            bp.BehaviorName = kick ? KickBehaviorName : BehaviorName;
            bp.BrainParameters.VectorObservationSize = kick
                ? HumanoidKickAgent.KickObservationSize(body.segments.Count, body.JointedCount)
                : HumanoidAgent.ObservationSize(body.segments.Count, body.JointedCount);
            bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(body.ActionCount);
            var requester = root.AddComponent<Unity.MLAgents.DecisionRequester>();
            requester.DecisionPeriod = 5;                           // 10 decisions per second, as in the Walker
            requester.TakeActionsBetweenDecisions = true;

            var prefab = PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
            Object.DestroyImmediate(root);
            return prefab;
        }

        /// <summary>
        /// A ConfigurableJoint to the parent part: no sliding, rotation limited per axis, and a slerp drive (the muscle)
        /// pulling toward the target rotation. Joint axes: x = the character's right (bends forward/back), y = up,
        /// z = forward; the elbow's hinge axis is turned to point up.
        /// </summary>
        static ConfigurableJoint Joint(GameObject go, Rigidbody parent, Part p, Segment seg)
        {
            var j = go.AddComponent<ConfigurableJoint>();
            j.connectedBody = parent;
            j.anchor = Vector3.zero;
            j.autoConfigureConnectedAnchor = true;
            // ConfigurableJoint rotates about its axis in the opposite sense to the right-hand rule used everywhere else
            // here (tests showed a +90 knee target bending the knee forward), so the axis points the other way.
            j.axis = -(p.anchor * Vector3.right);
            j.secondaryAxis = p.anchor * Vector3.up;
            j.xMotion = j.yMotion = j.zMotion = ConfigurableJointMotion.Locked;
            j.enableCollision = false;
            j.projectionMode = JointProjectionMode.PositionAndRotation;   // as in the Walker: pull stretched joints back together
            j.projectionDistance = 0.1f;

            seg.driveX = p.twist.z > 0f;
            seg.driveY = !p.revolute && p.swingY.z > 0f;
            seg.driveZ = !p.revolute && p.swingZ.z > 0f;
            seg.lowX = p.twist.x; seg.highX = p.twist.y;
            seg.limitY = seg.driveY ? Mathf.Max(Mathf.Abs(p.swingY.x), Mathf.Abs(p.swingY.y)) : 0f;
            seg.limitZ = seg.driveZ ? Mathf.Max(Mathf.Abs(p.swingZ.x), Mathf.Abs(p.swingZ.y)) : 0f;

            j.angularXMotion = seg.driveX ? ConfigurableJointMotion.Limited : ConfigurableJointMotion.Locked;
            j.angularYMotion = seg.driveY ? ConfigurableJointMotion.Limited : ConfigurableJointMotion.Locked;
            j.angularZMotion = seg.driveZ ? ConfigurableJointMotion.Limited : ConfigurableJointMotion.Locked;
            j.lowAngularXLimit = new SoftJointLimit { limit = seg.lowX };
            j.highAngularXLimit = new SoftJointLimit { limit = seg.highX };
            j.angularYLimit = new SoftJointLimit { limit = seg.limitY };
            j.angularZLimit = new SoftJointLimit { limit = seg.limitZ };
            j.rotationDriveMode = RotationDriveMode.Slerp;
            j.slerpDrive = new JointDrive { positionSpring = 40000f, positionDamper = 5000f, maximumForce = 20000f };
            return j;
        }

        static void AddCollider(GameObject go, Part p)
        {
            Vector3 local = p.end - p.pivot;
            switch (p.name)
            {
                case "Hips":
                    var hips = go.AddComponent<CapsuleCollider>();
                    hips.direction = 0; hips.radius = p.radius; hips.height = 0.32f; hips.center = new Vector3(0f, -0.02f, 0f);
                    return;
                case "Chest":
                    var chest = go.AddComponent<CapsuleCollider>();
                    chest.direction = 0; chest.radius = p.radius; chest.height = 0.36f; chest.center = new Vector3(0f, local.y * 0.5f, 0f);
                    return;
                case "Head":
                    var head = go.AddComponent<SphereCollider>();
                    head.radius = p.radius; head.center = new Vector3(0f, 0.17f, 0.02f);
                    return;
            }
            if (p.foot)
            {
                // a flat box from heel to toe tip, its sole on the ground in the T-pose
                var box = go.AddComponent<BoxCollider>();
                float sole = -p.pivot.y, top = 0.08f - p.pivot.y;
                float heel = -0.07f, toe = local.z + 0.07f;
                box.size = new Vector3(0.1f, top - sole, toe - heel);
                box.center = new Vector3(local.x * 0.5f, (top + sole) * 0.5f, (toe + heel) * 0.5f);
                return;
            }
            var capsule = go.AddComponent<CapsuleCollider>();
            Vector3 abs = new Vector3(Mathf.Abs(local.x), Mathf.Abs(local.y), Mathf.Abs(local.z));
            capsule.direction = abs.x >= abs.y && abs.x >= abs.z ? 0 : abs.y >= abs.z ? 1 : 2;
            capsule.radius = p.radius;
            capsule.height = local.magnitude;
            capsule.center = local * 0.5f;
        }

        // ------------------------------------------------------------------------------------------ scene

        static string BuildScene(GameObject prefab, string path, float spacing, bool kick)
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            var ground = GameObject.CreatePrimitive(PrimitiveType.Cube);
            ground.name = "Ground";
            ground.transform.localScale = new Vector3(TrainingBodies * spacing + 40f, 1f, 600f);
            ground.transform.position = new Vector3((TrainingBodies - 1) * spacing * 0.5f, -0.5f, 250f);
            ground.AddComponent<TrainingGround>();
            ground.GetComponent<Renderer>().sharedMaterial = Lit("MotorGround", Palette.TurfDark, null, null, 0.1f);
            string grassPath = Folder + "/Materials/Grass.physicMaterial";
            var friction = AssetDatabase.LoadAssetAtPath<PhysicsMaterial>(grassPath);
            if (friction == null) { friction = new PhysicsMaterial("Grass"); AssetDatabase.CreateAsset(friction, grassPath); }
            friction.dynamicFriction = 0.8f; friction.staticFriction = 0.9f; friction.frictionCombine = PhysicsMaterialCombine.Average;
            EditorUtility.SetDirty(friction);
            ground.GetComponent<Collider>().sharedMaterial = friction;

            Transform first = null;
            var watched = new List<Transform>();
            for (int i = 0; i < TrainingBodies; i++)
            {
                var start = new GameObject("Start " + (i + 1).ToString("00")).transform;
                start.position = new Vector3(i * spacing, 0f, 0f);
                var h = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene);
                h.name = "Humanoid " + (i + 1).ToString("00");
                h.transform.position = start.position;
                var agent = h.GetComponent<HumanoidAgent>();
                agent.startPoint = start;
                if (kick) AddBallAndTarget((HumanoidKickAgent)agent, start.position, i + 1);
                EditorUtility.SetDirty(agent);
                PrefabUtility.RecordPrefabInstancePropertyModifications(agent);
                Transform hips = h.GetComponent<HumanoidBody>().segments[0].rb.transform;
                watched.Add(hips);
                if (i == 0) first = hips;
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
            camGo.transform.position = new Vector3(4f, 1.6f, -3f);
            camGo.AddComponent<FollowCamera>().target = first;

            // watch all 16 at once (TrainingViewer): kicks are seen from the side, with the ball and target in view
            var viewer = new GameObject("Training Viewer").AddComponent<TrainingViewer>();
            viewer.mainCamera = cam;
            viewer.targets = watched;
            viewer.follow = true;
            viewer.offset = kick ? new Vector3(4f, 1.5f, 1.2f) : new Vector3(3.2f, 1.4f, -2.4f);
            viewer.lookOffset = kick ? new Vector3(0f, 0.8f, 1.4f) : new Vector3(0f, 0.9f, 0f);

            EditorSceneManager.SaveScene(scene, path);
            return path;
        }

        /// <summary>A size-5 football (0.43 kg, 22 cm) and a flat target disc for one kicking humanoid.</summary>
        static void AddBallAndTarget(HumanoidKickAgent agent, Vector3 start, int number)
        {
            var ballGo = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            ballGo.name = "Ball " + number.ToString("00");
            ballGo.transform.localScale = Vector3.one * 0.22f;
            ballGo.transform.position = start + new Vector3(0f, 0.11f, 1.5f);
            ballGo.GetComponent<Renderer>().sharedMaterial = Lit("KickBall", Palette.Ball, null, null, 0.5f);
            string bouncePath = Folder + "/Materials/KickBall.physicMaterial";
            var bounce = AssetDatabase.LoadAssetAtPath<PhysicsMaterial>(bouncePath);
            if (bounce == null) { bounce = new PhysicsMaterial("KickBall"); AssetDatabase.CreateAsset(bounce, bouncePath); }
            bounce.bounciness = 0.6f; bounce.dynamicFriction = 0.4f; bounce.staticFriction = 0.5f;
            EditorUtility.SetDirty(bounce);
            ballGo.GetComponent<SphereCollider>().sharedMaterial = bounce;
            var rb = ballGo.AddComponent<Rigidbody>();
            rb.mass = 0.43f;
            rb.linearDamping = 0.2f;
            rb.angularDamping = 0.8f;
            rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;   // a shot moves 40 cm per physics step
            var touch = ballGo.AddComponent<BallTouch>();
            touch.body = agent.body;

            var marker = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            marker.name = "Target " + number.ToString("00");
            Object.DestroyImmediate(marker.GetComponent<Collider>());              // a picture only: the ball rolls over it
            marker.transform.localScale = new Vector3(2f, 0.005f, 2f);
            marker.transform.position = start + new Vector3(0f, 0.01f, 16.5f);
            marker.GetComponent<Renderer>().sharedMaterial = Lit("KickTarget", Palette.TeamOrange, null, null, 0.2f);

            agent.ball = touch;
            agent.targetMarker = marker.transform;
            EditorUtility.SetDirty(touch);
        }
    }
}
