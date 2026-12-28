using System;
using System.Collections.Generic;
using FootballArena.Motor;
using FootballArena.Visual;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace FootballArena.EditorTools
{
    /// <summary>
    /// Players for training without the Editor (training/ppo_trainer.py --env, experiments/continuous/train_forever.py):
    /// MotorKickTrain (kicker), MotorKickTrain32 (32 kickers in one player: kicker training), MotorWalkTrain (walker) and
    /// HumanoidMatchTrain (walkers inside full matches), in Builds/.
    /// Each is built from a temporary copy of its scene with everything that only draws switched off (cameras, lights,
    /// HUD, TrainingViewer and its snapshots, stadium crowd): the scenes themselves are not changed.
    /// HumanoidMatchTrain is made from the CURRENT HumanoidMatch.unity (current pitch and kicker) with the four walkers
    /// trainable, as HumanoidMatchTrain.unity once was; that scene file is older than the match now.
    /// Menu: Football Arena > Build Headless Training Players. Command line:
    ///   unity build --target StandaloneWindows64 --execute-method FootballArena.EditorTools.HeadlessBuild.BuildAll
    /// MotorKickTrain32 (BuildKick32) gives 9 to 18% more steps/s than MotorKickTrain at the same memory; the held-out
    /// evaluation stays on the 16-kicker one.
    /// </summary>
    public static class HeadlessBuild
    {
        [MenuItem("Football Arena/Build Headless Training Players")]
        public static void BuildAll()
        {
            BuildKick();
            BuildKick32();
            BuildWalk();
            BuildWalkMatch();
        }

        public static void BuildKick() => Build(HumanoidBuilder.KickScenePath, "MotorKickTrain", null);
        public static void BuildKick32() => Build(HumanoidBuilder.KickScenePath, "MotorKickTrain32", TwiceTheKickers);
        public static void BuildWalk() => Build(HumanoidBuilder.ScenePath, "MotorWalkTrain", null);
        public static void BuildWalkMatch() => Build(HumanoidMatchBuilder.ScenePath, "HumanoidMatchTrain", TrainableWalkers);

        /// <summary>A second walker player, so that training the in-between starts (HumanoidAgent.StartPaceMin) leaves MotorWalkTrain alone.</summary>
        public static void BuildWalkStarts() => Build(HumanoidBuilder.ScenePath, "MotorWalkStarts", null);

        /// <summary>The walker player with the start and stop clips (Resources/Transitions, TransitionBaker).</summary>
        public static void BuildWalkClips() => Build(HumanoidBuilder.ScenePath, "MotorWalkClips", null);

        /// <summary>
        /// MatchEvalPlayer (experiments/continuous/evaluate_match.py): the official match evaluation headless, every walker and
        /// kicker taking its actions from the program that runs it, so any checkpoint plays without a rebuild (MatchEvalRunner).
        /// </summary>
        [MenuItem("Football Arena/Build Headless Match Evaluation Player")]
        public static void BuildMatchEval() => Build(HumanoidMatchBuilder.ScenePath, "MatchEvalPlayer", Evaluation);

        /// <summary>The same player in a second folder, so that a new build leaves the one the training supervisor uses alone.</summary>
        public static void BuildMatchEval2() => Build(HumanoidMatchBuilder.ScenePath, "MatchEvalPlayer2", Evaluation);

        /// <summary>A third folder, so that trying the softer walk start leaves both players above as they are.</summary>
        public static void BuildMatchEval3() => Build(HumanoidMatchBuilder.ScenePath, "MatchEvalPlayer3", Evaluation);

        /// <summary>A fourth folder, for the pass work (the kick-off drill, the timed receive): the three above stay as they are.</summary>
        public static void BuildMatchEval4() => Build(HumanoidMatchBuilder.ScenePath, "MatchEvalPlayer4", Evaluation);

        /// <summary>A fifth folder: per-team counts, the timed receive for one team (recvteam) and one team's own policies (split).</summary>
        public static void BuildMatchEval5() => Build(HumanoidMatchBuilder.ScenePath, "MatchEvalPlayer5", Evaluation);

        /// <summary>A sixth folder: the approach after a first touch (restApproach, tightLoop), its counts and the run-on kick-off drill.</summary>
        public static void BuildMatchEval6() => Build(HumanoidMatchBuilder.ScenePath, "MatchEvalPlayer6", Evaluation);

        /// <summary>New folders for the rolling-ball kick (rollkick), so that the players training and the game's evaluation use stay as they are.</summary>
        public static void BuildKickRoll32() => Build(HumanoidBuilder.KickScenePath, "MotorKickRoll32", TwiceTheKickers);
        public static void BuildMatchEval8() => Build(HumanoidMatchBuilder.ScenePath, "MatchEvalPlayer8", Evaluation);
        /// <summary>With continued re-aiming (kick_ball_roll_reaim, flag rollreaim), in new folders: the two above may be in use.</summary>
        public static void BuildKickRoll32b() => Build(HumanoidBuilder.KickScenePath, "MotorKickRoll32b", TwiceTheKickers);
        public static void BuildMatchEval9() => Build(HumanoidMatchBuilder.ScenePath, "MatchEvalPlayer9", Evaluation);
        /// <summary>A tenth folder: the goal guard (flags guard, guardteam).</summary>
        public static void BuildMatchEval10() => Build(HumanoidMatchBuilder.ScenePath, "MatchEvalPlayer10", Evaluation);
        /// <summary>A seventh folder: the what-if measurements of close control (flags whatif, kickroll) and the 15 s first-touch count.</summary>
        public static void BuildMatchEval7() => Build(HumanoidMatchBuilder.ScenePath, "MatchEvalPlayer7", Evaluation);

        static void Evaluation()
        {
            var match = UnityEngine.Object.FindAnyObjectByType<HumanoidMatch>();
            match.autoRestart = true;
            match.smoothPlay = false;       // as in the official evaluations, whatever the scene has
            match.steadyActions = match.shotsInsideGoal = match.timedReceive = false;    // on in the game; here only with -matchFlags, so that no flags means none
            match.kickOffPass = true;
            match.kickOffSide = true;
            match.endAtFullTime = false;
            match.matchSeconds = 180f;
            Changed(match);
            match.gameObject.AddComponent<MatchEvalRunner>().match = match;
            int served = 0;
            foreach (var bp in UnityEngine.Object.FindObjectsByType<BehaviorParameters>(FindObjectsInactive.Include))
            {
                bp.BehaviorType = BehaviorType.Default;
                Changed(bp);
                served++;
            }
            if (served != 8) throw new Exception("Expected 4 walkers and 4 kickers in the match scene, found " + served + " policies");
        }

        static void Build(string source, string name, Action prepare)
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) throw new Exception("Cancelled");
            Scene scene = EditorSceneManager.OpenScene(source, OpenSceneMode.Single);
            prepare?.Invoke();
            StopDrawing();
            string copy = "Assets/Scenes/Headless_" + name + ".unity";
            if (!EditorSceneManager.SaveScene(scene, copy, true)) throw new Exception("Could not save " + copy);
            try
            {
                // the open source scene is now modified (and must never be saved): opening the copy drops those changes,
                // or BuildPlayer stops at the "Scene(s) Have Been Modified" dialog
                EditorSceneManager.OpenScene(copy, OpenSceneMode.Single);
                BuildReport r = BuildPipeline.BuildPlayer(new BuildPlayerOptions
                {
                    scenes = new[] { copy },
                    locationPathName = "Builds/" + name + "/" + name + ".exe",
                    target = BuildTarget.StandaloneWindows64,
                    options = BuildOptions.None
                });
                if (r.summary.result != BuildResult.Succeeded) throw new Exception(name + " build failed: " + r.summary.result);
                Debug.Log("Built Builds/" + name);
            }
            finally
            {
                EditorSceneManager.OpenScene(source, OpenSceneMode.Single);   // drops the unsaved changes
                AssetDatabase.DeleteAsset(copy);                              // the copy made above
            }
        }

        /// <summary>The match forever, with the walkers asking the trainer for their actions and the kickers on their model.</summary>
        static void TrainableWalkers()
        {
            var match = UnityEngine.Object.FindAnyObjectByType<HumanoidMatch>();
            match.autoRestart = true;
            match.smoothPlay = false;   // the official evaluations run with it off; the scene may have it on (the user's viewing setting)
            match.steadyActions = match.shotsInsideGoal = match.timedReceive = false;    // training as before: sampled actions
            match.endAtFullTime = false;
            Changed(match);
            int walkers = 0;
            foreach (var bp in UnityEngine.Object.FindObjectsByType<BehaviorParameters>(FindObjectsInactive.Include))
            {
                bool walker = bp.BehaviorName == HumanoidBuilder.BehaviorName;
                bp.BehaviorType = walker ? BehaviorType.Default : BehaviorType.InferenceOnly;
                Changed(bp);
                if (walker) walkers++;
            }
            if (walkers != 4) throw new Exception("Expected 4 walkers in the match scene, found " + walkers);
        }

        /// <summary>A second block of lanes beside the first (kicker, start, ball, target), and ground under it.</summary>
        static void TwiceTheKickers()
        {
            Vector3 across = Vector3.right * (HumanoidBuilder.TrainingBodies * HumanoidBuilder.KickSpacing);
            var kickers = UnityEngine.Object.FindObjectsByType<HumanoidKickAgent>(FindObjectsInactive.Include);
            if (kickers.Length != HumanoidBuilder.TrainingBodies)
                throw new Exception("Expected " + HumanoidBuilder.TrainingBodies + " kickers, found " + kickers.Length);
            foreach (HumanoidKickAgent kicker in kickers)
            {
                var twin = Copy(kicker.gameObject, across).GetComponent<HumanoidKickAgent>();
                twin.startPoint = Copy(kicker.startPoint.gameObject, across).transform;
                twin.ball = Copy(kicker.ball.gameObject, across).GetComponent<BallTouch>();
                twin.targetMarker = Copy(kicker.targetMarker.gameObject, across).transform;
                twin.ball.body = twin.body;               // the copies must not point back at the first block
                EditorUtility.SetDirty(twin);
                EditorUtility.SetDirty(twin.ball);
            }
            var ground = GameObject.Find("Ground").transform;
            ground.localScale += across;
            ground.position += across * 0.5f;
        }

        static GameObject Copy(GameObject original, Vector3 offset)
        {
            GameObject copy = UnityEngine.Object.Instantiate(original, original.transform.position + offset, original.transform.rotation);
            copy.name = original.name + " B";
            return copy;
        }

        static void StopDrawing()
        {
            var off = new List<Behaviour>();
            off.AddRange(UnityEngine.Object.FindObjectsByType<TrainingViewer>(FindObjectsInactive.Include));
            off.AddRange(UnityEngine.Object.FindObjectsByType<FollowCamera>(FindObjectsInactive.Include));
            off.AddRange(UnityEngine.Object.FindObjectsByType<BroadcastCamera>(FindObjectsInactive.Include));
            off.AddRange(UnityEngine.Object.FindObjectsByType<HumanoidScoreboard>(FindObjectsInactive.Include));
            off.AddRange(UnityEngine.Object.FindObjectsByType<CrowdRenderer>(FindObjectsInactive.Include));
            off.AddRange(UnityEngine.Object.FindObjectsByType<StadiumLookController>(FindObjectsInactive.Include));
            off.AddRange(UnityEngine.Object.FindObjectsByType<Camera>(FindObjectsInactive.Include));
            off.AddRange(UnityEngine.Object.FindObjectsByType<AudioListener>(FindObjectsInactive.Include));
            off.AddRange(UnityEngine.Object.FindObjectsByType<Canvas>(FindObjectsInactive.Include));
            off.AddRange(UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include));
            foreach (Behaviour b in off)
            {
                b.enabled = false;
                Changed(b);
            }
        }

        /// <summary>A change to a prefab instance is lost on saving unless it is recorded as an override.</summary>
        static void Changed(UnityEngine.Object o)
        {
            if (PrefabUtility.IsPartOfPrefabInstance(o)) PrefabUtility.RecordPrefabInstancePropertyModifications(o);
            EditorUtility.SetDirty(o);
        }
    }
}
