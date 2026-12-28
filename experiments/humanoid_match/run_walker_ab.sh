#!/bin/sh
# Interleaved A/B/C of the WALKER in the real match (kicker v6, scripted brains): motor_steer_seed4 (current) vs motor_steer_match_v2 vs
# motor_steer_match_v3 (fall penalty 3). 4 blocks x 12 matches each, order rotated per block.
U=experiments/tactics/uc.sh
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
assign() { $U script eval "var model=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(\"Assets/Models/$1.onnx\"); int n=0; foreach (var bp in UnityEngine.Object.FindObjectsByType<Unity.MLAgents.Policies.BehaviorParameters>(UnityEngine.FindObjectsInactive.Include)) if (bp.BehaviorName==\"Humanoid\") { bp.Model=model; n++; } \$\"$1 on {n} walkers\"" 2>&1 | tail -1; }
run() { # label model block
  echo "== $1 block $3"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  assign $2
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_walker_$1_$3\")" 2>&1 | tail -1 | cut -c1-200
}
$U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
run s4 motor_steer_seed4 1; run v2 motor_steer_match_v2 1; run v3 motor_steer_match_v3 1
run v3 motor_steer_match_v3 2; run s4 motor_steer_seed4 2; run v2 motor_steer_match_v2 2
run v2 motor_steer_match_v2 3; run v3 motor_steer_match_v3 3; run s4 motor_steer_seed4 3
run s4 motor_steer_seed4 4; run v3 motor_steer_match_v3 4; run v2 motor_steer_match_v2 4
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
