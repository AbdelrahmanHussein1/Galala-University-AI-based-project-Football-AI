#!/bin/sh
# Interleaved A/B of the model PAIR in the real match: base (motor_steer_seed4 + motor_kick_seed7) vs new (motor_steer_match_v2 + motor_kick_match_v1). 3 blocks x 12 matches each.
U=experiments/tactics/uc.sh
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
assign() { $U script eval "var w=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(\"Assets/Models/$1.onnx\"); var k=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(\"Assets/Models/$2.onnx\"); int a=0,b=0; foreach (var bp in UnityEngine.Object.FindObjectsByType<Unity.MLAgents.Policies.BehaviorParameters>(UnityEngine.FindObjectsInactive.Include)) { if (bp.BehaviorName==\"Humanoid\") { bp.Model=w; a++; } else if (bp.BehaviorName==\"HumanoidKick\") { bp.Model=k; b++; } } \$\"$1 on {a} walkers, $2 on {b} kickers\"" 2>&1 | tail -1; }
run() { # label walker kicker block
  echo "== $1 block $4"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  assign $2 $3
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Begin()' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Report()' 2>&1 | tail -1 | cut -c1-60
  cp experiments/humanoid_match/kick_diagnostics.csv experiments/humanoid_match/ab_combo_$1_$4_kicks.csv
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_combo_$1_$4\")" 2>&1 | tail -1 | cut -c1-220
}
run new motor_steer_match_v2 motor_kick_match_v1 1; run base motor_steer_seed4 motor_kick_seed7 1; run base motor_steer_seed4 motor_kick_seed7 2; run new motor_steer_match_v2 motor_kick_match_v1 2; run new motor_steer_match_v2 motor_kick_match_v1 3; run base motor_steer_seed4 motor_kick_seed7 3
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
