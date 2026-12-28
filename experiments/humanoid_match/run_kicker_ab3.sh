#!/bin/sh
# Interleaved A/B of the kicker model in the real match: adopted (motor_kick_match_v1) vs round-2 (motor_kick_match_v2). 3 blocks x 12 matches each.
U=experiments/tactics/uc.sh
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
assign() { $U script eval "var model=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(\"Assets/Models/$1.onnx\"); int n=0; foreach (var bp in UnityEngine.Object.FindObjectsByType<Unity.MLAgents.Policies.BehaviorParameters>(UnityEngine.FindObjectsInactive.Include)) if (bp.BehaviorName==\"HumanoidKick\") { bp.Model=model; n++; } \$\"$1 on {n} kickers\"" 2>&1 | tail -1; }
run() { # label model block
  echo "== $1 block $3"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  assign $2
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Begin()' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Report()' 2>&1 | tail -1 | cut -c1-60
  cp experiments/humanoid_match/kick_diagnostics.csv experiments/humanoid_match/ab_kicker2_$1_$3_kicks.csv
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_kicker2_$1_$3\")" 2>&1 | tail -1 | cut -c1-200
}
run v2 motor_kick_match_v2 1; run v1 motor_kick_match_v1 1; run v1 motor_kick_match_v1 2; run v2 motor_kick_match_v2 2; run v2 motor_kick_match_v2 3; run v1 motor_kick_match_v1 3; run v1 motor_kick_match_v1 4; run v2 motor_kick_match_v2 4; run v2 motor_kick_match_v2 5; run v1 motor_kick_match_v1 5; run v1 motor_kick_match_v1 6; run v2 motor_kick_match_v2 6
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
