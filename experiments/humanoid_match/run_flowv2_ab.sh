#!/bin/sh
# Interleaved A/B of the flow kicker: v1 = motor_kick_flow_v1 (current default) vs v2 = motor_kick_flow_v2 (trained to pass harder, kick_under_power_exponent 2).
# Both arms use the default flags (FlowOut + FlowKick on; only logged, never set). Blocks of 12 matches at 4x, KickDiagnostics around each block; kicks are copied to
# ab_flowv2_<label>_<block>_kicks.csv. Analyse with analyse_flowv2_ab.py. usage (project root): sh experiments/humanoid_match/run_flowv2_ab.sh [first_block] [last_block]   (default 1 1)
# KickDiagnostics.Report() overwrites the tracked kick_diagnostics.csv / kick_traces.csv: git checkout them afterwards.
U=experiments/tactics/uc.sh
OUT=experiments/humanoid_match
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
run() { # label model block
  [ -f $OUT/ab_flowv2_$1_$3_eval.json ] && return
  echo "== $1 block $3"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U script eval "var m=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(\"Assets/Models/$2.onnx\"); foreach (var hp in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) hp.kicker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model=m; m.name" 2>&1 | tail -1
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval 'var s=new System.Text.StringBuilder("FlowOut "+FootballArena.Motor.HumanoidPlayer.FlowOut+" FlowKick "+FootballArena.Motor.HumanoidKickAgent.FlowKick+":"); foreach (var hp in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) s.Append(" "+hp.kicker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model.name); s.ToString()' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Begin()' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Report()' 2>&1 | tail -1 | cut -c1-80
  cp $OUT/kick_diagnostics.csv $OUT/ab_flowv2_$1_$3_kicks.csv
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_flowv2_$1_$3\")" 2>&1 | tail -1 | cut -c1-220
}
$U editor.playmode stop 2>&1 | tail -1; sleep 4
$U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
for b in $(seq ${1:-1} ${2:-1}); do
  if [ $((b % 2)) = 1 ]; then run v1 motor_kick_flow_v1 $b; run v2 motor_kick_flow_v2 $b; else run v2 motor_kick_flow_v2 $b; run v1 motor_kick_flow_v1 $b; fi
done
$U editor.playmode stop 2>&1 | tail -1
$U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
echo ALL_DONE
