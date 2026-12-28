#!/bin/sh
# Per-kick diagnostics of the full-flow default (FlowOut + FlowKick, motor_kick_flow_v1) vs the kicker it replaced (FlowOut on, FlowKick off,
# motor_kick_match_v6): why do flow passes miss more? 8 matches at 4x per block, KickDiagnostics around each; kicks go to
# experiments/humanoid_match/diag_flow_kicks.csv and diag_v6_kicks.csv. Analyse with experiments/humanoid_match/analyse_flow_diag.py.
# usage (project root): sh experiments/humanoid_match/run_flow_diag.sh
U=experiments/tactics/uc.sh
OUT=experiments/humanoid_match
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 8/8*) break;; esac; sleep 12; done; }
run() { # label model flowkick
  echo "== $1"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
  if [ "$2" != "" ]; then
    $U script eval "var m=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(\"Assets/Models/$2.onnx\"); foreach (var hp in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>()) hp.kicker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model=m; m.name" 2>&1 | tail -1
  fi
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  if [ "$3" != "" ]; then $U script eval "FootballArena.Motor.HumanoidKickAgent.FlowKick = $3; \"set\"" 2>&1 | tail -1; fi
  $U script eval 'var s=new System.Text.StringBuilder("FlowOut "+FootballArena.Motor.HumanoidPlayer.FlowOut+" FlowKick "+FootballArena.Motor.HumanoidKickAgent.FlowKick+":"); foreach (var hp in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>()) s.Append(" "+hp.kicker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model.name); s.ToString()' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(8, 4f, 180f)' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Begin()' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Report()' 2>&1 | tail -1 | cut -c1-80
  cp $OUT/kick_diagnostics.csv $OUT/diag_$1_kicks.csv
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"diag_$1\")" 2>&1 | tail -1 | cut -c1-220
}
run flow "" ""                                   # defaults: flow on, motor_kick_flow_v1 (from the scene)
run v6 motor_kick_match_v6 false                 # FlowOut stays on; the kicker and FlowKick are the old ones
$U editor.playmode stop 2>&1 | tail -1; sleep 4
$U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1   # reload from disk: nothing saved
echo ALL_DONE
