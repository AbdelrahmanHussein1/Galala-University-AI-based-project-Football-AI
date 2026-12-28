#!/bin/sh
# Interleaved A/B of the flow kicker: "out" = FlowOut on, kicker motor_kick_match_v6 (Phase 1) vs "flow" = FlowOut on + FlowKick on, kicker motor_kick_flow_v1
# (jog clip for every kick, walk on after the touch). Blocks of 12 matches at 4x. usage: run_flowkick_ab.sh [first_block] [last_block]   (default 1 1)
U=experiments/tactics/uc.sh
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
run() { # label model flowkick block
  [ -f experiments/humanoid_match/ab_flowkick_$1_$4_eval.json ] && return
  echo "== $1 block $4"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U script eval "var m=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(\"Assets/Models/$2.onnx\"); foreach (var hp in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) hp.kicker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model=m; m.name" 2>&1 | tail -1
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "FootballArena.Motor.HumanoidPlayer.FlowOut = true; FootballArena.Motor.HumanoidKickAgent.FlowKick = $3; \"FlowOut \" + FootballArena.Motor.HumanoidPlayer.FlowOut + \" FlowKick \" + FootballArena.Motor.HumanoidKickAgent.FlowKick" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_flowkick_$1_$4\")" 2>&1 | tail -1
}
$U editor.playmode stop 2>&1 | tail -1; sleep 4
$U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
for b in $(seq ${1:-1} ${2:-1}); do
  if [ $((b % 2)) = 1 ]; then run out motor_kick_match_v6 false $b; run flow motor_kick_flow_v1 true $b; else run flow motor_kick_flow_v1 true $b; run out motor_kick_match_v6 false $b; fi
done
$U editor.playmode stop 2>&1 | tail -1
$U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
echo ALL_DONE
