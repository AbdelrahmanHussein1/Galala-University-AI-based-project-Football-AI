#!/bin/sh
# Walker round 5 (motor_steer_stand_v1, stand-still training) vs the shipped walker motor_steer_seed4, current pacing for both, 6 pairs x 12 matches.
# Restart-safe: the Unity Editor is closed and reopened before every block pair (it accumulates about 10 GB of committed memory over
# hours of matches, and two earlier runs were stopped for low memory), and blocks whose report already exists are skipped.
U=experiments/tactics/uc.sh
P="$(pwd -W 2>/dev/null || pwd)/UnityProject"
OUT=experiments/humanoid_match
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
fresh_editor() {
  unity close "$P" > /dev/null 2>&1; for i in $(seq 1 12); do tasklist | grep -qi "^Unity.exe" || break; sleep 5; done
  unity open "$P" > /dev/null 2>&1; unity status --until-ready --project-path "$P" --timeout 600 > /dev/null 2>&1; sleep 20
  for i in $(seq 1 30); do c=$($U script eval 'UnityEditor.EditorApplication.isCompiling' 2>&1 | tail -1); [ "$c" = "false" ] && break; sleep 5; done
  $U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
}
swap() { echo "var m=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(\"Assets/Models/$1.onnx\"); foreach (var hp in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) hp.walker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model=m; m.name"; }
PACE_SLOW='FootballArena.Motor.HumanoidPlayer.BigTurnAngle=0f; FootballArena.Motor.HumanoidPlayer.PauseBetweenTurns=0.5f; FootballArena.Motor.TrainedTurns.Settle=30f; FootballArena.Motor.HumanoidPlayer.TurnRate=60f'
PACE_MILD='FootballArena.Motor.HumanoidPlayer.PauseBetweenTurns=0.5f; FootballArena.Motor.TrainedTurns.Settle=30f; FootballArena.Motor.HumanoidPlayer.BigTurnAngle=60f; FootballArena.Motor.HumanoidPlayer.BigTurnPause=0f; FootballArena.Motor.HumanoidPlayer.BigTurnSettle=60f; FootballArena.Motor.HumanoidPlayer.TurnRate=60f'
PACE_FAST='FootballArena.Motor.HumanoidPlayer.PauseBetweenTurns=0.5f; FootballArena.Motor.TrainedTurns.Settle=30f; FootballArena.Motor.HumanoidPlayer.BigTurnAngle=60f; FootballArena.Motor.HumanoidPlayer.BigTurnPause=0f; FootballArena.Motor.HumanoidPlayer.BigTurnSettle=60f; FootballArena.Motor.HumanoidPlayer.TurnRate=75f'
run() { # label model pacing block
  [ -f "$OUT/ab_stand_$1_$4_eval.json" ] && { echo "== $1 block $4 (done before)"; return; }
  echo "== $1 block $4"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U script eval "$(swap $2)" 2>&1 | tail -1
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "$3; \"pause \" + FootballArena.Motor.HumanoidPlayer.PauseBetweenTurns + \" settle \" + FootballArena.Motor.TrainedTurns.Settle + \" rate \" + FootballArena.Motor.HumanoidPlayer.TurnRate" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'int ws=0; foreach (var p in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) ws+=p.WalkStarts; "walk starts " + ws' 2>&1 | tail -1
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_stand_$1_$4\")" 2>&1 | tail -1 | cut -c1-200
}
# Control: the retrained walker with the current pacing against the current setup (is the walker itself the cause of the kick loss?). 6 pairs of 12 matches.
for b in 1 2 3 4 5 6; do
  if [ -f "$OUT/ab_stand_current_${b}_eval.json" ] && [ -f "$OUT/ab_stand_stand_${b}_eval.json" ]; then echo "== pair $b done before"; continue; fi
  fresh_editor
  if [ $((b % 2)) = 1 ]; then run current motor_steer_seed4 "$PACE_SLOW" $b; run stand motor_steer_stand_v1 "$PACE_SLOW" $b; else run stand motor_steer_stand_v1 "$PACE_SLOW" $b; run current motor_steer_seed4 "$PACE_SLOW" $b; fi
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
