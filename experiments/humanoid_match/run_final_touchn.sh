#!/bin/sh
# Three official 20-match runs with soft touches ON and the NARROW window (55 / 45 / 2.0) (kicker motor_kick_touch_v1, TouchKicks, brain.touchApproach) and otherwise the defaults (snap fix, wider approach "wide2" 4.5 m / 45 degrees / 5 m, ball read from the physics pose).
# The Editor is restarted before every run (memory).
U=experiments/tactics/uc.sh
P="$(pwd -W 2>/dev/null || pwd)/UnityProject"
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 20/20*) break;; esac; sleep 12; done; }
for r in 1 2 3; do
  [ -f experiments/humanoid_match/final_touchn_20_r${r}_eval.json ] && continue
  echo "== final repeat $r"
  unity close "$P" > /dev/null 2>&1; for i in $(seq 1 12); do tasklist | grep -qi "^Unity.exe" || break; sleep 5; done
  unity open "$P" > /dev/null 2>&1; unity status --until-ready --project-path "$P" --timeout 600 > /dev/null 2>&1; sleep 20
  for i in $(seq 1 30); do c=$($U script eval 'UnityEditor.EditorApplication.isCompiling' 2>&1 | tail -1); [ "$c" = "false" ] && break; sleep 5; done
  $U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
  $U script eval 'var m=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>("Assets/Models/motor_kick_touch_v1.onnx"); foreach (var hp in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) hp.kicker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model=m; m.name' 2>&1 | tail -1
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval 'FootballArena.Motor.HumanoidPlayer.TouchWalkInFacing=55f; FootballArena.Motor.HumanoidPlayer.TouchWalkInAngle=45f; FootballArena.Motor.HumanoidPlayer.TouchWalkInMax=2.0f; FootballArena.Motor.HumanoidPlayer.TouchKicks=true; UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>().Brain.touchApproach=true; "touch on"' 2>&1 | tail -1
  $U script eval '"snap below " + FootballArena.Motor.HumanoidPlayer.snapWalkBelowSpeed' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(20, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"final_touchn_20_r$r\")" 2>&1 | tail -1 | cut -c1-260
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
