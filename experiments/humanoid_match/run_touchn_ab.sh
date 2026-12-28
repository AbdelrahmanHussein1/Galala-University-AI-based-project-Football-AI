#!/bin/sh
# Interleaved A/B of the soft touches with a NARROWER window (facing 55, 45 off the line, 2.0 m; kicker motor_kick_touch_v1) vs the shipped kicker motor_kick_match_v6 ("current"), 6 pairs, 6 pairs x 12 matches.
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
swapk() { echo "var m=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(\"Assets/Models/$1.onnx\"); foreach (var hp in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) hp.kicker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model=m; m.name"; }
run() { # label kicker setup block
  [ -f "$OUT/ab_touchn_$1_$4_eval.json" ] && { echo "== $1 block $4 (done before)"; return; }
  echo "== $1 block $4"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U script eval "$(swapk $2)" 2>&1 | tail -1
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "$3; \"touch kicks \" + FootballArena.Motor.HumanoidPlayer.TouchKicks" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'var b=UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>(); "soft touches asked " + b.Brain.TouchesAsked' 2>&1 | tail -1
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_touchn_$1_$4\")" 2>&1 | tail -1 | cut -c1-200
}
OFFS='FootballArena.Motor.HumanoidPlayer.TouchKicks=false; UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>().Brain.touchApproach=false'
ONS='FootballArena.Motor.HumanoidPlayer.TouchWalkInFacing=55f; FootballArena.Motor.HumanoidPlayer.TouchWalkInAngle=45f; FootballArena.Motor.HumanoidPlayer.TouchWalkInMax=2.0f; FootballArena.Motor.HumanoidPlayer.TouchKicks=true; UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>().Brain.touchApproach=true'
for b in 1 2 3 4 5 6; do
  if [ -f "$OUT/ab_touchn_current_${b}_eval.json" ] && [ -f "$OUT/ab_touchn_touch_${b}_eval.json" ]; then echo "== pair $b done before"; continue; fi
  fresh_editor
  if [ $((b % 2)) = 1 ]; then run current motor_kick_match_v6 "$OFFS" $b; run touch motor_kick_touch_v1 "$ONS" $b; else run touch motor_kick_touch_v1 "$ONS" $b; run current motor_kick_match_v6 "$OFFS" $b; fi
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
