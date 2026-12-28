#!/bin/sh
# Big-turn pacing: only heading changes of more than 60 degrees may follow after no pause and with 60 degrees of body lag; small corrections keep 0.5 s / 30.
# big75 = retrained walker, 75 deg/s; big60 = retrained walker, 60 deg/s; against current. (Earlier: three-arm split of the faster-turning result (kick score fell with the new walker and fast pacing together): current; big60 = new walker, pause 0.2 s, lag 30, 90 deg/s;
# big75 = the shipped walker with the fast pacing. 4 blocks of 12 per arm, order rotated. (Earlier: A/B of faster turning: walker motor_steer_turn_v1 with no pause between turns, 60 degrees of body lag and 90 deg/s ("fast")
# vs the shipped walker motor_steer_seed4 with 0.5 s / 30 degrees / 60 deg/s ("current"), 6 pairs x 12 matches.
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
  [ -f "$OUT/ab_big_$1_$4_eval.json" ] && { echo "== $1 block $4 (done before)"; return; }
  echo "== $1 block $4"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U script eval "$(swap $2)" 2>&1 | tail -1
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "$3; \"pause \" + FootballArena.Motor.HumanoidPlayer.PauseBetweenTurns + \" settle \" + FootballArena.Motor.TrainedTurns.Settle + \" rate \" + FootballArena.Motor.HumanoidPlayer.TurnRate" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'int ws=0; foreach (var p in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) ws+=p.WalkStarts; "walk starts " + ws' 2>&1 | tail -1
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_big_$1_$4\")" 2>&1 | tail -1 | cut -c1-200
}
for b in 1 2 3 4; do
  if [ -f "$OUT/ab_big_current_${b}_eval.json" ] && [ -f "$OUT/ab_big_big60_${b}_eval.json" ] && [ -f "$OUT/ab_big_big75_${b}_eval.json" ]; then echo "== round $b done before"; continue; fi
  fresh_editor
  case $b in
   1) o="current big60 big75";; 2) o="big60 big75 current";; 3) o="big75 current big60";; *) o="big60 current big75";;
  esac
  for a in $o; do
    case $a in
      current) run current motor_steer_seed4 "$PACE_SLOW" $b;;
      big60) run big60 motor_steer_turn_v1 "$PACE_MILD" $b;;
      big75) run big75 motor_steer_turn_v1 "$PACE_FAST" $b;;
    esac
  done
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
