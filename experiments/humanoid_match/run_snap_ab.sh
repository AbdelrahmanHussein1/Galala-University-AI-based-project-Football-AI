#!/bin/sh
# Interleaved A/B of the walk-start pose snap: always (current) vs only below 0.8 m/s. 6 blocks x 12 matches each.
U=experiments/tactics/uc.sh
M='UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>()'
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
run() { # label margin block
  echo "== $1 block $3"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "FootballArena.Motor.HumanoidPlayer.snapWalkBelowSpeed = ${2}; \"snap below \" + FootballArena.Motor.HumanoidPlayer.snapWalkBelowSpeed" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'int ws=0; foreach (var p in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) ws+=p.WalkStarts; "walk starts " + ws' 2>&1 | tail -1
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_snap_$1_$3\")" 2>&1 | tail -1 | cut -c1-200
}
$U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
for b in 1 2 3 4 5 6; do
  if [ $((b % 2)) = 1 ]; then run always float.PositiveInfinity $b; run below08 0.8f $b; else run below08 0.8f $b; run always float.PositiveInfinity $b; fi
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
