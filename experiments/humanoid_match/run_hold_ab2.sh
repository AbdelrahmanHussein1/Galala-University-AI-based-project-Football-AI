#!/bin/sh
# Interleaved A/B of the kick hold radius (distance from the kick spot at which the strike clip is released): 0.9 m (trained) vs 0.4 m, kicker v3, asked speed 7.
U=experiments/tactics/uc.sh
M='UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>()'
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
run() { # radius, block
  echo "== radius $1 block $2"
  $U script eval "var m=$M; foreach (var p in m.players) p.kicker.holdRadius=${1}f; \"holdRadius=$1\"" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Begin()' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Report()' 2>&1 | tail -1 | cut -c1-60
  cp experiments/humanoid_match/kick_diagnostics.csv experiments/humanoid_match/ab_hold2_$1_$2_kicks.csv
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_hold2_$1_$2\")" 2>&1 | tail -1 | cut -c1-200
}
run 0.9 1; run 0.4 1; run 0.4 2; run 0.9 2; run 0.9 3; run 0.4 3; run 0.4 4; run 0.9 4; run 0.9 5; run 0.4 5; run 0.4 6; run 0.9 6
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
