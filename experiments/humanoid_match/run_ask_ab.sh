#!/bin/sh
# Interleaved A/B of the ball speed the brain ASKS for (HumanoidMatch.shotSpeed): 10 m/s (current) vs 7 m/s. Kicker motor_kick_match_v2 in both. 3 blocks x 12 matches each.
U=experiments/tactics/uc.sh
M='UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>()'
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
run() { # askedSpeed block
  echo "== ask $1 block $2"
  $U script eval "var m=$M; m.shotSpeed=${1}f; \"shotSpeed=$1\"" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Begin()' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Report()' 2>&1 | tail -1 | cut -c1-60
  cp experiments/humanoid_match/kick_diagnostics.csv experiments/humanoid_match/ab_ask_$1_$2_kicks.csv
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_ask_$1_$2\")" 2>&1 | tail -1 | cut -c1-220
}
run 10 1; run 7 1; run 7 2; run 10 2; run 10 3; run 7 3
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
