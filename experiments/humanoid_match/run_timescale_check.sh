#!/bin/sh
# Does the match play differently at real-time speed (the packaged demo) than at the time scale 4 used for every evaluation? 6 matches at each scale.
U=experiments/tactics/uc.sh
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 6/6*) break;; esac; sleep 10; done; }
for ts in 4 2 1; do
  echo "== timescale $ts"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(6, ${ts}f, 180f)" 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"timescale_${ts}\")" 2>&1 | tail -1 | cut -c1-220
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
