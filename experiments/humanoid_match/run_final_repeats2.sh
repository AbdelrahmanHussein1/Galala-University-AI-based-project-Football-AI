#!/bin/sh
# Two more official 20-match runs of the final setup (kicker motor_kick_match_v4, walker motor_steer_seed4, asked speed 7), no diagnostics attached.
U=experiments/tactics/uc.sh
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 20/20*) break;; esac; sleep 12; done; }
for r in 1 2 3; do
  echo "== final repeat $r"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(20, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"final_setup2_20_r$r\")" 2>&1 | tail -1 | cut -c1-260
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
