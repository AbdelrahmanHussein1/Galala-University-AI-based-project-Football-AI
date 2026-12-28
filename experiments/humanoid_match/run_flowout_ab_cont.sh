#!/bin/sh
# Continuation: finish the running "off" block 1, then run the "on" block 1 (run_flowout_ab.sh's run()).
U=experiments/tactics/uc.sh
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
wait_done
$U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Report("ab_flowout_off_1")' 2>&1 | tail -1
echo "== on block 1"
$U editor.playmode stop 2>&1 | tail -1; sleep 6
$U editor.playmode start 2>&1 | tail -1; sleep 8
$U script eval 'FootballArena.Motor.HumanoidPlayer.FlowOut = true; "FlowOut " + FootballArena.Motor.HumanoidPlayer.FlowOut' 2>&1 | tail -1
$U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
sleep 20; wait_done
$U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Report("ab_flowout_on_1")' 2>&1 | tail -1
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
