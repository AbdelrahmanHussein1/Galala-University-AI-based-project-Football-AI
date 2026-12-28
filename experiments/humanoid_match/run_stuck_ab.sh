#!/bin/sh
# Interleaved A/B of the "end a kick untouched after 3.5 s" rule: 3 blocks x 12 matches per variant, order alternating.
U=experiments/tactics/uc.sh
M='UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>()'
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
run() { # variant on|off, block
  flag=true; [ "$1" = off ] && flag=false
  echo "== $1 block $2"
  $U script eval "var m=$M; foreach (var p in m.players) p.endStuckKicks=$flag; \"endStuckKicks=$flag\"" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Begin()' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'FootballArena.EditorTools.KickDiagnostics.Report()' 2>&1 | tail -1 | cut -c1-60
  cp experiments/humanoid_match/kick_diagnostics.csv experiments/humanoid_match/ab_stuck_$1_$2_kicks.csv
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_stuck_$1_$2\")" 2>&1 | tail -1 | cut -c1-200
}
run on 1; run off 1; run off 2; run on 2; run on 3; run off 3
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
