#!/bin/sh
# A/B in the real match: one team plays the 'cautious' style (supporter defends), the other the default brain; then swapped. 12 matches each.
U=experiments/tactics/uc.sh
M='UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>()'
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
for side in Blue Orange; do
  echo "== cautious on $side"
  $U script eval "var m=$M; m.Brain.SetSupporterDefends(FootballArena.Team.Blue,false); m.Brain.SetSupporterDefends(FootballArena.Team.Orange,false); m.Brain.SetSupporterDefends(FootballArena.Team.$side,true); \"style on $side\"" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"style_cautious_${side}_12\")" 2>&1 | tail -1 | cut -c1-330
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
