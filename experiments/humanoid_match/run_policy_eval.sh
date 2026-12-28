#!/bin/sh
# Q table and DQN as Blue against the scripted team, 12 matches each; per-team goals come from the saved reports, action TIME shares from ActionTicks.
U=experiments/tactics/uc.sh
M='UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>()'
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
for pol in Q DQN; do
  echo "== $pol"
  if [ "$pol" = Q ]; then L='FootballArena.Tactics.QTablePolicy.Load(FootballArena.Tactics.QTablePolicy.DefaultPath)'; else L='FootballArena.Tactics.DqnPolicy.Load(FootballArena.Tactics.DqnPolicy.DefaultPath)'; fi
  $U script eval "var m=$M; m.UseTactics(FootballArena.Team.Blue,null); m.UseTactics(FootballArena.Team.Blue, $L); \"$pol on Blue\"" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "var t=$M.BlueTactics; int d=0,k=0; foreach (var c in t.ActionCounts) d+=c; foreach (var c in t.ActionTicks) k+=c; string r=\"\"; string[] n={\"shoot\",\"pass\",\"dribble\",\"support\",\"defend\",\"hold\"}; for (int i=0;i<6;i++) r+=\$\"{n[i]} {100f*t.ActionCounts[i]/d:0}%dec/{100f*t.ActionTicks[i]/k:0}%time  \"; r+=\$\"| fallbacks {t.Fallbacks} illegal {t.IllegalChoices}\"; r" 2>&1 | tail -1
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"policy_${pol}_blue_12\")" 2>&1 | tail -1 | cut -c1-200
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
