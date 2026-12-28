#!/bin/sh
# The DQN after 16 real-match learning iterations (experiments/tactics/real/r1), greedy plays the scripted team in the real match: 12 matches as Blue, 12 as Orange (sides swapped). Final setup otherwise.
U=experiments/tactics/uc.sh
M='UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>()'
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
for side in Blue Orange; do
  echo "== DQN on $side"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6; $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "var m=$M; m.UseTactics(FootballArena.Team.Blue,null); m.UseTactics(FootballArena.Team.Orange,null); m.UseTactics(FootballArena.Team.$side, FootballArena.Tactics.DqnPolicy.Load(FootballArena.Tactics.DqnPolicy.DefaultPath)); \"DQN on $side\"" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "var t=$M.${side}Tactics; int d=0,k=0; foreach (var c in t.ActionCounts) d+=c; foreach (var c in t.ActionTicks) k+=c; string r=\"\"; string[] n={\"shoot\",\"pass\",\"dribble\",\"support\",\"defend\",\"hold\"}; for (int i=0;i<6;i++) r+=\$\"{n[i]} {100f*t.ActionTicks[i]/k:0}%time  \"; r+=\$\"| decisions {d} fallbacks {t.Fallbacks} illegal {t.IllegalChoices}\"; r" 2>&1 | tail -1
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"real16_${side}_12\")" 2>&1 | tail -1 | cut -c1-200
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
