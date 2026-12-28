#!/bin/sh
# Drives the open Editor (Play mode, HumanoidMatch scene): waits for the running baseline, then runs the tactical-policy conditions.
U=experiments/tactics/uc.sh
M='UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>()'
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 20/20*) break;; esac; sleep 20; done; }
echo "== baseline wait"; wait_done
$U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Report("baseline_scripted_vs_scripted_20")' 2>&1 | tail -1
for side in Blue Orange; do
  $U script eval "var m=$M; m.UseTactics(FootballArena.Team.Blue,null); m.UseTactics(FootballArena.Team.Orange,null); m.UseTactics(FootballArena.Team.$side, FootballArena.Tactics.QTablePolicy.Load(FootballArena.Tactics.QTablePolicy.DefaultPath)); \"policy on $side\"" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(20, 4f, 180f)' 2>&1 | tail -1
  sleep 30; wait_done
  $U script eval "var t=$M.${side}Tactics; \$\"decisions {t.Decisions} fallbacks {t.Fallbacks} illegal {t.IllegalChoices} actions shoot {t.ActionCounts[0]} pass {t.ActionCounts[1]} dribble {t.ActionCounts[2]} support {t.ActionCounts[3]} defend {t.ActionCounts[4]} hold {t.ActionCounts[5]}\"" 2>&1 | tail -1
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"tactical_q1_${side}_20\")" 2>&1 | tail -1
done
echo ALL_DONE
