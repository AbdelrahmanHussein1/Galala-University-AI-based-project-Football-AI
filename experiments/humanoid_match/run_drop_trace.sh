#!/bin/sh
# Two 20-match runs of the final setup (kicker v6, walker motor_steer_seed4, snap fix) that dump one CSV line per drop ball:
# where the ball lay, how far from the boards, what the four nearest players were doing (HumanoidMatch.DropLog).
U=experiments/tactics/uc.sh
P="$(pwd -W 2>/dev/null || pwd)/UnityProject"
OUT="$(pwd -W 2>/dev/null || pwd)/experiments/humanoid_match"
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 20/20*) break;; esac; sleep 12; done; }
for r in 1 2; do
  [ -f experiments/humanoid_match/drop_trace_${r}.csv ] && continue
  echo "== drop trace run $r"
  unity close "$P" > /dev/null 2>&1; for i in $(seq 1 12); do tasklist | grep -qi "^Unity.exe" || break; sleep 5; done
  unity open "$P" > /dev/null 2>&1; unity status --until-ready --project-path "$P" --timeout 600 > /dev/null 2>&1; sleep 20
  for i in $(seq 1 60); do c=$($U script eval 'UnityEditor.EditorApplication.isCompiling' 2>&1 | tail -1); [ "$c" = "false" ] && break; sleep 5; done
  $U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval 'FootballArena.Motor.HumanoidMatch.DropLog.Clear(); "cleared"' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(20, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"drop_trace_run$r\")" 2>&1 | tail -1 | cut -c1-200
  $U script eval "var l = new System.Collections.Generic.List<string>(); l.Add(FootballArena.Motor.HumanoidMatch.DropLogHeader); l.AddRange(FootballArena.Motor.HumanoidMatch.DropLog); System.IO.File.WriteAllLines(\"$OUT/drop_trace_${r}.csv\", l); l.Count" 2>&1 | tail -1
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
