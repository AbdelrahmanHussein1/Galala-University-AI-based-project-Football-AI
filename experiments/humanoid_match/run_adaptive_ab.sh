#!/bin/sh
# Interleaved A/B of the adaptive tactics (ScriptedFootballBrain.SetAdaptive: an in-match opponent model and a UCB1 bandit over the styles
# Support / Cautious / Press, 30 s windows) against the default brain. Both arms play a whole 12-match block with ONE team adaptive and the
# other default; the adaptive side alternates: arm "white" makes WHITE (Team.Blue) adaptive, arm "red" makes RED (Team.Orange) adaptive.
# 6 pairs x 12 matches. The analysis (analysis/adaptive_ab.py) is the adaptive team's goal difference per match, pooled over both arms, so a
# side bias cancels.
# Restart-safe: the Unity Editor is closed and reopened before every block pair (it accumulates about 10 GB of committed memory over
# hours of matches), and blocks whose report already exists are skipped.
U=experiments/tactics/uc.sh
P="$(pwd -W 2>/dev/null || pwd)/UnityProject"
OUT=experiments/humanoid_match
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
fresh_editor() {
  unity close "$P" > /dev/null 2>&1; for i in $(seq 1 12); do tasklist | grep -qi "^Unity.exe" || break; sleep 5; done
  unity open "$P" > /dev/null 2>&1; unity status --until-ready --project-path "$P" --timeout 600 > /dev/null 2>&1; sleep 20
  for i in $(seq 1 30); do c=$($U script eval 'UnityEditor.EditorApplication.isCompiling' 2>&1 | tail -1); [ "$c" = "false" ] && break; sleep 5; done
  $U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
}
run() { # arm (white|red) setup block
  [ -f "$OUT/ab_adapt_$1_$3_eval.json" ] && { echo "== $1 block $3 (done before)"; return; }
  echo "== $1 block $3"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "var b=UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>().Brain; $2; \"adaptive white \" + b.IsAdaptive(FootballArena.Team.Blue) + \" red \" + b.IsAdaptive(FootballArena.Team.Orange)" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_adapt_$1_$3\")" 2>&1 | tail -1 | cut -c1-400
}
WHITE='b.SetAdaptive(FootballArena.Team.Blue, true)'
RED='b.SetAdaptive(FootballArena.Team.Orange, true)'
for b in 1 2 3 4 5 6; do
  if [ -f "$OUT/ab_adapt_white_${b}_eval.json" ] && [ -f "$OUT/ab_adapt_red_${b}_eval.json" ]; then echo "== pair $b done before"; continue; fi
  fresh_editor
  if [ $((b % 2)) = 1 ]; then run white "$WHITE" $b; run red "$RED" $b; else run red "$RED" $b; run white "$WHITE" $b; fi
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
