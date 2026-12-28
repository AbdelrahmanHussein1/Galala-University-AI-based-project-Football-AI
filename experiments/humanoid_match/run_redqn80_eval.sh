#!/bin/sh
# The DQN after 16 more iterations learned under the re-deciding layer (80 iterations in all) with the option layer re-deciding every tick (TacticalBrain.ReDecideEveryTick); the brain arm is ab_dqn_brain_*. Earlier text: the scripted rules (ScriptedTacticalPolicy) played through the tactical layer as Blue; the brain arm is the existing ab_dqn_brain_* blocks. Shows what the layer itself costs.
# Restart-safe: the Unity Editor is closed and reopened before every block pair (it accumulates about 10 GB of committed memory over
# hours of matches, and two earlier runs were stopped for low memory), and blocks whose report already exists are skipped.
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
run() { # label speed block
  [ -f "$OUT/ab_redqn80_$1_$3_eval.json" ] && { echo "== $1 block $3 (done before)"; return; }
  echo "== $1 block $3"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "var m=UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>(); $2; \"arm ready\"" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval 'int ws=0; foreach (var p in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) ws+=p.WalkStarts; "walk starts " + ws' 2>&1 | tail -1
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_redqn80_$1_$3\")" 2>&1 | tail -1 | cut -c1-200
}
BR='m.UseTactics(FootballArena.Team.Blue, null)'
DQ='FootballArena.Tactics.TacticalBrain.ReDecideEveryTick=true; m.UseTactics(FootballArena.Team.Blue, null); m.UseTactics(FootballArena.Team.Blue, FootballArena.Tactics.DqnPolicy.Load(FootballArena.Tactics.DqnPolicy.DefaultPath))'
for b in 1 2 3 4 5 6; do
  [ -f "$OUT/ab_redqn80_dqn_${b}_eval.json" ] && { echo "== block $b done before"; continue; }
  fresh_editor
  run dqn "$DQ" $b
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
