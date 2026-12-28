#!/bin/sh
# Interleaved A/B of FlowOut (walk on 0.3 s after the strike instead of standing 1.5 s): off (current) vs on. Blocks of 12 matches at 4x.
# usage: run_flowout_ab.sh [first_block] [last_block]   (default 1 2)
U=experiments/tactics/uc.sh
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
run() { # label flowout block
  [ -f experiments/humanoid_match/ab_flowout_$1_$3_eval.json ] && return
  echo "== $1 block $3"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "FootballArena.Motor.HumanoidPlayer.FlowOut = $2; \"FlowOut \" + FootballArena.Motor.HumanoidPlayer.FlowOut" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_flowout_$1_$3\")" 2>&1 | tail -1
}
$U editor.playmode stop 2>&1 | tail -1; sleep 4
$U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
$U script eval 'string k=""; foreach (var hp in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) k+=hp.kicker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model.name+" "; k' 2>&1 | tail -1
for b in $(seq ${1:-1} ${2:-2}); do
  if [ $((b % 2)) = 1 ]; then run off false $b; run on true $b; else run on true $b; run off false $b; fi
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
