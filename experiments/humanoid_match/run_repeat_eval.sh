#!/bin/sh
# Repeat evaluation: new walker (v2) again, then the original walker (seed4) again, same protocol (20 matches x 180 s, time scale 4).
U=experiments/tactics/uc.sh
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 20/20*) break;; esac; sleep 12; done; }
assign() { $U script eval "var model=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(\"Assets/Models/$1.onnx\"); int n=0; foreach (var bp in UnityEngine.Object.FindObjectsByType<Unity.MLAgents.Policies.BehaviorParameters>(UnityEngine.FindObjectsInactive.Include)) if (bp.BehaviorName==\"Humanoid\") { bp.Model=model; n++; } \$\"$1 on {n} walkers\"" 2>&1 | tail -1; }
echo "== v2 repeat"; $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(20, 4f, 180f)' 2>&1 | tail -1; wait_done
$U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Report("steer_match_v2_scripted_20_r2")' 2>&1 | tail -1 | cut -c1-300
$U editor.playmode stop 2>&1 | tail -1; sleep 6
echo "== baseline repeat"; assign motor_steer_seed4
$U editor.playmode start 2>&1 | tail -1; sleep 8
$U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(20, 4f, 180f)' 2>&1 | tail -1; wait_done
$U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Report("baseline_scripted_vs_scripted_20_r2")' 2>&1 | tail -1 | cut -c1-300
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
