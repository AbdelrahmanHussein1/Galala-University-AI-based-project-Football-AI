#!/bin/sh
# (Approach trace variant: ScriptedFootballBrain.ApproachAll/ApproachStuck, which branch and GoTo modifiers an attacker near a still ball was in.)
# Two 20-match runs of the final setup (kicker v6, walker motor_steer_seed4, snap fix) that tally which kick-gate checks fail while an attacker is
# within 3 m of a still ball (HumanoidPlayer.GateReasons, and GateReasonsStuck after 6 s without a kick).
U=experiments/tactics/uc.sh
P="$(pwd -W 2>/dev/null || pwd)/UnityProject"
OUT="$(pwd -W 2>/dev/null || pwd)/experiments/humanoid_match"
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 20/20*) break;; esac; sleep 12; done; }
for r in 4; do
  [ -f experiments/humanoid_match/gate_trace_${r}.csv ] && continue
  echo "== drop trace run $r"
  unity close "$P" > /dev/null 2>&1; for i in $(seq 1 12); do tasklist | grep -qi "^Unity.exe" || break; sleep 5; done
  unity open "$P" > /dev/null 2>&1; unity status --until-ready --project-path "$P" --timeout 600 > /dev/null 2>&1; sleep 20
  for i in $(seq 1 60); do c=$($U script eval 'UnityEditor.EditorApplication.isCompiling' 2>&1 | tail -1); [ "$c" = "false" ] && break; sleep 5; done
  $U script eval 'UnityEditor.SceneManagement.EditorSceneManager.OpenScene("Assets/Scenes/HumanoidMatch.unity").name' 2>&1 | tail -1
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval 'FootballArena.Motor.HumanoidPlayer.GateReasons.Clear(); FootballArena.Motor.HumanoidPlayer.GateReasonsStuck.Clear(); FootballArena.Motor.HumanoidPlayer.GateSamples.Clear(); FootballArena.Motor.HumanoidPlayer.TraceGate = true; UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>().Brain.traceApproach = true; "tracing"' 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(20, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"gate_trace_run$r\")" 2>&1 | tail -1 | cut -c1-200
  $U script eval "var l = new System.Collections.Generic.List<string>(); l.Add(\"kind,reason,count\"); foreach (var kv in FootballArena.Motor.HumanoidPlayer.GateReasons) l.Add(\"all,\" + kv.Key + \",\" + kv.Value); foreach (var kv in FootballArena.Motor.HumanoidPlayer.GateReasonsStuck) l.Add(\"stuck,\" + kv.Key + \",\" + kv.Value); System.IO.File.WriteAllLines(\"$OUT/gate_trace_${r}.csv\", l); var m = new System.Collections.Generic.List<string>(); m.Add(\"facingDeg,offLineDeg,extra,speed,ballDist,distToBackSpot\"); m.AddRange(FootballArena.Motor.HumanoidPlayer.GateSamples); System.IO.File.WriteAllLines(\"$OUT/gate_samples_${r}.csv\", m); var br = UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>().Brain; var ap = new System.Collections.Generic.List<string>(); ap.Add(\"kind,key,count\"); foreach (var kv in br.ApproachAll) ap.Add(\"all,\" + kv.Key + \",\" + kv.Value); foreach (var kv in br.ApproachStuck) ap.Add(\"stuck,\" + kv.Key + \",\" + kv.Value); System.IO.File.WriteAllLines(\"$OUT/approach_trace_${r}.csv\", ap); l.Count + \" / \" + m.Count + \" / \" + ap.Count" 2>&1 | tail -1
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
