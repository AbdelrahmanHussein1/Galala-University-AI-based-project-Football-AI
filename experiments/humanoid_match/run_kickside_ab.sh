#!/bin/sh
# Interleaved A/B of HumanoidMatch.kickOffSide (off = the receiver on the line from the centre spot to its own goal, on = the side receiver and
# the lead pass). Both arms: smoothPlay off (the scene's uncommitted smoothPlay 1 is overridden at run time, the scene is not saved), FlowOut
# and FlowKick on, no touches, right foot, scene models. Blocks of 12 matches of 180 s at 4x; analyse with analyse_kickside_ab.py.
# usage (project root, Editor open): sh experiments/humanoid_match/run_kickside_ab.sh [first_block] [last_block]   (default 1 3)
U=experiments/tactics/uc.sh
OUT=experiments/humanoid_match
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
run() { # label kickOffSide block
  [ -f $OUT/ab_kickside_$1_$3_eval.json ] && return
  echo "== $1 block $3"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6
  $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "var m=UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>(); m.smoothPlay=false; var b=m.Brain; b.dynamicSupport=b.breakOrbit=b.shortPass=b.meetPass=b.receiving=b.interceptPass=b.precisePass=false; FootballArena.Motor.HumanoidPlayer.FlowOut=true; FootballArena.Motor.HumanoidKickAgent.FlowKick=true; FootballArena.Motor.HumanoidPlayer.TouchKicks=false; FootballArena.Motor.HumanoidPlayer.Feet=FootballArena.Motor.HumanoidPlayer.FootMode.Right; m.kickOffPass=true; m.kickOffSide=$2; var s=new System.Text.StringBuilder(\"kickOffSide \"+m.kickOffSide+\" smoothPlay \"+m.smoothPlay+\" FlowOut \"+FootballArena.Motor.HumanoidPlayer.FlowOut+\" FlowKick \"+FootballArena.Motor.HumanoidKickAgent.FlowKick+\":\"); foreach (var hp in m.players) s.Append(\" \"+hp.kicker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model.name); return s.ToString();" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"ab_kickside_$1_$3\")" 2>&1 | tail -1 | cut -c1-600
}
$U editor.playmode stop 2>&1 | tail -1; sleep 4
for b in $(seq ${1:-1} ${2:-3}); do
  if [ $((b % 2)) = 1 ]; then run off false $b; run on true $b; else run on true $b; run off false $b; fi
done
$U editor.playmode stop 2>&1 | tail -1
python -I $OUT/analyse_kickside_ab.py
echo ALL_DONE
