#!/bin/sh
# One wall-pass drill run in the open Editor: sh run_drill_wall.sh <label> [count] [seed]
# The pass drill's seeded starts (ball in the own half, teammate 6 to 10 m ahead) with one opponent standing still on the direct line from the ball to the
# teammate, the brain with noShotOwnHalf and wallPasses on: it should pass off the touch-line board. The report (drill_<label>.json) counts the wall passes
# and how close the ball came to the teammate within 6 s of the kick (within 1.5 m / 3 m). Line endings: LF.
# e.g. sh run_drill_wall.sh wall_s1 200 1
U=experiments/tactics/uc.sh
# optional env PRE: C# statements run in edit mode before Play (e.g. swap a model without saving the scene)
LABEL=$1; COUNT=${2:-200}; SEED=${3:-1}
SETUP='var b=UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>().Brain; b.noShotOwnHalf=true; b.wallPasses=true'
$U editor.playmode stop 2>&1 | tail -1; sleep 6
[ -n "$PRE" ] && $U script eval "$PRE; \"pre done\"" 2>&1 | tail -1
$U editor.playmode start 2>&1 | tail -1; sleep 8
$U script eval "$SETUP; \"setup done\"" 2>&1 | tail -1
$U script eval "FootballArena.EditorTools.ApproachDrill.BeginPass($COUNT, 8f, $SEED, true)" 2>&1 | tail -1
sleep 15
while :; do p=$($U script eval 'FootballArena.EditorTools.ApproachDrill.Progress()' 2>&1 | tail -1); echo "$p"; case "$p" in *finished*) break;; esac; sleep 20; done
$U script eval "FootballArena.EditorTools.ApproachDrill.Report(\"$LABEL\")" 2>&1 | tail -1 | cut -c1-400
$U editor.playmode stop 2>&1 | tail -1
