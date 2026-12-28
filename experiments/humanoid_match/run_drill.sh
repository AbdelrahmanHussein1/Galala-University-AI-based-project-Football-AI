#!/bin/sh
# One approach-drill run in the open Editor: sh run_drill.sh <label> "<C# statements run after play starts>" [perZone] [seed]
# e.g. sh run_drill.sh baseline "" 20 1
U=experiments/tactics/uc.sh
# optional env PRE: C# statements run in edit mode before Play (e.g. swap a model without saving the scene)
LABEL=$1; SETUP=${2:-}; PER=${3:-20}; SEED=${4:-1}
N=$((PER*5))
$U editor.playmode stop 2>&1 | tail -1; sleep 6
[ -n "$PRE" ] && $U script eval "$PRE; \"pre done\"" 2>&1 | tail -1
$U editor.playmode start 2>&1 | tail -1; sleep 8
[ -n "$SETUP" ] && $U script eval "$SETUP; \"setup done\"" 2>&1 | tail -1
$U script eval "FootballArena.EditorTools.ApproachDrill.Begin($PER, 8f, $SEED)" 2>&1 | tail -1
sleep 15
while :; do p=$($U script eval 'FootballArena.EditorTools.ApproachDrill.Progress()' 2>&1 | tail -1); echo "$p"; case "$p" in *finished*) break;; esac; sleep 20; done
$U script eval "FootballArena.EditorTools.ApproachDrill.Report(\"$LABEL\")" 2>&1 | tail -1 | cut -c1-400
$U editor.playmode stop 2>&1 | tail -1
