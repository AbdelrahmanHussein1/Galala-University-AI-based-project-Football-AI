#!/bin/sh
# Open-play pass trials in the open Editor (PassDiagnosis.BeginTrials): sh run_passdiag.sh <label> <mode brain|forced> <config base|default> [count] [seed]
# Writes experiments/humanoid_match/passtrial_<label>.csv and passdiag_<label>.txt. The Editor must have the HumanoidMatch scene open.
U=experiments/tactics/uc.sh
LABEL=$1; MODE=${2:-brain}; CONFIG=${3:-base}; N=${4:-64}; SEED=${5:-1}
$U editor.playmode stop 2>&1 | tail -1; sleep 6
$U editor.playmode start 2>&1 | tail -1; sleep 10
$U script eval "FootballArena.EditorTools.PassDiagnosis.BeginTrials($N, 8f, $SEED, \"$MODE\", \"$CONFIG\")" 2>&1 | tail -1
sleep 10
while :; do p=$($U script eval 'FootballArena.EditorTools.PassDiagnosis.TrialProgress()' 2>&1 | tail -1); echo "$p"; case "$p" in *finished*) break;; esac; sleep 20; done
$U script eval "FootballArena.EditorTools.PassDiagnosis.TrialReport(\"$LABEL\")" 2>&1 | tail -1
$U editor.playmode stop 2>&1 | tail -1
