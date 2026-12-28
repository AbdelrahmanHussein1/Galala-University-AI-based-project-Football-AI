#!/bin/sh
# Which foot kicks better, on the approach drill: the same seeded starts three times with HumanoidPlayer.Feet = Right, Left (the one kicking network used
# mirrored, HumanoidMirror), Both (the right foot when it can kick from where the player is, else the left). Reports drill_feet_right.json, drill_feet_left.json,
# drill_feet_both.json; each has kicked/touched rates, kick score, falls per start, time to kick, and the left/right split (leftKicks, leftTouched, meanLeftKickScore ...).
#   sh experiments/humanoid_match/run_drill_feet.sh [perZone] [seed]
S=experiments/humanoid_match/run_drill.sh
PER=${1:-20}; SEED=${2:-1}
F=FootballArena.Motor.HumanoidPlayer
v() { # label mode
  [ -f experiments/humanoid_match/drill_feet_$1.json ] && { echo "== feet_$1 done before"; return; }
  echo "== feet_$1"; sh $S feet_$1 "$F.Feet=$F.FootMode.$2" $PER $SEED | tail -1 | cut -c1-420
}
v right Right
v left Left
v both Both
echo ALL_DONE
