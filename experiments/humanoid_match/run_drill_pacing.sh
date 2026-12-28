#!/bin/sh
# Pacing screen on the approach drill (inference only, no new training): pause / settle / max turn / turn rate, same 100 starts each.
S=experiments/humanoid_match/run_drill.sh
v() { # label pause settle maxTurn rate
  [ -f experiments/humanoid_match/drill_$1.json ] && { echo "== $1 done before"; return; }
  echo "== $1"; sh $S $1 "FootballArena.Motor.HumanoidPlayer.PauseBetweenTurns=$2f; FootballArena.Motor.TrainedTurns.Settle=$3f; FootballArena.Motor.HumanoidPlayer.MaxTurn=$4f; FootballArena.Motor.HumanoidPlayer.TurnRate=$5f" 20 1 | tail -1
}
v base_repeat 0.5 30 90 60
v pace_p02 0.2 30 90 60
v pace_p02_s45 0.2 45 90 60
v pace_p02_s45_r90 0.2 45 90 90
v pace_p02_s45_m45 0.2 45 45 60
v pace_p0_s60_r90 0 60 90 90
echo ALL_DONE
