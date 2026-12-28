#!/bin/sh
# Stronger wide approach on the approach drill (brain parameters only): closeRadius / closeHeading / goRoundBack / goRoundSide, same two start sets.
S=experiments/humanoid_match/run_drill.sh
v() { # label radius heading back side seed
  [ -f experiments/humanoid_match/drill_$1.json ] && { echo "== $1 done before"; return; }
  echo "== $1"; sh $S $1 "var b=UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>().Brain; b.closeRadius=$2f; b.closeHeading=$3f; b.goRoundBack=$4f; b.goRoundSide=$5f" 20 $6 | tail -1 | cut -c1-230
}
for s in 1 2; do
  v wide_s${s}_now 2.5 60 3.5 3.5 $s
  v wide_s${s}_r35 3.5 60 3.5 3.5 $s
  v wide_s${s}_r35h45 3.5 45 3.5 3.5 $s
  v wide_s${s}_r35g45 3.5 60 4.5 4.5 $s
  v wide_s${s}_r45h45g50 4.5 45 5 5 $s
done
echo ALL_DONE
