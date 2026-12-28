#!/bin/sh
# Packaged demo, one match per launch at normal speed: ball interpolation as built (label 1) vs switched off (-ballinterp 0, label 1n).
# Writes one line per launch to experiments/humanoid_match/demo_timescale.csv: scale,goals,kicks,touched,falls
D=UnityProject/Builds/HumanoidMatchDemo
OUT=experiments/humanoid_match/demo_ballinterp.csv
[ -f $OUT ] || echo "scale,whiteGoals,redGoals,kicks,touched,falls,wallSeconds" > $OUT
for i in $(seq 1 10); do
  for ts in 1n 1; do
    s=$(date +%s)
    if [ $ts = 1n ]; then timeout 400 $D/HumanoidMatchDemo.exe -screen-width 640 -screen-height 360 -screen-fullscreen 0 -ballinterp 0 -logFile $D/../demo_ts.log > /dev/null 2>&1
    else timeout 400 $D/HumanoidMatchDemo.exe -screen-width 640 -screen-height 360 -screen-fullscreen 0 -logFile $D/../demo_ts.log > /dev/null 2>&1; fi
    e=$(date +%s)
    l=$(grep -a "Full time" $D/../demo_ts.log | head -1)
    echo "$ts,$(echo "$l" | sed -E 's/.*WHITE ([0-9]+) - ([0-9]+) RED \(kicks ([0-9]+), touched ([0-9]+), touches [0-9]+, falls ([0-9]+).*/\1,\2,\3,\4,\5/'),$((e-s))" >> $OUT
  done
done
echo ALL_DONE >> experiments/humanoid_match/run_demo_ballinterp.log
