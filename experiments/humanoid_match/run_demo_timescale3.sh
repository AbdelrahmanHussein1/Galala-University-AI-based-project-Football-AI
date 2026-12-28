#!/bin/sh
# Third measurement, with the stand-still walker in the build and 20 launches per speed (the earlier two had 10 and were not significant): same design as run_demo_timescale.sh.
# Writes one line per launch to experiments/humanoid_match/demo_timescale3.csv: scale,goals,kicks,touched,falls
D=UnityProject/Builds/HumanoidMatchDemo
OUT=experiments/humanoid_match/demo_timescale3.csv
[ -f $OUT ] || echo "scale,whiteGoals,redGoals,kicks,touched,falls,wallSeconds" > $OUT
for i in $(seq 1 20); do
  for ts in 4 1; do
    s=$(date +%s)
    if [ $ts = 4 ]; then timeout 400 $D/HumanoidMatchDemo.exe -screen-width 640 -screen-height 360 -screen-fullscreen 0 -timescale 4 -logFile $D/../demo_ts.log > /dev/null 2>&1
    else timeout 400 $D/HumanoidMatchDemo.exe -screen-width 640 -screen-height 360 -screen-fullscreen 0 -logFile $D/../demo_ts.log > /dev/null 2>&1; fi
    e=$(date +%s)
    l=$(grep -a "Full time" $D/../demo_ts.log | head -1)
    echo "$ts,$(echo "$l" | sed -E 's/.*WHITE ([0-9]+) - ([0-9]+) RED \(kicks ([0-9]+), touched ([0-9]+), touches [0-9]+, falls ([0-9]+).*/\1,\2,\3,\4,\5/'),$((e-s))" >> $OUT
  done
done
echo ALL_DONE >> experiments/humanoid_match/run_demo_timescale3.log
