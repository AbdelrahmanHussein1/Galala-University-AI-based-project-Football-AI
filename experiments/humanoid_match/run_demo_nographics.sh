#!/bin/sh
# Same build and design as run_demo_timescale2.sh but headless (-batchmode -nographics: no rendering, so a very different frame rate): if the 1x/4x gap goes away, it depends on frame rate.
D=UnityProject/Builds/HumanoidMatchDemo
OUT=experiments/humanoid_match/demo_nographics.csv
[ -f $OUT ] || echo "scale,whiteGoals,redGoals,kicks,touched,falls,wallSeconds" > $OUT
for i in $(seq 1 8); do
  for ts in 4 1; do
    s=$(date +%s)
    timeout 400 $D/HumanoidMatchDemo.exe -batchmode -nographics -timescale $ts -logFile $D/../demo_ng.log > /dev/null 2>&1
    e=$(date +%s)
    l=$(grep -a "Full time" $D/../demo_ng.log | head -1)
    echo "$ts,$(echo "$l" | sed -E 's/.*WHITE ([0-9]+) - ([0-9]+) RED \(kicks ([0-9]+), touched ([0-9]+), touches [0-9]+, falls ([0-9]+).*/\1,\2,\3,\4,\5/'),$((e-s))" >> $OUT
  done
done
echo ALL_DONE > experiments/humanoid_match/run_demo_nographics.log
