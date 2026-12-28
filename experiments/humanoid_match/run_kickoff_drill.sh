#!/bin/sh
# Kick-off drill (kickoff_drill.cs): kickOffSide off / on alternating, per-kick-off CSV kickoff_drill_<label>.csv, summary by analyse_kickoff_drill.py.
# usage (project root, Editor open): sh experiments/humanoid_match/run_kickoff_drill.sh <label> [kick_offs_per_arm] [time_scale]   (default 60 4)
U=experiments/tactics/uc.sh
OUT=experiments/humanoid_match
CSV=$OUT/kickoff_drill_$1.csv
$U editor.playmode stop 2>&1 | tail -1; sleep 4
$U editor.playmode start 2>&1 | tail -1; sleep 8
$U script eval "System.AppDomain.CurrentDomain.SetData(\"kickOffDrill\", System.IO.Path.GetFullPath(\"../$CSV\") + \";${2:-60};${3:-4}\"); return \"ok\";" 2>&1 | tail -1
$U script eval --file ../$OUT/kickoff_drill.cs 2>&1 | tail -3
while :; do
  last=$(tail -n 1 $CSV 2>/dev/null)
  case "$last" in DONE*) break;; ERROR*|STOPPED*) echo "$last"; break;; esac
  sleep 10
done
$U editor.playmode stop 2>&1 | tail -1
python -I $OUT/analyse_kickoff_drill.py $CSV
echo ALL_DONE
