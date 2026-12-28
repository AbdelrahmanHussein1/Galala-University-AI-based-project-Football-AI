#!/bin/sh
# Same loop as run_real_loop.sh but with the option layer re-deciding every tick (TacticalBrain.ReDecideEveryTick), so the DQN learns the executor it plays through: each tick is a one-step transition.
# Learning from the REAL match: each iteration the current DQN plays Blue against the scripted team (12 matches, epsilon-greedy), the brain records its option
# transitions, Python trains on all data so far and exports the new network.  Usage: sh run_real_loop.sh <run dir> <first iteration> <last iteration>
U=experiments/tactics/uc.sh
PY=.venv/Scripts/python.exe
RUN=${1:-experiments/tactics/real/r1}
FIRST=${2:-1}
LAST=${3:-8}
ROOT="$(pwd -W 2>/dev/null || pwd)"
M='UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>()'
wait_done() { while :; do p=$($U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Progress()' 2>&1 | tail -1); case "$p" in 12/12*) break;; esac; sleep 12; done; }
eps_for() { case $1 in 1) echo 0.3;; 2) echo 0.2;; 3) echo 0.15;; *) echo 0.1;; esac; }
if [ "$FIRST" = 1 ]; then $PY -m training.tactics.real_data init --run $RUN --from experiments/tactics/du2_seed1; fi
i=$FIRST
while [ $i -le $LAST ]; do
  E=$(eps_for $i)
  echo "== iteration $i (epsilon $E)"
  $U editor.playmode stop 2>&1 | tail -1; sleep 6; $U editor.playmode start 2>&1 | tail -1; sleep 8
  $U script eval "FootballArena.Tactics.TacticalBrain.ReDecideEveryTick=true; var m=$M; m.UseTactics(FootballArena.Team.Blue,null); m.UseTactics(FootballArena.Team.Orange,null); m.UseTactics(FootballArena.Team.Blue, FootballArena.Tactics.DqnPolicy.Load(FootballArena.Tactics.DqnPolicy.DefaultPath)); m.BlueTactics.Record=true; m.BlueTactics.Epsilon=${E}f; \"recording, epsilon $E\"" 2>&1 | tail -1
  $U script eval 'FootballArena.EditorTools.HumanoidMatchEvaluation.Begin(12, 4f, 180f)' 2>&1 | tail -1
  sleep 20; wait_done
  $U script eval "var n=$M.BlueTactics.Dump(\"$ROOT/$RUN/data_$i.jsonl\"); \$\"dumped {n} transitions\"" 2>&1 | tail -1
  $U script eval "FootballArena.EditorTools.HumanoidMatchEvaluation.Report(\"redec_iter_${i}\")" 2>&1 | tail -1 | cut -c1-200
  $PY -m training.tactics.real_data update --run $RUN --data $RUN/data_$i.jsonl --steps 12000 2>&1 | tail -1
  i=$((i+1))
done
$U editor.playmode stop 2>&1 | tail -1
echo ALL_DONE
