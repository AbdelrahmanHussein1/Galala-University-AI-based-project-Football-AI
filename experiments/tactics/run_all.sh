#!/bin/sh
# Reproduces the toy-environment results: 3 independent training seeds per algorithm, then the
# frozen final-test evaluation (seeds 900,000,000+).  Run from the project root.
PY=.venv/Scripts/python.exe
for s in 1 2 3; do
  $PY -m training.tactics.train --config config/tactics/q_learning.yaml --seed $s --run-id q_seed$s --force
  $PY -m training.tactics.train --config config/tactics/dqn.yaml --seed $s --run-id dqn_seed$s --force
done
for r in q_seed1 q_seed2 q_seed3 dqn_seed1 dqn_seed2 dqn_seed3; do
  $PY -m training.tactics.evaluate --run experiments/tactics/$r --config config/tactics/evaluation.yaml
done
echo ALL_DONE
