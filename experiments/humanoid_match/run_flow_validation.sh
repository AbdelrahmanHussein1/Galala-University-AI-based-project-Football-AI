#!/bin/sh
# Official 3 x 20 with the flow setup, then interleaved flow-kicker A/B blocks 2-3.
sh experiments/humanoid_match/run_final_flow.sh
sh experiments/humanoid_match/run_flowkick_ab.sh 2 3
echo VALIDATION_DONE
