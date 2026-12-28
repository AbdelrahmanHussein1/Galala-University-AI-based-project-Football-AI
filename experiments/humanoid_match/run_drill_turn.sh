#!/bin/sh
# Walker round 4 (motor_steer_turn_v1) on the approach drill, with the old and the new turn pacing; two start sets.
S=experiments/humanoid_match/run_drill.sh
NEW='var m=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>("Assets/Models/motor_steer_turn_v1.onnx"); foreach (var hp in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) hp.walker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model=m'
FAST='FootballArena.Motor.HumanoidPlayer.PauseBetweenTurns=0f; FootballArena.Motor.TrainedTurns.Settle=60f; FootballArena.Motor.HumanoidPlayer.MaxTurn=90f; FootballArena.Motor.HumanoidPlayer.TurnRate=90f'
SLOW='FootballArena.Motor.HumanoidPlayer.PauseBetweenTurns=0.5f; FootballArena.Motor.TrainedTurns.Settle=30f; FootballArena.Motor.HumanoidPlayer.MaxTurn=90f; FootballArena.Motor.HumanoidPlayer.TurnRate=60f'
v() { # label pre setup seed
  [ -f experiments/humanoid_match/drill_$1.json ] && { echo "== $1 done before"; return; }
  echo "== $1"; PRE="$2" sh $S $1 "$3" 20 $4 | tail -1 | cut -c1-230
}
v turn_v1_fast "$NEW" "$FAST" 1
v turn_v1_slow "$NEW" "$SLOW" 1
v s2_base "" "$SLOW" 2
v s2_oldwalker_fast "" "$FAST" 2
v s2_turn_v1_fast "$NEW" "$FAST" 2
v s2_turn_v1_slow "$NEW" "$SLOW" 2
echo ALL_DONE
