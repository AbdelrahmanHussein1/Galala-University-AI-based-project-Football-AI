#!/bin/sh
# Soft touches on the approach drill: touch kicker (motor_kick_touch_v1) + brain rule + wider touch window vs the shipped kicker, two start sets.
S=experiments/humanoid_match/run_drill.sh
KICK='var m=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>("Assets/Models/motor_kick_touch_v1.onnx"); foreach (var hp in UnityEngine.Object.FindObjectsByType<FootballArena.Motor.HumanoidPlayer>(UnityEngine.FindObjectsSortMode.None)) hp.kicker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model=m'
ON='FootballArena.Motor.HumanoidPlayer.TouchKicks=true; UnityEngine.Object.FindAnyObjectByType<FootballArena.Motor.HumanoidMatch>().Brain.touchApproach=true'
OFF='FootballArena.Motor.HumanoidPlayer.TouchKicks=false'
v() { # label pre setup seed
  [ -f experiments/humanoid_match/drill_$1.json ] && { echo "== $1 done before"; return; }
  echo "== $1"; PRE="$2" sh $S $1 "$3" 20 $4 | tail -1 | cut -c1-330
}
v touch_s1_off "$KICK" "$OFF" 1
v touch_s1_on "$KICK" "$ON" 1
v touch_s2_off "$KICK" "$OFF" 2
v touch_s2_on "$KICK" "$ON" 2
echo ALL_DONE
