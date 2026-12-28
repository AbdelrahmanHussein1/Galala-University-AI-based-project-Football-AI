using System;
using System.IO;
using System.Linq;
using FootballArena.Motor;
using UnityEditor;
using UnityEngine;
using Unity.MLAgents.Policies;

namespace FootballArena.EditorTools
{
    [InitializeOnLoad]
    public static class ArenaSession
    {
        public static string Active { get; private set; }
        static string prefix;
        static double heartbeat;
        static int count;
        static ArenaSession()
        {
            EditorApplication.update += Watch;
            EditorApplication.playModeStateChanged += state =>
            {
                if (state != PlayModeStateChange.ExitingPlayMode || Active == null) return;
                HumanoidPlayer.Feet = HumanoidPlayer.FootMode.Right;
                HumanoidPlayer.TouchKicks = false;
                Active = null;
            };
        }
        static void Watch()
        {
            if (Active != null && EditorApplication.isPlaying && EditorApplication.timeSinceStartup-heartbeat>60)
                EditorApplication.isPaused = true;
        }
        public static string Poll(bool pause)
        {
            if (Active == null) return "inactive";
            heartbeat=EditorApplication.timeSinceStartup;
            EditorApplication.isPaused=pause;
            return HumanoidMatchEvaluation.Progress();
        }
        public static void Checkpoint(HumanoidMatchStats stats)
        {
            string path=prefix+"_"+(++count)+".json";
            File.WriteAllText(path+".tmp",JsonUtility.ToJson(stats));
            File.Move(path+".tmp",path);
        }
        public static string Start(string id,string settings,int matches,int seconds,bool record)
        {
            var m=UnityEngine.Object.FindAnyObjectByType<HumanoidMatch>();
            if (!Application.isPlaying || Active!=null || m==null || m.Roster.Count!=4) return "invalid scene";
            ArenaOptions.Apply(m,settings);
            var b=m.Brain;
            bool Has(string key)=>settings.Split(',').Contains(key);
            string kick="Assets/Models/"+(Has("v2")?"motor_kick_touch_v2":ArenaBatch.KickModel)+".onnx";
            if (Has("v2"))
                foreach (var p in m.players)
                    p.kicker.GetComponent<BehaviorParameters>().Model=AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(kick);
            if (HumanoidMatchEvaluation.ModelOf("Kick")!=kick || !HumanoidMatchEvaluation.ModelOf("Walk").EndsWith("/"+ArenaBatch.WalkModel+".onnx")
                || m.BlueTactics!=null || m.OrangeTactics!=null || b.wallPasses || !m.kickOffPass
                || (HumanoidPlayer.Feet==HumanoidPlayer.FootMode.Both)!=Has("both")) return "configuration mismatch";
            prefix=Path.GetFullPath("../experiments/arena_runs/"+id);
            Directory.CreateDirectory(Path.GetDirectoryName(prefix));
            count=0; Active=settings; heartbeat=EditorApplication.timeSinceStartup;
            return record ? MatchReplayRecorder.Begin(matches,4) : HumanoidMatchEvaluation.Begin(matches,4,seconds);
        }
    }
}
