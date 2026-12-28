using System;
using System.IO;
using UnityEngine;

namespace FootballArena.Tactics
{
    public interface ITacticalPolicy
    {
        /// <summary>The chosen action; must be legal under <paramref name="mask"/>. Throw or return -1 to make the brain fall back to the scripted decision.</summary>
        int Choose(TacticalState state, bool[] mask);
    }

    [Serializable]
    class QTableFile { public string schema_version; public int n_states, n_actions; public string source_run; public float[] q; }

    /// <summary>The Python Q table (training/tactics/export_unity.py): argmax over legal actions of the state's bin, lowest index on ties.</summary>
    public class QTablePolicy : ITacticalPolicy
    {
        readonly float[] q;
        public string SourceRun { get; }

        public QTablePolicy(float[] q, string sourceRun = "")
        {
            if (q == null || q.Length != TacticalState.BinCount * TacticalState.ActionCount) throw new ArgumentException("Q table has the wrong size");
            this.q = q;
            SourceRun = sourceRun;
        }

        /// <summary>Load q_table.json; a missing file, a bad size or a schema other than ours throws (callers fall back to the scripted brain).</summary>
        public static QTablePolicy Load(string path)
        {
            QTableFile f = JsonUtility.FromJson<QTableFile>(File.ReadAllText(path));
            if (f == null || f.schema_version != TacticalState.SchemaVersion) throw new InvalidDataException($"schema mismatch: {f?.schema_version} != {TacticalState.SchemaVersion}");
            if (f.n_states != TacticalState.BinCount || f.n_actions != TacticalState.ActionCount) throw new InvalidDataException("table shape mismatch");
            return new QTablePolicy(f.q, f.source_run);
        }

        public static string DefaultPath => Path.Combine(Application.streamingAssetsPath, "Tactics", "q_table.json");

        public float Value(int bin, int action) => q[bin * TacticalState.ActionCount + action];

        public int Choose(TacticalState state, bool[] mask)
        {
            int bin = state.Discretize(), best = -1;
            float bestQ = float.NegativeInfinity;
            for (int a = 0; a < TacticalState.ActionCount; a++)
            {
                if (!mask[a]) continue;
                float v = Value(bin, a);
                if (v > bestQ + 1e-9f) { bestQ = v; best = a; }     // strictly greater: ties keep the lowest index
            }
            return best;
        }
    }
}
