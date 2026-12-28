using System;
using System.IO;
using UnityEngine;

namespace FootballArena.Tactics
{
    [Serializable]
    class DqnLayer { public int @in, @out; public float[] w, b; }

    [Serializable]
    class DqnFile { public string schema_version; public int n_features, n_actions; public string source_run; public DqnLayer[] layers; }

    /// <summary>
    /// The Python tactical DQN (training/tactics/export_dqn_unity.py): Linear-ReLU-Linear-ReLU-Linear over TacticalState.ToVector, in plain
    /// arithmetic (no inference package). Chooses the best legal action, lowest index on ties, exactly as the Python policy does.
    /// </summary>
    public class DqnPolicy : ITacticalPolicy
    {
        readonly DqnLayer[] layers;
        public string SourceRun { get; }

        DqnPolicy(DqnFile f)
        {
            layers = f.layers;
            SourceRun = f.source_run;
        }

        public static string DefaultPath => Path.Combine(Application.streamingAssetsPath, "Tactics", "dqn_net.json");

        public static DqnPolicy Load(string path)
        {
            DqnFile f = JsonUtility.FromJson<DqnFile>(File.ReadAllText(path));
            if (f == null || f.schema_version != TacticalState.SchemaVersion) throw new InvalidDataException($"schema mismatch: {f?.schema_version}");
            if (f.n_features != 33 || f.n_actions != TacticalState.ActionCount || f.layers == null || f.layers.Length < 2) throw new InvalidDataException("network shape mismatch");
            for (int i = 0; i < f.layers.Length; i++)
                if (f.layers[i].w.Length != f.layers[i].@in * f.layers[i].@out || f.layers[i].b.Length != f.layers[i].@out) throw new InvalidDataException($"layer {i} size mismatch");
            return new DqnPolicy(f);
        }

        public float[] Q(float[] x)
        {
            float[] h = x;
            for (int li = 0; li < layers.Length; li++)
            {
                DqnLayer l = layers[li];
                var next = new float[l.@out];
                for (int o = 0; o < l.@out; o++)
                {
                    double sum = l.b[o];
                    int row = o * l.@in;
                    for (int i = 0; i < l.@in; i++) sum += (double)l.w[row + i] * h[i];
                    next[o] = (float)(li < layers.Length - 1 ? Math.Max(0.0, sum) : sum);
                }
                h = next;
            }
            return h;
        }

        public int Choose(TacticalState state, bool[] mask)
        {
            float[] q = Q(state.ToVector());
            int best = -1;
            float bestQ = float.NegativeInfinity;
            for (int a = 0; a < TacticalState.ActionCount; a++)
            {
                if (!mask[a]) continue;
                if (q[a] > bestQ) { bestQ = q[a]; best = a; }               // strictly greater: ties keep the lowest index
            }
            return best;
        }
    }
}
