"""Export a trained tactical DQN for Unity: the MLP weights as JSON plus parity fixtures.

    .venv\Scripts\python.exe -m training.tactics.export_dqn_unity --run experiments/tactics/dqn_seed1 --out experiments/tactics/_dqn_stage

The network is Linear-ReLU-Linear-ReLU-Linear (``QNet``); the JSON holds each layer's weight matrix (row-major ``[out][in]``) and bias, so Unity needs
no inference package.  Fixtures give, for each state, the raw inputs the C# ``TacticalState`` holds, the expected 33-value feature vector
(``TacticalState.to_vector``), the Q values and the greedy legal action (lowest index on ties).  Plan gate: agreement to 1e-4.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

from training.tactics.dqn import DQNPolicy
from training.tactics.actions import valid_actions
from training.tactics.state import N_FEATURES, SCHEMA_VERSION, TacticalState
from training.tactics.export_unity import collect_states, state_row


def layers_of(policy: DQNPolicy):
    out = []
    for m in policy.net.net:
        if isinstance(m, torch.nn.Linear):
            out.append({"in": m.in_features, "out": m.out_features,
                        "w": m.weight.detach().numpy().astype(np.float64).reshape(-1).tolist(),
                        "b": m.bias.detach().numpy().astype(np.float64).tolist()})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixtures", type=int, default=300)
    args = ap.parse_args(argv)
    pol = DQNPolicy.load(os.path.join(args.run, "dqn_policy.pt"))
    os.makedirs(args.out, exist_ok=True)
    layers = layers_of(pol)
    with open(os.path.join(args.out, "dqn_net.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "n_features": N_FEATURES, "n_actions": 6, "source_run": os.path.basename(args.run),
                   "layers": layers}, f)
    rows = []
    for s, restricted in collect_states(args.fixtures):
        x = s.to_vector()
        q = pol.q(x)
        mask = list(s.legal_mask)
        valid = valid_actions(mask)
        row = state_row(s, restricted)
        row.update({"timeRemaining": float(s.time_remaining), "scoreDiff": float(s.score_diff), "mask": mask,
                    "features": [float(v) for v in x], "q": [float(v) for v in q],
                    "action": int(max(valid, key=lambda a: (q[a], -a)))})
        rows.append(row)
    with open(os.path.join(args.out, "dqn_fixtures.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "tolerance": 1e-4, "rows": rows}, f)
    print(f"exported {len(layers)} layers and {len(rows)} fixtures to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
