"""Distil the scripted brain's decision rules into the tactical DQN network, on the states the real Unity match produced.

The real-match reinforcement loop (real_data.py) plateaus at about -0.7 goals per match against the brain, because the match reward is far too
sparse (about one goal in 70 decisions).  Imitation has no such problem: every recorded state (``data_*.jsonl``, written by
``TacticalBrain.Dump``) is rebuilt from its feature vector, the brain's choice is computed with the Python port of its rules
(``scripted.ScriptedPolicy``), and the network is trained to output that action (cross-entropy over the legal actions, the logits serving as Q values,
so ``DqnPolicy`` and the parity fixtures work unchanged).

    .venv\\Scripts\\python.exe -m training.tactics.distill --from experiments/tactics/real/r1_export48 --data experiments/tactics/real/r1 --out experiments/tactics/distill/d1
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from training.tactics.actions import N_ACTIONS
from training.tactics.dqn import DQNPolicy
from training.tactics.scripted import ScriptedPolicy
from training.tactics.state import POS_SCALE, POSSESSION, VEL_SCALE, TacticalState


def state_from_vector(x: np.ndarray, mask) -> TacticalState:
    """Inverse of TacticalState.to_vector (positions in the team frame; the recorded mask is the legal-action mask)."""
    sx, sz = POS_SCALE
    p = lambda i: (float(x[i]) * sx, float(x[i + 1]) * sz)
    v = lambda i: (float(x[i]) * VEL_SCALE, float(x[i + 1]) * VEL_SCALE)
    poss = POSSESSION[int(np.argmax(x[16:16 + len(POSSESSION)]))]
    base = 16 + len(POSSESSION)
    return TacticalState(team=0, player=0, ball_pos=p(0), ball_vel=v(2), self_pos=p(4), self_vel=v(6), teammate_pos=p(8),
                         teammate_present=bool(x[base + 4] > 0.5), opponents_pos=(p(10), p(12)),
                         opponents_present=(bool(x[base + 5] > 0.5), bool(x[base + 6] > 0.5)), possession=poss,
                         time_remaining=float(x[base]), score_diff=float(x[base + 1]) * 5.0, busy=bool(x[base + 2] > 0.5),
                         down=bool(x[base + 3] > 0.5), legal_mask=tuple(bool(m) for m in mask))


def load_labelled(data_dir: str, limit_files: int = 0):
    scripted = ScriptedPolicy()
    X, M, Y = [], [], []
    files = sorted(glob.glob(os.path.join(data_dir, "data_*.jsonl")))
    if limit_files:
        files = files[:limit_files]
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                x = np.asarray(r["s"], np.float32)
                mask = [bool(m) for m in r["m"]]
                valid = [i for i, m in enumerate(mask) if m]
                if not valid:
                    continue
                s = state_from_vector(x, mask)
                X.append(x); M.append(mask); Y.append(scripted.choose(s, valid))
    return np.stack(X), np.asarray(M, bool), np.asarray(Y, np.int64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True, help="run dir with dqn_policy.pt to start from")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    pol = DQNPolicy.load(os.path.join(args.src, "dqn_policy.pt"))
    X, M, Y = load_labelled(args.data)
    n = len(X); idx = rng.permutation(n); cut = int(n * 0.9)
    tr, va = idx[:cut], idx[cut:]
    X, M, Y = torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(Y)
    print(f"{n} labelled states; label shares " + ", ".join(f"{a}:{(Y == a).float().mean():.2f}" for a in range(N_ACTIONS)))
    net = pol.net; net.train()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    def logits(ix):
        return net(X[ix]).masked_fill(~M[ix], -1e9)

    for ep in range(args.epochs):
        perm = rng.permutation(tr)
        for b in range(0, len(perm), 512):
            ix = torch.from_numpy(perm[b:b + 512])
            loss = F.cross_entropy(logits(ix), Y[ix])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            acc = (logits(torch.from_numpy(va)).argmax(1) == Y[va]).float().mean().item()
            tracc = (logits(torch.from_numpy(tr[:20000])).argmax(1) == Y[tr[:20000]]).float().mean().item()
        net.train()
        if ep % 5 == 4 or ep == args.epochs - 1:
            print(f"epoch {ep + 1}: train accuracy {tracc:.3f}, held-out accuracy {acc:.3f}")
    net.eval()
    os.makedirs(args.out, exist_ok=True)
    pol.save(os.path.join(args.out, "dqn_policy.pt"))
    print("saved", os.path.join(args.out, "dqn_policy.pt"), "held-out accuracy", round(acc, 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
