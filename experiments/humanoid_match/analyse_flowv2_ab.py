"""Pool the 3 blocks of the flow kicker A/B (run_flowv2_ab.sh): v1 = motor_kick_flow_v1 vs v2 = motor_kick_flow_v2.
usage (project root): .venv/Scripts/python.exe experiments/humanoid_match/analyse_flowv2_ab.py > experiments/humanoid_match/ab_flowv2.txt"""
import csv, glob, json, os, statistics as st

D = os.path.dirname(os.path.abspath(__file__))
ARMS = ("v1", "v2")
BLOCKS = (1, 2, 3)
NUM = lambda k: k not in ("player", "reason", "firstPart")

def mean(x): return sum(x) / len(x) if x else float("nan")
def med(x): return st.median(x) if x else float("nan")
def pct(n, d): return f"{100.0 * n / d:5.1f}% ({n}/{d})" if d else "n/a"

def load_kicks(arm):
    rows = []
    for b in BLOCKS:
        p = os.path.join(D, f"ab_flowv2_{arm}_{b}_kicks.csv")
        if not os.path.exists(p): continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                for k in r:
                    if NUM(k): r[k] = float(r[k])
                rows.append(r)
    return rows

def kick_block(rows):
    out = [f"n={len(rows)}"]
    if not rows: return out
    meas = [r for r in rows if r["measured"] == 1]
    ratio = [r["outSpeed"] / r["askedSpeed"] for r in meas if r["askedSpeed"] > 0]
    ang = [r["angleErrorDeg"] for r in meas if r["angleErrorDeg"] >= 0]
    out.append(f"mean kick score          {mean([r['score'] for r in rows]):.3f}")
    out.append(f"score >= 0.5             {pct(sum(r['score'] >= 0.5 for r in rows), len(rows))}")
    out.append(f"measured kicks           {len(meas)}")
    out.append(f"speed ratio out/asked    median {med(ratio):.2f}   mean {mean(ratio):.2f}")
    out.append(f"  < 0.75x                {pct(sum(x < 0.75 for x in ratio), len(ratio))}")
    out.append(f"  > 1.25x                {pct(sum(x > 1.25 for x in ratio), len(ratio))}")
    out.append(f"|angle error| deg        mean {mean(ang):.1f}   median {med(ang):.1f}   (n={len(ang)})")
    return out

def evals(arm):
    res = {}
    for b in BLOCKS:
        p = os.path.join(D, f"ab_flowv2_{arm}_{b}_eval.json")
        if os.path.exists(p):
            with open(p) as f: res[b] = json.load(f)
    return res

def ratio(a, b): return a / b if b else float("nan")

def metrics(es):
    """es: list of eval dicts -> metrics dict (pooled by match weighting / counts)."""
    if not es: return {}
    m = sum(e["matches"] for e in es)
    w = lambda k: sum(e[k] * e["matches"] for e in es) / m
    kicks = sum(e["kicks"] for e in es)
    pmin = sum(e["matches"] * e["matchSeconds"] * 4 / 60.0 for e in es)  # 4 players per match
    return {
        "gates": f"{sum(bool(e['passed']) for e in es)}/{len(es)}",
        "goals/match": sum(e["goals"] for e in es) / m,
        "kicks touched": ratio(sum(e["kicksTouched"] for e in es), kicks),
        "kick score": sum(e["meanKickScore"] * e["kicks"] for e in es) / kicks if kicks else float("nan"),
        "falls/player-min": w("fallsPerPlayerMinute"),
        "passes completed/passes": ratio(sum(e["passesCompleted"] for e in es), sum(e["passes"] for e in es)),
        "kickoff passes completed/passes": ratio(sum(e["kickOffPassesCompleted"] for e in es), sum(e["kickOffPasses"] for e in es)),
        "shots on target": ratio(sum(e["shotsOnTarget"] for e in es), sum(e["shots"] for e in es)),
        "kickFlowSlowSeconds": sum(e["kickFlowSlowSeconds"] * e["kickFlowKicks"] for e in es) / max(1, sum(e["kickFlowKicks"] for e in es)),
        "kickFlowMinSpeed": min(e["kickFlowMinSpeed"] for e in es),
        "(passes, shots)": f"{sum(e['passes'] for e in es)}, {sum(e['shots'] for e in es)}",
    }

def fmt(v): return v if isinstance(v, str) else f"{v:.3f}"

def main():
    print("Flow kicker A/B: v1 = motor_kick_flow_v1 (default) vs v2 = motor_kick_flow_v2 (kick_under_power_exponent 2); FlowOut + FlowKick on in both; 3 interleaved blocks x 12 matches x 180 s at 4x.\n")
    kicks = {a: load_kicks(a) for a in ARMS}
    for name, sel in (("PASSES (pass==1)", 1), ("SHOTS (pass==0)", 0)):
        print("=" * 90); print(name)
        for a in ARMS:
            rs = [r for r in kicks[a] if r["pass"] == sel]
            lines = kick_block(rs)
            print(f"  {a}: " + lines[0]); print("\n".join("      " + l for l in lines[1:]))
        print()
    print("=" * 90); print("EVALS (per block and pooled)")
    ev = {a: evals(a) for a in ARMS}
    cols = [(a, b) for a in ARMS for b in BLOCKS if b in ev[a]]
    ms = {c: metrics([ev[c[0]][c[1]]]) for c in cols}
    pooled = {a: metrics(list(ev[a].values())) for a in ARMS}
    keys = list(next(iter(pooled.values())).keys())
    head = f"{'metric':34s}" + "".join(f"{a + ' b' + str(b):>13s}" for a, b in cols) + "".join(f"{a + ' pooled':>13s}" for a in ARMS)
    print(head)
    for k in keys:
        print(f"{k:34s}" + "".join(f"{fmt(ms[c][k]):>13s}" for c in cols) + "".join(f"{fmt(pooled[a][k]):>13s}" for a in ARMS))
    print("\nNotes: kick score / slow seconds weighted by kicks, others by matches or event counts; kickFlowMinSpeed is the minimum over blocks; gates = blocks whose eval 'passed' flag is true.")

main()
