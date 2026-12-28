"""Compare per-kick diagnostics of the flow kicker (diag_flow_kicks.csv) with the v6 kicker (diag_v6_kicks.csv).
usage: .venv/Scripts/python.exe experiments/humanoid_match/analyse_flow_diag.py > experiments/humanoid_match/diag_flow_vs_v6.txt
Score = accuracy x power (HumanoidKickAgent.KickScore): accuracy = 1 - angle/45 (0 at 45 deg), power = speed/asked up to asked, then exp(-((speed-asked)/(asked/2))^2)."""
import csv, math, os, statistics as st

D = os.path.dirname(os.path.abspath(__file__))
MISS = 0.5   # a kick "misses" below this score

def load(name):
    with open(os.path.join(D, name), newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("player", "reason", "firstPart"):
                r[k] = float(v)
    return rows

def accuracy(a): return max(0.0, min(1.0, 1 - a / 45.0))
def power(s, asked):
    if s < 0.1 or asked <= 0: return 0.0
    return s / asked if s <= asked else math.exp(-(((s - asked) / (0.5 * asked)) ** 2))
def mean(x): return sum(x) / len(x) if x else float("nan")
def med(x): return st.median(x) if x else float("nan")
def pct(n, d): return f"{100.0 * n / d:5.1f}% ({n}/{d})" if d else "   n/a"
def f(x, p=2): return f"{x:.{p}f}"

def block(title, rows):
    out = [f"  {title}: n={len(rows)}"]
    if not rows: return out
    touched = [r for r in rows if r["touched"] == 1]
    meas = [r for r in rows if r["measured"] == 1]
    ang = [r for r in meas if r["angleErrorDeg"] >= 0]
    ratio = [r["outSpeed"] / r["askedSpeed"] for r in meas]
    out.append(f"    touched rate           {pct(len(touched), len(rows))}")
    out.append(f"    mean score (all kicks) {f(mean([r['score'] for r in rows]))}   (touched only {f(mean([r['score'] for r in touched]))}, measured only {f(mean([r['score'] for r in meas]))})")
    out.append(f"    score >= {MISS}          {pct(sum(r['score'] >= MISS for r in rows), len(rows))}   (the pass 'good' rate)")
    out.append(f"    measured kicks         {len(meas)}   mean asked {f(mean([r['askedSpeed'] for r in meas]))} m/s")
    out.append(f"    outSpeed               mean {f(mean([r['outSpeed'] for r in meas]))}   median {f(med([r['outSpeed'] for r in meas]))} m/s")
    out.append(f"    speed ratio out/asked  mean {f(mean(ratio))}   median {f(med(ratio))}")
    out.append(f"    |angle error| deg      mean {f(mean([r['angleErrorDeg'] for r in ang]), 1)}   median {f(med([r['angleErrorDeg'] for r in ang]), 1)}   (n={len(ang)}, ball left)")
    out.append(f"    |angle| > 10 deg       {pct(sum(r['angleErrorDeg'] > 10 for r in ang), len(ang))}")
    out.append(f"    out > 1.25 x asked     {pct(sum(x > 1.25 for x in ratio), len(ratio))}")
    out.append(f"    out < 0.75 x asked     {pct(sum(x < 0.75 for x in ratio), len(ratio))}")
    out.append(f"    walk-in share          {pct(sum(r['walkIn'] == 1 for r in rows), len(rows))}")
    out.append(f"    first part is a foot   {pct(sum(r['firstPartFoot'] == 1 for r in meas), len(meas))}   (measured kicks)")
    sp = [r["playerSpeedAtTouch"] for r in touched if r["playerSpeedAtTouch"] >= 0]
    out.append(f"    player speed at touch  mean {f(mean(sp))} m/s   (n={len(sp)})")
    sd = [r["spotDistAtTouch"] for r in touched if r["spotDistAtTouch"] >= 0]
    out.append(f"    dist to kick spot @touch mean {f(mean(sd))} m   (n={len(sd)})")
    # why do they miss?
    miss = [r for r in rows if r["score"] < MISS]
    out.append(f"    -- misses (score < {MISS}): {pct(len(miss), len(rows))}")
    if miss:
        nt = [r for r in miss if r["touched"] == 0]
        nf = [r for r in miss if r["touched"] == 1 and r["firstPartFoot"] == 0 and r["measured"] == 1]
        nm = [r for r in miss if r["touched"] == 1 and r["measured"] == 0]
        mm = [r for r in miss if r["measured"] == 1 and r["firstPartFoot"] == 1]
        out.append(f"       never touched {len(nt)}, touched but not measured {len(nm)}, first touch not a foot {len(nf)}, foot-measured {len(mm)}")
        reasons = {}
        for r in miss: reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        out.append("       end reason of misses: " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])))
        ok = [r for r in mm if r["outSpeed"] > 0.1 and r["angleErrorDeg"] >= 0]
        if ok:
            acc = [accuracy(r["angleErrorDeg"]) for r in ok]
            pw = [power(r["outSpeed"], r["askedSpeed"]) for r in ok]
            dirw = sum(a < p for a, p in zip(acc, pw))
            out.append(f"       foot-measured misses with the ball moving: {len(ok)}; mean accuracy term {f(mean(acc))}, mean power term {f(mean(pw))}")
            out.append(f"       the smaller term is direction in {pct(dirw, len(ok))}, speed in {pct(len(ok) - dirw, len(ok))}")
            dirfail = sum(r["angleErrorDeg"] > 10 for r in ok)
            slow = sum(r["outSpeed"] < 0.75 * r["askedSpeed"] for r in ok)
            fast = sum(r["outSpeed"] > 1.25 * r["askedSpeed"] for r in ok)
            out.append(f"       direction off >10 deg {pct(dirfail, len(ok))}; too slow (<0.75x) {pct(slow, len(ok))}; too fast (>1.25x) {pct(fast, len(ok))}")
            out.append(f"       median |angle| {f(med([r['angleErrorDeg'] for r in ok]), 1)} deg, median speed ratio {f(med([r['outSpeed'] / r['askedSpeed'] for r in ok]))}")
        zero = [r for r in mm if r["outSpeed"] <= 0.1 or r["angleErrorDeg"] < 0]
        if zero: out.append(f"       foot touches where the ball did not leave at the measuring instant: {len(zero)}")
    return out

def main():
    flow, v6 = load("diag_flow_kicks.csv"), load("diag_v6_kicks.csv")
    print("Per-kick diagnostics, full flow (FlowKick on, motor_kick_flow_v1) vs v6 (FlowKick off, motor_kick_match_v6); FlowOut on in both; 8 matches each at 4x.")
    print(f"Kicks: flow {len(flow)} ({sum(r['pass']==1 for r in flow)} passes, {sum(r['pass']==0 for r in flow)} shots), v6 {len(v6)} ({sum(r['pass']==1 for r in v6)} passes, {sum(r['pass']==0 for r in v6)} shots)\n")
    for name, sel in (("PASSES (pass==1)", 1), ("SHOTS (pass==0)", 0), ("ALL KICKS", None)):
        print("=" * 100); print(name)
        for label, rows in (("flow", flow), ("v6  ", v6)):
            rs = rows if sel is None else [r for r in rows if r["pass"] == sel]
            print("\n".join(block(label, rs)))
        print()

main()
