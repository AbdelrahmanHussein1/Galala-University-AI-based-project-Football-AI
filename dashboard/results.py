"""Read-only scanning of evaluation reports, training logs and models. No Unity needed."""
import json, re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "UnityProject"
REPORTS = ROOT / "experiments" / "humanoid_match"
MODELS = PROJECT / "Assets" / "Models"
MODEL_NAMES = PROJECT / "Assets" / "Scripts" / "ArenaBatch.cs"   # its WalkModel / KickModel constants

# the report's own gate flags, in the order of ArenaReport.cs; thresholds are display text only
GATES = [
    ("goalGate", "Goals per match", "goalsPerMatch", ">= 1", "{:.2f}"),
    ("touchGate", "Kicks that touch the ball", "kickTouchRate", ">= 80%", "{:.1%}"),
    ("scoreGate", "Mean kick score", "meanKickScore", ">= 0.60", "{:.3f}"),
    ("fallGate", "Falls per player-minute", "fallsPerPlayerMinute", "<= 0.50", "{:.3f}"),
    ("stuckGate", "Longest ball untouched (s)", "longestWithoutTouch", "<= 21", "{:.1f}"),
]
FLOW_KEYS = ["kickFlowKicks", "kickFlowMeanSpeed", "kickFlowMinSpeed", "kickFlowSlowSeconds",
             "kickFlowSecondsToWalk", "poseSnaps", "poseSnapsPerKick"]
SUMMARY_KEYS = ["goalsPerMatch", "kickTouchRate", "meanKickScore", "fallsPerPlayerMinute", "longestWithoutTouch",
                "passCompletion", "shotsOnTargetRate", "dropBallsPerMatch", "kicks", "passes", "passesCompleted",
                "shots", "shotsOnTarget", "goals", "falls", "kicksTouched"] + FLOW_KEYS
NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,120}$")
LABEL_RE = re.compile(r"^[a-z0-9_]{1,40}$")


def category(name):
    if name.startswith(("final_", "dash_official")):
        return "official"
    if name.startswith(("ab_", "dash_ab", "arm_")):          # arm_: the headless match tests, one setup against another
        return "ab"
    if name.startswith(("diag", "drill", "dev_", "demo", "drop_", "fall_", "gate_", "boards")):
        return "diag"
    return "other"


def _mtime_iso(p):
    return datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()


def _short_model(path):
    return Path(path).stem if path else ""


_cache = {}  # path -> (mtime, summary)


def _summary(p):
    m = p.stat().st_mtime
    hit = _cache.get(p)
    if hit and hit[0] == m:
        return hit[1]
    try:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        d = None
    if not isinstance(d, dict) or "matches" not in d or "touchGate" not in d:
        _cache[p] = (m, None)
        return None
    name = p.name[:-len("_eval.json")]
    s = {
        "name": name, "category": category(name), "label": d.get("label", name),
        "utc": d.get("utc") or _mtime_iso(p), "matches": d.get("matches"),
        "matchSeconds": d.get("matchSeconds"), "timeScale": d.get("timeScale"),
        "kickModel": _short_model(d.get("kickModel")), "walkModel": _short_model(d.get("walkModel")),
        "passed": bool(d.get("passed")), "gates": {g[0]: bool(d.get(g[0])) for g in GATES},
        "configuration": d.get("configuration", ""),
    }
    for k in SUMMARY_KEYS:
        if k in d:
            s[k] = d[k]
    _cache[p] = (m, s)
    return s


def list_results():
    out = []
    for p in REPORTS.glob("*_eval.json"):
        s = _summary(p)
        if s:
            out.append(s)
    out.sort(key=lambda s: s["utc"], reverse=True)
    return out


def detail(name):
    if not NAME_RE.match(name):
        raise ValueError("bad report name")
    p = REPORTS / (name + "_eval.json")
    if not p.is_file():
        raise FileNotFoundError(name)
    d = json.loads(p.read_text(encoding="utf-8-sig"))
    per = d.pop("perMatch", [])
    d["perMatch"] = [{"match": x.get("match"), "white": x.get("whiteGoals"), "red": x.get("redGoals"),
                      "kicks": x.get("kicks"), "falls": x.get("falls"),
                      "passes": x.get("passes"), "passesCompleted": x.get("passesCompleted")} for x in per]
    d["name"] = name
    d["category"] = category(name)
    d["gateRows"] = gate_rows(d)
    return d


def gate_rows(d):
    rows = []
    for flag, title, key, rule, fmt in GATES:
        v = d.get(key)
        rows.append({"gate": flag, "title": title, "rule": rule, "ok": bool(d.get(flag)),
                     "value": v, "text": fmt.format(v) if isinstance(v, (int, float)) else "n/a"})
    return rows


def pool(reports):
    """Pooled numbers over several reports (matches-weighted), for A/B arms. Display only, gates stay the reports' own."""
    ms = sum(r["matches"] for r in reports)
    if not ms:
        return {}
    kicks = sum(r.get("kicks", 0) for r in reports)
    w = lambda k: sum(r.get(k, 0) * r["matches"] for r in reports) / ms
    passes = sum(r.get("passes", 0) for r in reports)
    flow_k = sum(r.get("kickFlowKicks", 0) for r in reports)
    return {
        "blocks": len(reports), "blocksPassed": sum(bool(r.get("passed")) for r in reports), "matches": ms,
        "goalsPerMatch": sum(r.get("goals", 0) for r in reports) / ms,
        "kickTouchRate": sum(r.get("kicksTouched", 0) for r in reports) / kicks if kicks else 0,
        "meanKickScore": sum(r.get("meanKickScore", 0) * r.get("kicks", 0) for r in reports) / kicks if kicks else 0,
        "fallsPerPlayerMinute": w("fallsPerPlayerMinute"),
        "passCompletion": sum(r.get("passesCompleted", 0) for r in reports) / passes if passes else 0,
        "kickFlowSlowSeconds": sum(r.get("kickFlowSlowSeconds", 0) * r.get("kickFlowKicks", 0) for r in reports) / flow_k if flow_k else 0,
    }


def last_official():
    groups = {}
    for s in list_results():
        if s["category"] != "official":
            continue
        g = re.sub(r"_r\d+$", "", s["name"])
        groups.setdefault(g, []).append(s)
    if not groups:
        return None
    g, rs = max(groups.items(), key=lambda kv: max(r["utc"] for r in kv[1]))
    rs.sort(key=lambda r: r["name"])
    n = sum(r["matches"] or 0 for r in rs)
    pooled = pool([r for r in rs])
    return {"group": g, "runs": len(rs), "runsPassed": sum(r["passed"] for r in rs), "matches": n,
            "kickModel": rs[0]["kickModel"], "utc": max(r["utc"] for r in rs), "pooled": pooled,
            "names": [r["name"] for r in rs]}


# ---- models -------------------------------------------------------------------------------------------------------
def _scene_model(const):
    try:
        m = re.search(r'\b%s\s*=\s*"([A-Za-z0-9_]+)"' % const, MODEL_NAMES.read_text(encoding="utf-8"))
        return m.group(1) if m else None
    except OSError:
        return None


def default_kicker():
    return _scene_model("KickModel")


def default_walker():
    return _scene_model("WalkModel")


def model_role(name):
    for role in ("kick", "steer", "walk"):
        if name.startswith("motor_" + role):
            return role
    return "other"


def list_models():
    dk, dw = default_kicker(), default_walker()
    out = []
    for p in sorted(MODELS.glob("*.onnx")):
        st = p.stat()
        n = p.stem
        out.append({"name": n, "role": model_role(n), "bytes": st.st_size,
                    "modified": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
                    "isDefault": n in (dk, dw)})
    return {"defaultKicker": dk, "defaultWalker": dw, "models": out}


def model_exists(name):
    return bool(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_]{1,80}", name) and (MODELS / (name + ".onnx")).is_file())


def kicker_names():
    return [m["name"] for m in list_models()["models"] if m["role"] == "kick"]


# ---- training curves ----------------------------------------------------------------------------------------------
STAT = re.compile(r"((?:Kick|Motor)/(?:[A-Za-z\-]+ )*[A-Za-z\-]+) (-?\d+\.?\d*)")
STEP = re.compile(r"Step\s+([\d,]+)\s+(\d+) s\s+episodes\s+(\d+)\s+reward\s+(-?[\d.]+)\s+length\s+([\d.]+)")
ROUNDS = ROOT / "experiments" / "continuous" / "logs"
CURVES = [("Kicker v6", ROOT / "results_v6_train.log"),
          ("Flow v1", REPORTS / "motor_kick_flow_v1_train.log"),
          ("Flow v2", REPORTS / "motor_kick_flow_v2_train.log")]


def parse_log(path):
    rows = []
    try:
        lines = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        return rows
    for line in lines:
        m = STEP.match(line)
        if not m:
            continue
        row = {"step": int(m[1].replace(",", "")), "reward": float(m[4])}
        row.update({k: float(v) for k, v in STAT.findall(line)})
        rows.append(row)
    return rows


def continuous_rounds():
    """The rounds of continuous training that led to the game's kicker, first to last (each log names the run it started from)."""
    m = re.fullmatch(r"motor_kick_(forever_r\d+)", default_kicker() or "")
    run, rounds = m and m.group(1).replace("forever_", "forever_kicker_"), []
    while run and run not in rounds and (ROUNDS / (run + ".log")).is_file():
        rounds.insert(0, run)
        start = re.search(r"^Initialized from .*[\\/](\w+)[\\/]checkpoint\.pt", (ROUNDS / (run + ".log")).read_text(encoding="utf-8", errors="replace"), re.M)
        run = start.group(1) if start else None
    return rounds


def training_curves():
    """Each run warm-starts from the one before: the curves are laid end to end on one step axis."""
    series, offset = [], 0
    for label, path in CURVES:
        rows = parse_log(path)
        if not rows:
            continue
        pts = [{"x": offset + r["step"], "score": r.get("Kick/Score"), "speed": r.get("Kick/Ball speed"), "reward": r["reward"]} for r in rows]
        series.append({"label": label, "start": offset, "end": offset + rows[-1]["step"], "points": pts})
        offset += rows[-1]["step"]
    start, pts = offset, []
    for run in continuous_rounds():
        rows = parse_log(ROUNDS / (run + ".log"))
        pts += [{"x": offset + r["step"], "score": r.get("Kick/Score"), "speed": r.get("Kick/Ball speed"), "reward": r["reward"]} for r in rows]
        offset += rows[-1]["step"] if rows else 0
    if pts:
        series.append({"label": "Continuous, to r" + default_kicker()[-4:], "start": start, "end": offset, "points": pts})
    return series
