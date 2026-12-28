"""Whitelisted wrappers around the Unity CLI and the Editor's HumanoidMatch scene.

Nothing here takes free text from a request: model names are checked against Assets/Models, labels against ^[a-z0-9_]{1,40}$,
numbers come from fixed lists, and the C# is built from those validated values only.
"""
import json, re, shutil, subprocess, time, urllib.request
from pathlib import Path

import results as R

ROOT, PROJECT, CACHE = R.ROOT, R.PROJECT, Path(__file__).resolve().parent / ".cache"
UNITY = shutil.which("unity") or "unity"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SCENE = "Assets/Scenes/HumanoidMatch.unity"
HM = "FootballArena.Motor.HumanoidMatch"
HP = "FootballArena.Motor.HumanoidPlayer"
EVAL = "FootballArena.EditorTools.HumanoidMatchEvaluation"
SCALES = (1, 2, 4)
LS = "FootballArena.Dashboard.LiveStream"
STADIUM = "FootballArena.Visual.StadiumLook"     # the sunny-afternoon stadium look (static switch, default on)
DASHBOARD_PORT = 8765                      # the origin the stream answers CORS requests for
STREAM_PORT, STREAM_FPS = 8766, 75
STREAM_SIZES = {"720p": (1280, 720, 75), "540p": (960, 540, 75)}    # width, height, JPEG quality
STREAM_URL = "http://127.0.0.1:%d/stream" % STREAM_PORT
EVAL_SCALE = 4
EVAL_FPS = 20
MATCH_SECONDS = 180
SECONDS_PER_MATCH = MATCH_SECONDS / EVAL_SCALE + 6  # measured: ~45 s of wall time plus the full-time hold and kick-off delay


class UnityError(RuntimeError):
    pass


class Cancelled(Exception):
    pass


class Busy(UnityError):
    pass


# ---- raw CLI ------------------------------------------------------------------------------------------------------
def _run(args, timeout):
    try:
        p = subprocess.run([UNITY, *args], cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
                           timeout=timeout, creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired:
        raise UnityError("unity %s timed out after %ss" % (" ".join(args[:3]), timeout))
    except OSError as e:
        raise UnityError("could not run the unity CLI: %s" % e)
    if p.returncode:
        raise UnityError(("unity %s failed (exit %s): %s" % (" ".join(args[:3]), p.returncode, (p.stdout + p.stderr).strip()))[:800])
    return p.stdout.strip()


def cmd(*args, timeout=60):
    return _run(["command", "--caller", "plugin", "--skill", "unity-cli", "--project-path", str(PROJECT), *args], timeout)


def cs(code, timeout=60):
    out = cmd("script", "eval", code, timeout=timeout)
    lines = [l for l in out.splitlines() if l.strip()]
    return lines[-1] if lines else ""


def say(ctx, text):
    """Log a step and show it as the job's current message."""
    ctx.log(text)
    ctx.set(message=text)


def sleep(ctx, seconds):
    """Sleep in small steps so a cancel is noticed quickly."""
    end = time.time() + seconds
    while time.time() < end:
        if ctx is not None and ctx.cancelled():
            raise Cancelled()
        time.sleep(min(0.5, max(0.0, end - time.time())))


# ---- editor state ---------------------------------------------------------------------------------------------------
def editor_info():
    """The connected Editor of this project (dict from `unity status`), or None."""
    try:
        out = _run(["status", "--format", "json", "--project-path", str(PROJECT)], 20)
    except UnityError as e:
        if "STATUS_NO_INSTANCES" in str(e) or "No Unity Editor" in str(e) or "exit 12" in str(e):
            return None
        return None
    try:
        data = json.loads(out)["data"]["instances"]
    except (ValueError, KeyError):
        return None
    target = str(PROJECT).lower().replace("/", "\\")
    for i in data:
        if str(i.get("projectPath", "")).lower().replace("/", "\\") == target:
            return i
    return None


def editor_state(launched_pid=None):
    """closed | opening | compiling | ready | playing, plus a few raw facts."""
    info = editor_info()
    if info is None:
        lock = PROJECT / "Temp" / "UnityLockfile"
        if launched_pid and _pid_alive(launched_pid):
            return {"state": "opening", "pid": launched_pid}
        return {"state": "closed"}
    if info.get("state") != "ready":
        return {"state": "opening", "pid": info.get("pid"), "raw": info.get("state"), "version": info.get("editorVersion")}
    try:
        flags = cs("UnityEditor.EditorApplication.isCompiling + \"|\" + UnityEngine.Application.isPlaying", timeout=15)
        comp, play = [x.strip().lower() == "true" for x in flags.split("|")]
    except (UnityError, ValueError):
        return {"state": "opening", "pid": info.get("pid"), "raw": "busy", "version": info.get("editorVersion")}
    st = "compiling" if comp else "playing" if play else "ready"
    return {"state": st, "pid": info.get("pid"), "version": info.get("editorVersion")}


def _pid_alive(pid):
    try:
        out = subprocess.run(["tasklist", "/FI", "PID eq %d" % int(pid), "/FO", "CSV", "/NH"], capture_output=True, encoding="utf-8",
                             errors="replace", timeout=10, creationflags=NO_WINDOW).stdout
        return str(int(pid)) in out
    except Exception:
        return False


def open_editor():
    out = _run(["open", str(PROJECT), "--format", "json"], 60)
    try:
        return json.loads(out)["data"].get("launchedPid")
    except (ValueError, KeyError):
        return None


def wait_ready(ctx, log, timeout=900):
    """Wait until the Editor answers, then until it has finished compiling."""
    end = time.time() + timeout
    last = None
    while time.time() < end:
        info = editor_info()
        s = info.get("state") if info else "starting"
        if s != last:
            log("Editor: " + str(s))
            last = s
        if info and s == "ready":
            try:
                if cs("UnityEditor.EditorApplication.isCompiling", timeout=15).strip().lower() == "false":
                    return
            except UnityError:
                pass
        sleep(ctx, 4)
    raise UnityError("The Editor did not become ready within %d s." % timeout)


def close_editor(ctx, log):
    log("Closing the Editor")
    try:
        _run(["close", str(PROJECT)], 60)
    except UnityError as e:
        log("close: " + str(e)[:200])
    end = time.time() + 120
    while time.time() < end:
        if editor_info() is None:
            break
        sleep(ctx, 3)
    sleep(ctx, 5)


# ---- scene / play -----------------------------------------------------------------------------------------------------
def progress():
    """(done, total, text). total 0 when no evaluation has been started in this Editor session."""
    text = cs(EVAL + ".Progress()", timeout=20)
    m = re.match(r"(\d+)/(\d+) matches", text)
    return (int(m[1]), int(m[2]), text) if m else (0, 0, text)


def busy_reason():
    """Why the Editor must not be taken now (None when it is free). Used before any job starts."""
    st = editor_state()["state"]
    if st == "playing":
        done, total, text = progress()
        if total and done < total:
            return "An evaluation is running in the Editor (%d of %d matches), started outside this dashboard. Wait for it to finish." % (done, total)
        return "The Editor is in Play mode, started outside this dashboard. Stop it there first."
    return None


def foreign_evaluation_running():
    """True when the Editor is playing an evaluation (started by Codex or a script) that is not finished."""
    try:
        flags = cs("UnityEngine.Application.isPlaying", timeout=15).strip().lower()
        if flags != "true":
            return False
        done, total, _ = progress()
        return total > 0 and done < total
    except UnityError:
        return False


def open_scene():
    return cs('UnityEditor.SceneManagement.EditorSceneManager.OpenScene("%s").name' % SCENE, timeout=60)


def swap_kicker(model):
    if not R.model_exists(model):
        raise UnityError("unknown model")
    return cs('var m=UnityEditor.AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>("Assets/Models/%s.onnx"); '
              'if (m==null) throw new System.Exception("model not found"); '
              'foreach (var hp in UnityEngine.Object.FindObjectsByType<%s>(UnityEngine.FindObjectsSortMode.None)) '
              'hp.kicker.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>().Model=m; m.name' % (model, HP))


def set_smooth(on):
    cs("UnityEngine.Object.FindAnyObjectByType<%s>().smoothPlay=%s; \"smoothPlay \"+UnityEngine.Object.FindAnyObjectByType<%s>().smoothPlay"
       % (HM, "true" if on else "false", HM))


def play_start():
    cmd("editor.playmode", "start", timeout=90)


def play_stop():
    cmd("editor.playmode", "stop", timeout=90)


def wait_edit_mode(ctx, limit=45):
    """OpenScene fails while the Editor is in, or still entering/leaving, Play mode (e.g. right after a recompile or a Play that has not stopped yet)."""
    for _ in range(limit):
        if cs("UnityEditor.EditorApplication.isPlayingOrWillChangePlaymode", timeout=15).strip().lower() != "true":
            return
        if ctx.cancelled():
            raise Cancelled()
        time.sleep(1)
    raise Busy("The Editor is still in Play mode. Stop it there first.")


def is_playing():
    return cs("UnityEngine.Application.isPlaying", timeout=15).strip().lower() == "true"


# The Editor runs with domain reload off on entering Play (EditorSettings m_EnterPlayModeOptions 1), so static flags survive a Play session.
# Every session therefore sets them explicitly, and puts them back to the code's defaults (HumanoidPlayer.cs, HumanoidKickAgent.cs) when it ends.
DEFAULT_STATICS = ("FootballArena.Motor.HumanoidPlayer.TouchKicks=false; FootballArena.Motor.HumanoidPlayer.TouchWalkInMax=2.2f; "
                   "FootballArena.Motor.HumanoidPlayer.TouchWalkInAngle=55f; FootballArena.Motor.HumanoidPlayer.TouchWalkInFacing=70f; "
                   "FootballArena.Motor.HumanoidPlayer.FlowOut=true; FootballArena.Motor.HumanoidKickAgent.FlowKick=true; "
                   "FootballArena.Visual.StadiumLook.Enabled=true; ")


def reset_statics():
    cs(DEFAULT_STATICS + "1", timeout=30)


def set_flags(flow, touch):
    """Static flags go in after Play starts. Touch values are those of run_final_touchstand.sh; everything else is put back to the defaults first."""
    f = "true" if flow else "false"
    code = DEFAULT_STATICS
    if touch:
        code += ("%s.TouchWalkInFacing=55f; %s.TouchWalkInAngle=45f; %s.TouchWalkInMax=2.0f; %s.TouchKicks=true; "
                 "UnityEngine.Object.FindAnyObjectByType<%s>().Brain.touchApproach=true; " % (HP, HP, HP, HP, HM))
    else:
        code += "UnityEngine.Object.FindAnyObjectByType<%s>().Brain.touchApproach=false; " % HM
    code += "%s.FlowOut=%s; FootballArena.Motor.HumanoidKickAgent.FlowKick=%s; " % (HP, f, f)
    code += ('"FlowOut "+%s.FlowOut+" FlowKick "+FootballArena.Motor.HumanoidKickAgent.FlowKick+" TouchKicks "+%s.TouchKicks' % (HP, HP))
    return cs(code)


def set_stadium(on):
    """The stadium look (stands, crowd, sun, post-processing) on or off. Purely visual: nothing in it has a collider, so results do not depend on it."""
    return cs("%s.Enabled=%s; \"Stadium look \"+%s.Enabled" % (STADIUM, "true" if on else "false", STADIUM))


def set_timescale(scale):
    if scale not in SCALES:
        raise UnityError("bad time scale")
    cs("UnityEngine.Time.timeScale=%df; UnityEngine.Time.timeScale" % scale)


def stream_start(res="720p"):
    """Start the MJPEG stream of the match camera inside the Editor's Play session. Returns Unity's status line."""
    w, h, q = STREAM_SIZES[res]
    out = cs("%s.AllowDashboardPort(%d); %s.Start(%d, %d, %d, %d, %d)" % (LS, DASHBOARD_PORT, LS, STREAM_PORT, w, h, STREAM_FPS, q), timeout=30)
    if "error" in out.lower():
        raise UnityError("The live stream did not start: " + out[:200])
    return out


def stream_stop():
    return cs("%s.Stop(); %s.Status()" % (LS, LS), timeout=20)


def stream_stats():
    """The stream's own counters (render fps, encode ms, ...). Served by the stream itself, so it does not touch the Editor's main thread."""
    with urllib.request.urlopen("http://127.0.0.1:%d/status" % STREAM_PORT, timeout=2) as r:
        return json.loads(r.read().decode())


def match_stats():
    """One script eval: score, clock and counters of the match in the open Play session."""
    raw = cs("var m=UnityEngine.Object.FindAnyObjectByType<%s>(); var s=m.Stats; "
             "string.Join(\"|\", m.BlueScore, m.OrangeScore, m.TimeRemaining.ToString(\"0.0\",System.Globalization.CultureInfo.InvariantCulture), "
             "s.match, s.kicks, s.kicksTouched, s.passes, s.passesCompleted, s.shots, s.shotsOnTarget, s.falls, s.softTouches, "
             "UnityEngine.Time.timeScale, UnityEditor.EditorApplication.isPlaying)" % HM, timeout=20)
    p = raw.split("|")
    if len(p) != 14:
        raise UnityError("unexpected stats: " + raw[:120])
    k = ("white", "red", "remaining", "match", "kicks", "kicksTouched", "passes", "passesCompleted", "shots", "shotsOnTarget", "falls", "softTouches")
    out = {a: float(b) if a == "remaining" else int(float(b)) for a, b in zip(k, p)}
    out["timeScale"] = float(p[12])
    out["playing"] = p[13].strip().lower() == "true"
    return out


def screenshot(name="frame.png", width=960, height=540):
    CACHE.mkdir(exist_ok=True)
    tmp = CACHE / (name + ".tmp.png")
    cmd("capture", "game_view", "--output-path", str(tmp), "--width", str(width), "--height", str(height), timeout=30)
    tmp.replace(CACHE / name)
    return CACHE / name


# ---- session routines (called from job threads) ---------------------------------------------------------------------------
def start_session(ctx, p, restart=False):
    """Editor ready -> scene from disk -> kicker swapped in memory -> smooth flag -> Play -> flags. p is a validated dict."""
    st = editor_state(ctx.launched_pid)["state"]
    if st == "playing":
        raise Busy("The Editor is already in Play mode (not started by this dashboard). Stop it there first.")
    if st != "closed" and restart:
        close_editor(ctx, lambda t: say(ctx, t))
        st = "closed"
    if st == "closed":
        say(ctx, "Opening Unity (this takes a minute or two)")
        ctx.launched_pid = open_editor()
    wait_ready(ctx, lambda t: say(ctx, t))
    if foreign_evaluation_running():
        raise Busy("An evaluation that this dashboard did not start is running in the Editor. Wait for it to finish.")
    wait_edit_mode(ctx)
    say(ctx, "Opening the scene: " + open_scene())
    say(ctx, "Kicker swapped in: " + swap_kicker(p["kicker"]))
    set_smooth(p["smooth"])
    play_start()
    ctx.playing = True
    sleep(ctx, 8)
    say(ctx, "Starting the match. " + set_flags(p["flow"], p["touch"]) + " | " + set_stadium(p.get("stadium", True)))


def end_session(ctx, log):
    """Stop Play and reopen the scene from disk, so the in-memory model swap and flags are dropped and nothing is saved."""
    try:
        if is_playing():
            try:
                stream_stop()
            except UnityError as e:
                log("stream stop: " + str(e)[:160])
            cs("UnityEngine.Time.timeScale=1f; UnityEngine.Application.targetFrameRate=-1; 1", timeout=20)
            play_stop()
            time.sleep(4)
        reset_statics()
        log("Scene reopened from disk: " + open_scene())
    except UnityError as e:
        log("cleanup: " + str(e)[:200])
    ctx.playing = False


def run_match(ctx, p):
    """Live match: play until cancelled (or until Play stops), refreshing the stats about twice a second.
    The picture is the Unity stream; if it cannot start, screenshots of the Game view are taken instead."""
    try:
        start_session(ctx, p)
        set_timescale(p["scale"])
        stream = {"ok": False, "url": STREAM_URL, "res": p.get("res", "720p")}
        try:
            say(ctx, "Live video: " + stream_start(stream["res"]))
            stream["ok"] = True
        except UnityError as e:
            ctx.log("%s Falling back to screenshots." % e)
        ctx.set(stream=stream, scale=p["scale"])
        ctx.log("Playing at %dx. Press Stop to end." % p["scale"])
        ctx.set(message="Playing")
        errors, last = 0, None
        while True:
            if ctx.cancelled():
                raise Cancelled()
            try:
                live = match_stats()
                if not live.get("playing", True):              # the scene ends Play at full time and its counters are back at 0: keep the last ones
                    ctx.log("Full time: White %d, Red %d." % (last["white"], last["red"]) if last else "Play mode ended in the Editor.")
                    return
                last = live
                ctx.set(live=live)
                if stream["ok"]:
                    try:
                        ctx.set(stream=dict(stream, stats=stream_stats()))
                    except (OSError, ValueError):
                        pass
                else:
                    screenshot()
                    ctx.set(frame_at=time.time())
                errors = 0
            except UnityError:
                errors += 1
                if errors >= 4:
                    raise
            sleep(ctx, 0.35)
    finally:
        if ctx.playing:
            end_session(ctx, ctx.log)


def _wait_block(ctx, n, started_matches):
    """Wait for n/n matches. Progress is reported as matches done over the whole job."""
    last_change, last_done = time.time(), -1
    while True:
        done, total, text = progress()
        if done != last_done:
            last_done, last_change = done, time.time()
            ctx.block_progress(done)
            ctx.log(text)
        if total and done >= total:
            return
        if time.time() - last_change > 900:
            raise UnityError("No match finished in 15 minutes; the Editor looks stuck.")
        sleep(ctx, 6)


def _report(ctx, label):
    out = cs('%s.Report("%s")' % (EVAL, label), timeout=120)
    ctx.log(out[:240])
    path = R.REPORTS / (label + "_eval.json")
    if not path.is_file():
        raise UnityError("The report was not written: " + out[:200])
    return label


def run_block(ctx, p, n, label):
    ctx.log(cs("%s.Begin(%d, %df, %df)" % (EVAL, n, EVAL_SCALE, MATCH_SECONDS), timeout=60))
    # nobody watches an evaluation: drawing every frame at 4x only heats the PC (87 C was seen). As in the official runs of the current models
    cs("UnityEngine.Application.targetFrameRate=%d; 1" % EVAL_FPS)
    sleep(ctx, 20)
    _wait_block(ctx, n, 0)
    return _report(ctx, label)


def run_evaluation(ctx, p):
    kind = p["preset"]
    reports = []
    try:
        if kind == "quick":
            plan = [(p["kicker"], p["label"], p["matches"], False)]
        elif kind == "official":
            plan = [(p["kicker"], "%s_r%d" % (p["label"], r), 20, True) for r in (1, 2, 3)]
        else:
            plan = []
            for b in range(1, p["blocks"] + 1):
                order = ("a", "b") if b % 2 else ("b", "a")
                for arm in order:
                    plan.append((p["kicker"] if arm == "a" else p["kickerB"], "%s_%s_%d" % (p["label"], arm, b), 12, False))
        total = sum(x[2] for x in plan)
        ctx.begin_blocks(total)
        for model, label, n, restart in plan:
            ctx.log("== %s (%d matches, kicker %s)" % (label, n, model))
            q = dict(p, kicker=model)
            start_session(ctx, q, restart=restart)
            ctx.next_block(n)
            reports.append(run_block(ctx, q, n, label))
            ctx.set_reports(reports, p)
            end_session(ctx, ctx.log)       # Play stopped and the scene reopened from disk before the next block or restart
    finally:
        end_session(ctx, ctx.log)


# ---- tests ---------------------------------------------------------------------------------------------------------------
def run_unity_tests(ctx):
    st = editor_state(ctx.launched_pid)["state"]
    if st == "playing":
        raise Busy("The Editor is in Play mode. Stop it first.")
    if st == "closed":
        ctx.log("Opening Unity")
        ctx.launched_pid = open_editor()
    wait_ready(ctx, ctx.log)
    if foreign_evaluation_running():
        raise Busy("An evaluation that this dashboard did not start is running in the Editor.")
    out = cmd("test", "run", "--mode", "playmode", "--filter", "FootballArena.Tests", "--async-tests", "true", timeout=60)
    ctx.log(out[:200] or "Test run started")
    t0 = time.time()
    try:
        while True:
            sleep(ctx, 5)
            out = cmd("test", "status", timeout=30)
            status = re.search(r"^status:\s*(\S+)", out, re.M)
            status = status.group(1) if status else "?"
            ctx.set(message="Unity tests: %s (%d s)" % (status, time.time() - t0))
            if status == "running":
                continue
            m = re.search(r"^summary:\s*(\{.*\})", out, re.M)
            if status == "completed" and m:
                s = json.loads(m.group(1))
                failed = re.findall(r'"fullName":"([^"]+)","status":"Failed"', out)
                ctx.result = {"summary": s, "failed": failed[:30]}
                ctx.log("Unity tests: %d passed, %d failed, %d skipped of %d" % (s["passed"], s["failed"], s["skipped"], s["total"]))
                if s["failed"]:
                    raise UnityError("%d Unity tests failed" % s["failed"])
                return
            raise UnityError("test status: " + out[:200])
    finally:
        try:
            cmd("test", "cancel", timeout=20) if ctx.cancelled() else None
            log_scene = open_scene()
            ctx.log("Scene reopened from disk: " + log_scene)
        except UnityError:
            pass
