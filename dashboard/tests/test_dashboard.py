"""Dashboard tests: validation, results parsing on the real reports, the job manager and the routes with every Unity call mocked."""
import json, sys, threading, time
from http.client import HTTPConnection
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import results as R
import server as S
import unity_bridge as B


# ---- validation ----------------------------------------------------------------------------------------------------------
DEFAULT_KICKER = "motor_kick_forever_r0065"           # the match scene's kicker (ArenaBatch.KickModel)


def test_label_rule():
    assert R.LABEL_RE.match("dash_quick_check")
    for bad in ("", "Has-Dash", "a b", "x" * 41, "a;rm", "../x", 'a"b'):
        assert not R.LABEL_RE.match(bad)


def test_model_must_exist_and_be_a_kicker():
    assert R.model_exists("motor_kick_flow_v2")
    assert not R.model_exists("nope")
    assert not R.model_exists('motor_kick_flow_v2"; evil')
    assert not R.model_exists("../motor_kick_flow_v2")
    with pytest.raises(S.ApiError):
        S.validate_match({"kicker": "motor_steer_stand_v1"})        # exists, but is a walker
    with pytest.raises(S.ApiError):
        S.validate_match({"kicker": "does_not_exist"})


def test_match_params():
    p = S.validate_match({})
    assert p["kicker"] == R.default_kicker() and p["scale"] == 1 and p["flow"] is True and p["touch"] is False
    assert p["smooth"] is True and S.validate_match({"smooth": False})["smooth"] is False      # the best tested setup; a choice still counts
    assert S.validate_eval({"preset": "quick", "label": "unit_test_unused_label"})["smooth"] is False      # as in the official runs
    for bad in ({"scale": 3}, {"scale": "4"}, {"scale": True}, {"flow": "yes"}, {"smooth": 1}):
        with pytest.raises(S.ApiError):
            S.validate_match(bad)


def test_eval_params(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REPORTS", tmp_path)
    p = S.validate_eval({"preset": "quick", "label": "my_run_1"})
    assert p["label"] == "my_run_1" and p["scale"] == 4 and p["matches"] == 6
    assert S.validate_eval({"preset": "quick", "label": "m2", "matches": 2})["matches"] == 2
    for bad in (3, "2", True, 0):
        with pytest.raises(S.ApiError):
            S.validate_eval({"preset": "quick", "label": "m2", "matches": bad})
    for bad in ({"preset": "huge"}, {"preset": "quick", "label": "Bad Label"}, {"preset": "quick", "label": "x" * 41}, {"preset": "ab"},
                {"preset": "ab", "kickerB": "motor_kick_flow_v1", "blocks": 9}, {"preset": "ab", "kickerB": R.default_kicker()},
                {"preset": "ab", "kickerB": "motor_kick_flow_v1", "blocks": 2.5}):
        with pytest.raises(S.ApiError):
            S.validate_eval(bad)
    ab = S.validate_eval({"preset": "ab", "kickerB": "motor_kick_flow_v1", "blocks": 3})
    assert ab["blocks"] == 3
    (tmp_path / "taken_eval.json").write_text("{}")
    with pytest.raises(S.ApiError) as e:
        S.validate_eval({"preset": "quick", "label": "taken"})
    assert e.value.status == 409
    (tmp_path / "off_r2_eval.json").write_text("{}")
    with pytest.raises(S.ApiError):
        S.validate_eval({"preset": "official", "label": "off"})


# ---- results on the real files --------------------------------------------------------------------------------------------
def test_results_list_and_detail():
    items = R.list_results()
    assert len(items) > 50
    flow = [i for i in items if i["name"] == "final_flowv2_20_r1"][0]
    assert flow["category"] == "official" and flow["passed"] is True and flow["matches"] == 20
    assert all(flow["gates"].values())
    d = R.detail("final_flowv2_20_r1")
    assert [g["gate"] for g in d["gateRows"]] == ["goalGate", "touchGate", "scoreGate", "fallGate", "stuckGate"]
    assert all(g["ok"] for g in d["gateRows"]) and len(d["perMatch"]) == 20
    # the report's own flags are used, never recomputed
    assert d["goalGate"] is True and d["gateRows"][0]["text"] == "%.2f" % d["goalsPerMatch"]


def test_detail_rejects_bad_names():
    for bad in ("../secret", "a/b", "a b", "", "x" * 200):
        with pytest.raises(ValueError):
            R.detail(bad)
    with pytest.raises(FileNotFoundError):
        R.detail("no_such_report")


def test_last_official_and_models_and_curves():
    o = R.last_official()
    assert o["runs"] >= 3 and o["pooled"]["matches"] >= 60
    m = R.list_models()
    assert m["defaultKicker"] == DEFAULT_KICKER and m["defaultWalker"] == "motor_steer_forever_r0035"
    assert any(x["name"] == DEFAULT_KICKER and x["isDefault"] for x in m["models"])
    series = R.training_curves()
    assert [s["label"] for s in series][:2] == ["Kicker v6", "Flow v1"]
    assert series[1]["start"] == series[0]["end"]


def test_continuous_rounds_follow_the_logs_back(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ROUNDS", tmp_path)
    monkeypatch.setattr(R, "default_kicker", lambda: "motor_kick_forever_r0002")
    step = "Step %s  1 s  episodes 1  reward 2.0  length 3.0  Kick/Score 0.%d\n"
    (tmp_path / "forever_kicker_r0001.log").write_text("Initialized from D:\\a b\\results\\motor_kick_flow_v2\\checkpoint.pt\n" + step % ("1,000", 5))
    (tmp_path / "forever_kicker_r0002.log").write_text("Initialized from D:\\a b\\results\\forever_kicker_r0001\\checkpoint.pt\n" + step % ("2,000", 6))
    assert R.continuous_rounds() == ["forever_kicker_r0001", "forever_kicker_r0002"]
    last = R.training_curves()[-1]
    assert last["label"] == "Continuous, to r0002" and [p["score"] for p in last["points"]] == [.5, .6]
    assert last["end"] - last["start"] == 3000 and last["points"][1]["x"] == last["end"]
    monkeypatch.setattr(R, "default_kicker", lambda: "motor_kick_flow_v2")
    assert R.continuous_rounds() == []


def test_evaluations_draw_few_frames_and_the_cap_is_lifted(monkeypatch):
    sent = []
    monkeypatch.setattr(B, "cs", lambda code, timeout=60: sent.append(code) or "true")
    for name in ("sleep", "_wait_block", "_report", "stream_stop", "play_stop", "open_scene"):
        monkeypatch.setattr(B, name, lambda *a: "ok")
    monkeypatch.setattr(B.time, "sleep", lambda s: None)

    class Ctx:
        playing = True
        log = staticmethod(lambda t: None)
    B.run_block(Ctx(), {}, 2, "x")
    assert any("targetFrameRate=20;" in c for c in sent)
    B.end_session(Ctx(), lambda t: None)
    assert any("targetFrameRate=-1;" in c for c in sent)


def test_pool_weights_by_matches():
    a = {"matches": 10, "kicks": 100, "kicksTouched": 90, "meanKickScore": 0.5, "goals": 20, "fallsPerPlayerMinute": 0.2, "passed": True}
    b = {"matches": 30, "kicks": 100, "kicksTouched": 100, "meanKickScore": 0.7, "goals": 30, "fallsPerPlayerMinute": 0.4, "passed": False}
    p = R.pool([a, b])
    assert p["matches"] == 40 and p["blocksPassed"] == 1
    assert p["goalsPerMatch"] == pytest.approx(1.25) and p["meanKickScore"] == pytest.approx(0.6)
    assert p["fallsPerPlayerMinute"] == pytest.approx(0.35)


# ---- job manager ---------------------------------------------------------------------------------------------------------
@pytest.fixture
def jobs(monkeypatch):
    monkeypatch.setattr(S, "JOBS", S.Jobs())
    monkeypatch.setattr(B, "busy_reason", lambda: None)


def wait(job, secs=5):
    end = time.time() + secs
    while job.status in ("queued", "running") and time.time() < end:
        time.sleep(0.02)


def test_only_one_editor_job_at_a_time(jobs):
    release = threading.Event()
    first = S.start_job("match", "Live match", {}, lambda j: release.wait(5), True)
    with pytest.raises(S.ApiError) as e:
        S.start_job("evaluation", "Quick check", {}, lambda j: None, True)
    assert e.value.status == 409 and "Live match" in str(e.value)
    # python jobs run next to an editor job
    py = S.start_job("pytest", "Python tests", {}, lambda j: None, False)
    wait(py)
    assert py.status == "done"
    release.set()
    wait(first)
    assert first.status == "done"
    second = S.start_job("evaluation", "Quick check", {}, lambda j: None, True)
    wait(second)
    assert second.status == "done"


def test_foreign_editor_use_is_refused(jobs, monkeypatch):
    monkeypatch.setattr(B, "busy_reason", lambda: "An evaluation is running in the Editor (3 of 20 matches), started outside this dashboard.")
    with pytest.raises(S.ApiError) as e:
        S.start_job("match", "Live match", {}, lambda j: None, True)
    assert e.value.status == 409 and "outside this dashboard" in str(e.value)


def test_cancel_and_failure(jobs):
    def loop(j):
        while True:
            B.sleep(j, 0.1)
    job = S.start_job("match", "Live match", {}, loop, True)
    time.sleep(0.2)
    job.cancel_event.set()
    wait(job)
    assert job.status == "cancelled"
    bad = S.start_job("evaluation", "x", {}, lambda j: (_ for _ in ()).throw(B.UnityError("boom")), True)
    wait(bad)
    assert bad.status == "failed" and bad.error == "boom"


def test_block_progress_and_eta():
    j = S.Job("evaluation", "x", {})
    j.begin_blocks(40)
    j.next_block(20)
    j.block_t0 = time.time() - 100
    j.block_progress(10)
    assert j.matches_done == 10 and j.progress == pytest.approx(0.25) and j.eta == pytest.approx(30 * 10, rel=0.1)
    j.block_progress(20)
    assert j.done_before == 20
    j.next_block(20)
    j.block_progress(5)
    assert j.matches_done == 25


# ---- routes, Unity mocked ------------------------------------------------------------------------------------------------
@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(S, "JOBS", S.Jobs())
    monkeypatch.setattr(B, "busy_reason", lambda: None)
    monkeypatch.setattr(B, "run_match", lambda j, p: (j.set(live={"white": 1, "red": 0, "remaining": 100.0, "match": 1, "kicks": 2, "kicksTouched": 2, "passes": 1,
                                                                   "passesCompleted": 1, "shots": 0, "shotsOnTarget": 0, "falls": 0, "softTouches": 0,
                                                                   "timeScale": 1.0, "playing": True}), B.sleep(j, 5)))
    monkeypatch.setattr(S, "PORT", 0)
    srv = S.Server(("127.0.0.1", 0), S.Handler)
    monkeypatch.setattr(S, "PORT", srv.server_address[1])
    S.STATE["editor"] = {"state": "ready"}
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def call(port, method, path, body=None, headers=None):
    c = HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Content-Type": "application/json"} if method == "POST" else {}
    h.update(headers or {})
    c.request(method, path, json.dumps(body) if body is not None else None, h)
    r = c.getresponse()
    data = r.read()
    try:
        return r.status, json.loads(data)
    except ValueError:
        return r.status, data


def test_read_routes(server):
    st, d = call(server, "GET", "/api/status")
    assert st == 200 and d["editor"]["state"] == "ready" and d["defaultKicker"] == DEFAULT_KICKER
    st, d = call(server, "GET", "/api/results?category=official")
    assert st == 200 and d["total"] >= 3 and all(i["category"] == "official" for i in d["items"])
    assert call(server, "GET", "/api/results/final_flowv2_20_r1")[0] == 200
    assert call(server, "GET", "/api/results/..%2Fserver")[0] in (400, 404)
    assert call(server, "GET", "/api/models")[1]["models"]
    assert call(server, "GET", "/api/training")[1]["series"]
    st, html = call(server, "GET", "/")
    assert st == 200 and b"Arena" in html
    assert call(server, "GET", "/../server.py")[0] in (403, 404)
    assert call(server, "GET", "/api/nope")[0] == 404


def test_story_page_data(server):
    """"How it learned": its files are served, and its numbers are the ones in the records."""
    for f in ("story.js", "story.css"):
        assert call(server, "GET", "/" + f)[0] == 200
    j, m, q = (call(server, "GET", f"/{f}.json")[1] for f in ("journey", "motion", "dqn"))
    assert j["totals"]["steps"] >= sum(s["steps"] for s in j["stages"].values()) > 0
    assert set(j["stages"]) == {"walk", "steer", "kick", "match", "flow", "continuous"}
    assert j["official"]["now"]["blocksPassed"] == j["official"]["now"]["blocks"] == 3
    assert [(x["in"], x["out"]) for x in q["layers"]] == [(33, 128), (128, 128), (128, 6)]
    assert all(len(x["w"]) == x["in"] * x["out"] and len(x["b"]) == x["out"] for x in q["layers"])
    script = (S.STATIC / "story.js").read_text(encoding="utf-8")
    for name, clip in m["clips"].items():
        size = 3 * len(m["parts"]) + (3 if clip["kind"] == "kick" else 0)
        assert clip["episodes"] and all(len(f) == size for e in clip["episodes"] for f in e["frames"]), name
        assert f'"{name}"' in script, name


def test_label_route(server):
    assert call(server, "GET", "/api/label?base=dash_zzz_unused")[1]["label"] == "dash_zzz_unused"
    assert call(server, "GET", "/api/label?base=final_flowv2_20_r1")[1]["label"].startswith("final_flowv2_20_r1_")
    assert call(server, "GET", "/api/label?base=Bad%20Label")[0] == 400


def test_post_rules(server):
    assert call(server, "POST", "/api/match/start", {"kicker": "nope"})[0] == 400
    assert call(server, "POST", "/api/eval/start", {"preset": "quick", "label": "BAD"})[0] == 400
    assert call(server, "GET", "/api/match/start")[0] == 404
    st, _ = call(server, "POST", "/api/match/start", {}, {"Content-Type": "text/plain"})
    assert st == 415
    assert call(server, "POST", "/api/match/start", {}, {"Origin": "http://evil.example"})[0] == 403
    assert call(server, "GET", "/api/status", None, {"Host": "evil.example"})[0] == 403


def test_match_start_stop_and_conflict(server):
    st, d = call(server, "POST", "/api/match/start", {"scale": 2})
    assert st == 200
    jid = d["job"]
    time.sleep(0.3)
    st, snap = call(server, "GET", "/api/jobs/" + jid)
    assert snap["status"] == "running" and snap["live"]["white"] == 1 and snap["params"]["scale"] == 2
    assert call(server, "POST", "/api/match/start", {})[0] == 409            # editor busy
    assert call(server, "POST", "/api/eval/start", {"preset": "quick", "label": "zzz_unused_label"})[0] == 409
    assert call(server, "GET", "/api/status")[1]["activeJob"]["id"] == jid
    assert call(server, "POST", "/api/match/stop")[0] == 200
    end = time.time() + 5
    while time.time() < end and call(server, "GET", "/api/jobs/" + jid)[1]["status"] == "running":
        time.sleep(0.1)
    assert call(server, "GET", "/api/jobs/" + jid)[1]["status"] == "cancelled"
    assert call(server, "POST", "/api/match/stop")[0] == 409


def test_sse_stream_ends_with_the_job(server, monkeypatch):
    monkeypatch.setattr(B, "run_match", lambda j, p: j.log("hello from the job"))
    jid = call(server, "POST", "/api/match/start", {})[1]["job"]
    c = HTTPConnection("127.0.0.1", server, timeout=10)
    c.request("GET", "/api/jobs/%s/events" % jid)
    body = c.getresponse().read().decode()
    assert "event: log" in body and "hello from the job" in body and "event: end" in body


# ---- the C# the bridge sends ---------------------------------------------------------------------------------------------
def test_flags_code_resets_statics_first_then_applies_choices(monkeypatch):
    sent = []
    monkeypatch.setattr(B, "cs", lambda code, timeout=60: sent.append(code) or "ok")
    B.set_flags(False, False)
    B.set_flags(True, True)
    off, on = sent
    assert off.index("TouchWalkInMax=2.2f") < off.index("FlowOut=false")       # a flow-off choice must survive the reset
    assert "TouchKicks=false" in off and "touchApproach=false" in off
    assert "TouchWalkInFacing=55f" in on and "TouchKicks=true" in on and "touchApproach=true" in on and on.index("TouchKicks=false") < on.index("TouchKicks=true")


def test_stadium_look_is_set_after_play_and_reset_on_stop(monkeypatch):
    sent = []
    monkeypatch.setattr(B, "cs", lambda code, timeout=60: sent.append(code) or "ok")
    B.set_stadium(False)
    B.set_stadium(True)
    B.reset_statics()
    off, on, reset = sent
    assert "FootballArena.Visual.StadiumLook.Enabled=false" in off
    assert "FootballArena.Visual.StadiumLook.Enabled=true" in on
    assert "FootballArena.Visual.StadiumLook.Enabled=true" in reset           # domain reload is off: a session that turned it off must not leave it off
    flags = []
    monkeypatch.setattr(B, "cs", lambda code, timeout=60: flags.append(code) or "ok")
    B.set_flags(True, False)
    assert "StadiumLook.Enabled=true" in flags[0]                              # set_flags resets it first; set_stadium then applies the choice


def test_stadium_choice_is_validated_and_defaults_to_on():
    assert S.common_params({})["stadium"] is True
    assert S.common_params({"stadium": False})["stadium"] is False
    with pytest.raises(S.ApiError):
        S.common_params({"stadium": "no"})
    assert S.validate_eval({"preset": "quick", "label": "unit_test_unused_label"})["stadium"] is True              # evaluations keep the look on unless asked: results do not depend on it


def test_swap_rejects_unknown_model(monkeypatch):
    monkeypatch.setattr(B, "cs", lambda *a, **k: pytest.fail("must not reach Unity"))
    with pytest.raises(B.UnityError):
        B.swap_kicker('x"; System.IO.File.Delete("a"); "')


# ---- live speed and the video stream -----------------------------------------------------------------------------------------
def _playing_match(monkeypatch, scale):
    """A match job that reports itself as playing at `scale`, as run_match does once the Editor is in Play mode."""
    monkeypatch.setattr(B, "run_match", lambda j, p: (j.set(scale=scale), B.sleep(j, 5)))


def test_scale_route_changes_speed_only_while_playing(server, monkeypatch):
    seen = []
    monkeypatch.setattr(B, "set_timescale", lambda s: seen.append(s))
    assert call(server, "POST", "/api/match/scale", {"scale": 2})[0] == 409          # nothing is running
    _playing_match(monkeypatch, 1)
    jid = call(server, "POST", "/api/match/start", {})[1]["job"]
    time.sleep(0.3)
    for bad in ({"scale": 3}, {"scale": "4"}, {"scale": True}, {"scale": 0}, {}):
        assert call(server, "POST", "/api/match/scale", bad)[0] == 400
    assert seen == []                                                                 # bad values never reach Unity
    st, d = call(server, "POST", "/api/match/scale", {"scale": 4})
    assert st == 200 and d["scale"] == 4 and seen == [4]
    snap = call(server, "GET", "/api/jobs/" + jid)[1]
    assert snap["scale"] == 4 and any("4x" in l["text"] for l in snap["log"])
    assert call(server, "GET", "/api/status")[1]["activeJob"]["scale"] == 4
    call(server, "POST", "/api/match/stop")
    end = time.time() + 5
    while time.time() < end and call(server, "GET", "/api/jobs/" + jid)[1]["status"] == "running":
        time.sleep(0.1)
    assert call(server, "POST", "/api/match/scale", {"scale": 2})[0] == 409          # the match is over
    assert seen == [4]


def test_scale_route_refused_before_the_match_is_playing(server, monkeypatch):
    monkeypatch.setattr(B, "set_timescale", lambda s: pytest.fail("must not reach Unity"))
    _playing_match(monkeypatch, None)                                                 # still starting up: no scale yet
    call(server, "POST", "/api/match/start", {})
    time.sleep(0.3)
    assert call(server, "POST", "/api/match/scale", {"scale": 2})[0] == 409
    call(server, "POST", "/api/match/stop")


def test_scale_route_reports_unity_failure(server, monkeypatch):
    def boom(s):
        raise B.UnityError("editor gone")
    monkeypatch.setattr(B, "set_timescale", boom)
    _playing_match(monkeypatch, 1)
    jid = call(server, "POST", "/api/match/start", {})[1]["job"]
    time.sleep(0.3)
    st, d = call(server, "POST", "/api/match/scale", {"scale": 2})
    assert st == 502 and "editor gone" in d["error"]
    assert call(server, "GET", "/api/jobs/" + jid)[1]["scale"] == 1                  # the state keeps the real speed
    call(server, "POST", "/api/match/stop")


def test_match_video_size_is_validated():
    assert S.validate_match({})["res"] == "720p" and S.validate_match({"res": "540p"})["res"] == "540p"
    for bad in ("1080p", 720, None, "720p; evil"):
        with pytest.raises(S.ApiError):
            S.validate_match({"res": bad})


def test_stream_code_uses_fixed_numbers(monkeypatch):
    sent = []
    monkeypatch.setattr(B, "cs", lambda code, timeout=60: sent.append(code) or "started http://127.0.0.1:8766/stream")
    B.stream_start("720p")
    B.stream_start("540p")
    assert sent[0] == "FootballArena.Dashboard.LiveStream.AllowDashboardPort(8765); FootballArena.Dashboard.LiveStream.Start(8766, 1280, 720, 75, 75)"
    assert sent[1] == "FootballArena.Dashboard.LiveStream.AllowDashboardPort(8765); FootballArena.Dashboard.LiveStream.Start(8766, 960, 540, 75, 75)"
    with pytest.raises(KeyError):
        B.stream_start("4k")
    monkeypatch.setattr(B, "cs", lambda code, timeout=60: "error: port in use")
    with pytest.raises(B.UnityError):
        B.stream_start("720p")


def test_end_session_stops_the_stream_before_play(monkeypatch):
    order = []
    monkeypatch.setattr(B, "is_playing", lambda: True)
    monkeypatch.setattr(B, "stream_stop", lambda: order.append("stream"))
    monkeypatch.setattr(B, "cs", lambda code, timeout=60: order.append("cs") or "1")
    monkeypatch.setattr(B, "play_stop", lambda: order.append("play_stop"))
    monkeypatch.setattr(B, "open_scene", lambda: order.append("scene") or "HumanoidMatch")
    monkeypatch.setattr(B.time, "sleep", lambda s: None)

    class Ctx:
        playing = True
    ctx = Ctx()
    B.end_session(ctx, lambda t: None)
    assert order[:2] == ["stream", "cs"] and "play_stop" in order and order.index("stream") < order.index("play_stop") and ctx.playing is False


def test_the_final_score_stays_after_full_time(monkeypatch):
    playing = {"white": 1, "red": 2, "remaining": 0.4, "playing": True}
    stats = iter([playing, {"white": 0, "red": 0, "remaining": 0.0, "playing": False}])
    monkeypatch.setattr(B, "match_stats", lambda: next(stats))
    for name in ("start_session", "set_timescale", "stream_start", "sleep", "end_session"):
        monkeypatch.setattr(B, name, lambda *a: "ok")
    monkeypatch.setattr(B, "stream_stats", lambda: {})

    class Ctx:
        playing, state, lines = False, {}, []
        cancelled = staticmethod(lambda: False)
        log = lambda self, t: self.lines.append(t)
        set = lambda self, **k: self.state.update(k)
    ctx = Ctx()
    B.run_match(ctx, {"scale": 1})
    assert ctx.state["live"] == playing and "Full time: White 1, Red 2." in ctx.lines
