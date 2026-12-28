"""AI Football Arena control dashboard: a local web server (stdlib only) on 127.0.0.1:8765.

Every action is a fixed endpoint with validated parameters. There is no endpoint that runs a shell command or C# from request text.
Start it with run_dashboard.bat (or `.venv/Scripts/python.exe dashboard/server.py`) and open http://127.0.0.1:8765
"""
import json, mimetypes, os, re, subprocess, sys, threading, time, traceback, webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import results as R
import unity_bridge as B

HOST, PORT = "127.0.0.1", 8765
HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
ROOT = R.ROOT
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
PY = str(VENV_PY) if VENV_PY.is_file() else sys.executable
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
DOCS = {"motor_skills": ("Motor skills", ROOT / "docs" / "MOTOR_SKILLS.md"), "readme": ("Project README", ROOT / "README.md")}
NOTEBOOK = ROOT / "main_python_project" / "AI_Football_Arena_Walkthrough.ipynb"
PYTEST_TARGETS = {"project": ["tests"], "dashboard": ["dashboard/tests"]}
NOTEBOOK_PORT = 8899
QUICK_MATCHES = (2, 6, 10)


def _finite(x):
    """JSON has no NaN/Infinity: the Unity reports can hold them."""
    if isinstance(x, float):
        return x if x == x and x not in (float("inf"), float("-inf")) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


# ---- jobs -----------------------------------------------------------------------------------------------------------------
class Job:
    """A background task. Also the `ctx` the Unity routines report to."""
    EDITOR_KINDS = {"open", "match", "evaluation", "unity_tests"}

    def __init__(self, kind, title, params):
        self.id = "%s-%d" % (kind, int(time.time() * 1000) % 10 ** 9)
        self.kind, self.title, self.params = kind, title, params
        self.status, self.message, self.error = "queued", "", None
        self.progress, self.eta = None, None
        self.result, self.live, self.frame_at = {}, {}, None
        self.playing = False
        self.scale = None        # the live match's time scale once it is playing (None before and after)
        self.stream = None       # {"ok", "url", "res", "stats"} of the live video
        self.started, self.ended = time.time(), None
        self.cancel_event = threading.Event()
        self.proc = None
        self._lines = deque(maxlen=1500)
        self._seq = 0
        self.cond = threading.Condition()
        self.total_matches = self.done_before = self.block_n = self.matches_done = 0
        self.block_t0 = None

    # -- ctx interface used by unity_bridge
    @property
    def launched_pid(self):
        return STATE["launched_pid"]

    @launched_pid.setter
    def launched_pid(self, v):
        STATE["launched_pid"] = v

    def cancelled(self):
        return self.cancel_event.is_set()

    def log(self, text):
        with self.cond:
            for line in str(text).splitlines() or [""]:
                self._seq += 1
                self._lines.append((self._seq, time.strftime("%H:%M:%S"), line.rstrip()[:600]))
            self.cond.notify_all()

    def set(self, **kw):
        with self.cond:
            for k, v in kw.items():
                setattr(self, k, v)
            self.cond.notify_all()

    def begin_blocks(self, total):
        self.set(total_matches=total, done_before=0, matches_done=0, progress=0.0)

    def next_block(self, n):
        self.set(block_n=n, block_t0=time.time())

    def block_progress(self, done):
        done_all = self.done_before + done
        rate = (time.time() - self.block_t0) / done if done and self.block_t0 else B.SECONDS_PER_MATCH
        remaining = max(0, self.total_matches - done_all)
        self.set(matches_done=done_all, progress=done_all / self.total_matches if self.total_matches else None, eta=remaining * rate)
        if done >= self.block_n:
            self.set(done_before=self.done_before + self.block_n)

    def set_reports(self, names, p):
        res = {"reports": list(names), "preset": p["preset"]}
        if p["preset"] == "ab":
            arms = {"a": [], "b": []}
            for n in names:
                arm = re.search(r"_([ab])_\d+$", n)
                s = R._summary(R.REPORTS / (n + "_eval.json"))
                if arm and s:
                    arms[arm[1]].append(s)
            res["arms"] = {k: R.pool(v) for k, v in arms.items() if v}
            res["kickers"] = {"a": p["kicker"], "b": p["kickerB"]}
        self.set(result=res)

    # -- serialisation
    def snapshot(self):
        end = self.ended or time.time()
        return {"id": self.id, "kind": self.kind, "title": self.title, "params": self.params, "status": self.status,
                "message": self.message, "error": self.error, "progress": self.progress, "eta": self.eta,
                "result": self.result, "live": self.live, "frameAt": self.frame_at, "elapsed": round(end - self.started, 1),
                "matchesDone": self.matches_done, "totalMatches": self.total_matches, "playing": self.playing,
                "scale": self.scale, "stream": self.stream}


class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs = {}
        self.order = []

    def active(self, editor=None):
        with self.lock:
            return [j for j in self.jobs.values() if j.status in ("queued", "running")
                    and (editor is None or (j.kind in Job.EDITOR_KINDS) == editor)]

    def add(self, job):
        with self.lock:
            self.jobs[job.id] = job
            self.order.append(job.id)
            for old in self.order[:-30]:
                if self.jobs[old].status not in ("queued", "running"):
                    self.jobs.pop(old, None)
            self.order = [i for i in self.order if i in self.jobs]

    def get(self, jid):
        return self.jobs.get(jid)

    def recent(self):
        with self.lock:
            return [self.jobs[i].snapshot() for i in reversed(self.order) if i in self.jobs]


JOBS = Jobs()
STATE = {"launched_pid": None, "editor": {"state": "closed"}, "editor_at": 0.0}
START_LOCK = threading.Lock()


def run_job(job, fn):
    def target():
        job.set(status="running")
        try:
            fn(job)
            job.set(status="cancelled" if job.cancelled() else "done")
        except B.Cancelled:
            job.set(status="cancelled")
        except (B.UnityError, ApiError) as e:
            job.set(status="failed", error=str(e))
            job.log("ERROR: " + str(e))
        except Exception as e:  # noqa
            job.set(status="failed", error="%s: %s" % (type(e).__name__, e))
            job.log(traceback.format_exc()[-900:])
        finally:
            job.set(ended=time.time(), eta=None, live=job.live)
            if job.status == "done" and job.progress is not None:
                job.set(progress=1.0)
            job.log("Job %s." % job.status)
    threading.Thread(target=target, daemon=True, name=job.id).start()


def start_job(kind, title, params, fn, editor):
    with START_LOCK:
        if editor:
            act = JOBS.active(editor=True)
            if act:
                raise ApiError("The Editor is busy with \"%s\". Stop or wait for it first." % act[0].title, 409)
            reason = B.busy_reason()
            if reason:
                raise ApiError(reason, 409)
        job = Job(kind, title, params)
        JOBS.add(job)
        run_job(job, fn)
        return job


# ---- validation -----------------------------------------------------------------------------------------------------------
def _bool(body, key, default):
    v = body.get(key, default)
    if not isinstance(v, bool):
        raise ApiError("%s must be true or false" % key)
    return v


def _kicker(body, key, default):
    name = body.get(key, default)
    if not R.model_exists(name) or R.model_role(name) != "kick":
        raise ApiError("Unknown kicker model. Pick one from the list.")
    return name


def _label(body, default):
    label = body.get("label", default)
    if not isinstance(label, str) or not R.LABEL_RE.match(label):
        raise ApiError("The label can use a-z, 0-9 and _ only, up to 40 characters.")
    return label


def _free(names):
    for n in names:
        if (R.REPORTS / (n + "_eval.json")).exists():
            raise ApiError("A report named \"%s\" already exists. Pick another label." % n, 409)


def common_params(body):
    return {"flow": _bool(body, "flow", True), "touch": _bool(body, "touch", False), "smooth": _bool(body, "smooth", False),
            "stadium": _bool(body, "stadium", True)}


def validate_match(body):
    p = common_params(dict({"smooth": True}, **body))         # the best tested setup has Smooth play on; evaluations keep it off, as in the official runs
    p["kicker"] = _kicker(body, "kicker", R.default_kicker())
    scale = body.get("scale", 1)
    if scale not in B.SCALES or isinstance(scale, bool):
        raise ApiError("Time scale must be 1, 2 or 4.")
    p["scale"] = scale
    res = body.get("res", "720p")
    if res not in B.STREAM_SIZES:
        raise ApiError("Video size must be %s." % " or ".join(B.STREAM_SIZES))
    p["res"] = res
    return p


def validate_scale(body):
    scale = body.get("scale")
    if isinstance(scale, bool) or scale not in B.SCALES:
        raise ApiError("Time scale must be 1, 2 or 4.")
    return scale


def validate_eval(body):
    preset = body.get("preset")
    if preset not in ("quick", "official", "ab"):
        raise ApiError("preset must be quick, official or ab")
    p = common_params(body)
    p["preset"] = preset
    p["kicker"] = _kicker(body, "kicker", R.default_kicker())
    p["label"] = _label(body, {"quick": "dash_quick_check", "official": "dash_official_20", "ab": "dash_ab"}[preset])
    p["scale"] = B.EVAL_SCALE
    if preset == "quick":
        n = body.get("matches", 6)
        if n not in QUICK_MATCHES or isinstance(n, bool):
            raise ApiError("matches must be one of %s" % ", ".join(map(str, QUICK_MATCHES)))
        p["matches"] = n
        _free([p["label"]])
    elif preset == "official":
        _free(["%s_r%d" % (p["label"], r) for r in (1, 2, 3)])
    else:
        p["kickerB"] = _kicker(body, "kickerB", None)
        blocks = body.get("blocks", 2)
        if not isinstance(blocks, int) or isinstance(blocks, bool) or not 1 <= blocks <= 6:
            raise ApiError("blocks must be a whole number from 1 to 6")
        if p["kickerB"] == p["kicker"]:
            raise ApiError("Pick two different kicker models for an A/B run.")
        p["blocks"] = blocks
        _free(["%s_%s_%d" % (p["label"], a, b) for a in "ab" for b in range(1, blocks + 1)])
    return p


def kill_tree(proc):
    """The venv's python.exe is a launcher that starts the real interpreter: stop the whole tree."""
    if proc and proc.poll() is None:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, creationflags=NO_WINDOW)


# ---- python jobs ----------------------------------------------------------------------------------------------------------
def _stream(job, argv, cwd, env_extra=None):
    env = dict(os.environ, PYTHONUNBUFFERED="1", **(env_extra or {}))
    job.proc = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                                env=env, creationflags=NO_WINDOW)
    for line in job.proc.stdout:
        job.log(line)
        yield line
    job.proc.wait()


def run_pytest(job):
    target = PYTEST_TARGETS[job.params["target"]]
    job.log("$ python -m pytest %s -v" % " ".join(target))
    last = ""
    for line in _stream(job, [PY, "-m", "pytest", *target, "-v", "--no-header", "-p", "no:cacheprovider"], ROOT):
        if line.strip():
            last = line.strip()
        pc = re.search(r"\[\s*(\d+)%\]", line)
        job.set(message=line.strip()[:120] or job.message, **({"progress": int(pc[1]) / 100} if pc else {}))
    m = re.search(r"(?:(\d+) failed)?[, ]*(\d+) passed", last)
    failed = re.search(r"(\d+) failed", last)
    job.set(result={"summary": last, "passed": int(m[2]) if m else 0, "failed": int(failed[1]) if failed else 0})
    if job.cancelled():
        return
    if job.proc.returncode:
        raise B.UnityError("pytest exited with %s: %s" % (job.proc.returncode, last))


def run_notebook(job):
    argv = [PY, "-m", "jupyter", "notebook", "--no-browser", "--port=%d" % NOTEBOOK_PORT, "--ServerApp.port_retries=0",
            "--notebook-dir=" + str(NOTEBOOK.parent)]
    job.log("Starting Jupyter on 127.0.0.1:%d" % NOTEBOOK_PORT)
    job.set(message="Starting")
    for line in _stream(job, argv, ROOT):
        m = re.search(r"(http://(?:localhost|127\.0\.0\.1):%d/\S*token=\w+)" % NOTEBOOK_PORT, line)
        if m and "url" not in job.result:
            base, token = m[1].split("?token=")
            job.set(message="Running", result={"url": "http://127.0.0.1:%d/notebooks/%s?token=%s" % (NOTEBOOK_PORT, NOTEBOOK.name, token)})
        if job.cancelled():
            break
    if not job.cancelled() and job.proc.returncode:
        raise B.UnityError("Jupyter stopped (exit %s). Is port %d in use?" % (job.proc.returncode, NOTEBOOK_PORT))


def run_open(job):
    st = B.editor_state(STATE["launched_pid"])["state"]
    if st == "closed":
        B.say(job, "Opening Unity (this takes a minute or two)")
        job.launched_pid = B.open_editor()
    B.wait_ready(job, lambda t: B.say(job, t))
    B.say(job, "Editor ready")


# ---- status ---------------------------------------------------------------------------------------------------------------
def poll_editor():
    while True:
        try:
            if not JOBS.active(editor=True):
                st = B.editor_state(STATE["launched_pid"])
                if st["state"] == "playing":
                    st["outside"] = B.busy_reason()
                STATE["editor"], STATE["editor_at"] = st, time.time()
        except Exception:  # noqa
            STATE["editor"] = {"state": "closed", "error": True}
        time.sleep(3)


def status_payload():
    act = JOBS.active(editor=True)
    editor = dict(STATE["editor"])
    if act:
        editor = {"state": "playing" if act[0].playing else "working", "job": act[0].id}
    py = [j.snapshot() for j in JOBS.active(editor=False)]
    return {"editor": editor, "activeJob": act[0].snapshot() if act else None, "pythonJobs": py,
            "jobs": JOBS.recent()[:12], "defaultKicker": R.default_kicker(), "defaultWalker": R.default_walker(),
            "lastOfficial": R.last_official(), "now": time.time()}


def free_label(base):
    if not R.LABEL_RE.match(base or ""):
        raise ApiError("bad label")
    n, cand = 1, base
    while any(R.REPORTS.glob(cand + "_*eval.json")) or (R.REPORTS / (cand + "_eval.json")).exists():
        n += 1
        cand = "%s_%d" % (base[:36], n)
    return cand


# ---- http -----------------------------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ArenaDashboard"

    def log_message(self, fmt, *args):
        pass

    # helpers
    def _send(self, status, body, ctype="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(_finite(body), allow_nan=False, default=str).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _host_ok(self):
        return self.headers.get("Host", "") in ("%s:%d" % (HOST, PORT), "localhost:%d" % PORT)

    def _origin_ok(self):
        o = self.headers.get("Origin")
        return o is None or o in ("http://%s:%d" % (HOST, PORT), "http://localhost:%d" % PORT)

    def _body(self):
        if "application/json" not in self.headers.get("Content-Type", ""):
            raise ApiError("Content-Type must be application/json", 415)
        n = int(self.headers.get("Content-Length") or 0)
        if n > 8192:
            raise ApiError("Request too large", 413)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            raise ApiError("Invalid JSON")
        if not isinstance(body, dict):
            raise ApiError("Expected a JSON object")
        return body

    def _dispatch(self, method):
        try:
            if not self._host_ok() or not self._origin_ok():
                return self._send(403, {"error": "Forbidden"})
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path.startswith("/api/"):
                if method == "POST":
                    body = self._body()
                    out = self.post(url.path, body)
                else:
                    out = self.get(url.path, q)
                if out is not None:
                    self._send(200, out)
            elif method == "GET":
                self.static(url.path)
            else:
                self._send(405, {"error": "Method not allowed"})
        except ApiError as e:
            self._send(e.status, {"error": str(e)})
        except FileNotFoundError:
            self._send(404, {"error": "Not found"})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa
            self._send(500, {"error": "%s: %s" % (type(e).__name__, e)})

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    # static
    def static(self, path):
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        f = (STATIC / rel).resolve()
        if STATIC.resolve() not in f.parents or not f.is_file():
            raise FileNotFoundError(rel)
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if f.suffix == ".js":
            ctype = "text/javascript"
        self._send(200, f.read_bytes(), ctype + ("; charset=utf-8" if ctype.startswith(("text/", "application/json")) else ""))

    # GET routes
    def get(self, path, q):
        if path == "/api/status":
            return status_payload()
        if path == "/api/results":
            items = R.list_results()
            cat = q.get("category")
            if cat in ("official", "ab", "diag", "other"):
                items = [i for i in items if i["category"] == cat]
            return {"items": items, "total": len(items)}
        if path.startswith("/api/results/"):
            try:
                return R.detail(path.rsplit("/", 1)[1])
            except ValueError as e:
                raise ApiError(str(e))
        if path == "/api/models":
            return R.list_models()
        if path == "/api/training":
            return {"series": R.training_curves()}
        if path == "/api/label":
            return {"label": free_label(q.get("base", ""))}
        if path == "/api/docs":
            return {"docs": [{"key": k, "title": v[0]} for k, v in DOCS.items()]}
        if path.startswith("/api/docs/"):
            key = path.rsplit("/", 1)[1]
            if key not in DOCS:
                raise FileNotFoundError(key)
            return {"key": key, "title": DOCS[key][0], "text": DOCS[key][1].read_text(encoding="utf-8", errors="replace")}
        if path == "/api/match/frame.png":
            f = B.CACHE / "frame.png"
            if not f.is_file():
                raise FileNotFoundError("frame")
            return self._send(200, f.read_bytes(), "image/png")
        if path == "/api/jobs":
            return {"jobs": JOBS.recent()}
        m = re.fullmatch(r"/api/jobs/([a-z_]+-\d+)(/events)?", path)
        if m:
            job = JOBS.get(m[1])
            if not job:
                raise FileNotFoundError(m[1])
            if m[2]:
                return self.events(job, int(q.get("from", 0) or 0))
            return dict(job.snapshot(), log=[{"n": n, "t": t, "text": x} for n, t, x in list(job._lines)])
        raise FileNotFoundError(path)

    def events(self, job, since):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        sent_state = None
        try:
            while True:
                with job.cond:
                    new = [(n, t, x) for n, t, x in job._lines if n > since]
                    state = json.dumps(_finite(job.snapshot()), default=str, allow_nan=False)
                    if not new and state == sent_state:
                        if job.status not in ("queued", "running"):
                            break
                        job.cond.wait(timeout=10)
                        continue
                for n, t, x in new:
                    since = n
                    self.wfile.write(("event: log\ndata: %s\n\n" % json.dumps({"n": n, "t": t, "text": x})).encode())
                if state != sent_state:
                    self.wfile.write(("event: state\ndata: %s\n\n" % state).encode())
                    sent_state = state
                self.wfile.flush()
                time.sleep(0.4)
            self.wfile.write(b"event: end\ndata: {}\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    # POST routes
    def post(self, path, body):
        if path == "/api/editor/open":
            job = start_job("open", "Open Unity", {}, run_open, True)
            return {"job": job.id}
        if path == "/api/match/start":
            p = validate_match(body)
            job = start_job("match", "Live match", p, lambda j: B.run_match(j, p), True)
            return {"job": job.id}
        if path == "/api/match/stop":
            act = [j for j in JOBS.active(editor=True) if j.kind == "match"]
            if not act:
                raise ApiError("No match is running.", 409)
            act[0].cancel_event.set()
            return {"job": act[0].id}
        if path == "/api/match/scale":
            scale = validate_scale(body)
            act = [j for j in JOBS.active(editor=True) if j.kind == "match" and j.status == "running" and j.scale is not None and not j.cancelled()]
            if not act:
                raise ApiError("The speed can only change while a live match is playing.", 409)
            job = act[0]
            try:
                B.set_timescale(scale)
            except B.UnityError as e:
                raise ApiError("Could not change the speed: %s" % e, 502)
            job.set(scale=scale)
            job.log("Speed changed to %dx." % scale)
            return {"job": job.id, "scale": scale}
        if path == "/api/eval/start":
            p = validate_eval(body)
            title = {"quick": "Quick check", "official": "Official 3x20", "ab": "A/B run"}[p["preset"]]
            job = start_job("evaluation", title, p, lambda j: B.run_evaluation(j, p), True)
            return {"job": job.id}
        if path == "/api/tests/unity":
            job = start_job("unity_tests", "Unity tests", {}, B.run_unity_tests, True)
            return {"job": job.id}
        if path == "/api/tests/python":
            target = body.get("target", "project")
            if target not in PYTEST_TARGETS:
                raise ApiError("target must be project or dashboard")
            if any(j.kind == "pytest" for j in JOBS.active(editor=False)):
                raise ApiError("Python tests are already running.", 409)
            job = start_job("pytest", "Python tests", {"target": target}, run_pytest, False)
            return {"job": job.id}
        if path == "/api/notebook/start":
            if any(j.kind == "notebook" for j in JOBS.active(editor=False)):
                raise ApiError("The notebook server is already running.", 409)
            job = start_job("notebook", "Notebook server", {}, run_notebook, False)
            return {"job": job.id}
        m = re.fullmatch(r"/api/jobs/([a-z_]+-\d+)/cancel", path)
        if m:
            job = JOBS.get(m[1])
            if not job:
                raise FileNotFoundError(m[1])
            job.cancel_event.set()
            kill_tree(job.proc)
            return {"job": job.id, "cancelling": True}
        raise FileNotFoundError(path)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False


def shutdown_jobs():
    for j in JOBS.active():
        j.cancel_event.set()
        kill_tree(j.proc)


def main():
    global PORT
    if "--port" in sys.argv:    # a second copy for testing; the Unity stream is told which origin to allow
        PORT = int(sys.argv[sys.argv.index("--port") + 1])
        B.DASHBOARD_PORT = PORT
    try:
        srv = Server((HOST, PORT), Handler)
    except OSError:
        print("Port %d is already in use: the dashboard may already be running at http://%s:%d" % (PORT, HOST, PORT))
        if "--open" in sys.argv:
            webbrowser.open("http://%s:%d" % (HOST, PORT))
        return 1
    try:
        STATE["editor"] = B.editor_state(STATE["launched_pid"])
    except Exception:  # noqa
        pass
    threading.Thread(target=poll_editor, daemon=True).start()
    print("AI Football Arena dashboard: http://%s:%d  (Ctrl+C to stop)" % (HOST, PORT), flush=True)
    if "--open" in sys.argv:
        webbrowser.open("http://%s:%d" % (HOST, PORT))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutdown_jobs()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
