"use strict";
/* Arena control room front end: plain JS, no dependencies, works offline. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const f1 = x => (x == null ? "n/a" : Number(x).toFixed(1));
const f2 = x => (x == null ? "n/a" : Number(x).toFixed(2));
const f3 = x => (x == null ? "n/a" : Number(x).toFixed(3));
const pct = x => (x == null ? "n/a" : (x * 100).toFixed(1) + "%");
const clock = s => { s = Math.max(0, Math.round(s)); return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0"); };
const mins = s => (s < 90 ? Math.round(s) + " s" : s < 5400 ? Math.round(s / 60) + " min" : (s / 3600).toFixed(1) + " h");
const when = iso => { const d = new Date(iso); return isNaN(d) ? "" : d.toLocaleDateString(undefined, { day: "numeric", month: "short" }) + " " + d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" }); };
const store = { get: (k, d) => { try { return JSON.parse(localStorage.getItem("arena." + k)) ?? d; } catch { return d; } }, set: (k, v) => localStorage.setItem("arena." + k, JSON.stringify(v)) };

async function api(path, opts) {
  const r = await fetch(path, opts);
  let data = null;
  try { data = await r.json(); } catch { /* not json */ }
  if (!r.ok) throw new Error((data && data.error) || r.statusText || "Request failed");
  return data;
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });

function toast(msg, err) {
  const t = document.createElement("div");
  t.className = "toast" + (err ? " err" : "");
  t.textContent = msg;
  $("#toasts").append(t);
  setTimeout(() => t.remove(), err ? 8000 : 4200);
}
async function act(fn, btn) {
  if (btn) btn.disabled = true;
  try { return await fn(); } catch (e) { toast(e.message, true); } finally { if (btn) btn.disabled = false; }
}

/* ---------- job following (server-sent events) ---------- */
function follow(id, h) {
  const es = new EventSource("/api/jobs/" + id + "/events");
  es.addEventListener("log", e => h.log && h.log(JSON.parse(e.data)));
  es.addEventListener("state", e => h.state && h.state(JSON.parse(e.data)));
  es.addEventListener("end", () => { es.close(); h.end && h.end(); });
  es.onerror = () => { if (es.readyState === EventSource.CLOSED) h.end && h.end(); };
  return () => es.close();
}
function logView(el) {
  return {
    add(l) {
      const stick = el.scrollTop + el.clientHeight >= el.scrollHeight - 24;
      const d = document.createElement("div");
      d.innerHTML = `<span class="ts">${esc(l.t)}</span>${/^ERROR|Traceback/.test(l.text) ? `<span class="err">${esc(l.text)}</span>` : esc(l.text)}`;
      el.append(d);
      while (el.childElementCount > 600) el.firstChild.remove();
      if (stick) el.scrollTop = el.scrollHeight;
    },
    clear() { el.textContent = ""; },
  };
}

/* ---------- shared state ---------- */
const S = { status: null, models: null, page: null, view: null };
const kickers = () => (S.models ? S.models.models.filter(m => m.role === "kick") : []);
async function loadModels() { if (!S.models) S.models = await api("/api/models"); return S.models; }

const STATE_TEXT = {
  closed: ["Unity is closed", "Open it to play or evaluate"],
  opening: ["Unity is starting", "This takes a minute or two"],
  compiling: ["Unity is compiling", "Scripts are reloading"],
  ready: ["Unity is ready", "Editor is idle"],
  playing: ["Play mode", ""],
  working: ["Unity is busy", ""],
};
function editorText(st) {
  const e = st.editor, job = st.activeJob;
  let [t, sub] = STATE_TEXT[e.state] || ["Unity", ""];
  if (job) { t = job.kind === "match" && e.state === "playing" ? "Match playing" : job.title + " running"; sub = job.message || ""; }
  else if (e.state === "playing") { t = "Play mode (outside)"; sub = "Not started here"; }
  return [t, sub];
}
function paintLamp(st) {
  const [t, sub] = editorText(st);
  const l = $("#lamp");
  l.dataset.state = st.editor.state;
  $("#lampText").textContent = t;
  $("#lampSub").textContent = sub;
}

/* ---------- reusable pieces ---------- */
const chip = (text, kind) => `<span class="chip ${kind || ""}">${esc(text)}</span>`;
const passChip = ok => (ok ? chip("Passed", "pass") : chip("Not passed", "fail"));
const dots = g => `<span class="dots" title="goals, touch, kick score, falls, stuck">${["goalGate", "touchGate", "scoreGate", "fallGate", "stuckGate"].map(k => `<i class="${g[k] ? "" : "no"}"></i>`).join("")}</span>`;

function gateTable(rep) {
  const rows = (rep.gateRows || []).map(g => `<tr><td>${esc(g.title)}</td><td class="dim">${esc(g.rule)}</td><td class="r val">${esc(g.text)}</td><td class="r">${g.ok ? chip("Pass", "pass") : chip("Fail", "fail")}</td></tr>`).join("");
  return `<table class="t"><thead><tr><th>Gate</th><th>Needs</th><th class="r">Measured</th><th class="r">Result</th></tr></thead><tbody>${rows}</tbody></table>`;
}
function flowFigs(rep) {
  const fig = (v, l) => `<div class="bigfig"><b>${v}</b><span>${l}</span></div>`;
  return `<div class="figs">${fig(rep.kickFlowKicks ?? "n/a", "kicks measured")}${fig(f2(rep.kickFlowMeanSpeed), "mean speed, m/s")}${fig(f2(rep.kickFlowMinSpeed), "slowest speed, m/s")}${fig(f3(rep.kickFlowSlowSeconds), "seconds below 0.5 m/s")}${fig(f2(rep.kickFlowSecondsToWalk), "seconds to walking")}${fig(f2(rep.poseSnapsPerKick), "pose snaps per kick")}</div>`;
}
function playFigs(rep) {
  const fig = (v, l) => `<div class="bigfig"><b>${v}</b><span>${l}</span></div>`;
  return `<div class="figs">${fig(rep.goals ?? "n/a", "goals")}${fig(`${rep.passesCompleted ?? 0}/${rep.passes ?? 0}`, "passes completed")}${fig(`${rep.shotsOnTarget ?? 0}/${rep.shots ?? 0}`, "shots on target")}${fig(rep.falls ?? "n/a", "falls")}${fig(rep.dropBalls ?? "n/a", "drop balls")}${fig(rep.kicks ?? "n/a", "kicks")}</div>`;
}
function reportCard(rep) {
  return `<div class="stack">
    <div class="row between"><div><h2>${esc(rep.label || rep.name)}</h2><p class="dim">${esc(rep.matches)} matches of ${esc(rep.matchSeconds)} s at ${esc(rep.timeScale)}x · kicker ${esc((rep.kickModel || "").replace(/^.*\//, "").replace(".onnx", ""))}</p></div>${passChip(rep.passed)}</div>
    ${gateTable(rep)}
    <h3>Play</h3>${playFigs(rep)}
    <h3>Kick flow</h3>${flowFigs(rep)}
  </div>`;
}

/* tiny markdown renderer for the docs viewer (escapes everything first) */
function md(src) {
  const lines = src.replace(/\r/g, "").split("\n");
  const inline = s => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/\[([^\]]+)\]\(([^)]+)\)/g, (m, a) => a);
  let out = "", i = 0;
  while (i < lines.length) {
    const l = lines[i];
    if (/^```/.test(l)) { let c = ""; i++; while (i < lines.length && !/^```/.test(lines[i])) c += lines[i++] + "\n"; i++; out += `<pre><code>${esc(c)}</code></pre>`; continue; }
    const h = l.match(/^(#{1,3})\s+(.*)/);
    if (h) { out += `<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`; i++; continue; }
    if (/^\s*\|/.test(l) && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1] || "")) {
      const cells = r => r.trim().replace(/^\||\|$/g, "").split("|").map(x => x.trim());
      out += "<table><thead><tr>" + cells(l).map(c => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>"; i += 2;
      while (i < lines.length && /^\s*\|/.test(lines[i])) out += "<tr>" + cells(lines[i++]).map(c => `<td>${inline(c)}</td>`).join("") + "</tr>";
      out += "</tbody></table>"; continue;
    }
    if (/^\s*[-*]\s+/.test(l)) { out += "<ul>"; while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) out += `<li>${inline(lines[i++].replace(/^\s*[-*]\s+/, ""))}</li>`; out += "</ul>"; continue; }
    if (/^\s*\d+\.\s+/.test(l)) { out += "<ol>"; while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) out += `<li>${inline(lines[i++].replace(/^\s*\d+\.\s+/, ""))}</li>`; out += "</ol>"; continue; }
    if (l.trim()) { let p = l; i++; while (i < lines.length && lines[i].trim() && !/^(#|```|\s*[-*]\s|\s*\d+\.\s|\s*\|)/.test(lines[i])) p += " " + lines[i++]; out += `<p>${inline(p)}</p>`; continue; }
    i++;
  }
  return out;
}

function toggle(id, title, sub, on) {
  return `<button type="button" class="switch" role="switch" id="${id}" aria-checked="${!!on}"><span class="t"><b>${esc(title)}</b><small>${esc(sub)}</small></span><span class="track"><span class="knob"></span></span></button>`;
}
function wireToggles(root) {
  $$(".switch", root).forEach(b => b.addEventListener("click", () => { if (!b.disabled) { b.setAttribute("aria-checked", b.getAttribute("aria-checked") !== "true"); b.dispatchEvent(new Event("change")); } }));
}
const isOn = id => $("#" + id).getAttribute("aria-checked") === "true";
function kickerOptions(sel, def) {
  const ms = kickers();
  return ms.map(m => `<option value="${esc(m.name)}" ${m.name === sel ? "selected" : ""}>${esc(m.name)}${m.name === def ? "  (default)" : ""}</option>`).join("");
}

/* The setup that did best in the match tests: the project's own kicker, Flow and Smooth play on, Soft touches off. A choice remembered
   from before the project's kicker changed is dropped, so an older kicker never comes back by itself. */
const bestTeam = () => ({ kicker: S.models.defaultKicker, flow: true, touch: false, smooth: true });
function remembered(key, defaults) {
  const p = store.get(key, null);
  if (!p) return { ...defaults };
  return p.best === S.models.defaultKicker ? { ...defaults, ...p } : { ...defaults, ...p, kicker: defaults.kicker, flow: defaults.flow, touch: defaults.touch, smooth: defaults.smooth };
}

/* =====================================================================================================
   Home
   ===================================================================================================== */
const Pages = { story: Story };          // the "How it learned" page: story.js
Pages.home = {
  async render(root) {
    root.innerHTML = `<div class="page">
      <section class="hero glass" id="hero"></section>
      <div class="cols3">
        <section class="glass pad stack" id="official"></section>
        <section class="glass pad stack"><h2>Recent jobs</h2><div id="jobs"></div></section>
      </div></div>`;
    this.update(S.status);
  },
  update(st) {
    if (!st) return;
    const hero = $("#hero");
    if (!hero) return;
    const e = st.editor, job = st.activeJob;
    const [t, sub] = editorText(st);
    const busy = !!job, closed = e.state === "closed";
    const key = [e.state, job && job.id, job && job.message, e.outside, st.defaultKicker].join("|");
    if (hero.dataset.key !== key) {
      hero.dataset.key = key;
      const headline = job ? (job.kind === "open" ? "Unity is starting" : job.kind === "match" ? "A match is playing" : `${job.title} is running`) : e.state === "closed" ? "Unity is closed" : e.state === "opening" ? "Unity is starting" : e.state === "compiling" ? "Unity is compiling" : e.state === "playing" ? "Unity is in Play mode" : "Unity is ready";
      const lead = job ? (job.message || "Working in the Editor.") : e.state === "closed" ? "Open the Editor to play a match, run an evaluation or run the Unity tests from here." : e.state === "ready" ? "Pick a kicker, watch a match live, or run the official evaluation." : e.state === "playing" ? "Play mode was started outside this dashboard." : "Hold on, the Editor is getting ready.";
      hero.innerHTML = `<h1>${esc(headline)}</h1><p class="sub">${esc(lead)}</p>
        <div class="actions">
          <button class="btn go big" id="hOpen" ${(!closed || busy) ? "disabled" : ""}>Open Unity</button>
          <a class="btn big" href="#/live">Play a match</a>
          <a class="btn big" href="#/evaluations" data-preset="official">Run official 3x20</a>
        </div>
        <div class="facts">${chip("Kicker " + (st.defaultKicker || "?"), "info")}${chip("Walker " + (st.defaultWalker || "?"), "info")}${st.lastOfficial ? chip(`Last official: ${st.lastOfficial.runsPassed}/${st.lastOfficial.runs} runs passed`, st.lastOfficial.runsPassed === st.lastOfficial.runs ? "pass" : "warn") : ""}</div>
        ${e.outside ? `<div class="warn">${chip(e.outside, "warn")}</div>` : ""}`;
      $("#hOpen", hero)?.addEventListener("click", ev => act(async () => { await post("/api/editor/open"); toast("Opening Unity"); refreshStatus(); }, ev.currentTarget));
      $("[data-preset]", hero).addEventListener("click", () => store.set("eval.preset", "official"));
    }
    const o = st.lastOfficial;
    const box = $("#official");
    const okey = o ? o.group + o.utc : "none";
    if (box.dataset.key !== okey) {
      box.dataset.key = okey;
      box.innerHTML = !o ? `<h2>Last official result</h2><div class="empty"><b>No official runs yet</b>Run the official 3x20 to fill this in.</div>` :
        `<div class="row between"><div><h2>Last official result</h2><p class="dim">${esc(o.group)} · ${o.matches} matches · ${esc(when(o.utc))}</p></div>${o.runsPassed === o.runs ? chip("Every run passed", "pass") : chip(`${o.runsPassed}/${o.runs} runs passed`, "warn")}</div>
        <div class="figs">
          <div class="bigfig"><b>${f2(o.pooled.goalsPerMatch)}</b><span>goals per match</span></div>
          <div class="bigfig"><b>${f3(o.pooled.meanKickScore)}</b><span>mean kick score</span></div>
          <div class="bigfig"><b>${pct(o.pooled.kickTouchRate)}</b><span>kicks touching the ball</span></div>
          <div class="bigfig"><b>${f3(o.pooled.fallsPerPlayerMinute)}</b><span>falls per player-minute</span></div>
          <div class="bigfig"><b>${pct(o.pooled.passCompletion)}</b><span>passes completed</span></div>
        </div>
        <div id="offRuns" class="dim">Loading runs...</div>`;
      Promise.all(o.names.map(n => api("/api/results/" + n))).then(reps => {
        const el = $("#offRuns");
        if (el) el.innerHTML = `<table class="t"><thead><tr><th>Run</th><th>Gates</th><th class="r">Goals/match</th><th class="r">Kick score</th><th class="r">Falls/p-min</th><th class="r">Result</th></tr></thead><tbody>${reps.map(r => `<tr class="click" data-name="${esc(r.name)}"><td>${esc(r.name)}</td><td>${dots(r)}</td><td class="r val">${f2(r.goalsPerMatch)}</td><td class="r val">${f3(r.meanKickScore)}</td><td class="r val">${f3(r.fallsPerPlayerMinute)}</td><td class="r">${r.passed ? chip("Passed", "pass") : chip("Not passed", "fail")}</td></tr>`).join("")}</tbody></table>`;
        $$("#offRuns tr.click").forEach(tr => tr.addEventListener("click", () => { store.set("results.open", tr.dataset.name); location.hash = "#/results"; }));
      }).catch(() => {});
    }
    $("#jobs").innerHTML = st.jobs.length ? st.jobs.slice(0, 6).map(j => `<div class="row between" style="padding:9px 0;border-bottom:1px solid rgba(255,255,255,.06)"><div style="min-width:0;flex:1"><b>${esc(j.title)}</b><div class="dim" style="font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(j.error || j.message || "")}">${esc(j.error || j.message || "")}${j.error || j.message ? " · " : ""}${mins(j.elapsed)}</div></div>${chip(j.status, j.status === "done" ? "pass" : j.status === "failed" ? "fail" : j.status === "running" ? "info" : "")}</div>`).join("") : `<div class="empty"><b>Nothing run yet</b>Jobs you start here show up in this list.</div>`;
  },
};

/* ---------- live video: an MJPEG stream from the Unity camera, read with fetch and drawn on a canvas ---------- */
const Video = {
  ctl: null, canvas: null, ready: null, decoding: false, next: null, raf: 0, url: null,
  recv: 0, drawn: 0, mark: 0, markRecv: 0, markDrawn: 0, fps: 0, drawFps: 0, lastFrameAt: 0, failed: false,
  start(url, canvas, onFail) {
    if (this.url === url && this.ctl) return;
    this.stop();
    this.url = url; this.canvas = canvas; this.failed = false;
    this.recv = this.drawn = this.markRecv = this.markDrawn = 0; this.mark = performance.now(); this.fps = this.drawFps = 0; this.lastFrameAt = performance.now();
    this.ctl = new AbortController();
    this.pump(url, this.ctl.signal).catch(e => { if (!this.ctl || this.ctl.signal.aborted) return; this.failed = true; onFail && onFail(e); });
    const loop = t => {
      this.raf = requestAnimationFrame(loop);
      if (this.ready) {
        const b = this.ready; this.ready = null;
        if (canvas.width !== b.width) { canvas.width = b.width; canvas.height = b.height; }
        canvas.getContext("2d", { alpha: false }).drawImage(b, 0, 0);
        b.close(); this.drawn++;
      }
      if (t - this.mark >= 1000) {
        const s = (t - this.mark) / 1000;
        this.fps = (this.recv - this.markRecv) / s; this.drawFps = (this.drawn - this.markDrawn) / s;
        this.markRecv = this.recv; this.markDrawn = this.drawn; this.mark = t;
      }
    };
    this.raf = requestAnimationFrame(loop);
  },
  stop() {
    if (this.ctl) this.ctl.abort();
    this.ctl = null; this.url = null;
    cancelAnimationFrame(this.raf);
    if (this.ready) this.ready.close();
    this.ready = null; this.next = null;
  },
  silentFor() { return this.ctl ? performance.now() - this.lastFrameAt : 0; },
  async pump(url, signal) {
    const res = await fetch(url, { signal, cache: "no-store" });
    if (!res.ok) throw new Error("stream " + res.status);
    const reader = res.body.getReader();
    let buf = new Uint8Array(1 << 20), len = 0;
    const dec = new TextDecoder();
    for (;;) {
      const { value, done } = await reader.read();
      if (done) throw new Error("stream closed");
      if (len + value.length > buf.length) { const n = new Uint8Array(Math.max(buf.length * 2, len + value.length)); n.set(buf.subarray(0, len)); buf = n; }
      buf.set(value, len); len += value.length;
      let pos = 0, last = null;
      for (;;) {   // every complete part in the buffer; only the newest one is decoded
        let h = -1;
        for (let i = pos; i + 3 < len; i++) if (buf[i] === 13 && buf[i + 1] === 10 && buf[i + 2] === 13 && buf[i + 3] === 10) { h = i; break; }
        if (h < 0) break;
        const m = /Content-Length:\s*(\d+)/i.exec(dec.decode(buf.subarray(pos, h)));
        if (!m) { pos = h + 4; continue; }
        const a = h + 4, b = a + +m[1];
        if (b + 2 > len) break;
        last = [a, b]; pos = b + 2; this.recv++; this.lastFrameAt = performance.now();
      }
      if (last) this.decode(new Blob([buf.slice(last[0], last[1])], { type: "image/jpeg" }));
      if (pos) { buf.copyWithin(0, pos, len); len -= pos; }
    }
  },
  async decode(blob) {
    if (this.decoding) { this.next = blob; return; }
    this.decoding = true;
    try {
      let b = blob;
      while (b) {
        const bmp = await createImageBitmap(b);
        if (this.ready) this.ready.close();
        this.ready = bmp;
        b = this.next; this.next = null;
      }
    } catch { /* a bad frame: wait for the next */ }
    this.decoding = false;
  },
};
window.__video = Video;

/* =====================================================================================================
   Live match
   ===================================================================================================== */
Pages.live = {
  async render(root) {
    await loadModels();
    const p = remembered("live", { ...bestTeam(), stadium: true, scale: 1, res: "720p" });
    if (!kickers().some(m => m.name === p.kicker)) p.kicker = S.models.defaultKicker;
    if (p.res !== "540p") p.res = "720p";
    root.innerHTML = `<div class="page">
      <div class="pagehead"><div><h1>Live match</h1><p>Opens the Editor, plays the humanoid match scene and streams the match camera here. The scene is reopened from disk when you stop, so nothing is saved.</p></div></div>
      <div class="live">
        <div class="glass screen">
          <div class="frame" id="frame">
            <canvas id="video" width="16" height="9" hidden aria-label="Live match video"></canvas><img id="shot" class="fallback" alt="Game view" hidden>
            <div class="idle" id="idle"><div><h2>No match playing</h2><p>Choose a kicker and press Play match.</p></div></div>
            <div class="busy" id="busy" hidden></div>
            <i class="tick a"></i><i class="tick b"></i><i class="tick c"></i><i class="tick d"></i>
            <div class="hud" id="hud" hidden aria-live="off"><div class="team white"><span class="name">White</span><span class="score" id="sW">0</span></div><span class="clock" id="sClock">3:00</span><div class="team red"><span class="score" id="sR">0</span><span class="name">Red</span></div></div>
            <div class="tag" id="tag" hidden><i></i><span id="sMatch">Match 1</span></div>
            <div class="perf" id="perf" hidden></div>
            <div class="timeline" id="tline" hidden><i id="tlineBar"></i></div>
          </div>
          <div class="tiles">
            <div class="tile"><b id="tKicks">0</b><span>kicks</span></div><div class="tile"><b id="tTouched">0</b><span>touched the ball</span></div>
            <div class="tile"><b id="tPass">0/0</b><span>passes completed</span></div><div class="tile"><b id="tShots">0/0</b><span>shots on target</span></div>
            <div class="tile"><b id="tFalls">0</b><span>falls</span></div><div class="tile"><b id="tSoft">0</b><span>soft touches</span></div>
          </div>
        </div>
        <aside class="glass pad controls" id="ctl">
          <div class="field"><label for="kicker">Kicker model</label><select id="kicker">${kickerOptions(p.kicker, S.models.defaultKicker)}</select></div>
          <div class="field"><span class="lbl">Walker</span><div>${chip(S.models.defaultWalker || "?", "info")} <span class="hint">fixed by the scene</span></div></div>
          <div class="row between"><span id="bestState"></span><button type="button" class="btn small ghost" id="useBest">Use best setup</button></div>
          <div class="divider"></div>
          ${toggle("tFlow", "Flow", "Walk, kick and walk on as one movement", p.flow)}
          ${toggle("tTouch", "Soft touches", "Touch the ball on the move", p.touch)}
          ${toggle("tSmooth", "Smooth play", "Wider turns, short passes and timed receiving. On in the best setup", p.smooth)}
          ${toggle("tStadium", "Stadium look", "Sunny afternoon, stands and a crowd. Looks only: results do not change", p.stadium !== false)}
          <div class="field"><span class="lbl">Speed</span><div class="seg" id="scale">${[1, 2, 4].map(s => `<button type="button" data-s="${s}" aria-pressed="${p.scale === s}">${s}x</button>`).join("")}</div><span class="hint" id="scaleHint">Can be changed while the match plays.</span></div>
          <div class="field"><span class="lbl">Video size</span><div class="seg" id="res">${[["720p", "720p"], ["540p", "540p"]].map(([k, n]) => `<button type="button" data-r="${k}" aria-pressed="${p.res === k}">${n}</button>`).join("")}</div></div>
          <div class="divider"></div>
          <div class="row"><button class="btn go grow big" id="play">Play match</button><button class="btn stop" id="stop" hidden>Stop</button></div>
          <div class="hint" id="note"></div>
          <div class="log" id="log" style="height:150px"></div>
        </aside>
      </div></div>`;
    wireToggles(root);
    this.p = p; this.scalePending = false; this.streamUrl = null; this.fallbackShot = false;
    this.logv = logView($("#log"));
    $("#scale").addEventListener("click", e => {
      const b = e.target.closest("button"); if (!b || b.disabled) return;
      const s = +b.dataset.s;
      $$("#scale button").forEach(x => x.setAttribute("aria-pressed", x === b));
      this.save();
      if (this.running) {   // live: the server sets Time.timeScale in the Editor
        this.scalePending = true;
        post("/api/match/scale", { scale: s }).catch(err => toast(err.message, true)).finally(() => { this.scalePending = false; refreshStatus(); });
      }
    });
    $("#res").addEventListener("click", e => { const b = e.target.closest("button"); if (!b || b.disabled) return; $$("#res button").forEach(x => x.setAttribute("aria-pressed", x === b)); this.save(); });
    ["kicker", "tFlow", "tTouch", "tSmooth", "tStadium"].forEach(id => $("#" + id).addEventListener("change", () => this.save()));
    $("#useBest").addEventListener("click", () => {
      const b = bestTeam();
      $("#kicker").value = b.kicker;
      [["tFlow", b.flow], ["tTouch", b.touch], ["tSmooth", b.smooth]].forEach(([id, on]) => $("#" + id).setAttribute("aria-checked", on));
      this.save();
    });
    this.save();
    $("#play").addEventListener("click", ev => act(async () => {
      this.logv.clear();
      const r = await post("/api/match/start", this.collect());
      this.attach(r.job);
    }, ev.currentTarget));
    $("#stop").addEventListener("click", ev => act(async () => { await post("/api/match/stop"); ev.currentTarget.textContent = "Stopping..."; }, null));
    this.update(S.status);
  },
  collect() { return { kicker: $("#kicker").value, flow: isOn("tFlow"), touch: isOn("tTouch"), smooth: isOn("tSmooth"), stadium: isOn("tStadium"), scale: +$("#scale [aria-pressed=true]").dataset.s, res: $("#res [aria-pressed=true]").dataset.r }; },
  save() {
    const c = this.collect(), b = bestTeam();
    store.set("live", { ...c, best: S.models.defaultKicker });
    const same = Object.keys(b).every(k => b[k] === c[k]);
    $("#bestState").innerHTML = same ? chip("Best tested setup", "pass") : chip("Changed from the best setup", "info");
  },
  attach(id) {
    if (this.jobId === id) return;
    this.detach();
    this.jobId = id;
    this.close = follow(id, { log: l => this.logv && this.logv.add(l), state: s => this.paint(s), end: () => { this.jobId = null; refreshStatus(); } });
  },
  detach() { if (this.close) this.close(); this.close = null; this.jobId = null; },
  destroy() { this.detach(); Video.stop(); },
  update(st) {
    const job = st && st.activeJob;
    if (job && job.kind === "match") this.attach(job.id);
    else if (!job && st && !this.jobId) this.paint(null);
  },
  paint(job) {
    if (!$("#play")) return;
    const running = !!job && (job.status === "running" || job.status === "queued");
    this.running = running;
    $("#play").hidden = running;
    $("#stop").hidden = !running;
    if (running && $("#stop").textContent !== "Stopping...") $("#stop").textContent = "Stop";
    if (!running) $("#stop").textContent = "Stop";
    const playing = running && job.scale != null;      // the match is on: the speed can change live
    $$("#ctl select, #ctl .switch, #res button, #useBest").forEach(x => { x.disabled = running; });
    $$("#scale button").forEach(x => { x.disabled = running && !playing; });
    if (playing && !this.scalePending) $$("#scale button").forEach(x => x.setAttribute("aria-pressed", +x.dataset.s === job.scale));
    $("#scaleHint").textContent = running ? (playing ? "Changes the running match right away." : "Available once the match starts.") : "Can be changed while the match plays.";
    const live = job && job.live && job.live.white != null ? job.live : null;
    const failed = job && job.status === "failed";
    $("#note").textContent = failed ? job.error : job && job.status === "cancelled" ? "Stopped. Scene reopened from disk." : job && job.status === "done" ? "The match ended." : running && !live ? (job.message || "Starting the Editor and the match...") : "";
    $("#busy").hidden = !(running && !live);
    $("#busy").textContent = running && !live ? "Getting the match ready..." : "";
    $("#hud").hidden = !live; $("#tag").hidden = !live; $("#tline").hidden = !live;
    if (live) {
      $("#sW").textContent = live.white; $("#sR").textContent = live.red; $("#sClock").textContent = clock(live.remaining); $("#sMatch").textContent = "Match " + live.match + " at " + live.timeScale + "x";
      $("#tlineBar").style.width = Math.max(0, Math.min(100, 100 * (1 - live.remaining / 180))) + "%";
      $("#tKicks").textContent = live.kicks; $("#tTouched").textContent = live.kicksTouched; $("#tPass").textContent = `${live.passesCompleted}/${live.passes}`;
      $("#tShots").textContent = `${live.shotsOnTarget}/${live.shots}`; $("#tFalls").textContent = live.falls; $("#tSoft").textContent = live.softTouches;
    }
    this.picture(job, running);
  },
  picture(job, running) {
    const canvas = $("#video"), shot = $("#shot");
    const st = job && job.stream;
    if (running && st && st.ok && !this.fallbackShot) {
      if (canvas.hidden) { canvas.hidden = false; $("#idle").hidden = true; shot.hidden = true; }
      Video.start(st.url, canvas, () => { this.fallbackShot = true; this.toImg(st.url); });
      this.perf(st);
    } else {
      if (Video.url) Video.stop();
      $("#perf").hidden = true;
      if (running && st && !st.ok && job.frameAt && job.frameAt !== this.frameAt) {   // the stream could not start: slower screenshots
        this.frameAt = job.frameAt;
        const im = new Image();
        im.onload = () => { const s = $("#shot"); if (s) { s.src = im.src; s.hidden = false; canvas.hidden = true; $("#idle").hidden = true; } };
        im.src = "/api/match/frame.png?t=" + job.frameAt;
      }
      if (!running) this.fallbackShot = false;
    }
  },
  toImg(url) {   // fetch was refused (for example by the browser): the plain image element can still show the stream
    Video.stop();
    const shot = $("#shot"); if (!shot) return;
    shot.src = url; shot.hidden = false; $("#video").hidden = true; $("#idle").hidden = true;
  },
  perf(st) {
    const el = $("#perf");
    const u = st.stats || {};
    el.hidden = false;
    el.innerHTML = `<b>${Video.fps.toFixed(0)}</b> fps stream · <b>${u.renderFps != null ? Number(u.renderFps).toFixed(0) : "-"}</b> render · <b>${u.encodeMs != null ? Number(u.encodeMs).toFixed(1) : "-"}</b> ms encode`;
    if (Video.silentFor() > 8000 && !this.fallbackShot) { this.fallbackShot = true; this.toImg(st.url); }
  },
};

/* =====================================================================================================
   Evaluations
   ===================================================================================================== */
const PRESETS = {
  quick: { name: "Quick check", line: "A short run of matches", est: 6 * 50 + 150, detail: "A fast look at a kicker. About 8 minutes, with the Editor start." },
  official: { name: "Official 3x20", line: "3 Editor restarts x 20 matches", est: 60 * 50 + 3 * 150, detail: "The acceptance run, about 50 minutes. Restarts Unity before each repeat." },
  ab: { name: "A/B", line: "Two kickers, interleaved blocks of 12", est: 24 * 50 + 120, detail: "Each block plays A then B (then B then A), 12 matches each." },
};
Pages.evaluations = {
  async render(root) {
    await loadModels();
    const p = remembered("eval", { ...bestTeam(), smooth: false, kickerB: "motor_kick_flow_v2", blocks: 2 });   // Smooth play off, as in every official run so far
    p.preset = store.get("eval.preset", "quick");
    const names = kickers().map(m => m.name);
    if (!names.includes(p.kicker)) p.kicker = S.models.defaultKicker;
    if (!names.includes(p.kickerB) || p.kickerB === p.kicker) p.kickerB = names.find(n => n !== p.kicker);
    this.p = p; this.reports = {}; this.tab = null;
    root.innerHTML = `<div class="page">
      <div class="pagehead"><div><h1>Evaluations</h1><p>Plays batches of 180 second matches at 4x and checks them against the acceptance gates. Reports are saved in experiments/humanoid_match.</p></div></div>
      <div class="presets" id="presets">${Object.entries(PRESETS).map(([k, v]) => `<button type="button" class="preset" data-k="${k}" aria-pressed="${p.preset === k}"><b>${v.name}</b><span>${v.line}</span><small>${v.detail}</small></button>`).join("")}</div>
      <section class="glass pad stack" id="setup"></section>
      <section class="glass pad stack" id="runbox" hidden></section>
      <section class="glass pad stack" id="outbox" hidden></section></div>`;
    $("#presets").addEventListener("click", e => { const b = e.target.closest("button"); if (!b || this.jobId) return; store.set("eval.preset", b.dataset.k); this.p.preset = b.dataset.k; $$("#presets button").forEach(x => x.setAttribute("aria-pressed", x === b)); this.setup(true); });
    this.setup(true);
    this.update(S.status);
  },
  async setup(newLabel) {
    const p = this.p, ab = p.preset === "ab";
    const box = $("#setup");
    box.innerHTML = `<div class="form">
        <div class="field"><label for="ek">${ab ? "Kicker A" : "Kicker model"}</label><select id="ek">${kickerOptions(p.kicker, S.models.defaultKicker)}</select></div>
        ${ab ? `<div class="field"><label for="ekb">Kicker B</label><select id="ekb">${kickerOptions(p.kickerB, S.models.defaultKicker)}</select></div>` : `<div class="field"><span class="lbl">Walker</span><div>${chip(S.models.defaultWalker || "?", "info")}</div></div>`}
        <div class="field"><label for="elabel">Report label</label><input type="text" id="elabel" maxlength="40" pattern="[a-z0-9_]{1,40}" autocomplete="off" spellcheck="false"><span class="hint" id="lhint">Lowercase letters, numbers and _ . Saved as &lt;label&gt;_eval.json</span></div>
        ${ab ? `<div class="field"><label for="eblocks">Blocks of 12 matches</label><select id="eblocks">${[1, 2, 3, 4, 5, 6].map(n => `<option ${n === p.blocks ? "selected" : ""}>${n}</option>`).join("")}</select></div>` : `${p.preset === "quick" ? `<div class="field"><label for="ematches">Matches</label><select id="ematches">${[2, 6, 10].map(n => `<option ${n === (p.matches || 6) ? "selected" : ""}>${n}</option>`).join("")}</select></div>` : `<div class="field"><span class="lbl">Time scale</span><div>${chip("4x, fixed for evaluations", "info")}</div></div>`}`}
        <div class="full" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:4px 28px">
          ${toggle("eFlow", "Flow", "Walk, kick and walk on as one movement", p.flow)}${toggle("eTouch", "Soft touches", "Touch the ball on the move", p.touch)}${toggle("eSmooth", "Smooth play", "Off in the official runs: keep it off to compare with them", p.smooth)}
        </div>
        <div class="full row between"><span class="hint" id="eest"></span><button class="btn go big" id="eGo">Start ${PRESETS[p.preset].name}</button></div></div>`;
    wireToggles(box);
    const est = () => { const n = p.preset === "ab" ? p.blocks * 24 : p.preset === "official" ? 60 : p.matches || 6; const sec = n * 50 + (p.preset === "official" ? 3 * 150 : 150); $("#eest").textContent = `${n} matches, about ${mins(sec)}. Unity opens by itself if it is closed.`; };
    const sync = () => { p.kicker = $("#ek").value; if (ab) { p.kickerB = $("#ekb").value; p.blocks = +$("#eblocks").value; } if ($("#ematches")) p.matches = +$("#ematches").value; p.flow = isOn("eFlow"); p.touch = isOn("eTouch"); p.smooth = isOn("eSmooth"); const { preset, ...rest } = p; store.set("eval", { ...rest, best: S.models.defaultKicker }); est(); };
    ["ek", "ekb", "eblocks", "ematches", "eFlow", "eTouch", "eSmooth"].forEach(id => $("#" + id)?.addEventListener("change", sync));
    est();
    const base = { quick: "dash_quick_check", official: "dash_official_20", ab: "dash_ab" }[p.preset];
    $("#elabel").value = base;
    try { const r = await api("/api/label?base=" + base); if ($("#elabel")) $("#elabel").value = r.label; } catch { /* keep base */ }
    $("#eGo").addEventListener("click", ev => act(async () => {
      sync();
      const body = { preset: p.preset, kicker: p.kicker, flow: p.flow, touch: p.touch, smooth: p.smooth, label: $("#elabel").value.trim() };
      if (ab) { body.kickerB = p.kickerB; body.blocks = p.blocks; }
      if (p.preset === "quick") body.matches = p.matches || 6;
      this.reports = {}; this.tab = null; this.logv && this.logv.clear();
      const r = await post("/api/eval/start", body);
      this.attach(r.job);
    }, ev.currentTarget));
  },
  attach(id) {
    if (this.jobId === id) return;
    this.detach();
    this.jobId = id;
    $("#runbox").hidden = false;
    $("#runbox").innerHTML = `<div class="ringwrap"><div class="ring"><svg viewBox="0 0 200 200"><circle class="bg" cx="100" cy="100" r="86"/><circle class="fg" id="rfg" cx="100" cy="100" r="86" stroke-dasharray="540.4" stroke-dashoffset="540.4"/></svg><div class="mid"><b id="rpct">0%</b><span id="rsub">starting</span></div></div>
      <div class="stack"><div class="row between"><div><h2 id="rtitle">Running</h2><p class="dim" id="rmsg"></p></div><button class="btn stop" id="rcancel">Cancel</button></div><div class="log" id="rlog"></div></div></div>`;
    this.logv = logView($("#rlog"));
    $("#rcancel").addEventListener("click", ev => act(async () => { await post("/api/jobs/" + id + "/cancel"); ev.currentTarget.textContent = "Cancelling..."; }, null));
    this.close = follow(id, { log: l => this.logv.add(l), state: s => this.paint(s), end: () => { this.jobId = null; refreshStatus(); } });
  },
  detach() { if (this.close) this.close(); this.close = null; this.jobId = null; },
  destroy() { this.detach(); },
  update(st) {
    const job = st && st.activeJob;
    if (job && job.kind === "evaluation") this.attach(job.id);
  },
  async paint(j) {
    if (!$("#rfg")) return;
    const running = j.status === "running" || j.status === "queued";
    const p = j.progress == null ? 0 : j.progress;
    $("#rfg").style.strokeDashoffset = 540.4 * (1 - p);
    $("#rpct").textContent = Math.round(p * 100) + "%";
    $("#rsub").textContent = j.totalMatches ? `${j.matchesDone} of ${j.totalMatches} matches` : "preparing";
    $("#rtitle").textContent = j.title + (running ? " running" : j.status === "done" ? " finished" : " " + j.status);
    $("#rmsg").textContent = j.error ? j.error : running ? (j.eta != null ? `About ${mins(j.eta)} left` : (j.message || "Opening Unity and loading the scene...")) : j.status === "done" ? `Took ${mins(j.elapsed)}` : "";
    $("#rcancel").hidden = !running;
    $$("#setup .btn, #setup select, #setup input, #setup .switch").forEach(x => { x.disabled = running; });
    const names = (j.result && j.result.reports) || [];
    if (names.length) {
      for (const n of names) if (!this.reports[n]) { try { this.reports[n] = await api("/api/results/" + n); } catch { /* retry on next state */ } }
      this.out(j);
    }
  },
  out(j) {
    const box = $("#outbox");
    const names = Object.keys(this.reports);
    if (!names.length) return;
    box.hidden = false;
    if (!this.tab || !this.reports[this.tab]) this.tab = names[names.length - 1];
    const arms = j.result.arms;
    let armHtml = "";
    if (arms && arms.a && arms.b) {
      const rows = [["Blocks passing every gate", x => `${x.blocksPassed}/${x.blocks}`], ["Goals per match", x => f2(x.goalsPerMatch), 1], ["Kicks touching the ball", x => pct(x.kickTouchRate), 1], ["Mean kick score", x => f3(x.meanKickScore), 1], ["Falls per player-minute", x => f3(x.fallsPerPlayerMinute), -1], ["Passes completed", x => pct(x.passCompletion), 1], ["Seconds slow after a kick", x => f3(x.kickFlowSlowSeconds), -1]];
      const keys = [null, "goalsPerMatch", "kickTouchRate", "meanKickScore", "fallsPerPlayerMinute", "passCompletion", "kickFlowSlowSeconds"];
      armHtml = `<h2>A against B</h2><table class="t"><thead><tr><th></th><th class="r">A ${esc(j.result.kickers.a)}</th><th class="r">B ${esc(j.result.kickers.b)}</th></tr></thead><tbody>${rows.map((r, i) => { const k = keys[i]; const better = k && r[2] ? ((arms.a[k] > arms.b[k]) === (r[2] > 0) ? "a" : arms.a[k] === arms.b[k] ? "" : "b") : ""; return `<tr><td>${r[0]}</td><td class="r val ${better === "a" ? "better" : ""}">${r[1](arms.a)}</td><td class="r val ${better === "b" ? "better" : ""}">${r[1](arms.b)}</td></tr>`; }).join("")}</tbody></table><p class="hint">Pooled over the blocks. Pass or fail below is each report's own gate result.</p>`;
    }
    box.innerHTML = `${armHtml}<div class="pill-tabs" id="tabs">${names.map(n => `<button class="btn small ${n === this.tab ? "" : "ghost"}" data-n="${esc(n)}">${esc(n)} ${this.reports[n].passed ? "✓" : "✗"}</button>`).join("")}</div><div id="rep">${reportCard(this.reports[this.tab])}</div>`;
    $("#tabs").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { this.tab = b.dataset.n; this.out(j); } });
  },
};

/* =====================================================================================================
   Results
   ===================================================================================================== */
Pages.results = {
  async render(root) {
    this.cat = store.get("results.cat", ""); this.q = ""; this.sel = []; this.limit = 150; this.items = [];
    root.innerHTML = `<div class="page">
      <div class="pagehead"><div><h1>Results</h1><p>Every evaluation report on disk, the training curves of the kicker lineage, and the models in the project.</p></div></div>
      <section class="glass pad stack">
        <div class="row between"><div class="seg" id="cats">${[["", "All"], ["official", "Official"], ["ab", "A/B"], ["diag", "Diagnostics"], ["other", "Other"]].map(([k, n]) => `<button type="button" data-c="${k}" aria-pressed="${this.cat === k}">${n}</button>`).join("")}</div>
          <div class="row"><input type="search" id="rq" placeholder="Filter by name or kicker" style="width:260px" aria-label="Filter reports"><button class="btn small" id="rcmp" disabled>Compare two</button></div></div>
        <div class="scroll"><table class="t" id="rtable"></table></div><div class="row between"><span class="hint" id="rcount"></span><button class="btn small ghost" id="rmore" hidden>Show more</button></div>
      </section>
      <section class="glass pad stack" id="rdetail" hidden></section>
      <section class="glass pad stack" id="rcompare" hidden></section>
      <section class="glass pad stack"><div class="row between"><h2>Training curves</h2><div class="legend" id="legend"></div></div><p class="dim">Each run starts from the one before it, so the curves are laid end to end: kicker v6, flow v1, flow v2, then the continuous rounds that led to the kicker in the game.</p><div class="cols2" id="charts"></div></section>
      <section class="glass pad stack"><div class="row between"><h2>Models</h2><div class="seg" id="mroles">${[["", "All"], ["kick", "Kickers"], ["steer", "Steer"], ["walk", "Walkers"]].map(([k, n]) => `<button type="button" data-r="${k}" aria-pressed="${k === ""}">${n}</button>`).join("")}</div></div><div class="scroll" style="max-height:380px"><table class="t" id="mtable"></table></div></section></div>`;
    $("#cats").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; this.cat = b.dataset.c; store.set("results.cat", this.cat); $$("#cats button").forEach(x => x.setAttribute("aria-pressed", x === b)); this.limit = 150; this.load(); });
    $("#rq").addEventListener("input", e => { this.q = e.target.value.toLowerCase(); this.limit = 150; this.draw(); });
    $("#rmore").addEventListener("click", () => { this.limit += 300; this.draw(); });
    $("#rcmp").addEventListener("click", () => this.compare());
    $("#mroles").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; $$("#mroles button").forEach(x => x.setAttribute("aria-pressed", x === b)); this.models(b.dataset.r); });
    await this.load();
    const open = store.get("results.open", null);
    if (open) { store.set("results.open", null); this.open(open); }
    api("/api/training").then(d => this.charts(d.series)).catch(e => { $("#charts").innerHTML = `<div class="empty">${esc(e.message)}</div>`; });
    loadModels().then(() => this.models(""));
  },
  async load() {
    try { this.items = (await api("/api/results" + (this.cat ? "?category=" + this.cat : ""))).items; } catch (e) { toast(e.message, true); }
    this.draw();
  },
  draw() {
    const q = this.q;
    const items = this.items.filter(i => !q || i.name.toLowerCase().includes(q) || (i.kickModel || "").toLowerCase().includes(q));
    const shown = items.slice(0, this.limit);
    $("#rtable").innerHTML = `<thead><tr><th></th><th>Report</th><th>Date</th><th>Kicker</th><th class="r">Matches</th><th class="r">Goals/match</th><th class="r">Kick score</th><th class="r">Falls/p-min</th><th>Gates</th><th class="r">Result</th></tr></thead><tbody>${shown.map(i => `<tr class="click ${this.sel.includes(i.name) ? "sel" : ""}" data-n="${esc(i.name)}"><td><input type="checkbox" aria-label="Select ${esc(i.name)} to compare" ${this.sel.includes(i.name) ? "checked" : ""}></td><td>${esc(i.name)}</td><td class="dim">${esc(when(i.utc))}</td><td>${esc(i.kickModel)}</td><td class="r val">${i.matches}</td><td class="r val">${f2(i.goalsPerMatch)}</td><td class="r val">${f3(i.meanKickScore)}</td><td class="r val">${f3(i.fallsPerPlayerMinute)}</td><td>${dots(i.gates)}</td><td class="r">${i.passed ? chip("Passed", "pass") : chip("Not passed", "fail")}</td></tr>`).join("") || `<tr><td colspan="10"><div class="empty"><b>No reports match</b>Change the filter or run an evaluation.</div></td></tr>`}</tbody>`;
    $("#rcount").textContent = `${shown.length} of ${items.length} reports`;
    $("#rmore").hidden = shown.length >= items.length;
    $("#rcmp").disabled = this.sel.length !== 2;
    $$("#rtable tr.click").forEach(tr => tr.addEventListener("click", e => {
      const n = tr.dataset.n;
      if (e.target.matches("input")) { this.sel = e.target.checked ? [...this.sel, n].slice(-2) : this.sel.filter(x => x !== n); this.draw(); return; }
      this.open(n);
    }));
  },
  async open(n) {
    const box = $("#rdetail");
    box.hidden = false;
    box.innerHTML = `<div class="empty">Loading...</div>`;
    try {
      const r = await api("/api/results/" + n);
      const maxG = Math.max(1, ...r.perMatch.map(m => (m.white || 0) + (m.red || 0)));
      box.innerHTML = reportCard(r) + `<h3>Goals in each match</h3><div class="bars" title="Goals per match">${r.perMatch.map(m => `<i style="height:${Math.max(6, 100 * ((m.white || 0) + (m.red || 0)) / maxG)}%" title="Match ${m.match}: ${m.white}-${m.red}"></i>`).join("")}</div>`;
      box.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "nearest" });
    } catch (e) { box.innerHTML = `<div class="empty"><b>Could not load ${esc(n)}</b>${esc(e.message)}</div>`; }
  },
  async compare() {
    const [a, b] = await Promise.all(this.sel.map(n => api("/api/results/" + n)));
    const rows = [["Goals per match", "goalsPerMatch", f2, 1], ["Kicks touching the ball", "kickTouchRate", pct, 1], ["Mean kick score", "meanKickScore", f3, 1], ["Falls per player-minute", "fallsPerPlayerMinute", f3, -1], ["Longest untouched (s)", "longestWithoutTouch", f1, -1], ["Pass completion", "passCompletion", pct, 1], ["Shots on target", "shotsOnTargetRate", pct, 1], ["Seconds slow after a kick", "kickFlowSlowSeconds", f3, -1], ["Seconds to walking", "kickFlowSecondsToWalk", f2, -1]];
    const box = $("#rcompare");
    box.hidden = false;
    box.innerHTML = `<h2>Side by side</h2><table class="t"><thead><tr><th></th><th class="r">${esc(a.name)}</th><th class="r">${esc(b.name)}</th></tr></thead><tbody>${rows.map(([t, k, f, d]) => { const w = a[k] === b[k] ? "" : ((a[k] > b[k]) === (d > 0) ? "a" : "b"); return `<tr><td>${t}</td><td class="r val ${w === "a" ? "better" : ""}">${f(a[k])}</td><td class="r val ${w === "b" ? "better" : ""}">${f(b[k])}</td></tr>`; }).join("")}<tr><td>Gates</td><td class="r">${passChip(a.passed)}</td><td class="r">${passChip(b.passed)}</td></tr></tbody></table><div class="cmp"><div>${gateTable(a)}</div><div>${gateTable(b)}</div></div>`;
    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  },
  charts(series) {
    const colors = ["#5f656e", "#9aa1ab", "#eceef1", "#7de2ff"].slice(-Math.max(3, series.length));   // oldest to newest: greys, white, the accent
    $("#legend").innerHTML = series.map((s, i) => `<span><i style="background:${colors[i]}"></i>${esc(s.label)}</span>`).join("");
    const defs = [["Kick score", "score", f2], ["Ball speed (m/s)", "speed", f1], ["Reward", "reward", f1]].slice(0, 2);
    $("#charts").innerHTML = defs.map(([title, key]) => `<div><h3>${title}</h3><div class="chartbox" data-k="${key}"></div></div>`).join("");
    defs.forEach(([title, key, fmt]) => lineChart($(`.chartbox[data-k=${key}]`), series, key, colors, fmt));
  },
  models(role) {
    const ms = (S.models.models || []).filter(m => !role || m.role === role).sort((a, b) => b.modified.localeCompare(a.modified));
    $("#mtable").innerHTML = `<thead><tr><th>Model</th><th>Role</th><th class="r">Size</th><th>Modified</th><th></th></tr></thead><tbody>${ms.map(m => `<tr><td>${esc(m.name)}</td><td class="dim">${esc(m.role)}</td><td class="r val">${(m.bytes / 1024).toFixed(0)} KB</td><td class="dim">${esc(when(m.modified))}</td><td class="r">${m.isDefault ? chip("Scene default", "pass") : ""}</td></tr>`).join("")}</tbody>`;
  },
};

function lineChart(el, series, key, colors, fmt) {
  const W = 560, H = 260, L = 44, R = 14, T = 12, B = 30;
  const pts = series.flatMap(s => s.points.filter(p => p[key] != null).map(p => [p.x, p[key]]));
  if (!pts.length) { el.innerHTML = `<div class="empty">No data in the logs</div>`; return; }
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const x0 = 0, x1 = Math.max(...xs), lo = Math.min(...ys), hi = Math.max(...ys), pad = (hi - lo || 1) * .12;
  const y0 = lo - pad, y1 = hi + pad;
  const X = x => L + (x - x0) / (x1 - x0) * (W - L - R), Y = y => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  let g = "";
  for (let i = 0; i <= 4; i++) { const v = y0 + (y1 - y0) * i / 4, y = Y(v); g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/><text x="${L - 8}" y="${y + 4}" text-anchor="end">${fmt(v)}</text>`; }
  const every = [1, 2, 5, 10, 20, 50].find(n => x1 / (n * 1e6) <= 9) * 1e6;   // at most ten labels, so they never overlap
  for (let m = 0; m <= x1; m += every) g += `<text x="${X(m)}" y="${H - 8}" text-anchor="middle">${m / 1e6}M</text>`;
  const paths = series.map((s, i) => {
    const d = s.points.filter(p => p[key] != null).map((p, j) => (j ? "L" : "M") + X(p.x).toFixed(1) + " " + Y(p[key]).toFixed(1)).join("");
    return `<path d="${d}" fill="none" stroke="${colors[i]}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>`;
  }).join("");
  const seams = series.slice(1).map(s => `<line x1="${X(s.start)}" x2="${X(s.start)}" y1="${T}" y2="${H - B}" stroke="rgba(255,255,255,.2)" stroke-dasharray="3 5"/>`).join("");
  el.innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Training curve">${g}${seams}${paths}<line id="cx" y1="${T}" y2="${H - B}" stroke="rgba(255,255,255,.4)" hidden/><g id="cd"></g></svg><div class="hint" id="cv" style="min-height:20px"></div>`;
  const svg = $("svg", el), cx = $("#cx", el), cv = $("#cv", el);
  svg.addEventListener("pointermove", e => {
    const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * W;
    const step = x0 + (x - L) / (W - L - R) * (x1 - x0);
    let best = null;
    series.forEach((s, i) => s.points.forEach(p => { if (p[key] != null && (!best || Math.abs(p.x - step) < Math.abs(best.p.x - step))) best = { p, i, s }; }));
    if (!best) return;
    cx.hidden = false; cx.setAttribute("x1", X(best.p.x)); cx.setAttribute("x2", X(best.p.x));
    cv.innerHTML = `<b style="color:${colors[best.i]}">${esc(best.s.label)}</b> at ${((best.p.x - best.s.start) / 1e6).toFixed(2)}M steps: ${fmt(best.p[key])}`;
  });
  svg.addEventListener("pointerleave", () => { cx.hidden = true; cv.textContent = ""; });
}

/* =====================================================================================================
   Tests and tools
   ===================================================================================================== */
Pages.tools = {
  async render(root) {
    root.innerHTML = `<div class="page">
      <div class="pagehead"><div><h1>Tests and tools</h1><p>Run the test suites, open the walkthrough notebook and read the project docs.</p></div></div>
      <div class="cols2">
        <section class="glass pad stack"><div class="row between"><h2>Python tests</h2><span id="pyChip"></span></div><p class="dim">Runs pytest in the project's virtual environment.</p>
          <div class="row"><button class="btn" id="pyGo">Run Python tests</button><button class="btn ghost" id="pyDash">Dashboard tests</button><button class="btn stop" id="pyStop" hidden>Stop</button></div><div class="meter" id="pyMeter" hidden><i id="pyBar" style="width:0"></i></div><div class="log" id="pyLog"></div></section>
        <section class="glass pad stack"><div class="row between"><h2>Unity tests</h2><span id="unChip"></span></div><p class="dim">Runs the PlayMode tests (FootballArena.Tests) in the Editor. Opens Unity if it is closed.</p>
          <div class="row"><button class="btn" id="unGo">Run Unity tests</button><button class="btn stop" id="unStop" hidden>Stop</button></div><div class="log" id="unLog"></div></section>
      </div>
      <div class="cols2">
        <section class="glass pad stack"><div class="row between"><h2>Notebook</h2><span id="nbChip"></span></div><p class="dim">The walkthrough notebook of the project, served by a local Jupyter that this dashboard starts and stops.</p>
          <div class="row"><button class="btn" id="nbGo">Open notebook</button><a class="btn" id="nbLink" target="_blank" rel="noopener" hidden>Open in a new tab</a><button class="btn stop" id="nbStop" hidden>Stop server</button></div><div class="hint" id="nbNote"></div></section>
        <section class="glass pad stack"><div class="row between"><h2>Docs</h2><div class="seg" id="docTabs"></div></div><div class="md" id="docView"><div class="empty">Loading...</div></div></section>
      </div></div>`;
    this.cur = {};
    this.logs = { pytest: logView($("#pyLog")), unity_tests: logView($("#unLog")) };
    $("#pyGo").addEventListener("click", ev => act(async () => this.start("/api/tests/python", { target: "project" }, "pytest"), ev.currentTarget));
    $("#pyDash").addEventListener("click", ev => act(async () => this.start("/api/tests/python", { target: "dashboard" }, "pytest"), ev.currentTarget));
    $("#unGo").addEventListener("click", ev => act(async () => this.start("/api/tests/unity", {}, "unity_tests"), ev.currentTarget));
    $("#nbGo").addEventListener("click", ev => act(async () => this.start("/api/notebook/start", {}, "notebook"), ev.currentTarget));
    ["pyStop:pytest", "unStop:unity_tests", "nbStop:notebook"].forEach(s => { const [b, k] = s.split(":"); $("#" + b).addEventListener("click", () => this.cur[k] && post("/api/jobs/" + this.cur[k].id + "/cancel").catch(e => toast(e.message, true))); });
    api("/api/docs").then(d => {
      $("#docTabs").innerHTML = d.docs.map((x, i) => `<button type="button" data-k="${x.key}" aria-pressed="${i === 0}">${esc(x.title)}</button>`).join("");
      const load = k => api("/api/docs/" + k).then(r => { $("#docView").innerHTML = md(r.text); }).catch(e => { $("#docView").innerHTML = `<div class="empty">${esc(e.message)}</div>`; });
      $("#docTabs").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; $$("#docTabs button").forEach(x => x.setAttribute("aria-pressed", x === b)); load(b.dataset.k); });
      load(d.docs[0].key);
    });
    this.update(S.status);
  },
  async start(path, body, kind) {
    this.logs[kind] && this.logs[kind].clear();
    const r = await post(path, body);
    this.track(kind, r.job);
  },
  closers: {},
  track(kind, id) {
    if (this.cur[kind] && this.cur[kind].id === id && this.closers[kind]) return;
    if (this.closers[kind]) this.closers[kind]();
    this.cur[kind] = { id };
    this.closers[kind] = follow(id, { log: l => this.logs[kind] && this.logs[kind].add(l), state: s => this.paint(kind, s), end: () => refreshStatus() });
  },
  destroy() { Object.values(this.closers).forEach(c => c()); this.closers = {}; },
  update(st) {
    if (!st || !$("#pyGo")) return;
    const jobs = [...st.jobs, ...st.pythonJobs.filter(p => !st.jobs.some(j => j.id === p.id))];
    for (const kind of ["pytest", "unity_tests", "notebook"]) {
      const j = jobs.find(x => x.kind === kind);
      if (j && (!this.cur[kind] || this.cur[kind].id !== j.id) && (j.status === "running" || !this.cur[kind])) {
        if (kind !== "notebook" || j.status === "running") this.track(kind, j.id);
        if (j.status !== "running") this.paint(kind, j);
      }
    }
  },
  paint(kind, j) {
    const running = j.status === "running" || j.status === "queued";
    const r = j.result || {};
    if (kind === "pytest") {
      $("#pyGo").disabled = $("#pyDash").disabled = running; $("#pyStop").hidden = !running;
      $("#pyMeter").hidden = !running; $("#pyBar").style.width = Math.round((j.progress || 0) * 100) + "%";
      $("#pyChip").innerHTML = running ? chip("Running", "info") : j.status === "done" ? chip(`${r.passed} passed`, "pass") : j.status === "failed" ? chip(r.failed ? `${r.failed} failed` : "Failed", "fail") : "";
    } else if (kind === "unity_tests") {
      $("#unGo").disabled = running; $("#unStop").hidden = !running;
      const s = r.summary;
      $("#unChip").innerHTML = running ? chip(j.message || "Running", "info") : s ? (s.failed ? chip(`${s.failed} failed`, "fail") : chip(`${s.passed} passed`, "pass")) : j.status === "failed" ? chip("Failed", "fail") : "";
      if (j.status === "failed" && j.error && !s) toast(j.error, true);
    } else {
      $("#nbGo").hidden = running && !!r.url; $("#nbStop").hidden = !running;
      $("#nbChip").innerHTML = running ? (r.url ? chip("Running", "pass") : chip("Starting", "info")) : "";
      $("#nbLink").hidden = !(running && r.url); if (r.url) $("#nbLink").href = r.url;
      $("#nbNote").textContent = running ? "Stop the server when you are done." : j.status === "failed" ? j.error : "";
    }
  },
};

/* =====================================================================================================
   Router and status loop
   ===================================================================================================== */
async function refreshStatus() {
  try {
    S.status = await api("/api/status");
    paintLamp(S.status);
    S.view && S.view.update && S.view.update(S.status);
  } catch { $("#lampText").textContent = "Dashboard offline"; $("#lampSub").textContent = "Is the server running?"; }
}
async function route() {
  const page = (location.hash.replace(/^#\//, "") || "home");
  const name = Pages[page] ? page : "home";
  if (S.view && S.view.destroy) S.view.destroy();
  S.page = name; S.view = Pages[name];
  $$(".links a").forEach(a => { a.classList.toggle("on", a.dataset.page === name); if (a.dataset.page === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  const main = $("#view");
  main.innerHTML = "";
  if (!S.status) await refreshStatus();
  await Pages[name].render(main);
  document.title = "Arena control room";
}
addEventListener("hashchange", route);
(async () => {
  await refreshStatus();
  await route();
  let n = 0;
  setInterval(() => { n++; const active = S.status && (S.status.activeJob || S.status.pythonJobs.length); if (active || n % 2 === 0) refreshStatus(); }, 1500);
})();
