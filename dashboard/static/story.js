/* "How it learned": the project in six chapters, for showing to someone. Loaded before app.js, which registers it as Pages.story.
   Everything shown comes from three files made from the project's own records:
     journey.json  steps, episodes, curves, rounds and official results   (dashboard/build_journey.py)
     dqn.json      the trained decision network, run here in the browser  (dashboard/build_journey.py)
     motion.json   how the real body moved under the saved networks       (dashboard/record_motion.py)            */
"use strict";
const Story = (() => {
  const q = (s, r) => r.querySelector(s), qa = (s, r) => [...r.querySelectorAll(s)];
  const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const millions = n => (n / 1e6).toFixed(1) + " million";
  const count = n => n >= 1e6 ? "about " + (n / 1e6).toFixed(1) + " million" : "about " + Math.round(n / 1000).toLocaleString("en") + ",000";
  let data, motion, net, loop = 0;

  async function load() {
    if (data) return;
    const get = f => fetch(f).then(r => { if (!r.ok) throw new Error(f); return r.json(); });
    [data, motion, net] = await Promise.all(["journey.json", "motion.json", "dqn.json"].map(get));
  }
  const stop = () => { cancelAnimationFrame(loop); loop = 0; };
  function run(step) {              // one animation loop at a time; step(seconds since the last frame)
    stop();
    let last = performance.now();
    const tick = now => { const dt = clamp((now - last) / 1000, 0, .05); last = now; loop = requestAnimationFrame(tick); step(dt); };
    loop = requestAnimationFrame(tick);
  }
  function fit(canvas) {            // the canvas at the screen's own resolution; returns its size in CSS pixels
    const w = canvas.clientWidth, h = canvas.clientHeight, d = Math.min(2, devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(h * d)) { canvas.width = Math.round(w * d); canvas.height = Math.round(h * d); }
    const g = canvas.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0);
    return { g, w, h };
  }

  /* ---------------------------------------------------------------- the recorded body */
  const ix = {}, LINKS = [];
  function links() {
    if (LINKS.length) return;
    motion.parts.forEach((p, i) => { ix[p] = i; });
    const add = (a, b, r, side) => LINKS.push({ a: ix[a], b: ix[b], r, side });
    add("LeftUpperLeg", "RightUpperLeg", .085, 0); add("Hips", "Spine", .115, 0); add("Spine", "Chest", .115, 0); add("Chest", "Head", .10, 0);
    add("LeftUpperArm", "RightUpperArm", .07, 0);
    for (const [s, side] of [["Left", -1], ["Right", 1]]) {
      add("Hips", s + "UpperLeg", .08, side); add(s + "UpperLeg", s + "LowerLeg", .075, side); add(s + "LowerLeg", s + "Foot", .055, side); add(s + "Foot", s + "Toe", .045, side);
      add(s + "UpperArm", s + "LowerArm", .05, side); add(s + "LowerArm", s + "Hand", .04, side);
    }
  }
  /** The pose at `t` seconds: the recording has 10 poses a second, a smooth curve runs through them. */
  function pose(ep, t) {
    const f = ep.frames, x = clamp(t * motion.hz, 0, f.length - 1), i = Math.floor(x), u = x - i;
    const p0 = f[Math.max(0, i - 1)], p1 = f[i], p2 = f[Math.min(f.length - 1, i + 1)], p3 = f[Math.min(f.length - 1, i + 2)], out = new Float32Array(p1.length);
    for (let k = 0; k < p1.length; k++) out[k] = .0005 * (2 * p1[k] + (p2[k] - p0[k]) * u + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * u * u + (3 * p1[k] - p0[k] - 3 * p2[k] + p3[k]) * u * u * u);
    return out;
  }
  const length = ep => (ep.frames.length - 1) / motion.hz;

  /** Seen from the player's right, slightly from the front and above. */
  function camera(w, h, zoom, tx, tz, turn = .5) {
    const s = h * zoom, c = Math.cos(turn), n = Math.sin(turn);
    return (x, y, z) => {
      const dx = x - tx, dz = z - tz, across = dz * c + dx * n, near = dx * c - dz * n, p = 9 / (9 - near);
      return [w * .56 + across * s * p, h * .84 - (y - near * .2) * s * p, near, s * p];
    };
  }
  function body(g, at, p, alpha) {
    const pts = []; for (let i = 0; i < 19; i++) pts.push(at(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]));
    const shade = side => side > 0 ? "#f1f4f6" : side < 0 ? "#79818b" : "#c3c9d0";
    g.lineCap = "round"; g.globalAlpha = alpha;
    const draw = LINKS.map(l => ({ l, near: (pts[l.a][2] + pts[l.b][2]) / 2 + l.side * .03 })).sort((a, b) => a.near - b.near);
    for (const { l } of draw) {
      const a = pts[l.a], b = pts[l.b], wide = 2 * l.r * a[3];
      g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.strokeStyle = "#0b0d10"; g.lineWidth = wide + 3; g.stroke();
      g.strokeStyle = shade(l.side); g.lineWidth = wide; g.stroke();
    }
    const n = pts[ix.Head], t = pts[ix.HeadTop], r = .115 * n[3], hx = n[0] + (t[0] - n[0]) * .72, hy = n[1] + (t[1] - n[1]) * .72;
    g.beginPath(); g.arc(hx, hy, r + 1.5, 0, 7); g.fillStyle = "#0b0d10"; g.fill(); g.beginPath(); g.arc(hx, hy, r, 0, 7); g.fillStyle = "#e3e7ea"; g.fill();
    g.globalAlpha = 1;
  }
  function ghost(g, at, p, alpha) {  // a past pose, as thin lines: the way movement was first photographed
    g.globalAlpha = alpha; g.strokeStyle = "#7de2ff"; g.lineWidth = 1.3; g.lineCap = "round"; g.beginPath();
    for (const l of LINKS) { const a = at(p[l.a * 3], p[l.a * 3 + 1], p[l.a * 3 + 2]), b = at(p[l.b * 3], p[l.b * 3 + 1], p[l.b * 3 + 2]); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); }
    g.stroke(); g.globalAlpha = 1;
  }
  function ground(g, at, tx, tz) {
    g.lineWidth = 1;
    for (let i = -9; i <= 9; i++) {
      const z = Math.round(tz) + i, a = at(tx - 4, 0, z), b = at(tx + 2.4, 0, z);
      g.strokeStyle = `rgba(255,255,255,${.11 * (1 - Math.abs(z - tz) / 10)})`; g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke();
    }
    for (let i = -4; i <= 2; i++) {
      const x = Math.round(tx) + i, a = at(x, 0, tz - 8), b = at(x, 0, tz + 6);
      g.strokeStyle = "rgba(255,255,255,.055)"; g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke();
    }
  }
  /** Plays a clip's recorded attempts one after another across the floor, leaving a trail of past poses. */
  class Player {
    constructor() { this.ox = this.oz = 0; this.trail = []; this.clip = null; this.attempt = 0; this.clock = 0; this.cam = null; }
    use(id) {
      if (this.id === id) return;
      const from = this.now;
      this.id = id; this.clip = motion.clips[id]; this.attempt = 0; this.n = 0; this.start(from);
    }
    start(from) {
      this.ep = this.clip.episodes[this.n % this.clip.episodes.length]; this.n++; this.attempt++; this.t = 0; this.rest = 0; this.last = -1;
      const f = this.ep.frames[0];
      if (from) { this.ox = from[0] - f[0] / 1000; this.oz = from[2] + .7 - f[2] / 1000; }
    }
    place(p) { const o = Float32Array.from(p); for (let i = 0; i < o.length; i += 3) { o[i] += this.ox; o[i + 2] += this.oz; } return o; }
    step(dt) {
      this.clock += dt; this.t += dt;
      const end = length(this.ep);
      if (this.t >= end) { this.t = end; this.rest += dt; if (this.rest > (this.ep.fell ? .7 : .15)) this.start(this.now); }
      this.now = this.place(pose(this.ep, this.t));
      if (this.clock - this.last > .2 || this.last < 0) { this.last = this.clock; this.trail.push({ p: this.now, at: this.clock }); }
      this.trail = this.trail.filter(x => this.clock - x.at < 3.4);
      const tx = this.now[0], tz = this.now[2];
      if (!this.cam) this.cam = [tx, tz];
      this.cam[0] += (tx - this.cam[0]) * Math.min(1, dt * 4); this.cam[1] += (tz - this.cam[1]) * Math.min(1, dt * 4);
    }
    draw(canvas, zoom) {
      const { g, w, h } = fit(canvas); g.clearRect(0, 0, w, h);
      if (!this.now) return;
      const at = camera(w, h, zoom, this.cam[0], this.cam[1]);
      ground(g, at, this.cam[0], this.cam[1]);
      for (const x of this.trail) { const age = this.clock - x.at; if (age > .12) ghost(g, at, x.p, .55 * (1 - age / 3.4)); }
      const b = this.now.length > 57 ? at(this.now[57], this.now[58], this.now[59]) : null;
      const ball = () => { const r = .115 * b[3]; g.beginPath(); g.arc(b[0], b[1], r, 0, 7); g.fillStyle = "#fff"; g.fill(); g.lineWidth = 2.5; g.strokeStyle = "#7de2ff"; g.stroke(); };
      if (b && b[2] < 0) ball();
      const s = at(this.now[0], 0, this.now[2]); g.beginPath(); g.ellipse(s[0], s[1], .42 * s[3], .12 * s[3], 0, 0, 7); g.fillStyle = "rgba(0,0,0,.5)"; g.fill();
      body(g, at, this.now, 1);
      if (b && b[2] >= 0) ball();
    }
  }

  /* ---------------------------------------------------------------- the six stages of training */
  const STAGES = [
    { id: "walk", name: "Walk", text: "It starts by falling. The reward pays for moving like a real walk and staying upright.", unit: "seconds an attempt lasts", clips: [[0, "walk0"], [2e6, "walk1"], [7e6, "walk1b"], [15e6, "walk2"], [30e6, "walk3"]] },
    { id: "steer", name: "Turn and stop", text: "It now follows commands: turn, start, stand still, and last for a whole match.", unit: "seconds an attempt lasts", clips: [[0, "steer1"], [30e6, "steer2"], [33.25e6, "steer3"]] },
    { id: "kick", name: "First kicks", text: "The walking network gets 12 new inputs for the ball. It learns passes, then harder shots.", unit: "kick score", clips: [[0, "kick0"], [24e6, "kick1"]] },
    { id: "match", name: "Match kicks", text: "Practice from the positions that really happen in a match.", unit: "kick score", clips: [[0, "kick1"], [9e6, "kick2"]] },
    { id: "flow", name: "Kick on the move", text: "Kick out of a walk and keep going, without stopping first.", unit: "kick score", clips: [[0, "kick2"], [2.5e6, "kick3"]] },
    { id: "continuous", name: "Keep improving", text: "Round after round. A new kicker replaces the old one only if it is clearly better.", unit: "kick score", clips: [[0, "kick3"], [12e6, "kick4"]] },
  ];
  const stageData = i => data.stages[STAGES[i].id];
  function readCurve(curve, step) {
    let k = curve.findIndex(p => p[0] >= step); if (k < 0) k = curve.length - 1;
    if (!k) return curve[0][1];
    const [a, b] = [curve[k - 1], curve[k]]; return a[1] + (b[1] - a[1]) * clamp((step - a[0]) / (b[0] - a[0]), 0, 1);
  }

  const chapters = [
    { name: "Learning", title: "How a body learned to play football", lead: () => `Nobody animated these movements. Over ${data.totals.runs} training runs it practised for ${data.totals.simulatedDays} simulated days, in ${data.totals.hours} hours of computer time.`,
      open(el) {
        el.innerHTML = `<div class="lab"><canvas role="img" aria-label="The recorded body at this point of the training"></canvas>
            <div class="say"><b></b><span></span></div>
            <div class="count"><div><b id="cSteps"></b><span>decisions practised</span></div><div><b id="cEps"></b><span>attempts</span></div><div><b id="cVal"></b><span id="cUnit"></span></div></div>
            <div class="outcome"></div></div>
          <div class="track" role="slider" tabindex="0" aria-label="Point in the training" aria-valuemin="0" aria-valuemax="600">
            ${STAGES.map((s, i) => { const d = stageData(i), top = s.unit === "kick score" ? 1 : 62, last = d.steps;
              const path = d.curve.map((p, k) => (k ? "L" : "M") + (p[0] / last * 100).toFixed(2) + " " + (72 - p[1] / top * 68).toFixed(2)).join("");
              return `<div class="stage"><svg viewBox="0 0 100 74" preserveAspectRatio="none" aria-hidden="true"><path d="${path}"/><path class="got" d="${path}"/></svg><b>${s.name}</b><small>${millions(d.steps)} decisions<br>${count(d.episodes)} attempts</small></div>`; }).join("")}
            <div class="head"></div></div>
          <div class="row"><button class="btn small" id="play"></button><span class="note">Drag along the curves to travel through the training. The movement is real: recorded from the networks saved at that point, falls included.</span></div>`;
        links();
        const track = q(".track", el), canvas = q("canvas", el), cells = qa(".stage", el), play = q("#play", el), player = new Player();
        let at = this.at || 0, playing = !calm(), shown = -1;
        const widths = () => cells.map(c => [c.offsetLeft, c.offsetWidth]);
        const paint = () => {
          this.at = at;
          const i = Math.min(5, Math.floor(at)), u = Math.min(1, at - i), s = STAGES[i], d = stageData(i), step = u * d.steps;
          const clip = s.clips.filter(c => step >= c[0]).pop()[1];
          player.use(clip);
          let steps = step, eps = d.episodes * u;
          for (let k = 0; k < i; k++) { steps += stageData(k).steps; eps += stageData(k).episodes; }
          const v = readCurve(d.curve, step);
          q("#cSteps", el).textContent = Math.round(steps / 1e4) * 1e4 ? (steps / 1e6).toFixed(1) + " million" : "0";
          q("#cEps", el).textContent = Math.round(eps / 1000).toLocaleString("en") + (eps > 500 ? ",000" : "");
          q("#cVal", el).textContent = s.unit === "kick score" ? v.toFixed(2) : v.toFixed(1) + " s";
          q("#cUnit", el).textContent = s.unit === "kick score" ? s.unit : i ? "average attempt" : "average attempt, standing included";
          if (shown !== i) { shown = i; q(".say b", el).textContent = s.name; q(".say span", el).textContent = s.text; cells.forEach((c, k) => c.classList.toggle("on", k === i)); }
          cells.forEach((c, k) => q(".got", c).style.clipPath = `inset(-8px ${k < i ? 0 : k > i ? 100 : (1 - u) * 100}% -8px 0)`);
          const [x, w] = widths()[i]; q(".head", el).style.left = x + u * w + "px";
          track.setAttribute("aria-valuenow", Math.round(at * 100)); track.setAttribute("aria-valuetext", `${s.name}, ${(steps / 1e6).toFixed(1)} million decisions`);
          const c = motion.clips[clip];
          q(".outcome", el).textContent = c.kind === "kick" ? (c.fallShare > .5 ? `Attempt ${player.attempt}: it falls before it can kick` : `Kick ${player.attempt}`)
            : c.fallShare > .5 ? `Attempt ${player.attempt}: ${player.rest && player.ep.fell ? "down again" : "asked to walk"}` : "Still on its feet";
        };
        const label = () => { play.textContent = playing ? "Pause" : at >= 5.999 ? "Play again" : "Play"; };
        const seek = e => { const r = track.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
          let i = cells.findIndex(c => x >= c.offsetLeft && x < c.offsetLeft + c.offsetWidth && y < c.offsetTop + c.offsetHeight); if (i < 0) i = x < 0 ? 0 : 5;
          at = clamp(i + clamp((x - cells[i].offsetLeft) / cells[i].offsetWidth, 0, .999), 0, 5.999); playing = false; label(); paint(); };
        track.addEventListener("pointerdown", e => { track.setPointerCapture(e.pointerId); seek(e); });
        track.addEventListener("pointermove", e => { if (track.hasPointerCapture(e.pointerId)) seek(e); });
        track.addEventListener("keydown", e => { const k = { ArrowRight: .05, ArrowLeft: -.05, PageDown: 1, PageUp: -1 }[e.key]; if (!k) return; e.preventDefault(); e.stopPropagation(); at = clamp(at + k, 0, 5.999); playing = false; label(); paint(); });
        play.onclick = () => { if (!playing && at >= 5.999) at = 0; playing = !playing; label(); };
        label(); paint();
        run(dt => { if (playing) { at = Math.min(5.999, at + dt / 11); if (at >= 5.999) { playing = false; label(); } } paint(); player.step(dt); player.draw(canvas, .345); });
      } },

    { name: "Architecture", title: "Two worlds: one plays, one learns", lead: () => "The match runs in Unity. The learning is written in Python. During training they talk to each other; afterwards the game needs no Python.",
      open(el) {
        const N = {
          match: { x: 40, y: 134, w: 170, h: 166, t: "Match", s: ["2 against 2", "24 × 16 m pitch"], d: "The pitch, the ball, the rules and four players. It tells everyone where things are.", f: [["2 v 2", "players"], ["3 min", "a match"]] },
          brain: { x: 290, y: 40, w: 200, h: 92, t: "Football brain", s: ["decides every 0.2 s"], d: "Chooses who attacks, who supports, and when to pass or shoot. It never touches the body: it only gives commands. These rules are written by hand, because they beat the learned ones.", f: [["0.2 s", "between decisions"], ["6", "options"]] },
          net: { x: 560, y: 180, w: 190, h: 92, t: "Movement networks", s: ["act every 0.1 s"], d: "Two neural networks, one that walks and one that kicks. Each reads the state of the whole body and answers with 42 muscle targets.", f: [["291", "inputs to walk"], ["303", "inputs to kick"], ["42", "outputs"]] },
          body: { x: 290, y: 306, w: 200, h: 122, t: "Physical body", s: ["14 parts, 109 kg"], d: "Motors in the joints pull the body and physics does the rest. If the balance is wrong, it falls.", f: [["14", "body parts"], ["50", "physics steps a second"]] },
          train: { x: 860, y: 70, w: 200, h: 112, t: "PPO trainer", s: ["our own Python file"], d: "Collects what the bodies tried, works out which attempts went better than expected, and improves the network a little.", f: [[data.ppo.buffer.toLocaleString("en"), "decisions per update"], [data.ppo.layers + " × " + data.ppo.hidden, "neurons"]] },
          file: { x: 860, y: 270, w: 200, h: 92, t: "Saved network", s: ["an ONNX file"], d: "The finished network as one file. Unity runs it by itself, so a match needs no Python at all.", f: [["0.9 MB", "each network"]] },
        };
        const W = {
          see: { d: "M210 190 C250 190 250 86 290 86", l: [[150, 126, "what it sees"]], every: 1.6, on: "play" },
          command: { d: "M490 86 C600 86 655 110 655 180", l: [[596, 96, "walk, turn, stand, kick"]], every: 1.6, on: "play" },
          act: { d: "M655 272 C655 340 570 366 490 366", l: [[622, 346, "42 muscle targets"]], every: .8, on: "both" },
          feel: { d: "M400 310 C400 226 470 226 560 226", l: [[412, 214, "posture, balance, ball"]], every: .8, on: "both" },
          world: { d: "M290 366 C180 366 125 350 125 300", l: [[146, 392, "the ball moves"]], every: .32, on: "play" },
          reward: { d: "M430 310 C430 6 700 6 960 70", l: [[640, 72, "attempts and rewards"]], every: .5, on: "learn" },
          better: { d: "M860 126 C790 126 700 130 700 180", l: [[772, 112, "improves"]], every: 2.4, on: "learn" },
          save: { d: "M960 182 L960 270", l: [[972, 232, "when it is good"]], every: 3.2, on: "learn" },
          load: { d: "M860 316 C780 316 720 310 720 272", l: [[776, 304, "loaded"]], every: 3.2, on: "play" },
        };
        el.innerHTML = `<div class="row between"><div class="seg" role="group" aria-label="Show"><button data-m="play">Playing a match</button><button data-m="learn">Training</button></div><span class="note">Click a part to see what it does. Shown eight times slower than real time.</span></div>
          <div class="machine"><svg viewBox="0 0 1100 460" role="group" aria-label="Architecture">
            <rect class="zone" x="16" y="8" width="764" height="440" rx="18"/><text class="zone-t" x="36" y="434">Unity, C#</text>
            <rect class="zone" x="832" y="8" width="256" height="440" rx="18"/><text class="zone-t" x="852" y="434">Python, PyTorch</text>
            ${Object.entries(W).map(([k, w]) => `<g data-wire="${k}"><path class="wire" d="${w.d}"/>${w.l.map(l => `<text class="wire-t" x="${l[0]}" y="${l[1]}">${l[2]}</text>`).join("")}</g>`).join("")}
            <g id="packets"></g>
            ${Object.entries(N).map(([k, n]) => `<g class="node" data-node="${k}" tabindex="0" role="button" aria-label="${n.t}"><rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="12"/><text x="${n.x + 18}" y="${n.y + 34}">${n.t}</text>${n.s.map((s, i) => `<text class="s" x="${n.x + 18}" y="${n.y + 57 + i * 20}">${s}</text>`).join("")}</g>`).join("")}
            <g pointer-events="none" fill="none" stroke="rgba(255,255,255,.35)"><rect x="58" y="226" width="134" height="60" rx="3"/><path d="M125 226V286"/><circle cx="125" cy="256" r="10"/></g>
            <g pointer-events="none"><circle cx="82" cy="244" r="4.5" fill="#fff"/><circle cx="106" cy="272" r="4.5" fill="#fff"/><circle cx="148" cy="240" r="4.5" fill="#79818b"/><circle cx="168" cy="268" r="4.5" fill="#79818b"/><circle cx="116" cy="262" r="2.8" fill="#7de2ff"/></g>
            <path id="mini" pointer-events="none" fill="none" stroke="#f1f4f6" stroke-width="4" stroke-linecap="round"/>
          </svg></div><div class="explain" aria-live="polite"></div>`;
        let mode = "play", packets = [], clock = 0;
        const paths = Object.fromEntries(Object.keys(W).map(k => [k, q(`[data-wire="${k}"] path`, el)])), next = {}, layer = q("#packets", el);
        const show = k => { const n = N[k]; qa(".node", el).forEach(x => x.classList.toggle("on", x.dataset.node === k));
          q(".explain", el).innerHTML = `<div><h2>${n.t}</h2><p>${n.d}</p></div><div class="facts">${n.f.map(f => `<div><b>${f[0]}</b><span>${f[1]}</span></div>`).join("")}</div>`; };
        const active = w => w.on === "both" || w.on === mode;
        const setMode = m => { mode = m; qa("[data-m]", el).forEach(b => b.setAttribute("aria-pressed", b.dataset.m === m));
          Object.entries(W).forEach(([k, w]) => q(`[data-wire="${k}"]`, el).classList.toggle("off", !active(w)));
          const idle = m === "play" ? ["train"] : ["match", "brain"]; qa(".node", el).forEach(x => x.classList.toggle("off", idle.includes(x.dataset.node)));
          packets.forEach(p => p.c.remove()); packets = []; show(m === "play" ? "brain" : "train"); };
        qa("[data-m]", el).forEach(b => { b.onclick = () => setMode(b.dataset.m); });
        qa(".node", el).forEach(x => { x.onclick = () => show(x.dataset.node); x.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(x.dataset.node); } }; });
        links();
        const mini = q("#mini", el), ep = motion.clips.steer3.episodes[0]; let walked = 0;
        const figure = () => { const p = pose(ep, walked), at = k => `${(446 + (p[k * 3 + 2] - p[2]) * 50 + (p[k * 3] - p[0]) * 16).toFixed(1)} ${(418 - p[k * 3 + 1] * 56).toFixed(1)}`;
          mini.setAttribute("d", LINKS.map(l => `M${at(l.a)}L${at(l.b)}`).join("") + `M${at(ix.Head)}L${at(ix.HeadTop)}`); };
        figure();
        setMode("play");
        if (!calm()) run(dt => {
          clock += dt; walked = (walked + dt) % length(ep); figure();
          for (const [k, w] of Object.entries(W)) if (active(w) && clock >= (next[k] ?? 0)) {
            next[k] = clock + w.every;
            const c = document.createElementNS("http://www.w3.org/2000/svg", "circle"); c.setAttribute("r", 4.5); c.setAttribute("class", "packet" + (w.on === "learn" || k === "load" ? "" : " w")); layer.append(c);
            packets.push({ c, path: paths[k], t: 0, len: paths[k].getTotalLength() });
          }
          packets = packets.filter(p => { p.t += dt / 1.3; if (p.t >= 1) { p.c.remove(); return false; } const a = p.path.getPointAtLength(p.t * p.len); p.c.setAttribute("cx", a.x); p.c.setAttribute("cy", a.y); return true; });
        });
      } },

    { name: "PPO", title: "PPO: try, compare, take a small step", lead: () => "This is a real PPO learning live in your browser. It chooses a direction and a power for each shot. Move the target and watch it learn again.",
      open(el) {
        el.innerHTML = `<div class="two"><div class="range"><canvas role="img" aria-label="Shots landing around a target you can move"></canvas></div>
          <div class="side"><ol class="steps4">
            <li><i>1</i><span><b>Try</b>64 shots, each a little different</span></li><li><i>2</i><span><b>Reward</b>closer to the target pays more</span></li>
            <li><i>3</i><span><b>Compare</b>blue shots beat the average, grey ones did not</span></li><li><i>4</i><span><b>Small step</b>lean toward the blue ones, at most ${data.ppo.clip * 100}% per update</span></li></ol>
          <div class="facts"><div><b id="pRound">0</b><span>rounds</span></div><div><b id="pReward">0%</b><span>reward</span></div><div><b id="pSpread">1.00</b><span>spread of the tries</span></div></div>
          <svg class="spark" viewBox="0 0 100 60" preserveAspectRatio="none" role="img" aria-label="Reward per round"><path/></svg>
          <div class="row"><button class="btn small" id="pPlay"></button><button class="btn small ghost" id="pAgain">Forget everything</button></div>
          <p class="note">The real trainer does the same with 42 muscle targets instead of 2 numbers: ${data.ppo.buffer.toLocaleString("en")} decisions per update, gone through ${data.ppo.epochs} times.</p></div></div>`;
        const canvas = q("canvas", el), li = qa(".steps4 li", el), N = 64, clip = data.ppo.clip;
        let rewards = [];
        const line = () => q(".spark path", el).setAttribute("d", rewards.map((v, i) => `${i ? "L" : "M"}${(i / Math.max(24, rewards.length - 1) * 100).toFixed(2)} ${(58 - v * 55).toFixed(2)}`).join(""));
        let target = [1.35, 2.5], p, shots = [], phase = 0, t = 0, playing = !calm(), from = null, round = 0;
        const normal = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
        const fresh = () => { p = { mu: [-1.1, 1.3], ls: [Math.log(.8), Math.log(.8)], m: [0, 0, 0, 0], v: [0, 0, 0, 0], t: 0 }; round = 0; phase = 0; t = 0; shots = []; rewards = []; line(); q("#pReward", el).textContent = "0%"; };
        const attempt = () => { const s = p.ls.map(Math.exp); shots = Array.from({ length: N }, () => { const a = [p.mu[0] + s[0] * normal(), p.mu[1] + s[1] * normal()], d = Math.hypot(a[0] - target[0], a[1] - target[1]); return { a, r: Math.exp(-d * d / 1.2) - .05 * d, d }; });
          const mean = shots.reduce((x, y) => x + y.r, 0) / N, sd = Math.sqrt(shots.reduce((x, y) => x + (y.r - mean) ** 2, 0) / N) + 1e-8; shots.forEach(x => { x.adv = (x.r - mean) / sd; }); shots.mean = mean; };
        const learn = () => {      // the clipped objective of training/ppo_trainer.py, one ratio per action, Adam, 8 passes
          const mu0 = [...p.mu], ls0 = [...p.ls]; from = { mu: mu0, s: ls0.map(Math.exp) };
          for (let e = 0; e < 8; e++) {
            const g = [0, 0, .005, .005];
            for (const { a, adv } of shots) for (let k = 0; k < 2; k++) {
              const z = (a[k] - p.mu[k]) / Math.exp(p.ls[k]), z0 = (a[k] - mu0[k]) / Math.exp(ls0[k]), ratio = Math.exp(-.5 * z * z - p.ls[k] + .5 * z0 * z0 + ls0[k]);
              if ((ratio > 1 + clip && adv > 0) || (ratio < 1 - clip && adv < 0)) continue;
              const w = ratio * adv / N; g[k] += w * z / Math.exp(p.ls[k]); g[2 + k] += w * (z * z - 1);
            }
            p.t++;
            for (let j = 0; j < 4; j++) { p.m[j] = .9 * p.m[j] + .1 * g[j]; p.v[j] = .999 * p.v[j] + .001 * g[j] * g[j];
              const s = .032 * (p.m[j] / (1 - .9 ** p.t)) / (Math.sqrt(p.v[j] / (1 - .999 ** p.t)) + 1e-5); if (j < 2) p.mu[j] += s; else p.ls[j - 2] = clamp(p.ls[j - 2] + s, Math.log(.13), Math.log(1)); }
          }
          round++;
        };
        const DUR = [.55, .35, .45, .45];
        const label = () => { q("#pPlay", el).textContent = playing ? "Pause" : "Play"; };
        const draw = () => {
          const { g, w, h } = fit(canvas), S = Math.min(w / 6.2, h / 4.6), X = x => w / 2 + x * S, Y = y => h - 30 - y * S; g.clearRect(0, 0, w, h);
          g.strokeStyle = "rgba(255,255,255,.06)"; g.lineWidth = 1;
          for (let r = 1; r <= 5; r++) { g.beginPath(); g.arc(X(0), Y(0), r * S, Math.PI, 0); g.stroke(); }
          g.fillStyle = "#fff"; g.beginPath(); g.arc(X(0), Y(0), 7, 0, 7); g.fill(); g.fillStyle = "#7f8690"; g.font = "13px Segoe UI, sans-serif"; g.fillText("the shooter", X(0) + 14, Y(0) + 4);
          for (const r of [30, 18, 5]) { g.beginPath(); g.arc(X(target[0]), Y(target[1]), r, 0, 7); g.strokeStyle = "rgba(255,255,255,.8)"; g.lineWidth = 1.6; if (r === 5) { g.fillStyle = "#fff"; g.fill(); } else g.stroke(); }
          const k = clamp(t / DUR[phase], 0, 1), ease = 1 - (1 - k) ** 3;
          shots.forEach((s, i) => {
            const u = phase === 0 ? clamp(k * 1.7 - i / N * .7, 0, 1) : 1; if (u <= 0) return;
            const x = X(s.a[0] * u), y = Y(s.a[1] * u), good = s.adv > 0, judged = phase >= 2;
            g.globalAlpha = phase === 3 ? (good ? 1 : .55) * (1 - ease * .75) : 1; g.beginPath(); g.arc(x, y, judged && good ? 5 : 4, 0, 7); g.fillStyle = !judged ? "#d5dae0" : good ? "#7de2ff" : "#4a5059"; g.fill(); g.globalAlpha = 1;
          });
          const mix = (a, b) => phase === 3 && from ? a + (b - a) * ease : b, m = [0, 1].map(i => mix(from?.mu[i], p.mu[i])), s = [0, 1].map(i => mix(from?.s[i], Math.exp(p.ls[i])));
          for (const n of [1, 2]) { g.beginPath(); g.ellipse(X(m[0]), Y(m[1]), s[0] * S * n, s[1] * S * n, 0, 0, 7); g.strokeStyle = `rgba(125,226,255,${n === 1 ? .75 : .3})`; g.lineWidth = 1.6; g.stroke(); }
        };
        canvas.addEventListener("pointerdown", e => { canvas.setPointerCapture(e.pointerId); aim(e); });
        canvas.addEventListener("pointermove", e => { if (canvas.hasPointerCapture(e.pointerId)) aim(e); });
        const aim = e => { const r = canvas.getBoundingClientRect(), S = Math.min(r.width / 6.2, r.height / 4.6); target = [clamp((e.clientX - r.left - r.width / 2) / S, -2.7, 2.7), clamp((r.height - 30 - (e.clientY - r.top)) / S, .5, 4)];
          p.ls = p.ls.map(x => Math.max(x, Math.log(.45))); if (calm()) draw(); };
        q("#pPlay", el).onclick = () => { playing = !playing; label(); }; q("#pAgain", el).onclick = () => { fresh(); attempt(); };
        fresh(); attempt(); label();
        run(dt => {
          if (playing) { t += dt * (round < 3 ? 1 : 2.6); if (t >= DUR[phase]) { t = 0; phase = (phase + 1) % 4; if (phase === 0) attempt(); if (phase === 1) { rewards.push(clamp(shots.mean, 0, 1)); if (rewards.length > 120) rewards.shift(); line(); } if (phase === 1) q("#pReward", el).textContent = Math.round(clamp(shots.mean, 0, 1) * 100) + "%"; if (phase === 3) learn(); } }
          li.forEach((x, i) => x.classList.toggle("on", i === phase));
          q("#pRound", el).textContent = round; q("#pSpread", el).textContent = ((Math.exp(p.ls[0]) + Math.exp(p.ls[1])) / 2).toFixed(2); draw();
        });
      } },

    { name: "DQN", title: "DQN: which move is worth the most?", lead: () => "This is our trained decision network, running here. Drag the players and the ball: it scores six moves for the white player and picks the best one it is allowed to make.",
      open(el) {
        const MOVES = ["Shoot", "Pass", "Dribble", "Support", "Defend", "Hold"], L = 12, H = 8;
        const SCENES = { "Attack": { ball: [1, 2.5], self: [0, 1.4], mate: [4.5, 6], opp1: [-1.5, 6.5], opp2: [1.5, 10] }, "Under attack": { ball: [1, -7], self: [-2, -3], mate: [3, 2], opp1: [1.6, -5.9], opp2: [-3, 2] }, "Ball far away": { ball: [0, 9], self: [0, -4], mate: [3, -6], opp1: [0, 7.6], opp2: [2, 2] } };
        let s = { ...SCENES.Attack };
        el.innerHTML = `<div class="two"><div class="board"><svg viewBox="-13.4 -8.7 26.8 17.4" role="group" aria-label="Pitch, attacking to the right">
            <defs><marker id="tip" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#7de2ff"/></marker></defs>
            <rect x="-12" y="-8" width="24" height="16" rx=".2" fill="#0b0e10" stroke="rgba(255,255,255,.3)" stroke-width=".07"/><path d="M0 -8V8M12 -2.5h.9v5h-.9M-12 -2.5h-.9v5h.9" fill="none" stroke="rgba(255,255,255,.3)" stroke-width=".07"/><circle r="2.2" fill="none" stroke="rgba(255,255,255,.18)" stroke-width=".07"/>
            <path id="plan" fill="none" stroke="#7de2ff" stroke-width=".13" stroke-dasharray=".35 .25" marker-end="url(#tip)"/>
            ${[["opp1", "Opponent", "#5b626c"], ["opp2", "Opponent", "#5b626c"], ["mate", "Teammate", "#c3c9d0"], ["self", "White player", "#ffffff"], ["ball", "Ball", "#7de2ff"]].map(([k, n, c]) =>
              `<g class="token" data-k="${k}" tabindex="0" role="button" aria-label="${n}, move with the arrow keys"><circle class="ring" r="${k === "ball" ? .75 : .85}" fill="transparent" stroke="transparent" stroke-width=".1"/><circle r="${k === "ball" ? .3 : .56}" fill="${c}"/>${k === "ball" ? "" : `<text y="${k === "self" ? -.85 : 1.3}" text-anchor="middle" style="font-size:.62px">${k === "self" ? "decides" : k === "mate" ? "teammate" : "opponent"}</text>`}</g>`).join("")}</svg></div>
          <div class="side"><div class="qbars">${MOVES.map(m => `<div class="q"><span>${m}</span><span class="bar"><i></i></span><span class="v"></span></div>`).join("")}</div>
            <p class="note">A score is the goal difference the network expects from that move; the bars compare the moves with each other. It learned from 770,000 decisions in 960 real matches: try a move, see what follows, correct the score.</p>
            <div class="row">${Object.keys(SCENES).map(k => `<button class="btn small ghost" data-s="${k}">${k}</button>`).join("")}</div></div></div>
          <div><h2 style="margin-bottom:12px">Goals per match behind our hand-written brain</h2><div class="gap">${[["Learned in a simulator", 1.34], ["32 rounds of real matches", 1.0], ["48 rounds", .69], ["80 rounds", .42]].map(([n, v], i) =>
            `<div class="g"><span>${n}</span><span class="bar"><i style="width:${v / 1.34 * 62}%;animation-delay:${i * .15}s"></i><span class="num">${v.toFixed(2)}</span></span></div>`).join("")}</div>
            <p class="note" style="margin-top:12px">Every step closed the gap, but it never closed fully. So the match uses the hand-written brain, and this network stays switched off.</p></div>`;
        const svg = q("svg", el), rows = qa(".q", el);
        const forward = x => { net.layers.forEach((l, n) => { const y = new Array(l.out); for (let o = 0; o < l.out; o++) { let v = l.b[o]; for (let i = 0; i < l.in; i++) v += l.w[o * l.in + i] * x[i]; y[o] = n < net.layers.length - 1 ? Math.max(0, v) : v; } x = y; }); return x; };
        const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
        const think = () => {     // positions are [across, along], the network's own frame (training/tactics/state.py)
          const near = Object.entries({ self: s.self, team: s.mate, opp1: s.opp1, opp2: s.opp2 }).map(([k, p]) => [k, dist(p, s.ball)]).sort((a, b) => a[1] - b[1])[0];
          const has = near[1] >= 1.2 ? 3 : near[0] === "self" ? 0 : near[0] === "team" ? 1 : 2, kick = dist(s.self, s.ball) <= 7, pass = dist(s.self, s.mate);
          const legal = [kick, kick && pass >= 3 && pass <= 14, kick, true, true, true], n = p => [p[0] / H, p[1] / L];
          const x = [...n(s.ball), 0, 0, ...n(s.self), 0, 0, ...n(s.mate), ...n(s.opp1), ...n(s.opp2), -s.self[0] / H, (L - s.self[1]) / (2 * L), ...[0, 1, 2, 3].map(i => +(i === has)), .5, 0, 0, 0, 1, 1, 1, ...legal.map(Number)].map(v => clamp(v, -1.5, 1.5));
          const v = forward(x); let best = 5; v.forEach((y, i) => { if (legal[i] && y > v[best]) best = i; });
          return { v, legal, best };
        };
        const paint = () => {
          for (const g of qa(".token", el)) { const p = s[g.dataset.k]; g.setAttribute("transform", `translate(${p[1]} ${p[0]})`); }
          const { v, legal, best } = think(), ok = v.filter((_, i) => legal[i]), lo = Math.min(...ok), span = Math.max(.02, v[best] - lo);
          rows.forEach((r, i) => { r.classList.toggle("best", i === best); r.classList.toggle("no", !legal[i]); q("i", r).style.width = legal[i] ? 6 + (v[i] - lo) / span * 94 + "%" : 0; q(".v", r).textContent = legal[i] ? (v[i] >= 0 ? "+" : "−") + Math.abs(v[i]).toFixed(3) : "not now"; });
          const b = s.ball, me = s.self, end = [[0, 12], s.mate, [b[0] * .8, Math.min(11.4, b[1] + 3)], [clamp(-b[0] * .7, -7, 7), Math.max(-11, b[1] - 1.5)], [b[0] * .4, (b[1] - 12) / 2], null][best], a = best < 3 ? b : me;
          q("#plan", el).setAttribute("d", end ? `M${me[1]} ${me[0]}${best < 3 ? `L${b[1]} ${b[0]}` : ""}L${end[1]} ${end[0]}` : ""); q("#plan", el).style.visibility = end && dist(a, end) > .8 ? "" : "hidden";
        };
        const put = (k, x, y) => { s[k] = [clamp(y, -7.6, 7.6), clamp(x, -11.6, 11.6)]; paint(); };
        qa(".token", el).forEach(g => {
          g.addEventListener("pointerdown", e => { g.setPointerCapture(e.pointerId); e.preventDefault(); g.focus({ preventScroll: true }); });
          g.addEventListener("pointermove", e => { if (!g.hasPointerCapture(e.pointerId)) return; const m = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse()); put(g.dataset.k, m.x, m.y); });
          g.addEventListener("keydown", e => { const d = { ArrowRight: [.5, 0], ArrowLeft: [-.5, 0], ArrowUp: [0, -.5], ArrowDown: [0, .5] }[e.key]; if (!d) return; e.preventDefault(); e.stopPropagation(); const p = s[g.dataset.k]; put(g.dataset.k, p[1] + d[0], p[0] + d[1]); });
        });
        qa("[data-s]", el).forEach(b => { b.onclick = () => { s = { ...SCENES[b.dataset.s] }; paint(); }; });
        paint();
      } },

    { name: "Improving", title: "Challenge the best, round after round", lead: () => `${data.rounds.length} times we trained a challenger and tested it against the best network so far. Most failed. The line climbs only when one was clearly better.`,
      open(el) {
        const R = data.rounds, W = 1100, H = 300, step = (W - 60) / R.length, wins = R.filter(r => r.result === "promoted").length, rise = 225 / wins, final = R.findIndex(r => r.round === 65 && r.skill === "kicker");
        let level = 0, line = "", marks = "";
        const words = { promoted: "clearly better, it takes over", kept: "not better", "not confirmed on fresh seeds": "looked better, but not on a second test", "refused in matches": "better in the drill, worse in real matches", "restored by hand": "set aside by us" };
        R.forEach((r, i) => {
          const x = 30 + i * step, y = 268 - level * rise;
          line += `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`;
          if (r.result === "promoted") { level++; const y2 = 268 - level * rise; line += `L${(x + step * .5).toFixed(1)} ${y2.toFixed(1)}`; marks += `<circle cx="${(x + step * .5).toFixed(1)}" cy="${y2.toFixed(1)}" r="4.5"/>`;
            if (i === final) marks += `<text x="${(x - 8).toFixed(1)}" y="${(y2 - 14).toFixed(1)}" text-anchor="end" style="fill:#eceef1">the kicker in the game</text>`; }
          else marks += `<line class="try ${r.result === "refused in matches" ? "match" : ""}" x1="${(x + step * .5).toFixed(1)}" x2="${(x + step * .5).toFixed(1)}" y1="${(y + 7).toFixed(1)}" y2="${(y + 22).toFixed(1)}"/>`;
          marks += `<rect class="hit" x="${x.toFixed(1)}" y="0" width="${step.toFixed(1)}" height="${H}"><title>Round ${r.round}, ${r.skill}: ${words[r.result] || r.result}</title></rect>`;
        });
        const n = t => R.filter(r => r.result === t).length;
        const arrow = `<svg viewBox="0 0 34 12" aria-hidden="true"><path d="M1 6h30M26 1l5 5-5 5"/></svg>`;
        el.innerHTML = `<div class="stairs"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${wins} of ${R.length} challengers took over"><g id="marks">${marks}</g><path class="line" d="${line}" pathLength="1" stroke-dasharray="1" stroke-dashoffset="0"/></svg></div>
          <div class="row"><span class="note">${wins} took over. ${n("kept")} were not better, ${n("not confirmed on fresh seeds")} failed a second test, and ${n("refused in matches")} (red) won the drill but played worse in real matches. Later winners were not clearly better in 320 matches, so the game keeps round 65.</span></div>
          <div class="changes"><div><h2>Kick off to the side</h2><div class="fromto"><s>45</s>${arrow}<b>0</b></div><p>Own goals from kick-offs, in 36 matches each. The ball is now played in front of a teammate standing at the side.</p></div>
            <div><h2>Meet the pass on time</h2><div class="fromto"><s>56%</s>${arrow}<b>85%</b></div><p>Kick-off passes that arrive. The receiver now starts moving when the ball will really get there.</p></div>
            <div><h2>Steadier movement</h2><div class="fromto"><s>0.19</s>${arrow}<b>0.08</b></div><p>Falls per player each minute, 320 matches each: new networks, always using their best action, not a random one near it.</p></div></div>`;
        const path = q(".line", el), items = qa("#marks > circle, #marks > .try, #marks > text", el), total = items.length;
        if (calm()) return;
        let t = 0; path.setAttribute("stroke-dashoffset", 1); items.forEach(x => { x.style.opacity = 0; });
        const len = path.getTotalLength(), xs = items.map(x => +(x.getAttribute("cx") || x.getAttribute("x1") || x.getAttribute("x")));
        run(dt => { t += dt / 4.5; const u = Math.min(1, t), at = path.getPointAtLength(u * len).x; path.setAttribute("stroke-dashoffset", 1 - u); items.forEach((x, i) => { if (xs[i] <= at + 1) x.style.opacity = 1; }); if (u >= 1) { items.forEach(x => { x.style.opacity = 1; }); stop(); } });
      } },

    { name: "Result", title: "What changed on the pitch", lead: () => `Two official tests of ${data.official.now.matches} matches each: the setup of 21 December and the one in the game today.`,
      open(el) {
        const a = data.official.before, b = data.official.now, pc = v => (v * 100).toFixed(1) + "%";
        const rows = [["Shots on target", "of all shots", "shotsOnTarget", 1, pc], ["Passes that arrive", "of all passes", "passCompletion", 1, pc], ["Kick score", "accuracy and power, 1 is perfect", "meanKickScore", 1, v => v.toFixed(2)],
          ["Kicks that touch the ball", "of all kicks", "kickTouchRate", 1, pc], ["Falls", "per player each minute, less is better", "fallsPerPlayerMinute", .25, v => v.toFixed(3)]];
        el.innerHTML = `<div class="moves">${rows.map(([n, s, k, top, f], i) => { const x = a[k] / top * 100, y = b[k] / top * 100, l = Math.min(x, y);
          return `<div class="m"><div><b>${n}</b><small>${s}</small></div><div class="rail2" style="--start:${x}%;--to:${y}%;--d:${i * .18}s;--from:${x < y ? "0%" : "100%"}"><i class="span" style="left:${l}%;width:${Math.abs(x - y)}%"></i><i class="was" style="left:${x}%"></i><i class="is"></i></div><div class="v"><s>${f(a[k])}</s>${f(b[k])}</div></div>`; }).join("")}</div>
          <div class="honest"><div><h2>Read it fairly</h2><p>Part of the gain in shots comes from holding back badly aimed ones. Goals went from ${a.goalsPerMatch.toFixed(1)} to ${b.goalsPerMatch.toFixed(1)} a match.</p></div>
            <div><h2>Not there yet</h2><p>Our target was 98% on every measure. Only touching the ball is that close. Players cannot get up by themselves, and they do not push each other.</p></div>
            <div><h2>See it live</h2><p style="margin-bottom:14px">All ${b.blocksPassed} official runs passed every check. Now watch a match.</p><a class="btn go" href="#/live">Open Live match</a></div></div>`;
      } },
  ];

  let host = null, at = 0;
  function go(i) {
    stop(); at = clamp(i, 0, chapters.length - 1);
    const c = chapters[at];
    host.innerHTML = `<nav class="chapters" aria-label="Chapters">${chapters.map((x, k) => `<button data-i="${k}" class="${k < at ? "done" : ""}" ${k === at ? 'aria-current="step"' : ""}>${x.name}</button>`).join("")}</nav>
      <header class="lead"><div><h1>${c.title}</h1><p>${c.lead()}</p></div><div class="turn"><button class="btn ghost" data-go="-1" ${at ? "" : "disabled"}>Back</button><button class="btn" data-go="1" ${at < chapters.length - 1 ? "" : "disabled"}>Next</button></div></header><section class="stack chapter"></section>`;
    qa("[data-i]", host).forEach(b => { b.onclick = () => go(+b.dataset.i); });
    qa("[data-go]", host).forEach(b => { b.onclick = () => go(at + +b.dataset.go); });
    c.open(q(".chapter", host));
  }
  const keys = e => {
    if (e.altKey || e.ctrlKey || e.metaKey || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
    if (e.key === "ArrowRight" && at < chapters.length - 1) go(at + 1); else if (e.key === "ArrowLeft" && at) go(at - 1);
  };
  return {
    async render(root) {
      host = document.createElement("div"); host.className = "story"; root.append(host);
      try { await load(); } catch (e) { host.innerHTML = `<div class="empty"><b>The page's data is missing</b>Run dashboard\\build_journey.py and dashboard\\record_motion.py, then reload.</div>`; return; }
      if (!host.isConnected) return;              // left while loading
      addEventListener("keydown", keys); go(at);
    },
    destroy() { stop(); removeEventListener("keydown", keys); },
  };
})();
