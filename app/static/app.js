// Introspective Perception demo frontend: Live (WebSocket), Replay, How it works, Results.
const $ = id => document.getElementById(id);
const EFFECTS = ["fog", "rain", "night", "glare", "blur"];
const FALLBACK_CODE = { normal: 0, caution: 1, critical: 2 };
const api = async (url, opts) => { const r = await fetch(url, opts); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); };

// ---------------- tabs ----------------
const tabInit = {};
document.querySelectorAll("nav button").forEach(b => b.onclick = () => showTab(b.dataset.tab));
function showTab(name) {
  document.querySelectorAll("nav button").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach(s => s.classList.toggle("active", s.id === "tab-" + name));
  if (!tabInit[name]) { tabInit[name] = true; ({ replay: initReplay, how: initHow, results: initResults })[name]?.(); }
  location.hash = name;
  window.dispatchEvent(new Event("resize"));
}

// ---------------- shared frame drawing ----------------
function drawFrame(cv, img, ov, show) {
  const ctx = cv.getContext("2d");
  ctx.drawImage(img, 0, 0, cv.width, cv.height);
  if (!ov) return;
  const sx = cv.width / 640, sy = cv.height / 360;
  if (show.zone && ov.zone_poly && ov.zone_poly.length > 2) {
    ctx.beginPath(); ov.zone_poly.forEach(([u, v], i) => i ? ctx.lineTo(u * sx, v * sy) : ctx.moveTo(u * sx, v * sy)); ctx.closePath();
    ctx.fillStyle = "rgba(56,189,248,.16)"; ctx.fill(); ctx.strokeStyle = "rgba(56,189,248,.8)"; ctx.lineWidth = 1.5; ctx.stroke();
  }
  ctx.font = "bold 11px -apple-system, sans-serif";
  if (show.det) for (const d of ov.dets) {
    if (d.conf < 0.25 && !d.phantom) continue;
    const [x1, y1, x2, y2] = d.box;
    ctx.strokeStyle = d.phantom ? "#e040fb" : "#60a5fa"; ctx.lineWidth = d.phantom ? 3 : 1.5;
    ctx.setLineDash(d.phantom ? [] : [4, 3]);
    ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy); ctx.setLineDash([]);
    ctx.fillStyle = ctx.strokeStyle; ctx.fillText((d.phantom ? "PHANTOM " : "") + d.conf.toFixed(2), x1 * sx + 2, y2 * sy + 11);
  }
  if (show.gt) for (const g of ov.gt) {
    const [x1, y1, x2, y2] = g.box;
    const col = g.status === "hit" ? "#22c55e" : g.status === "missed" ? "#ef4444" : "#f59e0b";
    ctx.strokeStyle = col; ctx.lineWidth = g.status === "missed" ? 3 : 2;
    ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
    const label = `${g.status === "missed" ? "MISSED " : ""}${g.kind} ${g.dist.toFixed(0)}m${g.hazard ? " · " + g.hazard : ""}`;
    const w = ctx.measureText(label).width + 6;
    ctx.fillStyle = col; ctx.fillRect(x1 * sx, Math.max(0, y1 * sy - 14), w, 14);
    ctx.fillStyle = "#000"; ctx.fillText(label, x1 * sx + 3, Math.max(11, y1 * sy - 3));
  }
}

function levelsText(lv) {
  const a = EFFECTS.filter(e => lv[e] > 0).map(e => `${e} ${lv[e].toFixed(2)}`);
  return a.length ? a.join(", ") : "clear";
}

// ---------------- LIVE ----------------
const live = { ws: null, state: null, hist: { risk: [], fail: [], fb: [], t: [] }, lastT: -1, sendTimer: null, ramp: null };
const HIST = 300;

function buildWeather() {
  $("lv-weather").innerHTML = EFFECTS.map(e => `<div class="wx"><span>${e}</span><input type="range" id="wx-${e}" min="0" max="1" step="0.01" value="0"><span id="wxv-${e}">0.00</span></div>`).join("");
  EFFECTS.forEach(e => $("wx-" + e).oninput = () => { stopRamp(); onWeather(); });
}
function weatherLevels() { return Object.fromEntries(EFFECTS.map(e => [e, +$("wx-" + e).value])); }
function onWeather() {
  EFFECTS.forEach(e => $("wxv-" + e).textContent = (+$("wx-" + e).value).toFixed(2));
  if (live.sendTimer) return;
  live.sendTimer = setTimeout(() => { live.sendTimer = null; send({ cmd: "levels", levels: weatherLevels() }); }, 80);
}
function stopRamp() { if (live.ramp) { clearInterval(live.ramp); live.ramp = null; $("lv-fog-ramp").textContent = "fog rolls in"; } }

function send(msg) { if (live.ws && live.ws.readyState === 1) live.ws.send(JSON.stringify(msg)); }

function connectLive() {
  const ws = new WebSocket(`ws://${location.host}/ws/live`);
  ws.binaryType = "blob";
  live.ws = ws;
  live.sync = true;  // adopt the simulator's weather/speed settings from the first frame
  ws.onmessage = ev => {
    if (typeof ev.data === "string") {
      const m = JSON.parse(ev.data);
      if (m.type === "status") onStatus(m); else if (m.type === "frame") live.state = m;
    } else if (live.state) {
      const st = live.state;
      createImageBitmap(ev.data).then(bmp => renderLive(st, bmp));
    }
  };
  ws.onclose = () => { setStatus("disconnected from server — retrying…", "error"); setTimeout(connectLive, 1500); };
}

function setStatus(msg, cls) { const el = $("lv-status"); el.textContent = msg; el.className = "status " + (cls || ""); }
function onStatus(m) {
  const running = ["loading", "ready", "warning"].includes(m.phase);
  $("lv-start").textContent = running ? "Stop simulator" : "Start simulator";
  $("lv-start").dataset.running = running ? "1" : "";
  setStatus(m.phase === "ready" ? "● simulator ready" : m.msg, m.phase === "ready" ? "ready" : m.phase === "error" || m.phase === "warning" ? "error" : "");
  if (m.phase === "loading") showMsg(m.msg + " …");
  if (m.phase === "stopped") showMsg("Press Start simulator to launch MetaDrive + YOLOv8n.");
  if (m.phase === "error") showMsg("Simulator error — see status panel.");
}
function showMsg(t) { const el = $("lv-overlay-msg"); el.innerHTML = t; el.classList.toggle("hidden", !t); }

function renderLive(s, bmp) {
  showMsg("");
  live.bmp = bmp;
  drawLiveFrame(s);
  $("lv-fail-badge").classList.toggle("hidden", !s.failure);
  const kmh = (s.speed_ms * 3.6).toFixed(0);
  $("lv-hud").innerHTML = [
    `t <b>${s.t}</b>`, `speed <b>${kmh} km/h</b>`, `braking zone <b>${s.zone.toFixed(1)} m</b>`,
    `GT in path <b>${s.n_relevant}</b>`, `detections <b>${s.n_det}</b>`,
    `missed <b class="${s.missed ? "bad" : ""}">${s.missed}</b>`, `phantoms <b class="${s.phantoms ? "bad" : ""}">${s.phantoms}</b>`,
    `weather <b>${levelsText(s.levels)}</b>`, `<span>${s.fps} fps</span>`,
  ].map(x => `<span>${x}</span>`).join("");
  // history (only for frames that advanced the sim, not weather re-renders)
  let h = live.hist;
  if (s.t < live.lastT) { resetLiveHistory(); h = live.hist; }
  if (s.advanced && s.t !== live.lastT) {
    h.risk.push(s.risk); h.fail.push(s.failure ? 1 : 0); h.fb.push(FALLBACK_CODE[s.fallback]); h.t.push(s.t);
    for (const k in h) if (h[k].length > HIST) h[k].shift();
    live.lastT = s.t;
  }
  drawLiveTimeline();
  drawGauge($("lv-gauge"), s.risk, s.thresholds.enter);
  const fb = $("lv-fallback"); fb.textContent = s.fallback.toUpperCase(); fb.className = "fallback " + s.fallback;
  $("lv-target").innerHTML = s.apply_fallback ? `cruise ${s.cruise_kmh.toFixed(0)} → <b>${s.target_kmh.toFixed(0)} km/h</b>` : `fallback not applied (cruise ${s.cruise_kmh.toFixed(0)} km/h)`;
  $("lv-play").textContent = s.playing ? "❚❚ Pause" : "▶ Play";
  $("lv-play").dataset.playing = s.playing ? "1" : "";
  $("lv-events").innerHTML = s.events.slice().reverse().map(e => `<div class="${e.kind}">t=${e.t} · ${e.text}</div>`).join("") +
    (s.crashed ? `<div class="crash">Episode ended by a collision — press New episode.</div>` : "");
  if (document.activeElement !== $("lv-seed")) $("lv-seed").value = s.seed;
  if (live.sync) {
    live.sync = false;
    EFFECTS.forEach(e => { $("wx-" + e).value = s.levels[e] || 0; $("wxv-" + e).textContent = (s.levels[e] || 0).toFixed(2); });
    $("lv-speed").value = s.cruise_kmh; $("lv-speed-val").textContent = s.cruise_kmh.toFixed(0);
  }
  $("lv-apply-fallback").checked = s.apply_fallback;
  $("lv-auto-hazards").checked = s.auto_hazards;
  if (s.monitor && s.monitor.choices) {
    const sel = $("lv-monitor"), key = s.monitor.choices.map(c => c.id).join();
    if (sel.dataset.key !== key) {
      sel.innerHTML = s.monitor.choices.map(c => `<option value="${c.id}">${c.label}</option>`).join(""); sel.dataset.key = key;
    }
    if (document.activeElement !== sel) sel.value = s.monitor.which;
  }
  // scenario caption / progress, and the weather sliders follow a running scenario
  $("lv-caption").textContent = s.caption || ""; $("lv-caption").classList.toggle("hidden", !s.caption);
  $("lv-progress").classList.toggle("hidden", !s.scenario);
  if (s.scenario) {
    $("lv-progress").firstElementChild.style.width = (s.scenario.progress * 100) + "%";
    EFFECTS.forEach(e => { $("wx-" + e).value = s.levels[e] || 0; $("wxv-" + e).textContent = (s.levels[e] || 0).toFixed(2); });
  }
  document.querySelectorAll(".scn").forEach(b => b.classList.toggle("active", !!s.scenario && b.dataset.id === s.scenario.id));
  $("lv-scn-stop").classList.toggle("hidden", !s.scenario);
  renderScore(s.warning_stats);
  if (s.advanced) pushSignals(s.signals);
}

function renderScore(w) {
  if (!w) return;
  const pct = v => v == null ? "—" : (v * 100).toFixed(0) + "%";
  $("lv-score").innerHTML = [
    [w.onsets, "failure onsets"], [w.onsets ? `${w.warned}/${w.onsets}` : "—", "warned in advance"],
    [w.mean_lead_s == null ? "—" : w.mean_lead_s.toFixed(1) + " s", "mean lead"], [pct(w.fallback_time), "time in fallback"],
  ].map(([v, k]) => `<div class="stat"><div class="v">${v}</div><div class="k">${k}</div></div>`).join("");
}

// "What the monitor sees": the detector-signal inputs as sparklines.
const SPARKS = [["max_conf", "max confidence", [0, 1]], ["mean_conf", "mean confidence", [0, 1]], ["top3_conf", "top-3 confidence", [0, 1]],
  ["conf_entropy", "confidence entropy", [0, 0.7]], ["n_det", "detections ≥ 0.25", null], ["n_uncertain", "uncertain (0.1–0.25)", null],
  ["centre_max_conf", "conf. straight ahead", [0, 1]], ["brightness", "image brightness", [0, 1]]];
const sig = {};
function buildSparks() {
  $("lv-signals").innerHTML = SPARKS.map(([k, label]) => `<div class="spark"><div class="k">${label}<b id="sv-${k}">—</b></div><canvas id="sp-${k}" height="34"></canvas></div>`).join("");
}
function pushSignals(v) {
  if (!v) return;
  for (const [k, , range] of SPARKS) {
    (sig[k] = sig[k] || []).push(v[k]); if (sig[k].length > 150) sig[k].shift();
    $("sv-" + k).textContent = Number.isInteger(v[k]) ? v[k] : v[k].toFixed(2);
    drawSpark($("sp-" + k), sig[k], 150, range, k === "brightness" ? "#fbbf24" : null);
  }
}

async function buildScenarios() {
  const list = await api("/api/scenarios");
  $("lv-scenarios").innerHTML = list.map(x => `<button class="scn" data-id="${x.id}"><b>${x.title}</b><span>${x.blurb}</span></button>`).join("");
  document.querySelectorAll(".scn").forEach(b => b.onclick = () => { resetLiveHistory(); stopRamp(); send({ cmd: "scenario", id: b.dataset.id }); });
}
function resetLiveHistory() { live.hist = { risk: [], fail: [], fb: [], t: [] }; live.lastT = -1; for (const k in sig) sig[k] = []; }
function liveShow() { return { gt: $("lv-show-gt").checked, det: $("lv-show-det").checked, zone: $("lv-show-zone").checked }; }
function drawLiveFrame(s) { if (live.bmp && s) drawFrame($("lv-canvas"), live.bmp, s.overlay, liveShow()); }
function drawLiveTimeline() {
  const h = live.hist;
  drawTimeline($("lv-timeline"), { risk: h.risk, fail: h.fail, fallback: h.fb, n: HIST, t0: h.t[0] || 0,
    onsets: findOnsets(h.fail, h.fb.map(x => x > 0)),
    enter: live.state ? live.state.thresholds.enter : [0.5, 0.75], xlabel: "sim step (0.1 s)" });
}

function drawGauge(cv, v, enter) {
  const ctx = cv.getContext("2d"), W = cv.width, H = cv.height, cx = W / 2, cy = H - 18, r = 82;
  ctx.clearRect(0, 0, W, H);
  const ang = x => Math.PI + x * Math.PI;
  const seg = (a, b, col) => { ctx.beginPath(); ctx.arc(cx, cy, r, ang(a), ang(b)); ctx.strokeStyle = col; ctx.lineWidth = 16; ctx.stroke(); };
  seg(0, enter[0], "rgba(34,197,94,.55)"); seg(enter[0], enter[1], "rgba(245,158,11,.6)"); seg(enter[1], 1, "rgba(239,68,68,.65)");
  const a = ang(Math.min(Math.max(v, 0), 1));
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(a) * (r - 4), cy + Math.sin(a) * (r - 4)); ctx.stroke();
  ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(cx, cy, 5, 0, 2 * Math.PI); ctx.fill();
  ctx.font = "bold 22px -apple-system, sans-serif"; ctx.textAlign = "center"; ctx.fillText(v.toFixed(2), cx, cy - 26);
  ctx.font = "11px -apple-system, sans-serif"; ctx.fillStyle = "#8b98a7"; ctx.fillText("risk (next 0.5 s)", cx, cy + 14);
}

function initLive() {
  buildWeather();
  buildSparks();
  buildScenarios();
  connectLive();
  $("lv-scn-stop").onclick = () => send({ cmd: "stop_scenario" });
  $("lv-start").onclick = () => send({ cmd: $("lv-start").dataset.running ? "stop" : "start" });
  $("lv-play").onclick = () => send({ cmd: $("lv-play").dataset.playing ? "pause" : "play" });
  $("lv-step").onclick = () => send({ cmd: "step" });
  $("lv-reset").onclick = () => { resetLiveHistory();
    send({ cmd: "reset", seed: +$("lv-seed").value, speed: +$("lv-speed").value, auto_hazards: $("lv-auto-hazards").checked }); };
  $("lv-speed").oninput = () => { $("lv-speed-val").textContent = $("lv-speed").value; send({ cmd: "speed", speed: +$("lv-speed").value }); };
  $("lv-apply-fallback").onchange = e => send({ cmd: "fallback", on: e.target.checked });
  $("lv-auto-hazards").onchange = e => send({ cmd: "auto_hazards", on: e.target.checked });
  $("lv-monitor").onchange = e => send({ cmd: "monitor", which: e.target.value });
  document.querySelectorAll(".hz").forEach(b => b.onclick = () => send({ cmd: "hazard", kind: b.dataset.kind }));
  $("lv-clear").onclick = () => { stopRamp(); EFFECTS.forEach(e => $("wx-" + e).value = 0); onWeather(); };
  $("lv-fog-ramp").onclick = () => {
    if (live.ramp) return stopRamp();
    $("lv-fog-ramp").textContent = "stop ramp";
    live.ramp = setInterval(() => {
      const s = $("wx-fog"); s.value = Math.min(1, +s.value + 0.02); onWeather();
      if (+s.value >= 0.9) stopRamp();
    }, 400);
  };
  ["lv-show-gt", "lv-show-det", "lv-show-zone"].forEach(id => $(id).onchange = () => drawLiveFrame(live.state));
  window.addEventListener("resize", () => { if ($("tab-live").classList.contains("active")) drawLiveTimeline(); });
  drawLiveTimeline();
  drawGauge($("lv-gauge"), 0, [0.5, 0.75]);
}

// ---------------- REPLAY ----------------
const rp = { root: null, eps: [], ep: null, key: null, i: 0, data: null, frame: null, img: null, timer: null, busy: false };

async function initReplay() {
  const roots = await api("/api/roots");
  $("rp-root").innerHTML = roots.map(r => `<option value="${r.name}">${r.name} (${r.episodes})</option>`).join("");
  const pref = roots.find(r => r.name === "dataset" && r.has_report) || roots.find(r => r.name === "pilot2") || roots[0];
  if (pref) $("rp-root").value = pref.name;
  $("rp-root").onchange = loadEpisodeList; $("rp-split").onchange = renderEpisodeList;
  $("rp-slider").oninput = () => showReplayFrame(+$("rp-slider").value);
  $("rp-prev").onclick = () => showReplayFrame(Math.max(0, rp.i - 1));
  $("rp-next").onclick = () => showReplayFrame(Math.min(rp.data.n - 1, rp.i + 1));
  $("rp-play").onclick = toggleReplayPlay;
  $("rp-timeline").onclick = e => { if (!rp.data) return; const r = e.target.getBoundingClientRect(); showReplayFrame(Math.max(0, Math.min(rp.data.n - 1, $("rp-timeline")._xToIndex(e.clientX - r.left)))); };
  ["rp-show-gt", "rp-show-det", "rp-show-zone"].forEach(id => $(id).onchange = drawReplayFrame);
  window.addEventListener("resize", () => { if (rp.data && $("tab-replay").classList.contains("active")) drawReplayTimeline(); });
  document.addEventListener("keydown", e => {
    if (!$("tab-replay").classList.contains("active") || !rp.data || e.target.tagName === "INPUT" && e.target.type !== "range") return;
    if (e.key === "ArrowRight") { showReplayFrame(Math.min(rp.data.n - 1, rp.i + 1)); e.preventDefault(); }
    if (e.key === "ArrowLeft") { showReplayFrame(Math.max(0, rp.i - 1)); e.preventDefault(); }
    if (e.key === " ") { toggleReplayPlay(); e.preventDefault(); }
  });
  await loadEpisodeList();
}

async function loadEpisodeList() {
  const root = $("rp-root").value;
  const eps = await api(`/api/episodes/${root}`);
  if (root !== $("rp-root").value) return;  // a later selection won the race
  rp.root = root; rp.eps = eps;
  const splits = [...new Set(rp.eps.map(e => e.split))];
  $("rp-split").innerHTML = `<option value="">all</option>` + splits.map(s => `<option>${s}</option>`).join("");
  renderEpisodeList();
  const first = rp.eps.find(e => e.split === "test_held_out" && e.seed === 702) || rp.eps.find(e => e.split === "test_held_out") || rp.eps[0];
  if (first) openEpisode(first);
}
function renderEpisodeList() {
  const sp = $("rp-split").value;
  $("rp-list").innerHTML = rp.eps.filter(e => !sp || e.split === sp).map(e =>
    `<div class="ep ${rp.key === e.split + "/" + e.name ? "active" : ""}" data-k="${e.split}/${e.name}">
      <div><div class="t">${e.monitor_trained_on_map ? "★ " : ""}seed ${e.seed} · ${e.schedule}</div><div class="muted">${e.split} · ${e.frames} frames · ${e.end.split("@")[0]}</div></div>
      <div class="fr"><span class="${e.failure_rate > 0.25 ? "fail" : ""}">${(e.failure_rate * 100).toFixed(0)}%</span><div class="muted">fail</div></div></div>`).join("");
  document.querySelectorAll("#rp-list .ep").forEach(el => el.onclick = () => openEpisode(rp.eps.find(e => e.split + "/" + e.name === el.dataset.k)));
}

async function openEpisode(e) {
  stopReplayPlay();
  rp.ep = e; rp.key = e.split + "/" + e.name; renderEpisodeList();
  $("rp-title").innerHTML = `<b>seed ${e.seed}</b> · ${e.schedule} · ${e.split} <span class="muted">computing monitor predictions…</span>`;
  rp.data = await api(`/api/episode/${rp.root}/${e.split}/${e.name}`);
  const d = rp.data, m = d.meta;
  $("rp-title").innerHTML = `<b>seed ${e.seed}</b> · ${m.schedule} · ${e.split} · ${m.ego_speed_kmh.toFixed(0)} km/h` +
    (d.monitor_trained_on_map ? ` <span class="tag prelim">★ monitor trained on this map</span>` : "");
  $("rp-slider").max = d.n - 1;
  const placed = (m.hazards_placed || []).filter(h => h.placed !== false && !["tow"].includes(h.kind));
  const fr = d.failure.reduce((a, b) => a + b, 0) / d.n, ws = d.warning_stats;
  $("rp-meta").innerHTML = `<b>Episode</b> ${rp.root}/${e.split}/${e.name} · end: ${m.end_reason} · failure rate ${(fr * 100).toFixed(1)}% ·
    hazards: ${placed.map(h => `${h.kind}@${h.t}`).join(", ") || "none"} · detector ${m.detector}.
    <span class="muted">Risk = live monitor (GRU, detector signals only) re-run on the stored frames; bands = the fallback it would have triggered.</span>
    <div class="row" style="margin-top:6px"><b>Warnings:</b>&nbsp;${ws.onsets} failure onsets, ${ws.warned} warned in advance` +
    (ws.mean_lead_s != null ? ` (mean lead ${ws.mean_lead_s.toFixed(1)} s)` : "") +
    ` · ${(ws.fallback_time * 100).toFixed(0)}% of the time in fallback` +
    (ws.failure_frames_covered != null ? ` · ${(ws.failure_frames_covered * 100).toFixed(0)}% of failure frames inside a warning` : "") + `</div>`;
  $("rp-legend").innerHTML = `<span><i class="sw line" style="background:var(--accent)"></i>risk (monitor)</span><span><i class="sw" style="background:rgba(239,68,68,.45)"></i>GT failure</span>` +
    `<span><i class="sw" style="background:rgba(245,158,11,.25)"></i>Caution</span><span><i class="sw" style="background:rgba(239,68,68,.18)"></i>Critical</span>` +
    `<span><i class="sw" style="background:var(--ok)"></i>warned onset</span><span><i class="sw" style="background:var(--bad)"></i>unwarned onset</span>` +
    EFFECTS.filter(x => d.levels[x].some(v => v > 0)).map(x => `<span><i class="sw line" style="background:${C.effects[x]}"></i>${x} level</span>`).join("");
  showReplayFrame(0);
}

function showReplayFrame(i) {
  if (!rp.data) return;
  rp.i = i; $("rp-slider").value = i; $("rp-frame-no").textContent = `${i} / ${rp.data.n - 1}`;
  drawReplayTimeline();
  const key = rp.key, url = `/api/episode/${rp.root}/${rp.ep.split}/${rp.ep.name}`;
  rp.busy = true;
  const img = new Image();
  const pImg = new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = `${url}/image/${i}.jpg`; });
  Promise.all([pImg, api(`${url}/frame/${i}`)]).then(([, f]) => {
    if (key !== rp.key || i !== rp.i) return;
    rp.img = img; rp.frame = f; drawReplayFrame();
  }).finally(() => { rp.busy = false; });
}
function drawReplayFrame() {
  const f = rp.frame; if (!f || !rp.img) return;
  drawFrame($("rp-canvas"), rp.img, f.overlay, { gt: $("rp-show-gt").checked, det: $("rp-show-det").checked, zone: $("rp-show-zone").checked });
  $("rp-fail-badge").classList.toggle("hidden", !f.failure);
  $("rp-hud").innerHTML = [`t <b>${f.t}</b>`, `speed <b>${(f.speed_ms * 3.6).toFixed(0)} km/h</b>`, `braking zone <b>${f.zone.toFixed(1)} m</b>`,
    `GT in path <b>${f.n_relevant}</b>`, `missed <b class="${f.missed ? "bad" : ""}">${f.missed}</b>`, `phantoms <b class="${f.phantoms ? "bad" : ""}">${f.phantoms}</b>`,
    `risk <b>${rp.data.risk[rp.i].toFixed(2)}</b>`, `weather <b>${levelsText(f.levels)}</b>`].map(x => `<span>${x}</span>`).join("");
}
function drawReplayTimeline() {
  const d = rp.data;
  drawTimeline($("rp-timeline"), { risk: d.risk, fail: d.failure, fallback: d.fallback, levels: d.levels, cursor: rp.i,
    onsets: d.onsets.map(o => ({ i: o.t, lead: o.lead })), enter: d.thresholds, xlabel: "frame" });
}
function toggleReplayPlay() { rp.timer ? stopReplayPlay() : startReplayPlay(); }
function startReplayPlay() {
  $("rp-play").textContent = "❚❚";
  rp.timer = setInterval(() => {
    if (rp.busy || !rp.data) return;
    if (rp.i >= rp.data.n - 1) return stopReplayPlay();
    showReplayFrame(rp.i + 1);
  }, 100);
}
function stopReplayPlay() { clearInterval(rp.timer); rp.timer = null; $("rp-play").textContent = "▶"; }

// ---------------- HOW IT WORKS ----------------
async function initHow() {
  const rows = [20, 30, 40, 50, 60].map(k => { const v = k / 3.6; return [k, Math.max(v * 1.5 + v * v / 8, 10)]; });
  $("how-zone-table").innerHTML = `<tr><th>speed</th>${rows.map(r => `<td>${r[0]} km/h</td>`).join("")}</tr><tr><th>zone</th>${rows.map(r => `<td>${r[1].toFixed(0)} m</td>`).join("")}</tr>`;
  try {
    const c = await api("/api/calibration");
    if (c.description) $("how-calib").textContent = "Calibration: " + c.description;
  } catch (e) { /* optional */ }
}

// ---------------- RESULTS ----------------
const rs = { root: null, data: null, poll: null };
const SPLIT_COL = { train: "#38bdf8", test_held_out: "#f59e0b", val: "#a78bfa", test_in_distribution: "#22c55e" };
const MODEL_COL = { "baseline: 1 - max confidence": "#8b98a7", "single-frame (logistic), all signals": "#a78bfa",
  "temporal (GRU, 8 frames), all signals": "#60a5fa", "single-frame (logistic), detector signals only": "#f472b6",
  "temporal (GRU, 8 frames), detector signals only": "#22c55e" };
const LIVE_MODEL = "temporal (GRU, 8 frames), detector signals only";

async function initResults() {
  const roots = await api("/api/roots");
  $("rs-root").innerHTML = roots.map(r => `<option value="${r.name}">${r.name}${r.has_report ? "" : r.has_stats ? " (stats only)" : " (no results yet)"}</option>`).join("");
  $("rs-root").value = (roots.find(r => r.name === "dataset" && r.has_report) || roots.find(r => r.name === "pilot2") || roots[0]).name;
  $("rs-root").onchange = loadResults;
  $("rs-retrain").onclick = startRetrain;
  $("rs-ep").onchange = drawResultTimeline;
  window.addEventListener("resize", () => { if (rs.data && $("tab-results").classList.contains("active")) drawResults(); });
  await loadResults();
  const st = await api("/api/retrain"); if (st.running) pollRetrain();
}

async function loadResults() {
  const root = $("rs-root").value;
  rs.root = root;
  const data = await api(`/api/results/${root}`);
  if (root !== $("rs-root").value) return;  // a later selection won the race
  rs.data = data; rs.sweeps = {};
  try { drawResults(); } catch (e) { console.error("results:", e); }
}

function drawResults() {
  const { stats, report, curves, live_monitor } = rs.data;
  // dataset / gate 1
  if (stats) {
    $("rs-stats").innerHTML = Object.entries(stats).filter(([, s]) => s && s.frames).map(([split, s]) => {
      const ok = s.failure_rate >= 0.05 && s.failure_rate <= 0.25;
      return `<div class="card-title" style="margin-top:6px">${split} <span class="${ok ? "pass" : "fail"}">${ok ? "Gate 1 ✓" : "outside 5–25%"}</span></div>
      <div class="statgrid">
        <div class="stat"><div class="v">${s.episodes}</div><div class="k">episodes</div></div>
        <div class="stat"><div class="v">${s.frames.toLocaleString()}</div><div class="k">frames</div></div>
        <div class="stat"><div class="v">${(s.failure_rate * 100).toFixed(1)}%</div><div class="k">frames with failure</div></div>
        <div class="stat"><div class="v">${(s.forecast_positive_rate_k * 100).toFixed(1)}%</div><div class="k">forecast positives (k=5)</div></div>
        <div class="stat"><div class="v">${(s.frames_with_phantom * 100).toFixed(1)}%</div><div class="k">frames with phantom</div></div>
        <div class="stat"><div class="v">${(s.failures_involving_hazard * 100).toFixed(0)}%</div><div class="k">failures involving a scripted hazard</div></div>
      </div>`; }).join("");
    const conds = [...new Set(Object.values(stats).flatMap(s => Object.keys(s.failure_rate_by_condition || {})))].sort();
    const splits = Object.keys(stats).filter(k => stats[k].failure_rate_by_condition);
    const cv = $("rs-cond"); cv.height_css = cv.height = Math.max(180, conds.length * (6 + 8 * splits.length) + 30);
    drawBars(cv, conds.map(c => ({ label: c, values: splits.map(s => (stats[s].failure_rate_by_condition[c] || [null])[0]) })),
      splits.map(s => SPLIT_COL[s] || "#ccc"), { labels: true, fmt: v => (v * 100).toFixed(0) + "%", left: 110 });
    $("rs-cond-legend").innerHTML = splits.map(s => `<span><i class="sw" style="background:${SPLIT_COL[s] || "#ccc"}"></i>${s}</span>`).join("") +
      `<span class="muted">"high" = level ≥ 0.5</span>`;
  } else {
    $("rs-cond-legend").innerHTML = "";
    $("rs-stats").innerHTML = `<div class="muted">No stats.json for this root yet (written by <code>scripts/dataset_stats.py</code> when the collection finishes).</div>`;
    setupCanvas($("rs-cond"));
  }
  // model table
  if (!report) {
    $("rs-table").innerHTML = `<div class="muted">No monitor report for this root yet. Retrain once it has train/ and test_held_out/ episodes.</div>`;
    $("rs-note").textContent = ""; ["rs-roc", "rs-coef", "rs-timeline"].forEach(id => setupCanvas($(id)));
    $("rs-ep").innerHTML = ""; $("rs-roc-legend").innerHTML = ""; $("rs-compare-card").classList.add("hidden");
    ["ox-sa", "ox-rc"].forEach(id => setupCanvas($(id))); $("ox-kv").innerHTML = ""; return;
  }
  $("rs-note").textContent = `— ${report.note}. Train: ${report.train.maps} maps / ${report.train.frames} frames; in-dist test ${report.tests.in_distribution.maps} maps; held-out weather ${report.tests.held_out_weather.maps} maps.`;
  const tests = ["in_distribution", "held_out_weather"];
  const best = Object.fromEntries(tests.map(t => [t, Math.max(...Object.values(report.results).map(r => r[t].AUROC))]));
  const cell = (r, t, k) => r[t][k] == null ? "—" : k === "mean_lead_frames" ? r[t][k].toFixed(1) : (k === "onsets_warned" ? (r[t][k] * 100).toFixed(0) + "%" : r[t][k].toFixed(3));
  $("rs-table").innerHTML = `<table class="res"><tr><th>model</th><th>in-dist AUROC</th><th>AUPRC</th><th>onsets warned</th><th>held-out AUROC</th><th>AUPRC</th><th>onsets warned</th><th>mean lead (frames)</th></tr>` +
    Object.entries(report.results).map(([m, r]) => `<tr class="${m === LIVE_MODEL ? "live" : ""}"><td>${m}</td>` +
      tests.map(t => `<td class="${r[t].AUROC === best[t] ? "best" : ""}">${cell(r, t, "AUROC")}</td><td>${cell(r, t, "AUPRC")}</td><td>${cell(r, t, "onsets_warned")}</td>`).join("") +
      `<td>${cell(r, "held_out_weather", "mean_lead_frames")}</td></tr>`).join("") + `</table>
    <div class="small muted" style="margin-top:6px">Positive rate: in-dist ${report.tests.in_distribution.positive_rate}, held-out ${report.tests.held_out_weather.positive_rate} (an uninformed model has AUPRC ≈ positive rate).
    "Onsets warned": failure onsets preceded by an alarm at a threshold giving 20% false alarms on training data.
    ${live_monitor ? `Live app uses: ${live_monitor.feature_set} GRU (window ${live_monitor.window}), trained on ${live_monitor.root}.` : ""}</div>`;
  // ROC
  const roc = Object.entries(curves.roc).filter(([k]) => k.endsWith("| held_out_weather"));
  drawLines($("rs-roc"), roc.map(([k, [x, y]]) => { const m = k.split(" | ")[0]; return { x, y, color: MODEL_COL[m] || "#ccc", width: m === LIVE_MODEL ? 3 : 1.5 }; }));
  $("rs-roc-legend").innerHTML = roc.map(([k]) => { const m = k.split(" | ")[0]; return `<span><i class="sw line" style="background:${MODEL_COL[m]}"></i>${m} (${report.results[m].held_out_weather.AUROC.toFixed(2)})</span>`; }).join("");
  // coefficients
  const lc = report.logistic_coefficients, feats = Object.keys(lc["all signals"]);
  drawBars($("rs-coef"), feats.map(f => ({ label: f, values: [lc["all signals"][f], lc["detector signals only"][f] ?? null] })),
    ["#38bdf8", "#f59e0b"], { labels: true, left: 110 });
  // episode timelines
  if (!$("rs-ep").options.length || $("rs-ep").dataset.root !== rs.root) {
    $("rs-ep").innerHTML = curves.episodes.map((e, i) => `<option value="${i}">${e.test} · seed ${e.seed} · ${e.schedule}</option>`).join("");
    $("rs-ep").dataset.root = rs.root;
    const i702 = curves.episodes.findIndex(e => e.seed === 702); if (i702 >= 0) $("rs-ep").value = i702;
  }
  drawResultTimeline();
  initExplorer(); drawExplorer(); drawCompare(); drawRQ1();
}

function drawResultTimeline() {
  const e = rs.data.curves.episodes[+$("rs-ep").value]; if (!e) return;
  const lm = rs.data.live_monitor, enter = lm && lm.thresholds && lm.root === rs.root ? lm.thresholds : [0.5, 0.75];
  const warn = e.p[LIVE_MODEL].map(v => v >= enter[0]);
  drawTimeline($("rs-timeline"), { risk: e.p[LIVE_MODEL], fail: e.fail, levels: e.levels, enter, xlabel: "frame",
    onsets: findOnsets(e.fail, warn) });
  $("rs-tl-legend").innerHTML = `<span><i class="sw line" style="background:var(--accent)"></i>GRU, detector signals only (live model)</span><span><i class="sw" style="background:rgba(239,68,68,.45)"></i>GT failure</span>` +
    EFFECTS.filter(x => e.levels[x].some(v => v > 0)).map(x => `<span><i class="sw line" style="background:${C.effects[x]}"></i>${x}</span>`).join("");
}

// ---- operating-point explorer (computed in the browser from curves.json) ----
// curves.json stores the baseline's scores under "baseline"; the report uses its full name
const probs = (e, model) => e.p[model] || e.p[model.split(":")[0]];
function forecast(fail, k = 5) { return fail.map((_, t) => fail.slice(t, t + k + 1).some(Boolean) ? 1 : 0); }

function opStats(eps, model, thr) {
  let tp = 0, fp = 0, pos = 0, neg = 0, alarm = 0, n = 0, trustedFail = 0, trusted = 0, failN = 0;
  const leads = [];
  for (const e of eps) {
    const p = probs(e, model), y = e._y || (e._y = forecast(e.fail));
    const a = p.map(v => v >= thr);
    for (let t = 0; t < p.length; t++) {
      n++; if (a[t]) alarm++; if (e.fail[t]) failN++;
      if (y[t]) { pos++; if (a[t]) tp++; } else { neg++; if (a[t]) fp++; }
      if (!a[t]) { trusted++; if (e.fail[t]) trustedFail++; }
    }
    for (const o of findOnsets(e.fail, a)) leads.push(o.lead);
  }
  const warned = leads.filter(l => l > 0);
  return { tpr: tp / Math.max(pos, 1), fpr: fp / Math.max(neg, 1), precision: tp / Math.max(tp + fp, 1), alarm: alarm / n,
    onsets: leads.length, warned: warned.length, warnedFrac: warned.length / Math.max(leads.length, 1),
    lead: warned.length ? warned.reduce((a, b) => a + b, 0) / warned.length / 10 : null,
    failRate: failN / n, trustedFailRate: trustedFail / Math.max(trusted, 1), coverage: trusted / n };
}

function riskCoverage(eps, model) {
  const fr = []; for (const e of eps) probs(e, model).forEach((v, t) => fr.push([v, e.fail[t]]));
  fr.sort((a, b) => a[0] - b[0]);
  const xs = [], ys = []; let cum = 0;
  fr.forEach(([, f], i) => { cum += f; if (i % Math.ceil(fr.length / 120) === 0 || i === fr.length - 1) { xs.push((i + 1) / fr.length); ys.push(cum / (i + 1)); } });
  return { x: xs, y: ys };
}

function initExplorer() {
  const models = Object.keys(rs.data.report.results);
  if ($("ox-model").dataset.root !== rs.root) {
    $("ox-model").innerHTML = models.map(m => `<option>${m}</option>`).join("");
    $("ox-model").value = models.includes(LIVE_MODEL) ? LIVE_MODEL : models[0];
    $("ox-model").dataset.root = rs.root;
    const lm = rs.data.live_monitor;
    if (lm && lm.thresholds && lm.root === rs.root) $("ox-thr").value = lm.thresholds[0];  // the live Caution threshold
    rs.sweeps = {};
  }
  ["ox-model", "ox-test"].forEach(id => $(id).onchange = drawExplorer);
  $("ox-thr").oninput = drawExplorer;
}

function drawExplorer() {
  const model = $("ox-model").value, test = $("ox-test").value, thr = +$("ox-thr").value;
  const eps = rs.data.curves.episodes.filter(e => e.test === test);
  $("ox-thr-v").textContent = thr.toFixed(2);
  const st = opStats(eps, model, thr);
  const pct = v => (v * 100).toFixed(1) + "%";
  $("ox-kv").innerHTML = [
    ["failure onsets warned in advance", `${st.warned}/${st.onsets} (${pct(st.warnedFrac)})`],
    ["mean warning lead", st.lead == null ? "—" : st.lead.toFixed(2) + " s"],
    ["time in alarm (availability cost)", pct(st.alarm)],
    ["forecast recall (TPR)", pct(st.tpr)], ["false-alarm rate (FPR)", pct(st.fpr)], ["precision", pct(st.precision)],
    ["failure rate, all frames", pct(st.failRate)],
    ["failure rate, frames trusted (no alarm)", `${pct(st.trustedFailRate)} <span class="delta ${st.trustedFailRate < st.failRate ? "up" : "down"}">(${((st.trustedFailRate / Math.max(st.failRate, 1e-9) - 1) * 100).toFixed(0)}%)</span>`],
  ].map(([k, v]) => `<span>${k}</span><span>${v}</span>`).join("");
  // curves for every model (cached per test set)
  const key = test;
  if (!rs.sweeps[key]) {
    rs.sweeps[key] = {};
    for (const m of Object.keys(rs.data.report.results)) {
      const thrs = Array.from({ length: 49 }, (_, i) => 0.99 - i * 0.02).concat([0]);
      const pts = thrs.map(t => opStats(eps, m, t));
      rs.sweeps[key][m] = { sa: { x: [0, ...pts.map(p => p.alarm)], y: [0, ...pts.map(p => p.warnedFrac)] }, rc: riskCoverage(eps, m) };
    }
  }
  const sw = rs.sweeps[key], models = Object.keys(sw);
  const line = (m, k) => ({ ...sw[m][k], color: MODEL_COL[m] || "#ccc", width: m === model ? 3 : 1.3 });
  drawLines($("ox-sa"), [...models.map(m => line(m, "sa")), { x: [st.alarm], y: [st.warnedFrac], color: MODEL_COL[model], dot: 6 }],
    { xlabel: "time in alarm", ylabel: "onsets warned", pct: true });
  const ymax = Math.min(1, Math.ceil(st.failRate * 1.6 * 20) / 20 || 0.2);
  drawLines($("ox-rc"), [...models.map(m => line(m, "rc")), { x: [0, 1], y: [st.failRate, st.failRate], color: "#8b98a7", width: 1 },
    { x: [st.coverage], y: [st.trustedFailRate], color: MODEL_COL[model], dot: 6 }],
    { xlabel: "coverage (share of frames trusted)", ylabel: "failure rate of trusted frames", ymax, noDiag: true });
  $("ox-legend").innerHTML = models.map(m => `<span><i class="sw line" style="background:${MODEL_COL[m]}"></i>${m}</span>`).join("") +
    `<span class="muted">grey line: failure rate with no monitor · dot: chosen threshold</span>`;
}

async function drawCompare() {
  const card = $("rs-compare-card");
  if (rs.root === "pilot2") { card.classList.add("hidden"); return; }
  let pilot;
  try { pilot = (await api("/api/results/pilot2")).report; } catch (e) { pilot = null; }
  const cur = rs.data.report;
  if (!pilot || !cur) { card.classList.add("hidden"); return; }
  card.classList.remove("hidden");
  const d = (a, b) => { const x = b - a; return `<span class="delta ${x >= 0 ? "up" : "down"}">${x >= 0 ? "+" : ""}${x.toFixed(3)}</span>`; };
  $("rs-compare").innerHTML = `<table class="res"><tr><th>model</th><th>in-dist AUROC: pilot → ${rs.root}</th><th>Δ</th><th>held-out AUROC: pilot → ${rs.root}</th><th>Δ</th></tr>` +
    Object.keys(cur.results).filter(m => pilot.results[m]).map(m => {
      const a = pilot.results[m], b = cur.results[m];
      return `<tr class="${m === LIVE_MODEL ? "live" : ""}"><td>${m}</td><td>${a.in_distribution.AUROC.toFixed(3)} → <b>${b.in_distribution.AUROC.toFixed(3)}</b></td><td>${d(a.in_distribution.AUROC, b.in_distribution.AUROC)}</td>
        <td>${a.held_out_weather.AUROC.toFixed(3)} → <b>${b.held_out_weather.AUROC.toFixed(3)}</b></td><td>${d(a.held_out_weather.AUROC, b.held_out_weather.AUROC)}</td></tr>`; }).join("") +
    `</table><div class="small muted" style="margin-top:6px">Pilot: ${pilot.train.frames.toLocaleString()} training frames, 5 in-dist test maps cut from the train split.
    ${rs.root}: ${cur.train.frames.toLocaleString()} training frames, dedicated in-distribution test split (${cur.tests.in_distribution.maps} maps).</div>`;
}

// ---- RQ1 signal comparison + latency ----
async function drawRQ1() {
  let d;
  try { d = await api(`/api/rq1/${rs.root}`); } catch (e) { d = { report: null, latency: null }; }
  rs.rq1 = d;
  const r = d.report;
  $("rq1-empty").classList.toggle("hidden", !!r); $("rq1-body").classList.toggle("hidden", !r);
  if (r) {
    const single = Object.entries(r.single);
    drawBars($("rq1-single"), single.map(([n, v]) => ({ label: n.replace(" (raw confidence)", ""), values: [v.in_distribution.AUROC, v.held_out_weather.AUROC] })),
      ["#38bdf8", "#f59e0b"], { labels: true, left: 200, max: 1, ticks: [0, 0.5, 1], fmt: v => v.toFixed(2), chance: 0.5 });
    const learned = Object.entries(r.learned);
    const cv = $("rq1-learned"); cv.height_css = cv.height = Math.max(230, learned.length * 24 + 30);
    drawBars(cv, learned.map(([n, e]) => ({ label: n.replace(" (conf + mc + ens + maha)", "").replace(" (uncertainty + image_stats)", ""),
      values: [e.gru.held_out_weather.AUROC.mean, e.logistic.held_out_weather.AUROC] })),
      ["#22c55e", "#a78bfa"], { labels: true, left: 200, max: 1, ticks: [0, 0.5, 1], fmt: v => v.toFixed(2), chance: 0.5,
        err: learned.map(([, e]) => [e.gru.held_out_weather.AUROC.std, null]) });
    const best = Math.max(...learned.map(([, e]) => e.gru.held_out_weather.AUROC.mean));
    const pm = x => `${x.mean.toFixed(3)} <span class="muted">± ${x.std.toFixed(3)}</span>`;
    $("rq1-table").innerHTML = `<table class="res"><tr><th>signal set (+ ego speed)</th><th>GRU in-dist AUROC</th><th>GRU held-out AUROC</th><th>held-out AUPRC</th><th>onsets warned</th><th>lead (frames)</th><th>LR held-out</th></tr>` +
      learned.map(([n, e]) => { const g = e.gru; return `<tr><td>${n}</td><td>${pm(g.in_distribution.AUROC)}</td>
        <td class="${g.held_out_weather.AUROC.mean === best ? "best" : ""}">${pm(g.held_out_weather.AUROC)}</td><td>${pm(g.held_out_weather.AUPRC)}</td>
        <td>${(g.held_out_weather.onsets_warned.mean * 100).toFixed(0)}%</td><td>${g.held_out_weather.mean_lead_frames.mean.toFixed(1)}</td>
        <td>${e.logistic.held_out_weather.AUROC.toFixed(3)}</td></tr>`; }).join("") +
      `</table><div class="small muted" style="margin-top:6px">${r.train_frames.toLocaleString()} training frames; ${r.seeds} GRU seeds per row.
       "Onsets warned" at a threshold giving 20% false alarms on training frames. The live app still runs the cheap-signal GRU.</div>`;
  }
  const L = d.latency;
  if (!L) { $("lat-body").innerHTML = `<div class="muted small">Run <code>scripts/benchmark_introspection.py</code> to measure.</div>`; return; }
  const hooks = Math.max(0, L.T8_K3.detector_ms - L.detector_only.median_ms);
  const rows = [["YOLOv8n detector alone (not counted)", L.detector_only.median_ms, "#8b98a7"],
    ["hooks (feature capture)", hooks, "#60a5fa"], ["MC dropout ×8 + ensemble ×3 heads (batched)", L.T8_K3.heads_ms, "#38bdf8"],
    ["signal statistics + Mahalanobis", L.T8_K3.signals_ms, "#a78bfa"], ["cheap signals + GRU update", L.cheap_signals_ms + L.gru_update_ms, "#22c55e"]];
  const added = hooks + L.T8_K3.heads_ms + L.T8_K3.signals_ms + L.cheap_signals_ms + L.gru_update_ms;
  const addedT4 = Math.max(0, L.T4_K3.detector_ms - L.detector_only.median_ms) + L.T4_K3.added_ms + L.cheap_signals_ms + L.gru_update_ms;
  $("lat-body").innerHTML = `<div class="statgrid">
      <div class="stat"><div class="v ${added <= 10 ? "pass" : "fail"}">${added.toFixed(1)} ms</div><div class="k">added per frame, default (8 MC passes, 3 heads)</div></div>
      <div class="stat"><div class="v ${addedT4 <= 10 ? "pass" : "fail"}">${addedT4.toFixed(1)} ms</div><div class="k">added with 4 MC passes</div></div>
      <div class="stat"><div class="v">10 ms</div><div class="k">budget (proposal, one consumer GPU)</div></div>
      <div class="stat"><div class="v">${L.detector_only.median_ms.toFixed(1)} ms</div><div class="k">detector alone (${L.device.toUpperCase()}, M1)</div></div></div>
    <div class="kv" style="max-width:560px">${rows.map(([k, v, c]) => `<span><i class="sw" style="background:${c}"></i>${k}</span><span>${v.toFixed(2)} ms</span>`).join("")}</div>
    <div class="small muted" style="margin-top:6px">Median over ${L.frames} held-out frames on the Apple M1's integrated GPU (MPS); NMS runs on the CPU. Last-layer MC dropout and a last-layer
      ensemble keep the cost low (the proposal's mitigation); not measured on a CUDA GPU.</div>`;
}

async function startRetrain() {
  if (!confirm(`Retrain the preliminary monitor on data/${rs.root}?\n\nThis rewrites data/${rs.root}/preliminary_monitor/ and models/monitor_prelim*.pt (the live monitor reloads automatically).`)) return;
  try { await api(`/api/retrain/${rs.root}`, { method: "POST" }); pollRetrain(); }
  catch (e) { $("rs-retrain-status").textContent = "✗ " + e.message; }
}
function pollRetrain() {
  $("rs-log").classList.remove("hidden"); $("rs-retrain").disabled = true;
  clearInterval(rs.poll);
  rs.poll = setInterval(async () => {
    const s = await api("/api/retrain");
    $("rs-log").textContent = s.log.join("\n"); $("rs-log").scrollTop = 1e9;
    $("rs-retrain-status").textContent = s.running ? `training on ${s.root}…` : s.returncode === 0 ? `✓ retrained on ${s.root}` : `✗ failed (exit ${s.returncode})`;
    if (!s.running) { clearInterval(rs.poll); $("rs-retrain").disabled = false; if (s.returncode === 0) loadResults(); }
  }, 1000);
}

// ---------------- boot ----------------
initLive();
const tabFromHash = () => { const t = (location.hash || "#live").slice(1); return ["live", "replay", "how", "results"].includes(t) ? t : "live"; };
window.addEventListener("hashchange", () => showTab(tabFromHash()));
showTab(tabFromHash());
