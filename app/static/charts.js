// Tiny canvas charts (no external dependencies, so the demo also works offline).
const C = {
  grid: "#2a3542", axis: "#8b98a7", text: "#cbd5e1", accent: "#38bdf8", bad: "#ef4444", warn: "#f59e0b", ok: "#22c55e",
  effects: { fog: "#cbd5e1", rain: "#60a5fa", night: "#a78bfa", glare: "#fbbf24", blur: "#f472b6" },
};

function setupCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || cv.parentElement.clientWidth;
  const h = cv.height_css || (cv.height_css = cv.height);
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = h + "px";
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "11px -apple-system, sans-serif";
  return { ctx, W: w, H: h };
}

// Risk timeline: risk line over failure shading and fallback bands; optional condition-level strip below.
// o = {risk, fail, fallback?, levels?, n?, t0?, cursor?, enter?: [c, k], xlabel?}
function drawTimeline(cv, o) {
  const { ctx, W, H } = setupCanvas(cv);
  const hasLv = o.levels && Object.keys(o.levels).length;
  const L = 34, R = 10, T = 8, B = 20;
  const lvH = hasLv ? 44 : 0, gap = hasLv ? 12 : 0;
  const ph = H - T - B - lvH - gap;
  const n = Math.max(o.n || o.risk.length, 2);
  const X = i => L + (i / (n - 1)) * (W - L - R);
  const Y = v => T + (1 - v) * ph;
  const bw = Math.max((W - L - R) / (n - 1), 1);
  // fallback bands
  if (o.fallback) for (let i = 0; i < o.fallback.length; i++) {
    const f = o.fallback[i];
    if (f > 0) { ctx.fillStyle = f === 2 ? "rgba(239,68,68,.18)" : "rgba(245,158,11,.22)"; ctx.fillRect(X(i) - bw / 2, T, bw + .5, ph); }
  }
  // failures
  for (let i = 0; i < o.fail.length; i++) if (o.fail[i]) {
    ctx.fillStyle = "rgba(239,68,68,.45)"; ctx.fillRect(X(i) - bw / 2, T + ph * 0.0, bw + .5, ph);
  }
  // grid
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1; ctx.fillStyle = C.axis; ctx.textAlign = "right";
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(W - R, Y(v)); ctx.stroke(); ctx.fillText(v.toFixed(2), L - 4, Y(v) + 4);
  }
  if (o.enter) {
    ctx.setLineDash([5, 4]);
    o.enter.forEach((v, k) => { ctx.strokeStyle = k ? C.bad : C.warn; ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(W - R, Y(v)); ctx.stroke(); });
    ctx.setLineDash([]);
  }
  // risk line
  ctx.strokeStyle = C.accent; ctx.lineWidth = 2; ctx.beginPath();
  o.risk.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)))); ctx.stroke();
  // failure onsets: green bracket = warning run before the onset (lead), red triangle = no warning
  for (const on of o.onsets || []) {
    const x = X(on.i);
    if (on.lead > 0) {
      ctx.strokeStyle = C.ok; ctx.lineWidth = 3; ctx.beginPath();
      ctx.moveTo(X(on.i - on.lead), T + 4); ctx.lineTo(x, T + 4); ctx.lineTo(x, T + 12); ctx.stroke();
    } else {
      ctx.fillStyle = C.bad; ctx.beginPath(); ctx.moveTo(x - 5, T); ctx.lineTo(x + 5, T); ctx.lineTo(x, T + 9); ctx.fill();
    }
  }
  // x labels
  ctx.fillStyle = C.axis; ctx.textAlign = "center";
  const t0 = o.t0 || 0, step = niceStep(n / 6);
  for (let i = Math.ceil(t0 / step) * step - t0; i < n; i += step) ctx.fillText(String(i + t0), X(i), H - 6);
  if (o.xlabel) { ctx.textAlign = "right"; ctx.fillStyle = C.axis; ctx.fillText(o.xlabel, W - R - 2, T + 11); }
  // condition levels
  if (hasLv) {
    const y0 = T + ph + gap, YL = v => y0 + (1 - v) * lvH;
    ctx.strokeStyle = C.grid; ctx.strokeRect(L, y0, W - L - R, lvH);
    ctx.fillStyle = C.axis; ctx.textAlign = "right"; ctx.fillText("level", L - 4, y0 + 10);
    for (const [e, arr] of Object.entries(o.levels)) {
      if (!arr.some(v => v > 0)) continue;
      ctx.strokeStyle = C.effects[e] || C.text; ctx.lineWidth = 1.8; ctx.beginPath();
      arr.forEach((v, i) => (i ? ctx.lineTo(X(i), YL(v)) : ctx.moveTo(X(i), YL(v)))); ctx.stroke();
    }
  }
  if (o.cursor != null) {
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(o.cursor), T); ctx.lineTo(X(o.cursor), H - B); ctx.stroke();
  }
  cv._xToIndex = px => Math.round(((px - L) / (W - L - R)) * (n - 1));
}

function niceStep(x) {
  const p = Math.pow(10, Math.floor(Math.log10(Math.max(x, 1))));
  for (const m of [1, 2, 5, 10]) if (m * p >= x) return m * p;
  return 10 * p;
}

// Line chart in [0,1]^2 (ROC). series: [{x, y, color, width, dash, label}]
function drawLines(cv, series, o = {}) {
  const { ctx, W, H } = setupCanvas(cv);
  const L = 40, R = 12, T = 10, B = 32;
  const side = Math.min(W - L - R, H - T - B);
  const ymax = o.ymax || 1;
  const X = v => L + v * side, Y = v => T + (1 - Math.min(v, ymax) / ymax) * side;
  ctx.strokeStyle = C.grid; ctx.fillStyle = C.axis; ctx.textAlign = "center";
  const pct = o.ymax || o.pct;
  for (const v of [0, .2, .4, .6, .8, 1]) {
    ctx.beginPath(); ctx.moveTo(X(v), Y(0)); ctx.lineTo(X(v), Y(ymax)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(X(0), Y(v * ymax)); ctx.lineTo(X(1), Y(v * ymax)); ctx.stroke();
    ctx.fillText(pct ? (v * 100).toFixed(0) + "%" : v.toFixed(1), X(v), Y(0) + 14);
    ctx.textAlign = "right"; ctx.fillText(pct ? (v * ymax * 100).toFixed(o.ymax && o.ymax < 0.5 ? 1 : 0) + "%" : v.toFixed(1), X(0) - 5, Y(v * ymax) + 4); ctx.textAlign = "center";
  }
  ctx.fillText(o.xlabel || "false-positive rate", X(.5), H - 4);
  ctx.save(); ctx.translate(10, Y(.5)); ctx.rotate(-Math.PI / 2); ctx.fillText(o.ylabel || "true-positive rate", 0, 0); ctx.restore();
  if (!o.noDiag) { ctx.setLineDash([4, 4]); ctx.strokeStyle = C.axis; ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(1), Y(1)); ctx.stroke(); ctx.setLineDash([]); }
  for (const s of series) {
    if (s.dot) { ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(X(s.x[0]), Y(s.y[0]), s.dot, 0, 2 * Math.PI); ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.stroke(); continue; }
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash || []);
    ctx.beginPath(); s.x.forEach((v, i) => (i ? ctx.lineTo(X(v), Y(s.y[i])) : ctx.moveTo(X(v), Y(s.y[i])))); ctx.stroke();
  }
  ctx.setLineDash([]);
}

// Horizontal grouped bars. rows: [{label, values: [..]}], colors per value index; symmetric if any negative.
function drawBars(cv, rows, colors, o = {}) {
  const { ctx, W, H } = setupCanvas(cv);
  const L = o.left || 120, R = 40, T = 6, B = 18;
  const all = rows.flatMap(r => r.values.filter(v => v != null));
  const neg = all.some(v => v < 0);
  const vmax = o.max || Math.max(...all.map(Math.abs), 1e-6) * (o.labels ? 1.2 : 1);
  const vmin = neg ? -vmax : 0;
  const X = v => L + ((v - vmin) / (vmax - vmin)) * (W - L - R);
  const rh = (H - T - B) / rows.length, k = rows[0] ? rows[0].values.length : 1, bh = Math.min(14, (rh - 4) / k);
  ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(X(neg ? 0 : vmin), T); ctx.lineTo(X(neg ? 0 : vmin), H - B); ctx.stroke();
  rows.forEach((r, i) => {
    const y = T + i * rh + (rh - k * bh) / 2;
    ctx.fillStyle = C.text; ctx.textAlign = "right"; ctx.fillText(r.label, L - 6, T + i * rh + rh / 2 + 4);
    r.values.forEach((v, j) => {
      if (v == null) return;
      const x0 = X(neg ? 0 : vmin), x1 = X(v);
      ctx.fillStyle = colors[j]; ctx.fillRect(Math.min(x0, x1), y + j * bh, Math.abs(x1 - x0), bh - 2);
      if (o.labels) {
        ctx.fillStyle = C.axis; ctx.textAlign = v < 0 ? "right" : "left";
        ctx.fillText(o.fmt ? o.fmt(v) : v.toFixed(2), v < 0 ? x1 - 4 : x1 + 4, y + j * bh + bh - 4);
      }
    });
  });
  if (o.err) rows.forEach((r, i) => (o.err[i] || []).forEach((e, j) => {
    if (!e || r.values[j] == null) return;
    const y = T + i * rh + (rh - k * bh) / 2 + j * bh + (bh - 2) / 2;
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.2; ctx.beginPath();
    ctx.moveTo(X(r.values[j] - e), y); ctx.lineTo(X(r.values[j] + e), y); ctx.stroke();
  }));
  if (o.chance != null) {
    ctx.setLineDash([4, 4]); ctx.strokeStyle = C.axis; ctx.beginPath(); ctx.moveTo(X(o.chance), T); ctx.lineTo(X(o.chance), H - B); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.fillStyle = C.axis; ctx.textAlign = "center";
  if (o.ticks) o.ticks.forEach(v => ctx.fillText(o.fmt ? o.fmt(v) : String(v), X(v), H - 4));
  if (o.band) { ctx.fillStyle = "rgba(34,197,94,.10)"; ctx.fillRect(X(o.band[0]), T, X(o.band[1]) - X(o.band[0]), H - T - B); }
}

// Sparkline: values over the last n frames, autoscaled (or [lo, hi]).
function drawSpark(cv, vals, n, range, color) {
  const { ctx, W, H } = setupCanvas(cv);
  if (!vals.length) return;
  let lo = range ? range[0] : Math.min(...vals), hi = range ? range[1] : Math.max(...vals);
  if (hi - lo < 1e-6) { hi = lo + 1; }
  const X = i => (i + n - vals.length) / (n - 1) * W, Y = v => H - 2 - (v - lo) / (hi - lo) * (H - 4);
  ctx.strokeStyle = color || C.accent; ctx.lineWidth = 1.5; ctx.beginPath();
  vals.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)))); ctx.stroke();
}

// Client-side onset detection (same rule as introspect.monitor.evaluation): failure after >= gap clean frames.
function findOnsets(fail, warn, gap = 5, horizon = 20) {
  const out = [];
  for (let t = 1; t < fail.length; t++) {
    if (!fail[t]) continue;
    let clean = true;
    for (let k = Math.max(0, t - gap); k < t; k++) if (fail[k]) { clean = false; break; }
    if (!clean) continue;
    let lead = 0;
    while (lead < horizon && t - lead - 1 >= 0 && warn[t - lead - 1]) lead++;
    out.push({ i: t, lead });
  }
  return out;
}
