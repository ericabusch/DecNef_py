// Minimal canvas charts for the dashboard: lines, points (optionally coloured per point), horizontal
// reference lines and vertical event marks. No dependencies; redraws only when called.
"use strict";

const Charts = (() => {
  function niceStep(span, target) {
    const raw = span / Math.max(1, target);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const f = raw / mag;
    return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
  }

  function fmt(v) {
    const a = Math.abs(v);
    if (a !== 0 && (a < 0.01 || a >= 1e5)) return v.toExponential(1);
    return Number(v.toFixed(a < 1 ? 2 : a < 10 ? 2 : a < 100 ? 1 : 0)).toString();
  }

  // series: [{x:[], y:[], color, mode:'line'|'points'|'both', colors:[] (per point), hollow:[] (bool per point), width}]
  // opts: {xmin, xmax, ymin, ymax, hlines:[{y,color,dash,label}], vlines:[{x,color,label}], yLabel, band:{lo,hi,color}}
  function draw(canvas, series, opts = {}) {
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.clientWidth, H = canvas.clientHeight;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const L = 46, R = 8, T = 6, B = 20;
    const pw = W - L - R, ph = H - T - B;

    let xs = [], ys = [];
    for (const s of series) for (let i = 0; i < s.x.length; i++) {
      if (Number.isFinite(s.x[i]) && Number.isFinite(s.y[i])) { xs.push(s.x[i]); ys.push(s.y[i]); }
    }
    for (const h of opts.hlines || []) if (Number.isFinite(h.y)) ys.push(h.y);
    let xmin = opts.xmin ?? (xs.length ? Math.min(...xs) : 0), xmax = opts.xmax ?? (xs.length ? Math.max(...xs) : 1);
    let ymin = opts.ymin ?? (ys.length ? Math.min(...ys) : 0), ymax = opts.ymax ?? (ys.length ? Math.max(...ys) : 1);
    if (xmax <= xmin) xmax = xmin + 1;
    if (ymax <= ymin) { const c = ymin; ymin = c - 1; ymax = c + 1; }
    const pad = (ymax - ymin) * 0.06; if (opts.ymin === undefined) ymin -= pad; if (opts.ymax === undefined) ymax += pad;
    const X = v => L + (v - xmin) / (xmax - xmin) * pw;
    const Y = v => T + (1 - (v - ymin) / (ymax - ymin)) * ph;

    ctx.font = "10px sans-serif"; ctx.fillStyle = "#6b7280"; ctx.strokeStyle = "#eef0f3"; ctx.lineWidth = 1;
    const ys_ = niceStep(ymax - ymin, 4);
    for (let v = Math.ceil(ymin / ys_) * ys_; v <= ymax + 1e-12; v += ys_) {
      ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(L + pw, Y(v)); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(fmt(v), L - 4, Y(v) + 3);
    }
    const xs_ = niceStep(xmax - xmin, 8);
    ctx.textAlign = "center";
    for (let v = Math.ceil(xmin / xs_) * xs_; v <= xmax + 1e-12; v += xs_) ctx.fillText(fmt(v), X(v), H - 6);
    ctx.strokeStyle = "#cbd5e1"; ctx.strokeRect(L, T, pw, ph);

    ctx.save(); ctx.beginPath(); ctx.rect(L, T, pw, ph); ctx.clip();
    if (opts.band) {
      ctx.fillStyle = opts.band.color || "rgba(34,197,94,.10)";
      ctx.fillRect(L, Y(opts.band.hi), pw, Y(opts.band.lo) - Y(opts.band.hi));
    }
    for (const v of opts.vlines || []) {
      if (!Number.isFinite(v.x)) continue;
      ctx.strokeStyle = v.color || "#7c3aed"; ctx.setLineDash([3, 3]); ctx.beginPath();
      ctx.moveTo(X(v.x), T); ctx.lineTo(X(v.x), T + ph); ctx.stroke(); ctx.setLineDash([]);
    }
    for (const h of opts.hlines || []) {
      if (!Number.isFinite(h.y)) continue;
      ctx.strokeStyle = h.color || "#111827"; ctx.setLineDash(h.dash || [5, 4]); ctx.beginPath();
      ctx.moveTo(L, Y(h.y)); ctx.lineTo(L + pw, Y(h.y)); ctx.stroke(); ctx.setLineDash([]);
      if (h.label) { ctx.fillStyle = h.color || "#111827"; ctx.textAlign = "left"; ctx.fillText(h.label, L + 4, Y(h.y) - 3); }
    }
    for (const s of series) {
      const mode = s.mode || "line";
      if (mode === "line" || mode === "both") {
        ctx.strokeStyle = s.lineColor || s.color || "#2563eb"; ctx.lineWidth = s.width || 1.2; ctx.beginPath();
        let pen = false;
        for (let i = 0; i < s.x.length; i++) {
          if (!Number.isFinite(s.y[i]) || !Number.isFinite(s.x[i])) { pen = false; continue; }
          if (pen) ctx.lineTo(X(s.x[i]), Y(s.y[i])); else { ctx.moveTo(X(s.x[i]), Y(s.y[i])); pen = true; }
        }
        ctx.stroke(); ctx.lineWidth = 1;
      }
      if (mode === "points" || mode === "both") {
        const r = s.radius || 2.2;
        for (let i = 0; i < s.x.length; i++) {
          if (!Number.isFinite(s.y[i]) || !Number.isFinite(s.x[i])) continue;
          const c = (s.colors && s.colors[i]) || s.color || "#2563eb";
          ctx.beginPath(); ctx.arc(X(s.x[i]), Y(s.y[i]), r, 0, 2 * Math.PI);
          if (s.hollow && s.hollow[i]) { ctx.strokeStyle = c; ctx.stroke(); } else { ctx.fillStyle = c; ctx.fill(); }
        }
      }
    }
    ctx.restore();
    if (!xs.length) { ctx.fillStyle = "#9ca3af"; ctx.textAlign = "center"; ctx.fillText(opts.empty || "no data yet", L + pw / 2, T + ph / 2); }
  }

  return { draw };
})();
