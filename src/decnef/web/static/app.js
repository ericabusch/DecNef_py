// decnef dashboard. Polls the server for *new* CSV rows only, redraws only the visible panels that got
// new data, and pauses completely while the tab is hidden (nothing competes with the pipeline then).
"use strict";

// ----------------------------------------------------------------------------- plumbing
const TOKEN = new URLSearchParams(location.search).get("token") || sessionStorage.getItem("decnefToken") || "";
sessionStorage.setItem("decnefToken", TOKEN);
if (location.search.includes("token=")) history.replaceState(null, "", location.pathname + location.hash);

async function api(path, body) {
  const opts = { headers: { "X-Decnef-Token": TOKEN } };
  if (body !== undefined) { opts.method = "POST"; opts.body = JSON.stringify(body); opts.headers["Content-Type"] = "application/json"; }
  const r = await fetch(path, opts);
  const data = r.headers.get("Content-Type")?.includes("json") ? await r.json() : null;
  if (!r.ok) throw new Error((data && data.error) || `${r.status} ${r.statusText}`);
  return data;
}
const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else if (v !== undefined && v !== null) e.setAttribute(k, v);
  }
  for (const k of kids) if (k !== null && k !== undefined) e.append(k);
  return e;
};
const num = v => (v === "" || v === undefined || v === null || v.toLowerCase?.() === "nan") ? NaN : Number(v);
const STAGE_COLOURS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"];
const GREY_STAGES = new Set(["background", "baseline", "rest", "post_task", ""]);

// ----------------------------------------------------------------------------- tabs
for (const b of document.querySelectorAll(".tab")) b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t === b));
  document.querySelectorAll(".pane").forEach(p => p.classList.toggle("active", p.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "monitor") renderAll(true);
  if (b.dataset.tab === "settings" && !S.schema) initSettings();
});

// ----------------------------------------------------------------------------- monitor state
const S = {
  run: null, offsets: {}, tables: {}, meta: null, lastVol: null, lastNewVolAt: 0, dirty: new Set(),
  jobs: [], window: "all", stageColour: {}, schema: null, missing: [], seriesBusy: false,
};

function resetRun(run) {
  S.run = run; S.offsets = {}; S.tables = {}; S.meta = null; S.lastVol = null; S.lastNewVolAt = Date.now(); S.missing = [];
  S.stageColour = {};
  $("#mark-list").innerHTML = "";
  renderAll(true);
  loadMeta();
}

function col(file, name, asText = false) {
  const t = S.tables[file];
  if (!t || !(name in t.idx)) return [];
  const i = t.idx[name];
  return t.rows.map(r => asText ? (r[i] ?? "") : num(r[i]));
}
const has = file => !!(S.tables[file] && S.tables[file].rows.length);
const setting = (path, dflt) => {
  let o = S.meta && S.meta.settings;
  for (const k of path.split(".")) { if (!o || typeof o !== "object") return dflt; o = o[k]; }
  return (o === undefined || o === null) ? dflt : o;
};
const TR = () => Number(S.meta?.tr) || Number(setting("pipeline.TR", NaN)) || NaN;

function stageColour(stage) {
  if (GREY_STAGES.has((stage || "").toLowerCase())) return "#9e9e9e";
  if (!(stage in S.stageColour)) S.stageColour[stage] = STAGE_COLOURS[Object.keys(S.stageColour).length % STAGE_COLOURS.length];
  return S.stageColour[stage];
}

function xRange() {
  const v = S.lastVol || 1;
  if (S.window === "all") return {};
  const n = Number(S.window);
  return { xmin: Math.max(0, v - n), xmax: v };
}
function markLines() {
  return col("marks.csv", "volume_idx").filter(Number.isFinite).map(x => ({ x, color: "#7c3aed" }))
    .concat(S.missing.map(x => ({ x, color: "#dc2626" })));          // volumes that never got a row (failed/lost)
}

// Volumes the pipeline logged in any per-volume file. A volume that failed (or never arrived) writes no
// row anywhere, so it would be invisible: the numbers between 1 and the newest one that are absent
// everywhere are "missing" (red lines on the panels, and an alert).
const VOLUME_FILES = ["fd_rt.csv", "scores.csv", "stage_timing_rt.csv", "regression_status_rt.csv", "dvars_rt.csv"];
function missingVolumes() {
  const seen = new Set(VOLUME_FILES.flatMap(f => col(f, "volume_idx")).filter(Number.isFinite));
  if (!seen.size) return [];
  const last = Math.max(...seen), out = [];
  for (let v = 1; v < last; v++) if (!seen.has(v)) out.push(v);
  return out;
}
function rangesText(vs) {
  const parts = [];
  for (let i = 0; i < vs.length; i++) {
    let j = i; while (j + 1 < vs.length && vs[j + 1] === vs[j] + 1) j++;
    parts.push(i === j ? `${vs[i]}` : `${vs[i]}-${vs[j]}`); i = j;
  }
  return parts.length > 6 ? parts.slice(0, 6).join(", ") + ", ..." : parts.join(", ");
}

// ----------------------------------------------------------------------------- panels
const PANELS = [
  {
    id: "score", label: "Decoder score", files: ["scores.csv"], on: true,
    draw(c) {
      const x = col("scores.csv", "volume_idx"), y = col("scores.csv", "score_raw");
      const st = col("scores.csv", "event_type", true), rr = col("scores.csv", "reg_ready");
      Charts.draw(c, [{ x, y, mode: "both", lineColor: "#cbd5e1", colors: st.map(stageColour), hollow: rr.map(v => v === 0) }],
        { ...xRange(), vlines: markLines() });
      return { value: y.length ? `last ${y[y.length - 1].toFixed(3)}` : "", legend: legendFor(st) };
    },
  },
  {
    id: "score_z", label: "Score z (vs reference run)", files: ["scores_z.csv"], on: false,
    draw(c) {
      const x = col("scores_z.csv", "volume_idx"), y = col("scores_z.csv", "score_z");
      Charts.draw(c, [{ x, y, mode: "both", color: "#0f766e" }], { ...xRange(), hlines: [{ y: 0, color: "#9ca3af" }], vlines: markLines(),
        empty: "no reference-run z-scores in this run" });
      return { value: y.length ? `last ${y[y.length - 1].toFixed(2)}` : "" };
    },
  },
  {
    id: "fd", label: "Head motion (FD, mm)", files: ["fd_rt.csv"], on: true,
    draw(c) {
      const x = col("fd_rt.csv", "volume_idx"), y = col("fd_rt.csv", "fd"), thr = Number(setting("pipeline.censor.fd.thr", NaN));
      Charts.draw(c, [{ x, y, mode: "both", lineColor: "#93c5fd", colors: y.map(v => v > thr ? "#dc2626" : "#2563eb") }],
        { ...xRange(), ymin: 0, hlines: [{ y: thr, color: "#dc2626", label: `censor ${thr}` }], vlines: markLines() });
      const nc = y.filter(v => v > thr).length;
      return { value: y.length ? `last ${y[y.length - 1].toFixed(3)} · ${nc} above` : "" };
    },
  },
  {
    id: "dvars", label: "DVARS (robust z)", files: ["dvars_rt.csv"], on: true,
    draw(c) {
      const x = col("dvars_rt.csv", "volume_idx"), y = col("dvars_rt.csv", "robust_z");
      const thr = Number(setting("pipeline.censor.dvars.thr_robust_z", NaN));
      Charts.draw(c, [{ x, y, mode: "both", lineColor: "#c4b5fd", colors: y.map(v => v > thr ? "#dc2626" : "#7c3aed") }],
        { ...xRange(), hlines: [{ y: thr, color: "#dc2626", label: `censor ${thr}` }], vlines: markLines(),
          empty: "DVARS censoring off (pipeline.censor.dvars.enable)" });
      return { value: y.length ? `last ${y[y.length - 1].toFixed(2)}` : "" };
    },
  },
  {
    id: "status", label: "Censoring & regression readiness", files: ["regression_status_rt.csv"], on: true,
    draw(c) {
      const f = "regression_status_rt.csv", x = col(f, "volume_idx");
      const rows = [["reg_ready", 3, "#16a34a"], ["fd_censor", 2, "#dc2626"], ["dvars_censor", 1, "#7c3aed"], ["biopac_missing", 0, "#f59e0b"]];
      const series = rows.map(([name, lvl, colr]) => {
        const v = col(f, name);
        return { x: x.filter((_, i) => v[i] === 1), y: x.filter((_, i) => v[i] === 1).map(() => lvl), mode: "points", color: colr, radius: 2.5 };
      });
      const xr = S.window === "all" && x.length ? { xmin: Math.min(...x), xmax: Math.max(...x) } : xRange();
      Charts.draw(c, series, { ...xr, ymin: -0.5, ymax: 3.5, vlines: markLines() });
      const fc = col(f, "fd_censor").filter(v => v === 1).length, dc = col(f, "dvars_censor").filter(v => v === 1).length;
      return { value: x.length ? `${fc} FD / ${dc} DVARS censored` : "",
        legend: [["#16a34a", "regression ready"], ["#dc2626", "FD censor"], ["#7c3aed", "DVARS censor"], ["#f59e0b", "physio missing"]] };
    },
  },
  {
    id: "arrival", label: "Scanner → computer arrival (gap, s)", files: ["stage_timing_rt.csv"], on: true,
    draw(c) {
      const { v, gap } = arrivals(), tr = TR();
      Charts.draw(c, [{ x: v, y: gap, mode: "both", lineColor: "#cbd5e1",
        colors: gap.map(g => g > 1.5 * tr ? "#dc2626" : g < 0.5 * tr ? "#f59e0b" : "#2563eb") }],
        { ...xRange(), ymin: 0, band: { lo: 0.5 * tr, hi: 1.5 * tr }, hlines: [{ y: tr, label: `TR ${tr}` }], vlines: markLines(),
          empty: "turn on qc.timing_plot (or pipeline.engine.stage_timing)" });
      const late = gap.filter(g => g > 1.5 * tr).length;
      return { value: gap.length ? `last ${gap[gap.length - 1].toFixed(3)} · ${late} late` : "",
        legend: [["#2563eb", "on time"], ["#dc2626", "late > 1.5 TR"], ["#f59e0b", "bunched < 0.5 TR"]] };
    },
  },
  {
    id: "latency", label: "Processing latency (arrival → score, s)", files: ["stage_timing_rt.csv"], on: true,
    draw(c) {
      const f = "stage_timing_rt.csv", x = col(f, "volume_idx"), tr = TR();
      const parts = [["event_to_done_s", "#111827", 1.6], ["dicom_s", "#9ca3af", 1], ["unwarp_s", "#f59e0b", 1], ["mc_s", "#2563eb", 1],
        ["reg_s", "#16a34a", 1], ["trans_s", "#db2777", 1], ["smooth_s", "#0891b2", 1]];
      Charts.draw(c, parts.map(([n, colr, w]) => ({ x, y: col(f, n), color: colr, width: w })),
        { ...xRange(), ymin: 0, hlines: [{ y: tr, color: "#dc2626", label: "TR" }], vlines: markLines(),
          empty: "turn on qc.timing_plot (or pipeline.engine.stage_timing)" });
      const tot = col(f, "event_to_done_s");
      return { value: tot.length ? `last ${tot[tot.length - 1].toFixed(3)}` : "",
        legend: parts.map(([n, colr]) => [colr, n.replace("_s", "").replace("event_to_done", "total")]) };
    },
  },
  {
    id: "pattern", label: "Final volume vs decoder pattern (r)", files: ["decoder_pattern_rt.csv"], on: true,
    draw(c) {
      const f = "decoder_pattern_rt.csv", x = col(f, "volume_idx"), y = col(f, "pattern_r"), st = col(f, "stage", true), rr = col(f, "reg_ready");
      Charts.draw(c, [{ x, y, mode: "both", lineColor: "#cbd5e1", colors: st.map(stageColour), hollow: rr.map(v => v === 0) }],
        { ...xRange(), hlines: [{ y: 0, color: "#9ca3af" }], vlines: markLines(), empty: "turn on qc.pattern_correlation" });
      const ok = y.filter((v, i) => Number.isFinite(v) && rr[i] === 1);
      return { value: ok.length ? `mean ${(ok.reduce((a, b) => a + b, 0) / ok.length).toFixed(3)}` : "", legend: legendFor(st) };
    },
  },
  {
    id: "coverage", label: "Coverage (partial EPI)", files: ["coverage_rt.csv"], on: false,
    draw(c) {
      const f = "coverage_rt.csv", x = col(f, "volume_idx");
      Charts.draw(c, [{ x, y: col(f, "decoder_weight_covered_fraction"), color: "#6d4c41", width: 1.6 },
        { x, y: col(f, "epi_covered_fraction"), color: "#2563eb" }], { ...xRange(), ymin: 0, ymax: 1.05, vlines: markLines(),
        empty: "only with pipeline.registration_mode: partial_epi" });
      return { legend: [["#6d4c41", "decoder weight in view"], ["#2563eb", "EPI mask covered"]] };
    },
  },
  { id: "slices", label: "Latest volume", files: [], on: true, slices: true },
];

function legendFor(stages) {
  return [...new Set(stages)].map(s => [stageColour(s), s || "(none)"]);
}

function arrivals() {
  const f = "stage_timing_rt.csv";
  const v = col(f, "volume_idx"), t = col(f, "event_timestamp");
  const idx = v.map((_, i) => i).filter(i => Number.isFinite(t[i])).sort((a, b) => v[a] - v[b]);
  const vv = idx.map(i => v[i]), tt = idx.map(i => t[i]);
  const gap = vv.map((_, i) => i === 0 ? NaN : (tt[i] - tt[i - 1]) / Math.max(1, vv[i] - vv[i - 1]));
  return { v: vv, gap };
}

// panel visibility, remembered per browser
const savedOn = JSON.parse(localStorage.getItem("decnefPanels") || "null");
for (const p of PANELS) p.visible = savedOn ? savedOn.includes(p.id) : p.on;

function buildPanels() {
  const toggles = $("#panel-toggles"), holder = $("#panels");
  toggles.innerHTML = ""; holder.innerHTML = "";
  for (const p of PANELS) {
    const cb = el("input", { type: "checkbox" }); cb.checked = p.visible;
    cb.addEventListener("change", () => {
      p.visible = cb.checked; p.box.style.display = p.visible ? "" : "none";
      localStorage.setItem("decnefPanels", JSON.stringify(PANELS.filter(q => q.visible).map(q => q.id)));
      renderAll(true);
    });
    toggles.append(el("label", {}, cb, p.label));
    p.valEl = el("span", { class: "val" });
    p.legendEl = el("div", { class: "legend" });
    if (p.slices) {
      p.img = el("img", { alt: "latest volume" });
      p.kind = localStorage.getItem("decnefSliceKind") || "mc";
      const kinds = el("div", { class: "slice-kinds" });
      for (const k of ["raw", "mc", "reg", "final"]) {
        const r = el("input", { type: "radio", name: "slicekind", value: k }); r.checked = k === p.kind;
        r.addEventListener("change", () => { p.kind = k; localStorage.setItem("decnefSliceKind", k); p.lastLoaded = null; refreshSlice(true); });
        kinds.append(el("label", {}, r, k));
      }
      p.box = el("div", { class: "panel" }, el("h4", {}, p.label, p.valEl), p.img, kinds);
    } else {
      p.canvas = el("canvas");
      p.box = el("div", { class: "panel" }, el("h4", {}, p.label, p.valEl), p.canvas, p.legendEl);
    }
    p.box.style.display = p.visible ? "" : "none";
    holder.append(p.box);
  }
}

function renderAll(force = false) {
  if (document.hidden || !$("#tab-monitor").classList.contains("active")) return;
  for (const p of PANELS) {
    if (!p.visible || p.slices) continue;
    if (!force && !p.files.some(f => S.dirty.has(f)) && !S.dirty.has("marks.csv")) continue;
    try {
      const info = p.draw(p.canvas) || {};
      p.valEl.textContent = info.value || "";
      p.legendEl.innerHTML = "";
      for (const [colr, name] of info.legend || []) p.legendEl.append(el("i", { style: `background:${colr}` }), name);
    } catch (e) { console.warn(p.id, e); }
  }
  S.dirty.clear();
  refreshSlice(force);
}
window.addEventListener("resize", () => renderAll(true));
document.addEventListener("visibilitychange", () => { if (!document.hidden) renderAll(true); });

let sliceBusy = false;
async function refreshSlice(force) {
  const p = PANELS.find(q => q.slices);
  if (!p.visible || !S.run || sliceBusy || document.hidden) return;
  if (!force && p.lastLoaded === S.lastVol) return;
  sliceBusy = true;
  try {
    const r = await fetch(`/api/slice?run=${encodeURIComponent(S.run)}&kind=${p.kind}`, { headers: { "X-Decnef-Token": TOKEN } });
    if (r.ok) {
      const blob = await r.blob();
      if (p.img.src) URL.revokeObjectURL(p.img.src);
      p.img.src = URL.createObjectURL(blob);
      p.valEl.textContent = r.headers.get("X-Volume") || "";
      p.lastLoaded = S.lastVol;
    } else p.valEl.textContent = "no volume yet";
  } finally { sliceBusy = false; }
}

// ----------------------------------------------------------------------------- polling the run
async function loadMeta() {
  if (!S.run) return;
  try { S.meta = await api(`/api/meta?run=${encodeURIComponent(S.run)}`); } catch { S.meta = null; }
  const m = S.meta || {};
  $("#run-info").textContent = m.subject ? `sub-${m.subject} · day ${m.day} · run ${m.run} · TR ${m.tr} s · ${m.analysis_space || ""}` : "";
  renderAll(true);
}

async function pollSeries() {
  // one request at a time: a slow response must not overlap the next tick (both would append the same rows)
  if (!S.run || document.hidden || S.seriesBusy) return;
  S.seriesBusy = true;
  try { await pollSeriesOnce(); } finally { S.seriesBusy = false; }
}
async function pollSeriesOnce() {
  const run = S.run;
  let data;
  try { data = await api(`/api/series?run=${encodeURIComponent(run)}&offsets=${encodeURIComponent(JSON.stringify(S.offsets))}`); }
  catch (e) { return; }
  if (run !== S.run) return;
  for (const [file, d] of Object.entries(data)) {
    if (d.missing) continue;
    if (d.reset || d.header) {                             // first read, or the file was replaced: rebuild
      if (file === "marks.csv" && d.reset) $("#mark-list").innerHTML = "";
      S.tables[file] = d.header ? { header: d.header, idx: Object.fromEntries(d.header.map((h, i) => [h, i])), rows: [] } : undefined;
      S.dirty.add(file);
    } else if ((d.from ?? 0) !== (S.offsets[file] || 0)) continue;   // a stale response: rows already applied
    S.offsets[file] = d.offset;
    if (d.rows.length && S.tables[file]) {
      S.tables[file].rows.push(...d.rows);
      S.dirty.add(file);
      if (file === "marks.csv") renderMarks(d.rows);
    }
  }
  const vols = ["fd_rt.csv", "scores.csv", "stage_timing_rt.csv"].map(f => col(f, "volume_idx")).flat().filter(Number.isFinite);
  const last = vols.length ? Math.max(...vols) : null;
  if (last !== S.lastVol) { S.lastVol = last; S.lastNewVolAt = Date.now(); }
  const missing = missingVolumes();
  if (missing.join() !== S.missing.join()) { S.missing = missing; for (const p of PANELS) for (const f of p.files) S.dirty.add(f); }
  if (!S.meta && last) loadMeta();
  renderAll(false);
  updateAlerts();
}

function renderMarks(rows) {
  const t = S.tables["marks.csv"], ul = $("#mark-list");
  for (const r of rows) {
    const v = r[t.idx.volume_idx], time = (r[t.idx.iso_time] || "").slice(11), note = r[t.idx.note];
    ul.prepend(el("li", { text: `vol ${v || "?"} · ${time} · ${note}` }));
  }
}

// ----------------------------------------------------------------------------- alerts
function updateAlerts() {
  const warn = [], bad = [], tr = TR();
  if (S.missing.length) bad.push(`${S.missing.length} missing volume${S.missing.length > 1 ? "s" : ""} (no output): ${rangesText(S.missing)}`);
  const job = S.jobs.find(j => j.alive);
  const failed = S.jobs.length && !job ? S.jobs[S.jobs.length - 1] : null;
  if (failed && failed.returncode && !failed.stop_requested) bad.push(`last job exited with code ${failed.returncode}`);
  if (job && S.lastVol && Number.isFinite(tr) && (Date.now() - S.lastNewVolAt) / 1000 > Math.max(4 * tr, 8))
    bad.push(`no new volume for ${Math.round((Date.now() - S.lastNewVolAt) / 1000)} s`);
  const fd = col("fd_rt.csv", "fd"), thr = Number(setting("pipeline.censor.fd.thr", NaN));
  if (fd.length && fd[fd.length - 1] > thr) warn.push(`FD ${fd[fd.length - 1].toFixed(2)} mm > ${thr}`);
  const fc = col("regression_status_rt.csv", "fd_censor"), dc = col("regression_status_rt.csv", "dvars_censor");
  let run_ = 0; for (let i = fc.length - 1; i >= 0 && (fc[i] === 1 || dc[i] === 1); i--) run_++;
  if (run_ >= 3) bad.push(`${run_} censored volumes in a row`);
  const { gap } = arrivals();
  if (gap.length && gap[gap.length - 1] > 1.5 * tr) warn.push(`late volume (${gap[gap.length - 1].toFixed(2)} s gap)`);
  const lat = col("stage_timing_rt.csv", "event_to_done_s").filter(Number.isFinite);
  if (lat.length && lat[lat.length - 1] > tr) {
    const recent = lat.slice(-5);
    (recent.length === 5 && recent.every((v, i) => i === 0 || v >= recent[i - 1]) ? bad : warn)
      .push(`processing ${lat[lat.length - 1].toFixed(2)} s > TR${recent.length === 5 && recent.every((v, i) => i === 0 || v >= recent[i - 1]) ? " and growing" : ""}`);
  }
  const cov = col("coverage_rt.csv", "decoder_weight_covered_fraction").filter(Number.isFinite);
  if (cov.length && cov[cov.length - 1] < 0.8) warn.push(`decoder weight in view ${(100 * cov[cov.length - 1]).toFixed(0)}%`);
  if (S.logHasError) bad.push("error in the job log (see Log)");
  const box = $("#alerts");
  box.className = "alerts " + (bad.length ? "bad" : warn.length ? "warn" : "ok");
  box.innerHTML = "";
  const items = [...bad, ...warn];
  if (!items.length) items.push(S.lastVol ? `OK · volume ${S.lastVol}` : (S.run ? "waiting for data" : "no run selected"));
  for (const m of items) box.append(el("span", { text: m }));
}

// ----------------------------------------------------------------------------- runs list
async function refreshRuns() {
  let runs;
  try { runs = (await api("/api/runs")).runs; } catch { return; }
  const sel = $("#run-select"), cur = S.run;
  sel.innerHTML = "";
  for (const r of runs) sel.append(el("option", { value: r.path, text: `${r.path}   (${new Date(r.mtime * 1000).toLocaleTimeString()})` }));
  if (!runs.length) { sel.append(el("option", { value: "", text: "no run folders found yet" })); return; }
  const target = $("#follow-newest").checked ? runs[0].path : (cur || runs[0].path);
  sel.value = target;
  if (target !== cur) resetRun(target);
}
$("#run-select").addEventListener("change", e => { $("#follow-newest").checked = false; resetRun(e.target.value); });
$("#follow-newest").addEventListener("change", refreshRuns);
const winSel = el("select", { id: "window-select" });
for (const [v, t] of [["all", "all volumes"], ["100", "last 100"], ["300", "last 300"]]) winSel.append(el("option", { value: v, text: t }));
winSel.addEventListener("change", () => { S.window = winSel.value; renderAll(true); });
$(".toolbar").append(el("label", {}, "Show", winSel));

// ----------------------------------------------------------------------------- marks
async function mark(note) {
  if (!S.run) return;
  try { await api("/api/mark", { run: S.run, note }); pollSeries(); } catch (e) { alert("could not mark: " + e.message); }
}
$("#mark-form").addEventListener("submit", e => { e.preventDefault(); const n = $("#mark-note").value.trim(); mark(n || "mark"); $("#mark-note").value = ""; });
for (const b of document.querySelectorAll("#mark-quick button")) b.addEventListener("click", () => mark(b.dataset.note));
document.addEventListener("keydown", e => {
  if (e.key.toLowerCase() === "m" && !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)
      && $("#tab-monitor").classList.contains("active")) { e.preventDefault(); $("#mark-note").focus(); }
});

// ----------------------------------------------------------------------------- jobs / run tab
let launchers = {}, configs = [];
async function initRunTab() {
  launchers = (await api("/api/launchers")).launchers;
  const sel = $("#launcher-select"); sel.innerHTML = "";
  for (const [k, v] of Object.entries(launchers)) sel.append(el("option", { value: k, text: v.label }));
  sel.addEventListener("change", buildLauncherFields);
  await refreshConfigs();
  buildLauncherFields();
}
const FIELD_HELP = { incoming: "incoming DICOM folder (default: paths.incoming_root)", dicom_dir: "folder of the recorded run's DICOMs",
  run: "run id (replay: run field of the recorded DICOM names)", replay_run: "new run id to write the replay into",
  max_volumes: "replay only the first N volumes (default: all)", tr: "pacing in s (default: pipeline.TR)", n_volumes: "volumes to simulate" };
function buildLauncherFields() {
  const spec = launchers[$("#launcher-select").value] || { fields: [] }, box = $("#launcher-fields");
  const saved = JSON.parse(localStorage.getItem("decnefRunForm") || "{}");
  box.innerHTML = "";
  for (const f of spec.fields) {
    let input;
    if (f === "config") {
      input = el("select", { name: f });
      for (const c of configs) input.append(el("option", { value: c, text: c }));
    } else input = el("input", { name: f, placeholder: FIELD_HELP[f] || "" });
    if (saved[f] !== undefined) input.value = saved[f];
    box.append(el("label", {}, f, input));
  }
}
function runForm() {
  const form = {};
  for (const i of $("#launcher-fields").querySelectorAll("[name]")) form[i.name] = i.value;
  localStorage.setItem("decnefRunForm", JSON.stringify(form));
  return form;
}
$("#start-btn").addEventListener("click", async () => {
  const msg = $("#run-msg");
  msg.className = "msg"; msg.textContent = "starting...";
  try {
    const job = await api("/api/jobs/start", { launcher: $("#launcher-select").value, form: runForm() });
    msg.className = "msg ok"; msg.textContent = `started: ${job.cmd.join(" ")}`;
    $("#follow-newest").checked = true;
    await pollStatus(); setTimeout(refreshRuns, 2500);
  } catch (e) { msg.className = "msg error"; msg.textContent = e.message; }
});
$("#stop-btn").addEventListener("click", async () => {
  const job = S.jobs.find(j => j.alive);
  if (!job) { $("#run-msg").textContent = "no running job"; return; }
  if (!confirm(`Stop "${job.label}"?\n(Ctrl-C to the pipeline: ordered shutdown)`)) return;
  try { await api("/api/jobs/stop", { id: job.id }); $("#run-msg").textContent = "stopping..."; } catch (e) { $("#run-msg").textContent = e.message; }
});

async function pollStatus() {
  let st;
  try { st = await api("/api/status"); } catch { return; }
  S.jobs = st.jobs;
  const running = st.jobs.find(j => j.alive), last = st.jobs[st.jobs.length - 1];
  const js = $("#jobstate");
  if (running) { js.className = "jobstate running"; js.textContent = `running: ${running.label.split(" (")[0]}${running.stop_requested ? " (stopping)" : ""}`; }
  else if (last && last.returncode && !last.stop_requested) { js.className = "jobstate failed"; js.textContent = `failed (${last.returncode})`; }
  else { js.className = "jobstate idle"; js.textContent = last ? "idle (last job finished)" : "no job"; }
  const tb = $("#jobs-table tbody"); tb.innerHTML = "";
  for (const j of [...st.jobs].reverse()) tb.append(el("tr", {}, el("td", { text: new Date(j.started * 1000).toLocaleTimeString() }),
    el("td", { text: j.label }), el("td", { text: j.alive ? (j.stop_requested ? "stopping" : "running") + (j.reattached ? " (re-attached)" : "")
      : (j.returncode === null && j.reattached ? "ended" : `exit ${j.returncode ?? "?"}`) }),
    el("td", { text: (j.config || "").split("/").pop() })));
  const ls = $("#log-select"), cur = ls.value;
  ls.innerHTML = "";
  for (const j of [...st.jobs].reverse()) ls.append(el("option", { value: j.id, text: `${j.id} · ${j.label}` }));
  if (cur && st.jobs.some(j => j.id === cur)) ls.value = cur; else if (st.jobs.length) { ls.value = st.jobs[st.jobs.length - 1].id; logState.offset = 0; $("#log-text").textContent = ""; }
  const lock = $("#config-lock");
  if (lock) lock.textContent = running ? `a job is running (${(running.config || "").split("/").pop()}); it keeps the settings it started with` : "";
  $("#start-btn").disabled = !!running;
}

// ----------------------------------------------------------------------------- log
const logState = { offset: 0 };
$("#log-select").addEventListener("change", () => { logState.offset = 0; $("#log-text").textContent = ""; });
let logBusy = false;
async function pollLog() {
  const id = $("#log-select").value;
  if (!id || document.hidden || logBusy) return;
  logBusy = true;
  try {
    const d = await api(`/api/jobs/log?id=${encodeURIComponent(id)}&offset=${logState.offset}`);
    if (id !== $("#log-select").value) return;                 // the selection changed meanwhile
    if (d.text) {
      const pre = $("#log-text");
      pre.textContent += d.text;
      if (pre.textContent.length > 400000) pre.textContent = pre.textContent.slice(-300000);
      if ($("#log-follow").checked) pre.scrollTop = pre.scrollHeight;
    }
    logState.offset = d.offset;
  } catch { /* the job may not have a log yet */ } finally { logBusy = false; }
}

// The log alert watches the running job (else the newest one), whatever job the Log tab shows.
const LOG_ERROR = /Traceback|\bERROR\b|PipelineError|SessionError/;
const alertLog = { id: null, offset: 0, busy: false };
async function pollAlertLog() {
  const job = S.jobs.find(j => j.alive) || S.jobs[S.jobs.length - 1];
  if (!job || alertLog.busy) return;
  if (job.id !== alertLog.id) { alertLog.id = job.id; alertLog.offset = 0; S.logHasError = false; }
  if (!job.alive && alertLog.done === job.id) return;            // finished job already read to the end
  alertLog.busy = true;
  try {
    const d = await api(`/api/jobs/log?id=${encodeURIComponent(job.id)}&offset=${alertLog.offset}`);
    if (job.id !== alertLog.id) return;
    if (d.text && LOG_ERROR.test(d.text) && !job.stop_requested) S.logHasError = true;
    alertLog.offset = d.offset;
    if (!job.alive && !d.text) alertLog.done = job.id;
  } catch { /* no log yet */ } finally { alertLog.busy = false; }
}

// ----------------------------------------------------------------------------- settings
async function refreshConfigs() {
  const d = await api("/api/configs");
  configs = d.configs;
  const sel = $("#config-select"), cur = sel.value;
  sel.innerHTML = "";
  for (const c of configs) sel.append(el("option", { value: c, text: c + (d.in_use.includes(c) ? "  (in use)" : "") }));
  if (cur && configs.includes(cur)) sel.value = cur;
}
async function initSettings() {
  S.schema = (await api("/api/schema")).schema;
  await refreshConfigs();
  $("#config-select").addEventListener("change", loadConfig);
  $("#config-reload").addEventListener("click", loadConfig);
  $("#validate-btn").addEventListener("click", validateConfig);
  $("#save-btn").addEventListener("click", saveConfig);
  loadConfig();
}
let original = null;
async function loadConfig() {
  const name = $("#config-select").value;
  if (!name) return;
  const d = await api(`/api/config?name=${encodeURIComponent(name)}`);
  original = d.values;
  $("#save-name").value = name; $("#save-overwrite").checked = false;
  const msg = $("#config-msg");
  msg.className = "msg " + (d.error ? "error" : ""); msg.textContent = d.error ? `this file does not validate: ${d.error}` : "";
  const form = $("#config-form"); form.innerHTML = "";
  const COLLAPSED = new Set(["physio", "qc", "stages", "pipeline.motion", "pipeline.censor", "pipeline.nuisance", "pipeline.mask",
    "pipeline.fieldmap", "pipeline.resampler", "pipeline.engine"]);
  const build = (fields, values, parent) => {
    for (const f of fields) {
      const v = values ? values[f.name] : undefined;
      if (f.kind === "section") {
        const fs = el("fieldset", { "data-key": f.key, class: COLLAPSED.has(f.key) ? "collapsed" : "" });
        const lg = el("legend", { text: f.key + (f.help ? ` — ${f.help}` : "") });
        lg.addEventListener("click", ev => { if (ev.target === lg) fs.classList.toggle("collapsed"); });
        if (f.optional) {
          const on = el("input", { type: "checkbox", "data-enable": f.key }); on.checked = v !== null && v !== undefined;
          on.addEventListener("change", updateDiff);
          lg.prepend(on);
        }
        fs.append(lg);
        build(f.fields, v || {}, fs);
        parent.append(fs);
        continue;
      }
      const cur = v === undefined ? f.default : v;
      let input;
      if (f.kind === "bool") { input = el("input", { type: "checkbox" }); input.checked = !!cur; }
      else if (f.kind === "choice") { input = el("select"); for (const c of f.choices) input.append(el("option", { value: c, text: c })); input.value = cur ?? ""; }
      else if (f.kind === "json") { input = el("input", { type: "text" }); input.value = JSON.stringify(cur ?? null); }
      else { input = el("input", { type: f.kind === "int" || f.kind === "float" ? "text" : "text" }); input.value = cur === null || cur === undefined ? "" : String(cur); }
      input.dataset.key = f.key; input.dataset.kind = f.kind; input.dataset.optional = f.optional ? "1" : "";
      input.addEventListener("input", updateDiff); input.addEventListener("change", updateDiff);
      parent.append(el("div", { class: "field", "data-field": f.key }, el("span", { class: "key", text: f.name }), input,
        el("span", { class: "help", text: f.help || "" })));
    }
  };
  build(S.schema, original, form);
  updateDiff();
}
function readValue(input) {
  const k = input.dataset.kind, raw = input.value;
  if (k === "bool") return input.checked;
  if (k === "json") { try { return JSON.parse(raw); } catch { return raw; } }
  if (raw === "" && input.dataset.optional) return null;
  if (k === "int") return /^-?\d+$/.test(raw.trim()) ? Number(raw) : raw;
  if (k === "float") return raw.trim().toLowerCase() === "inf" ? "inf" : (raw.trim() !== "" && !isNaN(Number(raw)) ? Number(raw) : raw);
  return raw;
}
function collectValues() {
  const out = {};
  const disabled = [...document.querySelectorAll("#config-form [data-enable]")].filter(c => !c.checked).map(c => c.dataset.enable);
  for (const input of document.querySelectorAll("#config-form [data-key]")) {
    if (input.tagName === "FIELDSET") continue;
    const key = input.dataset.key;
    if (disabled.some(d => key.startsWith(d + "."))) continue;
    const parts = key.split("."); let o = out;
    for (const p of parts.slice(0, -1)) o = (o[p] = o[p] || {});
    o[parts[parts.length - 1]] = readValue(input);
  }
  for (const d of disabled) { const parts = d.split("."); let o = out; for (const p of parts.slice(0, -1)) o = (o[p] = o[p] || {}); o[parts[parts.length - 1]] = null; }
  return out;
}
function flatten(o, prefix = "", acc = {}) {
  if (o === null || typeof o !== "object" || Array.isArray(o)) { acc[prefix] = JSON.stringify(o); return acc; }
  for (const [k, v] of Object.entries(o)) flatten(v, prefix ? `${prefix}.${k}` : k, acc);
  return acc;
}
function updateDiff() {
  if (!original) return;
  const a = flatten(original), b = flatten(collectValues()), ul = $("#config-diff");
  ul.innerHTML = "";
  for (const row of document.querySelectorAll("#config-form .field")) row.classList.remove("changed");
  const keys = [...new Set([...Object.keys(a), ...Object.keys(b)])].filter(k => a[k] !== b[k]);
  for (const k of keys) {
    ul.append(el("li", { text: `${k}: ${a[k] ?? "(none)"} → ${b[k] ?? "(none)"}` }));
    document.querySelector(`#config-form .field[data-field="${CSS.escape(k)}"]`)?.classList.add("changed");
  }
  if (!keys.length) ul.append(el("li", { text: "no changes" }));
}
async function validateConfig() {
  const msg = $("#config-msg");
  const d = await api("/api/config/validate", { values: collectValues() });
  msg.className = "msg " + (d.ok ? "ok" : "error"); msg.textContent = d.ok ? "valid" : d.error;
  return d.ok;
}
async function saveConfig() {
  const msg = $("#config-msg");
  if (!(await validateConfig())) return;
  try {
    const d = await api("/api/config/save", { name: $("#save-name").value.trim(), values: collectValues(), overwrite: $("#save-overwrite").checked });
    msg.className = "msg ok"; msg.textContent = `saved ${d.saved}`;
    await refreshConfigs(); $("#config-select").value = d.saved; loadConfig(); buildLauncherFields();
  } catch (e) { msg.className = "msg error"; msg.textContent = e.message; }
}

// ----------------------------------------------------------------------------- start
buildPanels();
if (location.hash) document.querySelector(`.tab[data-tab="${location.hash.slice(1)}"]`)?.click();
initRunTab().catch(e => { $("#run-msg").textContent = e.message; });
refreshRuns(); pollStatus();
setInterval(pollSeries, 1000);
setInterval(pollStatus, 2000);
setInterval(refreshRuns, 5000);
setInterval(() => { if ($("#tab-log").classList.contains("active")) pollLog(); }, 1500);
setInterval(pollAlertLog, 2000);
setInterval(updateAlerts, 2000);
