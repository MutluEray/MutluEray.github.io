/* F3 explorer — TI vs TUS on one head. Data from f3_export_web.py; viewer = NiiVue (vendor/niivue.umd.js). */
(() => {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const ROOT = document.getElementById("f3x");
  const BASE = (ROOT && ROOT.dataset.base) || "";   // folder holding data/ (site: /projects/ti-tus-deep-target-map/)
  const url = (p) => (p ? BASE + p : p);
  const TI_RUNS = ["e1_up5", "e2_up5", "e3_up5", "e4_up5"];
  const TUS_RUNS = ["tx3", "ty3", "rx5", "ry5"];
  const RUN_LABEL = {
    base: "Planned placement",
    e1_up5: "Electrode 1 (pair 1) moved 5 mm up", e2_up5: "Electrode 2 (pair 1) moved 5 mm up",
    e3_up5: "Electrode 3 (pair 2) moved 5 mm up", e4_up5: "Electrode 4 (pair 2) moved 5 mm up",
    tx3: "Transducer shifted 3 mm (x)", ty3: "Transducer shifted 3 mm (y)",
    rx5: "Transducer tilted 5° (about x)", ry5: "Transducer tilted 5° (about y)",
    altskull: "Planned placement, simpler skull model",
  };
  const METHOD = { ti: "Temporal interference", tus: "Focused ultrasound" };
  const fmt = (v, d = 1) => (v == null || !isFinite(v)) ? "–" : Number(v).toFixed(d);
  const pct = (v) => (v == null || !isFinite(v)) ? "–" : `${Math.round(100 * v)} %`;
  const signed = (v) => {
    if (v == null || !isFinite(v)) return "–";
    const r = Math.round(v);
    return r === 0 ? "0 %" : `${r > 0 ? "+" : "−"}${Math.abs(r)} %`;
  };
  const MEAS = [
    ["M1_V50_ml", "Volume at ≥ half the peak (V50)", "Smaller means more focused.", (v) => `${fmt(v, 1)} ml`],
    ["M2_target_coverage", "Target inside that volume", "Share of the target at ≥ half the peak. Higher is better.", pct],
    ["M3_offtarget_fraction", "That volume lying outside the target", "Lower is better. It is high for both methods, so the 2× rule rarely separates them; TI's focus is many times larger than any target, and TUS's elongated focus spills past the target's edges.", pct],
    ["M4_cortex_exposure", "Cortex exposure", "Strong cortex dose (95th percentile) ÷ target dose. Lower is better.", (v) => `${fmt(v, 2)}×`],
    ["M5_hotspot_error_mm", "Hotspot distance from target", "From the centre of the strongest 1 % of brain to the target centre.", (v) => `${fmt(v, 0)} mm`],
    ["headroom", "Headroom", "Target dose at the device or safety ceiling ÷ a dose that worked in humans (amplitude). 1× or more means enough.", (v) => `${fmt(v, 2)}×`],
    ["M6_worst_abs_change_pct", "Worst dose change, placement error", "Largest change over the four small placement errors below. Lower is better.", (v) => `${fmt(v, 0)} %`],
  ];
  const SHORT = { M1_V50_ml: "Focus size", M2_target_coverage: "Coverage", M3_offtarget_fraction: "Off-target",
    M4_cortex_exposure: "Cortex", M5_hotspot_error_mm: "Hotspot", headroom: "Headroom",
    M6_worst_abs_change_pct: "Placement error" };
  // overlay colour maps (alpha 0 at the bottom so values below cal_min stay transparent)
  const CMAPS = {
    f3field: { R: [0, 87, 188, 249, 252], G: [0, 16, 55, 142, 255], B: [4, 110, 84, 9, 164], A: [0, 170, 215, 240, 255], I: [0, 64, 128, 192, 255] },
    f3target: { R: [0, 61, 61], G: [0, 220, 220], B: [0, 110, 110], A: [0, 255, 255], I: [0, 128, 255] },
    f3ghost: { R: [0, 181, 181], G: [0, 188, 188], B: [0, 192, 192], A: [0, 150, 150], I: [0, 128, 255] },
    f3devti: { R: [0, 0, 0], G: [0, 196, 196], B: [0, 182, 182], A: [0, 255, 255], I: [0, 128, 255] },
    f3devtus: { R: [0, 242, 242], G: [0, 172, 172], B: [0, 64, 64], A: [0, 255, 255], I: [0, 128, 255] },
  };

  let S = null;
  const state = { target: null, ti: "base", tus: "base", v50: false, outline: true, device: true, render: false, mm: null };
  const V = { ti: { busy: false, again: false }, tus: { busy: false, again: false } };

  // ------------------------------------------------------------ state <-> URL hash (shareable views)
  function readHash() {
    const h = new URLSearchParams(location.hash.slice(1));
    if (h.get("target") && S.targets[h.get("target")]) state.target = h.get("target");
    for (const m of ["ti", "tus"]) if (h.get(m)) state[m] = h.get(m);
  }
  function writeHash() {
    const h = new URLSearchParams({ target: state.target, ti: state.ti, tus: state.tus });
    history.replaceState(null, "", `#${h}`);
  }

  // ------------------------------------------------------------ viewers
  async function makeViewer(m) {
    const nv = new niivue.Niivue({
      backColor: [0.07, 0.09, 0.11, 1], crosshairColor: [1, 1, 1, 0.35], crosshairWidth: 1,
      show3Dcrosshair: false, isColorbar: false, isOrientCube: false,
      multiplanarShowRender: niivue.SHOW_RENDER.NEVER,
    });
    await nv.attachTo(`gl-${m}`);
    for (const [k, c] of Object.entries(CMAPS)) nv.addColormap(k, c);
    nv.setClipPlaneColor([0, 0, 0, 0]);   // hide the clip-plane sheet in the 3D view
    nv.onLocationChange = (d) => { if (!V[m].busy && d && d.mm) state.mm = Array.from(d.mm).slice(0, 3); };
    V[m].nv = nv;
  }

  function volumeList(m) {
    const T = S.targets[state.target], F = T.files, run = state[m];
    const field = url(F[`${m}_${run}`] || F[`${m}_base`]);
    const list = [{ url: url("data/head_t1.nii.gz"), colormap: "gray" }];
    if (field) list.push({ url: field, colormap: "f3field", cal_min: state.v50 ? 0.5 : 0.1, cal_max: 1.0, opacity: 0.92 });
    $("#cbar-lo").textContent = state.v50 ? "50 %" : "10 %";
    if (state.outline) list.push({ url: url(F.target_edge), colormap: "f3target", cal_min: 0.3, cal_max: 1.0 });
    if (state.device) {
      const drun = run === "altskull" ? "base" : run;
      if (drun !== "base" && F[`dev_${m}_base`]) list.push({ url: url(F[`dev_${m}_base`]), colormap: "f3ghost", cal_min: 0.3, cal_max: 1.0, opacity: 0.8 });
      const dev = url(F[`dev_${m}_${drun}`]);
      if (dev) list.push({ url: dev, colormap: m === "ti" ? "f3devti" : "f3devtus", cal_min: 0.3, cal_max: 1.0 });
    }
    return list;
  }

  function applyView(nv) {
    if (state.render) {
      nv.setSliceType(nv.sliceTypeRender);
      nv.setClipPlane([0.0, 270, 0]);
    } else {
      nv.setClipPlane([2.0, 0, 0]);
      nv.setSliceType(nv.sliceTypeMultiplanar);
    }
    if (state.mm) {
      nv.scene.crosshairPos = nv.mm2frac(state.mm);
      nv.drawScene();
    }
  }

  async function load(m) {
    const v = V[m];
    if (v.busy) { v.again = true; return; }
    v.busy = true;
    $(`#load-${m}`).hidden = false;
    try {
      await v.nv.loadVolumes(volumeList(m));
      applyView(v.nv);
    } catch (err) {
      $(`#readout-${m}`).textContent = `Could not load the volumes (${err && err.message ? err.message : err}).`;
      console.error(err);
    } finally {
      $(`#load-${m}`).hidden = true;
      v.busy = false;
      if (v.again) { v.again = false; load(m); }
    }
  }

  // ------------------------------------------------------------ text panels
  function readout(m) {
    const T = S.targets[state.target], M = T.map || {}, P = m.toUpperCase(), run = state[m];
    if (run === "base") {
      return `Focus size (V50) ${fmt(M[`${P}_M1_V50_ml`], 1)} ml · target coverage ${pct(M[`${P}_M2_target_coverage`])} · hotspot ${fmt(M[`${P}_M5_hotspot_error_mm`], 0)} mm from the target`;
    }
    if (run === "altskull") {
      const a = T.tus.altskull;
      return a ? `Target dose ${signed(a.dose_change_pct)} vs the pseudo-CT skull, same placement and output` : "";
    }
    const r = (T[m].runs || {})[run];
    return r ? `Target dose ${signed(-r.dose_loss_pct)} vs planned · hotspot moved ${fmt(r.hotspot_shift_mm, 0)} mm` : "";
  }

  function chip(verdict) {
    const v = verdict || "n/a";
    const cls = v === "TI" ? "ti" : v === "TUS" ? "tus" : "";
    const txt = v === "TI" ? "TI" : v === "TUS" ? "TUS" : v === "no clear difference" ? "No clear difference" : "n/a";
    return `<span class="chip ${cls}">${txt}</span>`;
  }

  function drawCompare() {
    const T = S.targets[state.target], M = T.map || {};
    $("#cmp-target").textContent = `the ${T.label.toLowerCase()} (${fmt(T.volume_ml, 2)} ml)`;
    let h = `<thead><tr><th scope="col">Measure</th><th scope="col" class="num">TI</th><th scope="col" class="num">TUS</th><th scope="col">Favours</th><th scope="col">What it means</th></tr></thead><tbody>`;
    for (const [k, label, what, f] of MEAS) {
      h += `<tr><td class="name">${label}</td><td class="num">${f(M[`TI_${k}`])}</td><td class="num">${f(M[`TUS_${k}`])}</td><td>${chip(M[`verdict_${k}`])}</td><td class="what">${what}</td></tr>`;
    }
    h += "</tbody>";
    const t = T.tus || {};
    const lim = M.TUS_binding_limit ? ` · TUS ceiling set by ${String(M.TUS_binding_limit).replace(/^dT$|^DT$/, "temperature rise")}` : "";
    h += `<caption class="small" style="caption-side: bottom; text-align: left; padding-top: .6rem">TUS approach: ${t.approach || "–"}, ${fmt(t.skin_to_target_mm, 0)} mm from skin to target${lim}. TI target dose at 2 mA per pair: ${fmt((T.ti || {}).target_median_Vm, 2)} V/m (median).</caption>`;
    $("#cmp-table").innerHTML = h;
  }

  function drawMap() {
    let h = `<thead><tr><th scope="col">Target</th>${MEAS.map(([k]) => `<th scope="col">${SHORT[k]}</th>`).join("")}</tr></thead><tbody>`;
    for (const [name, T] of Object.entries(S.targets)) {
      const M = T.map || {};
      h += `<tr data-target="${name}" class="${name === state.target ? "is-current" : ""}" tabindex="0"><th scope="row">${T.label} <span class="small">${fmt(T.volume_ml, 2)} ml</span></th>${MEAS.map(([k]) => `<td>${chip(M[`verdict_${k}`])}</td>`).join("")}</tr>`;
    }
    $("#map-table").innerHTML = h + "</tbody>";
    $("#map-table").querySelectorAll("tbody tr").forEach((tr) => {
      const go = () => { setTarget(tr.dataset.target); (ROOT || document.body).scrollIntoView({ behavior: "smooth" }); };
      tr.addEventListener("click", go);
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
    });
  }

  // ------------------------------------------------------------ placement-error chart (inline SVG)
  function hbar(x0, x1, yc, h, r) {
    const t = yc - h / 2, b = yc + h / 2;
    if (Math.abs(x1 - x0) < 2 * r) return `M${x0},${t}H${x1}V${b}H${x0}Z`;
    const s = x1 >= x0 ? -1 : 1;    // rounded corners on the data end only
    return `M${x0},${t}H${x1 + s * r}Q${x1},${t} ${x1},${t + r}V${b - r}Q${x1},${b} ${x1 + s * r},${b}H${x0}Z`;
  }

  function drawChart() {
    const T = S.targets[state.target], fig = $("#pe-chart");
    const groups = [["ti", TI_RUNS], ["tus", TUS_RUNS]];
    const data = [];
    for (const [m, runs] of groups) for (const r of runs) {
      const x = (T[m].runs || {})[r];
      if (x) data.push({ m, r, v: -x.dose_loss_pct, s: x.hotspot_shift_mm });
    }
    if (!data.length) { fig.innerHTML = `<p class="small">No placement-error runs for this target.</p>`; return; }
    const W = 860, L = 270, R = 70, rowH = 28, gapH = 40, top = 30;
    const vals = data.map((d) => d.v);
    const lo = Math.min(-20, Math.floor((Math.min(...vals) - 12) / 20) * 20);
    const hi = Math.max(20, Math.ceil((Math.max(...vals) + 12) / 20) * 20);
    const x = (v) => L + ((v - lo) / (hi - lo)) * (W - L - R);
    let y = top, out = [];
    const ticks = [];
    for (let t = lo; t <= hi; t += 20) ticks.push(t);
    const rowsY = [];
    for (const [m] of groups) {
      const rows = data.filter((d) => d.m === m);
      if (!rows.length) continue;
      out.push(`<text class="grp" x="0" y="${y + 14}">${METHOD[m]}</text>`);
      y += 24;
      for (const d of rows) { rowsY.push([d, y + rowH / 2]); y += rowH; }
      y += gapH - 24;
    }
    const H = y + 6;
    const grid = ticks.map((t) => `<line x1="${x(t)}" x2="${x(t)}" y1="${top - 8}" y2="${H - 10}"/>`).join("");
    const tickText = ticks.map((t) => `<text x="${x(t)}" y="${top - 14}" text-anchor="middle">${t > 0 ? "+" : t < 0 ? "−" : ""}${Math.abs(t)} %</text>`).join("");
    for (const [d, yc] of rowsY) {
      const col = d.m === "ti" ? "var(--ti)" : "var(--tus)";
      const sel = state[d.m] === d.r;
      const xe = x(d.v), x0 = x(0);
      const anchor = d.v < 0 ? "end" : "start", lx = d.v < 0 ? xe - 6 : xe + 6;
      out.push(`<g class="row" data-m="${d.m}" data-r="${d.r}">
        <text x="${L - 12}" y="${yc + 4}" text-anchor="end"${sel ? ' font-weight="600"' : ""}>${RUN_LABEL[d.r]}</text>
        <path class="bar" d="${hbar(x0, xe, yc, 16, 4)}" fill="${col}"/>
        <text class="val" x="${lx}" y="${yc + 4}" text-anchor="${anchor}">${signed(d.v)}</text>
        <rect class="hit" x="0" y="${yc - rowH / 2}" width="${W}" height="${rowH}"/></g>`);
    }
    fig.innerHTML = `<svg viewBox="0 -4 ${W} ${H + 4}" role="img" aria-label="Target dose change under placement error, ${T.label}">
      <g class="grid">${grid}</g>${tickText}
      <line class="zero" x1="${x(0)}" x2="${x(0)}" y1="${top - 8}" y2="${H - 10}"/>${out.join("")}</svg>
      <figcaption class="small">Bars: change in the target's median dose at fixed device output (negative = dose lost). Click a bar to show that placement in the viewer above.</figcaption>`;
    const tip = $("#tip");
    fig.querySelectorAll("g.row").forEach((g) => {
      const d = data.find((q) => q.m === g.dataset.m && q.r === g.dataset.r);
      g.addEventListener("mousemove", (e) => {
        tip.hidden = false;
        tip.innerHTML = `<strong>${METHOD[d.m]}</strong><br>${RUN_LABEL[d.r]}<br>Target dose ${signed(d.v)} · hotspot moved ${fmt(d.s, 0)} mm`;
        tip.style.left = `${Math.min(e.clientX + 14, innerWidth - 300)}px`;
        tip.style.top = `${e.clientY + 14}px`;
        fig.querySelectorAll(".bar").forEach((b) => b.classList.toggle("dim", b.parentNode !== g));
      });
      g.addEventListener("mouseleave", () => { tip.hidden = true; fig.querySelectorAll(".bar").forEach((b) => b.classList.remove("dim")); });
      g.addEventListener("click", () => { setRun(d.m, d.r); (ROOT || document.body).scrollIntoView({ behavior: "smooth" }); });
    });
  }

  // ------------------------------------------------------------ controls
  function fillRuns(m) {
    const T = S.targets[state.target], F = T.files;
    const runs = ["base", ...(m === "ti" ? TI_RUNS : TUS_RUNS), ...(m === "tus" ? ["altskull"] : [])]
      .filter((r) => F[`${m}_${r}`]);
    if (!runs.includes(state[m])) state[m] = "base";
    $(`#run-${m}`).innerHTML = runs.map((r) => `<option value="${r}"${r === state[m] ? " selected" : ""}>${RUN_LABEL[r]}</option>`).join("");
  }

  function refreshText() {
    for (const m of ["ti", "tus"]) $(`#readout-${m}`).textContent = readout(m);
    drawCompare();
    drawChart();
    drawMap();
    document.querySelectorAll("#target-buttons button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.target === state.target)));
    writeHash();
  }

  function setTarget(name) {
    state.target = name;
    state.mm = S.targets[name].centroid_mm.slice();
    fillRuns("ti"); fillRuns("tus");
    refreshText();
    load("ti"); load("tus");
  }

  function setRun(m, r) {
    state[m] = r;
    $(`#run-${m}`).value = r;
    refreshText();
    load(m);
  }

  function bindControls() {
    $("#target-buttons").innerHTML = Object.entries(S.targets)
      .map(([n, T]) => `<button type="button" data-target="${n}" aria-pressed="false">${T.label.replace("Left ", "")}</button>`).join("");
    $("#target-buttons").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setTarget(b.dataset.target)));
    for (const m of ["ti", "tus"]) $(`#run-${m}`).addEventListener("change", (e) => setRun(m, e.target.value));
    const toggle = (id, key, reload = true) => $(id).addEventListener("change", (e) => {
      state[key] = e.target.checked;
      if (reload) { load("ti"); load("tus"); } else { applyView(V.ti.nv); applyView(V.tus.nv); }
    });
    toggle("#opt-v50", "v50");
    toggle("#opt-outline", "outline");
    toggle("#opt-device", "device");
    toggle("#opt-render", "render", false);
  }

  // ------------------------------------------------------------ start
  async function main() {
    if (!document.createElement("canvas").getContext("webgl2")) {
      document.querySelector(".viewers").innerHTML = `<p>This viewer needs WebGL 2, which this browser does not provide. The tables below still work.</p>`;
    }
    S = await (await fetch(url("data/summary.json"))).json();
    state.target = Object.keys(S.targets)[0];
    readHash();
    bindControls();
    if (window.niivue && document.createElement("canvas").getContext("webgl2")) {
      await makeViewer("ti");
      await makeViewer("tus");
      V.ti.nv.broadcastTo(V.tus.nv, { "2d": true, "3d": true });
      V.tus.nv.broadcastTo(V.ti.nv, { "2d": true, "3d": true });
    }
    const keepTI = state.ti, keepTUS = state.tus;
    state.mm = S.targets[state.target].centroid_mm.slice();
    fillRuns("ti"); fillRuns("tus");
    if (keepTI) state.ti = $(`#run-ti option[value="${keepTI}"]`) ? keepTI : "base";
    if (keepTUS) state.tus = $(`#run-tus option[value="${keepTUS}"]`) ? keepTUS : "base";
    $("#run-ti").value = state.ti; $("#run-tus").value = state.tus;
    refreshText();
    if (V.ti.nv) { load("ti"); load("tus"); }
  }

  main().catch((e) => {
    console.error(e);
    (ROOT || document.body).insertAdjacentHTML("afterbegin",
      `<p class="small">Could not start the explorer: ${e.message}. Serve the folder with a web server (python3 -m http.server), not by opening the file directly.</p>`);
  });
})();
