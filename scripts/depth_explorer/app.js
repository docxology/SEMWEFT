"use strict";
const data = JSON.parse(document.getElementById("measurements").textContent);
const $ = (id) => document.getElementById(id);
const color = {
  ink: "#173444",
  teal: "#137e76",
  gold: "#b6662b",
  purple: "#81558c",
  blue: "#386a9c",
  muted: "#a3b4b4",
};
const armColor = {
  ordinary: color.ink,
  field: color.teal,
  classifier: color.purple,
  shuffled: color.gold,
};
const armNames = Object.keys(armColor);
const metricNames = {
  continuation_accuracy: ["Continuation accuracy", "%", 100],
  field_mmd2: ["Field discrepancy", "squared MMD", 1],
  next_token_nll: ["Next-token loss", "nats", 1],
  mean_continuation_margin: ["Continuation margin", "nats", 1],
};
function unpack(p) {
  const bytes = Uint8Array.from(atob(p.bytes), (c) => c.charCodeAt(0));
  const values = new Float64Array(bytes.buffer);
  const at = (...ix) => values[ix.reduce((n, x, k) => n * p.shape[k] + x, 0)];
  return { at, values, shape: p.shape };
}
const arrays = Object.fromEntries(
  Object.entries(data.arrays).map(([key, v]) => [key, unpack(v)]),
);
const traces = Object.fromEntries(
  Object.entries(data.traces).map(([key, v]) => [
    key,
    { xy: unpack(v.xy), lens: unpack(v.lens) },
  ]),
);
const depthCount = arrays.cue_lens.shape[1],
  last = depthCount - 1,
  depths = Array.from({ length: depthCount }, (_, i) => i);
const mean = (v) =>
  v.length ? v.reduce((sum, x) => sum + x, 0) / v.length : NaN;
const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : "—");
function options(id, values, keep) {
  const el = $(id);
  el.replaceChildren(
    ...values.map(([value, label]) => new Option(label, value)),
  );
  if (values.some(([value]) => String(value) === String(keep))) el.value = keep;
}
function stats(target, items) {
  const el = $(target);
  el.replaceChildren(
    ...items.map(([value, label]) => {
      const cell = document.createElement("div");
      cell.className = "stat";
      const strong = document.createElement("strong");
      strong.textContent = value;
      const span = document.createElement("span");
      span.textContent = label;
      cell.append(strong, span);
      return cell;
    }),
  );
}
function keyLegend(id, entries) {
  $(id).replaceChildren(
    ...entries.flatMap(([label, c]) => {
      const dot = document.createElement("i");
      dot.style.background = c;
      return [dot, document.createTextNode(label)];
    }),
  );
}
function extent(values, includeZero = false) {
  const v = values.filter(Number.isFinite);
  if (includeZero) v.push(0);
  if (!v.length) return [-1, 1];
  const lo = Math.min(...v),
    hi = Math.max(...v),
    pad = (hi - lo) * 0.08 || Math.max(0.1, Math.abs(lo) * 0.1);
  return [lo - pad, hi + pad];
}
function short(v) {
  if (Math.abs(v) >= 100) return Math.round(v).toString();
  if (Math.abs(v) >= 10) return String(+v.toFixed(1));
  return String(+v.toFixed(2));
}
function plot(id, xlim, ylim, xlabel, ylabel, ticks = {}) {
  const canvas = $(id),
    w = canvas.clientWidth,
    h = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * ratio);
  canvas.height = Math.round(h * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const left = 55,
    right = w - 14,
    top = 12,
    bottom = h - 48;
  const X = (x) =>
    left + ((x - xlim[0]) / (xlim[1] - xlim[0])) * (right - left);
  const Y = (y) =>
    bottom - ((y - ylim[0]) / (ylim[1] - ylim[0])) * (bottom - top);
  const range = (limits, n) =>
    Array.from(
      { length: n },
      (_, i) => limits[0] + ((limits[1] - limits[0]) * i) / (n - 1),
    );
  const xt = ticks.x || range(xlim, 5),
    yt = ticks.y || range(ylim, 5);
  ctx.font = '12px "Helvetica Neue", Arial';
  ctx.textBaseline = "middle";
  ctx.strokeStyle = "#dce4e2";
  ctx.lineWidth = 1;
  for (const v of yt) {
    ctx.beginPath();
    ctx.moveTo(left, Y(v));
    ctx.lineTo(right, Y(v));
    ctx.stroke();
    ctx.fillStyle = "#53676a";
    ctx.textAlign = "right";
    ctx.fillText(ticks.yLabel ? ticks.yLabel(v) : short(v), left - 6, Y(v));
  }
  for (const v of xt) {
    ctx.textAlign = "center";
    ctx.fillStyle = "#53676a";
    ctx.fillText(ticks.xLabel ? ticks.xLabel(v) : short(v), X(v), bottom + 12);
  }
  ctx.strokeStyle = "#77908e";
  ctx.beginPath();
  ctx.moveTo(left, top);
  ctx.lineTo(left, bottom);
  ctx.lineTo(right, bottom);
  ctx.stroke();
  ctx.fillStyle = color.ink;
  ctx.textAlign = "center";
  ctx.fillText(xlabel, (left + right) / 2, h - 9);
  ctx.save();
  ctx.translate(12, (top + bottom) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(ylabel, 0, 0);
  ctx.restore();
  function line(xs, ys, c, width = 2, dash = []) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, right - left, bottom - top);
    ctx.clip();
    ctx.strokeStyle = c;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    let active = false;
    xs.forEach((x, i) => {
      const y = ys[i];
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        active = false;
        return;
      }
      if (active) ctx.lineTo(X(x), Y(y));
      else ctx.moveTo(X(x), Y(y));
      active = true;
    });
    ctx.stroke();
    ctx.restore();
  }
  function dots(xs, ys, c, r = 3, hollow = false) {
    ctx.save();
    ctx.strokeStyle = c;
    ctx.lineWidth = 1.6;
    ctx.fillStyle = hollow ? "white" : c;
    xs.forEach((x, i) => {
      const y = ys[i];
      if (!Number.isFinite(x) || !Number.isFinite(y)) return;
      ctx.beginPath();
      ctx.arc(X(x), Y(y), r, 0, Math.PI * 2);
      ctx.fill();
      if (hollow) ctx.stroke();
    });
    ctx.restore();
  }
  return {
    canvas,
    ctx,
    X,
    Y,
    left,
    right,
    top,
    bottom,
    line,
    dots,
    xlim,
    ylim,
  };
}
function blank(id, message) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight;
  el.width = w;
  el.height = h;
  const ctx = el.getContext("2d");
  ctx.font = "14px Arial";
  ctx.fillStyle = color.ink;
  ctx.textAlign = "center";
  ctx.fillText(message, w / 2, h / 2);
}
function inspectedDepth(id, value) {
  $(id).max = last;
  $(id).value = value;
}
function updateFamilies() {
  const held = data.rows.filter(
    (r) => r.split === "test" && r.contrast === $("pair").value,
  );
  const families = [...new Set(held.map((r) => r.family))].sort();
  options(
    "family",
    [["all", "All held-out families"], ...families.map((f) => [f, f])],
    $("family").value,
  );
  const ids = Object.keys(traces).filter(
    (i) => data.rows[i].contrast === $("pair").value,
  );
  options(
    "trace",
    ids.map((i) => [i, data.rows[i].id]),
    $("trace").value,
  );
}
function raw(i, d) {
  return d === last
    ? arrays.final_logits.at(i, 0) - arrays.final_logits.at(i, 1)
    : arrays.cue_lens.at(i, d);
}
const depthTicks = depths.filter((x) => x === 0 || x === last || x % 7 === 0);
function updateDepth() {
  const block = +$("block").value,
    dim = +$("dimension").value - 1,
    pair = $("pair").value;
  const ix = data.rows
    .map((row, i) => ({ row, i }))
    .filter(
      (o) =>
        o.row.split === "test" &&
        o.row.contrast === pair &&
        ($("family").value === "all" || o.row.family === $("family").value),
    )
    .map((o) => o.i);
  const side = (i) => (data.rows[i].sense === 0 ? 1 : -1);
  const parts = [0, 1].map((s) => ix.filter((i) => data.rows[i].sense === s));
  const xy = parts.map((group) =>
    [0, 1].map((k) =>
      depths.map((d) =>
        mean(group.map((i) => arrays.cue_fixed_xy.at(i, d, k))),
      ),
    ),
  );
  const choices = data.pairs[pair].choices.map((x) => x.trim());
  const labels = [
    [choices[0], color.teal],
    [choices[1], color.gold],
  ];
  keyLegend("sense-legend", labels);
  $("block-value").textContent = block;
  const tracePlot = plot(
    "trajectory",
    extent(xy.flatMap((a) => a[0])),
    extent(xy.flatMap((a) => a[1])),
    "Final-frame PC1 (model units)",
    "Final-frame PC2",
  );
  xy.forEach(([x, y], s) => {
    tracePlot.line(x, y, labels[s][1]);
    tracePlot.dots([x[block]], [y[block]], labels[s][1], 5, true);
  });
  const full = depths.map((d) => mean(ix.map((i) => side(i) * raw(i, d))));
  const chart = depths.map((d) =>
    mean(ix.map((i) => side(i) * arrays.cue_chart.at(i, d, dim))),
  );
  const lensPlot = plot(
    "lens",
    [0, last],
    extent([...full, ...chart], true),
    "Depth (completed blocks)",
    "Intended − foil (nats)",
    { x: depthTicks },
  );
  lensPlot.line([block, block], lensPlot.ylim, color.muted, 1);
  lensPlot.line(depths, full, color.teal);
  lensPlot.line(depths, chart, color.purple, 2, [5, 3]);
  const y = ix.map((i) => raw(i, block)),
    x = ix.map((i) => arrays.cue_chart.at(i, block, dim)),
    limits = extent([...x, ...y], true);
  const parity = plot(
    "agreement",
    limits,
    limits,
    "Chart + intercept (nats)",
    "Full lens (nats)",
  );
  parity.line(limits, limits, color.muted, 1.3, [4, 3]);
  parts.forEach((group, s) =>
    parity.dots(
      group.map((i) => arrays.cue_chart.at(i, block, dim)),
      group.map((i) => raw(i, block)),
      labels[s][1],
      3.6,
    ),
  );
  const flips = x.filter((v, k) => v >= 0 !== y[k] >= 0).length;
  stats("layer-counters", [
    [ix.length, "Held-out prompts"],
    [
      fmt(
        100 *
          mean(ix.map((i) => (raw(i, block) >= 0 === (side(i) === 1) ? 1 : 0))),
        1,
      ) + "%",
      "Full-lens preference correct",
    ],
    [
      fmt(Math.sqrt(mean(x.map((v, k) => (y[k] - v) ** 2)))) + " nats",
      "RMS of omitted contribution",
    ],
    [flips + " / " + ix.length, "Chart preference reversals"],
  ]);
  $("lens-note").textContent =
    "Depth 0 is the embedding state. Earlier block scores apply the frozen final normalization and vocabulary head as a diagnostic lens. At the last block, the cue score is the observed vocabulary-logit difference. Cue charts are fit separately by depth on training families. The depth path uses one common final-layer frame; passage traces use layer-specific anchor frames. The family selector filters cue results. The trace menu lists the archived token paths for the selected contrast.";
  updateTrace();
}
function updateTrace() {
  const i = +$("trace").value,
    d = +$("block").value,
    t = traces[i];
  if (!t) {
    blank("tokens", "No token trace in this contrast.");
    return;
  }
  const xs = [],
    ys = [];
  for (let k = 0; k < t.xy.shape[1]; k++) {
    xs.push(t.xy.at(d, k, 0));
    ys.push(t.xy.at(d, k, 1));
  }
  $("prefix").max = xs.length - 1;
  let k = Math.min(+$("prefix").value, xs.length - 1);
  $("prefix").value = k;
  const p = plot(
    "tokens",
    extent(xs),
    extent(ys),
    "Anchor-frame PC1 (model units)",
    "Anchor-frame PC2",
  );
  p.line(xs, ys, "#9eb6b1", 1.25);
  p.dots(xs, ys, color.teal, 2.5);
  p.dots([xs[k]], [ys[k]], color.gold, 5.5, true);
  $("prefix-value").textContent =
    k + 1 + " / " + xs.length + " · lens " + fmt(t.lens.at(d, k)) + " nats";
  const words = data.rows[i].tokens,
    mark = document.createElement("mark");
  mark.textContent = words[k];
  $("token-text").replaceChildren(
    document.createTextNode(words.slice(0, k).join("")),
    mark,
    document.createTextNode(words.slice(k + 1).join("")),
  );
}
const peakIndex = new Map(
  data.peaks.map((p) => [[p.contrast, p.depth, p.bandwidth].join("/"), p]),
);
const getPeak = (pair, depth, width) =>
  peakIndex.get([pair, depth, width].join("/"));
let heatGeometry = null;
let tableContrast = "";
function peakTable(pair) {
  if (tableContrast === pair) return;
  const table = document.createElement("table"),
    caption = table.createCaption();
  caption.textContent =
    pair +
    " · fraction of family deletions retaining both peaks. An asterisk marks the full-sample criterion.";
  const head = table.createTHead().insertRow();
  ["Depth", ...data.bandwidths.map((x) => x + " SD")].forEach((text) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = text;
    head.append(th);
  });
  const body = table.createTBody();
  for (const depth of depths) {
    const row = body.insertRow(),
      name = document.createElement("th");
    name.scope = "row";
    name.textContent = depth;
    row.append(name);
    for (const width of data.bandwidths) {
      const cell = getPeak(pair, depth, width);
      row.insertCell().textContent = cell.eligible
        ? (100 * cell.deletion_stability).toFixed(1) +
          "%" +
          (cell.associated ? " *" : "")
        : "Unavailable";
    }
  }
  $("peak-table").replaceChildren(table);
  tableContrast = pair;
}
function shade(p) {
  if (p === null) return "#d8dddd";
  const stops = [
    [232, 242, 236],
    [134, 196, 172],
    [19, 118, 110],
    [23, 68, 88],
  ];
  let v = p * (stops.length - 1);
  const i = Math.min(Math.floor(v), stops.length - 2),
    f = v - i;
  return (
    "rgb(" +
    stops[i]
      .map((x, j) => Math.round(x * (1 - f) + stops[i + 1][j] * f))
      .join(",") +
    ")"
  );
}
function updatePeaks() {
  const pair = $("peak-pair").value,
    d = +$("peak-block").value,
    h = +$("width").value,
    row = getPeak(pair, d, h);
  $("peak-block-value").textContent = d;
  stats("peak-counters", [
    [row.eligible ? row.modes.length : "—", "Prominent maxima"],
    [
      row.associated === null ? "—" : row.associated ? "Yes" : "No",
      "Both senses matched",
    ],
    [
      row.deletion_stability === null
        ? "—"
        : fmt(100 * row.deletion_stability, 1) + "%",
      "Family deletion stability",
    ],
    [h + " SD", "Kernel bandwidth"],
  ]);
  if (row.eligible) {
    const grid = data.peak_grid,
      density = Array.from(unpack(row.density).values);
    const p = plot(
      "kde",
      [grid[0], grid.at(-1)],
      [0, Math.max(...density) * 1.12],
      "Anchor PC1 (training SD)",
      "Occupation density / SD",
    );
    row.sense_medians.forEach((v, s) =>
      p.line([v, v], p.ylim, s ? color.gold : color.teal, 1.4, [4, 3]),
    );
    p.line(grid, density, color.ink);
    const nearest = (x) =>
      Math.round(((x - grid[0]) / (grid.at(-1) - grid[0])) * (grid.length - 1));
    p.dots(
      row.modes,
      row.modes.map((x) => density[nearest(x)]),
      color.purple,
      4,
    );
  } else
    blank(
      "kde",
      "The training anchor has no resolved variation at this depth.",
    );
  const widths = data.bandwidths,
    p = plot(
      "heat",
      [-0.5, last + 0.5],
      [-0.5, widths.length - 0.5],
      "Depth (completed blocks)",
      "Bandwidth / training SD",
      { x: depthTicks, y: widths.map((_, i) => i), yLabel: (i) => widths[i] },
    );
  const cw = (p.right - p.left) / depthCount,
    ch = (p.bottom - p.top) / widths.length;
  widths.forEach((width, j) =>
    depths.forEach((layer) => {
      const cell = getPeak(pair, layer, width),
        cx = p.X(layer),
        cy = p.Y(j);
      p.ctx.fillStyle = shade(cell.deletion_stability);
      p.ctx.fillRect(cx - cw / 2, cy - ch / 2, cw + 0.2, ch + 0.2);
      if (cell.associated) {
        p.ctx.beginPath();
        p.ctx.strokeStyle = "white";
        p.ctx.lineWidth = 1.1;
        p.ctx.arc(cx, cy, Math.max(1.5, Math.min(cw * 0.3, 5)), 0, 2 * Math.PI);
        p.ctx.stroke();
      }
      if (layer === d && width === h) {
        p.ctx.strokeStyle = "#a13c21";
        p.ctx.lineWidth = 2.5;
        p.ctx.strokeRect(
          cx - cw / 2 + 1.2,
          cy - ch / 2 + 1.2,
          cw - 2.4,
          ch - 2.4,
        );
      }
    }),
  );
  heatGeometry = { p, cw, ch };
  peakTable(pair);
  const keep = Object.entries(row.deletion_by_family)
    .filter(([, v]) => v)
    .map(([family]) => family);
  const choices = data.pairs[pair].choices.map((t) => t.trim());
  $("heat-status").textContent = row.eligible
    ? "Layer " +
      d +
      ", bandwidth " +
      h +
      " training SD. Sense medians: " +
      choices
        .map((name, i) => name + " " + fmt(row.sense_medians[i]) + " SD")
        .join(", ") +
      ". Peak locations: " +
      (row.modes.length
        ? row.modes.map((x) => fmt(x) + " SD").join(", ")
        : "none") +
      ". Omitting each of these families preserves both matched peaks: " +
      (keep.join(", ") || "none") +
      "."
    : "Layer " +
      d +
      " has an unresolved training anchor. The modal comparison is unavailable.";
  const rule = data.rule;
  $("rule").textContent =
    "The criterion requires exactly two maxima with prominence at least " +
    100 * rule.prominence_fraction +
    "% of the maximum density. Each mode must fall within " +
    rule.median_match_sd +
    " training SD of a different held-out sense median, and the medians must differ by at least " +
    rule.min_median_separation_sd +
    " SD. The color measures how often the combined criterion survives omission of one entire family. Gray cells have zero training variance.";
}
function updateSeeds() {
  const cohort = $("cohort").value,
    ref = $("reference").value,
    metric = $("metric").value,
    step = +$("step").value;
  const seed = data.seeds,
    unit = metricNames[metric][1],
    scale = metricNames[metric][2];
  const runs = seed.runs.filter((r) => seed.cohorts[cohort].includes(r.seed));
  const steps = runs[0].checkpoints.map((c) => c.step),
    idx = steps.indexOf(step);
  const byArm = Object.fromEntries(
    armNames.map((arm) => [arm, runs.filter((r) => r.arm === arm)]),
  );
  const curves = armNames.map((arm) =>
    steps.map(
      (_, k) =>
        scale * mean(byArm[arm].map((r) => r.checkpoints[k].test[metric])),
    ),
  );
  const xs = steps.map((_, k) => k);
  const p = plot(
    "learning",
    [0, steps.length - 1],
    extent(curves.flat(), true),
    "Saved training update",
    metricNames[metric][0] + " (" + unit + ")",
    { x: xs, xLabel: (i) => steps[i] },
  );
  p.line([idx, idx], p.ylim, color.muted, 1);
  armNames.forEach((arm, k) => {
    p.line(xs, curves[k], armColor[arm]);
    p.dots(xs, curves[k], armColor[arm], 3);
  });
  keyLegend(
    "arm-legend",
    armNames.map((arm) => [arm, armColor[arm]]),
  );
  const ids = seed.cohorts[cohort];
  const value = (arm, id) =>
    byArm[arm].find((r) => r.seed === id).checkpoints[idx].test[metric];
  const diffs = ids.map((id) => scale * (value("field", id) - value(ref, id)));
  const positions = ids.map((_, k) => k),
    du = metric === "continuation_accuracy" ? "pp" : unit;
  const s = plot(
    "paired",
    [-0.5, ids.length - 0.5],
    extent(diffs, true),
    "Paired training seed",
    "Field − " + ref + " (" + du + ")",
    { x: positions, xLabel: (i) => ids[i] },
  );
  s.line(s.xlim, [0, 0], color.muted, 1);
  positions.forEach((k) => {
    const c = seed.cohorts.original.includes(ids[k]) ? color.gold : color.teal;
    s.line([k, k], [0, diffs[k]], c, 1.8);
    s.dots([k], [diffs[k]], c, 3.6);
  });
  const result = seed.contrasts.find(
    (r) =>
      r.cohort === cohort &&
      r.reference === ref &&
      r.metric === metric &&
      r.step === step,
  );
  stats("seed-counters", [
    [ids.length, "Paired seeds"],
    [fmt(mean(diffs)) + " " + du, "Mean paired difference"],
    [
      result
        ? result.bootstrap_95.map((v) => fmt(scale * v)).join(" to ")
        : "—",
      "Endpoint bootstrap interval (" + du + ")",
    ],
    [
      diffs.filter((v) => v > 0).length + " / " + ids.length,
      "Positive paired differences",
    ],
  ]);
  $("seed-note").textContent =
    (result
      ? "The interval resamples seed-level differences. "
      : "Intervals are reported at the prespecified final update. ") +
    "Each seed contributes one field run and one matched comparator at each checkpoint. Earlier observations reuse the same training runs. Higher accuracy and margin favor the field objective; lower discrepancy and loss favor it.";
}
const nativeMetrics = {
  field_mmd2: ["Field discrepancy", "squared MMD"],
  fiber_rms: ["Fiber RMS", "nats"],
  chart_reversal_count: ["Preference reversal", "%"],
};
function updateNative() {
  const panel = $("native");
  panel.hidden = $("cohort").value !== "fresh";
  if (panel.hidden) return;
  const arm = $("native-arm").value,
    metric = $("native-metric").value,
    step = +$("step").value;
  const study = data.seed_depth,
    records = study.measurements.filter((row) => row.arm === arm);
  const steps = [...new Set(records.map((row) => row.step))].sort(
      (a, b) => a - b,
    ),
    clock = steps.map((_, i) => i);
  const names = study.depth_labels,
    colors = [color.gold, color.purple, color.teal];
  function value(depth, update, field) {
    return mean(
      records
        .filter((r) => r.step === update)
        .map((r) => {
          const layer = r.layers.find((l) => l.depth === depth);
          return field === "chart_reversal_count"
            ? (100 * layer[field]) / layer.test_examples
            : layer[field];
        }),
    );
  }
  const ys = names.map((_, depth) => steps.map((t) => value(depth, t, metric)));
  const p = plot(
    "native-curves",
    [0, steps.length - 1],
    extent(ys.flat(), true),
    "Saved training update",
    nativeMetrics[metric].join(" · "),
    { x: clock, xLabel: (i) => steps[i] },
  );
  const k = steps.indexOf(step);
  p.line([k, k], p.ylim, color.muted, 1);
  ys.forEach((line, d) => {
    p.line(clock, line, colors[d % colors.length]);
    p.dots(clock, line, colors[d % colors.length]);
  });
  keyLegend(
    "native-legend",
    names.map((label, i) => [label, colors[i % colors.length]]),
  );
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const label of [
    "Depth",
    "Squared MMD",
    "Fiber RMS (nats)",
    "Reversals (%)",
  ]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    head.append(th);
  }
  const body = table.createTBody();
  names.forEach((name, d) => {
    const row = body.insertRow();
    row.insertCell().textContent = name;
    Object.keys(nativeMetrics).forEach(
      (key) =>
        (row.insertCell().textContent = fmt(
          value(d, step, key),
          key === "chart_reversal_count" ? 1 : 3,
        )),
    );
  });
  $("native-table").replaceChildren(table);
}
let tab = "depth";
function draw() {
  if (tab === "depth") updateDepth();
  else if (tab === "peaks") updatePeaks();
  else {
    updateSeeds();
    updateNative();
  }
}
const pairs = data.pair_order.map((p) => [
  p,
  p + " · " + data.pairs[p].choices.map((s) => s.trim()).join(" / "),
]);
options("pair", pairs);
options("peak-pair", pairs);
options(
  "width",
  data.bandwidths.map((v) => [v, v + " training SD"]),
  data.bandwidths[1],
);
inspectedDepth("block", last);
inspectedDepth("peak-block", Math.round(last / 2));
options(
  "native-arm",
  armNames.map((a) => [a, a]),
  "field",
);
options(
  "native-metric",
  Object.entries(nativeMetrics).map(([k, v]) => [k, v[0]]),
);
options(
  "reference",
  armNames.filter((a) => a !== "field").map((a) => [a, a]),
  "ordinary",
);
options(
  "metric",
  Object.entries(metricNames).map(([k, v]) => [k, v[0]]),
);
const steps = data.seeds.runs[0].checkpoints.map((c) => c.step);
options(
  "step",
  steps.map((s) => [s, s]),
  steps.at(-1),
);
updateFamilies();
$("prefix").value = 0;
draw();
for (const button of document.querySelectorAll("[data-tab]"))
  button.addEventListener("click", () => {
    tab = button.dataset.tab;
    for (const p of document.querySelectorAll(".view")) p.hidden = p.id !== tab;
    for (const b of document.querySelectorAll("[data-tab]"))
      b.setAttribute("aria-pressed", String(b === button));
    draw();
  });
$("pair").addEventListener("change", () => {
  updateFamilies();
  updateDepth();
});
for (const id of [
  "family",
  "dimension",
  "trace",
  "peak-pair",
  "width",
  "cohort",
  "metric",
  "reference",
  "step",
  "native-arm",
  "native-metric",
])
  $(id).addEventListener("change", draw);
for (const id of ["block", "prefix", "peak-block"])
  $(id).addEventListener("input", draw);
$("heat").addEventListener("click", (e) => {
  const { p, cw, ch } = heatGeometry,
    box = p.canvas.getBoundingClientRect();
  const x = e.clientX - box.left,
    y = e.clientY - box.top;
  if (x < p.left || x >= p.right || y < p.top || y >= p.bottom) return;
  $("peak-block").value = Math.floor((x - p.left) / cw);
  $("width").value =
    data.bandwidths[
      Math.min(data.bandwidths.length - 1, Math.floor((p.bottom - y) / ch))
    ];
  updatePeaks();
});
$("heat").addEventListener("keydown", (e) => {
  const d = +$("peak-block").value,
    w = data.bandwidths.indexOf(+$("width").value);
  const keys = {
    ArrowLeft: [Math.max(0, d - 1), w],
    ArrowRight: [Math.min(last, d + 1), w],
    ArrowUp: [d, Math.min(data.bandwidths.length - 1, w + 1)],
    ArrowDown: [d, Math.max(0, w - 1)],
    Home: [0, w],
    End: [last, w],
  };
  if (!Object.hasOwn(keys, e.key)) return;
  e.preventDefault();
  const [layer, width] = keys[e.key];
  $("peak-block").value = layer;
  $("width").value = data.bandwidths[width];
  updatePeaks();
});
for (const [source, hash] of Object.entries(data.source_hashes)) {
  const line = document.createElement("div");
  line.className = "source";
  line.textContent = source + " · SHA-256 ";
  const code = document.createElement("code");
  code.textContent = hash;
  line.append(code);
  $("sources").append(line);
}
let request;
window.addEventListener("resize", () => {
  cancelAnimationFrame(request);
  request = requestAnimationFrame(draw);
});
