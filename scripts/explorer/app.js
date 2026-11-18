"use strict";
(() => {
  const data = JSON.parse(document.getElementById("observations").textContent);
  const el = (id) => document.getElementById(id);
  const set = (id, value) => {
    el(id).textContent = value;
  };
  const value = (id) => Number(el(id).value);
  const paint = {
    ink: "#19393d",
    line: "#bbc9bf",
    muted: "#526865",
    white: "#fffffa",
    teal: "#126e68",
    rust: "#a65130",
    blue: "#287281",
    path: "#ffe491",
    outline: "#213633",
  };
  const n = data.axes[0].length;
  const rows = new Map(data.rows.map((r) => [r.key, r]));
  const decoded = new Map();
  const figures = new Map();
  const palettes = {
    density: [
      [16, 42, 66],
      [33, 108, 120],
      [137, 181, 138],
      [241, 232, 160],
    ],
    intensity: [
      [40, 100, 129],
      [250, 247, 232],
      [174, 73, 31],
    ],
  };
  const state = {
    fiber: false,
    zoom: 1,
    cx: 0.5,
    cy: 0.5,
    cell: null,
    pointer: null,
  };
  const limits = (x, low, high) => Math.max(low, Math.min(high, x));
  const fmt = (x, digits = 3) =>
    Number.isFinite(x)
      ? x.toLocaleString("en-US", {
          maximumFractionDigits: digits,
          useGrouping: false,
        })
      : "unavailable";
  const sci = (x) => (Number.isFinite(x) ? x.toExponential(2) : "unavailable");
  const dim = () => value("dimension");
  const selected = () => rows.get(el("prompt").value);
  const subset = () =>
    data.cohorts[el("cohort").value].keys.map((k) => rows.get(k));
  const gridKey = () =>
    [el("cohort").value, dim(), value("bandwidth")].join("/");
  const maxDensity = () => data.densityMax[dim() + "/" + value("bandwidth")];
  const option = (id, label, v) => el(id).add(new Option(label, v));
  const decomposition = (r) => r.decomposition.find((d) => d.dim === dim());
  function unpack(encoded) {
    const buffer = Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
    const view = new DataView(buffer.buffer);
    return Float32Array.from({ length: buffer.length / 4 }, (_, i) =>
      view.getFloat32(4 * i, true),
    );
  }
  function grid() {
    const id = gridKey();
    if (!decoded.has(id)) {
      const fields = data.grids[id];
      const newGrid = { peak: fields.peak };
      for (const key of [
        "density",
        "intensity",
        "current",
        "effective_n",
        "effective_families",
      ])
        newGrid[key] = unpack(fields[key]);
      decoded.set(id, newGrid);
    }
    return decoded.get(id);
  }
  function supported(g, i) {
    return (
      g.density[i] > 0 &&
      g.density[i] >= value("floor") * g.peak &&
      g.effective_n[i] >= value("support") &&
      g.effective_families[i] >= value("family-support") &&
      Number.isFinite(g.intensity[i])
    );
  }
  function color(palette, x) {
    const z = limits(x, 0, 1) * (palette.length - 1);
    const lo = Math.min(Math.floor(z), palette.length - 2);
    return palette[lo].map((v, j) =>
      Math.round(v + (z - lo) * (palette[lo + 1][j] - v)),
    );
  }
  function resetView() {
    Object.assign(state, {
      zoom: 1,
      cx: 0.5,
      cy: 0.5,
      cell: null,
      pointer: null,
    });
  }
  function boundView() {
    const half = 0.5 / state.zoom;
    state.cx = limits(state.cx, half, 1 - half);
    state.cy = limits(state.cy, half, 1 - half);
  }
  function viewport(j) {
    const [low, high] = data.bounds[j], width = high - low;
    const center = j === 0 ? state.cx : state.cy;
    return [
      low + width * (center - 0.5 / state.zoom),
      low + width * (center + 0.5 / state.zoom),
    ];
  }
  function frame(canvas, xlim, ylim, xname, yname) {
    const width = Math.round(canvas.clientWidth),
      height = Math.round(canvas.clientHeight);
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    if (
      canvas.width !== Math.round(dpr * width) ||
      canvas.height !== Math.round(dpr * height)
    ) {
      canvas.width = Math.round(dpr * width);
      canvas.height = Math.round(dpr * height);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const p = {
      left: 54,
      top: 7,
      right: width - 9,
      bottom: height - 39,
      ctx,
      xlim,
      ylim,
    };
    p.w = p.right - p.left;
    p.h = p.bottom - p.top;
    p.x = (val) => p.left + (p.w * (val - xlim[0])) / (xlim[1] - xlim[0]);
    p.y = (val) => p.bottom - (p.h * (val - ylim[0])) / (ylim[1] - ylim[0]);
    p.dataX = (x) => xlim[0] + ((x - p.left) / p.w) * (xlim[1] - xlim[0]);
    p.dataY = (y) => ylim[0] + ((p.bottom - y) / p.h) * (ylim[1] - ylim[0]);
    p.clip = () => {
      ctx.save();
      ctx.beginPath();
      ctx.rect(p.left, p.top, p.w, p.h);
      ctx.clip();
    };
    p.within = (x, y) =>
      x >= p.left && x <= p.right && y >= p.top && y <= p.bottom;
    ctx.fillStyle = paint.muted;
    ctx.strokeStyle = paint.line;
    ctx.lineWidth = 1;
    ctx.font = "10px system-ui";
    function ticks(bounds) {
      const ideal = (bounds[1] - bounds[0]) / 4,
        magnitude = 10 ** Math.floor(Math.log10(ideal));
      const step =
        [1, 2, 2.5, 5, 10].reduce((best, k) =>
          Math.abs(Math.log((k * magnitude) / ideal)) <
          Math.abs(Math.log((best * magnitude) / ideal))
            ? k
            : best,
        ) * magnitude;
      const start = Math.ceil(bounds[0] / step - 1e-10) * step,
        output = [];
      for (let k = 0; start + k * step <= bounds[1] + step * 1e-8; k++)
        output.push(start + k * step);
      return output;
    }
    const tick = (val) =>
      val !== 0 && Math.abs(val) < 0.01 ? val.toExponential(0) : fmt(val, 2);
    for (const x of ticks(xlim)) {
      const px = p.x(x);
      ctx.textAlign = "center";
      ctx.fillText(tick(x), px, p.bottom + 14);
      ctx.beginPath();
      ctx.moveTo(px, p.bottom);
      ctx.lineTo(px, p.bottom + 3);
      ctx.stroke();
    }
    for (const y of ticks(ylim)) {
      const py = p.y(y);
      ctx.textAlign = "right";
      ctx.fillText(tick(y), p.left - 5, py + 3);
      ctx.beginPath();
      ctx.moveTo(p.left - 3, py);
      ctx.lineTo(p.left, py);
      ctx.stroke();
    }
    ctx.strokeRect(p.left, p.top, p.w, p.h);
    ctx.fillStyle = paint.ink;
    ctx.textAlign = "center";
    ctx.font = "11px system-ui";
    ctx.fillText(xname, p.left + p.w / 2, height - 6);
    ctx.save();
    ctx.translate(11, p.top + p.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yname, 0, 0);
    ctx.restore();
    figures.set(canvas.id, p);
    return p;
  }
  function line(ctx, x1, y1, x2, y2) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }
  function point(ctx, x, y, r, fill, stroke) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
  function arrow(ctx, x, y, dx, dy, length) {
    const angle = Math.atan2(dy, dx),
      tipX = x + length * Math.cos(angle),
      tipY = y + length * Math.sin(angle);
    ctx.strokeStyle = "#f6f0dc";
    ctx.lineWidth = 3;
    line(ctx, x, y, tipX, tipY);
    ctx.strokeStyle = paint.outline;
    ctx.lineWidth = 1.3;
    line(ctx, x, y, tipX, tipY);
    for (const offset of [-0.58, 0.58])
      line(
        ctx,
        tipX,
        tipY,
        tipX - 4 * Math.cos(angle + offset),
        tipY - 4 * Math.sin(angle + offset),
      );
  }
  let rasterKey = "",
    layers = {};
  function raster(g) {
    const key = [
      gridKey(),
      value("floor"),
      value("support"),
      value("family-support"),
    ].join("/");
    if (rasterKey === key) return layers;
    const maximum = maxDensity(),
      count = dim() === 2 ? n : 1;
    const minimum = value("support"),
      families = value("family-support"),
      floor = value("floor") * g.peak;
    const result = {};
    for (const field of ["density", "intensity"]) {
      const layer = document.createElement("canvas");
      layer.width = n;
      layer.height = count;
      const ctx = layer.getContext("2d"),
        pixels = ctx.createImageData(n, count);
      for (let j = 0; j < count; j++)
        for (let i = 0; i < n; i++) {
          const k = j * n + i,
            pos = ((count - 1 - j) * n + i) * 4;
          const v =
            field === "density"
              ? g.density[k] / maximum
              : 0.5 + (0.5 * g.intensity[k]) / data.scoreMax;
          const inside =
            g.density[k] > 0 &&
            g.density[k] >= floor &&
            g.effective_n[k] >= minimum &&
            g.effective_families[k] >= families &&
            Number.isFinite(g.intensity[k]);
          const rgb =
            field === "intensity" && !inside
              ? (i + j) % 5 === 0
                ? [166, 182, 172]
                : [228, 233, 225]
              : color(palettes[field], v);
          pixels.data.set([...rgb, 255], pos);
        }
      ctx.putImageData(pixels, 0, 0);
      result[field] = layer;
    }
    layers = result;
    rasterKey = key;
    return result;
  }
  function heatmap(p, g, field) {
    const layer = raster(g)[field],
      ax = data.axes[0],
      ay = data.axes[1];
    const stepX = ax[1] - ax[0],
      stepY = ay[1] - ay[0];
    const l = p.x(ax[0] - stepX / 2),
      r = p.x(ax[n - 1] + stepX / 2),
      t = p.y(ay[n - 1] + stepY / 2),
      b = p.y(ay[0] - stepY / 2);
    p.ctx.imageSmoothingEnabled = false;
    p.ctx.drawImage(layer, l, t, r - l, b - t);
  }
  function curve(p, g, field) {
    const ctx = p.ctx,
      ax = data.axes[0],
      values = g[field];
    if (field === "intensity") {
      ctx.fillStyle = "#e4e9e1";
      for (let i = 0; i < n; i++)
        if (!supported(g, i)) {
          const step = ax[1] - ax[0],
            x = p.x(ax[i] - step / 2),
            width = p.x(ax[i] + step) - p.x(ax[i]);
          ctx.fillRect(x, p.top, width + 0.25, p.h);
          ctx.strokeStyle = "#b0beb2";
          ctx.lineWidth = 0.7;
          for (let y = p.top; y < p.bottom; y += 12)
            line(ctx, x, y + width, x + width, y);
        }
      ctx.strokeStyle = paint.line;
      ctx.lineWidth = 1;
      line(ctx, p.left, p.y(0), p.right, p.y(0));
    }
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i < n; i++) {
      if (field === "intensity" && !supported(g, i)) {
        pen = false;
        continue;
      }
      const x = p.x(ax[i]),
        y = p.y(values[i]);
      if (pen) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
      pen = true;
    }
    ctx.strokeStyle = field === "density" ? paint.teal : paint.rust;
    ctx.lineWidth = 2.2;
    ctx.stroke();
  }
  function current(p, g) {
    const d = dim(),
      ctx = p.ctx,
      ax = data.axes[0],
      ay = data.axes[1],
      vectors = [];
    const stride = Math.max(
      1,
      Math.round((n - 1) / state.zoom / (d === 2 ? 8 : 12)),
    );
    let maximum = 0;
    for (let j = 0; j < (d === 2 ? n : 1); j += stride)
      for (let i = 0; i < n; i += stride) {
        const k = j * n + i,
          x = p.x(ax[i]),
          y = d === 2 ? p.y(ay[j]) : p.top + p.h * 0.13;
        if (!p.within(x, y) || !supported(g, k)) continue;
        const vx = (g.current[k * d] * p.w) / (p.xlim[1] - p.xlim[0]);
        const vy =
          d === 2 ? (-g.current[k * d + 1] * p.h) / (p.ylim[1] - p.ylim[0]) : 0;
        const norm = Math.hypot(vx, vy);
        maximum = Math.max(maximum, norm);
        vectors.push([x, y, vx, vy, norm]);
      }
    for (const [x, y, vx, vy, m] of vectors)
      if (m > 0.05 * maximum) arrow(ctx, x, y, vx, vy, 3 + (12 * m) / maximum);
  }
  function trajectory(p, field) {
    const row = selected(),
      xy = row.prefix_xy,
      end = value("token"),
      ctx = p.ctx;
    if (dim() === 1) {
      const x = p.x(xy[end][0]);
      ctx.strokeStyle = "#53685d";
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      line(ctx, x, p.top, x, p.bottom);
      ctx.setLineDash([]);
      // Rug marks show every visited prefix through the chosen token, without imposing a response value.
      for (const coords of xy.slice(0, end + 1)) {
        ctx.strokeStyle = "#788a73";
        line(ctx, p.x(coords[0]), p.bottom - 4, p.x(coords[0]), p.bottom);
      }
      point(ctx, x, p.bottom - 4, 3, paint.path, paint.outline);
      return;
    }
    const trace = () => {
      ctx.beginPath();
      xy.slice(0, end + 1).forEach(([x, y], i) => {
        if (i) ctx.lineTo(p.x(x), p.y(y));
        else ctx.moveTo(p.x(x), p.y(y));
      });
      ctx.stroke();
    };
    ctx.lineJoin = "round";
    ctx.strokeStyle = paint.outline;
    ctx.lineWidth = 2.8;
    trace();
    ctx.strokeStyle = paint.path;
    ctx.lineWidth = 1.35;
    trace();
    point(
      ctx,
      p.x(xy[end][0]),
      p.y(xy[end][1]),
      4.2,
      paint.path,
      paint.outline,
    );
  }
  function nearestIndex(v, arr) {
    return limits(Math.round((v - arr[0]) / (arr[1] - arr[0])), 0, n - 1);
  }
  function map(canvasId, field) {
    const two = dim() === 2,
      g = grid(),
      canvas = el(canvasId);
    const yl = two
      ? viewport(1)
      : field === "density"
        ? [0, maxDensity() * 1.04]
        : [-data.scoreMax, data.scoreMax];
    const p = frame(
      canvas,
      viewport(0),
      yl,
      "Bank-chart PC 1",
      two
        ? "Bank-chart PC 2"
        : field === "density"
          ? "Density / unit"
          : "Log-odds (nats)",
    );
    p.clip();
    if (two) heatmap(p, g, field);
    else curve(p, g, field);
    if (el("show-current").checked) current(p, g);
    if (el("show-path").checked) trajectory(p, field);
    if (state.cell) {
      const [i, j] = state.cell,
        x = p.x(data.axes[0][i]),
        y = two ? p.y(data.axes[1][j]) : p.top + p.h * 0.52;
      p.ctx.strokeStyle = paint.ink;
      p.ctx.lineWidth = 2;
      line(p.ctx, x - 5, y, x + 5, y);
      line(p.ctx, x, y - 5, x, y + 5);
      p.ctx.strokeStyle = "#fff";
      p.ctx.lineWidth = 1;
      line(p.ctx, x - 4, y, x + 4, y);
      line(p.ctx, x, y - 4, x, y + 4);
    }
    p.ctx.restore();
  }
  function readCell() {
    const g = grid();
    if (!state.cell) {
      set(
        "cell-readout",
        "Select a map location to inspect its support and value.",
      );
      return;
    }
    const [i, j] = state.cell,
      k = (dim() === 2 ? j * n : 0) + i;
    const position =
      dim() === 2
        ? fmt(data.axes[0][i], 1) + ", " + fmt(data.axes[1][j], 1)
        : fmt(data.axes[0][i], 1);
    set(
      "cell-readout",
      "PC (" +
        position +
        ") · density " +
        sci(g.density[k]) +
        " · effective prefixes " +
        fmt(g.effective_n[k], 1) +
        " · effective families " +
        fmt(g.effective_families[k], 2) +
        (supported(g, k)
          ? " · intensity " + fmt(g.intensity[k]) + " nats"
          : " · intensity masked"),
    );
  }
  let lastCoverage = "";
  function coverage() {
    const key = [
      gridKey(),
      value("floor"),
      value("support"),
      value("family-support"),
    ].join("/");
    if (key === lastCoverage) return;
    const g = grid();
    let total = 0,
      covered = 0,
      count = 0;
    for (let i = 0; i < g.density.length; i++) {
      total += g.density[i];
      if (supported(g, i)) {
        covered += g.density[i];
        count++;
      }
    }
    set(
      "coverage",
      fmt((100 * count) / g.density.length, 1) +
        "% of grid cells supported · " +
        fmt((100 * covered) / total, 1) +
        "% of in-domain occupation mass",
    );
    lastCoverage = key;
  }
  function fields() {
    map("occupation", "density");
    map("intensity", "intensity");
    const unit = dim() === 2 ? "unit area" : "unit length";
    set("occupation-desc", "Prefix visit density per " + unit);
    set("density-range", "0 to " + sci(maxDensity()) + " / " + unit);
    set("score-range", "−" + data.scoreMax + " to +" + data.scoreMax + " nats");
    for (const e of document.querySelectorAll(".gradient"))
      e.hidden = dim() === 1;
    el("zoom-in").disabled = state.zoom >= 8;
    el("zoom-out").disabled = state.zoom <= 1;
    for (const id of ["occupation", "intensity"])
      el(id).style.touchAction = state.zoom > 1 ? "none" : "pan-y";
    readCell();
    coverage();
  }
  function scatter() {
    const canvas = el("scatter"),
      cohort = subset(),
      points = cohort.map((r) => {
        const d = decomposition(r);
        return { row: r, x: d.intercept + d.chart, y: r.full_logodds };
      });
    // Fix both axes across dimensions and cohorts. A point on y=x has zero fiber term.
    const span = Math.ceil(
      Math.max(
        ...data.rows.flatMap((r) => [
          Math.abs(r.full_logodds),
          ...r.decomposition.map((d) => Math.abs(d.intercept + d.chart)),
        ]),
      ),
    );
    const p = frame(
      canvas,
      [-span, span],
      [-span, span],
      "Intercept + chart term (nats)",
      "Observed log-odds (nats)",
    );
    p.clip();
    const ctx = p.ctx;
    ctx.strokeStyle = paint.line;
    ctx.setLineDash([4, 3]);
    line(ctx, p.x(-span), p.y(-span), p.x(span), p.y(span));
    ctx.setLineDash([]);
    for (const pt of points) {
      if (pt.row.key === selected().key) continue;
      point(
        ctx,
        p.x(pt.x),
        p.y(pt.y),
        3.8,
        pt.row.sense === "finance" ? paint.rust : paint.blue,
        paint.white,
      );
    }
    const s = points.find((pt) => pt.row.key === selected().key);
    ctx.strokeStyle = paint.ink;
    ctx.setLineDash([2, 2]);
    line(ctx, p.x(s.x), p.y(s.x), p.x(s.x), p.y(s.y));
    ctx.setLineDash([]);
    point(
      ctx,
      p.x(s.x),
      p.y(s.y),
      5.2,
      s.row.sense === "finance" ? paint.rust : paint.blue,
      paint.outline,
    );
    ctx.restore();
    p.points = points;
  }
  function terms() {
    const r = selected(),
      d = decomposition(r);
    const items = [
      ["Training intercept", d.intercept],
      ["Chart contribution", d.chart],
      ["Fiber contribution", d.fiber],
      ["Observed log-odds", r.full_logodds],
    ];
    const span = Math.max(
      ...data.rows.flatMap((x) => [
        Math.abs(x.full_logodds),
        ...x.decomposition.flatMap((c) => [
          Math.abs(c.intercept),
          Math.abs(c.chart),
          Math.abs(c.fiber),
        ]),
      ]),
    );
    const holder = el("terms");
    holder.replaceChildren();
    for (const [name, x] of items) {
      const term = document.createElement("div"),
        head = document.createElement("div"),
        track = document.createElement("div");
      const a = document.createElement("span"),
        b = document.createElement("strong"),
        bar = document.createElement("i");
      head.className = "term-head";
      track.className = "term-track";
      a.textContent = name;
      b.textContent = (x >= 0 ? "+" : "") + fmt(x);
      bar.style.left = 50 + (50 * Math.min(x, 0)) / span + "%";
      bar.style.width = (50 * Math.abs(x)) / span + "%";
      if (x < 0) bar.className = "negative";
      head.append(a, b);
      track.append(bar);
      term.append(head, track);
      holder.append(term);
    }
    set(
      "closure",
      "|observed − sum of terms| = " +
        sci(Math.abs(r.full_logodds - d.intercept - d.chart - d.fiber)) +
        " nats",
    );
  }
  function inspector() {
    const r = selected(),
      idx = state.fiber ? r.ids.length - 1 : value("token"),
      offset = r.offsets[idx];
    set("token-output", idx + 1 + " / " + r.ids.length);
    set(
      "selected-meta",
      r.medium +
        " · " +
        r.family.replaceAll("_", " ") +
        " · " +
        r.sense +
        " context",
    );
    const text = el("prompt-text"),
      mark = document.createElement("mark");
    mark.textContent = r.text.slice(offset[0], offset[1]);
    text.replaceChildren(
      r.text.slice(0, offset[0]),
      mark,
      r.text.slice(offset[1]),
    );
    if (state.fiber) {
      const pref = r.full_logodds >= 0 ? "finance" : "geography";
      set(
        "prompt-detail",
        "Terminal preference " +
          pref +
          " · measured finance − geography " +
          fmt(r.full_logodds) +
          " nats · two-token probability mass " +
          fmt(100 * (r.option_probability[0] + r.option_probability[1]), 4) +
          "%",
      );
    } else
      set(
        "prompt-detail",
        "Token ID " +
          r.ids[idx] +
          " · bank at prefix " +
          (r.bank_index + 1) +
          " · measured finance − geography " +
          fmt(r.prefix_logodds[idx]) +
          " nats · position (" +
          r.prefix_xy[idx]
            .slice(0, dim())
            .map((v) => fmt(v, 2))
            .join(", ") +
          ")",
      );
  }
  function render() {
    inspector();
    if (state.fiber) {
      scatter();
      terms();
    } else fields();
  }
  function selectPrompt() {
    const r = selected();
    el("token").max = r.ids.length - 1;
    el("token").value = r.bank_index;
    render();
  }
  function updateCohort() {
    const old = el("prompt").value,
      group = subset();
    el("prompt").replaceChildren();
    for (const r of group)
      option(
        "prompt",
        r.family.replaceAll("_", " ") +
          " · " +
          r.sense +
          " · " +
          (r.variant + 1),
        r.key,
      );
    if (group.some((r) => r.key === old)) el("prompt").value = old;
    const count = group.reduce((sum, r) => sum + r.ids.length, 0);
    set("n-prompts", group.length);
    set("n-points", count);
    set("n-steps", count - group.length);
    resetView();
    selectPrompt();
  }
  function mode(fiber) {
    state.fiber = fiber;
    el("field-tab").setAttribute("aria-pressed", String(!fiber));
    el("fiber-tab").setAttribute("aria-pressed", String(fiber));
    el("fiber-view").hidden = !fiber;
    el("field-view").hidden = fiber;
    el("field-controls").hidden = fiber;
    el("token-controls").hidden = fiber;
    render();
  }
  function pan(dx, dy) {
    state.cx += dx / state.zoom;
    if (dim() === 2) state.cy += dy / state.zoom;
    boundView();
    fields();
  }
  for (const id of ["occupation", "intensity"]) {
    const canvas = el(id);
    function loc(event) {
      const rect = canvas.getBoundingClientRect();
      return [event.clientX - rect.left, event.clientY - rect.top];
    }
    canvas.addEventListener("pointerdown", (event) => {
      const [x, y] = loc(event),
        p = figures.get(id);
      if (!p.within(x, y)) return;
      state.pointer = { x, y, startX: x, startY: y, drag: false };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!state.pointer) return;
      const [x, y] = loc(event),
        old = state.pointer,
        p = figures.get(id);
      if (
        state.zoom > 1 &&
        (old.drag || Math.hypot(x - old.startX, y - old.startY) > 3)
      ) {
        old.drag = true;
        canvas.classList.add("dragging");
        pan((old.x - x) / p.w, (y - old.y) / p.h);
      }
      old.x = x;
      old.y = y;
    });
    canvas.addEventListener("pointerup", (event) => {
      if (!state.pointer) return;
      const [x, y] = loc(event),
        p = figures.get(id);
      if (!state.pointer.drag && p.within(x, y)) {
        state.cell = [
          nearestIndex(p.dataX(x), data.axes[0]),
          dim() === 2 ? nearestIndex(p.dataY(y), data.axes[1]) : 0,
        ];
        fields();
      }
      state.pointer = null;
      canvas.classList.remove("dragging");
    });
    canvas.addEventListener("pointercancel", () => {
      state.pointer = null;
      canvas.classList.remove("dragging");
    });
    canvas.addEventListener("keydown", (event) => {
      const directions = {
        ArrowLeft: [-0.1, 0],
        ArrowRight: [0.1, 0],
        ArrowUp: [0, 0.1],
        ArrowDown: [0, -0.1],
      };
      if (event.key in directions && state.zoom > 1) {
        event.preventDefault();
        pan(...directions[event.key]);
      }
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        const p = figures.get(id);
        state.cell = [
          nearestIndex(p.dataX(p.left + p.w / 2), data.axes[0]),
          dim() === 2
            ? nearestIndex(p.dataY(p.top + p.h / 2), data.axes[1])
            : 0,
        ];
        fields();
      }
    });
  }
  el("scatter").addEventListener("click", (e) => {
    const canvas = el("scatter"),
      p = figures.get("scatter"),
      rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left,
      y = e.clientY - rect.top;
    const ranked = p.points
      .map((pt) => [Math.hypot(p.x(pt.x) - x, p.y(pt.y) - y), pt.row.key])
      .sort((a, b) => a[0] - b[0]);
    if (ranked[0][0] < 16) {
      el("prompt").value = ranked[0][1];
      selectPrompt();
    }
  });
  el("field-tab").onclick = () => mode(false);
  el("fiber-tab").onclick = () => mode(true);
  for (const [id, factor] of [
    ["zoom-in", 2],
    ["zoom-out", 0.5],
  ])
    el(id).onclick = () => {
      state.zoom = limits(state.zoom * factor, 1, 8);
      boundView();
      fields();
    };
  el("reset-view").onclick = () => {
    resetView();
    fields();
  };
  el("cohort").onchange = updateCohort;
  el("prompt").onchange = selectPrompt;
  el("dimension").onchange = () => {
    resetView();
    render();
  };
  for (const id of [
    "bandwidth",
    "support",
    "family-support",
    "floor",
    "show-path",
    "show-current",
  ])
    el(id).onchange = render;
  el("token").oninput = render;
  for (const [key, value] of Object.entries(data.cohorts))
    option("cohort", value.name, key);
  set(
    "provenance",
    data.model +
      " · revision " +
      data.revision +
      " · " +
      data.source +
      " · SHA-256 " +
      data.sha256,
  );
  updateCohort();
  let scheduled = 0;
  new ResizeObserver(() => {
    cancelAnimationFrame(scheduled);
    scheduled = requestAnimationFrame(render);
  }).observe(document.querySelector(".analysis"));
})();
