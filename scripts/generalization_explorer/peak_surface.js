/* Inspect recorded KDE decisions on each model's native decoder grid. */
const peakPalette = ["#fff8ed", "#d8e3e9", "#69b9aa", "#c49abc", "#955b85", "#67345d"];
let inspectedFraction = 1;

function surfaceRows(study) {
  return Object.keys(study.models).flatMap(model => {
    const terminal = study.models[model].cuts - 1;
    return study.cells.filter(row => row.model === model && row.condition === state.cond && row.contrast === state.word)
      .sort((a, b) => a.bandwidth - b.bandwidth || a.depth - b.depth)
      .map(row => ({...row, depth_fraction: row.depth / terminal}));
  });
}

function surfaceLabel(row) {
  const where = `${models[row.model]}, cut ${row.depth}, bandwidth ${row.bandwidth} SD`;
  if (!row.eligible) return `${where}, unresolved training axis`;
  return `${where}, ${row.n_modes} peaks, sense match ${bool(row.associated)}, gap ${fixed(row.gap_sd)} SD, concordance ${percent(row.concordance)}`;
}

function inspectCell(row) {
  state.model = row.model;
  state.width = row.bandwidth;
  inspectedFraction = row.depth_fraction;
  render(`peak-${row.model}-${row.bandwidth}-${row.depth}`);
}

function surfacePanel(study, model, rows) {
  const terminal = study.models[model].cuts - 1;
  const focusCut = Math.round(inspectedFraction * terminal);
  const selected = rows.find(row => row.depth === focusCut && row.bandwidth === state.width);
  const widths = study.bandwidths;
  const joint = state.cond === "both" && surfaceMode === "joint";
  const audit = joint ? new Map(selectedAudit(model).cells.map(cell => [[cell.depth, cell.bandwidth].join("/"), cell])) : null;
  const figure = tag("figure", undefined, "surface-panel");
  const heading = `${models[model]} · ${terminal} decoder blocks`;
  figure.append(tag("h3", heading));
  const chart = tag("div", undefined, "peak-grid");
  chart.setAttribute("role", "group");
  chart.setAttribute("aria-label", `${heading}, peaks by bandwidth and cut. Use the arrow keys to inspect adjacent cells.`);
  chart.style.setProperty("--cuts", terminal + 1);
  for (const width of widths) {
    const widthLabel = tag("span", String(width), "peak-width");
    chart.append(widthLabel);
    for (const row of rows.filter(r => r.bandwidth === width)) {
      const button = tag("button", row.associated ? "•" : "");
      button.id = `peak-${model}-${width}-${row.depth}`;
      button.type = "button";
      const omission = audit?.get([row.depth, width].join("/"));
      button.title = surfaceLabel(row);
      if (joint) button.title += ` · joint omissions meeting the rule: ${omissionTally(omission.drop_joint)}`;
      const active = row.depth === focusCut && width === state.width;
      button.setAttribute("aria-label", button.title);
      button.setAttribute("aria-pressed", String(active));
      button.tabIndex = active ? 0 : -1;
      const fill = joint ? jointColor(omission.drop_joint) : row.eligible ? peakPalette[Math.min(row.n_modes, peakPalette.length - 1)] : null;
      if (fill) button.style.backgroundColor = fill;
      else button.className = "peak-unresolved";
      if (joint && fill === stabilityPalette[3]) button.style.color = "white";
      button.addEventListener("click", () => inspectCell(row));
      button.addEventListener("keydown", event => {
        const direction = {ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0]}[event.key];
        if (!direction) return;
        event.preventDefault();
        const adjacent = rows.find(r => r.bandwidth === widths[widths.indexOf(width) + direction[0]] && r.depth === row.depth + direction[1]);
        if (adjacent) inspectCell(adjacent);
      });
      chart.append(button);
    }
  }
  const ticks = [0, .25, .5, .75, 1].map(f => Math.round(f * terminal));
  for (const depth of ticks) {
    const tick = tag("span", depth, "peak-tick");
    tick.style.gridColumn = String(depth + 2);
    chart.append(tick);
  }
  figure.append(chart);
  const peers = rows.filter(row => row.depth === focusCut && row.eligible);
  const matches = peers.filter(row => row.associated).length;
  const readout = tag("figcaption");
  readout.id = `peak-readout-${model}`;
  readout.append(tag("strong", `Cut ${focusCut}/${terminal} · ${state.width} SD`), document.createTextNode(selected.eligible
    ? ` · ${selected.n_modes} ${selected.n_modes === 1 ? "peak" : "peaks"} · sense match ${bool(selected.associated).toLowerCase()} · gap ${fixed(selected.gap_sd)} SD · concordance ${percent(selected.concordance)}. ${matches}/${peers.length} resolved widths meet the two-sense rule at this cut.`
    : " · The training axis is unresolved at this cut."));
  if (joint) readout.append(document.createTextNode(` Joint omissions meeting the rule: ${omissionTally(audit.get([focusCut, state.width].join("/")).drop_joint)}.`));
  figure.append(readout);
  return figure;
}

function peakSurface(study, rows) {
  get("surface-title").textContent = `${state.word} · peaks across depth and bandwidth`;
  get("surface-condition").textContent = `${conditions[state.cond]} · ${study.choices[state.word].map(token => token.trim()).join(" / ")}`;
  const audited = state.cond === "both", joint = audited && surfaceMode === "joint";
  get("surface-mode-label").hidden = !audited;
  get("surface-mode").value = joint ? "joint" : "peaks";
  get("surface-color-description").textContent = joint
    ? "Fill gives the share of eligible joint omissions meeting the two-sense rule."
    : "Fill gives the full-data peak count.";
  const legend = get("peak-legend");
  legend.replaceChildren();
  const colors = joint ? stabilityPalette : peakPalette;
  const labels = joint ? ["None", "Below half", "Half or more, below all", "All"] : ["0", "1", "2", "3", "4", "5+"];
  colors.forEach((color, count) => {
    const item = tag("span"), chip = tag("i");
    chip.style.backgroundColor = color;
    item.append(chip, document.createTextNode(labels[count]));
    legend.append(item);
  });
  const missing = tag("span"), hatch = tag("i", undefined, "peak-unresolved");
  missing.append(hatch, document.createTextNode("Unresolved"));
  legend.append(missing, tag("span", "• Two sense-matched peaks in full data"));
  const panels = Object.keys(study.models).map(model => surfacePanel(study, model, rows.filter(row => row.model === model)));
  get("surface-plots").replaceChildren(...panels);
}
