/* The deletion axes and masks follow the ordered IDs stored in the study record. */
const stabilityPalette = ["#f3eeea", "#ded6e5", "#92c6ba", "#1b776d"];
let surfaceMode = "peaks";

function selectedAudit(model) {
  return D.stability.panels.find(panel => panel.study === state.study &&
    panel.contrast === state.word && panel.model === model);
}

function omissionCount(values) {
  return {matched: values.filter(value => value === true).length,
          eligible: values.filter(value => value !== null).length};
}

function omissionTally(values) {
  const {matched, eligible} = omissionCount(values);
  return eligible ? `${matched}/${eligible}` : `Undefined (0/${values.length} eligible)`;
}

function jointColor(values) {
  const {matched, eligible} = omissionCount(values);
  if (!eligible) return null;
  if (matched === 0) return stabilityPalette[0];
  if (matched === eligible) return stabilityPalette[3];
  return stabilityPalette[matched * 2 < eligible ? 1 : 2];
}

function stabilityMeasures(panel, cell) {
  const formats = [null, ...panel.family_ids], clues = [null, ...panel.clue_ids];
  return formats.flatMap((family, i) => clues.map((clue, j) => {
    let matched = cell.full;
    if (i && j) matched = cell.drop_joint[(i - 1) * panel.clue_ids.length + j - 1];
    else if (i) matched = cell.drop_family[i - 1];
    else if (j) matched = cell.drop_clue[j - 1];
    return {
      study: panel.study, decoder: panel.model, word: panel.contrast, condition: "both",
      native_cut: cell.depth, final_cut: panel.cuts - 1, bandwidth_training_sd: cell.bandwidth,
      omitted_format: family ?? "", omitted_clue_pair: clue ?? "",
      retained_sense_pairs: (panel.family_ids.length - Number(i > 0)) * (panel.clue_ids.length - Number(j > 0)),
      eligible: matched !== null, sense_matched: matched
    };
  }));
}

function stabilityPanel(panel, depth = Math.round(inspectedFraction * (panel.cuts - 1)), width = state.width, heading = models[panel.model]) {
  const cell = panel.cells.find(row => row.depth === depth && row.bandwidth === width);
  const figure = tag("figure", undefined, "stability-panel");
  figure.dataset.model = panel.model;
  figure.append(tag("h3", `${heading} · cut ${depth}/${panel.cuts - 1}`));
  const readings = tag("div", undefined, "stability-counts");
  for (const [unit, mask] of [["Format only", cell.drop_family], ["Clue only", cell.drop_clue], ["Joint", cell.drop_joint]]) {
    const entry = tag("span");
    entry.append(tag("strong", omissionTally(mask)), document.createTextNode(" " + unit));
    readings.append(entry);
  }
  figure.append(readings);
  const grid = tag("table", undefined, "deletion-grid");
  grid.append(tag("caption", "Rows omit formats; columns omit clue pairs."));
  const head = tag("thead"), row = tag("tr"), body = tag("tbody");
  for (const name of ["Format", "None", ...panel.clue_ids.map(id => "Clue " + id)]) {
    const th = tag("th", name);
    th.scope = "col";
    row.append(th);
  }
  head.append(row);
  const records = stabilityMeasures(panel, cell);
  const stride = panel.clue_ids.length + 1;
  for (let i = 0; i <= panel.family_ids.length; i++) {
    const tr = tag("tr"), th = tag("th", i === 0 ? "None" : panel.family_ids[i - 1]);
    th.scope = "row";
    tr.append(th);
    for (const rec of records.slice(i * stride, (i + 1) * stride)) {
      const label = rec.eligible ? (rec.sense_matched ? "Yes" : "No") : "—";
      const td = tag("td", label);
      td.dataset.match = String(rec.sense_matched);
      const outcome = rec.eligible ? (rec.sense_matched ? "Rule met" : "Rule missed") : "Undefined";
      const detail = `Omitted format: ${rec.omitted_format || "none"}; omitted clue pair: ${rec.omitted_clue_pair === "" ? "none" : rec.omitted_clue_pair}. ${outcome}. ${rec.retained_sense_pairs} retained sense pairs.`;
      td.title = detail;
      td.setAttribute("aria-label", detail);
      tr.append(td);
    }
    body.append(tr);
  }
  grid.append(head, body);
  figure.append(grid);
  const full = cell.full === null ? "undefined" : cell.full ? "yes" : "no";
  figure.append(tag("figcaption", `Full-data sense match: ${full}. Counts above show matches per eligible omission.`));
  return figure;
}

function heldoutTexts(study, panel, word = state.word) {
  const details = tag("details", undefined, "stability-texts");
  details.append(tag("summary", "Read the omitted formats and paired clues"));
  const grid = tag("div", undefined, "stability-text-columns");
  const formats = tag("dl"), clues = tag("dl");
  for (const family of panel.family_ids) {
    formats.append(tag("dt", family), tag("dd", study.formats[family]));
  }
  panel.clue_ids.forEach(id => {
    clues.append(tag("dt", "Clue pair " + id));
    study.clues[word][id].forEach((text, index) => {
      const row = tag("dd");
      row.append(tag("strong", study.choices[word][index].trim() + " · "), document.createTextNode(text));
      clues.append(row);
    });
  });
  grid.append(formats, clues);
  details.append(grid);
  return details;
}

function renderPeakStability(study) {
  const audited = state.cond === "both";
  get("stability-download").hidden = !audited;
  const content = get("stability-content");
  content.replaceChildren();
  const annotation = get("stability-selection");
  if (!audited) {
    annotation.textContent = `The deletion audit covers “Both new”. The current selection is “${conditions[state.cond]}”.`;
    const button = tag("button", "View double holdout");
    button.id = "show-double-holdout";
    button.type = "button";
    button.onclick = () => { state.cond = "both"; render("select-cond"); };
    content.append(button);
    return;
  }
  annotation.textContent = `${state.word} · both format and clue held out · bandwidth ${state.width} training SD. Select a cell in the depth grids above to compare native cuts.`;
  const panels = Object.keys(study.models).map(selectedAudit);
  const charts = tag("div", undefined, "stability-plots");
  charts.append(...panels.map(panel => stabilityPanel(panel)));
  content.append(charts, tag("p", "Yes = two sense-matched peaks. No = rule missed. A dash marks an undefined training scale. Full data contain 16 format–clue pairs. Omitting one format or clue leaves 12 pairs; omitting both leaves 9. Each retained pair contributes both senses. The chart and bandwidth stay fixed across omissions.", "surface-note"),
    heldoutTexts(study, panels[0]));
}

function downloadStability() {
  const records = Object.keys(D[state.study].models).flatMap(model => {
    const panel = selectedAudit(model);
    return panel.cells.flatMap(cell => stabilityMeasures(panel, cell));
  });
  const keys = Object.keys(records[0]);
  const lines = records.map(row => keys.map(key => row[key] ?? ""));
  downloadTable([keys, ...lines], `semweft-${state.study}-${state.word}-peak-stability.csv`);
}
