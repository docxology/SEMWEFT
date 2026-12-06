// Run offline with Playwright on NODE_PATH and CHROME_BIN pointing to a local Chrome.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

function expectedRows(panel, cell) {
  const result = [];
  [null, ...panel.family_ids].forEach((family, i) => {
    [null, ...panel.clue_ids].forEach((clue, j) => {
      let matched = cell.full;
      if (i && j) matched = cell.drop_joint[(i - 1) * panel.clue_ids.length + j - 1];
      else if (i) matched = cell.drop_family[i - 1];
      else if (j) matched = cell.drop_clue[j - 1];
      result.push({study: panel.study, decoder: panel.model, word: panel.contrast, condition: "both",
        native_cut: cell.depth, final_cut: panel.cuts - 1, bandwidth_training_sd: cell.bandwidth,
        omitted_format: family, omitted_clue_pair: clue, retained_sense_pairs: i && j ? 9 : i || j ? 12 : 16,
        eligible: matched !== null, sense_matched: matched});
    });
  });
  return result;
}

async function main() {
  const root = path.resolve(__dirname, "..");
  const auditBytes = fs.readFileSync(path.join(root, "evidence/peak_stability.json"));
  const audit = JSON.parse(auditBytes);
  const atlas = path.resolve(process.argv[2] || path.join(root, "atlas/generalization.html"));
  const sha = data => createHash("sha256").update(data).digest("hex");
  const browser = await chromium.launch({executablePath: process.env.CHROME_BIN});
  const context = await browser.newContext({offline: true, acceptDownloads: true, viewport: {width: 1240, height: 900}});
  const page = await context.newPage(), errors = [], network = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", req => { if (/^https?:/.test(req.url())) network.push(req.url()); });
  const choose = (id, value) => page.locator("#"+id).selectOption(String(value));
  let cells = 0, records = 0, matrices = 0, mixedMatrices = 0;
  try {
    await page.goto(pathToFileURL(atlas).href);
    await choose("surface-mode", "joint");
    for (const study of ["lexical", "fresh_targets"]) {
      const panels = audit.panels.filter(p => p.study === study);
      await choose("select-study", study);
      for (const word of new Set(panels.map(p => p.contrast))) {
        const selected = panels.filter(p => p.contrast === word);
        await choose("select-word", word);
        const download = page.waitForEvent("download");
        await page.locator("#stability-download").click();
        const file = await download;
        assert.equal(file.suggestedFilename(), `semweft-${study}-${word}-peak-stability.csv`);
        const [headers, ...lines] = fs.readFileSync(await file.path(), "utf8")
          .split("\r\n").map(line => line.slice(1, -1).split('","'));
        const remaining = new Map();
        const key = row => [row.decoder, row.native_cut, row.bandwidth_training_sd, row.omitted_format ?? "", row.omitted_clue_pair ?? ""].join("/");
        for (const panel of selected) {
          for (const cell of panel.cells) {
            cells++;
            for (const row of expectedRows(panel, cell)) remaining.set(key(row), row);
          }
        }
        for (const vals of lines) {
          const row = Object.fromEntries(headers.map((h, i) => [h, vals[i]]));
          const expected = remaining.get(key(row));
          assert.ok(expected, key(row));
          for (const [field, val] of Object.entries(expected)) assert.equal(row[field], String(val ?? ""));
          remaining.delete(key(row)); records++;
        }
        assert.equal(remaining.size, 0);
        const marks = await page.locator(".peak-grid button").evaluateAll(nodes => nodes.map(el => [el.id, el.title, el.style.backgroundColor]));
        const markMap = new Map(marks.map(([id, label, fill]) => [id, {label, fill}]));
        for (const panel of selected) {
          for (const cell of panel.cells) {
            const mark = markMap.get(`peak-${panel.model}-${cell.bandwidth}-${cell.depth}`);
            const n = cell.drop_joint.filter(v => v === true).length;
            const total = cell.drop_joint.filter(v => v !== null).length;
            assert.ok(mark.label.endsWith(total ? `rule: ${n}/${total}` : "rule: Undefined (0/16 eligible)"));
            const color = !total ? "" : n === 0 ? "rgb(243, 238, 234)" : n === total ? "rgb(27, 119, 109)" : n*2 < total ? "rgb(222, 214, 229)" : "rgb(146, 198, 186)";
            assert.equal(mark.fill, color);
          }
        }
        const panel = selected.find(p => p.model === "qwen");
        const mixed = panel.cells.find(c => c.drop_joint.includes(true) && c.drop_joint.includes(false));
        for (const cut of [panel.cells[0], mixed || panel.cells[4], panel.cells.at(-1)]) {
          await page.locator(`[id="peak-qwen-${cut.bandwidth}-${cut.depth}"]`).click();
          for (const pair of selected) {
            const target = Math.round(cut.depth / (panel.cuts - 1) * (pair.cuts - 1));
            const cell = pair.cells.find(c => c.bandwidth === cut.bandwidth && c.depth === target);
            const table = page.locator(`.stability-panel[data-model="${pair.model}"] table`);
            assert.deepEqual((await table.locator("thead th").allTextContents()).slice(2), pair.clue_ids.map(x => "Clue " + x));
            assert.deepEqual((await table.locator("tbody th").allTextContents()).slice(1), pair.family_ids);
            assert.deepEqual(await table.locator("tbody td").allTextContents(),
              expectedRows(pair, cell).map(r => !r.eligible ? "—" : r.sense_matched ? "Yes" : "No"));
            matrices++; mixedMatrices += Number(cell.drop_joint.includes(true) && cell.drop_joint.includes(false));
          }
        }
      }
    }
    await choose("select-study","lexical");
    await choose("select-word","bat");
    await page.locator('[id="peak-qwen-0.35-28"]').click();
    await page.keyboard.press("ArrowLeft");
    assert.equal(await page.evaluate(() => document.activeElement.id),"peak-qwen-0.35-27");
    await page.locator("#surface-table").click();
    assert.equal(await page.locator("#tableKind").inputValue(), "stability");
    assert.equal(await page.locator("#table tbody tr").count(), 240);
    for (const condition of ["calibration", "family", "clue"]) {
      await choose("select-cond", condition);
      assert.equal(await page.locator("#surface-mode").isVisible(), false);
      assert.equal(await page.locator("#stability-download").isVisible(), false);
      assert.equal(await page.locator(".deletion-grid").count(), 0);
      assert.ok(await page.locator("#show-double-holdout").isVisible());
    }
    await page.locator("#show-double-holdout").click();
    assert.equal(await page.locator("#select-cond").inputValue(),"both");
    await page.locator('[id="peak-qwen-0.35-28"]').click();
    const widths = [1240, 760, 390, 320];
    for (const width of widths) {
      await page.setViewportSize({width, height: 900}); await page.waitForTimeout(150);
      const layout = await page.evaluate(() => ({
        w: innerWidth, scroll: document.documentElement.scrollWidth,
        pos: [...document.querySelectorAll(".stability-panel")].map(e => e.getBoundingClientRect().y),
        hiddenTargets: [...document.querySelectorAll(".deletion-grid th, .deletion-grid td")]
          .filter(e => e.scrollWidth > e.clientWidth+1).map(e => e.textContent)
      }));
      assert.ok(layout.scroll <= width);assert.deepEqual(layout.hiddenTargets,[]);
      assert.equal(layout.pos[0] === layout.pos[1],width > 760);
      if (process.env.SEMWEFT_SCREENSHOT_DIR && [1240,390].includes(width)) {
        await page.locator("#peak-stability").screenshot({path:path.join(process.env.SEMWEFT_SCREENSHOT_DIR,"deletions-"+width+".png")});
      }
    }
    await page.locator("#stability-content summary").click();
    assert.equal(await page.locator(".stability-texts[open] dt").count(),8);
    await page.locator('[data-view="donors"]').click();
    assert.equal(await page.locator("#peak-stability").isVisible(),false);
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
    return {atlas:sha(fs.readFileSync(atlas)), audit:sha(auditBytes), cells, csv_rows:records,
      linked_matrices:matrices, mixed_joint_profiles:mixedMatrices, widths, browser:await browser.version(),errors,network};
  } finally { await browser.close(); }
}
main().then(r => console.log(JSON.stringify(r,null,2))).catch(e => {console.error(e);process.exitCode=1;});
