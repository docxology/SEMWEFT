// Offline UI regression. Run with Playwright on NODE_PATH and optionally CHROME_BIN set.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {createHash} = require("node:crypto");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function check() {
  const root = path.resolve(__dirname, "..");
  const atlas = path.resolve(process.argv[2] || path.join(root, "atlas/generalization.html"));
  const browser = await chromium.launch({executablePath: process.env.CHROME_BIN});
  const errors = [], requests = [], layouts = [];
  const inputs = {};
  const digest = bytes => createHash("sha256").update(bytes).digest("hex");
  let cases = 0, observations = 0;
  try {
    const context = await browser.newContext({offline: true, acceptDownloads: true, viewport: {width: 1240, height: 900}});
    const page = await context.newPage();
    page.on("pageerror", error => errors.push(error.message));
    page.on("request", request => { if (/^https?:/.test(request.url())) requests.push(request.url()); });
    const choose = (id, value) => page.locator("#" + id).selectOption(String(value));
    await page.goto(pathToFileURL(atlas).href);
    await page.locator("#surface-table").click();
    assert.equal(await page.locator("#table").evaluate(el => el === document.activeElement), true);
    for (const study of ["lexical", "fresh_targets"]) {
      const filename = study + "_results.json";
      const bytes = fs.readFileSync(path.join(root, "evidence", filename));
      const source = JSON.parse(bytes);
      inputs[filename] = digest(bytes);
      await choose("select-study", study);
      for (const contrast of source.contrasts) {
        await choose("select-word", contrast);
        for (const condition of source.conditions) {
          await choose("select-cond", condition);
          const key = row => [row.model, row.bandwidth, row.depth].join("/");
          const expected = new Map(source.cells.filter(row => row.contrast === contrast && row.condition === condition).map(r => [key(r), r]));
          const marks = await page.locator(".peak-grid button").evaluateAll(nodes => nodes.map(node => ({
            key: node.id.split("-").slice(1).join("/"), matched: node.textContent === "•",
            unresolved: node.classList.contains("peak-unresolved"), description: node.getAttribute("aria-label")
          })));
          assert.equal(marks.length, expected.size);
          for (const mark of marks) {
            const measurement = expected.get(mark.key);
            assert.equal(mark.matched, Boolean(measurement.associated));
            assert.equal(mark.unresolved, !measurement.eligible);
            assert.ok(measurement.eligible ? mark.description.includes(measurement.n_modes + " peaks") : mark.description.includes("unresolved"));
          }
          assert.equal(await page.locator("#table tbody tr").count(), expected.size);
          if (process.env.SEMWEFT_TRACE) console.error(study, contrast, condition);
          await page.waitForTimeout(240);
          const transfer = page.waitForEvent("download");
          await page.locator("#download").click();
          const downloaded = await transfer;
          assert.equal(downloaded.suggestedFilename(), "semweft-" + study + "-surface.csv");
          // Identifiers and numeric fields exported by this table contain no CSV delimiters.
          const [columns, ...lines] = fs.readFileSync(await downloaded.path(), "utf8").split("\r\n")
            .map(line => line.slice(1, -1).split('","'));
          for (const line of lines) {
            const row = Object.fromEntries(columns.map((column, i) => [column, line[i]]));
            const measured = expected.get(key(row));
            assert.equal(row.study, study);
            assert.equal(Number(row.depth_fraction), measured.depth / (source.models[row.model].cuts - 1));
            for (const [field, value] of Object.entries(measured)) assert.equal(row[field], value == null ? "" : String(value));
            expected.delete(key(row));
          }
          assert.equal(expected.size, 0);
          cases++;
          observations += lines.length;
        }
      }
    }
    // Unequal native stack lengths require nearest-fraction mapping, including the final and unresolved cuts.
    await choose("select-word", "seal");
    await choose("select-cond", "both");
    await page.locator('[id="peak-smol-0.7-15"]').click();
    assert.match(await page.locator("#peak-readout-qwen").textContent(), /Cut 14\/28 · 0.7 SD/);
    assert.match(await page.locator("#peak-readout-smol").textContent(), /Cut 15\/30 · 0.7 SD/);
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("ArrowUp");
    assert.equal(await page.evaluate(() => document.activeElement.id), "peak-smol-0.35-16");
    assert.equal(await page.locator("#select-width").inputValue(), "0.35");
    assert.equal(await page.locator("#select-model").inputValue(), "smol");
    await page.locator('[id="peak-qwen-0.18-0"]').click();
    assert.match(await page.locator("#peak-readout-smol").textContent(), /unresolved/);
    await page.locator('[id="peak-qwen-0.35-28"]').click();
    for (const width of [1240, 760, 390, 320]) {
      await page.setViewportSize({width, height: 900});
      await page.waitForTimeout(175);
      const layout = await page.evaluate(() => ({
        width: innerWidth, scroll: document.documentElement.scrollWidth,
        plots: [...document.querySelectorAll(".surface-panel")].map(node => node.getBoundingClientRect().y),
        keyStops: document.querySelectorAll(".peak-grid button[tabindex='0']").length
      }));
      assert.ok(layout.scroll <= width);
      assert.equal(layout.keyStops, 2);
      assert.equal(layout.plots[0] === layout.plots[1], width > 760);
      layouts.push({width, columns: width > 760 ? 2 : 1});
      if (process.env.SEMWEFT_SCREENSHOT_DIR && [1240, 390].includes(width)) {
        await page.locator("#peak-surface").screenshot({path: path.join(process.env.SEMWEFT_SCREENSHOT_DIR, "peak-surface-" + width + ".png")});
      }
    }
    await page.locator('[data-view="donors"]').click();
    assert.equal(await page.locator("#peak-surface").isVisible(), false);
    assert.deepEqual(errors, []);
    assert.deepEqual(requests, []);
    return {atlas: path.basename(atlas), sha256: digest(fs.readFileSync(atlas)), inputs, cases, observations,
      layouts, browser: await browser.version(), errors, requests};
  } finally {
    await browser.close();
  }
}
check().then(result => console.log(JSON.stringify(result, null, 2))).catch(error => {console.error(error); process.exitCode = 1;});
