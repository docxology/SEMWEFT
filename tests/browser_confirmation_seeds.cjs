/* Compare the offline training reader against paired per-arm checkpoint observations. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function downloadRows(page) {
  const ready = page.waitForEvent("download");
  await page.locator("#download").click();
  const file = fs.readFileSync(await (await ready).path(), "utf8");
  const [headers, ...rows] = file.trimEnd().split(/\r?\n/).map(line => {
    // This numeric table uses quoted fields and source identifiers without embedded quotes.
    assert.match(line, /^"[^"]*"(,"[^"]*")*$/);
    return line.slice(1, -1).split('","');
  });
  return rows.map(row => Object.fromEntries(headers.map((h, k) => [h, row[k]])));
}

async function main() {
  const root = path.resolve(__dirname, "..");
  const atlas = path.resolve(process.argv[2] || path.join(root, "editions/html/atlas/generalization.html"));
  const read = filename => JSON.parse(fs.readFileSync(path.join(root, "evidence", filename)));
  const study = read("confirmation_seed_results.json");
  const seeds = study.paired_counts.filter(row => row.cohort === study.fresh).map(row => row.seed);
  const modelRows = (arm, seed) => read("confirmation_runs/" + arm + "-" + seed + ".json").metrics;
  const browser = await chromium.launch({headless:true, executablePath:process.env.CHROME_BIN || undefined});
  try {
    const page = await browser.newPage({offline:true, viewport:{width:1150, height:850}});
    const errors = [], network = [];
    page.on("pageerror", err => errors.push(err.message));
    page.on("request", req => { if (/^https?:/.test(req.url())) network.push(req.url()); });
    await page.goto(pathToFileURL(atlas).href + "#seeds");
    assert.equal(await page.inputValue("#select-cohort"), study.fresh);
    assert.deepEqual(await page.locator("#select-cohort option").evaluateAll(nodes => nodes.map(n => n.value)), study.cohort_order);
    const numeric = value => Number(value.replaceAll(",", ""));
    let observed = 0, endpoints = 0;
    for (const arm of Object.keys(study.comparisons)) {
      await page.selectOption("#select-comparator", arm);
      await page.selectOption("#select-cohort", study.fresh);
      await page.selectOption("#tableKind", "trajectory");
      const expected = new Map();
      for (const seed of seeds) {
        const candidate = modelRows("field", seed);
        const reference = new Map(modelRows(arm, seed).map(row => [row.step, row.test]));
        for (const {step, test} of candidate) {
          const comp = reference.get(step);
          assert.equal(comp.examples, test.examples);
          expected.set([seed, step].join("/"), {
            correct: Math.round(test.continuation_accuracy * test.examples) - Math.round(comp.continuation_accuracy * comp.examples),
            delta: test.field_mmd2 - comp.field_mmd2,
            n: test.examples
          });
        }
      }
      const exported = await downloadRows(page);
      const rendered = await page.locator("#table tbody tr").evaluateAll(rows => rows.map(row => Array.from(row.cells, cell => cell.textContent)));
      assert.equal(exported.length, expected.size);
      assert.equal(rendered.length, expected.size);
      const visited = new Set();
      for (const [i, row] of exported.entries()) {
        const key = [row.seed, row.step].join("/");
        const truth = expected.get(key);
        assert.ok(truth && !visited.has(key), key);
        visited.add(key);
        assert.equal(row.comparator, arm);
        assert.equal(row.cohort, study.fresh);
        assert.equal(Number(row.correct_difference), truth.correct);
        assert.equal(Number(row.mmd2_difference), truth.delta);
        const values = rendered[i].map(numeric);
        assert.deepEqual(values.slice(0, 3), [Number(row.seed), Number(row.step), truth.correct]);
        assert.ok(Math.abs(values[3] - truth.delta) <= 0.0000051);
        observed++;
      }
      await page.selectOption("#tableKind", "seeds");
      for (const row of await downloadRows(page)) {
        const endpoint = expected.get([row.seed, study.step].join("/"));
        assert.equal(Number(row.difference), endpoint.correct / endpoint.n);
        endpoints++;
      }
      await page.selectOption("#tableKind", "trajectory");
      await page.selectOption("#select-cohort", study.cohort_order[0]);
      assert.equal(await page.locator("#tableKind option[value=trajectory]").count(), 0);
      assert.equal(await page.inputValue("#tableKind"), "seeds");
    }
    for (const width of [320, 390, 768, 1280]) {
      await page.setViewportSize({width, height:800});
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), width);
    }
    assert.deepEqual(errors, []);
    assert.deepEqual(network, []);
    console.log(JSON.stringify({cohorts:study.cohort_order.length, references:Object.keys(study.comparisons), paired_trajectory_rows:observed, seed_endpoints:endpoints, errors, network}));
  } finally { await browser.close(); }
}

main().catch(err => { console.error(err); process.exitCode = 1; });
