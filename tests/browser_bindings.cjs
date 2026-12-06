/* Exercise the distributed concordance over file:// with Chromium and Playwright. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL, fileURLToPath } = require("node:url");
const { chromium } = require("playwright");

async function main() {
  const root = path.resolve(__dirname, "..");
  const index = path.resolve(process.argv[2] || path.join(root, "editions/html/evidence/index.html"));
  const catalog = JSON.parse(fs.readFileSync(path.join(path.dirname(index), "manuscript_bindings.json")));
  const url = pathToFileURL(index).href;
  const errors = [], network = [];
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_BIN });
  try {
    const page = await browser.newPage();
    page.on("pageerror", error => errors.push(error.message));
    page.on("request", request => { if (/^https?:/.test(request.url())) network.push(request.url()); });
    await page.goto(url);
    const controls = page.locator("#matches button");
    const initial = await controls.count();
    await page.click("#more");
    assert.ok(await controls.count() > initial);
    const priorGraphical = ["GA_Q_EFFECT", "GA_Q_FLIPS", "GA_Q_PAIRS", "GA_S_EFFECT", "GA_S_FLIPS",
      "GA_S_PAIRS", "GA_TRANSFER", "GA_WORDS"];
    const fields = ["HEAD_RANK_ENERGY_MIN", "MODEL_QWEN_SHORT", "PACKAGE_VERSION", "DOSE_CURVATURE_ALT",
      "DOSE_RAY_QWEN_ERROR", "SEEDCONF_BOTH", ...priorGraphical, "CO_QBAT_ABS", "PM_PRIMARY", "WT_SEEDS"];
    for (const key of priorGraphical) {
      const row = catalog.values[key];
      assert.ok(row?.occurrences.some(o=>o.path === "docs/manuscript/92_supplement_pretrained.md"),
                `Historical bookmark ${key} must identify a printed supplemental result`);
    }
    for (const key of fields) {
      const row = catalog.values[key];
      assert.ok(row, `Missing published variable ${key}`);
      await page.goto(url + "#key=" + key);
      // A fresh load must restore a bookmarked variable even from a local ZIP.
      await page.reload();
      assert.equal(await page.locator("#detail h2").textContent(), key);
      assert.equal(await page.locator("#detail pre").textContent(), row.value);
      assert.equal(await page.locator("#detail code").first().textContent(), catalog.providers[row.provider].function);
      for (const link of await page.locator("#detail li a").evaluateAll(nodes => nodes.map(n => n.href))) {
        assert.ok(fs.existsSync(fileURLToPath(link)), link);
      }
    }
    await page.fill("#query", "");
    await page.selectOption("#provider", "factorial");
    const source = "docs/manuscript/03c_factorial.md";
    await page.selectOption("#source", source);
    const expected = Object.entries(catalog.values).filter(([,r]) =>
      r.provider === "factorial" && r.occurrences.some(o => o.path === source));
    assert.ok(expected.length);
    assert.match(await page.locator("#count").textContent(), new RegExp("^" + expected.length + " of "));
    await controls.first().click();
    await page.reload();
    assert.equal(await page.locator("#source").inputValue(), source);
    assert.equal(await page.locator("#provider").inputValue(), "factorial");
    await page.fill("#query", "NO_SUCH_PUBLISHED_VARIABLE");
    assert.equal(await controls.count(), 0);
    assert.match(await page.locator("#detail").textContent(), /No matching variable/);
    await page.goto(url + "#key=HEAD_RANK_ENERGY_MIN");
    await page.reload();
    for (const width of [320, 390, 768, 1280]) {
      await page.setViewportSize({width, height:850});
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), width);
    }
    assert.deepEqual(errors, []);
    assert.deepEqual(network, []);
    console.log(JSON.stringify({variables:Object.keys(catalog.values).length, fields, widths:[320,390,768,1280], errors, network}));
  } finally { await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
