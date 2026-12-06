/* Run from a checkout with Playwright and Chromium. Uses only the packaged local reader. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function main() {
  const root = path.resolve(__dirname,"..");
  const atlas = path.resolve(process.argv[2] || path.join(root,"editions/html/atlas/factorial.html"));
  const url = pathToFileURL(atlas).href;
  const results = JSON.parse(fs.readFileSync(path.join(root,"evidence/factorial_results.json")));
  const browser = await chromium.launch({headless:true, executablePath:process.env.CHROME_BIN || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1240,height:920}});
    const errors = [], remote = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("request", req => {if (/^https?:/.test(req.url())) remote.push(req.url());});
    await page.goto(url);
    let checked = 0;
    for (const [model, modelResult] of Object.entries(results.models)) {
      await page.selectOption("#model",model);
      for (const [word, result] of Object.entries(modelResult.words)) {
        await page.selectOption("#word",word);
        const values = await page.locator("#matrix button").allTextContents();
        const expected = result.attribution.margin_matrix_nats.flat();
        assert.equal(values.length,expected.length);
        expected.forEach((value,i) => {
          assert.ok(Math.abs(value - Number(values[i].replace("−","-")))<=0.000501,[model,word,i]);
          checked++;
        });
        for (const endpoints of [[0,2],[1,3]]) {
          const [i,j]=endpoints;
          await page.selectOption("#start",String(i));await page.selectOption("#end",String(j));
          const values=await page.locator("#terms strong").allTextContents();
          const compare=result.attribution.label_comparisons.find(row=>row.first===i&&row.second===j);
          ["display","readout","total"].forEach((key,k)=>{
            assert.ok(Math.abs(Number(values[k].replace("−","-"))-compare[key].signed_nats.mean)<=0.000501);
            checked++;
          });
        }
      }
    }
    await page.selectOption("#model","smol");
    await page.selectOption("#word","club");
    await page.selectOption("#cut","0");
    assert.ok((await page.locator("#peak-result").textContent()).includes("Undefined"));
    await page.selectOption("#cut","30");
    const terminal=results.models.smol.words.club.peaks.cells.find(c=>c.depth===30&&c.bandwidth===0.35);
    assert.deepEqual(await page.locator("#omissions tbody td").allTextContents(),terminal.drop_joint.map(v=>v?"Pass":"Fail"));
    assert.equal(await page.locator("#donors tbody tr").count(),2);
    await page.selectOption("#scope","case");
    await page.selectOption("#format","index_example");
    await page.selectOption("#order","1");
    await page.selectOption("#sense","1");
    await page.locator('[data-display="2"][data-score="3"]').click();
    const exactPrompt=await page.locator("#example").textContent();
    assert.ok(exactPrompt.includes("\nChoose ") && exactPrompt.endsWith("Topic:"));
    const downloadEvent=page.waitForEvent("download");
    await page.locator("#download").click();
    const download=await downloadEvent;
    const csv=fs.readFileSync(await download.path(),"utf8");
    assert.ok(csv.includes(exactPrompt) && csv.includes("alternative_logit"));
    assert.equal(csv.split('"smol","club"').length,2);
    const before=await page.locator("#cell-detail").textContent();
    await page.reload();
    assert.equal(await page.locator("#cell-detail").textContent(),before);
    assert.equal(await page.locator("#example").textContent(),exactPrompt);
    for (const width of [390,680,930,1240]) {
      await page.setViewportSize({width,height:900});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    }
    assert.deepEqual(remote,[]);assert.deepEqual(errors,[]);
    console.log(JSON.stringify({comparisons:checked,formats:4,viewports:4,remote,errors}));
  } finally {await browser.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
