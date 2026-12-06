/* Smoke replay of the two explorer cores shipped with the atlas: prefix fields (index) and depth. */
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright");
const root=path.resolve(__dirname,"..");

function embedded(file,id){
  const match=fs.readFileSync(file,"utf8").match(new RegExp('<script[^>]*id="'+id+'"[^>]*>([\\s\\S]*?)</script>'));
  assert.ok(match,file+" embeds its measurements");
  return JSON.parse(match[1]);
}

async function main(){
  // Majority sibling convention: replay from the editions-rooted atlas directory.
  const atlas=path.resolve(process.argv[2]||path.join(root,"editions/html/atlas"));
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||undefined});
  const errors=[],network=[];
  try{
    const context=await browser.newContext({offline:true,viewport:{width:1200,height:840}});
    const page=await context.newPage();
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
    // Prefix-field explorer: totals, prompt menu and both mode tabs follow the data.
    const indexFile=path.join(atlas,"index.html");
    const fields=embedded(indexFile,"observations");
    await page.goto(pathToFileURL(indexFile).href);
    const cohorts=Object.entries(fields.cohorts);
    assert.equal(await page.locator("#cohort option").count(),cohorts.length);
    const groupOf=key=>{
      const keys=new Set(fields.cohorts[key].keys);
      const rows=fields.rows.filter(r=>keys.has(r.key));
      const points=rows.reduce((n,r)=>n+r.ids.length,0);
      return {prompts:rows.length,points,steps:points-rows.length};
    };
    const expectTotals=async key=>{
      const expected=groupOf(key);
      assert.equal(Number(await page.textContent("#n-prompts")),expected.prompts);
      assert.equal(Number(await page.textContent("#n-points")),expected.points);
      assert.equal(Number(await page.textContent("#n-steps")),expected.steps);
    };
    const firstKey=cohorts[0][0];
    assert.equal(await page.inputValue("#cohort"),firstKey);
    await expectTotals(firstKey);
    assert.equal(await page.locator("#prompt option").count(),fields.cohorts[firstKey].keys.length);
    assert.ok(await page.evaluate(()=>document.getElementById("occupation").width)>0,"the occupation canvas paints");
    const secondKey=(cohorts[1]||cohorts[0])[0];
    await page.selectOption("#cohort",secondKey);
    await expectTotals(secondKey);
    assert.ok((await page.textContent("#selected-meta")).length>0,"the inspector names the selection");
    await page.click("#fiber-tab");
    assert.equal(await page.evaluate(()=>document.getElementById("fiber-view").hidden),false);
    assert.equal(await page.evaluate(()=>document.getElementById("field-view").hidden),true);
    await page.click("#field-tab");
    assert.equal(await page.evaluate(()=>document.getElementById("field-view").hidden),false);
    const depthFile=path.join(atlas,"depth.html");
    const depth=embedded(depthFile,"measurements");
    await page.goto(pathToFileURL(depthFile).href);
    assert.equal(await page.locator("#pair option").count(),depth.pair_order.length);
    assert.equal(await page.locator("#width option").count(),depth.bandwidths.length);
    assert.equal(await page.locator("#sources .source").count(),Object.keys(depth.source_hashes).length);
    assert.ok(await page.locator("#layer-counters .stat").count()>0);
    const families=await page.locator("#family option").evaluateAll(els=>els.map(x=>x.value));
    assert.ok(families.length>0,"held-out families populate");
    if(families.length>1){
      await page.selectOption("#family",families[1]);
      assert.ok(await page.locator("#layer-counters .stat").count()>0);
    }
    await page.click('[data-tab="peaks"]');
    assert.equal(await page.evaluate(()=>document.getElementById("peaks").hidden),false);
    assert.equal(await page.evaluate(()=>document.getElementById("depth").hidden),true);
    assert.ok(await page.locator("#peak-counters .stat").count()>0);
    assert.equal(await page.locator("#peak-pair option").count(),depth.pair_order.length);
    await page.click('[data-tab="seeds"]');
    assert.equal(await page.evaluate(()=>document.getElementById("seeds").hidden),false);
    assert.ok(await page.locator("#seed-counters .stat").count()>0);
    for(const id of ["metric","reference","step"])
      assert.ok(await page.locator(`#${id} option`).count()>0,id+" populates");
    await page.click('[data-tab="depth"]');
    // Layout holds without horizontal overflow at every documented viewport on both pages.
    for(const width of [320,390,768,1280]){
      await page.setViewportSize({width,height:840});await page.waitForTimeout(150);
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),"depth overflow at "+width);
    }
    await page.goto(pathToFileURL(indexFile).href);
    for(const width of [320,390,768,1280]){
      await page.setViewportSize({width,height:840});await page.waitForTimeout(150);
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),"index overflow at "+width);
    }
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
    console.log(JSON.stringify({index:{cohorts:cohorts.length,default_prompts:groupOf(firstKey).prompts,switched_prompts:groupOf(secondKey).prompts},
      depth:{pairs:depth.pair_order.length,bandwidths:depth.bandwidths.length,source_records:Object.keys(depth.source_hashes).length},
      viewports:[320,390,768,1280],errors,network}));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exit(1);});