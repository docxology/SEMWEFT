/* Offline replay of the portable cross-model transfer atlas: views, tables, CSV exports and layout. */
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright");
const root=path.resolve(__dirname,"..");

let lastDownload=0;
async function downloadCsv(page){
  // Chromium rate-limits rapid downloads from an origin; space independent exports.
  const remaining=220-(performance.now()-lastDownload);
  if(remaining>0)await new Promise(resolve=>setTimeout(resolve,remaining));
  lastDownload=performance.now();
  const ready=page.waitForEvent("download");
  await page.click("#download");
  const dl=await ready;
  return fs.readFileSync(await dl.path(),"utf8");
}
function parseCsv(text){
  return text.replace(/\r\n$/,"").split(/\r\n/).map(row=>{
    const cells=[];let field="",quoted=false;
    for(let i=0;i<row.length;i++){
      const ch=row[i];
      if(quoted){
        if(ch!=='"')field+=ch;
        else if(row[i+1]==='"'){field+='"';i++;}
        else quoted=false;
      }else if(ch==='"')quoted=true;
      else if(ch===","){cells.push(field);field="";}
      else field+=ch;
    }
    cells.push(field);
    return cells;
  });
}

async function main(){
  const file=path.resolve(process.argv[2]||path.join(root,"editions/html/atlas/transfer.html"));
  const embedded=fs.readFileSync(file,"utf8").match(/<script type="application\/json" id="dataset">([\s\S]*?)<\/script>/);
  assert.ok(embedded,"the atlas embeds its measurement dataset");
  const D=JSON.parse(embedded[1]);
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||undefined});
  const errors=[],network=[];
  let downloads=0,tableRows=0;
  try{
    const context=await browser.newContext({offline:true,viewport:{width:1200,height:840}});
    const page=await context.newPage();
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
    await page.goto(pathToFileURL(file).href);
    const rowCount=async()=>{
      const n=await page.locator("#table tbody tr").count();
      assert.ok(n>0,"the table carries measured rows");
      tableRows+=n;
      return n;
    };
    const plotsPopulated=async()=>{
      for(const id of ["plotA","plotB"])
        assert.ok((await page.locator(`#${id} svg path`).count())>0,id+" carries a measured curve");
    };
    const kinds=async()=>page.locator("#tableKind option").evaluateAll(els=>els.map(x=>x.value));
    // Peak replication view: defaults are the first contrast at the registered bandwidth.
    const pair=D.peaks.contrasts[0],bandwidth=D.peaks.primary_bandwidth;
    assert.equal(await page.getAttribute('button[data-view="peaks"]',"aria-pressed"),"true");
    assert.ok((await page.locator("#controls select").count())>0,"controls populate");
    await plotsPopulated();
    assert.deepEqual(await kinds(),["decisions","densities"]);
    const decisionCells=D.peaks.cells.filter(c=>c.contrast===pair&&c.bandwidth===bandwidth);
    const decisionRows=decisionCells.map(c=>[c.model,pair,bandwidth,c.depth,c.eligible,
      c.associated==null?"":c.associated,c.modes.join(" "),
      Object.keys(c.deletion_by_family).filter(f=>!c.deletion_by_family[f]).join(" ")].map(String));
    assert.equal(await rowCount(),decisionRows.length);
    let csv=parseCsv(await downloadCsv(page));downloads++;
    assert.deepEqual(csv[0],["model","contrast","bandwidth_sd","depth","eligible","associated","modes_native_sd","failed_family_deletions"]);
    assert.deepEqual(csv.slice(1),decisionRows);
    await page.selectOption("#tableKind","densities");
    const densityCurves=D.peaks.curves.filter(c=>c.contrast===pair&&c.bandwidth===bandwidth);
    assert.equal(await rowCount(),densityCurves.reduce((n,c)=>n+c.grid.length,0));
    // Final-logit intervention view: default decoder is SmolLM2, all contrasts, fiber clamp.
    await page.click('button[data-view="edits"]');
    assert.equal(await page.getAttribute('button[data-view="edits"]',"aria-pressed"),"true");
    assert.equal(await page.getAttribute('button[data-view="peaks"]',"aria-pressed"),"false");
    await plotsPopulated();
    assert.deepEqual(await kinds(),["depth","families"]);
    const cuts=D.causal.smol.pooled.filter(r=>r.arm==="fiber").sort((a,b)=>a.depth-b.depth);
    const depthRows=cuts.map(r=>["smol","all","fiber",r.depth,r.mean_abs_delta,r.mean_aligned_delta,
      r.flip_count,r.n,r.accuracy,r.baseline_accuracy,...(r.family_interval??["",""])].map(String));
    assert.equal(await rowCount(),depthRows.length);
    csv=parseCsv(await downloadCsv(page));downloads++;
    assert.deepEqual(csv[0],["model","contrast","arm","depth","mean_abs_delta","mean_aligned_delta","flips","n","edited_accuracy","baseline_accuracy","family_lower","family_upper"]);
    assert.deepEqual(csv.slice(1),depthRows);
    await page.selectOption("#tableKind","families");
    assert.ok(await rowCount()>0);
    // Trained-decoder view: default objective is field against the opposite-sense fiber donor.
    await page.click('button[data-view="training"]');
    assert.equal(await page.getAttribute('button[data-view="training"]',"aria-pressed"),"true");
    await plotsPopulated();
    assert.deepEqual(await kinds(),["checkpoint","seeds","primary"]);
    const step=Math.max(...D.seeds.design.checkpoints);
    const means=D.seeds.summaries.filter(r=>r.arm==="field"&&r.edit==="opposite_fiber"&&r.step===step)
      .sort((a,b)=>a.depth-b.depth);
    const checkpointRows=means.map(r=>[r.arm,r.step,r.edit,r.depth,r.mean_delta,r.mean_abs_delta,
      r.flip_rate,r.winner_change_rate,r.centered_vocab_rms].map(String));
    assert.equal(await rowCount(),checkpointRows.length);
    csv=parseCsv(await downloadCsv(page));downloads++;
    assert.deepEqual(csv[0],["objective","step","edit","cut","mean_delta","mean_abs_delta","flip_rate","winner_change_rate","centered_vocab_rms"]);
    assert.deepEqual(csv.slice(1),checkpointRows);
    await page.selectOption("#tableKind","seeds");
    assert.ok(await rowCount()>0);
    await page.selectOption("#tableKind","primary");
    assert.ok(await rowCount()>0);
    // The layout holds without horizontal overflow at every documented viewport.
    for(const width of [320,390,768,1280]){
      await page.setViewportSize({width,height:840});await page.waitForTimeout(150);
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),"overflow at "+width);
    }
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
    console.log(JSON.stringify({downloads,table_rows_observed:tableRows,views:["peaks","edits","training"],
      table_kinds:{peaks:["decisions","densities"],edits:["depth","families"],training:["checkpoint","seeds","primary"]},
      viewports:[320,390,768,1280],errors,network}));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exit(1);});