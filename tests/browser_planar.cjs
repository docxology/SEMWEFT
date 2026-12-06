/* Compare every terminal planar fit against the compact source and verify its exported coordinates. */
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright");

async function main(){
  const root=path.join(__dirname,"..");
  const src=JSON.parse(fs.readFileSync(path.join(root,"evidence/planar_results.json")));
  const pageFile=path.resolve(process.argv[2]||path.join(root,"editions/html/atlas/angles.html"));
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||undefined});
  const errors=[], network=[];
  let checked=0, peaks=0, downloads=0;
  try{
    const page=await browser.newPage({offline:true,viewport:{width:1100,height:740}});
    page.on("pageerror",e=>errors.push(e.message));page.on("request",r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
    await page.goto(pathToFileURL(pageFile).href+"#planar");
    for(const [m,words] of Object.entries(src.models)){
      await page.selectOption("#model",m);
      for(const [w,panels] of Object.entries(words)){
        await page.selectOption("#word",w);
        for(const [i,p] of panels.entries()){
          await page.selectOption("#cell",String(i));
          for(const [j,fit] of p.terminal.entries()){
            await page.selectOption("#planarWidth",String(j));
            const rows=await page.locator("#planarModes tr").allTextContents();
            assert.deepEqual(rows,fit.modes.map((r,k)=>[k+1,...r.xy.map(x=>x.toFixed(2)),r.density.toFixed(3),...fit.occupancy[k]].join("")));
            assert.ok((await page.locator("#planarSummary").innerText()).includes("pair: "+(fit.sense_matched_pair?"pass":"fail")));
            peaks+=rows.length;checked++;
            if(i===panels.length-1 && src.widths[j]===src.primary){
              const done=page.waitForEvent("download");
              await page.click("#planarDownload");
              const records=fs.readFileSync(await(await done).path(),"utf8").trim().split("\n").slice(1);
              assert.deepEqual(records,fit.modes.map((r,k)=>[m,w,p.format_origin,p.clue_origin,src.widths[j],k+1,...r.xy,r.density,...r.log_curvature,...fit.occupancy[k]].join(",")));
              downloads+=records.length;
            }
          }
        }
      }
    }
    await page.setViewportSize({width:320,height:800});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
  }finally{await browser.close()}
  console.log(JSON.stringify({fields:checked,maxima:peaks,exportedModes:downloads,errors,network}));
}
main().catch(e=>{console.error(e);process.exitCode=1});
