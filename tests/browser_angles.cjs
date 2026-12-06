/* Replay every terminal angle and verify each downloadable cut in the offline reader. */
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright");

async function main(){
  const root=path.resolve(__dirname,"..");
  const result=JSON.parse(fs.readFileSync(path.join(root,"evidence/angular_results.json")));
  const file=path.resolve(process.argv[2]||path.join(root,"editions/html/atlas/angles.html"));
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||undefined});
  const errors=[],network=[];
  let angles=0,exported=0;
  try{
    const page=await browser.newPage({offline:true,viewport:{width:1000,height:740}});
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
    await page.goto(pathToFileURL(file).href);
    for(const [model,words] of Object.entries(result.models)){
      await page.selectOption("#model",model);
      for(const [word,panels] of Object.entries(words)){
        await page.selectOption("#word",word);
        for(const [index,p] of panels.entries()){
          await page.selectOption("#cell",String(index));
          const terminal=p.cuts.at(-1);
          const snapshot=await page.evaluate(n=>{
            const slider=document.getElementById("angle"), rows=[];
            for(let i=0;i<n;i++){
              slider.value=i;slider.dispatchEvent(new Event("input",{bubbles:true}));
              rows.push(document.querySelector("#status").textContent.startsWith("Terminal peak rule: pass at "));
            }
            return rows;
          },result.directions);
          assert.deepEqual(snapshot,terminal.passes);
          assert.ok((await page.locator("#measures").innerText()).includes(terminal.energy.toFixed(3)));
          angles+=snapshot.length;
          if(index===panels.length-1){
            const download=page.waitForEvent("download");await page.locator("#save").click();
            const csv=fs.readFileSync(await (await download).path(),"utf8").trimEnd().split("\n").slice(1);
            assert.equal(csv.length,p.cuts.length*result.directions);
            for(const [i,line] of csv.entries()){
              const cut=Math.floor(i/result.directions),k=i%result.directions;
              const row=[model,word,p.format_origin,p.clue_origin,cut,180*k/result.directions,p.cuts[cut]?Number(p.cuts[cut].passes[k]):""];
              assert.equal(line,row.join(","));
            }
            exported+=csv.length;
          }
        }
      }
    }
    await page.setViewportSize({width:320,height:750});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
  }finally{await browser.close()}
  console.log(JSON.stringify({terminalAngles:angles,exportedDecisions:exported,errors,network}));
}
main().catch(e=>{console.error(e);process.exitCode=1});
