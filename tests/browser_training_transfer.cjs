/* Check case-level full-vocabulary choices, CSV margins and every family omission offline. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {execFileSync}=require("node:child_process");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");
const root=path.resolve(__dirname,"..");
const url=pathToFileURL(path.resolve(process.argv[2] || path.join(root,"editions/html/atlas/generalization.html")));
url.hash="training-transfer";
const python=process.env.SEMWEFT_SCIENCE_PYTHON || "python3";
const probe=`import json,numpy as np,sys,tomllib
from pathlib import Path
p=Path.cwd();sys.path.insert(0,str(p/"src"))
from semweft.transfer_panel import transfer_items
d=tomllib.loads((p/"data/training_transfer.toml").read_text())
v,g=transfer_items(d["transfer"]["families"]); rows=g['legacy']+g['new']
with np.load(p/"evidence/training_transfer_items.npz",allow_pickle=False) as a:
 print(json.dumps(dict(vocab=v,rows=rows,w=a["winner"][[0,-1]][:,:,[0,-1]].tolist(),m=a["margin"][[0,-1]][:,:,[0,-1]].tolist())))
`;
const truth=JSON.parse(execFileSync(python,["-c",probe],{cwd:root,maxBuffer:4<<20}));
const results=JSON.parse(fs.readFileSync(path.join(root,"evidence/training_transfer_results.json")));
async function main(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN || undefined});
 const errors=[],network=[];
 let winners=0, downloaded=0, deletions=0;
 try{
  const page=await browser.newPage({offline:true,viewport:{width:1000,height:900}});
  page.on("pageerror",e=>errors.push(e.message));
  page.on("request",r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
  await page.goto(url.href);
  for (const [s,seed] of [results.seeds[0],results.seeds.at(-1)].entries()){
   await page.selectOption("#select-transferSeed",String(seed));
   for(const [t,step] of [results.updates[0],results.updates.at(-1)].entries()){
    await page.selectOption("#select-transferUpdate",String(step));
    for(const panel of ["legacy","new"]){
     await page.selectOption("#select-transferPanel",panel);
     const rows=await page.locator("#table tbody tr").evaluateAll(rows=>rows.map(r=>Array.from(r.cells,c=>c.textContent)));
     const pick=truth.rows.map((r,i)=>[r,i]).filter(([r,i])=>panel==="legacy"?i<results.panel_sizes.legacy:i>=results.panel_sizes.legacy);
     assert.equal(rows.length,pick.length);
     rows.forEach((row,j)=>{
      const [item,i]=pick[j];
      assert.equal(row[0],item.family);assert.equal(row[2],truth.vocab[item.target]);
      assert.equal(row[1],item.prefix.map(id=>truth.vocab[id]==="\n"?"↵":truth.vocab[id]).join(" "));
      for(const a of results.arms.keys()){assert.equal(row[3+a],truth.vocab[truth.w[s][a][t][i]]);winners++;}
     });
     if(s===1 && t===1 && panel==="new"){
      const event=page.waitForEvent("download");await page.click("#download");
      const lines=fs.readFileSync(await (await event).path(),"utf8").trim().split(/\r?\n/);
      function parse(line){return (line.match(/"(?:[^"]|"")*"(?=,|$)/g)||[]).map(c=>c.slice(1,-1).replaceAll('""','"'));}
      const columns=parse(lines.shift());
      assert.equal(lines.length,rows.length);
      lines.forEach((line,j)=>{
       const fields=parse(line),i=pick[j][1];
       results.arms.forEach((arm,a)=>{
        assert.equal(Number(fields[columns.indexOf(arm+"_margin")]),truth.m[s][a][t][i]);
        downloaded++;
       });
      });
     }
    }
   }
  }
  for(const [ref,r] of Object.entries(results.comparisons)){
   await page.selectOption("#select-transferRef",ref);await page.selectOption("#tableKind","omissions");
   const rows=await page.locator("#table tbody tr").evaluateAll(rows=>rows.map(r=>Array.from(r.cells,c=>c.textContent)));
   for(const [,family,shift] of rows){assert.ok(Math.abs(Number(shift)-100*r.omit_new_family_shift[family])<0.000051);deletions++;}
  }
  await page.setViewportSize({width:320,height:800});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
  console.log(JSON.stringify({winners,downloaded_margins:downloaded,family_deletions:deletions,errors,network}));
 }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
