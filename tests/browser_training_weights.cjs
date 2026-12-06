/* Verify interactive checkpoint choices and downloaded margins against NPZ observations. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {execFileSync} = require("node:child_process");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");
const root = path.resolve(__dirname,"..");
const url = pathToFileURL(path.resolve(process.argv[2] || path.join(root,"editions/html/atlas/generalization.html")));
url.hash = "training-weights";
const probe = `import json,numpy as np,sys,tomllib
from pathlib import Path
p=Path.cwd();sys.path.insert(0,str(p/"src"))
from semweft.transfer_panel import transfer_items
v,g=transfer_items(tomllib.loads((p/"data/training_transfer.toml").read_text())["transfer"]["families"])
with np.load(p/"evidence/weight_items.npz",allow_pickle=False) as a:
 print(json.dumps(dict(vocab=v,rows=g["legacy"]+g["new"],win=a["winner"][[0,-1]][:,:,[0,-1]].tolist(),margin=a["margin"][[0,-1]][:,:,[0,-1]].tolist())))
`;
const truth=JSON.parse(execFileSync(process.env.SEMWEFT_SCIENCE_PYTHON||"python3",["-c",probe],{cwd:root,maxBuffer:8<<20}));
const results=JSON.parse(fs.readFileSync(path.join(root,"evidence/weight_results.json")));
function parse(line){return (line.match(/"(?:[^"]|"")*"(?=,|$)/g)||[]).map(c=>c.slice(1,-1).replaceAll('""','"'));}
async function main(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN || undefined});
 const errors=[],network=[];
 let winners=0,margins=0,seedChanges=0;
 try{
  const page=await browser.newPage({offline:true,viewport:{width:1000,height:900}});
  page.on("pageerror",e=>errors.push(e.message));
  page.on("request",r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
  await page.goto(url.href);
  async function csv(){
   const promise=page.waitForEvent("download");await page.click("#download");
   const lines=fs.readFileSync(await (await promise).path(),"utf8").trim().split(/\r?\n/);
   const headers=parse(lines.shift());
   return lines.map(line=>Object.fromEntries(parse(line).map((v,j)=>[headers[j],v])));
  }
  for(const [s,seed] of [results.seeds[0],results.seeds.at(-1)].entries()){
   await page.selectOption("#select-weightSeed",String(seed));
   for(const [t,step] of [results.updates[0],results.updates.at(-1)].entries()){
    await page.selectOption("#select-weightStep",String(step));
    for(const [d,weight] of results.weights.entries()){
     await page.selectOption("#select-weightDose",String(weight));
     for(const panel of ["legacy","new"]){
      await page.selectOption("#select-weightPanel",panel);
      const rows=await page.locator("#table tbody tr").evaluateAll(rr=>rr.map(r=>Array.from(r.cells,c=>c.textContent)));
      assert.equal(rows.length,results.panels[panel].evaluated);
      const exported=(s===1 && t===1)?await csv():null;
      const offset=panel==="legacy"?0:results.panels.legacy.evaluated;
      rows.forEach((fields,j)=>{
       const i=j+offset,item=truth.rows[i];
       assert.equal(fields[0],item.family);assert.equal(fields[2],truth.vocab[item.target]);
       assert.equal(fields[1],item.prefix.map(id=>truth.vocab[id]==="\n"?"↵":truth.vocab[id]).join(" "));
       [0,1+2*d,2+2*d].forEach((arm,k)=>{
        assert.equal(fields[3+k],truth.vocab[truth.win[s][arm][t][i]]);winners++;
        if(exported){assert.equal(Number(exported[j][["zero","field","shuffled"][k]+"_margin"]),truth.margin[s][arm][t][i]);margins++;}
       });
      });
     }
    }
   }
  }
  await page.selectOption("#tableKind","seeds");
  for(const panel of ["legacy","new"]){
   await page.selectOption("#select-weightPanel",panel);
   const rows=await csv();
   assert.equal(rows.length,results.seeds.length*(results.weights.length-1));
   for(const row of rows){
    const ref=results.panels[panel].adjacent.find(r=>r.low===Number(row.low)&&r.high===Number(row.high));
    assert.equal(Number(row.shift_pp),100*ref.numerators[row.seed]/ref.denominator);seedChanges++;
   }
  }
  await page.setViewportSize({width:320,height:800});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
  console.log(JSON.stringify({winners,margins,seedChanges,errors,network}));
 }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
