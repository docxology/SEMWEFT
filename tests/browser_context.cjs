/* Exercise the portable reader from independent compact arrays and the frozen prompt text. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {execFileSync} = require("node:child_process");
const {chromium} = require("playwright");
const root = path.resolve(__dirname,"..");
const file = path.resolve(process.argv[2]||path.join(root,"editions/html/atlas/context.html"));
const read = name => JSON.parse(fs.readFileSync(path.join(root,name),"utf8"));
const design=read("data/transfer_design.json"), study=read("evidence/transfer_results.json");
const python=process.env.SEMWEFT_SCIENCE_PYTHON||"python3";
const fmt=x=>x.toFixed(3).replace("-","−");
const sig=x=>x===null?"Undefined":x?"Pass":"Fail";

function oracle(model,word,f,c,s,p,o,donor){
  const program=[
    "import json,numpy as np,sys",
    "from pathlib import Path",
    "m,w,f,c,s,p,o,d=json.loads(sys.argv[1]); ds=json.loads(Path('data/transfer_design.json').read_bytes()); wi=ds['words'].index(w)",
    "z=np.load('evidence/transfer_'+m+'.npz',allow_pickle=False); fi=list(ds['formats']).index(f); hf=ds['held_formats'].index(f); hc=ds['held_clues'].index(c)",
    "j=z['donor_clues'][hc].tolist().index(d);ix=wi,hf,hc,s,p,o",
    "intact=z['intact_logits'][wi,fi,c,s,p,o].tolist();edits=z['edited_logits'][ix][:,j].tolist();norm=z['actual_norms'][ix][:,j].tolist()",
    "def stem(cl,sen):return ds['formats'][f].format(clue=ds['clues'][w][cl][sen],anchor=w)+ds['ending'].format(first=ds['choices'][w][p][o].strip(),second=ds['choices'][w][p][1-o].strip())",
    "x=z['pc1'][wi].astype(float);train=x[np.ix_([list(ds['formats']).index(k) for k in ds['calibration_formats']],ds['calibration_clues'])];obs=train.reshape(-1,train.shape[-1]);scale=obs.std(axis=0);direction=np.sign((train[:,:,1]-train[:,:,0]).mean(axis=(0,1)));good=(scale>np.finfo(float).eps*np.maximum(1,abs(obs).max(axis=0)))&(direction!=0)",
    "coords=[[float((v-obs[:,k].mean())/scale[k]*direction[k]) if good[k] else None for k,v in enumerate(row)] for row in x[fi,c]]",
    "print(json.dumps(dict(intact=intact,edits=edits,norm=norm,coords=coords,prompts=[stem(c,s),stem(d,s),stem(d,1-s)])))"
  ].join("\n");
  return JSON.parse(execFileSync(python,["-c",program,JSON.stringify([model,word,f,c,s,p,o,donor])],{cwd:root}));
}
(async()=>{
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||undefined});
  const errors=[],network=[];let peakCells=0,omissionChecks=0,logits=0,coordinates=0,armSummaries=0;
  try {
    const ctx=await browser.newContext({offline:true,viewport:{width:1200,height:900}}),page=await ctx.newPage();
    page.on("pageerror",e=>errors.push(e.message));page.on("request",r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
    await page.goto(pathToFileURL(file).href);
    for(const [model,m] of Object.entries(study.models)){
      await page.selectOption("#model",model);
      for(const [word,info] of Object.entries(m.words)){
        await page.selectOption("#word",word);
        const status=await page.locator("#peak-map rect").evaluateAll(rects=>rects.map(r=>[+r.dataset.cut,+r.dataset.width,+r.dataset.status]));
        for(const cell of info.peaks.cells){
          const merged=[...cell.drop_family,...cell.drop_clue,...cell.drop_joint];
          const val=cell.full===null?0:!cell.full?1:merged.every(x=>x===true)?3:2;
          assert.ok(status.some(([cut,bw,result])=>cut===cell.depth&&bw===cell.bandwidth&&result===val));peakCells++;
        }
        // Both the undefined chart and a resolved terminal profile have distinct omission labels.
        for(const depth of [0,m.blocks]){
          await page.selectOption("#width",String(study.primary_bandwidth));await page.selectOption("#depth",String(depth));
          const cell=info.peaks.cells.find(x=>x.bandwidth===study.primary_bandwidth&&x.depth===depth);
          const expected=[...cell.drop_family,...cell.drop_clue,...cell.drop_joint].map(sig);
          assert.deepEqual(await page.locator("#omissions tbody tr td:last-child").allTextContents(),expected);omissionChecks+=expected.length;
        }
        const summaries=await page.locator("#cuts tbody tr").evaluateAll(rs=>rs.map(r=>Array.from(r.children,el=>el.textContent)));
        const panelRows=info.panels.flatMap(z=>["fiber","donor"].map((k,i)=>[String(z.cut),["Fiber","Whole state"][i],fmt(z[k].mean),
          ...z[k].by_pair.map(fmt),z[k].joint_range.map(fmt).join(" to "),z[k].disagree+" / "+z[k].n]));
        assert.deepEqual(summaries,panelRows);armSummaries+=summaries.length;
        const f=design.held_formats.at(-1),c=design.held_clues[1],donor=design.held_clues.at(-1),s=1,p=1,o=1;
        for(const [selector,v] of Object.entries({format:f,clue:c,sense:s,pair:p,order:o,donor,vocabulary:p}))await page.selectOption("#"+selector,String(v));
        const measured=oracle(model,word,f,c,s,p,o,donor);
        assert.deepEqual(await page.locator(".texts p span").allTextContents(),measured.prompts);
        const wait=page.waitForEvent("download");await page.click("#csv");const dl=await wait;
        const rows=JSON.parse(execFileSync(python,["-c","import csv,json,sys;print(json.dumps(list(csv.DictReader(open(sys.argv[1],newline='')))))",await dl.path()]));
        assert.equal(rows.length,5*m.cuts.length);
        for(const [i,cut] of m.cuts.entries()){
          await page.selectOption("#cut",String(cut));
          const shown=await page.locator("#arms tbody tr").evaluateAll(rs=>rs.map(r=>Array.from(r.children,x=>x.textContent)));
          for(const [a,row] of rows.slice(i*5,(i+1)*5).entries()){
            const pair=a===0?measured.intact:measured.edits[i][a-1],norm=a===0?0:measured.norm[i][a-1];
            assert.deepEqual([+row.cut,+row.logit_a,+row.logit_b,+row.intended_margin,+row.displacement_norm],[cut,...pair,pair[1]-pair[0],norm]);
            assert.deepEqual(shown[a].slice(1),[...pair,pair[1]-pair[0],norm].map(fmt));logits+=2;
          }
        }
        for(const depth of measured.coords[0].keys()){
          await page.selectOption("#depth",String(depth));
          const values=measured.coords.map(row=>row[depth]==null?"—":fmt(row[depth]));
          const message="At native cut "+depth+" · "+design.senses[word].map((sense,i)=>sense+": "+values[i]+" SD").join(" · ");
          assert.equal(await page.locator("#coord-readout").textContent(),message);coordinates+=2;
        }
        const old=page.url();await page.reload();assert.equal(page.url(),old);
        const readout=await page.locator("#coord-readout").textContent();assert.match(readout,new RegExp("At native cut "+m.blocks));
      }
    }
    const link=pathToFileURL(file);
    link.hash=new URLSearchParams({model:"qwen",word:"bat",format:design.held_formats[0],sense:"0"}).toString();
    await page.goto(link.href);
    await page.waitForFunction(()=>document.getElementById("model").value==="qwen"&&document.getElementById("sense").value==="0");
    assert.equal(await page.locator("#format").inputValue(),design.held_formats[0]);
    for(const width of [320,640,1280]){
      await page.setViewportSize({width,height:850});await page.waitForTimeout(150);
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    }
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
    console.log(JSON.stringify({browser:browser.version(),peakCells,omissionChecks,rawLogits:logits,nativeCoordinates:coordinates,verifiedArmSummaries:armSummaries,errors,network}));
  } finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
