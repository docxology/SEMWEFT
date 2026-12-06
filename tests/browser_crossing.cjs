/* Exercise the portable crossing reader and compare its exports with measured model arrays. */
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {execFileSync}=require("node:child_process");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright");
const root=path.resolve(__dirname,"..");
const expected=JSON.parse(fs.readFileSync(path.join(root,"evidence/crossing_results.json")));
const design=JSON.parse(fs.readFileSync(path.join(root,"data/crossing_design.json")));

let lastDownload = 0;
async function csvRows(page,selector){
  // Chromium rate-limits rapid downloads from an origin, even with real button
  // gestures. Let each independent CSV request count as a distinct interaction.
  const remaining = 220 - (performance.now() - lastDownload);
  if (remaining > 0) await new Promise(resolve => setTimeout(resolve, remaining));
  lastDownload = performance.now();
  const result=page.waitForEvent("download");await page.click(selector);
  const dl=await result;
  const decode="import csv,json,sys; print(json.dumps(list(csv.DictReader(open(sys.argv[1],newline='')))))";
  return JSON.parse(execFileSync(process.env.SEMWEFT_SCIENCE_PYTHON||"python3",["-c",decode,await dl.path()],{maxBuffer:100_000_000}));
}
function rawCase(model,word,f,c,s,d,o,j){
  const program=[
    "import json,numpy as np,sys",
    "from pathlib import Path",
    "ds=json.loads(Path('data/crossing_design.json').read_bytes()); model,word,f,c,s,d,o,j=json.loads(sys.argv[1]); w=ds['words'].index(word)",
    "fns=list(ds['formats']); hf=ds['held_formats']; hc=ds['held_clues']; fi=fns.index(f); hfi=hf.index(f); hci=hc.index(c)",
    "z=np.load('evidence/crossing_'+model+'.npz'); ix=(w,hfi,hci,s,d,o,j)",
    "raw=z['all_logits'][w,fi,c,s,d,o]; edited=z['terminal_logits'][ix]; lengths=z['actual_norms'][ix]",
    "train=z['all_logits'][w][np.ix_([fns.index(n) for n in ds['calibration_formats']],ds['calibration_clues'])].astype(float)",
    "bias=(train[...,0]-train[...,1]).mean(axis=(0,1,2))[d,o]",
    "a,b=ds['choices'][word][d]; txt=ds['formats'][f].format(clue=ds['clues'][word][c][s],anchor=word)+ds['ending'].format(first=(b if o else a).strip(),second=(a if o else b).strip())",
    "print(json.dumps(dict(logits=raw.tolist(),edited=edited.tolist(),actual_norms=lengths.tolist(),bias=bias.tolist(),prompt=txt,donor=int(z['donor_clues'][hci,j]))))"
  ].join("\n");
  return JSON.parse(execFileSync(process.env.SEMWEFT_SCIENCE_PYTHON||"python3",["-c",program,JSON.stringify([model,word,f,c,s,d,o,j])],{cwd:root}));
}
async function main(){
  const file=path.resolve(process.argv[2]||path.join(root,"editions/html/atlas/crossing.html"));
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||undefined});
  const errors=[],network=[];let cells=0,rawLogits=0,omissions=0,comparisons=0,vocabulary=0;
  try {
    const context=await browser.newContext({offline:true,viewport:{width:1200,height:840}});
    const page=await context.newPage();
    page.on("pageerror",e=>errors.push(e.message));page.on("request",r=>{if(/^https?:/.test(r.url()))network.push(r.url());});
    await page.goto(pathToFileURL(file).href);
    for(const [model,group] of Object.entries(expected.models)){
      await page.selectOption("#model",model);
      for(const [word,panel] of Object.entries(group.words)){
        await page.selectOption("#word",word);
        const rows=await csvRows(page,"#export-profile");
        assert.equal(rows.length,panel.cells.reduce((n,c)=>n+c.peaks.cells.length,0));
        for(const [i,rec] of panel.cells.entries()){
          for(const [j,pk] of rec.peaks.cells.entries()){
            const r=rows[i*rec.peaks.cells.length+j];
            assert.equal(r.model,model);assert.equal(r.word,word);
            assert.equal(r.format_origin,design.origins[rec.format_origin]);assert.equal(r.clue_origin,design.origins[rec.clue_origin]);
            assert.equal(Number(r.native_cut),pk.depth);assert.equal(Number(r.bandwidth),pk.bandwidth);
            assert.equal(r.full,pk.full==null?"":String(pk.full));assert.equal(Number(r.fiber_nats),rec.fiber.mean_margin);
            assert.equal(Number(r.intact_nats),rec.cue.mean_margin);
            assert.equal(r.gap_sd,rec.gap[pk.depth]==null?"":String(rec.gap[pk.depth]));
            rec.peaks.family_ids.forEach((f,i)=>rec.peaks.clue_ids.forEach((c,j)=>{
              assert.equal(r["format_slot_"+i],f);assert.equal(r["clue_slot_"+j],String(c));
              const decision=pk.drop_joint[i*rec.peaks.clue_ids.length+j];
              assert.equal(r["omit_slot_"+i+"_"+j],decision==null?"":String(decision));omissions++;
            }));
            for(const k of ["gap","mean_margin","accuracy","calibrated_accuracy","fiber"]){
              const contrast=k==="gap"?panel.contrasts.gap[pk.depth]:panel.contrasts[k];
              for(const term of ["format","clue","interaction"]){
                assert.equal(r[k+"_"+term],contrast==null?"":String(contrast[term].mean)); comparisons++;
              }
            }cells++;
          }
        }
        await page.selectOption("#cut",String(panel.cuts-1));
        for(const rec of panel.cells){
          await page.click("#cell-"+rec.format_origin+"-"+rec.clue_origin);
          const terminal=rec.peaks.cells.find(p=>p.depth===panel.cuts-1&&p.bandwidth===design.primary_bandwidth);
          const allFlags=[...terminal.drop_family,...terminal.drop_clue,...terminal.drop_joint];
          const caption=await page.textContent("#cell-"+rec.format_origin+"-"+rec.clue_origin+" strong");
          assert.equal(caption,terminal.full==null?"Undefined":!terminal.full?"Full fails":allFlags.every(x=>x===true)?"All pass":"Omission-sensitive");
          const omissionCells=await page.locator("#omissions tbody td").allTextContents();
          assert.deepEqual(omissionCells,terminal.drop_joint.map(x=>x==null?"Undefined":x?"Pass":"Fail"));
          await page.selectOption("#measure","fiber");
          const visible=await page.locator("#vocab tbody td").allTextContents();
          visible.forEach((t,i)=>assert.ok(Math.abs(Number(t.replace("−","-"))-rec.fiber.display_score[Math.floor(i/design.pair_ids.length)][i%design.pair_ids.length])<.000501));
          const matrix=await csvRows(page,"#export-vocab");
          for(const row of matrix){
            const d=Number(row.display),k=Number(row.score),ref=rec.cue.display_score[d][k];
            assert.equal(Number(row.intended_margin),ref.mean_margin);
            assert.equal(Number(row.accuracy),ref.accuracy);
            assert.equal(Number(row.calibrated_accuracy),ref.calibrated_accuracy);
            assert.equal(Number(row.terminal_effect),rec.fiber.display_score[d][k]);vocabulary++;
          }
          const name=rec.format_slots.at(-1), clue=rec.clue_slots.at(-1), s=1,d=1,o=1;
          await page.selectOption("#format",name);await page.selectOption("#clue",String(clue));await page.selectOption("#sense",String(s));
          await page.selectOption("#display",String(d));await page.selectOption("#order",String(o));
          const donors=await page.locator("#donor option").evaluateAll(els=>els.map(x=>x.value));
          await page.selectOption("#donor",donors.at(-1));
          const ref=rawCase(model,word,name,clue,s,d,o,donors.length-1);
          assert.equal(ref.prompt,await page.textContent("#prompt"));
          const measured=await page.locator("#logits tbody tr").evaluateAll(els=>els.map(e=>[...e.cells].slice(1,3).map(c=>Number(c.textContent.replace("−","-")))));
          measured.forEach((tokens,k)=>tokens.forEach((x,t)=>assert.ok(Math.abs(x-ref.logits[k][t])<=.000000501)));
          const rows=await csvRows(page,"#export-case");assert.equal(rows.length,design.choices[word].length);
          rows.forEach((r,k)=>{
            assert.equal(r.prompt,ref.prompt);assert.equal(Number(r.donor_clue),ref.donor);
            assert.deepEqual([r.logit_0,r.logit_1].map(Number),ref.logits[k]);
            assert.deepEqual([r.same_0,r.same_1].map(Number),ref.edited[0][k]);
            assert.deepEqual([r.opposite_0,r.opposite_1].map(Number),ref.edited[1][k]);
            assert.equal(Number(r.calibration_bias),ref.bias[k]);
            assert.deepEqual([r.same_norm,r.opposite_norm].map(Number),ref.actual_norms);
            rawLogits+=6;
          });
        }
      }
    }
    const frozen=page.url(),oldPrompt=await page.textContent("#prompt");
    await page.goto("about:blank");await page.goto(frozen);assert.equal(await page.textContent("#prompt"),oldPrompt);
    const all=await csvRows(page,"#export-cell");
    assert.equal(new Set(all.map(r=>r.prompt)).size,design.held_formats.length/2*design.held_clues.length/2*2*design.pair_ids.length*2);
    for(const width of [320,390,768,1280]){
      await page.setViewportSize({width,height:840});await page.waitForTimeout(150);
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth), "overflow at "+width);
    }
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
    console.log(JSON.stringify({cells,omissions,comparisons,display_score_cells:vocabulary,raw_case_logits:rawLogits,cell_csv_rows:all.length,viewports:[320,390,768,1280],errors,network}));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exit(1);});
