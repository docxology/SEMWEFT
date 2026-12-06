/* Open the distributed dose explorer offline, compare every aggregate curve and named
   joint omission, and check a case download against the original model arrays. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {execFileSync} = require("node:child_process");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

function csvRows(text) {
  const rows = [], re = /"((?:[^"]|"")*)"([,]|\r?\n|$)/gy;
  let row = [], pos = 0;
  while (pos < text.length) {
    const m = re.exec(text);
    assert.ok(m, "expected quoted CSV at "+pos);
    row.push(m[1].replaceAll('""','"'));
    if (m[2] !== ",") { rows.push(row); row=[]; }
    pos = re.lastIndex;
  }
  const [header,...data] = rows;
  return data.map(r => Object.fromEntries(header.map((k,i) => [k,r[i]])));
}

async function download(page,button) {
  const done = page.waitForEvent("download");
  await page.click(button);
  return csvRows(fs.readFileSync(await (await done).path(),"utf8"));
}

function exactCase(root, chosen) {
  const program = [
    "import json,sys,numpy as np",
    "d=json.load(open('data/fiber_dose_design.json')); q=json.loads(sys.argv[1])",
    "m,w,f,c,s,p,o,k,j=q; wi=d['words'].index(w); fi=d['held_formats'].index(f); ci=d['held_clues'].index(c)",
    "z=np.load('evidence/fiber_dose_'+m+'.npz'); ji=z['donor_clues'][ci].tolist().index(j); ki=z['cuts'].tolist().index(k)",
    "ix=(wi,fi,ci,s,p,o,ki,ji); raw=z['fiber_logits'][ix]; norms=z['actual_norms'][ix]",
    "intact=z['intact_logits'][wi,list(d['formats']).index(f),c,s,p,o]",
    "ray=np.load('evidence/fiber_dose_rays_'+m+'.npz'); ix=(wi,fi,ci,s,p,o,ji); n=ray['numerator'][ix]; den=ray['denominator'][ix]; x=.373",
    "continuous=(n[:,0,:]+x*n[:,1,:])/np.sqrt(den[:,0]+x*(den[:,1]+x*den[:,2]))[:,None]",
    "print(json.dumps(dict(logits=raw.tolist(),norms=norms.tolist(),intact=intact.tolist(),continuous=continuous.tolist(),numerator=n.tolist(),denominator=den.tolist())))"
  ].join("\n");
  return JSON.parse(execFileSync(process.env.SEMWEFT_SCIENCE_PYTHON || "python3",["-c",program,JSON.stringify(chosen)],{cwd:root}));
}
const numeric = text => Number(text.replace("−","-"));

async function main() {
  const root=path.resolve(__dirname,"..");
  const file=path.resolve(process.argv[2] || path.join(root,"editions/html/atlas/dose.html"));
  const study=JSON.parse(fs.readFileSync(path.join(root,"evidence/fiber_dose_results.json")));
  const design=JSON.parse(fs.readFileSync(path.join(root,"data/fiber_dose_design.json")));
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN || undefined});
  let cells=0, omissions=0, logits=0, peakCells=0, analyticLogits=0;
  try {
    const context=await browser.newContext({offline:true,viewport:{width:1240,height:900}});
    const page=await context.newPage();
    const errors=[], remote=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",r=>{if (/^https?:/.test(r.url())) remote.push(r.url());});
    await page.goto(pathToFileURL(file).href);
    for (const [model,data] of Object.entries(study.models)) {
      await page.selectOption("#model",model);
      for (const [word,results] of Object.entries(data.words)) {
        await page.selectOption("#word",word);
        for (const panel of results.panels) {
          await page.selectOption("#cut",String(panel.cut));
          assert.equal(await page.locator("#ray-panel").isVisible(), panel.cut === data.blocks);
          const t=await page.locator("#aggregate tbody tr").evaluateAll(nodes=>nodes.map(n=>[...n.cells].map(c=>c.textContent)));
          assert.equal(t.length,panel.doses.length);
          panel.doses.forEach((d,i)=>{
            assert.equal(Number(t[i][0]),d.dose);
            ["same_margin_mean_nats","opposite_margin_mean_nats","mean_effect_nats","mean_departure_nats","mean_absolute_departure_nats"].forEach((k,j)=>{
              assert.ok(Math.abs(numeric(t[i][j+1])-d[k])<=.000501,k);
              cells++;
            });
            assert.equal(t[i][6],d.same_vs_opposite.count+" / "+d.same_vs_opposite.n);
            assert.equal(Number(t[i][7]),d.same_vs_opposite.either_tied);
          });
          for (const [i,dose] of study.doses.entries()) {
            await page.selectOption("#dose",String(dose));
            const displayed=await page.locator("#omissions tbody td").allTextContents();
            const expected=design.held_formats.flatMap(f=>design.held_clues.map(c=>
              panel.joint_deletions.find(x=>x.format===f && x.clue===c).curve_nats[i]));
            assert.equal(displayed.length,expected.length);
            displayed.forEach((v,j)=>{assert.ok(Math.abs(numeric(v)-expected[j])<=.000501); omissions++;});
          }
        }
        for (const cell of results.peaks.cells.filter(c=>c.bandwidth===study.primary_bandwidth)) {
          await page.selectOption("#peakcut",String(cell.depth));
          const shown=await page.locator("#peaks tbody td").allTextContents();
          assert.deepEqual(shown, cell.drop_joint.map(x=>x===null?"Undefined":x?"Pass":"Fail"));
          peakCells+=shown.length;
        }
        const ref=results.panels.at(-1), sample=[model,word,design.held_formats.at(-1),design.held_clues.at(-1),1,design.choices[word].length-1,1,ref.cut,design.held_clues[0]];
        const [, ,format,clue,sense,pair,order,cut,donor]=sample;
        for (const [id,v] of Object.entries({format,clue,sense,pair,order,cut,donor})) await page.selectOption("#"+id,String(v));
        const original=exactCase(root,sample);
        const rows=await download(page,"#download-case");
        assert.equal(rows.length,study.doses.length*2);
        rows.forEach((row,i)=>{
          const a=Math.floor(i/2), t=i%2;
          assert.equal(Number(row.dose),study.doses[a]); assert.equal(row.arm,t?"opposite":"same");
          for(const v of [0,1]) {
            assert.equal(Number(row["logit_sense_"+v]),original.logits[a][t][v]);
            assert.equal(Number(row["intact_logit_"+v]),original.intact[v]);
            logits+=2;
          }
          assert.equal(Number(row.edit_norm),original.norms[a][t]);
          const text = design.formats[format].replace("{clue}",design.clues[word][clue][sense]).replace("{anchor}",word);
          assert.ok(row.recipient_prompt.startsWith(text));
          assert.ok(row.donor_prompt.includes(design.clues[word][donor][t?1-sense:sense]));
        });
        await page.locator("#fraction").fill("0.373");
        const theory=await download(page,"#download-ray");
        assert.equal(theory.length,2);
        for (const [t,r] of theory.entries()) {
          assert.equal(Number(r.fraction),.373);
          for (const v of [0,1]) {
            assert.ok(Math.abs(Number(r["computed_logit_"+v])-original.continuous[t][v])<1e-12);
            assert.equal(Number(r["intercept_"+v]),original.numerator[t][0][v]);
            assert.equal(Number(r["slope_"+v]),original.numerator[t][1][v]);
            analyticLogits++;
          }
          const [intercept,slope]=original.numerator[t];
          const tie=(intercept[1]-intercept[0])/(slope[0]-slope[1]);
          if (Number.isFinite(tie) && tie>=0 && tie<=1) assert.ok(Math.abs(Number(r.tie_fraction)-tie)<1e-8);
          else assert.equal(r.tie_fraction,"None in interval");
        }
        const before=await page.locator("#case-table").innerText();
        await page.reload(); assert.equal(await page.locator("#case-table").innerText(),before); assert.equal(await page.locator("#fraction").inputValue(),"0.373");
      }
    }
    await page.locator("details:has(#aggregate) summary").click();
    const batch=await download(page,"#download-aggregate");
    assert.ok(batch.some(r=>r.population==="joint_deletion"));
    for (const width of [320,390,768,1280]) {
      await page.setViewportSize({width,height:850});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"width "+width);
    }
    assert.deepEqual(errors,[]); assert.deepEqual(remote,[]);
    console.log(JSON.stringify({cells,omissions,peakCells,analyticLogits,exact_case_logits:logits,viewports:[320,390,768,1280],errors,remote}));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
