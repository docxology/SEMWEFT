// Use Playwright's installed Chromium or set CHROME_BIN to a local executable.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");
const root = path.resolve(__dirname, "..");
const atlas = path.resolve(process.argv[2] || path.join(root,"atlas/generalization.html"));
const load = file => JSON.parse(fs.readFileSync(path.join(root,"evidence",file)));
const sha = file => createHash("sha256").update(fs.readFileSync(file)).digest("hex");

async function main() {
  const browser = await chromium.launch({executablePath:process.env.CHROME_BIN});
  try {
    let context, page;
    const errors = [], network = [];
    const choose = (id,v)=>page.locator("#"+id).selectOption(String(v));
    const download = async id => {
      const ready=page.waitForEvent("download");
      await page.locator("#"+id).click();
      const result=await ready;
      const [header,...lines]=fs.readFileSync(await result.path(),"utf8").split("\r\n").map(row=>row.slice(1,-1).split('","'));
      return lines.map(line=>Object.fromEntries(header.map((h,i)=>[h,line[i]])));
    };
    const audits=[load("peak_stability.json"),load("seal_bat_peaks.json")], donors=load("seal_bat_donor_results.json");
    let peakChecks=0, matrixChecks=0, specificityChecks=0, omissionChecks=0, caseReads=0;
    for(const model of ["qwen","smol"]) {
      for(const word of ["seal","bat"]) {
        // Each word is an independent reader visit, with its own downloaded files.
        if(context) await context.close();
        context = await browser.newContext({offline:true,acceptDownloads:true});
        page = await context.newPage();
        page.on("pageerror", e => errors.push(e.message));
        page.on("request", r => {if(/^https?:/.test(r.url())) network.push(r.url());});
        await page.goto(pathToFileURL(atlas).href+"#replication");
        await choose("select-model",model);
        await choose("select-repWord",word);
        const epochs=audits.map(doc=>doc.panels.find(p=>p.model===model && p.contrast===word));
        const [earlier,newer]=epochs;
        await choose("select-repWidth",.7);
        await choose("select-repCut",-1);
        const matrices=page.locator("#stability-content .deletion-grid");
        assert.equal(await matrices.count(),2);
        for(const [i,panel] of epochs.entries()) {
          const end=panel.cells.find(c=>c.bandwidth===.7 && c.depth===panel.cuts-1);
          const expected=[end.full,...end.drop_clue];
          panel.family_ids.forEach((_,j)=>expected.push(end.drop_family[j],...end.drop_joint.slice(j*4,j*4+4)));
          const rendered=await matrices.nth(i).locator("tbody td").evaluateAll(tds=>tds.map(t=>t.dataset.match));
          assert.deepEqual(rendered,expected.map(String));matrixChecks+=expected.length;
        }
        const rows=await download("stability-download"), unique=new Set();
        for(const row of rows) {
          const p=epochs.find(p=>p.study===row.study);
          assert.equal(row.decoder,model);assert.equal(row.word,word);
          const c=p.cells.find(c=>c.depth===Number(row.native_cut)&&c.bandwidth===Number(row.bandwidth_training_sd));
          const fi=p.family_ids.indexOf(row.omitted_format),ci=row.omitted_clue_pair===""?-1:p.clue_ids.indexOf(Number(row.omitted_clue_pair));
          const val=fi<0?(ci<0?c.full:c.drop_clue[ci]):(ci<0?c.drop_family[fi]:c.drop_joint[fi*p.clue_ids.length+ci]);
          assert.equal(row.sense_matched,String(val??""));
          assert.equal(row.eligible,String(val!==null));
          unique.add([row.study,c.depth,c.bandwidth,row.omitted_format,row.omitted_clue_pair].join("/"));
        }
        assert.equal(unique.size,25*(earlier.cells.length+newer.cells.length));assert.equal(rows.length,unique.size);peakChecks+=rows.length;
        for(const part of ["fiber","equal_norm_fiber","chart","full"]) {
          await choose("select-repPart",part);
          await choose("tableKind","effects");
          const rows=await download("download");
          const expect=donors.models[model].specificity.filter(r=>r.contrast===word&&r.part===part);
          assert.equal(rows.length,expect.length);
          for(const row of rows) {
            const r=expect.find(r=>r.depth===Number(row.depth));
            assert.deepEqual([row.mean,row.family_low,row.family_high,row.clue_low,row.clue_high].map(Number),
              [r.mean,...r.family_delete,...r.clue_delete]);specificityChecks++;
          }
          await choose("tableKind","omissions");
          const table=await page.locator("#table tbody tr").evaluateAll(rows=>rows.map(r=>Array.from(r.cells,c=>c.textContent)));
          const values=new Map();
          for(const r of expect) {
            for(const [label,means] of [["Format",r.family_delete_means],["Clue",r.clue_delete_means],
              ["Format + clue",r.exploratory_family_and_clue_delete]]) {
              for(const [unit,mean] of Object.entries(means)) values.set([r.depth,label,unit].join("/"),mean);
            }
          }
          for(const [depth,component,omitted,unit,mean] of table) {
            const key=[depth,omitted,unit].join("/");
            assert.ok(values.has(key)); assert.ok(Math.abs(values.get(key)-Number(mean))<=.000050001);
            assert.ok(component);values.delete(key);omissionChecks++;
          }
          assert.equal(values.size,0);
          await choose("case-cut",4);
          const sample=await download("case-download");assert.equal(sample.length,4);
          const studied=await page.locator("#dataset").evaluate(n=>JSON.parse(n.textContent).replication);
          const b=studied.case_logits[model], decoded=Buffer.from(b.edited,"base64"), intact=Buffer.from(b.intact,"base64");
          const receiverId=sample[0].receiver;
          const caseIndex=studied.cases.findIndex(r=>r.id===receiverId), index=b.receivers.indexOf(caseIndex);
          const r=studied.cases[caseIndex], pair=b.donors[index].findIndex(([id])=>studied.cases[id].id===sample[0].same_donor);
          assert.equal(r.contrast,word);assert.ok(pair>=0);
          const arms=studied.donors.arms;
          assert.deepEqual(sample.map(x=>x.arm),["Intact","same_"+part,"opposite_"+part,"sham"]);
          for(const x of sample) {
            const slot=x.arm==="sham"?b.slots-1:pair*(arms.length-1)+arms.indexOf(x.arm);
            const offset=4*2*((index*donors.models[model].cuts.length+4)*b.slots+slot);
            const actual=x.arm==="Intact"?[intact.readFloatLE(8*caseIndex),intact.readFloatLE(8*caseIndex+4)]:
              [decoded.readFloatLE(offset),decoded.readFloatLE(offset+4)];
            assert.deepEqual([Number(x.first_logit),Number(x.second_logit)],actual);
            assert.equal(Number(x.intended_margin),(1-2*r.sense)*(actual[0]-actual[1]));caseReads++;
          }
        }
      }
    }
    for(const width of [1240,760,390,320]) {
      await page.setViewportSize({width,height:900});
      await page.waitForFunction(w=>document.documentElement.scrollWidth<=w+1,width,{timeout:3000});
      assert.equal(await page.locator("#case-panel").isVisible(),true);
      if(process.env.SEMWEFT_BROWSER_PREVIEW && [1240,390].includes(width)) {
        await page.screenshot({path:path.join(process.env.SEMWEFT_BROWSER_PREVIEW,"seal-bat-"+width+".png"),fullPage:true});
      }
    }
    for(const view of ["lexical","donors","seeds","replication"]) {
      await page.locator(`button[data-view="${view}"]`).click();
      assert.equal(await page.locator(`button[data-view="${view}"]`).getAttribute("aria-pressed"),"true");
    }
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
    console.log(JSON.stringify({atlas_sha256:sha(atlas),browser:browser.version(),peak_checks:peakChecks,matrix_checks:matrixChecks,
      donor_contrasts:specificityChecks,named_donor_omissions:omissionChecks,raw_case_readouts:caseReads,widths:[1240,760,390,320],errors,network},null,2));
  } finally { await browser.close(); }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
