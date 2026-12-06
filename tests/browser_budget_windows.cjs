/* Check the downloadable seed differences and exact terminal interval displayed for raw cases. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function main() {
  const root = path.resolve(__dirname,"..");
  const atlas = path.resolve(process.argv[2] || path.join(root,"editions/html/atlas"));
  const read = file => JSON.parse(fs.readFileSync(path.join(root,file),"utf8"));
  const budget = read("evidence/budget_results.json");
  const windows = read("evidence/decision_windows.json");
  const design = read("data/fiber_dose_design.json");
  const errors = [], network = [];
  let observations = 0, missed = 0, endpointOnly = 0;
  const browser = await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN || undefined});
  try {
    const page = await browser.newPage({offline:true,viewport:{width:1100,height:800}});
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",r=>{if(/^https?:/.test(r.url())) network.push(r.url());});
    await page.goto(pathToFileURL(path.join(atlas,"generalization.html")).href+"#budget");
    for(const [ref,r] of Object.entries(budget.comparisons)) {
      await page.selectOption("#select-comparator",ref);
      assert.match(await page.locator("#summary").innerText(),new RegExp((100*r.mean).toFixed(2)));
      const ready = page.waitForEvent("download");
      await page.locator("#download").click();
      const csv = fs.readFileSync(await (await ready).path(),"utf8").trim().split(/\r?\n/);
      assert.equal(csv.length,1+budget.fresh.length*budget.updates.length);
      for(const line of csv.slice(1)) {
        const [label,id,step,delta,n,weight]=line.slice(1,-1).split('","');
        const j=budget.updates.indexOf(Number(step));
        const raw=arm=>read("evidence/budget_runs/"+arm+"-"+id+".json").metrics[j].test.continuation_accuracy;
        assert.ok(j>=0); assert.equal(label,ref); assert.equal(+delta,(raw("field")-raw(ref))*(+n));
        assert.equal(+weight,r.weights[j]/r.weights.reduce((a,b)=>a+b,0));
        observations++;
      }
    }
    await page.setViewportSize({width:320,height:780});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    for(const [model,panels] of Object.entries(windows.models)) {
      for(const [word,panel] of Object.entries(panels)) {
        for(const c of panel.cases.filter(c=>c.interval && c.sampled.slice(1,-1).every(hit=>!hit))) {
          const [f,k,sense,pair,order,j]=c.index;
          const clue=design.held_clues[k], donor=design.held_clues.filter(x=>x!==clue)[j];
          const u=pathToFileURL(path.join(atlas,"dose.html"));
          u.hash=new URLSearchParams({model,word,format:design.held_formats[f],clue,sense,pair,order,donor,
                                      fraction:(c.interval[0]+c.interval[1])/2}).toString();
          await page.goto(u.href); await page.reload();
          const message=await page.locator("#ray-note").innerText();
          const hit = c.sampled.some(Boolean);
          const brackets=(c.closed[0] ? "[" : "(")+c.interval[0].toPrecision(5)+", "+c.interval[1].toPrecision(5)+(c.closed[1] ? "]" : ")");
          assert.ok(message.includes(brackets) && message.includes((100*c.length).toFixed(2)+"%"),message);
          assert.ok(message.includes(hit ? "only at a domain endpoint" : "grid misses this window"),message);
          if (hit) endpointOnly++; else missed++;
        }
      }
    }
    assert.deepEqual(errors,[]); assert.deepEqual(network,[]);
    console.log(JSON.stringify({observations,missed,endpointOnly,errors,network}));
  } finally { await browser.close(); }
}
main().catch(err=>{console.error(err);process.exitCode=1;});
