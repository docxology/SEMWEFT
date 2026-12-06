/* Check selected receiver/donor states and exported scores against the native arrays. */
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {execFileSync}=require("node:child_process");
const {chromium}=require("playwright");
const root=path.resolve(__dirname,"..");
const file=path.resolve(process.argv[2]||path.join(root,"editions/html/atlas/components.html"));
const program=`
import numpy as np,json
from pathlib import Path
d=json.loads(Path('data/component_design.json').read_bytes())
cases=[]
for m in ('smol','qwen'):
 with np.load('evidence/component_'+m+'.npz',allow_pickle=False) as z:
  for w,word in enumerate(d['words']):
   for s in (0,1):
    hf=(w+s)%len(d['held_formats']); hc=(2*w+s)%len(d['held_clues'])
    p=(s+w)%len(d['choices'][word]);o=1-s;j=(s+1)%len(z['donor_clues'][hc])
    fmt=d['held_formats'][hf]; c=d['held_clues'][hc]; donor=int(z['donor_clues'][hc,j])
    ix=w,hf,hc,s,p,o; scores=[]; rms=[]
    def prompt(cl,sense):
     return d['formats'][fmt].format(clue=d['clues'][word][cl][sense],anchor=word)+d['ending'].format(
      first=d['choices'][word][p][o].strip(),second=d['choices'][word][p][1-o].strip())
    for k in range(len(z['cuts'])):
     records=[]
     for g in (0,1):
      vals=[]
      for a in (-1,g,g+2,g+4):
       key=(*ix,k,j,a)
       logits=z['sham_logits'][(*ix,k)] if a==-1 else z['edited_logits'][key]
       vals.append([float(logits[s]),float(logits[1-s]),0 if a==-1 else float(z['actual_norms'][key])])
      records.append(vals)
     scores.append(records)
    for g in (0,1):
     R=[float(z['receiver_rms'][ix])]+[float(z['terminal_rms'][(*ix,j,a)]) for a in (g,g+2,g+4)]
     M=[a-b for a,b,_ in scores[-1][g]];N=[r*v for r,v in zip(R,M)];Q=[1/r for r in R]
     n,b,f,u=N;v,cq,fq,wq=Q
     rms.append([n*(wq-cq-fq+v),(b-n)*(wq-cq),(f-n)*(wq-fq),(u-b-f+n)*wq])
    cases.append(dict(model=m,word=word,format=hf,clue=hc,sense=s,pair=p,order=o,donor=j,
                      prompts=[prompt(c,s),prompt(donor,s),prompt(donor,1-s)],rms=rms,records=scores))
print(json.dumps(cases))
`;
async function main(){
  const cases=JSON.parse(execFileSync(process.env.SEMWEFT_SCIENCE_PYTHON||"python3",["-c",program],{cwd:root,encoding:"utf8"}));
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||undefined});
  const errors=[],network=[];let scores=0,downloads=0;
  try{
    const page=await browser.newPage({offline:true,viewport:{width:1100,height:840}});
    page.on("pageerror",e=>errors.push(e.message));page.on("request",r=>{if(/^https?:/.test(r.url()))network.push(r.url())});
    await page.goto(pathToFileURL(file).href);
    for(const item of cases){
      for(const name of ["model","word","format","clue","sense","pair","order","donor"])await page.selectOption("#"+name,String(item[name]));
      for(const [j,field] of ["receiver","same","opposite"].entries())assert.equal(await page.locator("#"+field).textContent(),item.prompts[j]);
      const rms=await page.locator("#rms tr").evaluateAll(rows=>rows.map(r=>[...r.cells].slice(1).map(td=>+td.textContent)));
      for(const [i,row] of rms.entries())for(const [j,v] of row.entries()){
        const expected=item.rms[i][j];
        assert.ok(Math.abs(v-expected)<=Math.max(1e-11,Math.abs(expected)*0.000051),[v,expected]);
      }
      for(const [k,record] of item.records.entries()){
        await page.selectOption("#cut",String(k));
        const observed=await page.locator("#raw tr").evaluateAll(rows=>rows.map(r=>[...r.cells].slice(2).map(td=>+td.textContent)));
        const expected=record.flat();
        assert.equal(observed.length,expected.length);
        observed.forEach(([a,b,margin,len],j)=>{
          const [x,y,n]=expected[j];
          for(const [u,v] of [[a,x],[b,y],[margin,x-y],[len,n]])assert.ok(Math.abs(u-v)<.000051);
          scores+=2;
        });
      }
      if(item.sense===1){
        const download=page.waitForEvent("download");await page.locator("#save").click();
        const csv=fs.readFileSync(await (await download).path(),"utf8").trimEnd().split("\n").slice(1);
        const expected=item.records.flat(2);assert.equal(csv.length,expected.length);
        for(const [i,row] of csv.entries()){
          const [a,b,m,n]=row.slice(1,-1).split('","').slice(-4).map(Number);
          assert.deepEqual([a,b,n],expected[i]);assert.equal(m,a-b);downloads++;
        }
      }
    }
    const prior=page.url();await page.reload();
    assert.equal(page.url(),prior);assert.ok(prior.includes("word="));
    await page.setViewportSize({width:320,height:750});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);assert.deepEqual(network,[]);
  }finally{await browser.close()}
  console.log(JSON.stringify({cases:cases.length,individual_logits:scores,csv_rows:downloads,rms_terms:cases.length*8,errors,network}));
}
main().catch(e=>{console.error(e);process.exitCode=1});
