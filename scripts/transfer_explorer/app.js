"use strict";
const D = JSON.parse(document.getElementById("dataset").textContent);
const get = id => document.getElementById(id);
const colors = ["#146960","#824867","#a46619","#3f6795","#555c61","#983e45"];
const models = {qwen:"Qwen3-0.6B",smol:"SmolLM2-135M"};
const edits = {fiber:"Fiber clamp",chart:"Chart clamp",random:"Norm control",sham:"Sham"};
const donors = {sham:"Sham",opposite_fiber:"Opposite-sense fiber",same_sense_fiber:"Same-sense fiber",
 opposite_chart:"Opposite-sense chart",opposite_full:"Whole-state swap",mean_fiber:"Mean-fiber clamp"};
const dep = ["Embedding","Block 1","Block 2"];
const state = {view:"peaks",pair:D.peaks.contrasts[0],width:D.peaks.primary_bandwidth,model:"smol",
 depth:D.causal.smol.blocks,arm:"fiber",selection:"all",training:"field",donor:"opposite_fiber",
 step:Math.max(...D.seeds.design.checkpoints)};
const tableModes = {peaks:"decisions",edits:"depth",training:"checkpoint"};
let csv = [];
function tag(name, text, className) {
 const n = document.createElement(name);
 if (text !== undefined) n.textContent = text;
 if (className) n.className = className;
 return n;
}
function svgNode(kind, attrs, text) {
 const n=document.createElementNS("http://www.w3.org/2000/svg", kind);
 Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));
 if(text!==undefined)n.textContent=text;
 return n;
}
function select(label,key,items,numeric=false) {
 const l=tag("label",label), n=tag("select"); n.id="sel-"+key;
 for(const [value,display] of items){const opt=tag("option",display);opt.value=value;n.append(opt);}
 n.value=String(state[key]);
 n.addEventListener("change",()=>{state[key]=numeric?Number(n.value):n.value;
  if(key==="model") state.depth=D.causal[state.model].blocks;
  render(key);
 }); l.append(n);get("controls").append(l);
}
const opts = values => values.map(v=>[v,String(v)]);
function fmt(value,places=3){
 if(value==null)return "—";
 const rounded=Number(value).toFixed(places);
 return Number(rounded)===0?(0).toFixed(places):rounded;
}
function metrics(items) {
 const summary=get("summary");summary.replaceChildren();
 for(const [value,label] of items){const c=tag("div",undefined,"stat");c.append(tag("strong",value),tag("span",label));summary.append(c);}
}
function tableOptions(items){
 const n=get("tableKind");n.replaceChildren();
 for(const [value,label] of items){const opt=tag("option",label);opt.value=value;n.append(opt);}
 n.value=tableModes[state.view];
 return n.value;
}
function table(title,headers,rows,exportHeaders=headers,exportRows=rows){
 get("tableTitle").textContent=title;csv=[exportHeaders,...exportRows];
 const t=tag("table"),head=tag("thead"),hr=tag("tr"),body=tag("tbody");
 for(const h of headers){const cell=tag("th",h);cell.scope="col";hr.append(cell);}head.append(hr);t.append(head);
 rows.forEach(r=>{const tr=tag("tr");r.forEach((v,i)=>{const cell=tag(i===0?"th":"td",String(v));if(i===0)cell.scope="row";tr.append(cell);});body.append(tr);});t.append(body);get("table").replaceChildren(t);
}
function series(label, points, i){return {label,points,color:colors[i%colors.length],dash:["","6 3","2 3","7 2 2 2"][i%4]};}
function chart(id,title,caption,lines,xlab,ylab,options={}){
 get("title"+id).textContent=title;get("caption"+id).textContent=caption;
 const host=get("plot"+id);host.replaceChildren();const pts=lines.flatMap(l=>l.points).filter(([x,y])=>Number.isFinite(x)&&Number.isFinite(y));
 if(!pts.length){host.append(tag("p","This cut has no resolved training axis.","empty"));return;}
 const w=Math.max(250,Math.min(665,host.clientWidth)),h=Math.max(190,Math.min(275,Math.round(.56*w)));
 const left=62,right=13,top=12,bottom=46;
 const xx=pts.map(p=>p[0]),yy=pts.map(p=>p[1]);let xmin=Math.min(...xx),xmax=Math.max(...xx);
 let ymin=options.min??Math.min(0,...yy),ymax=options.max??Math.max(0,...yy);
 if(ymax-ymin<1e-10){ymax=ymin+1;}
 if(xmax===xmin){xmax=xmin+1;}
 const fx=x=>left+(x-xmin)/(xmax-xmin)*(w-left-right),fy=y=>h-bottom-(y-ymin)/(ymax-ymin)*(h-top-bottom);
 const svg=svgNode("svg",{viewBox:"0 0 "+w+" "+h,role:"img","aria-label":title});
 svg.append(svgNode("title",{},title),svgNode("desc",{},caption));
 for(let j=0;j<5;j++){const y=ymin+(ymax-ymin)*j/4;svg.append(svgNode("line",{x1:left,x2:w-right,y1:fy(y),y2:fy(y),class:"guide"}),svgNode("text",{x:left-6,y:fy(y)+4,"text-anchor":"end",class:"axis"},Math.abs(y)<.001&&y!==0?y.toExponential(1):Number(y.toPrecision(3))));}
 const xt=options.ticks??Array.from({length:5},(_,i)=>xmin+(xmax-xmin)*i/4);
 xt.forEach((x,i)=>svg.append(svgNode("text",{x:fx(x),y:h-bottom+17,"text-anchor":i===0?"start":(i===xt.length-1?"end":"middle"),class:"axis"},options.tickLabels?.[i]??Number(x.toPrecision(3)))));
 if(options.marker!=null)svg.append(svgNode("line",{x1:fx(options.marker),x2:fx(options.marker),y1:top,y2:h-bottom,stroke:"#8a9994","stroke-dasharray":"2 3"}));
 svg.append(svgNode("text",{x:(w+left-right)/2,y:h-4,"text-anchor":"middle",class:"axislabel"},xlab),svgNode("text",{transform:"translate(14,"+(h-bottom+top)/2+") rotate(-90)","text-anchor":"middle",class:"axislabel"},ylab));
 const key=tag("div",undefined,"key");
 lines.forEach(l=>{
   let d="",cont=false;
   for(const [x,y] of l.points){if(y==null||!Number.isFinite(y)){cont=false;continue;} d+=(cont?" L":" M")+fx(x)+" "+fy(y);cont=true;}
   svg.append(svgNode("path",{d,stroke:l.color,"stroke-width":2.3,"stroke-dasharray":l.dash,fill:"none"}));
   if(l.points.length<=10) l.points.filter(p=>Number.isFinite(p[1])).forEach(([x,y])=>svg.append(svgNode("circle",{cx:fx(x),cy:fy(y),r:2.8,fill:l.color})));
   const label=tag("span"),sw=tag("i");sw.style.borderTop="3px "+(l.dash?"dashed":"solid")+" "+l.color;label.append(sw,document.createTextNode(l.label));key.append(label);
 });host.append(svg,key);
}
function peakView(){
 const data=D.peaks, row=data.endpoints.find(r=>r.contrast===state.pair);
 select("Anchor word","pair",opts(data.contrasts));select("Bandwidth (training SD)","width",opts(data.bandwidths),true);
 const curves=data.curves.filter(r=>r.contrast===state.pair&&r.bandwidth===state.width);
 const cells=data.cells.filter(r=>r.contrast===state.pair&&r.bandwidth===state.width);
 const finals=Object.keys(models).map(m=>cells.filter(r=>r.model===m).sort((a,b)=>b.depth-a.depth)[0]);
 const passing = finals.filter(c=>c.robust).map(c=>models[c.model]);
 metrics([[passing.length===2?"Both models":(passing[0]??"Neither model"),"Survive all family deletions at this width"],
  [fmt(100*row.bootstrap.both/row.bootstrap.total,1)+"%","Joint bootstrap stability at the registered width"],
  [row.label_swap.both+" / "+row.label_swap.total,"Joint passes after sense relabeling at registered width"]]);
 const lines=curves.map((r,i)=>{const c=finals.find(v=>v.model===r.model),sign=c.sense_medians[1]>=c.sense_medians[0]?1:-1;
  return series(models[r.model],r.grid.map((x,j)=>[x*sign,r.density[j]]).sort((a,b)=>a[0]-b[0]),Object.keys(models).indexOf(r.model));});
 chart("A","Terminal anchor densities","Each training PC1 is scaled in its own units. The overlay orients the two held-out medians in the same order.",lines,"Anchor PC1 (training SD)","Density per SD");
 chart("B","Stability through depth","Each point gives the fraction of single-family deletions with two sense-matched peaks. The embedding can have no resolved axis. Normalized depths give relative position in each model.",Object.keys(models).map((m,i)=>series(models[m],cells.filter(c=>c.model===m).sort((a,b)=>a.depth-b.depth).map(c=>[c.depth/D.causal[m].blocks,c.eligible?Object.values(c.deletion_by_family).filter(Boolean).length/Object.keys(c.deletion_by_family).length:null]),i)),"Fraction of blocks completed","Deletion pass fraction",{min:0,max:1});
 const rows=Object.keys(models).flatMap(m=>cells.filter(c=>c.model===m).sort((a,b)=>a.depth-b.depth).map(c=>[models[m],c.depth,c.eligible?c.modes.map(v=>fmt(v,2)).join(", "):"Unresolved",c.eligible?(c.associated?"Yes":"No"):"—",c.eligible?Object.entries(c.deletion_by_family).filter(e=>!e[1]).map(e=>e[0]).join(", ")||"None":"—"]));
 const mode=tableOptions([["decisions","Peak decisions by cut"],["densities","Terminal density curves"]]);
 if(mode==="decisions"){
   table("Peak locations and family deletions",["Model","Cut","Peak coordinates (SD)","Sense match","Failed deletions"],rows,
    ["model","contrast","bandwidth_sd","depth","eligible","associated","modes_native_sd","failed_family_deletions"],
    cells.map(c=>[c.model,state.pair,state.width,c.depth,c.eligible,c.associated??"",c.modes.join(" "),Object.keys(c.deletion_by_family).filter(f=>!c.deletion_by_family[f]).join(" ")]));
 } else {
   const gridRows=curves.flatMap(c=>{const fc=finals.find(r=>r.model===c.model),sign=fc.sense_medians[1]>=fc.sense_medians[0]?1:-1;
     return c.grid.map((v,i)=>[c.model,state.pair,state.width,v,v*sign,c.density[i]]);});
   table("Terminal anchor density samples",["Model","Native PC1 (SD)","Oriented PC1 (SD)","Density per SD"],
    gridRows.map(r=>[models[r[0]],fmt(r[3],3),fmt(r[4],3),fmt(r[5],5)]),
    ["model","contrast","bandwidth_sd","native_pc1_sd","oriented_pc1_sd","density_per_sd"],gridRows);
 }
 get("method").textContent="The two decoders saw the same authored text. Peak coordinates use separate training-only anchor charts. The registered width is "+data.primary_bandwidth+" training SD. Bootstrap and label-swap results keep whole families paired across models.";
}
function causalView(){
 select("Decoder","model",Object.entries(models));select("Contrast","selection",[["all","All six contrasts"],...opts(D.peaks.contrasts)]);
 select("Residual edit","arm",Object.entries(edits));select("Inspection cut","depth",opts(Array.from({length:D.causal[state.model].blocks+1},(_,i)=>i)),true);
 const model=D.causal[state.model],rows=(state.selection==="all"?model.pooled:model.rows.filter(r=>r.contrast===state.selection));
 const cuts=rows.filter(r=>r.arm===state.arm).sort((a,b)=>a.depth-b.depth),selected=cuts.find(r=>r.depth===state.depth);
 const interval=selected.family_interval?.map(v=>fmt(v)).join("–");
 metrics([[fmt(selected.mean_abs_delta),"Mean absolute final pair shift (nats)"+(interval?" · 95% family interval "+interval:"")],[selected.flip_count+" / "+selected.n,"Changed pair preferences at selected cut"],
   [fmt(selected.mean_aligned_delta),"Change in intended token margin (nats)"]]);
 chart("A","Edit the cue, propagate to the vocabulary head","Each curve uses a fresh intervention at one cut of the intact prompt. The dotted guide marks the inspected cut.",Object.entries(edits).map(([arm,label],i)=>series(label,rows.filter(r=>r.arm===arm).sort((a,b)=>a.depth-b.depth).map(r=>[r.depth,r.mean_abs_delta]),i)),"Completed decoder blocks","Absolute shift (nats)",{marker:state.depth,ticks:Array.from({length:5},(_,i)=>Math.round(i*model.blocks/4))});
 const families=Object.keys(selected.family_abs_delta).sort();
 chart("B","Sensitivity by prompt family","Each line holds an entire evaluation family fixed for the selected edit and contrast.",families.map((family,i)=>series(family,cuts.map(r=>[r.depth,r.family_abs_delta[family]]),i)),"Completed decoder blocks","Absolute shift (nats)",{marker:state.depth,ticks:Array.from({length:5},(_,i)=>Math.round(i*model.blocks/4))});
 const mode=tableOptions([["depth","Cut profile"],["families","Families at selected cut"]]);
 if(mode==="depth"){
   table("Edited versus intact final head",["Cut","Mean |shift| (nats)","Signed intended shift","Reversals / prompts","Edited pair accuracy"],
    cuts.map(r=>[r.depth,fmt(r.mean_abs_delta,5),fmt(r.mean_aligned_delta,5),r.flip_count+" / "+r.n,fmt(r.accuracy*100,1)+"%"]),
    ["model","contrast","arm","depth","mean_abs_delta","mean_aligned_delta","flips","n","edited_accuracy","baseline_accuracy","family_lower","family_upper"],
    cuts.map(r=>[state.model,state.selection,r.arm,r.depth,r.mean_abs_delta,r.mean_aligned_delta,r.flip_count,r.n,r.accuracy,r.baseline_accuracy,...(r.family_interval??["",""])]));
 } else {
   table("Mean absolute shift at cut "+state.depth,["Held-out family","Mean |shift| (nats)"],families.map(f=>[f,fmt(selected.family_abs_delta[f],5)]),
    ["model","contrast","arm","depth","family","mean_abs_delta"],families.map(f=>[state.model,state.selection,state.arm,state.depth,f,selected.family_abs_delta[f]]));
 }
 const areas=D.areas.model_summaries[state.model];get("method").textContent="Only the final cue row is edited. The sham preserves that row. The norm control matches the magnitude of the removed fiber and uses an orthogonal seeded direction. Across all six contrasts, the family-averaged depth integral for this arm is "+fmt(areas.mean_areas[state.arm])+" nats. Each model has its own raw cue PCA frame.";
}
function trainingView(){
 const src=D.seeds,design=src.design;
 select("Training objective","training",opts(design.arms));select("Cue edit","donor",Object.entries(donors));
 select("Saved update","step",opts(design.checkpoints),true);
 const all=src.summaries.filter(r=>r.arm===state.training&&r.edit===state.donor);
 const cuts=all.filter(r=>r.step===state.step).sort((a,b)=>a.depth-b.depth), last=cuts.at(-1);
 metrics([[fmt(last.mean_abs_delta),"Final-block absolute pair shift (nats)"],[fmt(100*last.flip_rate,2)+"%","Final-block pair reversals"],
  [fmt(100*last.winner_change_rate,2)+"%","Final-block vocabulary winners changed"]]);
 chart("A","Logit effects across training","One series per residual cut. Saved updates are spaced categorically. The guide marks the selected checkpoint.",dep.map((name,i)=>series(name,design.checkpoints.map((s,j)=>[j,all.find(r=>r.step===s&&r.depth===i).mean_abs_delta]),i)),"Saved optimizer update","Absolute shift (nats)",{ticks:design.checkpoints.map((_,i)=>i),tickLabels:design.checkpoints,marker:design.checkpoints.indexOf(state.step)});
 const editIndex=design.edits.indexOf(state.donor);
 const individuals=design.seeds.map(seed=>({seed,values:src.individual[[state.training,state.step,seed].join("/")].map(a=>a[editIndex])}));
 chart("B","Response of each trained decoder","Each line follows one fresh seed at the selected checkpoint, training objective and cue edit.",
  individuals.map((r,i)=>series(String(r.seed),r.values.map((v,d)=>[d,v]),i)),"Edited residual cut","Absolute shift (nats)",{ticks:[0,1,2],tickLabels:dep});
 const mode=tableOptions([["checkpoint","Checkpoint means"],["seeds","Individual seeds"],["primary","Registered donor contrast"]]);
 if(mode==="checkpoint"){
   table("Selected checkpoint and objective",["Edited cut","Signed intended shift","Absolute shift","Pair reversals","Vocabulary winners changed"],
    cuts.map(r=>[dep[r.depth],fmt(r.mean_delta,4),fmt(r.mean_abs_delta,4),fmt(100*r.flip_rate,2)+"%",fmt(100*r.winner_change_rate,2)+"%"]),
    ["objective","step","edit","cut","mean_delta","mean_abs_delta","flip_rate","winner_change_rate","centered_vocab_rms"],
    cuts.map(r=>[r.arm,r.step,r.edit,r.depth,r.mean_delta,r.mean_abs_delta,r.flip_rate,r.winner_change_rate,r.centered_vocab_rms]));
 } else if(mode==="seeds"){
   table("Absolute shift for each seed (nats)",["Seed",...dep],individuals.map(r=>[r.seed,...r.values.map(v=>fmt(v,5))]),
    ["objective","step","edit","seed","embedding","block_1","block_2"],individuals.map(r=>[state.training,state.step,state.donor,r.seed,...r.values]));
 } else {
   table("Registered field-trained endpoint: opposite minus same-sense fiber",["Cut","Intended shift (nats)","Paired 95% interval","Holm-adjusted p"],
    src.primary.map(r=>[dep[r.depth],fmt(r.mean,4),r.bootstrap_95.map(v=>fmt(v,4)).join(" to "),fmt(r.holm_p,4)]),
    ["objective","step","edit_contrast","cut","mean","ci_lower","ci_upper","holm_p","sign_extreme","sign_assignments"],
    src.primary.map(r=>["field",Math.max(...design.checkpoints),"opposite_fiber - same_sense_fiber",r.depth,r.mean,...r.bootstrap_95,r.holm_p,r.sign_flip.extreme,r.sign_flip.assignments]));
 }
 get("method").textContent="The training cohort is separate from the two pretrained models. Each matched donor comes from the same evaluation family. Heatmap axes are the trained decoder's two native chart coordinates. Training-seed statistics pair arms by initialization and minibatch schedule.";
}
function render(focus){
 get("controls").replaceChildren();document.querySelectorAll(".tabs button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.view===state.view)));
 ({peaks:peakView,edits:causalView,training:trainingView})[state.view]();
 if(focus)get("sel-"+focus)?.focus({preventScroll:true});
}
document.querySelectorAll(".tabs button").forEach(b=>b.addEventListener("click",()=>{state.view=b.dataset.view;render();}));
get("tableKind").addEventListener("change",()=>{tableModes[state.view]=get("tableKind").value;render();get("tableKind").focus({preventScroll:true});});
let resizeTimer,windowWidth=window.innerWidth;
window.addEventListener("resize",()=>{if(window.innerWidth===windowWidth)return;windowWidth=window.innerWidth;
 clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>render(),80);});
get("download").addEventListener("click",()=>{const body=csv.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(",")).join("\r\n");const url=URL.createObjectURL(new Blob([body],{type:"text/csv;charset=utf-8"}));const a=tag("a");a.href=url;a.download="semweft-"+state.view+"-"+tableModes[state.view]+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
Object.entries(D.sources).forEach(([file,sha])=>{const p=tag("p");p.append(tag("code",file+" · SHA-256 "+sha));get("sources").append(p);});
render();
