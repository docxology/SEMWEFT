"use strict";
const get=id=>document.getElementById(id);
const dataset=JSON.parse(get("dataset").textContent);
const colors=["#216c64","#ba6537","#8c4c77","#466b9b"];
const range=n=>Array.from({length:n},(_,i)=>i);
const origins=dataset.origins.map(s=>s[0].toUpperCase()+s.slice(1));
const code=(f,c)=>origins[f][0]+"/"+origins[c][0];
const states=["Undefined","Full fails","Omission-sensitive","All pass"];
const classes=["undefined","fail","partial","pass"];
const axes=["model","word","cut","width","format","clue","sense","display","order","donor","measure"];
const selected=Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
const sheetViews=new WeakMap();
function read(block,indices){
  if(!sheetViews.has(block))sheetViews.set(block,new DataView(Uint8Array.from(atob(block.bytes),c=>c.charCodeAt(0)).buffer));
  let offset=0;
  if(indices.length!==block.shape.length)throw Error("Invalid measurement rank");
  indices.forEach((index,axis)=>{
    if(!Number.isInteger(index)||index<0||index>=block.shape[axis])throw Error("Invalid measurement index");
    offset=offset*block.shape[axis]+index;
  });
  return block.dtype==="<f4"?sheetViews.get(block).getFloat32(4*offset,true):sheetViews.get(block).getFloat64(8*offset,true);
}
function choose(id, values, labels=values, def=values[0]){
  const options=values.map((v,i)=>new Option(labels[i],String(v)));
  const value=values.find(v=>String(v)===String(selected[id]))??def;
  const el=get(id);el.replaceChildren(...options);el.value=String(value);
  selected[id]=value;return value;
}
const finite=(x,d=3)=>x==null?"Undefined":x.toFixed(d).replace("-","−");
const signed=(x,d=3)=>x==null?"Undefined":(x>0?"+":"")+finite(x,d);
const heading=t=>tag("th",t);
function table(id,header,rows){
  const h=tag("thead"),tr=tag("tr"),body=tag("tbody");
  header.forEach(x=>{const th=heading(x);th.scope="col";tr.append(th);});h.append(tr);
  for(const values of rows){
    const row=tag("tr");
    values.forEach((v,i)=>{const cell=tag(i===0?"th":"td",v);if(!i)cell.scope="row";row.append(cell);});
    body.append(row);
  }
  get(id).replaceChildren(h,body);
}
function csv(name,records){
  const keys=Object.keys(records[0]);
  const quote=v=>'"'+String(v??"").replaceAll('"','""')+'"';
  const content=[keys,...records.map(r=>keys.map(k=>r[k]))].map(r=>r.map(quote).join(",")).join("\r\n");
  const blob=URL.createObjectURL(new Blob([content],{type:"text/csv;charset=utf-8"})),el=tag("a");
  el.href=blob;el.download=name;el.click();setTimeout(()=>URL.revokeObjectURL(blob),1000);
}
function status(row){
  if(row.full==null)return 0;
  if(!row.full)return 1;
  return [...row.drop_family,...row.drop_clue,...row.drop_joint].every(flag=>flag===true)?3:2;
}
function peaks(cell,cut,width){return cell.peaks.cells.find(row=>row.depth===cut&&row.bandwidth===width);}
function groupIndexes(group,id){const ix=[];group.forEach((v,i)=>{if(v===dataset.origins[id])ix.push(i);});return ix;}
function selection(){
  const model=choose("model",Object.keys(dataset.study.models),Object.keys(dataset.study.models).map(k=>dataset.models[k]));
  const word=choose("word",dataset.words),w=dataset.words.indexOf(word);
  const record=dataset.study.models[model].words[word],raw=dataset.raw[model];
  const cut=choose("cut",range(record.cuts),undefined,record.cuts-1);
  const width=choose("width",dataset.study.bandwidths,undefined,dataset.study.primary_bandwidth);
  const fo=Number(selected.fo)===1?1:0,co=Number(selected.co)===1?1:0;
  selected.fo=fo;selected.co=co;
  const measure=choose("measure",["mean_margin","accuracy","calibrated_accuracy","fiber"],["Intended margin (nats)","Strict intended wins (%)","Calibration-centered wins (%)","Terminal donor effect (nats)"]);
  const fids=groupIndexes(dataset.format_origins,fo),cids=groupIndexes(dataset.clue_origins,co);
  const family=choose("format",fids.map(i=>dataset.formats[i]));
  const clue=choose("clue",cids.map(i=>dataset.clues[i]));
  const f=dataset.formats.indexOf(family),c=dataset.clues.indexOf(clue);
  const s=choose("sense",[0,1],dataset.senses[word]),pairs=dataset.choices[word];
  const d=choose("display",range(pairs.length),pairs.map(p=>p.map(t=>t.trim()).join(" / ")));
  const o=choose("order",[0,1],pairs[d].map(t=>t.trim()+" first"));
  const donor=choose("donor",raw.donors[c]),j=raw.donors[c].indexOf(donor);
  const cell=record.cells.find(x=>x.format_origin===fo&&x.clue_origin===co);
  return {measure,model,word,w,record,raw,cut,width,fo,co,fids,cids,f,c,s,d,o,j,donor,pairs,cell};
}
function matrix(v){
  const t=tag("table"),h=tag("thead"),tr=tag("tr"),body=tag("tbody");
  for(const text of ["Format ↓ · Clue →",...origins]){const th=heading(text);th.scope="col";tr.append(th);}h.append(tr);
  for(const f of range(origins.length)){
    const row=tag("tr"),label=heading(origins[f]);label.scope="row";row.append(label);
    for(const c of range(origins.length)){
      const rec=v.record.cells.find(x=>x.format_origin===f&&x.clue_origin===c),pk=peaks(rec,v.cut,v.width),control=tag("button");
      control.type="button";control.id="cell-"+f+"-"+c;control.setAttribute("aria-pressed",String(f===v.fo&&c===v.co));
      control.setAttribute("aria-label",origins[f]+" format, "+origins[c]+" clue. "+states[status(pk)]);
      control.append(tag("strong",states[status(pk)]),
        tag("span",pk.drop_joint.filter(x=>x===true).length+"/"+pk.drop_joint.length+" joint omissions pass"),
        tag("span","Gap "+signed(rec.gap[v.cut],2)+" SD"),
        tag("span","Intended wins "+finite(100*rec.cue.accuracy,1)+"%"));
      control.onclick=()=>{selected.fo=f;selected.co=c;render(control.id);};
      const td=tag("td");td.append(control);row.append(td);
    }body.append(row);
  }
  t.append(h,body);get("matrix").replaceChildren(t);
}
function depthProfiles(v){
  const cuts=range(v.record.cuts),host=get("strips");
  host.replaceChildren();
  for(const cell of v.record.cells){
    const line=tag("div",undefined,"strip"),label=tag("b",code(cell.format_origin,cell.clue_origin)),band=tag("div",undefined,"band");
    band.style.gridTemplateColumns="repeat("+cuts.length+",1fr)";
    for(const cut of cuts){
      const st=status(peaks(cell,cut,v.width)),mark=tag("i",undefined,classes[st]+(cut===v.cut?" selected":""));
      mark.title="Cut "+cut+" · "+states[st];band.append(mark);
    }
    line.setAttribute("aria-label",label.textContent+", selected cut "+v.cut+": "+states[status(peaks(cell,v.cut,v.width))]);
    line.append(label,band);host.append(line);
  }
  const clock=tag("div",undefined,"stripe-axis");clock.append(tag("span","0"),tag("span","Native cut"),tag("span",cuts.at(-1)));host.append(clock);
  chart("Gap","Paired sense separation","Sense-1 minus sense-0 anchor coordinate, oriented and scaled on calibration prompts. Curves use the same chart at a given cut; unresolved orientation leaves a gap.",v.record.cells.map((c,i)=>series(code(c.format_origin,c.clue_origin),c.gap.map((y,x)=>[x,y]),i)),"Native decoder cut","Mean gap (training SD)",{marker:v.cut,ticks:[0,Math.floor(cuts.at(-1)/2),cuts.at(-1)]});
}
const measurements=[
  ["gap","Anchor gap","SD"],["mean_margin","Intact margin","nats"],["accuracy","Strict wins","pp"],
  ["calibrated_accuracy","Centered wins","pp"],["fiber","Terminal fiber","nats"]];
const factors=[["format","Format origin"],["clue","Clue origin"],["interaction","Interaction"]];
function effects(v){
  const rows=measurements.map(([key,label,unit])=>{
    const rec=key==="gap"?v.record.contrasts[key][v.cut]:v.record.contrasts[key],scale=unit==="pp"?100:1;
    return [label+" ("+unit+")",...factors.map(([k])=>{
      if(!rec)return "Undefined";
      const e=rec[k];return signed(e.mean*scale)+" ["+e.range.map(n=>signed(n*scale)).join(", ")+"]";
    })];
  });
  table("effects",["Measure",...factors.map(x=>x[1])],rows);
  get("effect-note").textContent="Each main effect compares "+origins[1]+" minus "+origins[0]+" materials averaged over the other origin. The interaction subtracts the format effect with replication clues from the format effect with dose clues. Brackets span joint slot omissions. Only the anchor gap changes with the selected cut.";
}
function coordinate(v,f,c,s){
  const k=v.cut,cal=v.raw.calibration;
  if(!cal.resolved[v.w][k])return null;
  return (read(v.raw.coords,[v.w,f,c,s,k])-cal.mean[v.w][k])/cal.scale[v.w][k];
}
function detail(v){
  get("selected-cell").textContent=origins[v.fo]+" format × "+origins[v.co]+" clue";
  const pk=peaks(v.cell,v.cut,v.width);
  get("selected-detail").textContent="At cut "+v.cut+" the full peak rule "+(pk.full==null?"is undefined":pk.full?"passes":"fails")+". The final cue has mean intended margin "+signed(v.cell.cue.mean_margin)+" nats. Calibration-centered accuracy is "+finite(100*v.cell.cue.calibrated_accuracy,1)+"%. The mean opposite-minus-same terminal edit changes the intended margin by "+signed(v.cell.fiber.mean_margin)+" nats.";
  const points=[[],[]],rule=dataset.peak_rule,grid=range(rule.grid_nodes).map(i=>-rule.domain_sd+2*rule.domain_sd*i/(rule.grid_nodes-1));
  for(const s of [0,1])for(const f of v.fids)for(const c of v.cids){const x=coordinate(v,f,c,s);if(x!=null)points[s].push(x);}
  const means=points.map(xs=>xs.length?grid.map(x=>xs.reduce((n,z)=>n+Math.exp(-.5*((x-z)/v.width)**2),0)/(xs.length*v.width*Math.sqrt(2*Math.PI))):[]);
  const lines=means.map((ys,s)=>series(dataset.senses[v.word][s],ys.map((y,i)=>[grid[i],y]),s));
  if(means[0].length)lines.push(series("Pooled KDE",means[0].map((y,i)=>[grid[i],.5*(y+means[1][i])]),3));
  chart("Density","Held anchor density","Each distinct pre-choice prefix contributes once. Each sense curve integrates to unit mass over the real line; the pooled KDE gives both senses equal weight. The horizontal range and bandwidth match the registered peak rule.",lines,"PC1 (calibration SD)","Density per training SD");
  const names=v.cell.peaks.family_ids,clues=v.cell.peaks.clue_ids;
  table("omissions",["Format omitted",...clues.map(c=>"Clue "+c)],names.map((name,i)=>[name,...clues.map((_,j)=>{const value=pk.drop_joint[i*clues.length+j];return value==null?"Undefined":value?"Pass":"Fail";})]));
}
function observed(v,f,c,s,d,o,j,k){
  const {w,raw}=v,prefix=[w,f,c,s,d,o],L=t=>read(raw.logits,[...prefix,k,t]),E=(a,t)=>read(raw.edited,[...prefix,j,a,k,t]);
  const bias=read(raw.bias,[w,d,o,k]),sign=s===0?1:-1;
  const l0=L(0),l1=L(1),s0=E(0,0),s1=E(0,1),o0=E(1,0),o1=E(1,1);
  return {model:v.model,word:v.word,format_origin:dataset.format_origins[f],clue_origin:dataset.clue_origins[c],
    format:dataset.formats[f],clue:dataset.clues[c],sense:s,display:d,order:o,score:k,token_0:v.pairs[k][0],token_1:v.pairs[k][1],
    native_cut:v.cut,anchor_pc1:read(raw.coords,[w,f,c,s,v.cut]),anchor_calibration_sd:coordinate(v,f,c,s),
    logit_0:l0,logit_1:l1,intended_margin:sign*(l0-l1),calibration_bias:bias,centered_margin:sign*(l0-l1-bias),
    donor_clue:raw.donors[c][j],same_norm:read(raw.norms,[...prefix,j,0]),opposite_norm:read(raw.norms,[...prefix,j,1]),
    same_0:s0,same_1:s1,opposite_0:o0,opposite_1:o1,opposite_minus_same:sign*((o0-o1)-(s0-s1)),prompt:dataset.prompts[w][f][c][s][d][o]};
}
function vocabRows(v){
  return v.pairs.flatMap((display,d)=>v.pairs.map((score,k)=>{
    const rec=v.cell.cue.display_score[d][k];
    return {model:v.model,word:v.word,format_origin:dataset.origins[v.fo],clue_origin:dataset.origins[v.co],
      display:d,score:k,displayed_tokens:display.map(t=>t.trim()).join(" / "),scored_tokens:score.map(t=>t.trim()).join(" / "),
      intended_margin:rec.mean_margin,strict_wins:rec.correct,n:rec.n,accuracy:rec.accuracy,
      calibrated_accuracy:rec.calibrated_accuracy,terminal_effect:v.cell.fiber.display_score[d][k]};
  }));
}
function vocab(v){
  const rows=vocabRows(v);
  const key={mean_margin:"intended_margin",accuracy:"accuracy",calibrated_accuracy:"calibrated_accuracy",fiber:"terminal_effect"}[v.measure];
  const percent=key.includes("accuracy");
  const lab=v.pairs.map(p=>p.map(x=>x.trim()).join(" / "));
  table("vocab",["Displayed ↓ / Scored →",...lab],lab.map((t,d)=>[t,...v.pairs.map((_,k)=>{
    const x=rows[d*v.pairs.length+k][key];return percent?finite(100*x,1)+"%":signed(x,3);
  })]));
  const cells=get("vocab").tBodies[0].rows;
  for(let d=0;d<cells.length;d++)cells[d].cells[d+1].classList.add("on-display");
  get("vocab-note").textContent=origins[v.fo]+" format × "+origins[v.co]+" clue. Each row holds the printed options fixed while columns change the scored tokens. Bold diagonal cells score the printed pair.";
}
function caseView(v){
  const rows=range(v.pairs.length).map(k=>observed(v,v.f,v.c,v.s,v.d,v.o,v.j,k));
  get("prompt").textContent=rows[0].prompt;
  get("anchor-value").textContent="Anchor coordinate at cut "+v.cut+": "+finite(rows[0].anchor_calibration_sd,5)+" calibration SD.";
  const label=r=>v.pairs[r.score].map(t=>t.trim()).join(" / ")+(r.score===v.d?" (displayed)":"");
  table("logits",["Scored pair","First logit","Second logit","Intended margin","Centered margin"],rows.map(r=>[label(r),finite(r.logit_0,6),finite(r.logit_1,6),signed(r.intended_margin,6),signed(r.centered_margin,6)]));
  get("case-note").textContent="Token columns follow sense order. The calibrated margin subtracts the pair-specific calibration bias before applying the intended sign. Scores are in nats.";
  table("edits",["Scored pair","Same donor margin","Opposite donor margin","Opposite − same"],rows.map(r=>[label(r),signed((v.s?-1:1)*(r.same_0-r.same_1),6),signed((v.s?-1:1)*(r.opposite_0-r.opposite_1),6),signed(r.opposite_minus_same,6)]));
  const donorIndex=dataset.clues.indexOf(v.donor),fmt=dataset.prompts[v.w][v.f][donorIndex];
  get("same-prompt").textContent="Same sense · "+fmt[v.s][v.d][v.o];
  get("opposite-prompt").textContent="Opposite sense · "+fmt[1-v.s][v.d][v.o];
  get("edit-note").textContent="Donor clue "+v.donor+" supplies both directions at the final cut. Realized edit lengths are "+finite(rows[0].same_norm,5)+" (same) and "+finite(rows[0].opposite_norm,5)+" (opposite). The download includes both original logits after each edit.";
}
function profileCSV(v){
  const rows=[];
  for(const cell of v.record.cells)for(const pk of cell.peaks.cells){
    const rec={model:v.model,word:v.word,format_origin:dataset.origins[cell.format_origin],clue_origin:dataset.origins[cell.clue_origin],
      native_cut:pk.depth,bandwidth:pk.bandwidth,full:pk.full,joint_pass:pk.drop_joint.filter(f=>f===true).length,joint_total:pk.drop_joint.length,
      gap_sd:cell.gap[pk.depth],intact_nats:cell.cue.mean_margin,accuracy:cell.cue.accuracy,centered_accuracy:cell.cue.calibrated_accuracy,fiber_nats:cell.fiber.mean_margin};
    cell.peaks.family_ids.forEach((f,i)=>cell.peaks.clue_ids.forEach((c,j)=>{rec["omit_slot_"+i+"_"+j]=pk.drop_joint[i*cell.peaks.clue_ids.length+j];rec["format_slot_"+i]=f;rec["clue_slot_"+j]=c;}));
    for(const [k] of measurements)for(const [term] of factors){
      const e=(k==="gap"?v.record.contrasts.gap[pk.depth]:v.record.contrasts[k])?.[term];
      rec[k+"_"+term]=e?.mean;rec[k+"_"+term+"_lo"]=e?.range[0];rec[k+"_"+term+"_hi"]=e?.range[1];
    }rows.push(rec);
  }return rows;
}
function exportCase(all){
  const v=selection(),rows=[];
  for(const f of all?v.fids:[v.f])for(const c of all?v.cids:[v.c])for(const s of all?[0,1]:[v.s])
    for(const d of all?range(v.pairs.length):[v.d])for(const o of all?[0,1]:[v.o])
      for(const j of all?range(v.raw.donors[c].length):[v.j])for(const k of range(v.pairs.length))rows.push(observed(v,f,c,s,d,o,j,k));
  csv("semweft-crossing-"+v.model+"-"+v.word+"-"+(all?"cell":"case")+".csv",rows);
}
function render(focus){
  const v=selection();
  matrix(v);depthProfiles(v);effects(v);detail(v);vocab(v);caseView(v);
  history.replaceState(null,"","#"+new URLSearchParams(Object.entries(selected)).toString());
  if(focus)get(focus)?.focus({preventScroll:true});
}
axes.forEach(id=>get(id).addEventListener("change",()=>{selected[id]=get(id).value;render(id);}));
get("export-profile").onclick=()=>{const v=selection();csv("semweft-crossing-"+v.model+"-"+v.word+"-profile.csv",profileCSV(v));};
get("export-vocab").onclick=()=>{const v=selection();csv("semweft-crossing-"+v.model+"-"+v.word+"-vocabulary.csv",vocabRows(v));};
get("export-case").onclick=()=>exportCase(false);get("export-cell").onclick=()=>exportCase(true);
for(const [name,sha] of Object.entries(dataset.sources))get("sources").append(tag("li",name+" · "+sha));
let widthBefore=window.innerWidth, resizeTimer;
window.addEventListener("resize",()=>{if(widthBefore!==window.innerWidth){widthBefore=window.innerWidth;clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>render(),100);}});
render();
