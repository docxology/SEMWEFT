"use strict";
const get = id => document.getElementById(id);
const data = JSON.parse(get("dataset").textContent);
let chosen = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
const colors = ["#17665f", "#935072"];
const palette = ["#ecebe4", "#adb6c1", "#e6aa65", "#227568"];
const statusNames = ["Undefined", "Full fails", "Omission-sensitive", "All pass"];
const arms = ["Intact", "Fiber · same", "Fiber · opposite", "Whole state · same", "Whole state · opposite"];
const indices = n => Array.from({length:n}, (_,i)=>i);
const fnum = n => n == null ? "—" : n.toFixed(3).replace("-","−");
const flag = x => x == null ? "Undefined" : x ? "Pass" : "Fail";
const arrays = new WeakMap();
let records = [];
function value(block, idx) {
  if (!arrays.has(block)) arrays.set(block, new DataView(Uint8Array.from(atob(block.bytes), c=>c.charCodeAt(0)).buffer));
  if(idx.length !== block.shape.length) throw Error("Measurement rank differs");
  const flat = idx.reduce((a,x,i)=>{
    if(!Number.isInteger(x)||x<0||x>=block.shape[i]) throw Error("Measurement index differs");
    return a*block.shape[i]+x;
  },0);
  const view=arrays.get(block);
  if(block.dtype==="<f4") return view.getFloat32(flat*4,true);
  if(block.dtype==="<f8") return view.getFloat64(flat*8,true);
  throw Error("Unknown observation precision");
}
function choose(id, values, labels=values, initial=values[0]){
  const el=get(id),current=values.find(v=>String(v)===String(chosen[id]))??initial;
  el.replaceChildren(...values.map((v,i)=>new Option(labels[i],String(v))));
  el.value=String(current);chosen[id]=current;return current;
}
function table(id, headers, rows){
  const head=tag("thead"), row=tag("tr"), body=tag("tbody");
  headers.forEach(text=>{const cell=tag("th",text);cell.scope="col";row.append(cell);});head.append(row);
  rows.forEach(items=>{const line=tag("tr");items.forEach((item,i)=>{
    const cell=tag(i?"td":"th",String(item));if(!i)cell.scope="row";line.append(cell);
  });body.append(line);});get(id).replaceChildren(head,body);
}
function peakClass(row){
  if(row.full==null)return 0;
  if(!row.full)return 1;
  return [...row.drop_family,...row.drop_clue,...row.drop_joint].every(x=>x===true)?3:2;
}
function renderPeaks(peaks){
  const widths=[...new Set(peaks.cells.map(p=>p.bandwidth))].sort((a,b)=>a-b);
  const depths=[...new Set(peaks.cells.map(p=>p.depth))].sort((a,b)=>a-b);
  const width=choose("width",widths,widths,data.study.primary_bandwidth??widths[0]);
  const depth=choose("depth",depths,depths,depths.at(-1));
  const w=540,sx=49,sy=8,cw=(w-sx-8)/depths.length,rh=25,end=sy+rh*widths.length;
  const svg=svgNode("svg",{role:"img",viewBox:[0,0,w,end+27].join(" "),"aria-label":"Anchor peak decisions by bandwidth and native cut"});
  svg.append(svgNode("title",{},"Anchor peak survival on held contexts"),svgNode("desc",{},"Use the bandwidth and native cut menus for keyboard access to each cell."));
  widths.forEach((bw,i)=>svg.append(svgNode("text",{x:sx-6,y:sy+rh*(i+.65),"text-anchor":"end",class:"axis"},bw)));
  [0, Math.floor(depths.length/2),depths.length-1].forEach(j=>svg.append(svgNode("text",{x:sx+(j+.5)*cw,y:end+18,"text-anchor":"middle",class:"axis"},depths[j])));
  const row = peaks.cells.find(p=>p.bandwidth===width&&p.depth===depth);
  let selectedCell;
  for(const p of peaks.cells){
    const index=peakClass(p);
    const rect=svgNode("rect",{x:sx+cw*depths.indexOf(p.depth),y:sy+rh*widths.indexOf(p.bandwidth),
      height:rh-1,width:cw-.6,fill:palette[index],"data-cut":p.depth,"data-width":p.bandwidth,"data-status":index});
    rect.append(svgNode("title",{},"Cut "+p.depth+" · "+p.bandwidth+" SD · "+statusNames[index]));
    rect.onclick=()=>{chosen.depth=p.depth;chosen.width=p.bandwidth;render();};
    if(p===row){rect.setAttribute("stroke","#182f31");rect.setAttribute("stroke-width","2.6");selectedCell=rect;}
    svg.append(rect);
  }
  if(selectedCell)svg.append(selectedCell);
  get("peak-map").replaceChildren(svg);
  const tests = [
    ...peaks.family_ids.map((f,i)=>["Format",f,row.drop_family[i]]),
    ...peaks.clue_ids.map((c,i)=>["Clue",c,row.drop_clue[i]]),
    ...peaks.family_ids.flatMap((f,i)=>peaks.clue_ids.map((c,j)=>["Joint",f+" / "+c,row.drop_joint[i*peaks.clue_ids.length+j]]))];
  table("omissions",["Removed","Identity","Decision"],tests.map(([type,id,x])=>[type,id,flag(x)]));
  const joint=row.drop_joint, defined=joint.filter(x=>x!=null);
  get("peak-summary").textContent="Full panel: "+flag(row.full)+". Joint omissions: "+defined.filter(Boolean).length+" passing, "+(defined.length-defined.filter(Boolean).length)+" failing, "+(joint.length-defined.length)+" undefined.";
}
function render(){
  const model=choose("model",Object.keys(data.study.models),Object.keys(data.study.models).map(m=>data.models[m]));
  const word=choose("word",data.words), wi=data.words.indexOf(word);
  const info=data.study.models[model].words[word], panels=info.panels, raw=data.raw[model];
  const cuts=panels.map(p=>p.cut);
  const cut=choose("cut",cuts,cuts,cuts.at(-1)),cutIndex=cuts.indexOf(cut);
  const types=["fiber","donor"], names=["Fiber","Whole state"];
  renderPeaks(info.peaks);
  const pairs=data.choices[word], labels=pairs.map(pair=>pair.map(v=>v.trim()).join(" / "));
  const vocabulary=choose("vocabulary",[-1,...indices(pairs.length)],["All pairs",...labels]);
  chart("A","Panel mean by intervention cut","Points are opposite-minus-same intended margins over matched receivers and donor clues. Lines join the tested cuts within each intervention.",
    types.map((k,i)=>series(names[i],panels.map(p=>[p.cut,vocabulary<0?p[k].mean:p[k].by_pair[vocabulary]]),i)), "Native intervention cut","Margin change (nats)",{ticks:cuts,marker:cut});
  table("cuts",["Cut","Edit","All pairs (nats)",...labels,"All-pair omission range","All-pair winner disagreements"],panels.flatMap(p=>types.map((k,i)=>
    [p.cut,names[i],fnum(p[k].mean),...p[k].by_pair.map(fnum),p[k].joint_range.map(fnum).join(" to "),p[k].disagree+" / "+p[k].n])));
  const fi=choose("format",data.formats),f=data.formats.indexOf(fi);
  const clue=choose("clue",data.clues),c=data.clues.indexOf(clue);
  const s=choose("sense",[0,1],data.senses[word]);
  const p=choose("pair",indices(pairs.length),labels);
  const pair=pairs[p].map(v=>v.trim()),o=choose("order",[0,1],pair.map((v,i)=>v+" then "+pair[1-i]));
  const donor=choose("donor",raw.donors[c]),j=raw.donors[c].indexOf(donor), dc=data.clues.indexOf(donor);
  const promptAt=(cl,sen)=>data.prompts[word][((((f*data.clues.length+cl)*2+sen)*pairs.length+p)*2+o)];
  get("recipient").textContent=promptAt(c,s);get("same").textContent=promptAt(dc,s);get("opposite").textContent=promptAt(dc,1-s);
  const base=[wi,f,c,s,p,o];
  records=cuts.flatMap((native,ci)=>arms.map((arm,a)=>{
    const coords=a===0?base:[...base,ci,j,a-1],block=a===0?raw.intact:raw.edited;
    const first=value(block,[...coords,0]),second=value(block,[...coords,1]);
    return {model,word,format:fi,recipient_clue:clue,donor_clue:donor,sense:data.senses[word][s],pair:p,order:o,
      cut:native,arm,token_a:pair[0],token_b:pair[1],logit_a:first,logit_b:second,
      intended_margin:(first-second)*(1-2*s),displacement_norm:a===0?0:value(raw.norm,coords)};
  }));
  const lines=types.map((_,i)=>series(names[i],cuts.map((depth,ci)=>{
    const same=records[ci*arms.length+1+2*i],opposite=records[ci*arms.length+2+2*i];
    return [depth,opposite.intended_margin-same.intended_margin];
  }),i));
  chart("B","Selected donor effect across cuts","Both arms use the selected donor clue. A positive value means that the opposite donor increased the intended margin relative to the same-sense donor.",
    lines,"Native intervention cut","Margin change (nats)",{ticks:cuts,marker:cut});
  const chartInfo=raw.chart, depths=indices(raw.coords.shape.at(-1));
  const paths=[0,1].map(sense=>series(data.senses[word][sense], depths.map(depth=>{
    if(!chartInfo.resolved[wi][depth] || chartInfo.direction[wi][depth]===0) return [depth,null];
    const x=value(raw.coords,[wi,f,c,sense,depth]);
    return [depth,(x-chartInfo.mean[wi][depth])/chartInfo.scale[wi][depth]*chartInfo.direction[wi][depth]];
  }),sense));
  chart("C","Paired lexical trajectories","Format "+fi+", clue "+clue+". Both senses share the selected format and clue slot. Each cut uses its own calibration mean, scale and orientation. Unresolved cuts appear as gaps.",
    paths,"Native anchor cut","Oriented coordinate (SD)",{ticks:[0,Math.floor(depths.length/2),depths.at(-1)],marker:chosen.depth});
  get("coord-readout").textContent="At native cut "+chosen.depth+" · "+paths.map(l=>l.label+": "+fnum(l.points[chosen.depth][1])+" SD").join(" · ");
  const selected=records.slice(cutIndex*arms.length,(cutIndex+1)*arms.length);
  table("arms",["State",pair[0],pair[1],"Intended margin","Edit norm"],selected.map(x=>[x.arm,fnum(x.logit_a),fnum(x.logit_b),fnum(x.intended_margin),fnum(x.displacement_norm)]));
  get("arm-note").textContent="The token columns show raw logits. Their intended-minus-alternative difference is in nats. Edit norm is the displacement length in native residual units. The intended token here is “"+pair[s]+"”.";
  history.replaceState(null,"","#"+new URLSearchParams(chosen).toString());
}
get("sources").replaceChildren(...Object.entries(data.sha256).map(([path,sha])=>{const p=tag("p",path+" · ");p.append(tag("code",sha));return p;}));
get("csv").onclick=()=>{
  const headers=Object.keys(records[0]),quote=x=>'"'+String(x).replaceAll('"','""')+'"';
  const csv=[headers,...records.map(r=>headers.map(k=>r[k]))].map(row=>row.map(quote).join(",")).join("\r\n");
  const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
  const a=tag("a");a.href=url;a.download="context-"+chosen.model+"-"+chosen.word+"-case.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
document.querySelectorAll("select").forEach(el=>el.addEventListener("change",()=>{chosen[el.id]=el.value;render();}));
window.addEventListener("hashchange",()=>{chosen=Object.fromEntries(new URLSearchParams(location.hash.slice(1)));render();});
let pending;
window.addEventListener("resize",()=>{clearTimeout(pending);pending=setTimeout(render,80);});
render();
