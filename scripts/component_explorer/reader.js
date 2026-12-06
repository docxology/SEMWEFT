"use strict";
const data=JSON.parse(document.getElementById("payload").textContent);
const byId=id=>document.getElementById(id);
const setOptions=(id,items,previous=byId(id).value)=>{
  byId(id).replaceChildren(...items.map(([k,label])=>new Option(label,k)));
  if(items.some(([k])=>String(k)===previous))byId(id).value=previous;
};
const numbered=items=>items.map((text,i)=>[i,text]);
const index=id=>Number(byId(id).value);
const read=(arr,indices)=>{
  if(indices.length!==arr.shape.length)throw new Error("Array rank mismatch");
  const at=indices.reduce((i,k,j)=>{if(k<0||k>=arr.shape[j])throw new RangeError("Array index");return i*arr.shape[j]+k},0);
  return arr.values[at];
};
for(const model of Object.values(data.arrays)){
  for(const obj of Object.values(model)){
    if(!obj.bytes)continue;
    const bytes=Uint8Array.from(atob(obj.bytes),c=>c.charCodeAt(0));
    obj.values=obj.dtype==="<f4"?new Float32Array(bytes.buffer):new Float64Array(bytes.buffer);
    delete obj.bytes;
  }
}
setOptions("model",Object.entries(data.models));setOptions("word",data.words.map(w=>[w,w]));
setOptions("format",numbered(data.formats));setOptions("clue",numbered(data.clues.map(x=>"Clue "+x)));
setOptions("order",numbered(["As listed","Reversed"]));
const corners=["Receiver","Chart","Fiber","Joint"],arms=["Same","Opposite"];
function config(){
  const model=byId("model").value, word=byId("word").value;
  const choices=data.choices[word], cuts=data.study[model].cuts, arr=data.arrays[model];
  setOptions("pair",numbered(choices.map(p=>p.map(t=>t.trim()).join(" / "))));
  setOptions("sense",numbered(data.senses[word]));
  setOptions("cut",numbered(cuts.map(String)),byId("cut").value||String(cuts.length-1));
  setOptions("donor",numbered(arr.donors[index("clue")].map(id=>"Clue "+id)));
  const axes=[data.words.indexOf(word),index("format"),index("clue"),index("sense"),index("pair"),index("order")];
  return {model,word,arr,cuts,choices,axes,donor:index("donor"),layer:index("cut")};
}
function observations(c,k,j){
  const {arr,axes,donor}=c,s=axes[3];
  return corners.map((name,i)=>{
    const ix=i?[...axes,k,donor,2*(i-1)+j]:[...axes,k];
    const measurement=i?arr.edited_logits:arr.sham_logits;
    const target=read(measurement,[...ix,s]),other=read(measurement,[...ix,1-s]);
    return {name,target,other,margin:target-other,norm:i?read(arr.actual_norms,ix):0};
  });
}
const round=x=>x.toFixed(4),delta=a=>a[3].margin-a[1].margin-a[2].margin+a[0].margin;
function addRow(id,fields){
  const tr=document.createElement("tr");
  for(const t of fields){const td=document.createElement("td");td.textContent=t;tr.append(td)}
  byId(id).append(tr);
}
function titlePrompt(c,clue,sense){
  const [,f,, ,p,o]=c.axes;
  const ix=((((f*data.clues.length+clue)*2+sense)*c.choices.length+p)*2+o);
  return data.prompts[c.word][ix];
}
function draw(c,series){
  const ns="http://www.w3.org/2000/svg",svg=document.createElementNS(ns,"svg");
  svg.setAttribute("viewBox","0 0 480 225");svg.setAttribute("role","img");svg.setAttribute("aria-label","Four measured final margins for each donor arm, in nats");
  function el(tag,attrs,label){const p=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))p.setAttribute(k,v);if(label)p.textContent=label;svg.append(p)}
  const vals=series.flat().map(v=>v.margin),lo=Math.floor(Math.min(0,...vals)),hi=Math.max(lo+1,Math.ceil(Math.max(0,...vals)));
  const x=i=>70+i*120,y=a=>171-(a-lo)/(hi-lo)*140;
  for(const v of [...new Set([lo,0,hi])]){
    el("line",{x1:49,x2:455,y1:y(v),y2:y(v),stroke:v===0?"#7a8982":"#dedfd5"});
    el("text",{x:42,y:y(v)+4,"font-size":12,"text-anchor":"end"},String(v));
  }
  corners.forEach((v,i)=>el("text",{x:x(i),y:207,"font-size":13,"text-anchor":"middle"},v));
  series.forEach((points,arm)=>{const color=arm?"#af4e2b":"#06756d";
    points.forEach((p,i)=>{const px=x(i)+(arm?3:-3),py=y(p.margin);
      if(arm)el("polygon",{points:[px+","+(py-6),(px-6)+","+(py+5),(px+6)+","+(py+5)].join(" "),fill:color});
      else el("circle",{cx:px,cy:py,r:4.3,fill:color});
    });
  });
  byId("drawing").replaceChildren(svg);
}
const controlIds=["model","word","format","clue","sense","pair","order","donor","cut"];
function restoreFragment(){
  const query=new URLSearchParams(location.hash.slice(1));
  for(const id of controlIds){
    config();
    const value=query.get(id);
    if(value!==null && [...byId(id).options].some(o=>o.value===value))byId(id).value=value;
  }
}
function refresh(){
  const c=config(),[,,clue,s,p]=c.axes;
  const query=new URLSearchParams(controlIds.map(id=>[id,byId(id).value]));
  history.replaceState(null,"","#"+query.toString());
  const donorClue=data.clues.indexOf(c.arr.donors[clue][c.donor]);
  if(donorClue<0)throw new Error("Unknown held donor");
  byId("receiver").textContent=titlePrompt(c,clue,s);byId("same").textContent=titlePrompt(c,donorClue,s);byId("opposite").textContent=titlePrompt(c,donorClue,1-s);
  const series=arms.map((_,i)=>observations(c,c.layer,i));draw(c,series);
  byId("labels").textContent="Intended token “"+c.choices[p][s].trim()+"”; alternative “"+c.choices[p][1-s].trim()+"”. Edit lengths are Euclidean distances in residual-state units.";
  for(const id of ["raw","rms","interaction"])byId(id).replaceChildren();
  arms.forEach((label,j)=>{
    const r=series[j],e=delta(r);
    const para=document.createElement("p");para.className="term";
    para.textContent=label+" donor: interaction "+round(e)+" nats. The chart receives "+round(r[1].margin-r[0].margin+e/2)+" nats and the fiber "+round(r[2].margin-r[0].margin+e/2)+" nats when averaging the two orders of addition.";
    byId("interaction").append(para);
    for(const row of r)addRow("raw",[label,row.name,...[row.target,row.other,row.margin,row.norm].map(round)]);
    const terminal=observations(c,c.cuts.length-1,j),r0=read(c.arr.receiver_rms,c.axes);
    const den=[r0,...[0,1,2].map(i=>read(c.arr.terminal_rms,[...c.axes,c.donor,2*i+j]))];
    const [a,b,f,w]=terminal.map((o,i)=>o.margin*den[i]),[q0,qc,qf,qw]=den.map(v=>1/v);
    addRow("rms",[label,...[a*((qw-qc)-(qf-q0)),(b-a)*(qw-qc),(f-a)*(qw-qf),((w-b)-(f-a))*qw].map(v=>v.toPrecision(5))]);
  });
  byId("normal").textContent="These terms always use the terminal cut ("+c.cuts.at(-1)+"). Their sum is the observed interaction in nats. The closure measures departure from an additive pre-normalization numerator.";
}
function csv(){
  const c=config(),out=[["model","word","format","receiver_clue","intended_sense","pair","order","donor_clue","cut","donor_type","corner","intended_logit","other_logit","margin_nats","length"]];
  for(let k=0;k<c.cuts.length;k++)for(let j=0;j<arms.length;j++)for(const row of observations(c,k,j)){
    const [,f,cl,s,p,o]=c.axes;
    out.push([c.model,c.word,data.formats[f],data.clues[cl],s,p,o,c.arr.donors[cl][c.donor],c.cuts[k],arms[j],row.name,row.target,row.other,row.margin,row.norm]);
  }
  const lines=out.map(line=>line.map(x=>'"'+String(x).replaceAll('"','""')+'"').join(",")).join("\n")+"\n";
  const url=URL.createObjectURL(new Blob([lines],{type:"text/csv"}));const a=document.createElement("a");
  a.href=url;a.download="semweft-component-case.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
for(const node of document.querySelectorAll("select"))node.addEventListener("change",refresh);
byId("save").addEventListener("click",csv);restoreFragment();refresh();
