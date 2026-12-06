"use strict";
const data = JSON.parse(document.getElementById("payload").textContent);
const el = id => document.getElementById(id);
const armNames = {fiber:"Mean fiber clamp", chart:"Mean chart clamp", random:"Norm-matched random edit", sham:"Sham replay"};
const cutName = k => k === 0 ? "0 · Embedding" : k + " · Block " + k;
const values = (id, pairs, initial) => {
  const select = el(id), before = select.value;
  select.replaceChildren(...pairs.map(([value,label]) => new Option(label, String(value))));
  const options = [...select.options].map(o => o.value);
  select.value = options.includes(before) ? before : String(initial ?? options[0]);
};
const order = key => [...new Set(data.cases.map(r => r[key]))];
const fmt = value => value.toFixed(4);
const winner = pair => pair[0] >= pair[1] ? 0 : 1;
const decode = value => {
  const bytes = Uint8Array.from(atob(value), c => c.charCodeAt(0));
  const buffer = new DataView(bytes.buffer);
  return Float32Array.from({length: bytes.length/4}, (_,k) => buffer.getFloat32(k*4, true));
};
for (const m of Object.values(data.models)) {
  m.base = decode(m.intact);
  m.logits = decode(m.edited);
}
values("model",Object.entries(data.models).map(([k,m]) => [k,m.name]),"smol");
values("contrast",order("contrast").map(c => [c,c]));
values("family",order("family").map(f => [f,f]));
values("variant",[[0,"Variant 1"],[1,"Variant 2"]]);
values("arm",data.arms.map(a => [a,armNames[a]]));
let active;
function cells(tbody, items, current=false) {
  const tr=document.createElement("tr");
  if(current) tr.setAttribute("aria-current","true");
  items.forEach((value,k) => {
    const cell = document.createElement(k===0?"th":"td");
    if (k===0) cell.scope="row";
    cell.textContent=value;
    tr.append(cell);
  });
  tbody.append(tr);
}
function drawCurve(points, base, cut) {
  const width=640,height=238,x0=69,x1=620,y0=18,y1=193;
  let lo=Math.min(...points,base),hi=Math.max(...points,base);
  const pad=Math.max((hi-lo)*.12,.05); lo-=pad;hi+=pad;
  const px=k=>x0+(x1-x0)*k/(points.length-1);
  const py=n=>y1-(y1-y0)*(n-lo)/(hi-lo);
  const ns="http://www.w3.org/2000/svg";
  const svg=document.createElementNS(ns,"svg"); svg.setAttribute("viewBox","0 0 "+width+" "+height);
  svg.setAttribute("role","img"); svg.setAttribute("aria-label","Edited and intact final pair margins, in nats, across all residual cuts. Numeric values follow in the measurements table.");
  function add(tag,attrs,value) {
    const node=document.createElementNS(ns,tag);
    Object.entries(attrs).forEach(([k,v])=>node.setAttribute(k,v));
    if(value!==undefined) node.textContent=value;
    svg.append(node);
  }
  for(let i=0;i<=4;i++) {
    const val=lo+(hi-lo)*i/4, y=py(val);
    add("line",{x1:x0,x2:x1,y1:y,y2:y,stroke:"#e1e7df"});
    add("text",{x:x0-7,y:y+4,"text-anchor":"end","font-size":13,fill:"#495e62"},val.toFixed(2));
  }
  add("line",{x1:x0,x2:x1,y1:py(base),y2:py(base),stroke:"#824867","stroke-width":2,"stroke-dasharray":"6 4"});
  add("polyline",{points:points.map((v,k)=>px(k)+","+py(v)).join(" "),fill:"none",stroke:"#146960","stroke-width":3});
  add("circle",{cx:px(cut),cy:py(points[cut]),r:5,fill:"#fff",stroke:"#123d3a","stroke-width":2.5});
  const ticks=[0,Math.floor((points.length-1)/4),Math.floor((points.length-1)/2),Math.floor(3*(points.length-1)/4),points.length-1];
  ticks.forEach(k=>add("text",{x:px(k),y:y1+18,"text-anchor":"middle","font-size":13,fill:"#495e62"},k));
  add("text",{x:(x0+x1)/2,y:230,"text-anchor":"middle","font-size":15,fill:"#132d30"},"Residual cut");
  add("text",{transform:"translate(16 108) rotate(-90)","text-anchor":"middle","font-size":14,fill:"#132d30"},"Pair margin (nats)");
  el("curve").replaceChildren(svg);
}
function render() {
  const m=data.models[el("model").value], label=el("contrast").value;
  const choices=data.choices[label].map(x=>x.trim());
  values("sense",choices.map((c,i)=>[i,c]));
  values("cut",Array.from({length:m.blocks+1},(_,k)=>[k,cutName(k)]),m.blocks);
  const selected=Number(el("cut").value), arm=el("arm").value, a=data.arms.indexOf(arm);
  const id=data.cases.findIndex(r=>r.contrast===label && r.family===el("family").value && String(r.sense)===el("sense").value && String(r.variant)===el("variant").value);
  const sample=data.cases[id], base=[m.base[2*id],m.base[2*id+1]], margin=base[0]-base[1], tokenIDs=m.tokens[label];
  const rows=Array.from({length:m.blocks+1},(_,k)=>{
    const offset=((id*(m.blocks+1)+k)*data.arms.length+a)*2;
    const pair=[m.logits[offset],m.logits[offset+1]], score=pair[0]-pair[1];
    return {cut:k,pair,score,change:score-margin,flip:winner(pair)!==winner(base)};
  });
  const focus=rows[selected];
  el("promptText").textContent=sample.text;
  el("identity").textContent=sample.id+" · "+sample.medium+" · Held out · Expected "+choices[sample.sense];
  el("status").textContent=(focus.flip?"Preference flipped":"Preference retained")+" · "+choices[winner(base)]+" → "+choices[winner(focus.pair)];
  el("tokens").textContent="Fixed study order, with model-specific vocabulary IDs";
  el("tokenRows").replaceChildren();
  choices.forEach((choice,i)=>cells(el("tokenRows"),[choice+" · "+tokenIDs[i],fmt(base[i]),fmt(focus.pair[i])]));
  el("explain").textContent="Margin = "+choices[0]+" minus "+choices[1]+". Intact "+fmt(margin)+" nats. Edited "+fmt(focus.score)+" nats. Change "+fmt(focus.change)+" nats.";
  drawCurve(rows.map(r=>r.score),margin,selected);
  el("caseInfo").textContent=m.name+" · "+armNames[arm]+" · Fixed order: "+choices.join(", ");
  el("detailRows").replaceChildren();
  rows.forEach(r=>cells(el("detailRows"),[r.cut,fmt(r.pair[0]),fmt(r.pair[1]),fmt(r.score),fmt(r.change),r.flip?"Yes":"No"],r.cut===selected));
  active={sample,model:m.name,arm,choices,tokenIDs,base,margin,rows};
}
function download() {
  const {sample,model,arm,choices,tokenIDs,base,margin,rows}=active;
  const columns=["model","prompt_id","text","arm","cut","first_token","first_token_id","second_token","second_token_id","expected_token","intact_first","intact_second","edited_first","edited_second","intact_margin","edited_margin","margin_change","preference_flipped"];
  const body=rows.map(r=>[model,sample.id,sample.text,arm,r.cut,choices[0],tokenIDs[0],choices[1],tokenIDs[1],choices[sample.sense],...base,...r.pair,margin,r.score,r.change,r.flip]);
  const quote=v=>'"'+String(v).replaceAll('"','""')+'"';
  const raw=[columns,...body].map(line=>line.map(quote).join(",")).join("\r\n");
  const url=URL.createObjectURL(new Blob([raw],{type:"text/csv;charset=utf-8"}));
  const link=document.createElement("a");
  link.href=url;link.download=el("model").value+"-"+sample.id+"-"+arm+".csv";link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
Object.entries(data.source_sha256).forEach(([path,hash])=>{
  const li=document.createElement("li");li.textContent=path+" · "+hash;el("sources").append(li);
});
document.querySelectorAll("select").forEach(s=>s.addEventListener("change",render));
el("cut").addEventListener("keydown", event=>{
  if(event.altKey || event.ctrlKey || event.metaKey) return;
  const select=event.currentTarget;
  const keys={Home:0, End:select.length-1, ArrowUp:select.selectedIndex-1, ArrowDown:select.selectedIndex+1};
  if(!(event.key in keys)) return;
  event.preventDefault();
  select.selectedIndex=Math.min(select.length-1,Math.max(0,keys[event.key]));
  render();
});
el("download").addEventListener("click",download);
render();
