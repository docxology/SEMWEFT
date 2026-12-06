"use strict";
const el = id => document.getElementById(id);
const study = JSON.parse(el("dataset").textContent);
const design = study.design, axes = study.axes;
const params = new URLSearchParams(location.hash.slice(1));
const names = {qwen:"Qwen3-0.6B", smol:"SmolLM2-135M"};
const models = {};
for (const [name, item] of Object.entries(study.models)) {
  const bytes = Uint8Array.from(atob(item.bytes), ch => ch.charCodeAt(0));
  models[name] = {shape:item.shape, values:new DataView(bytes.buffer)};
}
function choose(id, options, fallback) {
  const select = el(id), saved = params.get(id) ?? fallback;
  select.replaceChildren(...options.map(([value,label]) => new Option(label, String(value))));
  if ([...select.options].some(o => o.value === String(saved))) select.value = String(saved);
}
const indices = items => items.map((_, i) => i);
choose("model", Object.entries(names), "qwen");
choose("word", axes.words.map(w => [w,w]), axes.words[0]);
choose("scope", [["mean","Held-out mean"], ["case","One matched context"]], "mean");
choose("format", axes.formats.map(f => [f, f.replaceAll("_"," ")]), axes.formats[0]);
choose("clue", axes.clues.map(c => [c, c]), axes.clues[0]);
choose("order", [[0,"Listed sense order"],[1,"Reversed sense order"]], 0);
let displayed = 0, scored = 0, selectedRows = [];
function pairs() { return design.choices[el("word").value].map(pair => pair.map(t => t.trim())); }
function wordChoices() {
  const answers = pairs(), options = answers.map((p,i) => [i,p.join(" / ")]);
  choose("start",options,0); choose("end",options,1);
  choose("sense",answers[0].map((s,i) => [i,s]),0);
}
function raw(indices) {
  const model = models[el("model").value];
  let index = 0;
  indices.forEach((value,axis) => index = index * model.shape[axis] + value);
  return model.values.getFloat32(4 * index,true);
}
function contexts() {
  if (el("scope").value === "case") return [[
    axes.formats.indexOf(el("format").value), axes.clues.indexOf(Number(el("clue").value)),
    Number(el("sense").value),Number(el("order").value)]];
  const result = [];
  for (const f of indices(axes.formats)) for (const c of indices(axes.clues))
    for (const sense of [0,1]) for (const order of [0,1]) result.push([f,c,sense,order]);
  return result;
}
function prompt(word, context, pair) {
  const [f,c,sense,order] = context;
  const template = design.formats[axes.formats[f]];
  const prefix = template.replace("{clue}",design.clues[word][axes.clues[c]][sense]).replace("{anchor}",word);
  return prefix + design.ending.replace("{first}",pair[order]).replace("{second}",pair[1-order]);
}
function measurement(value, label) {
  const box = document.createElement("div"), strong = document.createElement("strong"), span = document.createElement("span");
  box.className="measure"; strong.textContent=value; span.textContent=label; box.append(strong,span); return box;
}
function number(value) {
  if (Math.abs(value) < 0.0005) return "0.000";
  return (value > 0 ? "+" : "−") + Math.abs(value).toFixed(3);
}
function summarize(x) {return x.reduce((a,b) => a + b,0)/x.length;}
function depthChoices(preferTerminal) {
  const peaks = study.models[el("model").value].words[el("word").value].peaks;
  const previous = el("cut").value;
  choose("cut",Array.from({length:peaks.cuts},(_,i)=>[i,i===0?"0 (embedding)":i]),peaks.cuts-1);
  if (preferTerminal) el("cut").value=String(peaks.cuts-1);
  else if (!params.has("cut") && previous !== "" && Number(previous)<peaks.cuts) el("cut").value=previous;
}
function renderSupport() {
  const w = study.models[el("model").value].words[el("word").value], peaks = w.peaks;
  el("head-rank").textContent = "The four frozen vocabulary contrasts for this word span "+w.head.rank+
    " linear directions. Even the best two-dimensional plane for these weight vectors omits "+
    (100*w.head.rank_two_omitted_energy).toFixed(1)+"% of their squared norm. This describes weights over the full state space. Observed accuracy is measured on the prompts above.";
  const cut = Number(el("cut").value), width = Number(el("width").value);
  const cell = peaks.cells.find(c => c.depth===cut && c.bandwidth===width);
  const status = flag => flag===null?"Undefined":flag?"Pass":"Fail";
  const passes = arr => arr.every(x=>x===null)?"undefined":arr.filter(x=>x===true).length+"/"+arr.length;
  el("peak-result").textContent="Full sample: "+status(cell.full)+". Single format omissions: "+passes(cell.drop_family)+
      ". Single clue omissions: "+passes(cell.drop_clue)+". Joint omissions: "+passes(cell.drop_joint)+".";
  const matrix=el("omissions");
  for (const child of [...matrix.children]) if (child.tagName!=="CAPTION") child.remove();
  const head=matrix.createTHead().insertRow();
  function th(row, value, scope) {const node=document.createElement("th");node.scope=scope;node.textContent=value;row.append(node);}
  th(head,"Omitted format","col");peaks.clue_ids.forEach(c=>th(head,"Clue "+c,"col"));
  const body=matrix.createTBody();
  peaks.family_ids.forEach((family,i)=>{
    const row=body.insertRow();th(row,family.replaceAll("_"," "),"row");
    peaks.clue_ids.forEach((_,j)=>{
      const result=cell.drop_joint[i*peaks.clue_ids.length+j], td=row.insertCell();
      td.textContent=status(result);td.className=result===null?"":result?"positive":"negative";
    });
  });
  const entries=el("donors").tBodies[0];entries.replaceChildren();
  for(const estimate of w.fiber) {
    const row=entries.insertRow();th(row,estimate.cut,"row");
    const effect=estimate.opposite_minus_same_nats, flips=estimate.same_vs_opposite_flips;
    for(const v of [number(effect.mean),effect.omission_range.map(number).join(" to "),flips.count+"/"+flips.n])
      row.insertCell().textContent=v;
  }
}
function render() {
  const answers = pairs(), word = el("word").value, wi = axes.words.indexOf(word);
  const ctx = contexts(), one = el("scope").value === "case";
  el("case-controls").hidden = !one;
  el("population").textContent = one ? "One held-out prefix, sense and option order." :
    ctx.length + " matched endings per cell across both senses and option orders. Each prefix contributes both orders.";
  const means = answers.map((pair,d) => answers.map((other,s) => summarize(ctx.map(([f,c,k,o]) => {
    const base = [wi,f,c,k,d,o,s]; return raw([...base,k])-raw([...base,1-k]);
  }))));
  const limit = Math.max(1, ...means.flat().map(Math.abs));
  const matrix = el("matrix");
  for (const node of [...matrix.children]) if (node.tagName !== "CAPTION") node.remove();
  const head = matrix.createTHead().insertRow();
  function heading(row,text,scope) {
    const th=document.createElement("th"); th.scope=scope; th.textContent=text; row.append(th);
  }
  heading(head,"Display ↓ Score →","col");
  answers.forEach(pair => heading(head,pair.join(" / "),"col"));
  const body = matrix.createTBody();
  for (const [d,line] of means.entries()) {
    const row = body.insertRow(); heading(row,answers[d].join(" / "),"row");
    for (const [s,value] of line.entries()) {
      const btn = document.createElement("button"), cell = row.insertCell();
      btn.type="button"; btn.textContent=number(value);
      btn.style.setProperty("--tint","hsl("+(value>=0?160:340)+" 37% "+(97-29*Math.abs(value)/limit)+"%)");
      btn.className = d===s?"diagonal":""; btn.dataset.display=d; btn.dataset.score=s;
      btn.setAttribute("aria-label","Display "+answers[d].join(" or ")+", score "+answers[s].join(" or ")+", "+number(value)+" nats");
      btn.setAttribute("aria-pressed",String(d===displayed && s===scored));
      btn.onclick=() => { displayed=d; scored=s; render(); el("matrix").querySelector('[aria-pressed="true"]').focus(); };
      cell.append(btn);
    }
  }
  const rename = pair => pair.join(" / ");
  el("cell-name").textContent="Displayed "+rename(answers[displayed])+" · Scored "+rename(answers[scored]);
  selectedRows = ctx.map(context => {
    const [f,c,k,o]=context, base=[wi,f,c,k,displayed,o,scored];
    const a=raw([...base,k]), b=raw([...base,1-k]);
    return [el("model").value,word,axes.formats[f],axes.clues[c],k,o,displayed,scored,answers[scored][k],
            answers[scored][1-k],a,b,a-b,prompt(word,context,answers[displayed])];
  });
  const n = selectedRows.length, ties = selectedRows.filter(r => r[12]===0).length;
  el("cell-detail").replaceChildren(
    measurement(number(summarize(selectedRows.map(r => r[10]))),one?"Intended logit":"Mean intended logit"),
    measurement(number(summarize(selectedRows.map(r => r[11]))),one?"Alternative logit":"Mean alternative logit"),
    measurement(number(means[displayed][scored]),"Intended margin (nats)"),
    measurement(selectedRows.filter(r=>r[12]>0).length+" / "+n,"Strict intended preferences"));
  el("example").hidden=!one;
  el("example").textContent=one ? selectedRows[0][13] : "";
  el("example-note").textContent=one ? "Exact prompt. The scored tokens are separate next-token continuations, each with a leading space." :
    ties+" exact ties. Switch to one matched context to see the prompt, option order and raw logits.";
  const i=Number(el("start").value), j=Number(el("end").value);
  const contextFirst=means[j][i]-means[i][i], contextLast=means[j][j]-means[i][j];
  const readoutFirst=means[i][j]-means[i][i], readoutLast=means[j][j]-means[j][i];
  el("terms").replaceChildren(
    measurement(number((contextFirst+contextLast)/2),"Displayed-choice contribution"),
    measurement(number((readoutFirst+readoutLast)/2),"Scored-token contribution"),
    measurement(number(means[j][j]-means[i][i]),"Total diagonal change"));
  el("interaction").textContent="The displayed-choice change is "+number(contextFirst)+" nats when scored with the starting pair and "+
    number(contextLast)+" nats with the ending pair. Their difference, "+number(contextLast-contextFirst)+" nats, measures the interaction.";
  renderSupport();
  const saved=new URLSearchParams();
  for(const id of ["model","word","scope","format","clue","sense","order","start","end","cut","width"]) saved.set(id,el(id).value);
  saved.set("display",displayed);saved.set("score",scored);
  history.replaceState(null,"","#"+saved);
}
function cellIndex(key) {
  const value = Number(params.get(key) || 0);
  return Number.isInteger(value) && value>=0 && value<pairs().length ? value : 0;
}
for(const select of document.querySelectorAll("select")) select.onchange=() => {
  if (select.id==="word") {wordChoices(); displayed=0; scored=0;}
  if (select.id==="model") depthChoices(true);
  render();
};
function csvField(value) {return '"'+String(value).replaceAll('"','""')+'"';}
el("download").onclick=() => {
  const headers=["checkpoint","word","format","clue_id","sense","order","display_pair","score_pair","intended_token","alternative_token","intended_logit","alternative_logit","margin_nats","prompt"];
  const text=[headers,...selectedRows].map(row => row.map(csvField).join(",")).join("\r\n")+"\r\n";
  const url=URL.createObjectURL(new Blob([text],{type:"text/csv;charset=utf-8"})), a=document.createElement("a");
  a.href=url;a.download="semweft-"+el("model").value+"-"+el("word").value+"-display"+displayed+"-score"+scored+".csv";
  a.click();setTimeout(() => URL.revokeObjectURL(url),1000);
};
for (const [name,hash] of Object.entries(study.sha256)) {
  const item=document.createElement("li");item.textContent=name+" · SHA-256 "+hash;el("sources").append(item);
}
choose("width",design.bandwidths.map(w=>[w,w.toFixed(2)]),design.primary_bandwidth);
wordChoices();depthChoices(false);displayed=cellIndex("display");scored=cellIndex("score");render();
