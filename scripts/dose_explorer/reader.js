"use strict";
const data = JSON.parse(document.getElementById("dataset").textContent);
const get = id => document.getElementById(id);
const colors = ["#116a64", "#864667", "#ad732c", "#3b4657"];
const controls = ["model","word","cut","dose","format","clue","sense","pair","order","donor","peakcut"];
const state = {};
const arrays = new Map();
const signed = n => (n > 0 ? "+" : "") + n.toFixed(3).replace("-","−");
const precision = n => Number(n.toPrecision(9)).toString();

function read(block, key, indices) {
  const source = block[key];
  if (!arrays.has(source)) {
    const bytes = Uint8Array.from(atob(source.bytes), c => c.charCodeAt(0));
    arrays.set(source, new DataView(bytes.buffer));
  }
  if (indices.length !== source.shape.length) throw Error("Unexpected rank for " + key);
  let offset = 0;
  for (let i = 0; i < indices.length; ++i) {
    const n = indices[i];
    if (!Number.isInteger(n) || n < 0 || n >= source.shape[i]) throw Error("Invalid index for " + key);
    offset = offset * source.shape[i] + n;
  }
  const view = arrays.get(source);
  return source.dtype === "<f8" ? view.getFloat64(8*offset, true) : view.getFloat32(4*offset, true);
}

function choose(key, values, labels = values, fallback = values[0]) {
  const select = get(key);
  let current = values.find(x => String(x) === String(state[key]));
  if (current === undefined) current = fallback;
  if (values.some((x,i) => !select.options[i] || select.options[i].value !== String(x) ||
      select.options[i].text !== String(labels[i])) || select.options.length !== values.length) {
    select.replaceChildren(...values.map((x,i) => new Option(labels[i],x)));
  }
  select.value = current;
  return state[key] = current;
}

function tabulate(parent, headers, rows, caption) {
  const t = get(parent);
  t.replaceChildren(tag("caption",caption));
  const head = t.createTHead().insertRow();
  for (const label of headers) {
    const th = tag("th",label); th.scope = "col"; head.append(th);
  }
  const body = t.createTBody();
  for (const values of rows) {
    const tr = body.insertRow();
    for (const [i,v] of values.entries()) {
      const cell = tag(i === 0 ? "th" : "td",v);
      if (i === 0) cell.scope = "row";
      tr.append(cell);
    }
  }
}

function download(name, rows) {
  const csv = rows.map(row => row.map(v => '"' + String(v).replaceAll('"','""') + '"').join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
  const a = tag("a"); a.href = url; a.download = name; document.body.append(a);
  a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url),1000);
}

function selected() {
  const model = choose("model",Object.keys(data.study.models),Object.keys(data.study.models).map(k => data.models[k]));
  const word = choose("word",data.words);
  const m = data.study.models[model], record = m.words[word];
  const cut = choose("cut",m.cuts,m.cuts,m.cuts.at(-1));
  const doses = data.study.doses;
  const dose = choose("dose",doses,doses,doses[Math.floor(doses.length/2)]);
  const family = choose("format",data.formats);
  const clue = choose("clue",data.clues);
  const sense = choose("sense",[0,1],data.senses[word]);
  const pairNames = data.choices[word].map(p => p.join(" / "));
  const pair = choose("pair",pairNames.map((_,i) => i),pairNames);
  const tokens = data.choices[word][pair];
  const order = choose("order",[0,1],tokens.map(t => t+" first"));
  const w = data.words.indexOf(word), f = data.formats.indexOf(family), c = data.clues.indexOf(clue);
  const raw = data.readings[model], donors = raw.donor_clues[c];
  const donor = choose("donor",donors);
  const panel = record.panels.find(p => p.cut === cut);
  const cells = record.peaks.cells.filter(x => x.bandwidth === data.study.primary_bandwidth);
  const cutLevels = cells.map(x => x.depth);
  const peakcut = choose("peakcut",cutLevels,cutLevels,cut);
  return {model,word,record,cut,dose,doses,family,clue,sense,pair,tokens,order,w,f,c,raw,donor,
          j:donors.indexOf(donor),k:m.cuts.indexOf(cut),panel,cells,peakcut};
}

function population(s) {
  const rows = s.panel.doses, ds = s.doses, a = ds.indexOf(s.dose), item = rows[a];
  const at = key => rows.map(d => [d.dose,d[key]]);
  const limits = item.joint_deletion_range_nats;
  const cards = [
    ["Mean opposite − same",signed(item.mean_effect_nats)+" nats"],
    ["Joint omission range",limits.map(signed).join(" … ")],
    ["Strict donor reversals",item.same_vs_opposite.count+" / "+item.same_vs_opposite.n],
    ["Mean absolute departure",signed(item.mean_absolute_departure_nats).replace("+","")+" nats"]
  ];
  get("summary").replaceChildren(...cards.map(([label,value]) => {
    const node = tag("div",undefined,"stat"); node.append(tag("span",label),tag("strong",value)); return node;
  }));
  const start = rows[0], end = rows.at(-1);
  const chord = point => start.mean_effect_nats + (point.dose-start.dose) /
      (end.dose-start.dose) * (end.mean_effect_nats-start.mean_effect_nats);
  const options = {ticks:ds,marker:s.dose};
  const range = ix => rows.map(d => [d.dose,d.joint_deletion_range_nats[ix]]);
  chart("Effect","How the donor effect accumulates",
    "Markers are measured fractions. The chord connects the endpoint means. The omission limits show the range of matched estimates over held blocks.",
    [series("Mean effect",at("mean_effect_nats"),0),series("Endpoint chord",rows.map(d => [d.dose,chord(d)]),1),
     series("Omission min",range(0),2),series("Omission max",range(1),3)],
    "Fraction of matched edit length","Opposite − same (nats)",options);
  chart("Departure","Cancellation across matched pairs",
    "Subtract each pair’s endpoint interpolation from its observed dose effect. The signed mean can approach zero when pairs bend in different directions.",
    [series("Mean departure",at("mean_departure_nats"),0),
     series("Mean absolute departure",at("mean_absolute_departure_nats"),1)],
    "Fraction of matched edit length","Departure (nats)",options);
  const deletion = s.panel.joint_deletions;
  get("omission-note").textContent = s.panel.n+" matched recipient–donor-clue pairs from "+
    s.panel.recipient_n+" distinct recipient endings contribute to each full mean. Omit the row format and column clue from both donor and recipient roles. Cells show the mean at fraction "+s.dose+" (nats).";
  tabulate("omissions",["Omitted format",...data.clues.map(x => "Clue "+x)],
    data.formats.map(f => [f,...data.clues.map(c => signed(deletion.find(r => r.format === f && r.clue === c).curve_nats[a]))]),
    "Joint block deletions");
  const arms = Object.entries(s.panel.sampled_reversals);
  tabulate("crossings",["Donor arm",...s.doses,"Ever flipped","Back to intact at endpoint","Ended tied after flip"],
    arms.map(([arm,r]) => [arm,...r.first_sampled_counts,r.ever,r.returned_to_intact_winner,r.ended_tied_after_flip]),
    "Counts of first observed strict reversal from the intact token preference, by sampled edit fraction");
  get("crossing-note").textContent = "Each arm follows "+s.panel.n+
    " matched paths across the sampled doses. A first observed reversal locates a change between sampled evaluations. The path between measurements is unobserved.";
  tabulate("aggregate",["Edit fraction","Same margin","Opposite margin","Paired effect","Mean departure","Mean |departure|","Reversals / pairs","Either tied"],
    rows.map(r => [r.dose,signed(r.same_margin_mean_nats),signed(r.opposite_margin_mean_nats),signed(r.mean_effect_nats),
      signed(r.mean_departure_nats),precision(r.mean_absolute_departure_nats),
      r.same_vs_opposite.count+" / "+r.same_vs_opposite.n,r.same_vs_opposite.either_tied]),
    "All margins and departures are in nats. Reversals compare the paired donor arms at the same dose.");
  get("download-aggregate").onclick = () => {
    const table = [["model","word","cut","dose","population","omitted_format","omitted_clue","pairs","mean_opposite_minus_same_nats","mean_departure_nats","mean_absolute_departure_nats"]];
    for (const [i,d] of rows.entries()) {
      const key = [s.model,s.word,s.cut,d.dose];
      table.push([...key,"full","","",s.panel.n,d.mean_effect_nats,d.mean_departure_nats,d.mean_absolute_departure_nats]);
      for (const r of deletion) table.push([...key,"joint_deletion",r.format,r.clue,r.n,r.curve_nats[i],"",""]);
    }
    download(s.model+"-"+s.word+"-cut"+s.cut+"-curve.csv",table);
  };
}

function peakView(s) {
  const pass = flag => flag === null ? "Undefined" : flag ? "Pass" : "Fail";
  const {family_ids:families,clue_ids:clues} = s.record.peaks;
  get("peak-note").textContent = "The peak rule is applied at the lexical anchor before answer choices, using width "+
    data.study.primary_bandwidth+" training SD. The strip shows the full-data result and its survival under joint omissions at each native cut.";
  get("peak-strip").replaceChildren(...s.cells.map(cell => {
    const survives = cell.drop_joint.every(x => x === true);
    const status = cell.full === null ? "" : !cell.full ? "fail" : survives ? "pass" : "partial";
    const tile = tag("span",undefined,"bin "+status+(cell.depth === s.peakcut ? " selected":""));
    tile.title = "Cut "+cell.depth+" · "+pass(cell.full); return tile;
  }));
  get("peak-axis").replaceChildren(tag("span","Cut "+s.cells[0].depth),tag("span","Cut "+s.cells.at(-1).depth));
  const cell = s.cells.find(c => c.depth === s.peakcut);
  const available = cell.drop_joint.filter(v => v !== null);
  get("peak-result").textContent = "Cut "+cell.depth+" · Full sample: "+pass(cell.full)+". "+
    (available.length ? available.filter(Boolean).length+" of "+available.length+" defined joint omissions passed." : "The standardized density is undefined.");
  tabulate("peaks",["Omitted format",...clues.map(c => "Clue "+c)],
    families.map((f,i) => [f,...clues.map((_,j) => pass(cell.drop_joint[i*clues.length+j]))]),
    "Peak survives this deletion");
}

function caseView(s) {
  const {model,word,raw,w,f,c,sense,pair,order,j,k,tokens} = s;
  const prior = [w,f,c,sense,pair,order];
  const paired = [...prior,k,j];
  const margin = logits => logits[sense] - logits[1-sense];
  const intact = [0,1].map(v => read(raw,"intact",[...prior,v]));
  const observations = s.doses.map((dose,a) => {
    const logits = [0,1].map(t => [0,1].map(v => read(raw,"edited",[...paired,a,t,v])));
    const norms = [0,1].map(t => read(raw,"norms",[...paired,a,t]));
    return {dose,logits,norms,ms:logits.map(margin)};
  });
  const obs = observations[s.doses.indexOf(s.dose)];
  const prompts = data.prompts[w][f];
  const prompt = prompts[c][sense][pair][order];
  const donor = data.clues.indexOf(s.donor);
  const donorPrompts = [sense,1-sense].map(z => prompts[donor][z][pair][order]);
  get("prompt").textContent = prompt;
  get("donor-prompts").replaceChildren(...donorPrompts.map((txt,t) => {
    const block = tag("div"); block.append(tag("strong",t === 0 ? "Same sense" : "Opposite sense"),tag("blockquote",txt));return block;
  }));
  chart("Case","Individual dose paths","At fixed clue and order, both arms start from the unedited cue. Their vertical separation is the signed donor effect.",
    [series("Same sense",observations.map(row => [row.dose,row.ms[0]]),0),
     series("Opposite sense",observations.map(row => [row.dose,row.ms[1]]),1),
     series("Intact",s.doses.map(d => [d,margin(intact)]),2)],
    "Fraction of matched edit length","Intended − foil (nats)",{ticks:s.doses,marker:s.dose});
  get("case-note").textContent = "Fraction "+s.dose+" at cut "+s.cut+". The intended token is “"+tokens[sense]+
    "”. Opposite minus same changes its margin by "+signed(obs.ms[1]-obs.ms[0])+" nats. CSV retains the captured precision.";
  tabulate("case-table",["State",...tokens.map(t => "“"+t+"”"),"Margin (nats)","Edit length"],
    [["Intact",...intact.map(precision),signed(margin(intact)),0], ...obs.logits.map((l,t) =>
      [t === 0 ? "Same sense" : "Opposite sense",...l.map(precision),signed(obs.ms[t]),precision(obs.norms[t])])],
    "Logits in canonical sense order");
  terminalView(s,observations);
  get("download-case").onclick = () => {
    const table = [["model","word","cut","format","recipient_clue","recipient_sense","pair","order","donor_clue","dose","arm",
      "token_sense_0","token_sense_1","logit_sense_0","logit_sense_1","intact_logit_0","intact_logit_1","intended_margin_nats","edit_norm","recipient_prompt","donor_prompt"]];
    for (const r of observations) for (const [t,l] of r.logits.entries()) {
      table.push([model,word,s.cut,s.family,s.clue,sense,pair,order,s.donor,r.dose,t ? "opposite":"same",
        ...tokens,...l,...intact,r.ms[t],r.norms[t],prompt,donorPrompts[t]]);
    }
    download(model+"-"+word+"-cut"+s.cut+"-donor-case.csv",table);
  };
}

function terminalView(s, observations) {
  const terminal = s.cut === data.study.models[s.model].blocks;
  get("ray-panel").hidden = !terminal;
  get("ray-gate").hidden = terminal;
  get("go-terminal").onclick = () => {
    state.cut = data.study.models[s.model].blocks;
    state.peakcut = state.cut;
    render();
    get("fraction").focus();
  };
  if (!terminal) return;
  const prefix = [s.w,s.f,s.c,s.sense,s.pair,s.order,s.j];
  const arms = [0,1].map(t => {
    const n = [0,1].map(i => [0,1].map(v => read(s.raw,"numerator",[...prefix,t,i,v])));
    const d = [0,1,2].map(i => read(s.raw,"denominator",[...prefix,t,i]));
    const logits = x => n[0].map((intercept,v) =>
      (intercept + x*n[1][v]) / Math.sqrt(d[0]+x*(d[1]+x*d[2])));
    const margin = x => { const z=logits(x); return z[s.sense]-z[1-s.sense]; };
    const a = n[0][0]-n[0][1], b = n[1][0]-n[1][1];
    const root = b === 0 ? null : -a/b;
    const tie = a === 0 && b === 0 ? "All doses" :
      root !== null && root >= 0 && root <= 1 ? precision(root) : "None in interval";
    return {n,d,logits,margin,tie};
  });
  const windowCase = data.windows[s.model][s.word].cases.find(c =>
    c.index.every((index,i)=>index===prefix[i+1]));
  const region = windowCase.interval;
  const detected = windowCase.sampled.map((hit,i)=>hit ? data.study.doses[i] : null).filter(t=>t!==null);
  const endpointOnly = detected.length>0 && detected.every(t=>t===0 || t===1);
  const brackets = region && (windowCase.closed[0] ? "[" : "(")+region[0].toPrecision(5)+", "+
    region[1].toPrecision(5)+(windowCase.closed[1] ? "]" : ")");
  const windowDescription = region === null ? "The two donor arms never have opposite strict winners on this path." :
    "The two donor arms have opposite strict winners over "+(100*windowCase.length).toFixed(2)+"% of the dose interval, "+brackets+". "+
    (endpointOnly ? "The grid detects disagreement only at a domain endpoint." :
     detected.length ? "The sampled grid detects this window in the interior." : "The sampled grid misses this window.");
  const points = Array.from({length:101},(_,i) => i/100);
  const lines = arms.map((arm,t) => series(t ? "Opposite readout" : "Same readout",points.map(x=>[x,arm.margin(x)]),t));
  for (const t of [0,1]) lines.push({...series(t ? "Opposite sampled" : "Same sampled",
    observations.map(obs=>[obs.dose,obs.ms[t]]),t+2),pointsOnly:true});
  const initial = Number(state.fraction ?? .5);
  get("fraction").value = Number.isFinite(initial) ? Math.max(0,Math.min(1,initial)) : .5;
  const update = () => {
    const x = Number(get("fraction").value);
    state.fraction = x; get("fraction-value").textContent = x.toFixed(3);
    chart("Ray","Terminal intended margin","Curves evaluate the measured donor direction and original head. Markers are independent sampled forward passes.",
      lines,"Fraction of matched edit length","Intended − foil (nats)",{ticks:s.doses,marker:x});
    tabulate("ray-table",["Donor arm",...s.tokens.map(t=>"“"+t.trim()+"”"),"Margin (nats)","Tie fraction"],
      arms.map((r,t)=>[t?"Opposite sense":"Same sense",...r.logits(x).map(precision),signed(r.margin(x)),r.tie]),
      "Computed logits and any in-range equality of the token numerators");
    get("ray-note").textContent = "At fraction "+x.toFixed(3)+" the paired effect is "+signed(arms[1].margin(x)-arms[0].margin(x))+
      " nats. Across this model’s sampled terminal logits the maximum absolute discrepancy from the head calculation is "+s.raw.max_ray_error.toPrecision(3)+" nats. "+windowDescription;
    get("download-ray").onclick = () => download(s.model+"-"+s.word+"-terminal-ray.csv",[
      ["model","word","format","recipient_clue","recipient_sense","token_pair","order","donor_clue","fraction","donor_arm",
       "token_sense_0","token_sense_1","intercept_0","intercept_1","slope_0","slope_1","rms_sq_constant","rms_sq_linear","rms_sq_quadratic",
       "computed_logit_0","computed_logit_1","intended_margin_nats","tie_fraction"],
      ...arms.map((r,t) => [s.model,s.word,s.family,s.clue,s.sense,s.pair,s.order,s.donor,x,t?"opposite":"same",
        ...s.tokens,...r.n[0],...r.n[1],...r.d,...r.logits(x),r.margin(x),r.tie])]);
  };
  get("fraction").oninput = () => { update(); saveState(); };
  update();
}

function saveState() {
  const query = new URLSearchParams(controls.map(k => [k,state[k]]));
  if (state.fraction !== undefined) query.set("fraction",state.fraction);
  history.replaceState(null,"","#"+query);
}

function render() {
  const s = selected();
  population(s); peakView(s); caseView(s);
  saveState();
}
function restore() {
  const params = new URLSearchParams(location.hash.slice(1));
  for (const k of [...controls,"fraction"]) state[k] = params.get(k) ?? undefined;
  render();
}
for (const key of controls) get(key).addEventListener("change",e => {
  state[key] = e.target.value;
  if (key === "cut" || key === "model") state.peakcut = key === "cut" ? state.cut : undefined;
  render();
});
for (const [source,sha] of Object.entries(data.sha256)) {
  const li = tag("li"); li.append(tag("code",source),document.createTextNode(" · "),tag("code",sha)); get("sources").append(li);
}
window.addEventListener("hashchange", restore);
let resize;
window.addEventListener("resize",() => {clearTimeout(resize);resize=setTimeout(render,120);});
restore();
