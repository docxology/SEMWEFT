"use strict";
const D = JSON.parse(document.getElementById("dataset").textContent);
const get = id => document.getElementById(id);
const colors = ["#146960", "#824867", "#a15b15", "#3c6290", "#5e6e35", "#66526e"];
const models = {qwen:"Qwen3-0.6B", smol:"SmolLM2-135M"};
const conditions = {calibration:"Calibration", family:"New format", clue:"New clue", both:"Both new"};
const parts = {fiber:"Fiber", chart:"Chart", full:"Whole state", equal_norm_fiber:"Equal-norm fiber"};
const lexMeasures = {gap_sd:"Oriented sense gap (training SD)", concordance:"Concordant pairs (%)", n_modes:"Peak count"};
const studyLabels = {lexical:"Original target pairs", fresh_targets:"Fresh target pairs"};
const state = {view:["lexical","replication","donors","seeds","budget","training-transfer","training-weights"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "lexical", repWord:"seal", repCut:-1, repWidth:D.replication.peaks.primary_bandwidth, repPart:"equal_norm_fiber", study:"lexical", profile:"depth", model:"qwen", word:D.lexical.contrasts[0], cond:"both",
               width:D.lexical.primary_bandwidth, metric:"gap_sd", part:"fiber", donorWord:"all"};
const tableModes = {replication:"effects", lexical:"depth", donors:"specificity", seeds:"cohorts", budget:"updates","training-transfer":"items","training-weights":"items"};
let csv = [], caseCSV = [];
const activeCase = {index:0, donor:0, ordinal:0};
const unpacked = {}, lexicalLogits = {};
function fixed(value, digits=3) {
  if (value == null || !Number.isFinite(value)) return "—";
  const n=Number(value.toFixed(digits));
  return n.toLocaleString("en-US", {maximumFractionDigits:digits});
}
function select(title, stateKey, items, numeric=false) {
  const label=tag("label",title), control=tag("select");
  control.id="select-"+stateKey;
  for (const [v,text] of items) {const opt=tag("option",text);opt.value=String(v);control.append(opt);}
  control.value=String(state[stateKey]);
  control.addEventListener("change",()=>{state[stateKey]=numeric?Number(control.value):control.value;render(control.id);});
  label.append(control);get("controls").append(label);
}
function options(seq) {return seq.map(x=>[x,String(x)]);}
function cards(items) {
  const place=get("summary");place.replaceChildren();
  for (const [value,label] of items) {
    const div=tag("div",undefined,"stat");div.append(tag("strong",value),tag("span",label));place.append(div);
  }
}
function table(kindList,title,columns,records) {
  const control=get("tableKind");
  control.replaceChildren();
  for(const [key,label] of kindList) {const opt=tag("option",label);opt.value=key;control.append(opt);}
  control.value=tableModes[state.view];
  get("tableTitle").textContent=title;
  const visible=columns.filter(c=>c.label), out=tag("table"), head=tag("thead"), tr=tag("tr"),body=tag("tbody");
  for(const col of visible){const th=tag("th",col.label);th.scope="col";tr.append(th);} head.append(tr);
  for(const row of records){
    const r=tag("tr");
    visible.forEach((col,i)=>{
      const value=row[col.key], text=col.format?col.format(value):typeof value==="number"?fixed(value,4):value==null?"—":String(value);
      const cell=tag(i===0?"th":"td",text);if(i===0)cell.scope="row";r.append(cell);
    });
    body.append(r);
  }
  out.append(head,body);get("table").replaceChildren(out);
  csv=[columns.map(c=>c.key),...records.map(r=>columns.map(c=>r[c.key]??""))];
  if(state.view==="lexical")csv.forEach((row,i)=>row.unshift(i?state.study:"study"));
}
function col(key,label,format){return {key,label,format};}
function stateLabels(value){return conditions[value]??value;}
function bool(value){return value==null?"—":value?"Yes":"No";}
function percent(value){return value==null?"—":fixed(100*value,1)+"%";}
function lexValue(row) {
  if(!row?.eligible)return null;
  const v=row[state.metric];return v==null?null:state.metric==="concordance"?100*v:v;
}
function matrix(cells, anchors) {
  get("titleA").textContent="Terminal transfer by anchor";
  get("captionA").textContent="Select a cell to inspect its depth profile. Each number summarizes one anchor in one evaluation condition. Color intensity shows magnitude on a shared scale within this matrix.";
  const chart=get("plotA"), t=tag("table",undefined,"matrix"), head=tag("thead"), body=tag("tbody"), tr=tag("tr");
  const first=tag("th","Anchor");first.scope="col";tr.append(first);
  for(const condition of Object.keys(conditions)){const th=tag("th",conditions[condition]);th.scope="col";tr.append(th);}
  head.append(tr);t.append(head);
  const vals=cells.map(lexValue).filter(Number.isFinite);
  const max=Math.max(1,...vals.map(Math.abs));
  for(const word of anchors){
    const r=tag("tr"), th=tag("th",word);th.scope="row";r.append(th);
    for(const condition of Object.keys(conditions)){
      const row=cells.find(x=>x.contrast===word&&x.condition===condition);
      const val=lexValue(row), b=tag("button",fixed(val,state.metric==="gap_sd"?2:1)),td=tag("td");
      b.id="matrix-"+word+"-"+condition;b.type="button";b.setAttribute("aria-pressed",String(word===state.word&&condition===state.cond));
      const label=word+", "+conditions[condition]+", "+lexMeasures[state.metric]+": "+(val==null?"unresolved":fixed(val,3));
      b.setAttribute("aria-label",label);b.title=label;
      const shade=val==null?0:Math.min(1,Math.abs(val)/max);
      const ink=val!=null&&val<0?[144,72,51]:[54,129,113], paper=[246,247,241];
      b.style.background=val==null?"#eee":`rgb(${paper.map((p,i)=>Math.round(p+(ink[i]-p)*shade*.74)).join(",")})`;
      b.addEventListener("click",()=>{state.word=word;state.cond=condition;render(b.id);});
      td.append(b);r.append(td);
    }
    body.append(r);
  }
  t.append(body);chart.replaceChildren(t);
}
function lexical() {
  const study=D[state.study];
  if(!study.contrasts.includes(state.word))state.word=study.contrasts[0];
  if(!study.bandwidths.includes(state.width))state.width=study.primary_bandwidth;
  select("Token-pair study","study",Object.entries(studyLabels));
  select("Decoder","model",Object.entries(models));
  select("Anchor and target tokens","word",study.contrasts.map(w=>[w,w+" · "+study.choices[w].map(t=>t.trim()).join(" / ")]));
  select("Evaluation condition","cond",Object.entries(conditions));select("KDE bandwidth (training SD)","width",options(study.bandwidths),true);
  select("Matrix measure","metric",Object.entries(lexMeasures));
  select("Chart","profile",[["depth","Trajectory by layer"],["density","Terminal density"]]);
  const selected=study.cells.filter(c=>c.model===state.model&&c.bandwidth===state.width);
  const last=Math.max(...selected.map(r=>r.depth)), terminals=selected.filter(c=>c.depth===last);
  matrix(terminals,study.contrasts);
  const END=study.endpoints.filter(e=>e.model===state.model&&e.contrast===state.word),endpoint=END.find(e=>e.condition===state.cond);
  cards([[fixed(endpoint.gap_sd),"Terminal signed gap (training SD)"],[fixed(endpoint.order_flip_count)+" / "+fixed(endpoint.order_pairs),"Preferences reversed by swapping option order"],
    [bool(endpoint.robust),"Peak criterion survives deletions at "+fixed(study.primary_bandwidth)+" SD"]]);
  const curve=study.curves[state.model].find(r=>r.contrast===state.word&&r.condition===state.cond&&r.bandwidth===state.width);
  const grid=study.curve_grid, density=curve.eligible?decodeBytes(curve.density,8):null, modes=new Set(curve.modes);
  if(state.profile==="density"){
    const title=state.word+" · terminal density";
    const caption="The pooled density uses the native PC1 sign, centered and scaled on the calibration prompts. Dots mark peaks that meet the registered prominence rule. The matrix and CSV report the same selected bandwidth.";
    const points=density?grid.map((x,i)=>[x,density[i]]):[];
    chart("B",title,caption,[series("Density",points,0),{...series("Qualifying peaks",points.filter(([x])=>modes.has(x)),1),pointsOnly:true}],
      "Training PC1 (SD)","Density (per SD)");
  }else{
    const lines=Object.entries(conditions).map(([key,label],i)=>series(label,selected.filter(r=>r.condition===key&&r.contrast===state.word).sort((a,b)=>a.depth-b.depth).map(r=>[r.depth,lexValue(r)]),i));
    const depthAxis={xmin:0,xmax:last,ticks:[0,...[.25,.5,.75].map(f=>Math.round(f*last)),last]};
    if(state.metric==="concordance")Object.assign(depthAxis,{min:0,max:100});
    chart("B",state.word+" through "+models[state.model],"Lines follow completed decoder blocks in a training-oriented anchor frame. A gap marks a cut with no resolved training axis.",lines,
      "Completed decoder blocks",({gap_sd:"Sense gap (SD)",concordance:"Concordance (%)",n_modes:"Peak count"})[state.metric],depthAxis);
  }
  const surface = surfaceRows(study);
  peakSurface(study, surface);
  renderPeakStability(study);
  const kinds=[["depth","Layer observations"],["surface","Both models · peak surfaces"],["density","Terminal density grid"],["endpoints","Endpoint and option order"],["logits","Final token logits"],["crossings","Format × clue pairs"],["resampling","Crossed resampling"],["deletions","Single-unit deletions"]];
  if (state.cond === "both") kinds.push(["stability", "Both models · deletion stability"]);
  else if (tableModes.lexical === "stability") tableModes.lexical = "surface";
  const base=[col("model"),col("contrast"),col("condition","Condition",stateLabels)];
  if(tableModes.lexical==="depth") {
    table(kinds,"Selected anchor and condition", [...base,col("bandwidth"),col("depth","Cut"),col("eligible","Resolved",bool),
      col("gap_sd","Signed gap (SD)"),col("concordance","Correct order",percent),col("n_modes","Peaks"),col("associated","Sense match",bool)],
      selected.filter(r=>r.condition===state.cond&&r.contrast===state.word).sort((a,b)=>a.depth-b.depth));
  } else if(tableModes.lexical==="surface") {
    table(kinds,`${state.word} · both models across all bandwidths`, [col("model","Decoder",v=>models[v]),
      col("contrast","Anchor"),col("condition","Condition",stateLabels),col("bandwidth","Bandwidth (SD)"),
      col("depth","Native cut"),col("depth_fraction","Cut / final cut"),col("eligible","Resolved",bool),
      col("n_modes","Peaks"),col("associated","Sense match",bool),col("gap_sd","Signed gap (SD)"),
      col("concordance","Concordance",percent)],surface);
  } else if (tableModes.lexical === "stability") {
    const records = Object.keys(study.models).flatMap(model => {
      const panel = selectedAudit(model);
      return panel.cells.map(c => {
        const record = {model, contrast: state.word, condition: state.cond, depth: c.depth, bandwidth: c.bandwidth, full: c.full};
        for (const [unit, mask] of [["format", c.drop_family], ["clue", c.drop_clue], ["joint", c.drop_joint]]) {
          const count = omissionCount(mask);
          record[unit + "_matched"] = count.matched;
          record[unit + "_eligible"] = count.eligible;
        }
        return record;
      });
    });
    const counts = ["format", "clue", "joint"].flatMap(unit =>
      [col(unit+"_matched",unit+" · yes"), col(unit+"_eligible",unit+" · eligible")]);
    table(kinds, state.word+" · double-holdout deletion stability", [col("model","Decoder",v=>models[v]),
      col("contrast","Anchor"),col("condition","Condition",stateLabels),col("depth","Native cut"),
      col("bandwidth","Bandwidth (SD)"),col("full","Full match",bool),...counts], records);
  } else if(tableModes.lexical==="density") {
    table(kinds,"Registered kernel density and qualifying peaks",[...base,col("bandwidth"),col("depth"),col("coordinate","Training PC1 (SD)"),
      col("density","Density (per SD)"),col("peak","Qualifying peak",bool)],
      grid.map((x,i)=>({model:state.model,contrast:state.word,condition:state.cond,bandwidth:state.width,depth:last,
        coordinate:x,density:density?.[i]??null,peak:curve.eligible?modes.has(x):null})));
  } else if(tableModes.lexical==="endpoints") {
    table(kinds,"Endpoint measurements across conditions",[...base,col("gap_sd","Gap (SD)"),col("matched_pairs","Matched pairs"),col("concordance","Correct order",percent),
      col("order_flip_count","Order flips"),col("order_pairs","Order pairs"),col("mean_abs_order_shift","Mean |order shift| (nats)"),col("accuracy","Pair accuracy",percent)],END);
  } else if(tableModes.lexical==="logits") {
    const key=state.study+"/"+state.model;
    if(!lexicalLogits[key])lexicalLogits[key]=decodeBytes(study.logits[state.model]);
    const logits=lexicalLogits[key],tokens=study.choices[state.word].map(t=>t.trim()),rows=[];
    study.cases.forEach((r,i)=>{
      if(r.contrast!==state.word||r.condition!==state.cond)return;
      const a=logits[2*i],b=logits[2*i+1];
      rows.push({...r,model:state.model,first_option:tokens[r.order],target:tokens[r.sense],
        token0:tokens[0],token1:tokens[1],logit0:a,logit1:b,intended_margin:(1-2*r.sense)*(a-b)});
    });
    table(kinds,"Final candidate logits for each original prompt",[...base,col("id"),col("family","Format"),col("clue","Clue"),
      col("target","Target"),col("first_option","First option"),col("token0"),col("token1"),col("logit0",tokens[0]+" logit"),
      col("logit1",tokens[1]+" logit"),col("intended_margin","Intended margin (nats)"),col("text","Prompt")],rows);
  } else if(tableModes.lexical==="crossings") {
    const units=endpoint.family_ids.flatMap((family,i)=>endpoint.clue_ids.map((clue,j)=>({
      model:state.model,contrast:state.word,condition:state.cond,family,clue,clue_sense0:study.clues[state.word][clue][0],clue_sense1:study.clues[state.word][clue][1],oriented_gap_sd:endpoint.gaps_by_family_clue?.[i]?.[j]??null})));
    table(kinds,"One matched sense pair per format and clue",[...base,col("family","Format"),col("clue","Clue index"),
      col("oriented_gap_sd","Signed gap (training SD)"),col("clue_sense0","First sense clue"),col("clue_sense1","Second sense clue")],units);
  } else if(tableModes.lexical==="resampling") {
    const records=END.map(e=>({...e,lo:e.bootstrap_95?.[0],hi:e.bootstrap_95?.[1],
        family_sign:e.sign_reference?.family.p_two_sided,clue_sign:e.sign_reference?.clue.p_two_sided}));
    table(kinds,"Crossed bootstrap and single-factor sign references",[...base,col("gap_sd","Gap (SD)"),col("lo","Lower 95% (SD)"),
      col("hi","Upper 95% (SD)"),col("bootstrap_assignments","Crossed draws"),col("family_sign","Format sign p"),col("clue_sign","Clue sign p")],records);
  } else {
    const rec=[];
    for(const [factor,key] of [["Format","drop_family"],["Clue pair","drop_clue"]]){
      for(const [unit,survives] of Object.entries(endpoint[key]))rec.push({model:state.model,contrast:state.word,condition:state.cond,
        bandwidth:study.primary_bandwidth,factor,unit,survives});
    }
    table(kinds,"Peak checks after dropping one unit at "+study.primary_bandwidth+" SD",
      [...base,col("bandwidth"),col("factor","Factor"),col("unit","Omitted unit"),col("survives","Sense match",bool)],rec);
  }
  get("method").textContent=studyLabels[state.study]+" use "+study.contrasts.length+" anchors and "+study.cases.length+" prompts. Presentation formats and paired lexical clues are separate crossed factors. A training-only PCA axis and a training-only sign orient each contrast. Each anchor contributes one state before the answer options appear. Swapping the option order supplies a paired perturbation of the final cue logits. Cells from one fitted model share its parameters and training frame.";
}
function donorView() {
  const study=D.donors, m=study.models[state.model];
  select("Decoder","model",Object.entries(models));select("Anchor","donorWord",[["all","All anchors"],...options(D.lexical.contrasts)]);
  select("Donor component","part",Object.entries(parts));
  const rows=m.rows.filter(r=>r.contrast===state.donorWord), sp=m.specificity.filter(r=>r.contrast===state.donorWord);
  const chosen=sp.filter(r=>r.part===state.part).sort((a,b)=>a.depth-b.depth),last=chosen.at(-1);
  cards([[fixed(last.mean),"Terminal opposite minus same donor (nats)"],[fixed(last.family_delete[0])+" to "+fixed(last.family_delete[1]),"Terminal delete-one-format means (nats)"],
    [fixed(last.clue_delete[0])+" to "+fixed(last.clue_delete[1]),"Terminal delete-one-clue means (nats)"]]);
  const cmp=[["same_"+state.part,"Same-sense donor"],["opposite_"+state.part,"Opposite-sense donor"],["sham","Identity sham"]];
  chart("A","Change in intended margin","Each intervention enters at one measured cut and propagates through all remaining blocks. The orientation is always the recipient’s intended token minus its foil.",
    cmp.map(([arm,label],i)=>series(label,rows.filter(r=>r.arm===arm).sort((a,b)=>a.depth-b.depth).map(r=>[r.depth,r.mean_delta]),i)),
    "Edited residual cut","Final margin change (nats)",{ticks:m.cuts});
  chart("B","Donor specificity and deletion checks","The solid line compares opposite- and same-sense donors. Envelopes are shown by their lower and upper limits when a whole format or a whole clue is omitted. These ranges describe sensitivity to the observed units.",
    [["Mean",r=>r.mean],["Format low",r=>r.family_delete[0]],["Format high",r=>r.family_delete[1]],["Clue low",r=>r.clue_delete[0]],["Clue high",r=>r.clue_delete[1]]].map(([label,fn],i)=>series(label,chosen.map(r=>[r.depth,fn(r)]),i)),
    "Edited residual cut","Donor contrast (nats)",{ticks:m.cuts});
  const kinds=[["specificity","Paired donor contrast"],["arms","Intervention arms"],["families","Individual formats"],["omissions","Whole-unit deletions"]];
  const base=[col("model"),col("contrast"),col("depth","Cut")];
  if(tableModes.donors==="specificity"){
    table(kinds,parts[state.part]+" donor specificity",[...base,col("part"),col("mean","Mean (nats)"),col("family_lo","Format low"),col("family_hi","Format high"),col("clue_lo","Clue low"),col("clue_hi","Clue high")],
    chosen.map(r=>({...r,model:state.model,family_lo:r.family_delete[0],family_hi:r.family_delete[1],clue_lo:r.clue_delete[0],clue_hi:r.clue_delete[1]})));
  }else if(tableModes.donors==="families"){
    table(kinds,"Within-format donor contrast",[...base,col("part"),col("family","Format"),col("mean","Opposite minus same (nats)")],
      chosen.flatMap(r=>Object.entries(r.family_means).map(([family,mean])=>({model:state.model,contrast:state.donorWord,depth:r.depth,part:r.part,family,mean}))));
  }else if(tableModes.donors==="omissions"){
    const omitted=chosen.flatMap(r=>[["format",r.family_delete_means],["clue",r.clue_delete_means]].flatMap(([factor,means])=>
      Object.entries(means).map(([unit,mean])=>({model:state.model,contrast:state.donorWord,depth:r.depth,part:r.part,factor,unit,mean}))));
    table(kinds,"Specificity after dropping one unit",[...base,col("part"),col("factor","Factor removed"),col("unit","Omitted unit"),col("mean","Remaining mean (nats)")],omitted);
  }else{
    table(kinds,"Opposite, same and sham arms",[...base,col("arm","Arm"),col("n","Evaluated edits"),col("mean_delta","Signed change (nats)"),col("mean_abs_delta","Absolute change (nats)"),col("flip_rate","Pair reversals",percent)],
      rows.filter(r=>cmp.some(([a])=>a===r.arm)).map(r=>({...r,model:state.model})));
  }
  get("method").textContent="Matched donors share anchor, format and option order with the recipient. Comparing opposite and same senses controls the alternative clue assignment. A clue deletion removes its uses by both recipients and donors. The equal-norm fiber comparison scales the two displacement vectors to their smaller length, retaining their directions. The five measured cuts are native to each model.";
}
const cohortName={original:"Original",replication:"Replication",interchange:"Interchange",generalization:"Generalization",confirmation:"Confirmation"};
state.comparator="ordinary";state.cohort=D.seeds.fresh;
function seedView(){
  const study=D.seeds,order=study.cohort_order,c=study.comparisons[state.comparator];
  select("Comparison objective","comparator",[["ordinary","Ordinary training"],["shuffled","Shuffled targets"]]);
  select("Training cohort","cohort",order.map(k=>[k,cohortName[k]]));
  const chosen=c.cohorts[state.cohort],pooled=c.pooled;
  cards([[fixed(100*chosen.mean,2)+" pp","Selected cohort mean accuracy difference"],
         [fixed(100*pooled.mean,2)+" pp","Pooled paired mean across "+pooled.n+" seeds"],
         [fixed(c.fresh_holm_p,4),"Holm-adjusted p for the fresh comparison"]]);
  chart("A","Paired accuracy across cohorts","The points give cohort means and their whole-seed bootstrap interval endpoints. The cohorts have distinct seed rosters and share the evaluation corpus.",
    [["Mean",c=>c.mean],["Lower 95%",c=>c.bootstrap_95[0]],["Upper 95%",c=>c.bootstrap_95[1]]].map(([l,f],i)=>series(l,order.map((k,j)=>[j,100*f(c.cohorts[k])]),i)),
    "Training cohort","Accuracy gain (pp)",{ticks:order.map((_,j)=>j),tickLabels:order.map(k=>cohortName[k].slice(0,5)+".")});
  const items=Object.entries(chosen.seed_differences).sort((a,b)=>Number(a[0])-Number(b[0]));
  chart("B",cohortName[state.cohort]+" seed differences","Each point retains one matched initialization and minibatch schedule. The displayed order is by seed identifier.",[series("Field minus "+state.comparator,items.map(([k,v],j)=>[j,100*v]),0)],
    "Paired seed identifier","Accuracy difference (pp)",{ticks:items.map((_,i)=>i),tickLabels:items.map(([k])=>k),sparseTicks:true});
  const kinds=[["cohorts","Cohort summaries"],["seeds","Paired seed differences"],["omission","Delete-one-cohort means"]];
  if (state.cohort===study.fresh) kinds.push(["trajectory","Paired accuracy and discrepancy by update"]);
  else if (tableModes.seeds==="trajectory") tableModes.seeds="seeds";
  if (tableModes.seeds==="trajectory") {
    table(kinds, "Within-seed changes over training",
      [col("comparator"),col("cohort"),col("seed","Seed"),col("step","Optimizer update"),col("correct_difference","Change in correct answers"),
       col("mmd2_difference","Change in squared MMD",x=>fixed(x,5))],
      c.trajectory.map(row=>({comparator:state.comparator,cohort:state.cohort,...row})));
  } else if(tableModes.seeds==="cohorts"){
    table(kinds,"Paired cohort summaries",[col("comparator"),col("cohort","Cohort"),col("n","Seeds"),col("mean","Mean (pp)",x=>fixed(100*x,3)),col("lo","Lower 95% (pp)",x=>fixed(100*x,3)),col("hi","Upper 95% (pp)",x=>fixed(100*x,3))],
      order.map(k=>({comparator:state.comparator,cohort:k,...c.cohorts[k],lo:c.cohorts[k].bootstrap_95[0],hi:c.cohorts[k].bootstrap_95[1]})));
  }else if(tableModes.seeds==="seeds"){
    table(kinds,"Individual paired training seeds",[col("comparator"),col("cohort"),col("seed","Seed"),col("difference","Accuracy difference (pp)",x=>fixed(100*x,3))],
      items.map(([seed,difference])=>({comparator:state.comparator,cohort:state.cohort,seed,difference})));
  }else{
    table(kinds,"Mean after dropping each cohort",[col("comparator"),col("omitted","Omitted cohort"),col("mean","Remaining mean (pp)",x=>fixed(100*x,3))],
      order.map(k=>({comparator:state.comparator,omitted:k,mean:c.omit_cohort[k]})));
  }
  get("method").textContent="These are separate, newly initialized small decoders. A seed is the paired unit for objective comparisons. The fixed held-out prompts contribute to each accuracy, and the cohort omission keeps all seeds in an included cohort. The trajectory table gives the change in the number correct and the change in squared MMD. The remaining tables report accuracy differences in percentage points and export them as fractions.";
}
function decodeBytes(input, bytes=4) {
  const raw = Uint8Array.from(atob(input), char=>char.charCodeAt(0));
  const dv=new DataView(raw.buffer);
  const values=bytes===8?new Float64Array(raw.length/8):new Float32Array(raw.length/4);
  for(let i=0;i<values.length;i++)values[i]=bytes===8?dv.getFloat64(8*i,true):dv.getFloat32(4*i,true);
  return values;
}
function caseSelect(id,label,values,selected,callback){
  const wrap=tag("label",label),select=tag("select");select.id=id;
  for (const [value,name] of values){const opt=tag("option",name);opt.value=String(value);select.append(opt);}
  select.value=String(selected);
  select.addEventListener("change",()=>{callback(Number(select.value));casePanel(id);});wrap.append(select);get("case-controls").append(wrap);
}
function casePanel(focus){
  const replicate=state.view==="replication";
  get("case-panel").hidden=!replicate && state.view!=="donors";
  if(get("case-panel").hidden)return;
  const study=replicate?D.replication:D;
  const roster=replicate?study:D.lexical;
  const part=replicate?state.repPart:state.part;
  const chosenWord=replicate?state.repWord:state.donorWord;
  const model=study.donors.models[state.model], src=study.case_logits[state.model];
  const cacheKey=state.view+"/"+state.model;
  if(!unpacked[cacheKey])unpacked[cacheKey]={intact:decodeBytes(src.intact),edited:decodeBytes(src.edited)};
  const {intact,edited}=unpacked[cacheKey], available=[];
  src.receivers.forEach((row,i)=>{if(chosenWord==="all"||roster.cases[row].contrast===chosenWord)available.push(i);});
  if(!available.includes(activeCase.index))activeCase.index=available[0];
  const i=activeCase.index,rId=src.receivers[i],r=roster.cases[rId],pairs=src.donors[i],k=activeCase.donor;
  const [sameId,oppId]=pairs[k],s=roster.cases[sameId],o=roster.cases[oppId],c=activeCase.ordinal,choices=roster.choices[r.contrast].map(t=>t.trim());
  get("case-controls").replaceChildren();
  caseSelect("case-receiver","Receiver prompt",available.map(i=>[i,roster.cases[src.receivers[i]].id]),i,v=>{activeCase.index=v;activeCase.donor=0;});
  caseSelect("case-alternative","Alternative clue index",pairs.map(([idx],j)=>[j,roster.cases[idx].clue]),k,v=>{activeCase.donor=v;});
  caseSelect("case-cut","Edited residual cut",model.cuts.map((d,j)=>[j,d]),c,v=>{activeCase.ordinal=v;});
  get("case-target").textContent="Recipient target: "+choices[r.sense]+". Positive paired margins favor this target. Both columns retain their canonical token identity when the displayed answer order changes.";
  const holder=get("case-text");holder.replaceChildren();
  for(const [label,row] of [["Receiver",r],["Same-sense donor",s],["Opposite-sense donor",o]]){const item=tag("div");item.append(tag("b",label+" · "+row.id),tag("p",row.text));holder.append(item);}
  const arms=study.donors.arms, stride=arms.length-1;
  const origin=(i*model.cuts.length+c)*src.slots*2;
  const observations=[["Intact",intact[2*rId],intact[2*rId+1]]];
  for(const arm of ["same_"+part,"opposite_"+part,"sham"]){
    const slot=arm==="sham"?src.slots-1:k*stride+arms.indexOf(arm);
    observations.push([arm,edited[origin+2*slot],edited[origin+2*slot+1]]);
  }
  const sign=1-2*r.sense,base=observations[0],baseMargin=sign*(base[1]-base[2]);
  const tab=tag("table"),thead=tag("thead"),head=tag("tr"),tbody=tag("tbody");
  for(const h of ["Edit",...choices.map(v=>v+" logit"),"Intended margin (nats)","Change (nats)"]){const th=tag("th",h);th.scope="col";head.append(th);}thead.append(head);
  caseCSV=[["model","receiver","same_donor","opposite_donor","cut","arm","first_token","second_token","first_logit","second_logit","intended_margin","change"]];
  observations.forEach(([arm,a,b])=>{const margin=sign*(a-b),row=tag("tr"),h=tag("th",arm);h.scope="row";row.append(h);
    for(const x of [a,b,margin,margin-baseMargin])row.append(tag("td",fixed(x,4)));
    caseCSV.push([state.model,r.id,s.id,o.id,model.cuts[c],arm,...choices,a,b,margin,margin-baseMargin]);tbody.append(row);});
  tab.append(thead,tbody);get("case-table").replaceChildren(tab);
  if(focus)get(focus)?.focus({preventScroll:true});
}
function render(focus) {
  get("controls").replaceChildren();
  get("peak-surface").hidden = state.view !== "lexical";
  get("peak-stability").hidden = state.view !== "lexical" && state.view !== "replication";
  document.querySelectorAll(".tabs button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.view===state.view)));
  ({lexical,donors:donorView,seeds:seedView,budget:budgetView,"training-weights":trainingWeightsView,"training-transfer":trainingTransferView,replication:replicationView})[state.view]();casePanel();
  if(focus)get(focus)?.focus({preventScroll:true});
}
document.querySelectorAll(".tabs button").forEach(b=>b.addEventListener("click",()=>{state.view=b.dataset.view;history.replaceState(null,"","#"+state.view);render();}));
get("surface-mode").addEventListener("change", () => {
  surfaceMode = get("surface-mode").value;
  render("surface-mode");
});
get("stability-download").addEventListener("click", () => state.view==="replication" ? downloadReplicationPeaks() : downloadStability());
get("surface-table").addEventListener("click", () => {
  tableModes.lexical = state.cond === "both" && surfaceMode === "joint" ? "stability" : "surface";
  render();
  get("table").focus();
});
get("tableKind").addEventListener("change",()=>{tableModes[state.view]=get("tableKind").value;render("tableKind");});
function downloadTable(records,filename){
  const raw=records.map(r=>r.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(",")).join("\r\n");
  const url=URL.createObjectURL(new Blob([raw],{type:"text/csv;charset=utf-8"})),a=tag("a");
  a.href=url;a.download=filename;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
get("download").addEventListener("click",()=>downloadTable(csv,"semweft-"+(state.view==="lexical"?state.study:state.view)+"-"+tableModes[state.view]+".csv"));
get("case-download").addEventListener("click",()=>downloadTable(caseCSV,state.view==="replication" ? "semweft-replication-donor-case.csv" : "semweft-donor-case.csv"));
Object.entries(D.sources).forEach(([file,sha])=>{const row=tag("p");row.append(tag("code",file+" · SHA-256 "+sha));get("sources").append(row);});
let previousWidth=window.innerWidth,resizeTimer;
window.addEventListener("resize",()=>{
  if(previousWidth===window.innerWidth)return;
  previousWidth=window.innerWidth;clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>render(),100);
});
render();
