/* Side-by-side prompt-set decisions and directly measured post-edit readouts. */
function replicationPanels() {
  const match = p => p.contrast === state.repWord && p.model === state.model;
  return [D.stability.panels.find(match), D.replication.peaks.panels.find(match)];
}

function downloadReplicationPeaks() {
  const records = replicationPanels().flatMap(panel => panel.cells.flatMap(c => stabilityMeasures(panel, c)));
  const keys = Object.keys(records[0]);
  downloadTable([keys, ...records.map(row => keys.map(key => row[key] ?? ""))],
    `semweft-${state.repWord}-${state.model}-prior-fresh-omissions.csv`);
}

function replicationView() {
  const study = D.replication, native = study.donors.models[state.model];
  const [prior, fresh] = replicationPanels(), terminal = fresh.cuts - 1;
  if (state.repCut >= terminal) state.repCut = -1;
  const cut = state.repCut < 0 ? terminal : state.repCut;
  select("Decoder", "model", Object.entries(models));
  select("Anchor and fresh target tokens", "repWord", Object.entries(study.choices).map(([w, tokens]) =>
    [w, w + " · " + tokens.map(t => t.trim()).join(" / ")]));
  select("Bandwidth (training SD)", "repWidth", options(study.peaks.bandwidths), true);
  select("Peak inspection cut", "repCut", Array.from({length:fresh.cuts}, (_, d) =>
    d === terminal ? [-1, d + " · terminal"] : [d, d === 0 ? "0 · embedding" : String(d)]), true);
  select("Donor component", "repPart", Object.entries(parts));

  const panels = [prior, fresh], labels = ["Prior prompts", "Fresh prompts"];
  const choiceLabel = choices => choices.map(t => t.trim()).join(" / ");
  const inspected = panels.map(p => p.cells.find(c => c.depth === cut && c.bandwidth === state.repWidth));
  const effects = native.specificity.filter(r => r.contrast === state.repWord && r.part === state.repPart)
    .sort((a,b) => a.depth-b.depth);
  cards([[bool(inspected[0].full), `Prior full sample · cut ${cut}`],
         [bool(inspected[1].full), `Fresh full sample · cut ${cut}`],
         [fixed(effects.at(-1).mean) + " nats", "Terminal opposite minus same donor"]]);
  const lines = panels.map((p,i) => {
    const cells = p.cells.filter(c => c.bandwidth === state.repWidth).sort((a,b) => a.depth-b.depth);
    return series(labels[i], cells.map(c => [c.depth, c.full === null ? null : omissionCount(c.drop_joint).matched]), i);
  });
  const total = fresh.family_ids.length * fresh.clue_ids.length;
  chart("A", `${state.repWord} · peak support across layers`,
    `At bandwidth ${state.repWidth} training SD, each point counts joint format and clue omissions retaining two sense-matched peaks, out of ${total}. Gaps mark undefined calibration scales. The vertical rule marks the cut selected below.`,
    lines, "Native decoder cut", "Passing omissions", {ticks:native.cuts, xmin:0,xmax:terminal,min:0,max:total,marker:cut});
  const arms = native.rows.filter(r => r.contrast === state.repWord);
  const choiceArms = [["same_"+state.repPart,"Same donor − intact"],["opposite_"+state.repPart,"Opposite donor − intact"],["sham","Sham − intact"]];
  const armSeries = choiceArms.map(([key,label],i) => series(label, arms.filter(r=>r.arm===key)
    .sort((a,b)=>a.depth-b.depth).map(r=>[r.depth,r.mean_delta]),i+1));
  chart("B", `${state.repWord} · ${parts[state.repPart].toLowerCase()} exchange`,
    "Each point is a fresh-prompt final intended-token margin after editing the indicated cut. Arm curves subtract the intact margin. The paired donor contrast subtracts same from opposite. Lines connect measured cuts.",
    [series("Opposite − same",effects.map(r=>[r.depth,r.mean]),0),...armSeries],
    "Edited native cut","Margin difference (nats)",{ticks:native.cuts});

  const priorDesign=D[prior.study];
  get("stability-download").hidden=false;
  get("stability-selection").textContent=`${models[state.model]} · ${state.repWord} · bandwidth ${state.repWidth} training SD. Each matrix uses its own held-out formats and clues. Clue numbers are local to each study.`;
  const matrices=tag("div", undefined, "stability-plots");
  panels.forEach((p,i)=>matrices.append(stabilityPanel(p, cut, state.repWidth, labels[i])));
  const content=get("stability-content");
  content.replaceChildren(matrices,tag("p",
    `Prior targets: ${choiceLabel(priorDesign.choices[state.repWord])}. Fresh targets: ${choiceLabel(study.choices[state.repWord])}. Yes means two peaks meet the sense-matching rule. A dash marks an undefined scale.`, "surface-note"));
  for (const [i, design] of [priorDesign, study].entries()) {
    const text=heldoutTexts(design,panels[i],state.repWord);
    text.querySelector("summary").textContent=labels[i]+" · formats and paired clues";
    content.append(text);
  }

  const kinds=[["effects","Donor contrasts and deletion ranges"],["omissions","Named donor omissions"],["arms","Signed changes and choice reversals"],["peaks","Layerwise peak matches"]];
  const ident={model:state.model,contrast:state.repWord};
  const base=[col("model"),col("contrast"),col("depth","Cut")];
  if(tableModes.replication==="effects") {
    table(kinds, "Opposite minus same donor at each measured cut", [...base,col("part","Component",p=>parts[p]),
      col("n","Donor pairs"),col("mean","Contrast (nats)"),col("family_low","Format low"),col("family_high","Format high"),
      col("clue_low","Clue low"),col("clue_high","Clue high"),col("joint_low","Joint low"),col("joint_high","Joint high")],
      effects.map(r=>({...ident,...r,family_low:r.family_delete[0],family_high:r.family_delete[1],
        clue_low:r.clue_delete[0],clue_high:r.clue_delete[1],joint_low:Math.min(...Object.values(r.exploratory_family_and_clue_delete)),
        joint_high:Math.max(...Object.values(r.exploratory_family_and_clue_delete))})));
  } else if(tableModes.replication==="omissions") {
    const omitted=effects.flatMap(r=>[["Format",r.family_delete_means],["Clue",r.clue_delete_means],
      ["Format + clue",r.exploratory_family_and_clue_delete]].flatMap(([factor,means])=>
      Object.entries(means).map(([identity,mean])=>({...ident,depth:r.depth,part:r.part,factor,identity,mean}))));
    table(kinds,"Remaining mean after each named donor omission",[...base,col("part","Component",p=>parts[p]),col("factor","Omitted"),
      col("identity","Format or clue ID"),col("mean","Contrast (nats)")],omitted);
  } else if(tableModes.replication==="arms") {
    table(kinds,"Fresh same, opposite and sham edits",[...base,col("arm","Arm"),col("n","Edits"),
      col("mean_delta","Signed change (nats)"),col("mean_abs_delta","Absolute change (nats)"),col("flip_count","Reversals"),
      col("flip_rate","Reversal rate",percent)],arms.filter(r=>choiceArms.some(([a])=>a===r.arm)).map(r=>({...ident,...r})));
  } else {
    const rec=panels.flatMap(p=>p.cells.filter(c=>c.bandwidth===state.repWidth).map(c=>({...ident,...c,study:p.study,
      format_yes:c.full===null?null:omissionCount(c.drop_family).matched,clue_yes:c.full===null?null:omissionCount(c.drop_clue).matched,
      joint_yes:c.full===null?null:omissionCount(c.drop_joint).matched})));
    table(kinds,"Full and deletion-sensitive peak matches",[col("study","Study"),...base,col("bandwidth","Width (SD)"),
      col("full","Full match",bool),col("format_yes","Format passes"),col("clue_yes","Clue passes"),col("joint_yes","Joint passes")],rec);
  }
  get("method").textContent="Anchor peaks use one pre-option state per sense and retained format–clue crossing. Fiber edits act at the later decision cue. Opposite and same donors share the recipient format, option order and alternative clue. Equal-length fiber edits use the shorter residual displacement. Dropping a clue removes its appearances as receiver or donor. Deletion ranges describe the observed prompt set.";
}
