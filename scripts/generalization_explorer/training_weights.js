let weightBytes;
function trainingWeightsView(){
  const d=D.weight_study, material=D.training_transfer;
  weightBytes ??= {winner:Uint8Array.from(atob(d.winners), c=>c.charCodeAt(0)),margin:decodeBytes(d.margins)};
  state.weightPanel ??= "new";state.weightDose ??= d.weights[1];
  state.weightSeed ??= d.seeds[0];state.weightStep ??= d.updates.at(-1);
  select("Held frames","weightPanel",[["new","New grammar"],["legacy","Legacy grammar"]]);
  select("Auxiliary coefficient","weightDose",options(d.weights),true);
  select("Training seed","weightSeed",options(d.seeds),true);
  select("Optimizer update","weightStep",options(d.updates),true);
  const panel=d.panels[state.weightPanel],dose=d.weights.indexOf(state.weightDose),row=panel.curves[dose];
  const t=d.updates.indexOf(state.weightStep),s=d.seeds.indexOf(state.weightSeed);
  cards([[fixed(100*row.field_gain.mean,2)+" pp","True-label gain over ordinary"],
         [fixed(100*row.shuffled_gain.mean,2)+" pp","Shuffled gain over ordinary"],
         [fixed(100*row.specificity.mean,2)+" pp","Benefit of correct field labels"],
         [String(panel.evaluated),"Fixed evaluation cases"]]);
  chart("A","Benefit of labels across auxiliary weights",
      "Lines give update-integrated true-minus-shuffled accuracy on each panel. Each point weights seeds equally.",
      Object.entries(d.panels).map(([p,rec],j)=>series(p==="new"?"New frames":"Legacy frames",
        rec.curves.map(r=>[r.weight,100*r.specificity.mean]),j)),
      "Auxiliary coefficient","True − shuffled (pp)",{ticks:d.weights});
  const ids=[0,1+2*dose,2+2*dose],labels=["Zero weight","True labels","Shuffled labels"];
  chart("B","Learning under the selected coefficient",
        "The curves show mean full-vocabulary accuracy across seeds on the selected held frames.",
        ids.map((arm,j)=>series(labels[j],d.updates.map((step,k)=>[step,
          100*panel.correct_counts.reduce((acc,cube)=>acc+cube[arm][k],0)/(d.seeds.length*panel.evaluated)]),j)),
        "Optimizer updates","Accuracy (%)",{ticks:[d.updates[0],...d.updates.slice(-3)]});
  const modes=[["items","Individual vocabulary decisions"],["seeds","Paired seed changes"]];
  if(tableModes[state.view]==="seeds"){
    const rows=panel.adjacent.flatMap(r=>d.seeds.map(seed=>({panel:state.weightPanel,seed,low:r.low,high:r.high,
         shift_pp:100*r.numerators[String(seed)]/r.denominator})));
    table(modes,"Change in label-specific accuracy by seed",[col("panel"),col("seed","Training seed"),col("low","Lower weight"),col("high","Higher weight"),col("shift_pp","Paired change (pp)")],rows);
  }else{
    const rows=material.items.flatMap((item,i)=>{
      if(item.panel!==state.weightPanel)return [];
      const record={panel:item.panel,seed:state.weightSeed,step:state.weightStep,weight:state.weightDose,
         family:item.family,prefix:item.prefix.map(id=>material.vocab[id]==="\n"?"↵":material.vocab[id]).join(" "),target:material.vocab[item.target]};
      ids.forEach((arm,j)=>{
        const k=((s*d.arms.length+arm)*d.updates.length+t)*material.items.length+i,name=["zero","field","shuffled"][j];
        record[name]=material.vocab[weightBytes.winner[k]];
        record[name+"_margin"]=weightBytes.margin[k];
      });return [record];
    });
    table(modes,"Measured choices at the selected checkpoint",[col("panel"),col("seed"),col("step"),col("weight"),
      col("family","Frame"),col("prefix","Input token stream"),col("target","Target"),col("zero","Ordinary"),
      col("field","True labels"),col("shuffled","Shuffled"),col("zero_margin"),col("field_margin"),col("shuffled_margin")],rows);
  }
  get("method").textContent="Coefficients change training, so every nonzero objective was fitted independently. The zero arm is shared within each seed. Margins in the CSV are target minus highest other vocabulary logit in nats. Changes in true-minus-shuffled gain between adjacent weights are paired by seed; Holm adjustment applies to the two registered new-panel tests.";
}
