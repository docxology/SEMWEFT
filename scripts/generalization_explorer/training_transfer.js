let transferArrays;
function trainingTransferView() {
  const d=D.training_transfer;
  if (!transferArrays) {
    transferArrays={winners:Uint8Array.from(atob(d.winners),c=>c.charCodeAt(0)),margins:decodeBytes(d.margins)};
  }
  const refs=Object.keys(d.comparisons);
  state.transferRef ??= refs[0];
  state.transferSeed ??= d.seeds[0];
  state.transferUpdate ??= d.updates.at(-1);
  state.transferPanel ??= "new";
  select("Reference objective","transferRef",refs.map(k=>[k,stateLabels(k)]));
  select("Seed for case table","transferSeed",options(d.seeds),true);
  select("Update for case table","transferUpdate",options(d.updates),true);
  select("Cases to inspect","transferPanel",[["new","New grammar frames"],["legacy","Legacy held frames"]]);
  const ref=state.transferRef, result=d.comparisons[ref];
  cards([[fixed(100*result.legacy.mean,2)+" pp","Field gain on legacy frames"],
         [fixed(100*result.new.mean,2)+" pp","Field gain on new frames"],
         [fixed(100*result.shift.mean,2)+" pp","New minus legacy budget gain"],
         [fixed(result.shift.holm_p,4),"Adjusted sign reference for change"]]);
  const address=(s,a,t,i)=>((s*d.arms.length+a)*d.updates.length+t)*d.items.length+i;
  const field=d.arms.indexOf("field"), control=d.arms.indexOf(ref);
  function meanGain(panel,t) {
    let change=0;
    d.items.forEach((item,i)=>{
      if(item.panel!==panel)return;
      for(let s=0;s<d.seeds.length;s++) {
        const correct=a=>Number(transferArrays.winners[address(s,a,t,i)]===item.target);
        change+=correct(field)-correct(control);
      }
    });
    return 100*change/(d.seeds.length*d.sizes[panel]);
  }
  chart("A","Where changing grammar changes the learning curve",
        "Each point averages the paired accuracy advantage over all seeds at a saved update. The lines join measured checkpoints.",
        ["legacy","new"].map((panel,j)=>series(panel==="legacy"?"Legacy frames":"New frames",
          d.updates.map((step,t)=>[step,meanGain(panel,t)]),j)),
        "Optimizer updates","Field gain (pp)",{ticks:[d.updates[0],...d.updates.slice(-3)]});
  const deleteOne=Object.entries(result.omit_new_family_shift);
  chart("B","Sensitivity to omitting a new family",
        "Each point gives the update-averaged change after dropping the indicated new grammar family. The legacy panel stays complete. The numbers follow the omission table.",
        [{...series("Leave one family out",deleteOne.map(([,v],j)=>[j+1,100*v]),0),pointsOnly:true},
         series("Complete panel",deleteOne.map((_,j)=>[j+1,100*result.shift.mean]),1)],
        "Omitted family","New minus legacy (pp)",{ticks:deleteOne.map((_,j)=>j+1)});
  const modes=[["items","Measured model choices"],["omissions","Family deletion sensitivity"]];
  if(tableModes[state.view]==="omissions"){
    table(modes,"Changes after omitting each family",
      [col("reference"),col("position","Position"),col("family","Omitted new family"),col("change_pp","Change (pp)")],
      deleteOne.map(([family,v],j)=>({reference:ref,position:j+1,family,change_pp:100*v})));
  } else {
    const s=d.seeds.indexOf(state.transferSeed), t=d.updates.indexOf(state.transferUpdate);
    const rows=d.items.flatMap((item,i)=>{
      if(item.panel!==state.transferPanel)return [];
      const prefix=item.prefix.map(id=>d.vocab[id]==="\n"?"↵":d.vocab[id]).join(" ");
      const row={panel:item.panel,seed:d.seeds[s],update:d.updates[t],family:item.family,prefix,
                 target:d.vocab[item.target]};
      d.arms.forEach((arm,a)=>{
        const pos=address(s,a,t,i);
        row[arm]=d.vocab[transferArrays.winners[pos]];
        row[arm+"_margin"]=transferArrays.margins[pos];
      });
      return [row];
    });
    table(modes,"Full-vocabulary decisions on the selected panel",
      [col("panel"),col("seed"),col("update"),col("family","Frame"),col("prefix","Input token stream"),col("target","Target"),
       ...d.arms.flatMap(a=>[col(a,stateLabels(a)),col(a+"_margin")])],rows);
  }
  get("method").textContent="Correct means the target won across the entire decoder vocabulary. Case CSVs include each target logit minus the best other logit in nats. Intervals resample paired seeds. The two registered change comparisons share a Holm adjustment.";
}
