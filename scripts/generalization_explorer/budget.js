function budgetView() {
  const study = D.budget;
  select("Reference objective","comparator",Object.keys(study.comparisons).map(x=>[x,stateLabels(x)]));
  const ref = state.comparator, record = study.comparisons[ref], steps = study.updates;
  const seeds = study.fresh;
  const gain = (id,j) => 100*record.paired_counts[id][j]/study.evaluated;
  const meanAt = j => seeds.reduce((sum,id)=>sum+gain(id,j),0)/seeds.length;
  cards([[fixed(100*record.mean,2)+" pp","Mean gain averaged over update budget"],
         [fixed(100*record.endpoint_mean,2)+" pp","Mean gain at the final saved update"],
         [fixed(record.holm_p,4),"Holm-adjusted seed sign reference"]]);
  chart("A","When the accuracy gain develops",
    "The line joins the saved checkpoints. Horizontal distance is proportional to optimizer updates.",
    [series("Mean field minus "+ref,steps.map((t,j)=>[t,meanAt(j)]),0)],"Optimizer updates","Mean accuracy gain (pp)",
    {ticks:[steps[0],steps[Math.floor(steps.length/2)],steps[steps.length-2],steps.at(-1)]});
  const positions = seeds.map((_,j)=>j);
  const x = (id,j) => [j,100*record.numerators[id]/record.denominator];
  chart("B","Seed-level agreement between summaries",
    "Each position compares the same two trained decoders over the full budget and at the endpoint.",
    [{...series("Update-budget mean",seeds.map(x),0),pointsOnly:true},
     {...series("Endpoint",seeds.map((id,j)=>[j,gain(id,steps.length-1)]),1),pointsOnly:true}],
    "Paired seed","Accuracy gain (pp)",{ticks:positions,tickLabels:seeds,sparseTicks:true});
  const cols = [col("reference"),col("seed","Seed"),col("step","Update"),col("correct","Change in correct answers"),
                col("evaluated","Evaluation cases"),col("weight","Normalized integration weight",v=>fixed(v,5))];
  const total = record.weights.reduce((a,b)=>a+b,0);
  table([["updates","Paired observations by seed and update"]],"Measured checkpoints and budget weights",cols,
        seeds.flatMap(seed=>steps.map((step,j)=>({reference:ref,seed,step,correct:record.paired_counts[seed][j],
                                                  evaluated:study.evaluated,weight:record.weights[j]/total}))));
  get("method").textContent="Each seed supplies an entire paired learning curve. The integration weights reflect the spacing of the saved updates. The percentile interval and exact sign reference both use whole seeds.";
}
