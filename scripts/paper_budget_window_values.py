"""Generate printed comparisons from measured training trajectories and terminal windows."""
from decimal import Decimal
import json

from paper_metadata_values import model_names

INPUTS = ("evidence/budget_results.json","evidence/decision_windows.json","data/publication.yaml","data/causal_protocol.json")


def values(root):
    seeds = json.loads((root/INPUTS[0]).read_bytes())
    windows = json.loads((root/INPUTS[1]).read_bytes())
    names = model_names(root)
    data = dict(BUD_N=str(len(seeds["fresh"])), BUD_POOL=str(seeds["pooled_n"]),
                BUD_FITS=str(seeds["verification"]["fresh_fits"]), BUD_RELOAD=str(seeds["verification"]["fresh_checkpoints_reloaded"]),
                BUD_UPDATES=", ".join(f"{t:,}" for t in seeds["updates"]),BUD_EVAL=str(seeds["evaluated"]))
    budget_table = []
    for ref, r in seeds["comparisons"].items():
        label = "BUD_"+ref.upper()+"_"
        def pp(v):
            return f"{Decimal(str(v)) * 100:+.2f}"
        lo,hi = r["bootstrap_95"]
        for key,val in (("GAIN",pp(r["mean"])),("END",pp(r["endpoint_mean"])),("P",f"{r['holm_p']:.4f}")):
            data[label+key]=val
        budget_table.append(f"| {ref} | {pp(r['mean'])} | {pp(lo)} to {pp(hi)} | {r['holm_p']:.4f} | "
                            f"{pp(r['endpoint_mean'])} | {r['same_sign_as_endpoint']}/{r['n']} | {pp(r['pooled_endpoint']['mean'])} |")
    data["BUD_TABLE"]="\n".join(budget_table)
    table=[]
    totals={k:0 for k in ("n","positive","between_only","sampled_concordance","sampled_comparisons")}
    for model, name in names.items():
        for word in windows["words"]:
            r = windows["models"][model][word]
            table.append(f"| {name['short']} | *{word}* | {r['n']} | {r['positive']} | {r['between_only']} | {100*r['mean_length']:.2f}% |")
            for key in totals:
                totals[key]+=r[key]
    data.update(WINDOW_TABLE="\n".join(table),WINDOW_N=f"{totals['n']:,}",WINDOW_POS=str(totals["positive"]),
                WINDOW_HIDDEN=str(totals["between_only"]),WINDOW_SAMPLE=f"{totals['sampled_comparisons']:,}",
                WINDOW_MATCH=f"{totals['sampled_concordance']:,}")
    return data
