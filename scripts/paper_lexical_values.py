"""Typeset the crossed lexical replication from its compact measurement records."""
import json

from paper_intervals import bootstrap_key

INPUTS = ["data/lexical_design.json","evidence/lexical_results.json","evidence/lexical_manifest.json",
          "evidence/lexical_observations.npz", "evidence/lexical_registration.json"]


def values(root):
    design = json.loads((root/INPUTS[0]).read_bytes())
    data = json.loads((root/INPUTS[1]).read_bytes())
    raw = json.loads((root/INPUTS[2]).read_bytes())
    joint = {m:[r for r in data["endpoints"] if r["model"]==m and r["condition"]=="both"] for m in data["models"]}
    contrasts = data["contrasts"]
    qbat = next(r for r in joint["qwen"] if r["contrast"]=="bat")
    interval = bootstrap_key([qbat])
    all_rows = data["endpoints"]
    out = dict(LEX_N=f'{data["prompts"]:,}', LEX_FAMILIES=len(design["families"]), LEX_WORDS=len(contrasts),
               LEX_TRAIN_CLUES=len(design["train_clues"]), LEX_HELD_CLUES=len(design["held_clues"]),
               LEX_CLAUSES=sum(2*len(pairs) for pairs in design["clues"].values()),
               LEX_WIDTH=data["primary_bandwidth"], LEX_SETTINGS=f'{len(data["cells"]):,}',
               LEX_BOOT=f'{qbat["bootstrap_assignments"]:,}', LEX_MASKS=qbat["sign_reference"]["family"]["assignments"],
               LEX_P=f'{qbat["sign_reference"]["family"]["p_two_sided"]:.3f}',
               LEX_BATG=f'{qbat["gap_sd"]:.2f}', LEX_BATL=f'{qbat[interval][0]:.2f}',
               LEX_BATH=f'{qbat[interval][1]:.2f}', LEX_BATA=qbat["n_modes"],
               LEX_BATR=int(qbat["matched_pairs"]*qbat["concordance"]), LEX_BATN=qbat["matched_pairs"],
               LEX_ROBUST=sum(all(next(r for r in joint[m] if r["contrast"]==term)["robust"] for m in joint)
                              for term in contrasts),
               LEX_ANCHOR_MAX=max(v["max_anchor_difference_by_order"] for v in raw["models"].values()))
    for m,group in joint.items():
        key="LEX_"+m.upper()+"_"
        n=sum(r["order_pairs"] for r in group)
        out.update({key+nme:value for nme,value in {
            "ALIGNED":int(sum(r["concordance"]*r["matched_pairs"] for r in group)),
            "PAIRS":sum(r["matched_pairs"] for r in group), "FLIPS":sum(r["order_flip_count"] for r in group),
            "ORDER_N":n,"CORRECT":sum(r["correct"] for r in group),"EVAL":2*n,
            "ABSHIFT":f'{sum(r["mean_abs_order_shift"]*r["order_pairs"] for r in group)/n:.3f}',
            "CENTER":f'{sum(r["mean_abs_order_center"]*r["order_pairs"] for r in group)/n:.3f}',
            "TIES":sum(r["tie_count"] for r in group)}.items()})
    labels=dict(calibration="Fitted / fitted",family="New / fitted",clue="Fitted / new",both="New / new")
    table=[]
    for cond in data["conditions"]:
        permodel=[[r for r in all_rows if r["condition"]==cond and r["model"]==m] for m in ("qwen","smol")]
        stats=[(sum(r["robust"] for r in group), sum(r["order_flip_count"] for r in group),
                sum(r["order_pairs"] for r in group)) for group in permodel]
        table.append(f'| {labels[cond]} | {stats[0][0]}/{len(contrasts)} | {stats[1][0]}/{len(contrasts)} | '
                     f'{stats[0][1]}/{stats[0][2]} | {stats[1][1]}/{stats[1][2]} |')
    out["LEX_TABLE"]="\n".join(table)
    return {k:str(v) for k,v in out.items()}
