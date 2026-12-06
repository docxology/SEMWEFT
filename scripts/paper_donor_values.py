"""Hydrate donor-study manuscript values from measured logits and checkable comparisons."""
import json

from paper_metadata_values import model_names

INPUTS = [
    "data/pretrained_donor.json","data/pretrained_donor_dose.json","data/lexical_design.json",
    "evidence/pretrained_donor_results.json","evidence/pretrained_donor_manifest.json",
    "evidence/pretrained_donor_registration.json","evidence/lexical_manifest.json",
    *[f"evidence/pretrained_donor_{m}{ext}" for m in ("qwen","smol") for ext in (".npz","_audit.json")],
    "data/publication.yaml", "data/causal_protocol.json",
]


def values(root):
    names = model_names(root)
    result=json.loads((root/"evidence/pretrained_donor_results.json").read_bytes())
    models=result["models"]
    terminal_cut = result["cuts"].index("terminal")
    middle_cut = result["cuts"].index("half")
    def fmt(v):
        return f"{v:+.3f}" if abs(v) >= .0005 else "0.000"
    def selected(m,part,cut):
        return next(r for r in m["specificity"] if r["contrast"]=="all" and r["part"]==part and r["cut"]==cut)
    held=models["qwen"]["n_receivers"]
    pairs=models["qwen"]["n_donor_pairs"]
    tables=[]
    for key in ("qwen", "smol"):
        name = names[key]["full"]
        m=models[key]
        for part,display in (("fiber","Natural fiber"),("equal_norm_fiber","Equal-length fiber"),
                             ("chart","Chart"),("full","Whole state")):
            end=selected(m,part,terminal_cut)
            lo,hi=end["family_delete"];clo,chi=end["clue_delete"]
            tables.append(f'| {name} | {display} | {fmt(selected(m,part,middle_cut)["mean"])} | {fmt(end["mean"])} | {fmt(lo)} to {fmt(hi)} | {fmt(clo)} to {fmt(chi)} |')
    out=dict(DONOR_ROWS=f"{held:,}",DONOR_PAIRS=f"{pairs:,}",DONOR_ALTERNATIVES=str(pairs//held),
             DONOR_TABLE="\n".join(tables),DONOR_CUTS=str(len(result["cuts"])),
             DONOR_LOGITS=f'{sum(2*m["controls"]["unique_edits"] for m in models.values()):,}',
             DONOR_HOOK_LOGITS=f'{sum(m["controls"]["full_hook_logits_checked"] for m in models.values()):,}',
             DONOR_MATCH_GAP=f'{max(m["controls"]["full_hook_max_abs"] for m in models.values()):.6f}',
             DONOR_DOSE_GAP=f'{max(m["controls"]["max_relative_dose_error"] for m in models.values()):.8f}')
    for k,m in models.items():
        crossed=list(selected(m,"equal_norm_fiber",terminal_cut)["exploratory_family_and_clue_delete"].values())
        out[f"DONOR_{k.upper()}_JOINT_NEG"]=str(sum(v<0 for v in crossed))
        out["DONOR_JOINT_N"]=str(len(crossed))
        terminal=[r for r in m["specificity"] if r["contrast"]!="all" and r["part"]=="equal_norm_fiber" and r["cut"]==terminal_cut]
        negative=[r["contrast"] for r in terminal if r["mean"] < 0]
        out[f"DONOR_{k.upper()}_NEG_WORDS"]=str(len(negative))
        out[f"DONOR_{k.upper()}_NEG_NAMES"]=", ".join(negative) or "none"
        rows=[r for r in m["specificity"] if r["contrast"]=="all" and r["part"]=="fiber"]
        strongest=min(rows,key=lambda r:r["mean"])
        out[f"DONOR_{k.upper()}_STRONG_CUT"]=str(strongest["depth"])
        out[f"DONOR_{k.upper()}_STRONG_MEAN"]=fmt(strongest["mean"])
        for arm in ("same_fiber","opposite_fiber","opposite_chart"):
            row=next(r for r in m["rows"] if r["contrast"]=="all" and r["cut"]==terminal_cut and r["arm"]==arm)
            out[f"DONOR_{k.upper()}_{arm.upper()}_FLIPS"]=f'{100*row["flip_rate"]:.1f}'
    return out
