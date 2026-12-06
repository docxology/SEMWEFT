"""Values for the calibrated-plane sensitivity and fresh context interventions."""
import json

from paper_metadata_values import model_names
INPUTS=("evidence/angular_results.json","evidence/angular_audit.json","evidence/transfer_results.json",
        "evidence/transfer_manifest.json","data/transfer_design.json","data/publication.yaml","data/causal_protocol.json","data/angular_design.json")


def values(root):
    angles,audit,context,manifest,d=(json.loads((root/path).read_bytes()) for path in INPUTS[:5])
    names=model_names(root)
    origin=["E","L"]
    table=[]
    angular_range=[]
    later=[]
    for model,words in angles["models"].items():
        for word,cells in words.items():
            for p in cells:
                term=p["cuts"][-1]
                count=sum(term["passes"])
                code="/".join(origin[j] for j in (p["format_origin"],p["clue_origin"]))
                table.append(f"| {names[model]['short']} | *{word}* | {code} | {count} | {term['shifted']} | {term['energy']:.3f} |")
                if word=="bat":angular_range.append(count)
                if word=="seal" and code=="L/L":later.append(count)
    def shared(vals):
        if len(set(vals))!=1: raise ValueError("Shared manuscript result diverged")
        return vals[0]
    offset=json.loads((root/INPUTS[-1]).read_bytes())["offset_fraction"]
    result=dict(ANG_OFFSET=f"{offset:g}",ANG_TABLE="\n".join(table),ANG_COUNT=str(angles["directions"]),ANG_WIDTH=f"{angles['width']:g}",
                ANG_CHECKS=f"{audit['directional_decisions_checked']:,}",ANG_MIN=str(min(angular_range)),
                ANG_MAX=str(max(angular_range)),ANG_LATE=str(shared(later)))
    rows=[]
    wins=[]
    for m,rec in context["models"].items():
        for word,w in rec["words"].items():
            terminal=next(c for c in w["peaks"]["cells"] if c["depth"]==rec["blocks"] and c["bandwidth"]==context["primary_bandwidth"])
            wins.append(terminal["full"])
            if word=="seal":
                result["CT_"+m.upper()+"_SEAL_JOINT"]=str(sum(terminal["drop_joint"]))
            for p in w["panels"]:
                f,whole=p["fiber"],p["donor"]
                rows.append(f"| {names[m]['short']} | *{word}* | {p['cut']} | {f['mean']:+.3f} | {whole['mean']:+.3f} | "
                            f"{f['disagree']}/{f['n']} | {whole['disagree']}/{whole['n']} |")
            if word=="bat" and m=="qwen":
                result["CT_BAT_SERIES"]=", ".join(f"{p['fiber']['mean']:+.3f}" for p in w['panels'])
                result["CT_BAT_FLIPS"]=str(w['panels'][-1]['fiber']['disagree'])
                result["CT_BAT_CASES"]=str(w['panels'][-1]['fiber']['n'])
            result["CT_OMISSIONS"]=str(shared([len(terminal["drop_joint"]),len(d["held_formats"])*len(d["held_clues"])]))
    records=manifest["models"].values()
    result.update(CT_PROMPTS=f"{shared([r['prompts'] for r in records]):,}",
                  CT_FAMILIES=str(len(d["held_formats"])),CT_CLUES=str(len(d["held_clues"])),
                  CT_PAIRS=str(shared([len(pairs) for pairs in d["choices"].values()])),
                  CT_PASSES=str(sum(wins)),CT_PANELS=str(len(wins)),CT_TABLE="\n".join(rows))
    return result
