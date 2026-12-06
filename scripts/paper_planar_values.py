"""Manuscript bindings for the bivariate modal analysis."""
import json

from paper_metadata_values import model_names

INPUTS=("evidence/planar_results.json","evidence/planar_audit.json","data/planar_design.json",
        "data/publication.yaml","data/causal_protocol.json")


def values(root):
    results,audit,design=(json.loads((root/p).read_bytes()) for p in INPUTS[:3])
    names=model_names(root)
    widths=results["widths"]
    primary=widths.index(results["primary"])
    rows=[]
    fields=[]
    vals=dict(PM_PRIMARY=f"{widths[primary]:g}",PM_NARROW=f"{min(widths):g}",
              PM_ROT=str(design["audit"]["rotation_degrees"]),PM_FINE=str(design["audit"]["independent_grid_side"]),
              PM_COARSE=str(design["audit"]["coarse_grid_side"]),PM_AUDITED=str(audit["comparisons"]["terminal_fields"]),
              PM_MISSED=str(audit["comparisons"]["coarse_grid_search_undercount"]),
              PM_WIDTHS=", ".join(f"{w:g}" for w in widths))
    for model,words in results["models"].items():
        for word,cells in words.items():
            for p in cells:
                record=p["terminal"][primary]
                count=len(record["modes"])
                code="/".join("EL"[j] for j in (p["format_origin"],p["clue_origin"]))
                occupancy="; ".join(f'{a}/{b}' for a,b in record["occupancy"])
                grid=", ".join(str(len(w["modes"])) for w in p["terminal"])
                omitted=sum(o["matched"] for o in p["omissions"])
                rows.append(f"| {names[model]['short']} | *{word}* | {code} | {grid} | {occupancy} | {omitted}/{len(p['omissions'])} |")
                fields.append(p)
                if code=="L/L" and word=="seal":
                    vals[f"PM_{model.upper()}_NARROW"]=str(len(p["terminal"][widths.index(min(widths))]["modes"]))
                    vals[f"PM_{model.upper()}_LL"]=str(count)
                if code=="E/E" and word=="bat":
                    vals[f"PM_{model.upper()}_BAT"]=str(count)
                    vals[f"PM_{model.upper()}_ANGLES"]=str(p["angular_passes"])
    vals.update(PM_TABLE="\n".join(rows),PM_TOTAL=str(len(fields)),
                PM_PASS=str(sum(p["terminal"][primary]["sense_matched_pair"] for p in fields)),
                PM_STABLE=str(sum(p["terminal"][primary]["sense_matched_pair"]
                                  and all(o["matched"] for o in p["omissions"]) for p in fields)),
                PM_CUT_FIELDS=str(sum(row is not None for p in fields for row in p["depth"])))
    return vals
