"""Bind native component interventions and omission sensitivity to scientific records."""
import json

from paper_metadata_values import model_names

INPUTS=("data/component_design.json","evidence/component_results.json","evidence/component_manifest.json",
        "evidence/component_audit.json","data/publication.yaml","data/causal_protocol.json")


def values(root):
    d,results,manifest,audit=(json.loads((root/p).read_bytes()) for p in INPUTS[:4])
    names=model_names(root)
    rows,peaks=[],[]
    profile=lambda x:f"{x:+.3f}"
    records=list(manifest["models"].values())
    counts={item["prompts"] for item in records}
    if len(counts)!=1:raise ValueError("Prompt roster differs between checkpoints")
    data=dict(CO_PROMPTS=f"{counts.pop():,}",CO_GEOM_WIDTH=f"{d['primary_bandwidth']:g}",
              CO_DONORS=f"{audit['checks']['four_corner_donors']:,}")
    complete, robust = 0,0
    for model,rec in results["models"].items():
        for word,w in rec["words"].items():
            t=next(c for c in w["peaks"]["cells"] if c["bandwidth"]==results["primary_bandwidth"] and c["depth"]==rec["blocks"])
            complete+=bool(t["full"])
            flags=t["drop_family"]+t["drop_clue"]+t["drop_joint"]
            robust+=bool(t["full"] and all(flags))
            peaks.append(f"| {names[model]['short']} | *{word}* | {'Pass' if t['full'] else 'Fail'} | "
                         f"{sum(t['drop_family'])}/{len(t['drop_family'])} | {sum(t['drop_clue'])}/{len(t['drop_clue'])} | "
                         f"{sum(t['drop_joint'])}/{len(t['drop_joint'])} |")
            for p in w["panels"]:
                interaction=p["interaction"]
                cols=[p[key]["mean"] for key in ("chart_allocation","fiber_allocation","whole","interaction")]
                lower,upper=interaction["joint_range"]
                rows.append(f"| {names[model]['short']} | *{word}* | {p['cut']} | "+" | ".join(map(profile,cols))
                            +f" | {profile(lower)} to {profile(upper)} |")
            if model=="smol" and word=="seal":
                t=w["panels"][-1]
                for key in ("chart_allocation","fiber_allocation","whole"):
                    data["CO_SMOL_SEAL_"+key.split("_")[0].upper()]=profile(t[key]["mean"])
            if model=="qwen" and word=="bat":
                t=w["panels"][-1]
                data.update(CO_QBAT_CHART=profile(t["chart_allocation"]["mean"]),CO_QBAT_FIBER=profile(t["fiber_allocation"]["mean"]),
                            CO_QBAT_WHOLE=profile(t["whole"]["mean"]),CO_QBAT_I=profile(t["interaction"]["mean"]),
                            CO_QBAT_ABS=f"{t['interaction']['mean_abs_opposite']:.3f}",CO_CASES=str(t["whole"]["n"]),
                            CO_QBAT_SEQUENCE=", ".join(profile(p["interaction"]["mean"]) for p in w["panels"]))
    data.update(CO_TABLE="\n".join(rows),CO_PEAK_TABLE="\n".join(peaks),CO_FULL=str(complete),CO_ROBUST=str(robust),
                CO_PANELS=str(len(peaks)))
    return data
