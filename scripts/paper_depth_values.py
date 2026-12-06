"""Resolve manuscript parameters and measured outcomes from the decoder-depth evidence."""
import json
from pathlib import Path

import numpy as np

from paper_early_protocol_values import selections


def values(root: Path) -> dict[str, str]:
    design=json.loads((root/"data/depth_design.json").read_bytes())
    capture=json.loads((root/"evidence/depth_capture.json").read_bytes())
    result=json.loads((root/"evidence/depth_results.json").read_bytes())
    examples=selections(root)["depth"]
    rows=capture["rows"]
    families=design["families"]
    relations=capture["contrast_order"]
    primary=design["primary_depth"]
    width=design["primary_bandwidth"]
    hold=np.array([r["split"]=="test" for r in rows])
    sense=np.array([r["sense"] for r in rows])
    p=result["primary_accuracy_effect"]
    at_depth={r["contrast"]:r for r in result["layer_rows"] if r["depth"]==capture["depths"]-1}
    endpoint_peaks={ (r["contrast"],r["bandwidth"]):r for r in result["peak_rows"] if r["depth"]==primary}
    families_held={r["family"] for r in rows if r["split"]=="test"}
    tokens=sum(len(r["tokens"]) for r in rows)
    params={
        "MODEL":capture["model"]["model"].rsplit("/",1)[-1], "N":len(rows), "FAMILIES":len(families), "TRAIN_FAMILIES":len(families)-len(families_held),
        "TEST_FAMILIES":len(families_held), "CONTRASTS":len(relations), "VARIANTS":len(set(r["variant"] for r in rows)),
        "DEPTHS":capture["depths"], "BLOCKS":capture["depths"]-1, "WIDTH":capture["model"]["hidden_width"],
        "TOKENS":f"{tokens:,}", "VECTORS":f"{tokens*capture['depths']:,}", "HELD_N":int(hold.sum()),
        "TRAIN_N":int((~hold).sum()), "LAYER_ROWS":len(result["layer_rows"]), "PEAK_ROWS":len(result["peak_rows"]),
        "TRACE_N":len(capture["trace_rows"]), "PAYLOADS":capture["matching_raw_payloads"],
        "PRIMARY":primary, "PRIMARY_H":f"{width:.2f}", "WIDEST_H":f"{max(design['bandwidths']):.2f}",
        "MID_H":f"{design['bandwidths'][-2]:.2f}", "MIN_H":f"{min(design['bandwidths']):.2f}",
        "HS":", ".join(f"{h:.2f}" for h in design["bandwidths"]),
        "GRID":design["peak_rule"]["grid_nodes"], "BOUND":f"{design['peak_rule']['domain_sd']:g}",
        "PROMINENCE_PC":f"{100*design['peak_rule']['prominence_fraction']:g}",
        "MATCH_SD":f"{design['peak_rule']['median_match_sd']:.2f}", "SEPARATION_SD":f"{design['peak_rule']['min_median_separation_sd']:.2f}",
        "DELTA_PP":f"{100*p['mean']:.2f}", "LOO_LOW":f"{100*p['leave_one_out_range'][0]:.2f}",
        "LOO_HIGH":f"{100*p['leave_one_out_range'][1]:.2f}", "EXTREME":p["sign_flip"]["extreme"],
        "PERMS":p["sign_flip"]["assignments"], "P":f"{p['sign_flip']['p_two_sided']:.3f}",
        "FULL_N":int(round(hold.sum()*result["final_lens_accuracy"])), "CHART_N":int(round(hold.sum()*result["final_chart_accuracy"])),
        "CORRECTED":result["final_corrected"], "HARMED":result["final_harmed"],
        "FLIPS":result["final_corrected"]+result["final_harmed"],
        "FINAL_GAP":f"{result['endpoint_max_logit_discrepancy']:.8f}",
        "PAIRMASS_PC":f"{100*np.mean([sum(r['final_probabilities']) for r in rows if r['split']=='test']):.2f}",
        "PASSED_PRIMARY":sum(bool(endpoint_peaks[(k,width)]["associated"]) for k in relations),
        "DELETIONS_PASSED":sum(sum(endpoint_peaks[(k,width)]["deletion_by_family"].values()) for k in relations),
        "N_DELETIONS":len(relations)*len(families_held),
        "WIDEST_SINGLE":sum(len(endpoint_peaks[(k,max(design["bandwidths"]))]["modes"])==1 for k in relations),
        "MID_ANCHOR":capture["contrasts"][relations[0]]["anchor"],
        "MID_STATUS":"passed" if endpoint_peaks[(relations[0],design["bandwidths"][-2])]["associated"] else "failed",
        "MID_DEL":sum(endpoint_peaks[(relations[0],design["bandwidths"][-2])]["deletion_by_family"].values())
    }
    energies=[100*r["mean_projected_energy_fraction"] for r in result["motion_rows"] if r["position"]=="cue"]
    params.update(CUE_ENERGY_LOW=f"{min(energies):.2f}",CUE_ENERGY_HIGH=f"{max(energies):.2f}")
    for name,r in at_depth.items():
        prefix=name.upper()+"_"
        params.update({prefix+"PAIR":" / ".join(c.strip() for c in capture["contrasts"][name]["choices"]),
                       prefix+"N":r["n"], prefix+"FULL_N":int(round(r["lens_accuracy"]*r["n"])),
                       prefix+"CHART_N":int(round(r["chart_accuracy"]*r["n"])),prefix+"R2":f"{r['chart_r2']:.3f}",
                       prefix+"RMSE":f"{r['fiber_rmse']:.2f}",prefix+"NET":r["fiber_corrects"]-r["fiber_hurts"]})
    table = []
    for name in relations:
        k = name.upper() + "_"
        table.append(f'| *{capture["contrasts"][name]["anchor"]}* | {params[k+"PAIR"]} | '
                     f'{params[k+"FULL_N"]}/{params[k+"N"]} | {params[k+"CHART_N"]}/{params[k+"N"]} | '
                     f'{params[k+"R2"]} | {params[k+"RMSE"]} |')
    params["ENDPOINT_TABLE"] = "\n".join(table)
    with np.load(root/"evidence/depth_observations.npz",allow_pickle=False) as a:
        y=a["final_logits"][:,0]-a["final_logits"][:,1]
        params["CHART_DIM"]=a["cue_xy"].shape[-1]
        chart=a["cue_chart"][:,-1,-1]
        lens=a["cue_lens"]
        endpoint=lens.shape[1]-1
        for key,d in (("MID",endpoint//2), ("LATE",3*endpoint//4), ("END",endpoint)):
            params[key+"_CUT"]=d
            params[key+"_PC"]=f"{100*np.mean((lens[hold,d]>=0)==(sense[hold]==0)):.1f}"
        for key, sample_id in examples.items():
            (i, row), = ((i,r) for i,r in enumerate(rows) if r["id"] == sample_id)
            contrast = capture["contrasts"][row["contrast"]]
            first, second = (c.strip() for c in contrast["choices"])
            clue = design["contrasts"][row["contrast"]][row["split"]][row["sense"]][row["variant"]]
            if clue not in row["text"]:
                raise ValueError(f"Selected clue disagrees with captured prompt {sample_id}")
            def preference(value):
                if value == 0:
                    return "a tie"
                return "a preference for *" + (first if value > 0 else second) + "*"
            label = key.upper() + "_"
            params.update({label+"CHART":f"{chart[i]:+.2f}", label+"FULL":f"{y[i]:+.2f}",
                           label+"FIBER":f"{y[i]-chart[i]:+.2f}", label+"WORD":contrast["anchor"],
                           label+"FIRST":first, label+"SECOND":second, label+"CLUE":clue,
                           label+"CHART_PREF":preference(chart[i]), label+"FULL_PREF":preference(y[i])})
    return {"DEPTH_"+k:str(v) for k,v in params.items()}
