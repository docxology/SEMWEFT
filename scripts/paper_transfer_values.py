"""Format paper measurements from the matched pretrained-model studies."""
import json

import numpy as np

INPUTS = ["data/cross_design.json", "data/causal_protocol.json", "data/transport.toml",
          "evidence/cross_capture.json", "evidence/cross_peaks.json", "evidence/cross_coordinates.npz",
          "evidence/causal_results.json", "evidence/causal_manifest.json", "evidence/transport_integrals.json",
          "evidence/causal_smol_logits.npz", "evidence/causal_qwen_logits.npz"]


def values(root):
    def load(name):
        return json.loads((root/name).read_bytes())

    design = load("data/cross_design.json")
    peaks = load("evidence/cross_peaks.json")
    models = load("evidence/causal_results.json")["models"]
    areas = load("evidence/transport_integrals.json")["model_summaries"]
    end = peaks["endpoints"]
    settings = peaks["models"]["qwen"]
    reference = peaks["primary_bandwidth"]
    mid_width = peaks["bandwidths"][-2]
    widest = max(peaks["bandwidths"])
    families = settings["families_test"]
    results = {
        "X_FAMILIES": len(families)+len(settings["families_train"]), "X_PAIRS": len(peaks["contrasts"]),
        "X_VARIANTS": peaks["heldout_count"] // (len(peaks["contrasts"])*len(families)*2),
        "X_PROMPTS": peaks["prompt_count"], "X_TEST": peaks["heldout_count"], "X_HELD_FAMILIES": len(families),
        "X_BOOT": f'{end[0]["bootstrap"]["total"]:,}', "X_SWAPS": end[0]["label_swap"]["total"],
        "X_REPEAT": sum(e["cohort"]=="repeat" and e["both_robust"] for e in end),
        "X_EXTEND": sum(e["cohort"]=="extension" and e["both_robust"] for e in end),
        "X_PRIMARY": reference, "X_MIDWIDTH": mid_width, "X_WIDE": f"{widest:.2f}",
        "X_RELABEL_LO": min(e["label_swap"]["both"] for e in end),
        "X_RELABEL_HI": max(e["label_swap"]["both"] for e in end),
        "X_CELLS": f'{len(peaks["cells"]):,}', "X_ELIGIBLE": f'{sum(r["eligible"] for r in peaks["cells"]):,}',
        "X_NGRID":design["peak_rule"]["grid_nodes"], "X_PROMINENCE":f'{100*design["peak_rule"]["prominence_fraction"]:g}',
        "X_MATCH": design["peak_rule"]["median_match_sd"], "X_SEP": design["peak_rule"]["min_median_separation_sd"],
    }
    def terminal_cell(model, contrast, width):
        return next(r for r in peaks["cells"] if (r["model"],r["contrast"],r["depth"],r["bandwidth"]) ==
                    (model,contrast,models[model]["blocks"],width))
    terminal = [terminal_cell(m,e["contrast"],reference) for m in models for e in end]
    diagnostics = [diag for e in end for diag in e["exploratory"].values()]
    results.update(X_PRIMARY_DELETIONS=sum(sum(c["deletion_by_family"].values()) for c in terminal),
                   X_WIDE_ONE=sum(len(terminal_cell(m,e["contrast"],widest)["modes"])==1 for m in models for e in end),
                   X_ALIGNED=sum(round(d["matched_order_pairs"]*d["matched_order_concordance"]) for d in diagnostics),
                   X_ALIGNED_N=sum(d["matched_order_pairs"] for d in diagnostics),
                   X_WORD_PASSES=sum(bool(r["robust"]) for d in diagnostics for r in d["wording_modes"].values()),
                   X_WORD_TESTS=sum(len(d["wording_modes"]) for d in diagnostics))
    peak_rows=[]
    causal_rows=[]
    for e in end:
        pair=e["contrast"]
        counts=[len(terminal_cell(m,pair,mid_width)["modes"]) for m in ("qwen","smol")]
        s=e["bootstrap"]; effect=[]
        for m in ("qwen","smol"):
            md=models[m]
            row=next(r for r in md["rows"] if (r["depth"],r["arm"],r["contrast"])==(md["blocks"],"fiber",pair))
            effect.append(f'{row["mean_abs_delta"]:.2f} ({row["flip_count"]}/{row["n"]})')
        peak_rows.append(f'| {pair.capitalize()} | {e["cohort"]} | {counts[0]} / {counts[1]} | {100*s["both"]/s["total"]:.2f}% | {effect[0]} | {effect[1]} |')
    for key,model in models.items():
        name="Qwen3-0.6B" if key=="qwen" else "SmolLM2-135M"
        rows=[r for r in model["pooled"] if r["arm"]=="fiber"]
        final=next(r for r in rows if r["depth"]==model["blocks"])
        mid=next(r for r in rows if r["depth"]==model["blocks"]//2)
        max_flips=max(r["flip_count"] for r in rows)
        flip_cuts=[r["depth"] for r in rows if r["flip_count"]==max_flips]
        a=areas[key]
        results.update({f'X_{key.upper()}_{k}':v for k,v in {
              "BLOCKS":model["blocks"],"MID":mid["depth"],"MIDMAG":f'{mid["mean_abs_delta"]:.3f}',
              "TERMMAG":f'{final["mean_abs_delta"]:.3f}',"TERMFLIP":final["flip_count"],"MAXFLIP":max_flips,
              "FLIPCUTS":", ".join(map(str,sorted(flip_cuts))),
              "BASE":round(final["n"]*final["baseline_accuracy"]), "EDITED":round(final["n"]*final["accuracy"])}.items()})
        diff=a["contrasts"]["random"]; lo,hi=diff["delete_one_range"]
        causal_rows.append(f'| {name} | {a["mean_areas"]["fiber"]:.3f} | {a["mean_areas"]["chart"]:.3f} | {a["mean_areas"]["random"]:.3f} | {diff["mean"]:+.3f} | {lo:+.3f} to {hi:+.3f} |')
    results.update(X_PEAK_TABLE="\n".join(peak_rows), X_AREAS_TABLE="\n".join(causal_rows),
                   X_PATHS=f'{sum(sum(r["n"] for r in m["pooled"]) for m in models.values()):,}',
                   X_HOOKS=sum(m["controls"]["full_hook_logits_checked"] for m in models.values()),
                   X_SHAM_FLIPS=sum(r["flip_count"] for m in models.values() for r in m["pooled"] if r["arm"]=="sham"))
    roster = load("evidence/cross_capture.json")["row_ids"]
    arms = load("data/causal_protocol.json")["arms"]
    for model, row_id, cut in (("smol", "bulletin-bat-1-1", int(results["X_SMOL_FLIPCUTS"])),
                               ("qwen", "translation-crane-1-1", results["X_QWEN_MID"])):
        with np.load(root / f"evidence/causal_{model}_logits.npz", allow_pickle=False) as z:
            rows = list(z["held_ids"])
            idx = rows.index(roster.index(row_id))
            base = z["baseline"][idx].astype(float)
            changed = z["final_logits"][idx,cut,arms.index("fiber")].astype(float)
        results[f"X_{model.upper()}_EX_BASE"] = f"{base[0]-base[1]:+.3f}"
        results[f"X_{model.upper()}_EX_EDIT"] = f"{changed[0]-changed[1]:+.3f}"
    return {k:str(v) for k,v in results.items()}

