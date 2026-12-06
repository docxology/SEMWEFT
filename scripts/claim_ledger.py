"""Recompute cross-study summaries that the paper states, from the archived records.

Each block joins or totals measurements that already exist in `evidence/`. No
model is run. The record lets the abstract and the results give a numerator, a
denominator, an observation unit and a battery for every count, and lets a
test assert each total instead of trusting a hand addition of printed tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reproduce import sha
from terminal_components import terminal_corners

RESULT = "evidence/claim_ledger.json"
CROSSING = "evidence/crossing_results.json"
PLANAR = "evidence/planar_results.json"
FACTORIAL = "evidence/factorial_results.json"
TERMINAL = "evidence/terminal_components.json"
WINDOWS = "evidence/decision_windows.json"
SYNTHETIC = "evidence/synthetic_summary.json"
COMPONENT_DESIGN = "data/component_design.json"
COMPONENT_MANIFEST = "evidence/component_manifest.json"
# Distances from a tie, in nats, at which a strict winner comparison is reported.
TIE_BANDS = (1e-5, 1e-4, 1e-3, 1e-2)


def load(root, path):
    return json.loads((root / path).read_bytes())


def peak_rule_join(root):
    """Pair the projected and planar full-sample rules on identical anchor states.

    Both rules read the terminal cut of the crossed-material captures at the
    registered width. The projected rule matches two prominent maxima of the
    first calibrated coordinate to the sense medians. The planar rule requires
    a strict stationary maximum for each sense with a majority basin. A cell is
    one checkpoint, word, format origin and clue origin.
    """
    crossing, planar = load(root, CROSSING), load(root, PLANAR)
    width = crossing["primary_bandwidth"]
    if planar["primary"] != width:
        raise ValueError("The two rules use different registered widths")
    index = planar["widths"].index(width)
    origins = crossing["origins"]
    cells = []
    for model, record in crossing["models"].items():
        for word, item in record["words"].items():
            planes = {(p["format_origin"], p["clue_origin"]): p for p in planar["models"][model][word]}
            if len(planes) != len(item["cells"]):
                raise ValueError(f"Planar and projected cells differ for {model} {word}")
            for cell in item["cells"]:
                key = (cell["format_origin"], cell["clue_origin"])
                peaks = cell["peaks"]
                line, = (r for r in peaks["cells"]
                         if r["depth"] == peaks["cuts"] - 1 and r["bandwidth"] == width)
                plane = planes[key]["terminal"][index]
                if line["full"] is None:
                    raise ValueError("An undefined projected decision cannot enter the join")
                cells.append({"model": model, "word": word, "format_origin": origins[key[0]],
                              "clue_origin": origins[key[1]], "projected_pass": bool(line["full"]),
                              "planar_pass": bool(plane["sense_matched_pair"]),
                              "planar_maxima": len(plane["modes"]),
                              "planar_occupancy": plane["occupancy"],
                              "planar_basins_pure": all(min(pair) == 0 for pair in plane["occupancy"]),
                              "anchor_states": int(np.sum(plane["occupancy"]))})
    table = {f"{a}_{b}": sum(c["projected_pass"] is x and c["planar_pass"] is y for c in cells)
             for a, x in (("projected_pass", True), ("projected_fail", False))
             for b, y in (("planar_pass", True), ("planar_fail", False))}
    only = [c for c in cells if c["projected_pass"] and not c["planar_pass"]]
    return {"width_sd": width, "cells": cells, "n": len(cells), "table": table,
            "projected_pass": sum(c["projected_pass"] for c in cells),
            "planar_pass": sum(c["planar_pass"] for c in cells),
            "projected_only_maxima": sorted({c["planar_maxima"] for c in only}),
            "projected_only_all_basins_pure": all(c["planar_basins_pure"] for c in only)}


def displayed_accuracy(root):
    """Intended-token wins on the jointly held-out displayed pairs of the eight-noun study."""
    study = load(root, FACTORIAL)
    first, second = study["cross_model"]["model_order"]
    pooled = study["cross_model"]["pooled"]
    correct = {m: study["models"][m]["pooled"]["correct"] for m in (first, second)}
    n = pooled["n"]
    if any(study["models"][m]["pooled"]["n"] != n for m in correct):
        raise ValueError("The two checkpoints answered different numbers of questions")
    cells = {k: pooled[k] for k in ("both_correct", "first_only", "second_only", "neither_correct")}
    if sum(cells.values()) + pooled["either_tied"] != n:
        raise ValueError("The paired outcomes do not partition the questions")
    if pooled["either_tied"] == 0 and (cells["both_correct"] + cells["first_only"] != correct[first]
                                       or cells["both_correct"] + cells["second_only"] != correct[second]):
        raise ValueError("The paired table disagrees with the per-checkpoint totals")
    return {"model_order": [first, second], "n": n, "correct": correct, "either_tied": pooled["either_tied"],
            "paired": cells, "strict_disagreements": pooled["strict_disagreements"],
            "difference_correct": correct[first] - correct[second]}


def additive_failures(root):
    """Where the sum of separately normalized one-component effects names the wrong winner.

    Also evaluates the same question on the pre-normalization numerators
    N = margin x RMS denominator. Those numerators are reconstructed from the
    stored logits and the stored RMS scales of the edited states. Their
    additive prediction N_c + N_f - N_r is linear in the edit and can differ
    from N_w only by floating-point closure.
    """
    summary = load(root, TERMINAL)
    design, manifest = load(root, COMPONENT_DESIGN), load(root, COMPONENT_MANIFEST)
    panels, by_donor = [], {}
    bands = {f"{t:g}": {"cases": 0, "disagreements": 0} for t in TIE_BANDS}
    numerator_disagreements = numerator_ties = 0
    closure = 0.0
    distances = []
    for model in manifest["models"]:
        with np.load(root / f"evidence/component_{model}.npz", allow_pickle=False) as z:
            margins, scales = terminal_corners(z)
        numerators = margins * scales
        for w, word in enumerate(design["words"]):
            for j, donor in enumerate(("same", "opposite")):
                m = margins[w, ..., j, :].reshape(-1, 4)
                n = numerators[w, ..., j, :].reshape(-1, 4)
                additive = m[:, 1] + m[:, 2] - m[:, 0]
                observed = m[:, 3]
                wrong = ((observed > 0) & (additive < 0)) | ((observed < 0) & (additive > 0))
                stored, = (p for p in summary["models"][model][word] if p["donor"] == donor)
                if int(wrong.sum()) != stored["strict_disagreement"] or len(m) != stored["n"]:
                    raise ValueError(f"Recounted disagreements differ for {model} {word} {donor}")
                linear = n[:, 1] + n[:, 2] - n[:, 0]
                flipped = ((n[:, 3] > 0) & (linear < 0)) | ((n[:, 3] < 0) & (linear > 0))
                numerator_disagreements += int(flipped.sum())
                numerator_ties += int(((n[:, 3] == 0) | (linear == 0)).sum())
                closure = max(closure, float(np.abs(n[:, 3] - linear).max()))
                nearest = np.minimum(np.abs(observed), np.abs(additive))
                distances.extend(nearest[wrong].tolist())
                for t in TIE_BANDS:
                    near = nearest < t
                    bands[f"{t:g}"]["cases"] += int(near.sum())
                    bands[f"{t:g}"]["disagreements"] += int((near & wrong).sum())
                interaction = observed - additive
                panels.append({"model": model, "word": word, "donor": donor, "n": int(len(m)),
                               "strict_disagreement": int(wrong.sum()), "ties": stored["ties"],
                               "mean_interaction": float(interaction.mean()),
                               "mean_abs_interaction": float(np.abs(interaction).mean()),
                               "median_abs_interaction": float(np.median(np.abs(interaction))),
                               "upper_decile_abs_interaction": float(np.quantile(np.abs(interaction), 0.9)),
                               "max_abs_interaction": float(np.abs(interaction).max())})
                entry = by_donor.setdefault(donor, {"n": 0, "strict_disagreement": 0})
                entry["n"] += int(len(m))
                entry["strict_disagreement"] += int(wrong.sum())
    total = sum(p["strict_disagreement"] for p in panels)
    largest = max(panels, key=lambda p: p["strict_disagreement"])
    return {"n": sum(p["n"] for p in panels), "strict_disagreement": total, "by_donor": by_donor,
            "panels": panels, "largest_panel": largest,
            "tie_bands_nats": bands,
            "disagreement_distance_from_tie_nats": {
                "min": float(min(distances)), "median": float(np.median(distances)), "max": float(max(distances))},
            "numerator": {"definition": "observed margin times measured RMS denominator",
                          "strict_disagreement": numerator_disagreements, "ties": numerator_ties,
                          "max_abs_closure": closure}}


def dose_windows(root):
    """Paths whose winner disagreement falls wholly between sampled edit strengths."""
    study = load(root, WINDOWS)
    rows = [{"model": m, "word": w, "paths": r["n"], "positive": r["positive"], "between_only": r["between_only"]}
            for m, words in study["models"].items() for w, r in words.items()]
    return {"sampled_doses": len(study["doses"]), "panels": rows,
            "paths": sum(r["paths"] for r in rows), "positive": sum(r["positive"] for r in rows),
            "between_only": sum(r["between_only"] for r in rows)}


def rare_component(root):
    """Separate drawing no rare-component member from failing to detect a present mode."""
    block = load(root, SYNTHETIC)["sample_size"]
    weight = block["weight"]
    rows = [{"n": r["n"], "replicates": r["replicates"], "recovered": r["recovered"],
             "probability_no_member": (1 - weight) ** r["n"],
             "not_recovered": r["replicates"] - r["recovered"]} for r in block["rows"]]
    return {"weight": weight, "rows": rows}


def summarize(root=ROOT):
    paths = (CROSSING, PLANAR, FACTORIAL, TERMINAL, WINDOWS, SYNTHETIC, COMPONENT_DESIGN, COMPONENT_MANIFEST,
             "scripts/claim_ledger.py", "scripts/terminal_components.py")
    models = load(root, COMPONENT_MANIFEST)["models"]
    paths += tuple(f"evidence/component_{m}.npz" for m in models)
    return {"schema": 1, "peak_rule_join": peak_rule_join(root), "displayed_accuracy": displayed_accuracy(root),
            "additive_failures": additive_failures(root), "dose_windows": dose_windows(root),
            "rare_component": rare_component(root), "inputs_sha256": {p: sha(root / p) for p in paths}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = summarize()
    target = ROOT / RESULT
    if args.check:
        if json.loads(target.read_bytes()) != result:
            raise ValueError("Claim ledger differs from its recomputation")
    else:
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    join = result["peak_rule_join"]
    print(join["table"], join["projected_only_maxima"], join["projected_only_all_basins_pure"])
    print(result["displayed_accuracy"])
    failures = result["additive_failures"]
    print({k: failures[k] for k in ("n", "strict_disagreement", "by_donor", "tie_bands_nats",
                                    "disagreement_distance_from_tie_nats", "numerator")})
    print({k: v for k, v in result["dose_windows"].items() if k != "panels"})
    print(result["rare_component"])
