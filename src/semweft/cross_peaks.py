"""Matched model-level replication of contextual lexical modes across prompt families."""
from __future__ import annotations

from itertools import combinations_with_replacement, product
from math import factorial, prod

import numpy as np

from .depth_design import prompts
from .depth_projection import fit_frame, normalize
from .depth_statistics import peak_curve
from .statistics import exact_sign_flip


def project_anchors(raw, norm, epsilon, rows):
    """Per-model and per-depth PC1 from training anchor rows only, as in v0.3."""
    train = np.array([r["split"] == "train" for r in rows])
    labels = np.array([r["contrast"] for r in rows])
    if (raw.ndim != 3 or raw.shape[0] != len(rows) or norm.shape != raw.shape[-1:]
            or not np.isfinite(raw).all() or not np.isfinite(norm).all() or not epsilon > 0):
        raise ValueError("Expected finite row-by-cut-by-width anchors and a same-width RMS weight")
    pc1 = np.empty(raw.shape[:2])
    for d in range(raw.shape[1]):
        states = normalize(raw[:, d], norm, epsilon)
        for term in sorted(set(labels)):
            pick = labels == term
            frame = fit_frame(states[pick & train])
            pc1[pick, d] = frame.project(states[pick])[:, 0]
    return pc1


def cell_at(training, held, senses, block, width, rule):
    curve = peak_curve(training, held, senses, width, rule)
    deletion = {}
    if curve["eligible"]:
        for family in sorted(set(block)):
            keep = block != family
            deletion[family] = peak_curve(training, held[keep], senses[keep], width, rule)["associated"]
    return {"eligible": curve["eligible"], "modes": curve["mode_x"].tolist(),
            "sense_medians": curve["sense_medians"].tolist(), "associated": curve["associated"],
            "deletion_by_family": deletion,
            "robust": bool(curve["associated"] and all(deletion.values())) if curve["eligible"] else None}, curve


def terminal_stability(models, senses, block, width, rule):
    """Exact paired bootstrap weights and a paired whole-family label reference."""
    families = sorted(set(block))
    n = len(families)
    # This study enumerates six families exactly. Refuse accidental exponential expansion.
    if not 2 <= n <= 7 or any(set(senses[block == f]) != {0, 1} for f in families):
        raise ValueError("Expected 2..7 families each containing both senses")
    members = [np.flatnonzero(block == family) for family in families]
    keys = list(models)

    def blank():
        return {**dict.fromkeys(keys, 0), "both": 0, "total": 0}

    def tally(counts, rows, per_row_senses, weight):
        success = {}
        for key, (train, held) in models.items():
            result = peak_curve(train, held[rows], per_row_senses, width, rule)
            if not result["eligible"]:
                raise ValueError("Terminal bootstrap requires nonconstant training coordinates")
            success[key] = result["associated"]
            counts[key] += weight * int(success[key])
        counts["both"] += weight * int(all(success.values()))
        counts["total"] += weight

    bootstrap = blank()
    for multiset in combinations_with_replacement(range(n), n):
        counts = np.bincount(multiset, minlength=n)
        multiplicity = factorial(n) // prod(factorial(int(k)) for k in counts)
        rows = np.concatenate([members[i] for i in multiset])
        tally(bootstrap, rows, senses[rows], multiplicity)
    if bootstrap["total"] != n**n:
        raise ValueError("Incomplete bootstrap multiplicities")
    label_swap = blank()
    index = np.arange(len(senses))
    for flip in product((False, True), repeat=n):
        labels = senses.copy()
        for rows, swap in zip(members, flip, strict=True):
            if swap:
                labels[rows] = 1 - labels[rows]
        tally(label_swap, index, labels, 1)
    return bootstrap, label_swap


def terminal_diagnostics(train, train_senses, held, senses, blocks, variants, width, rule):
    """Post-primary checks. A training-defined orientation makes the two senses distinguishable."""
    training_gap = train[train_senses == 1].mean() - train[train_senses == 0].mean()
    scale = float(np.std(train))
    if training_gap == 0 or scale == 0:
        return {"identifiable": False}
    directed = np.sign(training_gap) * held / scale
    deltas, aligned = {}, []
    for family in sorted(set(blocks)):
        within = blocks == family
        deltas[family] = float(directed[within & (senses == 1)].mean()
                               - directed[within & (senses == 0)].mean())
        for variant in sorted(set(variants)):
            pair = within & (variants == variant)
            values = [directed[pair & (senses == s)] for s in (0, 1)]
            if any(v.size != 1 for v in values):
                raise ValueError("Expected a paired example for each family and wording")
            diff = float(values[1][0] - values[0][0])
            aligned.append(float(diff > 0) + 0.5 * (diff == 0))
    by_variant = {}
    for variant in sorted(set(variants)):
        group = variants == variant
        cell, _ = cell_at(train, held[group], senses[group], blocks[group], width, rule)
        by_variant[str(variant)] = cell
    return {"identifiable": True, "wording_modes": by_variant,
            "training_aligned_family_gaps_sd": deltas, "matched_order_concordance": float(np.mean(aligned)),
            "matched_order_pairs": len(aligned), "mean_oriented_gap_sd": float(np.mean(list(deltas.values()))),
            "family_sign_reference_unadjusted": exact_sign_flip(list(deltas.values()))}


def summarize(design, coordinates, historical):
    rows = prompts(design)
    labels = np.array([r["contrast"] for r in rows])
    test = np.array([r["split"] == "test" for r in rows])
    families = np.array([r["family"] for r in rows])
    senses = np.array([r["sense"] for r in rows])
    variants = np.array([r["variant"] for r in rows])
    primary = design["primary_bandwidth"]
    rule = design["peak_rule"]
    if set(coordinates) != set(design["models"]):
        raise ValueError("Expected matched observations from both specified decoders")
    meta = {}
    for key, x in coordinates.items():
        if x.ndim != 2 or x.shape[0] != len(rows) or not np.isfinite(x).all():
            raise ValueError(f"Invalid lexical coordinate array for {key}")
        meta[key] = {**design["models"][key], "cuts": x.shape[1],
                     "families_train": sorted(set(families[~test])),
                     "families_test": sorted(set(families[test]))}
    cells, curves, endpoints = [], [], []
    for term in design["contrasts"]:
        train = (labels == term) & ~test
        held = (labels == term) & test
        terminal = {}
        primary_rows = {}
        for key, coords in coordinates.items():
            last = coords.shape[1] - 1
            terminal[key] = (coords[train, last], coords[held, last])
            for depth in range(coords.shape[1]):
                for width in design["bandwidths"]:
                    cell, curve = cell_at(coords[train, depth], coords[held, depth],
                                           senses[held], families[held], width, rule)
                    ident = dict(model=key, contrast=term, depth=depth, bandwidth=width)
                    cells.append({**ident, **cell})
                    if depth == last:
                        curves.append({**ident, "grid": curve["grid"].tolist(),
                                       "density": curve["density"].tolist()})
                        if width == primary:
                            primary_rows[key] = cell["robust"]
        repeated = term in design["historical_contrasts"]
        past = None
        if repeated:
            matches = [r for r in historical["peak_rows"] if r["contrast"] == term
                       and r["depth"] == 28 and r["bandwidth"] == primary]
            if len(matches) != 1:
                raise ValueError(f"Expected one original terminal result for {term}")
            observed = matches[0]
            past = bool(observed["associated"] and observed["deletion_by_family"]
                        and all(observed["deletion_by_family"].values()))
        bootstrap, swapped = terminal_stability(terminal, senses[held], families[held], primary, rule)
        diagnostics = {key: terminal_diagnostics(t, senses[train], y, senses[held], families[held],
                                                  variants[held], primary, rule)
                       for key, (t, y) in terminal.items()}
        endpoints.append({"exploratory": diagnostics, "contrast": term, "cohort": "repeat" if repeated else "extension",
                          "historical_robust": past, "qwen_robust": primary_rows["qwen"],
                          "smol_robust": primary_rows["smol"], "both_robust": all(primary_rows.values()),
                          "bootstrap": bootstrap, "label_swap": swapped})
    return {"schema": 1, "models": meta, "contrasts": list(design["contrasts"]),
            "primary_bandwidth": primary, "bandwidths": design["bandwidths"],
            "prompt_count": len(rows), "heldout_count": int(test.sum()),
            "cells": cells, "curves": curves, "endpoints": endpoints}
