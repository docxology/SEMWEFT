"""Apply registered lexical statistics to a separately defined word panel."""
from __future__ import annotations

import numpy as np

from .depth_statistics import peak_curve
from .fresh_targets import prompts
from .lexical_design import CONDITIONS
from .lexical_statistics import crossed_reference, order_effects, paired_grid


def analyze_condition(model, word, condition, rows, pc1, logits, design):
    subset = [i for i, r in enumerate(rows) if r["contrast"] == word and r["condition"] == condition]
    unique = [i for i in subset if rows[i]["order"] == 0]
    training = [i for i, r in enumerate(rows)
                if r["contrast"] == word and r["condition"] == "calibration" and r["order"] == 0]
    records = [rows[i] for i in unique]
    family = np.array([r["family"] for r in records])
    clue = np.array([r["clue"] for r in records])
    sense = np.array([r["sense"] for r in records])
    families, clues = sorted(set(family.tolist())), sorted(set(clue.tolist()))
    train_sense = np.array([rows[i]["sense"] for i in training])
    peak_rule = design["peak_rule"]
    order = order_effects(logits[subset], [rows[i] for i in subset])
    cells = []
    endpoint = None
    for depth in range(pc1.shape[1]):
        train, test = pc1[training, depth], pc1[unique, depth]
        train_sign = np.sign(train[train_sense == 1].mean() - train[train_sense == 0].mean())
        gaps = None
        avg = agreement = None
        if train.std() > np.finfo(float).eps * max(1., abs(train).max()) and train_sign:
            gaps = paired_grid(test, records, families, clues) * train_sign / train.std()
            avg = float(gaps.mean())
            agreement = float(np.mean((gaps > 0) + 0.5 * (gaps == 0)))
        for h in design["bandwidths"]:
            curve = peak_curve(train, test, sense, h, peak_rule)
            cell = dict(model=model, contrast=word, condition=condition, depth=depth, bandwidth=h,
                        eligible=curve["eligible"], n_modes=len(curve["mode_x"]) if curve["eligible"] else None,
                        associated=curve["associated"], concordance=agreement, gap_sd=avg)
            cells.append(cell)
            if depth != pc1.shape[1] - 1 or h != design["primary_bandwidth"]:
                continue
            def deleted(units, names):
                return {str(unit): peak_curve(train, test[units != unit], sense[units != unit], h, peak_rule)["associated"]
                        for unit in names}
            drop_family, drop_clue = deleted(family, families), deleted(clue, clues)
            robust = bool(curve["associated"] and all(drop_family.values()) and all(drop_clue.values()))
            reference = (crossed_reference(gaps) if gaps is not None else
                         dict(bootstrap_95=None, bootstrap_assignments=0, sign_reference=None))
            endpoint = dict(**cell, matched_pairs=len(records)//2, drop_family=drop_family, drop_clue=drop_clue,
                            family_ids=families, clue_ids=clues, gaps_by_family_clue=None if gaps is None else gaps.tolist(),
                            robust=robust if curve["eligible"] else None, **reference, **order)
    return cells, endpoint


def summarize(design, arrays):
    rows = prompts(design)
    cells, endpoints, models = [], [], {}
    for name, (pc1, logits) in sorted(arrays.items()):
        if (pc1.ndim != 2 or pc1.shape[0] != len(rows) or logits.shape != (len(rows),2)
                or not np.isfinite(pc1).all() or not np.isfinite(logits).all()):
            raise ValueError("Inconsistent layer coordinates or logits")
        models[name] = {"cuts": pc1.shape[1]}
        for word in design["choices"]:
            for condition in CONDITIONS:
                curve, endpoint = analyze_condition(name, word, condition, rows, pc1, logits, design)
                cells.extend(curve)
                endpoints.append(endpoint)
    return dict(schema=1, models=models, contrasts=list(design["choices"]), conditions=list(CONDITIONS),
                primary_bandwidth=design["primary_bandwidth"], bandwidths=design["bandwidths"],
                prompts=len(rows), cells=cells, endpoints=endpoints)
