"""Frozen chart and signed unembedding residuals for held-out context families."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .corpus import TOKEN_OPTIONS, contexts
from .qwen import occurrence_index, pca_basis, write_json, inner, coordinates


def run_fields(model, out: Path, bulk: Path) -> dict:
    docs = contexts()
    bank_id = model.single_id(" bank")
    bulk.mkdir(parents=True, exist_ok=True)
    encoded = [model.encode(doc.text, TOKEN_OPTIONS) for doc in docs]
    idxs = [occurrence_index(doc.text, e["offsets"], " bank") for doc, e in zip(docs, encoded, strict=True)]
    if any(e["ids"][i] != bank_id for e, i in zip(encoded, idxs, strict=True)):
        raise ValueError("Anchored token ID changed")
    bank = np.stack([e["states"][i] for e, i in zip(encoded, idxs, strict=True)]).astype(float)
    cue = np.stack([e["states"][-1] for e in encoded]).astype(float)
    train = np.array([d.split == "train" for d in docs])
    bm, bv = pca_basis(bank[train], 2)
    cm, cv = pca_basis(cue[train], 2)
    w, b = model.readout_vector(*TOKEN_OPTIONS)
    intercept = inner(cm,w) + b
    bank_xy = coordinates(bank - bm,bv)
    cue_xy = coordinates(cue - cm,cv)
    # Fit the descriptive nearest-centroid classifier solely on the training
    # families; the paired corpus is balanced, so guessing one label gives 0.5.
    centroids = {
        sense: bank_xy[[d.split == "train" and d.sense == sense for d in docs]].mean(axis=0)
        for sense in ("finance", "geography")
    }
    rows = []
    for j, (doc, e, idx) in enumerate(zip(docs, encoded, idxs, strict=True)):
        actual = float(np.subtract(*e["full_terminal"]))
        label = min(centroids, key=lambda k: float(np.linalg.norm(centroids[k] - bank_xy[j])))
        decomposition = []
        for k in (1, 2):
            components = cv[:k]
            centered = cue[j] - cm
            projected = coordinates(coordinates(centered,components),components.T)
            chart = inner(projected,w)
            fiber = inner(centered - projected,w)
            decomposition.append(dict(dim=k, chart=chart, fiber=fiber, intercept=intercept,
                                      closure_error=abs(actual - intercept - chart - fiber)))
        rows.append(dict(
            key=doc.key, family=doc.family, variant=doc.variant, sense=doc.sense, medium=doc.medium,
            split=doc.split, text=doc.text, bank_token=bank_id, bank_index=idx,
            bank_xy=bank_xy[j].tolist(), cue_xy=cue_xy[j].tolist(),
            centroid_prediction=label, token_count=len(e["ids"]), ids=e["ids"], offsets=e["offsets"],
            option_logits=e["full_terminal"].tolist(), option_probability=e["full_probabilities"].tolist(),
            full_logodds=actual, decomposition=decomposition,
            prefix_xy=coordinates(e["states"] - bm,bv).tolist(),
            prefix_logodds=(e["logits"][:, 0] - e["logits"][:, 1]).tolist(),
        ))
    np.savez_compressed(bulk / "qwen_states.npz", bank=bank, cue=cue, w=w, b=b, bank_mean=bm,
                        bank_axes=bv, cue_mean=cm, cue_axes=cv,
                        **{f"prefix_states_{d.key}": e["states"] for d, e in zip(docs, encoded, strict=True)})
    test = [r for r in rows if r["split"] == "test"]
    def metrics(group):
        return dict(n=len(group),
                    bank_centroid_accuracy=float(np.mean([r["centroid_prediction"] == r["sense"] for r in group])),
                    option_accuracy=float(np.mean([(r["full_logodds"] > 0) == (r["sense"] == "finance") for r in group])),
                    mean_abs_fiber_2d=float(np.mean([abs(r["decomposition"][1]["fiber"]) for r in group])),
                    mean_pair_mass=float(np.mean([sum(r["option_probability"]) for r in group])))
    def retained(group):
        actual=np.array([r["full_logodds"] for r in group])
        total=np.sum((actual-actual.mean())**2)
        if total<=0: raise ValueError("Constant held-out readouts")
        return {str(d):1.0-float(np.sum([(r["decomposition"][d-1]["intercept"]
                                           +r["decomposition"][d-1]["chart"]
                                           -r["full_logodds"])**2 for r in group])/total)
                for d in (1,2)}
    report = dict(model=model.metadata, choices=list(TOKEN_OPTIONS),
                  heldout_retained_logodds_r2=retained(test),
                  choice_ids=[model.single_id(c) for c in TOKEN_OPTIONS], sign="finance minus geography",
                  chart="bank and cue have separate PCA bases; both fitted on training families only",
                  splits={s: sorted({d.family for d in docs if d.split == s}) for s in ("train", "test")},
                  rows=rows, n_train=int(train.sum()), n_test=len(test), performance=metrics(test),
                  by_medium={m:metrics([r for r in test if r["medium"]==m]) for m in ("prose","code")},
                  max_closure_error=max(c["closure_error"] for r in rows for c in r["decomposition"]))
    write_json(out / "qwen_fields.json", report)
    return report
