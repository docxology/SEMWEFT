"""Reconstruct the large two-checkpoint study from the compact, ordered measurements."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semweft.factorial_design import roster
from semweft.factorial_statistics import accuracy, compare_checkpoints, fiber_panel, label_attribution, readout_panel
from semweft.peak_stability import peak_stability

MODELS = ("qwen", "smol")
DESIGN = "data/factorial_design.json"
REGISTRATION = "evidence/factorial_registration.json"
MANIFEST = "evidence/factorial_manifest.json"
RESULT = "factorial_results.json"
HISTORY = ("data/seal_bat.json", "evidence/seal_bat_peaks.json")
IMPLEMENTATION = ("scripts/factorial_analyze.py", "src/semweft/factorial_statistics.py",
                  "src/semweft/peak_stability.py", "src/semweft/depth_statistics.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def take_grid(x, formats, clues):
    return np.take(np.take(x, formats, axis=0), clues, axis=1)


def peak_panel(pc1, design, train_f, test_f):
    train = take_grid(pc1, train_f, design["calibration_clues"]).reshape(-1, pc1.shape[-1])
    held = take_grid(pc1, test_f, design["held_clues"])
    rows = [(f, c, s) for f in design["held_formats"] for c in design["held_clues"] for s in (0, 1)]
    family, clue, sense = zip(*rows, strict=True)
    return peak_stability(train, held.reshape(len(rows), -1), family, clue, sense,
                          design["bandwidths"], rule=design["peak_rule"])


def binding_summary(words, word_results, h):
    terminal_pass, terminal_robust = [], []
    for word in words:
        peaks = word_results[word]["peaks"]
        cell, = (c for c in peaks["cells"] if c["depth"] == peaks["cuts"]-1 and c["bandwidth"] == h)
        if cell["full"]:
            terminal_pass.append(word)
            if all(cell["drop_joint"] + cell["drop_clue"] + cell["drop_family"]):
                terminal_robust.append(word)

    readouts = [word_results[word]["readout"] for word in words]
    pooled = {key:sum(row[key] for row in readouts) for key in ("n", "correct", "ties")}
    pooled["accuracy"] = pooled["correct"] / pooled["n"]
    for key in ("label_flips", "order_flips"):
        pooled[key] = {field:sum(row[key][field] for row in readouts)
                       for field in ("n", "count", "either_tied")}
        pooled[key]["fraction"] = pooled[key]["count"] / pooled[key]["n"]
    attrs = [word_results[word]["attribution"] for word in words]
    ns = [row["n"] for row in attrs]
    pooled["mean_absolute_nats"] = {
        name:float(np.average([row["pooled"][name]["absolute_nats"]["mean"] for row in attrs], weights=ns))
        for name in ("total", "display", "readout", "interaction")
    }
    pooled["paired_vocabulary_comparisons"] = sum(ns)
    pooled["terminal_primary_pass"] = terminal_pass
    pooled["terminal_primary_all_omissions_pass"] = terminal_robust
    pooled["fiber"] = []
    ncuts, = {len(result["fiber"]) for result in word_results.values()}
    for k in range(ncuts):
        rows = [word_results[w]["fiber"][k] for w in words]
        cut, = {r["cut"] for r in rows}
        effects = [r["opposite_minus_same_nats"] for r in rows]
        pooled["fiber"].append(dict(
            cut=cut, n=sum(r["n"] for r in rows),
            opposite_minus_same_nats=float(np.average([e["mean"] for e in effects],
                                                       weights=[r["n"] for r in rows])),
            negative_across_omissions=[w for w, e in zip(words, effects, strict=True) if e["omission_range"][1] < 0],
            positive_across_omissions=[w for w, e in zip(words, effects, strict=True) if e["omission_range"][0] > 0],
            sham_max_abs_margin_error_nats=max(r["sham_max_abs_margin_error_nats"] for r in rows)))
    return pooled


def summarize_model(model, arrays, design, train_formats, held_formats, cuts, selected_f, selected_c, selected_p):
    words = design["words"]
    n_form, n_clue = len(design["formats"]), len(design["clues"][words[0]])
    n_pair, = {len(design["choices"][w]) for w in words}
    anchor_shape = (len(words), n_form, n_clue, 2)
    scores = arrays["logits"]
    if scores.shape != (*anchor_shape, n_pair, 2, 2) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid logits for {model}")
    if arrays["pc1"].shape != (*anchor_shape, cuts[-1]+1) or not np.isfinite(arrays["pc1"]).all():
        raise ValueError(f"Invalid native anchor coordinates for {model}")
    expected = (*anchor_shape, n_pair, 2, n_pair, 2)
    if arrays["all_logits"].shape != expected or not np.isfinite(arrays["all_logits"]).all():
        raise ValueError(f"Invalid crossed vocabulary grid for {model}")
    if arrays["fiber_logits"].shape != (len(words), len(selected_f), len(selected_c), 2, len(selected_p), 2,
                                         len(cuts), 3, 2):
        raise ValueError(f"Invalid donor grid for {model}")
    canonical = np.stack([arrays["all_logits"][..., i, :, i, :] for i in range(n_pair)], axis=4)
    if not np.array_equal(canonical, scores):
        raise ValueError(f"Off-diagonal readout does not reproduce the complete original diagonal for {model}")

    by_word, held_scores = {}, {}
    for index, word in enumerate(words):
        held = take_grid(scores[index], held_formats, design["held_clues"])
        held_scores[word] = held
        all_scores = take_grid(arrays["all_logits"][index], held_formats, design["held_clues"])
        natural = np.take(take_grid(scores[index], selected_f, selected_c), selected_p, axis=3)
        panels = {}
        for format_split, formats in (("fit", train_formats), ("held", held_formats)):
            for clue_split, clues in (("fit", design["calibration_clues"]), ("held", design["held_clues"])):
                block = take_grid(scores[index], formats, clues).astype(float)
                margin = (block[..., 0] - block[..., 1]) * np.array([1., -1.])[None, None, :, None, None]
                panels[f"{format_split}_format_{clue_split}_clue"] = accuracy(margin)
        by_word[word] = dict(
            peaks=peak_panel(arrays["pc1"][index], design, train_formats, held_formats),
            readout=readout_panel(held), split_accuracy=panels, attribution=label_attribution(all_scores, held),
            fiber=fiber_panel(arrays["fiber_logits"][index], natural, cuts))
    return dict(words=by_word, pooled=binding_summary(words, by_word, design["primary_bandwidth"])), held_scores


def compare_models(words, held, results):
    comparisons = {w:compare_checkpoints(held["qwen"][w], held["smol"][w]) for w in words}
    overall = {k:sum(r[k] for r in comparisons.values())
               for k in ("n", "both_correct", "first_only", "second_only", "neither_correct")}
    overall["strict_disagreements"] = sum(r["disagreements"]["count"] for r in comparisons.values())
    overall["either_tied"] = sum(r["disagreements"]["either_tied"] for r in comparisons.values())
    both = [w for w in words if all(w in r["pooled"]["terminal_primary_pass"] for r in results.values())]
    both_robust = [w for w in words if all(w in r["pooled"]["terminal_primary_all_omissions_pass"]
                                           for r in results.values())]
    return dict(model_order=list(MODELS), words=comparisons, pooled=overall,
                terminal_primary_pass_both=both, terminal_primary_robust_both=both_robust)


def historical_comparison(root, design, models):
    """Descriptive v0.8 comparison for verbatim shared answer pairs on different rosters."""
    old_design, prior = (load(root/name) for name in HISTORY)
    rows = []
    if (old_design["peak_rule"] != design["peak_rule"] or old_design["bandwidths"] != design["bandwidths"]
            or old_design["primary_bandwidth"] != design["primary_bandwidth"]):
        raise ValueError("Historical peak rules do not match this study")
    for word, pair in old_design["choices"].items():
        v = design["choices"][word].index(pair)
        for model in MODELS:
            current = models[model]["words"][word]
            previous, = (p for p in prior["panels"] if p["model"] == model and p["contrast"] == word)
            accuracy_old, = (x for x in prior["option_orders"] if x["model"] == model and x["contrast"] == word)
            if accuracy_old["tie_count"]:
                raise ValueError("Historical tie convention requires raw reevaluation")
            accuracy_new = current["readout"]["labels"][v]
            widths = []
            for h in design["bandwidths"]:
                comparison = dict(bandwidth=h)
                for key, panel in (("previous",previous), ("current",current["peaks"])):
                    cell, = (c for c in panel["cells"] if c["depth"] == panel["cuts"]-1 and c["bandwidth"] == h)
                    comparison[key] = dict(full=cell["full"], joint=sum(cell["drop_joint"]), n=len(cell["drop_joint"]))
                widths.append(comparison)
            rows.append(dict(word=word, model=model, pair_index=v, labels=pair, previous_correct=accuracy_old["correct"],
                             previous_n=2*accuracy_old["order_pairs"], current_correct=accuracy_new["correct"],
                             current_n=accuracy_new["n"], terminal_peaks=widths))
    return rows


def summarize(root):
    design = load(root / DESIGN)
    words = design["words"]
    formats = list(design["formats"])
    train_f, test_f = ([formats.index(f) for f in design[key]] for key in ("calibration_formats", "held_formats"))
    if set(train_f) & set(test_f) or set(train_f + test_f) != set(range(len(formats))):
        raise ValueError("Format splits must partition the design")
    if (set(design["calibration_clues"]) & set(design["held_clues"]) or
            any(set(design["calibration_clues"] + design["held_clues"]) != set(range(len(design["clues"][w])))
                for w in words)):
        raise ValueError("Clue splits must partition the design for every word")
    keys = [DESIGN, REGISTRATION, MANIFEST, *HISTORY] + [f"evidence/factorial_{model}.npz" for model in MODELS]
    manifest = load(root / MANIFEST)
    registration = load(root / REGISTRATION)
    provenance = {key:digest(root/key) for key in keys}

    # The causal substudy edits two held format-clue levels, two vocabularies and two cuts.
    if (manifest["registration_sha256"] != provenance[REGISTRATION]
            or manifest["design_sha256"] != provenance[DESIGN]):
        raise ValueError("Capture is unbound to the registration and prompt design")
    for key, expected in registration["bindings"].items():
        if digest(root/key) != expected:
            raise ValueError(f"Registered input changed: {key}")
    prompt_hash = hashlib.sha256()
    for _, text, _ in roster(design):
        prompt_hash.update(text.encode() + b"\0")
    if prompt_hash.hexdigest() != manifest["prompt_stream_sha256"] or prompt_hash.hexdigest() != registration["prompt_stream_sha256"]:
        raise ValueError("Ordered prompt texts differ from the frozen, acquired grid")
    prompt_axes = ["word", "format", "paired_clue", "sense", "displayed_pair", "option_order"]
    expected_axes = dict(pc1=["word", "format", "clue", "sense", "native_cut"],
                         logits=prompt_axes+["target_sense"],
                         all_logits=prompt_axes+["scored_pair", "target_sense"],
                         fiber_logits=prompt_axes+["intervention_cut", "arm", "target_sense"])
    if (registration["axes"] != prompt_axes or manifest["axes"] != expected_axes
            or manifest["fiber_arms"] != ["same-sense", "opposite-sense", "sham"]):
        raise ValueError("Registered axes or donor-arm order differ from the evidence")
    recipients = registration["fiber"]["recipients"]
    selected_f, selected_c, selected_p = (recipients[key] for key in ("format", "clue", "display_pair"))
    if (not set(selected_f) <= set(test_f) or not set(selected_c) <= set(design["held_clues"])
            or recipients["sense"] != [0, 1] or recipients["order"] != [0, 1]):
        raise ValueError("Fiber recipients must be in the registered paired holdout")
    models, held = {}, {}
    for model in MODELS:
        path = root / f"evidence/factorial_{model}.npz"
        if digest(path) != manifest["models"][model]["compact_sha256"]:
            raise ValueError(f"Measurement hashes differ for {model}")
        with np.load(path, allow_pickle=False) as packed:
            arrays = {name:packed[name] for name in ("pc1", "logits", "all_logits", "fiber_logits")}
        depth = arrays["pc1"].shape[-1] - 1
        cuts = manifest["models"][model]["cuts"]
        if cuts != [int(np.floor(.75 * depth + .5)), depth]:
            raise ValueError(f"Captured intervention cuts differ from registration for {model}")
        models[model], held[model] = summarize_model(model, arrays, design, train_f, test_f, cuts,
                                                     selected_f, selected_c, selected_p)

    n_pair, = {len(design["choices"][word]) for word in words}
    shape = [len(words), len(formats), len(design["clues"][words[0]]), 2, n_pair, 2]
    if shape != registration["shape"]:
        raise ValueError("Prompt axes differ from registration")
    study = dict(words=words, formats=formats, held_formats=design["held_formats"],
                 held_clues=design["held_clues"], label_pairs=design["choices"],
                 bandwidths=design["bandwidths"], primary_bandwidth=design["primary_bandwidth"],
                 prompt_shape=shape, prompts_per_checkpoint=int(np.prod(shape)),
                 prefixes_per_checkpoint=int(np.prod(shape[:4])), fiber_format_ids=[formats[i] for i in selected_f],
                 fiber_clue_ids=selected_c, fiber_pair_indices=selected_p)
    return dict(schema_version=1, design=study, models=models, cross_model=compare_models(words, held, models),
                historical_comparison=historical_comparison(root, design, models),
                inputs_sha256=provenance, implementation_sha256={k:digest(root/k) for k in IMPLEMENTATION})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--check", action="store_true", help="Recompute and compare to the committed JSON")
    args = parser.parse_args()
    result = summarize(args.root)
    raw = (json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    path = args.root / "evidence" / RESULT
    if args.check:
        if path.read_bytes() != raw:
            raise SystemExit("Stored factorial results differ from recomputation")
    else:
        path.write_bytes(raw)
    print(f"{result['design']['prompts_per_checkpoint']} prompts per checkpoint; "
          f"{len(result['models'])} checkpoints; {len(result['design']['words'])} words")


if __name__ == "__main__":
    main()
