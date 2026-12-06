"""Manuscript examples and checks joining the held-out lexical and intervention panels."""
import json
from math import comb
import tomllib

from semweft.lexical_design import word_types


INPUTS = (
    "data/cross_design.json", "data/lexical_design.json", "data/seal_bat.json",
    "data/seed_series.toml", "data/causal_seed.toml", "evidence/lexical_results.json",
    "evidence/causal_seed_receipt.json", "evidence/causal_seed_results.json",
    "evidence/pretrained_donor_manifest.json", "evidence/pretrained_donor_results.json",
    "evidence/seed_series_results.json", "evidence/factorial_results.json",
    "data/seal_bat_donors.json",
)


def values(root):
    def read(name):
        return json.loads((root / name).read_bytes())

    cross = read("data/cross_design.json")
    lex = read("data/lexical_design.json")
    lexical = read("evidence/lexical_results.json")
    base = [r for r in lexical["endpoints"] if r["condition"] == "both"]
    probs = [v["p_two_sided"] for r in base for v in r["sign_reference"].values()]
    sb = read("data/seal_bat.json")
    valid_words = set(lexical["contrasts"]) | set(sb["choices"])
    out = {"LATE_WORD_" + w.upper(): cross["contrasts"][w]["anchor"] if w in cross["contrasts"] else w
           for w in sorted(valid_words)}
    low, high = f"{min(probs):.3f}", f"{max(probs):.3f}"
    out.update(LEX_SPLITS=len(lexical["conditions"]),
               LEX_SIGN_RANGE=f"all equal to {low}" if low == high else f"from {low} to {high}",
               LEX_CLUE_EXAMPLE=" and ".join(f"“{clause}”" for clause in lex["clues"]["bank"][lex["held_clues"][0]]))
    shared_types = []
    for pairs in lex["clues"].values():
        split_types = [word_types((clause for i in lex[split] for clause in pairs[i]), lex["stopwords"])
                       for split in ("train_clues", "held_clues")]
        shared_types.append(len(split_types[0] & split_types[1]))
    out["LEX_MAX_SHARED_TYPES"] = max(shared_types)
    for row in (r for r in base if r["contrast"] == "bat"):
        key = f"LEX_{row['model'].upper()}_BAT_"
        out[key+"MODES"] = row["n_modes"]
        out[key+"STATE"] = "passed" if row["robust"] else "failed"
        out[key+"FLIPS"] = row["order_flip_count"]
        out[key+"PAIRS"] = row["order_pairs"]
    causal = read("evidence/causal_seed_results.json")
    contextual = [r for r in causal["primary"] if causal["design"]["depths"][r["depth"]] != "embedding"]
    negative_sets = [{s for s, delta in zip(r["unit_ids"], r["differences"], strict=True) if delta < 0}
                     for r in contextual]
    seed = tomllib.loads((root / "data/causal_seed.toml").read_text())
    series = tomllib.loads((root / "data/seed_series.toml").read_text())
    out.update(CSEED_NEG_SEEDS=len(set.intersection(*negative_sets)), CSEED_CONTEXT_N=len(contextual),
               CSEED_PRESPEC=len(seed["analysis"]["primary_references"]),
               CSEED_REPLAYS=len(read("evidence/causal_seed_receipt.json")["replays"]),
               CSEED_EMBED_GAP=f'{causal["verification"]["max_matched_embedding_vocab_error"]:g}',
               CSEED_HOOK_ERROR=f'{causal["verification"]["max_hook_replay_error"]:g}',
               CSEED_HOOK_LOGITS=f'{causal["verification"]["independent_hook_vocab_logits"]:,}',
               CSEED_REPLAY_MATCH="matched exactly" if causal["verification"]["exact_independent_vocabulary_logit_replay"] else "differed",
               SER_COHORTS=len(read("evidence/seed_series_results.json")["cohort_order"]),
               SER_ARMS=", ".join(series["arms"]), SER_PRIMARY_N=len(series["analysis"]["primary_references"]))
    donor = read("evidence/pretrained_donor_results.json")
    out["DONOR_RUNS"] = sum(len(m["executions"]) for m in read("evidence/pretrained_donor_manifest.json")["models"].values())
    out["DONOR_CHART_STRONGER"] = out["DONOR_NEG_MODELS"] = 0
    for model,record in donor["models"].items():
        rows = {(r["part"], r["contrast"]): r for r in record["specificity"] if r["depth"] == record["blocks"]}
        equal = rows["equal_norm_fiber", "all"]
        out["DONOR_NEG_MODELS"] += equal["mean"] < 0
        out["DONOR_CHART_STRONGER"] += rows["chart", "all"]["mean"] < rows["fiber", "all"]["mean"]
        key = f"DONOR_{model.upper()}_"
        out[key+"FAM_RANGE"] = " to ".join(f"{x:+.3f}" for x in equal["family_delete"])
        for part,label in (("fiber","NATURAL"), ("equal_norm_fiber","EQUAL")):
            out[key+"BAT_"+label] = f'{rows[part, "bat"]["mean"]:+.3f}'
    out["DONOR_MODELS"] = len(donor["models"])
    fx = read("evidence/factorial_results.json")
    protocol = fx["design"]
    pair_counts = {len(pairs) for pairs in protocol["label_pairs"].values()}
    n_pairs, = pair_counts
    out.update(FX_SUBS=comb(n_pairs, 2), FX_FIBER_F=len(protocol["fiber_format_ids"]),
               FX_FIBER_C=len(protocol["fiber_clue_ids"]), FX_FIBER_P=len(protocol["fiber_pair_indices"]),
               FX_MODEL_N=len(fx["models"]))
    seal_rows = [r for r in fx["historical_comparison"] if r["word"] == "seal"]
    labels, = {tuple(r["labels"]) for r in seal_rows}
    out["FX_SHARED_SEAL_PAIR"] = "/".join(t.strip() for t in labels)
    seal_cells = [c[stage] for r in seal_rows for c in r["terminal_peaks"]
                  if c["bandwidth"] == protocol["primary_bandwidth"] for stage in ("current", "previous")]
    out["FX_SEAL_REPEAT_CELLS"] = len(seal_cells)
    out["FX_SEAL_REPEAT_PASS"] = sum(c["full"] is True and c["n"] == c["joint"] for c in seal_cells)
    cut_labels = read("data/seal_bat_donors.json")["cuts"]
    # Fractions keep the narrow numeric columns from breaking a long label mid-word in print.
    short = {"quarter": "1/4 depth", "half": "1/2 depth", "three_quarters": "3/4 depth"}
    out["SB_CUT_HEADER"] = ("| Decoder | Word | " + " | ".join(short.get(label, label.replace("_", " ").capitalize()) for label in cut_labels)
                            + " | Flips |\n|:---|:---|" + "---:|" * (len(cut_labels) + 1))
    return {k: str(v) for k,v in out.items()}
