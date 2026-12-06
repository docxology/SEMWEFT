"""Typeset the registered transfer panel and its real token-pair decisions."""
import json

from paper_intervals import bootstrap_key

from paper_metadata_values import model_names

import numpy as np

from semweft.fresh_targets import prompts

INPUTS = [
    "data/fresh_targets.json", "evidence/fresh_targets_registration.json",
    "evidence/fresh_targets_results.json", "evidence/fresh_targets_manifest.json",
    "evidence/fresh_targets_observations.npz",
    "data/publication.yaml", "data/causal_protocol.json",
]


def values(root):
    names = model_names(root)
    design = json.loads((root / INPUTS[0]).read_bytes())
    result = json.loads((root / INPUTS[2]).read_bytes())
    manifest = json.loads((root / INPUTS[3]).read_bytes())
    rows = prompts(design)
    if [r["id"] for r in rows] != manifest["row_ids"]:
        raise ValueError("Fresh token panel disagrees with the result row order")
    held_seal = [i for i,r in enumerate(rows) if r["contrast"] == "seal" and r["condition"] == "both"]
    with np.load(root / INPUTS[4], allow_pickle=False) as arrays:
        seal_logits = arrays["smol_logits"][held_seal]
    terminal = {(r["model"],r["contrast"]):r for r in result["endpoints"] if r["condition"] == "both"}
    words = result["contrasts"]
    robust = sum(all(terminal[m,w]["robust"] for m in result["models"]) for w in words)
    interval_key = bootstrap_key(terminal.values())
    table = []
    for model in ("qwen", "smol"):
        label = names[model]["short"]
        for word in words:
            r = terminal[model,word]
            lo,hi = r[interval_key]
            terminal_depth = result["models"][model]["cuts"] - 1
            passing = {d["depth"] for d in result["cells"] if d["model"]==model and d["contrast"]==word
                       and d["condition"]=="both" and d["bandwidth"]==result["primary_bandwidth"] and d["associated"]}
            earliest = terminal_depth
            if earliest not in passing:
                span = "none"
            else:
                while earliest-1 in passing:
                    earliest -= 1
                span = f"{earliest}–{terminal_depth}"
            flips = f'{r["order_flip_count"]}/{r["order_pairs"]}'
            correct = f'{r["correct"]}/{2*r["order_pairs"]}'
            table.append(f'| {label} | *{word}* | {r["gap_sd"]:.2f} [{lo:.2f}, {hi:.2f}] | {span} | {flips} | {correct} |')
    sums = [sum(terminal[m,w]["order_flip_count"] for w in words) for m in ("qwen","smol")]
    order_pairs = sum(terminal["qwen",w]["order_pairs"] for w in words)
    denominator = sum(r["matched_pairs"] for r in terminal.values())
    alignments = sum(int(np.count_nonzero(np.asarray(r["gaps_by_family_clue"]) > 0)) for r in terminal.values())
    replay_counts = {len(m["execution"]) for m in manifest["models"].values()}
    replays, = replay_counts
    values = dict(NEW_PROMPTS=result["prompts"], NEW_WORDS=len(words), NEW_ROBUST=robust,
                  NEW_SEAL_FIRST_WINS=int((seal_logits[:,0]>seal_logits[:,1]).sum()), NEW_SEAL_N=len(seal_logits),
                  NEW_SEAL_CORRECT=terminal["smol","seal"]["correct"],
                  NEW_OPTIONS=" and ".join(f"*{w}* ({' / '.join(t.strip() for t in design['choices'][w])})" for w in words),
                  NEW_ALIGNED=alignments, NEW_SENSE_N=denominator, NEW_RUNS=replays,
                  NEW_SEAL_FIRST=design["choices"]["seal"][0].strip(), NEW_SEAL_SECOND=design["choices"]["seal"][1].strip(),
                  NEW_CI=interval_key.removeprefix("bootstrap_"), NEW_QFLIPS=sums[0], NEW_SFLIPS=sums[1],
                  NEW_ORDER_N=order_pairs, NEW_FORMATS=len(design["families"]),
                  NEW_CLAUSES=sum(2*len(p) for p in design["clues"].values()), NEW_WIDTH=design["primary_bandwidth"],
                  NEW_CELL_N=f'{len(result["cells"]):,}', NEW_TABLE="\n".join(table))
    return {k:str(v) for k,v in values.items()}
