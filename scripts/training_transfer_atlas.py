"""Pack registered case-level vocabulary decisions into the offline grammar reader."""
from pathlib import Path

import numpy as np

from seed_analyze import digest, read
from semweft.seed_design import read_design
from semweft.transfer_panel import transfer_items


def reader_data(root: Path, pack, sources):
    outcome_path = "evidence/training_transfer_results.json"
    study = read(root / outcome_path)
    design_path = "data/training_transfer.toml"
    arrays_path = "evidence/training_transfer_items.npz"
    for name in (outcome_path, design_path, arrays_path):
        h = digest(root / name)
        if name != outcome_path and h != study["sources_sha256"][name]:
            raise ValueError(f"Unbound grammar reader input {name}")
        sources[name] = h
    spec = read_design(root / design_path)
    vocab, panels = transfer_items(spec["transfer"]["families"])
    items = [dict(item, panel=p) for p, rows in panels.items() for item in rows]
    shape = (len(study["seeds"]), len(study["arms"]), len(study["updates"]), len(items))
    with np.load(root / arrays_path, allow_pickle=False) as a:
        winners, margins = a["winner"], a["margin"]
        if (winners.shape != shape or margins.shape != shape or len(vocab)>256 or
                np.any((winners<0) | (winners>=len(vocab))) or not np.isfinite(margins).all()):
            raise ValueError("Invalid shape, vocabulary index or margin in grammar transfer reader")
        return dict(seeds=study["seeds"], arms=study["arms"], updates=study["updates"], items=items,
                    vocab=vocab, comparisons=study["comparisons"], sizes=study["panel_sizes"],
                    winners=pack(winners, "u1"), margins=pack(margins))
