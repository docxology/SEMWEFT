import copy
import json
from pathlib import Path

import numpy as np
import pytest

from semweft.fresh_targets import prompts
from semweft.fresh_targets_statistics import analyze_condition
from semweft.lexical_design import prompts as primary_prompts

ROOT = Path(__file__).resolve().parents[1]


def test_factorial_rosters_and_option_counterfactual():
    design = json.loads((ROOT/"data/fresh_targets.json").read_bytes())
    rows = prompts(design)
    assert len(rows) == len({r["id"] for r in rows}) == len({r["text"] for r in rows}) == 512
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        assert first["text"].split("\nChoose")[0] == second["text"].split("\nChoose")[0]
        labels = [s.strip() for s in design["choices"][first["contrast"]]]
        assert (first["order"], second["order"]) == (0,1)
        assert first["text"].endswith(f"Choose {labels[0]} or {labels[1]}. Topic:")
        assert second["text"].endswith(f"Choose {labels[1]} or {labels[0]}. Topic:")
    bad = copy.deepcopy(design)
    bad["clues"]["seal"][4][0] += " trawler wax"
    with pytest.raises(ValueError, match="Overlapping clue"):
        prompts(bad)


def test_generalized_backend_matches_closed_primary_measurement():
    design = json.loads((ROOT/"data/lexical_design.json").read_bytes())
    rows = prompts(design)
    assert rows == primary_prompts(design)
    reference = json.loads((ROOT/"evidence/lexical_results.json").read_bytes())
    with np.load(ROOT/"evidence/lexical_observations.npz", allow_pickle=False) as data:
        cells, endpoint = analyze_condition("qwen", "bat", "both", rows, data["qwen_pc1"], data["qwen_logits"], design)
    match = lambda row: (row["model"], row["contrast"], row["condition"]) == ("qwen", "bat", "both")
    assert cells == list(filter(match, reference["cells"]))
    assert [endpoint] == list(filter(match, reference["endpoints"]))
