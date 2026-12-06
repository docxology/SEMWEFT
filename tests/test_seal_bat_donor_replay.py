"""Regression checks for concordance between raw archived tokens and reported effects."""
import json
from pathlib import Path

import numpy as np
import pytest

from semweft.fresh_targets import prompts


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"


@pytest.mark.parametrize("model,word", [("qwen","bat"), ("qwen","seal"), ("smol","bat"), ("smol","seal")])
def test_equal_dose_signed_margins_and_crossed_deletions(model, word):
    read = lambda p: json.loads(p.read_bytes())
    rows = prompts(read(ROOT / "data/seal_bat.json"))
    summary = read(EVIDENCE / "seal_bat_donor_results.json")["models"][model]
    audit = read(EVIDENCE / f"seal_bat_donor_{model}_audit.json")
    same = audit["arms"].index("same_equal_norm_fiber")
    opposite = audit["arms"].index("opposite_equal_norm_fiber")
    signed, blocks = [], []
    with np.load(EVIDENCE / f"seal_bat_donor_{model}.npz", allow_pickle=False) as obs:
        logits = obs["logits"].astype(np.float64)
        for n, receiver_id in enumerate(obs["receivers"]):
            row = rows[receiver_id]
            if row["contrast"] != word:
                continue
            target = row["sense"]
            for j,(same_id,opposite_id) in enumerate(obs["donors"][n]):
                donor = rows[same_id]
                assert rows[opposite_id]["clue"] == donor["clue"] != row["clue"]
                assert donor["sense"] == target == 1 - rows[opposite_id]["sense"]
                start = j * (len(audit["arms"])-1)
                two = logits[n, :, start + opposite] - logits[n, :, start + same]
                signed.append(two[:,target] - two[:,1-target])
                blocks.append((row["family"], row["clue"], donor["clue"]))
    assert len(signed) == 192
    saved = [r for r in summary["specificity"] if r["contrast"] == word and r["part"] == "equal_norm_fiber"]
    values = np.asarray(signed)
    np.testing.assert_allclose([r["mean"] for r in saved], values.mean(axis=0), rtol=0, atol=1e-12)
    assert np.all(values[:, 0] == 0)
    for fmt in {b[0] for b in blocks}:
        for clue in {b[1] for b in blocks}:
            keep = [f != fmt and c != clue and d != clue for f,c,d in blocks]
            # Three formats x three receiver clues x two alternate donor clues x both senses and orders.
            assert sum(keep) == 72
            expected = values[keep].mean(axis=0)
            actual = [r["exploratory_family_and_clue_delete"][f"{fmt}/{clue}"] for r in saved]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
