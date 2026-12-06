from pathlib import Path
import json
import sys

import numpy as np
import pytest

from semweft.causal_seed_statistics import summarize_causal_seeds
from semweft.seed_design import read_design
from semweft.training_corpus import SENSES, build_corpus

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_complete_seed_replay_with_exact_hook_and_natural_donor_controls():
    from causal_seed_result import result

    actual = result()
    expected = json.loads((ROOT / "evidence/causal_seed_results.json").read_bytes())
    assert actual == expected
    verify = actual["verification"]
    assert verify["independent_hook_vocab_logits"] == verify["full_vocab_logits"]
    assert verify["max_hook_replay_error"] == verify["max_full_donor_terminal_vocab_error"] == 0
    for row in actual["primary"]:
        assert len(row["unit_ids"]) == len(actual["design"]["seeds"])
        assert row["sign_flip"]["assignments"] == 2 ** len(row["unit_ids"])
    plan = read_design(ROOT / "data/causal_seed.toml")
    assert set(plan["fresh"]).isdisjoint(plan["original"] + plan["prior_extension"])


def test_foil_orientation_of_full_donor_and_zero_embedding_effect():
    ix = json.loads((ROOT / "evidence/causal_seed_index.json").read_bytes())
    _, rows = build_corpus()
    test = [r for r in rows if r.split == "test"]
    positions = {r.uid: j for j, r in enumerate(test)}
    choices = []
    for r in test:
        i = SENSES[r.label].cues.index(r.uid.rsplit(".", 1)[1])
        opposite = r.label ^ 1
        choices.append(positions[f"{r.family}.{opposite}.{SENSES[opposite].cues[i]}"])
    assert all(ix["examples"][j]["target_id"] == ix["examples"][v]["foil_id"] for j,v in enumerate(choices))
    j = ix["edits"].index("opposite_full")
    with np.load(ROOT / "evidence/causal_seed_observations.npz", allow_pickle=False) as obs:
        np.testing.assert_array_equal(obs["target"][:, -1, j], obs["foil"][:, -1, 0][:, choices])
        np.testing.assert_array_equal(obs["foil"][:, -1, j], obs["target"][:, -1, 0][:, choices])
        np.testing.assert_array_equal(obs["winner"][:, -1, j], obs["winner"][:, -1, 0][:, choices])
        assert np.max(obs["max_vocab_change"][:, 0, j]) == 0


def test_terminal_factorial_cancellation_can_hide_prompt_level_interactions():
    study = json.loads((ROOT / "evidence/causal_seed_results.json").read_bytes())
    endpoint = max(study["design"]["checkpoints"])
    cuts = {r["depth"]:r for r in study["factorial_descriptive"]
            if r["arm"]=="field" and r["step"]==endpoint}
    assert study["verification"]["max_terminal_reciprocity_error"] == 0.0
    assert cuts[2]["mean"] == 0.0 < cuts[2]["mean_abs"] < cuts[2]["max_abs"]
    assert cuts[0]["max_abs"] == 0.0
    donors = {r["recipient"]:r["opposite_donor"] for r in study["matched_donors"]}
    assert all(donors[d] == r for r,d in donors.items())


def test_reject_swapped_checkpoint_identity_and_arm_order():
    plan = read_design(ROOT / "data/causal_seed.toml")
    index = json.loads((ROOT / "evidence/causal_seed_index.json").read_bytes())
    index["checkpoints"][:2] = list(reversed(index["checkpoints"][:2]))
    with pytest.raises(ValueError, match="checkpoint"):
        summarize_causal_seeds(plan, index, {}, {})


def test_edit_coordinates_partition_raw_site_and_preserve_inputs():
    torch = pytest.importorskip("torch")
    from semweft.causal_seeds import edit_site

    site = torch.arange(12).reshape(2, 6)
    axes = [1, 3]
    fiber = [0, 2, 4, 5]
    donor, same, center = site + 20, site - 20, site[0] - 4
    swaps = {k: edit_site(site, donor, same, center, k, axes) for k in (
        "sham", "mean_fiber", "opposite_chart", "opposite_fiber", "same_sense_fiber", "opposite_full")}
    assert torch.equal(swaps["opposite_chart"][:, axes], donor[:, axes])
    assert torch.equal(swaps["opposite_chart"][:, fiber], site[:, fiber])
    for label, source in (("opposite_fiber",donor),("same_sense_fiber",same),("mean_fiber",center.expand_as(site))):
        assert torch.equal(swaps[label][:, axes], site[:, axes])
        assert torch.equal(swaps[label][:, fiber], source[:, fiber])
    assert torch.equal(swaps["opposite_full"], donor)
    assert torch.equal(swaps["sham"], site)
    assert torch.equal(site, torch.arange(12).reshape(2, 6))
