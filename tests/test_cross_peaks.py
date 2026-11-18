from itertools import product
import json
from pathlib import Path

import numpy as np

from semweft.cross_peaks import cell_at, project_anchors, terminal_diagnostics, terminal_stability
from semweft.depth_design import prompts
from semweft.depth_statistics import PEAK_RULE, peak_curve


def test_families_and_scenarios_independent_of_historical_corpus():
    root = Path(__file__).resolve().parents[1] / "data"
    new = json.loads((root / "cross_design.json").read_text())
    original = json.loads((root / "depth_design.json").read_text())
    rows = prompts(new)
    assert {f[0] for f in new["families"]}.isdisjoint(f[0] for f in original["families"])
    assert len({r["text"] for r in rows}) == 288
    for family, split, *_ in new["families"]:
        for contrast in new["contrasts"]:
            matched = [r for r in rows if r["family"] == family and r["contrast"] == contrast]
            assert {r["split"] for r in matched} == {split}
            assert sorted((r["sense"], r["first_option"]) for r in matched) == list(product((0, 1), repeat=2))
    def clauses(design, split):
        return {c for term in design["contrasts"].values() for sense in term[split] for c in sense}
    assert clauses(new, "train").isdisjoint(clauses(new, "test"))
    assert (clauses(new, "train") | clauses(new, "test")).isdisjoint(
        clauses(original, "train") | clauses(original, "test"))


def test_heldout_edits_leave_training_charts_and_other_rows_unchanged():
    rows = [{"split": s, "contrast": "x"} for s in ["train"]*4 + ["test"]*3]
    raw = np.random.default_rng(42).normal(size=(7, 2, 5)).astype("f4")
    raw[:, 0, :] = raw[0, 0, :]
    first = project_anchors(raw, np.ones(5), 1e-5, rows)
    raw[-1, 1, :] *= -1
    second = project_anchors(raw, np.ones(5), 1e-5, rows)
    np.testing.assert_array_equal(first[:-1], second[:-1])
    assert np.count_nonzero(first[:, 0]) == 0


def test_cluster_multisets_equal_all_ordered_bootstraps_and_keep_sense_pairing():
    train = np.array([-1.0, -1.2, 0.9, 1.1])
    x = np.array([-1., 1., -.95, .9, -.3, .05])
    sense = np.tile([0, 1], 3)
    block = np.repeat(["a", "b", "c"], 2)
    result, swapped = terminal_stability({"qwen": (train, x), "smol": (train, -x)},
                                         sense, block, .35, PEAK_RULE)
    both = 0
    for sampled in product(["a", "b", "c"], repeat=3):
        idx = np.concatenate([np.flatnonzero(block == f) for f in sampled])
        both += all(peak_curve(train, m[idx], sense[idx], .35)["associated"] for m in (x, -x))
    assert result["both"] == both and result["total"] == 27 and swapped["total"] == 8
    cell, _ = cell_at(np.ones_like(train), x, sense, block, .35, PEAK_RULE)
    assert cell["robust"] is None and cell["deletion_by_family"] == {}


def test_train_oriented_concordance_rejects_consistent_heldout_reversal():
    train = np.array([-1.1, 1.1, -1., 1.])
    test = -np.tile(train, 2)
    train_senses = np.tile([0, 1], 2)
    held_senses = np.tile([0, 1], 4)
    block = np.repeat(["a", "b"], 4)
    variant = np.tile([0, 0, 1, 1], 2)
    diag = terminal_diagnostics(train, train_senses, test, held_senses, block, variant, .35, PEAK_RULE)
    assert diag["matched_order_concordance"] == 0 and diag["matched_order_pairs"] == 4
    assert diag["mean_oriented_gap_sd"] < 0 and diag["wording_modes"]["0"]["robust"]
