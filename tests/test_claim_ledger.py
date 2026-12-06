"""Cross-study counts quoted by the paper are regenerated from the archived records."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import claim_ledger
import paper_ledger_values as ledger_values
import paper_normalizer_values as normalizer
import paper_planar_values as planar

RECORD = json.loads((ROOT / claim_ledger.RESULT).read_bytes())


def fixture(root, changed):
    """Link unchanged inputs and copy only the records a test mutates."""
    for path in (*ledger_values.INPUTS, *RECORD["inputs_sha256"]):
        dest = root / path
        if dest.exists() or dest.is_symlink() or path.startswith(("scripts/", "src/")):
            continue
        dest.parent.mkdir(exist_ok=True, parents=True)
        if path in changed:
            dest.write_bytes((ROOT / path).read_bytes())
        else:
            dest.symlink_to(ROOT / path)


def test_archived_ledger_is_its_own_recomputation():
    assert claim_ledger.summarize() == RECORD


def test_join_partitions_every_crossed_material_cell():
    join = RECORD["peak_rule_join"]
    assert sum(join["table"].values()) == join["n"] == len(join["cells"])
    assert len({(c["model"], c["word"], c["format_origin"], c["clue_origin"]) for c in join["cells"]}) == join["n"]
    assert join["projected_pass"] == join["table"]["projected_pass_planar_pass"] + join["table"]["projected_pass_planar_fail"]
    # The planar count must agree with the chapter's own provider.
    assert str(join["planar_pass"]) == planar.values(ROOT)["PM_PASS"]
    assert str(join["n"]) == planar.values(ROOT)["PM_TOTAL"]
    for cell in join["cells"]:
        assert cell["planar_maxima"] == len(cell["planar_occupancy"])
        if cell["planar_pass"]:
            assert cell["planar_maxima"] == 2


def test_paired_accuracy_table_reproduces_both_marginals():
    acc = RECORD["displayed_accuracy"]
    first, second = acc["model_order"]
    paired = acc["paired"]
    assert sum(paired.values()) + acc["either_tied"] == acc["n"]
    assert paired["both_correct"] + paired["first_only"] == acc["correct"][first]
    assert paired["both_correct"] + paired["second_only"] == acc["correct"][second]
    assert paired["first_only"] + paired["second_only"] == acc["strict_disagreements"]
    assert paired["first_only"] - paired["second_only"] == acc["difference_correct"]


def test_additive_failures_match_the_terminal_normalization_chapter():
    add = RECORD["additive_failures"]
    printed = normalizer.values(ROOT)
    assert f'{add["n"]:,}' == printed["RMS_N"]
    assert f'{add["strict_disagreement"]:,}' == printed["RMS_REVERSE"]
    assert sum(d["strict_disagreement"] for d in add["by_donor"].values()) == add["strict_disagreement"]
    assert sum(d["n"] for d in add["by_donor"].values()) == add["n"]
    # A linear numerator leaves no strict disagreement, and every observed
    # disagreement lies farther from a tie than the stored closure in margin units.
    assert add["numerator"]["strict_disagreement"] == 0
    bands = list(add["tie_bands_nats"].values())
    assert all(a["cases"] <= b["cases"] and a["disagreements"] <= b["disagreements"] for a, b in zip(bands, bands[1:]))
    assert all(b["disagreements"] <= b["cases"] for b in bands)
    distance = add["disagreement_distance_from_tie_nats"]
    assert 0 < distance["min"] <= distance["median"] <= distance["max"]


def test_reciprocal_opposite_donors_cancel_in_sign_while_magnitudes_remain():
    for panel in RECORD["additive_failures"]["panels"]:
        if panel["donor"] == "opposite":
            assert abs(panel["mean_interaction"]) < 1e-6
            assert panel["mean_abs_interaction"] > 100 * abs(panel["mean_interaction"])


def test_dose_and_rare_component_totals():
    dose = RECORD["dose_windows"]
    assert dose["between_only"] <= dose["positive"] <= dose["paths"]
    assert dose["paths"] == sum(p["paths"] for p in dose["panels"])
    rare = RECORD["rare_component"]
    for row in rare["rows"]:
        assert row["probability_no_member"] == pytest.approx((1 - rare["weight"]) ** row["n"])
    smallest = min(rare["rows"], key=lambda r: r["n"])
    # Most failures at the smallest sample had rare-component members present.
    assert smallest["not_recovered"] / smallest["replicates"] > 10 * smallest["probability_no_member"]


def test_join_prose_follows_a_changed_planar_outcome(tmp_path):
    fixture(tmp_path, {claim_ledger.PLANAR})
    path = tmp_path / claim_ledger.PLANAR
    study = json.loads(path.read_bytes())
    index = study["widths"].index(study["primary"])
    cell = study["models"]["qwen"]["bat"][0]["terminal"][index]
    cell["sense_matched_pair"] = True
    cell["modes"], cell["occupancy"] = cell["modes"][:2], [[0, 9], [9, 0]]
    path.write_text(json.dumps(study))
    join = claim_ledger.peak_rule_join(tmp_path)
    assert join["table"]["projected_pass_planar_pass"] == RECORD["peak_rule_join"]["table"]["projected_pass_planar_pass"] + 1
    names = ledger_values.model_names(tmp_path)
    text = ledger_values.join_values(join, names)
    assert text["LG_JOIN_LINE_ONLY"] == str(RECORD["peak_rule_join"]["table"]["projected_pass_planar_fail"] - 1)
    assert "Qwen *bat* E/L" in text["LG_JOIN_ONLY_CELLS"] and "E/E and E/L, Qwen" not in text["LG_JOIN_ONLY_CELLS"]


def test_paired_sentence_reports_ties_instead_of_a_partition():
    acc = json.loads(json.dumps(RECORD["displayed_accuracy"]))
    acc["either_tied"] = 3
    names = ledger_values.model_names(ROOT)
    sentence = ledger_values.accuracy_values(acc, names)["LG_ACC_PAIRED_SENTENCE"]
    assert sentence.startswith("3 questions had an exactly tied margin")


def test_numerators_are_linear_in_the_edit_for_synthetic_corners():
    """N_w - N_c - N_f + N_r vanishes for an affine numerator whatever the scales are."""
    rng = np.random.default_rng(3)
    weight, base, chart, fiber = rng.normal(size=(4, 32))
    states = np.stack([base, base + chart, base + fiber, base + chart + fiber])
    numerators = states @ weight
    scales = np.sqrt((states ** 2).mean(1))
    margins = numerators / scales
    assert numerators[3] - numerators[1] - numerators[2] + numerators[0] == pytest.approx(0, abs=1e-12)
    assert abs(margins[3] - margins[1] - margins[2] + margins[0]) > 1e-6
