"""Anchor-site patching, the second-family replay and the validation-grammar test."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import anchor_run
import family_study
import paper_round_values
import validation_grammar
from record_equality import assert_close_records

ANCHOR = json.loads((ROOT / anchor_run.RESULT).read_bytes())
FAMILY = json.loads((ROOT / family_study.RESULT).read_bytes())
VALIDATION = json.loads((ROOT / validation_grammar.RESULT).read_bytes())


def test_archived_records_are_their_own_recomputation():
    assert anchor_run.analyze() == ANCHOR
    assert_close_records(json.loads(json.dumps(family_study.analyze())), FAMILY)
    assert_close_records(json.loads(json.dumps(validation_grammar.analyze())), VALIDATION)


def test_structural_controls_of_the_anchor_patch_are_exactly_zero():
    for checkpoint in ANCHOR["checkpoints"].values():
        after = checkpoint["orders"]["clue_after"]["sites"]["anchor"]
        assert all(row["max_abs_change"] == 0 and row["winner_changes"] == 0 for row in after)
        for order in checkpoint["orders"].values():
            for site in ("anchor", "cue"):
                assert order["sites"][site][0]["max_abs_change"] == 0
            assert order["sites"]["anchor"][-1]["max_abs_change"] == 0


def test_terminal_cue_swap_change_is_set_by_the_donor_margins():
    """A whole terminal cue swap yields the donor's logits, so the mean change equals minus twice the mean margin."""
    for checkpoint in ANCHOR["checkpoints"].values():
        for order in checkpoint["orders"].values():
            assert order["sites"]["cue"][-1]["mean_change"] == pytest.approx(-2 * order["mean_margin"], abs=1e-4)


def test_anchor_battery_obeys_the_length_control():
    from semweft.anchor_patching import roster, shape

    design = json.loads((ROOT / anchor_run.DESIGN).read_bytes())
    texts = {axes: text for axes, text, _ in roster(design)}
    assert len(texts) == int(np.prod(shape(design)))
    for axes, text in texts.items():
        mate = list(axes)
        mate[4] = 1 - mate[4]
        assert sorted(text.split()) == sorted(texts[tuple(mate)].split())
    registration = json.loads((ROOT / anchor_run.REGISTRATION).read_bytes())
    assert registration["outcomes_observed"] is False and "mechanics check" in registration["epoch"]


def test_family_study_reuses_the_archived_base_records():
    published = json.loads((ROOT / "evidence/component_results.json").read_bytes())
    base = FAMILY["checkpoints"]["base"]["component"]
    for word, cell in base["words"].items():
        terminal = published["models"]["smol"]["words"][word]["panels"][-1]
        assert cell["donor_contrast"]["whole"] == pytest.approx(terminal["whole"]["mean"])
    factorial = json.loads((ROOT / "evidence/factorial_results.json").read_bytes())
    assert FAMILY["checkpoints"]["base"]["factorial"]["held"]["correct"] == factorial["models"]["smol"]["pooled"]["correct"]
    pair = FAMILY["factorial_base_against_instruct"]
    assert pair["both_correct"] + pair["first_only"] == FAMILY["checkpoints"]["base"]["factorial"]["held"]["correct"]
    assert pair["both_correct"] + pair["second_only"] == FAMILY["checkpoints"]["instruct"]["factorial"]["held"]["correct"]


def test_validation_weight_follows_the_registered_rule_and_seeds_are_new():
    weight, _ = validation_grammar.selected_weight()
    assert VALIDATION["selected_weight"] == weight
    archived = {row["seed"] for row in json.loads((ROOT / "evidence/budget_results.json").read_bytes())["paired_counts"]}
    import tomllib
    archived |= set(tomllib.loads((ROOT / "data/training_weights.toml").read_text())["seeds"])
    assert not archived & set(VALIDATION["seeds"])
    for panel in VALIDATION["panels"].values():
        for contrast in panel["contrasts"]:
            assert contrast["interval"][0] <= contrast["mean"] <= contrast["interval"][1]


def test_validation_arms_reproduce_the_registered_field_loss():
    torch = pytest.importorskip("torch")
    from semweft.training_validation import run_arm

    items = validation_grammar.panels()
    small = {name: rows[:8] for name, rows in items.items()}
    a = run_arm("field", 2003, 2.0, small, steps=2, save_steps=(0, 2))
    b = run_arm("shuffled", 2003, 2.0, small, steps=2, save_steps=(0, 2))
    assert a["initial_sha256"] == b["initial_sha256"] and a["batch_schedule_sha256"] == b["batch_schedule_sha256"]


def test_prose_tables_have_one_row_per_reported_cell():
    values = paper_round_values.values(ROOT)
    assert values["AN_TABLE"].count("\n") + 1 == 4 * 2 * 2
    assert values["VG_TABLE"].count("\n") + 1 == 4
