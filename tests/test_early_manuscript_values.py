"""Changing source evidence or the editorial selector must change the linked claims."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from paper_depth_values import values as depth_values
from paper_early_protocol_values import cue_material, edit_material, original_pair, selections, training_material
from paper_legacy_values import original_cues, synthetic_and_code


def saved(name):
    return json.loads((ROOT / "evidence" / (name + ".json")).read_bytes())


def link_inputs(tmp_path, paths):
    for rel in paths:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(ROOT / rel)


def write_selectors(tmp_path, before, after):
    relative = Path("data/manuscript_examples.toml")
    text = (ROOT / relative).read_text()
    assert before in text
    (tmp_path / relative).parent.mkdir(exist_ok=True)
    (tmp_path / relative).write_text(text.replace(before, after))


def test_depth_example_substitution_tracks_clue_and_both_signed_winners(tmp_path):
    selected = selections(ROOT)["depth"]
    link_inputs(tmp_path, ["data/depth_design.json", "evidence/depth_capture.json",
                           "evidence/depth_results.json", "evidence/depth_observations.npz"])
    write_selectors(tmp_path, selected["opening"], selected["companion"])
    alt = depth_values(tmp_path)
    original = depth_values(ROOT)
    for field in ("CLUE", "FIRST", "SECOND", "CHART", "FIBER", "FULL", "CHART_PREF", "FULL_PREF"):
        assert alt["DEPTH_OPENING_" + field] == original["DEPTH_COMPANION_" + field]
    assert alt["DEPTH_OPENING_CLUE"] != original["DEPTH_OPENING_CLUE"]
    assert alt["DEPTH_OPENING_FULL_PREF"] != original["DEPTH_OPENING_FULL_PREF"]
    # A change of illustration must leave the full held-out panel alone.
    assert alt["DEPTH_ENDPOINT_TABLE"] == original["DEPTH_ENDPOINT_TABLE"]
    assert len(alt["DEPTH_ENDPOINT_TABLE"].splitlines()) == int(alt["DEPTH_CONTRASTS"])


def test_anchor_example_reacts_to_prediction_and_condition(tmp_path):
    study = saved("qwen_fields")
    selector = selections(ROOT)["original_cues"]
    observed = cue_material(study, selector)
    row = original_pair(study, selector)[0]
    correct = row["sense"] == row["centroid_prediction"]
    row["centroid_prediction"] = "different" if correct else row["sense"]
    assert cue_material(study, selector)["Q_EXAMPLE_CORRECT"] == observed["Q_EXAMPLE_CORRECT"] + (-1 if correct else 1)
    link_inputs(tmp_path, ["evidence/qwen_fields.json", "evidence/process_checks.json"])
    alternative = next(r for r in study["rows"] if r["family"] == selector["family"] and r["variant"] != selector["variant"])
    write_selectors(tmp_path, f"variant = {selector['variant']}", f"variant = {alternative['variant']}")
    pair = original_pair(study, selections(tmp_path)["original_cues"])
    assert original_cues(tmp_path)["Q_EXAMPLE_FIRST_SCORE"] == f'{pair[0]["full_logodds"]:+.2f}'


def test_training_claim_tracks_measured_accuracy_and_rejects_stale_material():
    training = saved("training/summary")
    original = training_material(training)
    end = max(training["steps"])
    row = next(r for r in training["curves"] if (r["arm"], r["split"], r["step"]) == ("shuffled", "test", end))
    row["continuation_accuracy"]["mean"] -= .1
    difference = float(training_material(training)["TR_SHUF_ORD_DIFF"]) - float(original["TR_SHUF_ORD_DIFF"])
    assert difference == pytest.approx(-10)
    training["data_sha256"] = "mismatch"
    with pytest.raises(ValueError, match="Training corpus"):
        training_material(training)


def test_code_example_uses_selected_fixture_formula_and_outcomes(tmp_path):
    config = selections(ROOT)
    study = saved("niche_pairs")
    chosen = next(r for r in study["rows"] if r["name"] != config["editing"]["fixture"])
    link_inputs(tmp_path, ["evidence/synthetic_summary.json", "evidence/process_checks.json",
                           "evidence/history_trajectory.json", "data/history.json",
                           "evidence/niche_pairs.json", "evidence/niche_files.json"])
    write_selectors(tmp_path, f'fixture = "{config["editing"]["fixture"]}"', f'fixture = "{chosen["name"]}"')
    alternative = synthetic_and_code(tmp_path)
    replay = saved("niche_files")
    before = edit_material(study, replay, {"fixture": chosen["name"]})
    chosen["arms"]["apply"]["success"] = not chosen["arms"]["apply"]["success"]
    replay["observations_equal"] = not replay["observations_equal"]
    after = edit_material(study, replay, {"fixture": chosen["name"]})
    assert after["EDIT_APPLY_OUTCOME"] != before["EDIT_APPLY_OUTCOME"]
    assert after["EDIT_REPLAY_MATCH"] != before["EDIT_REPLAY_MATCH"]
    assert alternative["EDIT_TARGET"] == f'{chosen["scale"]}n{chosen["goal"]:+d}'
    assert alternative["EDIT_APPLY_FINAL"] == f'{chosen["scale"]}n{chosen["arms"]["apply"]["final"]:+d}'
