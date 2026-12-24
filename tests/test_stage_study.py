"""The training-stage study, its raw-state checks and the matched training controls."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import paper_stage_values as stage_values
import stage_analyze
import training_controls
from record_equality import assert_close_records

RESULTS = json.loads((ROOT / stage_analyze.RESULT).read_bytes())
CHECKS = json.loads((ROOT / "evidence/stage_raw_checks.json").read_bytes())
CONTROLS = json.loads((ROOT / training_controls.RESULT).read_bytes())


def test_archived_records_are_their_own_recomputation():
    assert_close_records(stage_analyze.analyze(), json.loads(json.dumps(RESULTS)))
    assert_close_records(training_controls.analyze(), CONTROLS)


def test_registration_precedes_capture_and_binds_the_design():
    registration = json.loads((ROOT / "evidence/stage_registration.json").read_bytes())
    assert registration["outcomes_observed"] is False
    assert registration["bindings"]["data/stage_design.json"] == stage_analyze.sha(ROOT / "data/stage_design.json")
    for key, digests in CHECKS["bulk_sha256"].items():
        assert digests["receipt"]["started_utc"] > registration["utc"]
        assert digests["receipt"]["checkpoint"] == key
    control = json.loads((ROOT / training_controls.REGISTRATION).read_bytes())
    assert control["outcomes_observed"] is False and control["seeds"] == CONTROLS["seeds"]


def test_the_two_family_members_read_identical_tokens():
    receipts = {k: v["receipt"] for k, v in CHECKS["bulk_sha256"].items()}
    assert receipts["post"]["prompt_token_sha256"] == receipts["base"]["prompt_token_sha256"]
    assert receipts["post"]["prompt_token_sha256"] != receipts["small"]["prompt_token_sha256"]
    assert RESULTS["checkpoints"]["post"]["cut"] == RESULTS["checkpoints"]["base"]["cut"]


def test_published_checkpoints_reuse_their_archived_component_records():
    component = json.loads((ROOT / "evidence/component_results.json").read_bytes())
    for key, model in (("post", "qwen"), ("small", "smol")):
        for word, cell in RESULTS["checkpoints"][key]["words"].items():
            terminal = component["models"][model]["words"][word]["panels"][-1]
            assert cell["donor_contrast"]["whole"] == pytest.approx(terminal["whole"]["mean"])
            assert cell["donor_contrast"]["chart_allocation"] == pytest.approx(terminal["chart_allocation"]["mean"])


def test_paired_tables_partition_the_held_endings():
    for table in (RESULTS["base_minus_post"]["all"], RESULTS["chat"]["chat_minus_raw"]["all"]):
        assert table["both"] + table["first_only"] + table["second_only"] + table["neither"] + table["either_tied"] == table["n"]
    pair = RESULTS["base_minus_post"]["all"]
    assert pair["both"] + pair["first_only"] == RESULTS["checkpoints"]["post"]["held"]["intended_wins"]
    assert pair["both"] + pair["second_only"] == RESULTS["checkpoints"]["base"]["held"]["intended_wins"]
    chat = RESULTS["chat"]["chat_minus_raw"]["all"]
    assert chat["both"] + chat["second_only"] == RESULTS["chat"]["held"]["intended_wins"]


def test_allocations_sum_to_the_whole_donor_contrast():
    for checkpoint in RESULTS["checkpoints"].values():
        for cell in checkpoint["words"].values():
            donor = cell["donor_contrast"]
            assert donor["chart_allocation"] + donor["fiber_allocation"] == pytest.approx(donor["whole"], abs=1e-9)


def test_independent_numerators_reproduce_stored_margins_and_counts():
    for key, record in CHECKS["checkpoints"].items():
        numerators = record["numerators"]
        assert numerators["max_abs_margin_difference_nats"] < 1e-3
        assert numerators["independent_numerator_disagreement"] == 0
        stored = {donor: sum(cell["additive_failures"][donor]["strict_disagreement"]
                             for cell in RESULTS["checkpoints"][key]["words"].values()) for donor in ("same", "opposite")}
        assert numerators["independent_strict_disagreement"] == stored
    for replay in CHECKS["replay"].values():
        assert replay["identical_bytes"] is True


def test_head_plane_has_no_error_and_whole_donors_are_intact_states():
    for record in CHECKS["checkpoints"].values():
        assert record["hybrid_support"]["whole"]["nearest"]["max"] == pytest.approx(0, abs=1e-6)
        for word in record["head_error"].values():
            assert word["charts"]["head_plane"]["mean_sum_squared_error"] < 1e-20
            assert word["charts"]["principal_plane"]["omitted_weight_fraction"] > 0.5
        for word in record["chart_refits"].values():
            assert word["refits"] == len(word["rows"]) and word["all_omissions_pass"] <= word["full_pass"]


def test_control_arms_match_archived_fits_and_contrasts_are_consistent():
    assert CONTROLS["replication"]["field_endpoint_counts_reproduced"] == CONTROLS["replication"]["seeds"] == len(CONTROLS["seeds"])
    for contrast in CONTROLS["contrasts"]:
        differences = contrast["count_differences"]
        assert contrast["positive"] + contrast["zero"] + contrast["negative"] == len(differences) == len(CONTROLS["seeds"])
        assert contrast["mean"] == pytest.approx(sum(differences) / (len(differences) * CONTROLS["evaluated"]))
        assert contrast["interval"][0] <= contrast["mean"] <= contrast["interval"][1]


def test_arrangements_cover_the_three_diagonal_pairings():
    from semweft.training_controls import ARRANGEMENTS, diagonal_pairs

    pairings = {tuple(diagonal_pairs(a)) for a in ARRANGEMENTS.values()}
    assert len(pairings) == 3
    assert all(sorted(a) == [0, 1, 2, 3] for a in ARRANGEMENTS.values())


def test_control_losses_agree_with_the_registered_field_loss():
    torch = pytest.importorskip("torch")
    from semweft.training import TARGETS, emission_field_error
    from semweft.training_controls import center_error, field_error

    generator = torch.Generator().manual_seed(3)
    chart = torch.randn(16, 2, generator=generator)
    labels = torch.arange(4).repeat(4)
    assert float(field_error(chart, labels, TARGETS)) == pytest.approx(float(emission_field_error(chart, labels)), abs=1e-7)
    centers = torch.tensor(TARGETS)[labels]
    assert float(center_error(centers, labels, TARGETS)) == 0


def test_prose_values_follow_a_changed_outcome(tmp_path):
    for path in (*stage_values.INPUTS, *stage_values.READER_INPUTS):
        dest = tmp_path / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / path).read_bytes())
    path = tmp_path / stage_values.INPUTS[0]
    record = json.loads(path.read_bytes())
    record["checkpoints"]["base"]["words"]["bat"]["terminal_peak"]["full"] = False
    record["checkpoints"]["base"]["held"]["intended_wins"] = 7
    path.write_text(json.dumps(record))
    values = stage_values.values(tmp_path)
    assert values["ST_BASE_WINS"] == "7"
    assert int(values["ST_PEAK_ROBUST"]) == int(stage_values.values(ROOT)["ST_PEAK_ROBUST"]) - 1
    assert "| Qwen base | *bat* | fail |" in values["ST_PEAK_TABLE"]


def test_eight_noun_stage_record_and_replays():
    import stage_factorial

    record = json.loads((ROOT / stage_factorial.RESULT).read_bytes())
    assert json.loads(json.dumps(stage_factorial.analyze())) == record
    published = json.loads((ROOT / "evidence/factorial_results.json").read_bytes())
    for key, model in (("post", "qwen"), ("small", "smol")):
        assert record["replay"][key]["identical_bytes"] is True
        assert record["checkpoints"][key]["held"]["correct"] == published["models"][model]["pooled"]["correct"]
    pair = record["post_against_base"]
    assert pair["both_correct"] + pair["first_only"] + pair["second_only"] + pair["neither_correct"] + pair["either_tied"] == pair["n"]
    assert pair["both_correct"] + pair["first_only"] == record["checkpoints"]["post"]["held"]["correct"]
    assert pair["both_correct"] + pair["second_only"] == record["checkpoints"]["base"]["held"]["correct"]
    registration = json.loads((ROOT / stage_factorial.REGISTRATION).read_bytes())
    replay = json.loads((ROOT / stage_factorial.REPLAY).read_bytes())
    assert all(entry["receipt"]["started_utc"] > registration["utc"] for entry in replay.values())


def test_plane_classifier_is_matched_and_reduces_consistently():
    import training_plane_control

    record = json.loads((ROOT / training_plane_control.RESULT).read_bytes())
    assert training_plane_control.analyze() == record
    assert record["matched_to_field_arm"] is True and record["seeds"] == CONTROLS["seeds"]
    for contrast in record["contrasts"]:
        assert contrast["positive"] + contrast["zero"] + contrast["negative"] == len(record["seeds"])
        assert contrast["interval"][0] <= contrast["mean"] <= contrast["interval"][1]


def test_linear_reader_on_principal_coordinates_equals_the_projected_head():
    """Ordinary least squares on principal coordinates recovers the head read through the chart."""
    import stage_readers
    from semweft.depth_projection import fit_frame

    rng = np.random.default_rng(8)
    states = rng.normal(size=(60, 12)) * np.linspace(3, 0.3, 12)
    head = rng.normal(size=(12, 2))
    frame = fit_frame(states)
    coordinates = frame.project(states)
    margins = np.einsum("nk,kc->nc", states, head)
    fitted = stage_readers.ridge(coordinates, margins, 0.0)(coordinates)
    through_chart = np.einsum("nr,rc->nc", coordinates, np.einsum("rk,kc->rc", frame.basis, head)) + np.einsum("k,kc->c", frame.center, head)
    assert np.allclose(fitted, through_chart, atol=1e-9)


def test_reader_record_orders_the_frozen_head_and_wider_fits():
    record = json.loads((ROOT / "evidence/stage_readers.json").read_bytes())
    for checkpoint in record["checkpoints"].values():
        for cell in checkpoint.values():
            assert set(cell["readers"]["frozen_head_through_plane"]["splits"]) == {"held_format", "held_clue", "both_held"}
            for reader in cell["readers"].values():
                for split in reader["splits"].values():
                    assert all(0 <= v <= 1 for v in split["sign_agreement_per_contrast"])
