"""A different scientific outcome or display label must change the printed claim."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import paper_fresh_targets_values as fresh
import paper_late_protocol_values as late
import paper_stability_values as stability
import paper_transfer_values as transfer


def fixture(root, inputs, changed):
    """Link unchanged inputs and copy only records the test mutates."""
    for path in inputs:
        dest = root / path
        dest.parent.mkdir(exist_ok=True, parents=True)
        if path in changed:
            dest.write_bytes((ROOT / path).read_bytes())
        else:
            dest.symlink_to(ROOT / path)


def test_peak_prose_adapts_to_alternative_failures_and_undefined_cells(tmp_path):
    source, = stability.INPUTS
    fixture(tmp_path, stability.INPUTS, {source})
    path = tmp_path / source
    report = json.loads(path.read_bytes())
    primary = report["primary_bandwidth"]
    wide = min(w for w in report["bandwidths"] if w > primary)
    panels = {(p["model"],p["contrast"]):p for p in report["panels"]}
    def cell(panel, width):
        return next(c for c in panel["cells"] if c["depth"] == panel["cuts"]-1 and c["bandwidth"] == width)

    bat = cell(panels["qwen", "bat"], primary)
    bat["full"] = None
    for key in ("drop_joint", "drop_family", "drop_clue"):
        bat[key] = [None] * len(bat[key])
    seal_panel = panels["smol", "seal"]
    seal = cell(seal_panel, wide)
    seal["drop_joint"] = [True] * len(seal["drop_joint"])
    path.write_text(json.dumps(report))
    values = stability.values(tmp_path)
    assert values["STAB_BAT_FULL"] == "was undefined"
    assert values["STAB_BAT_PASS"] == "0"
    assert values["STAB_SEAL_EXCEPTIONS"] == "none"
    seal["drop_joint"][0] = seal["drop_joint"][-1] = False
    path.write_text(json.dumps(report))
    expected = ", ".join(f"*{seal_panel['family_ids'][i]}* / clue {seal_panel['clue_ids'][i]}" for i in (0,-1))
    assert stability.values(tmp_path)["STAB_SEAL_EXCEPTIONS"] == expected


def test_fresh_pair_text_and_concordance_follow_registered_material(tmp_path):
    design_path = "data/fresh_targets.json"
    result_path = "evidence/fresh_targets_results.json"
    fixture(tmp_path, fresh.INPUTS, {design_path,result_path})
    path = tmp_path / design_path
    design = json.loads(path.read_bytes())
    design["choices"]["seal"] = [" changed", " contrast"]
    path.write_text(json.dumps(design))
    path = tmp_path / result_path
    report = json.loads(path.read_bytes())
    before = fresh.values(tmp_path)
    e = next(r for r in report["endpoints"] if r["condition"] == "both" and r["model"] == "qwen")
    gaps = np.asarray(e["gaps_by_family_clue"])
    positive = np.count_nonzero(gaps > 0)
    e["gaps_by_family_clue"] = (-np.ones_like(gaps)).tolist()
    path.write_text(json.dumps(report))
    after = fresh.values(tmp_path)
    assert (after["NEW_SEAL_FIRST"], after["NEW_SEAL_SECOND"]) == ("changed", "contrast")
    assert int(after["NEW_ALIGNED"]) == int(before["NEW_ALIGNED"]) - positive


def test_model_example_follows_reversal_or_absence_and_display_alias(tmp_path):
    payload = "evidence/causal_qwen_logits.npz"
    metadata = "data/publication.yaml"
    fixture(tmp_path, transfer.INPUTS, {payload,metadata})
    publication = yaml.safe_load((tmp_path / metadata).read_bytes())
    publication["model_labels"]["qwen"] = "Example checkpoint"
    (tmp_path / metadata).write_text(yaml.safe_dump(publication))
    baseline = transfer.values(tmp_path)
    assert "Example checkpoint" in baseline["X_QWEN_REVERSAL_EXAMPLE"]
    with np.load(tmp_path / payload, allow_pickle=False) as source:
        archive = dict(source.items())
    protocol = json.loads((tmp_path / "data/causal_protocol.json").read_bytes())
    arm = protocol["arms"].index("fiber")
    archive["final_logits"][:,int(baseline["X_QWEN_MID"]),arm] = archive["baseline"]
    np.savez(tmp_path / payload, **archive)
    assert "no strict reversal" in transfer.values(tmp_path)["X_QWEN_REVERSAL_EXAMPLE"]


def test_evidence_join_changes_with_seed_signs_and_fiber_subset(tmp_path):
    causal = "evidence/causal_seed_results.json"
    factorial = "evidence/factorial_results.json"
    fixture(tmp_path, late.INPUTS, {causal,factorial})
    seeds = json.loads((tmp_path / causal).read_bytes())
    for r in seeds["primary"]:
        r["differences"] = [abs(x) for x in r["differences"]]
    (tmp_path / causal).write_text(json.dumps(seeds))
    fx = json.loads((tmp_path / factorial).read_bytes())
    fx["design"]["fiber_format_ids"] = fx["design"]["held_formats"]
    for r in fx["historical_comparison"]:
        for c in r["terminal_peaks"]:
            c["previous"]["full"] = False
    (tmp_path / factorial).write_text(json.dumps(fx))
    values = late.values(tmp_path)
    assert values["CSEED_NEG_SEEDS"] == "0"
    assert values["FX_FIBER_F"] == str(len(fx["design"]["held_formats"]))
    assert int(values["FX_SEAL_REPEAT_PASS"]) <= int(values["FX_SEAL_REPEAT_CELLS"]) // 2


def test_stored_confidence_level_is_independent_of_holm_alpha(tmp_path):
    import paper_seed_values as seeds
    source = "evidence/seed_replication.json"
    intervals = "evidence/seed_intervals.json"
    fixture(tmp_path, (source, intervals, "data/seed_trace.toml", "evidence/seed_depth.json"), {source, intervals})
    path = tmp_path / source
    report = json.loads(path.read_bytes())
    report["analysis"]["familywise_alpha"] = 0.2
    path.write_text(json.dumps(report))
    # The printed level belongs to the shared exact-interval record.
    shared = json.loads((tmp_path / intervals).read_bytes())
    shared["level"] = 0.9
    (tmp_path / intervals).write_text(json.dumps(shared))
    values = seeds.values(tmp_path)
    assert values["SEED_PRIMARY_ALPHA"] == "0.2"
    assert values["SEED_CI_LEVEL"] == "90"


def test_interval_record_for_other_seeds_is_refused(tmp_path):
    import paper_seed_values as seeds
    source = "evidence/seed_replication.json"
    intervals = "evidence/seed_intervals.json"
    fixture(tmp_path, (source, intervals, "data/seed_trace.toml", "evidence/seed_depth.json"), {intervals})
    shared = json.loads((tmp_path / intervals).read_bytes())
    for row in shared["accuracy_contrasts"]:
        row["mean"] += 0.01
    (tmp_path / intervals).write_text(json.dumps(shared))
    with pytest.raises(ValueError, match="disagree on the mean"):
        seeds.values(tmp_path)


def test_dose_abstract_reflects_mixed_and_undefined_measured_outcomes(tmp_path):
    import paper_fiber_dose_values as dose
    result = dose.INPUTS[0]
    fixture(tmp_path, dose.INPUTS, {result})
    path = tmp_path / result
    study = json.loads(path.read_bytes())
    # Preserve all other real panels and change only the held-out terminal decision.
    peaks = study["models"]["qwen"]["words"]["bat"]["peaks"]
    terminal, = (row for row in peaks["cells"] if row["depth"] == peaks["cuts"] - 1
                 and row["bandwidth"] == study["primary_bandwidth"])
    terminal["full"] = None
    path.write_text(json.dumps(study))
    abstract = dose.values(tmp_path)["DOSE_PEAK_ABSTRACT"]
    assert "*bat* had undefined terminal calibration in Qwen" in abstract
    assert "*bat* retained the terminal peak match under every format and clue omission tested in Smol" in abstract
