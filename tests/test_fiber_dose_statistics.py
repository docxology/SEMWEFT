"""Independent small cases illuminate cancellation, strict ties and held factor omissions."""
import numpy as np
import pytest

from semweft.fiber_dose_statistics import paired_dose_panel


def example():
    doses = np.array([0., .5, 1.])
    clues = [10, 20, 30]
    donors = [[20, 30], [10, 30], [10, 20]]
    baseline = np.zeros((2, 3, 2, 2))
    baseline[..., 0] = .5
    edits = np.broadcast_to(baseline[..., None, None, None, :], (2, 3, 2, 2, 3, 2, 2)).copy()
    for f, c, sense, slot in np.ndindex(2, 3, 2, 2):
        endpoint = f + clues.index(donors[c][slot]) + 1.
        residual = 4. if sense else -4.
        effects = [0., .5 * endpoint + residual, endpoint]
        edits[f,c,sense,slot,:,1,0] += np.asarray(effects) * (1 - 2*sense)
    return baseline, edits, doses, dict(formats=["a","b"], clues=clues, donor_clues=donors)


def test_pairwise_chord_and_deletions_in_both_clue_roles():
    baseline, edits, doses, factors = example()
    result = paired_dose_panel(baseline,edits,doses,**factors)
    midpoint = result["doses"][1]
    assert result["recipient_n"] == 12
    assert result["n"] == 24
    assert midpoint["mean_departure_nats"] == 0
    assert midpoint["mean_absolute_departure_nats"] == 4
    assert result["doses"][-1]["mean_effect_nats"] == 2.5
    for d in result["joint_deletions"]:
        fleft = int(d["format"] == "a")
        donors_left = [j for j,c in enumerate(factors["clues"]) if c != d["clue"]]
        assert d["n"] == 4
        assert d["curve_nats"][-1] == 1 + fleft + np.mean(donors_left)
    assert {r["n"] for r in result["single_format_deletions"]} == {12}
    assert {r["n"] for r in result["single_clue_deletions"]} == {8}


def test_ties_endpoint_returns_and_nonuniform_grid():
    baseline, edits, doses, factors = example()
    doses[1] = .2
    baseline[..., 0] = 1.
    edits[..., 0] = 1.
    edits[..., 1, 1, 0] = -1.
    # Make every first-format, first-clue, first-sense recipient end in a tie.
    edits[0,0,0,:,-1,1,0] = 0.
    p = paired_dose_panel(baseline,edits,doses,**factors)
    flips = p["sampled_reversals"]["opposite"]
    assert flips["first_sampled_counts"] == [0,24,0]
    assert (flips["returned_to_intact_winner"],flips["ended_tied_after_flip"]) == (22,2)
    assert p["doses"][-1]["opposite_vs_intact"]["either_tied"] == 2
    assert p["doses"][-1]["opposite_vs_intact"]["count"] == 0
    # Only the two tied endpoints have a nonzero endpoint effect (-1).
    assert p["doses"][1]["mean_departure_nats"] == pytest.approx(.2 * 2 / 24)


def test_incomplete_donor_grid_nonfinite_and_unordered_doses_fail():
    z, edits, doses, factors = example()
    with pytest.raises(ValueError, match="other held clue"):
        paired_dose_panel(z, edits, doses, **{**factors,"donor_clues":[[10,30],[10,30],[10,20]]})
    with pytest.raises(ValueError,match="strictly"):
        paired_dose_panel(z,edits,[0,1,.5],**factors)
    edits[0,0,0,0,0,0,0] = np.nan
    with pytest.raises(ValueError,match="finite"):
        paired_dose_panel(z,edits,doses,**factors)


def test_cli_exact_result_including_integer_ids_and_preservation(tmp_path):
    import hashlib
    import json
    from semweft.cli import main

    z, edits, doses, factors = example()
    factors["formats"] = np.array([7,17])
    path = tmp_path/"one.npz"
    report = tmp_path/"reports"/"one.json"
    payload = dict(schema_version=1,intact_logits=z,edited_logits=edits,doses=doses,**factors)
    np.savez(path,**payload)
    command = ["dose-panel",str(path),"--output",str(report)]
    assert main(command)==0
    original = report.read_bytes()
    received = json.loads(original)
    assert received["input_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert received["panel"] == paired_dose_panel(z,edits,doses,**factors)
    assert main(["dose-panel",str(path),"--output",str(path)])==2
    np.savez(path,**{**payload,"schema_version":2})
    assert main(command)==2 and report.read_bytes()==original
    np.savez(path,**{**payload,"formats":np.array([dict(a=1),dict(b=2)],dtype=object)})
    assert main(command)==2 and report.read_bytes()==original


def test_outcome_words_follow_changed_peak_and_return_records(tmp_path):
    import json
    from pathlib import Path
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"scripts"))
    from paper_fiber_dose_values import INPUTS, values
    for name in INPUTS:
        dest = tmp_path/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((root/name).read_bytes())
    path = tmp_path/INPUTS[0]
    data = json.loads(path.read_bytes())
    for model in data["models"].values():
        for word, record in model["words"].items():
            peak = record["peaks"]
            cell, = (r for r in peak["cells"] if r["depth"]==peak["cuts"]-1 and r["bandwidth"]==data["primary_bandwidth"])
            cell["full"] = None if word=="bat" else True
            for k in ("drop_family","drop_clue","drop_joint"):
                cell[k] = [cell["full"]] * len(cell[k])
            for p in record["panels"]:
                for row in p["sampled_reversals"].values():
                    row["returned_to_intact_winner"] = 0
                    row["returned_minimum_abs_intact_margin_nats"] = None
    path.write_text(json.dumps(data))
    x = values(tmp_path)
    assert "*bat* had undefined terminal calibration in each checkpoint" in x["DOSE_PEAK_ABSTRACT"]
    assert "*seal* retained the terminal peak match" in x["DOSE_PEAK_ABSTRACT"]
    assert "Among curves returning" not in x["DOSE_REVERSAL_SUMMARY"]
