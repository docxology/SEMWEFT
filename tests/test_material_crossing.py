"""Keep crossing contrasts, strict decisions and donor-aware omissions aligned."""
import numpy as np
import pytest

from semweft.material_crossing import cue_panel, factorial_contrasts, oriented_gaps, terminal_panel


def test_factorial_contrasts_cancel_shared_slot_slopes_and_report_interaction():
    f,c = np.indices((3,4))
    x=np.stack([[f+c+2*i+4*j+6*i*j for j in range(2)] for i in range(2)])
    output=factorial_contrasts(x)
    for label,expected in (("format",5),("clue",7),("interaction",6)):
        assert output[label] == {"mean":expected,"joint":[expected]*12,"range":[expected,expected]}
    with pytest.raises(ValueError):
        factorial_contrasts(x[..., :1])


def test_orientation_and_degenerate_cuts():
    train=np.array([[[[3.,2.,1.],[1.,2.,1.]]]])
    test=np.broadcast_to(train,(2,2,1,1,2,3))
    gap,valid=oriented_gaps(train,test)
    assert valid.tolist()==[True,False,False]
    np.testing.assert_equal(gap[...,0],2.)
    assert np.isnan(gap[...,1:]).all()
    np.testing.assert_equal(oriented_gaps(-train,-test)[0],gap)


def test_calibrated_threshold_uses_only_calibration_and_matching_score():
    cal=np.zeros((2,3,2,2,2,2,2))
    # One scored pair has a large prior for its first token in every context.
    cal[...,0,0]=20.
    held=np.tile(cal,(2,2,1,1,1,1,1,1,1))
    perturb=np.array([1.,-1.]).reshape((2,1,1,1))
    held[...,0]+=perturb
    # Off-display scoring is intentionally counter-predictive.
    for d in range(2):
        held[...,d,:,1-d,0]-=2*perturb.reshape(2,1)
    q=cue_panel(cal,held)
    assert q["cells"][0]["accuracy"] == .75
    assert q["cells"][0]["calibrated_accuracy"] == 1.
    assert q["cells"][0]["display_score"][0][1]["calibrated_accuracy"]==0
    tied=cue_panel(cal,np.tile(cal,(2,2,1,1,1,1,1,1,1)))
    assert tied["cells"][0]["calibrated_correct"]==0
    assert tied["cells"][0]["calibrated_ties"]==tied["cells"][0]["n"]


def test_terminal_omits_alternate_clue_in_both_roles():
    donors=np.array([[[1,2],[2,0],[0,1]],[[2,1],[0,2],[1,0]]])
    z=np.zeros((2,2,3,3,2,2,2,2,2,2,2))
    for y,c,s,j in np.ndindex(2,3,2,2):
        target=s
        # The effect tracks the donor-slot label, not its ordering by position.
        z[:,y,:,c,s,:,:,j,1,:,target] = donors[y,c,j]+3*y
    report=terminal_panel(z,donors)
    item=report["cells"][0]
    assert item["mean_margin"]==1.
    assert item["joint"]==[1.5,1.,.5]*3
    assert report["contrasts"]["fiber"]["clue"]["range"]==[3.,3.]
    assert item["opposite_winners"]==0
    with pytest.raises(ValueError,match="other donor slot"):
        terminal_panel(z,np.zeros_like(donors))


def test_manuscript_material_statements_follow_changed_terminal_outcomes(tmp_path):
    import json
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    from paper_crossing_values import INPUTS, values
    report = json.loads((root / INPUTS[0]).read_bytes())
    for model in report["models"].values():
        for word in model["words"].values():
            for cell in word["cells"]:
                peak = next(row for row in cell["peaks"]["cells"]
                            if row["depth"] == word["cuts"] - 1 and row["bandwidth"] == report["primary_bandwidth"])
                peak["full"] = True
                cell["fiber"]["off_display_mean_margin"] = cell["fiber"]["mean_margin"]
    for path in INPUTS:
        dest = tmp_path / path
        dest.parent.mkdir(exist_ok=True,parents=True)
        if path == INPUTS[0]:
            dest.write_text(json.dumps(report))
        else:
            dest.symlink_to(root / path)
    bound = values(tmp_path)
    assert "failed only" not in bound["CROSS_ABSTRACT"]
    assert "*seal* passed on every material crossing" in bound["CROSS_ABSTRACT"]
    assert bound["CROSS_DISPLAY_SUMMARY"].startswith("No checkpoint and word")
