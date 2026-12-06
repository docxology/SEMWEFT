import json
from pathlib import Path

import numpy as np
import pytest

from semweft.lexical_design import prompts
from semweft.pretrained_donors import donor_roster, native_cuts, replacements
from semweft.pretrained_donor_statistics import effects


ROOT = Path(__file__).resolve().parents[1]


def test_sparse_native_cut_selection():
    assert native_cuts(30) == [0, 8, 15, 23, 30]
    assert native_cuts(28) == [0, 7, 14, 21, 28]
    with pytest.raises(ValueError):
        native_cuts(3)


def test_crossed_donors_exclude_the_receiver_clue_and_balance_order():
    rows=prompts(json.loads((ROOT/"data/lexical_design.json").read_bytes()))
    held,pairs=donor_roster(rows)
    assert pairs.shape == (len(held),3,2)
    for i, partners in zip(held,pairs,strict=True):
        receiver=rows[i]
        for s,o in partners:
            same, opposite = rows[s], rows[o]
            assert same["clue"] == opposite["clue"] != receiver["clue"]
            assert same["sense"] == receiver["sense"] != opposite["sense"]
            assert all(receiver[k] == same[k] == opposite[k] for k in ("family","contrast","order","condition"))


def test_subspace_exchange_and_zero_dose():
    raw=np.array([2.,4.,1.,0.])
    ds=np.array([[[3,1,1,0],[7,2,9,7]], [[4,0,0,0],[1,3,5,3]]],dtype=float)
    basis=np.eye(4)[:2]
    actual=replacements(raw,ds,basis)
    np.testing.assert_array_equal(actual[-1],raw)
    lanes=actual[:-1].reshape(2,8,4)
    np.testing.assert_array_equal(lanes[:,:2,:2],np.broadcast_to(raw[:2],(2,2,2)))
    np.testing.assert_array_equal(lanes[:,:2,2:],ds[:,:,2:])
    np.testing.assert_array_equal(lanes[:,2:4,:2],ds[:,:,:2])
    np.testing.assert_array_equal(lanes[:,4:6],ds)
    np.testing.assert_array_equal(lanes[0,6],raw)
    np.testing.assert_array_equal(lanes[0,7],raw)
    np.testing.assert_allclose(np.linalg.norm(lanes[1,6:8]-raw,axis=-1),[1,1],rtol=1e-6)


def test_delete_one_clue_excludes_both_roles():
    # A high effect when clue two is the donor, twice as high when it is the recipient.
    rows=[{"family":f,"condition":"both","contrast":"word","clue":c,"order":0,"sense":s}
          for f in ("a","b") for c in (0,1,2) for s in (0,1)]
    ids,partners=donor_roster(rows)
    arms=["same_fiber","opposite_fiber","sham"]
    logits=np.zeros((len(ids),1,5,2))
    for i,d in enumerate(partners):
        for j,(s,_) in enumerate(d):
            logits[i,0,2*j+1,0]=(-1)**rows[i]["sense"]*(7*(rows[s]["clue"]==2)+14*(rows[i]["clue"]==2))
    result=effects(rows,dict(receivers=ids,donors=partners,logits=logits,intact=np.zeros((len(ids),2))),
                   dict(cuts=[1],arms=arms,calibration_ranks={}))
    est=result["specificity"][0]
    assert est["mean"] == 7
    assert est["clue_delete_means"]["2"] == 0
    assert est["family_delete"] == [7,7]
