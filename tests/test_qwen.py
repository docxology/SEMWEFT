from pathlib import Path
import json
import numpy as np
import pytest

from semweft.corpus import contexts
from semweft.qwen import coordinates, inner, occurrence_index, pca_basis

ROOT = Path(__file__).resolve().parents[1]


def test_no_family_or_prompt_leaks_between_splits():
    corpus=contexts()
    groups={s:{d.family for d in corpus if d.split==s} for s in ("train","test")}
    assert not groups["train"] & groups["test"]
    assert len({d.text for d in corpus})==32
    for group in groups.values():
        for family in group:
            assert [d.sense for d in corpus if d.family==family].count("finance")==2
            assert [d.sense for d in corpus if d.family==family].count("geography")==2


def test_offset_is_exact_and_unique():
    assert occurrence_index("the bank",[(0,3),(3,8)]," bank")==1
    for text, offsets in [("a bank and bank",[(0,1),(1,6)]),("a bank",[(0,1),(1,3),(3,6)])]:
        with pytest.raises(ValueError):
            occurrence_index(text,offsets," bank")


def test_projection_and_signed_reconstruction():
    rng=np.random.default_rng(991)
    x=rng.normal(size=(12,8)); w=rng.normal(size=8)
    mean,basis=pca_basis(x[:8],2)
    np.testing.assert_allclose(basis@basis.T,np.eye(2),atol=1e-12)
    for h in x[8:]:
        p=coordinates(coordinates(h-mean,basis),basis.T)
        assert inner(mean,w)+inner(p,w)+inner(h-mean-p,w)==pytest.approx(h@w)
    with pytest.raises(ValueError):
        pca_basis(np.ones((8,8)),2)


def test_real_heldout_landscape_and_fidelity_metrics():
    report=json.loads((ROOT/"evidence"/"qwen_fields.json").read_text())
    test=[r for r in report["rows"] if r["split"]=="test"]
    assert 0 < report["max_closure_error"] < 2e-4
    for r in report["rows"]:
        assert len(r["ids"])==len(r["prefix_xy"])==len(r["prefix_logodds"])==r["token_count"]
        assert r["ids"][r["bank_index"]]==r["bank_token"]==6073
        assert 0 < sum(r["option_probability"]) <= 1
        assert sum(r["option_probability"]) > 0
        np.testing.assert_allclose(r["prefix_xy"][r["bank_index"]],r["bank_xy"],atol=1e-8)
        assert r["prefix_logodds"][-1]==pytest.approx(r["full_logodds"],abs=2e-5)
    obs=np.array([r["full_logodds"] for r in test]); sst=np.square(obs-obs.mean()).sum()
    for d in (1,2):
        residual=np.array([r["decomposition"][d-1]["fiber"] for r in test])
        assert report["heldout_retained_logodds_r2"][str(d)]==pytest.approx(1-residual@residual/sst,abs=1e-5)
