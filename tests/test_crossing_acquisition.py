"""Protect the material crossing, donor identities, and independent raw reconstruction."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from crossing_io import DESIGN, MANIFEST, publish, read, validate
from crossing_raw_audit import components
from semweft.fiber_dose_design import prompt, stem


def test_cross_material_uses_original_wording_and_matched_held_splits():
    design=read(ROOT/DESIGN)
    early=read(ROOT/'data/seal_bat.json')
    late=read(ROOT/'data/fiber_dose_design.json')
    for idx,(name,text) in enumerate(design['formats'].items()):
        meta=design['format_metadata'][name]
        origin=meta['origin']
        assert text==(early['families'][name][1] if origin=='replication' else late['formats'][name])
        assert name in design[meta['split']+'_formats']
        for i,clue in enumerate(design['clue_metadata']):
            parent=early if clue['origin']=='replication' else late
            for w,word in enumerate(design['words']):
                assert design['clues'][word][i]==parent['clues'][word][clue['source_index']]
                text=stem(design,w,idx,i,1)
                assert text in prompt(design,w,idx,i,1,0,0)
                assert text in prompt(design,w,idx,i,1,3,1)
    for factor in ('formats','clues'):
        for split in ('calibration','held'):
            seq=design[split+'_'+factor]
            origins=[(design['format_metadata'] if factor=='formats' else design['clue_metadata'])[k]['origin'] for k in seq]
            assert origins==['replication']*3+['dose']*3


def test_mismatched_donor_origin_is_rejected(tmp_path):
    spec=read(ROOT/DESIGN)
    control=read(ROOT/MANIFEST)['models']['smol']
    with np.load(ROOT/'evidence/crossing_smol.npz',allow_pickle=False) as archived:
        arrays={k:archived[k] for k in archived.files}
    arrays['donor_clues'][0,0]=spec['held_clues'][-1]
    path=tmp_path/'different.npz'
    np.savez_compressed(path,**arrays)
    with pytest.raises(ValueError,match='donor roster'):
        validate(path,spec,control)


def test_calibrated_gram_plane_matches_svd_and_zero_rank_embedding():
    rng=np.random.default_rng(416)
    rows=rng.normal(size=(14,37))
    _,basis=components(rows,2)
    _,_,standard=np.linalg.svd(rows-rows.mean(axis=0),full_matrices=False)
    np.testing.assert_allclose(basis.T @ basis,standard[:2].T @ standard[:2],atol=1e-12)
    mean,constant=components(np.repeat(rows[:1],7,axis=0),1)
    np.testing.assert_array_equal(mean,rows[0])
    assert not constant.any()


def test_evidence_republication_preserves_original_bytes(tmp_path):
    target=tmp_path/'accepted'
    publish(target,b'first')
    publish(target,b'first')
    with pytest.raises(ValueError,match='differ'):
        publish(target,b'replacement')
    assert target.read_bytes()==b'first'
