import numpy as np
import pytest

from semweft.causal_geometry import ARMS, cue_frames, matched_states
from semweft.causal_statistics import effects


def test_matched_geometry_and_training_only_frames():
    rng = np.random.default_rng(15)
    hidden = rng.normal(size=(20, 3, 8))
    rows = [{"contrast":"bank", "split":"train" if i < 10 else "test"} for i in range(20)]
    frame = cue_frames(hidden, rows)["bank"][1]
    hidden[10:] += 1000
    second = cue_frames(hidden, rows)["bank"][1]
    np.testing.assert_array_equal(second.basis, frame.basis)
    probe = rng.normal(size=8)
    states = dict(zip(ARMS, matched_states(probe, frame, rng), strict=True))
    fiber = probe - states["fiber"]
    chart = probe - states["chart"]
    random = states["random"] - probe
    np.testing.assert_allclose(frame.basis @ fiber, 0, atol=2e-7)
    np.testing.assert_allclose(chart + fiber, probe - frame.center, atol=2e-7)
    np.testing.assert_allclose(frame.basis @ random, 0, atol=2e-7)
    assert abs(np.dot(random, fiber)) < 4e-7
    assert np.linalg.norm(random) == pytest.approx(np.linalg.norm(fiber), abs=2e-7)
    np.testing.assert_allclose(states["sham"], probe)


def test_balanced_block_effects_and_sham():
    rows = [dict(contrast="bank", family=f, sense=s, split="test") for f in ("a", "b") for s in (0,1)]
    b = np.array([[1,0],[0,1],[2,0],[0,2]], dtype=float)
    edited = np.broadcast_to(b[:,None,None,:], (4,2,4,2)).copy()
    edited[:,1,0] = b[:,::-1]
    s = effects(b, edited, rows, "test", 1, {"bootstrap_seed": 2, "bootstrap_replicates": 200}, {})
    end = next(r for r in s["pooled"] if r["depth"] == 1 and r["arm"] == "fiber")
    assert end["mean_aligned_delta"] == -3 and end["mean_abs_delta"] == 3
    assert end["flip_count"] == 4 and end["family_abs_delta"] == {"a": 2, "b": 4}
    assert end["family_interval"] == [2,4]
    assert all(r["flip_count"] == 0 and r["mean_abs_delta"] == 0 for r in s["pooled"] if r["arm"] == "sham")
