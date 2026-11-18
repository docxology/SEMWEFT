"""Check the scientific quantities shown by the two atlas editions against the records."""
import base64
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from semweft.depth_views import comparative_seed_curve, layer_profile


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("depth_browser_builder", ROOT / "scripts/build_depth_explorer.py")
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


@pytest.fixture(scope="module")
def study():
    return builder.assemble()


def test_mode_locations_and_deletions_bind_to_all_recomputed_curves(study):
    grid = np.asarray(study["peak_grid"])
    for cut in study["peaks"]:
        y = np.frombuffer(base64.b64decode(cut["density"]["bytes"]), dtype="<f8")
        assert len(grid) == len(y)
        if not cut["eligible"]:
            assert not y.any()
            assert cut["deletion_stability"] is None
            continue
        assert cut["deletion_stability"] == pytest.approx(np.mean(list(cut["deletion_by_family"].values())))
        idx = np.searchsorted(grid, cut["modes"])
        assert np.all(y[idx-1] < y[idx]) and np.all(y[idx+1] < y[idx])
        assert np.all(y >= 0)


def test_layer_plate_preserves_signed_fiber_and_independently_measured_endpoint(study):
    c = json.loads((ROOT / "evidence/depth_capture.json").read_text())
    with np.load(ROOT / "evidence/depth_observations.npz", allow_pickle=False) as arrays:
        for contrast in c["contrast_order"]:
            view = layer_profile(c, arrays, contrast)
            cuts = sorted((r for r in study["layer_rows"] if r["contrast"] == contrast), key=lambda r:r["depth"])
            np.testing.assert_allclose(view["fiber_rms"], [r["fiber_rmse"] for r in cuts], atol=1e-11)
            indices = view["indices"]
            choices = arrays["final_logits"][indices]
            sign = np.array([1 if c["rows"][i]["sense"] == 0 else -1 for i in indices])
            assert view["mean_margin"][-1] == pytest.approx(np.mean(sign*(choices[:,0]-choices[:,1])))


def test_curves_and_seed_differences_share_the_same_paired_roster(study):
    seeds = study["seeds"]
    for contrast in seeds["contrasts"]:
        kwargs = {"cohort":contrast["cohort"], "metric":contrast["metric"]}
        steps, left = comparative_seed_curve(seeds, arm=contrast["candidate"], **kwargs)
        _, right = comparative_seed_curve(seeds, arm=contrast["reference"], **kwargs)
        k = list(steps).index(contrast["step"])
        assert np.mean(left[:,k]-right[:,k]) == pytest.approx(contrast["mean"])
    assert set(study["seed_depth"]["depth_labels"]) == {"embedding","block1","block2"}
