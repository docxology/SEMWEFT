"""Keep the shipped offline atlas bound to the observed paths and numerical estimators."""

import base64
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


class Observations(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag in ("script", "link"):
            assert "src" not in attributes and "href" not in attributes
        self.active = tag == "script" and attributes.get("id") == "observations"

    def handle_endtag(self, tag):
        self.active = False

    def handle_data(self, data):
        if self.active:
            self.parts.append(data)


@pytest.fixture(scope="module")
def atlas():
    reader = Observations()
    reader.feed((ROOT / "atlas/index.html").read_text())
    return json.loads("".join(reader.parts))


def grid_array(grid, key):
    return np.frombuffer(base64.b64decode(grid[key], validate=True), dtype="<f4")


def test_explorer_reads_the_archived_tokens_and_cue_decompositions(atlas):
    source = (ROOT / "evidence/qwen_fields.json").read_bytes()
    assert atlas["sha256"] == hashlib.sha256(source).hexdigest()
    observations = {r["key"]: r for r in json.loads(source)["rows"]}
    for row in atlas["rows"]:
        assert row == {k: observations[row["key"]][k] for k in row}
        for dec in row["decomposition"]:
            reconstructed = dec["intercept"] + dec["chart"] + dec["fiber"]
            assert reconstructed == pytest.approx(row["full_logodds"], abs=2e-6)
    for name in ("test", "train", "code", "prose"):
        members = [observations[k] for k in atlas["cohorts"][name]["keys"]]
        if name in ("test", "train"):
            assert len(members) == 16 and {r["split"] for r in members} == {name}
        else:
            assert len(members) == 8 and {r["medium"] for r in members} == {name}
            assert {r["split"] for r in members} == {"test"}
    assert len(atlas["grids"]) == 24


@pytest.mark.parametrize("dim", [1, 2])
def test_explorer_fields_at_asymmetric_grid_point(atlas, dim):
    cohort = [r for r in atlas["rows"] if r["split"] == "test"]
    paths = [np.array(row["prefix_xy"])[:, :dim] for row in cohort]
    observations = np.concatenate(paths)
    scores = np.concatenate([r["prefix_logodds"] for r in cohort])
    axes = np.array(atlas["axes"])
    indexes = [37, 26][:dim]
    position = axes[np.arange(dim), indexes]
    width = np.array(atlas["scale"][:dim]) * atlas["bandwidths"][1]

    def kernel(z):
        return np.exp(-0.5 * np.sum(((z - position) / width) ** 2, axis=1)) / np.prod(
            np.sqrt(2 * np.pi) * width
        )

    atom = kernel(observations)
    transitions = np.concatenate([np.diff(p, axis=0) for p in paths])
    midpoints = np.concatenate([(p[:-1] + p[1:]) / 2 for p in paths])
    expected = {
        "density": atom.mean(),
        "effective_n": atom.sum() ** 2 / np.dot(atom, atom),
        "intensity": np.average(scores, weights=atom),
    }
    flattened = indexes[0] if dim == 1 else indexes[1] * len(axes[0]) + indexes[0]
    fields = atlas["grids"][f"test/{dim}/1"]
    for key, val in expected.items():
        assert grid_array(fields, key)[flattened] == pytest.approx(val, rel=2e-6)
    current = grid_array(fields, "current").reshape(-1, dim)[flattened]
    np.testing.assert_allclose(
        current, (transitions * kernel(midpoints)[:, None]).mean(axis=0), rtol=2e-6
    )


def test_explorer_reproduces_all_six_fine_grid_family_support_results(atlas):
    audit = json.loads((ROOT / "evidence/uncertainty.json").read_text())
    fine = [
        r for r in audit["smoothing"]["rows"] if r["grid_size"] == len(atlas["axes"][0])
    ]
    assert len(fine) == 6
    for row in fine:
        dim, scale = row["dimension"], atlas["bandwidths"].index(row["bandwidth_scale"])
        grid = atlas["grids"][f"test/{dim}/{scale}"]
        density = grid_array(grid, "density").astype(float)
        supported = (
            (density >= 0.02 * grid["peak"])
            & (grid_array(grid, "effective_n") >= 5)
            & (grid_array(grid, "effective_families") >= 2)
        )
        assert supported.mean() == pytest.approx(
            row["supported_cell_fraction"], abs=1e-12
        )
        assert density[supported].sum() / density.sum() == pytest.approx(
            row["supported_mass_fraction"], abs=1e-7
        )
