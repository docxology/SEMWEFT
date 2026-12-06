"""Regression checks for publishing a new distribution over unchanged study data."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from edition_inventory import verify_checksums
from fresh_targets_provenance import DISTRIBUTION, _frozen_distribution_matches, _study_file, bound_source, scientific_metadata


def test_historical_capture_and_current_dependency_set():
    recorded = json.loads((ROOT / "evidence/fresh_targets_manifest.json").read_bytes())
    for name, digest in recorded["models"]["qwen"]["capture_sources"].items():
        assert bound_source(ROOT, name, digest)
    assert not bound_source(ROOT, "uv.lock", "0" * 64)
    assert not bound_source(ROOT, "src/semweft/fresh_targets.py", "0" * 64)
    original = (ROOT / "uv.lock").read_bytes()
    edited = original.replace(b'name = "numpy"\nversion = "2.2.6"', b'name = "numpy"\nversion = "2.2.7"')
    assert scientific_metadata("uv.lock", original) != scientific_metadata("uv.lock", edited)


@pytest.fixture(scope="module")
def distributions():
    archived = {name: _study_file(ROOT, name) for name in DISTRIBUTION}
    current = {name: (ROOT / name).read_bytes() for name in DISTRIBUTION}
    return current, archived


def test_new_dependency_alias_preserves_complete_capture_lock(distributions):
    current, archived = distributions
    assert _frozen_distribution_matches(archived, archived)
    assert _frozen_distribution_matches(current, archived)
    # A differently named, still-unselected alias of the same frozen SciPy pin.
    # Rename the extra itself, not module paths that contain the same word.
    renamed = {key: data.replace(b"stability = ", b"peak-detector = ").replace(b"'stability'", b"'peak-detector'")
               .replace(b'"stability"', b'"peak-detector"') for key, data in current.items()}
    assert all(b"peak-detector" in data for data in renamed.values())
    assert _frozen_distribution_matches(renamed, archived)


@pytest.mark.parametrize(("filename", "before", "after"), [
    ("pyproject.toml", b'stability = ["scipy==1.17.1"]', b'stability = ["scipy==1.17.0"]'),
    ("pyproject.toml", b'"semweft/data/causal_protocol.json"', b'"semweft/cli.py"'),
    ("pyproject.toml", b'"data/causal_protocol.json" =', b'"data/other.json" ='),
    ("pyproject.toml", b"semweft[research]", b"semweft[research,stability]"),
    ("pyproject.toml", b'numpy==2.2.6', b'numpy==2.2.7'),
    ("pyproject.toml", b'torch==2.8.0', b'torch==2.9.0'),
    ("pyproject.toml", b'stability = ["scipy==1.17.1"]', b''),
    ("pyproject.toml", b'semweft = "semweft.cli:main"', b'semweft = "semweft.analysis:main"'),
    ("pyproject.toml", b'requires-python = ">=3.12,<3.13"', b'requires-python = ">=3.12"'),
    ("pyproject.toml", b'"src/semweft/uncertainty_plot.py",', b'"src/semweft/uncertainty_plot.py",\n  "src/semweft/cli.py",'),
    ("pyproject.toml", b'"src/semweft/atlas.py",\n  "src/semweft/depth_plates.py",',
                       b'"src/semweft/depth_plates.py",\n  "src/semweft/atlas.py",'),
    ("pyproject.toml", b'readme = "README.md"', b'readme = "README.md"\ndynamic = ["dependencies"]'),
    ("uv.lock", b"extra == 'stability'",
                b"extra == 'research'"),
    ("uv.lock", b'provides-extras = ["plot", "stability", "research"]',
                b'provides-extras = ["plot", "research"]'),
    ("uv.lock", b'stability = [\n    { name = "scipy" },', b'stability = [\n    { name = "torch" },'),
    ("uv.lock", b'name = "scipy"\nversion = "1.17.1"', b'name = "scipy"\nversion = "1.17.2"'),
    ("uv.lock", b'hash = "sha256:95d8e012', b'hash = "sha256:05d8e012'),
])
def test_capture_rejects_dependency_or_artifact_drift(distributions, filename, before, after):
    current, archived = distributions
    assert before in current[filename]
    changed = {**current, filename: current[filename].replace(before, after, 1)}
    assert not _frozen_distribution_matches(changed, archived)


def test_display_fields_and_plate_exclusion_leave_capture_bound(distributions):
    current, archived = distributions
    edited = current["pyproject.toml"].replace(b'Repository = "https://github.com/docxology/SEMWEFT"',
                                               b'Homepage = "https://example.org/semweft"')
    assert edited != current["pyproject.toml"]
    assert _frozen_distribution_matches({**current, "pyproject.toml": edited}, archived)
    # The same display edit beside a dependency change still fails.
    drifted = edited.replace(b"numpy==2.2.6", b"numpy==2.2.7", 1)
    assert not _frozen_distribution_matches({**current, "pyproject.toml": drifted}, archived)


def test_wheel_excludes_exactly_the_modules_that_read_repository_evidence():
    import ast
    import tomllib
    from fresh_targets_provenance import CHECKOUT_ONLY_MODULES
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    excluded = set(project["tool"]["hatch"]["build"]["targets"]["wheel"]["exclude"])
    plates = set()
    for module in (ROOT / "src/semweft").glob("*.py"):
        tree = ast.parse(module.read_text())
        imports = {node.module for node in tree.body if isinstance(node, ast.ImportFrom) and node.module}
        imports |= {alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
        # Module-level Matplotlib or a plate dependency marks a checkout-only module.
        if any(name == "atlas" or name.startswith("matplotlib") for name in imports):
            plates.add(module.stem)
    assert plates == set(CHECKOUT_ONLY_MODULES)
    assert excluded == {f"src/semweft/{name}.py" for name in plates}


def test_edition_registry_tracks_additions_changes_and_linked_directories(tmp_path):
    file = tmp_path / "index.html"
    file.write_bytes(b"reader")
    (tmp_path / "SHA256SUMS").write_text(hashlib.sha256(b"reader").hexdigest() + "  index.html\n")
    assert verify_checksums(tmp_path) == 1
    (tmp_path / "extra").write_bytes(b"unregistered")
    with pytest.raises(ValueError, match="inventory"):
        verify_checksums(tmp_path)
    (tmp_path / "extra").unlink()
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="bytes"):
        verify_checksums(tmp_path)
    (tmp_path / "external").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="linked"):
        verify_checksums(tmp_path)
