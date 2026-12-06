"""Pin the portable cross-model atlas to the measured evidence it embeds."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_transfer_atlas import INPUTS, assemble, build

EXTRA_SOURCES = ("causal_seed_index.json", "causal_seed_observations.npz")


def test_shipped_transfer_atlas_matches_measured_sources():
    assert build().encode("utf-8") == (ROOT / "atlas/transfer.html").read_bytes()


def test_source_digests_cover_every_referenced_evidence_file():
    sources = assemble()["sources"]
    referenced = [*INPUTS.values(), *EXTRA_SOURCES]
    assert sorted(sources) == sorted(referenced)
    for name in referenced:
        raw = (ROOT / "evidence" / name).read_bytes()
        assert sources[name] == hashlib.sha256(raw).hexdigest()


def fixture(root, changed):
    """Link unchanged inputs and copy only the records a test mutates."""
    for name in (*INPUTS.values(), *EXTRA_SOURCES):
        dest = root / "evidence" / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if name in changed:
            dest.write_bytes((ROOT / "evidence" / name).read_bytes())
        else:
            dest.symlink_to(ROOT / "evidence" / name)


def test_corrupt_seed_index_refuses_the_whole_assembly(tmp_path):
    fixture(tmp_path, {"causal_seed_index.json"})
    path = tmp_path / "evidence/causal_seed_index.json"
    index = json.loads(path.read_bytes())
    index["archive_sha256"]["observations.npz"] = "0" * 64
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError) as stop:
        assemble(tmp_path)
    assert str(stop.value) == "Seed observation archive differs from its index"