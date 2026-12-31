from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from verify_release import checked_file, verify

ROOT = Path(__file__).resolve().parents[1]


def test_release_inventory_is_bound_to_regular_files_in_checkout(tmp_path):
    raw=tmp_path/"evidence"
    raw.mkdir()
    (raw/"value.json").write_text("{}")
    (tmp_path/"alias").symlink_to(raw,target_is_directory=True)
    assert checked_file(tmp_path,"evidence/value.json")==raw/"value.json"
    for invalid in ("../value.json","evidence//value.json","alias/value.json","evidence/",str(raw/"value.json")):
        with pytest.raises(ValueError):
            checked_file(tmp_path,invalid)


def release_checkout(tmp_path, version="9.9.9"):
    """Build the minimal release tree that the release check verifies."""
    root=tmp_path
    (root/"pyproject.toml").write_text(f'[project]\nname = "semweft"\nversion = "{version}"\n')
    evidence=root/"evidence"; evidence.mkdir()
    editions=root/"editions"; editions.mkdir()
    distribution=root/"distribution"; distribution.mkdir()
    pdf=editions/"SEMWEFT.pdf"; pdf.write_bytes(b"paper")
    wheel=distribution/f"semweft-{version}-py3-none-any.whl"; wheel.write_bytes(b"wheel")
    inputs={"docs/manuscript/11_scope.md":"paper","editions/SEMWEFT.pdf":"paper"}
    (root/"docs/manuscript").mkdir(parents=True)
    for relative,body in inputs.items():
        (root/relative).write_bytes(body.encode())
    assets=[{"name":pdf.name,"size":pdf.stat().st_size,"sha256":sha256(pdf.read_bytes()).hexdigest()},
            {"name":wheel.name,"size":wheel.stat().st_size,"sha256":sha256(wheel.read_bytes()).hexdigest()},
            {"name":f"SEMWEFT-{version}-editions.zip","size":1,"sha256":"0"*64}]
    receipt={"release":"v"+version,
             "release_inputs_sha256":{relative:sha256(body.encode()).hexdigest() for relative,body in inputs.items()},
             "editions":{"sha256_files":1},"assets":assets}
    (evidence/f"release_{version.replace('.','_')}.json").write_text(json.dumps(receipt))
    (editions/"SHA256SUMS").write_text(sha256(pdf.read_bytes()).hexdigest()+"  SEMWEFT.pdf\n")
    return root, {"docs/manuscript/11_scope.md","editions/SEMWEFT.pdf",f"evidence/release_{version.replace('.','_')}.json"}


def test_release_check_accepts_the_recorded_tree(tmp_path):
    root, tracked = release_checkout(tmp_path)
    assert verify(root=root, tracked=tracked)["inputs"] == 2


def test_modified_release_input_fails_the_release_check(tmp_path):
    root, tracked = release_checkout(tmp_path)
    (root/"docs/manuscript/11_scope.md").write_text("drifted")
    with pytest.raises(ValueError, match="Release input differs"):
        verify(root=root, tracked=tracked)


def test_undocumented_tracked_addition_fails_the_release_check(tmp_path):
    root, tracked = release_checkout(tmp_path)
    with pytest.raises(ValueError, match="Undocumented tracked addition"):
        verify(root=root, tracked=tracked | {"docs/manuscript/extra.md"})


def test_sanitized_release_input_matches_only_its_recorded_digest(tmp_path):
    root, tracked = release_checkout(tmp_path)
    receipt_path = root/"evidence/release_9_9_9.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["release_inputs_sha256"]["evidence/release_0_9_0.json"] = "0"*64
    receipt_path.write_text(json.dumps(receipt))
    sanitized = root/"evidence/release_0_9_0.json"
    sanitized.write_text("development digest differs from the public archive")
    with pytest.raises(ValueError, match="Release input differs"):
        verify(root=root, tracked=tracked | {"evidence/release_0_9_0.json"})
    sanitized.write_bytes((Path(__file__).resolve().parents[1]/"evidence/release_0_9_0.json").read_bytes())
    assert verify(root=root, tracked=tracked | {"evidence/release_0_9_0.json"})["inputs"] == 3


def test_current_sources_are_not_the_published_checkout():
    retained = (ROOT / "evidence/release_0_21_0.json").read_bytes()
    assert sha256(retained).hexdigest() == "8290b514d2cac2e8a4a03380df82435fb40792aa7b51beca02adfa5e9ee78d58"
    assert verify(root=ROOT, current=True)["scope"] == "current sources"
    with pytest.raises(ValueError, match="Published receipt differs"):
        verify(root=ROOT)


@pytest.mark.parametrize("current", [False, True])
def test_rewriting_an_input_and_its_receipt_cannot_certify_v0210(tmp_path, current):
    root, tracked = release_checkout(tmp_path, version="0.21.0")
    relative = "docs/manuscript/11_scope.md"
    (root / relative).write_bytes(b"changed after publication")
    path = root / "evidence/release_0_21_0.json"
    receipt = json.loads(path.read_bytes())
    receipt["release_inputs_sha256"][relative] = sha256((root / relative).read_bytes()).hexdigest()
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="receipt differs"):
        verify(root=root, tracked=tracked, current=current)


def test_current_sources_cannot_replace_edition_hashes(tmp_path):
    root, tracked = release_checkout(tmp_path, version="0.21.0")
    receipt = "evidence/release_0_21_0.json"
    (root / receipt).write_bytes((ROOT / receipt).read_bytes())
    changes = "evidence/current_sources.json"
    sources = json.loads((ROOT / changes).read_bytes())
    sources["editions/SEMWEFT.pdf"] = sha256(b"paper").hexdigest()
    (root / changes).write_text(json.dumps(sources))
    with pytest.raises(ValueError, match="Invalid current source"):
        verify(root=root, tracked=tracked | {changes}, current=True)
