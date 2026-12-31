"""Verify a SEMWEFT release record, its source inputs and optional downloaded assets."""
from __future__ import annotations

import argparse
from hashlib import sha256, file_digest
import json
from pathlib import Path
import re
import subprocess
import tomllib
from zipfile import ZipFile

from edition_inventory import verify_checksums

ROOT=Path(__file__).resolve().parents[1]
# The release tag and the later maintenance tree contain different inventories.
# Neither receipt may be rewritten to validate a new checkout.
PUBLISHED_0_21_0 = "87cf0ef069d3e92d5d32882d893e59c3be0f78b50d09fc20ccc3d59103a2c081"
MAINTENANCE_0_21_0 = "8290b514d2cac2e8a4a03380df82435fb40792aa7b51beca02adfa5e9ee78d58"
CURRENT_SOURCES = "evidence/current_sources.json"
# Tracked files that the archive adds beside the release inputs.
ARCHIVE_ONLY = ("SANITIZATION.md",)
# The public archive redacts one machine-local path from the development tree.
# SANITIZATION.md documents the change. The receipt keeps the development
# digest, so only this exact public digest is accepted for the sanitized file.
REDACTED = {"evidence/release_0_9_0.json": "484865b615976374126360688d88d8813992839f920b75c7c21638a8b99b6062"}


def checked_file(root, relative):
    if not isinstance(relative,str) or not relative or "\\" in relative or any(x in ("", ".", "..") for x in relative.split("/")):
        raise ValueError(f"Invalid relative release path {relative!r}")
    candidate = root.joinpath(*relative.split("/"))
    if candidate.resolve()!=root.resolve()/relative or not candidate.is_file():
        raise ValueError(f"Missing or linked release file {relative}")
    return candidate


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def tracked_paths(root):
    """Return the checkout's tracked paths, or None outside a Git work tree."""
    if not (root/".git").exists():
        return None
    result=subprocess.run(["git","-C",str(root),"ls-files","-z"],capture_output=True,timeout=120)
    if result.returncode:
        raise ValueError("Could not list the tracked release files")
    return {path for path in result.stdout.decode("utf-8").split("\0") if path}


def current_sources(root):
    """Allow only documentation and its verification code to differ from the maintenance tree."""
    changes = json.loads(checked_file(root, CURRENT_SOURCES).read_bytes())
    allowed = {
        ".github/workflows/verify.yml", "CHANGELOG.md", "CONTRIBUTING.md", "SANITIZATION.md",
        "compliance_profile.yaml", "docs/verification.md", "scripts/render_manuscript.py",
        "scripts/verify_release.py", "tests/test_docs_links.py", "tests/test_release_paths.py",
    }
    if not isinstance(changes, dict) or not changes:
        raise ValueError("Invalid current source inventory")
    for path, expected in changes.items():
        guide = re.fullmatch(r"docs/(?:guides|manuscript/standard)/[\w.-]+\.md", path)
        if (path not in allowed and not guide) or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"Invalid current source: {path}")
    return changes


def verify(root=ROOT, assets=None, tracked=None, *, current=False):
    root=root.resolve()
    version=tomllib.loads((root/"pyproject.toml").read_text())["project"]["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+",version):
        raise ValueError("Expected a numeric release triplet")
    key="release_"+version.replace(".","_")+".json"
    receipt_path="evidence/"+key
    raw = checked_file(root, receipt_path).read_bytes()
    if current:
        if assets is not None:
            raise ValueError("Verify downloaded assets against the published checkout")
        if version != "0.21.0" or sha256(raw).hexdigest() != MAINTENANCE_0_21_0:
            raise ValueError("Maintenance receipt differs from the retained source")
    elif version == "0.21.0" and sha256(raw).hexdigest() != PUBLISHED_0_21_0:
        raise ValueError("Published receipt differs from v0.21.0. Use --current for the working tree.")
    receipt=json.loads(raw)
    if receipt["release"]!="v"+version or not receipt["release_inputs_sha256"]:
        raise ValueError("Release identity or source inventory differs")
    inputs = receipt["release_inputs_sha256"].copy()
    if current:
        inputs.update(current_sources(root))
    for path,expected in inputs.items():
        if path==receipt_path:
            continue
        actual=digest(checked_file(root,path))
        expected=REDACTED.get(path,expected)
        if actual!=expected:
            kind = "Current" if current else "Release"
            raise ValueError(f"{kind} input differs: {path}")
    files=tracked if tracked is not None else tracked_paths(root)
    if files is not None:
        records = {receipt_path, *ARCHIVE_ONLY}
        if current:
            records.add(CURRENT_SOURCES)
        undocumented = sorted(set(files) - set(inputs) - records)
        if undocumented:
            raise ValueError("Undocumented tracked addition: "+", ".join(undocumented[:5]))
    edition=root/"editions"
    count=verify_checksums(edition)
    if receipt["editions"]["sha256_files"]!=count:
        raise ValueError("Edition inventory size differs")
    pinned={r["name"]:r for r in receipt["assets"]}
    pdf="SEMWEFT.pdf"
    wheel=f"semweft-{version}-py3-none-any.whl"
    bundle=f"SEMWEFT-{version}-editions.zip"
    if len(receipt["assets"])!=3 or set(pinned)!={pdf,wheel,bundle}:
        raise ValueError("Expected the PDF, versioned wheel and edition ZIP")
    def check_asset(name,path):
        if digest(path)!=pinned[name]["sha256"] or path.stat().st_size!=pinned[name]["size"]:
            raise ValueError(f"Release asset differs: {name}")
    check_asset(pdf,checked_file(root,"editions/"+pdf))
    check_asset(wheel,checked_file(root,"distribution/"+wheel))
    if assets is not None:
        assets=assets.resolve(strict=True)
        for name in pinned:
            check_asset(name,checked_file(assets,name))
        expected={p.relative_to(edition).as_posix():p for p in edition.rglob("*") if p.is_file()}
        with ZipFile(assets/bundle) as z:
            if len(z.namelist())!=len(expected) or set(z.namelist())!=expected.keys():
                raise ValueError("Release ZIP inventory differs")
            for name,path in expected.items():
                if sha256(z.read(name)).hexdigest()!=digest(path):
                    raise ValueError(f"Release ZIP member differs: {name}")
    return dict(scope="current sources" if current else "release",version=version,inputs=len(inputs),edition_files=count,
                local_pdf_and_wheel=True,download_directory_checked=assets is not None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT, help="Source tree to verify")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--assets",type=Path,help="Directory containing the three release downloads")
    mode.add_argument("--current", action="store_true", help="Verify the maintenance tree and current sources")
    args=p.parse_args()
    print(json.dumps(verify(root=args.root, assets=args.assets, current=args.current),indent=2))
