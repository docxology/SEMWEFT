"""Verify a SEMWEFT release record, its source inputs and optional downloaded assets."""
from __future__ import annotations

import argparse
from hashlib import sha256, file_digest
import json
from pathlib import Path
import re
import tomllib
from zipfile import ZipFile

from edition_inventory import verify_checksums

ROOT=Path(__file__).resolve().parents[1]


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


def verify(root=ROOT, assets=None):
    root=root.resolve()
    version=tomllib.loads((root/"pyproject.toml").read_text())["project"]["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+",version):
        raise ValueError("Expected a numeric release triplet")
    key="release_"+version.replace(".","_")+".json"
    receipt=json.loads(checked_file(root,"evidence/"+key).read_bytes())
    if receipt["release"]!="v"+version or not receipt["release_inputs_sha256"]:
        raise ValueError("Release identity or source inventory differs")
    for path,expected in receipt["release_inputs_sha256"].items():
        if path=="evidence/"+key or digest(checked_file(root,path))!=expected:
            raise ValueError(f"Release input differs: {path}")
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
    return dict(version=version,inputs=len(receipt["release_inputs_sha256"]),edition_files=count,
                local_pdf_and_wheel=True,download_directory_checked=assets is not None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,help="Directory containing the three release downloads")
    args=p.parse_args()
    print(json.dumps(verify(assets=args.assets),indent=2))
