"""Assemble verified release assets from rendered editions and the versioned wheel."""
from __future__ import annotations

import argparse
from email.parser import BytesParser
from pathlib import Path
import shutil
import tempfile
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from edition_inventory import verify_checksums
from fresh_targets_provenance import CHECKOUT_ONLY_MODULES

ROOT = Path(__file__).resolve().parents[1]


def release_assets(root: Path, output: Path) -> Path:
    """Build an offline edition archive and atomic asset directory at a new path."""
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    locked, = (p for p in tomllib.loads((root / "uv.lock").read_text())["package"] if p["name"] == "semweft")
    if locked["version"] != version:
        raise ValueError("Distribution and lock versions differ")
    editions = root / "editions"
    verify_checksums(editions)
    wheel = root / "distribution" / f"semweft-{version}-py3-none-any.whl"
    with ZipFile(wheel) as archive:
        metadata = BytesParser().parsebytes(archive.read(f"semweft-{version}.dist-info/METADATA"))
        if archive.testzip() or (metadata["Name"], metadata["Version"]) != ("semweft", version):
            raise ValueError("Wheel metadata or archive differs")
        members = archive.namelist()
        excluded = {f"semweft/{name}.py" for name in CHECKOUT_ONLY_MODULES}
        for source in sorted((root / "src" / "semweft").rglob("*.py")):
            member = source.relative_to(root / "src").as_posix()
            if member in excluded:
                if member in members:
                    raise ValueError(f"Wheel includes an excluded publication module: {member}")
                continue
            if member not in members:
                raise ValueError(f"Wheel metadata or archive differs: missing {member}")
            if source.read_bytes() != archive.read(member):
                raise ValueError(f"Wheel source differs: {source.name}")
    if output.is_symlink() or output.resolve().is_relative_to(editions.resolve()):
        raise ValueError("Use a separate release directory outside the rendered editions")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        ready = Path(staging) / "assets"
        ready.mkdir()
        target = ready / f"SEMWEFT-{version}-editions.zip"
        with ZipFile(target, "w") as bundle:
            for path in sorted(p for p in editions.rglob("*") if p.is_file()):
                # Fixed ZIP timestamps and permissions make repeated builds identical.
                info = ZipInfo(path.relative_to(editions).as_posix(), (1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                bundle.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(target) as bundle:
            if bundle.testzip() or any(bundle.read(p) != (editions / p).read_bytes() for p in bundle.namelist()):
                raise ValueError("Offline edition bundle verification failed")
        shutil.copyfile(editions / "SEMWEFT.pdf", ready / "SEMWEFT.pdf")
        shutil.copyfile(wheel, ready / wheel.name)
        ready.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory to hold the three release assets")
    args = parser.parse_args()
    print(release_assets(ROOT, args.output))
