"""Verify the complete portable edition before rendering, bundling or delivery."""
import hashlib
from pathlib import Path


def verify_checksums(directory: Path) -> int:
    manifest = directory / "SHA256SUMS"
    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError("Missing regular edition checksum manifest")
    expected = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"External or linked edition component: {path.name}")
        if path == manifest or path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Unexpected edition component: {path.name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        expected.append(f"{digest}  {path.relative_to(directory).as_posix()}")
    if not expected or manifest.read_text(encoding="utf-8").splitlines() != expected:
        raise ValueError("SHA256SUMS inventory or bytes differ")
    return len(expected)
