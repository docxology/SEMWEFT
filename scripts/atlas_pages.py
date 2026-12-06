"""Shared atlas build, navigation and export declaration."""

import re
import tomllib


def atlas_pages(root):
    with (root / "data/atlas_pages.toml").open("rb") as stream:
        pages = tomllib.load(stream)["page"]
    if not pages:
        raise ValueError("Expected a nonempty set of distinct atlas pages")
    for position, row in enumerate(pages, 1):
        file = row.get("file") if isinstance(row, dict) else None
        if not isinstance(file, str):
            raise ValueError(f"Invalid atlas declaration at row {position}: expected a string 'file'")
        if (
            not re.fullmatch(r"[a-z_]+\.html", file)
            or not isinstance(row.get("label"), str)
            or not row["label"].strip()
            or not isinstance(row.get("builder"), str)
            or not re.fullmatch(r"build_[a-z_]+\.py", row["builder"])
            or not (root / "scripts" / row["builder"]).is_file()
        ):
            raise ValueError(f"Invalid atlas declaration for {file}")
    if len({row["file"] for row in pages}) != len(pages):
        raise ValueError("Expected a nonempty set of distinct atlas pages")
    return pages
