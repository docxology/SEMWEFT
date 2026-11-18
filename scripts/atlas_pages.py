"""Shared atlas build, navigation and export declaration."""

import re
import tomllib


def atlas_pages(root):
    with (root / "data/atlas_pages.toml").open("rb") as stream:
        pages = tomllib.load(stream)["page"]
    if not pages or len({r["file"] for r in pages}) != len(pages):
        raise ValueError("Expected a nonempty set of distinct atlas pages")
    for row in pages:
        if (
            not re.fullmatch(r"[a-z_]+\.html", row["file"])
            or not row["label"].strip()
            or not re.fullmatch(r"build_[a-z_]+\.py", row["builder"])
            or not (root / "scripts" / row["builder"]).is_file()
        ):
            raise ValueError(f"Invalid atlas declaration for {row['file']}")
    return pages
