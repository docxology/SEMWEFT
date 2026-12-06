"""A rebuilt plate must identify the exact sources and bytes displayed by the edition."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from edition_frontmatter import PAGES, graphical_pages


def test_bound_graphical_page_order_and_source_changes(tmp_path):
    folder = tmp_path / "docs/manuscript/graphical"
    folder.mkdir(parents=True)
    data = tmp_path / "measurement.json"
    data.write_bytes(b"measured")
    panels = []
    catalog = tmp_path / "data/graphical_abstracts.toml"
    catalog.parent.mkdir()
    catalog.write_text("".join(f'[{name.removeprefix("ga-")}]\ntitle = "{name}"\n'
                               'alt = "The {{GA_VALUE}}"\ncaption = "Registered."\n' for name in PAGES))
    import tomllib
    templates = tomllib.loads(catalog.read_text())
    for identifier in PAGES:
        image = folder / (identifier.removeprefix("ga-") + ".png")
        image.write_bytes(identifier.encode())
        panels.append({
            "id": identifier, "file": image.name, "sha256": sha256(image.read_bytes()).hexdigest(),
            "inputs": {data.name: sha256(data.read_bytes()).hexdigest(),
                       "data/graphical_abstracts.toml": sha256(catalog.read_bytes()).hexdigest()},
            "title": identifier, "alt": "The measurement", "caption": "Registered.",
            "templates":templates[identifier.removeprefix("ga-")], "text_variables":{"GA_VALUE":"measurement"},
        })
    manifest = folder / "manifest.json"
    def write(pages):
        manifest.write_text(json.dumps({"schema_version": 1, "implementation_sha256": {}, "pages": pages}))
    write(panels)
    assert tuple(page.id for page in graphical_pages(tmp_path)) == PAGES
    panels[0]["alt"] = "stale result"
    write(panels)
    with pytest.raises(ValueError, match="text differs"):
        graphical_pages(tmp_path)
    panels[0]["alt"] = "The measurement"
    write(panels[::-1])
    with pytest.raises(ValueError, match="order"):
        graphical_pages(tmp_path)
    write(panels)
    data.write_bytes(b"changed")
    with pytest.raises(ValueError, match="input differs"):
        graphical_pages(tmp_path)
    data.write_bytes(b"measured")
    (folder / "inference.png").write_bytes(b"different")
    with pytest.raises(ValueError, match="image differs"):
        graphical_pages(tmp_path)
