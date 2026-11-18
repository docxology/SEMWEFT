"""Render the ontology table from the project's single notation registry."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
rows = json.loads((root / "data/notation.json").read_text())
parts = [
    "# Ontology and units {#sec:ontology}",
    "",
    "Every point has an observation identity. The symbols below specify which quantities share a coordinate system or a clock.",
    "",
    "| Symbol | Object | Domain or units | Operational meaning |",
    "|:---|:---|:---|:---|",
]
parts.extend("| " + " | ".join(row) + " |" for row in rows)
parts.extend(
    [
        "",
        ": Objects, display coordinates, and measurements used throughout the paper. {#tbl:ontology}",
        "",
    ]
)
(root / "manuscript/07_ontology.md").write_text("\n".join(parts))
