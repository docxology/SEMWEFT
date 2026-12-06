"""Render the supplement index and the ontology table template."""

import argparse
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def supplement_text(root):
    """Return the supplement index and the ontology table template."""
    manuscript = root / "docs/manuscript"
    ontology = "## Ontology and units {#sec:ontology}"
    headings = [ontology]
    for path in sorted(manuscript.glob("9[1-8]*.md")):
        headings.extend(line for line in path.read_text().splitlines() if line.startswith("## "))
    links = []
    for heading in headings:
        match = re.fullmatch(r"## (.+) \{#(sec:[\w-]+)\}", heading)
        if match is None:
            raise ValueError(f"Supplement subsection requires a stable sec: label: {heading}")
        title, target = match.groups()
        links.append(f"- {title} ([@{target}])")

    parts = [
        "# Supplementary material {#sec:supplement}",
        "",
        "The tables collect definitions and measured outcomes for use alongside the article.",
        "",
        *links,
        "",
        ontology,
        "",
        "A hidden state has a token position, a model layer and a sampling unit. The clock can instead index a training update, an edit decision or a code revision. The final column specifies the operation that gives each symbol its meaning. Bandwidths and distances along a fitted axis are in units of that axis's reference standard deviation, the coordinate standard deviation of the sample that fitted it. Studies that fitted their charts on training states report training SD, and studies that fitted them on a separate calibration split report calibration SD.",
        "",
        "| Symbol | Object | Domain or units | Operational meaning |",
        "|:---|:---|:---|:---|",
    ]
    parts.append("{{ONTOLOGY_TABLE_ROWS}}")
    parts.extend(
        [
            "",
            ": Notation, units and measurement sites. Logit differences use natural logarithms (nats). Coordinates belong to the fitted frame named in each experiment. {#tbl:ontology}",
            "",
        ]
    )
    return "\n".join(parts)


def sync(root, check=False):
    target = root / "docs/manuscript/90_supplement_ontology.md"
    body = supplement_text(root)
    if target.is_file() and target.read_text() == body:
        return
    if check:
        raise ValueError(f"{target.relative_to(root)} differs from the supplement sources")
    target.write_text(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    sync(ROOT, parser.parse_args().check)