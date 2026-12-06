"""All empirical tables belong to cited supplemental sections of the paper."""

import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "docs/manuscript"


def test_main_text_cites_each_supplemental_table():
    papers = sorted(MANUSCRIPT.glob("[0-9]*.md"))
    start = next(i for i, path in enumerate(papers) if "{#sec:supplement}" in path.read_text())
    assert papers[-1].name == "99_references.md"
    narrative = "\n".join(p.read_text() for p in papers[:start])
    supplements = "\n".join(p.read_text() for p in papers[start:-1])
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from paper_late_protocol_values import values
    from paper_round_values import values as round_values
    supplements = supplements.replace("{{SB_CUT_HEADER}}", values(ROOT)["SB_CUT_HEADER"])
    # Header rows bound as whole tokens carry their own divider lines.
    for key, value in round_values(ROOT).items():
        if key.endswith("_HEADERS"):
            supplements = supplements.replace("{{" + key + "}}", value)
    divider = re.compile(r"^\|(?:\s*:?--+:?\s*\|)+$", re.MULTILINE)
    target = re.compile(r"\{#(tbl:[\w-]+)\}")
    targets = target.findall(supplements)
    assert not divider.search(narrative) and not target.search(narrative)
    assert len(divider.findall(supplements)) == len(targets) == len(set(targets)) > 0
    assert set(re.findall(r"@(tbl:[\w-]+)", narrative)) == set(targets)


def test_supplement_index_links_every_subsection_in_order():
    supplements = sorted(MANUSCRIPT.glob("9[0-8]*.md"))
    opener = supplements[0].read_text().partition("\n## ")[0]
    all_headings = [
        line for path in supplements for line in path.read_text().splitlines()
        if line.startswith("## ")
    ]
    labeled = [
        re.fullmatch(r"## (.+) \{#(sec:[\w-]+)\}", line)
        for line in all_headings
    ]
    assert labeled and all(labeled), "Every supplement subsection needs a stable label"
    assert opener.splitlines().count("# Supplementary material {#sec:supplement}") == 1
    assert [line for line in opener.splitlines() if line.startswith("- ")] == [
        f"- {title} ([@{target}])" for title, target in (match.groups() for match in labeled)
    ]


def test_supplement_reproduces_the_notation_registry_in_order():
    registry = json.loads((ROOT / "data/notation.json").read_bytes())
    source = next(p for p in MANUSCRIPT.glob("[0-9]*.md") if "{#tbl:ontology}" in p.read_text())
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from paper_visual_values import ontology_rows
    assert "{{ONTOLOGY_TABLE_ROWS}}" in source.read_text()
    rows = ontology_rows(ROOT).splitlines()
    assert rows == ["| " + " | ".join(entry) + " |" for entry in registry]


def test_material_effect_omission_bounds_render_as_signed_inline_text(monkeypatch):
    import shutil
    import subprocess
    from xml.etree import ElementTree

    import pytest
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from paper_crossing_values import values
    from paper_metadata_values import model_names

    executable = shutil.which("pandoc")
    if executable is None:
        pytest.skip("Pandoc is required to parse the rendered supplemental table")
    token = "{{CROSS_EFFECT_TABLE}}"
    source = (MANUSCRIPT / "96_supplement_crossing.md").read_text()
    table_source, = (block for block in source.split("\n\n") if token in block)
    table = ElementTree.fromstring(subprocess.check_output(
        [executable, "-f", "markdown", "-t", "html5", "--math-method=mathml"],
        input=table_source.replace(token, values(ROOT)["CROSS_EFFECT_TABLE"]), text=True, timeout=30,
    ))
    study = json.loads((ROOT / "evidence/crossing_results.json").read_bytes())
    names = model_names(ROOT)
    expected = {(names[model]["short"], word, label): panel["contrasts"][metric]
                for model, data in study["models"].items() for word, panel in data["words"].items()
                for label, metric in (("Cue margin", "mean_margin"), ("Fiber effect", "fiber"))}
    for row in table.findall("./tbody/tr"):
        decoder, word, outcome, *estimates = row.findall("td")
        key = tuple("".join(cell.itertext()) for cell in (decoder, word, outcome))
        effects = expected.pop(key)
        for cell, factor in zip(estimates, ("format", "clue", "interaction"), strict=True):
            effect = effects[factor]
            low, high = effect["range"]
            assert len(cell) == 0, "The estimate and bounds must be plain inline text"
            assert cell.text == f"{effect['mean']:+.3f} ({low:+.3f}, {high:+.3f})"
    assert not expected, "The table must retain every measured model, word and outcome"
