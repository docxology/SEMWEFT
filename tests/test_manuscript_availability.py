"""The manuscript availability statement must match the citation record."""
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/manuscript/11_scope.md"
EDITION = ROOT / "editions/html/manuscript__11_scope.html"


def availability_text():
    body = SOURCE.read_text()
    section = re.search(r"^## Code, data and materials.*?(?=^## |\Z)", body, re.M | re.S)
    assert section, "Scope page must keep the availability section"
    return section.group(0)


def citation():
    return yaml.safe_load((ROOT / "CITATION.cff").read_text())


def test_availability_statement_names_the_public_archive():
    statement = availability_text()
    citation_record = citation()
    assert citation_record["repository-code"] in statement
    assert citation_record["doi"] in statement
    for identifier in citation_record["identifiers"]:
        assert identifier["value"] in statement
    assert "private at the time of writing" not in statement
    assert "access is by request" not in statement


def test_rendered_scope_edition_matches_the_availability_statement():
    rendered = EDITION.read_text()
    citation_record = citation()
    assert citation_record["repository-code"] in rendered
    assert citation_record["doi"] in rendered
    for identifier in citation_record["identifiers"]:
        assert identifier["value"] in rendered
    assert "private at the time of writing" not in rendered
    assert "access is by request" not in rendered
