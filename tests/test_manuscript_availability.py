"""The manuscript availability statement must match the citation record."""
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/manuscript/11_scope.md"
EDITION = ROOT / "editions/html/manuscript__11_scope.html"
sys.path.insert(0, str(ROOT / "scripts"))
from paper_metadata_values import values as metadata_values

DOI = re.compile(r"10\.5281/zenodo\.\d+")
RELEASED_VERSION = re.compile(r"\(v(\d+\.\d+\.\d+)\)")


def availability_text():
    body = SOURCE.read_text()
    section = re.search(r"^## Code, data and materials.*?(?=^## |\Z)", body, re.M | re.S)
    assert section, "Scope page must keep the availability section"
    return section.group(0)


def resolved(text):
    values = metadata_values(ROOT)
    return re.sub(r"\{\{([A-Z0-9_]+)\}\}", lambda match: values.get(match[1], match[0]), text)


def citation():
    return yaml.safe_load((ROOT / "CITATION.cff").read_text())


def citation_version_dois():
    mapping = {}
    for identifier in citation()["identifiers"]:
        match = re.search(r"version (\d+\.\d+\.\d+)$", identifier.get("description", ""))
        if match:
            mapping[identifier["value"]] = match[1]
    return mapping


def labelled_version_dois(text):
    mapping = {}
    for match in RELEASED_VERSION.finditer(text):
        dois = DOI.findall(text[max(0, match.start() - 260):match.start()])
        if dois:
            mapping[dois[-1]] = match[1]
    return mapping


def test_availability_statement_names_the_public_archive():
    statement = resolved(availability_text())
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


def test_each_version_doi_carries_its_citation_release_version():
    expected = citation_version_dois()
    assert expected, "CITATION.cff must label its version DOI"
    assert labelled_version_dois(resolved(availability_text())) == expected
    assert labelled_version_dois((ROOT / "README.md").read_text()) == expected
    assert labelled_version_dois(EDITION.read_text()) == expected
