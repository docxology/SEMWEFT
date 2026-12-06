"""Version strings in the guides and citation follow the package metadata."""
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
WHEEL = re.compile(r"semweft-(\d+\.\d+\.\d+)-py3-none-any\.whl")


def test_readme_names_the_package_version():
    assert re.search(r"^Daniel Ari Friedman · Version (\S+)$", (ROOT / "README.md").read_text(), re.M)[1] == VERSION


def test_install_commands_name_the_current_wheel_and_it_exists():
    guides = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), ROOT / "docs/manuscript/README.md"]
    named = {(page.relative_to(ROOT).as_posix(), match[1]) for page in guides for match in WHEEL.finditer(page.read_text())}
    assert named, "no install command names a wheel"
    assert {version for _, version in named} == {VERSION}, sorted(named)
    assert (ROOT / "distribution" / f"semweft-{VERSION}-py3-none-any.whl").is_file()


def test_citation_file_cites_the_package_version():
    assert re.search(r"^version: (\S+)$", (ROOT / "CITATION.cff").read_text(), re.M)[1] == VERSION


def test_paper_citation_and_release_history_share_version_and_date():
    history = re.search(r"^## (\S+) · (\d{4}-\d{2}-\d{2})$", (ROOT / "CHANGELOG.md").read_text(), re.M)
    cited = re.search(r"^date-released: (\S+)$", (ROOT / "CITATION.cff").read_text(), re.M)[1]
    paper = re.search(r'^\s+date: "(\d{4}-\d{2}-\d{2})"$', (ROOT / "data/publication.yaml").read_text(), re.M)[1]
    assert history[1] == VERSION
    assert history[2] == cited == paper
