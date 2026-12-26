"""Relative links in the guides resolve to exact-case files and existing heading anchors."""
from collections import Counter
from functools import cache
from pathlib import Path
import re
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\(([^)\s]+)\)")
FENCE = re.compile(r"^(```|~~~).*?^\1", re.M | re.S)
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.M)
HTML_ID = re.compile(r"""\bid\s*=\s*["']([^"']+)["']""")


def guides(root=ROOT):
    """Repository guides; numbered manuscript pages use Pandoc anchors and are checked by the edition verifier."""
    pages = [root / "README.md", root / "AGENTS.md", root / "CHANGELOG.md", *sorted((root / "docs").glob("*.md")),
             root / "docs/manuscript/README.md", root / "manuscript/README.md"]
    return [page for page in pages if page.is_file()]


def slug(heading):
    """GitHub's heading anchor: lower case, drop punctuation, spaces become hyphens."""
    text = re.sub(r"`|\*\*|__|\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


@cache
def anchors(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".md":
        seen, found = Counter(), set()
        for heading in HEADING.findall(FENCE.sub("", text)):
            base = slug(heading)
            found.add(base if not seen[base] else f"{base}-{seen[base]}")
            seen[base] += 1
        return frozenset(found)
    return frozenset(HTML_ID.findall(text))


def exact_case(path, root=ROOT):
    """True only when every component matches a directory entry exactly, as on a case-sensitive host."""
    current = root
    for part in path.relative_to(root).parts:
        if part == "..":
            return False
        if part not in {entry.name for entry in current.iterdir()}:
            return False
        current = current / part
    return True


def link_problems(root=ROOT):
    """Return public-guide relative-link failures for *root*."""
    problems = []
    for page in guides(root):
        text = FENCE.sub("", page.read_text(encoding="utf-8"))
        for target in LINK.findall(text):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            location, _, fragment = target.partition("#")
            destination = (page.parent / unquote(location)).resolve() if location else page
            label = f"{page.relative_to(root)} -> {target}"
            if not destination.is_relative_to(root) or not destination.exists() or not exact_case(destination, root):
                problems.append(f"{label}: missing or differently cased target")
                continue
            # Fragments with '=' carry application state for an interactive page, not an element id.
            if fragment and "=" not in fragment and destination.suffix in (".md", ".html"):
                if unquote(fragment) not in anchors(destination):
                    problems.append(f"{label}: no heading or id named {fragment!r}")
    return problems


def test_relative_links_resolve_with_exact_case_and_anchors():
    problems = link_problems(ROOT)
    assert not problems, "\n".join(problems)


def test_broken_relative_link_is_reported(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("[broken](docs/missing.md)\n", encoding="utf-8")
    (tmp_path / "docs" / "README.md").write_text("[ok](README.md)\n", encoding="utf-8")
    problems = link_problems(tmp_path)
    assert any("missing or differently cased target" in problem for problem in problems)


def test_slug_matches_github_rules():
    assert slug("Verify or reproduce") == "verify-or-reproduce"
    assert slug("Peak stability for your own observations") == "peak-stability-for-your-own-observations"
    assert slug("Which winner changes fall between sampled doses?") == "which-winner-changes-fall-between-sampled-doses"
    assert slug("Use `semweft` from Python") == "use-semweft-from-python"
