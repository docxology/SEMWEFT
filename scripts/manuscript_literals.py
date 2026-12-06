"""Identify printed quantities that bypass a manuscript binding.

Mathematical constants and ordinary-language uses have an exact, reviewable
inventory. Experimental settings and outcomes belong in scientific providers.
"""
import argparse
from collections import Counter
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import re
import tomllib


ROOT = Path(__file__).resolve().parents[1]
INVENTORY = "data/manuscript_invariants.json"
# Keep citations, labels, image paths and native layout instructions out of
# the printed prose. Scan inline math and inline code, which can contain data.
STRUCTURE = re.compile(
    r"\{\{[A-Z][A-Z0-9_]*\}\}|@[-\w:]+|\{#[-\w:]+(?:\s+[^}]+)?\}|"
    r"\]\([^)]*\)|https?://[^\s)>]+|#(?:def|prop|sec|thm|lem|cor|fig|eq|tbl):[-\w]+"
)
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
         "hundred thousand million half quarter twice double triple").split()
QUANTITY = re.compile(r"(?<!\w)(?:" + "|".join(WORDS) + r")(?:s|fold)?\b|"
                      r"[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[%‰])?|"
                      r"\b(?:Qwen\w*(?:-[.\w]+)?|SmolLM\w*(?:-[.\w]+)?|SEMWEFT)\b", re.I)
MASK = lambda m: " " * len(m[0])


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    literal: str
    context: str


def scan(text, path, first_line=1):
    # Generated plate pages reserve physical space with a dimension expression.
    # Text in other raw LaTeX commands can be visible in the print edition.
    layout = re.compile(r"\\Needspace\{\\dimexpr[\d.]+\\textheight\+[\d.]+\\baselineskip\\relax\}")
    for line_no, raw in enumerate(text.splitlines(), first_line):
        if not raw.strip() or raw.strip().startswith("```") or layout.fullmatch(raw.strip()):
            continue
        shown = STRUCTURE.sub(MASK, raw)
        for match in QUANTITY.finditer(shown):
            # Bound the context to nearby lexical tokens; adjacent independent
            # prose changes do not force re-approval of a mathematical identity.
            start,end = match.span()
            before = raw[:start].split()[-4:]
            after = raw[end:].split()[:4]
            context = " ".join([*before,"⟦"+match[0]+"⟧",*after])
            yield Finding(path,line_no,match[0],context)


def findings(root):
    for source in sorted((root / "docs/manuscript").glob("[0-9]*.md")):
        yield from scan(source.read_text(),source.relative_to(root).as_posix())
    catalog = tomllib.loads((root / "data/figure_catalog.toml").read_text())
    abstracts = tomllib.loads((root / "data/graphical_abstracts.toml").read_text())
    for name, row in abstracts.items():
        for field in ("title", "caption", "alt"):
            yield from scan(row[field], f"data/graphical_abstracts.toml#{name}.{field}")
    for row in catalog["plate"]:
        for key in ("heading","caption","alt"):
            yield from scan(row[key], f'data/figure_catalog.toml#{row["name"]}.{key}')


def key(f):
    return (f.path, f.literal, f.context)


def check(root):
    records = json.loads((root / INVENTORY).read_bytes())
    allowed = Counter()
    for r in records:
        if r["kind"] not in {"mathematical definition","expository language","cited terminology"} or not r["reason"].strip():
            raise ValueError(f"Expected an immutable definition or expository explanation in {INVENTORY}")
        identity = (r["path"],r["literal"],r["context"])
        if identity in allowed or type(r["occurrences"]) is not int or r["occurrences"] < 1:
            raise ValueError(f"Invalid literal review: {identity}")
        allowed[identity] = r["occurrences"]
    current = list(findings(root))
    actual = Counter(key(f) for f in current)
    new,stale = actual-allowed,allowed-actual
    if new or stale:
        samples = [f"{f.path}:{f.line} {f.context}" for f in current if key(f) in new]
        raise ValueError("Scientific literals require bindings; invariant inventory also checks stale entries. "
                         f"{new.total()} new, {stale.total()} stale.\n"+"\n".join(samples[:12]))
    return {"checked_literals":actual.total(), "reviewed_contexts":len(allowed),
            "kinds":dict(Counter({kind:sum(r["occurrences"] for r in records if r["kind"]==kind)
                                  for kind in sorted({r["kind"] for r in records})}))}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory",action="store_true",help="Print candidates with file, line and local context")
    args=parser.parse_args()
    if args.inventory:
        for entry in findings(ROOT):
            print(json.dumps(asdict(entry),ensure_ascii=False))
    else:
        print(json.dumps(check(ROOT),indent=2))
