"""Regression tests for claims that survive a change to an input or to the source text."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from manuscript_literals import check, findings, scan
from manuscript_provenance import implementation_files, provider_reads
from manuscript_tokens import occurrences, substitute
from paper_bindings import joint_values
from edition_value_checks import verify_scalars


def test_native_tokens_preserve_tex_and_detect_misspellings():
    template = r"Read $x_{{{LAYER}}}$ and {{LAYER}} in {{MODEL}}."
    assert substitute(template, {"LAYER":"12", "MODEL":"decoder"}, "chapter") == r"Read $x_{12}$ and 12 in decoder."
    for bad in ("{{typo}}", "{{ EXTRA }}", "{{9MODEL}}", "{{BROKEN", "{{}}", "{{X-Y}}"):
        with pytest.raises(ValueError, match="Malformed"):
            occurrences(bad, "draft.md")
    with pytest.raises(ValueError, match="unknown binding"):
        substitute("{{MISSING}}", {}, "draft.md")


def test_new_and_removed_literals_fail_for_text_math_and_graphics(tmp_path):
    for directory in ("data", "docs/manuscript"):
        (tmp_path / directory).mkdir(parents=True)
    manuscript = tmp_path / "docs/manuscript/00_abstract.md"
    manuscript.write_text("The score was {{SCORE}}.")
    (tmp_path / "data/figure_catalog.toml").write_text("plate=[]")
    abstracts = tmp_path / "data/graphical_abstracts.toml"
    abstracts.write_text('[system]\ntitle="Map"\ncaption="An estimate."\nalt="A trajectory."\n')
    (tmp_path / "data/manuscript_invariants.json").write_text("[]")
    assert check(tmp_path)["checked_literals"] == 0
    manuscript.write_text(r"The score was $-0.019$ [@source2026].")
    with pytest.raises(ValueError, match="1 new"):
        check(tmp_path)
    manuscript.write_text("The score was {{SCORE}}.")
    abstracts.write_text(abstracts.read_text().replace("An estimate", "Seventeen estimates"))
    with pytest.raises(ValueError, match="1 new"):
        check(tmp_path)
    row, = findings(tmp_path)
    assert row.path == "data/graphical_abstracts.toml#system.caption"
    (tmp_path / "data/manuscript_invariants.json").write_text(json.dumps([{
        "path":row.path,"literal":row.literal,"context":row.context,"kind":"expository language",
        "reason":"Deliberate regression fixture.","occurrences":1}]))
    abstracts.write_text(abstracts.read_text().replace("Seventeen estimates", "A quantity"))
    with pytest.raises(ValueError, match="1 stale"):
        check(tmp_path)


def test_raw_latex_printed_quantities_are_audited():
    text = "\n".join(("```{=latex}", r"\Needspace{\dimexpr0.5\textheight+9\baselineskip\relax}",
                      r"\textbf{The reported margin was -3.91 nats.}", "```"))
    finding, = scan(text, "article.md")
    assert (finding.line, finding.literal) == (3,"-3.91")


def test_occurrence_order_and_transitive_dependency_capture(tmp_path):
    (tmp_path / "scripts").mkdir()
    data = tmp_path / "data"
    data.mkdir()
    (data/"observed.json").write_text("{}")
    (tmp_path/"scripts/outer.py").write_text("from inner import f")
    (tmp_path/"scripts/inner.py").write_text("from support import v\nf = v")
    (tmp_path/"scripts/support.py").write_text("v = 1")
    with provider_reads(tmp_path) as seen:
        (data/"observed.json").read_bytes()
    assert seen == {"data/observed.json"}
    assert implementation_files(tmp_path, "scripts/outer.py", {}) == [
        "scripts/inner.py", "scripts/outer.py", "scripts/support.py"]
    assert [m[1] for m in occurrences("{{A}} {{B}} {{A}}","page")] == ["A","B","A"]


def test_omitted_group_has_a_defined_published_description(tmp_path):
    for path in ("evidence/field_decisions.json","data/depth_design.json"):
        target = tmp_path/path
        target.parent.mkdir(exist_ok=True)
        target.write_bytes((ROOT/path).read_bytes())
    source = tmp_path/"evidence/field_decisions.json"
    result = json.loads(source.read_bytes())
    result["groups"] = [r for r in result["groups"] if r["survives_all"]]
    source.write_text(json.dumps(result))
    values = joint_values(tmp_path)
    assert (values["JOINT_OTHER_DEPTH_SPAN"],values["JOINT_OTHER_CELLS"]) == ("none","0")


def test_scalar_boundaries_distinguish_close_measurements():
    for text, expected in [("−0.6234","-0.623"), ("+ 0.624","+0.623"), ("120","12"), ("−0.623","0.623")]:
        with pytest.raises(ValueError, match="lacks"):
            verify_scalars(text, {"X":expected}, "edition")
    verify_scalars("Observed − 0.623 and 12,345.", {"X":"-0.623","N":"12,345"}, "edition")
