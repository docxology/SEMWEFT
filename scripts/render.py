"""Render the private project with a pinned template checkout and export portable editions."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from edition_bindings import write_concordance
from atlas_pages import atlas_pages
from hypertext import write_latex_palette
from edition_frontmatter import graphical_pages, html_graphical_pages, word_graphical_pages, word_heading_style

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_COMMIT = "f89c4cf959d42854e09dfb46c2fdf3340b4dcdfd"
ROUTE = "working/semweft"


def run(args, *, directory=ROOT, env=None, timeout=600):
    subprocess.run(list(map(str,args)),cwd=directory,env=env,check=True,timeout=timeout,
                   stdin=subprocess.DEVNULL)


def mathml(expressions):
    """Use the installed Pandoc writer to typeset the template's resolved, numbered math."""
    from lxml import etree, html

    api = json.loads(subprocess.check_output(["pandoc","-f","markdown","-t","json"],
                                             input=b"",timeout=30))["pandoc-api-version"]
    math_nodes = [{"t":"Para","c":[{"t":"Math","c":[{"t":kind},tex]}]} for kind,tex in expressions]
    ast = {"pandoc-api-version":api,"meta":{},"blocks":math_nodes}
    cmd=["pandoc","-f","json","-t","html5","--mathml","--wrap=none","--fail-if-warnings"]
    result=subprocess.run(cmd,input=json.dumps(ast).encode(),capture_output=True,timeout=150)
    if result.returncode:
        raise ValueError(result.stderr.decode()[:3000])
    root=html.fragment_fromstring(result.stdout.decode("utf-8"),create_parent="div")
    nodes=root.xpath('.//math')
    if len(nodes)!=len(expressions):
        raise ValueError("Pandoc failed to typeset one or more math spans")
    for node,(_,tex) in zip(nodes,expressions,strict=True):
        if not node.xpath('.//annotation[@encoding="application/x-tex"]'):
            raise ValueError(f"Missing TeX alternative for {tex}")
        node.tail=None
    return dict(zip(expressions,nodes,strict=True))


def portable_html(web: Path, target: Path, figures: Path, manuscripts):
    from lxml import etree, html

    from edition_cover import html_cover, specification
    from edition_layout import html_style, profile
    layout = profile(ROOT)
    target.mkdir(); files=["index.html"]+[f"manuscript__{p.stem}.html" for p in manuscripts]
    pages={name:html.document_fromstring((web/name).read_bytes()) for name in files}
    expressions={}
    for page in pages.values():
        for node in page.xpath('//span[contains(concat(" ",normalize-space(@class)," ")," math ")]'):
            value=node.text_content().strip()
            if value.startswith(r"\[") and value.endswith(r"\]"):
                pair=("DisplayMath",value[2:-2])
            elif value.startswith(r"\(") and value.endswith(r"\)"):
                pair=("InlineMath",value[2:-2])
            else:
                raise ValueError(f"Unrecognized template math markup {value[:80]}")
            expressions[node]=pair
    converted=mathml(list(dict.fromkeys(expressions.values())))
    for node,pair in expressions.items():
        node.text=None
        node.append(copy.deepcopy(converted[pair]))
    assets=target/"assets"; figure_dir=assets/"figures"; figure_dir.mkdir(parents=True)
    shutil.copyfile(web/"favicon.ico",target/"favicon.ico")
    shutil.copyfile(web/"assets"/"source-web-fonts.js",assets/"source-web-fonts.js")
    atlas_navigation = atlas_pages(ROOT)
    front = graphical_pages(ROOT)
    for name,page in pages.items():
        html_style(page, layout)
        for node in page.xpath('//script[@data-template-mathjax-config or contains(@src,"mathjax@")]'):
            node.drop_tree()
        for node in page.xpath('//*[@src or @href or @srcset]'):
            for att in ("src","href","srcset"):
                if att not in node.attrib: continue
                raw=node.attrib[att]
                # The template references output/figures from output/web. Package
                # those images, full-resolution links and responsive variants locally.
                for fname in re.findall(r'\.\./figures/([^\s,?#"<>]+)',raw):
                    candidate=(figures/fname).resolve(strict=True)
                    if not candidate.is_file() or not candidate.is_relative_to(figures.resolve()):
                        raise ValueError(f"Unsafe figure target {fname}")
                    dest=figure_dir/fname;dest.parent.mkdir(parents=True,exist_ok=True)
                    if not dest.exists(): shutil.copyfile(candidate,dest)
                node.attrib[att]=raw.replace("../figures/","assets/figures/")
        for style in page.xpath("//style"):
            if style.tail and not style.tail.strip():
                style.tail=re.sub(r"(?m)^[ \t]+$", "", style.tail)
        body=page.find("body")
        nav=etree.Element("nav",{"aria-label":"Edition navigation","data-edition-navigation":"true"})
        if name=="index.html":
            details=etree.SubElement(nav,"details")
            etree.SubElement(details,"summary").text="Read by section"
            ol=etree.SubElement(details,"ol")
            for split in files[1:]:
                heading=pages[split].xpath('//h1[not(@class="title")]|//h2')
                label=" ".join(heading[0].text_content().split()) if heading else split
                etree.SubElement(etree.SubElement(ol,"li"),"a",href=split).text=label
        else:
            idx=files.index(name)
            choices=[("Complete manuscript","index.html")]
            if idx>1: choices.append(("Previous section",files[idx-1]))
            if idx+1<len(files): choices.append(("Next section",files[idx+1]))
            for label,dest in choices:
                a=etree.SubElement(nav,"a",href=dest);a.text=label;a.tail="  "
        etree.SubElement(nav,"a",href="evidence/index.html").text = "Trace manuscript variables"
        for entry in atlas_navigation:
            etree.SubElement(nav,"a",href="atlas/"+entry["file"]).text = entry["label"]
        body.insert(0,nav)
        if name=="index.html":
            html_cover(page, target, *specification(ROOT))
        if name in ("index.html", "manuscript__00_abstract.html"):
            html_graphical_pages(page, target, front)
        (target/name).write_bytes(html.tostring(page,encoding="utf-8",method="html",doctype="<!DOCTYPE html>"))


    # The ontology previously had a chapter URL of its own. Preserve existing bookmarks.
    ontology_page = next(name for name in files[1:] if pages[name].xpath('//*[@id="sec:ontology"]'))
    old_name = "manuscript__07_ontology.html"
    if old_name not in pages:
        redirect = html.document_fromstring("""<!doctype html><html lang="en"><head><meta charset="utf-8">
            <title>Ontology and units</title></head><body><p></p></body></html>""")
        head = redirect.find("head")
        anchor = etree.SubElement(redirect.find("body/p"), "a", href=ontology_page+"#sec:ontology")
        anchor.text = "Read Ontology and units in the supplementary material"
        etree.SubElement(head,"link",rel="canonical",href=ontology_page)
        etree.SubElement(head,"script").text = (
            "location.replace(" + json.dumps(ontology_page) + "+(location.hash||'#sec:ontology'));")
        etree.SubElement(head,"meta",{"http-equiv":"refresh","content":"0;url="+anchor.get("href")})
        html_style(redirect, layout)
        (target/old_name).write_bytes(html.tostring(redirect, encoding="utf-8",doctype="<!DOCTYPE html>"))


def portable_docx(source, target):
    """Keep individual table rows together when paginated in Word or LibreOffice."""
    from lxml import etree
    from edition_cover import specification, word_cover, word_relationship, MEDIA
    from edition_layout import apply_word_geometry, profile, word_font, word_link_styles, word_theme_links
    layout = profile(ROOT)
    word="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    tag=lambda name:f"{{{word}}}{name}"
    later={tag(n) for n in ("trHeight","tblHeader","tblCellSpacing","jc","hidden","ins","del","trPrChange")}
    cover, alt, orcid = specification(ROOT)
    front = graphical_pages(ROOT)
    with ZipFile(source) as original, ZipFile(target,"w") as result:
        for entry in original.infolist():
            data=original.read(entry)
            if entry.filename=="word/document.xml":
                doc=etree.fromstring(data)
                apply_word_geometry(doc, layout)
                first_heading = word_cover(doc, cover, alt, orcid)
                word_graphical_pages(doc, first_heading, front)
                for row in doc.iter(tag("tr")):
                    prop=row.find(tag("trPr"))
                    if prop is None:
                        prop=etree.Element(tag("trPr"))
                        row.insert(1 if row.find(tag("tblPrEx")) is not None else 0,prop)
                    item=prop.find(tag("cantSplit"))
                    if item is None:
                        item=etree.Element(tag("cantSplit"))
                        idx=next((i for i,e in enumerate(prop) if e.tag in later),len(prop))
                        prop.insert(idx,item)
                    item.set(tag("val"),"1")
                data=etree.tostring(doc,encoding="UTF-8",xml_declaration=True,standalone=True)
            elif entry.filename == "word/_rels/document.xml.rels":
                data = word_relationship(data, orcid, front)
            elif entry.filename == "word/styles.xml":
                styles = etree.fromstring(data)
                word_font(styles, layout)
                word_heading_style(styles)
                word_link_styles(styles, layout)
                data = etree.tostring(styles, encoding="UTF-8", xml_declaration=True, standalone=True)
            elif entry.filename == "word/theme/theme1.xml":
                theme = etree.fromstring(data)
                word_theme_links(theme, layout)
                data = etree.tostring(theme, encoding="UTF-8", xml_declaration=True, standalone=True)
            result.writestr(entry,data)
        result.write(cover, "word/" + MEDIA)
        for page in front:
            result.write(page.path, "word/" + page.media)


def export(staged, slug):
    web=ROOT/"output"/"web"
    manuscript=sorted((ROOT/"docs/manuscript").glob("[0-9]*.md"))
    shutil.copyfile(ROOT/"output"/"pdf"/f"{slug}_combined.pdf",staged/"SEMWEFT.pdf")
    # Also supply the complete title page as an independently usable image.
    subprocess.run(["pdftoppm","-f","1","-l","1","-r","200","-singlefile","-png",
                    staged/"SEMWEFT.pdf", staged/"SEMWEFT-cover"],check=True,timeout=60)
    portable_docx(ROOT/"output"/"docx"/f"{slug}_combined.docx",staged/"SEMWEFT.docx")
    figures=ROOT/"output"/"figures"
    shutil.copyfile(figures/"figure_registry.json",staged/"figure_registry.json")
    portable_html(web,staged/"html",figures,manuscript)
    write_concordance(ROOT, staged/"html")
    (staged / "html" / "atlas").mkdir()
    for entry in atlas_pages(ROOT):
        page = entry["file"]
        shutil.copyfile(ROOT / "atlas" / page, staged / "html/atlas" / page)
    sums=[]
    for artifact in sorted(staged.rglob("*")):
        if artifact.is_file():
            with artifact.open("rb") as stream:
                digest=hashlib.file_digest(stream,"sha256").hexdigest()
            sums.append(f"{digest}  {artifact.relative_to(staged).as_posix()}")
    (staged/"SHA256SUMS").write_text("\n".join(sums)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--template",type=Path,required=True,help="Isolated checkout of the pinned public template.")
    p.add_argument("--template-python",type=Path,required=True,help="Existing Python environment for the pinned template, including lxml, Pillow and pypdf.")
    p.add_argument("--science-python",type=Path,default=Path(sys.executable),help="Project's locked Python interpreter.")
    p.add_argument("--export-only",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--staged",type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.export_only:
        export(a.staged,"semweft");return
    template=a.template.resolve(strict=True)
    actual=subprocess.check_output(["git","-C",str(template),"rev-parse","HEAD"],text=True,timeout=15).strip()
    if actual!=TEMPLATE_COMMIT: raise ValueError(f"Expected template {TEMPLATE_COMMIT}, got {actual}")
    status=subprocess.check_output(["git","-C",str(template),"status","--porcelain","--untracked-files=no"],text=True,timeout=15)
    if status.strip(): raise ValueError("Template has modified tracked files")
    link=template/"projects"/ROUTE
    if not link.is_symlink() and not link.exists():
        link.parent.mkdir(exist_ok=True,parents=True);link.symlink_to(ROOT,target_is_directory=True)
    if link.resolve(strict=True)!=ROOT: raise ValueError(f"Template project slot is already occupied: {link}")
    env={**os.environ,"TEMPLATE_SKIP_LINK_SYNC":"1","PYTHONDONTWRITEBYTECODE":"1","MPLBACKEND":"Agg"}
    # Keep the called executable path inside its virtual environment. Resolving
    # a symlinked venv interpreter to the base executable loses its packages.
    science=a.science_python.absolute(); renderer=a.template_python.absolute()
    run([science,ROOT/"scripts/publication_config.py"],env=env)
    run([science,ROOT/"scripts/build_cover.py"],env=env)
    run([science,ROOT/"scripts/build_graphical_abstracts.py"],env=env)
    run([renderer,ROOT/"scripts/edition_frontmatter.py","--template",template],env=env)
    write_latex_palette(ROOT)
    run([science,ROOT/"scripts/notation.py"],env=env)
    run([science,ROOT/"scripts/process_checks.py"],env=env)
    run([science,ROOT/"scripts/readout_audit.py","--check"],env=env)
    run([science,ROOT/"scripts/analyze_uncertainty.py"],env=env)
    run([science,ROOT/"scripts/field_decisions.py","--check"],env=env)
    run([science,ROOT/"scripts/peak_stability.py","--check"],env=env)
    run([science,ROOT/"scripts/seal_bat_analyze.py","--check"],env=env)
    run([science,ROOT/"scripts/seal_bat_donor_analyze.py","--check"],env=env)
    run([science,ROOT/"scripts/factorial_analyze.py","--check"],env=env)
    for study in ("component_io.py", "component_analyze.py", "component_raw_audit.py", "component_audit.py", "planar_study.py", "planar_audit.py", "terminal_components.py", "terminal_components_audit.py", "weight_study.py",
                  "angular_study.py", "angular_audit.py", "transfer_io.py", "transfer_analyze.py", "transfer_audit.py",
                  "transfer_raw_audit.py", "training_transfer.py", "fiber_dose_analyze.py", "fiber_dose_audit.py", "fiber_dose_terminal.py", "confirmation_seeds.py", "training_budget.py", "decision_windows.py",
                  "crossing_io.py", "crossing_raw_audit.py", "crossing_analyze.py", "crossing_audit.py",
                  "seed_intervals.py", "claim_ledger.py", "stage_analyze.py", "stage_raw_checks.py",
                  "training_controls.py", "stage_factorial.py", "stage_readers.py", "training_plane_control.py", "training_unbiased_field.py",
                  "anchor_run.py", "family_study.py", "validation_grammar.py"):
        run([science, ROOT/"scripts"/study, "--check"],env=env)
    run([science,ROOT/"scripts/build_atlas.py"],env=env)
    for entry in atlas_pages(ROOT):
        run([science,ROOT/"scripts"/entry["builder"]],env=env)
    run([renderer,ROOT/"scripts/paper_bindings.py","--template",template],env=env)
    run([renderer,template/"scripts/pipeline/stage_03_render.py","--project",ROUTE],directory=template,env=env,timeout=1200)
    with tempfile.TemporaryDirectory(dir=ROOT/"output",prefix="editions-build-") as temp:
        staged=Path(temp)/"editions";staged.mkdir()
        run([renderer,__file__,"--template",template,"--template-python",renderer,"--export-only","--staged",staged],env=env)
        run([renderer,ROOT/"scripts/verify_editions.py","--editions",staged],env=env)
        dest=ROOT/"editions"
        if dest.exists():
            # Preserve the previous complete edition on promotion and roll back
            # if the second rename fails. Only the new temporary belongs here.
            archive=Path(tempfile.mkdtemp(dir=ROOT/"output",prefix="prior-editions-"))/"editions"
            dest.rename(archive)
            try: staged.rename(dest)
            except OSError:
                archive.rename(dest)
                raise
        else: staged.rename(dest)
    print(f"Verified portable editions in {ROOT/'editions'}")


if __name__=="__main__": main()
