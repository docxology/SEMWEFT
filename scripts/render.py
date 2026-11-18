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
        etree.SubElement(nav, "a", href="atlas/index.html").text = "Explore the measurements"
        etree.SubElement(nav, "a", href="atlas/depth.html").text = "Explore layers and training seeds"
        etree.SubElement(nav, "a", href="atlas/transfer.html").text = "Compare models and residual edits"
        etree.SubElement(nav, "a", href="atlas/prompts.html").text = "Inspect individual token logits"
        body.insert(0,nav)
        (target/name).write_bytes(html.tostring(page,encoding="utf-8",method="html",doctype="<!DOCTYPE html>"))


def portable_docx(source, target):
    """Keep individual table rows together when paginated in Word or LibreOffice."""
    from lxml import etree
    from edition_layout import apply_word_geometry, profile, word_font
    layout = profile(ROOT)
    word="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    tag=lambda name:f"{{{word}}}{name}"
    later={tag(n) for n in ("trHeight","tblHeader","tblCellSpacing","jc","hidden","ins","del","trPrChange")}
    with ZipFile(source) as original, ZipFile(target,"w") as result:
        for entry in original.infolist():
            data=original.read(entry)
            if entry.filename=="word/document.xml":
                doc=etree.fromstring(data)
                apply_word_geometry(doc, layout)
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
            elif entry.filename == "word/styles.xml":
                styles = etree.fromstring(data)
                word_font(styles, layout)
                data = etree.tostring(styles, encoding="UTF-8", xml_declaration=True, standalone=True)
            result.writestr(entry,data)


def export(staged, slug):
    web=ROOT/"output"/"web"
    manuscript=sorted((ROOT/"manuscript").glob("[0-9]*.md"))
    shutil.copyfile(ROOT/"output"/"pdf"/f"{slug}_combined.pdf",staged/"SEMWEFT.pdf")
    portable_docx(ROOT/"output"/"docx"/f"{slug}_combined.docx",staged/"SEMWEFT.docx")
    figures=ROOT/"output"/"figures"
    shutil.copyfile(figures/"figure_registry.json",staged/"figure_registry.json")
    portable_html(web,staged/"html",figures,manuscript)
    (staged / "html" / "atlas").mkdir()
    for page in ("index.html", "depth.html", "transfer.html", "prompts.html"):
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
    run([science,ROOT/"scripts/notation.py"],env=env)
    run([science,ROOT/"scripts/process_checks.py"],env=env)
    run([science,ROOT/"scripts/readout_audit.py","--check"],env=env)
    run([science,ROOT/"scripts/analyze_uncertainty.py"],env=env)
    run([science,ROOT/"scripts/field_decisions.py","--check"],env=env)
    run([science,ROOT/"scripts/build_atlas.py"],env=env)
    run([science,ROOT/"scripts/build_explorer.py"],env=env)
    run([science,ROOT/"scripts/build_depth_explorer.py"],env=env)
    run([science,ROOT/"scripts/build_transfer_atlas.py"],env=env)
    run([science,ROOT/"scripts/build_prompt_atlas.py"],env=env)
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
