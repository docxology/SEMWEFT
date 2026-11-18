"""Check the shipped SEMWEFT paper across three independent file formats.

Run with the pinned template's Python environment. Requires Pandoc and Poppler
on PATH, plus template dependencies lxml, pypdf, PyYAML and Pillow.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import posixpath
import re
import subprocess
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

from lxml import etree, html
from PIL import Image
from pypdf import PdfReader
import yaml

ROOT=Path(__file__).resolve().parents[1]


def require(condition,message):
    if not condition: raise ValueError(message)


def normalized(text):
    text=unicodedata.normalize("NFKC",text).lower()
    text=re.sub(r"(?<=\w)-\s+(?=\w)","",text)
    return " ".join(re.findall(r"[^\W_]+",text,flags=re.UNICODE))


def pixels(image):
    rgb=image.convert("RGB")
    return (rgb.size,hashlib.sha256(rgb.tobytes()).hexdigest())


def verify_checksums(directory):
    sums=(directory/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    files=sorted(p for p in directory.rglob("*") if p.is_file() and p!=directory/"SHA256SUMS")
    expected=[]
    for p in files:
        require(not p.is_symlink() and p.resolve().is_relative_to(directory.resolve()),"External or linked edition component")
        with p.open("rb") as stream:
            expected.append(hashlib.file_digest(stream,"sha256").hexdigest()+"  "+p.relative_to(directory).as_posix())
    require(sums==expected,"SHA256SUMS inventory or bytes differ")
    return len(expected)


def read_contract(root,editions):
    from paper_bindings import BINDINGS, build_catalog, expanded
    catalog=build_catalog(root)
    require(catalog==json.loads((root/BINDINGS).read_text()),"Manuscript source or computed bindings differ")
    m=root/"manuscript"
    paths=sorted(m.glob("[0-9]*.md"));source="\n".join(expanded(p.read_text(),catalog) for p in paths)
    require(paths and paths[0].name=="00_abstract.md" and paths[-1].name=="99_references.md","Missing manuscript endpoints")
    require(not re.search(r"\{\{[A-Z][A-Z0-9_]*\}\}|\[\[(?:MISSING|TODO|VAR):|\b(?:TODO|TBD|FIXME)\b",source),"Unresolved source marker")
    cfg=yaml.safe_load((m/"config.yaml").read_text())
    require(all(cfg["render"]["formats"].get(fmt) for fmt in ("pdf","docx","html")),"All three editions must be enabled")
    title=cfg["paper"]["title"];subtitle=cfg["paper"]["subtitle"]
    require(title=="SEMWEFT" and subtitle=="Semantic Embedding Maps With Explicit Fiber Terms","Wrong edition identity")
    headings=[(len(sharp),re.sub(r"\s+\{#.*?\}$","",value).strip()) for sharp,value in
              re.findall(r"^(#{1,6}) (.+)$",source,re.M)]
    eqs=re.findall(r"^\$\$ \{#(eq:[\w-]+)\}\s*$",source,re.M)
    fig_ids=re.findall(r"\{#(fig:[\w-]+)\s",source)
    form=re.findall(r'^::: \{\.(\w+) #(\w+:[\w-]+) title="([^"]+)"\}',source,re.M)
    counters=Counter();forms=[]
    for kind,label,desc in form:
        counters[kind]+=1
        forms.append((label,f"{kind.title()} {counters[kind]} ({desc})"))
    labels=re.findall(r"(?:\{#|\{\.\w+ #)([\w-]+:[\w-]+)",source)
    require(len(labels)==len(set(labels)),"Duplicate source cross-reference target")
    require(fig_ids and eqs and forms,"Manuscript lacks the atlas or formalism")
    refs=json.loads(subprocess.check_output(["pandoc","-f","bibtex","-t","csljson",str(m/"references.bib")],timeout=30))
    bib={r["id"]:re.sub(r"<[^>]*>","",r["title"]) for r in refs}
    for occurrence in re.findall(r"(?<!\w)@([\w:-]+)",source):
        require(occurrence in labels or occurrence in bib,f"Unresolved source reference {occurrence}")
    tables=re.findall(r"\{#(tbl:[\w-]+)\}",source)
    plate_headings={}
    for path in paths:
        section=expanded(path.read_text(),catalog)
        ids=re.findall(r"\{#(fig:[\w-]+)\s",section)
        if ids:
            headings_here=re.findall(r"^## (.+)$",section,re.M)
            require(len(ids)==len(headings_here)==1,f"Ambiguous plate section: {path.name}")
            plate_headings[ids[0]]=headings_here[0]
    registry=json.loads((editions/"figure_registry.json").read_text())
    require(list(registry)==fig_ids,"Figure registry and figure sequence differ")
    for label in fig_ids:
        r=registry[label]; data=r["metadata"]
        image=editions/"html"/"assets"/"figures"/r["filename"]
        require(hashlib.file_digest(image.open("rb"),"sha256").hexdigest()==data["figure_sha256"],f"Figure bytes: {label}")
        for rel,expected in data["inputs"].items():
            require(hashlib.file_digest((root/"evidence"/rel).open("rb"),"sha256").hexdigest()==expected,f"Figure evidence changed: {rel}")
    q=json.loads((root/"evidence/qwen_fields.json").read_text())
    n=json.loads((root/"evidence/niche_pairs.json").read_text())
    hist=json.loads((root/"evidence/history_trajectory.json").read_text())
    two=next(x for x in hist["rows"] if x["commit"].startswith("db613f8"))
    training=json.loads((root/"evidence/training/summary.json").read_text())
    field=max((row for row in training["curves"] if row["arm"]=="field"),key=lambda row:row["step"])
    numbers=[f'{q["heldout_retained_logodds_r2"][d]:.3f}' for d in ("1","2")]
    numbers.extend([f'{q["performance"]["mean_abs_fiber_2d"]:.3f}',f'{abs(n["primary_mean_logodds_difference"]):.3f}',
                    f'{two["readouts"][1]["distance"]:.2f}',f'{two["readouts"][3]["distance"]:.2f}',
                    f'{field["field_mmd2"]["mean"]:.4f}'])
    sweep = json.loads((root / "evidence/readout_audit.json").read_text())
    uncertainty = json.loads((root / "evidence/uncertainty.json").read_text())
    reference = next(row for row in uncertainty["smoothing"]["rows"]
                     if (row["dimension"], row["grid_size"], row["bandwidth_scale"]) == (2, 81, 0.28))
    prefix = json.loads((root / "evidence/prefix_profile.json").read_text())
    numbers.extend([f'{100 * sweep["readout_axis"]["train_variance_fraction"]:.2f}',
                    f'{sweep["pca"][-1]["heldout_r2"]:.3f}',
                    f'{100 * reference["supported_cell_fraction"]:.1f}',
                    f'{100 * reference["supported_mass_fraction"]:.1f}',
                    f'{abs(prefix["by_split"]["test"]["chart_r2"]):.3f}'])
    for key in ("X_SMOL_TERMMAG", "X_QWEN_TERMMAG", "X_QWEN_MIDMAG", "X_SMOL_MIDMAG"):
        numbers.append(catalog["values"][key]["value"])
    return dict(paths=paths,headings=headings,eqs=eqs,forms=forms,fig_ids=fig_ids,registry=registry,tables=tables,
                bib=bib,numbers=numbers,title=title,subtitle=subtitle,plate_headings=plate_headings)


def textual(text,contract,edition):
    require(not re.search(r"\[\?\]|\{\{[A-Z][A-Z0-9_]*\}\}|\[@[\w:-]+\]",text),f"{edition}: unresolved reference or token")
    clean=normalized(text)
    for key in ("title","subtitle"):
        require(normalized(contract[key]) in clean,f"{edition}: missing {key}")
    for _,heading in contract["forms"]:
        require(normalized(heading) in clean,f"{edition}: missing numbered formalism {heading}")
    for key,title in contract["bib"].items():
        stub=" ".join(normalized(title).split()[:5])
        require(stub in clean,f"{edition}: absent reference title {key}")
    for v in contract["numbers"]:
        require(re.search(r"(?<![\d.])"+re.escape(v)+r"(?!\d)",text),f"{edition}: absent numerical result {v}")


def verify_html(directory,c):
    files=["index.html"]+[f"manuscript__{p.stem}.html" for p in c["paths"]]
    require(sorted(p.name for p in directory.glob("*.html"))==sorted(files),"Split HTML page inventory differs")
    explorer = directory / "atlas/index.html"
    require(explorer.read_bytes() == (ROOT / "atlas/index.html").read_bytes(), "Portable explorer differs from registered source")
    require((directory/"atlas/depth.html").read_bytes()==(ROOT/"atlas/depth.html").read_bytes(), "Layer atlas differs")
    require((directory/"atlas/transfer.html").read_bytes() == (ROOT/"atlas/transfer.html").read_bytes(), "Intervention atlas differs")
    require((directory/"atlas/prompts.html").read_bytes() == (ROOT/"atlas/prompts.html").read_bytes(), "Per-prompt atlas differs")
    pages={name:html.parse(str(directory/name)) for name in files}
    for name,page in pages.items():
        require(page.xpath('count(//nav[@data-edition-navigation])')==1,f"{name}: missing reader navigation")
        require(page.xpath('//nav/a[@href="atlas/prompts.html"]'), f"{name}: missing per-prompt atlas link")
        require(page.xpath('//nav/a[@href="atlas/transfer.html"]'), f"{name}: missing intervention atlas link")
        require(page.xpath('//nav/a[@href="atlas/index.html"]'), f"{name}: missing explorer link")
        require(page.xpath('//nav/a[@href="atlas/depth.html"]') and page.xpath('//*[@id="semweft-edition-layout"]'), f"{name}: missing layer atlas or typography")
        for node in page.xpath('//*[@src or @href or @srcset]'):
            for field in ("href","src","srcset"):
                if field not in node.attrib:continue
                raw=node.get(field);urls=[v.strip().split()[0] for v in raw.split(",")] if field=="srcset" else [raw]
                for url in urls:
                    link=urlsplit(url)
                    if link.scheme in ("https","http","mailto"):
                        require(node.tag=="a" and field=="href",f"{name}: network resource {url}")
                        continue
                    if link.scheme=="data":continue
                    require(not link.scheme and not link.netloc and not link.path.startswith("/"),f"{name}: non-portable {url}")
                    local=(directory/unquote(link.path or name)).resolve(strict=True)
                    require(local.is_relative_to(directory.resolve()),f"{name}: asset escaped bundle")
                    if link.fragment and local.suffix==".html":
                        fragment=unquote(link.fragment)
                        require(pages[local.name].xpath('//*[@id=$i or @name=$i]',i=fragment),f"{name}: broken {url}")
        for math in page.xpath('//span[contains(concat(" ",normalize-space(@class)," ")," math ")]'):
            require(len(math.xpath('.//math/semantics/annotation[@encoding="application/x-tex"]'))==1,f"{name}: incomplete native MathML")
    page=pages["index.html"]
    h=[(int(n.tag[1:]),re.sub(r"^\d+(?:\.\d+)*\s+","",n.text_content().strip())) for n in
       page.xpath('//main//*[self::h1 or self::h2 or self::h3] | //body//*[self::h1 or self::h2 or self::h3][not(ancestor::main)]') if "title" not in n.get("class","").split()]
    require([(k,normalized(v)) for k,v in h]==[(k,normalized(v)) for k,v in c["headings"]],"HTML heading sequence differs")
    require([e.get("id") for e in page.xpath('//figure[@id]')]==c["fig_ids"],"HTML plate order differs")
    tables = page.xpath('//table[starts-with(@id,"tbl:")]')
    require([t.get("id") for t in tables] == c["tables"], "HTML table identities or order differ")
    for i,t in enumerate(tables,1):
        require(normalized(t.xpath('.//caption')[0].text_content()).startswith(f"table {i} "), "HTML table numbering")
    for i,label in enumerate(c["fig_ids"],1):
        fig=page.xpath('//figure[@id=$i]',i=label)[0];rec=c["registry"][label]
        img=fig.xpath('.//img')[0]
        require(img.get("alt")==rec["metadata"]["alt_text"],f"HTML figure alternative differs: {label}")
        require(normalized(fig.xpath('.//figcaption')[0].text_content()).startswith(normalized(f"Figure {i}: "+rec["caption"])),f"HTML caption: {label}")
    for i,eq in enumerate(c["eqs"],1):
        eqtex=page.xpath('//*[@id=$i]//math//annotation/text()',i=eq)
        require(len(eqtex)==1 and f"({i})" in eqtex[0],f"HTML equation number: {eq}")
    require({e.get("id")[4:] for e in page.xpath('//*[@id="refs"]/*[starts-with(@id,"ref-")]')}==set(c["bib"]),"HTML bibliography identity")
    for label,heading in c["forms"]:
        n=page.xpath('//*[@id=$i]',i=label)
        require(len(n)==1 and normalized(heading) in normalized(n[0].text_content()),f"HTML formalism: {label}")
    textual(page.xpath('//body')[0].text_content(),c,"HTML")
    return {"pages":len(files),"native_math_expressions":len(page.xpath('//math'))}


def verify_docx(path,c):
    with ZipFile(path) as archive:
        doc=etree.fromstring(archive.read("word/document.xml")); ns=doc.nsmap
        from edition_layout import profile
        layout=profile(ROOT)
        sides=doc.xpath("//w:sectPr/w:pgMar/@w:left | //w:sectPr/w:pgMar/@w:top | //w:sectPr/w:pgMar/@w:right | //w:sectPr/w:pgMar/@w:bottom",namespaces=ns)
        require(sides and all(int(s)==round(1440*layout["inches"]) for s in sides),"Word margin profile")
        styles=etree.fromstring(archive.read("word/styles.xml"))
        size=styles.xpath("//w:docDefaults/w:rPrDefault/w:rPr/w:sz/@w:val",namespaces=ns)
        require(size==[str(round(2*layout["points"]))],"Word font profile")
        table_rows=doc.xpath('//w:tbl/w:tr',namespaces=ns)
        require(table_rows and all(r.xpath('w:trPr/w:cantSplit[@w:val="1"]',namespaces=ns) for r in table_rows),
                "DOCX table rows may split across pages")
        paragraphs=doc.xpath('//w:body//w:p',namespaces=ns)
        rows=[]
        for p in paragraphs:
            style=p.xpath('w:pPr/w:pStyle/@w:val',namespaces=ns)
            run="".join(p.xpath('.//w:t/text() | .//m:t/text()',namespaces=ns))
            rows.append((style[0] if style else "",run))
        headings=[(int(s[-1]),normalized(v)) for s,v in rows if re.fullmatch(r"Heading[1-6]",s)]
        require(headings==[(k,normalized(v)) for k,v in c["headings"]],"DOCX heading sequence differs")
        table_captions=[v for style,v in rows if style=="TableCaption"]
        require(len(table_captions)==len(c["tables"]) and all(v.startswith(f"Table {i}:") for i,v in enumerate(table_captions,1)), "Word table numbering")
        captions=[v for s,v in rows if s=="ImageCaption"]
        require(len(captions)==len(c["fig_ids"]),"DOCX figure caption count")
        for i,label in enumerate(c["fig_ids"],1):
            rec=c["registry"][label]
            require(normalized(captions[i-1])==normalized(f"Figure {i}: "+rec["caption"]),f"DOCX caption: {label}")
        relationships=etree.fromstring(archive.read("word/_rels/document.xml.rels"))
        rels={x.get("Id"):x.get("Target") for x in relationships}
        ids=doc.xpath('//a:blip/@r:embed',namespaces={"a":"http://schemas.openxmlformats.org/drawingml/2006/main","r":ns["r"]})
        actual=[hashlib.sha256(archive.read(posixpath.normpath(posixpath.join("word",rels[x])))).hexdigest() for x in ids]
        require(actual==[c["registry"][k]["metadata"]["figure_sha256"] for k in c["fig_ids"]],"DOCX embedded image bytes differ")
        math=[p for p in paragraphs if p.xpath('.//m:oMath',namespaces=ns)]
        eq_numbers=[]
        for p in math:
            s="".join(p.xpath('.//m:t/text() | .//w:t/text()',namespaces=ns))
            match=re.search(r"\((\d+)\)\s*$",s)
            if match and "oMath" in etree.tostring(p,encoding="unicode"):eq_numbers.append(int(match[1]))
        require(eq_numbers==list(range(1,len(c["eqs"])+1)),f"DOCX numbered equations {eq_numbers}")
        require(len([v for s,v in rows if s=="Bibliography"])==len(c["bib"]),"DOCX bibliography count")
        textual("\n".join(v for _,v in rows),c,"DOCX")
        return {"embedded_figures":len(actual),"native_math_paragraphs":len(math)}


def verify_pdf(path,c,editions):
    reader=PdfReader(path)
    def outline(seq):
        for entry in seq:
            if isinstance(entry,list): yield from outline(entry)
            else: yield entry.title
    pdf_headings=[normalized(x) for x in outline(reader.outline)]
    expected=[normalized(v) for _,v in c["headings"]]
    # natbib emits the final References heading on the page but can omit its
    # outline entry. Verify the bibliography's actual position in the PDF below.
    require(pdf_headings in (expected,expected[:-1]) and expected[-1]=="references",
            "PDF bookmark heading sequence differs")
    text=subprocess.check_output(["pdftotext","-layout",str(path),"-"],timeout=60,text=True)
    bibliography=re.split(r"(?m)^[\s\f]*References[ \t]*$",text)
    require(len(bibliography)>=2,"Missing final PDF References heading")
    for key,title in c["bib"].items():
        require(" ".join(normalized(title).split()[:5]) in normalized(bibliography[-1]),
                f"PDF bibliography is missing {key} after the References heading")
    textual(text,c,"PDF")
    require([int(x) for x in re.findall(r"^\s*Table (\d+)\s*:",text,re.M)]==list(range(1,len(c["tables"])+1)), "PDF table numbering")
    eqnums=[int(x) for x in re.findall(r"\((\d+)\)[ \t]*$",text,re.M)]
    require(eqnums==list(range(1,len(c["eqs"])+1)),f"PDF equation numbers {eqnums}")
    imgs=[pixels(image.image) for pg in reader.pages for image in pg.images]
    source=[pixels(Image.open(editions/"html"/"assets"/"figures"/c["registry"][k]["filename"])) for k in c["fig_ids"]]
    require(imgs==source,"PDF page image pixels or order differ from the registered atlas")
    require([int(x) for x in re.findall(r"^\s*Figure (\d+)\s*:",text,re.M)]==list(range(1,len(c["fig_ids"])+1)),"PDF figure numbering")
    image_listing=subprocess.check_output(["pdfimages","-list",str(path)],text=True,timeout=60)
    image_pages=[int(x) for x in re.findall(r"(?m)^\s*(\d+)\s+\d+\s+image\s",image_listing)]
    require(len(image_pages)==len(c["fig_ids"]),"PDF image page inventory differs")
    pages=text.split("\f")
    for n,(label,page_no) in enumerate(zip(c["fig_ids"],image_pages,strict=True),1):
        body=pages[page_no-1]
        caption=re.search(r"(?m)^\s*Figure "+str(n)+r"\s*:",body)
        require(caption and normalized(c["plate_headings"][label]) in normalized(body[:caption.start()]),
                f"PDF subsection title and plate {n} must appear in order on page {page_no}")
    return {"pages":len(reader.pages),"embedded_figures":len(imgs),"heading_and_plate_pages":image_pages}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--editions",type=Path,default=ROOT/"editions")
    a=p.parse_args();d=a.editions.resolve(strict=True);c=read_contract(ROOT,d)
    print(json.dumps(dict(sha256_files=verify_checksums(d),equations=len(c["eqs"]),tables=len(c["tables"]),formalisms=len(c["forms"]),references=len(c["bib"]),
                          html=verify_html(d/"html",c),docx=verify_docx(d/"SEMWEFT.docx",c),
                          pdf=verify_pdf(d/"SEMWEFT.pdf",c,d)),indent=2))


if __name__=="__main__": main()
