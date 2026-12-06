"""Check the shipped SEMWEFT paper across three independent file formats.

Run with the pinned template's Python environment. Requires Pandoc and Poppler
on PATH, plus template dependencies lxml, pypdf, PyYAML and Pillow.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import io
import posixpath
import re
import subprocess
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

from edition_value_checks import scalar_fields, verify_scalars, verify_table_cells, visible_html, other_fields, verify_phrases, verify_urls
from atlas_pages import atlas_pages
from edition_inventory import verify_checksums
from edition_frontmatter import graphical_pages, WORD_STYLE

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


def read_contract(root,editions):
    from paper_bindings import BINDINGS, build_catalog, expanded
    catalog=build_catalog(root)
    require(catalog==json.loads((root/BINDINGS).read_text()),"Manuscript source or computed bindings differ")
    m=root/"docs/manuscript"
    paths=sorted(m.glob("[0-9]*.md"));source="\n".join(expanded(p.read_text(),catalog) for p in paths)
    require(paths and paths[0].name=="00_abstract.md" and paths[-1].name=="99_references.md","Missing manuscript endpoints")
    require(not re.search(r"\{\{[A-Z][A-Z0-9_]*\}\}|\[\[(?:MISSING|TODO|VAR):|\b(?:TODO|TBD|FIXME)\b",source),"Unresolved source marker")
    cfg=yaml.safe_load((m/"config.yaml").read_text())
    require(all(cfg["render"]["formats"].get(fmt) for fmt in ("pdf","docx","html")),"All three editions must be enabled")
    from edition_cover import specification
    cover, alt, orcid = specification(root)
    cover_evidence=json.loads((root/"evidence/cover.json").read_bytes())
    cover_hash=hashlib.sha256(cover.read_bytes()).hexdigest()
    require(cover_hash==cover_evidence["cover_sha256"],"Registered cover image differs")
    for name,expected in cover_evidence["inputs_sha256"].items():
        require(hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,f"Cover source differs: {name}")
    authors=[a["name"] for a in cfg["authors"]]
    title=cfg["paper"]["title"];subtitle=cfg["paper"]["subtitle"]
    from publication_config import resolved
    require(cfg == resolved(root), "Native publication metadata differs from authored settings or bindings")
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
    narrative = source.split("{#sec:supplement}", 1)[0]
    figure_refs = Counter(re.findall(r"(?<!\w)@(fig:[\w-]+)", narrative))
    missing = set(fig_ids) - figure_refs.keys()
    require(not missing, f"Figures lack a narrative cross-reference: {', '.join(sorted(missing))}")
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
    catalog_hash = hashlib.sha256((root/"data/figure_catalog.toml").read_bytes()).hexdigest()
    for label in fig_ids:
        r=registry[label]; data=r["metadata"]
        require(data["catalog_sha256"] == catalog_hash, f"Figure catalog changed: {label}")
        image=editions/"html"/"assets"/"figures"/r["filename"]
        require(hashlib.file_digest(image.open("rb"),"sha256").hexdigest()==data["figure_sha256"],f"Figure bytes: {label}")
        for rel,expected in data["inputs"].items():
            require(hashlib.file_digest((root/"evidence"/rel).open("rb"),"sha256").hexdigest()==expected,f"Figure evidence changed: {rel}")
    phrases, urls = other_fields(catalog)
    fields = scalar_fields(catalog)
    all_scalars = {k:v for page in fields.values() for k,v in page.items()}
    return dict(phrases=phrases, urls=urls, all_phrases={k:v for group in phrases.values() for k,v in group.items()},
                all_urls={k:v for group in urls.values() for k,v in group.items()}, catalog=catalog,paths=paths,headings=headings,eqs=eqs,forms=forms,fig_ids=fig_ids,registry=registry,tables=tables,
                bib=bib,scalar_fields=fields,scalars=all_scalars,title=title,subtitle=subtitle,plate_headings=plate_headings,figure_refs=figure_refs,
                cover=cover,cover_alt=alt,cover_hash=cover_hash,authors=authors,orcid=orcid,front=graphical_pages(root))


def textual(text,contract,edition):
    require(not re.search(r"\[\?\]|\{\{[A-Z][A-Z0-9_]*\}\}|\[@[\w:-]+\]",text),f"{edition}: unresolved reference or token")
    require(not re.search(r"\b(?:Equation\s+eq\.|Figure\s+fig\.|Table\s+table)\s*\d",text,re.I),
            f"{edition}: duplicated automatic cross-reference prefix")
    clean=normalized(text)
    for key in ("title","subtitle"):
        require(normalized(contract[key]) in clean,f"{edition}: missing {key}")
    for _,heading in contract["forms"]:
        require(normalized(heading) in clean,f"{edition}: missing numbered formalism {heading}")
    for key,title in contract["bib"].items():
        stub=" ".join(normalized(title).split()[:5])
        require(stub in clean,f"{edition}: absent reference title {key}")
    verify_scalars(text,contract["scalars"],edition)
    verify_phrases(text,contract["all_phrases"],edition)



def verify_html(directory,c):
    files=["index.html"]+[f"manuscript__{p.stem}.html" for p in c["paths"]]
    legacy = "manuscript__07_ontology.html"
    require(sorted(p.name for p in directory.glob("*.html"))==sorted([*files,legacy]),"Chapter and legacy page inventory differs")
    redirect = html.parse(str(directory/legacy))
    destination, = redirect.xpath('//link[@rel="canonical"]/@href')
    require(destination in files[1:] and html.parse(str(directory/destination)).xpath('//*[@id="sec:ontology"]'),
            "Legacy ontology route lost its destination")
    require(redirect.xpath('//a/@href')==[destination+"#sec:ontology"],"Legacy ontology fallback link")
    from edition_bindings import verify_concordance
    verify_concordance(ROOT, directory, c["catalog"])
    atlas_files = [entry["file"] for entry in atlas_pages(ROOT)]
    require({p.name for p in (directory/"atlas").glob("*.html")}==set(atlas_files),"Atlas inventory differs")
    for name in atlas_files:
        require((directory/"atlas"/name).read_bytes() == (ROOT/"atlas"/name).read_bytes(), f"Atlas bytes differ for {name}")
    pages={name:html.parse(str(directory/name)) for name in files}
    for src, fields in c["scalar_fields"].items():
        page = pages[f"manuscript__{Path(src).stem}.html"]
        verify_scalars(visible_html(page), fields, src)
    for src, fields in c["phrases"].items():
        verify_phrases(visible_html(pages[f"manuscript__{Path(src).stem}.html"]), fields, src)
    for src, fields in c["urls"].items():
        page = pages[f"manuscript__{Path(src).stem}.html"]
        verify_urls(set(page.xpath("//a/@href")), fields, src)
    verify_urls(set(pages["index.html"].xpath("//a/@href")), c["all_urls"], "combined HTML")
    for name,page in pages.items():
        require(page.xpath('count(//nav[@data-edition-navigation])')==1,f"{name}: missing reader navigation")
        require(page.xpath('//nav[@data-edition-navigation]/a[@href="evidence/index.html"]'), f"{name}: missing concordance link")
        for atlas_file in atlas_files:
            require(page.xpath("//nav/a[@href=$u]",u="atlas/"+atlas_file),f"{name}: missing {atlas_file} link")
        require(page.xpath('//*[@id="semweft-edition-layout"]'),f"{name}: missing typography")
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
    for name, page in pages.items():
        group = page.xpath('//section[@data-graphical-abstracts]')
        if name not in ("index.html", "manuscript__00_abstract.html"):
            require(not group, f"{name}: repeated graphical front matter")
            continue
        require(len(group)==1, f"{name}: missing graphical front matter")
        sections = group[0].findall("section")
        require([item.get("id") for item in sections] == [row.id for row in c["front"]], "HTML abstract order")
        for item, record in zip(sections, c["front"], strict=True):
            heading = item.find("h2")
            figure = item.find("figure")
            image = figure.find("a/img")
            require(heading.text == record.title and heading.get("id")==item.get("aria-labelledby")
                    and figure.findtext("figcaption")==record.caption and image.get("alt")==record.alt
                    and figure.find("a").get("href")==image.get("src")
                    and hashlib.sha256((directory/image.get("src")).read_bytes()).hexdigest()==record.sha256,
                    f"{name}: graphical abstract content differs for {record.id}")
    page=pages["index.html"]
    if c["orcid"]:
        require(page.xpath('//header[@id="title-block-header"]//a[@href=$href]',href="https://orcid.org/"+c["orcid"]),"HTML author identifier link")
    cover,=page.xpath('//header[@id="title-block-header"]//img[@id="semweft-cover"]')
    require(cover.get("alt")==c["cover_alt"] and hashlib.sha256((directory/cover.get("src")).read_bytes()).hexdigest()==c["cover_hash"],"HTML cover identity")
    require(page.xpath('//meta[@name="author"]/@content')==c["authors"] and
            page.xpath('//header[@id="title-block-header"]//p[@class="author"]/text()')==c["authors"],"HTML byline")
    supplement,=page.xpath('//*[@id="sec:supplement"]')
    require(not supplement.xpath('preceding::table') and not any(t.xpath('preceding::*[@id="refs"]') for t in page.xpath('//table')), "All structured tables must precede references in the supplement")
    h=[(int(n.tag[1:]),re.sub(r"^\d+(?:\.\d+)*\s+","",n.text_content().strip())) for n in
       page.xpath('//main//*[self::h1 or self::h2 or self::h3] | //body//*[self::h1 or self::h2 or self::h3][not(ancestor::main)]') if "title" not in n.get("class","").split() and not n.xpath("ancestor::section[@data-graphical-abstracts]")]
    require([(k,normalized(v)) for k,v in h]==[(k,normalized(v)) for k,v in c["headings"]],"HTML heading sequence differs")
    require([e.get("id") for e in page.xpath('//figure[@id]')]==c["fig_ids"],"HTML plate order differs")
    figure_refs = Counter(unquote(href[1:]) for href in page.xpath('//main//a[starts-with(@href,"#fig:")]/@href'))
    require(figure_refs == c["figure_refs"], "HTML figure cross-reference targets or counts differ from the narrative")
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
    textual(visible_html(page),c,"HTML")
    return {"pages":len(files),"graphical_abstracts":len(c["front"]),"native_math_expressions":len(page.xpath('//math'))}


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
        literal_alignment = doc.xpath(
            "//m:eqArr//m:r[m:t='&' and following-sibling::*[1][self::m:r]/m:t='=']",
            namespaces=ns,
        )
        require(not literal_alignment, "Word equation array contains a visible TeX alignment marker before equals")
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
        verify_urls(set(rels.values()), c["all_urls"], "DOCX")
        if c["orcid"]:
            ids=doc.xpath('//w:hyperlink[contains(string(.), $id)]/@r:id',namespaces=ns,id=c["orcid"])
            require(len(ids)==1 and rels.get(ids[0])=="https://orcid.org/"+c["orcid"],"Word author identifier link")
        ids=doc.xpath('//a:blip/@r:embed',namespaces={"a":"http://schemas.openxmlformats.org/drawingml/2006/main","r":ns["r"]})
        actual=[hashlib.sha256(archive.read(posixpath.normpath(posixpath.join("word",rels[x])))).hexdigest() for x in ids]
        require(actual and actual[0]==c["cover_hash"],"Word cover bytes")
        require(rows.count(("Author",", ".join(c["authors"])))==1,"Word byline")
        core=etree.fromstring(archive.read("docProps/core.xml"))
        require(core.xpath('//*[local-name()="creator"]/text()')==c["authors"],"Word author metadata")
        require(doc.xpath('(//*[local-name()="docPr"])[1]/@descr')==[c["cover_alt"]],"Word cover text alternative")
        first_body_image = 1 + len(c["front"])
        require(actual[1:first_body_image] == [p.sha256 for p in c["front"]], "Word graphical abstract images")
        require(actual[first_body_image:]==[c["registry"][k]["metadata"]["figure_sha256"] for k in c["fig_ids"]],"DOCX embedded image bytes differ")
        titles = doc.xpath('//w:p[w:pPr/w:pStyle[@w:val=$s]]', namespaces=ns, s=WORD_STYLE)
        require(len(titles)==len(c["front"]), "Word graphical abstract heading count")
        for title, record in zip(titles, c["front"], strict=True):
            picture = title.getnext()
            caption = picture.getnext()
            require(title.xpath('w:pPr/w:pageBreakBefore', namespaces=ns)
                    and title.xpath('.//w:t/text()', namespaces=ns)==[record.title]
                    and picture.xpath('.//*[local-name()="docPr"]/@descr')==[record.alt]
                    and caption.xpath('.//w:t/text()', namespaces=ns)==[record.caption], "Word graphical abstract opening")
        require(caption.getnext().xpath('w:pPr/w:pageBreakBefore', namespaces=ns),
                "Word body must begin on its own page")
        math=[p for p in paragraphs if p.xpath('.//m:oMath',namespaces=ns)]
        eq_numbers=[]
        for p in math:
            s="".join(p.xpath('.//m:t/text() | .//w:t/text()',namespaces=ns))
            match=re.search(r"\((\d+)\)\s*$",s)
            if match and "oMath" in etree.tostring(p,encoding="unicode"):eq_numbers.append(int(match[1]))
        require(eq_numbers==list(range(1,len(c["eqs"])+1)),f"DOCX numbered equations {eq_numbers}")
        require(len([v for s,v in rows if s=="Bibliography"])==len(c["bib"]),"DOCX bibliography count")
        textual("\n".join(v for _,v in rows),c,"DOCX")
        return {"cover_verified":True,"graphical_abstracts":len(c["front"]),"embedded_figures":len(actual)-first_body_image,"native_math_paragraphs":len(math)}


def verify_pdf(path,c,editions):
    reader=PdfReader(path)
    linked = {str(a.get("/URI")) for page in reader.pages for ref in page.get("/Annots", ())
              if (a := ref.get_object().get("/A", {})).get("/S") == "/URI"}
    verify_urls(linked, c["all_urls"], "PDF")
    rendered=subprocess.check_output(["pdftoppm","-f","1","-l","1","-r","200","-singlefile","-png",str(path)],timeout=60)
    with Image.open(io.BytesIO(rendered)) as first_page, Image.open(editions/"SEMWEFT-cover.png") as delivered:
        require(pixels(first_page)==pixels(delivered),"Standalone cover differs from the publication title page")
    def outline(seq):
        for entry in seq:
            if isinstance(entry,list): yield from outline(entry)
            else: yield entry
    entries = list(outline(reader.outline))
    pdf_headings = [normalized(entry.title) for entry in entries]
    for physical, (record, entry) in enumerate(zip(c["front"], entries[:len(c["front"])], strict=True), 2):
        require(entry.title == record.title and reader.get_destination_page_number(entry) + 1 == physical,
                f"PDF graphical abstract bookmark does not reach page {physical}")
    expected=[normalized(p.title) for p in c["front"]] + [normalized(v) for _,v in c["headings"]]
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
    if c["orcid"]:
        cover_uris=[ann.get_object().get("/A",{}).get("/URI") for ann in (reader.pages[0].get("/Annots") or [])]
        require("https://orcid.org/"+c["orcid"] in cover_uris,"PDF author identifier link")
    require("not-provided" not in reader.pages[0].extract_text(),"Unresolved PDF title-page metadata")
    require(reader.metadata.author==", ".join(c["authors"]) and all(a in reader.pages[0].extract_text() for a in c["authors"]),"PDF cover byline and metadata")
    imgs=[pixels(image.image) for pg in reader.pages for image in pg.images]
    source=[pixels(Image.open(editions/"html"/"assets"/"figures"/c["registry"][k]["filename"])) for k in c["fig_ids"]]
    front_images = [pixels(Image.open(p.path)) for p in c["front"]]
    require(imgs==[pixels(Image.open(c["cover"])),*front_images,*source],"PDF page image pixels or order differ from the registered atlas")
    require([int(x) for x in re.findall(r"^\s*Figure (\d+)\s*:",text,re.M)]==list(range(1,len(c["fig_ids"])+1)),"PDF figure numbering")
    image_pages = physical_plates(path, c["front"], c["registry"], text)
    image_pages = image_pages[1 + len(front_images):]
    require(len(image_pages)==len(c["fig_ids"]),"PDF image page inventory differs")
    destinations = {
        name: reader.get_destination_page_number(target) + 1
        for name, target in reader.named_destinations.items()
        if name.startswith("figure.caption.")
    }
    figure_refs = Counter(
        destinations[destination]
        for page in reader.pages
        for ref in page.get("/Annots", ())
        if (destination := ref.get_object().get("/A", {}).get("/D")) in destinations
    )
    expected_refs = {page: c["figure_refs"][label] for label, page in zip(c["fig_ids"], image_pages, strict=True)}
    require(figure_refs == expected_refs, "PDF figure cross-reference pages or counts differ from the narrative")
    pages=text.split("\f")
    for physical in range(2, 2 + len(front_images)):
        folio = pages[physical-1].strip().splitlines()[-1].strip()
        require(folio == str(physical), f"Visible folio differs from physical page {physical}")
    for n,(label,page_no) in enumerate(zip(c["fig_ids"],image_pages,strict=True),1):
        body=pages[page_no-1]
        caption=re.search(r"(?m)^\s*Figure "+str(n)+r"\s*:",body)
        require(caption and normalized(c["plate_headings"][label]) in normalized(body[:caption.start()]),
                f"PDF subsection title and plate {n} must appear in order on page {page_no}")
    return {"pages":len(reader.pages),"cover_verified":True,"graphical_abstract_pages":list(range(2, 2+len(front_images))),"embedded_figures":len(source),"heading_and_plate_pages":image_pages}


def physical_plates(path, records, registry, text=None):
    """Require graphical abstracts and full figure captions on the pages containing their plates."""
    if text is None:
        text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True, timeout=60)
    listing = subprocess.check_output(["pdfimages", "-list", str(path)], text=True, timeout=60)
    image_pages = [int(n) for n in re.findall(r"(?m)^\s*(\d+)\s+\d+\s+image\s", listing)]
    end = 1 + len(records)
    require([n for n in image_pages if n<=end]==list(range(1,end+1)), "Expected one cover and one graphic on each of physical pages 2–4")
    pages = text.split("\f")
    for physical, record in enumerate(records, start=2):
        body = normalized(pages[physical-1])
        title, caption = normalized(record.title), normalized(record.caption)
        require(title in body and caption in body.partition(title)[2], f"Physical page {physical} lacks its complete heading or caption")
    plate_pages = image_pages[end:]
    require(len(plate_pages) == len(registry), f"{path.name} has a different number of printed figures")
    for number, (record, page_no) in enumerate(zip(registry.values(), plate_pages, strict=True), 1):
        page = pages[page_no - 1]
        marker = re.search(rf"(?m)^[ \t]*Figure {number}\s*:", page)
        require(marker is not None, f"Physical page {page_no} lacks the start of figure {number}'s caption")
        # Line breaking, ligatures and soft hyphens differ between PDF exporters.
        expected = "".join(normalized(record["caption"]).split())
        observed = "".join(normalized(page[marker.end():]).split())
        require(observed.startswith(expected), f"Physical page {page_no} lacks the complete caption for figure {number}")
    return image_pages


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--editions",type=Path,default=ROOT/"editions")
    p.add_argument("--word-preview", type=Path, help="PDF exported by Word or LibreOffice for physical pagination checks")
    a=p.parse_args();d=a.editions.resolve(strict=True);c=read_contract(ROOT,d)
    if a.word_preview:
        physical_plates(a.word_preview, c["front"], c["registry"])
    from verify_edition_links import verify_links
    print(json.dumps(dict(hypertext=verify_links(ROOT,d),sha256_files=verify_checksums(d),table_cells=verify_table_cells(ROOT,d,c),scalar_bindings=len(c["scalars"]),phrase_bindings=len(c["all_phrases"]),link_bindings=len(c["all_urls"]),equations=len(c["eqs"]),tables=len(c["tables"]),formalisms=len(c["forms"]),references=len(c["bib"]),
                          html=verify_html(d/"html",c),docx=verify_docx(d/"SEMWEFT.docx",c),
                          pdf=verify_pdf(d/"SEMWEFT.pdf",c,d)),indent=2))


if __name__=="__main__": main()
