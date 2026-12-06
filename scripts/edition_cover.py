"""Use the configured paper cover in the portable web and Word editions."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil

from lxml import etree
from PIL import Image
import yaml

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
RID = "rIdSemweftCover"
ORCID_RID = "rIdSemweftAuthorOrcid"
MEDIA = "media/semweft-cover.png"


def specification(root):
    config = yaml.safe_load((root / "docs/manuscript/config.yaml").read_bytes())
    record = config["paper"]["cover"]
    image = (root / "docs/manuscript" / record["image"]).resolve(strict=True)
    if not image.is_relative_to((root/"docs/manuscript").resolve()) or not record["alt"].strip():
        raise ValueError("A local cover image and a text alternative are required")
    return image, record["alt"], config["authors"][0].get("orcid")


def html_cover(page, target, cover, alt, orcid):
    header, = page.xpath('//header[@id="title-block-header"]')
    shutil.copyfile(cover, target / "assets" / cover.name)
    if orcid:
        author, = header.xpath('./p[@class="author"]')
        identity = etree.Element("p", {"class":"author-identifier"})
        etree.SubElement(identity, "a", href="https://orcid.org/"+orcid).text = "ORCID " + orcid
        author.addnext(identity)
    zoom = etree.SubElement(header,"a",href="assets/"+cover.name,
                            attrib={"aria-label":"Open the full-resolution cover"})
    graphic = etree.SubElement(zoom, "img", id="semweft-cover", src="assets/"+cover.name, alt=alt)
    graphic.set("style","display:block;width:100%;max-width:48rem;height:auto;margin:1.25rem auto 1rem")
    # The cover is the opening view of the combined paper, ahead of reader navigation.
    navigation = page.xpath('//nav[@data-edition-navigation]')
    if navigation:
        header.addnext(navigation[0])


def word_picture(doc, image, rid, name, alt):
    """Copy inline DrawingML, preserving the document geometry and assigning new IDs."""
    form = next(doc.iter(W+"drawing"))
    drawing = deepcopy(form)
    numeric_ids = [int(el.get("id")) for el in doc.iter() if (el.get("id") or "").isdigit()]
    start = max(numeric_ids,default=0) + 1
    section = next(doc.iter(W+"sectPr"))
    size, margins = section.find(W+"pgSz"), section.find(W+"pgMar")
    page_width = int(size.get(W+"w")) if size is not None else 12240
    printable_width = (page_width-int(margins.get(W+"left"))-int(margins.get(W+"right")))*635
    with Image.open(image) as im:
        width = min(printable_width, round(6.95*914400))
        height = round(width * im.height / im.width)
    for node in drawing.iter():
        tag = etree.QName(node).localname
        if tag in ("docPr","cNvPr"):
            node.set("id", str(start))
            node.set("name", name)
            node.set("descr", alt)
            start += 1
        elif tag=="blip":
            node.set("{"+REL+"}embed",rid)
        elif tag in ("extent","ext") and "cx" in node.attrib:
            node.set("cx",str(width))
            node.set("cy",str(height))
    paragraph = etree.Element(W+"p")
    prop = etree.SubElement(paragraph,W+"pPr")
    etree.SubElement(prop,W+"spacing",{W+"before":"220",W+"after":"120"})
    etree.SubElement(prop,W+"jc",{W+"val":"center"})
    etree.SubElement(paragraph,W+"r").append(drawing)
    return paragraph


def word_cover(doc, cover, alt, orcid):
    """Match the template's inline DrawingML, including its picture and display extents."""
    body = doc.find(W+"body")
    heading = next(p for p in body.findall(W+"p")
                   if p.find(W+"pPr/"+W+"pStyle") is not None
                   and p.find(W+"pPr/"+W+"pStyle").get(W+"val")=="Heading1")
    paragraph = word_picture(doc, cover, RID, "SEMWEFT cover", alt)
    if orcid:
        author, = doc.xpath('//w:body/w:p[w:pPr/w:pStyle[@w:val="Author"]]',namespaces=doc.nsmap)
        identity=etree.Element(W+"p")
        style=etree.SubElement(identity,W+"pPr")
        etree.SubElement(style,W+"spacing",{W+"after":"60"})
        link=etree.SubElement(identity,W+"hyperlink",{"{"+REL+"}id":ORCID_RID})
        run=etree.SubElement(link,W+"r")
        etree.SubElement(etree.SubElement(run,W+"rPr"),W+"rStyle",{W+"val":"Hyperlink"})
        etree.SubElement(run,W+"t").text = "ORCID " + orcid
        author.addnext(identity)
    heading.addprevious(paragraph)
    for p in body.findall(W+"p"):
        if p is paragraph or p==paragraph:
            break
        properties = p.find(W+"pPr")
        if properties is not None:
            align = properties.find(W+"jc")
            if align is None:
                align = etree.SubElement(properties,W+"jc")
            align.set(W+"val","center")
    props = heading.find(W+"pPr")
    if props.find(W+"pageBreakBefore") is None:
        anchor = props.find(W+"pStyle")
        anchor.addnext(etree.Element(W+"pageBreakBefore"))
    return heading


def word_relationship(data, orcid, pages):
    rels = etree.fromstring(data)
    if any(node.get("Id") in (RID,ORCID_RID) or node.get("Target")==MEDIA for node in rels):
        raise ValueError("Cover relationship already exists")
    etree.SubElement(rels, "{"+rels.nsmap[None]+"}Relationship", Id=RID, Target=MEDIA, Type=REL+"/image")
    for page in pages:
        if any(node.get("Id") == page.rid or node.get("Target") == page.media for node in rels):
            raise ValueError(f"Duplicate graphical abstract relationship: {page.id}")
        etree.SubElement(rels, "{"+rels.nsmap[None]+"}Relationship", Id=page.rid, Target=page.media, Type=REL+"/image")
    if orcid:
        etree.SubElement(rels,"{"+rels.nsmap[None]+"}Relationship",Id=ORCID_RID,
                         Target="https://orcid.org/"+orcid,Type=REL+"/hyperlink",TargetMode="External")
    return etree.tostring(rels, encoding="UTF-8",xml_declaration=True,standalone=True)
