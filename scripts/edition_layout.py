"""Translate the manuscript's common print geometry into Word and web styles."""
import re
import tomllib
from lxml import etree
import yaml


def profile(root):
    conf = yaml.safe_load((root/"manuscript/config.yaml").read_text())
    meta = conf["metadata"]
    web = tomllib.loads((root/"data/web_layout.toml").read_text())
    margin = re.fullmatch(r"margin=([0-9.]+)in", meta["geometry"])
    size = re.fullmatch(r"([0-9.]+)pt", meta["fontsize"])
    if not margin or not size or meta["documentclass"] != "extarticle":
        raise ValueError("Expected extarticle, a point size and a uniform inch margin")
    return {"points":float(size[1]), "inches":float(margin[1]), **web}


def html_style(page, settings):
    node = etree.SubElement(page.find("head"), "style", id="semweft-edition-layout")
    node.text = (f'body{{font-size:{settings["web_body_px"]}px;max-width:{settings["web_text_measure_em"]}em;'
                 f'padding:1.4rem {settings["web_side_padding_px"]}px;line-height:1.43}}'
                 'nav[data-edition-navigation]{display:flex;align-items:baseline;gap:.75em;flex-wrap:wrap}'
                 'figure img{max-width:100%;height:auto} table{font-variant-numeric:tabular-nums}'
                 '@media(max-width:600px){body{padding:1rem .8rem} table{display:block;overflow-x:auto} '
                 'span.math.display{display:block;overflow-x:auto}}')


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def apply_word_geometry(doc, profile):
    body = doc.find(W+"body")
    sections = list(doc.iter(W+"sectPr"))
    if not sections:
        sections = [etree.SubElement(body, W+"sectPr")]
    twips = str(round(1440*profile["inches"]))
    for section in sections:
        margin = section.find(W+"pgMar")
        if margin is None:
            margin = etree.Element(W+"pgMar")
            size = section.find(W+"pgSz")
            section.insert(section.index(size)+1 if size is not None else 0, margin)
        for side in ("top","bottom","left","right"):
            margin.set(W+side,twips)
        for side in ("header","footer"):
            margin.set(W+side,str(min(int(twips)//2, int(margin.get(W+side, "720")))))
        margin.set(W+"gutter",margin.get(W+"gutter","0"))


def word_font(styles, profile):
    half_points = str(round(2*profile["points"]))
    defaults = styles.find(W+"docDefaults").find(W+"rPrDefault").find(W+"rPr")
    for prop in [defaults, *[p for s in styles.findall(W+"style")
                             if s.get(W+"styleId") in ("Normal","BodyText","FirstParagraph")
                             for p in [s.find(W+"rPr")] if p is not None]]:
        for attr in ("sz","szCs"):
            node=prop.find(W+attr)
            if node is None:
                node=etree.SubElement(prop,W+attr)
            node.set(W+"val", half_points)

    # Use half a body em of separation so references stay distinct in a compact edition.
    for style in styles.findall(W+"style"):
        if style.get(W+"styleId") == "Bibliography":
            prop = style.find(W+"pPr")
            if prop is None:
                prop = etree.Element(W+"pPr")
                run = style.find(W+"rPr")
                style.insert(style.index(run) if run is not None else len(style), prop)
            spacing = prop.find(W+"spacing")
            if spacing is None:
                spacing = etree.SubElement(prop, W+"spacing")
            spacing.set(W+"after", str(round(10*profile["points"])))
