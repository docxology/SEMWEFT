"""Place the three source-bound graphical abstracts in each portable edition."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tomllib

from manuscript_tokens import TOKEN, substitute

PAGES = ("ga-system", "ga-inference", "ga-applications")
WORD_STYLE = "GraphicalAbstractTitle"


@dataclass(frozen=True)
class GraphicalAbstract:
    id: str
    path: Path
    title: str
    caption: str
    alt: str
    sha256: str
    variables: dict[str, str]

    @property
    def rid(self):
        return "rIdSemweft" + self.id.removeprefix("ga-").title()

    @property
    def media(self):
        return "media/" + self.id + ".png"


def _verify_sources(root, bindings):
    for relative, digest in bindings.items():
        name = Path(relative)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"Graphical abstract inputs must be repository-relative: {name}")
        source = (root / name).resolve(strict=True)
        if not source.is_relative_to(root.resolve()) or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Graphical abstract input differs: {relative}")


def graphical_pages(root):
    folder = root / "docs/manuscript/graphical"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    pages = manifest["pages"]
    catalog_path = "data/graphical_abstracts.toml"
    catalog = tomllib.loads((root / catalog_path).read_text())
    if manifest["schema_version"] != 1 or tuple(page["id"] for page in pages) != PAGES:
        raise ValueError("Unexpected graphical abstract manifest or order")
    _verify_sources(root, manifest["implementation_sha256"])
    results = []
    for page in pages:
        filename = page["id"].removeprefix("ga-") + ".png"
        if page["file"] != filename:
            raise ValueError(f"Graphical abstract filename differs for {page['id']}")
        image = folder / filename
        if image.is_symlink() or hashlib.sha256(image.read_bytes()).hexdigest() != page["sha256"]:
            raise ValueError(f"Graphical abstract image differs for {page['id']}")
        if not page["inputs"] or not all(isinstance(page[k], str) and page[k].strip()
                                         for k in ("title", "caption", "alt")):
            raise ValueError("Graphical abstracts require evidence, a heading, caption and alternative")
        _verify_sources(root, page["inputs"])
        templates = catalog[page["id"].removeprefix("ga-")]
        variables = page["text_variables"]
        used = {key for text in templates.values() for key in TOKEN.findall(text)}
        if (catalog_path not in page["inputs"] or templates != page["templates"] or set(variables) != used or
                any(page[k] != substitute(text, variables, page["id"]) for k, text in templates.items())):
            raise ValueError(f"Graphical abstract text differs from its bindings: {page['id']}")
        results.append(GraphicalAbstract(page["id"], image, page["title"], page["caption"], page["alt"], page["sha256"], variables))
    return results


def write_tex(root, template):
    # Use the same graphic path, text escaping and alt encoding as the pinned
    # renderer uses for the cover. Compile each panel before its contents page.
    sys.path.insert(0, str(template))
    from infrastructure.rendering._pdf_title_page_images import _image_block
    from infrastructure.rendering._pdf_title_page_latex import _latex_text

    # The article titlepage resets the counter to one after the cover ships.
    # Number the opening graphical page as its physical folio in text and the TOC.
    blocks = [r"\setcounter{page}{2}"]
    for page in graphical_pages(root):
        image = _image_block(page.path, root / "docs/manuscript/config.yaml",
                             width=r"0.98\linewidth", height=r"0.80\textheight", alt=page.alt)
        blocks.extend((
            r"\begingroup", r"\thispagestyle{plain}",
            r"\pdfbookmark[1]{" + _latex_text(page.title) + "}{" + page.id + "}",
            r"\noindent{\small\sffamily Graphical abstract\par}\vspace{0.35em}",
            r"\noindent{\LARGE\sffamily\bfseries " + _latex_text(page.title) + r"\par}\vspace{0.65em}",
            r"{\centering " + image + r"\par}\vspace{0.8em}",
            r"\noindent " + _latex_text(page.caption) + r"\par",
            r"\endgroup\clearpage",
        ))
    target = root / "output/data/semweft-graphical-abstracts.tex"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(blocks) + "\n", encoding="utf-8")


def html_graphical_pages(page, destination, pages):
    from lxml import etree

    navigation, = page.xpath('//nav[@data-edition-navigation]')
    group = etree.Element("section", {"aria-label": "Graphical abstracts", "data-graphical-abstracts": ""})
    navigation.addnext(group)
    directory = destination / "assets/graphical"
    directory.mkdir(exist_ok=True)
    for record in pages:
        target = directory / record.path.name
        if not target.exists():
            shutil.copyfile(record.path, target)
        src = target.relative_to(destination).as_posix()
        item = etree.SubElement(group, "section", id=record.id,
                                attrib={"aria-labelledby": record.id + "-title"})
        etree.SubElement(item, "h2", id=record.id + "-title").text = record.title
        figure = etree.SubElement(item, "figure")
        link = etree.SubElement(figure, "a", href=src,
                                attrib={"aria-label": "Open full-size graphical abstract: " + record.title})
        etree.SubElement(link, "img", src=src, alt=record.alt, loading="lazy",
                         style="display:block;width:100%;height:auto")
        etree.SubElement(figure, "figcaption").text = record.caption
    # Give keyboard users a short route to the written text before the large images.
    jump = etree.SubElement(navigation, "a", href="#abstract")
    jump.text = "Written abstract"
    contents = navigation.find("details/ol")
    if contents is not None:
        for index, record in enumerate(pages):
            entry = etree.Element("li")
            etree.SubElement(entry, "a", href="#" + record.id).text = record.title
            contents.insert(index, entry)


def word_graphical_pages(doc, first_heading, pages):
    from lxml import etree
    from edition_cover import W, word_picture

    for record in pages:
        heading = etree.Element(W+"p")
        props = etree.SubElement(heading, W+"pPr")
        etree.SubElement(props, W+"pStyle", {W+"val": WORD_STYLE})
        etree.SubElement(props, W+"keepNext")
        etree.SubElement(props, W+"pageBreakBefore")
        etree.SubElement(props, W+"spacing", {W+"before": "0", W+"after": "100"})
        etree.SubElement(etree.SubElement(heading, W+"r"), W+"t").text = record.title
        first_heading.addprevious(heading)
        picture = word_picture(doc, record.path, record.rid, record.title, record.alt)
        style = picture.find(W+"pPr")
        style.insert(0, etree.Element(W+"keepNext"))
        style.find(W+"spacing").set(W+"before", "0")
        first_heading.addprevious(picture)
        caption = etree.Element(W+"p")
        props = etree.SubElement(caption, W+"pPr")
        etree.SubElement(props, W+"keepLines")
        etree.SubElement(props, W+"spacing", {W+"before": "50", W+"after": "0"})
        etree.SubElement(etree.SubElement(caption, W+"r"), W+"t").text = record.caption
        first_heading.addprevious(caption)


def word_heading_style(styles):
    from lxml import etree
    from edition_cover import W

    if styles.find(f"{W}style[@{W}styleId='{WORD_STYLE}']") is not None:
        raise ValueError("Graphical abstract style already exists")
    style = etree.SubElement(styles, W+"style", {W+"type":"paragraph", W+"customStyle":"1", W+"styleId":WORD_STYLE})
    etree.SubElement(style, W+"name", {W+"val": "Graphical Abstract Title"})
    etree.SubElement(style, W+"basedOn", {W+"val":"Title"})
    etree.SubElement(style, W+"next", {W+"val":"Normal"})
    ppr = etree.SubElement(style, W+"pPr")
    etree.SubElement(ppr, W+"jc", {W+"val":"left"})
    etree.SubElement(ppr, W+"outlineLvl", {W+"val":"0"})
    rpr = etree.SubElement(style, W+"rPr")
    etree.SubElement(rpr, W+"b")
    etree.SubElement(rpr, W+"sz", {W+"val":"36"})
    etree.SubElement(rpr, W+"szCs", {W+"val":"36"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    write_tex(Path(__file__).resolve().parents[1], parser.parse_args().template.resolve())
