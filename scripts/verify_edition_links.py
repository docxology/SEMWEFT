"""Verify real link destinations, glyph colors, and Word's two hyperlink states."""
from collections import Counter
from hashlib import sha1
import subprocess
from urllib.parse import unquote
from zipfile import ZipFile

from lxml import etree, html
from pypdf import PdfReader

from hypertext import palette

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def assert_links(condition, message):
    if not condition:
        raise ValueError(message)


def word_report(path, expected, color):
    with ZipFile(path) as archive:
        doc = etree.fromstring(archive.read("word/document.xml"))
        styles = etree.fromstring(archive.read("word/styles.xml"))
        theme = etree.fromstring(archive.read("word/theme/theme1.xml"))
        rels = etree.fromstring(archive.read("word/_rels/document.xml.rels"))
    for name in ("Hyperlink", "FollowedHyperlink"):
        style = styles.find(f"{W}style[@{W}styleId='{name}']/{W}rPr")
        color_node = style.find(W+"color") if style is not None else None
        assert_links(color_node is not None and color_node.get(W+"val") == color, f"Word {name} color")
        underline_node = style.find(W+"u") if style is not None else None
        assert_links(underline_node is not None and underline_node.get(W+"val")=="single", f"Word {name} underline")
    for slot in ("hlink", "folHlink"):
        assert_links(theme.find(f".//{A}clrScheme/{A}{slot}/{A}srgbClr").get("val")==color, f"Word {slot} color")
    targets = {r.get("Id") for r in rels if r.get("Type","").endswith("/hyperlink") and r.get("TargetMode")=="External"}
    bookmarks = {b.get(W+"name") for b in doc.iter(W+"bookmarkStart")}
    anchors = Counter()
    external = 0
    for link in doc.iter(W+"hyperlink"):
        for run in link.iter(W+"r"):
            if run.find(W+"t") is None:
                continue
            rs = run.find(f"{W}rPr/{W}rStyle")
            assert_links(rs is not None and rs.get(W+"val")=="Hyperlink", "Unstyled Word link")
        anchor = link.get(W+"anchor")
        if anchor:
            assert_links(anchor in bookmarks, f"Unresolved Word bookmark {anchor}")
            anchors[anchor] += 1
        else:
            assert_links(link.get(R+"id") in targets, "Missing external Word relationship")
            external += 1
    # The pinned Pandoc writer converts punctuation-bearing author IDs into
    # a leading underscore followed by the final 39 hex digits of their SHA-1.
    for target, count in expected.items():
        key = "_" + sha1(target.encode()).hexdigest()[1:]
        native = next((id_ for id_ in (key, target, "_"+target) if id_ in anchors), None)
        assert_links(native is not None, f"Missing Word cross-reference anchor for {target}")
        assert_links(anchors[native] == count, f"Word cross-reference frequency differs for {target}")
    return {"internal":sum(anchors.values()),"external":external,"matched_reference_targets":len(expected)}


def pdf_report(path, color):
    reader = PdfReader(path)
    actions = Counter()
    destinations = reader.named_destinations
    for page in reader.pages:
        for ref in page.get("/Annots", ()):
            annotation = ref.get_object()
            if annotation.get("/Subtype") != "/Link":
                continue
            action = annotation.get("/A",{})
            kind = action.get("/S")
            if kind == "/GoTo":
                assert_links(action["/D"] in destinations, "Missing named PDF destination")
            elif kind == "/URI":
                assert_links(action.get("/URI"), "Empty external PDF link")
            else:
                raise ValueError(f"Unknown PDF link action {kind}")
            actions[str(kind)] += 1
    xml = subprocess.check_output(["pdftohtml","-q","-xml","-i","-stdout",path],timeout=120)
    tree = etree.fromstring(xml, parser=etree.XMLParser(resolve_entities=False, no_network=True))
    fonts = {f.get("id"):f.get("color","").upper() for f in tree.iter("fontspec")}
    found = Counter()
    red = "#" + color
    for text in tree.xpath("//text[.//a]"):
        for a in text.xpath(".//a[@href]"):
            # Poppler can include the adjacent black opening bracket or comma in a
            # link hit box. Check every span carrying actual letters or numerals.
            label = "".join(a.itertext())
            if not any(character.isalnum() for character in label):
                continue
            font = text.get("font")
            assert_links(font in fonts, f"Unknown PDF font id {font} for link label {label}")
            assert_links(fonts[font] == red, f"Unexpected PDF link color for {label}")
            kind = "external" if a.get("href").startswith(("https:", "http:", "mailto:")) else "internal"
            found[kind] += 1
    assert_links(found["external"] and found["internal"], "Expected actual red glyphs on internal and external PDF links")
    return {"annotations":dict(actions),"colored_link_spans":dict(found)}


def verify_links(root, editions):
    red, _ = palette(root)
    page = html.parse(str(editions/"html/index.html"))
    refs = Counter(unquote(a.get("href")[1:]) for a in page.xpath('//main//a[starts-with(@href,"#")]'))
    assert_links(refs and any(k.startswith("ref-") for k in refs), "Missing manuscript citation links")
    return {"print_rgb":red, "word":word_report(editions/"SEMWEFT.docx",refs,red[1:]),
            "pdf":pdf_report(editions/"SEMWEFT.pdf", red[1:])}
