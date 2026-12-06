"""Independently verify injected scalar values and the contents of every supplemental table."""
from __future__ import annotations

from collections import defaultdict
from io import BytesIO
import re
import subprocess
import unicodedata
from zipfile import ZipFile


SCALAR = re.compile(r"[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:%|‰)?")
WORD_NS = {"w":"http://schemas.openxmlformats.org/wordprocessingml/2006/main",
           "m":"http://schemas.openxmlformats.org/officeDocument/2006/math"}


def scalar_fields(catalog):
    """Bind scalar checks to each actual cited manuscript chapter, including headings."""
    by_page = defaultdict(dict)
    for key, row in catalog["values"].items():
        if SCALAR.fullmatch(row["value"]):
            for site in row["occurrences"]:
                if re.fullmatch(r"docs/manuscript/\d[^/]*\.md",site["path"]):
                    by_page[site["path"]][key] = row["value"]
    return dict(by_page)


def plain(text):
    return unicodedata.normalize("NFKC",text).replace("\u00ad","").replace("−","-").replace("–","-")


def other_fields(catalog):
    """Separate visible phrases and link destinations from generated table bodies."""
    by_page, urls = defaultdict(dict), defaultdict(dict)
    for key, row in catalog["values"].items():
        value = row["value"]
        if SCALAR.fullmatch(value) or value.lstrip().startswith("|"):
            continue
        for site in row["occurrences"]:
            path = site["path"]
            if re.fullmatch(r"docs/manuscript/\d[^/]*\.md", path):
                target = urls if value.startswith(("https://", "http://", "mailto:")) else by_page
                target[path][key] = value
    return dict(by_page), dict(urls)


def verify_phrases(text, values, location):
    # Keep signs and punctuation. Word and TeX wrap lines and may change quote
    # glyphs. A printed hyphen at line end can be discretionary or lexical.
    def signature(value):
        glyphs = str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'"})
        return "".join(plain(value).translate(glyphs).split())

    versions = [signature(text), signature(re.sub(r"(?<=[A-Za-z])-[ \t]*\n\s*(?=[a-z])", "", text))]
    for key, value in values.items():
        inline = value.replace("*", "").replace("`", "").replace(r"\times", "×")
        inline = re.sub(r"\^\{([^{}]+)\}", r"\1", inline)
        if not any(signature(inline) in version for version in versions):
            raise ValueError(f"{location} lacks the bound text or compound measurement {key}: {value}")


def verify_urls(targets, values, location):
    for key, url in values.items():
        if url not in targets:
            raise ValueError(f"{location} lacks the bound destination {key}: {url}")


def visible_html(page):
    # MathML includes a second, invisible TeX annotation. Its adjacent text
    # duplicates a number and would make two identical decimals read as one.
    from copy import deepcopy
    body = deepcopy(page.xpath("//body")[0])
    for hidden in body.xpath(".//annotation | .//script | .//style"):
        hidden.drop_tree()
    return body.text_content()


def verify_scalars(text, values, location):
    text = plain(text)
    # PDF and Office can insert a space between a mathematical sign and
    # its number. Grouping and percentage spacing are also typographical.
    text = re.sub(r"(?<=[+\-])\s+(?=\d)|(?<=\d)\s+(?=%)|(?<=\d,)\s+(?=\d{3})","",text)
    for key,value in values.items():
        if not re.search(r"(?<![\d.+-])"+re.escape(plain(value))+r"(?!\d|\.\d)",text):
            raise ValueError(f"{location} lacks the evidence-derived scalar {key} ({value})")


def text_cells(table, word=False):
    def clean(s):return " ".join(unicodedata.normalize("NFKC",s).replace("\u00ad","").split())
    if word:
        return [[clean("".join(c.xpath(".//w:t/text() | .//m:t/text()",namespaces=WORD_NS)))
                 for c in row.xpath("./w:tc",namespaces=WORD_NS)]
                for row in table.xpath("./w:tr",namespaces=WORD_NS)]
    return [[clean(c.text_content()) for c in row.xpath("./th|./td")]
            for row in table.xpath("./thead/tr|./tbody/tr|./tfoot/tr")]


def word_tables(data):
    from lxml import etree
    with ZipFile(data) as archive:
        doc = etree.fromstring(archive.read("word/document.xml"))
    return [text_cells(t,word=True) for t in doc.xpath("//w:body/w:tbl",namespaces=WORD_NS)]


def verify_table_cells(_root, editions, contract):
    from lxml import html
    from paper_bindings import expanded
    pages = {p:expanded(p.read_text(),contract["catalog"]) for p in contract["paths"] if p.name.startswith("9")}
    sources = {p:s for p,s in pages.items() if re.search(r"\{#tbl:[\w-]+\}",s)}
    source = "\n\n".join(sources.values()).encode()
    equations = {label: number for number, label in enumerate(contract["eqs"], 1)}
    caption_source = re.sub(rb"\[@(eq:[\w-]+)\]", lambda m: f"eq. {equations[m[1].decode()]}".encode(), source)
    def convert(fmt):
        return subprocess.check_output(["pandoc","-f","markdown","-t",fmt,"--math-method=mathml"],input=caption_source,timeout=60)
    labels = contract["tables"]
    expected_tables = html.fromstring(convert("html5").decode("utf-8")).xpath("//table")
    expected_html = [text_cells(t) for t in expected_tables]
    captions = {}
    for number, (label, table) in enumerate(zip(labels, expected_tables, strict=True), 1):
        caption = table.find("caption")
        if caption is None:
            raise ValueError(f"Converted table {label} is missing its caption")
        captions[label] = f"Table {number}: {caption.text_content()}"

    def caption_key(text):
        quotes = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
        return " ".join(plain(text).translate(quotes).split())

    def check_captions(tables, location):
        for table in tables:
            label = table.get("id")
            caption = table.find("caption")
            if caption is None:
                raise ValueError(f"{location}: missing caption for {label}")
            if caption_key(caption.text_content()) != caption_key(captions[label]):
                raise ValueError(f"{location}: incomplete or inaccurate caption for {label}")

    complete = html.parse(str(editions/"html/index.html")).xpath('//table[starts-with(@id,"tbl:")]')
    if [t.get("id") for t in complete] != labels or [text_cells(t) for t in complete] != expected_html:
        raise ValueError("Combined HTML supplemental tables differ from independently converted bound sources")
    check_captions(complete, "Combined HTML")
    by_label = dict(zip(labels, expected_html, strict=True))
    for p,s in sources.items():
        expected = re.findall(r"\{#(tbl:[\w-]+)\}",s)
        observed = html.parse(str(editions/"html"/f"manuscript__{p.stem}.html")).xpath("//table")
        if [t.get("id") for t in observed] != expected or any(text_cells(t)!=by_label[t.get("id")] for t in observed):
            raise ValueError(f"Split HTML supplemental tables differ for {p.name}")
        check_captions(observed, p.name)
    if word_tables(BytesIO(convert("docx"))) != word_tables(editions/"SEMWEFT.docx"):
        raise ValueError("Word supplemental tables differ from independently converted bound sources")
    from lxml import etree
    with ZipFile(editions/"SEMWEFT.docx") as archive:
        doc = etree.fromstring(archive.read("word/document.xml"))
    word_captions = doc.xpath('//w:p[w:pPr/w:pStyle[@w:val="TableCaption"]]', namespaces=WORD_NS)
    for (label, expected), observed in zip(captions.items(), word_captions, strict=True):
        actual = "".join(observed.xpath(".//w:t/text() | .//m:t/text()", namespaces=WORD_NS))
        if caption_key(actual) != caption_key(expected):
            raise ValueError(f"Word: incomplete or inaccurate caption for {label}")
    pdf = subprocess.check_output(["pdftotext", "-layout", editions/"SEMWEFT.pdf", "-"], text=True, timeout=60)
    print_captions = re.split(r"(?m)^(?=[ \t]*Table \d+[ \t]*:)", pdf.replace("\f", "\n"))[1:]
    for (label, expected), observed in zip(captions.items(), print_captions, strict=True):
        # PDF extraction keeps an optional line-breaking hyphen at the right margin.
        joined = re.sub(r"(?<=[A-Za-z])-[ \t]*\n\s*(?=[a-z])", "", observed)
        retained = re.sub(r"(?<=[A-Za-z])-[ \t]*\n\s*(?=[a-z])", "-", observed)
        if not any(caption_key(text).startswith(caption_key(expected)) for text in (joined, retained)):
            raise ValueError(f"PDF: incomplete or inaccurate caption for {label}")
    return sum(len(row) for t in expected_html for row in t)
