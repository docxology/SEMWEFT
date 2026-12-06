"""Bind both link states in the delivered native Word theme and offline reader styles."""
from pathlib import Path
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from atlas_pages import atlas_pages
from hypertext import link_css, palette


def test_offline_pages_use_the_manuscript_palette():
    snippets = {False: link_css(ROOT), True: link_css(ROOT, manuscript=True)}
    for page in (ROOT / "editions/html").glob("*.html"):
        assert snippets[True] in page.read_text()
    for entry in atlas_pages(ROOT):
        for folder in ("atlas", "editions/html/atlas"):
            assert snippets[False] in (ROOT / folder / entry["file"]).read_text()


def test_both_word_theme_slots_and_character_styles_use_print_rgb():
    color = palette(ROOT)[0][1:]
    drawing = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    word = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with ZipFile(ROOT / "editions/SEMWEFT.docx") as archive:
        styles = ElementTree.fromstring(archive.read("word/styles.xml"))
        theme = ElementTree.fromstring(archive.read("word/theme/theme1.xml"))
    for name in ("Hyperlink", "FollowedHyperlink"):
        style = styles.find(f"{word}style[@{word}styleId='{name}']/{word}rPr")
        assert style.find(word + "color").attrib == {word + "val": color}
        assert style.find(word + "u").get(word + "val") == "single"
    for slot in ("hlink", "folHlink"):
        assert theme.find(f".//{drawing}clrScheme/{drawing}{slot}/{drawing}srgbClr").get("val") == color


def test_non_rgb_values_cannot_enter_css_or_tex(tmp_path):
    conf = tmp_path / "docs/manuscript/config.yaml"
    conf.parent.mkdir(parents=True)
    conf.write_text("metadata: {hypertext: {on_light: 'red;other-rule', on_dark: '#FFFFFF'}}")
    with pytest.raises(ValueError, match="six-digit RGB"):
        palette(tmp_path)
