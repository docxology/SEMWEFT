"""One print and web link palette for the manuscript and its offline atlas."""
import re

import yaml


def palette(root):
    settings = yaml.safe_load((root / "docs/manuscript/config.yaml").read_text())["metadata"]["hypertext"]
    colors = (settings["on_light"], settings["on_dark"])
    if any(not isinstance(color, str) or not re.fullmatch(r"#[A-Fa-f0-9]{6}", color) for color in colors):
        raise ValueError("Hypertext colors must be six-digit RGB hex colors")
    return tuple(color.upper() for color in colors)


def write_latex_palette(root):
    directory = root / "output/data"
    directory.mkdir(parents=True, exist_ok=True)
    color = palette(root)[0][1:]
    (directory / "semweft-hypertext.tex").write_text(f"\\definecolor{{SemweftLink}}{{HTML}}{{{color}}}\n")


def link_css(root, *, manuscript=False):
    light, dark = palette(root)
    css = (
        f":root{{--semweft-link:{light};--semweft-link-on-dark:{dark}}}\n"
        "body a[href]:any-link{color:var(--semweft-link);text-decoration-line:underline;"
        "text-decoration-thickness:.075em;text-underline-offset:.17em}\n"
        "body a[href]:hover{ text-decoration-thickness:.14em }\n"
        "body a[href]:focus-visible{outline:2px solid currentColor;outline-offset:3px}\n"
        ".dark-link-surface,body a.skip-link:any-link{--semweft-link:var(--semweft-link-on-dark)}\n"
    )
    if manuscript:
        # The native HTML theme has an ID-scoped TOC link color.
        css += "#TOC a[href]:any-link{color:var(--semweft-link)}\n"
        # The template has a light paper surface with a few dark-mode components.
        # Set its text surfaces together so links and prose remain legible in either theme.
        css += (
            "@media screen and (prefers-color-scheme:dark){"
            ":root{--semweft-link:var(--semweft-link-on-dark)}"
            "html,body,main,#TOC,.toc{color:var(--web-text);background-color:var(--web-bg)}"
            "h1,h2,h3,h4,h5,h6{color:var(--web-text)}"
            "th,td,tr:nth-child(even),blockquote,:not(pre)>code{color:var(--web-text);"
            "background-color:var(--web-surface)}}\n"
        )
    return css
