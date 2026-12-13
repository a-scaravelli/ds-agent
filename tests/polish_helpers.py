"""Helpers of the visual polish tests (ticket 32): reading tokens.css and app.css, colour maths, rendered pages.
Offline, files only. The tests that use them live in ``test_cockpit_polish_style.py``."""

import colorsys
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "src" / "kaggle_agent" / "web"
STATIC = WEB / "static"
TEMPLATES = WEB / "templates"
FONTS = STATIC / "vendor" / "fonts"
ICONS = STATIC / "vendor" / "icons"
TOKENS = (STATIC / "css" / "tokens.css").read_text(encoding="utf-8")
APP_CSS = (STATIC / "css" / "app.css").read_text(encoding="utf-8")
PRINT_CSS = (STATIC / "css" / "print.css").read_text(encoding="utf-8")
VENDORED = (STATIC / "VENDORED.md").read_text(encoding="utf-8")
OWN_CSS = [STATIC / "css" / "tokens.css", STATIC / "css" / "app.css", STATIC / "css" / "print.css"]
OWN_JS = sorted(p for p in (STATIC / "js").glob("*.js"))
DARK_START = TOKENS.index(':root[data-theme="dark"]')
LIGHT_BLOCK, DARK_BLOCK = TOKENS[:DARK_START], TOKENS[DARK_START:]

FONT_FILES = {"Inter": FONTS / "Inter-Variable.woff2", "Newsreader": FONTS / "Newsreader-Variable.woff2"}
FONT_LICENCES = {"Inter": FONTS / "OFL-Inter.txt", "Newsreader": FONTS / "OFL-Newsreader.txt"}
NOT_VENDORED = "NOT VENDORED: download failed in the developer environment"
FONT_SOURCES = {"Inter": "https://github.com/rsms/inter", "Newsreader": "https://github.com/productiontype/Newsreader"}


def strip_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def rules(css: str) -> list:
    """``(selector, body)`` of every rule, also the ones inside an ``@media`` block (flattened)."""
    return [(m.group(1).strip(), m.group(2)) for m in re.finditer(r"([^{}]+)\{([^{}]*)\}", strip_comments(css))]


APP_RULES = rules(APP_CSS)


def rule_bodies(selector: str, css_rules: list | None = None) -> list:
    return [body for sel, body in (css_rules if css_rules is not None else APP_RULES) if sel == selector]


def declarations(body: str) -> list:
    """``(property, value)`` pairs of a rule body."""
    return [(k.strip(), v.strip()) for k, _, v in (d.partition(":") for d in body.split(";")) if k.strip() and v.strip()]


def media_block(css: str, header: str) -> str:
    """The text between the braces of the first block that starts with ``header``."""
    text = strip_comments(css)
    start = text.index(header)
    depth, i = 0, text.index("{", start)
    begin = i + 1
    while True:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[begin:i]
        i += 1


def token_map(block: str) -> dict:
    return dict(re.findall(r"(--[\w-]+):\s*([^;]+);", strip_comments(block)))


def colours() -> tuple:
    """Light and dark colour tokens as ``#rrggbb`` (the dark map overrides the light one)."""
    pattern = re.compile(r"(--[\w-]+):\s*(#[0-9a-fA-F]{6})\s*;")
    light = dict(pattern.findall(LIGHT_BLOCK))
    dark = {**light, **dict(pattern.findall(DARK_BLOCK))}
    return light, dark


def _luminance(colour: str) -> float:
    channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(foreground: str, background: str) -> float:
    a, b = sorted((_luminance(foreground), _luminance(background)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def hls(colour: str) -> tuple:
    """``(hue in degrees, lightness, saturation)`` of a ``#rrggbb`` colour."""
    r, g, b = (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h, lightness, s = colorsys.rgb_to_hls(r, g, b)
    return h * 360, lightness, s


def fonts_vendored() -> bool:
    return all(path.is_file() for path in FONT_FILES.values())


def px(value: str) -> float:
    """A length in px or rem as pixels (16px per rem)."""
    number = float(re.match(r"-?[\d.]+", value).group(0))
    return number * 16 if value.strip().endswith("rem") else number


def spacing_scale() -> dict:
    return {k: v for k, v in token_map(LIGHT_BLOCK).items() if k.startswith("--space-")}


VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


def visible_html(html: str) -> str:
    """The page without the elements that carry the ``hidden`` attribute or ``aria-hidden="true"`` (and their content)."""
    from html.parser import HTMLParser

    out: list = []

    class Strip(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.stack: list = []  # one flag per open element: is it hidden

        def handle_starttag(self, tag, attrs):
            a = dict(attrs)
            hidden = "hidden" in a or a.get("aria-hidden") == "true"
            if tag not in VOID:
                self.stack.append(hidden)
            if not any(self.stack) and not hidden:
                out.append(self.get_starttag_text())

        def handle_startendtag(self, tag, attrs):
            if not any(self.stack):
                out.append(self.get_starttag_text())

        def handle_endtag(self, tag):
            if tag in VOID:
                return
            was_hidden = any(self.stack)
            if self.stack:
                self.stack.pop()
            if not was_hidden:
                out.append(f"</{tag}>")

        def handle_data(self, data):
            if not any(self.stack):
                out.append(data)

        def handle_entityref(self, name):
            if not any(self.stack):
                out.append(f"&{name};")

        def handle_charref(self, name):
            if not any(self.stack):
                out.append(f"&#{name};")

    parser = Strip()
    parser.feed(html)
    return "".join(out)


def chart_facts(html: str) -> list:
    """What a reader gets from every chart of a page: kind, text alternative, caption and the cells of its table."""
    out = []
    for kind, body in re.findall(r'<figure class="[^"]*" data-chart="(\w+)">(.*?)</figure>', html, flags=re.S):
        label = re.search(r'aria-label="([^"]*)"', body)
        caption = re.search(r"<figcaption[^>]*>(.*?)</figcaption>", body, flags=re.S)
        cells = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip()
                 for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", body, flags=re.S)]
        out.append({"kind": kind, "label": label.group(1) if label else None,
                    "caption": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", caption.group(1))).strip() if caption else None,
                    "cells": cells})
    return out


CHART_PAGES = ("/overview", "/cycles/alpha-1/models", "/cycles/alpha-1/models/lightgbm", "/cycles/alpha-1/features")
