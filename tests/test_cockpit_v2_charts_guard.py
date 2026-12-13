"""Ticket 31, cases 39 to 41: the flat-bar chart token, tokens only, a text alternative and no colour-only signal."""

import re
from pathlib import Path

import pytest
from cockpit_v2_helpers import ALPHA, one_project
from test_cockpit_design import colour_violations

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "src" / "kaggle_agent" / "web"
STATIC, TEMPLATES = WEB / "static", WEB / "templates"
TOKENS = (STATIC / "css" / "tokens.css").read_text(encoding="utf-8")
APP_CSS = (STATIC / "css" / "app.css").read_text(encoding="utf-8")
RULES = [(m.group(1).strip(), m.group(2)) for m in re.finditer(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", APP_CSS, flags=re.S))]
CHART_CLASSES = (".chart-col", ".chart-bar", ".effect-bar", ".compare-bar")


def _dark():
    return TOKENS[TOKENS.index(':root[data-theme="dark"]'):]


def chart_radius_violations(css: str) -> list:
    """Selectors of a chart bar whose radius is not the chart token (or that use the pill token)."""
    bad = []
    for selector, body in [(m.group(1).strip(), m.group(2)) for m in re.finditer(r"([^{}]+)\{([^{}]*)\}", css)]:
        if any(c in selector for c in CHART_CLASSES) and "radius" in body:
            if "var(--chart-bar-radius)" not in body or "radius-pill" in body:
                bad.append(selector)
    return bad


# 39
def test_chart_bars_are_flat_through_one_token_in_both_themes():
    for block in (TOKENS[:TOKENS.index(':root[data-theme="dark"]')], _dark()):
        for value in re.findall(r"--chart-bar-radius:\s*([\d.]+)px", block):
            assert float(value) <= 2
    assert re.search(r"--chart-bar-radius:\s*2px", TOKENS)
    assert chart_radius_violations(APP_CSS) == []
    for cls in CHART_CLASSES:
        assert any(cls in sel and "var(--chart-bar-radius)" in body for sel, body in RULES), cls
    assert any(".heat-matrix td" in sel and "var(--chart-bar-radius)" in body for sel, body in RULES)
    for sel, body in RULES:
        if any(c in sel for c in CHART_CLASSES):
            assert "radius-pill" not in body and "50%" not in body, sel
    # the rest of the interface keeps its rounded corners
    assert any(sel == ".panel" and "var(--radius" in body for sel, body in RULES)
    assert any(sel == ".badge::before" and "radius" in body for sel, body in RULES)  # ticket 32: the dot is the round part
    # a synthetic violation makes the guard fail
    for bad in (".chart-col { border-radius: var(--radius-pill); }", ".effect-bar { border-radius: 999px; }",
                ".chart-bar { rx: 4px; border-radius: 4px; }"):
        assert chart_radius_violations(bad) == [".chart-col"] or chart_radius_violations(bad)


def test_every_chart_macro_is_a_figure_with_data_chart_and_no_pill_class():
    source = (TEMPLATES / "charts.html").read_text(encoding="utf-8")
    macros = re.findall(r"{% macro (\w+)\(.*?{% endmacro %}", source, flags=re.S)
    assert len(macros) >= 5
    for body in re.findall(r"{% macro \w+\(.*?{% endmacro %}", source, flags=re.S):
        assert re.search(r'<figure class="[^"]*" data-chart="\w+">', body)
        assert "pill" not in body and 'rx="' not in body and "border-radius" not in body


# 40
def test_no_colour_and_no_inline_style_in_any_stylesheet_template_macro_or_script():
    files = [*sorted(TEMPLATES.glob("*.html")), STATIC / "css" / "app.css", *sorted((STATIC / "js").glob("*.js"))]
    assert (STATIC / "js" / "flow.js") in files
    for path in files:
        assert colour_violations(path) == [], path.name
    for path in TEMPLATES.glob("*.html"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"<[a-z][^>]*\sstyle=", text), path.name
        assert not re.search(r"""<[a-z][^>]*\s(?:fill|stroke)=["'](?!none|currentColor)""", text), path.name
    # every new token exists in both themes
    light, dark = TOKENS[:TOKENS.index(':root[data-theme="dark"]')], _dark()
    for name in re.findall(r"(--(?:heat|flow)-[\w-]+):", light):
        assert f"{name}:" in dark, name


# 41
@pytest.fixture()
def pages(tmp_path):
    folder, r = one_project(tmp_path, "AWAITING_PLAN_APPROVAL", attempts=ALPHA + (("a5", 2, 0.7, None),),
                            features={"a-base": ["x1"], "a1": ["x1", "x2"], "a2": ["x1", "x3"], "a3": ["x1", "x2"], "a5": ["x1"]})
    return r


def test_every_chart_has_a_caption_and_a_text_alternative(pages):
    for path in ("/overview", "/cycles/alpha-1/models", "/cycles/alpha-1/models/lightgbm", "/cycles/alpha-1/features"):
        html = pages.text("/p/proj" + path)
        figures = re.findall(r'<figure class="[^"]*" data-chart="(\w+)">(.*?)</figure>', html, flags=re.S)
        assert figures, path
        for kind, body in figures:
            assert "<figcaption" in body, (path, kind)
            if "No scored attempt" in body:
                continue
            if kind == "compare":  # a small bar inside a table row: its caption says the numbers in words
                assert re.search(r"\d", body.split("<figcaption")[1]), path
            else:
                assert "<table" in body, (path, kind)


def test_state_and_best_are_never_colour_only(pages):
    html = pages.text("/p/proj/overview")
    assert re.search(r'<span class="best-mark">&#9733; </span>', html)
    assert 'class="chart-failed-mark"' in html and "attempt that failed" in html
    flow = pages.text("/p/proj/live")
    steps = re.findall(r'<li class="flow-step[^"]*"[^>]*>(.*?)</li>', flow, flags=re.S)
    assert len(steps) == 8
    for body in steps:
        assert re.search(r'class="flow-icon"[^>]*>[^<\s]', body) and re.search(r'class="flow-label">[^<]+<', body)
        assert re.search(r'class="flow-words">[^<]+<', body)
    header = pages.text("/p/proj/overview")
    assert re.search(r'<span class="badge status-\w+" id="project-status">[A-Za-z ]+<', header)
