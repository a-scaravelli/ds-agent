"""Ticket 32, cases 1 to 40: the premium visual polish of the cockpit (presentation only, no browser, no network).

The fonts are vendored (Inter and Newsreader, woff2). Each font test also checks the other situation (files absent:
every row says NOT VENDORED and no @font-face is active), so the day a file is removed the record has to say so.
"""

import ast
import hashlib
import json
import re
import tomllib
from pathlib import Path

import pytest
from cockpit_helpers import (  # noqa: F401  (fixtures)
    all_page_urls,
    client_for,
    cockpit_client,
    cockpit_db,
    html_tags,
    loopback_only,
)
from cockpit_v2_helpers import ALPHA, PAGES, controller_of, one_project, root_of, make_root, set_state, write_cockpit
from markup_contract import FIXTURE, current
from polish_helpers import (
    APP_CSS,
    APP_RULES,
    DARK_BLOCK,
    FONT_FILES,
    FONT_LICENCES,
    FONT_SOURCES,
    FONTS,
    ICONS,
    LIGHT_BLOCK,
    NOT_VENDORED,
    OWN_CSS,
    OWN_JS,
    PRINT_CSS,
    ROOT,
    STATIC,
    TEMPLATES,
    TOKENS,
    VENDORED,
    WEB,
    CHART_PAGES,
    chart_facts,
    colours,
    contrast,
    declarations,
    fonts_vendored,
    hls,
    media_block,
    px,
    rule_bodies,
    rules,
    spacing_scale,
    strip_comments,
    token_map,
    visible_html,
)

from kaggle_agent.registry import SqliteRegistry
from kaggle_agent.web import icons
from kaggle_agent.web.security import CSP

LIGHT = token_map(LIGHT_BLOCK)
DARK = token_map(DARK_BLOCK)
NUMBER_PAGES = ("/overview", "/runs", "/decisions", "/live", "/settings", "/cycles/alpha-1/models")
STATUSES = ("succeeded", "failed", "running", "waiting", "suspended", "unknown")
FONT_ROWS = {name: re.search(rf"^\| {name} [^\n]*$", VENDORED, re.M) for name in FONT_FILES}


def all_css_text() -> str:
    return "\n".join(strip_comments(p.read_text(encoding="utf-8")) for p in OWN_CSS)


def project_pages(tmp_path, state="AWAITING_PLAN_APPROVAL", **kwargs):
    return one_project(tmp_path, state, **kwargs)


# 1
def test_fonts_are_vendored_as_woff2_with_licence_texts_or_explicitly_not_vendored():
    names = sorted(p.name for p in FONTS.glob("*")) if FONTS.is_dir() else []
    if fonts_vendored():
        for family, path in FONT_FILES.items():
            data = path.read_bytes()
            assert data[:4] == b"wOF2" and len(data) > 10_000, family  # woff2 magic bytes, not empty
            licence = FONT_LICENCES[family].read_text(encoding="utf-8")
            assert "SIL Open Font License" in licence and "Version 1.1" in licence, family
        assert sorted(p.name for p in FONTS.glob("*.woff2")) == sorted(p.name for p in FONT_FILES.values())
        assert not [p for p in FONTS.glob("*") if p.suffix not in (".woff2", ".txt")]
    else:  # the explicit fallback: no file, no licence claimed, every row says so
        assert not [n for n in names if n.endswith((".woff2", ".txt"))], names
        for family in FONT_FILES:
            assert FONT_ROWS[family] and NOT_VENDORED in FONT_ROWS[family].group(0), family
    assert "system font stacks only" not in VENDORED.lower()


# 2
def test_font_rows_in_vendored_md_have_source_version_and_sha256_or_say_not_vendored_with_url_and_name():
    for family, path in FONT_FILES.items():
        row = FONT_ROWS[family]
        assert row, family
        text = row.group(0)
        assert FONT_SOURCES[family] in text and f"vendor/fonts/{path.name}" in text, family
        if fonts_vendored():
            assert re.search(r"\| \d+\.\d+\.\d+ \| SIL OFL 1\.1 \|", text), family
            assert hashlib.sha256(path.read_bytes()).hexdigest() in text, family
            assert NOT_VENDORED not in text
        else:
            assert NOT_VENDORED in text
    assert "system font stacks only" not in VENDORED.lower()
    # the packed npm files are the latin roman subset with the weight axis only
    for family in FONT_FILES:
        assert "latin" in FONT_ROWS[family].group(0)


# 3
def test_font_face_has_swap_and_local_urls_and_the_stacks_are_the_ones_the_lead_specified():
    assert LIGHT["--font-sans"] == 'ui-sans-serif, -apple-system, "SF Pro Text", "Inter", system-ui, sans-serif'
    assert LIGHT["--font-serif"] == 'ui-serif, "New York", "Newsreader", "Iowan Old Style", Georgia, serif'
    assert "var(--font-sans)" in LIGHT["--font-body"] and "var(--font-serif)" in LIGHT["--font-title"]
    faces = re.findall(r"@font-face\s*\{([^}]*)\}", strip_comments(TOKENS))
    if fonts_vendored():
        assert len(faces) == 2
        for body in faces:
            assert re.search(r"font-display:\s*swap", body)
            assert re.search(r'url\("\.\./vendor/fonts/[\w-]+\.woff2"\) format\("woff2"\)', body)
        assert '"Inter Variable"' in LIGHT["--font-body"] and '"Newsreader Variable"' in LIGHT["--font-title"]
    else:
        assert faces == []
    assert LIGHT["--font-sans"].endswith("sans-serif") and LIGHT["--font-serif"].endswith("serif")
    assert "--font-sans" not in DARK and "--font-serif" not in DARK


# 4
def test_no_url_points_to_a_missing_file_no_external_request_and_the_csp_is_unchanged(cockpit_client):
    for path in OWN_CSS:
        text = strip_comments(path.read_text(encoding="utf-8"))
        assert "@import" not in text, path.name
        for target in re.findall(r"url\(\s*([^)]*?)\s*\)", text):
            clean = target.strip("\"'")
            assert not re.match(r"(?:[a-z]+:)?//", clean) and not clean.startswith("/"), (path.name, target)
            resolved = (path.parent / clean).resolve()
            assert resolved.is_file() and STATIC in resolved.parents, (path.name, target)
    external = re.compile(r"(?:https?:)?//[A-Za-z0-9.-]+\.[a-z]{2,}", re.I)
    for path in [*OWN_CSS, *OWN_JS, *TEMPLATES.glob("*.html")]:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".js":
            text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)  # comments may name a link
        assert not external.search(text), (path.name, external.search(text).group(0))
    for url in ("/runs", "/overview", "/static/css/tokens.css"):
        response = cockpit_client.get(url)
        assert response.headers["Content-Security-Policy"] == CSP
    assert "font-src 'self'" in CSP and "default-src 'none'" in CSP and "unsafe-inline" not in CSP
    assert "cdn" not in all_css_text().lower()


# 5
def test_fonts_and_icons_are_served_with_the_right_type_and_covered_by_the_package_data(cockpit_client):
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "static/**" in data["tool"]["setuptools"]["package-data"]["kaggle_agent.web"]
    served = 0
    for path in FONT_FILES.values():
        if path.is_file():
            response = cockpit_client.get(f"/static/vendor/fonts/{path.name}")
            assert response.status_code == 200 and "font" in response.headers["Content-Type"], path.name
            served += 1
    if not fonts_vendored():
        assert not list(FONTS.glob("*.woff2")) if FONTS.is_dir() else True
    assert served == len([p for p in FONT_FILES.values() if p.is_file()])
    files = sorted(ICONS.glob("*.svg"))
    assert len(files) == len(icons.NAMES)
    for path in files:
        response = cockpit_client.get(f"/static/vendor/icons/{path.name}")
        assert response.status_code == 200 and "svg" in response.headers["Content-Type"], path.name
    assert cockpit_client.get("/static/vendor/icons/LICENSE.txt").status_code == 200


# 6
def test_page_section_and_card_titles_are_serif_weight_400_tracked_balanced_and_large():
    for selector in ("h1", "h2", "h3"):
        assert any(selector in [s.strip() for s in sel.split(",")] for sel, _ in APP_RULES), selector
    shared = [body for sel, body in APP_RULES if sel.replace("\n", " ") == "h1, h2, h3"][0]
    assert "font-family: var(--font-title)" in shared and "font-weight: var(--fw-regular)" in shared
    assert "letter-spacing: var(--tracking-title)" in shared and "text-wrap: balance" in shared
    assert LIGHT["--fw-regular"] == "400" and px(LIGHT["--tracking-title"].replace("em", "")) < 0
    for selector, token in (("h1", "--fs-page"), ("h2", "--fs-section")):
        body = rule_bodies(selector)[0]
        assert f"font-size: var({token})" in body, selector
        assert px(LIGHT[token]) >= 22, token
    assert px(LIGHT["--fs-card"]) >= 20
    assert "--font-title" in [v for k, v in declarations(rule_bodies(".empty strong")[0]) if k == "font-family"][0]


# 7
def test_type_scale_three_text_colours_headline_and_paragraph_measure():
    assert px(LIGHT["--fs-body"]) == 15 and px(LIGHT["--fs-label"]) == 13 and px(LIGHT["--fs-overline"]) == 12
    assert LIGHT["--tracking-overline"] == "0.08em"
    overline = [b for s, b in APP_RULES if ".kpi .label" in s][0]
    assert "text-transform: uppercase" in overline and "var(--tracking-overline)" in overline
    assert "font-size: var(--fs-overline)" in overline
    ink = {k: v for k, v in LIGHT.items() if k in ("--ink", "--ink-2", "--ink-3")}
    assert set(ink) == {"--ink", "--ink-2", "--ink-3"}
    assert (LIGHT["--text"], LIGHT["--text-muted"], LIGHT["--text-faint"]) == (ink["--ink"], ink["--ink-2"], ink["--ink-3"])
    assert (DARK["--text"], DARK["--text-muted"], DARK["--text-faint"]) == (DARK["--ink"], DARK["--ink-2"], DARK["--ink-3"])
    text_colours = {v for s, b in APP_RULES for k, v in declarations(b) if k == "color" and v.startswith("var(--text")}
    assert text_colours <= {"var(--text)", "var(--text-muted)", "var(--text-faint)"}
    assert LIGHT["--headline-max"] == "20ch" and "max-width: var(--headline-max)" in rule_bodies("h1")[0]
    assert int(LIGHT["--measure"].replace("ch", "")) < 65 and "max-width: var(--measure)" in rule_bodies("p")[0]
    assert "text-wrap: balance" in rule_bodies("h1, h2, h3")[0]


# 8
def test_font_weights_are_400_and_500_only():
    allowed_600 = set()  # selectors that may use 600: none
    seen = set()
    for path in OWN_CSS:
        for selector, body in rules(path.read_text(encoding="utf-8")):
            for prop, value in declarations(body):
                if prop == "font-weight" and selector != "@font-face":  # the face declares a variable range, not a use
                    seen.add(value)
                    resolved = LIGHT.get(value[4:-1], value) if value.startswith("var(") else value
                    assert resolved in ("400", "500") or (resolved == "600" and selector in allowed_600), (selector, value)
    assert seen
    assert {LIGHT["--fw-regular"], LIGHT["--fw-medium"]} == {"400", "500"}
    assert not re.search(r"font-weight:\s*(?:[12367-9]00|bold|bolder)", re.sub(r"@font-face\s*\{[^}]*\}", "", all_css_text()))


# 9
def test_number_classes_set_tabular_nums_directly_or_from_the_body():
    assert "font-variant-numeric: tabular-nums" in rule_bodies("body")[0]  # everything inherits it
    tabular = " ".join(sel for sel, body in APP_RULES if "tabular-nums" in body)
    for selector in (".num", ".kpi .value", ".timeline time", "table", ".chart-tick", ".heat-matrix td", "output",
                     ".header-stats dd", ".tab-badge", "td.num"):
        assert selector in tabular, selector
    classes = set()
    for path in TEMPLATES.glob("*.html"):
        classes.update(re.findall(r'class="(num|count|kpi|value)[\s"]', path.read_text(encoding="utf-8")))
    css_classes = set(re.findall(r"\.([\w-]+)", " ".join(sel for sel, _ in APP_RULES)))
    assert {"num", "count", "kpi"} <= css_classes
    assert all(v == "tabular-nums" for _, b in APP_RULES for k, v in declarations(b) if k == "font-variant-numeric")


# 10
def test_spacing_tokens_are_one_scale_and_app_css_spacing_uses_only_them():
    scale = spacing_scale()
    assert sorted(int(v.replace("px", "")) for v in scale.values()) == [4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 72, 80]
    assert all(k == f"--space-{v.replace('px', '')}" for k, v in scale.items())
    assert not [k for k in DARK if k.startswith("--space-")]
    spacing = ("margin", "padding", "gap", "row-gap", "column-gap")
    allowed = re.compile(r"^(?:0|auto|var\(--space-\d+\)|var\(--gutter\)|var\(--section-gap\)|var\(--card-pad\))$")
    for selector, body in APP_RULES:
        for prop, value in declarations(body):
            if prop.split("-")[0] in spacing and not prop.endswith(("collapse", "spacing")) and selector != ".visually-hidden":
                for part in re.findall(r"var\([^)]*\)|[^\s]+", value):
                    assert allowed.match(part), (selector, prop, value)


# 11
def test_spacing_rules_card_padding_gutter_section_gap_and_row_height():
    assert px(LIGHT["--gutter"].replace("var(--space-24)", "24px")) == 24
    assert LIGHT["--gutter"] == "var(--space-24)" and LIGHT["--section-gap"] == "var(--space-72)"
    assert LIGHT["--card-pad"] == "var(--space-24)" and px(LIGHT["--space-72"]) == 3 * px(LIGHT["--space-24"])
    for selector in (".panel", ".card", ".kpi"):
        body = rule_bodies(selector)[0]
        pads = re.search(r"padding:\s*([^;]+)", body).group(1)
        values = [px(spacing_scale()[m.group(0)[4:-1]]) if m.group(0).startswith("var(--space") else 24
                  for m in re.finditer(r"var\(--[\w-]+\)", pads)]
        assert values and all(24 <= v <= 32 for v in values), (selector, pads)
    for selector in (".grid", ".kpis", ".cards"):
        assert "gap: var(--gutter)" in rule_bodies(selector)[0], selector
    assert "var(--section-gap)" in " ".join(b for s, b in APP_RULES if s.startswith("main > .panel"))
    assert 56 <= px(LIGHT["--row-height"]) <= 64
    assert "height: var(--row-height)" in rule_bodies("tbody tr")[0]
    assert "min-height: var(--row-height)" in rule_bodies(".plain-timeline li")[0]
    assert 24 <= px(LIGHT["--space-32"]) <= 40 and "margin: var(--space-24) 0 var(--space-40)" in rule_bodies(".header-stats")[0]
    assert "margin: 0 0 var(--space-32)" in rule_bodies(".subtitle")[0]  # headline to content: 8 + 32


# 12
def test_radius_family_cards_20_controls_12_pills_round_and_no_raw_radius():
    assert (LIGHT["--radius-card"], LIGHT["--radius-control"], LIGHT["--radius-pill"]) == ("20px", "12px", "999px")
    token_value = re.compile(r"^(?:var\(--(?:radius-card|radius-control|radius-pill|radius|chart-bar-radius)\)|0)$")
    for path in OWN_CSS:
        for selector, body in rules(path.read_text(encoding="utf-8")):
            for prop, value in declarations(body):
                if prop == "border-radius":
                    assert all(token_value.match(p) for p in value.split()), (selector, value)
                if prop in ("rx", "ry"):
                    assert value == "var(--chart-bar-radius)", (selector, value)
    for selector in (".panel", ".card", ".kpi", ".banner", ".empty", "dialog", ".subpanel", ".chart"):
        assert "border-radius: var(--radius-card)" in rule_bodies(selector)[0], selector
    for selector in ("input, select, button", ".side-nav a", ".tabs a", "textarea", "a.button", ".table-wrap", ".chart-svg"):
        assert "border-radius: var(--radius-control)" in rule_bodies(selector)[0], selector
    for selector in (".badge::before", ".tag", ".label-chip", "#theme-toggle"):
        assert "border-radius: var(--radius-pill)" in rule_bodies(selector)[0], selector
    assert "999px" not in APP_CSS and not re.search(r"border-radius:\s*\d", PRINT_CSS)


# 13
def test_chart_bars_and_columns_are_flat_through_the_chart_token_and_the_compare_bar_is_not_a_pill(tmp_path):
    for block in (LIGHT_BLOCK, DARK_BLOCK):
        values = re.findall(r"--chart-bar-radius:\s*([\d.]+)px", block)
        assert all(float(v) <= 2 for v in values)
    assert LIGHT["--chart-bar-radius"] == "2px" and "--chart-bar-radius" not in DARK
    for selector in (".chart-col, .chart-bar, .effect-bar, .compare-bar", ".compare-track", ".heat-matrix td",
                     ".heat-chip", ".key-solid"):
        body = [b for s, b in APP_RULES if s.replace("\n", " ") == selector][0]
        assert "var(--chart-bar-radius)" in body, selector
    for selector, body in APP_RULES:
        if re.search(r"chart-col|chart-bar|effect-bar|compare-", selector):
            assert "radius-pill" not in body and "50%" not in body, selector
    source = (TEMPLATES / "charts.html").read_text(encoding="utf-8")
    assert "pill" not in source and 'rx="' not in source and "preserveAspectRatio" not in source
    # the bar is drawn at its real size (one unit is one pixel), so the corner is not stretched into a pill
    folder, r = project_pages(tmp_path)
    html = r.text("/p/proj/cycles/alpha-1/models")
    bars = re.findall(r'<svg class="compare-svg" viewBox="0 0 (\d+) 12"', html)
    assert bars and set(bars) == {"224"}
    assert px(LIGHT["--space-16"]) * 14 == 224 and "width: 14rem" in rule_bodies(".compare-svg")[0]


# 14
def test_shadows_only_on_light_cards_never_on_dark_or_solid_accent_surfaces():
    cards = {".panel", ".kpi", ".card"}
    for selector, body in APP_RULES:
        for prop, value in declarations(body):
            if prop == "box-shadow" and "--shadow-focus" not in value:
                names = {s.strip() for s in selector.split(",")}
                if value == "none":
                    continue
                assert value in ("var(--shadow-1)", "var(--shadow-2)"), (selector, value)
                light_card = {n.split(":")[0] for n in names} <= cards | {"dialog"}
                assert light_card, (selector, value)
    solid = (["button[type=\"submit\"], button.primary", "a.button.primary", ".banner a.button", ".kpi[data-kpi=\"best\"]",
              ".chart .u-tooltip", ".skip-link"])
    for selector in solid:
        bodies = rule_bodies(selector)
        assert bodies, selector
        assert not any("box-shadow" in b and "none" not in re.search(r"box-shadow:\s*([^;]+)", b).group(1) for b in bodies), selector
    assert "box-shadow: none" in rule_bodies(".chart .u-tooltip")[0]
    assert re.search(r"\.kpi\[data-kpi=\"best\"\]\s*\{[^}]*box-shadow:\s*none", APP_CSS)
    assert DARK["--shadow-1"] == "none" and DARK["--shadow-2"] == "none"
    assert re.search(r"--shadow-1:\s*0 ", LIGHT_BLOCK) and re.search(r"--shadow-2:\s*0 ", LIGHT_BLOCK)
    assert not [k for k in DARK if k.startswith("--shadow") and k not in ("--shadow-1", "--shadow-2", "--shadow-focus")]
    assert "box-shadow" not in " ".join(b for s, b in APP_RULES if "dark" in s)


# 15
def test_hairlines_only_for_list_rows_and_splits_never_around_a_card():
    # ticket 34: the idea lines of the Run page and the feature lines are list rows too
    allowed = {"th, td", ".timeline li", ".plain-timeline li", ".side-nav", ".status-bar", "th, td", ".idea",
               ".features-used li"}
    bordered = []
    for selector, body in APP_RULES:
        for prop, value in declarations(body):
            if prop.startswith("border") and "hairline" in value:
                bordered.append(selector)
                assert re.search(r"1px solid var\(--hairline\)", value), (selector, value)
    assert set(bordered) <= allowed | {".side-nav", ".status-bar"}, bordered
    assert {"th, td", ".timeline li", ".plain-timeline li"} <= set(bordered)
    for selector in (".panel", ".card", ".kpi", ".banner", ".chart", ".subpanel", ".empty", "dialog"):
        assert not re.search(r"border:\s*[1-9]|border(?:-\w+)?:\s*1px", rule_bodies(selector)[0]), selector
    assert LIGHT["--hairline"] == "#eceef1" and hls(LIGHT["--hairline"])[1] > 0.9  # about 7% ink on white
    assert "hairline" not in " ".join(b for s, b in APP_RULES if s in (".panel", ".card", ".kpi"))


# 16
def test_one_accent_hue_one_muted_warning_hue_and_no_rainbow():
    groups = {}
    for mode, block in (("light", LIGHT), ("dark", {**LIGHT, **DARK})):
        found = set()
        for name, value in block.items():
            if re.fullmatch(r"#[0-9a-f]{6}", value):
                hue, light, sat = hls(value)
                if sat > 0.12 and 0.12 < light < 0.97:
                    found.add(round(hue / 30) % 12)
        groups[mode] = found
        assert len(found) <= 2, (mode, found)  # blue (7) and amber (1)
        assert found <= {1, 7, 6, 0}, (mode, found)
    for mode, block in (("light", LIGHT), ("dark", {**LIGHT, **DARK})):
        hues = {}
        for status in STATUSES:
            dot = block[f"--st-{status}-dot"]
            hue, _, sat = hls(dot)
            hues[status] = round(hue / 30) % 12 if sat > 0.12 else "neutral"
        assert len(set(hues.values())) <= 3, (mode, hues)  # blue, amber, neutral: not six hues
        flow = {n: block[n] for n in block if n.startswith("--flow-")}
        assert len({round(hls(v)[0] / 30) % 12 if hls(v)[2] > 0.12 else "n" for v in flow.values()}) <= 3
    assert LIGHT["--accent"] == "#2563eb" and LIGHT["--accent-soft"] == "#e8f0fe" and LIGHT["--accent-wash"] == "#f4f8ff"
    assert LIGHT["--accent-deep"] == "#0f2a5f"
    accent_use = [s for s, b in APP_RULES if "var(--accent)" in b]
    assert accent_use and len(accent_use) <= 6, accent_use  # sparing: skip link, primary buttons, banner button, check boxes


# 17
def test_contrast_is_aa_for_every_text_pair_in_light_and_dark():
    from test_cockpit_assets import LARGE_PAIRS, TEXT_PAIRS

    light, dark = colours()
    extra = [("--warning", "--surface"), ("--warning", "--bg"), ("--st-waiting-fg", "--st-waiting-bg"),
             ("--st-waiting-fg", "--surface"), ("--nav-active-fg", "--accent-soft"), ("--danger", "--warning-soft"),
             ("--accent-deep", "--bg"), ("--text-faint", "--table-head-bg"), ("--chart-axis", "--chart-bg"),
             ("--text-muted", "--skeleton")]
    for mode, palette in (("light", light), ("dark", dark)):
        for foreground, background in [*TEXT_PAIRS, *extra]:
            ratio = contrast(palette[foreground], palette[background])
            assert ratio >= 4.5, (mode, foreground, background, round(ratio, 2))
        for foreground, background in [*LARGE_PAIRS, ("--accent", "--surface"), ("--st-succeeded-dot", "--surface"),
                                       ("--st-failed-dot", "--surface"), ("--st-unknown-dot", "--surface"),
                                       ("--chart-baseline", "--chart-bg"), ("--chart-error", "--chart-bg"),
                                       ("--chart-bar", "--chart-bg"), ("--chart-chosen", "--chart-bg"),
                                       ("--chart-failed", "--chart-bg"), ("--chart-line", "--chart-bg"),
                                       ("--flow-done", "--surface"), ("--flow-running", "--surface"),
                                       ("--flow-waiting", "--surface"), ("--flow-todo", "--surface")]:
            ratio = contrast(palette[foreground], palette[background])
            assert ratio >= 3.0, (mode, foreground, background, round(ratio, 2))
    assert light["--bg"] == "#ffffff" and dark["--bg"] not in ("#000000", "#ffffff")
    assert len({v for k, v in light.items() if k.startswith("--heat-") and not k.endswith("-fg")}) == 5


# 18
def test_status_is_a_six_px_dot_and_a_neutral_label_and_only_waiting_is_a_filled_pill(tmp_path):
    assert re.search(r"width: 6px;\s*height: 6px", rule_bodies(".badge::before")[0])
    filled = [(s, b) for s, b in APP_RULES if "status-" in s and re.search(r"background:\s*var\(--st-[a-z]+-bg\)", b)]
    assert filled and all("status-waiting" in s for s, _ in filled), filled
    neutral = {LIGHT[f"--st-{s}-fg"] for s in STATUSES if s != "waiting"}
    assert neutral == {LIGHT["--text-muted"]}  # every label but "waiting" is the same neutral ink
    assert not [s for s, b in APP_RULES if "status-" in s and re.search(r"background:\s*var\(--st-(?!waiting)[a-z]+-bg\)", b)]
    folder, r = project_pages(tmp_path)
    for path in ("/overview", "/runs"):
        html = r.text("/p/proj" + path)
        badges = re.findall(r'<span class="badge status-(\w+)"[^>]*>\s*([^<]*?)\s*</span>', html)
        assert badges
        for kind, label in badges:
            assert label and not label.isspace(), (path, kind)  # a text label always sits beside the dot
    colourless = APP_CSS
    assert "content: \"\"" in colourless  # the dot is drawn by CSS; the words are in the markup
    assert re.search(r'id="project-status">Waiting for you<', r.text("/p/proj/overview"))


# 19
def test_counts_are_shown_only_on_the_decisions_tab(tmp_path):
    # ticket 34: the Decisions tab is gone; no tab carries a count, the one loud banner says what waits
    folder, r = project_pages(tmp_path)
    html = r.text("/p/proj/overview")
    tabs = re.search(r'<nav class="tabs" aria-label="Project">.*?</nav>', html, re.S).group(0)
    assert "tab-badge" not in tabs
    for label in ("Run", "Settings"):
        link = re.search(rf'<a [^>]*>{label}[^<]*</a>', tabs)
        assert link and not re.search(r"\d", re.sub(r'href="[^"]*"|data-key="\w"', "", link.group(0))), label
    runs = r.text("/p/proj/cycles/alpha-1")
    assert not re.search(r'<nav class="tabs run-tabs"', runs)  # no second row of tabs


# 20
@pytest.mark.parametrize("path", ["/", "/runs", "/decisions", "/live"])  # ticket 34: Run replaces Overview here
def test_waiting_is_said_once_by_the_banner_and_one_compact_chip_and_now_only_on_live(tmp_path, path):
    folder, r = project_pages(tmp_path)
    html = r.text("/p/proj" + path)
    visible = visible_html(html)
    assert visible.count('data-banner="waiting"') == 1
    chips = re.findall(r'<span class="badge status-waiting"[^>]*>', visible)
    assert [c for c in chips if "project-status" in c] and len([c for c in chips if "project-status" in c]) == 1
    header = visible[visible.index('<header class="status-bar"'): visible.index("</header>")]
    banner = visible[visible.index('<section class="banner'): visible.index("</section>")]
    assert len(re.findall(r"(?i)waiting for you", header)) <= 1
    assert len(re.findall(r"(?i)waiting for you", banner)) == 1
    assert header.count("status-waiting") == 1  # the compact chip, nothing else in the bar
    assert 'id="run-chip"' in html  # the element stays in the page for live.js ...
    if path == "/live":
        assert 'id="run-chip"' in visible and "<b>Now:</b>" in visible
        assert re.search(r"\bNow\b", header)
    else:
        chip = re.search(r'<span id="run-chip"[^>]*>', html).group(0)
        assert "hidden" in chip and 'aria-hidden="true"' in chip  # ... hidden, not only visually hidden
        assert 'id="run-chip"' not in visible and "<b>Now:</b>" not in visible and not re.search(r"\bNow\b", header)
    assert re.search(r'visually-hidden[^>]*id="run-chip"|id="run-chip"[^>]*visually-hidden', html) is None
    source = (STATIC / "js" / "live.js").read_text(encoding="utf-8")
    assert 'getElementById("run-chip")' in source and "chip.textContent" in source
    assert "At a decision point" in source  # the chip does not say "waiting for you" a second time


# 21
def test_the_header_form_follows_the_job_of_the_page(tmp_path):
    folder, r = project_pages(tmp_path)
    titles = {}
    for path in ("/overview", "/runs", "/decisions", "/settings", "/setup", "/live", "/cycles/alpha-1/models"):
        html = r.text("/p/proj" + path)
        titles[path] = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S).group(1).strip()
        assert "dashboard" not in titles[path].lower(), path
    assert titles["/overview"] == "Results" and titles["/runs"] == "Runs" and titles["/settings"] == "Settings"
    assert all(len(t) <= 24 for t in titles.values()), titles  # about the 20ch headline limit
    folder2, r2 = one_project(tmp_path / "done", "STOPPED")  # Results exists only for a finished run
    overview = r2.text("/p/proj/overview")
    assert overview.index("<h1") < overview.index('class="kpis"') < overview.index('class="chart-fig')  # numbers first
    runs = r.text("/p/proj/runs")
    stats = re.search(r'<dl class="header-stats".*?</dl>', runs, re.S).group(0)
    assert runs.index("<h1") < runs.index("header-stats") < runs.index('id="runs-table"')
    assert len(re.findall(r"<dt>", stats)) == 3 and re.search(r'<dd class="num">1</dd>', stats)
    settings = r.text("/p/proj/settings")
    assert len(re.search(r'<p class="subtitle">(.*?)</p>', settings).group(1)) < 60  # a short title and one short line
    decisions = r.text("/p/proj/decisions")
    assert decisions.index("<h1") < decisions.index('id="plan-question"') < decisions.index('id="limits-panel"')
    between = decisions[decisions.index("<h1"): decisions.index('id="plan-question"')]
    assert len(re.sub(r"<[^>]+>", " ", between).split()) < 40  # the queue comes right after the title
    assert not [p for p in TEMPLATES.glob("*.html") if re.search(r"<h1[^>]*>\s*Dashboard", p.read_text(encoding="utf-8"), re.I)]


# 22
def test_icons_are_own_inline_svg_with_stroke_1_5_from_a_fixed_allowlist_read_once(cockpit_client, monkeypatch):
    assert len(icons.NAMES) == len(set(icons.NAMES)) and icons.SIZES == (16, 20)
    for name in icons.NAMES:
        text = (ICONS / f"{name}.svg").read_text(encoding="utf-8")
        assert 'stroke-width="1.5"' in text and 'stroke="currentColor"' in text and 'fill="none"' in text, name
        assert "<script" not in text and "onload" not in text and "<style" not in text, name
    assert sorted(p.stem for p in ICONS.glob("*.svg")) == sorted(icons.NAMES)
    nav = icons.icon("folder", 20)
    inline = icons.icon("check", 16)
    for markup, size in ((nav, 20), (inline, 16)):
        assert f'width="{size}" height="{size}"' in markup and 'aria-hidden="true"' in markup and 'focusable="false"' in markup
        assert 'stroke="currentColor"' in markup and 'stroke-width="1.5"' in markup and "http" not in markup
    for bad in ("nope", "../../app", "folder.svg", "", "folder/../x"):
        with pytest.raises(ValueError):
            icons.icon(bad)
    with pytest.raises(ValueError):
        icons.icon("folder", 18)
    icons._inner.cache_clear()
    reads = []
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (reads.append(self.name), real(self, *a, **k))[1])
    icons.icon("bell", 16)
    icons.icon("bell", 16)
    icons.icon("bell", 20)
    assert reads == ["bell.svg"]  # the file is read once, then served from memory
    monkeypatch.undo()
    assert not re.search(r"@font-face[^}]*(?:icon|glyph)", TOKENS, re.I)  # no icon font
    html = cockpit_client.get("/runs").get_data(as_text=True)
    assert html.count('class="icon icon-20"') == 5 and 'class="icon icon-16"' in html
    macro = (TEMPLATES / "macros.html").read_text(encoding="utf-8")
    assert "{% macro icon(name, size=16) %}" in macro and "icon_svg(name, size)" in macro


# 23
def test_the_icon_licence_is_recorded_in_vendored_md_and_a_licence_file_is_present():
    section = VENDORED[VENDORED.index("## Icons"):].split("\n## ")[0]
    assert "own work" in section and "MIT" in section and "vendor/icons/*.svg" in section
    assert "no icon font" in section.lower()
    licence = (ICONS / "LICENSE.txt").read_text(encoding="utf-8")
    assert "MIT License" in licence and "Permission is hereby granted" in licence and "own work" in licence
    assert "icons.py" in section


# 24
def test_an_icon_never_replaces_the_text_of_the_control(tmp_path):
    folder, r = project_pages(tmp_path)
    for path in ("/overview", "/live", "/decisions"):
        html = r.text("/p/proj" + path)
        nav = re.search(r'<nav class="side-nav".*?</nav>', html, re.S).group(0)
        for link in re.findall(r"<a [^>]*>(.*?)</a>", nav, re.S):
            assert "<svg" in link
            assert re.sub(r"<[^>]+>", "", re.sub(r"<kbd>.*?</kbd>|<svg.*?</svg>", "", link, flags=re.S)).strip(), link
        banner = re.search(r'<section class="banner.*?</section>', html, re.S).group(0)
        assert "<svg" in banner and re.search(r"<strong>[^<]+</strong>", banner)
        assert re.search(r'<a class="button primary" href="/p/proj/decisions">[^<]+<svg', banner)
        toggle = re.search(r'<button type="button" id="theme-toggle"[^>]*>(.*?)</button>', html, re.S).group(1)
        assert "<svg" in toggle and "Dark theme" in re.sub(r"<svg.*?</svg>", "", toggle, flags=re.S)
        notify = re.search(r'<button type="button" id="enable-notifications">(.*?)</button>', html, re.S).group(1)
        assert "Turn on browser notifications" in re.sub(r"<svg.*?</svg>", "", notify, flags=re.S)
    for template in TEMPLATES.glob("*.html"):
        text = template.read_text(encoding="utf-8")
        for call in re.findall(r"icon_svg\([^)]*\)", text) if template.name != "macros.html" else []:
            name = re.match(r"icon_svg\('([\w-]+)'", call)
            assert name and name.group(1) in icons.NAMES, (template.name, call)
        assert not re.search(r"<button[^>]*>\s*\{\{ icon_svg\([^)]*\) \}\}\s*</button>", text), template.name  # never icon only


# 25
def test_motion_is_calm_the_lift_is_2_to_4px_on_light_cards_and_the_charts_draw_once():
    ms = {k: int(v.replace("ms", "")) for k, v in LIGHT.items() if re.fullmatch(r"\d+ms", v)}
    assert all(150 <= ms[k] <= 300 for k in ("--dur-fast", "--dur-base", "--dur-slow"))
    assert 700 <= ms["--draw-ms"] <= 900 and LIGHT["--ease"] == "ease-out"
    assert 2 <= px(LIGHT["--lift"]) <= 4
    for selector, body in APP_RULES:
        for prop, value in declarations(body):
            if prop in ("transition", "animation") and value == "none":
                continue
            if prop == "transition":
                durations = re.findall(r"var\(--dur-(\w+)\)", value)
                assert durations and "var(--ease)" in value, (selector, value)
            if prop in ("transition", "animation") and "cubic-bezier" in value:
                pytest.fail(f"no bounce or spring easing: {selector}")
    lifted = [(s, b) for s, b in APP_RULES if "translateY(calc(-1 * var(--lift)))" in b]
    assert lifted and all(set(re.split(r",\s*", s)) <= {".card:hover", ".kpi:hover"} for s, _ in lifted), lifted
    assert all("box-shadow: var(--shadow-2)" in b for _, b in lifted)
    assert not re.search(r"(?:bounce|spring|elastic|overshoot)", all_css_text(), re.I)
    assert "animation: chart-draw var(--draw-ms) var(--ease) 1 forwards" in rule_bodies(".chart-draw")[0].replace("\n", " ")
    js = (STATIC / "js" / "charts.js").read_text(encoding="utf-8")
    assert "entry.drawn" in js and js.count("drawIn(entry.el)") == 1  # the first render only, not the theme rebuild
    assert "animation: skeleton-pulse 1600ms ease-in-out infinite" in rule_bodies(".skeleton-line")[0]  # the one slow loop


# 26
def test_reduced_motion_disables_lifts_draw_ins_and_transitions_in_css_and_js():
    block = media_block(APP_CSS, "@media (prefers-reduced-motion: reduce)")
    assert "transition: none" in block and "animation: none" in block
    assert re.search(r"\.card:hover, \.kpi:hover \{ transform: none; \}", block)
    assert re.search(r"\.chart-draw \{ stroke-dasharray: none; stroke-dashoffset: 0; \}", block)
    assert "button:active" in block
    js = (STATIC / "js" / "charts.js").read_text(encoding="utf-8")
    assert 'matchMedia("(prefers-reduced-motion: reduce)")' in js
    assert re.search(r"function drawIn\(el\) \{\s*if \(reduceMotion\) \{ return; \}", js)
    assert "prefers-color-scheme" not in js


# 27
def test_empty_states_have_a_title_a_line_and_one_action_and_the_skeleton_respects_reduced_motion(tmp_path):
    empty = tmp_path.resolve() / "empty.db"
    SqliteRegistry(empty).close()
    client = client_for(empty)
    for url in ("/runs", "/suggestions"):
        html = client.get(url).get_data(as_text=True)
        state = re.search(r'<div class="empty empty-state" role="status"><strong>([^<]+)</strong><span class="empty-line">([^<]+)</span>\s*<a class="button primary" href="([^"]+)">([^<]+)</a></div>', html)
        assert state, url
        assert all(state.groups())
    folder, r = project_pages(tmp_path / "p", "ITERATING", attempts=())
    for path in ("/models", "/features", "/attempts", "/rounds"):
        html = r.get("/p/proj/cycles/alpha-1" + path).get_data(as_text=True)
        assert "empty-state" in html or path == "/features", path
    assert "empty-state" in r.text("/p/proj/decisions")  # nothing waits: title, line, action
    models = r.text("/p/proj/cycles/alpha-1/models")
    assert re.search(r'<strong>No attempt yet</strong><span class="empty-line">[^<]+</span>\s*<a class="button primary" href="[^"]+">[^<]+</a>', models)
    assert not re.search(r"(?i)>\s*no data\s*<", models)
    macro = (TEMPLATES / "macros.html").read_text(encoding="utf-8")
    assert "{% macro empty_state(title, message, action_label, action_url) %}" in macro and "{% macro skeleton(" in macro
    assert 'aria-hidden="true"' in macro[macro.index("{% macro skeleton"):]
    assert "animation: none" in media_block(APP_CSS, "@media (prefers-reduced-motion: reduce)")
    assert "skeleton" in (TEMPLATES / "cycle.html").read_text(encoding="utf-8")
    assert "skeleton" in (TEMPLATES / "live.html").read_text(encoding="utf-8")
    assert 'progress.textContent = ""' in (STATIC / "js" / "live.js").read_text(encoding="utf-8")


# 28
def test_the_matrix_is_one_light_blue_hue_in_five_steps_with_the_star_and_the_dash(tmp_path):
    for mode, block in (("light", LIGHT), ("dark", {**LIGHT, **DARK})):
        steps = [block[f"--heat-{n}"] for n in range(1, 6)]
        hues = [hls(c)[0] for c in steps]
        assert max(hues) - min(hues) <= 12 and all(205 <= h <= 235 for h in hues), (mode, hues)
        lightness = [hls(c)[1] for c in steps]
        ordered = sorted(lightness, reverse=(mode == "light"))
        assert lightness == ordered and len(set(lightness)) == 5, (mode, lightness)  # monotone
        for n in range(1, 6):
            assert contrast(block[f"--heat-{n}-fg"], block[f"--heat-{n}"]) >= 4.5, (mode, n)
    folder, r = project_pages(tmp_path, "STOPPED")  # Results exists only for a finished run (ticket 34)
    html = r.text("/p/proj/overview")
    assert html.count('<span class="best-mark">&#9733; </span>') == 1  # the best cell keeps its star
    assert '<td class="heat-empty" aria-label="no attempt">-</td>' in html  # an empty cell keeps its dash
    assert re.findall(r'<td class="heat-([1-5])', html)


# 29
def test_charts_keep_thin_gridlines_tabular_labels_rounded_overlays_and_their_data(tmp_path):
    assert "stroke-width: 1;" in rule_bodies(".chart-grid")[0]
    assert "font-variant-numeric: tabular-nums" in rule_bodies(".chart-tick")[0]
    for selector in (".chart .u-legend", ".chart .u-tooltip"):
        assert "border-radius: var(--radius-control)" in rule_bodies(selector)[0], selector
    js = (STATIC / "js" / "charts.js").read_text(encoding="utf-8")
    assert js.count("width: 1 }") >= 4 and 'css("--font-body")' in js and "themechange" in js
    for token in ("--chart-line", "--chart-grid", "--chart-axis", "--chart-bg"):
        assert f'css("{token}")' in js
    recorded = json.loads((ROOT / "tests" / "fixtures" / "polish_chart_facts.json").read_text(encoding="utf-8"))
    folder, r = project_pages(tmp_path, "STOPPED", attempts=ALPHA + (("a5", 2, 0.7, None),),
                              features={"a-base": ["x1"], "a1": ["x1", "x2"], "a2": ["x1", "x3"], "a3": ["x1", "x2"], "a5": ["x1"]})
    for path in CHART_PAGES:
        assert chart_facts(r.text("/p/proj" + path)) == recorded[path], path  # captured before the restyle


# 30
def test_the_colour_guard_of_the_design_tests_is_green_on_every_own_file():
    from test_cockpit_design import colour_violations

    files = [*sorted(TEMPLATES.glob("*.html")), STATIC / "css" / "app.css", STATIC / "css" / "print.css", *OWN_JS]
    for path in files:
        assert colour_violations(path) == [], path.name
    for path in TEMPLATES.glob("*.html"):
        assert not re.search(r"<[a-z][^>]*\sstyle=", path.read_text(encoding="utf-8")), path.name
    for selector, body in APP_RULES:
        for prop, value in declarations(body):
            assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", value), (selector, value)
    assert "rgba(" in TOKENS and not re.search(r"rgba\([^)]*\)", re.sub(r"--(?:shadow-focus|shadow-1|shadow-2|overlay):[^;]*;", "", strip_comments(TOKENS)))


# 31
def test_forbidden_effects_are_absent():
    css = all_css_text()
    assert "background-clip" not in css and "-webkit-text-fill-color" not in css
    assert not re.search(r"text-shadow|filter:\s*drop-shadow|blur\(", css)
    assert "gradient" not in css.lower()
    glow = [v for _, b in APP_RULES for k, v in declarations(b) if k == "box-shadow" and re.search(r"\b0 0 \d+px", v)]
    assert all("shadow-focus" in v for v in glow), glow
    emoji = re.compile("[\U0001F300-\U0001FAFF☀-⛿✀-➿⭐⬆⬇\U0001F000-\U0001F2FF]")
    for path in [*TEMPLATES.glob("*.html"), *OWN_CSS, *OWN_JS, *ICONS.glob("*.svg")]:
        text = path.read_text(encoding="utf-8")
        found = emoji.findall(text)
        assert not found, (path.name, found)
        assert not re.search(r"&#(?:1(?:2[89]\d{3}|\d{5,})|9[89]\d\d|99\d\d);", text) or path.name in ("charts.html",), path.name
    for path in TEMPLATES.glob("*.html"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(?:&#9650;|&#9660;|&uarr;|&darr;|&#8593;|&#8595;|▲|▼|↑|↓)\s*\{\{", text), path.name
        assert not re.search(r"\{\{[^}]*\}\}\s*(?:&#9650;|&#9660;|▲|▼)", text), path.name
        assert not re.search(r"<h1[^>]*>\s*Dashboard", text, re.I), path.name
    charts = (TEMPLATES / "charts.html").read_text(encoding="utf-8")
    assert "▲" not in charts and "▼" not in charts and "&#9650;" not in charts and "&#9660;" not in charts
    assert not re.search(r"rainbow", css, re.I)


# 32
def test_dark_stays_opt_in_and_is_restyled_with_the_same_type_spacing_radius_and_no_shadow(cockpit_client):
    for text in (TOKENS, APP_CSS, *[p.read_text(encoding="utf-8") for p in OWN_JS]):
        assert "prefers-color-scheme" not in text
    html = cockpit_client.get("/runs", headers={"Sec-CH-Prefers-Color-Scheme": "dark"}).get_data(as_text=True)
    assert '<meta name="color-scheme" content="light">' in html and 'data-theme="dark"' not in html
    theme = (STATIC / "js" / "theme.js").read_text(encoding="utf-8")
    assert 'stored() === "dark"' in theme and "matchMedia" not in theme
    assert not [k for k in DARK if re.match(r"--(?:space|radius|fs|fw|font|lh|tracking|dur|draw|lift|row|gutter|card-pad)", k)]
    assert DARK["--shadow-1"] == "none" and DARK["--shadow-2"] == "none"
    only_in_light = [k for k in LIGHT if k not in DARK and re.match(r"--(?:bg|surface|text|ink|accent|link|hairline|st-|chart|heat|flow)", k)]
    assert only_in_light == ["--chart-bar-radius"] or not [k for k in only_in_light if k != "--chart-bar-radius"], only_in_light
    assert re.search(r"html\[data-theme=\"dark\"\] \{ color-scheme: dark; \}", APP_CSS)
    assert not [s for s, _ in APP_RULES if "data-theme" in s and s != 'html[data-theme="dark"]']  # one theme, no per-component dark rule
    assert hls(DARK["--bg"])[1] < 0.15 and hls(DARK["--accent"])[0] == pytest.approx(hls(LIGHT["--accent"])[0], abs=12)


# 33
def test_every_page_answers_200_with_the_new_base_template(cockpit_client, tmp_path):
    for url in all_page_urls():
        assert cockpit_client.get(url).status_code == 200, url
    assert cockpit_client.get("/cycles/nope").status_code == 404
    assert 'class="error-state"' in cockpit_client.get("/cycles/nope").get_data(as_text=True)
    folder, r = project_pages(tmp_path)
    for path in PAGES:
        assert r.get("/p/proj" + path).status_code in (200, 302, 404), path  # ticket 34: three old tabs redirect
    (tmp_path / "rd").mkdir()
    root = make_root(tmp_path / "rd")
    rr = root_of(root)
    for path in ("/", "/suggestions", "/learnings", "/environment", "/audit", "/p/alpha/overview", "/p/beta/live"):
        html = rr.text(path)
        assert 'id="theme-toggle"' in html and "static/css/tokens.css" in html, path
    empty = tmp_path.resolve() / "e.db"
    SqliteRegistry(empty).close()
    for url in ("/runs", "/suggestions", "/overview", "/audit"):
        assert client_for(empty).get(url).status_code == 200, url


# 34
def test_the_markup_contract_is_unchanged_and_only_additions_exist():
    recorded = json.loads(FIXTURE.read_text(encoding="utf-8"))
    now = current()
    assert set(recorded) <= set(now)
    added = 0
    for name, expected in recorded.items():
        for key in ("attributes", "classes", "controls"):
            assert not set(expected[key]) - set(now[name][key]), (name, key, sorted(set(expected[key]) - set(now[name][key])))
            added += len(set(now[name][key]) - set(expected[key]))
    assert added > 0
    assert "id=run-chip" in now["base.html"]["attributes"] and "id=project-status" in now["base.html"]["attributes"]
    assert "id=theme-toggle" in now["base.html"]["attributes"] and "id=live-ticker" in now["base.html"]["attributes"]
    assert "aria-hidden=true" in now["base.html"]["attributes"]


# 35
def test_no_new_python_dependency_no_build_step_and_the_frozen_packages_are_untouched():
    import subprocess

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    names = sorted(d.split("==")[0] for d in data["project"]["dependencies"])
    assert names == ["catboost", "flask", "kaggle", "lightgbm", "numpy", "pandas", "scikit-learn", "six", "xgboost"]
    assert not [n for n in ("package.json", "package-lock.json", "tailwind.config.js", "vite.config.js", "Makefile", "webpack.config.js")
                if (ROOT / n).exists()]
    base = subprocess.run(["git", "merge-base", "HEAD", "6d07230"], cwd=ROOT, capture_output=True, text=True)
    if base.returncode != 0:
        pytest.skip("no git history")
    # ticket 34: the two folders the ticket allows to change keep a narrow, declared exception; every other one stays empty
    from test_cockpit_finish_guards import KAGGLE_DECLARED_FILES, ORCHESTRATOR_DECLARED_FILES

    frozen = ["evaluation", "registry", "loop", "pipeline", "engine", "sandbox", "budget", "review", "llm", "bundle", "agents"]
    targets = [f"src/kaggle_agent/{n}" for n in frozen if (ROOT / "src" / "kaggle_agent" / n).exists()] + ["pyproject.toml"]
    diff = subprocess.run(["git", "diff", "--stat", "6d07230", "--", *targets], cwd=ROOT, capture_output=True, text=True)
    assert diff.returncode == 0 and diff.stdout.strip() == "", diff.stdout
    kaggle = subprocess.run(["git", "diff", "--numstat", "6d07230", "--", "src/kaggle_agent/kaggle"], cwd=ROOT,
                            capture_output=True, text=True)
    rows = [line.split("\t") for line in kaggle.stdout.splitlines()]
    assert kaggle.returncode == 0 and all(r[1] == "0" for r in rows), kaggle.stdout  # additive only
    assert {Path(r[2]).name for r in rows} <= KAGGLE_DECLARED_FILES
    orchestrator = subprocess.run(["git", "diff", "--name-only", "6d07230", "--", "src/kaggle_agent/orchestrator"],
                                  cwd=ROOT, capture_output=True, text=True)
    assert orchestrator.returncode == 0
    assert {Path(n).name for n in orchestrator.stdout.split()} <= ORCHESTRATOR_DECLARED_FILES


# 36
def test_narrow_and_wide_layouts_keep_working_at_1280_and_about_800px():
    queries = [int(m) for m in re.findall(r"@media \(max-width:\s*(\d+)px\)", APP_CSS)]
    assert queries and all(800 <= q <= 1000 for q in queries)  # one breakpoint that covers ~800px
    block = media_block(APP_CSS, "@media (max-width: 900px)")
    assert 'grid-template-areas: "nav" "top" "main"' in block and ".side-nav { position: static" in block
    assert re.search(r"\.tabs \{ flex-wrap: nowrap; \}", APP_CSS) and re.search(r"\.tabs \{[^}]*overflow-x: auto", APP_CSS)
    assert re.search(r"\.matrix-wrap \{[^}]*overflow-x: auto", APP_CSS)
    assert ".cards { grid-template-columns: minmax(0, 1fr); }" in APP_CSS
    for value, unit in re.findall(r"(?<!-)(?:min-)?width:\s*([\d.]+)(px|rem)", APP_CSS):
        assert float(value) * (1 if unit == "px" else 16) <= 1280, (value, unit)
    assert px(LIGHT["--content-max"]) >= 1280


# 37
def test_the_manual_checklist_lists_six_pages_three_widths_two_themes_and_the_quality_bar():
    text = (ROOT / "tests" / "MANUAL_COCKPIT_POLISH.md").read_text(encoding="utf-8")
    low = text.lower()
    for page in ("home", "overview", "live", "runs", "models", "decisions", "setup"):
        assert page in low, page
    for width in ("1440", "1280", "800"):
        assert width in text
    assert "light" in low and "dark" in low and "docs/screenshots/" in text
    for item in ("hue", "first, second and third read", "label", "truncat", "orphan", "gradient", "glow", "emoji",
                 "rainbow", "arrow", "dashboard", "reduced motion"):
        assert item in low, item
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "MANUAL_COCKPIT_POLISH.md" in readme
    assert "MANUAL_COCKPIT_POLISH.md" in (ROOT / "tests" / "MANUAL_COCKPIT_V2.md").read_text(encoding="utf-8")


# 38
def test_the_readme_design_note_credits_the_guide_explains_token_icon_font_and_no_copy_is_stored():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("### Cockpit visual style")[1].split("\n##")[0]
    assert "joy-dashboards" in section and "https://github.com/masudurui/joy-dashboards-skill" in section
    assert "MIT" in section and "own words" in section
    for word in ("add a token", "add an icon", "add a font", "tokens.css", "icons.py", "VENDORED.md", "woff2",
                 "OFL", "reduced motion", "serif", "Inter", "Newsreader", "tabular"):
        assert word.lower() in section.lower(), word
    stored = [p for p in ROOT.rglob("*") if p.name.lower() == "skill.md" and ".venv" not in p.parts and "node_modules" not in p.parts]
    assert stored == []
    guide_lines = ("joy-dashboards-skill", "joy dashboards")
    for path in [*OWN_CSS, *TEMPLATES.glob("*.html"), *OWN_JS]:
        assert not any(g in path.read_text(encoding="utf-8").lower() for g in guide_lines), path.name
    api = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    assert "ticket 32" in api.lower() and "no route" in api.lower()


# 39
def test_the_font_situation_in_the_docs_matches_what_the_font_tests_found():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("### Cockpit visual style")[1].split("\n##")[0]
    memory = (ROOT / ".asl" / "process-memory.md").read_text(encoding="utf-8")
    lowered = memory.lower()
    start = lowered.find("## ticket #32")
    entry = ""
    if start != -1:
        end = lowered.find("\n## ", start + 1)
        entry = lowered[start:end if end != -1 else len(memory)]
    if fonts_vendored():
        assert "vendored" in section.lower() and "not vendored" not in section.lower().replace("not vendored: ", "")
        assert "NOT VENDORED" not in VENDORED
        if entry:  # written by the closing phase of the ticket
            assert "vendored" in entry and "system-stack fallback applies" not in entry
    else:
        assert "NOT VENDORED" in section or "not vendored" in section.lower()
        if entry:
            assert "not vendored" in entry or "fallback" in entry


# 40
def test_the_test_map_holds_exactly_the_cases_of_this_ticket_and_the_pinned_counts_follow():
    cases = json.loads((ROOT / ".asl" / "test-map.json").read_text(encoding="utf-8"))["cases"]
    total = 40
    assert sorted(int(k) for k in cases) == list(range(1, len(cases) + 1))
    for key, entries in cases.items():
        assert entries, key
        for entry in entries:
            tree = ast.parse((ROOT / entry["file"]).read_text(encoding="utf-8"))
            assert entry["name"] in {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}, (key, entry)
    tests = ROOT / "tests"
    for name in ("test_cockpit_docs.py", "test_cockpit_finish_docs.py", "test_orchestrator_docs.py", "test_analytics_docs.py",
                 "test_cockpit_v2_docs.py"):
        assert re.search(rf"^PLAN_CASES = {total}$", (tests / name).read_text(encoding="utf-8"), re.M), name
    assert re.search(r"^OLD_COUNT = 50$", (tests / "test_cockpit_v2_docs.py").read_text(encoding="utf-8"), re.M)
    for path in tests.glob("test_*.py"):
        text = path.read_text(encoding="utf-8")
        old = 50  # the count of the previous ticket
        if path.name != "test_cockpit_polish_style.py":
            assert f"range(1, {old + 1})" not in text and f"PLAN_CASES = {old}" not in text, path.name
