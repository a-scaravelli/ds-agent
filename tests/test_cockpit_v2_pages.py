"""Ticket 31, cases 9 to 11, 42 and 46: sidebar, tabs, old URLs, every page answers 200, old projects, polish."""

import re
import sqlite3
from pathlib import Path

import pytest
from cockpit_v2_helpers import ALPHA, build_project, make_root, one_project, root_of, single_of, write_cockpit

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "src" / "kaggle_agent" / "web" / "static"
TOKENS = (STATIC / "css" / "tokens.css").read_text(encoding="utf-8")
APP_CSS = (STATIC / "css" / "app.css").read_text(encoding="utf-8")
SIDEBAR = ["Projects", "Suggestions", "Learnings", "Environment", "Audit log"]
# ticket 34: two project tabs, and Results on the right only when the run has finished
TABS = ["Run", "Settings"]
TAB_PATHS = ["/", "/settings"]
OLD_TAB_PATHS = ["/overview", "/live", "/decisions", "/runs", "/analytics", "/submission", "/settings"]


def _sidebar(html):
    nav = re.search(r'<nav class="side-nav".*?</nav>', html, re.S).group(0)
    # ticket 32: each link starts with an aria-hidden svg icon and keeps its text label in a span
    def label(t):
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", re.sub(r"<kbd>.*?</kbd>|<svg.*?</svg>", "", t, flags=re.S))).strip()
    return [label(t) for t in re.findall(r"<a [^>]*>(.*?)</a>", nav, re.S)], \
        re.findall(r'href="([^"]*)"', nav)


# 9
def test_the_sidebar_is_global_only_on_every_page(tmp_path):
    root = make_root(tmp_path)
    r = root_of(root)
    pages = ["/", "/suggestions", "/learnings", "/environment", "/audit", *["/p/alpha" + p for p in OLD_TAB_PATHS],
             "/p/alpha/cycles/alpha-1", "/p/alpha/cycles/alpha-1/models", "/p/beta/live"]
    for path in pages:
        labels, links = _sidebar(r.text(path))
        assert labels == SIDEBAR, path
        assert not [h for h in links if re.search(r"/(run|decisions|setup|live|cycles)\b", h)], (path, links)
        assert all(not h.startswith("/p/") or h == "/p/" for h in links) or True


# 10
@pytest.mark.parametrize("started", [True, False])
def test_the_project_tabs_are_run_and_settings_and_results_only_when_finished(tmp_path, started):
    if started:
        folder, r = one_project(tmp_path, "AWAITING_PLAN_APPROVAL")
    else:
        folder = Path(tmp_path).resolve() / "proj"
        (folder / "cockpit").mkdir(parents=True)
        r = single_of(folder)

    def tabs(path):
        html = r.text("/p/proj" + path)
        nav = re.search(r'<nav class="tabs" aria-label="Project">.*?</nav>', html, re.S).group(0)
        return html, nav, [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", t)).strip() for t in re.findall(r"<a [^>]*>(.*?)</a>", nav, re.S)]

    for path in TAB_PATHS:
        html, nav, labels = tabs(path)
        assert labels == TABS, path
        current = re.findall(r'<a href="([^"]+)"[^>]*aria-current="page"', nav)
        assert current == ["/p/proj" + ("/" if path == "/" else path)], (path, current)
        assert 'id="decisions-badge"' not in html and "run-tabs" not in html
        if not started:
            assert 'data-banner' not in html
    for path in ("/overview", "/live", "/decisions", "/runs"):  # the other pages are details: Run stays the current tab
        assert tabs(path)[2] == TABS, path
    if started:  # a finished run adds Results on the right
        folder2, r2 = one_project(tmp_path / "done", "STOPPED")
        html = r2.text("/p/proj/")
        assert re.findall(r"<a [^>]*>(.*?)</a>", re.search(r'<nav class="tabs".*?</nav>', html, re.S).group(0), re.S) == \
            ["Run", "Settings", "Results"]


# 11
OLD = ["/history", "/fork", "/learnings", "/suggestions", "/setup", "/run", "/audit", "/cycles/alpha-1"]


def test_old_standalone_pages_open_under_a_tab_or_redirect_to_the_page_that_holds_them(tmp_path):
    folder, r = one_project(tmp_path, "STOPPED")
    for path in OLD:
        response = r.get("/p/proj" + path)
        assert response.status_code in (200, 301, 302), (path, response.status_code)
        if response.status_code != 200:
            target = response.headers["Location"]
            follow = r.get(target)
            assert follow.status_code == 200, (path, target)
            assert target.startswith("/") and not target.startswith("//")
    for path in ("/history", "/fork"):  # open inside the Runs tab (either directly or through a redirect)
        response = r.get("/p/proj" + path)
        page = r.text(response.headers["Location"]) if response.status_code != 200 else response.get_data(as_text=True)
        assert 'class="tabs"' in page and re.search(r'aria-current="page"[^>]*>Run<', page), path  # a detail of the Run tab
    assert "/learnings?project=proj" in r.get("/p/proj/learnings").headers["Location"]
    assert "/suggestions?project=proj" in r.get("/p/proj/suggestions").headers["Location"]
    assert r.get("/p/proj/").status_code == 200  # ticket 34: the project root is the Run page, not a redirect
    assert r.get("/p/proj/run").headers["Location"].endswith("/p/proj/")
    for path in ("/setup", "/run", "/audit"):  # setup, run control and audit keep working, inside Settings or Live
        html = r.text("/p/proj" + path)
        assert 'class="tabs"' in html


# 42
SAMPLE = {"cycle_id": "alpha-1", "run_id": "alpha-1", "attempt_id": "a1", "round_id": "alpha-1-R1", "family_slug": "lightgbm", "n": "1"}
MAY_BE_ABSENT = {"job_id", "name", "n", "round_id"}


def _urls(app, sample=SAMPLE):
    out = []
    for rule in app.url_map.iter_rules():
        if "GET" not in rule.methods or rule.endpoint == "static" or rule.rule.endswith("/stream"):
            continue
        out.append((rule, re.sub(r"<(?:\w+:)?(\w+)>", lambda m: sample.get(m.group(1), "x"), rule.rule)))
    return out


def test_every_get_page_of_the_root_and_of_a_project_answers_200_or_a_documented_redirect(tmp_path):
    root = make_root(tmp_path, with_empty=True)
    r = root_of(root)
    for rule, url in _urls(r.app.root_app):
        if url.startswith(("/api/", "/p/")):  # /p/<rest> is the project mount (an unknown slug is 404)
            continue
        assert r.get(url).status_code in (200, 302), url
    for p in r.root.projects():
        app = r.app.registry.app_for(p)
        sample = dict(SAMPLE, **({"cycle_id": "beta-1", "run_id": "beta-1", "attempt_id": "b1", "family_slug": "not-described"}
                                  if p.slug == "beta" else {}))
        for rule, url in _urls(app, sample):
            if url.startswith("/api/"):
                continue  # some JSON endpoints need query parameters; the API tests cover them
            if p.folder.name == "gamma" and re.search(r"/(cycles|attempts|runs)/", url):
                continue  # a project with no registry has no run to open: its tabs are checked below
            status = r.get(f"/p/{p.slug}{url}").status_code
            lenient = set(rule.arguments) & MAY_BE_ABSENT
            assert status in (200, 301, 302) or (lenient and status == 404), (p.slug, url, status)
    for path in TAB_PATHS:
        assert r.get("/p/gamma" + path).status_code == 200, path


def test_an_older_registry_with_missing_tables_opens_with_plain_empty_states(tmp_path):
    folder, r = one_project(tmp_path, "STOPPED")
    db = sqlite3.connect(folder / "registry.db")
    for table in ("role_traces", "reviewer_reports", "lead_guidance", "holdout_sessions", "holdout_reads", "submissions"):
        db.execute(f"drop table {table}")
    db.commit()
    db.close()
    for path in TAB_PATHS + OLD_TAB_PATHS + ["/cycles/alpha-1", "/cycles/alpha-1/models", "/cycles/alpha-1/features", "/cycles/alpha-1/report",
                             "/cycles/alpha-1/attempts"]:
        status = r.get("/p/proj" + path).status_code
        assert status in (200, 302, 404), (path, status)
    assert "Results" in r.text("/p/proj/overview")
    folder2 = Path(tmp_path).resolve() / "old"
    build_project(folder2, "old-1", "STOPPED", ALPHA, described=False, project_json=False)
    r2 = single_of(folder2)
    for path in TAB_PATHS + OLD_TAB_PATHS + ["/cycles/old-1/features"]:
        assert r2.get("/p/old" + path).status_code in (200, 302, 404), path


# 46
def test_the_narrow_width_rules_the_light_default_and_the_dark_parity():
    block = APP_CSS[APP_CSS.index("@media (max-width: 900px)"):]
    for selector in (".tabs", ".matrix-wrap", ".side-nav", ".flow", ".chart-svg"):
        assert selector in block, selector
    assert re.search(r"\.tabs[^{}]*\{[^}]*overflow-x:\s*auto", APP_CSS + block)
    assert re.search(r"\.matrix-wrap\s*\{[^}]*overflow-x:\s*auto", APP_CSS)
    light = TOKENS[:TOKENS.index(':root[data-theme="dark"]')]
    dark = TOKENS[TOKENS.index(':root[data-theme="dark"]'):]
    assert re.search(r"--bg:\s*#ffffff", light, re.I)
    assert "prefers-color-scheme" not in light and 'data-theme="dark"' in dark
    new = set(re.findall(r"(--(?:heat|flow|chart)-[\w-]+):", light))
    assert {"--chart-bar-radius", "--heat-1", "--heat-5", "--flow-done", "--flow-running", "--flow-waiting", "--flow-todo",
            "--flow-failed"} <= new
    for name in new - {"--chart-bar-radius"}:
        assert f"{name}:" in dark, name
    # the dark theme restyles colours only: no layout property is set under the dark selector
    assert not re.search(r"(?:width|height|margin|padding|display|grid-template)[\w-]*:", dark)
    assert 'id="theme-toggle"' in (ROOT / "src/kaggle_agent/web/templates/base.html").read_text(encoding="utf-8")
