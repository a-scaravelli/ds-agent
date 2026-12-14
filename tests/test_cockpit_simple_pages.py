"""Ticket 34: the secondary pages (runs table, Live, Models, Features), the markup contract and the style rules
(cases 22, 23, 24, 25, 35, 36)."""

import json
import re

import pytest
from cockpit_v2_helpers import write_describe
from markup_contract import FIXTURE, current
from polish_helpers import (
    APP_CSS,
    OWN_CSS,
    OWN_JS,
    TEMPLATES,
    TOKENS,
    colours,
    contrast,
    media_block,
    strip_comments,
)
from simple_helpers import (
    PREFIX,
    SLUG,
    THREE_ROUNDS,
    build_runs,
    get,
    html,
    main_view,
    never_started,
    one_run,
    served,
    write_importance,
)

from kaggle_agent.web import glossary

THREE_RUNS = [{"id": "t-1", "state": "STOPPED", "attempts": THREE_ROUNDS},
              {"id": "t-2", "state": "ITERATING", "attempts": THREE_ROUNDS[:5]},
              {"id": "t-3", "state": "AWAITING_GUIDANCE", "attempts": THREE_ROUNDS[:2]}]
NEW_TEMPLATES = ("run.html", "_run_where.html", "_run_ideas.html", "_run_winner.html", "_run_history.html",
                 "_run_controls.html", "_run_decision.html", "_details_links.html", "_details_nav.html")


# 22
def test_the_runs_table_has_at_most_six_columns_one_word_status_and_no_horizontal_scroll(tmp_path):
    folder, root = served(tmp_path, THREE_RUNS)
    page = html(root, "/runs")
    table = re.search(r'<table id="runs-table".*?</table>', page, re.S).group(0)
    head = re.search(r"<thead>(.*?)</thead>", table, re.S).group(1)
    assert 1 <= len(re.findall(r"<th\b", head)) <= 6
    rows = re.findall(r"<tr data-status.*?</tr>", table, re.S)
    assert len(rows) == 3
    for row in rows:
        cells = re.findall(r"<td\b.*?</td>", row, re.S)
        assert len(cells) <= 6
        status = cells[1]
        assert "<br" not in status and len(re.sub(r"<[^>]+>", "", status).split()) == 1, status
        assert re.search(r"\d(\.\d)?%", cells[3])  # the best result is a percentage
    assert re.findall(r"<b>Run (\d)</b>", page) == ["1", "2", "3"] or all(f"Run {n}" in page for n in (1, 2, 3))
    for words in ("Chosen by the program (strict bar)", "With a chosen attempt", "sealed", "±"):
        assert words not in main_view(page)
    container = re.search(r'<div class="table-fit">', page)
    assert container and not re.search(r"\.table-fit[^{]*\{[^}]*overflow-x", APP_CSS)
    assert "table-layout: fixed" in APP_CSS


# 23
def test_the_live_step_boxes_are_wide_with_the_label_above_the_value_and_the_structure_is_kept(tmp_path):
    folder, root = one_run(tmp_path)
    page = html(root, "/live")
    template = (TEMPLATES / "live.html").read_text(encoding="utf-8")
    for name in ("time", "calls", "result"):
        assert f'data-d="{name}"' in template
    assert re.search(r"<dt>Time</dt><dd data-d=\"time\">.*<dt>Model calls</dt><dd data-d=\"calls\">.*<dt>Result</dt><dd data-d=\"result\">", template, re.S)
    assert re.search(r"\.flow-detail dl\.facts \{[^}]*grid-template-columns: minmax\(0, 1fr\)", APP_CSS)  # one column: label above
    assert re.search(r"\.flow-detail \{[^}]*min-width: 18rem", APP_CSS) and re.search(r"\.flow-step\.is-open \{[^}]*grid-column: 1 / -1", APP_CSS)
    assert "flow-step" in page and "data-d=" in page
    details = html(root, "/")
    assert f'href="{PREFIX}/live"' in details and get(root, "/live").status_code == 200


# 24
def test_the_same_model_written_in_different_ways_is_one_row(tmp_path):
    names = ("XGBClassifier", "XGBClassifier gradient boosted trees", "xgbclassifier", "XGBoost")
    attempts = (("t-base", 0, 0.78, "majority"),
                ("t-1-R1-c1", 1, 0.80, names[0]), ("t-1-R1-c2", 1, 0.82, names[1]), ("t-1-R1-c3", 1, 0.79, "LightGBM"),
                ("t-1-R2-c1", 2, 0.84, names[2]), ("t-1-R2-c2", 2, 0.83, names[3]), ("t-1-R2-c3", 2, 0.81, "lightgbm"))
    folder, root = one_run(tmp_path, attempts=attempts, state="STOPPED")
    assert len({glossary.family_key(n) for n in names}) == 1 and glossary.family_key(names[0]) == "xgboost"
    assert glossary.family_slug(names[0]) == glossary.family_slug(names[1]) or glossary.family_key(names[0]) == glossary.family_key(names[1])
    page = html(root, "/cycles/t-1/models")
    table = re.search(r'<table id="models-table".*?</table>', page, re.S).group(0)
    rows = re.findall(r"<tbody>(.*?)</tbody>", table, re.S)[0]
    lines = re.findall(r"<tr>.*?</tr>", rows, re.S)
    xgb = [r for r in lines if "XGBoost" in r]
    assert len(xgb) == 1 and len(lines) == 3  # XGBoost, LightGBM and the majority baseline
    assert re.search(r'<td class="num">4\b', xgb[0]) and "84%" in xgb[0]
    assert len([r for r in lines if "LightGBM" in r]) == 1


# 25
def test_the_features_page_has_two_parts_and_never_suggests_the_second_is_the_full_list(tmp_path):
    eight = ["Age", "Fare", "Sex", "Pclass", "Embarked", "SibSp", "Parch", "Cabin"]
    features = {"t-1-R1-c1": ["Age", "Fare", "Sex"], "t-1-R1-c2": ["Age", "Fare"],
                "t-1-R2-c1": eight, "t-1-R3-c1": eight, "t-1-R3-c2": ["Age", "Fare", "Sex"]}
    folder, root = one_run(tmp_path, state="STOPPED", features=features)
    write_importance(folder, "t-1-R3-c1-b", [("Age", 0.30), ("Fare", 0.20), ("Sex", 0.40)])
    page = html(root, "/cycles/t-1/features")
    used = re.search(r'<section class="panel" id="features-used".*?</section>\s*(?=<section class="panel" id="group-effects")', page, re.S)
    assert used and "<h2 id=\"used-h\">Features used</h2>" in page
    lines = re.findall(r"<li><span>(\w+)", used.group(0))
    assert set(lines) == set(eight) and len(lines) == 8
    assert "weight 44%" in used.group(0) and "weight not measured" in used.group(0)
    groups = page[page.index('id="group-effects"'):]
    assert "What each group changes" in groups and 'id="groups-rule"' in groups
    assert "not the whole list" in groups and "some attempts used and others did not" in groups
    assert "full list" not in groups.replace("not the whole list", "")
    # nothing comparable: one attempt, no group differs
    folder2, root2 = one_run(tmp_path / "b", state="STOPPED", attempts=THREE_ROUNDS[:2], features={"t-1-R1-c1": ["Age", "Fare"]})
    page2 = html(root2, "/cycles/t-1/features")
    assert "Not enough to compare" in page2 or "No group can be compared yet" in page2


# 35
def test_the_markup_contract_is_additive_and_the_moved_controls_are_in_the_run_page():
    recorded = json.loads(FIXTURE.read_text(encoding="utf-8"))
    now = current()
    assert set(recorded) <= set(now)
    for name, expected in recorded.items():
        for key in ("attributes", "classes", "controls"):
            missing = set(expected[key]) - set(now[name][key])
            assert not missing, (name, key, sorted(missing))
    # what left settings.html on purpose is in run.html through its includes
    run = now["run.html"]
    for key in ("attributes", "classes", "controls"):
        left = set(json.loads(FIXTURE.read_text(encoding="utf-8")).get("run_control.html", {}).get(key, []))
        assert left <= set(now["run_control.html"][key])  # the old partial stays on disk, unchanged
    ids = {"id=state-badge", "id=run-buttons", "id=stop-dialog", "id=stop-go", "id=run-message", "id=auto-resume"}
    assert ids <= set(run["attributes"]) | set(now["_run_controls.html"]["attributes"]) | set(now["_run_where.html"]["attributes"])
    assert not ids & set(now["settings.html"]["attributes"])


# 36
URLS = ("/", "/overview", "/runs", "/live", "/decisions", "/settings", "/setup", "/audit", "/history",
        "/cycles/t-1", "/cycles/t-1/rounds", "/cycles/t-1/attempts", "/cycles/t-1/models", "/cycles/t-1/features",
        "/cycles/t-1/report", "/cycles/t-1/traces", "/cycles/t-1/guidance", "/cycles/t-1/bundle",
        "/cycles/t-1/submission", "/cycles/t-1/gap", "/runs/t-1/compare")


def test_every_page_answers_in_both_themes_and_the_new_style_rules_hold(tmp_path):
    folder, root = one_run(tmp_path, state="STOPPED")
    for path in URLS:
        response = get(root, path)
        assert response.status_code in (200, 302), (path, response.status_code)
        if response.status_code == 200:
            text = response.get_data(as_text=True)
            assert 'id="theme-toggle"' in text and "static/css/tokens.css" in text, path  # light and dark are CSS tokens
    never = never_started(tmp_path / "n")[1]
    for path in ("/", "/overview", "/settings", "/runs", "/live"):
        assert get(never, path).status_code in (200, 302), path
    light, dark = colours()
    for mode, palette in (("light", light), ("dark", dark)):
        for n in range(1, 7):
            assert contrast(palette[f"--series-{n}"], palette["--chart-bg"]) >= 3.0, (mode, n)
        for pair in (("--text", "--surface"), ("--text-muted", "--surface"), ("--text-muted", "--bg"), ("--accent-deep", "--bg")):
            assert contrast(palette[pair[0]], palette[pair[1]]) >= 4.5, (mode, pair)
    for name in NEW_TEMPLATES:
        text = (TEMPLATES / name).read_text(encoding="utf-8")
        assert not re.search(r"\sstyle\s*=", text) and not re.search(r"https?://", text), name
    css = strip_comments(APP_CSS)
    assert not re.findall(r"#[0-9a-fA-F]{3,8}\b", css.replace("&#", ""))  # colours live in tokens.css only
    reduced = media_block(APP_CSS, "@media (prefers-reduced-motion: reduce)")
    outside = css.replace(reduced, "")
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*transition:[^{}]*)\}", outside):
        if re.search(r"(run-block|run-|winner|weight|idea|details-chip|lookup|wide-field)", selector):
            assert "animation: none" in reduced or "transition: none" in reduced, selector
    for path in OWN_JS:
        assert "eval(" not in path.read_text(encoding="utf-8") and "https://" not in strip_comments(path.read_text(encoding="utf-8"))
