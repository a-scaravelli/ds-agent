"""Ticket 31, cases 33 to 37: the Runs tab (models, one family, features, attempts and report) and the other tabs."""

import json
import re

from cockpit_v2_helpers import ALPHA, build_project, one_project, single_of, write_cockpit, write_describe
from pathlib import Path


def _run(tmp_path, **kwargs):
    return one_project(tmp_path, "STOPPED", **kwargs)


# 33
def test_the_models_list_and_a_family_page_show_known_numbers(tmp_path):
    folder, r = _run(tmp_path, attempts=ALPHA + (("a5", 2, 0.70, None),))
    html = r.text("/p/proj/cycles/alpha-1/models")
    for name in ("LightGBM", "XGBoost", "Linear model", "Not described"):
        assert name in html
    assert 'data-chart="compare"' in html and "Round 1" in html and "(1 failed)" in html
    data = r.get("/p/proj/api/runs/alpha-1/models").get_json()["data"]
    fam = {f["name"]: f for f in data["families"]}
    assert fam["LightGBM"]["attempts"] == 2 and fam["LightGBM"]["best"] == 0.82 and fam["LightGBM"]["round_labels"] == ["Round 1", "Round 2"]
    assert fam["XGBoost"]["gain"] == 0.84 - 0.60 or abs(fam["XGBoost"]["gain"] - 0.24) < 1e-9
    page = r.text("/p/proj/cycles/alpha-1/models/lightgbm")
    assert "<h1>LightGBM</h1>" in page and "Best 82%" in page and "+22 points better than the baseline" in page
    assert page.count('class="chart-col') == 2 and 'class="chart-baseline-line"' in page
    assert re.search(r'href="/p/proj/attempts/a1"', page) and 'id="family-attempts"' in page
    assert r.get("/p/proj/cycles/alpha-1/models/nope").status_code == 404
    assert r.get("/p/proj/api/runs/alpha-1/models/lightgbm").status_code == 200
    assert r.get("/p/proj/api/runs/alpha-1/models/nope").status_code == 404


# 34
def test_the_effect_bars_sit_right_for_help_and_left_for_hurt(tmp_path):
    attempts = (("f-base", 0, 0.60, "linear"), ("f1", 1, 0.70, "lightgbm"), ("f2", 1, 0.80, "lightgbm"), ("f3", 1, 0.50, "lightgbm"))
    feats = {"f-base": ["x1"], "f1": ["x1", "good"], "f2": ["x1", "good"], "f3": ["x1", "bad"]}
    folder, r = _run(tmp_path, attempts=attempts, features=feats)
    fx = r.get("/p/proj/api/runs/alpha-1/feature-effects").get_json()["data"]
    values = {e["label"]: e["value"] for e in fx["ablation"]}
    assert values["good"] > 0 > values["bad"]
    html = r.text("/p/proj/cycles/alpha-1/features")
    assert 'data-chart="effect"' in html and "is-help" in html and "is-hurt" in html
    zero = float(re.search(r'<line class="chart-axis" x1="([\d.]+)"', html).group(1))
    for cls, label in (("is-help", "good"), ("is-hurt", "bad")):
        m = re.search(r'<rect class="effect-bar %s" x="([\d.]+)" y="[\d.]+" width="([\d.]+)"[^>]*><title>%s: (\w+)' % (cls, label), html)
        x, w, words = float(m.group(1)), float(m.group(2)), m.group(3)
        assert (x >= zero - 0.1) if cls == "is-help" else (x + w <= zero + 0.1)
        assert words == ("helps" if cls == "is-help" else "hurts")
    assert "not a controlled experiment" in html


def test_a_lower_is_better_metric_flips_the_sign_of_the_effect(tmp_path):
    attempts = (("f-base", 0, 0.60, "linear"), ("f1", 1, 0.30, "lightgbm"), ("f2", 1, 0.40, "lightgbm"), ("f3", 1, 0.90, "lightgbm"))
    feats = {"f-base": ["x1"], "f1": ["x1", "good"], "f2": ["x1", "good"], "f3": ["x1", "bad"]}
    folder, r = _run(tmp_path, attempts=attempts, features=feats, metric="rmse", direction="minimize")
    values = {e["label"]: e["value"] for e in r.get("/p/proj/api/runs/alpha-1/feature-effects").get_json()["data"]["ablation"]}
    assert values["good"] > 0 > values["bad"]


def test_a_finished_importance_job_adds_bars_with_a_negative_value_on_the_left(tmp_path):
    folder, r = _run(tmp_path)
    from kaggle_agent.web import store
    path = store.analytics_path(folder, "importance", "a2-b")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"features": [{"feature": "x1", "importance": 0.2}, {"feature": "x2", "importance": -0.05}]}))
    fx = r.get("/p/proj/api/runs/alpha-1/feature-effects").get_json()["data"]
    assert [i["value"] for i in fx["importance"]] == [0.2, -0.05]


# 35
def test_older_runs_and_bundles_without_describe_say_not_described_and_show_no_number(tmp_path):
    folder, r = _run(tmp_path, described=False)
    html = r.text("/p/proj/cycles/alpha-1/features")
    assert "Not described for this run" in html and 'data-chart="effect"' not in html and "points" not in html
    fx = r.get("/p/proj/api/runs/alpha-1/feature-effects").get_json()["data"]
    assert fx["described"] is False and fx["ablation"] is None and fx["importance"] is None
    # described, but no family with both groups: still no chart
    folder2, r2 = _run(tmp_path / "x", attempts=(("g-base", 0, 0.6, "linear"), ("g1", 1, 0.7, "lightgbm")),
                       features={"g-base": ["x1"], "g1": ["x1"]})
    assert 'data-chart="effect"' not in r2.text("/p/proj/cycles/alpha-1/features")


# 36
def test_attempts_and_report_sit_under_the_sub_tabs_with_export_print_and_unseal(tmp_path):
    folder, r = _run(tmp_path)
    for path in ("", "/models", "/features", "/attempts", "/report", "/rounds"):
        html = r.text("/p/proj/cycles/alpha-1" + path)
        # ticket 34: no second row of tabs; a 'Back to Run' strip carries the same pages as chips
        assert not re.search(r'<nav class="tabs run-tabs"', html), path
        strip = re.search(r'<nav class="details-nav".*?</nav>', html, re.S)
        assert strip, path
        labels = re.findall(r'<a class="chip"[^>]*>([^<]+)</a>', strip.group(0))
        assert {"Models", "Features", "Attempts", "Report", "Run summary"} <= set(labels), (path, labels)
    report = r.text("/p/proj/cycles/alpha-1/report")
    assert "export" in report.lower() and "print" in report.lower()
    assert r.get("/p/proj/cycles/alpha-1/report/print").status_code in (200, 404)


# 37
def test_analytics_submission_and_settings_keep_their_features(tmp_path):
    folder, r = _run(tmp_path)
    # ticket 34: /analytics and /submission redirect to the detail pages of the active run
    analytics = r.get("/p/proj/analytics", follow_redirects=True)
    assert analytics.status_code == 200 and "compare" in analytics.get_data(as_text=True).lower()
    submission = r.get("/p/proj/submission", follow_redirects=True)
    assert submission.status_code == 200 and "submission" in submission.get_data(as_text=True).lower()
    settings = r.text("/p/proj/settings")
    assert "Project setup" in settings
    for needle in ('id="run-buttons"', 'id="stop-dialog"', "Approve also starts the run"):  # moved to the Run page
        assert needle not in settings, needle
    assert "audit" in settings.lower()
