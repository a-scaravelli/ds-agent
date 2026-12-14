"""Ticket 31, cases 29 to 32: the Overview tab (KPI cards in plain words, score line, matrix and its links)."""

import re

from cockpit_v2_helpers import ALPHA, one_project

from kaggle_agent.web import charts


def _run(tmp_path, **kwargs):
    folder, r = one_project(tmp_path, "STOPPED", **kwargs)
    return folder, r


# 29
def test_the_kpi_cards_say_the_result_in_plain_words(tmp_path):
    folder, r = _run(tmp_path)
    html = r.text("/p/proj/overview")
    cards = dict(re.findall(r'data-kpi="(\w+)"><div class="label">[^<]*</div><div class="value">([^<]*)<', html))
    assert cards["best"] == "Accuracy 84%" and cards["baseline"] == "Accuracy 60%"
    assert cards["attempts"] == "5" and cards["model"] == "XGBoost" and "Kept apart until the end" in cards["holdout"]
    assert "higher is better" in html and "roc_auc" not in html and "xgboost" not in html.replace("/xgboost", "")
    body = r.get("/p/proj/api/runs/alpha-1/overview").get_json()["data"]
    assert body["kpis"]["best"]["value"] == 0.84 and body["kpis"]["direction"] == "max"


def test_a_lower_is_better_metric_and_a_best_attempt_without_describe(tmp_path):
    attempts = (("l-base", 0, 0.50, "linear"), ("l1", 1, 0.30, "lightgbm"), ("l2", 1, 0.20, "lightgbm"))
    folder, r = _run(tmp_path, attempts=attempts, metric="rmse", direction="minimize", described=False)
    html = r.text("/p/proj/overview")
    assert "lower is better" in html and "Not described for this run" in html
    k = r.get("/p/proj/api/runs/alpha-1/overview").get_json()["data"]["kpis"]
    assert k["best"]["value"] == 0.20 and k["model"]["described"] is False


# 30
def test_the_line_chart_has_the_scores_the_best_so_far_and_the_baseline(tmp_path):
    folder, r = _run(tmp_path)
    series = r.get("/p/proj/api/runs/alpha-1/overview").get_json()["data"]["series"]
    assert [p["score"] for p in series] == [0.60, 0.80, 0.84, 0.82, None]
    assert [p["best_so_far"] for p in series] == [0.60, 0.80, 0.84, 0.84, 0.84]
    assert [p["failed"] for p in series] == [False, False, False, False, True]
    html = r.text("/p/proj/overview")
    assert 'data-chart="line"' in html and 'class="chart-best-path chart-draw"' in html and 'class="chart-baseline-line"' in html  # ticket 32: + draw-in class
    assert 'class="chart-failed-mark"' in html and "Table of the same numbers" in html and "<figcaption>" in html
    assert "baseline Accuracy 60%" in html or "baseline 60%" in html
    assert charts.best_so_far([1, None, 0.5, 3], "max") == [1, 1, 1, 3]
    assert charts.best_so_far([1, None, 0.5, 3], "min") == [1, 1, 0.5, 0.5]


# 31
def test_the_matrix_has_the_best_score_per_family_and_round_and_a_legend(tmp_path):
    folder, r = _run(tmp_path)
    m = r.get("/p/proj/api/runs/alpha-1/matrix").get_json()["data"]
    assert [c["label"] for c in m["columns"]] == ["Setup", "Round 1", "Round 2"]
    cells = {row["name"]: [c and c["score"] for c in row["cells"]] for row in m["rows"]}
    assert cells["LightGBM"] == [None, 0.80, 0.82] and cells["XGBoost"] == [None, 0.84, None]
    assert cells["Linear model"] == [0.60, None, None]
    best = [(row["name"], c) for row in m["rows"] for c in row["cells"] if c and c["best"]]
    assert len(best) == 1 and best[0][0] == "XGBoost"
    steps = {row["name"]: [c and c["step"] for c in row["cells"]] for row in m["rows"]}
    assert steps["XGBoost"][1] == 5 and steps["Linear model"][0] == 1 and steps["LightGBM"][1] <= steps["XGBoost"][1] and steps["LightGBM"][1] > steps["Linear model"][0]
    html = r.text("/p/proj/overview")
    assert 'data-chart="matrix"' in html and 'class="heat-empty"' in html and ">-</td>" in html
    assert "&#9733;" in html or "★" in html
    assert "Worse" in html and "Better" in html and "darker" in html.lower()


def test_the_heat_step_is_monotone_with_quality_in_both_directions():
    ups = [charts.heat_step(v, 0.0, 1.0, "max") for v in (0.0, 0.25, 0.5, 0.75, 1.0)]
    downs = [charts.heat_step(v, 0.0, 1.0, "min") for v in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert ups == sorted(ups) and ups[0] == 1 and ups[-1] == 5
    assert downs == sorted(downs, reverse=True) and downs[0] == 5 and downs[-1] == 1
    assert charts.heat_step(0.3, 0.3, 0.3) == 5


def test_a_lower_is_better_matrix_darkens_the_lower_score(tmp_path):
    attempts = (("l-base", 0, 0.50, "linear"), ("l1", 1, 0.30, "lightgbm"), ("l2", 2, 0.20, "xgboost"))
    folder, r = _run(tmp_path, attempts=attempts, metric="rmse", direction="minimize")
    m = r.get("/p/proj/api/runs/alpha-1/matrix").get_json()["data"]
    steps = {row["name"]: [c for c in row["cells"] if c][0] for row in m["rows"]}
    assert steps["XGBoost"]["best"] and steps["XGBoost"]["step"] == 5 and steps["Linear model"]["step"] == 1


def test_empty_one_round_and_no_registry_overviews_answer_200(tmp_path):
    folder, r = _run(tmp_path, attempts=())
    assert "Back to Run" in r.text("/p/proj/overview")  # ticket 34: a run with no result is not finished, Results points back to Run
    folder2, r2 = _run(tmp_path / "b", attempts=(("only", 0, 0.7, "lightgbm"),))
    assert "LightGBM" in r2.text("/p/proj/overview")


# 32
def test_a_matrix_cell_opens_that_model_in_the_runs_tab(tmp_path):
    folder, r = _run(tmp_path, attempts=ALPHA + (("a5", 2, 0.70, None),))
    html = r.text("/p/proj/overview")
    links = re.findall(r'<td class="heat-\d[^"]*"><a href="([^"]+)"', html)
    assert "/p/proj/cycles/alpha-1/models/xgboost" in links and "/p/proj/cycles/alpha-1/models/not-described" in links
    for href in set(links):
        page = r.text(href)
        assert "One column per attempt" in page
    assert "a2" in r.text("/p/proj/cycles/alpha-1/models/xgboost")
    assert "a5" in r.text("/p/proj/cycles/alpha-1/models/not-described")
