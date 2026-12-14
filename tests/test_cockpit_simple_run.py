"""Ticket 34: the Run page answers four questions, in order, for 0, 1 and several runs."""

import re

from simple_helpers import (
    FEATURES,
    ROUND_ONE,
    THREE_ROUNDS,
    blocks,
    controller,
    get,
    html,
    main_view,
    never_started,
    one_run,
    served,
    write_importance,
)

CODE = re.compile(r"t-1(-[A-Za-z0-9]+)*-R\d-c\d|titanic-1-R1-c1")


def _block(page: str, name: str) -> str:
    return page.split(f'data-block="{name}"')[1].split("</section>")[0]


# 7
def test_a_project_with_no_run_has_four_blocks_in_order_each_with_one_line(tmp_path):
    folder, root = never_started(tmp_path)
    page = html(root)
    assert blocks(page) == ["where", "ideas", "winner", "history"]
    for name in ("ideas", "winner", "history"):
        assert "block-empty" in _block(page, name)
    assert "Traceback" not in page and "error" not in main_view(page).lower().replace("terror", "")


# 8
def test_with_one_run_the_page_opens_that_run_with_no_list_filter_or_selector(tmp_path):
    folder, root = one_run(tmp_path, state="ITERATING", attempts=THREE_ROUNDS[:5])
    controller(root).running = True
    page = html(root)
    assert blocks(page) == ["where", "ideas", "winner", "history"]
    assert "run-picker" not in page and 'type="search"' not in page and "runs-table" not in page
    assert "Round 3 of 5" in _block(page, "where") or "Round 2 of 5" in _block(page, "where")


# 9
def test_with_three_runs_a_selector_and_one_line_per_run(tmp_path):
    cycles = [{"id": "t-1", "state": "STOPPED", "attempts": THREE_ROUNDS[:7]},
              {"id": "t-2", "state": "STOPPED", "attempts": THREE_ROUNDS[:7]},
              {"id": "t-3", "state": "ITERATING", "attempts": THREE_ROUNDS[:7]}]
    folder, root = served(tmp_path, cycles)
    page = html(root)
    assert "Run 3 of 3" in page  # the active run is the last one
    second = html(root, "/?run=t-2")
    assert "Run 2 of 3" in second
    assert 'href="/p/proj/?run=t-1"' in second and 'href="/p/proj/?run=t-3"' in second
    assert len(re.findall(r'<path class="series-line', second)) >= 2
    assert get(root, "/?run=nope").status_code == 404
    assert "Not found" in get(root, "/?run=nope").get_data(as_text=True)
    runs = html(root, "/runs")
    assert "Run 2" in runs and 'id="runs-table"' in runs
    assert 'href="/p/proj/runs"' in page  # the full table is reachable from Details


# 10
def test_question_one_is_one_line_and_one_bar_with_labels(tmp_path):
    folder, root = one_run(tmp_path, state="ITERATING", attempts=THREE_ROUNDS[:5])
    controller(root).running = True
    where = _block(html(root), "where")
    assert re.search(r"Round 2 of 5, step: models", re.sub(r"<[^>]+>", "", where))
    assert where.count("<progress") == 1
    text = main_view(html(root))
    assert "rounds done" in text and re.search(r"\b1 of 5 rounds done", text)


# 11
def test_question_two_is_three_short_lines_with_a_percentage_only_when_done(tmp_path):
    folder, root = one_run(tmp_path, state="ITERATING", attempts=ROUND_ONE)
    controller(root).running = True
    page = html(root)
    ideas = _block(page, "ideas")
    lines = re.findall(r'<li class="idea idea-(\w+)"', ideas)
    assert lines == ["done", "running", "todo"]
    assert ideas.count("83.6%") == 1 and "%" not in ideas.split('idea-running')[1].split("</li>")[0].split("idea-score")[1]
    assert "XGBoost with Age, Fare, Sex" in ideas
    assert not CODE.search(main_view(page))


def _with_weights(tmp_path, rows, status="done"):
    attempts = (("t-base", 0, 0.78, "majority"), ("t-1-R1-c1", 1, 0.84, "xgboost"), ("t-1-R1-c2", 1, 0.80, "linear"),
                ("t-1-R1-c3", 1, 0.79, "linear"))
    features = {"t-1-R1-c1": ["Age", "Fare", "Sex", "Pclass", "Embarked"]}
    folder, root = one_run(tmp_path, state="AWAITING_GUIDANCE", attempts=attempts, features=features)
    if rows is not None:
        write_importance(folder, "t-1-R1-c1-b", rows, status=status)
    return folder, root


# 12
def test_question_three_is_one_card_with_weights_sorted_and_the_difference_from_the_baseline(tmp_path):
    folder, root = _with_weights(tmp_path, [("Age", 0.04), ("Fare", 0.02), ("Sex", 0.12), ("Pclass", 0.01),
                                            ("Ticket", 0.01)])
    page = html(root)
    winner = _block(page, "winner")
    assert winner.count('class="card winner-card"') == 1
    assert "XGBoost" in winner and ">84%<" in winner and "+6 points over the simple baseline" in winner
    labels = re.findall(r'<text class="chart-tick" x="[\d.]+" y="[\d.]+" text-anchor="end">([^<]+)</text>', winner)
    assert labels == ["Sex", "Age", "Fare", "Pclass", "Ticket"]  # largest first; the extra column is still a bar
    widths = [float(w) for w in re.findall(r'class="weight-bar" x="[\d.]+" y="[\d.]+" width="([\d.]+)"', winner)]
    assert widths == sorted(widths, reverse=True)
    assert "Used, weight not measured: Embarked" in winner
    for n, broken in enumerate((None, [])):
        folder2, root2 = _with_weights(tmp_path / f"b{n}", broken)
        text = html(root2)
        assert "weights of the features are not available" in text and "Age, Fare, Sex, Pclass, Embarked" in text
    folder3, root3 = _with_weights(tmp_path / "c", [], status="not_available")
    assert "not available" in html(root3)


# 13
def test_question_four_is_a_line_chart_with_a_dashed_baseline_and_one_line_per_run(tmp_path):
    folder, root = one_run(tmp_path, state="AWAITING_GUIDANCE")
    page = html(root)
    history = _block(page, "history")
    assert len(re.findall(r'<circle class="series-dot', history)) == 3  # one point per round
    assert 'class="chart-baseline-line"' in history and "simple baseline" in history
    assert len(re.findall(r'<path class="series-line', history)) == 1
    cycles = [{"id": "t-1", "state": "STOPPED", "attempts": THREE_ROUNDS},
              {"id": "t-2", "state": "STOPPED", "attempts": THREE_ROUNDS[:7]}]
    folder2, root2 = served(tmp_path / "two", cycles)
    two = _block(html(root2), "history")
    assert len(re.findall(r'<path class="series-line', two)) == 2
    assert "Run 1" in two and "Run 2" in two
    assert "style=" not in two and not re.search(r'(fill|stroke)="#', two)


# 37
def test_the_page_follows_the_run_only_while_it_is_running(tmp_path):
    folder, root = one_run(tmp_path, state="ITERATING", attempts=THREE_ROUNDS[:4])
    controller(root).running = True
    running = html(root)
    assert 'hx-trigger="every 5s"' in running and "hx-select=\"#run-view\"" in running
    folder2, root2 = one_run(tmp_path / "w", state="AWAITING_GUIDANCE", attempts=THREE_ROUNDS[:4])
    waiting = html(root2)
    assert "hx-trigger" not in waiting and "hx-select" not in waiting
    folder3, root3 = never_started(tmp_path / "n")
    assert "hx-trigger" not in html(root3)
