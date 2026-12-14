"""Ticket 34: the tabs of a project, the Details section, the old tabs that redirect, a project that never ran."""

import re

import pytest
from simple_helpers import (
    PREFIX,
    SLUG,
    blocks,
    controller,
    get,
    html,
    never_started,
    one_run,
    served,
    set_state,
    tab_labels,
    THREE_ROUNDS,
    write_exit,
    write_last_run,
)

from kaggle_agent.web import app as app_module  # noqa: F401  (the url_map is read from the dispatcher below)

DETAIL_URLS = ("/cycles/{r}/rounds", "/cycles/{r}/traces", "/cycles/{r}/guidance", "/cycles/{r}/bundle",
               "/runs/{r}/compare", "/cycles/{r}/submission", "/cycles/{r}/gap", "/cycles/{r}/models",
               "/cycles/{r}/features", "/cycles/{r}/attempts", "/cycles/{r}/report", "/live", "/decisions", "/runs",
               "/history")

# every rule of the project app before ticket 34 (recorded): none may disappear
RECORDED_RULES = {
    "/", "/overview", "/runs", "/live", "/decisions", "/run", "/settings", "/setup", "/analytics", "/submission",
    "/environment", "/audit", "/suggestions", "/cycles/<path:cycle_id>", "/cycles/<path:cycle_id>/rounds",
    "/cycles/<path:cycle_id>/attempts", "/cycles/<path:cycle_id>/traces", "/cycles/<path:cycle_id>/report",
    "/cycles/<path:cycle_id>/guidance", "/cycles/<path:cycle_id>/models", "/cycles/<path:cycle_id>/features",
    "/cycles/<path:cycle_id>/models/<family_slug>", "/attempts/<path:attempt_id>",
}


def _states(tmp_path, state):
    folder, root = one_run(tmp_path, state=state)
    return folder, root


# 1
def test_a_project_that_never_ran_has_two_tabs_a_big_start_and_four_placeholder_blocks(tmp_path):
    folder, root = never_started(tmp_path)
    page = html(root)
    assert tab_labels(page) == ["Run", "Settings"]
    assert blocks(page) == ["where", "ideas", "winner", "history"]
    assert "This project has not run yet" in page
    assert re.search(r'<button[^>]*class="primary big"[^>]*data-post="[^"]*run/start[^"]*"[^>]*>Start</button>', page)
    assert "Results" not in tab_labels(page)
    assert "Pause" not in page.split('id="run-buttons"')[1].split("</div>")[0]


# 2
def test_the_tabs_while_a_run_is_going_have_no_second_row(tmp_path):
    folder, root = _states(tmp_path, "ITERATING")
    controller(root).running = True
    for path in ("/", "/settings"):
        page = html(root, path)
        assert tab_labels(page) == ["Run", "Settings"]
        assert "run-tabs" not in page
        for word in ("Results", "Live", "Decisions", "Runs", "Analytics", "Submission"):
            assert word not in tab_labels(page)


# 3
@pytest.mark.parametrize("state,kind", [("AWAITING_PLAN_APPROVAL", "waiting"), ("AWAITING_GUIDANCE", "waiting"),
                                        ("AWAITING_REVIEW", "waiting"), ("ITERATING", "paused"),
                                        ("ITERATING", "suspended"), ("ITERATING", "failed")])
def test_the_tabs_while_waiting_paused_suspended_or_failed_are_run_and_settings(tmp_path, state, kind):
    folder, root = _states(tmp_path, state)
    if kind == "paused":
        write_exit(folder, 14)
    elif kind == "suspended":
        write_exit(folder, 11)
    elif kind == "failed":
        write_exit(folder, 13)
    page = html(root)
    assert tab_labels(page) == ["Run", "Settings"]


# 4
def test_results_appears_only_when_finished_and_sits_on_the_right(tmp_path):
    folder, root = _states(tmp_path / "done", "STOPPED")
    write_exit(folder, 0)
    page = html(root)
    assert tab_labels(page) == ["Run", "Settings", "Results"]
    results = html(root, "/overview")
    assert "<h1>Results</h1>" in results and 'id="details"' in results
    folder2, root2 = _states(tmp_path / "going", "ITERATING")
    assert "Results" not in tab_labels(html(root2))
    other = html(root2, "/overview")
    assert "Back to Run" in other and f'href="{PREFIX}/"' in other


# 5
def test_the_detail_pages_hang_under_one_closed_details_section(tmp_path):
    folder, root = _states(tmp_path, "STOPPED")
    write_exit(folder, 0)
    for path in ("/", "/overview"):
        page = html(root, path)
        assert page.count('<details id="details"') == 1
        section = page.split('<details id="details"')[1].split("</details>")[0]
        assert " open" not in section.split(">")[0]
        links = re.findall(r'href="([^"]+)"', section)
        for label in ("Rounds", "LLM trace", "Guidance history", "Bundle and predict", "Compare and history",
                      "Submission and gap", "Models", "Features", "Attempts", "Report", "Analytics", "Live",
                      "Decisions and limits", "All runs"):
            assert f">{label}<" in section, label
        assert len(links) >= 14
    for template in DETAIL_URLS:
        path = template.format(r="t-1")
        response = get(root, path)
        assert response.status_code in (200,), (path, response.status_code)
    page = html(root, "/cycles/t-1/models")
    assert "Back to Run" in page and "run-tabs" not in page
    assert page.count('aria-label="Project"') == 1


# 6
def test_the_old_project_tabs_redirect_and_no_route_is_deleted(tmp_path):
    folder, root = _states(tmp_path, "ITERATING")
    run = get(root, "/run")
    assert run.status_code == 302 and run.headers["Location"] == f"{PREFIX}/"
    for path, target in (("/analytics", "/runs/t-1/compare"), ("/submission", "/cycles/t-1/submission")):
        response = get(root, path)
        assert response.status_code == 302 and response.headers["Location"] == PREFIX + target
        assert get(root, target).status_code == 200
    rules = {r.rule for r in root.app.registry.app_for(root.root.projects()[0]).url_map.iter_rules()}
    assert RECORDED_RULES <= rules, RECORDED_RULES - rules
    folder2, root2 = never_started(tmp_path / "empty", name=SLUG)
    for path in ("/analytics", "/submission"):
        response = get(root2, path)
        assert response.status_code == 302 and response.headers["Location"] == f"{PREFIX}/"


# 29
def test_a_project_that_never_ran_answers_overview_with_a_link_back_and_shows_start(tmp_path):
    folder, root = never_started(tmp_path)
    overview = get(root, "/overview")
    assert overview.status_code == 200
    text = overview.get_data(as_text=True)
    assert "Back to Run" in text and f'href="{PREFIX}/"' in text
    run_page = html(root)
    assert "Start</button>" in run_page and "has not run yet" in run_page
