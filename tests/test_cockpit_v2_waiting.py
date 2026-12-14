"""Ticket 31, cases 12 to 15: the banner, the badge, the header and the opt-in notification."""

import re
from pathlib import Path

import pytest
from cockpit_helpers import html_tags
from cockpit_v2_helpers import PAGES, controller_of, one_project, set_state, write_cockpit

STATIC = Path(__file__).resolve().parent.parent / "src" / "kaggle_agent" / "web" / "static"
WORDS = {"AWAITING_PLAN_APPROVAL": "approve or change the plan", "AWAITING_GUIDANCE": "give guidance or continue",
         "AWAITING_REVIEW": "review the final report"}


def _decision(kind, address, request_id="req-00000001"):
    return {"id": f"d-{kind}", "request_id": request_id, "kind": kind, "address": address, "who": "t",
            "at": "2026-10-30T10:00:00+00:00", "cycle": "alpha-1"}


# 12
@pytest.mark.parametrize("state", list(WORDS))
def test_the_banner_is_on_every_page_of_a_project_when_something_waits(tmp_path, state):
    folder, r = one_project(tmp_path, state)
    for path in PAGES:
        response = r.get("/p/proj" + path, follow_redirects=True)
        assert response.status_code in (200, 404), path
        html = response.get_data(as_text=True)
        assert html.count('data-banner="waiting"') == 1, path  # one banner, on the Run page too
        if path in ("/", "/run"):  # ticket 34: the Run page words it itself, with the duration, and the button sits inside the notice
            assert re.search(r"Waiting for you: [^<]+", html), path
            continue
        assert f"The run is waiting for you: {WORDS[state]}" in html, path
        assert re.search(r'<a class="button primary" href="/p/proj/decisions">', html), path


def test_no_page_shows_the_banner_when_nothing_waits(tmp_path):
    folder, r = one_project(tmp_path, "ITERATING")
    for path in PAGES:
        html = r.get("/p/proj" + path, follow_redirects=True).get_data(as_text=True)
        assert "data-banner" not in html, path


# 13
def test_a_saved_decision_with_no_run_gives_the_soft_banner_and_a_zero_badge(tmp_path):
    folder, r = one_project(tmp_path, "AWAITING_PLAN_APPROVAL")
    write_cockpit(folder, "decisions.jsonl", [_decision("plan_approve", 1)])
    for path in ("/overview", "/live", "/runs", "/cycles/alpha-1/models"):
        html = r.text("/p/proj" + path)
        assert 'data-banner="saved"' in html and "Your decision is saved" in html and "Resume the run" in html, path
        assert 'data-banner="waiting"' not in html
        assert 'id="decisions-badge"' not in html  # ticket 34: no Decisions tab, so no badge
    controller_of(r).running = True  # the run is active now: neither banner is shown
    html = r.text("/p/proj/overview")
    assert "data-banner" not in html


# 14
def test_header_card_and_badge_say_waiting_and_clear_together(tmp_path):
    folder, r = one_project(tmp_path, "AWAITING_PLAN_APPROVAL")
    html = r.text("/p/proj/overview")
    assert re.search(r'id="project-status">Waiting for you<', html)
    card = r.text("/")
    assert "Waiting for you" in card
    assert r.get("/p/proj/api/waiting").get_json()["data"]["count"] == 1
    write_cockpit(folder, "decisions.jsonl", [_decision("plan_approve", 1)])
    write_cockpit(folder, "decisions-applied.jsonl", [{"decision": "d-plan_approve", "outcome": "applied"}])
    set_state(folder, "ITERATING", "alpha-1")  # the orchestrator applied it and moved on
    controller_of(r).running = True
    html = r.text("/p/proj/overview")
    assert "Waiting for you" not in html and 'id="decisions-badge"' not in html
    assert "Waiting for you" not in r.text("/")
    assert r.get("/p/proj/api/waiting").get_json()["data"]["count"] == 0


# 15
def test_the_notification_permission_is_asked_only_inside_the_click_handler(tmp_path):
    source = (STATIC / "js" / "notify.js").read_text(encoding="utf-8")
    assert source.count("requestPermission") == 1
    handler = source[source.index('button.addEventListener("click"'):]
    handler = handler[:handler.index("});\n  }\n")]
    assert "requestPermission" in handler
    assert "The run is waiting for you" in source
    folder, r = one_project(tmp_path, "ITERATING")
    for path in PAGES:
        html = r.get("/p/proj" + path, follow_redirects=True).get_data(as_text=True)
        ids = [a for t, a in html_tags(html) if a.get("id") == "enable-notifications"]
        assert len(ids) == 1, path
