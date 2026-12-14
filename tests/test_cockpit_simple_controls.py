"""Ticket 34: the controls live on the Run page and show only what makes sense now; why a run stopped; the decisions."""

import json
import re

import pytest
from cockpit_v2_helpers import event, write_cockpit
from simple_helpers import (
    PREFIX,
    THREE_ROUNDS,
    controller,
    get,
    html,
    iso,
    main_view,
    never_started,
    one_run,
    write_exit,
    write_last_run,
    write_run_json,
)

BUTTON = re.compile(r"<button[^>]*>(.*?)</button>", re.S)


def _buttons(page: str) -> list[str]:
    """The labels of the buttons of the run control (the toolbar of ``#run-buttons``)."""
    toolbar = page.split('id="run-buttons"')[1].split("</div>")[0]
    return [re.sub(r"<[^>]+>", "", b).strip() for b in BUTTON.findall(toolbar)]


def _state(tmp_path, name, state="ITERATING", attempts=THREE_ROUNDS[:7], **kwargs):
    folder, root = one_run(tmp_path / name, state=state, attempts=attempts)
    return folder, root


# 14
def test_each_state_shows_only_the_buttons_that_make_sense(tmp_path):
    folder, root = never_started(tmp_path / "n")
    assert _buttons(html(root)) == ["Start"]
    folder, root = _state(tmp_path, "running")
    controller(root).running = True
    assert _buttons(html(root)) == ["Pause", "Stop..."]
    for name, code in (("paused", 14), ("suspended", 11), ("stopped", 15), ("failed", 13)):
        folder, root = _state(tmp_path, name)
        write_exit(folder, code)
        assert _buttons(html(root)) == ["Resume"], name
    folder, root = _state(tmp_path, "plan", state="AWAITING_PLAN_APPROVAL", attempts=())
    page = html(root)
    assert _buttons(page) == [] and "Approve and start the run" in page
    folder, root = _state(tmp_path, "guidance", state="AWAITING_GUIDANCE")
    page = html(root)
    assert _buttons(page) == []
    assert "Send guidance" in page and "Continue without guidance" in page
    folder, root = _state(tmp_path, "review", state="AWAITING_REVIEW")
    page = html(root)
    assert _buttons(page) == [] and "Accept..." in page
    for name in ("running", "paused", "plan"):  # the settings page has none of the run-control ids
        settings = html(_state(tmp_path, "s" + name)[1], "/settings")
        for ident in ("run-buttons", "state-badge", "stop-dialog", "stop-go", "auto-resume", "run-message"):
            assert f'id="{ident}"' not in settings


# 15
@pytest.mark.parametrize("name,code,kind,expected", [
    ("login", 11, "login", "Claude login expired: run claude auth login in a Terminal, then press Resume"),
    ("quota", 11, "quota", "usage limit was reached"),
    ("lead", 12, None, "lead file (lead.toml) is not valid"),
    ("settings", 2, None, "settings do not match the project"),
    ("crash", 13, None, "crashed unexpectedly"),
])
def test_a_suspended_or_failed_run_says_why_and_what_to_do(tmp_path, name, code, kind, expected):
    folder, root = _state(tmp_path, name)
    write_exit(folder, code)
    if kind:
        write_cockpit(folder, "events.jsonl", [event(1, "suspended", kind=kind)])
    text = main_view(html(root))
    assert expected in text
    assert "then press Resume" in text or "press Resume" in text or "Resume" in text
    assert text.count("The run is suspended") <= 1


def test_a_run_that_vanished_and_a_stale_heartbeat_are_explained(tmp_path):
    folder, root = _state(tmp_path, "gone")
    write_run_json(folder)
    text = main_view(html(root))
    assert "The run process disappeared" in text and "press Resume" in text
    folder, root = _state(tmp_path, "stale")
    controller(root).running = True
    (folder / "cockpit").mkdir(exist_ok=True)
    (folder / "cockpit" / "heartbeat.json").write_text(json.dumps({"at": iso(600)}), encoding="utf-8")
    text = main_view(html(root))
    assert "has not answered for a while" in text and "Stop, then Resume" in text


# 16
def test_waiting_for_you_is_one_loud_notice_with_the_duration_and_the_button_inside(tmp_path):
    folder, root = _state(tmp_path, "w", state="AWAITING_GUIDANCE")
    write_last_run(folder, "waiting", "AWAITING_GUIDANCE", seconds_ago=180)
    page = html(root)
    assert page.count('role="alert"') == 1 and page.count("banner-waiting") == 1
    banner = page.split('data-banner="waiting"')[1].split("</section>")[0]
    assert "Waiting for you: give guidance after round 2, for 3 minutes" in re.sub(r"<[^>]+>", "", banner)
    assert 'class="button primary"' in banner and 'href="#decision"' in banner
    assert 'id="enable-notifications"' in page and "It tells you when the run waits for you." in page


# 17
def test_the_plan_is_approved_on_the_run_page_next_to_a_short_summary(tmp_path):
    folder, root = _state(tmp_path, "p", state="AWAITING_PLAN_APPROVAL", attempts=())
    page = html(root)
    summary = page.split('id="plan-summary"')[1].split("</dl>")[0]
    for word in ("Goal", "Predict Survived", "Score", "How it is checked", "Rounds", "Up to 5 rounds of 3 ideas each"):
        assert word in summary, word
    assert 'href="/p/proj/decisions#plan-question"' in page
    here = re.search(r'data-post="([^"]+)" data-body=\'([^\']+)\' data-after="reload">Approve and start the run', page)
    decisions_page = html(root, "/decisions")
    there = re.search(r'data-post="([^"]+)" data-body=\'([^\']+)\' data-after="reload">Approve</button>', decisions_page)
    assert here and there and here.group(1) == there.group(1) and here.group(2) == there.group(2)
    assert json.loads(here.group(2)) == {"action": "approve", "address": 1}
    answer = root.post(here.group(1), {**json.loads(here.group(2)), "request_id": "abcdefgh1"})
    assert answer.status_code == 200, answer.get_data(as_text=True)


# 18
def test_the_guidance_step_has_a_wide_box_with_the_label_above_and_two_buttons(tmp_path):
    folder, root = _state(tmp_path, "g", state="AWAITING_GUIDANCE")
    page = html(root)
    assert re.search(r'<label class="wide-field"><span class="field-label">[^<]+</span><textarea id="guidance-text"', page)
    assert "What is being done" in page and "Who won the round" in page
    decision = page.split('id="decision"')[1].split("</section>")[0]
    assert re.findall(r">(Send guidance|Continue without guidance)</button>", decision) == [
        "Send guidance", "Continue without guidance"]
    old = html(root, "/decisions")
    for action in ('"action": "guidance"', '"action": "continue"'):
        assert action in decision and action in old
    posts = set(re.findall(r'data-post="([^"]+)"', decision))
    assert posts <= set(re.findall(r'data-post="([^"]+)"', old))
