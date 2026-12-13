"""Ticket 31, cases 16 to 22: approving, giving guidance or accepting a review also starts the run."""

import json
import threading

import pytest
from cockpit_v2_helpers import controller_of, one_project, write_cockpit

from kaggle_agent.web.plain import INTERNAL_NAMES

STATES = {"plan": "AWAITING_PLAN_APPROVAL", "guidance": "AWAITING_GUIDANCE", "review": "AWAITING_REVIEW"}
BODIES = {"plan": {"action": "approve", "address": 1}, "guidance": {"action": "continue", "address": 2},
          "review": {"confirm": True}}
KIND = {"plan": "plan_approve", "guidance": "guidance", "review": "review_accept"}


def _post(r, kind, n=1, **extra):
    return r.post(f"/p/proj/api/decisions/{kind}", {**BODIES[kind], "request_id": f"click-{kind}-{n:04d}", **extra})


def _lines(folder, name):
    path = folder / "cockpit" / name
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def _settings(folder, value):
    write_cockpit(folder, "settings.json", [])
    (folder / "cockpit" / "settings.json").write_text(json.dumps({"auto_resume": value}))


# 16, 17, 18
@pytest.mark.parametrize("kind", ["plan", "guidance", "review"])
def test_one_click_saves_the_decision_and_starts_the_run_once(tmp_path, kind):
    folder, r = one_project(tmp_path, STATES[kind])
    response = _post(r, kind)
    assert response.status_code == 200, response.get_data(as_text=True)
    data = response.get_json()["data"]
    assert data["run"]["state"] == "started" and "run started" in data["run"]["message"] and data["resumed"] is True
    for raw in INTERNAL_NAMES:
        assert raw not in data["run"]["message"]
    assert [d["kind"] for d in _lines(folder, "decisions.jsonl")] == [KIND[kind]]
    spawns = controller_of(r).spawns
    assert len(spawns) == 1 and spawns[0][1] == "resume"


def test_guidance_text_is_saved_with_the_continue_click(tmp_path):
    folder, r = one_project(tmp_path, STATES["guidance"])
    response = _post(r, "guidance", text="focus on trees", action="guidance")
    assert response.get_json()["data"]["run"]["state"] == "started"
    assert _lines(folder, "decisions.jsonl")[0]["text"] == "focus on trees"
    assert len(controller_of(r).spawns) == 1


# 19
@pytest.mark.parametrize("kind", ["plan", "guidance", "review"])
def test_the_setting_turns_it_off_and_the_default_and_old_files_start_the_run(tmp_path, kind):
    folder, r = one_project(tmp_path, STATES[kind])
    _settings(folder, False)
    data = _post(r, kind).get_json()["data"]
    assert data["run"]["state"] == "off" and "Press Resume" in data["run"]["message"] and data["resumed"] is False
    assert controller_of(r).spawns == [] and len(_lines(folder, "decisions.jsonl")) == 1
    for index, value in enumerate((None, True), start=1):
        folder, r = one_project(tmp_path, STATES[kind], name=f"proj{index}")
        if value is not None:
            _settings(folder, value)
        # the root serves the first project of the folder only by its slug
        slug = r.root.projects()[0].slug
        response = r.post(f"/p/{slug}/api/decisions/{kind}", {**BODIES[kind], "request_id": f"click-{kind}-9999"})
        assert response.get_json()["data"]["run"]["state"] == "started"


def test_the_toggle_writes_one_audit_entry_and_the_api_reports_the_default(tmp_path):
    folder, r = one_project(tmp_path, STATES["plan"])
    assert r.get("/p/proj/api/run").get_json()["data"]["settings"]["auto_resume"] is True
    assert r.post("/p/proj/api/settings", {"auto_resume": False}).status_code == 200
    assert [a["what"] for a in _lines(folder, "audit.jsonl")] == ["settings.change"]
    assert r.get("/p/proj/api/run").get_json()["data"]["settings"]["auto_resume"] is False
    assert r.post("/p/proj/api/settings", {"auto_resume": "yes"}).status_code == 400


# 20
def test_a_run_that_is_already_going_is_never_started_twice(tmp_path):
    folder, r = one_project(tmp_path, STATES["plan"])
    controller_of(r).running = True
    data = _post(r, "plan").get_json()["data"]
    assert data["run"]["state"] == "already_running" and "already going" in data["run"]["message"]
    assert controller_of(r).spawns == [] and len(_lines(folder, "decisions.jsonl")) == 1


def test_a_double_click_with_the_same_request_id_saves_and_starts_once(tmp_path):
    folder, r = one_project(tmp_path, STATES["plan"])
    first, second = _post(r, "plan"), _post(r, "plan")
    assert first.get_json()["data"]["run"]["state"] == "started"
    assert second.get_json()["data"]["duplicate"] is True and second.get_json()["data"]["resumed"] is False
    assert len(controller_of(r).spawns) == 1 and len(_lines(folder, "decisions.jsonl")) == 1


def test_two_different_decisions_at_the_same_moment_start_at_most_one_run(tmp_path):
    for _ in range(15):
        folder, r = one_project(tmp_path, STATES["plan"], name=f"race{_}")
        slug = r.root.projects()[0].slug
        barrier, answers = threading.Barrier(2), []

        def click(body):
            barrier.wait()
            answers.append(r.post(f"/p/{slug}/api/decisions/plan", body).get_json()["data"]["run"]["state"])

        threads = [threading.Thread(target=click, args=({"action": "approve", "address": 1, "request_id": "race-a-0001"},)),
                   threading.Thread(target=click, args=({"action": "revise", "text": "other", "address": 1,
                                                         "request_id": "race-b-0001"},))]
        [t.start() for t in threads]
        [t.join(30) for t in threads]
        assert sorted(answers) == ["already_running", "started"]
        assert len(controller_of(r).spawns) == 1 and len(_lines(folder, "decisions.jsonl")) == 2


# 21
def test_a_start_that_fails_is_told_plainly_and_the_decision_stays_saved(tmp_path):
    folder, r = one_project(tmp_path, STATES["plan"], extra={"fail": OSError(2, "No such file")})
    response = _post(r, "plan")
    assert response.status_code == 200
    data = response.get_json()["data"]
    assert data["run"]["state"] == "failed" and "could not start" in data["run"]["message"] and data["resumed"] is False
    assert len(_lines(folder, "decisions.jsonl")) == 1
    assert r.get("/p/proj/decisions").status_code == 200


def test_a_process_that_exits_at_once_with_an_error_is_a_failed_start(tmp_path):
    folder, r = one_project(tmp_path, STATES["plan"], extra={"exit_code": 13})
    data = _post(r, "plan").get_json()["data"]
    assert data["run"]["state"] == "failed" and "crashed" in data["run"]["message"]
    assert len(_lines(folder, "decisions.jsonl")) == 1
    assert r.get("/p/proj/live").status_code == 200


# 22
@pytest.mark.parametrize("mode", ["on", "off", "fail"])
def test_exactly_one_audit_entry_per_click_and_launch_adds_none(tmp_path, mode):
    folder, r = one_project(tmp_path, STATES["plan"], extra={"fail": OSError("x")} if mode == "fail" else None)
    if mode == "off":
        _settings(folder, False)
    _post(r, "plan")
    entries = _lines(folder, "audit.jsonl")
    assert [e["what"] for e in entries] == ["decision.plan_approve"]
    assert entries[0]["payload"]["starts_run"] is (mode != "off")
    _post(r, "plan")  # the same request id again
    assert len(_lines(folder, "audit.jsonl")) == 1
    for kind in ("guidance", "review"):
        folder2, r2 = one_project(tmp_path, STATES[kind], name=f"p-{kind}-{mode}")
        slug = r2.root.projects()[0].slug
        r2.post(f"/p/{slug}/api/decisions/{kind}", {**BODIES[kind], "request_id": f"audit-{kind}-0001"})
        assert [e["what"] for e in _lines(folder2, "audit.jsonl")] == [f"decision.{KIND[kind]}"]
