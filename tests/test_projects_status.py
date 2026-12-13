"""Ticket 31, case 5: the plain status of a project from the cycle state and the state of the run process."""

import re
import sqlite3

import pytest
from cockpit_v2_helpers import ALPHA, build_project, write_cockpit

from kaggle_agent.registry import SqliteRegistry
from kaggle_agent.web import data
from kaggle_agent.web.plain import INTERNAL_NAMES
from kaggle_agent.web.projects import project_status


def _status(folder, ctl):
    reg = SqliteRegistry(folder / "registry.db", read_only=True)
    try:
        return project_status(data.Source(reg, folder), {"state": ctl, "text": "x"})
    finally:
        reg.close()


def _project(tmp_path, state, attempts=ALPHA):
    return build_project(tmp_path.resolve() / f"p-{state}-{len(list(tmp_path.iterdir()))}", "p-1", state, attempts)


CASES = [  # cycle state, controller state, expected key
    ("ITERATING", "running", "running"), ("ITERATING", "stopping", "running"),
    ("AWAITING_PLAN_APPROVAL", "running", "running"),
    ("AWAITING_PLAN_APPROVAL", "idle", "waiting"), ("AWAITING_PLAN_APPROVAL", "waiting", "waiting"),
    ("AWAITING_GUIDANCE", "waiting", "waiting"), ("AWAITING_REVIEW", "idle", "waiting"),
    ("AWAITING_PLAN_APPROVAL", "failed", "waiting"),
    ("ITERATING", "failed", "failed"), ("REPORTING", "failed", "failed"),
    ("ITERATING", "paused", "paused"), ("ITERATING", "stopped", "paused"), ("ITERATING", "suspended", "paused"),
    ("ITERATING", "idle", "paused"), ("ITERATING", "waiting", "paused"),
    ("ITERATING", "finished", "finished"), ("STOPPED", "idle", "finished"), ("STOPPED", "finished", "finished"),
    ("STOPPED", "failed", "failed"),
]


@pytest.mark.parametrize("cycle,ctl,expected", CASES)
def test_the_status_of_a_project_follows_the_stated_precedence(tmp_path, cycle, ctl, expected):
    status = _status(_project(tmp_path, cycle), ctl)
    assert status["key"] == expected, status
    assert status["label"] in ("Waiting for you", "Running", "Finished", "Failed", "Paused", "Not started")
    text = f"{status['label']} {status['text']}"
    for raw in INTERNAL_NAMES:
        assert not re.search(rf"\b{re.escape(raw)}\b", text), raw


def test_a_stopped_cycle_without_any_result_is_failed_and_a_saved_decision_is_paused(tmp_path):
    folder = _project(tmp_path, "STOPPED", attempts=(("only", 0, None, None),))
    assert _status(folder, "idle")["key"] == "failed"
    waiting = _project(tmp_path, "AWAITING_PLAN_APPROVAL")
    write_cockpit(waiting, "decisions.jsonl", [{"id": "d1", "request_id": "r1" * 4, "kind": "plan_approve", "address": 1,
                                                "who": "t", "at": "2026-10-30T10:00:00+00:00", "cycle": "p-1"}])
    saved = _status(waiting, "idle")
    assert saved["key"] == "paused" and "decision is saved" in saved["text"]
    write_cockpit(waiting, "decisions-applied.jsonl", [{"decision": "d1", "outcome": "applied"}])


def test_no_registry_and_an_unreadable_registry_never_crash(tmp_path):
    folder = tmp_path.resolve() / "fresh"
    (folder / "cockpit").mkdir(parents=True)
    assert project_status(None, {"state": "idle"})["key"] == "not_started"
    assert project_status(None, {"state": "running"})["key"] == "running"
    assert project_status(None, {"state": "waiting"})["key"] == "waiting"
    assert project_status(None, None)["key"] == "not_started"

    class Broken:
        def list_cycles(self):
            raise sqlite3.OperationalError("no such table: cycles")

    status = project_status(data.Source(Broken(), folder), {"state": "idle"})
    assert status["key"] == "not_started" and status["warning"]

    class Worse:
        def list_cycles(self):
            raise RuntimeError("boom")

    status = project_status(data.Source(Worse(), folder), {"state": "idle"})
    assert status["key"] == "not_started" and "could not be read" in status["warning"]
