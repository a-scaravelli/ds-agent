"""Ticket 31, cases 23 to 28: the Live tab (plain timeline, Now and Next, flow diagram) and the no-internal-names rule."""

import itertools
import re
from pathlib import Path

import pytest
from cockpit_v2_helpers import event, one_project, set_state, write_cockpit

from kaggle_agent.orchestrator.events import ALLOWED
from kaggle_agent.web import flow_data
from kaggle_agent.web.plain import CYCLE_STATES, DECISION_TEXT, INTERNAL_NAMES, ROLE_TEXT

STATIC = Path(__file__).resolve().parent.parent / "src" / "kaggle_agent" / "web" / "static"
CONTROLLER_STATES = ("idle", "running", "stopping", "waiting", "paused", "stopped", "suspended", "failed", "finished")
TECH = re.compile(r'<details class="panel" id="technical-details">.*?</details>', re.S)


def _main(html):
    return TECH.sub("", html)


def _log(*items):
    return [event(n, t, **d) for n, (t, d) in enumerate(items, start=1)]


PLAN_EVENTS = _log(
    ("run_start", {"command": "run", "state": "PLANNING"}), ("cycle_state", {"state": "PLANNING"}),
    ("stage_start", {"stage": "planning"}), ("stage_start", {"stage": "coordinator", "role": "coordinator"}),
    ("stage_end", {"stage": "coordinator", "role": "coordinator", "outcome": "ok", "seconds": 3.0}),
    ("cycle_state", {"state": "AWAITING_PLAN_APPROVAL"}), ("waiting", {"question": "plan", "state": "AWAITING_PLAN_APPROVAL"}))


# 23
def test_the_live_tab_tells_the_run_in_plain_sentences_grouped_by_round(tmp_path):
    folder, r = one_project(tmp_path, "AWAITING_PLAN_APPROVAL")
    write_cockpit(folder, "events.jsonl", PLAN_EVENTS)
    html = r.text("/p/proj/live")
    assert "<b>Now:</b>" in html and "<b>Next:</b>" in html
    assert "The agent wrote the plan" in html and "Waiting for you: approve or change the plan" in html
    assert re.search(r'<li class="tl-waiting"><span class="tl-icon" aria-hidden="true">◔</span> <span class="tl-text">Waiting for you', html)
    assert re.search(r'class="tl-done"', html) and "<h3>Setup</h3>" in html
    folder2, r2 = one_project(tmp_path, "SPLITTING", name="proj2")
    slug = r2.root.projects()[0].slug
    write_cockpit(folder2, "events.jsonl", _log(
        ("run_start", {"command": "run"}), ("cycle_state", {"state": "SPLITTING"}), ("stage_start", {"stage": "splitting"})))
    html2 = r2.text(f"/p/{slug}/live")
    assert "Splitting the data into training and holdout" in html2 and 'class="tl-running"' in html2


def test_rounds_failures_and_waits_get_their_own_groups_icons_and_states(tmp_path):
    folder, r = one_project(tmp_path, "AWAITING_GUIDANCE")
    write_cockpit(folder, "events.jsonl", _log(
        ("cycle_state", {"state": "PLANNING"}), ("round_start", {"round": "alpha-1-R0"}),
        ("cycle_state", {"state": "ITERATING"}), ("round_start", {"round": "alpha-1-R1", "position": 1}),
        ("candidate_start", {"attempt": "a1", "round": "alpha-1-R1"}), ("candidate_end", {"attempt": "a1", "outcome": "succeeded"}),
        ("candidate_start", {"attempt": "a2", "round": "alpha-1-R1"}), ("candidate_end", {"attempt": "a2", "outcome": "failed"}),
        ("stage_start", {"stage": "modeling", "role": "modeling"}),
        ("stage_end", {"stage": "modeling", "role": "modeling", "outcome": "ValueError", "seconds": 1}),
        ("round_start", {"round": "alpha-1-R2", "position": 2}), ("cycle_state", {"state": "AWAITING_GUIDANCE"})))
    html = _main(r.text("/p/proj/live"))
    assert "<h3>Setup</h3>" in html and "<h3>Round 1</h3>" in html and "<h3>Round 2</h3>" in html
    assert "Attempt a1 worked" in html and "Attempt a2 failed" in html and 'class="tl-failed"' in html
    assert "hit a problem" in html and "Waiting for you: give guidance or continue" in html


# 24
def _all_events():
    sample = {"role": "modeling", "stage": "modeling", "state": "ITERATING", "kind": "login", "attempt": "a1", "outcome": "ok",
              "round": "alpha-1-R1", "decision": "d1", "reason": "x", "question": "plan", "seconds": 1.5, "fold": 1, "folds": 3}
    out = []
    for n, (type_, keys) in enumerate(ALLOWED.items(), start=1):
        out.append(event(n, type_, **{k: sample[k] for k in keys if k in sample}))
    for n, kind in enumerate(DECISION_TEXT, start=100):
        out.append(event(n, "decision_applied", decision="d", kind=kind, source="web"))
    for n, role in enumerate(ROLE_TEXT, start=200):
        out.append(event(n, "stage_start", stage=role, role=role))
        out.append(event(n + 50, "stage_end", stage=role, role=role, outcome="ok", seconds=1))
    return out


@pytest.mark.parametrize("state", CYCLE_STATES)
def test_no_internal_state_or_event_name_appears_on_a_main_screen(tmp_path, state):
    folder, r = one_project(tmp_path, state)
    write_cockpit(folder, "events.jsonl", _all_events())
    seen_raw = False
    for path in ("/p/proj/live", "/p/proj/overview", "/p/proj/decisions", "/p/proj/runs", "/p/proj/settings",
                 "/p/proj/api/flow", "/p/proj/api/timeline", "/p/proj/api/waiting", "/", "/p/proj/cycles/alpha-1"):
        text = r.get(path).get_data(as_text=True)
        main = _main(text) if "/api/" not in path else text
        main = re.sub(r"<(script|style)\b.*?</\1>", "", main, flags=re.S)
        main = re.sub(r"""(?:href|src|action|data-[\w-]+|value|id|class|name|title|aria-[\w]+)="[^"]*"|'[^']*'""", "", main)
        if "/api/" in path:
            for key in ("cycle_state", "controller"):
                main = main.replace(f'"{key}"', "")
            main = re.sub(r'"(?:cycle_state|controller)":\s*"?[A-Za-z_]*"?', "", main)
        for raw in INTERNAL_NAMES:
            assert not re.search(rf"(?<![\w-]){re.escape(raw)}(?![\w-])", main), (path, raw)
        if path == "/p/proj/live":
            tech = TECH.search(text).group(0)
            seen_raw = "stage_start" in tech and f"<code>{state}</code>" in tech
    assert seen_raw  # the raw names are kept in the Technical details view


# 25
def test_a_run_without_an_event_log_gets_sentences_from_the_registry(tmp_path):
    folder, r = one_project(tmp_path, "ITERATING")
    assert not (folder / "cockpit" / "events.jsonl").exists()
    html = r.text("/p/proj/live")
    assert 'data-source="registry"' in html and "Attempt a1 worked" in html and "Attempt a4 failed" in html
    assert "<b>Now:</b>" in html
    assert r.get("/p/proj/api/timeline").get_json()["data"]["source"] == "registry"


# 26
def _expected_current(cycle, stage):
    if cycle == "ITERATING" and stage in flow_data.STAGE_STEP and flow_data.STAGE_STEP[stage] not in ("plan", "report"):
        return flow_data.STAGE_STEP[stage]
    return flow_data.STATE_STEP[cycle]


@pytest.mark.parametrize("cycle,ctl", list(itertools.product([*CYCLE_STATES, None], CONTROLLER_STATES)))
def test_the_flow_state_is_right_for_every_cycle_and_run_state(cycle, ctl):
    steps = flow_data.step_states(cycle, ctl, None, {"has_report": True, "submitted": False})
    assert [s["key"] for s in steps] == list(flow_data.KEYS) and len(steps) == 8
    assert sum(1 for s in steps if s["current"]) <= 1
    for s in steps:
        assert s["icon"] and s["words"] and s["label"]
    states = [s["state"] for s in steps]
    if cycle is None and ctl not in ("running", "stopping"):
        assert set(states) == {"todo"}
    elif cycle == "STOPPED":
        assert states[:7] == ["done"] * 7 and states[7] == "todo"
    elif cycle is not None:
        current = next(s for s in steps if s["current"])
        index = flow_data.KEYS.index(current["key"])
        assert current["key"] == _expected_current(cycle, None)
        assert states[:index] == ["done"] * index and set(states[index + 1:]) == {"todo"}
        want = {"running": "running", "stopping": "running", "failed": "failed", "paused": "paused",
                "stopped": "paused", "suspended": "paused"}.get(ctl)
        if want is None:
            want = "waiting" if cycle.startswith("AWAITING") else "paused"
        assert current["state"] == want
        if ctl in ("paused", "stopped", "suspended"):
            assert current["words"] == f"{ctl} here"
    else:
        assert states[0] == "running"


def test_the_iterating_stage_picks_the_step_and_a_stopped_cycle_without_report_failed():
    for stage, key in (("feature_engineering", "features"), ("modeling", "models"), ("evaluation", "check"),
                       ("reviewer", "review"), (None, "models")):
        steps = flow_data.step_states("ITERATING", "running", stage, {})
        assert next(s for s in steps if s["current"])["key"] == key
    steps = flow_data.step_states("STOPPED", "idle", None, {"has_report": False})
    assert next(s for s in steps if s["current"])["state"] == "failed"
    assert flow_data.step_states("STOPPED", "idle", None, {"has_report": True, "submitted": True})[7]["state"] == "done"


# 27
def test_the_step_details_come_from_the_events_and_the_registry_and_invent_no_price(tmp_path):
    folder, r = one_project(tmp_path, "STOPPED")
    write_cockpit(folder, "events.jsonl", _log(
        ("stage_start", {"stage": "modeling", "role": "modeling"}),
        ("llm_call", {"role": "modeling", "outcome": "ok", "input_tokens": 100, "output_tokens": 50, "seconds": 1.0}),
        ("llm_call", {"role": "modeling", "outcome": "ok", "input_tokens": 120, "output_tokens": 30, "seconds": 1.0}),
        ("stage_end", {"stage": "modeling", "role": "modeling", "outcome": "ok", "seconds": 12.5}),
        ("fold_end", {"bundle": "b", "fold": 1, "folds": 3, "seconds": 2.0, "score": 0.8})))
    steps = {s["key"]: s for s in r.get("/p/proj/api/flow").get_json()["data"]["steps"]}
    models = steps["models"]["details"]
    assert models["time"] == "12.5 s" and models["calls"] == "2 model calls, 300 tokens"
    assert models["result"] == "5 attempts, best Accuracy 84%"
    assert steps["check"]["details"]["time"] == "2.0 s"
    assert steps["features"]["details"] == {"time": "not recorded", "calls": "not recorded", "result": "not recorded"}
    assert "$" not in r.get("/p/proj/api/flow").get_data(as_text=True) and "$" not in _main(r.text("/p/proj/live")).split("flow-diagram")[1][:3000]


# 28
def test_the_diagram_follows_the_run_over_the_event_stream(tmp_path):
    folder, r = one_project(tmp_path, "ITERATING")
    controller = r.app.registry.controller_for(r.root.projects()[0])
    controller.running = True
    write_cockpit(folder, "events.jsonl", _log(("run_start", {}), ("stage_start", {"stage": "modeling", "role": "modeling"})))
    first = r.get("/p/proj/api/flow").get_json()["data"]
    assert first["current"] == "models" and next(s for s in first["steps"] if s["key"] == "models")["state"] == "running"
    write_cockpit(folder, "events.jsonl", [event(3, "stage_end", stage="modeling", role="modeling", outcome="ok", seconds=1),
                                           event(4, "stage_start", stage="reviewer", role="reviewer")])
    second = r.get("/p/proj/api/flow").get_json()["data"]
    assert second["current"] == "review"
    source = (STATIC / "js" / "flow.js").read_text(encoding="utf-8")
    assert 'addEventListener("cockpit:event"' in source and "fetch(flowUrl" in source and "setTimeout(refresh" in source
    assert 'data-flow-url="/p/proj/api/flow"' in r.text("/p/proj/live")
