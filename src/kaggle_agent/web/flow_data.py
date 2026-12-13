"""The flow diagram of a run (ticket 31): eight steps in a row and the state of each one.

``step_states`` is ONE pure function with an explicit mapping from the cycle state and the state of the run process to
the state of every step; the table is tested for every combination. A step is done (green), running now (blue), waiting
for you (amber), paused/stopped/suspended here (grey-blue, text says so), failed (red) or still to come (grey). Every
step has an icon and a text as well as its colour. The details of a step (time, model calls, tokens, result) come
from the event log and the registry; the registry stores no dollar cost, so none is shown and none is invented.
"""

from . import data, decisions, glossary, store
from .plain import STATE_TEXT

STEPS = (
    ("plan", "Plan", "The agent writes the plan and you approve it"),
    ("data", "Data", "The data is split into training and holdout and a simple baseline is measured"),
    ("features", "Features", "The agent designs the features"),
    ("models", "Models", "The agent builds and tries models"),
    ("check", "Check", "Each model is checked on parts of the data it did not train on"),
    ("review", "Review", "The reviewer reads the round, then you may give guidance"),
    ("report", "Report", "The final report is written and you review it"),
    ("submission", "Submission", "The result is sent to Kaggle"),
)
KEYS = tuple(s[0] for s in STEPS)
ICONS = {"done": "✓", "running": "▶", "waiting": "◔", "todo": "○", "failed": "✕", "paused": "❚❚"}
STATE_WORDS = {"done": "done", "running": "running now", "waiting": "waiting for you", "todo": "still to come",
               "failed": "failed"}
HERE = {"paused": "paused here", "stopped": "stopped here", "suspended": "suspended here"}

# the step each cycle state works on; ITERATING depends on the stage (see ``STAGE_STEP``)
STATE_STEP = {"PLANNING": "plan", "AWAITING_PLAN_APPROVAL": "plan", "SPLITTING": "data", "BASELINE": "data",
              "ITERATING": "models", "AWAITING_GUIDANCE": "review", "REPORTING": "report", "AWAITING_REVIEW": "report"}
WAITING_STATES = ("AWAITING_PLAN_APPROVAL", "AWAITING_GUIDANCE", "AWAITING_REVIEW")
STAGE_STEP = {"coordinator": "plan", "planning": "plan", "data": "data", "splitting": "data", "baseline": "data",
              "feature_engineering": "features", "modeling": "models", "writer": "models", "iterating": "models",
              "evaluation": "check", "reviewer": "review", "reporting": "report"}
ROLE_STEP = {"coordinator": "plan", "data": "data", "feature_engineering": "features", "modeling": "models",
             "writer": "models", "reviewer": "review"}
CONTROLLER_PAUSES = ("paused", "stopped", "suspended")


def current_stage(events: list[dict]) -> str | None:
    """The innermost open stage of the event log; 'evaluation' while the folds of an attempt are being checked."""
    open_stages: list[str] = []
    last_kind = None
    for event in events:
        kind, payload = event.get("type"), event.get("data") or {}
        name = payload.get("role") or payload.get("stage")
        if kind == "run_start":
            open_stages, last_kind = [], None
        elif kind == "stage_start":
            open_stages.append(name)
            last_kind = "stage"
        elif kind == "stage_end" and name in open_stages:
            open_stages.remove(name)
            last_kind = "stage"
        elif kind in ("fold_start", "fold_end"):
            last_kind = "fold"
    if last_kind == "fold" and open_stages:
        return "evaluation"
    return open_stages[-1] if open_stages else None


def step_states(cycle_state, controller_state, stage=None, facts=None) -> list[dict]:
    """The eight steps with their state.

    ``cycle_state``: the registry state name or None (nothing started). ``controller_state``: idle, running,
    stopping, waiting, paused, stopped, suspended, failed or finished. ``stage``: the open stage of the event log.
    ``facts``: ``{has_report, submitted}``. Exactly one step is current unless the run is over or not started.
    """
    facts = facts or {}
    states = {key: "todo" for key in KEYS}
    marks = {key: None for key in KEYS}
    current = None
    if cycle_state == "STOPPED":
        if facts.get("has_report"):
            for key in KEYS[:7]:
                states[key] = "done"
            states["submission"] = "done" if facts.get("submitted") else "todo"
        else:  # stopped without a report: the cycle ended in the models step (failures or a stop)
            for key in KEYS[:3]:
                states[key] = "done"
            current = "models"
            states[current] = "failed"
    elif cycle_state in STATE_STEP or (cycle_state is None and controller_state in ("running", "stopping")):
        current = STATE_STEP.get(cycle_state, "plan")
        if cycle_state == "ITERATING" and stage in STAGE_STEP and STAGE_STEP[stage] not in ("plan", "report"):
            current = STAGE_STEP[stage]
        for key in KEYS[:KEYS.index(current)]:
            states[key] = "done"
        if controller_state in ("running", "stopping"):
            states[current] = "running"
        elif controller_state == "failed":
            states[current] = "failed"
        elif controller_state in CONTROLLER_PAUSES:
            states[current], marks[current] = "paused", HERE[controller_state]
        elif cycle_state in WAITING_STATES:
            states[current] = "waiting"
        else:  # nothing is running and nothing waits: the run is not going
            states[current], marks[current] = "paused", HERE["paused"]
    out = []
    for key, label, hint in STEPS:
        state = states[key]
        words = marks[key] or STATE_WORDS.get(state, "paused here")
        out.append({"key": key, "label": label, "hint": hint, "state": state, "icon": ICONS[state],
                    "words": words, "current": key == current})
    return out


# -- details of a step ------------------------------------------------------------------------------------


def _facts(src, cycle_id) -> dict:
    facts = {"has_report": False, "submitted": False, "attempts": 0, "best_text": None, "folds": 0}
    if cycle_id is None:
        return facts
    try:
        core = data._core(src, cycle_id)
    except Exception:
        return facts
    metric = core["protocol"]["metric"]
    facts.update(has_report=core["report"] is not None, submitted=bool(core["submissions"]),
                 attempts=len(core["attempts"]),
                 best_text=glossary.result_text(core["best"].mean, metric) if core["best"] else None,
                 baseline_text=glossary.result_text(core["baseline"].mean, metric) if core["baseline"] else None,
                 submission=core["submissions"][-1] if core["submissions"] else None)
    return facts


def _usage(events: list[dict]) -> dict:
    """Seconds, model calls and tokens per step, from the event log only."""
    usage = {key: {"seconds": 0.0, "calls": 0, "tokens": 0, "seen": False} for key in KEYS}
    for event in events:
        kind, payload = event.get("type"), event.get("data") or {}
        name = payload.get("role") or payload.get("stage")
        step = ROLE_STEP.get(payload.get("role")) or STAGE_STEP.get(name)
        if kind == "stage_end" and step in usage and name in ROLE_STEP | {"planning": 1, "splitting": 1, "baseline": 1, "reporting": 1}:
            usage[step]["seconds"] += float(payload.get("seconds") or 0)
            usage[step]["seen"] = True
        elif kind == "fold_end":
            usage["check"]["seconds"] += float(payload.get("seconds") or 0)
            usage["check"]["seen"] = True
        elif kind == "llm_call" and ROLE_STEP.get(payload.get("role")) in usage:
            u = usage[ROLE_STEP[payload["role"]]]
            u["calls"] += 1
            u["tokens"] += int(payload.get("input_tokens") or 0) + int(payload.get("output_tokens") or 0)
            u["seen"] = True
    return usage


def _result(key, state, facts, usage) -> str:
    if key == "plan":
        return "The plan was approved." if state == "done" else "not recorded"
    if key == "data":
        base = facts.get("baseline_text")
        return f"Data split; the simple baseline scores {base}." if state == "done" and base else (
            "The data was split." if state == "done" else "not recorded")
    if key == "models":
        if facts["attempts"]:
            best = f", best {facts['best_text']}" if facts.get("best_text") else ""
            return f"{facts['attempts']} attempt{'' if facts['attempts'] == 1 else 's'}{best}"
        return "not recorded"
    if key == "check":
        folds = usage["check"]["seen"]
        return "Every attempt was checked on held-out parts of the data." if folds and facts["attempts"] else "not recorded"
    if key == "report":
        return "The final report is written." if facts["has_report"] else "not recorded"
    if key == "submission":
        sub = facts.get("submission")
        if sub is None:
            return "Nothing was sent yet." if state != "done" else "not recorded"
        return "Sent to Kaggle" + (f", public score {glossary.score_text(sub.public_score)}" if sub.public_score is not None else ".")
    return "not recorded"


def build(src, controller_state: dict | None, events: list[dict]) -> dict:
    """The diagram of the active cycle: steps with state and details, plus the current stage."""
    ctl = (controller_state or {}).get("state", "idle")
    cycle_id, cycle_state = None, None
    try:
        cycle_id = decisions.cycle_id_of(src)
        if cycle_id:
            cycle_state = src.registry.get_cycle(cycle_id).state
    except Exception:
        cycle_id = cycle_state = None
    stage = current_stage(events)
    facts = _facts(src, cycle_id)
    steps = step_states(cycle_state, ctl, stage, facts)
    usage = _usage(events)
    for step in steps:
        u = usage[step["key"]]
        step["details"] = {
            "time": f"{u['seconds']:.1f} s" if u["seen"] and u["seconds"] else "not recorded",
            "calls": f"{u['calls']} model calls, {u['tokens']} tokens" if u["calls"] else "not recorded",
            "result": _result(step["key"], step["state"], facts, usage),
        }
    current = next((s for s in steps if s["current"]), None)
    return {"steps": steps, "current": current["key"] if current else None, "cycle": cycle_id,
            "cycle_state": cycle_state, "controller": ctl,
            "state_text": STATE_TEXT.get(cycle_state) if cycle_state else None,
            "text": current["words"] if current else ("The run is over." if cycle_state == "STOPPED" else "Not started yet.")}


def read_events(project) -> list[dict]:
    if project is None:
        return []
    records, _ = store.read_jsonl(store.cockpit_path(project, "events.jsonl"))
    return records
