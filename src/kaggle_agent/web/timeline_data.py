"""The plain timeline of the Live tab (ticket 31): sentences grouped by round, with 'Now:' and 'Next:' lines.

The source is ``cockpit/events.jsonl`` read through the ``plain`` maps. A run with no event log (started from a terminal,
an older project) falls back to the registry rounds, attempts and cycle state. Raw event and state names never appear in
the sentences; they are in the 'Technical details' panel of the page.
"""

from . import data, decisions, flow_data, glossary
from .plain import DECISION_TEXT, ROLE_DONE, ROLE_NOW, ROLE_TEXT, STATE_TEXT

ICONS = {"done": "✓", "running": "▶", "waiting": "◔", "failed": "✕"}
STATE_ORDER = ("PLANNING", "AWAITING_PLAN_APPROVAL", "SPLITTING", "BASELINE", "ITERATING", "AWAITING_GUIDANCE",
               "REPORTING", "AWAITING_REVIEW", "STOPPED")
DONE_TEXT = {
    "PLANNING": "The agent wrote the plan",
    "AWAITING_PLAN_APPROVAL": "The plan was approved",
    "SPLITTING": "Split the data into training and holdout",
    "BASELINE": "Measured the simple baseline",
    "AWAITING_GUIDANCE": "The guidance step is done",
    "REPORTING": "Wrote the final report",
    "AWAITING_REVIEW": "The final report was reviewed",
    "STOPPED": "The run is over",
}
NEXT_TEXT = {
    None: "you set the project up and start the run",
    "PLANNING": "you approve or change the plan",
    "AWAITING_PLAN_APPROVAL": "once you decide, the data is split into training and holdout",
    "SPLITTING": "a simple baseline is measured",
    "BASELINE": "the agent starts the first round",
    "ITERATING": "the reviewer reads the round, then you may give guidance",
    "AWAITING_GUIDANCE": "once you decide, the next round starts or the final report is written",
    "REPORTING": "you review the final report",
    "AWAITING_REVIEW": "once you accept, the run is over and the result can be sent",
    "STOPPED": "nothing: the run is over (send the submission or start a new run from it)",
}
OUTCOME_TEXT = {"succeeded": "worked", "failed": "failed", "inconclusive": "was inconclusive"}
SUSPEND_TEXT = {"login": "the Claude login has expired", "quota": "the usage limit was reached"}


def _item(text, state, at=None, seconds=None):
    return {"text": text, "state": state, "icon": ICONS[state], "at": (at or "")[11:19], "seconds": seconds}


def _event_items(events: list[dict]) -> list[tuple[str, dict]]:
    """``(round_key, item)`` in order from the events; open things are marked running or waiting."""
    items: list[tuple[str, dict]] = []
    group = "setup"
    last_state_item = None
    open_roles: dict[str, int] = {}
    open_candidates: dict[str, int] = {}
    for e in events:
        kind, d, at = e.get("type"), e.get("data") or {}, e.get("at")
        item = None
        if kind == "run_start":
            item = _item("The run started", "done", at)
        elif kind == "round_start":
            group = "setup" if str(d.get("round", "")).endswith("-R0") else str(d.get("round"))
            continue
        elif kind == "cycle_state" and d.get("state") in STATE_TEXT:
            state = d["state"]
            if last_state_item is not None:  # the step before this one is over
                prev = last_state_item[1]
                if prev["state"] in ("running", "waiting"):
                    prev["state"], prev["icon"] = "done", ICONS["done"]
                    prev["text"] = DONE_TEXT.get(last_state_item[0], prev["text"])
            if state == "ITERATING":
                last_state_item = None
                continue
            waiting = state.startswith("AWAITING")
            item = _item(STATE_TEXT[state], "waiting" if waiting else ("done" if state == "STOPPED" else "running"), at)
            last_state_item = (state, item)
        elif kind == "stage_start" and d.get("role") in ROLE_NOW:
            item = _item(ROLE_NOW[d["role"]], "running", at)
            open_roles[d["role"]] = len(items)
        elif kind == "stage_end" and d.get("role") in ROLE_DONE:
            ok = (d.get("outcome") or "ok") == "ok"
            text = ROLE_DONE[d["role"]] if ok else f"{ROLE_TEXT[d['role']].capitalize()} hit a problem and the step was not finished"
            at_index = open_roles.pop(d["role"], None)
            if at_index is not None:
                old = items[at_index][1]
                old.update(text=text, state="done" if ok else "failed", icon=ICONS["done" if ok else "failed"],
                           seconds=d.get("seconds"))
                continue
            item = _item(text, "done" if ok else "failed", at, d.get("seconds"))
        elif kind == "candidate_start":
            item = _item(f"Attempt {d.get('attempt')} is being tried", "running", at)
            open_candidates[d.get("attempt")] = len(items)
        elif kind == "candidate_end":
            outcome = OUTCOME_TEXT.get(d.get("outcome"), "ended")
            text = f"Attempt {d.get('attempt')} {outcome}"
            state = "failed" if d.get("outcome") == "failed" else "done"
            idx = open_candidates.pop(d.get("attempt"), None)
            if idx is not None:
                items[idx][1].update(text=text, state=state, icon=ICONS[state])
                continue
            item = _item(text, state, at)
        elif kind == "waiting" and last_state_item is None:
            item = _item(f"Waiting for you: {flow_question(d)}", "waiting", at)
        elif kind == "guidance_recorded":
            item = _item("Your guidance was recorded", "done", at)
        elif kind == "decision_applied":
            item = _item(DECISION_TEXT.get(d.get("kind"), "Your decision") + " and the run used it", "done", at)
        elif kind == "decision_stale":
            item = _item("A saved decision was out of date and was ignored", "failed", at)
        elif kind == "limits_applied":
            item = _item("New limits were applied", "done", at)
        elif kind == "suspended":
            item = _item(f"The run was suspended: {SUSPEND_TEXT.get(d.get('kind'), 'it cannot go on now')}", "failed", at)
        elif kind == "error":
            item = _item("The run stopped with an error", "failed", at)
        elif kind == "finished":
            item = _item("The run finished", "done", at)
        elif kind == "paused":
            item = _item("The run paused at a safe point", "done", at)
        elif kind == "stopped":
            item = _item("The run was stopped", "done", at)
        if item is not None:
            items.append((group, item))
    # every item that is still 'running' but belongs to a closed past is left as the log says; the last one is live
    return items


def flow_question(d) -> str:
    text = str(d.get("question") or "")
    for word, sentence in (("plan", "approve or change the plan"), ("guidance", "give guidance or continue"),
                           ("review", "review the final report")):
        if word in text:
            return sentence
    return "the run needs a decision"


def _registry_items(src, cycle_id, cycle_state) -> list[tuple[str, dict]]:
    items: list[tuple[str, dict]] = []
    if cycle_state in STATE_ORDER:
        upto = STATE_ORDER.index(cycle_state)
        for state in STATE_ORDER[:upto]:
            if state in DONE_TEXT and state != "STOPPED":
                items.append(("setup", _item(DONE_TEXT[state], "done")))
        waiting = cycle_state.startswith("AWAITING")
        items.append(("setup", _item(STATE_TEXT[cycle_state],
                                      "waiting" if waiting else ("done" if cycle_state == "STOPPED" else "running"))))
    try:
        core = data._core(src, cycle_id)
    except Exception:
        return items
    metric = core["protocol"]["metric"]
    n = 0
    for r in core["rounds"]:
        group = "setup" if r.round.id == data.setup_round_id(cycle_id) else r.round.id
        for c in r.candidates:
            a_out = core["outcome_of"].get(c.attempt_id)
            point = core["mean_of"].get(c.attempt_id)
            text = f"Attempt {c.attempt_id} {OUTCOME_TEXT.get(a_out, 'is open')}"
            if a_out == "succeeded" and point:
                text += f" with {glossary.result_text(point.mean, metric)}"
            items.append((group, _item(text, "failed" if a_out == "failed" else ("done" if a_out else "running"))))
    return items


def group_rounds(pairs: list[tuple[str, dict]]) -> list[dict]:
    order, groups = [], {}
    for key, item in pairs:
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(item)
    out, n = [], 0
    for key in order:
        if key == "setup":
            label = "Setup"
        else:
            n += 1
            label = f"Round {n}"
        out.append({"label": label, "entries": groups[key]})
    out.sort(key=lambda g: g["label"] != "Setup")
    return out


def now_next(cycle_state, ctl, stage, waiting_kind=None) -> tuple[str, str]:
    step_key = flow_data.STAGE_STEP.get(stage)
    if ctl in ("running", "stopping"):
        role = stage if stage in ROLE_NOW else None
        now = ROLE_NOW.get(role) or STATE_TEXT.get(cycle_state) or "The run is working"
    elif cycle_state in STATE_TEXT and cycle_state.startswith("AWAITING") and ctl not in ("failed",):
        now = STATE_TEXT[cycle_state]
    elif cycle_state == "STOPPED":
        now = "The run is over"
    elif ctl in ("paused", "stopped", "suspended", "failed"):
        now = {"paused": "The run is paused", "stopped": "The run was stopped by you",
               "suspended": "The run is suspended", "failed": "The run failed"}[ctl]
    elif cycle_state is None:
        now = "Nothing has run yet"
    else:
        now = "The run is not going; press Resume to continue"
    nxt = NEXT_TEXT.get(cycle_state, "the run goes on")
    if ctl in ("paused", "stopped", "suspended", "failed") and cycle_state != "STOPPED":
        nxt = "you press Resume and the run goes on from here"
    del step_key
    return now, nxt


def build(src, controller_state: dict | None, events: list[dict]) -> dict:
    ctl = (controller_state or {}).get("state", "idle")
    cycle_id, cycle_state = None, None
    try:
        cycle_id = decisions.cycle_id_of(src)
        if cycle_id:
            cycle_state = src.registry.get_cycle(cycle_id).state
    except Exception:
        cycle_id = cycle_state = None
    if events:
        pairs, source = _event_items(events), "events"
    elif cycle_id:
        pairs, source = _registry_items(src, cycle_id, cycle_state), "registry"
    else:
        pairs, source = [], "none"
    now, nxt = now_next(cycle_state, ctl, flow_data.current_stage(events))
    return {"now": now, "next": nxt, "rounds": group_rounds(pairs), "source": source, "cycle": cycle_id}
