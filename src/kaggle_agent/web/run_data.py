"""The data of the Run page (ticket 34): four questions in order, and the controls that make sense now.

1. ``where``: where are we (one line, one bar; when the run waits for the lead, what for and for how long).
2. ``ideas``: what is being done in the round (one short line per candidate).
3. ``winner``: who won the round (one card: model, features, the weight of each feature, score, baseline).
4. ``history``: how the best score changes over time (one line per run, the baseline dashed).

Everything is built from what the web already reads (``data``, ``flow_data``, ``overview_data``, the importance file of
the bundle); nothing new is computed here and nothing is written. A missing piece gives a plain sentence, never an error.
"""

import time
from datetime import datetime

from kaggle_agent.registry import NotFoundError

from . import charts, codes_text, data, decisions, flow_data, glossary, overview_data, plain, store

SHORT = 90  # characters of a hypothesis in a line
FEATURES_SHOWN = 6
HISTORY_RUNS = charts.MAX_SERIES
WAITING_WHAT = {"plan": "approve the plan", "guidance": "give guidance or continue",
                "review": "review the final report"}
STATE_WORDS = {"done": "done", "running": "running", "todo": "to do", "failed": "failed"}


def _now() -> float:
    return time.time()


def _cut(text, limit: int = SHORT) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    return (text[:limit].rsplit(" ", 1)[0] or text[:limit]).rstrip(" ,;:.") + "..."


def _stamp(text) -> float | None:
    try:
        return datetime.fromisoformat(str(text)).timestamp()
    except (TypeError, ValueError):
        return None


def _items(describe: dict | None, key: str) -> list[str]:
    value = (describe or {}).get(key)
    return [str(v) for v in value] if isinstance(value, list) else []


def _derived_names(describe: dict | None) -> set[str]:
    out = set()
    for item in (describe or {}).get("derived_features") or []:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            out.add(item["name"])
    return out


def _list_text(names: list[str], shown: int = FEATURES_SHOWN) -> str:
    if len(names) <= shown:
        return ", ".join(names)
    return f"{', '.join(names[:shown])} and {len(names) - shown} more"


# -- 2. the ideas of the round ---------------------------------------------------------------------------------


def _round_lists(src, run_id: str, core: dict) -> tuple[list, int | None]:
    setup = data.setup_round_id(run_id)
    return [r for r in core["rounds"] if r.round.id != setup], data.limits_view(src, core["cycle"])["effective"].get(
        "candidates")


def _complete(detail, per_round: int | None = None) -> bool:
    """Every candidate is closed and, when the limit is known, the round has all of them (a round whose last idea was
    not created yet is still open)."""
    return bool(detail.candidates) and all(c.outcome is not None for c in detail.candidates) \
        and (not per_round or len(detail.candidates) >= per_round)


def shown_round(rounds: list, running: bool, per_round: int | None = None):
    """The round to describe: the open one while the run works, else the last complete one (None before any)."""
    if not rounds:
        return None
    last = rounds[-1]
    if running and not _complete(last, per_round):
        return last
    complete = [r for r in rounds if _complete(r, per_round)]
    return complete[-1] if complete else (last if running else None)


def _describe_line(row: dict | None, hypothesis: str | None) -> str:
    """'XGBoost with Age, Fare, Sex' when the bundle described itself, else the shortened idea."""
    family = (row or {}).get("family")
    describe = (row or {}).get("describe")
    features = [f for f in _items(describe, "features_used")]
    if family or features:
        model = glossary.family_name(family) if family else "A model"
        return f"{model} with {_list_text(features)}" if features else model
    return _cut(hypothesis) or "An idea of the agent"


def ideas(src, run_id: str, core: dict, rows: list[dict], running: bool, metric) -> dict:
    rounds, per_round = _round_lists(src, run_id, core)
    detail = shown_round(rounds, running, per_round)
    if detail is None:
        return {"lines": [], "label": None, "empty": "No round has started yet: the ideas of the first round appear here."}
    by_attempt = {r["attempt"]: r for r in rows}
    number = 1 + [r.round.id for r in rounds].index(detail.round.id)
    lines = []
    for c in detail.candidates:
        row = by_attempt.get(c.attempt_id)
        if c.outcome == "succeeded":
            state = "done"
        elif c.outcome == "failed":
            state = "failed"
        elif c.outcome is None and running:
            state = "running"
        elif c.outcome == "inconclusive":
            state = "failed"
        else:
            state = "todo"
        score = core["mean_of"].get(c.attempt_id)
        lines.append({"text": _describe_line(row, (row or {}).get("hypothesis")), "state": state,
                      "words": STATE_WORDS[state],
                      "percent": glossary.percent_text(score.mean, metric) if state == "done" and score else None,
                      "score": score.mean if state == "done" and score else None})
    wanted = per_round or len(detail.candidates)
    tasks = list(detail.round.tasks)
    for index in range(len(lines), wanted):  # planned, not created yet
        lines.append({"text": _cut(tasks[index % len(tasks)]) if tasks else "An idea of the agent", "state": "todo",
                      "words": STATE_WORDS["todo"], "percent": None, "score": None})
    return {"lines": lines, "label": f"Round {number}", "number": number, "round_id": detail.round.id,
            "empty": None}


# -- 3. the winner -----------------------------------------------------------------------------------------------


def last_complete_round(src, run_id: str, core: dict):
    rounds, per_round = _round_lists(src, run_id, core)
    done = [r for r in rounds if _complete(r, per_round)]
    return (done[-1], 1 + [r.round.id for r in rounds].index(done[-1].round.id)) if done else (None, None)


def weights(project_dir, bundle_id) -> tuple[list[dict], str | None, set]:
    """``([{label, share}], why_not, measured)``: the weights of the importance file as shares of the positive importance;
    ``measured`` is every column the file names (a column that did not matter is measured but has no bar)."""
    if not bundle_id or project_dir is None or not store.BUNDLE_ID.fullmatch(str(bundle_id)):
        return [], "The weights of the features were not worked out for this model.", set()
    perm = store.read_importance(project_dir, bundle_id)
    if perm is None:
        return [], "The weights of the features are not available yet.", set()
    if perm.get("status") == "not_available":
        return [], "The weights of the features are not available for this model.", set()
    rows = [(str(r["feature"]), float(r["importance"])) for r in perm.get("features") or []
            if isinstance(r, dict) and isinstance(r.get("importance"), (int, float)) and r.get("feature") is not None]
    positive = [(name, max(value, 0.0)) for name, value in rows]
    total = sum(v for _, v in positive)
    measured = {name for name, _ in rows}
    if not rows:
        return [], "The weights of the features are not available for this model.", set()
    if total <= 0:
        return [], "Scrambling any single feature did not change the score, so no feature stands out.", measured
    return [{"label": name, "share": value / total} for name, value in positive if value > 0], None, measured


def winner(src, run_id: str, core: dict, rows: list[dict], metric, project_dir) -> dict | None:
    detail, number = last_complete_round(src, run_id, core)
    if detail is None:
        return None
    direction = core["protocol"]["direction"]
    scored = [(core["mean_of"][c.attempt_id].mean, c) for c in detail.candidates
              if c.outcome == "succeeded" and c.attempt_id in core["mean_of"]]
    if not scored:
        return {"label": f"Round {number}", "number": number, "none": True,
                "text": "No idea of this round gave a score."}
    scored.sort(key=lambda t: (-t[0] if direction == "max" else t[0], t[1].iteration))
    score, best = scored[0]
    row = next((r for r in rows if r["attempt"] == best.attempt_id), None) or {}
    describe = row.get("describe")
    derived = _derived_names(describe)
    used = _items(describe, "features_used")
    raw_used = [f for f in used if f not in derived]
    bars, why, measured = weights(project_dir, row.get("bundle_id"))
    weighted = measured
    baseline = core["baseline"].mean if core["baseline"] else None
    diff = None if baseline is None else (score - baseline if direction == "max" else baseline - score)
    return {
        "label": f"Round {number}", "number": number, "none": False,
        "model": glossary.family_name(row.get("family")) if row.get("family") else "A model of the agent",
        "idea": _cut(row.get("hypothesis") or ""),
        "features": raw_used, "features_text": _list_text(raw_used, 12) if raw_used else None,
        "derived": sorted(derived), "derived_text": _list_text(sorted(derived), 8) if derived else None,
        "percent": glossary.percent_text(score, metric), "score": score,
        "baseline": glossary.percent_text(baseline, metric) if baseline is not None else None,
        "diff": glossary.points_text(diff, metric) if diff is not None else None,
        "diff_value": diff,
        "bars": charts.weight_bars(bars, lambda v: f"{v * 100:.0f}%") if bars else None,
        "bars_items": bars,
        "unweighted": [f for f in raw_used if f not in weighted] if (bars or weighted) else [],
        "no_weights": why, "bundle_id": row.get("bundle_id"),
    }


# -- 4. how it changes over time ---------------------------------------------------------------------------------


def _run_series(src, run_id: str, name: str):
    core = data._core(src, run_id)
    direction = core["protocol"]["direction"]
    setup = data.setup_round_id(run_id)
    per_round = data.limits_view(src, core["cycle"])["effective"].get("candidates")
    best, points, n = None, [], 0
    for r in core["rounds"]:
        if r.round.id == setup or not r.candidates:
            continue
        n += 1
        for c in r.candidates:
            point = core["mean_of"].get(c.attempt_id)
            if c.outcome == "succeeded" and point is not None and (
                    best is None or (point.mean > best if direction == "max" else point.mean < best)):
                best = point.mean
        if best is not None and _complete(r, per_round):
            points.append({"round": n, "score": best})
    baseline = core["baseline"].mean if core["baseline"] else None
    return {"name": name, "points": points}, baseline, core["protocol"]["metric"]


def history(src, run_id: str | None, run_ids: list[str]) -> dict:
    if run_id is None:
        return {"chart": None, "runs": 0, "empty": "The best score after each round appears here once a round is done."}
    metric = None
    series, baseline = [], None
    for index, cid in enumerate(run_ids, start=1):
        try:
            line, base, metric_ = _run_series(src, cid, f"Run {index}")
        except Exception:
            continue
        series.append(line)
        if cid == run_id:
            baseline, metric = base, metric_
    fmt = lambda v: glossary.percent_text(v, metric)  # noqa: E731
    chart = charts.multi_line_chart(series, baseline, fmt)
    if chart["empty"]:
        return {"chart": None, "runs": len(series),
                "empty": "The best score after each round appears here once a round is done."}
    names = [s["name"] for s in chart["series"]]
    return {"chart": chart, "runs": len(series), "baseline_text": fmt(baseline) if baseline is not None else None,
            "names": names, "empty": None}


# -- 1. where are we --------------------------------------------------------------------------------------------


def waiting_since(controller_state: dict | None, project_dir) -> float | None:
    exit_info = (controller_state or {}).get("exit") or {}
    stamp = _stamp(exit_info.get("at"))
    if stamp is None and project_dir is not None:
        last = store.read_json(store.project_path(project_dir, "last-run.json"), {}) or {}
        stamp = _stamp(last.get("at")) if isinstance(last, dict) else None
    return stamp


def step_label(src, controller_state: dict | None, events: list[dict]) -> str | None:
    try:
        flow = flow_data.build(src, controller_state, events)
        current = next((s for s in flow["steps"] if s["current"]), None)
        return current["label"].lower() if current else None
    except Exception:
        return None


def where(src, run: dict | None, status: dict, controller_state: dict | None, events: list[dict], project_dir) -> dict:
    if run is None:
        return {"line": "Nothing has run yet.", "value": 0, "max": 1, "bar": False, "waiting": None}
    total = max(int(run["rounds_planned"] or 0), 0)
    core = data._core(src, run["id"])
    rounds, per_round = _round_lists(src, run["id"], core)
    done = sum(1 for r in rounds if _complete(r, per_round))
    state = run["state"]
    step = step_label(src, controller_state, events)
    waiting = None
    if status["key"] == "waiting" and status["waiting"]:
        kind = status["waiting"]["kind"]
        what = WAITING_WHAT.get(kind, "make a decision")
        if kind == "guidance":
            what = f"give guidance after round {done}" if done else "give guidance"
        since = waiting_since(controller_state, project_dir)
        seconds = None if since is None else max(0.0, _now() - since)
        waiting = {"kind": kind, "what": what, "seconds": seconds,
                   "duration": glossary.duration_text(seconds) if seconds is not None else None}
        waiting["text"] = f"Waiting for you: {what}" + (f", for {waiting['duration']}" if waiting["duration"] else "")
    if state in ("PLANNING", "AWAITING_PLAN_APPROVAL", "SPLITTING", "BASELINE"):
        line = f"Getting ready, step: {step or 'plan'}"
    elif state == "ITERATING":
        line = f"Round {min(done + 1, total) if total else done + 1} of {total}" + (f", step: {step}" if step else "")
    elif state == "AWAITING_GUIDANCE":
        line = f"Round {done} of {total} is finished"
    elif state in ("REPORTING", "AWAITING_REVIEW"):
        line = f"All {done} rounds are done, step: report"
    elif state == "STOPPED":
        line = f"Finished after {done} of {total} rounds"
    else:
        line = plain.plain_state(state)
    return {"line": line, "value": done, "max": max(total, 1), "bar": state not in (
        "PLANNING", "AWAITING_PLAN_APPROVAL", "SPLITTING", "BASELINE"), "waiting": waiting, "done": done,
        "total": total}


# -- controls and the reason -----------------------------------------------------------------------------------


def controls(status_key: str, waiting_kind: str | None = None, cycle_state: str | None = None) -> dict:
    """Which buttons make sense now: never started: Start; running: Pause and Stop; paused, suspended, stopped or
    failed: Resume; waiting: the decision of what it waits for; finished: none."""
    out = {"start": False, "pause": False, "stop": False, "resume": False, "decision": None, "none": False}
    if status_key == "not_started":
        out["start"] = True
    elif status_key == "running":
        out["pause"] = out["stop"] = True
    elif status_key == "waiting":
        out["decision"] = waiting_kind
    elif status_key in ("paused", "failed"):
        out["resume"] = cycle_state != "STOPPED"
    out["none"] = not any(v for k, v in out.items() if k != "none")
    return out


def explain(controller_state: dict | None, status: dict, last_run: dict | None = None) -> dict | None:
    """Why the run is not going and what to do, in plain words; None when nothing needs explaining."""
    state = controller_state or {}
    kind = state.get("state")
    exit_info = state.get("exit") or {}
    code = exit_info.get("code")
    text = None
    if kind == "running" and state.get("responsive") is False:
        text = codes_text.REASON_TEXT["stale"]
    elif kind == "suspended":
        text = codes_text.REASON_TEXT.get(state.get("suspended_kind") or "suspended") or codes_text.REASON_TEXT["suspended"]
    elif kind == "failed":
        if code is None and not exit_info:
            text = codes_text.REASON_TEXT["vanished"]
        else:
            text = codes_text.REASON_TEXT.get(code, codes_text.REASON_TEXT["unknown"])
    elif kind in ("paused", "stopped"):
        text = codes_text.REASON_TEXT.get(14 if kind == "paused" else 15)
    elif status.get("key") == "failed":
        text = "The run ended without a result: too many attempts failed one after the other. Open Details to see why."
    elif status.get("key") == "paused" and status.get("waiting"):
        text = "Your decision is saved, but the run is not going. Press Resume to continue."
    elif status.get("key") == "paused":
        text = "The run is not going. Nothing was lost: press Resume to continue."
    if text is None:
        return None
    return {"text": text, "code": code, "kind": kind}


# -- the plan, the choice of run ---------------------------------------------------------------------------------


def plan_summary(src, run_id: str, run: dict, project_dir) -> dict:
    plan = run.get("plan") or {}
    try:
        written = decisions.plan_view(src, run_id) or {}
    except Exception:
        written = {}
    info = data.read_project_file(project_dir) or {}
    target, competition = info.get("target"), info.get("competition")
    goal = (f"Predict {target}" + (f" in {competition}" if competition else "")) if target else (
        f"Do well in {competition}" if competition else "Do as well as possible on the competition")
    metric = written.get("metric") or plan.get("metric")
    validation = written.get("validation") or plan.get("validation")
    limits = run.get("limits_effective") or {}
    rounds = limits.get("rounds")
    per = limits.get("candidates")
    rounds_text = (f"Up to {rounds} rounds" + (f" of {per} ideas each" if per else "")) if rounds else "Number of rounds not set"
    return {"goal": goal, "metric": glossary.metric_name(metric) if metric else "-", "metric_raw": metric,
            "validation": _cut(validation, 140) if validation else "-", "rounds": rounds_text}


def run_choices(src, run_id: str | None, endpoint_url) -> dict:
    cycles = src.section("cycles", lambda: src.registry.list_cycles(), [])
    ids = [c.id for c in cycles]
    if len(ids) < 2 or run_id not in ids:
        return {"count": len(ids), "show": False, "ids": ids}
    index = ids.index(run_id)
    return {"count": len(ids), "show": True, "ids": ids, "index": index + 1, "label": f"Run {index + 1} of {len(ids)}",
            "prev": endpoint_url(ids[index - 1]) if index > 0 else None,
            "next": endpoint_url(ids[index + 1]) if index + 1 < len(ids) else None}


# -- everything the page needs -----------------------------------------------------------------------------------


def build(src, project_dir, controller_state: dict | None, status: dict, run_id: str | None, events: list[dict],
          endpoint_url) -> dict:
    """The context of ``run.html`` (``run_id`` None: the project has no run yet)."""
    out = {"run": None, "where": None, "ideas": None, "winner": None, "history": None, "plan": None,
           "choices": {"show": False, "count": 0, "ids": []}, "explain": None, "controls": None}
    last_run = store.read_json(store.project_path(project_dir, "last-run.json"), {}) if project_dir else {}
    run = None
    if run_id is not None:
        try:
            run = data.run_row(src, run_id)
        except NotFoundError:
            raise
        out["choices"] = run_choices(src, run_id, endpoint_url)
    out["run"] = run
    out["where"] = where(src, run, status, controller_state, events, project_dir)
    waiting_kind = status["waiting"]["kind"] if status.get("key") == "waiting" and status.get("waiting") else None
    out["controls"] = controls(status["key"], waiting_kind, run["state"] if run else None)
    out["explain"] = explain(controller_state, status, last_run if isinstance(last_run, dict) else None)
    out["state"] = status["key"]
    if run is None:
        out["ideas"] = {"lines": [], "label": None, "empty": "The ideas of each round appear here once the run starts."}
        out["history"] = history(src, None, [])
        return out
    core = data._core(src, run_id)
    metric = core["protocol"]["metric"]
    rows = overview_data.attempt_rows(src, run_id)
    running = status["key"] == "running"
    out["ideas"] = ideas(src, run_id, core, rows, running, metric)
    out["winner"] = winner(src, run_id, core, rows, metric, project_dir)
    ids = out["choices"]["ids"] or [run_id]
    out["history"] = history(src, run_id, ids)
    out["plan"] = plan_summary(src, run_id, run, project_dir)
    out["metric"] = glossary.metric_name(metric)
    return out
