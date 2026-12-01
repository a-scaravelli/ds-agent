"""The 'waiting for you' state of a project page: banner, Decisions badge, header and two small GET endpoints.

``context`` is what the context processor of every project page injects (error pages included); a failure
here never breaks a page. ``/api/waiting`` and ``/api/project`` give the same facts as JSON.
"""

from flask import current_app, g, jsonify, url_for

from . import data, glossary, projects
from .plain import WAITING_QUESTION

API_VERSION = 1
KIND_TO_STATE = {"plan": "AWAITING_PLAN_APPROVAL", "guidance": "AWAITING_GUIDANCE", "review": "AWAITING_REVIEW"}


def _facts() -> dict:
    """status, waiting facts and the controller state of the current project (cached for the request)."""
    if "project_facts" in g:
        return g.project_facts
    controller = current_app.config.get("CONTROLLER")
    try:
        state = controller.state() if controller is not None else {"state": "idle"}
    except Exception:
        state = {"state": "idle"}
    try:
        src = current_app.config["CURRENT_SOURCE"]()
    except Exception:
        src = None
    status = projects.project_status(src, state)
    g.project_facts = {"status": status, "controller": state}
    return g.project_facts


def waiting_view(status: dict) -> dict:
    waiting = status["waiting"]
    kind = waiting["kind"] if waiting else None
    question = WAITING_QUESTION.get(KIND_TO_STATE.get(kind)) if kind else None
    active = status["key"] == "waiting"
    saved = bool(waiting) and waiting["status"] == "saved_not_started" and status["key"] == "paused"
    return {
        "active": active, "saved": saved, "count": 1 if active else 0, "kind": kind,
        "text": (question[1] if question else "The run is waiting for you") if active else None,
        "button": question[2] if question else "Open the decision",
        "saved_text": "Your decision is saved, but the run is not going. Press Resume to continue." if saved else None,
    }


def context() -> dict:
    """``waiting``, ``project_status`` and ``project_header`` for the templates; empty values on any failure."""
    try:
        facts = _facts()
        status = facts["status"]
        folder = current_app.config["PROJECT_DIR"]
        return {"waiting": waiting_view(status), "project_status": status,
                "project_header": {"name": folder.name if folder else None, "status": status}}
    except Exception:
        empty = {"active": False, "saved": False, "count": 0, "kind": None, "text": None, "button": None,
                 "saved_text": None}
        return {"waiting": empty, "project_status": None, "project_header": {"name": None, "status": None}}


def register(get) -> None:
    @get("/waiting")
    def waiting():
        view = waiting_view(_facts()["status"])
        view["url"] = url_for("decisions_page")
        return jsonify({"api_version": API_VERSION, "data": view, "warnings": []})

    @get("/project")
    def project():
        facts = _facts()
        status = facts["status"]
        folder = current_app.config["PROJECT_DIR"]
        src = current_app.config["CURRENT_SOURCE"]()
        runs = len(src.section("cycles", lambda: src.registry.list_cycles(), []))
        best = None
        if status["cycle"]:
            try:
                best = projects.best_text(src, status["cycle"])["text"]
            except Exception:
                best = None
        payload = {"name": folder.name if folder else None, "status": status["key"], "label": status["label"],
                   "text": status["text"], "runs": runs, "best": best, "warning": status["warning"],
                   "waiting": waiting_view(status)}
        return jsonify({"api_version": API_VERSION, "data": payload, "warnings": src.warnings})
