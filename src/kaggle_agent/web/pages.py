"""HTML pages of the cockpit, GET only; they call the same ``data.py`` functions as the API."""

from flask import current_app, redirect, render_template, request, url_for

from . import analytics_pages, override_pages, report_export, run_data, status_api
from . import data, features_data, flow_data, models_data, overview_data, timeline_data
from . import audit, decisions, live, store
from kaggle_agent.proposals import ALLOWED_LIBRARIES


def _source() -> data.Source:
    return current_app.config["CURRENT_SOURCE"]()


def _page(template: str, src: data.Source, run: dict | None = None, **context):
    return render_template(template, run=run, warnings=src.warnings, **context)


def register(app) -> None:
    def get(rule: str):
        return app.route(rule, methods=["GET"], provide_automatic_options=False)

    @get("/")
    def project_root():
        """The Run page (ticket 34): four questions in order, the controls that make sense now, then Details."""
        src = _source()
        facts = status_api._facts()
        run_id = request.args.get("run") or (decisions.cycle_id_of(src) if project() else None)
        status = facts["status"]
        events = flow_data.read_events(project())[-2000:]
        rd = run_data.build(src, project(), facts["controller"], status, run_id, events,
                            lambda rid: url_for("project_root", run=rid))
        question = None
        if status["key"] == "waiting" and run_id == decisions.cycle_id_of(src):
            try:
                question = decisions.current_question(src)
            except Exception:
                question = None
        context = _run_context()
        context["state"] = facts["controller"] if facts["controller"].get("label") else context["state"]
        return _page("run.html", src, rd["run"], rd=rd, question=question, suppress_banner=True, **context)

    @get("/overview")
    def overview():
        """Results when the run has finished; otherwise one line with a link to Run (always 200)."""
        src = _source()
        status = status_api._facts()["status"]
        run_id = request.args.get("run") or decisions.cycle_id_of(src)
        if run_id is None or status["key"] != "finished":
            return _page("overview.html", src, ov=None, finished=False)
        run = data.run_row(src, run_id)
        return _page("overview.html", src, run, ov=overview_data.build(src, run_id), finished=True,
                     show_run_tabs=False)

    @get("/cycles/<path:cycle_id>/models/<family_slug>")
    def model_family_page(cycle_id, family_slug):
        src = _source()
        run = data.run_row(src, cycle_id)
        return _page("model_family.html", src, run, fam=models_data.family(src, cycle_id, family_slug),
                     show_run_tabs=True)

    @get("/cycles/<path:cycle_id>/models")
    def models_page(cycle_id):
        src = _source()
        run = data.run_row(src, cycle_id)
        return _page("models.html", src, run, models=models_data.build(src, cycle_id), show_run_tabs=True)

    @get("/cycles/<path:cycle_id>/features")
    def features_page(cycle_id):
        src = _source()
        run = data.run_row(src, cycle_id)
        return _page("features.html", src, run, fx=features_data.build(src, cycle_id), show_run_tabs=True)

    @get("/runs")
    def cycles():
        src = _source()
        q = request.args.get("q") or None
        rows = data.runs(src, q)
        for row in rows:  # the metric of each run, so its scores read as percentages (ticket 34)
            try:
                row["metric"] = data._core(src, row["id"])["protocol"]["metric"]
            except Exception:
                row["metric"] = None
        return _page("cycles.html", src, runs=rows, q=q or "")

    @get("/cycles/<path:cycle_id>/rounds/<path:round_id>")
    def round_view(cycle_id, round_id):
        src = _source()
        run = data.run_row(src, cycle_id)
        return _page("round.html", src, run, round=data.round_detail(src, cycle_id, round_id),
                     **override_pages.override_context(src, cycle_id))

    @get("/cycles/<path:cycle_id>/rounds")
    def rounds(cycle_id):
        src = _source()
        run = data.run_row(src, cycle_id)
        return _page("rounds.html", src, run, rounds=data.rounds(src, cycle_id))

    @get("/cycles/<path:cycle_id>/attempts")
    def attempts(cycle_id):
        src = _source()
        run = data.run_row(src, cycle_id)
        filters = {k: request.args.get(k)
                   for k in ("outcome", "round", "min_score", "max_score", "q")}
        rows = data.attempts(src, cycle_id, filters)
        round_ids = [r["id"] for r in data.rounds(src, cycle_id)]
        return _page("attempts.html", src, run, attempts=rows, filters=filters,
                     round_ids=round_ids, outcomes=("succeeded", "failed", "inconclusive", "open"))

    @get("/cycles/<path:cycle_id>/metrics")
    def metrics(cycle_id):
        return redirect(url_for("cycle", cycle_id=cycle_id), code=301)

    @get("/cycles/<path:cycle_id>/reports")
    def reports(cycle_id):
        return redirect(url_for("report", cycle_id=cycle_id), code=301)

    @get("/cycles/<path:cycle_id>/traces/<int:n>")
    def trace_view(cycle_id, n):
        src = _source()
        trace = data.role_trace(src, cycle_id, n)
        if request.headers.get("HX-Request"):
            return render_template("trace_fragment.html", trace=trace, cycle_id=cycle_id)
        run = data.run_row(src, cycle_id)
        return _page("trace_detail.html", src, run, trace=trace, cycle_id=cycle_id)

    @get("/cycles/<path:cycle_id>/traces")
    def traces(cycle_id):
        src = _source()
        run = data.run_row(src, cycle_id)
        role, round_id = request.args.get("role") or None, request.args.get("round") or None
        outcome, q = request.args.get("outcome") or None, request.args.get("q") or None
        calls = data.llm_calls(src, cycle_id, role, outcome, q)
        calls.sort(key=lambda c: (c["role"] or "", c["index"]))  # grouped per role
        by_role: dict = {}
        for c in calls:
            g = by_role.setdefault(c["role"], {"role": c["role"], "calls": 0, "not_ok": 0,
                                               "input_tokens": 0, "output_tokens": 0, "seconds": 0.0})
            g["calls"] += 1
            g["not_ok"] += c["outcome"] != "ok"
            g["input_tokens"] += c["input_tokens"] or 0
            g["output_tokens"] += c["output_tokens"] or 0
            g["seconds"] += c["duration_seconds"]
        traces_ = data.role_traces(src, cycle_id, role, round_id)
        round_ids = [r["id"] for r in data.rounds(src, cycle_id)]
        return _page("traces.html", src, run, calls=calls, by_role=list(by_role.values()), traces=traces_, role=role,
                     round_id=round_id, outcome=outcome, q=q or "", round_ids=round_ids,
                     roles=data.ROLE_NAMES)

    @get("/cycles/<path:cycle_id>/report")
    def report(cycle_id):
        src = _source()
        ctx = report_export.context(src, cycle_id)
        return _page("report.html", src, ctx.pop("run"), print_view=False, **ctx)

    @get("/cycles/<path:cycle_id>/guidance")
    def guidance(cycle_id):
        src = _source()
        run = data.run_row(src, cycle_id)
        return _page("guidance.html", src, run, items=data.guidance(src, cycle_id))

    @get("/cycles/<path:cycle_id>")
    def cycle(cycle_id):
        src = _source()
        summary = data.run_summary(src, cycle_id, request.args.get("best"))
        series = data.chart(src, cycle_id, request.args.get("best"))
        return _page("cycle.html", src, summary, summary=summary, chart=series,
                     bundles=data.bundles(src, cycle_id), submissions=data.submissions(src, cycle_id))

    @get("/attempts/<path:attempt_id>")
    def attempt(attempt_id):
        src = _source()
        detail = data.attempt_detail(src, attempt_id)
        run = data.run_row(src, detail["run_id"])
        return _page("attempt.html", src, run, a=detail, **override_pages.override_context(src, detail["run_id"]))

    def _global_redirect(name):
        links = current_app.config.get("ROOT_LINKS")
        if links is None:
            return None
        slug = request.script_root.rsplit("/", 1)[-1]
        return redirect(f"{links[name]}?project={slug}")

    @get("/suggestions")
    def suggestions():
        if (go := _global_redirect("suggestions")) is not None:
            return go
        src = _source()
        items = [{**i, "url": url_for("cycle", cycle_id=i["origin_cycle"]),
                  "spawned": [{"id": c, "url": url_for("cycle", cycle_id=c)} for c in i["spawned_cycles"]],
                  "project": None} for i in data.suggestions(src)]
        return _page("suggestions.html", src, items=items)

    # -- cockpit pages: live progress, run control, decisions, setup, environment, audit ----------

    def project():
        return current_app.config["PROJECT_DIR"]

    def controller():
        return current_app.config.get("CONTROLLER")

    @get("/live")
    def live_page():
        src = _source()
        ctl = controller()
        try:
            state = ctl.state() if ctl else {"state": "idle"}
        except Exception:
            state = {"state": "idle"}
        events = flow_data.read_events(project())[-2000:]
        recent = events[-60:]
        return _page("live.html", src, recent=recent, tl=timeline_data.build(src, state, events),
                     flow=flow_data.build(src, state, events))

    def _run_context() -> dict:
        ctl = controller()
        state = ctl.state() if ctl else {"state": "idle", "label": "idle", "text": "Nothing is running."}
        started = bool(project()) and store.exists(store.project_path(project(), "project.json"))
        history = [r for r in (audit.timeline(project()) if project() else [])
                   if str(r["what"]).startswith("run.") or r["what"] in (
                       "finished", "paused", "stopped", "suspended", "error")][-20:]
        return {"state": state, "started": started, "history": history,
                "auto_resume": store.approve_starts_run(project()) if project() else True}

    @get("/run")
    def run_control():
        """The old run control page: its buttons moved to the Run page (ticket 34)."""
        return redirect(url_for("project_root"))

    @get("/decisions")
    def decisions_page():
        src = _source()
        question = decisions.current_question(src) if project() else None
        cycle_id = decisions.cycle_id_of(src) if project() else None
        limits = None
        report = None
        if cycle_id:
            try:
                limits = data.limits_view(src, src.registry.get_cycle(cycle_id))
            except Exception:
                limits = None
            if question and question["kind"] == "review":
                report = data.final_report(src, cycle_id)
        statuses = decisions.decision_statuses(project()) if project() else []
        ctl = controller()
        # a saved decision is applied when the run resumes: offer the button unless a run is going
        offer = any(s["status"] == "pending" for s in statuses) and ctl is not None and not ctl.active()
        return _page("decisions.html", src, question=question, limits=limits, cycle_id=cycle_id,
                     statuses=statuses, resume_offer=offer,
                     conflicts=decisions.conflicts(project(), question) if project() else [],
                     lead=store.lead_toml_summary(project()) if project() else None,
                     notices=store.read_notices(project()) if project() else [], report=report)

    def _setup_context() -> dict:
        ctl = controller()
        raw = store.read_toml(ctl.config_path) if ctl else None
        started = bool(project()) and store.exists(store.project_path(project(), "project.json"))
        return {"cfg": raw or {}, "config_exists": raw is not None, "started": started,
                "libraries": list(ALLOWED_LIBRARIES)}

    @get("/setup")
    def setup():
        src = _source()
        return _page("setup.html", src, **_setup_context())

    @get("/settings")
    def settings_page():
        src = _source()
        return _page("settings.html", src, **_setup_context(),
                     entries=audit.timeline(project()) if project() else [])

    def _active_run(src):
        return decisions.cycle_id_of(src) if project() else None

    @get("/analytics")
    def analytics_tab():
        """Old project tab: the analytics of the active run, or the Run page when there is none (302)."""
        run_id = _active_run(_source())
        return redirect(url_for("analytics_compare", run_id=run_id) if run_id else url_for("project_root"))

    @get("/submission")
    def submission_tab():
        run_id = _active_run(_source())
        return redirect(url_for("submission_page", cycle_id=run_id) if run_id else url_for("project_root"))

    @get("/environment")
    def environment_page():
        src = _source()
        return _page("environment.html", src)

    analytics_pages.register(app)  # ticket 29: attempt analytics, compare and paired pages
    override_pages.register(app)  # ticket 30: bundle, predict, submission, gap, history, learnings, fork, print view

    @get("/audit")
    def audit_page():
        src = _source()
        return _page("audit.html", src, entries=audit.timeline(project()) if project() else [])
