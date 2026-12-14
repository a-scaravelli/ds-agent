"""Which tab of a project an endpoint belongs to, and where the detail pages are (tickets 31 and 34). Pure data.

Ticket 34: a project has two tabs, RUN and SETTINGS, and a third one, RESULTS, on the right ONLY when the run has
finished. Every other page (rounds, traces, guidance, bundle, compare, submission, models, features, attempts, report,
analytics, live, decisions, runs) is reachable from ONE closed 'Details' section at the bottom of Run and of Results.
There is no second row of tabs.
"""

RUN_TAB = ("run", "Run", "project_root", "r")
SETTINGS_TAB = ("settings", "Settings", "settings_page", "e")
RESULTS_TAB = ("results", "Results", "overview", "o")
TABS = (RUN_TAB, SETTINGS_TAB, RESULTS_TAB)  # every tab there can be, in order (the old name of the tuple)

# the older sub-tab strip of a run: kept as data, no longer shown (``show_run_tabs`` is always false)
RUN_TABS = (  # key, label, endpoint
    ("summary", "Summary", "cycle"),
    ("models", "Models", "models_page"),
    ("features", "Features", "features_page"),
    ("attempts", "Attempts", "attempts"),
    ("report", "Report", "report"),
)
RUN_MORE = (  # reachable pages of a run that are not one of the five sub-tabs
    ("Rounds", "rounds"), ("LLM trace", "traces"), ("Guidance", "guidance"), ("Bundle and predict", "bundle_page"),
    ("Compare and history", "analytics_compare"), ("Submission and gap", "submission_page"),
)

# the chips of the Details section: (label, endpoint, how the URL is made). 'run': cycle_id=<run>, 'compare': run_id=<run>,
# 'plain': no argument. Order = the order on the page.
DETAIL_LINKS = (
    ("Rounds", "rounds", "run"), ("LLM trace", "traces", "run"), ("Guidance history", "guidance", "run"),
    ("Bundle and predict", "bundle_page", "run"), ("Compare and history", "analytics_compare", "compare"),
    ("Submission and gap", "submission_page", "run"), ("Models", "models_page", "run"),
    ("Features", "features_page", "run"), ("Attempts", "attempts", "run"), ("Report", "report", "run"),
    ("Run summary", "cycle", "run"), ("Analytics", "analytics_tab", "plain"),
    ("Live", "live_page", "plain"), ("Decisions and limits", "decisions_page", "plain"),
    ("All runs", "cycles", "plain"),
)

TAB_OF = {
    "project_root": "run",
    "overview": "results",
    "settings_page": "settings", "setup": "settings", "run_control": "settings", "audit_page": "settings",
}
# every other page of a project is a detail of the run: the Run tab stays the current one
DETAIL_ENDPOINTS = frozenset({
    "live_page", "decisions_page", "cycles", "cycle", "rounds", "round_view", "attempts", "attempt", "traces",
    "trace_view", "report", "report_print", "bundle_page", "predict_page", "guidance", "history_page", "fork_page",
    "models_page", "model_family_page", "features_page", "analytics_tab", "analytics_compare", "analytics_paired",
    "analytics_attempt", "submission_tab", "submission_page", "gap_page", "learnings_page",
})
RUN_TAB_OF = {
    "cycle": "summary", "models_page": "models", "model_family_page": "models", "features_page": "features",
    "attempts": "attempts", "attempt": "attempts", "report": "report", "report_print": "report",
}
RUN_PAGES = frozenset(RUN_TAB_OF) | {"rounds", "round_view", "traces", "trace_view", "guidance", "bundle_page",
                                     "predict_page"}


def tabs_for(status_key: str | None) -> tuple:
    """RUN and SETTINGS always; RESULTS on the right only when the run has finished."""
    return (RUN_TAB, SETTINGS_TAB) + ((RESULTS_TAB,) if status_key == "finished" else ())


def current_tab(endpoint: str | None) -> str | None:
    if endpoint in TAB_OF:
        return TAB_OF[endpoint]
    return "run" if endpoint in DETAIL_ENDPOINTS else None


def detail_links(url_for, run_id: str | None) -> list[dict]:
    """The chips of the Details section; the pages of a run need a run, the others do not."""
    out = []
    for label, endpoint, how in DETAIL_LINKS:
        if how == "plain":
            url = url_for(endpoint)
        elif run_id is None:
            continue
        elif how == "compare":
            url = url_for(endpoint, run_id=run_id)
        else:
            url = url_for(endpoint, cycle_id=run_id)
        out.append({"label": label, "url": url, "endpoint": endpoint})
    return out
