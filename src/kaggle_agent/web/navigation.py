"""Which tab of a project and which sub-tab of a run an endpoint belongs to (ticket 31). Pure data."""

TABS = (  # key, label, endpoint, keyboard key
    ("overview", "Overview", "overview", "o"),
    ("live", "Live", "live_page", "l"),
    ("decisions", "Decisions", "decisions_page", "d"),
    ("runs", "Runs", "cycles", "r"),
    ("analytics", "Analytics", "analytics_tab", "a"),
    ("submission", "Submission", "submission_tab", "x"),
    ("settings", "Settings", "settings_page", "e"),
)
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

TAB_OF = {
    "overview": "overview",
    "live_page": "live",
    "decisions_page": "decisions",
    "cycles": "runs", "cycle": "runs", "rounds": "runs", "round_view": "runs", "attempts": "runs", "attempt": "runs",
    "traces": "runs", "trace_view": "runs", "report": "runs", "report_print": "runs", "bundle_page": "runs",
    "predict_page": "runs", "guidance": "runs", "history_page": "runs", "fork_page": "runs", "models_page": "runs",
    "model_family_page": "runs", "features_page": "runs",
    "analytics_tab": "analytics", "analytics_compare": "analytics", "analytics_paired": "analytics",
    "analytics_attempt": "analytics",
    "submission_tab": "submission", "submission_page": "submission", "gap_page": "submission",
    "settings_page": "settings", "setup": "settings", "run_control": "settings", "audit_page": "settings",
}
RUN_TAB_OF = {
    "cycle": "summary", "models_page": "models", "model_family_page": "models", "features_page": "features",
    "attempts": "attempts", "attempt": "attempts", "report": "report", "report_print": "report",
}
# endpoints that show the sub-tab strip of a run (the page has a ``run``)
RUN_PAGES = frozenset(RUN_TAB_OF) | {"rounds", "round_view", "traces", "trace_view", "guidance", "bundle_page",
                                     "predict_page"}
