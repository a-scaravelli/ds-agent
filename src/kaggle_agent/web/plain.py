"""Plain words for the main screens: internal names become sentences (ticket 31).

The cockpit keeps the raw names for a 'Technical details' view; everywhere else it shows these texts.
``INTERNAL_NAMES`` is the list a test scans the main screens for. Pure data and small functions, stdlib only.
"""

# the cycle states of ``loop.states`` (the web may not import the loop, so they are repeated; a test compares them)
CYCLE_STATES = ("PLANNING", "AWAITING_PLAN_APPROVAL", "SPLITTING", "BASELINE", "ITERATING",
                "AWAITING_GUIDANCE", "REPORTING", "AWAITING_REVIEW", "STOPPED")

STATE_TEXT = {
    "PLANNING": "The agent is writing the plan",
    "AWAITING_PLAN_APPROVAL": "Waiting for you: approve or change the plan",
    "SPLITTING": "Splitting the data into training and holdout",
    "BASELINE": "Measuring the simple baseline",
    "ITERATING": "Trying ideas, round by round",
    "AWAITING_GUIDANCE": "Waiting for you: give guidance or continue",
    "REPORTING": "Writing the final report",
    "AWAITING_REVIEW": "Waiting for you: review the final report",
    "STOPPED": "The run is over",
}

# what the question of each waiting state is, for the banner
WAITING_QUESTION = {
    "AWAITING_PLAN_APPROVAL": ("plan", "The run is waiting for you: approve or change the plan",
                               "Approve or change the plan"),
    "AWAITING_GUIDANCE": ("guidance", "The run is waiting for you: give guidance or continue",
                          "Give guidance or continue"),
    "AWAITING_REVIEW": ("review", "The run is waiting for you: review the final report",
                        "Review the final report"),
}

EVENT_TEXT = {
    "run_start": "The run started",
    "cycle_state": "The run moved to a new step",
    "stage_start": "A step started",
    "stage_end": "A step ended",
    "round_start": "A new round started",
    "candidate_start": "The agent started a new attempt",
    "candidate_end": "An attempt ended",
    "fold_start": "Checking an attempt on one part of the data",
    "fold_end": "Checked an attempt on one part of the data",
    "llm_call": "The agent asked the model for help",
    "guidance_recorded": "Your guidance was recorded",
    "waiting": "Waiting for you",
    "suspended": "The run was suspended",
    "error": "The run hit an error",
    "finished": "The run finished",
    "paused": "The run is paused",
    "stopped": "The run was stopped",
    "decision_applied": "Your decision was applied",
    "decision_stale": "A saved decision was out of date and was ignored",
    "limits_applied": "New limits were applied",
}

ROLE_TEXT = {
    "coordinator": "the coordinator",
    "data": "the data analyst",
    "feature_engineering": "the feature designer",
    "modeling": "the model builder",
    "reviewer": "the reviewer",
    "writer": "the code writer",
}

# what the agent does in each role, as a done sentence and a running sentence
ROLE_DONE = {
    "coordinator": "The agent wrote the plan",
    "data": "The agent looked at the data",
    "feature_engineering": "The agent designed the features",
    "modeling": "The agent built the models",
    "reviewer": "The agent reviewed the round",
    "writer": "The agent wrote the model code",
}
ROLE_NOW = {
    "coordinator": "The agent is writing the plan",
    "data": "The agent is looking at the data",
    "feature_engineering": "The agent is designing the features",
    "modeling": "The agent is building the models",
    "reviewer": "The agent is reviewing the round",
    "writer": "The agent is writing the model code",
}

DECISION_TEXT = {
    "plan_approve": "You approved the plan",
    "plan_revise": "You asked for a changed plan",
    "plan_own": "You wrote the plan yourself",
    "guidance": "You gave guidance",
    "review_accept": "You accepted the final report",
}

CONTROLLER_TEXT = {
    "idle": "Nothing is running",
    "running": "The run is working",
    "stopping": "The run is being stopped",
    "waiting": "The run is waiting for you",
    "suspended": "The run is suspended",
    "finished": "The run finished",
    "failed": "The run failed",
    "paused": "The run is paused",
    "stopped": "The run was stopped by you",
}

# the words a main screen must not show (a test scans for them as whole words)
INTERNAL_NAMES = (
    *CYCLE_STATES,
    *(name for name in EVENT_TEXT if "_" in name),
    *(name for name in DECISION_TEXT if "_" in name),  # "guidance" is also a plain word
    "feature_engineering", "auto_resume", "decisions.jsonl", "events.jsonl",
)


def plain_state(state) -> str:
    """The sentence of a cycle state, a controller state or a status token; unknown text is prettified."""
    text = str(state or "")
    if text in STATE_TEXT:
        return STATE_TEXT[text]
    if text in CONTROLLER_TEXT:
        return CONTROLLER_TEXT[text]
    return text.replace("_", " ").capitalize() if text else "Unknown"


def plain_event(type_: str, data: dict | None = None) -> str:
    """One sentence for an event (the type and a few of its numbers); never the raw type name."""
    data = data or {}
    role = data.get("role") or data.get("stage")
    if type_ == "stage_start" and role in ROLE_NOW:
        return ROLE_NOW[role]
    if type_ == "stage_end" and role in ROLE_DONE:
        return ROLE_DONE[role]
    if type_ == "waiting":
        return "Waiting for you: " + _question_words(data.get("state"), data.get("question"))
    if type_ == "cycle_state" and data.get("state") in STATE_TEXT:
        return STATE_TEXT[data["state"]]
    if type_ == "decision_applied" and data.get("kind") in DECISION_TEXT:
        return DECISION_TEXT[data["kind"]] + " and the run used it"
    if type_ == "suspended":
        return ("The run was suspended: the Claude login has expired" if data.get("kind") == "login"
                else "The run was suspended: the usage limit was reached")
    if type_ == "finished":
        return "The run finished"
    return EVENT_TEXT.get(type_, "Something happened")


def _question_words(state, question) -> str:
    if state in WAITING_QUESTION:
        return WAITING_QUESTION[state][2][0].lower() + WAITING_QUESTION[state][2][1:]
    text = str(question or "")
    if "plan" in text:
        return "approve or change the plan"
    if "guidance" in text:
        return "give guidance or continue"
    if "review" in text:
        return "review the final report"
    return "the run needs a decision"


AUDIT_TEXT = {
    "run.start": "You started the run", "run.resume": "You resumed the run", "run.pause": "You asked the run to pause",
    "run.stop": "You stopped the run", "config.save": "You saved the settings", "settings.change": "You changed a setting",
    "project.create": "You created the project", "limits.extend": "You changed the limits",
    "note.add": "You added a note", "note.edit": "You edited a note", "note.delete": "You deleted a note",
    "tags.set": "You set tags",
}


def audit_text(what) -> str:
    """A sentence for an audit entry (the raw name stays in the title of the cell)."""
    text = str(what or "")
    if text.startswith("decision."):
        return DECISION_TEXT.get(text[len("decision."):], "You made a decision")
    if text in AUDIT_TEXT:
        return AUDIT_TEXT[text]
    return text.replace(".", " ").replace("_", " ").capitalize() if text else "-"
