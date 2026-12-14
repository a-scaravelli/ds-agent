"""Fixtures of the 'cockpit simple run page' tests (ticket 34): projects with 0, 1 and 2+ runs in every state, importance
files, a competition lookup over the fake Kaggle client. Offline; every path comes from ``tmp_path``."""

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cockpit_v2_helpers import (
    FakeController,
    single_of,
    write_cockpit,
    write_describe,
)
from registry_helpers import add_round, make_attempt, make_cycle, make_execution

from kaggle_agent.registry import PartitionMetric, SqliteRegistry

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "src" / "kaggle_agent" / "web"
SLUG = "proj"
PREFIX = f"/p/{SLUG}"
STATES = ("PLANNING", "AWAITING_PLAN_APPROVAL", "SPLITTING", "BASELINE", "ITERATING", "AWAITING_GUIDANCE", "REPORTING",
          "AWAITING_REVIEW", "STOPPED")

# (attempt id, round index, validation score | None (failed) | "open" (started, no result), model family)
ROUND_ONE = (("t-base", 0, 0.78, "majority"), ("t-1-R1-c1", 1, 0.836, "xgboost"), ("t-1-R1-c2", 1, "open", None))
THREE_ROUNDS = (
    ("t-base", 0, 0.78, "majority"),
    ("t-1-R1-c1", 1, 0.80, "xgboost"), ("t-1-R1-c2", 1, 0.82, "lightgbm"), ("t-1-R1-c3", 1, 0.79, "linear"),
    ("t-1-R2-c1", 2, 0.84, "lightgbm"), ("t-1-R2-c2", 2, 0.83, "xgboost"), ("t-1-R2-c3", 2, None, "linear"),
    ("t-1-R3-c1", 3, 0.85, "xgboost"), ("t-1-R3-c2", 3, 0.84, "lightgbm"), ("t-1-R3-c3", 3, 0.83, "linear"),
)
FEATURES = {"t-1-R1-c1": ["Age", "Fare", "Sex"], "t-1-R2-c1": ["Age", "Fare", "Sex", "Pclass", "Embarked"],
            "t-1-R3-c1": ["Age", "Fare", "Sex", "Pclass", "Embarked"]}


def build_runs(folder, cycles, metric="accuracy", direction="maximize", features=None, candidates=3, rounds=5,
               describe=True, project_json=True):
    """A project folder with ONE registry that holds several cycles.

    ``cycles``: list of ``{id, state, attempts}`` (attempts as ``THREE_ROUNDS``). The first cycle is the project's own,
    the others are forks listed in ``cycles.json`` (so the last one is the ACTIVE run).
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    reg = SqliteRegistry(folder / "registry.db")
    features = features if features is not None else FEATURES
    for index, spec in enumerate(cycles):
        cycle = spec["id"]
        suffix = "" if index == 0 else f"-{cycle}"
        reg.add_cycle(make_cycle(cycle, project_id=folder.name, iterations=rounds, stagnation_k=2,
                                 state=spec.get("state", "ITERATING"),
                                 parameters={"candidates": candidates, "iterations": rounds}))
        by_round: dict = {}
        for aid, rnd, score, family in spec.get("attempts", ()):
            name = f"{aid}{suffix}"
            reg.add_attempt(cycle, make_attempt(name, what_changed="Changed the settings", hypothesis="Try a smaller learning rate"),
                            f"fp-{name}")
            if score == "open":
                pass
            elif score is None:
                reg.add_execution(make_execution(name, outcome="failed", failure_kind="hypothesis_falsified",
                                                 reason="boom"))
                reg.close_attempt(name, "failed")
            else:
                reg.add_execution(make_execution(name, config={"bundle_id": f"{name}-b"},
                                                 metrics=[PartitionMetric("validation", score, 0.01)]))
                reg.close_attempt(name, "concluded")
            by_round.setdefault(rnd, []).append(name)
        for rnd, ids in sorted(by_round.items()):
            add_round(reg, f"{cycle}-R{rnd}", cycle, (f"task {rnd} a", f"task {rnd} b"), tuple(ids))
    reg.close()
    first = cycles[0]["id"]
    if project_json:
        (folder / "project.json").write_text(json.dumps({
            "cycle_id": first, "competition": "titanic", "target": "Survived", "metric": metric,
            "direction": direction,
            "protocol": {"metric": metric, "direction": direction, "validation_scheme": "kfold", "repetitions": 1,
                         "threshold_k": 1.0, "seed": 1}, "version": 1}), encoding="utf-8")
    if len(cycles) > 1:
        (folder / "cycles.json").write_text(json.dumps({"cycles": [
            {"cycle_id": c["id"], "origin": {"cycle_id": first}} for c in cycles[1:]]}), encoding="utf-8")
    if describe:
        for spec in cycles:
            suffix = "" if spec is cycles[0] else f"-{spec['id']}"
            for aid, rnd, score, family in spec.get("attempts", ()):
                if isinstance(score, float) and family:
                    write_describe(folder, f"{aid}{suffix}-b",
                                   {"model_family": family,
                                    "features_used": features.get(aid, ["Age", "Fare"])})
    return folder


def served(tmp_path, cycles, state_of=None, name=SLUG, **kwargs):
    """``(folder, Root)``: a single project over ``cycles`` served with a fake controller (nothing runs for real)."""
    folder = build_runs(Path(tmp_path).resolve() / name, cycles, **kwargs)
    return folder, single_of(folder)


def one_run(tmp_path, state="ITERATING", attempts=THREE_ROUNDS, cycle="t-1", **kwargs):
    return served(tmp_path, [{"id": cycle, "state": state, "attempts": attempts}], **kwargs)


def never_started(tmp_path, name=SLUG):
    """A project folder with only a config.toml: no project.json, no registry."""
    folder = Path(tmp_path).resolve() / name
    (folder / "cockpit").mkdir(parents=True)
    (folder / "config.toml").write_text('[project]\nfolder = "."\n\n[competition]\nslug = "titanic"\n', encoding="utf-8")
    return folder, single_of(folder)


def controller(root) -> FakeController:
    (project,) = root.root.projects()
    return root.app.registry.controller_for(project)


def iso(seconds_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)).isoformat()


def write_exit(folder, code, seconds_ago=180, meaning="x"):
    folder = Path(folder)
    (folder / "cockpit").mkdir(parents=True, exist_ok=True)
    (folder / "cockpit" / "exit.json").write_text(json.dumps(
        {"code": code, "meaning": meaning, "at": iso(seconds_ago), "pid": 1}), encoding="utf-8")


def write_last_run(folder, outcome, state="ITERATING", reason="", seconds_ago=180):
    (Path(folder) / "last-run.json").write_text(json.dumps(
        {"outcome": outcome, "state": state, "reason": reason, "at": iso(seconds_ago)}), encoding="utf-8")


def write_run_json(folder, pid=2_000_000_000):
    """A run.json of a process that is gone (a pid no machine has)."""
    (Path(folder) / "cockpit").mkdir(parents=True, exist_ok=True)
    (Path(folder) / "cockpit" / "run.json").write_text(json.dumps(
        {"pid": pid, "pgid": pid, "start_time": "x", "command": "start", "started_at": iso(600),
         "stop_requested": False}), encoding="utf-8")


def write_importance(folder, bundle_id, rows, status="done"):
    path = Path(folder) / "analytics" / "importance" / f"{bundle_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"v": 1, "bundle_id": bundle_id, "status": status,
                                "features": [{"feature": f, "importance": v, "std": 0.0, "partitions": 2}
                                             for f, v in rows]}), encoding="utf-8")


def set_state(folder, cycle, state):
    reg = SqliteRegistry(Path(folder) / "registry.db")
    try:
        reg.set_cycle_state(cycle, state)
    finally:
        reg.close()


def get(root, path="/", **kwargs):
    return root.get(f"{PREFIX}{path}", **kwargs)


def html(root, path="/") -> str:
    response = get(root, path)
    assert response.status_code == 200, (path, response.status_code)
    return response.get_data(as_text=True)


def tab_labels(page: str) -> list[str]:
    nav = re.search(r'<nav class="tabs" aria-label="Project">(.*?)</nav>', page, flags=re.S)
    assert nav, "no project tabs"
    return [re.sub(r"<[^>]+>", "", a).strip() for a in re.findall(r"<a [^>]*>(.*?)</a>", nav.group(1), flags=re.S)]


def blocks(page: str) -> list[str]:
    return re.findall(r'<section class="run-block [^"]*" data-block="(\w+)"', page)


def visible_text(page: str) -> str:
    """The text a reader sees: no scripts, no styles, no closed ``<details>`` content, tags and spaces collapsed."""
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", page, flags=re.S)
    text = re.sub(r"<details(?![^>]*\bopen\b)[^>]*>(.*?)</details>", lambda m: " " + (
        re.search(r"<summary[^>]*>(.*?)</summary>", m.group(1), flags=re.S) or [None, ""])[1] + " ", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    for src, dst in (("&amp;", "&"), ("&#39;", "'"), ("&quot;", '"'), ("&lt;", "<"), ("&gt;", ">"), ("&plusmn;", "±")):
        text = text.replace(src, dst)
    return re.sub(r"\s+", " ", text).strip()


def main_view(page: str) -> str:
    """The visible text of ``<main>`` only (the side navigation and the header are not part of a page's own view)."""
    inner = re.search(r"<main[^>]*>(.*)</main>", page, flags=re.S)
    return visible_text(inner.group(1) if inner else page)


def write_events(folder, events):
    write_cockpit(Path(folder), "events.jsonl", events)

