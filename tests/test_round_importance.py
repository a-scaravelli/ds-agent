"""Ticket 34, engine step: the importance of the winner of every round (cases 30, 31, 32, 33).

Fake end-to-end runs with the real flow, the real bundles and the in-process sandbox. ``ROUND_IMPORTANCE_ON`` makes
``conftest.py`` leave the new wrapper in the chain for this module.
"""

import json
import sqlite3
import time
from types import SimpleNamespace

import pytest
from analytics_helpers import make_world
from orchestrator_helpers import GUIDE_CONTINUE, PLAN_APPROVE, REVIEW_ACCEPT, World
from overrides_helpers import FIRST, SECOND, fork, stopped_world
from pipeline_helpers import MAJORITY_MODEL
from test_analytics_importance_job import X2_MODEL

from kaggle_agent.orchestrator import build, importance, round_importance
from kaggle_agent.orchestrator.cockpit import CockpitFiles
from kaggle_agent.orchestrator.config import load_config

ROUND_IMPORTANCE_ON = True


def configured(tmp_path, rounds=3, candidates=3, pause_every=1, model=X2_MODEL) -> World:
    world = make_world(tmp_path, model=lambda n, b: model)
    text = (world.config.read_text(encoding="utf-8").replace("rounds = 2", f"rounds = {rounds}")
            .replace("candidates = 1", f"candidates = {candidates}")
            .replace("stagnation = 2", "stagnation = 9").replace("pause_every = 1", f"pause_every = {pause_every}"))
    world.config.write_text(text, encoding="utf-8")
    return world


def resume(world, *lines, supervised=False):
    world.lead(PLAN_APPROVE + "".join(GUIDE_CONTINUE.format(n=n) for n in lines[-1:]))
    return world.run("resume", *(["--supervised"] if supervised else []))[0]


def read(world):
    reg = world.registry()
    cycle = reg.list_cycles()[-1].id
    return reg, cycle


def winners(world, cycle=None) -> dict[str, str]:
    """round id -> bundle id of the best succeeded candidate (validation mean, higher is better, first on ties)."""
    reg = world.registry()
    try:
        cycle = cycle or reg.list_cycles()[0].id
        out = {}
        series = reg.metric_series(cycle, "validation")
        for r in reg.list_rounds_with_candidates(cycle):
            done = {c.attempt_id for c in r.candidates if c.outcome == "succeeded"}
            if r.round.id.endswith("R0") or not done:
                continue
            best = min((p for p in series if p.attempt_id in done), key=lambda p: (-p.mean, p.iteration))
            out[r.round.id] = importance._bundle_of(reg, best.attempt_id)
        return out
    finally:
        reg.close()


def files(world) -> dict[str, dict]:
    folder = world.project / "analytics" / "importance"
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))} if folder.exists() else {}


def run_all(world, rounds_after_start, supervised=False):
    flag = ["--supervised"] if supervised else []
    assert world.run("start", *flag)[0] == 10
    world.lead(PLAN_APPROVE)
    codes = [world.run("resume", *flag)[0]]
    for n in rounds_after_start:
        world.lead(PLAN_APPROVE + GUIDE_CONTINUE.format(n=n))
        codes.append(world.run("resume", *flag)[0])
    return codes


# 30
def test_the_winner_gets_its_importance_at_the_end_of_every_round_with_guidance(tmp_path):
    world = configured(tmp_path, rounds=3, candidates=3, pause_every=1)
    run_all(world, [1, 2])
    expect, found = winners(world), files(world)
    assert len(expect) == 3 and set(found) == set(expect.values())  # one file per round, for no other candidate
    for data in found.values():
        assert data["status"] == "done" and data["repeats"] == 2 and data["partitions"] == ["r0/f0", "r0/f1"]
        assert len(data["features"]) <= 20


def test_the_rows_equal_a_manual_job_on_the_same_columns_and_partitions(tmp_path):
    world = configured(tmp_path, rounds=2, candidates=2)
    run_all(world, [])
    (bundle, data), = files(world).items()
    config = load_config(str(world.config))
    manual = importance.compute_importance(config, data["attempt"], None, world.sandbox, repeats=2, max_partitions=2)
    assert manual["features"] == data["features"] and manual["partitions"] == data["partitions"]
    full = importance.compute_importance(config, data["attempt"], None, world.sandbox)
    assert full["repeats"] == importance.REPEATS and len(full["partitions"]) >= len(data["partitions"])


def test_the_job_start_total_follows_the_cut_of_partitions(tmp_path):
    world = configured(tmp_path, rounds=2, candidates=1)
    run_all(world, [])
    (data,) = files(world).values()
    config = load_config(str(world.config))
    importance.compute_importance(config, data["attempt"], "abcdef012345", world.sandbox, max_partitions=1)
    lines = (world.project / "cockpit" / "jobs" / "abcdef012345.progress.jsonl").read_text(encoding="utf-8").splitlines()
    start = json.loads(lines[0])
    assert start["total"] == 1 * len(data["features"]) and importance.REPEATS == 3


def test_a_pause_for_guidance_every_two_rounds_gets_all_three_transitions_and_a_resume_recomputes_nothing(tmp_path):
    world = configured(tmp_path, rounds=3, candidates=2, pause_every=2)
    assert world.run("start")[0] == 10
    world.lead(PLAN_APPROVE)
    assert world.run("resume")[0] == 10  # rounds 1 (ITERATING -> ITERATING) and 2 (-> AWAITING_GUIDANCE) are done
    expect = winners(world)
    assert len(expect) == 2 and set(files(world)) == set(expect.values())
    before = {k: (world.project / "analytics" / "importance" / f"{k}.json").read_bytes() for k in files(world)}
    world.lead(PLAN_APPROVE + GUIDE_CONTINUE.format(n=2))
    assert world.run("resume")[0] == 10  # round 3 ends in REPORTING
    expect, found = winners(world), files(world)
    assert len(expect) == 3 and set(found) == set(expect.values())
    for k, raw in before.items():  # a bundle that has its file is not computed again
        assert (world.project / "analytics" / "importance" / f"{k}.json").read_bytes() == raw


def test_a_forked_run_never_fails_and_each_round_gets_a_file_or_a_marker(tmp_path):
    world = stopped_world(tmp_path)
    assert fork(world, "toy-1-R1-c1")[0] == 10
    for n in (1, 2):
        world.lead(PLAN_APPROVE + GUIDE_CONTINUE.format(n=n))
        assert world.run("resume", "--supervised")[0] == 10
    reg = world.registry()
    try:
        assert reg.get_cycle(SECOND).state == "AWAITING_REVIEW"
    finally:
        reg.close()
    found = files(world)
    for bundle in winners(world, SECOND).values():
        assert found[bundle]["status"] in ("done", "not_available")


class Fake:
    """A registry stand-in for the unit tests of the winner choice."""

    def __init__(self, rounds, series, reports, state="ITERATING"):
        self.rounds, self.series, self.reports, self.state = rounds, series, reports, state

    def list_rounds_with_candidates(self, cycle):
        return self.rounds

    def metric_series(self, cycle, partition):
        return self.series

    def list_reviewer_reports(self, cycle):
        return [SimpleNamespace(round_id=r) for r in self.reports]

    def get_cycle(self, cycle):
        return SimpleNamespace(state=self.state)


def rnd(rid, *outcomes):
    cands = [SimpleNamespace(attempt_id=f"{rid}-c{i}", outcome=o) for i, o in enumerate(outcomes, 1)]
    return SimpleNamespace(round=SimpleNamespace(id=rid), candidates=cands)


def point(attempt, mean, it):
    return SimpleNamespace(attempt_id=attempt, mean=mean, iteration=it)


def wrapper(fake, maximize=True):
    return round_importance.RoundImportanceRegistry(fake, None, "t-1", None, maximize)


def test_a_round_cut_short_gets_no_winner_and_an_empty_next_round_is_ignored():
    setup, one = rnd("t-1-R0", "succeeded"), rnd("t-1-R1", "succeeded", "succeeded")
    series = [point("t-1-R1-c1", 0.7, 1), point("t-1-R1-c2", 0.8, 2)]
    ok = wrapper(Fake([setup, one, rnd("t-1-R2")], series, ["t-1-R1"]))
    assert ok.winner_of_last_round() == "t-1-R1-c2"  # the opened, still empty round 2 is ignored
    assert wrapper(Fake([setup, one], series, ["t-1-R1"]), maximize=False).winner_of_last_round() == "t-1-R1-c1"
    assert wrapper(Fake([setup, one], series, []) ).winner_of_last_round() is None  # no report: cut short
    open_round = rnd("t-1-R1", "succeeded", None)
    assert wrapper(Fake([setup, open_round], series, ["t-1-R1"])).winner_of_last_round() is None
    failed = rnd("t-1-R1", "failed", "failed")
    assert wrapper(Fake([setup, failed], series, ["t-1-R1"])).winner_of_last_round() is None


def test_only_a_stored_iterating_state_is_a_round_end():
    calls = []

    class Inner(Fake):
        def set_cycle_state(self, cycle, state):
            calls.append(("state", state))

    inner = Inner([], [], [], state="AWAITING_GUIDANCE")
    w = wrapper(inner)
    w._round_step = lambda: calls.append("step")
    w.set_cycle_state("t-1", "ITERATING")
    w.set_cycle_state("other", "ITERATING")
    inner.state = "ITERATING"
    w.set_cycle_state("t-1", "REPORTING")
    w.set_cycle_state("t-1", "AWAITING_REVIEW")
    assert calls == [("state", "ITERATING"), ("state", "ITERATING"), "step", ("state", "REPORTING"),
                     ("state", "AWAITING_REVIEW")]


def test_a_round_cut_short_by_consecutive_failures_gets_no_file(tmp_path):
    bad = MAJORITY_MODEL.replace("def fit(train):\n", "def fit(train):\n    raise RuntimeError('always')\n", 1)
    world = configured(tmp_path / "w", rounds=3, candidates=3, model=bad)
    text = world.config.read_text(encoding="utf-8").replace("fix_retries = 1", "fix_retries = 0\nmax_consecutive_failures = 1")
    world.config.write_text(text, encoding="utf-8")
    world.run("start")
    world.lead(PLAN_APPROVE)
    world.run("resume")
    assert files(world) == {}


# 31
def force(monkeypatch, error):
    def boom(*args, **kwargs):
        raise error
    monkeypatch.setattr(importance, "compute_importance", boom)


@pytest.mark.parametrize("error", [RuntimeError("boom"), FileNotFoundError("no bundle"),
                                   ValueError("the protocol of the first cycle does not match")])
def test_a_failing_step_records_not_available_and_the_round_goes_on(tmp_path, monkeypatch, error):
    force(monkeypatch, error)
    world = configured(tmp_path, rounds=4, candidates=2, pause_every=2)  # round 1 ends ITERATING -> ITERATING
    assert world.run("start")[0] == 10
    world.lead(PLAN_APPROVE)
    assert world.run("resume")[0] == 10 and world.state() == "AWAITING_GUIDANCE"
    found = files(world)
    assert set(found) == set(winners(world).values()) and len(found) == 2
    assert all(d["status"] == "not_available" and d["features"] == [] and d["reason"] for d in found.values())
    reg = world.registry()
    try:
        cycle = reg.list_cycles()[0].id
        assert all(a.outcome != "failed" for r in reg.list_rounds_with_candidates(cycle) for a in r.candidates)
    finally:
        reg.close()


def test_the_time_limit_writes_a_partial_result(tmp_path, monkeypatch):
    monkeypatch.setattr(round_importance, "ROUND_IMPORTANCE_SECONDS", -1.0)
    world = configured(tmp_path, rounds=2, candidates=1)
    run_all(world, [])
    (data,) = files(world).values()
    assert data["status"] == "time_limit" and data["features"] == [] and world.state() == "AWAITING_GUIDANCE"


def test_the_run_page_says_not_available_and_answers_200(tmp_path, monkeypatch):
    from analytics_helpers import client_of
    force(monkeypatch, RuntimeError("boom"))
    world = configured(tmp_path, rounds=2, candidates=1)
    run_all(world, [])
    client = client_of(world)
    response = client.get("/")
    assert response.status_code == 200 and "not available" in response.get_data(as_text=True).lower()


# 32
TABLES = ("attempts", "executions", "metrics", "comparisons", "rounds", "cycles")


def dump(world) -> dict:
    db = sqlite3.connect(world.project / "registry.db")
    try:
        names = [r[0] for r in db.execute("select name from sqlite_master where type='table' order by name")]
        out = {}
        for name in names:
            cols = [c[1] for c in db.execute(f"pragma table_info({name})")]
            keep = [c for c in cols if not c.endswith("_at") and c not in ("created", "updated", "timestamp", "ts")]
            if name == "llm_calls":  # wall-clock noise, not a result
                continue
            if name == "executions":
                keep = keep[:4]
            if keep:
                rows = db.execute(f"select {','.join(keep)} from {name}").fetchall()
                out[name] = sorted((repr(r).replace(str(world.base), "<base>") for r in rows))
        return out
    finally:
        db.close()


@pytest.mark.parametrize("pause_every, rounds, after", [(1, 3, [1, 2]), (2, 3, [2])])
def test_scores_selection_and_the_registry_do_not_change_with_the_step_on_or_off(tmp_path, monkeypatch, pause_every, rounds, after):
    on = configured(tmp_path / "on", rounds=rounds, candidates=2, pause_every=pause_every)
    run_all(on, after)
    monkeypatch.setattr(build, "RoundImportanceRegistry", lambda inner, *a, **k: inner)
    off = configured(tmp_path / "off", rounds=rounds, candidates=2, pause_every=pause_every)
    run_all(off, after)
    assert files(on) and not files(off)
    assert dump(on) == dump(off) and on.state() == off.state()
    assert "holdout" not in json.dumps(files(on))


def test_the_step_reads_no_holdout_and_writes_nothing_to_the_registry():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(round_importance))
    tree.body[0].value.value = ""  # the module docstring
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not [n for n in names if "holdout" in n.lower() or n.startswith(("add_", "update_", "close_"))]
    assert "kaggle_agent.web" not in inspect.getsource(round_importance)


# 33
def test_the_real_chain_resolves_check_pause_through_both_delegations_and_a_pause_is_honoured(tmp_path, monkeypatch):
    from kaggle_agent.orchestrator import service
    world = configured(tmp_path, rounds=3, candidates=2)
    seen = []
    real_build = service.build_context

    def spy(*args, **kwargs):
        built = real_build(*args, **kwargs)
        registry = built.ctx.registry
        seen.append((type(registry).__name__, type(registry._inner).__name__, type(registry._inner._inner).__name__,
                     callable(getattr(registry, "check_pause", None))))
        return built

    monkeypatch.setattr(service, "build_context", spy)
    assert world.run("start", "--supervised")[0] == 10
    world.lead(PLAN_APPROVE)
    started = []
    real_compute = importance.compute_importance

    def slow(*args, **kwargs):
        started.append(kwargs)
        pause = CockpitFiles(world.project).pause_request
        pause.parent.mkdir(parents=True, exist_ok=True)
        pause.write_text("{}", encoding="utf-8")
        return real_compute(*args, **kwargs)

    monkeypatch.setattr(importance, "compute_importance", slow)
    assert world.run("resume", "--supervised")[0] == 14  # PAUSED right after the step
    assert seen[-1] == ("RoundImportanceRegistry", "OverridingRegistry", "EventingRegistry", True)
    assert len(started) == 1 and started[0]["max_partitions"] == 2 and started[0]["repeats"] == 2
    assert started[0]["max_seconds"] == 30.0 and len(started[0]) == 4
    reg, cycle = read(world)
    try:
        assert all(c.outcome != "failed" for r in reg.list_rounds_with_candidates(cycle) for c in r.candidates)
    finally:
        reg.close()
    assert len(files(world)) == 1
    CockpitFiles(world.project).pause_request.unlink()
    assert world.run("resume", "--supervised")[0] == 10 and world.state() == "AWAITING_GUIDANCE"
    assert len(started) == 1 and len(files(world)) == 1  # the resume did not compute the same bundle again


def test_the_cap_stops_a_slow_model_with_a_patched_clock_and_an_unsupervised_run_has_no_pause_check(tmp_path, monkeypatch):
    ticks = iter(range(0, 10_000, 10))
    monkeypatch.setattr(importance, "time", SimpleNamespace(monotonic=lambda: next(ticks), time=time.time))
    world = configured(tmp_path, rounds=2, candidates=1)
    run_all(world, [])  # unsupervised: check_pause is missing and the step still works
    (data,) = files(world).values()
    assert data["status"] == "time_limit" and len(data["partitions"]) <= 2 and data["repeats"] == 2
    assert getattr(world.registry(), "check_pause", None) is None
