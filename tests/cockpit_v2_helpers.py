"""Helpers of the cockpit v2 tests (ticket 31): a projects root with small projects, a fake controller that records
spawns and a test client over the root dispatcher. Offline; paths come from ``tmp_path`` only (macOS and Linux)."""

import hashlib
import json
import threading
from pathlib import Path

from registry_helpers import add_round, make_attempt, make_cycle, make_execution
from werkzeug.test import Client

from kaggle_agent.registry import PartitionMetric, SqliteRegistry
from kaggle_agent.web.__main__ import registry_factory
from kaggle_agent.web.controller import RunController
from kaggle_agent.web.projects import ProjectsRoot
from kaggle_agent.web.root_app import create_root_app

NOW = 1_800_000_000.0  # a fixed clock for "last activity"


def clock():
    return NOW


def write_describe(project: Path, bundle_id: str, content: dict) -> None:
    """A valid describe.json of a bundle, recorded the way the orchestrator records it (file + index line)."""
    blob = json.dumps({"v": 1, **content}).encode()
    digest = hashlib.sha256(blob).hexdigest()
    rel = f"describe/{bundle_id}-{digest[:12]}.json"
    path = project / "analytics" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    line = {"v": 1, "kind": "describe", "bundle_id": bundle_id, "status": "valid", "file": rel, "sha256": digest}
    with open(project / "analytics" / "index.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")


def build_project(folder, cycle="p-1", state="STOPPED", attempts=(), described=True, metric="accuracy",
                  direction="maximize", project_json=True, features=None):
    """A project folder with a registry. ``attempts``: (id, round index, score or None for failed, family).

    Round 0 is the setup round; the first attempt of it is the baseline. ``features`` maps an attempt id to its
    ``features_used`` list (written in its describe.json).
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    reg = SqliteRegistry(folder / "registry.db")
    reg.add_cycle(make_cycle(cycle, project_id=folder.name, iterations=5, stagnation_k=2, state=state))
    rounds: dict = {}
    for aid, rnd, score, family in attempts:
        reg.add_attempt(cycle, make_attempt(aid, what_changed=f"change {aid}", hypothesis=f"idea {aid}"), f"fp-{aid}")
        bundle = f"{aid}-b"
        if score is None:
            reg.add_execution(make_execution(aid, outcome="failed", failure_kind="hypothesis_falsified", reason="boom"))
            reg.close_attempt(aid, f"{aid} failed")
        else:
            reg.add_execution(make_execution(aid, config={"bundle_id": bundle},
                                             metrics=[PartitionMetric("validation", score, 0.01)]))
            reg.close_attempt(aid, f"{aid} concluded")
        rounds.setdefault(rnd, []).append(aid)
    for rnd, ids in sorted(rounds.items()):
        add_round(reg, f"{cycle}-R{rnd}", cycle, (f"task {rnd}",), tuple(ids))
    reg.close()
    if project_json:
        (folder / "project.json").write_text(json.dumps({
            "cycle_id": cycle, "competition": folder.name, "target": "y", "metric": metric, "direction": direction,
            "protocol": {"metric": metric, "direction": direction, "validation_scheme": "kfold", "repetitions": 1,
                         "threshold_k": 1.0, "seed": 1}, "version": 1}), encoding="utf-8")
    if described:
        for aid, rnd, score, family in attempts:
            if score is not None and family:
                content = {"model_family": family, "features_used": (features or {}).get(aid, ["x1", "x2"])}
                write_describe(folder, f"{aid}-b", content)
    return folder


ALPHA = (("a-base", 0, 0.60, "linear"), ("a1", 1, 0.80, "lightgbm"), ("a2", 1, 0.84, "xgboost"),
         ("a3", 2, 0.82, "lightgbm"), ("a4", 2, None, "lightgbm"))
BETA = (("b-base", 0, 0.50, None), ("b1", 1, 0.55, None))


def make_root(tmp_path, with_empty=False, names=("alpha", "beta")):
    """``tmp_path/root`` with ``alpha`` (finished, described) and ``beta`` (running, no describe.json)."""
    root = Path(tmp_path).resolve() / "root"
    root.mkdir()
    build_project(root / names[0], "alpha-1", "STOPPED", ALPHA, features={"a-base": ["x1"], "a1": ["x1", "x2"],
                                                                      "a2": ["x1", "x2", "x3"], "a3": ["x1", "x2"]})
    build_project(root / names[1], "beta-1", "ITERATING", BETA, described=False)
    if with_empty:
        (root / "gamma" / "cockpit").mkdir(parents=True)
    return root


class FakeProc:
    _next = 4_000_000

    def __init__(self, code=None):
        FakeProc._next += 1
        self.pid, self.code = FakeProc._next, code

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        return self.code if self.code is not None else 0

    def communicate(self, timeout=None):
        return b"", None


class FakeController(RunController):
    """Records the spawns; ``running`` says whether a run is active. Nothing is started for real."""

    def __init__(self, project_dir, gate=None, exit_code=None, fail=None, **kwargs):
        super().__init__(project_dir, orchestrator_argv=("ORCH",), gate=gate, spawn_wait=0.2, **kwargs)
        self.spawns: list = []
        self.running = False
        self.exit_code, self.fail = exit_code, fail
        self.spawn_lock = threading.Lock()

    def _spawn(self, argv, stdout=None, new_session=False):
        if self.fail is not None:
            raise self.fail
        with self.spawn_lock:
            self.spawns.append(list(argv))
        if self.exit_code is None:
            self.running = True
        return FakeProc(self.exit_code)

    def process_start_time(self, pid):
        return "fake"

    def lock_held(self):
        return self.running

    def active(self):
        return self.running


class Root:
    """A root over ``folder`` (or one project) with fake controllers and a test client."""

    def __init__(self, root: ProjectsRoot, **kwargs):
        self.controllers: dict = {}
        kwargs.setdefault("controller_factory", self._controller)
        self.exit_code, self.fail = kwargs.pop("exit_code", None), kwargs.pop("fail", None)
        self.app = create_root_app(root, registry_factory, clock=clock, **kwargs)
        self.client = Client(self.app)
        self.root = root

    def _controller(self, project, gate):
        ctl = FakeController(project.folder, gate=gate, exit_code=self.exit_code, fail=self.fail)
        self.controllers[project.folder.name] = ctl
        return ctl

    @property
    def token(self):
        return self.app.config["CSRF_TOKEN"]

    def get(self, path, **kwargs):
        return self.client.get(path, **kwargs)

    def post(self, path, body=None, token=True, origin=True):
        headers = {}
        if token is True:
            headers["X-CSRF-Token"] = self.token
        elif token:
            headers["X-CSRF-Token"] = token
        if origin is True:
            headers["Origin"] = "http://localhost"
        elif origin:
            headers["Origin"] = origin
        return self.client.post(path, json=body if body is not None else {}, headers=headers)

    def text(self, path):
        response = self.get(path, follow_redirects=True)  # ticket 34: /analytics and /submission redirect
        assert response.status_code == 200, (path, response.status_code)
        return response.get_data(as_text=True)


def root_of(folder, **kwargs) -> Root:
    return Root(ProjectsRoot(root=folder), **kwargs)


def single_of(folder, **kwargs) -> Root:
    return Root(ProjectsRoot(single=folder), **kwargs)


def write_cockpit(project: Path, name: str, lines) -> None:
    folder = project / "cockpit"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / name, "a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")


def set_state(project: Path, state: str, cycle: str) -> None:
    """The cycle state of a fixture registry (written through the registry interface, as a test setup only)."""
    reg = SqliteRegistry(project / "registry.db")
    try:
        reg.set_cycle_state(cycle, state)
    finally:
        reg.close()


def event(n, type_, **data):
    return {"id": n, "at": f"2026-10-30T10:00:{n:02d}+00:00", "type": type_, "cycle": "x", "data": data}




PAGES = ["/", "/overview", "/live", "/decisions", "/runs", "/analytics", "/submission", "/settings", "/setup", "/run", "/audit",
         "/cycles/alpha-1", "/cycles/alpha-1/models", "/cycles/alpha-1/features", "/cycles/alpha-1/attempts",
         "/cycles/alpha-1/report", "/cycles/alpha-1/rounds", "/cycles/alpha-1/guidance", "/cycles/nope"]


def one_project(tmp_path, state="AWAITING_PLAN_APPROVAL", name="proj", attempts=ALPHA, extra=None, **kwargs):
    """A single project whose cycle (``alpha-1``) is in ``state``, served through a root with fake controllers."""
    extra = extra or {}
    folder = build_project(Path(tmp_path).resolve() / name, "alpha-1", state, attempts, **kwargs)
    return folder, single_of(folder, **extra)


def controller_of(r) -> FakeController:
    (project,) = r.root.projects()
    return r.app.registry.controller_for(project)
