"""Ticket 31: the projects root. Cases 1, 2, 3, 4, 6, 7, 8 and 50 (status mapping is in test_projects_status.py)."""

import ast
import json
import os
import re
import threading
from pathlib import Path

import pytest
from cockpit_helpers import html_tags
from cockpit_v2_helpers import (
    NOW,
    Root,
    build_project,
    make_root,
    root_of,
    single_of,
    write_cockpit,
)
from werkzeug.test import Client

from kaggle_agent.registry import SqliteRegistry
from kaggle_agent.web import __main__ as web_main
from kaggle_agent.web.controller import Conflict, OtherProjectActive
from kaggle_agent.web.projects import ProjectsRoot, slugify

WEB = Path(__file__).resolve().parent.parent / "src" / "kaggle_agent" / "web"


def _capture(argv, monkeypatch=None):
    apps = []
    code = web_main.main(argv, run=lambda app, host, port, debug: apps.append(app))
    return code, (apps[0] if apps else None)


# 1
def test_home_lists_one_card_per_project_folder_and_a_new_project_card(tmp_path):
    root = make_root(tmp_path, with_empty=True)
    stamp = NOW - 7200
    os.utime(root / "alpha" / "registry.db", (stamp, stamp))
    r = root_of(root)
    html = r.text("/")
    cards = {m.group(1): m.group(0) for m in re.finditer(r'<article class="card project-card" data-project="([^"]+)">.*?</article>', html, re.S)}
    assert set(cards) == {"alpha", "beta", "gamma"}
    assert "Finished" in cards["alpha"] and "Accuracy 84%" in cards["alpha"] and "2 hours ago" in cards["alpha"]
    assert "Not started" in cards["gamma"] and "No result yet" in cards["gamma"]
    assert "Accuracy 55%" in cards["beta"]
    assert re.search(r"<dt>Runs</dt><dd>1</dd>", cards["alpha"])
    assert 'id="new-project"' in html and "New project" in html and 'id="new-project-form"' in html
    assert "/p/alpha/" in html  # ticket 34: the card opens the Run page
    for raw in ("STOPPED", "ITERATING", "SPLITTING"):
        assert raw not in html


# 2
def _fetch_all(r, slug, run, extra=()):
    base = f"/p/{slug}"
    pages = ["/overview", "/live", "/decisions", "/runs", "/analytics", "/submission", "/settings", "/setup", "/run",
             "/audit", "/history", "/fork", f"/cycles/{run}", f"/cycles/{run}/rounds", f"/cycles/{run}/attempts",
             f"/cycles/{run}/models", f"/cycles/{run}/features", f"/cycles/{run}/report", f"/cycles/{run}/traces",
             f"/cycles/{run}/guidance", "/api/runs", "/api/run", "/api/meta", "/api/notes", "/api/waiting",
             "/api/project", f"/api/runs/{run}", f"/api/runs/{run}/attempts", f"/api/runs/{run}/overview",
             f"/api/runs/{run}/matrix", f"/api/runs/{run}/models", "/api/flow", "/api/timeline", "/api/audit",
             "/api/decisions/pending", *extra]
    out = {}
    for path in pages:
        response = r.get(base + path)
        assert response.status_code in (200, 302), (path, response.status_code)
        out[path] = response.get_data(as_text=True)
    return "\n".join(out.values())


def test_pages_of_one_project_never_show_the_data_of_another_and_slugs_never_collide(tmp_path):
    root = make_root(tmp_path, names=("Titanic run", "titanic-run"))
    for folder, text in (("Titanic run", "FIRST-NOTE-TEXT"), ("titanic-run", "SECOND-NOTE-TEXT")):
        write_cockpit(root / folder, "notes.jsonl", [{"id": "n1", "op": "add", "target_type": "run",
                                                       "target_id": "alpha-1" if folder == "Titanic run" else "beta-1",
                                                       "note_id": "n1", "text": text, "who": "t", "at": "2026-10-30T10:00:00+00:00"}])
    r = root_of(root)
    slugs = [p.slug for p in r.root.projects()]
    assert slugs == ["titanic-run", "titanic-run-2"]
    first = _fetch_all(r, "titanic-run", "alpha-1")
    second = _fetch_all(r, "titanic-run-2", "beta-1")
    for own, other in ((first, ("beta-1", "b1", "b-base", "SECOND-NOTE-TEXT")), (second, ("alpha-1", "a1", "a-base", "a2", "FIRST-NOTE-TEXT"))):
        for token in other:
            assert not re.search(rf'(?<![\w-]){re.escape(token)}(?![\w-])', own), token
    assert "FIRST-NOTE-TEXT" in r.text("/p/titanic-run/cycles/alpha-1") or "alpha-1" in first
    for bad in ("/p/nope/overview", "/p/../overview", "/p/%2e%2e/overview", "/p/alpha/../beta/overview", "/p/"):
        assert r.get(bad).status_code in (404, 308, 301), bad
    assert r.get("/p/nope/api/runs").status_code == 404


def test_no_request_opens_a_registry_outside_its_own_project(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    opened = []
    real = SqliteRegistry

    class Spy(real):
        def __init__(self, path, *a, **k):
            opened.append(Path(path).resolve())
            super().__init__(path, *a, **k)

    monkeypatch.setattr(web_main, "SqliteRegistry", Spy)
    r = root_of(root)
    _fetch_all(r, "alpha", "alpha-1")
    assert opened and set(opened) == {(root / "alpha" / "registry.db").resolve()}


# 3
@pytest.mark.parametrize("name", ["proj", "Titanic run", "titanic.v2"])
def test_project_option_is_one_project_whatever_the_folder_name_and_old_urls_work(tmp_path, name):
    folder = build_project(tmp_path.resolve() / name, "old-1", "STOPPED", (("o-base", 0, 0.5, None), ("o1", 1, 0.7, None)))
    code, app = _capture(["--project", str(folder)])
    assert code == 0
    client = Client(app)
    slug = slugify(name)
    projects = app.registry.root.projects()
    assert [p.slug for p in projects] == [slug]
    for path in ("/cycles/old-1", "/live", "/decisions", "/runs", "/setup"):
        moved = client.get(path)
        assert moved.status_code == 302 and moved.headers["Location"] == f"/p/{slug}{path}", path
        assert client.get(path, follow_redirects=True).status_code == 200
    for path in ("/api/runs", "/api/run"):
        old, new = client.get(path), client.get(f"/p/{slug}{path}")
        assert old.status_code == 200 and old.get_json()["data"] == new.get_json()["data"]
    home = client.get("/").get_data(as_text=True)
    assert name in home and f"/p/{slug}/" in home
    token = app.config["CSRF_TOKEN"]
    posted = client.post("/api/settings", json={"auto_resume": False},
                         headers={"X-CSRF-Token": token, "Origin": "http://localhost"})
    assert posted.status_code == 200 and (folder / "cockpit" / "settings.json").exists()
    stream = client.get("/api/events/stream", buffered=False)
    assert stream.status_code == 200 and stream.mimetype == "text/event-stream"
    app.config["SHUTDOWN"].set()
    b"".join(stream.response)


def test_empty_folders_and_the_current_folder_are_mounted_too(tmp_path, monkeypatch):
    empty = tmp_path.resolve() / "an empty.folder"
    empty.mkdir()
    code, app = _capture(["--project", str(empty)])
    assert code == 0 and [p.slug for p in app.registry.root.projects()] == ["an-empty-folder"]
    assert Client(app).get("/overview").headers["Location"] == "/p/an-empty-folder/overview"
    monkeypatch.chdir(empty)
    code, app = _capture([])
    assert code == 0 and app.registry.root.projects()[0].folder.resolve() == empty


def test_with_several_projects_unprefixed_paths_choose_a_project_and_api_is_404_and_touches_nothing(tmp_path):
    root = make_root(tmp_path)
    r = root_of(root)
    page = r.get("/live")
    assert page.status_code == 404 and "Choose a project" in page.get_data(as_text=True)
    before = sorted(p.name for p in root.rglob("*") if p.is_file())
    for method, path in (("GET", "/api/runs"), ("POST", "/api/decisions/plan"), ("POST", "/api/run/resume"),
                         ("GET", "/api/events/stream")):
        response = r.get(path) if method == "GET" else r.post(path, {"action": "approve", "address": 1})
        assert response.status_code == 404, path
        body = response.get_json()["error"]
        assert body["status"] == 404 and "use /p/<project>/api/" in body["message"]
    assert sorted(p.name for p in root.rglob("*") if p.is_file()) == before


# 4
def test_projects_root_option_and_the_old_options_keep_their_meaning(tmp_path):
    root = make_root(tmp_path, with_empty=True)
    code, app = _capture(["--projects-root", str(root)])
    assert code == 0 and [p.name for p in app.registry.root.projects()] == ["alpha", "beta", "gamma"]
    one = tmp_path.resolve() / "single"
    build_project(one, "s-1", "STOPPED", (("s-base", 0, 0.5, None),))
    code, app = _capture(["--db", str(one / "registry.db")])
    (project,) = app.registry.root.projects()
    assert project.folder.resolve() == one and project.db_path == one / "registry.db"
    other = tmp_path.resolve() / "elsewhere.db"
    build_project(tmp_path.resolve() / "elsewhere", "e-1", "STOPPED", (("e-base", 0, 0.5, None),))
    (tmp_path / "elsewhere" / "registry.db").rename(other)
    code, app = _capture(["--project", str(one), "--db", str(other)])
    (project,) = app.registry.root.projects()
    assert project.folder == one and project.db_path == other
    assert "e-1" in Client(app).get(f"/p/{project.slug}/api/runs").get_data(as_text=True)
    cfg = tmp_path.resolve() / "my.toml"
    code, app = _capture(["--project", str(one), "--config", str(cfg)])
    (project,) = app.registry.root.projects()
    assert app.registry.controller_for(project).config_path == cfg
    code, app = _capture(["--config", str(cfg)])
    assert code == 0 and app.registry.controller_for(app.registry.root.projects()[0]).config_path == cfg


@pytest.mark.parametrize("option", ["--project", "--db", "--config"])
def test_projects_root_cannot_be_combined_with_the_single_project_options(tmp_path, capsys, option):
    root = make_root(tmp_path)
    code, app = _capture(["--projects-root", str(root), option, str(tmp_path / "x")])
    assert code == 2 and app is None
    assert option in capsys.readouterr().err


# 6
def test_new_project_card_creates_a_folder_with_one_audit_entry(tmp_path):
    root = make_root(tmp_path)
    r = root_of(root)
    ok = r.post("/api/projects", {"name": "New comp"})
    assert ok.status_code == 200
    data = ok.get_json()["data"]
    assert data["url"] == "/p/new-comp/settings" and (root / "New comp" / "cockpit").is_dir()
    assert r.get(data["url"]).status_code == 200
    audit = [json.loads(x) for x in (root / "New comp" / "cockpit" / "audit.jsonl").read_text().splitlines()]
    assert len(audit) == 1 and audit[0]["what"] == "project.create"
    for kwargs in ({"token": False}, {"token": "wrong"}, {"origin": False}, {"origin": "http://evil.test"}):
        assert r.post("/api/projects", {"name": "Other"}, **kwargs).status_code == 403
    assert not (root / "Other").exists()
    assert r.post("/api/projects", {"name": "New comp"}).status_code == 409
    assert r.post("/api/projects", {"name": "new-comp"}).status_code == 409  # the same address
    for bad in ("", "../x", ".hidden", "a/b", "x" * 80, 5):
        assert r.post("/api/projects", {"name": bad}).status_code == 400, bad
    assert sorted(p.name for p in root.iterdir() if p.is_dir()) == ["New comp", "alpha", "beta"]


# 7
def test_every_request_opens_its_own_read_only_registry_and_closes_it(tmp_path, monkeypatch):
    root = make_root(tmp_path, with_empty=True)
    real = SqliteRegistry
    events, lock = [], threading.Lock()

    class Spy(real):
        def __init__(self, path, *a, **k):
            super().__init__(path, *a, **k)
            with lock:
                events.append(("open", Path(path).name, k.get("read_only")))

        def close(self):
            with lock:
                events.append(("close", None, None))
            super().close()

    monkeypatch.setattr(web_main, "SqliteRegistry", Spy)
    r = root_of(root)
    errors = []

    def reader(slug):
        client = Client(r.app)
        try:
            for _ in range(5):
                assert client.get(f"/p/{slug}/api/runs").status_code == 200
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def writer():
        reg = real(root / "alpha" / "registry.db")
        try:
            from registry_helpers import make_attempt
            for n in range(10):
                reg.add_attempt("alpha-1", make_attempt(f"w{n}"), f"fp-w{n}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            reg.close()

    threads = [threading.Thread(target=reader, args=(slug,)) for slug in ("alpha", "beta") * 8]
    threads.append(threading.Thread(target=writer))
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert not errors, errors
    opens = [e for e in events if e[0] == "open" and e[1] == "registry.db"]
    closes = [e for e in events if e[0] == "close"]
    assert len(opens) >= 80 and len(closes) == len(opens)  # one registry per request, always closed
    assert all(e[2] is True for e in opens)  # and always read only (the writer thread uses the real class)
    events.clear()
    assert r.get("/p/gamma/overview").status_code == 200
    assert events == []  # a project that is not started opens no registry


def test_no_web_module_opens_a_writable_registry():
    for path in sorted(WEB.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "SqliteRegistry":
                keywords = {k.arg: k.value for k in node.keywords}
                assert path.name == "__main__.py", path.name
                assert isinstance(keywords.get("read_only"), ast.Constant) and keywords["read_only"].value is True, path.name


# 8
def _two(tmp_path):
    root = make_root(tmp_path)
    r = root_of(root)
    projects = {p.name: p for p in r.root.projects()}
    ctl = {name: r.app.registry.controller_for(p) for name, p in projects.items()}
    return root, r, ctl


def test_one_run_at_a_time_across_projects_and_the_gate_is_held_while_spawning(tmp_path):
    root, r, ctl = _two(tmp_path)
    held = []
    original = ctl["alpha"]._spawn

    def spawn(argv, stdout=None, new_session=False):
        held.append((root / ".cockpit-gate.lock").exists() and
                    __import__("kaggle_agent.web.store", fromlist=["x"]).lock_is_held(root / ".cockpit-gate.lock"))
        return original(argv, stdout, new_session)

    ctl["alpha"]._spawn = spawn
    ctl["alpha"].launch("resume")
    assert held == [True]  # the gate is held between the check and the end of the start
    assert not __import__("kaggle_agent.web.store", fromlist=["x"]).lock_is_held(root / ".cockpit-gate.lock")
    with pytest.raises(OtherProjectActive) as caught:
        ctl["beta"].launch("resume")
    assert "alpha" in str(caught.value) and ctl["beta"].spawns == []
    answer = r.post("/p/beta/api/run/resume")
    assert answer.status_code == 409 and "alpha" in answer.get_json()["error"]["message"]
    assert ctl["beta"].spawns == []
    ctl["alpha"].running = False  # A ends
    ctl["beta"].launch("resume")
    assert len(ctl["beta"].spawns) == 1


def test_two_simultaneous_starts_spawn_exactly_one_process(tmp_path):
    root, r, ctl = _two(tmp_path)
    for pair in (("alpha", "beta"), ("alpha", "alpha")):
        for _ in range(40):
            for c in ctl.values():
                c.running = False
                c.spawns.clear()
            barrier = threading.Barrier(2)
            outcomes = []

            def go(name):
                barrier.wait()
                try:
                    ctl[name].launch("resume")
                    outcomes.append("started")
                except Conflict:
                    outcomes.append("conflict")

            threads = [threading.Thread(target=go, args=(name,)) for name in pair]
            [t.start() for t in threads]
            [t.join(30) for t in threads]
            assert sorted(outcomes) == ["conflict", "started"], pair
            assert sum(len(c.spawns) for c in ctl.values()) == 1


# 50
def test_every_link_form_and_data_url_of_a_project_page_stays_under_its_prefix(tmp_path):
    root = make_root(tmp_path)
    r = root_of(root)
    globals_ = {"/", "/suggestions", "/learnings", "/environment", "/audit"}
    for path in ("/overview", "/live", "/decisions", "/runs", "/settings", "/cycles/alpha-1", "/cycles/alpha-1/models",
                 "/cycles/alpha-1/features", "/cycles/alpha-1/attempts", "/cycles/alpha-1/report", "/analytics"):
        html = r.text("/p/alpha" + path)
        for tag, attrs in html_tags(html):
            for name, value in attrs.items():
                if not value or not (name in ("href", "src", "action") or name.startswith("data-") and name.endswith("-url")):
                    continue
                if value.startswith("/") and not value.startswith("//"):
                    assert value.startswith("/p/alpha/") or value in globals_, (path, name, value)
    for folder in (WEB / "templates", WEB / "static" / "js"):
        for file in folder.glob("*"):
            text = file.read_text(encoding="utf-8")
            assert not re.search(r"""(?:href|action|src)=["']/(?!/)""", text) or file.name in ("base.html",), file.name
            assert not re.search(r"""fetch\(\s*["']/""", text), file.name
            assert not re.search(r"""EventSource\(\s*["']/""", text), file.name


def test_the_event_stream_of_a_project_has_its_own_slots_and_ends_on_shutdown(tmp_path):
    root = make_root(tmp_path)
    r = root_of(root)
    streams = [r.client.get("/p/alpha/api/events/stream", buffered=False) for _ in range(8)]
    assert all(s.status_code == 200 for s in streams)
    assert r.client.get("/p/alpha/api/events/stream", buffered=False).status_code == 429  # its own limit
    assert r.client.get("/p/beta/api/events/stream", buffered=False).status_code == 200  # another project's slots
    r.app.config["SHUTDOWN"].set()
    for s in streams:
        b"".join(s.response)
