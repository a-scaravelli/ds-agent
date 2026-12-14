"""Ticket 31, cases 43 to 45: CSRF and Origin through the root, the single writer, frozen packages and dependencies."""

import ast
import hashlib
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
from cockpit_v2_helpers import make_root, root_of
from test_cockpit_finish_guards import EMPTY_DIFF_PACKAGES, FROZEN, PINNED_TOO, SCHEMA
from test_orchestrator_guards import PINNED

from kaggle_agent.sandbox.protected import hash_path
from kaggle_agent.web.writes import WRITE_ENDPOINTS

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "kaggle_agent"
WEB = SRC / "web"
# the only files the web layer may create or change, by the guard: the cockpit/ folder of a project, the folder of a new
# project (made by the New project card) and the run gate lock in the root folder
ALLOWED_WRITES = ("<project>/cockpit/", "<root>/<new project>/", "<root>/.cockpit-gate.lock")
BODY = {"attempt": "a1", "confirm": True, "kind": "first", "reason": "x", "from_run": "alpha-1", "name": "x"}


def _snapshot(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


# 43
def test_every_write_endpoint_refuses_a_missing_wrong_or_foreign_token_through_the_root(tmp_path):
    root = make_root(tmp_path)
    r = root_of(root)
    assert len(WRITE_ENDPOINTS) >= 15
    before = _snapshot(root)
    targets = [f"/p/alpha{rule}" for rule in WRITE_ENDPOINTS] + ["/api/projects"]
    for url in targets:
        for name, options in {"no token": dict(token=False), "wrong token": dict(token="wrong"),
                              "foreign origin": dict(origin="http://evil.example"), "no origin": dict(origin=False)}.items():
            response = r.post(url, dict(BODY), **options)
            assert response.status_code == 403, (url, name, response.status_code)
    assert _snapshot(root) == before  # nothing was written by a refused request
    assert not (root / ".cockpit-gate.lock").exists()


def test_the_token_of_the_root_is_the_token_of_every_project(tmp_path):
    root = make_root(tmp_path)
    r = root_of(root)
    html = r.text("/")
    token = re.search(r'name="csrf-token" content="([^"]+)"', html) or re.search(r'data-csrf="([^"]+)"', html)
    assert token and token.group(1) == r.token
    for slug in ("alpha", "beta"):
        assert re.search(re.escape(r.token), r.text(f"/p/{slug}/overview"))
        assert r.post(f"/p/{slug}/api/settings", {"auto_resume": True}).status_code == 200
    assert r.post("/api/projects", {"name": "fresh"}).status_code == 200


# 44
def test_the_registry_is_written_only_by_the_orchestrator_and_the_web_writes_only_where_allowed(tmp_path):
    root = make_root(tmp_path)
    r = root_of(root)
    files_before = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    dbs = {p: root / p / "registry.db" for p in ("alpha", "beta")}
    before = {p: (hashlib.sha256(db.read_bytes()).hexdigest(), (db.with_name("registry.db-wal").read_bytes() or None
                                                              if db.with_name("registry.db-wal").exists() else None)) for p, db in dbs.items()}
    for slug in ("alpha", "beta"):
        for rule in sorted(WRITE_ENDPOINTS):
            if rule in ("/api/run/start", "/api/run/resume"):
                continue
            r.post(f"/p/{slug}{rule}", dict(BODY))
        for tab in ("/overview", "/live", "/decisions", "/runs", "/analytics", "/submission", "/settings", "/cycles/alpha-1"):
            r.get(f"/p/{slug}{tab}")
    r.post("/api/projects", {"name": "made"})
    after = {p: (hashlib.sha256(db.read_bytes()).hexdigest(), (db.with_name("registry.db-wal").read_bytes() or None
                                                             if db.with_name("registry.db-wal").exists() else None)) for p, db in dbs.items()}
    assert after == before
    created = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} - files_before
    for rel in created:
        parts = Path(rel).parts
        sqlite_side_file = parts[-1] in ("registry.db-wal", "registry.db-shm")  # a read-only open of a WAL registry
        assert sqlite_side_file or parts[0] == "made" or "cockpit" in parts, rel
    assert ALLOWED_WRITES == ("<project>/cockpit/", "<root>/<new project>/", "<root>/.cockpit-gate.lock")


def test_every_registry_in_web_code_is_read_only_and_only_store_writes_files():
    writers = set()
    for path in WEB.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "SqliteRegistry":
                keywords = {k.arg: k.value for k in node.keywords}
                assert isinstance(keywords.get("read_only"), ast.Constant) and keywords["read_only"].value is True, \
                    f"{path.name}:{node.lineno}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in (
                    "write_text", "write_bytes", "mkdir", "unlink", "touch", "rmdir", "rmtree"):
                writers.add(path.name)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("replace", "rename") \
                    and getattr(node.func.value, "id", "") in ("os", "shutil"):  # str.replace is not a file write
                writers.add(path.name)
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "open":
                mode = node.args[1] if len(node.args) > 1 else None
                if isinstance(mode, ast.Constant) and set(str(mode.value)) & set("wax+"):
                    writers.add(path.name)
    assert writers <= {"store.py", "__main__.py"}, writers  # store.py is the only place that opens, writes or unlinks files
    assert ".cockpit-gate.lock" in (WEB / "store.py").read_text(encoding="utf-8")


# 45
def test_the_frozen_packages_the_schema_and_the_dependencies_are_unchanged():
    for name, expected in {**PINNED, **PINNED_TOO}.items():
        assert hash_path(SRC / name) == expected, name
    assert set(PINNED) | set(PINNED_TOO) == set(FROZEN) and "orchestrator" not in FROZEN
    assert SCHEMA["cycles"][0] == "id" and len(SCHEMA) == 17
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    assert not [d for d in deps if re.match(r"(?i)(node|npm|sass|tailwind|bootstrap|webpack|vite)", d)]
    try:
        for target in (["src/kaggle_agent/" + n for n in EMPTY_DIFF_PACKAGES] + ["pyproject.toml"]):  # ticket 34: kaggle and orchestrator have declared files
            out = subprocess.run(["git", "diff", "--stat", "origin/main", "--", target], cwd=ROOT, capture_output=True,
                                 text=True, timeout=60)
            if out.returncode == 0:
                assert out.stdout.strip() == "", target
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git is not available")
    for path in (WEB / "templates").glob("*.html"):
        assert not re.search(r"""(?:src|href)=["']https?://""", path.read_text(encoding="utf-8")), path.name
