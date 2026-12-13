"""Ticket 31, cases 47 and 49: README, docs/api.md, design note, process memory and the test map."""

import ast
import json
import re
from pathlib import Path

from cockpit_v2_helpers import make_root, root_of

ROOT = Path(__file__).resolve().parent.parent
PLAN_CASES = 40
OLD_COUNT = 50
NEW_ENDPOINTS = ("/api/waiting", "/api/project", "/api/flow", "/api/timeline", "/api/runs/<id>/overview", "/api/runs/<id>/matrix",
                 "/api/runs/<id>/models", "/api/runs/<id>/models/<family_slug>", "/api/runs/<id>/feature-effects",
                 "/api/projects")


def normal(rule: str) -> str:
    return re.sub(r"<(?:path:|int:)?(?:run_id|attempt_id)>", "<id>", rule)


# 47
def test_the_readme_the_api_document_and_the_design_note_cover_cockpit_v2(tmp_path):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    api = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    design = (ROOT / "docs" / "design.md").read_text(encoding="utf-8")
    section = readme[readme.index("### Cockpit v2"):]
    section = section[:section.index("\n## ")]
    for word in ("--projects-root", "--project", "--db", "--config", "exits with code 2", "/p/<slug>/", "slug", "Overview",
                 "Live", "Decisions", "Runs", "Analytics", "Submission", "Settings", "auto_resume", "Approve starts the run",
                 "How to read the matrix", "darker", "flow diagram", "chart-bar-radius", "MANUAL_COCKPIT_V2.md"):
        assert word.lower() in section.lower(), word
    for endpoint in NEW_ENDPOINTS:
        assert endpoint in api, endpoint
    assert "several projects exist: use /p/<project>/api/..." in api
    r = root_of(make_root(tmp_path))
    app = r.app.registry.app_for(r.root.projects()[0])
    new = [rule.rule for rule in app.url_map.iter_rules()
           if rule.rule.startswith("/api/") and any(k in rule.rule for k in ("waiting", "project", "flow", "timeline", "overview",
                                                                             "matrix", "models", "feature-effects"))]
    assert len(new) >= 9
    for rule in new:
        assert normal(rule) in api or rule in api, rule
    assert "/api/projects" in {rule.rule for rule in r.app.root_app.url_map.iter_rules()}
    note = design[design.index("### Cockpit v2"):]
    for word in ("RunGate", "SCRIPT_NAME", "read-only", "--chart-bar-radius", "Pinned tests changed on purpose", "flow"):
        assert word.lower() in note.lower(), word
    memory = (ROOT / ".asl" / "process-memory.md").read_text(encoding="utf-8")
    heading = re.search(r"^## ticket #31\b", memory, re.IGNORECASE | re.MULTILINE)
    if heading:  # the process memory is written by the closing phase of the ticket
        entry = memory[heading.start():]
        following = entry.find("\n## ", 1)
        entry = (entry if following < 0 else entry[:following]).lower()  # only the ticket 31 section, not later tickets
        for word in ("test_cockpit_docs", "test_orchestrator_docs", "58", "50"):
            assert word in entry, word


# 49
def test_the_test_map_holds_exactly_the_cases_of_this_ticket_and_no_older_test_pins_the_old_count():
    cases = json.loads((ROOT / ".asl" / "test-map.json").read_text(encoding="utf-8"))["cases"]
    assert sorted(int(k) for k in cases) == list(range(1, PLAN_CASES + 1))
    for key, entries in cases.items():
        assert entries, key
        for entry in entries:
            tree = ast.parse((ROOT / entry["file"]).read_text(encoding="utf-8"))
            assert entry["name"] in {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}, (key, entry)
    for name in ("test_cockpit_docs.py", "test_cockpit_finish_docs.py", "test_orchestrator_docs.py", "test_analytics_docs.py"):
        text = (ROOT / "tests" / name).read_text(encoding="utf-8")
        assert re.search(rf"PLAN_CASES\s*=\s*{PLAN_CASES}\b", text) or name == "test_analytics_docs.py", name
        assert f"PLAN_CASES = {OLD_COUNT}" not in text and f"range(1, {OLD_COUNT + 1})" not in text, name
    design = (ROOT / "tests" / "test_cockpit_design.py").read_text(encoding="utf-8")
    assert f"range(1, {OLD_COUNT + 1})" not in design and f"PLAN_CASES = {OLD_COUNT}" not in design
    for path in (ROOT / "tests").glob("test_*.py"):
        if path.name != "test_cockpit_v2_docs.py":
            assert f"PLAN_CASES = {OLD_COUNT}" not in path.read_text(encoding="utf-8"), path.name
