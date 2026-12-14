"""Ticket 34, case 38: README design note, docs/api.md, the manual checklist, the process memory and the test map."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN_CASES = 38


def _note() -> str:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme[readme.index("### Cockpit simple run page"):]
    return section[:section.index("\n## ")]


# 38
def test_the_readme_note_the_api_document_and_the_manual_checklist_exist():
    note = _note().lower()
    for word in ("four questions", "run and settings", "results", "details", "find-competition", "lookup_commands",
                 "iterating -> iterating", "iterating -> awaiting_guidance", "iterating -> reporting", "before the state change",
                 "coordinator's direction", "30 seconds", "20 columns", "2 repeats", "2 validation partitions",
                 "round_importance=false", "check_pause", "first cycle", "cut short by consecutive failures",
                 "raw input columns", "empty_diff_packages", "kaggle_declared_files", "orchestrator_declared_files",
                 "manual_cockpit_simple.md", "best of the round"):
        assert word in note, word
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    routes = readme.split("## Cockpit")[1].split("\n## ")[0]
    assert "/api/projects/lookup" in routes and "Run page" in routes
    api = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    for word in ("POST /api/projects/lookup", "POST /api/projects (extended)", "not_available", "302", "/run", "/analytics", "/submission"):
        assert word in api, word
    manual = (ROOT / "tests" / "MANUAL_COCKPIT_SIMPLE.md").read_text(encoding="utf-8")
    for word in ("1440", "1280", "light", "dark", "Guidance step", "Project creation", "Not checked"):
        assert word.lower() in manual.lower(), word


def test_the_process_memory_of_the_ticket_keeps_the_older_sections_untouched():
    memory = (ROOT / ".asl" / "process-memory.md").read_text(encoding="utf-8")
    assert "## Ticket #31" in memory and "## Ticket #32" in memory


def test_the_test_map_holds_the_cases_of_this_ticket_and_the_literal_line_of_ticket_31_is_still_there():
    cases = json.loads((ROOT / ".asl" / "test-map.json").read_text(encoding="utf-8"))["cases"]
    assert sorted(int(k) for k in cases) == list(range(1, PLAN_CASES + 1))
    for key, entries in cases.items():
        assert entries, key
        for entry in entries:
            tree = ast.parse((ROOT / entry["file"]).read_text(encoding="utf-8"))
            assert entry["name"] in {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}, (key, entry)
    v2 = (ROOT / "tests" / "test_cockpit_v2_docs.py").read_text(encoding="utf-8")
    assert 'for word in ("test_cockpit_docs", "test_orchestrator_docs", "58", "50"):' in v2
