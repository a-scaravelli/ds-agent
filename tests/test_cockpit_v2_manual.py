"""Ticket 31, case 48: the manual test over a real projects root and its checklist."""

import os
from pathlib import Path

import pytest
from cockpit_v2_helpers import root_of

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR_VARIABLE = "KAGGLE_AGENT_RUN_COCKPIT_DIR"


@pytest.mark.skipif(RUN_DIR_VARIABLE not in os.environ, reason=f"manual: set {RUN_DIR_VARIABLE} to a projects root")
def test_manual_every_tab_of_every_project_of_a_real_root_answers_200():
    folder = Path(os.environ[RUN_DIR_VARIABLE]).resolve()
    r = root_of(folder)
    assert r.get("/").status_code == 200
    projects = r.root.projects()
    assert projects, "the folder has no project"
    for project in projects:
        for tab in ("overview", "live", "decisions", "runs", "analytics", "submission", "settings"):
            assert r.get(f"/p/{project.slug}/{tab}").status_code == 200, (project.slug, tab)


# 48
def test_the_manual_test_is_skipped_without_the_variable_and_the_checklist_lists_the_screens_and_widths():
    if RUN_DIR_VARIABLE not in os.environ:
        marks = [m for m in getattr(test_manual_every_tab_of_every_project_of_a_real_root_answers_200, "pytestmark", [])
                 if m.name == "skipif"]
        assert marks and marks[0].args[0] is True
    text = (ROOT / "tests" / "MANUAL_COCKPIT_V2.md").read_text(encoding="utf-8").lower()
    for needed in ("home", "overview", "live", "models", "decisions", "1440", "1280", "800", "light", "dark",
                   "approve", "notification", "second project", "macos", "docs/screenshots"):
        assert needed in text, needed
    assert "MANUAL_COCKPIT_V2.md" in (ROOT / "README.md").read_text(encoding="utf-8")
