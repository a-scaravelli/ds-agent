"""Ticket 32, round 2: the docs test reads only the ticket 31 section of the process memory."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORDS = ("test_cockpit_docs", "test_orchestrator_docs", "58", "50")


def section_31(memory: str) -> str:
    heading = re.search(r"^## ticket #31\b", memory, re.IGNORECASE | re.MULTILINE)
    entry = memory[heading.start():]
    following = entry.find("\n## ", 1)
    return (entry if following < 0 else entry[:following]).lower()


# 2
def test_the_ticket_31_section_is_intact_and_the_docs_test_keeps_all_four_checks():
    memory = (ROOT / ".asl" / "process-memory.md").read_text(encoding="utf-8")
    entry = section_31(memory)
    assert "ticket 32" not in entry
    for word in WORDS:
        assert word in entry, word
    source = (ROOT / "tests" / "test_cockpit_v2_docs.py").read_text(encoding="utf-8")
    assert 'for word in ("test_cockpit_docs", "test_orchestrator_docs", "58", "50"):' in source


# 3
def test_the_slice_is_bounded_so_later_text_cannot_satisfy_the_checks():
    memory = ("## Ticket #31 - x\nTest: test_cockpit_docs, test_orchestrator_docs, case count 50\n"
              "## Ticket #32 - y\nthe ticket 31 merge, 58\n")
    entry = section_31(memory)
    assert "58" not in entry and "50" in entry


# 5
def test_the_test_map_names_existing_tests_for_the_cases_of_this_round():
    # ticket 34: the map holds the cases of the current ticket (1..N without gaps), not a fixed five
    import ast
    import json
    cases = json.loads((ROOT / ".asl" / "test-map.json").read_text(encoding="utf-8"))["cases"]
    assert sorted(int(k) for k in cases) == list(range(1, len(cases) + 1))
    for key, entries in cases.items():
        assert entries, key
        for entry in entries:
            tree = ast.parse((ROOT / entry["file"]).read_text(encoding="utf-8"))
            assert entry["name"] in {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}, (key, entry)
