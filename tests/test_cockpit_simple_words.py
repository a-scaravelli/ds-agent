"""Ticket 34: plain words. The removed jargon is gone from the main views, scores are percentages, run and round are
explained once."""

import re

from simple_helpers import (
    PREFIX,
    THREE_ROUNDS,
    controller,
    get,
    html,
    main_view,
    never_started,
    one_run,
    served,
    visible_text,
    write_exit,
)

from kaggle_agent.web import glossary, plain

JARGON = ("Chosen by the program (strict bar)", "Improvement bar", "Stop reason: not stopped yet", "With a chosen attempt",
          "Trying ideas, round by round", "±", "&plusmn;")
CODE = re.compile(r"\bt-1-R\d-c\d\b|\bt-base\b")


def _every_state(tmp_path):
    pages = {}
    folder, root = never_started(tmp_path / "never")
    pages["never"] = root
    for name, state, extra in (("running", "ITERATING", "running"), ("plan", "AWAITING_PLAN_APPROVAL", None),
                               ("guidance", "AWAITING_GUIDANCE", None), ("review", "AWAITING_REVIEW", None),
                               ("paused", "ITERATING", 14), ("suspended", "ITERATING", 11), ("failed", "ITERATING", 13),
                               ("finished", "STOPPED", 0)):
        folder, root = one_run(tmp_path / name, state=state)
        if extra == "running":
            controller(root).running = True
        elif isinstance(extra, int):
            write_exit(folder, extra)
        pages[name] = root
    return pages


# 19
def test_the_removed_jargon_is_absent_from_the_main_views(tmp_path):
    pages = _every_state(tmp_path)
    seen = []
    for name, root in pages.items():
        for path in ("/", "/overview", "/runs"):
            text = main_view(html(root, path))
            seen.append((name, path, text))
    for name, path, text in seen:
        for word in JARGON:
            assert word not in text, (name, path, word)
        assert "sealed" not in text.lower(), (name, path)
        assert not CODE.search(text), (name, path, CODE.search(text).group(0))
    home = html(pages["finished"], "/").replace(PREFIX, "")  # the projects home is a root page
    root_page = pages["finished"].get("/").get_data(as_text=True)
    root_text = visible_text(root_page)
    for word in JARGON:
        assert word not in root_text
    assert "sealed" not in root_text.lower()
    # the codes are still on the Details pages
    details = html(pages["finished"], "/cycles/t-1/attempts")
    assert "t-1-R1-c1" in details and "t-1-R1-c1" in html(pages["finished"], "/cycles/t-1/rounds/t-1-R1")
    assert plain.STATE_TEXT["ITERATING"] != "Trying ideas, round by round"


# 20
def test_run_and_round_are_explained_once_in_one_line(tmp_path):
    folder, root = one_run(tmp_path, state="AWAITING_GUIDANCE")
    page = html(root)
    assert page.count('id="run-help"') == 1 and page.count("the whole experiment") == 1
    line = re.search(r'<p class="help-line" id="run-help">(.*?)</p>', page, flags=re.S).group(1)
    text = re.sub(r"<[^>]+>", "", line)
    assert "Run is the whole experiment" in text and "round is one cycle of ideas" in text
    assert "\n" not in line.strip()


# 21
def test_scores_are_percentages_with_a_short_label():
    assert glossary.percent_text(0.836, "accuracy") == "83.6%"
    assert glossary.percent_text(0.84, "accuracy") == "84%"
    assert glossary.percent_text(None, "accuracy") == "-"
    assert glossary.percent_text(0.5) == "50%"
    rmse = glossary.percent_text(0.42317, "rmse")
    assert "%" not in rmse and rmse.startswith("RMSE ") and "0.4232" in rmse
    assert glossary.points_text(0.021) == "+2.1 points"
    assert glossary.points_text(-0.012) == "-1.2 points" and glossary.points_text(0.0) == "no difference"
    assert glossary.points_text(0.06, "accuracy") == "+6 points"
    assert glossary.duration_text(180) == "3 minutes" and glossary.duration_text(60) == "1 minute"
    assert glossary.duration_text(20) == "less than a minute" and glossary.duration_text(7200) == "2 hours"
    assert glossary.duration_text(None) == "-"


def test_the_pct_macro_has_no_plus_minus_and_the_old_score_macro_stays():
    macros = (PREFIX and open(__import__("pathlib").Path(__file__).resolve().parent.parent
                             / "src/kaggle_agent/web/templates/macros.html", encoding="utf-8").read())
    pct = macros.split("{% macro pct")[1].split("{% endmacro %}")[0]
    assert "plusmn" not in pct and "±" not in pct
    assert "{% macro score(" in macros and "plusmn" in macros.split("{% macro score(")[1].split("{% endmacro %}")[0]
