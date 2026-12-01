"""Ticket 31, case 38: metric and model names in plain words, with a 'what is this' text and no invented description."""

import re

from cockpit_v2_helpers import one_project

from kaggle_agent.evaluation.metrics import METRICS
from kaggle_agent.proposals.libraries import ALLOWED_LIBRARIES
from kaggle_agent.web import glossary


# 38
def test_every_registered_metric_and_every_allowed_family_has_a_plain_name_and_help():
    assert METRICS
    for name in METRICS:
        assert glossary.metric_name(name) != name and glossary.metric_help(name), name
    for lib in ("xgboost", "lightgbm", "catboost", "scikit-learn"):
        assert lib in ALLOWED_LIBRARIES
        assert glossary.family_name(lib) != lib and glossary.family_help(lib), lib
    assert glossary.score_text(0.84, "accuracy") == "84%" and glossary.score_text(0.5, "rmse") == "0.5"
    assert glossary.score_text(None, "accuracy") == "-"
    assert glossary.direction_sentence("maximize") == glossary.direction_sentence("max") == "higher is better"
    assert glossary.direction_sentence("minimize") == "lower is better"
    assert glossary.analytics_direction("min") == "minimize" and glossary.analytics_direction("max") == "maximize"


def test_an_unknown_name_gets_a_prettified_fallback_and_no_made_up_help():
    assert glossary.metric_name("weird_metric") == "Weird metric" and glossary.metric_help("weird_metric") is None
    assert glossary.family_name("my_net") == "My net" and glossary.family_help("my_net") is None
    assert glossary.family_name(None) == "Not described" and glossary.family_help(None) is None


def test_raw_names_stay_out_of_the_main_text_of_the_cards_captions_and_tables(tmp_path):
    attempts = (("g-base", 0, 0.7, "lightgbm"), ("g1", 1, 0.8, "xgboost"))
    folder, r = one_project(tmp_path, "STOPPED", attempts=attempts, metric="roc_auc")
    for path in ("/overview", "/cycles/alpha-1/models", "/cycles/alpha-1/models/xgboost", "/cycles/alpha-1/features", "/runs"):
        html = r.text("/p/proj" + path)
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.S)
        text = re.sub(r"<[^>]+>", " ", text)  # attribute values (links) may carry the raw slug
        for raw in ("roc_auc", "lightgbm", "xgboost"):
            assert raw not in text, (path, raw)
    html = r.text("/p/proj/overview")
    assert "ROC AUC" in html and "How well the model ranks" in html and 'aria-label="What is this?"' in html
