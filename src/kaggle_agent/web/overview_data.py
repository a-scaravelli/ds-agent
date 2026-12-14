"""The Overview tab (ticket 31): KPI cards, the score line and the family-by-round matrix of one run.

Built from what the web already reads (``data`` and ``analytics_data``); nothing new is computed. Handles a run with
no attempt, one round and attempts whose bundle has no ``describe.json`` (they fall in one 'Not described' row).
"""

from . import analytics_data, charts, data, glossary

HOLDOUT_WORDS = {"sealed": "Kept apart until the end", "ready": "Ready to read at the review", "unsealed": "Opened by you"}


def attempt_rows(src, run_id: str) -> list[dict]:
    """The per-attempt rows (round, score, family) or [] when the registry file cannot give them."""
    try:
        return analytics_data._attempt_rows(src, run_id)
    except Exception:
        return []


def kpis(src, run_id: str, core: dict, rows: list[dict]) -> dict:
    proto = core["protocol"]
    metric, direction = proto["metric"], proto["direction"]
    best, baseline, cycle = core["best"], core["baseline"], core["cycle"]
    family = next((r["family"] for r in rows if best is not None and r["attempt"] == best.attempt_id), None)
    holdout = data._holdout_view(src, core)
    attempts = core["attempts"]
    failed = sum(1 for a in attempts if (a.outcome or "open") == "failed")
    return {
        "metric": metric, "metric_name": glossary.metric_name(metric), "metric_help": glossary.metric_help(metric),
        "direction": direction, "direction_text": glossary.direction_sentence(direction),
        "best": {"value": best.mean if best else None, "text": glossary.result_text(best.mean, metric) if best else "No result yet",
                 "attempt": best.attempt_id if best else None},
        "baseline": {"value": baseline.mean if baseline else None,
                     "text": glossary.result_text(baseline.mean, metric) if baseline else "No baseline yet",
                     "describe": getattr(cycle.plan, "baseline", None)},
        "attempts": {"total": len(attempts), "failed": failed},
        "model": {"name": glossary.family_name(family) if family else glossary.NOT_DESCRIBED_LONG,
                  "help": glossary.family_help(family) if family else None, "described": bool(family)},
        "holdout": {"state": holdout["state"], "text": HOLDOUT_WORDS.get(holdout["state"], "Kept apart until the end")},
    }


def score_series(core: dict, rows: list[dict]) -> list[dict]:
    """Every attempt in order: its score (None when it failed), whether it failed and the best so far."""
    by_attempt = {r["attempt"]: r for r in rows}
    out = []
    for a in sorted(core["attempts"], key=lambda a: a.iteration):
        point = core["mean_of"].get(a.attempt_id)
        failed = (a.outcome or "open") == "failed"
        score = point.mean if point is not None and (a.outcome == "succeeded") else None
        out.append({"attempt": a.attempt_id, "iteration": a.iteration, "round": (by_attempt.get(a.attempt_id) or {}).get("round"),
                    "score": score, "failed": failed, "outcome": a.outcome or "open"})
    best = charts.best_so_far([p["score"] for p in out], core["protocol"]["direction"])
    for p, b in zip(out, best):
        p["best_so_far"] = b
    return out


def matrix(run_id: str, core: dict, rows: list[dict], metric) -> dict:
    """Rows = model families, columns = rounds, cell = the best score of that family in that round."""
    direction = core["protocol"]["direction"]
    columns, n = [], 0
    for r in core["rounds"]:
        if r.round.id == data.setup_round_id(run_id):
            columns.append({"id": r.round.id, "label": "Setup"})
        else:
            n += 1
            columns.append({"id": r.round.id, "label": f"Round {n}"})
    column_ids = {c["id"] for c in columns}
    families: dict[str, dict] = {}
    for r in rows:
        if r["status"] != "succeeded" or r["score"] is None or r["round"] not in column_ids:
            continue
        key = glossary.family_key(r["family"])
        fam = families.setdefault(key, {"key": key, "slug": key or "not-described",
                                        "name": glossary.family_name(r["family"]), "cells": {}})
        cell = fam["cells"].get(r["round"])
        if cell is None or (r["score"] > cell["score"] if direction == "max" else r["score"] < cell["score"]):
            fam["cells"][r["round"]] = {"score": r["score"], "attempt": r["attempt"]}
    scores = [c["score"] for f in families.values() for c in f["cells"].values()]
    lo, hi = (min(scores), max(scores)) if scores else (None, None)
    best = (max(scores) if direction == "max" else min(scores)) if scores else None
    fmt = lambda v: glossary.score_text(v, metric)  # noqa: E731
    out_rows = []
    for fam in sorted(families.values(), key=lambda f: (f["key"] == "", f["name"])):
        cells = []
        for c in columns:
            cell = fam["cells"].get(c["id"])
            if cell is None:
                cells.append(None)
                continue
            cells.append({**cell, "text": fmt(cell["score"]), "step": charts.heat_step(cell["score"], lo, hi, direction),
                          "best": cell["score"] == best})
        out_rows.append({"name": fam["name"], "slug": fam["slug"], "cells": cells})
    return {"columns": columns, "rows": out_rows, "direction": direction,
            "legend": charts.heat_legend(lo, hi, direction, fmt) if scores else [],
            "min": fmt(lo) if scores else None, "max": fmt(hi) if scores else None,
            "best_text": fmt(best) if scores else None, "empty": not scores}


def build(src, run_id: str) -> dict:
    core = data._core(src, run_id)
    rows = attempt_rows(src, run_id)
    metric = core["protocol"]["metric"]
    cards = kpis(src, run_id, core, rows)
    series = score_series(core, rows)
    fmt = lambda v: glossary.score_text(v, metric)  # noqa: E731
    line = charts.line_chart(
        [{"attempt": f"attempt {n}", "score": p["score"], "failed": p["failed"],  # no candidate code in the main view
          "label": f"Attempt {n}: {fmt(p['score']) if p['score'] is not None else 'failed'}"}
         for n, p in enumerate(series, start=1)],
        cards["baseline"]["value"], core["protocol"]["direction"], fmt)
    return {"run_id": run_id, "kpis": cards, "series": series, "line": line, "matrix": matrix(run_id, core, rows, metric),
            "attempt_count": len(series), "described": any(r["describe"] for r in rows)}
