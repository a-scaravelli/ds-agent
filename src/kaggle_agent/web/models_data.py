"""The Models sub-tab (ticket 31): attempts grouped by model family, from the same rows as the matrix.

The family of an attempt exists only in its bundle's ``describe.json`` (``model_family``); an attempt without one
belongs to the real group 'Not described'. Nothing is guessed.
"""

from kaggle_agent.registry import NotFoundError

from . import charts, data, glossary, overview_data


def _better(a, b, direction) -> bool:
    return b is None or (a > b if direction == "max" else a < b)


def _gain(best, baseline, direction):
    if best is None or baseline is None:
        return None
    return best - baseline if direction == "max" else baseline - best


def gain_text(gain, metric) -> str:
    """'+2.1 points better than the baseline' for a percent metric, a plain number otherwise."""
    if gain is None:
        return "no baseline to compare with"
    entry = glossary.METRICS.get(str(metric))
    size = f"{abs(gain) * 100:.1f}".rstrip("0").rstrip(".") + " points" if entry and entry[2] == "percent" \
        else f"{abs(gain):.4g}"
    if gain > 0:
        return f"+{size} better than the baseline"
    if gain < 0:
        return f"-{size} worse than the baseline"
    return "the same as the baseline"


def groups(src, run_id: str) -> tuple[dict, list[dict]]:
    core = data._core(src, run_id)
    rows = overview_data.attempt_rows(src, run_id)
    metric, direction = core["protocol"]["metric"], core["protocol"]["direction"]
    baseline = core["baseline"].mean if core["baseline"] else None
    rounds_order = {r.round.id: i for i, r in enumerate(core["rounds"])}
    by: dict[str, dict] = {}
    for r in rows:
        key = glossary.family_key(r["family"])
        g = by.setdefault(key, {"slug": key or "not-described", "name": glossary.family_name(r["family"]),
                                "help": glossary.family_help(r["family"]), "raw": r["family"], "attempts": []})
        g["attempts"].append(r)
    out = []
    for g in by.values():
        scored = [a for a in g["attempts"] if a["status"] == "succeeded" and a["score"] is not None]
        best = None
        for a in scored:
            if _better(a["score"], best["score"] if best else None, direction):
                best = a
        gain = _gain(best["score"] if best else None, baseline, direction)
        rounds = sorted({a["round"] for a in g["attempts"] if a["round"]}, key=lambda x: rounds_order.get(x, 99))
        out.append({
            "slug": g["slug"], "name": g["name"], "help": g["help"], "attempts": len(g["attempts"]),
            "succeeded": len(scored), "failed": sum(1 for a in g["attempts"] if a["status"] == "failed"),
            "best": best["score"] if best else None, "best_text": glossary.score_text(best["score"], metric) if best else "-",
            "best_attempt": best["attempt"] if best else None, "gain": gain, "gain_text": gain_text(gain, metric),
            "rounds": rounds, "round_labels": [_round_label(run_id, core, r) for r in rounds],
            "bar": charts.compare_bar(best["score"] if best else None, baseline), "rows": g["attempts"],
        })
    out.sort(key=lambda g: (g["slug"] == "not-described", -(g["best"] if direction == "max" and g["best"] is not None else 0),
                            g["best"] if direction == "min" and g["best"] is not None else 0, g["name"]))
    return {"metric": metric, "direction": direction, "baseline": baseline, "core": core}, out


def _round_label(run_id, core, round_id) -> str:
    n = 0
    for r in core["rounds"]:
        if r.round.id == data.setup_round_id(run_id):
            if r.round.id == round_id:
                return "Setup"
            continue
        n += 1
        if r.round.id == round_id:
            return f"Round {n}"
    return round_id


def build(src, run_id: str) -> dict:
    info, families = groups(src, run_id)
    metric = info["metric"]
    return {"run_id": run_id, "metric": metric, "metric_name": glossary.metric_name(metric),
            "direction": info["direction"], "direction_text": glossary.direction_sentence(info["direction"]),
            "baseline": info["baseline"], "baseline_text": glossary.score_text(info["baseline"], metric)
            if info["baseline"] is not None else None,
            "families": [{k: v for k, v in f.items() if k != "rows"} for f in families]}


def family(src, run_id: str, slug: str) -> dict:
    info, families = groups(src, run_id)
    found = next((f for f in families if f["slug"] == slug), None)
    if found is None:
        raise NotFoundError(f"no model family {slug!r} in run {run_id}")
    metric, direction = info["metric"], info["direction"]
    fmt = lambda v: glossary.score_text(v, metric)  # noqa: E731
    rows = sorted(found["rows"], key=lambda a: a["iteration"])
    items = [{"label": a["attempt"], "score": a["score"] if a["status"] == "succeeded" else None,
              "best": a["attempt"] == found["best_attempt"]} for a in rows]
    chart = charts.column_chart(items, info["baseline"], fmt)
    attempts = [{"attempt": a["attempt"], "round": a["round"], "status": a["status"], "score": a["score"],
                 "text": fmt(a["score"]) if a["score"] is not None else "-", "hypothesis": a["hypothesis"],
                 "best": a["attempt"] == found["best_attempt"]} for a in rows]
    return {"run_id": run_id, "slug": slug, "name": found["name"], "help": found["help"],
            "metric": metric, "metric_name": glossary.metric_name(metric), "direction_text": glossary.direction_sentence(direction),
            "best_text": found["best_text"], "gain": found["gain"], "gain_text": found["gain_text"],
            "baseline_text": fmt(info["baseline"]) if info["baseline"] is not None else None,
            "chart": chart, "attempts": attempts, "described": slug != "not-described"}
