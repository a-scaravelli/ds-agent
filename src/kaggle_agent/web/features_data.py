"""The Features sub-tab (ticket 31): what each feature group added, from analytics that already exist.

Two sources only: the ablation of the run (attempts with and without a feature family, from the bundles'
``describe.json``) and, when the importance job already ran, the permutation importance of the best bundle. Where the
data does not exist the answer says 'not described for this run' and carries no number: nothing is invented.
"""

from . import analytics_data, charts, data, glossary, overview_data, run_data, store

NOT_DESCRIBED = "Not described for this run: the bundles of this run did not write a describe.json, so what each feature added is not known."
CAVEAT = ("This compares attempts that happen to differ, not a controlled experiment: a feature group that looks "
          "useful may only have been tried together with a better model.")


def _sign(value, direction):
    return value if direction == "max" else -value


def ablation_effects(src, run_id: str, direction: str) -> list[dict]:
    try:
        table = analytics_data.ablation(src, run_id)
    except Exception:
        return []
    out = []
    for row in table.get("rows", []):
        diff = row["with"]["mean_score"] - row["without"]["mean_score"]
        out.append({"label": row["family"], "value": _sign(diff, direction), "with": row["with"]["count"],
                    "without": row["without"]["count"]})
    out.sort(key=lambda r: (-r["value"], r["label"]))
    return out


def importance_effects(src, run_id: str, best_attempt, rows: list[dict]) -> list[dict]:
    if best_attempt is None or src.project_dir is None:
        return []
    bundle = next((r["bundle_id"] for r in rows if r["attempt"] == best_attempt), None)
    if not bundle or not store.BUNDLE_ID.fullmatch(str(bundle)):
        return []
    perm = store.read_importance(src.project_dir, bundle)
    if not perm:
        return []
    items = [{"label": str(r["feature"]), "value": float(r["importance"])} for r in perm.get("features", [])
             if isinstance(r, dict) and isinstance(r.get("importance"), (int, float))]
    items.sort(key=lambda r: (-r["value"], r["label"]))
    return items[:20]


RULE = ("Only a feature group that some attempts used and others did not can be compared: it is the part of the list "
        "above that differs between attempts, not the whole list.")


def used_features(src, rows: list[dict], best_attempt, project_dir) -> list[dict]:
    """The full list of the best attempt (raw features, then the ones made from them), one line each, with the weight
    when the importance file knows it. Without a best attempt, or with a partial describe.json, the features the
    importance check measured and the ones of any described attempt are added, so nothing that is known is left out."""
    best = next((r for r in rows if r["attempt"] == best_attempt), None) or {}
    describe = best.get("describe") or {}
    names = [str(n) for n in describe.get("features_used") or []]
    derived = {str(d.get("name")) for d in describe.get("derived_features") or [] if isinstance(d, dict)}
    bars, _, _ = run_data.weights(project_dir, best.get("bundle_id")) if best.get("bundle_id") else ([], None, set())
    share = {b["label"]: b["share"] for b in bars}
    if not names:  # the best attempt did not describe itself: the features of the others, then the measured ones
        for r in rows:
            for n in (r.get("describe") or {}).get("features_used") or []:
                if str(n) not in names:
                    names.append(str(n))
    for n in share:
        if n not in names:
            names.append(n)
    out = [{"name": n, "derived": n in derived, "weight": f"{share[n] * 100:.0f}%" if n in share else None,
            "share": share.get(n)} for n in names]
    out.sort(key=lambda f: (f["derived"], -(f["share"] or 0.0), f["name"]))
    return out


def build(src, run_id: str) -> dict:
    core = data._core(src, run_id)
    metric, direction = core["protocol"]["metric"], core["protocol"]["direction"]
    rows = overview_data.attempt_rows(src, run_id)
    described = any(r["describe"] and "features_used" in r["describe"] for r in rows)
    base = {"run_id": run_id, "metric": metric, "metric_name": glossary.metric_name(metric),
            "direction_text": glossary.direction_sentence(direction), "described": described, "caveat": CAVEAT,
            "message": None, "ablation": None, "importance": None, "ablation_chart": None, "importance_chart": None,
            "used": [], "rule": RULE}
    if not described:
        base["message"] = NOT_DESCRIBED
        return base
    unit = (lambda v: f"{v * 100:+.1f} points") if glossary.METRICS.get(str(metric), (0, 0, ""))[2] == "percent" \
        else (lambda v: f"{v:+.4g}")
    base["used"] = used_features(src, rows, core["best"].attempt_id if core["best"] else None, src.project_dir)
    effects = ablation_effects(src, run_id, direction)
    if effects:
        base["ablation"] = effects
        base["ablation_chart"] = charts.effect_bars(effects, unit)
    else:
        base["message"] = ("Not enough to compare: no feature group was used by some attempts and left out by others, "
                           "so what each one added cannot be told yet.")
    importance = importance_effects(src, run_id, core["best"].attempt_id if core["best"] else None, rows)
    if importance:
        base["importance"] = importance
        base["importance_chart"] = charts.effect_bars(importance, lambda v: f"{v:+.4g}")
    return base
