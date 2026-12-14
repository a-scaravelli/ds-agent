"""Geometry of the cockpit charts, from numbers only (ticket 31). Pure functions, no I/O, no colours.

The templates (``charts.html``) turn this geometry into SVG with the positions as attributes: the CSP forbids inline
``style``, so size and place are attributes and every colour comes from a CSS class that reads a token. A bar or a
column is flat (a radius of ``--chart-bar-radius``, 2px at most); the shape and the text beside a mark, never the colour
alone, tell what it means.
"""

HEAT_STEPS = 5


def _r(value: float) -> float:
    return round(float(value), 1)


def _range(values: list[float]) -> tuple[float, float]:
    lo, hi = min(values), max(values)
    if hi == lo:
        pad = abs(hi) * 0.05 or 0.5
        return lo - pad, hi + pad
    pad = (hi - lo) * 0.1
    return lo - pad, hi + pad


def best_so_far(scores: list, direction: str) -> list:
    """The running best of the scores in order (None scores are skipped, the best is never worse than before)."""
    best, out = None, []
    for score in scores:
        if score is not None and (best is None or (score > best if direction == "max" else score < best)):
            best = score
        out.append(best)
    return out


def ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    return [lo + (hi - lo) * i / (count - 1) for i in range(count)]


def line_chart(points: list[dict], baseline=None, direction: str = "max", fmt=str,
               width: int = 640, height: int = 260) -> dict:
    """Score per attempt with the best-so-far line and the baseline line.

    ``points``: ``{attempt, score (None when it failed), failed, label}`` in order. Failed attempts sit on the
    bottom axis as a cross, so they are marked and never silently dropped.
    """
    left, right, top, bottom = 56, 16, 14, 40
    plot_w, plot_h = width - left - right, height - top - bottom
    scores = [p["score"] for p in points if p["score"] is not None]
    out = {"width": width, "height": height, "left": left, "right": width - right, "top": top,
           "bottom": height - bottom, "empty": not scores, "points": [], "ticks": [], "best_path": "",
           "line_path": "", "baseline_y": None, "baseline_label": None, "xlabels": []}
    if not scores:
        return out
    values = scores + ([baseline] if baseline is not None else [])
    lo, hi = _range(values)

    def y(v):
        return _r(top + (hi - v) / (hi - lo) * plot_h)

    n = len(points)
    best = best_so_far([p["score"] for p in points], direction)
    line, step = [], []
    for i, p in enumerate(points):
        x = _r(left + (i + 0.5) * plot_w / n)
        item = {"x": x, "attempt": p.get("attempt"), "failed": bool(p.get("failed")), "score": p["score"],
                "label": p.get("label") or "", "best": best[i] is not None and p["score"] == best[i]
                and (i == 0 or best[i - 1] != best[i]), "text": fmt(p["score"]) if p["score"] is not None else "failed"}
        if p["score"] is None:
            item["y"] = _r(height - bottom - 8)
        else:
            item["y"] = y(p["score"])
            line.append(f"{x} {item['y']}")
        if best[i] is not None:
            step.append(f"{x} {y(best[i])}")
        out["points"].append(item)
        if n <= 12 or i % max(1, n // 10) == 0:
            out["xlabels"].append({"x": x, "text": str(i + 1)})
    out["line_path"] = ("M" + " L".join(line)) if len(line) > 1 else ""
    out["best_path"] = ("M" + " L".join(step)) if len(step) > 1 else ""
    out["ticks"] = [{"y": y(v), "text": fmt(v)} for v in ticks(lo, hi)]
    if baseline is not None:
        out["baseline_y"], out["baseline_label"] = y(baseline), fmt(baseline)
    return out


def column_chart(items: list[dict], baseline=None, fmt=str, width: int = 640, height: int = 240) -> dict:
    """One column per attempt (``{label, score}``; a failed attempt has score None) with a baseline line across.

    The axis starts at zero unless the values are all close together; then it starts lower than the smallest
    value and ``truncated`` is set so the caption can say so.
    """
    left, right, top, bottom = 56, 16, 14, 40
    plot_w, plot_h = width - left - right, height - top - bottom
    scores = [i["score"] for i in items if i["score"] is not None]
    out = {"width": width, "height": height, "left": left, "right": width - right, "top": top,
           "bottom": height - bottom, "empty": not scores, "columns": [], "ticks": [], "baseline_y": None,
           "baseline_label": None, "truncated": False}
    if not scores:
        return out
    values = scores + ([baseline] if baseline is not None else [])
    lo, hi = min(values), max(values)
    if lo > 0 and (hi - lo) < 0.15 * hi:
        out["truncated"] = True
        span = (hi - lo) or abs(hi) * 0.05 or 1
        lo, hi = lo - span * 1.5, hi + span * 0.3
    elif lo >= 0:
        lo, hi = 0.0, hi * 1.08 if hi else 1.0
    else:
        lo, hi = lo * 1.1, max(hi, 0) * 1.08 or 1.0

    def y(v):
        return _r(top + (hi - v) / (hi - lo) * plot_h)

    slot = plot_w / len(items)
    width_col = min(48.0, slot * 0.6)
    zero_y = y(max(lo, min(0.0, hi)))
    for i, item in enumerate(items):
        cx = left + (i + 0.5) * slot
        column = {"x": _r(cx - width_col / 2), "width": _r(width_col), "label": item.get("label") or str(i + 1),
                  "cx": _r(cx), "failed": item["score"] is None, "best": bool(item.get("best")),
                  "text": fmt(item["score"]) if item["score"] is not None else "failed"}
        if item["score"] is None:
            column.update(y=zero_y, height=0.0)
        else:
            top_y = y(item["score"])
            column.update(y=min(top_y, zero_y), height=_r(abs(zero_y - top_y)))
        out["columns"].append(column)
    out["ticks"] = [{"y": y(v), "text": fmt(v)} for v in ticks(lo, hi)]
    if baseline is not None:
        out["baseline_y"], out["baseline_label"] = y(baseline), fmt(baseline)
    return out


def effect_bars(items: list[dict], fmt=str, width: int = 640, label_width: int = 190) -> dict:
    """Centred bars: right of the zero line helps, left of it hurts. ``items``: ``{label, value}``."""
    row, pad = 30, 8
    area = width - label_width - 80
    peak = max((abs(i["value"]) for i in items), default=0) or 1.0
    zero = label_width + area / 2
    rows = []
    for n, item in enumerate(items):
        v = item["value"]
        w = abs(v) / peak * (area / 2)
        rows.append({"label": item["label"], "value": v, "text": fmt(v), "y": n * row + pad,
                     "x": _r(zero if v >= 0 else zero - w), "width": _r(w), "helps": v >= 0,
                     "words": "helps" if v > 0 else ("hurts" if v < 0 else "no change"),
                     "text_x": _r(zero + w + 6 if v >= 0 else zero - w - 6)})
    return {"width": width, "height": len(items) * row + 2 * pad, "zero": _r(zero), "label_x": label_width - 8,
            "row": row, "bar_height": row - 12, "rows": rows}


def compare_bar(value, baseline, view: int = 224) -> dict:
    """A flat bar of ``value`` against a baseline mark, both on a scale from zero to the larger one."""
    top = max(value or 0, baseline or 0, 0) or 1.0
    return {"view": view, "width": _r((value or 0) / top * view * 0.96) if value is not None and value > 0 else 0.0,
            "base_x": _r((baseline or 0) / top * view * 0.96) if baseline is not None and baseline > 0 else None}


def heat_step(value, lo, hi, direction: str = "max") -> int:
    """1 (weakest) to 5 (best) for ``value`` in ``[lo, hi]``; a lower score is better when ``direction`` is min."""
    if value is None:
        return 0
    if hi == lo:
        return HEAT_STEPS
    frac = (value - lo) / (hi - lo)
    if direction == "min":
        frac = 1 - frac
    return 1 + min(HEAT_STEPS - 1, max(0, int(frac * HEAT_STEPS)))


def heat_legend(lo, hi, direction: str = "max", fmt=str) -> list[dict]:
    """The five steps with the score range each covers (the best step first is NOT used: weakest to best)."""
    out = []
    for step in range(1, HEAT_STEPS + 1):
        a = lo + (hi - lo) * (step - 1) / HEAT_STEPS
        b = lo + (hi - lo) * step / HEAT_STEPS
        if direction == "min":
            a, b = hi - (hi - lo) * step / HEAT_STEPS, hi - (hi - lo) * (step - 1) / HEAT_STEPS
        out.append({"step": step, "from": fmt(a), "to": fmt(b)})
    return out


MAX_SERIES = 6


def multi_line_chart(series: list[dict], baseline=None, fmt=str, width: int = 640, height: int = 260) -> dict:
    """The best score after each round, one line per run (ticket 34), with a dashed baseline.

    ``series``: ``{name, points: [{round, score}]}``; ``round`` counts from 1. At most ``MAX_SERIES`` runs are drawn (the
    most recent ones). The geometry has no colour: a CSS class ``series-<n>`` reads a token, and the name of each run
    is written in the legend, so colour is never the only way to tell the lines apart.
    """
    left, right, top, bottom = 56, 16, 14, 40
    plot_w, plot_h = width - left - right, height - top - bottom
    series = [s for s in series if s.get("points")][-MAX_SERIES:]
    scores = [p["score"] for s in series for p in s["points"]]
    out = {"width": width, "height": height, "left": left, "right": width - right, "top": top,
           "bottom": height - bottom, "empty": not scores, "series": [], "ticks": [], "xlabels": [],
           "baseline_y": None, "baseline_label": None}
    if not scores:
        return out
    lo, hi = _range(scores + ([baseline] if baseline is not None else []))
    rounds = max(p["round"] for s in series for p in s["points"])

    def y(v):
        return _r(top + (hi - v) / (hi - lo) * plot_h)

    def x(r):
        return _r(left + (r - 0.5) * plot_w / rounds)

    for n, s in enumerate(series, start=1):
        pts = [{"x": x(p["round"]), "y": y(p["score"]), "round": p["round"], "text": fmt(p["score"]),
                "label": f"{s['name']}, round {p['round']}: {fmt(p['score'])}"} for p in s["points"]]
        path = ("M" + " L".join(f"{p['x']} {p['y']}" for p in pts)) if len(pts) > 1 else ""
        out["series"].append({"name": s["name"], "index": n, "points": pts, "path": path,
                              "last": pts[-1]["text"]})
    out["xlabels"] = [{"x": x(r), "text": f"Round {r}" if rounds <= 8 else str(r)} for r in range(1, rounds + 1)
                      if rounds <= 12 or r % max(1, rounds // 10) == 0]
    out["ticks"] = [{"y": y(v), "text": fmt(v)} for v in ticks(lo, hi)]
    if baseline is not None:
        out["baseline_y"], out["baseline_label"] = y(baseline), fmt(baseline)
    return out


def weight_bars(items: list[dict], fmt=str, width: int = 640, label_width: int = 190) -> dict:
    """Flat horizontal bars from the left edge, largest first: ``items`` are ``{label, share}`` (share 0..1)."""
    row, pad = 28, 6
    area = width - label_width - 70
    peak = max((i["share"] for i in items), default=0) or 1.0
    rows = []
    for n, item in enumerate(sorted(items, key=lambda i: (-i["share"], i["label"]))):
        w = item["share"] / peak * area
        rows.append({"label": item["label"], "share": item["share"], "text": fmt(item["share"]), "y": n * row + pad,
                     "width": _r(max(w, 1.0) if item["share"] > 0 else 0.0), "text_x": _r(label_width + w + 6)})
    return {"width": width, "height": len(items) * row + 2 * pad, "label_x": label_width - 8, "bar_x": label_width,
            "row": row, "bar_height": row - 10, "rows": rows}
