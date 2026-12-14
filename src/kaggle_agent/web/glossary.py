"""Plain names, 'what is this' texts and display formats for metrics and model families (ticket 31).

Unknown names get a prettified fallback and NO help text: nothing is invented. ``direction_word`` is the one
place that turns the two direction spellings of the codebase (``max`` / ``min`` in ``data`` and ``maximize`` /
``minimize`` in ``analytics``) into one.
"""

# name -> (plain name, what is this, display kind): "percent" shows 0.84 as 84%, "number" as a plain number
METRICS = {
    "accuracy": ("Accuracy", "The share of answers that are right.", "percent"),
    "balanced_accuracy": ("Balanced accuracy", "The average share of right answers per class, so a rare class counts as much as a common one.", "percent"),
    "f1": ("F1 score", "A single score that balances finding the right cases against raising false alarms.", "percent"),
    "roc_auc": ("ROC AUC", "How well the model ranks a true case above a false one: 100% is perfect, 50% is a coin flip.", "percent"),
    "average_precision": ("Average precision", "How clean the top of the model's ranking is: the higher, the fewer false alarms near the top.", "percent"),
    "r2": ("R squared", "The share of the ups and downs of the target that the model explains.", "percent"),
    "rmse": ("RMSE", "The typical size of the error, with big misses counting more. It is in the unit of the target.", "number"),
    "mae": ("MAE", "The average size of the error, in the unit of the target.", "number"),
    "log_loss": ("Log loss", "How far the predicted probabilities are from what happened: confident wrong answers are punished hard.", "number"),
}

FAMILIES = {
    "lightgbm": ("LightGBM", "Boosted decision trees built for speed; strong on tables of numbers and categories."),
    "xgboost": ("XGBoost", "Boosted decision trees, a classic strong choice for tables."),
    "catboost": ("CatBoost", "Boosted decision trees that handle text-like categories well."),
    "linear": ("Linear model", "Adds up the features with weights; simple and easy to explain."),
    "tree_ensemble": ("Tree ensemble", "Many decision trees voting together, such as a random forest."),
    "nearest_neighbors": ("Nearest neighbours", "Predicts from the most similar rows seen before."),
    "svm": ("Support vector machine", "Draws the cleanest possible boundary between the classes."),
    "naive_bayes": ("Naive Bayes", "A fast model that multiplies simple per-feature probabilities."),
    "scikit-learn": ("scikit-learn model", "A model from the scikit-learn library."),
}
# the same model written in different ways (ticket 34): library class names and long descriptions meet in one key.
# The needles are matched on the lower-case name WITHOUT anything but letters and digits; the first hit wins, and the
# library names come before the generic scikit-learn ones, so 'XGBClassifier gradient boosted trees' is XGBoost.
FAMILY_ALIASES = (
    ("xgb", "xgboost"), ("lgbm", "lightgbm"), ("lightgbm", "lightgbm"), ("catboost", "catboost"),
    ("randomforest", "tree_ensemble"), ("extratrees", "tree_ensemble"), ("gradientboost", "tree_ensemble"),
    ("logisticregression", "linear"), ("linearregression", "linear"), ("ridge", "linear"), ("lasso", "linear"),
    ("elasticnet", "linear"), ("kneighbors", "nearest_neighbors"), ("nearestneighbo", "nearest_neighbors"),
    ("svc", "svm"), ("svr", "svm"), ("supportvector", "svm"), ("gaussiannb", "naive_bayes"),
    ("naivebayes", "naive_bayes"),
)
NOT_DESCRIBED = "Not described"
NOT_DESCRIBED_LONG = "Not described for this run"


def direction_word(value) -> str | None:
    """'max' or 'min' for any spelling of the direction, None when unknown (the single normaliser)."""
    text = str(value).lower() if value is not None else ""
    if text in ("max", "maximize", "maximise"):
        return "max"
    if text in ("min", "minimize", "minimise"):
        return "min"
    return None


def analytics_direction(value) -> str | None:
    """The spelling ``analytics.history`` expects: 'maximize' or 'minimize'."""
    return {"max": "maximize", "min": "minimize"}.get(direction_word(value))


def direction_sentence(value) -> str:
    return {"max": "higher is better", "min": "lower is better"}.get(direction_word(value), "direction not known")


def _pretty(name) -> str:
    text = str(name or "").replace("_", " ").replace("-", " ").strip()
    return text[:1].upper() + text[1:] if text else "Unknown"


def metric_name(name) -> str:
    entry = METRICS.get(str(name))
    return entry[0] if entry else _pretty(name)


def metric_help(name) -> str | None:
    entry = METRICS.get(str(name))
    return entry[1] if entry else None


def score_text(value, metric=None) -> str:
    """A score for people: 0.84 of a percent metric shows as '84%', other numbers with 4 significant digits."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return "-"
    entry = METRICS.get(str(metric))
    if entry and entry[2] == "percent":
        return f"{value * 100:.1f}".rstrip("0").rstrip(".") + "%"
    return f"{value:.4g}"


def result_text(value, metric=None) -> str:
    """'Accuracy 84%' (the metric in plain words and the score)."""
    return f"{metric_name(metric)} {score_text(value, metric)}" if metric else score_text(value, metric)


def _alnum(name) -> str:
    return "".join(c for c in str(name or "").lower() if c.isalnum())


def _family_key(name) -> str | None:
    text = str(name or "").strip().lower().replace(" ", "_")
    if text in FAMILIES:
        return text
    flat = _alnum(name)
    for needle, key in FAMILY_ALIASES:
        if needle in flat:
            return key
    for key in FAMILIES:
        if key != "scikit-learn" and key in text:
            return key
    return None


def family_name(name) -> str:
    if name is None or str(name).strip() == "":
        return NOT_DESCRIBED
    key = _family_key(name)
    return FAMILIES[key][0] if key else _pretty(name)


def family_help(name) -> str | None:
    key = _family_key(name) if name else None
    return FAMILIES[key][1] if key else None


def family_slug(name) -> str:
    """The URL piece of a family; the undescribed group is ``not-described``. The same family has ONE slug."""
    if name is None or str(name).strip() == "":
        return "not-described"
    known = _family_key(name)
    if known and known != "scikit-learn":
        return known
    import re
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-") or "family"


def family_key(name) -> str:
    """The key that groups the same family written in different ways ('LightGBM', 'lightgbm'); '' for no family."""
    if name is None or str(name).strip() == "":
        return ""
    return _family_key(name) or family_slug(name)


# -- percentages with a short label (ticket 34) --------------------------------------------------------------


def percent_text(value, metric=None) -> str:
    """'83.6%' for 0.836 and '84%' for 0.84; '-' for no value. A metric that is not a share (rmse, log loss) is a plain
    number with its name ('RMSE 0.4231'), never a percentage."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return "-"
    entry = METRICS.get(str(metric)) if metric else None
    if entry and entry[2] != "percent":
        return f"{entry[0]} {value:.4g}"
    return f"{value * 100:.1f}".rstrip("0").rstrip(".") + "%"


def points_text(diff, metric=None) -> str:
    """'+2.1 points' for a difference of 0.021 (a share metric); a plain signed number for the others."""
    if diff is None or isinstance(diff, bool) or not isinstance(diff, (int, float)) or diff != diff:
        return "-"
    entry = METRICS.get(str(metric)) if metric else None
    if entry and entry[2] != "percent":
        return f"{diff:+.4g}"
    points = round(diff * 100, 1)
    if points == 0:
        return "no difference"
    text = f"{abs(points):.1f}".rstrip("0").rstrip(".")
    return f"{'+' if points > 0 else '-'}{text} {'point' if text == '1' else 'points'}"


def duration_text(seconds) -> str:
    """'less than a minute', '1 minute', '3 minutes', '2 hours', '3 days': how long something took or waited."""
    if seconds is None or isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds != seconds:
        return "-"
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return "less than a minute"
    for limit, size, unit in ((3600, 60, "minute"), (86400, 3600, "hour"), (float("inf"), 86400, "day")):
        if seconds < limit:
            n = int(seconds // size)
            return f"{n} {unit}{'' if n == 1 else 's'}"
    return "-"
