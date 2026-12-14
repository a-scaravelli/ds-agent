"""Find a Kaggle competition from a name or a link (ticket 34): ``find-competition --query=<text>``.

The cockpit asks for the NAME of the competition ('Titanic - Machine Learning from Disaster') or its link, never
the slug. ``lookup`` answers ``{status, matches}`` with ``status`` one of ``found`` (one match), ``ambiguous`` (several),
``not_found``, ``unavailable`` (Kaggle could not be asked: no token, no network) or ``invalid`` (a link that is not a
kaggle.com competition link). A link needs no search: its slug is read from the path (hosts kaggle.com and
www.kaggle.com only, paths /c/<slug> and /competitions/<slug> with optional pages after it); the title is confirmed
with one search when the client can. Without a client the slug of a link is still returned (status ``unavailable``).
The query reaches this code as ONE argv element; it is checked again here, whatever the caller did.
"""

import re

from kaggle_agent.kaggle import KaggleError

QUERY_MAX = 200
MAX_MATCHES = 5
SLUG = r"[A-Za-z0-9][A-Za-z0-9_-]*"
LINK = re.compile(rf"https?://(?:www\.)?kaggle\.com/(?:c|competitions)/({SLUG})(?:[/?#].*)?")
LOOKS_LIKE_LINK = re.compile(r"(?:https?://|(?:www\.)?kaggle\.com[/:])", re.IGNORECASE)


def check_query(text) -> str:
    """The query without surrounding spaces; ``ValueError`` with a plain sentence when it is not acceptable."""
    if not isinstance(text, str):
        raise ValueError("Write the name of the competition or its Kaggle link.")
    if "\0" in text or "\n" in text or "\r" in text:
        raise ValueError("The text must be one line without special characters.")
    clean = text.strip()
    if not clean:
        raise ValueError("Write the name of the competition or its Kaggle link.")
    if len(clean) > QUERY_MAX:
        raise ValueError(f"The text is too long: use at most {QUERY_MAX} characters.")
    return clean


def _result(status: str, matches=(), message: str | None = None) -> dict:
    out = {"status": status, "matches": [{"slug": s, "title": t} for s, t in matches]}
    if message:
        out["message"] = message
    return out


def _search(client, text: str) -> list[tuple[str, str]]:
    return [(h.slug, h.title or h.slug) for h in client.search_competitions(text, limit=MAX_MATCHES)]


def _from_link(client, slug: str) -> dict:
    if client is None:
        return _result("unavailable", [(slug, slug)],
                       "Kaggle could not be asked (no Kaggle token or no network), but the link names the competition.")
    try:
        hits = _search(client, slug)
    except KaggleError:
        return _result("unavailable", [(slug, slug)],
                       "Kaggle could not be asked just now, but the link names the competition.")
    title = next((t for s, t in hits if s.lower() == slug.lower()), slug)
    return _result("found", [(slug, title)])


def lookup(client, text) -> dict:
    """Resolve ``text`` (a name or a link) with ``client`` (None when no client could be built)."""
    try:
        clean = check_query(text)
    except ValueError as error:
        return {"status": "invalid", "matches": [], "error": str(error)}
    if LOOKS_LIKE_LINK.match(clean):
        found = LINK.fullmatch(clean)
        if not found:
            return {"status": "invalid", "matches": [],
                    "error": "Only links to a competition on kaggle.com are accepted "
                             "(for example https://www.kaggle.com/c/titanic)."}
        return _from_link(client, found.group(1))
    if client is None:
        return _result("unavailable", message="Kaggle could not be asked (no Kaggle token or no network). "
                                              "Paste the link of the competition instead.")
    try:
        hits = _search(client, clean)
    except KaggleError:
        return _result("unavailable", message="Kaggle could not be asked just now. Try again, or paste the link.")
    if not hits:
        return _result("not_found")
    exact = [h for h in hits if h[1].strip().lower() == clean.lower() or h[0].lower() == clean.lower()]
    if len(exact) == 1:
        hits = exact
    return _result("found" if len(hits) == 1 else "ambiguous", hits)
