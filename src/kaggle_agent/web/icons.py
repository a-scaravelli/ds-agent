"""Inline SVG line icons of the cockpit (ticket 32).

The icons are plain files in ``static/vendor/icons`` (own work, see ``VENDORED.md``). The names come from a fixed
allowlist: a name is never turned into a path, so a template cannot read another file. The files are read once and
kept in memory. The result is markup for the page with ``aria-hidden`` (the text next to it is the accessible name).
"""

from functools import lru_cache
from pathlib import Path

from markupsafe import Markup

ICON_DIR = Path(__file__).resolve().parent / "static" / "vendor" / "icons"
NAMES = ("folder", "lightbulb", "book", "server", "list", "moon", "sun", "bell", "clock", "check", "alert",
         "arrow-right", "play", "help", "plus", "x", "pause", "inbox", "chart")
SIZES = (16, 20)  # 20 for the navigation, 16 inline


@lru_cache(maxsize=None)
def _inner(name: str) -> str:
    text = (ICON_DIR / f"{name}.svg").read_text(encoding="utf-8")
    return text[text.index(">") + 1:text.rindex("</svg>")]


def icon(name: str, size: int = 16) -> Markup:
    """The markup of one icon; an unknown name or size raises ``ValueError`` (it is never read from the disk)."""
    if name not in NAMES:
        raise ValueError(f"unknown icon {name!r}")
    if size not in SIZES:
        raise ValueError(f"icon size must be one of {SIZES}")
    return Markup(
        f'<svg class="icon icon-{size}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true" focusable="false">{_inner(name)}</svg>')


def install(app) -> None:
    """Make ``icon_svg`` available to the templates of a Flask app."""
    app.jinja_env.globals["icon_svg"] = icon
