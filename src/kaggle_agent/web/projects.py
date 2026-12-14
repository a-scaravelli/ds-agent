"""The projects root: which folders are projects, their URL slugs, their status card and the run gate (ticket 31).

A ``ProjectsRoot`` is either a folder that holds several project folders (``--projects-root``) or ONE folder that is
always mounted whatever it is called (``--project``, ``--db``, ``--config`` or the current folder). The slug of a
project is derived from its folder name only; the URL path is looked up in the slug map and is never used to build a
file path. Reads only: nothing here writes except ``RunGate`` (a lock file in the root) and, through ``store``, the
folder of a new project.
"""

import contextlib
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import data, decisions, glossary, store

STATUS_LABEL = {
    "waiting": "Waiting for you", "running": "Running", "finished": "Finished", "failed": "Failed",
    "paused": "Paused", "not_started": "Not started",
}
STATUS_BADGE = {  # the design-system status tokens (``badge status-<token>``)
    "waiting": "waiting", "running": "running", "finished": "succeeded", "failed": "failed",
    "paused": "suspended", "not_started": "unknown",
}
WAITING_TEXT = {
    "plan": "The run is waiting for you: approve or change the plan",
    "guidance": "The run is waiting for you: give guidance or continue",
    "review": "The run is waiting for you: review the final report",
}
SLUG_BAD = re.compile(r"[^a-z0-9_-]+")
COMPETITION_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")  # as ``load_config`` checks competition.slug
NAME_OK = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}")


def slugify(name: str) -> str:
    """Lower-case, every run of characters outside ``[a-z0-9_-]`` becomes one '-', ends trimmed; empty gives 'project'."""
    slug = SLUG_BAD.sub("-", str(name).lower()).strip("-")
    return slug or "project"


def assign_slugs(names: list[str]) -> list[str]:
    """One distinct slug per folder name, in the order of ``sorted(names)``; later duplicates get -2, -3."""
    used: set[str] = set()
    out = {}
    for name in sorted(names):
        base = slugify(name)
        slug, n = base, 1
        while slug in used:
            n += 1
            slug = f"{base}-{n}"
        used.add(slug)
        out[name] = slug
    return [out[name] for name in names]


@dataclass(frozen=True)
class Project:
    slug: str
    folder: Path
    db_path: Path
    config_path: Path | None = None

    @property
    def name(self) -> str:
        return self.folder.name or str(self.folder)


class ProjectsRoot:
    """The projects served: scanned again on every call, so a new folder shows without a restart."""

    def __init__(self, root=None, single=None, db=None, config=None) -> None:
        if (root is None) == (single is None):
            raise ValueError("give either a projects root or one project folder")
        self.root = Path(root) if root is not None else None
        self.single = Path(single) if single is not None else None
        self.db, self.config = (Path(db) if db else None), (Path(config) if config else None)

    @property
    def is_single(self) -> bool:
        return self.single is not None

    @property
    def lock_folder(self) -> Path:
        return self.root if self.root is not None else self.single.parent

    def projects(self) -> list[Project]:
        if self.is_single:
            folder = self.single
            return [Project(slugify(folder.resolve().name), folder, self.db or store.registry_file(folder), self.config)]
        folders = store.list_project_folders(self.root)
        slugs = assign_slugs([f.name for f in folders])
        return [Project(slug, f, store.registry_file(f)) for slug, f in zip(slugs, folders)]

    def by_slug(self, slug: str) -> Project | None:
        return next((p for p in self.projects() if p.slug == slug), None)

    @staticmethod
    def folder_name(title, slug: str) -> str:
        """A folder name from a competition title: only the characters of ``NAME_OK``, at most 64 long (else the slug)."""
        text = re.sub(r"[^A-Za-z0-9 ._-]+", " ", str(title or ""))
        text = re.sub(r"\s+", " ", text).strip(" ._-")[:64].rstrip(" ._-")
        return text if NAME_OK.fullmatch(text) else slug

    def create(self, name, competition: str | None = None) -> Project:
        """A new project folder ``<root>/<name>/cockpit/``; raises ValueError (bad name) or FileExistsError.

        With ``competition`` (a slug, checked like ``load_config`` does) the folder also gets a minimal ``config.toml``:
        the slug and nothing else, so the limits and the protocol are the standard ones and the metric and the target
        come from the competition. No secret is ever written.
        """
        if self.is_single:
            raise ValueError("a single project cannot create other projects")
        if not isinstance(name, str) or not NAME_OK.fullmatch(name.strip()) or name.strip().endswith((".", " ")):
            raise ValueError("a project name has 1 to 64 letters, digits, spaces, dots, dashes or underscores")
        clean = name.strip()
        taken = {slugify(n) for n in store.folder_names(self.root)}
        if slugify(clean) in taken:
            raise FileExistsError(clean)
        if competition is not None and not (isinstance(competition, str) and COMPETITION_SLUG.fullmatch(competition)):
            raise ValueError("the competition address has letters, digits, dashes or underscores only")
        folder = store.make_project_folder(self.root, clean)
        if competition is not None:
            store.write_atomic(folder / "config.toml",
                               f'[project]\nfolder = "."\n\n[competition]\nslug = "{competition}"\n')
        return next(p for p in self.projects() if p.folder == folder)


class RunGate:
    """ONE active run across all projects of a root: a root-wide lock held from the check until the child runs."""

    def __init__(self, root: ProjectsRoot, controller_for) -> None:
        self.root = root
        self.controller_for = controller_for  # Project -> RunController
        self._lock = threading.RLock()

    @contextlib.contextmanager
    def hold(self):
        with self._lock, store.gate_lock(self.root.lock_folder):
            yield

    def other_active(self, project_dir) -> str | None:
        """The name of another project that has a live run (flock plus a ps-verified pid), or None."""
        mine = Path(project_dir).resolve()
        for project in self.root.projects():
            if project.folder.resolve() == mine:
                continue
            try:
                if self.controller_for(project).active():
                    return project.name
            except Exception:
                continue
        return None


# -- status ----------------------------------------------------------------------------------------


def _unreadable(exc) -> str:
    return f"The registry could not be read ({type(exc).__name__}); showing what the files say."


def project_status(src: data.Source | None, controller_state: dict | None) -> dict:
    """``{key, label, badge, text, waiting, warning}``: the plain status of one project.

    Precedence: running, waiting for you, failed, paused, finished, not started. ``src`` may be None (no
    registry). An unreadable registry only adds a warning.
    """
    ctl = (controller_state or {}).get("state", "idle")
    info, waiting, warning = None, None, None
    if src is not None:
        try:
            cycle_id = decisions.cycle_id_of(src)
            if cycle_id:
                row = data.run_row(src, cycle_id)
                info = {"cycle": cycle_id, "state": row["state"], "status": row["status"]}
                waiting = decisions.waiting_state(src)
        except Exception as exc:
            warning = _unreadable(exc)
        if warning is None and src.warnings:
            warning = "Part of the registry is not available: " + src.warnings[0]["section"] + "."
    if ctl in ("running", "stopping"):
        key, text = "running", "The run is working."
    elif waiting and waiting["status"] == "waiting":
        key, text = "waiting", WAITING_TEXT[waiting["kind"]]
    elif info is None and ctl == "waiting":
        key, text = "waiting", "The run is waiting for you."
    elif ctl == "failed" or (info and info["state"] == "STOPPED" and info["status"] == "failed"):
        key, text = "failed", (controller_state or {}).get("text") if ctl == "failed" else "The run ended without a result."
    elif ctl in ("paused", "stopped", "suspended") or (waiting and waiting["status"] == "saved_not_started"):
        key = "paused"
        text = ("Your decision is saved: press Resume to continue." if waiting else
                (controller_state or {}).get("text") or "The run is paused: press Resume to continue.")
    elif ctl == "finished" or (info and info["state"] == "STOPPED"):
        key, text = "finished", "The run is finished."
    elif info:
        key, text = "paused", "The run is not running: press Resume to continue."
    else:
        key, text = "not_started", "Nothing has run yet: open Settings to set the project up."
    return {"key": key, "label": STATUS_LABEL[key], "badge": STATUS_BADGE[key], "text": text,
            "waiting": waiting, "warning": warning, "cycle": info["cycle"] if info else None}


def ago(then: float | None, now: float) -> str:
    if then is None:
        return "no activity yet"
    seconds = max(0, now - then)
    for limit, unit, size in ((60, "second", 1), (3600, "minute", 60), (86400, "hour", 3600), (86400 * 60, "day", 86400)):
        if seconds < limit:
            if unit == "second":
                return "just now"
            n = int(seconds // size)
            return f"{n} {unit}{'' if n == 1 else 's'} ago"
    return f"{int(seconds // (86400 * 30))} months ago"


def last_activity(project: Project) -> float | None:
    stamps = [store.mtime(project.db_path), store.mtime(store.cockpit_path(project.folder, "events.jsonl")),
              store.mtime(store.cockpit_path(project.folder, "audit.jsonl"))]
    stamps = [s for s in stamps if s is not None]
    return max(stamps) if stamps else None


def best_text(src: data.Source, cycle_id: str) -> dict:
    """The best result of a cycle in plain words (``Accuracy 84%``), with the direction sentence."""
    core = data._core(src, cycle_id)
    best, proto = core["best"], core["protocol"]
    return {"text": glossary.result_text(best.mean, proto["metric"]) if best else "No result yet",
            "metric": proto["metric"], "direction": proto["direction"],
            "direction_text": glossary.direction_sentence(proto["direction"])}


def card(project: Project, registry, controller_state: dict | None, clock=time.time) -> dict:
    """What the home page shows for one project (``registry`` is an open read-only registry or a NoRegistry)."""
    src = data.Source(registry, project.folder)
    status = project_status(src, controller_state)
    runs, best = 0, None
    try:
        runs = len(src.section("cycles", lambda: registry.list_cycles(), []))
        if status["cycle"]:
            best = best_text(src, status["cycle"])
    except Exception as exc:
        status["warning"] = status["warning"] or _unreadable(exc)
    return {"name": project.name, "slug": project.slug, "status": status, "runs": runs,
            "best": best["text"] if best else "No result yet",
            "activity": ago(last_activity(project), clock()),
            "started": store.exists(store.project_path(project.folder, "project.json"))}
