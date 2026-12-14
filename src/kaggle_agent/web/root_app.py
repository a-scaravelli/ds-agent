"""The projects root (ticket 31): a small root Flask app and a WSGI dispatcher over one unchanged app per project.

A path ``/p/<slug>/<rest>`` is served by the app of that project with ``SCRIPT_NAME=/p/<slug>`` and
``PATH_INFO=/<rest>``, so every ``url_for`` of a project page is prefixed for free. The slug is only looked up in the
slug map of ``ProjectsRoot``; it never builds a file path. Sub-apps are built lazily (once per folder), each from the
unchanged ``create_app`` with its own read-only registry per request, its own ``RunController`` (sharing the run
gate) and the CSRF token and shutdown event of the root.

Old URLs: with exactly one project an unprefixed GET page path redirects (302) to ``/p/<slug>/<path>`` and an
unprefixed ``/api/...`` path of any method is served directly by that project. With several projects an unprefixed page
shows the 'choose a project' page and an unprefixed ``/api/...`` answers 404 and touches nothing.
"""

import re
import threading
import time

from flask import Flask, jsonify, redirect, render_template, request, url_for
from werkzeug.exceptions import HTTPException, MethodNotAllowed, NotFound
from werkzeug.routing import RequestRedirect
from werkzeug.urls import iri_to_uri

from kaggle_agent.proposals import ValidationError

from . import audit, data, history_data, icons, projects, security, store
from .app import API_VERSION, create_app
from .controller import RunController
from .environment import Environment
from .projects import ProjectsRoot, RunGate


def quote(text: str) -> str:
    """A path piece safe in a URL (stdlib ``urllib`` is not allowed in the web package)."""
    return iri_to_uri(str(text)).replace("?", "%3F").replace("#", "%23")


PREFIX = re.compile(r"^/p/([^/]+)(/.*)?$")
ROOT_LINKS = {"projects": "/", "suggestions": "/suggestions", "learnings": "/learnings",
              "environment": "/environment", "audit": "/audit"}


class Dispatcher:
    """The WSGI app of the server: root pages, ``/p/<slug>`` mounts and the old unprefixed URLs."""

    def __init__(self, root_app, registry) -> None:
        self.root_app, self.registry = root_app, registry
        self.config = root_app.config  # the server reads SHUTDOWN from here

    def __call__(self, environ, start_response):
        path = environ.get("PATH_INFO", "/")
        found = PREFIX.match(path)
        if found:
            project = self.registry.root.by_slug(found.group(1))
            if project is not None:
                sub = self.registry.app_for(project)
                env = dict(environ)
                env["SCRIPT_NAME"] = environ.get("SCRIPT_NAME", "") + f"/p/{project.slug}"
                env["PATH_INFO"] = found.group(2) or "/"
                return sub(env, start_response)
            return self.root_app(environ, start_response)
        if self._root_route(environ):
            return self.root_app(environ, start_response)
        projects_ = self.registry.root.projects()
        if len(projects_) == 1:
            project = projects_[0]
            if path.startswith("/api/"):
                sub = self.registry.app_for(project)
                env = dict(environ)
                env["SCRIPT_NAME"] = environ.get("SCRIPT_NAME", "") + f"/p/{project.slug}"
                return sub(env, start_response)
            if environ.get("REQUEST_METHOD") in ("GET", "HEAD"):
                target = f"/p/{project.slug}{quote(path)}"
                if environ.get("QUERY_STRING"):
                    target += "?" + environ["QUERY_STRING"]
                start_response("302 Found", [("Location", target), ("Content-Length", "0")])
                return [b""]
        return self.root_app(environ, start_response)

    def _root_route(self, environ) -> bool:
        adapter = self.root_app.url_map.bind_to_environ(environ)
        try:
            adapter.match(method=environ.get("REQUEST_METHOD", "GET"))
        except NotFound:
            return False
        except (MethodNotAllowed, RequestRedirect):
            return True
        except HTTPException:
            return True
        return True


class SubApps:
    """Builds and keeps the app and the controller of each project folder."""

    def __init__(self, root: ProjectsRoot, registry_factory, journal_mode_of, token, shutdown, controller_factory,
                 app_kwargs) -> None:
        self.root, self.registry_factory, self.journal_mode_of = root, registry_factory, journal_mode_of
        self.token, self.shutdown, self.app_kwargs = token, shutdown, app_kwargs or {}
        self._controller_factory = controller_factory
        self._apps: dict = {}
        self._controllers: dict = {}
        self._lock = threading.Lock()
        self.gate = None if root.is_single else RunGate(root, self.controller_for)

    def controller_for(self, project):
        with self._lock:
            key = project.folder.resolve()
            if key not in self._controllers:
                if self._controller_factory is not None:
                    self._controllers[key] = self._controller_factory(project, self.gate)
                else:
                    self._controllers[key] = RunController(project.folder, config_path=project.config_path,
                                                           gate=self.gate)
            return self._controllers[key]

    def app_for(self, project):
        controller = self.controller_for(project)
        with self._lock:
            key = project.folder.resolve()
            if key not in self._apps:
                db = project.db_path
                self._apps[key] = create_app(
                    lambda: self.registry_factory(db), project_dir=project.folder,
                    journal_mode=lambda: self.journal_mode_of(db) if self.journal_mode_of else None,
                    controller=controller, csrf_token=self.token, shutdown=self.shutdown,
                    root_links=ROOT_LINKS, **self.app_kwargs)
            return self._apps[key]


def create_root_app(root: ProjectsRoot, registry_factory, journal_mode_of=None, controller_factory=None,
                    clock=time.time, sse=None, environment=None, lookup_controller=None):
    """Build the dispatcher (a WSGI app with ``.config`` and ``.root_app``) for a projects root.

    ``registry_factory(db_path)`` returns a read-only registry (or a stand-in when the file is missing); it is called
    once per request and the registry is closed at the end of it.
    """
    app = Flask(__name__)
    icons.install(app)
    app.jinja_env.trim_blocks = True
    app.jinja_env.lstrip_blocks = True
    from . import glossary, plain
    for name, fn in (("metric_name", glossary.metric_name), ("score_text", glossary.score_text),
                     ("percent", glossary.percent_text), ("family_name", glossary.family_name), ("plain_state", plain.plain_state), ("audit_text", plain.audit_text)):
        app.jinja_env.filters[name] = fn
    token = security.new_token()
    shutdown = threading.Event()
    app.config["CSRF_TOKEN"] = token
    app.config["SHUTDOWN"] = shutdown
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
    security.install(app)
    subs = SubApps(root, registry_factory, journal_mode_of, token, shutdown, controller_factory,
                   {"sse": sse} if sse else {})
    app.extensions["subapps"] = subs
    app.config["ROOT"] = root
    root_name = root.root.name if root.root is not None else root.single.resolve().name

    @app.context_processor
    def _shell():
        return {"nav": {k: url_for(v) for k, v in
                        (("projects", "home"), ("suggestions", "suggestions_page"), ("learnings", "learnings_page"),
                         ("environment", "environment_page"), ("audit", "audit_page"))},
                "in_project": False, "root_name": root_name, "side_current": None, "warnings": [],
                "run": None, "csrf_token": token}

    def prefix(project):
        return f"/p/{project.slug}"

    def open_source(project):
        registry = registry_factory(project.db_path)
        return registry, data.Source(registry, project.folder)

    def card_of(project):
        registry = registry_factory(project.db_path) if project.db_path.exists() else None
        controller = subs.controller_for(project)
        try:
            state = controller.state()
        except Exception:
            state = {"state": "idle"}
        try:
            if registry is None:
                from .__main__ import NoRegistry
                registry = NoRegistry()
            card = projects.card(project, registry, state, clock)
        finally:
            if registry is not None:
                registry.close()
        card["url"] = prefix(project) + "/"
        return card

    def get(rule):
        return app.route(rule, methods=["GET"], provide_automatic_options=False)

    @get("/")
    def home():
        cards = [card_of(p) for p in root.projects()]
        return render_template("home.html", cards=cards, can_create=not root.is_single, side_current="projects")

    @get("/api/projects")
    def api_projects():
        return jsonify({"api_version": API_VERSION, "warnings": [],
                        "data": {"projects": [card_of(p) for p in root.projects()], "single": root.is_single}})

    @app.route("/api/projects/lookup", methods=["POST"], provide_automatic_options=False)
    @security.write_guard
    def lookup_competition():
        """Find a competition by name or link (ticket 34); the root controller asks the orchestrator, never Kaggle itself."""
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("query"), str):
            raise ValidationError("query", "is required: the name of the competition or its Kaggle link")
        try:
            found = root_controller.find_competition(body["query"])
        except ValueError as exc:
            raise ValidationError("query", str(exc)) from None
        return jsonify({"api_version": API_VERSION, "warnings": [], "data": found})

    @app.route("/api/projects", methods=["POST"], provide_automatic_options=False)
    @security.write_guard
    def create_project():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ValidationError("name", "is required: the name of the new project")
        slug = body.get("competition")
        if slug is not None:  # ticket 34: a competition the lookup found; the title only names the folder
            if not isinstance(slug, str) or not projects.COMPETITION_SLUG.fullmatch(slug):
                raise ValidationError("competition", "must be the address of a competition (letters, digits, - and _)")
            title = body.get("title")
            if title is not None and (not isinstance(title, str) or len(title) > 300):
                raise ValidationError("title", "must be a short text")
            name = ProjectsRoot.folder_name(title, slug)
        elif isinstance(body.get("name"), str):
            name = body["name"]
        else:
            raise ValidationError("name", "is required: the name of the new project")
        try:
            project = root.create(name, competition=slug)
        except FileExistsError:
            return _error(409, "Cannot do that now", "A project with this name (or the same address) already exists.")
        except ValueError as exc:
            raise ValidationError("name", str(exc)) from None
        audit.record(project.folder, "project.create", None,
                     {"name": project.name, **({"competition": slug} if slug else {})})
        return jsonify({"api_version": API_VERSION, "warnings": [],
                        "data": {"name": project.name, "slug": project.slug,
                                 "url": prefix(project) + ("/" if slug else "/settings")}})

    # -- global pages: every project, read only ---------------------------------------------------------

    def chosen():
        slug = request.args.get("project") or ""
        return [p for p in root.projects() if not slug or p.slug == slug], slug

    @get("/suggestions")
    def suggestions_page():
        rows = []
        for project in chosen()[0]:
            registry, src = open_source(project)
            try:
                for i in data.suggestions(src):
                    rows.append({**i, "project": project.name, "url": f"{prefix(project)}/cycles/{quote(i['origin_cycle'])}",
                                 "spawned": [{"id": c, "url": f"{prefix(project)}/cycles/{quote(c)}"}
                                             for c in i["spawned_cycles"]]})
            finally:
                registry.close()
        return render_template("suggestions.html", items=rows, side_current="suggestions",
                               project_filter=request.args.get("project"))

    @get("/learnings")
    def learnings_page():
        q = request.args.get("q") or ""
        found, items = None, []
        selected, slug = chosen()
        for project in selected:
            registry, src = open_source(project)
            try:
                for i in history_data.learnings(src, q, 0, 200)["items"]:
                    items.append({**i, "project": project.name})
            finally:
                registry.close()
        found = {"total": len(items), "items": items}
        note_project = selected[0] if slug and selected else None
        info = data.read_project_file(note_project.folder) if note_project else None
        return render_template(
            "learnings.html", found=found, q=q, side_current="learnings", projects=[p.name for p in selected],
            project_filter=slug, competition=(info or {}).get("competition"),
            notes_url=prefix(note_project) + "/api/notes" if note_project else None,
            tags_url=prefix(note_project) + "/api/tags" if note_project else None)

    @get("/audit")
    def audit_page():
        rows = []
        for project in chosen()[0]:
            for e in audit.timeline(project.folder):
                rows.append({**e, "project": project.name})
        rows.sort(key=lambda r: r.get("at") or "")
        return render_template("audit.html", entries=rows[-500:], side_current="audit", global_view=True)

    @get("/environment")
    def environment_page():
        return render_template("environment.html", side_current="environment", global_view=True,
                               env_cards_url=url_for("environment_cards"))

    root_controller = lookup_controller or RunController(root.lock_folder)
    env = environment or Environment(root_controller, root.lock_folder)

    @get("/api/root/environment")
    def environment_cards():
        return jsonify({"api_version": API_VERSION, "warnings": [],
                        "data": env.cards(force=request.args.get("refresh") == "1")})

    @get("/p/<path:rest>")
    def unknown_project(rest):
        return _error(404, "Not found", "There is no such project.")

    def _error(status, title, message):
        if request.path.startswith("/api/"):
            return jsonify({"api_version": API_VERSION, "error": {"status": status, "title": title,
                                                                    "message": message}}), status
        return render_template("error.html", status=status, title=title, message=message,
                               back_url=url_for("home")), status

    @app.errorhandler(ValidationError)
    def _invalid(exc):
        return _error(400, "Invalid request", str(exc))

    @app.errorhandler(HTTPException)
    def _http(exc):
        if exc.code == 404:
            if request.path.startswith("/api/"):
                return _error(404, "Not found",
                              "several projects exist: use /p/<project>/api/..." if not root.is_single
                              else "There is no such endpoint.")
            if not root.is_single and request.path != "/":
                return render_template("choose_project.html", cards=[card_of(p) for p in root.projects()],
                                       side_current="projects"), 404
            return _error(404, "Not found", "There is no such page.")
        messages = {403: "This request is not allowed.", 405: "This address does not accept that method."}
        return _error(exc.code, exc.name, exc.description if exc.code == 403 else messages.get(exc.code, exc.name))

    return Dispatcher(app, subs)
