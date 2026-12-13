"""Start command: ``python -m kaggle_agent.web [--db PATH] [--project DIR] [--config FILE] [--host H] [--port P]``.

Opens the registry read-only (``--db`` defaults to ``<project>/registry.db``; a missing registry is the
setup mode of a project that is not started yet) and serves the cockpit. It builds the ``RunController``
with its default commands: there is no option for the commands it spawns. This is the only module of the web package
that imports the SQLite registry.

Decision reversal of ticket 24: that ticket made the server single-threaded (``threaded=False``)
because the registry held one SQLite connection, which may only be used in the thread that created
it. The cockpit needs concurrent requests (live updates of ticket 2 use server-sent events), so the
server is threaded now and every request opens its own read-only connection and closes it at the
end (``create_app`` takes a factory). The orchestrator opens the file for writing and turns on WAL
(see ``SqliteRegistry``), so a reader never blocks the writer. A read-only reader of a WAL file
needs a writable folder for the ``-shm`` file.

The page is local only: it binds to 127.0.0.1 by default and rejects requests whose Host header is
not localhost or 127.0.0.1. ``--project`` names the project folder, only to read ``project.json``
(metric direction and protocol); the web never reads a bundle folder, so there is no
``--workspace`` option.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

from kaggle_agent.registry import RegistryError
from kaggle_agent.registry.sqlite import SqliteRegistry

from kaggle_agent.registry import NotFoundError

from .projects import ProjectsRoot
from .root_app import create_root_app

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
LOOPBACK = ("127.0.0.1", "localhost")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kaggle_agent.web",
        description="Read-only cockpit over the experiment registry (local only).",
    )
    parser.add_argument("--db", help="path of the SQLite registry file (default: <project>/registry.db)")
    parser.add_argument(
        "--project",
        help="project folder, only to read project.json (default: the folder of the registry)",
    )
    parser.add_argument("--config", help="the configuration file (default: <project>/config.toml)")
    parser.add_argument(
        "--projects-root",
        help="a folder that holds several project folders (each with its own config.toml, registry.db and cockpit/); "
             "cannot be combined with --project, --db or --config",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="address to bind (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port (default 8000)")
    return parser


class NoRegistry:
    """Stands in for the registry while the project has none yet (setup mode): no cycles, nothing to find."""

    def list_cycles(self):
        return []

    def list_suggestions(self):
        return []

    def close(self) -> None:
        pass

    def __getattr__(self, name):
        def missing(*args, **kwargs):
            raise NotFoundError("there is no registry yet: the project has not been started")
        return missing


class BindError(Exception):
    """The server could not listen on the requested address (werkzeug exits instead of raising)."""


def make_web_server(app, host: str, port: int, threaded: bool = True):
    """A werkzeug server for ``app``; port 0 picks a free port (read ``server_port``).

    Threaded by default: every request runs in its own thread with its own registry connection. The
    request threads are daemons, and ``shutdown`` / ``server_close`` first set the app's shutdown event so
    that held server-sent streams end at once instead of blocking the stop.
    """
    from werkzeug.serving import make_server

    try:
        server = make_server(host, port, app, threaded=threaded)
    except SystemExit:  # werkzeug prints the OS error and exits when the bind fails
        raise BindError(f"cannot listen on {host}:{port}") from None
    event = app.config.get("SHUTDOWN")
    if event is not None:
        real_shutdown, real_close = server.shutdown, server.server_close

        def shutdown():
            event.set()
            real_shutdown()

        def server_close():
            event.set()
            real_close()

        server.shutdown, server.server_close = shutdown, server_close
    return server


def journal_mode_of(db_path) -> str | None:
    """The journal mode stored in the registry file (``wal`` once the orchestrator opened it)."""
    try:
        uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True)
        try:
            return str(db.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        finally:
            db.close()
    except sqlite3.Error:
        return None


def registry_factory(db_path):
    """A read-only registry of ``db_path`` (opened for ONE request), or the stand-in of a project not started yet."""
    db_path = Path(db_path)
    return SqliteRegistry(db_path, read_only=True) if db_path.exists() else NoRegistry()


def main(argv: list[str] | None = None, run=None, controller_factory=None) -> int:
    """Parse ``argv``, check the registries open read-only and start the app.

    ``--projects-root DIR`` serves every project folder of DIR; otherwise ``--project``, ``--db`` and ``--config``
    keep their meaning for ONE project (the current folder when none is given), always mounted whatever its name.
    ``run(app, host, port, debug)`` replaces the real server in tests. Returns 2 with a message on stderr when the
    options conflict or a registry cannot be opened.
    """
    args = _parser().parse_args(argv)
    if args.projects_root:
        for option, value in (("--project", args.project), ("--db", args.db), ("--config", args.config)):
            if value:
                print(f"error: --projects-root cannot be combined with {option}: in a projects root every project "
                      "has its own registry.db and config.toml (use --project for one project).", file=sys.stderr)
                return 2
        root = ProjectsRoot(root=Path(args.projects_root))
        if not root.root.is_dir():
            print(f"error: {args.projects_root} is not a folder", file=sys.stderr)
            return 2
        checks = [p.db_path for p in root.projects()]
    else:
        project = Path(args.project) if args.project else (
            Path(args.db).resolve().parent if args.db else Path.cwd())
        db_path = Path(args.db) if args.db else project / "registry.db"
        root = ProjectsRoot(single=project, db=db_path if args.db else None, config=args.config)
        checks = [db_path]
    for db_path in checks:
        if not db_path.exists():
            continue  # no project yet: the pages show the setup; the run creates the registry
        try:
            SqliteRegistry(db_path, read_only=True).close()  # the same check a request makes
        except RegistryError as exc:
            print(
                f"error: {exc}\nThe registry file must exist and have been created by this version "
                "(open it once in write mode to migrate an older file).",
                file=sys.stderr,
            )
            return 2
    if args.host not in LOOPBACK:
        print(
            f"warning: {args.host} is not a loopback address; the page has no login. "
            "Only localhost and 127.0.0.1 Host headers are accepted anyway.",
            file=sys.stderr,
        )
    app = create_root_app(root, registry_factory, journal_mode_of=journal_mode_of,
                          controller_factory=controller_factory)
    if run is None:
        def run(app, host, port, debug):
            server = make_web_server(app, host, port, threaded=True)
            print(f"Serving on http://{host}:{server.server_port}/ (Ctrl-C to stop)")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
    try:
        run(app, args.host, args.port, False)
    except BindError:
        print(
            f"error: port {args.port} on {args.host} is already in use or not available; "
            "choose another with --port (for example --port 8001)",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
