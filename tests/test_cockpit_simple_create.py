"""Ticket 34: a project is created from the NAME of the competition or a Kaggle link (cases 26, 27, 28).

The lookup runs the real ``find-competition`` subcommand in a child process over a fake Kaggle client
(``tests/fake_find_main.py``, through the ``orchestrator_argv`` seam); no network, no token.
"""

import io
import json
import re
import sys
from pathlib import Path

import pytest
from cockpit_v2_helpers import Root

from kaggle_agent.orchestrator import find_competition
from kaggle_agent.orchestrator.__main__ import main as orchestrator_main
from kaggle_agent.orchestrator.config import load_config
from kaggle_agent.web import controller as controller_module
from kaggle_agent.web.controller import LOOKUP_COMMANDS, RunController
from kaggle_agent.web.projects import ProjectsRoot

FAKE = Path(__file__).resolve().parent / "fake_find_main.py"
WEB = Path(__file__).resolve().parent.parent / "src" / "kaggle_agent" / "web"
TITANIC = {"slug": "titanic", "title": "Titanic - Machine Learning from Disaster"}
NAME = TITANIC["title"]


class Spy(RunController):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.argvs = []

    def _spawn(self, argv, stdout=None, new_session=False):
        self.argvs.append(tuple(argv))
        return super()._spawn(argv, stdout, new_session)


def world(tmp_path, competitions=(TITANIC,), mode="ok"):
    folder = Path(tmp_path).resolve() / "root"
    folder.mkdir()
    scenario = Path(tmp_path).resolve() / "scenario.json"
    scenario.write_text(json.dumps({"competitions": list(competitions), "mode": mode,
                                    "argv_file": str(Path(tmp_path).resolve() / "argv.json")}), encoding="utf-8")
    root = ProjectsRoot(root=folder)
    spy = Spy(root.lock_folder, orchestrator_argv=(sys.executable, str(FAKE), "--scenario", str(scenario)))
    return Root(root, lookup_controller=spy), spy, folder


def lookup(r, query):
    response = r.post("/api/projects/lookup", {"query": query})
    assert response.status_code == 200, response.get_data(as_text=True)
    return response.get_json()["data"]


# 26
def test_a_competition_found_by_name_is_confirmed_and_creates_a_project_with_the_standard_setup(tmp_path):
    r, spy, folder = world(tmp_path)
    found = lookup(r, NAME)
    assert found["status"] == "found" and found["matches"] == [TITANIC]
    assert spy.argvs == [(sys.executable, str(FAKE), "--scenario", str(tmp_path / "scenario.json"),
                          "find-competition", "--query=" + NAME)]
    assert "--config" not in spy.argvs[0] and "--out" not in spy.argvs[0]
    assert "find-competition" in LOOKUP_COMMANDS and "find-competition" not in controller_module.JOB_COMMANDS
    created = r.post("/api/projects", {"competition": "titanic", "title": NAME})
    assert created.status_code == 200
    url = created.get_json()["data"]["url"]
    project = folder / "Titanic - Machine Learning from Disaster"
    assert url.endswith("/") and not url.endswith("/settings") and r.get(url).status_code == 200
    config = load_config(str(project / "config.toml"))
    assert config.competition.slug == "titanic"
    assert config.limits.rounds == load_config(_standard(tmp_path)).limits.rounds  # the standard limits
    assert "token" not in (project / "config.toml").read_text(encoding="utf-8").lower()
    audit = [json.loads(x) for x in (project / "cockpit" / "audit.jsonl").read_text().splitlines()]
    assert len(audit) == 1 and audit[0]["what"] == "project.create"
    assert r.post("/api/projects", {"competition": "titanic", "title": NAME}).status_code == 409
    assert r.post("/api/projects", {"competition": "bad slug!", "title": "x"}).status_code == 400


def _standard(tmp_path):
    path = Path(tmp_path) / "standard.toml"
    path.write_text('[project]\nfolder = "."\n\n[competition]\nslug = "titanic"\n', encoding="utf-8")
    return str(path)


def test_the_home_page_asks_for_a_name_or_a_link_and_never_for_a_secret(tmp_path):
    r, _, _ = world(tmp_path)
    html = r.text("/")
    assert "Competition name or Kaggle link" in html and 'id="new-project-form"' in html
    form = html[html.index('id="new-project-form"'):].split("</form>", 1)[0]
    assert not re.search(r'type="password"|name="(token|key|secret|password)"', form, re.I)
    assert "slug" not in form.lower().replace("lookup", "")


# 27
@pytest.mark.parametrize("link", ["https://www.kaggle.com/c/titanic", "https://kaggle.com/competitions/titanic/data",
                                  "https://www.kaggle.com/competitions/titanic/overview?x=1"])
def test_a_kaggle_link_gives_the_slug(tmp_path, link):
    r, spy, _ = world(tmp_path)
    found = lookup(r, link)
    assert found["status"] == "found" and found["matches"][0]["slug"] == "titanic"
    assert spy.argvs[0][-1] == "--query=" + link


def test_a_link_on_another_host_is_refused_in_plain_words(tmp_path):
    r, _, _ = world(tmp_path)
    for link in ("https://evil.example/c/titanic", "https://kaggle.com.evil.example/c/titanic",
                 "https://www.kaggle.com/datasets/titanic"):
        found = lookup(r, link)
        assert found["status"] == "invalid" and "kaggle.com" in found["error"] and found["matches"] == []


def test_with_no_token_the_slug_of_a_link_is_still_offered(tmp_path):
    r, _, _ = world(tmp_path, mode="no_client")
    found = lookup(r, "https://www.kaggle.com/c/titanic")
    assert found["status"] == "unavailable" and found["matches"][0]["slug"] == "titanic"
    assert "could not be asked" in found["message"]
    by_name = lookup(r, NAME)
    assert by_name["status"] == "unavailable" and by_name["matches"] == [] and "link" in by_name["message"]


# 28
def test_not_found_ambiguous_and_unavailable_say_so_and_create_nothing(tmp_path):
    two = ({"slug": "titanic-a", "title": NAME}, {"slug": "spaceship-titanic", "title": "Spaceship Titanic"})
    r, _, folder = world(tmp_path, competitions=two)
    assert lookup(r, "no such thing at all") == {"status": "not_found", "matches": []}
    ambiguous = lookup(r, "titanic")
    assert ambiguous["status"] == "ambiguous" and {m["slug"] for m in ambiguous["matches"]} == {"titanic-a", "spaceship-titanic"}
    assert sorted(p.name for p in folder.iterdir() if p.is_dir()) == []
    broken, _, _ = world(tmp_path / "b", mode="broken") if (tmp_path / "b").mkdir() is None else None
    answer = lookup(broken, NAME)
    assert answer["status"] == "unavailable" and answer["matches"] == [] and "HTTP 500" not in json.dumps(answer)


def test_the_page_script_has_plain_words_for_every_answer():
    js = (WEB / "static" / "js" / "cockpit.js").read_text(encoding="utf-8")
    assert "Found: " in js and "I could not find a competition called" in js and "paste its link" in js


def test_both_endpoints_reject_a_missing_token_or_a_bad_origin(tmp_path):
    r, spy, folder = world(tmp_path)
    for path, body in (("/api/projects/lookup", {"query": NAME}), ("/api/projects", {"competition": "titanic", "title": "T"})):
        for kwargs in ({"token": False}, {"token": "wrong"}, {"origin": False}, {"origin": "http://evil.test"}):
            assert r.post(path, body, **kwargs).status_code == 403, (path, kwargs)
    assert spy.argvs == [] and not any(folder.iterdir())


def test_the_controller_refuses_a_bad_text_before_any_spawn(tmp_path):
    r, spy, _ = world(tmp_path)
    for bad in ("", "   ", "a\nb", "a\0b", "x" * (controller_module.QUERY_MAX + 1), 5):
        assert r.post("/api/projects/lookup", {"query": bad}).status_code == 400, repr(bad)
    assert r.post("/api/projects/lookup", {}).status_code == 400
    assert spy.argvs == []
    with pytest.raises(ValueError):
        spy.start_job("find-competition", {})


def test_the_query_reaches_argv_as_one_element_and_both_limits_are_equal(tmp_path):
    r, spy, _ = world(tmp_path)
    tricky = "x --config /etc/passwd; $(rm -rf /) --out y"
    lookup(r, tricky)
    assert spy.argvs[0][-2:] == ("find-competition", "--query=" + tricky)
    assert controller_module.QUERY_MAX == find_competition.QUERY_MAX == 200


@pytest.mark.parametrize("query", ["x" * 201, "a\0b", "a\nb", ""])
def test_the_subcommand_checks_the_query_itself_and_never_builds_a_client(query, monkeypatch, capsys):
    class Boom:
        @property
        def kaggle(self):
            raise AssertionError("the client must not be created")

    code = orchestrator_main(["find-competition", "--query=" + query], deps=Boom())
    out = json.loads(capsys.readouterr().out)
    assert code == 2 and out["status"] == "invalid" and out["error"] and out["matches"] == []
