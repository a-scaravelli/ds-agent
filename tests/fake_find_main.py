"""``find-competition`` of the orchestrator over a FAKE Kaggle client (no network, no token, no real Kaggle).

Started only by the run controller of the tests, through the injected ``orchestrator_argv``
``(sys.executable, <this file>, "--scenario", <json file>)``. It removes ``--scenario FILE`` from the arguments and calls
``kaggle_agent.orchestrator.__main__.main(argv, deps=<fakes>)``: the real code path of the subcommand. The production
code has no switch that selects fakes.

Scenario keys: ``competitions`` (list of ``{slug, title}``), ``mode`` (``"ok"``, ``"no_client"``: no token, so no
client can be built, ``"broken"``: the client raises a Kaggle error on every search), ``argv_file`` (the file that
receives the argument list, to show what the process was given).
"""

import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from orchestrator_helpers import competition  # noqa: E402

from kaggle_agent.kaggle import FakeKaggleClient, KaggleError  # noqa: E402
from kaggle_agent.orchestrator.__main__ import main  # noqa: E402


class Broken(FakeKaggleClient):
    def search_competitions(self, query, limit=5):
        raise KaggleError("Kaggle request failed (competitions_list: HTTP 500)")


class NoToken:
    @property
    def kaggle(self):
        raise KaggleError("no Kaggle token found")


class Deps:
    def __init__(self, kaggle) -> None:
        self.kaggle = kaggle


def run() -> int:
    argv = sys.argv[1:]
    scenario = {}
    if "--scenario" in argv:
        at = argv.index("--scenario")
        scenario = json.loads(Path(argv[at + 1]).read_text(encoding="utf-8"))
        del argv[at:at + 2]
    if scenario.get("argv_file"):
        Path(scenario["argv_file"]).write_text(json.dumps(argv), encoding="utf-8")
    mode = scenario.get("mode", "ok")
    comps = {}
    for item in scenario.get("competitions", []):
        comps[item["slug"]] = dataclasses.replace(competition(), title=item["title"])
    if mode == "no_client":
        deps = NoToken()
    else:
        deps = Deps((Broken if mode == "broken" else FakeKaggleClient)(comps))
    return main(argv, deps=deps)


if __name__ == "__main__":
    sys.exit(run())
