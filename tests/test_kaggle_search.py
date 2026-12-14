"""The competition search of the Kaggle client (ticket 34, case 34): additive, deterministic and sanitized.

The stub of the library is the ``StubApi`` of ``kaggle_helpers`` injected through ``api_class``; this file never
imports the library or a network module.
"""

from types import SimpleNamespace

import pytest
from kaggle_helpers import SECRET, HttpError, StubApi, make_competition

from kaggle_agent.kaggle import (
    Credentials,
    FakeKaggleClient,
    KaggleClient,
    KaggleError,
)
from kaggle_agent.kaggle.models import CompetitionHit
from kaggle_agent.kaggle.real import RealKaggleClient


def fake():
    return FakeKaggleClient({
        "titanic": make_competition(title="Titanic - Machine Learning from Disaster"),
        "house-prices-advanced-regression-techniques": make_competition(title="House Prices"),
        "plain": make_competition(),
    })


class SearchApi(StubApi):
    def competitions_list(self, search=None, page_size=20, **kwargs):
        self._enter("competitions_list")
        self.search_args = (search, page_size)
        return SimpleNamespace(competitions=[
            SimpleNamespace(ref="https://www.kaggle.com/competitions/titanic", title="Titanic - Machine Learning from Disaster"),
            SimpleNamespace(ref="https://www.kaggle.com/competitions/titanic/", title="duplicate"),
            SimpleNamespace(ref="https://www.kaggle.com/c/spaceship-titanic", title=""),
        ])


def real_client(api_class=SearchApi):
    holder = {}

    def factory():
        holder["api"] = api_class()
        return holder["api"]

    return RealKaggleClient(Credentials("env", token=SECRET), api_class=factory), holder


def test_the_fake_client_matches_title_and_slug_deterministically():
    client = fake()
    assert client.search_competitions("titanic machine learning")[0].slug == "titanic"  # letters and digits only
    assert client.search_competitions("learning machine titanic") == ()  # the order of the words matters
    assert client.search_competitions("Titanic - Machine Learning") == (
        CompetitionHit("titanic", "Titanic - Machine Learning from Disaster"),)
    assert client.search_competitions("titanic") == client.search_competitions("TITANIC")
    assert client.search_competitions("house-prices")[0].slug == "house-prices-advanced-regression-techniques"
    assert client.search_competitions("plain") == (CompetitionHit("plain", "plain"),)  # the title defaults to the slug
    assert client.search_competitions("no such competition") == ()
    assert len(client.search_competitions("i", limit=2)) == 2


def test_the_real_client_reads_slug_and_title_and_drops_duplicates():
    client, holder = real_client()
    hits = client.search_competitions("titanic", limit=5)
    assert hits == (CompetitionHit("titanic", "Titanic - Machine Learning from Disaster"),
                    CompetitionHit("spaceship-titanic", "spaceship-titanic"))
    assert holder["api"].search_args[0] == "titanic" and holder["api"].calls == ["competitions_list"]
    assert len(client.search_competitions("titanic", limit=1)) == 1


@pytest.mark.parametrize("status", [401, 403, 500, None])
def test_a_failing_library_gives_a_sanitized_error_without_token_or_raw_message(status):
    class Broken(SearchApi):
        def competitions_list(self, **kwargs):
            raise HttpError(status, f"raw message with {SECRET}") if status else RuntimeError(f"raw {SECRET}")

    client, _ = real_client(Broken)
    with pytest.raises(KaggleError) as info:
        client.search_competitions("titanic")
    assert SECRET not in str(info.value) and "raw" not in str(info.value)


def test_a_client_without_the_method_raises_not_supported():
    class Minimal(KaggleClient):
        download = get_competition_info = list_files = get_submission = None
        _send = _poll = remaining_submissions = submit = None

    assert "search_competitions" not in Minimal.__abstractmethods__
    with pytest.raises(KaggleError, match="not supported"):
        KaggleClient.search_competitions(object(), "titanic")


def test_the_new_search_adds_lines_only():
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    text = subprocess.run(["git", "diff", "--numstat", "6d07230", "--", "src/kaggle_agent/kaggle"], cwd=root,
                          capture_output=True, text=True, check=True).stdout
    assert text.strip() and all(line.split("\t")[1] == "0" for line in text.splitlines())
