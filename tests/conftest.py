"""Ticket 34: the weights of the round winner are an engine step that runs at the end of every round.

The older suites test the rest of the engine (sandbox call counts, the analytics files, the registry) and must not see
the extra step, so it is switched off for them; a test module opts in with ``ROUND_IMPORTANCE_ON = True`` (the new
engine tests do, and compare both). The wrapper class of ``build`` is replaced by a function that returns the registry
unchanged (what ``build_context(..., round_importance=False)`` does) unless the module of the running test opted in.
The flag is set before the fixtures of a test are built, because several worlds are module scoped.
"""

import pytest

from kaggle_agent.orchestrator import build

_REAL = build.RoundImportanceRegistry
_STATE = {"on": False}


def _maybe(inner, *args, **kwargs):
    return _REAL(inner, *args, **kwargs) if _STATE["on"] else inner


@pytest.fixture(scope="session", autouse=True)
def _round_importance_switch():
    build.RoundImportanceRegistry = _maybe
    yield
    build.RoundImportanceRegistry = _REAL


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _STATE["on"] = bool(getattr(item.module, "ROUND_IMPORTANCE_ON", False))
