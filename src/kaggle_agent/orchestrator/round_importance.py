"""The feature importance of the winner of every round (ticket 34), computed without the lead pressing anything.

``RoundImportanceRegistry`` is a delegating wrapper of the registry, like ``EventingRegistry``. It is placed right
after ``OverridingRegistry`` in ``build_context``, so the engine, the roles, the writer and the lead input all see
it. THREE transitions end a round and all of them reach ``set_cycle_state`` while the stored state is still
ITERATING: ITERATING -> ITERATING (no pause for guidance is due; the coordinator's direction for the next round was
already written, so the step runs after it), ITERATING -> AWAITING_GUIDANCE and ITERATING -> REPORTING. The step runs
BEFORE the state is delegated, and only when the stored state is ITERATING (a resume from AWAITING_GUIDANCE is not a
round end).

The step looks at the latest non-setup round that has candidates (an opened, still empty next round is ignored). It does
nothing unless that round is complete (every candidate closed, the reviewer's report written, at least one candidate
succeeded): a round cut short by consecutive failures gets no file. The winner is the best succeeded candidate by the
validation mean, direction aware. The weights come from the existing ``importance.compute_importance`` (the same code
path as the manual button, the same ``analytics/importance/<bundle>.json``), limited to 30 seconds, 20 columns, 2
repeats and 2 validation partitions. A bundle that already has its file is skipped, so a resume or a repeated call
computes nothing twice. Any ``Exception`` is caught: the step records a ``not_available`` file and the round goes on
(``BaseException``, so ``PauseRequested`` and the stop signal, pass). The step reads the registry only and writes
nothing to it; it never reads the holdout. A pause that arrived during the step is honoured right after it.
"""

import json
import sys

from kaggle_agent.loop import ids
from kaggle_agent.loop.states import AWAITING_GUIDANCE, ITERATING, REPORTING

from . import importance
from .analytics_record import AnalyticsWriter, write_content

PARTITION = "validation"
ROUND_IMPORTANCE_SECONDS = 30.0
ROUND_MAX_FEATURES = 20
ROUND_REPEATS = 2
ROUND_MAX_PARTITIONS = 2
ROUND_END_STATES = (ITERATING, AWAITING_GUIDANCE, REPORTING)


class RoundImportanceRegistry:
    """Delegates everything; computes the winner's importance at the end of every round."""

    def __init__(self, inner, config, cycle_id: str, sandbox, maximize: bool) -> None:
        self._inner = inner
        self._config = config
        self._cycle_id = cycle_id
        self._sandbox = sandbox
        self._maximize = maximize

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def set_cycle_state(self, cycle_id: str, state: str) -> None:
        if cycle_id == self._cycle_id and state in ROUND_END_STATES and self._round_just_ended():
            try:
                self._round_step()
            except Exception as error:  # never fail the round
                print(f"round importance: {type(error).__name__}: {error}", file=sys.stderr)
            check = getattr(self._inner, "check_pause", None)  # only a supervised run has it
            if check is not None:
                check()
        self._inner.set_cycle_state(cycle_id, state)

    def _round_just_ended(self) -> bool:
        try:
            return self._inner.get_cycle(self._cycle_id).state == ITERATING
        except Exception:
            return False

    # -- the step ----------------------------------------------------------------

    def winner_of_last_round(self) -> str | None:
        """The best succeeded candidate of the latest complete round that has candidates, or None."""
        inner, cycle_id = self._inner, self._cycle_id
        setup = ids.setup_round_id(cycle_id)
        rounds = [r for r in inner.list_rounds_with_candidates(cycle_id) if r.round.id != setup and r.candidates]
        if not rounds:
            return None
        last = rounds[-1]
        if any(c.outcome is None for c in last.candidates):
            return None
        if last.round.id not in {r.round_id for r in inner.list_reviewer_reports(cycle_id)}:
            return None  # cut short: no report, no comparison
        done = {c.attempt_id for c in last.candidates if c.outcome == "succeeded"}
        points = [p for p in inner.metric_series(cycle_id, PARTITION) if p.attempt_id in done]
        if not points:
            return None
        best = min(points, key=lambda p: (-p.mean if self._maximize else p.mean, p.iteration))
        return best.attempt_id

    def _round_step(self) -> None:
        attempt_id = self.winner_of_last_round()
        if attempt_id is None:
            return
        try:
            bundle_id = importance._bundle_of(self._inner, attempt_id)
        except Exception:
            return
        folder = AnalyticsWriter(self._config.paths.folder).folder
        if (folder / "importance" / f"{bundle_id}.json").exists():
            return
        try:
            importance.compute_importance(
                self._config, attempt_id, None, self._sandbox, max_seconds=ROUND_IMPORTANCE_SECONDS,
                max_features=ROUND_MAX_FEATURES, repeats=ROUND_REPEATS, max_partitions=ROUND_MAX_PARTITIONS)
        except Exception as error:
            reason = " ".join(f"{type(error).__name__}: {error}".split())[:300]
            marker = {"v": 1, "bundle_id": bundle_id, "attempt": attempt_id, "status": "not_available",
                      "reason": reason, "features": []}
            write_content(folder, f"importance/{bundle_id}.json",
                          json.dumps(marker, sort_keys=True, ensure_ascii=False).encode("utf-8"))
