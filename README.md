# kaggle-agent

An agent that does the iterative work of a data scientist on tabular Kaggle competitions, from downloading the data to the submission. The design (not yet implemented) has three levels with the same five role agents (coordinator, data, feature engineering, modeling, reviewer); level 1 is built first. The lead approves a short initial plan; then the agent works autonomously in rounds of several candidates (validation/test holdout split, baseline, rounds with early stop; provisional defaults: 5 rounds of 3 candidates) and the lead gives guidance after each round and steps in at the end of the cycle: accept the report or give suggestions, which start a new cycle from the existing state. The code of tickets 1 to 5 now has the types, tables and arguments that the three-level design needs (rounds, goal criteria, guidance, reports, bundles, role traces); the sandbox, the bundle runner, the role agents, the round pipeline and the web interface are tickets 6 onward and are not built. The model that reasons is headless Claude Code with the subscription (no paid API); it runs on a Mac without GPU.

Convention: the entire repository is in English (code, documentation, comments, tests, commit and PR messages).

## Current status

Design plus the first pieces of code: the design document is in [docs/design.md](docs/design.md), the `proposals` subpackage of `kaggle_agent` holds the data model of plan, attempt and suggestion (ticket 1 of section 15 of the design) the `registry` subpackage holds the attempt registry with traceability (ticket 2), the `evaluation` subpackage the frozen evaluation engine (ticket 3) the `kaggle` subpackage the Kaggle client with its fake (ticket 4) and the `llm` subpackage the headless Claude adapter with its fake (ticket 5); the `sandbox` subpackage holds the light sandbox (ticket 6, level 1); the `web` subpackage holds the read-only web interface (step 10 of the design); the `agents` subpackage holds the five role agents as typed prompts (step 8 of the design); the `bundle` subpackage holds the bundle contract and runner (step 7 of the design); the `loop`, `budget` and `review` subpackages hold the round pipeline and guidance (step 9 of the design, level 1); the `pipeline` subpackage holds the holdout evaluation, the persisted bundle, the final report, the suggestions and the end-to-end flow (step 11, level 1). the `writer` subpackage holds the Claude-driven bundle writer (step 12, part 1, level 1). the `orchestrator` subpackage holds the command line, the lead input file and the real submission (step 12, part 2, level 1: done); see "Running a competition". A real run needs Kaggle and Claude credentials and has so far been exercised only with fakes.

## Stack

Python 3.12, pandas, scikit-learn, LightGBM and local MLflow are a starting point, not a constraint: libraries are chosen ticket by ticket, with the criteria of section 1 of the design. The runtime dependencies are pinned with `==` in `pyproject.toml`: pandas, numpy and scikit-learn (only `evaluation` imports them) and the official `kaggle` package (only `kaggle/real.py` imports it). The data model, the registry, the rest of the Kaggle client and the Claude adapter use only the standard library (the adapter spawns the `claude` CLI, which is not a Python dependency). Flask is pinned too and only `web` imports it. `six` is pinned as well, only because `kaggle==2.2.4` imports it without declaring it (first real run on Kaggle).

## Data model (`kaggle_agent.proposals`)

All classes are immutable dataclasses. Invalid data raises `ValidationError` (a `ValueError` with `field` and `reason`), so the loop can pass the reason for a rejection back to the model.

- `ShortPlan`: the short initial plan with five mandatory items: `metric`, `validation`, `feature_engineering` (list), `models` (list) and `baseline`. Empty or wrongly typed items are rejected, and so are plans longer than `MAX_PLAN_WORDS` (300 words over the five items).
- `Attempt`: a falsifiable hypothesis. Mandatory and non-empty: `id`, `phase`, `hypothesis`, `rationale`, `what_changed`, `measure`. Optional: `parent_id` (different from `id`), `evidence`, `exploratory`, `expected_effect`, `estimated_cost`, `risks`, `artifacts`. An attempt without `evidence` must have `exploratory=True`, otherwise it is rejected.
- `Suggestion`: `id`, `text`, `origin_cycle` and `spawned_cycles` (no duplicates, never containing `origin_cycle`).
- `GoalCriteria`: one or more `GoalCriterion` (`metric` name, finite `threshold`, `direction` `maximize` or `minimize`), with unique metrics and the order kept. It is the stop condition of the design; `proposals` does not know which metrics exist, `evaluation` checks that.
- `Guidance` (`id`, `round_id`, `text`, `created_at`), `Round` (`id`, `tasks` assigned by the coordinator, `candidates` as attempt ids without duplicates) and `ReviewerReport` (`id`, `round_id`, `text`, `created_at`). The report has no run ids: runs are reached through the round, its candidates and their executions.
- `ROLES` (`coordinator`, `data`, `feature_engineering`, `modeling`, `reviewer`) and `validate_role`.
- `Attempt` also takes an optional `bundle_id`; JSON written before it existed stays valid.

Each class has `to_dict`, `from_dict`, `to_json` and `from_json`. Rereading gives an identical object, the JSON is deterministic, and unknown keys or malformed JSON are rejected with `ValidationError`.

```python
from kaggle_agent.proposals import Attempt, ShortPlan, Suggestion, ValidationError

plan = ShortPlan(
    metric="official competition metric",
    validation="partitions that mimic the train/test separation",
    feature_engineering=["missing-value indicators"],
    models=["boosted trees"],
    baseline="simple model with default parameters",
)
assert ShortPlan.from_json(plan.to_json()) == plan

try:
    Attempt.from_dict({"id": "T-1", "phase": "iteration", "hypothesis": "h",
                       "rationale": "r", "measure": "m", "exploratory": True})
except ValidationError as error:
    print(error)  # what_changed: is required
```

```python
from kaggle_agent.proposals import GoalCriteria, Guidance, ReviewerReport, Round

goal = GoalCriteria.from_dict({"criteria": [
    {"metric": "accuracy", "threshold": 0.8, "direction": "maximize"},
    {"metric": "log_loss", "threshold": 0.4, "direction": "minimize"},
]})
round_ = Round(id="R1", tasks=("try a tree model",), candidates=("A1", "A2"))
report = ReviewerReport(id="P1", round_id="R1", text="A2 is better", created_at="2026-10-30T10:00:00+00:00")
guidance = Guidance(id="G1", round_id="R1", text="try target encoding", created_at="2026-10-30T11:00:00+00:00")
for item in (goal, round_, report, guidance):
    assert type(item).from_json(item.to_json()) == item  # identical after rereading
```

## Registry (`kaggle_agent.registry`)

The registry stores cycles, attempts, execution records and suggestions behind the replaceable `Registry` interface. `SqliteRegistry` is the implementation and the source of truth: standard library `sqlite3` only, no network. MLflow and JSONL were evaluated and not adopted (see section 7 of the design).

- The `Attempt` is the proposal; an `ExecutionRecord` is what happened when it ran, linked by `attempt_id`: configuration, `seed`, code/data/protocol hashes, metrics per partition (`PartitionMetric` with mean and dispersion), duration, resources, outcome, `failure_kind`, reason and artifacts. An attempt has one or more execution records, and its outcome is that of the last one.
- `failure_kind` (`code_error`, `hypothesis_falsified`, `timeout`, `below_threshold`) is required unless the outcome is `succeeded`, and absent otherwise.
- Code fixes are not attempts: `add_execution` accepts a rerun only after a `failed` / `code_error` execution, up to 1 + `Cycle.max_fix_retries` executions (3 fix retries by default). `close_attempt` refuses to close a `code_error` attempt before that cap, so at attempt level `code_error` means "still failing after the cap".
- `compute_fingerprint(config, code_hash, data_hash, protocol_hash)` is a deterministic SHA-256 of the normalized configuration and the three hashes. `add_attempt` raises `DuplicateAttemptError` (with `existing_attempt_id`) if any earlier attempt, of any cycle and outcome, has the same fingerprint.
- Queries: `list_attempts`, `get_attempt`, `metric_series`, `list_failures(failure_kind=None)`, `list_suggestions` and `cycles_of_suggestion`. Only closed attempts appear in outcome and failure queries.
- Projects and rounds: `Cycle.project_id` (nullable), `add_round` / `get_round` / `list_rounds_with_candidates` (`RoundDetail`) and `add_attempt(..., round_id=None)`. The candidates of a round are the attempts stored with its `round_id` (candidate id = attempt id). `metric_series_by_round(cycle_id, partition)` returns, per round, the metric points of its candidates (`RoundMetrics`); it does not pick the best, because the registry does not know the direction of the metric.
- Bundles: `BundleRecord` (`id`, `cycle_id`, `folder_hash`, `reference`, `schema`) with `add_bundle`, `get_bundle` and `list_bundles`; an attempt with a `bundle_id` needs the bundle to exist.
- Reports and guidance: `add_reviewer_report` / `list_reviewer_reports(cycle_id, round_id=None)` and `add_guidance(cycle_id, guidance)` / `list_guidance`. `add_guidance` also creates the `Suggestion` with the same id and text and the cycle as origin, in the same transaction; a rejected guidance writes neither.
- Role traces: `RoleTrace` (`cycle_id`, `role`, `round_id`, `candidate_id` or None, `input_type` and `input`, `output_type` and `output`, `outcome`, `llm_call_id`, `created_at`) with `add_role_trace` and `list_role_traces(cycle_id, role=None, round_id=None)`. They are append-only (there is no method to edit or delete them) and every reference must exist. `llm_call_id` is the row id that `add_llm_call` now returns. Input and output are typed JSON objects and the record has no field for a prompt, a raw response or a credential; keeping free text out of the dicts is a rule for the caller, which the tests cannot check.
- `LlmCallEntry.role` (nullable, validated against `ROLES`) and `list_llm_calls(cycle_id, role=None)`.
- Old SQLite files open as before: the new tables are created and the nullable columns `cycles.project_id`, `attempts.round_id` and `llm_calls.role` are added when missing, without `REFERENCES` (SQLite limits that for added columns), so the code checks those references.

```python
from kaggle_agent.proposals import Attempt, ShortPlan
from kaggle_agent.registry import (
    Cycle, ExecutionRecord, PartitionMetric, SqliteRegistry, compute_fingerprint,
)

plan = ShortPlan(metric="m", validation="v", feature_engineering=["f"], models=["x"], baseline="b")
registry = SqliteRegistry("registry.db")  # ':memory:' by default
registry.add_cycle(Cycle(id="C1", plan=plan, iterations=10, stagnation_k=3, state="ITERATING"))
attempt = Attempt(id="A1", phase="iteration", hypothesis="h", rationale="r",
                  what_changed="added feature f", measure="m", exploratory=True)
config = {"model": "boosted trees"}
registry.add_attempt("C1", attempt, compute_fingerprint(config, "code-hash", "data-hash", "protocol-hash"))
registry.add_execution(ExecutionRecord(
    id="A1-1", attempt_id="A1", config=config, seed=1, code_hash="code-hash",
    data_hash="data-hash", protocol_hash="protocol-hash",
    metrics=[PartitionMetric("validation", 0.8, 0.02)], duration_seconds=3.0, outcome="succeeded",
))
registry.close_attempt("A1", "the feature helps")
print(registry.metric_series("C1", "validation"))
```

## Evaluation engine

Runtime stack: pandas, numpy and scikit-learn, pinned with `==` in `pyproject.toml` (choice and rejected alternatives in section 5 of the design). Only `evaluation` imports them. xgboost, lightgbm and catboost are runtime dependencies too (also pinned with `==`), but only the bundles import them, inside the sandbox child; no module of `src/` does.

The agent proposes a `Protocol` next to the plan. Metric, direction, partition schemes, seed, repetitions, `threshold_k` and holdout share are all mandatory; metrics and schemes are chosen by name from the registries `METRICS` and `SCHEMES` (extend with `register_metric` and `register_scheme`). `EvaluationEngine.freeze()` stores the protocol hash (protocol plus SHA-256 of the `evaluation` sources) on the cycle; every evaluation and holdout read recomputes it and raises `ProtocolHashMismatchError` on a mismatch.

```python
engine = EvaluationEngine(registry, "C1", protocol)  # protocol built explicitly
engine.freeze()  # at approval
kwargs = dict(config=config, code_hash="c", data_hash="d")
base = engine.evaluate_validation(baseline_candidate, frame, attempt_id="A0", execution_id="A0-1", **kwargs)
new = engine.evaluate_validation(candidate, frame, attempt_id="A1", execution_id="A1-1", **kwargs)
comparison = engine.compare("A1", "A0", new.scores, base.scores, base.scores)
with engine.holdout_session(frame) as session:  # one session per cycle
    session.evaluate_holdout(candidate, "A1")
```

A candidate implements `fit_predict(x_train, y_train, x_valid, seed)` (the `Candidate` interface in `evaluation/candidate.py`; the engine assumes nothing else about the object). The bundle runner of ticket 7 will implement it as `fit(train)` followed by `predict(bundle_id, X)`, so the labels and the metric stay in the engine. The engine does not persist executions: `result.execution` goes to `Registry.add_execution` (the loop ticket does that).

**Goal criteria.** `Protocol` takes an optional `goal` (`GoalCriteria`): several metrics with a threshold and a direction, for example a minimum accuracy and a minimum balanced accuracy. Each metric must be registered in `METRICS` and have its natural direction. `evaluate_validation` scores every goal metric on the same validation predictions and adds a `goal/<metric>` partition metric (mean and dispersion) to the execution record; `EvaluationResult.goal_scores` and `EvaluationResult.goal` (a `GoalStatus`) carry the result. `evaluate_goal(goal, observed)` is a pure function: maximize needs value >= threshold, minimize value <= threshold, all criteria must be met, and a missing metric is an error. `EvaluationEngine.goal_values_from_execution` reads the values back. The goal is part of the protocol JSON and hash only when present, so a protocol without a goal is unchanged. No metric was added to `METRICS` (so there is still no precision or recall); a task that needs one adds it with a later ticket. **Limit:** because the goal metrics are computed on the same predictions as the main metric, they must have the same `input_kind` as the main metric (labels with labels, probabilities with probabilities); a goal that mixes them is refused. This limit is to be reviewed at ticket 12, with the first real competition. The goal is evaluated on validation, not on the holdout.

## Kaggle client (`kaggle_agent.kaggle`)

Access to Kaggle sits behind the `KaggleClient` interface. `FakeKaggleClient` is deterministic, in memory and offline, and is what every test uses. `kaggle/real.py` (`RealKaggleClient`) is a thin adapter on the official `kaggle` package, the only module that imports it, and it is never run by pytest. The choice against `kagglehub` and direct HTTP is in section 10 of the design.

- `download(competition, dest_dir=None)`: files into `data/<competition>/` by default (ignored by git), with the SHA-256 and size of each file and a combined `data_hash`.
- `get_competition_info(competition)`: description, rules page, evaluation page and data description as text, plus a read-only `pages` mapping with every page by name as Kaggle returns it (for example the FAQ). Pages are listed once and matched case-insensitively, with spaces, hyphens and underscores treated alike. If a required page (description, rules, evaluation) is missing it raises `KaggleError` naming the page and listing the available page names (never content); `data_description` is an empty string when there is no such page. Accepting the rules is a manual step on the competition website: there is no operation for it, and without it the client raises `RulesNotAcceptedError`.
- `get_submission_spec`, `daily_limit`, `get_submission` and `wait_for_score(competition, submission_id, timeout, poll_interval)`: score read until it is complete or has failed on the Kaggle side; `ScoreTimeoutError` after the timeout.
- `submit(competition, file, message)`: a template method of the base class. It always runs `validate_submission` (header and column order, row count, identifier column without gaps, duplicates or unknown ids, no empty prediction, all against the sample submission) and the daily limit check, and only then calls the `_send` hook of the implementation. `SubmissionFormatError` and `DailyLimitReachedError` are raised before anything is sent. The limit is per UTC day and comes from Kaggle in the real client; `DailyLimitGuard` (used by the fake) needs it as a required argument.
- `record_submission(registry, cycle_id, record)` and `record_score(registry, record)` in `kaggle/recording.py` store the submission and its public score in the registry as a `SubmissionEntry` (the score is accepted once). The client itself never writes to the registry, and the score never changes the evaluation protocol.

**Credentials.** Generate an API token on your Kaggle account page ("Generate New Token") and keep it outside the repo. `load_credentials()` looks in this order, first match wins:

1. `KAGGLE_API_TOKEN` environment variable;
2. `~/.kaggle/access_token` (permissions `600`);
3. legacy `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables (both);
4. legacy `~/.kaggle/kaggle.json` (permissions `600`).

**Sample submission file.** The real client picks it among the listed files, CSV only and case-insensitive: first names containing both `sample` and `submission` (`sample_submission.csv`), otherwise names containing `submission` (Titanic's `gender_submission.csv`). Among several it prefers the best `sample_submission` match, then the shortest name, then sorted order. Only that file is downloaded. If none qualifies, the error lists the file names seen.

An empty value counts as absent. A credentials file readable by group or others raises `InsecureCredentialsError` (`chmod 600` it). `access_token` and `kaggle.json` are in `.gitignore`. Only the Kaggle client reads credentials; they are never logged, never put in an error message, never stored in the registry and never passed to the model or the sandbox. The secret is handed to the library object directly and `os.environ` is not modified.

```python
from kaggle_agent.kaggle import FakeCompetition, FakeKaggleClient, record_score, record_submission

sample = "id,target\na,0\nb,0\n"
client = FakeKaggleClient({"demo": FakeCompetition(
    files={"train.csv": b"id,x,target\na,1,0\nb,2,1\n", "sample_submission.csv": sample.encode()},
    description="Predict the target.", rules="Rules text.", evaluation="Metric: AUC.",
    sample_submission=sample, daily_limit=2, score_script=(None, 0.8),
)})
print(client.download("demo", "/tmp/demo-data").data_hash)
print(client.daily_limit("demo"))  # limit 2, used 0, remaining 2
with open("/tmp/submission.csv", "w") as handle:
    handle.write("id,target\na,0.3\nb,0.9\n")
sent = client.submit("demo", "/tmp/submission.csv", "first try")  # validated, then sent
final = client.wait_for_score("demo", sent.submission_id, timeout=60, poll_interval=5)
print(final.status, final.public_score)  # complete 0.8
# with a registry and a cycle: record_submission(registry, "C1", sent); record_score(registry, final)
```

### Manual smoke test against real Kaggle

This is not run by pytest and needs your account and network: the automated tests never contact Kaggle. It is the only real check of the adapter.

The first run of this smoke test found a bug that the stub-based tests could not catch: `AttributeError: module 'kaggle' has no attribute '__version__'` after the HTTP response (reproduced with `kaggle==2.2.4`). The fix and its regression test are in `kaggle/real.py` and `tests/test_kaggle_real.py`.

The second run found a second bug, again invisible to the stub tests: `get_competition_info('titanic')` returned an empty `description` and `evaluation`. Kaggle's page names are not consistently lowercase (`'rules'`, `'Description'`, `'Evaluation'`, `'data-description'`, `'Frequently Asked Questions'`) and the adapter asked for exact lowercase names. The fix lists the pages once per call and matches names case-insensitively with normalized separators; `data_description` and `pages` were added. The regression tests use a stub with exactly those page names. Rerun the check below to confirm all four fields are filled.

1. Generate a token on the account page, save it to `~/.kaggle/access_token` and run `chmod 600 ~/.kaggle/access_token` (or export `KAGGLE_API_TOKEN`).
2. Choose a competition and accept its rules by hand on the website.
3. Read-only checks (no submission): run the following from the repository.

```python
from kaggle_agent.kaggle.real import RealKaggleClient

client = RealKaggleClient()  # credentials resolved with the lookup order above
print(client.daily_limit("titanic"))
info = client.get_competition_info("titanic")
print(info.evaluation[:200])
print(list(info.pages))  # the page names as Kaggle returns them
print(info.data_description[:200])
print(client.download("titanic").data_hash)
```

4. Optional and only as an explicit action of the user after the review: a single `client.submit("titanic", "submission.csv", "smoke test")` followed by `wait_for_score`. It uses one of your daily submissions. Nothing in the code base calls `submit` automatically.

Check in particular that a competition whose rules you have not accepted gives `RulesNotAcceptedError`, and that no token appears in any output.

## Claude adapter (`kaggle_agent.llm`)

Headless Claude Code with the user's subscription, never the paid API. `LlmClient.ask(prompt, output_type, permissions, purpose, model=None, role=None)` asks the model for a JSON object, validates it with a proposal type (`ShortPlan`, `Attempt`, ...) and returns an `LlmResult` with the validated `value`, the `calls` (one `CallRecord` per CLI invocation) and the `consumption` (`Consumption`: calls, tokens when reported, duration, rate limit events). Details and the verified CLI facts (version 2.1.296) are in section 8 of the design.

- `FakeLlmClient(script)`: deterministic fake used by all tests. The script is a list of steps: `Reply`, `Malformed`, `RateLimited`, `QuotaExhausted` and `CliCrash`. `valid_plan_json()` and `valid_attempt_json()` build valid payloads.
- `RealClaudeClient`: runs `claude -p --output-format json` with the prompt on stdin. It is not exported by `kaggle_agent.llm`; import it from `kaggle_agent.llm.real`. It strips `ANTHROPIC_API_KEY` (and the other paid-API variables) from the environment of the process and logs a WARNING that names the variable and never its value; the names removed appear in `stripped_variables`. The access token (for example `CLAUDE_CODE_OAUTH_TOKEN`) is never logged, stored or passed on.
- `ToolPermissions(working_dir, allowed_tools=())`: the explicit, minimal set of tools and the working directory chosen by the caller. The default allows no tool. It is the only interface the sandbox (ticket 6) will need.
- `model`: optional on the client and on each call; `None` is the default of the CLI. No model name is in the code; the model used by each call is recorded.
- `role`: optional, one of `ROLES`, last after `model`. It is copied into every `CallRecord` of the call (retries included) and stored in `llm_calls.role`; an unknown role raises `ValidationError` before any invocation. It does not select a model: the caller chooses the model per role.
- Errors: `LlmError` and its subclasses `RateLimitError`, `QuotaExhaustedError`, `CliFailureError`, its subclass `AuthenticationError` and `InvalidResponseError`. `AuthenticationError` is raised when the CLI is not logged in or its OAuth login expired (`api_error_status` 401 or 403, or the text `authenticate`, `Re-authenticate` or `not logged in` in the result or in stderr); it is recorded as `cli_error`, not retried, and the remedy is `claude auth login` in a normal Terminal. For any other CLI failure the message of `CliFailureError` ends with a short excerpt of the CLI error text: at most 200 printable ASCII characters on one line, secrets and token-like strings masked, withheld if it quotes the prompt, and kept only in the message (not in `llm_calls`). An invalid answer is retried a bounded number of times with the validation error passed back; a rate limit is retried with `BackoffPolicy` and an injected sleep; an exhausted quota is raised at once. The client reports consumption and enforces no budget.
- `record_call(registry, cycle_id, call)` stores a `CallRecord` in the registry (`llm_calls` table, `LlmCallEntry`): outcome, duration, tokens, model, `role` and `rejection_reason`, never a prompt, a response or a token.
- Rich JSON contract: `json_contract(output_type)` states for each field its JSON type, taken from the annotations (`str` is a string, `tuple[str, ...]` a list of strings, `bool` a boolean, `X | None` is X or null; any other annotation falls back to "any JSON value"), whether it is required, and the validation constraints. The constraints live next to the types, in an optional classmethod `contract_hints()` that returns `{field: text}` plus the special key `__all__` for rules on the whole object (`ShortPlan` and `Attempt` have one; `Suggestion` has none). `llm` knows no concrete type, so to add constraints to a new proposal type, give it a `contract_hints()` and test that a payload violating each hint is really rejected.
- `rejection_reason`: when an answer is rejected (`invalid_output`), the `CallRecord` and the `llm_calls` row hold a sanitized 'field: reason' taken from the `ValidationError`, at most 200 characters, never the model's text. A field name that is not a field of the type, the type name or an object label (`OBJECT_LABELS`) becomes `response`. Examples: `what_changed: is required`; `response: unknown key (allowed: ...)`; `plan: invalid JSON: ...` (`attempt: ...` for an `Attempt`); `plan: has 312 words, over the limit of 300`. It is `None` for every other outcome. Existing registry files gain the nullable column when opened.

```python
import functools
import tempfile

from kaggle_agent.llm import FakeLlmClient, Reply, ToolPermissions, record_call, valid_plan_json
from kaggle_agent.proposals import ShortPlan

# with a registry and a cycle: on_call=functools.partial(record_call, registry, "C1")
client = FakeLlmClient([Reply(valid_plan_json())])
permissions = ToolPermissions(working_dir=tempfile.gettempdir(), allowed_tools=("Read",))
result = client.ask("Propose a plan.", ShortPlan, permissions, purpose="plan")
assert isinstance(result.value, ShortPlan) and result.consumption.calls == 1
```

### Manual smoke test against the real CLI

Not run by pytest. It uses your Claude subscription quota (a few calls).

1. Install Claude Code and log in with your subscription (`claude` once interactively, or set `CLAUDE_CODE_OAUTH_TOKEN`). Make sure `ANTHROPIC_API_KEY` is not needed: if set, the adapter removes it and warns.
2. Run, from a Python shell in an empty directory:

```python
import tempfile
from kaggle_agent.llm import ToolPermissions
from kaggle_agent.llm.real import RealClaudeClient
from kaggle_agent.proposals import ShortPlan

client = RealClaudeClient()   # optional: model="<name or alias>"
permissions = ToolPermissions(working_dir=tempfile.mkdtemp())   # no tool
result = client.ask("Propose a short plan for a tabular classification competition.",
                    ShortPlan, permissions, purpose="smoke")
print(result.value, result.consumption, result.calls[0].model, result.stripped_variables)
```

3. Rerun the smoke test and check that the first answer is already valid (a single call, `outcome` `ok`); if it is not, read `rejection_reason` in `result.calls` (or in `llm_calls`) to see which constraint the contract is still missing.
4. Check that the answer is a valid `ShortPlan`, that tokens and the model are reported (if not, they stay `None`), that no token appears in any output, and, with `ANTHROPIC_API_KEY` exported, that a WARNING names it and the call still uses the subscription.
5. Rate limit and quota messages are not verified: if you hit one, check that it is classified as `RateLimitError` or `QuotaExhaustedError` and report the exact message so the patterns in `llm/real.py` can be fixed.

## Web interface (`kaggle_agent.web`)

A read-only, server-rendered web interface over the registry, with a JSON API (see the Cockpit section below). Start it with a single command:

```bash
python -m kaggle_agent.web --db PATH
```

It binds to `127.0.0.1:8000` (options `--host` and `--port`), has no authentication and never writes: every request opens its own SQLite connection with `mode=ro`, only GET routes exist, and no page has a write form. Guidance and approvals stay outside the web in this ticket. The server is a threaded server with one read-only connection per request: this reverses the single-thread choice of ticket 24 (`threaded=False`, one shared connection), because the cockpit needs concurrent requests (the live updates of ticket 2 use server-sent events). The orchestrator opens the registry file for writing and turns on WAL, so a reader never blocks it. A read-only reader of a WAL file needs a writable folder for the `-shm` file. A registry file created by an older version is not migrated in read-only mode: it still opens, and a page shows "not available in this registry file" for what it lacks; open it once with the orchestrator to migrate it (and to switch it to WAL). The command exits with code 2 and a message if the file is missing or not a registry. If the port is busy the command exits with code 2 and a message saying so; choose another one with `--port` (for example `--port 8001`).

- Pipeline link: the web looks in the artifacts of the runs for an entry `pipeline:<reference>`. It is a link only for `http` and `https` references; anything else is shown as text, so local files are never served. Without one the page says "no pipeline yet". The convention lives in `pipeline_reference` in `web/views.py`, to be agreed with the pipeline step.
- Direction of the metric: the registry stores only `protocol_hash`, so the direction is read from `project.json` next to the registry, else inferred from the stored comparisons, else taken from the `best` query parameter (default `max`). Every page says which source was used.
- Library: Flask 3.1.3, pinned with `==` in `pyproject.toml` (the reasons and the rejected alternatives are in section 13 of the design). Python 3.12 was checked here; 3.13 and 3.14 could not be checked in the environment that built this ticket (no network access to those interpreters), so run `pip install .` and the test suite once on 3.14 before relying on it. The transitive dependencies of Flask (werkzeug, jinja2, markupsafe, itsdangerous, click, blinker) are not pinned.

## Cockpit (`kaggle_agent.web`, tickets 26 and 27: explorer, live progress, run control and decisions)

The cockpit lets a data scientist follow and inspect a whole competition from the browser on their own machine. Start it on a project folder (the folder of the registry is the default project):

```bash
python -m kaggle_agent.web --db project/registry.db --project project
```

`--project` is only used to read `project.json` (metric, direction and protocol); there is no `--workspace` option because the web never reads a bundle folder, so there is no code view and no diff. Open `http://127.0.0.1:8000/`. Press `/` to search a list and `g` then a letter to navigate (`r` runs, `o` overview, `n` rounds, `a` attempts, `t` LLM trace, `p` report, `u` guidance, `s` suggestions).

**Page map.**

| Page | URL |
|------|-----|
| Run page (the active run; `?run=<id>` chooses another) | `/` |
| Runs list | `/runs` |
| Run overview (score chart, stop reason, worked and failed, protocol, limits, bundles) | `/cycles/<id>` |
| Rounds, and one round (tasks, role outputs, reviewer report, candidates with verdicts, guidance) | `/cycles/<id>/rounds`, `/cycles/<id>/rounds/<round>` |
| Attempts (filter by outcome, round, score range, text) | `/cycles/<id>/attempts` |
| Attempt | `/attempts/<id>` |
| LLM trace, and one stored role trace | `/cycles/<id>/traces`, `/cycles/<id>/traces/<n>` |
| Final report, holdout panel, submissions | `/cycles/<id>/report` |
| Lead guidance, suggestions | `/cycles/<id>/guidance`, `/suggestions` |

The old `/cycles/<id>/metrics` and `/cycles/<id>/reports` URLs answer 301 to `/cycles/<id>` and `/cycles/<id>/report`.

**JSON API.** GET only (except the write endpoints of ticket 27, see below), under `/api`, every answer `{api_version, data, warnings}`; the shapes are in `docs/api.md` and checked by a test. Read routes: `/api/meta`, `/api/runs`, `/api/runs/<id>`, `/api/runs/<id>/chart`, `/api/runs/<id>/rounds`, `/api/runs/<id>/rounds/<round>`, `/api/runs/<id>/attempts` (filters `outcome`, `round`, `min_score`, `max_score`, `q`), `/api/runs/<id>/executions`, `/api/runs/<id>/comparisons`, `/api/runs/<id>/reviewer-reports`, `/api/runs/<id>/guidance`, `/api/runs/<id>/submissions`, `/api/runs/<id>/holdout`, `/api/runs/<id>/final-report`, `/api/runs/<id>/bundles`, `/api/runs/<id>/llm-calls`, `/api/runs/<id>/role-traces`, `/api/runs/<id>/role-traces/<n>`, `/api/attempts/<id>`, `/api/attempts/<id>/executions` and `/api/suggestions`.

**Concurrency.** The server is threaded. Every request opens its own read-only registry connection (`mode=ro`, `query_only`) and closes it. The orchestrator turns on WAL (`PRAGMA journal_mode=WAL`) and a busy timeout when it opens the file for writing, so a page request while it writes works; an old file stays in rollback-journal mode until the orchestrator next opens it. This is the only registry change (additive, no schema change). A page may mix two moments while the orchestrator writes.

**Security.** Local only: it binds to `127.0.0.1` by default (`--host 0.0.0.0` prints a warning) and answers 403 to any request whose Host header is not `localhost` or `127.0.0.1` (DNS rebinding). Every response carries a Content-Security-Policy that allows only same-origin assets (no inline script or style), `nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`, and `no-store` under `/api`. Text from the model is escaped; Markdown is rendered by marked with raw HTML escaped and only http, https and relative links kept. The only routes that write are the POST endpoints listed under *Run control* below; each one is wrapped in `write_guard` of `web/security.py` (CSRF token and an Origin that matches the Host) and everything else is GET only.

**Vendored assets.** htmx, uPlot and marked are static files in `src/kaggle_agent/web/static/vendor/`, with names, versions, licences and SHA-256 in `src/kaggle_agent/web/static/VENDORED.md`. There is no build step, no CDN and no network access at runtime or in tests.

**Manual checklist for a real run folder.** Not run by the automatic tests (they cannot execute JavaScript). With a real project folder: (1) `python -m kaggle_agent.web --db <folder>/registry.db --project <folder>` while the orchestrator runs; (2) open the runs list and the overview, and check that the chart shows the points with error bars, the baseline, the bar and the chosen attempt, in light and in dark mode; (3) open a round, an attempt, the LLM trace (open a stored trace) and the report; (4) check that the keyboard shortcuts work and that the layout holds at 1280 px and at a narrow width; (5) run `KAGGLE_AGENT_RUN_COCKPIT_DIR=<folder> .venv/bin/pytest tests/test_cockpit_manual.py` to check that every page answers 200. It was not run on macOS here: run the tests once on a Mac before relying on it.


**Analytics endpoints** (all GET, envelope as the rest of `/api`; shapes in `docs/api.md`): `/api/attempts/<id>/analytics`
(what is recorded), `/api/attempts/<id>/folds`, `/api/attempts/<id>/panels`, `/api/attempts/<id>/segments`,
`/api/attempts/<id>/hardest`, `/api/attempts/<id>/flags`, `/api/attempts/<id>/features`, `/api/runs/<id>/paired`,
`/api/runs/<id>/history`, `/api/runs/<id>/compare`, `/api/runs/<id>/side-by-side`, `/api/runs/<id>/ablation`. The only write is
`/api/jobs/importance` (POST, CSRF token, Origin check, audit line first), polled with `/api/jobs/<id>`.

**Ticket 30 routes.** Read routes: `/api/runs/<id>/labels`, `/api/runs/<id>/origin`, `/api/runs/<id>/bundle`, `/api/runs/<id>/bundle/files/<name>`,
`/api/runs/<id>/report.md`, `/api/jobs/<id>/predictions.csv`, `/api/runs/<id>/submissions/preview`, `/api/runs/<id>/gap`,
`/api/runs/<id>/bar-override`, `/api/history`, `/api/learnings`, `/api/overrides/pending`. Write routes (all POST, CSRF token,
Origin check, audit first): `/api/holdout/unseal`, `/api/decisions/choose-model`, `/api/decisions/bar-override`,
`/api/decisions/steering`, `/api/decisions/try-this`, `/api/jobs/rerun`, `/api/jobs/finalize`, `/api/jobs/reproduce`,
`/api/jobs/predict`, `/api/run/fork`, `/api/submission/preview`, `/api/submission/confirm`, `/api/submission/recover`.
**Ticket 31 routes.** Read routes of a project: `/api/waiting`, `/api/project`, `/api/flow`, `/api/timeline`, `/api/runs/<id>/overview`,
`/api/runs/<id>/matrix`, `/api/runs/<id>/models`, `/api/runs/<id>/models/<family_slug>`, `/api/runs/<id>/feature-effects`; on the projects
root `/api/projects` (GET the cards, POST creates a project). Shapes and bodies are in `docs/api.md`; the Cockpit v2 section below says how
projects are mounted under `/p/<slug>/`.
Shapes and bodies are in `docs/api.md`.
**Ticket 34 routes.** The project root `/` is the Run page; `/overview` is Results (a line with a link to Run while the run has not finished); `/run`,
`/analytics` and `/submission` answer 302 to the Run page or to the detail pages of the active run; every other page and URL is unchanged. On the
projects root `POST /api/projects/lookup` finds a competition by name or link, and `POST /api/projects` also takes `{competition, title}`.

### Run control, live progress, decisions and files (ticket 27)

The page now also starts and controls the run and answers its questions. Principles: the DS is in control and can overwrite what they want, so the system warns, asks for a reason where risky, records the action and labels the result, and blocks only for a technical reason; the DS never sees or writes code; frozen things (metric, validation scheme, seed, threshold, holdout) are never edited in place: a change means a new plan version or a new run. Open the pages `/live` (timeline, per-attempt fold progress bars with partial scores, call log with tokens, console), `/run` (state, buttons, limits), `/decisions` (plan, guidance, review, limits, lead.toml conflicts), `/setup` (open or create the project), `/environment` and `/audit`. Start without a registry: `python -m kaggle_agent.web --project <folder>` (`--db` defaults to `<folder>/registry.db`; a missing registry means setup mode).

**Single writer.** The orchestrator process is the only writer of `registry.db`. The web keeps read-only registry connections and writes only files in `<project>/cockpit/` (next to `project.json`), each with exactly ONE writer process; the folder is created lazily by writers, a GET never creates anything, and a project without it opens normally.

**Files in the project folder** (`cockpit/`): `events.jsonl`, `heartbeat.json`, `exit.json`, `decisions-applied.jsonl` and `run.lock` are written only by the orchestrator process; `run.json` (pid, pgid, `ps` start time, command, config) and `controller.lock` only by the web controller; `console.log` is the captured stdout and stderr of the child (opened by the controller); `audit.jsonl`, `decisions.jsonl`, `limit-changes.jsonl`, `notes.jsonl`, `settings.json`, `pause-request.json`, `jobs/<id>.json` and `config-history/` only by the web. `lead.toml`, `lead-ledger.json`, `NOTICES.txt` and `last-run.json` keep working as before. Safety: a JSONL line is one object of at most 32 KB written with one `os.write` on an `O_APPEND` descriptor under an exclusive `flock` (plus `fsync` for decisions and audit); readers accept only lines that end in a newline, skip and count a line that does not parse and never fail on a torn tail; JSON files are written with a temp file and `os.replace`. The project folder must be on a local filesystem (macOS or Linux): `flock` on a network share is not supported.

**Run control.** `/api/run/start` and `/api/run/resume` launch `python -m kaggle_agent.orchestrator start|resume --config ... --supervised` as a detached child (new session and process group, output in `cockpit/console.log`, pid and start time in `run.json`, a heartbeat every 10 s), so restarting the web server does not kill the run and the controller re-attaches by pid, start time and heartbeat. One run at a time: the orchestrator holds a kernel `flock` on `run.lock` for the whole run (a crash needs no cleanup) and a second request gets 409 (a second terminal `start` exits with 1). A stale or reused pid is detected by the start-time mismatch and is never signalled. States: idle, running (stage), waiting for you (what), suspended (quota, login), finished, failed, paused; a stale heartbeat reads "not responding". *Pause* writes `pause-request.json`; the orchestrator finishes the current call or candidate and exits at the next call or working-state boundary with code 14 (never after the cycle stopped or while it waits, which are reported as finished or waiting); `resume` continues. *Stop* (reason and confirmation required) sends SIGTERM to the process group (the orchestrator exits with code 15 after its `finally` blocks, which also kill the sandbox's bundle child) and SIGKILL after a grace period (default 20 s); the registry is transactional, so `resume` continues the cycle. Known limit: the sandbox starts each bundle in a session of its own, so after a SIGKILL a bundle child can be left orphaned (it ends at the sandbox timeout); `sandbox/` was not edited. Exit codes in plain words are in `web/codes_text.py` (a test compares it with `orchestrator.codes.ALL`). The process control and exit codes 14 and 15 are also in *Running a competition*.

**Closed command list.** `web/controller.py` is the only web module that imports `subprocess`, and it can spawn only: the orchestrator argv (`sys.executable -m kaggle_agent.orchestrator`) followed by `start`, `resume`, `validate-config`, `profile` or `preview` with `--config`, `--supervised` and `--out`; `ps -o lstart= -p <int pid>`; and `claude auth status`. Always an argv list, never `shell=True`, all through one private function `_spawn`; a test checks this on the source. The fakes of the tests enter only through the constructor parameters `orchestrator_argv` and `claude_executable`, never through the environment, an HTTP request or a flag of `web/__main__.py`.

**Live progress.** The orchestrator appends events to `cockpit/events.jsonl` (id increasing, UTC time, type, cycle id and a small payload of at most 2 KB, from a per-type allowlist: never prompts, responses, hypotheses or secrets). Types: `run_start`, `cycle_state`, `round_start`, `stage_start`, `stage_end`, `candidate_start`, `candidate_end`, `fold_start`, `fold_end` (fold k of N with the partial score of the validation fold), `llm_call` (role, outcome, tokens, seconds), `waiting`, `suspended`, `error`, `finished`, `paused`, `stopped`, `decision_applied`, `decision_stale` and `limits_applied`. They are emitted by wrappers built in `orchestrator/build.py` and `orchestrator/wrappers.py` around the registry, the roles, the bundle writer and the runner, without reading anything back, so results are identical with and without them. `/api/events/stream` is a server-sent stream that honours `Last-Event-ID`, sends a heartbeat comment every 15 s, closes after at most 60 s (the browser reconnects), closes at once when the server stops, and allows 8 concurrent streams (more get 429 and the page falls back to polling `/api/events?after=<id>`). A slot is held only while the connection is open: it is freed when the client closes (detected by a non-blocking socket probe at every poll, so no heartbeat write is needed), when the stream ends, or at the latest when its lease expires; 429 is returned only while 8 live connections exist. Streams read `events.jsonl` and hold no registry connection. `/api/console?tail=` returns the redacted tail of the console. Browser notifications are asked only on a click (waiting for you, quota, login, failed, finished) with an optional beep; the setting is kept in `localStorage`.

**Environment and setup.** `/environment` shows cards that are computed in the background and degrade to "unknown": Kaggle credentials (presence of a token source only; the secret is never read, shown or stored, and there is no token field: if missing the page gives the steps in words), Claude login (`claude auth status`, with the fix `claude auth login` in a normal Terminal), library versions, OpenMP, Python and free disk. `/setup` is the config form: every key goes through the strict validation of the orchestrator (`validate-config` job) with inline messages that name the key path, and only a valid form replaces `config.toml` atomically (the old copy goes to `cockpit/config-history/`). Fields frozen by a started project are read-only. The `preview` job shows what will be frozen (folds, holdout share, protocol hash, the bar in plain words) and the `profile` job profiles the DEVELOPMENT part only; both are new subcommands of the orchestrator command line.

**Decisions.** Plan (approve, revise with text, or write your own plan with a reason), guidance after a round (continue or text), review (accept, confirmed) and limit extensions (rounds, candidates per round, stagnation, with a reason and a confirmation). A decision is first appended to `audit.jsonl`, then to `decisions.jsonl` addressed to a question (plan number or round number), validated against the read-only registry state (a stale one gets 409), and applied by the orchestrator exactly once through the same `LeadInput` as `lead.toml` (so the registry records it exactly like a lead.toml decision; the outcome applied or stale goes to `decisions-applied.jsonl`). An own plan is recorded as plan version n approved by the DS (a coordinator trace whose input says `author: lead`). If lead.toml and the page both answer a question differently, the page decision wins and the lead.toml entry is shadowed with a notice and a banner on `/decisions`. Limit extensions are append-only records in `limit-changes.jsonl`; the effective limit is the stored one overlaid by the records in order (last wins), also after a resume and for old cycles without the file; `Cycle.parameters` on disk is never changed. After a decision the page offers the resume, or triggers it if the user setting `auto_resume` is on; a double submit never starts a second run.

**Audit, notes and tags.** `/audit` lists every DS action (who is the local OS user, when, what, why) merged with the relevant orchestrator events; an action whose audit entry cannot be written is refused. Notes and tags on a run or an attempt are shown in the explorer pages and found by the search box.

**Write endpoints.** All POST, JSON, CSRF token and Origin required (403 otherwise): `/api/run/start`, `/api/run/resume`, `/api/run/pause`, `/api/run/stop`, `/api/config/validate`, `/api/config/save`, `/api/jobs/preview`, `/api/jobs/profile`, `/api/decisions/plan`, `/api/decisions/guidance`, `/api/decisions/review`, `/api/limits`, `/api/notes`, `/api/tags` and `/api/settings`. Read routes added: `/api/events`, `/api/events/stream`, `/api/console`, `/api/run`, `/api/config`, `/api/decisions/pending`, `/api/audit`, `/api/notes`, `/api/environment` and `/api/jobs/<id>`. Pages: `/live`, `/run`, `/decisions`, `/setup`, `/environment` and `/audit`. Shapes and bodies are in `docs/api.md`. Stop, limit extension and accept need `confirm: true`.

### Cockpit design

**Style note.** The cockpit is white with light-blue accents, slate text and rounded corners (radius tokens 20 px for cards, 12 px for controls and a pill radius; see "Cockpit visual style" below), calm spacing and soft shadows. Every colour, radius and shadow lives in `web/static/css/tokens.css`; `app.css`, the templates and the own JavaScript use only those tokens (a test fails on a hard-coded colour). Status is never shown by colour alone: each badge has a 6px dot and its text label. Charts (uPlot) read the `--chart-*` tokens and are rebuilt when the theme changes. The look is design only: no route, API, data or wording changed.

**Light is the default, also on a dark OS.** The page does not follow `prefers-color-scheme`. Dark is an opt-in: use the *Dark theme* toggle in the status bar, or run `localStorage.setItem('cockpit-theme','dark')` in the browser console and reload. `localStorage.removeItem('cockpit-theme')` (or the toggle again) returns to light. The choice is kept per browser; if storage is blocked the page stays light. The dark variant is slate blue with a blue accent, not black, and keeps the same rounded shapes.

**Adding or changing a colour.** Add the token to `:root` in `web/static/css/tokens.css` (6-digit hex, so the tests can read it) and, if the dark variant needs a different value, to the `:root[data-theme="dark"]` block with the same name. Then use `var(--name)` in `app.css`, a template or the JavaScript (charts read tokens with `getComputedStyle`). A hex, `rgb()`, `hsl()` or a named colour written anywhere else fails `tests/test_cockpit_design.py`; every `border-radius` must be a radius token. If the new token is a text or control colour, add its pair to `TEXT_PAIRS` or `LARGE_PAIRS` in `tests/test_cockpit_assets.py` (contrast is computed there, WCAG AA).

**Manual visual checklist.** The automatic tests cannot judge the look, so this pass is done by a person in a browser (it was not done in the development container, which has no browser). Start the cockpit on a seeded registry, set the operating system to dark mode for the light pass (light must stay), and take a screenshot of every page in each cell below. Attach the screenshots to the pull request, or save them as `docs/screenshots/cockpit-<page>-<width>-<light|dark>.png`.

| Pages | 800 px light | 800 px dark | 1280 px light | 1280 px dark | 1440 px light | 1440 px dark |
| --- | --- | --- | --- | --- | --- | --- |
| runs list, run overview, rounds and round, attempts and attempt, trace, report, suggestions, guidance | | | | | | |
| live, run control, decisions, setup, environment, audit log | | | | | | |
| error page (unknown id), empty registry, forms, the stop and accept dialogs | | | | | | |

Check in every cell: no clipped content and no horizontal page scroll (wide tables scroll inside their rounded box); rounded containers, inputs, buttons, badges, tags and navigation items, with no square box; a visible focus ring when tabbing; every status badge shows its glyph and its text; the chart shows the baseline (dashed), the bar (dotted), the chosen ring and the error bars, with a readable legend; the dialogs are rounded with a dimmed backdrop; at 800 px the navigation is on top and the facts lists are one column; no flash of the wrong theme on reload.

To switch dark on, click the *Dark theme* toggle in the status bar (or `localStorage.setItem('cockpit-theme','dark')` in the console, then reload); to switch it off, click it again (or `localStorage.removeItem('cockpit-theme')`). The theme is chosen per browser and never follows the operating system.

**Manual test.** `tests/MANUAL_COCKPIT_RUN.md` is the checklist for a real run through the page; `KAGGLE_AGENT_RUN_COCKPIT_DIR=<folder> .venv/bin/pytest tests/test_cockpit_manual.py` runs the marked manual tests. Notifications and sound in a real browser are covered only by the checklist.

### Performance analytics (ticket 29)

The cockpit gives the data scientist the performance views from the browser, never code. All of them use the DEVELOPMENT
(validation) data only: the holdout is never an input. Pages: **Performance analytics** of an attempt
(`/attempts/<id>/analytics`: folds and stability, metric panels, errors by segment with a minimum-size slider, hardest rows,
leakage and sanity flags, features with an optional *Compute permutation importance* button), **Compare and history**
(`/runs/<id>/compare`: score history chart, all-attempts table with sort and filter, ablation table, side by side of 2 or 3
attempts) and **paired comparison** (`/runs/<id>/paired?a=ID&b=ID`: fold by fold, the program's own rule beside it,
prediction correlation). The page shell and the registry data render at once; heavy sections fill in from the GET API
(`docs/api.md`) so a slow section never blocks the page. A section whose input is missing says "Not recorded for this
attempt" with the reason (run failed, too large, project older than this version, describe.json not provided or invalid,
label-only metric).

**What is recorded, and where.** The orchestrator build wraps the runner: `BundleRunner` -> `RecordingCandidate` ->
`EventingCandidate` (the last one only for a supervised run); nothing in `evaluation/`, `loop/` or `registry/` changed.
For every attempt that ran, under `<project>/analytics/` (additive files, written only by the orchestrator process):

| File | Content |
|------|---------|
| `oof/<bundle>-<sha12>.csv.gz` | out-of-fold predictions: `row` (position in the training frame), `rep`, `fold`, `truth`, then `prediction` or `p0..pk-1` (sorted class order); gzip with mtime 0 so equal input gives equal bytes |
| `describe/<bundle>-<sha12>.json` | the validated, normalised copy of the bundle's `describe.json` |
| `development-<sha12>.csv.gz` | once per project: the development features (no target, no holdout row) |
| `importance/<bundle>.json` | result of the permutation-importance job |
| `index.jsonl` | one line per recorded file (`v` = 1, kind, bundle id, file, sha256, bytes, rows, status, per-partition scores); the line is the commit point |

Limits: OOF at most 200,000 rows and 25 MB compressed, snapshot at most 100 MB and 500 columns, `describe.json` at most 64 KB, the
analytics folder at most 1 GB; over a limit the index line says `too_large` or `budget_exhausted` and no file is written. A
recorder problem is reported on stderr and never changes a prediction or fails an attempt. Files are content-addressed and
never rewritten, and readers open only a file named by an index line, check its sha256 and read with a byte cap, so a
reader never sees a half-written file while the orchestrator writes. A project from before this version has no
`analytics/` folder and opens normally ("not recorded"); a GET never creates it.

**`describe.json` (optional).** `fit` may write `describe.json` next to the model in `BUNDLE_MODEL_DIR`: `features_used`,
`derived_features` (`name`, `sources`, `description`), `hyperparameters`, `native_importances`, `model_family`, `notes`
(contract in `kaggle_agent/proposals/describe.py`; the writer and role prompts are generated from it). The platform
validates it (unknown keys dropped, key-like strings refused, 64 KB) and keeps a normalised copy; missing or invalid files
never fail a run and the page says "not provided".

**Permutation importance** runs only on demand as a background job (`python -m kaggle_agent.orchestrator importance --config F
--attempt ID --out F --job ID`, started by the button through the run controller): it fits the bundle once per validation
partition of repetition 0 in the sandbox and shuffles one column at a time (at most 50 features, 3 shuffles), with progress
events in `cockpit/jobs/<id>.progress.jsonl`. It shares the machine with a live run and can slow it a little.

**Manual checklist.** `tests/MANUAL_COCKPIT_ANALYTICS.md` (pages at 1280 px and at a narrow width, light and dark theme, a real
importance job, a macOS run); `KAGGLE_AGENT_RUN_COCKPIT_DIR=<folder> .venv/bin/pytest -q tests/test_cockpit_analytics_manual.py`
checks that every analytics page answers 200 over a real folder. Statistics with 3 to 5 folds are small-sample: the interval
is wide and folds share training rows, so it is optimistic; the program's rule decides, not the interval.

### Final model, holdout, submission, memory across runs and DS overrides (ticket 30)

The last cockpit ticket finishes the journey and gives the data scientist (DS) the power to override the program. The DS
never sees or writes code: there is no code editor, no upload of code and no download of the `code/` folder. The
principles are the ones of ticket 27: the DS is in control; the system warns, asks for a reason where it is risky, records
the action in `cockpit/audit.jsonl` (the audit line comes BEFORE the decision record) and LABELS the result; it blocks only
for a technical reason. Frozen things (metric, validation scheme, seed, threshold, holdout) are never edited in place: a
change is a new plan version or a new run (a fork), and `/api/config/save` keeps answering with the frozen note. The web
writes only files under the project folder; every action that writes `registry.db` (rerun, finalize, send, fork, decisions)
is an orchestrator command started through the closed list of the controller, and a decision is applied exactly once by the
orchestrator (marker in `cockpit/decisions-applied.jsonl`); a decision addressed to an old plan, round or slot is ignored
and marked `stale`. `evaluation/`, `loop/`, `registry/`, `pipeline/`, `llm/`, `kaggle/`, `sandbox/`, `bundle/`, `writer/` and
`analytics/` are byte-identical to the previous ticket: the new behaviour is in the neutral stdlib-only package
`kaggle_agent.overrides` and in wrappers of the orchestrator.

| Page | URL |
|------|-----|
| Final report with the holdout panel (sealed until unsealed), export to Markdown, print view | `/cycles/<id>/report`, `/cycles/<id>/report/print` |
| Persisted bundle: hashes, library versions, Reproduce, downloads | `/cycles/<id>/bundle` |
| Predict on new data (CSV upload) | `/cycles/<id>/predict` |
| Submission cockpit: dry run, confirm dialog, history, recovery | `/cycles/<id>/submission` |
| Leaderboard gap (public versus CV versus holdout) | `/cycles/<id>/gap` |
| Run history of the competition, learnings notebook, fork form | `/history`, `/learnings`, `/fork` |

The routes of this ticket are listed under "Ticket 30 routes" in the Cockpit section above.

**A. Final model, holdout, report.** The holdout panel says plainly that the holdout is sealed: no score and no row count
appear in any JSON, page, export or print view until an unseal record exists (the registry outcome stays untouched).
*Unseal and read* at the review is a first read (no reason). An early read (the run still iterates) or a second read shows a
warning and needs a reason; it is logged in `cockpit/holdout-reads.jsonl` and the run is labelled `holdout re-read`. An early
read also records a finish-now limit change. The engine allows one holdout session per cycle, so unsealing is a display gate
over the outcome the pipeline already recorded; a second computed read exists only in a fork with the same protocol hash.
The file `out/reports/<cycle>.md` written by the orchestrator contains the number (the pipeline renders it), so only the page,
the API and the web export are sealed. The report page shows every section; `report.md` is the Markdown export and the print view
uses `print.css`, with no new dependency. The bundle page shows the folder, model, file, protocol and data hashes and the library
versions of the execution resources (`not recorded` for older runs). *Reproduce* runs the existing reproduce command as a
background job and shows OK or the exact mismatch lines. Predict takes a CSV (size cap, row cap, the columns of the training
header: missing ones are an error, extra ones a warning), runs the existing predict command in the sandbox and removes the
upload afterwards.

**B. Submission.** The submission page runs the existing submit logic only: a dry run (file, sha256, rows, columns, message,
daily limit left), an explicit confirm dialog (the previewed hash and the word SEND; the orchestrator refuses with exit 21 if the
file changed), score tracking and a history next to CV and holdout (`sealed` until unsealed). Exit codes: 22 daily limit, 23 score
pending, 24 pending marker. Recovery of exit 24: *it was NOT sent* (reason, reruns with `--assume-not-sent`) or *it WAS sent* (the
Kaggle submission id, recorded through `get_submission` with `--adopt-id`, nothing is sent). A confirmed send takes the run lock.
The web never reads or shows the Kaggle token: only the orchestrator process has it. The gap page shows the public score versus
CV versus holdout and explains why they differ (small public test sets, overfitting to the public board, optimism of the CV).

**C. Memory across runs.** The history page lists, per run, what it tried and learned. *Start from run n / attempt m* (fork) creates
a new cycle `<slug>-2`, `-3`... in the same project, listed in the orchestrator-written `cycles.json` (absent for a project of an
older version: the legacy single cycle). What is stored: `carry/<cycle>.json`, an immutable snapshot of descriptions and numbers
of the origin (the digest of attempt m: hypothesis, rationale, what changed, validation score; the top attempts and failures, the
guidance, reviewer texts and DS notes), never code. It reaches the coordinator, feature-engineering and modeling roles as the typed
`carry` input and a CARRY_NOTE in the prompt. Protocol: by default the SAME protocol hash is frozen (label `same protocol`); a
different `threshold_k` with a reason makes a NEW protocol, labelled `new protocol (set by the DS)` with the old and new value, and the
carried scores are flagged as measured under another protocol. A repeated launch with the same `request_id` never makes a second
cycle; a fork needs the current cycle STOPPED and no active run. The learnings notebook searches DS notes (run, attempt and
competition level, with tags) and agent suggestions, case-insensitively.

**D. Power overrides** (each audited and labelled): *choose the model* (the DS pick, with a reason, becomes the chosen bundle;
before the report it is persisted and the holdout is read once for it, after the report the finalize job persists it; the program's
own pick stays visible; label `chosen by the DS`), *override the improvement rule* (accept the candidate the strict bar rejected for a
round or, as a standing rule, for a cycle from a round on; the panel shows the bar, the paired differences and the win count; the
stored comparison is not rewritten; label `bar overridden by the DS`), *structured steering* (focus, pinned or avoided features and
families, allowed model families: typed guidance in the role inputs, label `steered by the DS`; nothing enforces it, the reviewer
report is the check), *Try this* (a hypothesis with optional constraints, bound once to the first proposal of the next round and
evaluated under the frozen protocol; `not used` if the cycle stops first) and *re-run* (a new attempt with the same bundle and a
seed offset, label `re-run with another seed`; a repeat is refused as a duplicate). Overrides are honoured by every run, supervised or
not. The labels appear in the page, the API, the Markdown export, the print view and the marked `ds-decisions` section of
`out/reports/<cycle>.md`.

**Files.** `cockpit/holdout-reads.jsonl` (written by the web), `cockpit/uploads/` (temporary), `cycles.json`, `carry/<cycle>.json`,
`out/chosen/<cycle>.json`, `out/submissions/<cycle>.pending.json`, `out/reports/<cycle>.md` (written by the orchestrator).

**Manual checklist.** `tests/MANUAL_COCKPIT_FINISH.md` (sealed holdout, unseal, export and print, reproduce, predict, a real dry-run
submission with the real daily limit, fork, steering, Try this, overrides, light and dark, narrow width, macOS);
`KAGGLE_AGENT_RUN_COCKPIT_DIR=<folder> .venv/bin/pytest -q tests/test_cockpit_finish_manual.py`. A confirmed send is out of scope by default.

**Known limits.** A paired per-fold comparison rule may be proposed later (backlog): this ticket only adds the override. An override
must be given while the cycle waits (ideally `pause_every=1`); a late one is 409 on the page and `stale` for the orchestrator. Re-runs
vary the model seed only (the folds are identical) and are not part of any round. The library versions come from the execution
resources and may be absent in old runs. Upload limits (size, rows, timeout) are provisional. The real dry run and the adopt flow are
checked only by hand. A hand-edited cockpit file can show a label without an effect: the audit log is the authority.

### Cockpit v2 (ticket 31): projects, tabs and plain words

**Projects root.** The server works on a projects root: a folder with one sub-folder per project (competition), each with its own `config.toml`, `registry.db` and `cockpit/` files. Start it with `python -m kaggle_agent.web --projects-root runs`; the home page lists one card per project (name, status in plain words, number of runs, best result, last activity) and a New project card. A folder is a project when it has `config.toml`, `registry.db`, `project.json` or `cockpit/`; folders starting with `.` are not. `--project DIR` (and the default, the current folder) is always mounted as the single project whatever its name or contents; `--db` alone makes the registry's folder the project, `--db` with `--project` overrides the registry path, `--config` sets the `config.toml` of the controller. `--projects-root` together with `--project`, `--db` or `--config` exits with code 2 and names the option.

**URLs.** Every project lives under `/p/<slug>/` (for example `/p/titanic/overview`, `/p/titanic/api/run`). The slug is the folder name in lower case, every run of characters outside `a-z0-9_-` becomes one `-`, an empty result is `project`, and a second folder with the same slug gets `-2`, `-3` (the card shows the real folder name). The slug is only looked up in a map and never used to build a path. With one project (always the case for `--project`) an old unprefixed page URL answers 302 to `/p/<slug>/<same path>` and an unprefixed `/api/...` of any method is served directly, so old clients keep working. With several projects an unprefixed page shows the choose-a-project page and an unprefixed `/api/...` answers 404 (`several projects exist: use /p/<project>/api/...`) and touches nothing. The global pages (`/`, `/suggestions`, `/learnings`, `/environment`, `/audit`) and `POST /api/projects` belong to the root. Each request opens its own read-only registry; the web never writes it. One run is active at a time across all projects: a start in project B while A runs gets 409 naming A (a lock file `.cockpit-gate.lock` in the root folder, outside any `cockpit/`, makes two simultaneous starts safe).

**Tabs.** Inside a project the tabs along the top are Overview (`/overview`), Live (`/live`), Decisions (`/decisions`, with a badge with the number of decisions that wait), Runs (`/runs`), Analytics (`/analytics`), Submission (`/submission`) and Settings (`/settings`). A run has sub-tabs Summary (`/cycles/<id>`), Models (`/cycles/<id>/models`), Features (`/cycles/<id>/features`), Attempts and Report. The old pages keep working: `/history` and `/fork` open in the Runs tab, `/learnings` and `/suggestions` of a project redirect to the global page filtered on the project, `/setup`, `/run` and `/audit` render inside Settings or Live. When something waits for the DS every page of the project shows a banner with a button to the right decision; a status "Waiting for you" is in the project header and on the card. Browser notifications are an opt-in: one button, asked for only when pressed.

**Approve starts the run.** Approving a plan, giving guidance (continue) or accepting a review saves the decision and starts or resumes the run in one click. The setting is the `auto_resume` key of `cockpit/settings.json` (`POST /api/settings`, button "Approve also starts the run"): on when absent, off only when `false` (then the decision is saved and the page says "Saved. Press Resume when you want to continue"). A second run is never started, one audit entry is written per click, and if the start fails the decision stays saved and the page says so in plain words.

**One run at a time.** A run gate in the projects root (`<root>/.cockpit-gate.lock`, a file lock plus a thread lock) is held from the check for another active project until `run.json` is written, so two starts in two projects cannot both spawn; the loser gets a 409 that names the running project. A run started from a terminal in another project is seen through that project's lock and pid, but the orchestrator itself still locks per project only. A start that fails is told in plain words and the saved decision stays; one audit entry is written per click.

**How to read the flow diagram.** Eight steps in a row (plan, data, features, models, check, review, report, submission): green is done, blue is running now, amber is waiting for you, grey is still to come; a paused, stopped, suspended or failed run marks the current step ("paused here", "stopped here", red) and leaves later steps grey. Click a step for its time, model calls and tokens (no dollar cost is stored, so none is shown). The raw state names are only in the Technical details panel of the Live tab.

**How to read the matrix.** On the Overview, rows are model families, columns are the setup and the rounds; a cell is the best score of that family in that round. Darker is better (also when lower is better); the best cell is marked with a star and text, an empty cell is `-`, and each cell opens that family in the Runs tab (`/cycles/<id>/models/<family>`). The legend shows the five steps with the minimum and maximum. Attempts without `describe.json` fall in one "Not described" row; nothing is invented. The flow diagram of the Live tab shows the eight steps of a run in a row: green done, blue running now, amber waiting for you, grey still to come, red failed; "paused here", "stopped here" and "suspended here" mark the current step. It updates over the existing event stream. Charts are server-rendered SVG with a caption and a text table; bars and columns are flat (`--chart-bar-radius`, 2px at most) while the rest of the UI stays rounded.

New JSON endpoints (see `docs/api.md`): `/api/waiting`, `/api/project`, `/api/flow`, `/api/timeline`, `/api/runs/<id>/overview`, `/api/runs/<id>/matrix`, `/api/runs/<id>/models`, `/api/runs/<id>/models/<family_slug>`, `/api/runs/<id>/feature-effects`, and on the root `/api/projects` (GET the cards, POST creates a project). Manual checklist: `tests/MANUAL_COCKPIT_V2.md` (`KAGGLE_AGENT_RUN_COCKPIT_DIR=<folder> .venv/bin/pytest -q tests/test_cockpit_v2_manual.py`).

### Cockpit visual style (ticket 32)

Ticket 32 is a **presentation-only** restyle of the cockpit: no route, API, data, behaviour or decision wording changed, and the markup only grew (ids, names, `hx-*`, `data-*` and links are all still there; `tests/test_cockpit_polish_style.py` checks it). The rules below are in our own words. The design language is adapted from the public MIT-licensed *joy-dashboards* design guide by masudurui (<https://github.com/masudurui/joy-dashboards-skill>); it was read as reference material only: nothing of it is installed or copied into this repository, and the lead's choices (white default theme, one light-blue accent, rounded UI, flat chart bars) override it where they differ.

- **Type.** Page, section and card titles are serif (Newsreader), weight 400, never below 22px, slightly tightened, balanced and at most about 20 characters wide. Everything else is Inter, weights 400 and 500 only, with `tabular-nums` so numbers line up. One scale: body 15px, label 13px, overline 12px uppercase with 0.08em tracking. Three text colours (`--ink`, `--ink-2`, `--ink-3`; `--text`, `--text-muted` and `--text-faint` are the names the CSS uses) and a paragraph measure under 65 characters.
- **Space.** One scale of 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 72 and 80px (`--space-*`). Cards have 24 to 32px of padding, grids a 24px gutter, sections about three gutters (72px) between them, list rows 56px. Space and thin lines separate things instead of a box around everything.
- **Depth.** A soft two-layer shadow (`--shadow-1`, `--shadow-2`) only on light cards. Solid accent surfaces (primary buttons, the dark tooltip, the hero card) and the whole dark theme have no outer shadow. A 1px hairline (about 7% ink) is used for list rows and splits, never around a card.
- **Colour.** Neutrals, one light-blue accent (`--accent-deep`, `--accent`, `--accent-soft`, `--accent-wash`) and one muted amber warning. A status is a 6px dot plus a neutral label; the only filled tinted pill is the "Waiting for you" chip of the project. "Waiting" is said once by the banner and once by that chip; counts are shown only on the Decisions tab. Colour is never the only signal: every dot, icon and chart mark has text beside it.
- **Shape.** Cards 20px, controls (buttons, inputs, tabs, nav pills) 12px, pills fully round. Chart bars, columns and matrix cells stay flat (`--chart-bar-radius`, 2px).
- **Motion.** Calm: 150 to 300ms ease-out, a 3px lift with the deeper shadow on light cards, soft hover and press on buttons, charts draw in once in about 800ms, skeleton placeholders where content loads. Under reduced motion (`prefers-reduced-motion`) the lifts, draw-ins, transitions and shimmer are off (CSS and `charts.js`).
- **Charts and matrix.** One-hue light-blue ramp for the matrix (the best cell keeps its star, an empty cell its dash), thin gridlines, tabular labels, rounded tooltip and legend.
- **Fonts and icons.** Inter and Newsreader are **vendored** (variable, latin, woff2, SIL OFL 1.1) under `static/vendor/fonts/` with their licence texts; source, version and SHA-256 are in `static/VENDORED.md`. The icons are an own set of 19 line icons (stroke 1.5, 20px in the nav, 16px inline, `currentColor`, `aria-hidden`) under `static/vendor/icons/` (MIT, own work). No CDN, no external request, the CSP stays `'self'`, no icon font, no build step and no new Python dependency.

**How to add a token.** Put the value in `web/static/css/tokens.css` (colours as plain 6-digit hex, in `:root` and, if the dark theme needs another value, in `:root[data-theme="dark"]`), use `var(--name)` in `app.css`, and add its pairs to `TEXT_PAIRS` or `LARGE_PAIRS` in `tests/test_cockpit_assets.py` (contrast is computed there). A spacing value must be one of the `--space-*` steps; a `border-radius` must be a radius token.

**How to add an icon.** Draw a 24 x 24 line icon with `stroke-width="1.5"`, `stroke="currentColor"` and `fill="none"`, save it as `static/vendor/icons/<name>.svg`, and add `<name>` to `NAMES` in `web/icons.py` (the allowlist: a name that is not in it raises, and a name is never turned into a path). In a template write `{{ icon_svg('<name>', 20) }}` (nav) or `16` (inline), next to the text it belongs to; an icon never stands alone.

**How to add a font (or change one).** Download the `woff2` (latin subset) and its SIL OFL licence text, put them in `static/vendor/fonts/`, add a row with the source URL, version and SHA-256 to `static/VENDORED.md`, and declare an `@font-face` with `font-display: swap` in `tokens.css`; use it first in `--font-body` or `--font-title` (the `--font-sans` and `--font-serif` stacks stay as the system fallbacks until the file loads). If a download is not possible, leave the row marked `NOT VENDORED: download failed in the developer environment` with the source URL and the expected file name, and comment the `@font-face` out: the tests accept both situations and the text then falls back to the system fonts (SF Pro and New York on a Mac).

**Pinned tests changed on purpose (ticket 32).** `test_cockpit_design.py`: the radius family is now 20, 12 and pill (it was 6, 10 and 14), status is a dot plus a label (it was a glyph per status), and the narrow `url()` and vendored-file checks accept the self-hosted fonts. `test_cockpit_assets.py`: `url()` is allowed only for the font files of `tokens.css` (they must exist), and new text pairs (third text colour, hero card, matrix labels) joined `TEXT_PAIRS`. `test_cockpit_v2_charts_guard.py`: the round part of a badge is its dot. `test_cockpit_v2_overview.py`: the best line has one more class (`chart-draw`). `test_cockpit_v2_pages.py`: a nav link now starts with an icon. `test_analytics_guards.py`: `vendor/` also holds the `fonts` and `icons` folders. `test_no_modeling_logic.py`: `markupsafe` (part of Flask) may be imported, `icons.py` may read its own icon files, and the new test may use `git`. The five `PLAN_CASES` pins moved to 40, `OLD_COUNT` is 50 and the test map holds cases 1 to 40. `{% set ep %}` was duplicated in `base.html`; the duplicate is gone (hygiene outside the ticket).

**Manual pass.** `tests/MANUAL_COCKPIT_POLISH.md` lists the six pages to screenshot at 1440, 1280 and 800px in light and dark, and the quality bar (hue count, first/second/third read, a label on every number, no truncation or orphans, no gradient text, glow, emoji, rainbow pills or arrows). The development container has no browser, so that pass is done by a person.

### Cockpit simple run page (ticket 34): less is more

A presentation rework with ONE small engine change (below). The flow of the work does not change: create the project, approve the plan, rounds with guidance after each round, review of the final report.

**The Run page answers four questions, in this order.** (1) Where are we: one line and one bar ("Round 2 of 5, step: models"; when the run waits, "Waiting for you: <what>, for 3 minutes" with the button inside, the only loud element). (2) What is being done in the round: one short line per idea (plain description, state done / running / to do / failed, the score as a percentage when done). (3) Who won the round: ONE card with the model in plain words, its features, the weight of each feature as flat horizontal bars from the largest, the score and the difference from the simple baseline in points. "Winner" means the best succeeded candidate of the round by the validation mean; it is not necessarily one that passes the strict `threshold_k` rule (that rule is untouched), so the card says "best of the round". (4) How it changes over time: one line chart of the best score after each round, the baseline dashed, one line per run when there are several. Scores are percentages with a short label; a metric that is not a share (RMSE, log loss) is a plain number with its name. "Run" (the whole experiment) and "round" (one cycle of ideas) are explained once, in one line.

**Tabs.** Only Run and Settings, and Results on the right when (and only when) the project is finished. Everything that was a detail page (Rounds, LLM trace, Guidance history, Bundle and predict, Compare and history, Submission and gap, Models, Features, Attempts, Report, Analytics, plus Live, Decisions and limits, All runs) is a link chip inside ONE closed `Details` section at the bottom of Run and Results; the detail pages show a "Back to Run" strip, not a second row of tabs. No route is deleted. `/run`, `/analytics` and `/submission` redirect (302). With one run the Run tab opens it directly; with two or more a "Run 2 of 3" selector appears (`?run=<id>`) and the full runs table stays under Details (at most six columns, one-word status). A project that never ran explains itself and shows a big Start.

**Controls.** Start, Pause, Stop and Resume live on the Run page and only the buttons that make sense now are shown (never started: Start; running: Pause and Stop; paused, suspended, stopped, failed: Resume; waiting: the decision buttons). A suspended or failed run says why in plain words and what to do, from `cockpit/exit.json` and `last-run.json` (for example "Claude login expired: run claude auth login in a Terminal, then press Resume"). Approve shows a three-line plan summary next to "Approve and start the run" and a link to the full plan; the guidance step shows the same four-question view for the round, a wide text box with the label above, "Send guidance" and "Continue without guidance". The page refreshes itself with htmx only while the run is running, never while it waits, so a half-written guidance text is not lost. The browser-notification button stays in the header with a one-line explanation. Settings keeps only the project setup and the audit table.

**Creating a project.** The New project card asks for the competition NAME or a Kaggle link, never the slug and never a secret. `POST /api/projects/lookup` makes the root controller run `find-competition --query=<text>` (a lookup, not a job: it needs no project folder; `LOOKUP_COMMANDS`, not `JOB_COMMANDS`); the page shows "Found: <name>" to confirm, a list when several competitions match, and plain words when nothing is found or Kaggle cannot be asked (no token, no network; a link still gives its slug). Only `kaggle.com` and `www.kaggle.com` links (`/c/<slug>`, `/competitions/<slug>`) are accepted. The query is checked twice (controller and subcommand, 200 characters at most, one line) and is one argv element. The project gets a minimal `config.toml` (slug only): standard limits and protocol, target and metric from the competition. The Kaggle client has a new read-only `search_competitions(query, limit)` (additive; the real one uses the library's competition list with its `search` argument).

**The engine step: the weights of the round winner.** At the end of every round the program computes the permutation importance of the winning attempt only, through the same `importance.compute_importance` as the manual button (same file `analytics/importance/<bundle>.json`), so the winner card shows the weights without anyone pressing anything. `analytics/` has no run-time hook and `loop/` is pinned, so the step is a delegating registry wrapper in `orchestrator/round_importance.py`, built in `orchestrator/build.py` right after `OverridingRegistry` (`build_context(..., round_importance=False)` switches it off for tests). Three transitions end a round and all fire it, while the stored state is still ITERATING: ITERATING -> ITERATING (no pause for guidance is due), ITERATING -> AWAITING_GUIDANCE and ITERATING -> REPORTING. Exact timing: the step runs BEFORE the state change is delegated, so the guidance question appears after it; on ITERATING -> ITERATING the coordinator's direction for the next round has already been written, so the step runs after that and not at the very end of the round (nothing in the result changes). The Live stage of the round includes its time. Limits: 30 seconds (checked per feature), 20 columns, 2 repeats, 2 validation partitions (`max_partitions`, a new optional keyword of `compute_importance`; the manual job keeps all folds and 3 repeats), so the weights are a little noisier and the file records the partitions and repeats used. A round cut short by consecutive failures gets no file (the wrapper needs a complete round with at least one success); a bundle that already has a file is not computed again, so a resume or a repeated call costs nothing. Any `Exception` is caught: a small `{status: "not_available", reason, features: []}` file is written and the round goes on (`PauseRequested` and the stop signal pass). A pause requested while the step runs is honoured right after it, through `check_pause` of the supervised chain. The step reads development rows only, writes nothing to the registry and never reads the holdout. Known existing behaviour kept: the manual job (and so the step) verifies the protocol of the project's FIRST cycle, so on a fork that changed the protocol the check may fail and the step records `not_available`. The weights cover the raw input columns that were measured (at most 20): a feature of `describe.json` without a weight is listed as "Used, weight not measured", a weighted column that is not in `features_used` is still shown, and derived features are listed in words only.

**Where the old pages went.** Overview is Results (and `/` is Run); the Live page is a section reachable from Run and Details (its expanded step boxes are wide, the label above the value); Models merges the same model written in different ways (for example `XGBClassifier` and `XGBClassifier gradient boosted trees`) in one row; Features has two parts, "Features used" (the full list with the weight when known) and "What each group changes" (only groups used by some attempts and not by others can be compared; it is not the full list).

**Style.** Tokens only (the history chart uses six `--series-*` tokens, light and dark, 3:1 on the chart background; the legend names the runs so colour is never the only signal), no inline style, no external URL, the CSP stays `'self'`, chart bars stay flat, motion stays inside the reduced-motion block. Manual checklist: `tests/MANUAL_COCKPIT_SIMPLE.md`.

**Pinned tests changed on purpose (ticket 34).** The three diff guards over the protected folders keep ONE shared set of declared exceptions (`EMPTY_DIFF_PACKAGES`, `KAGGLE_DECLARED_FILES`, `ORCHESTRATOR_DECLARED_FILES` in `tests/test_cockpit_finish_guards.py`): `test_cockpit_finish_guards` case 50 and `test_cockpit_v2_guards` case 45 (against origin/main) and `test_cockpit_polish_style` case 35 (against 6d07230): every protected package but `kaggle` and `orchestrator` stays empty; `kaggle` must be additive only and touch only `interface.py`, `models.py`, `real.py`, `fake.py`; `orchestrator` may differ only in `round_importance.py`, `build.py`, `importance.py`, `find_competition.py`, `__main__.py`. `PINNED['kaggle']` takes its new hash. The command-list pins keep `JOB_COMMANDS` as it was and add `LOOKUP_COMMANDS` (`test_cockpit_finish_guards.py`, `test_analytics_guards.py`); `test_no_modeling_logic.py` counts six `_spawn` calls (five before) and allows `find-competition` with the name `query_arg`. Behaviour pins moved to the new tab set, redirects and wording: `test_cockpit_v2_pages`, `test_cockpit_pages`, `test_web_app`, `test_cockpit_polish`, `test_cockpit_v2_overview`, `test_cockpit_v2_runs`, `test_cockpit_v2_waiting`, `test_cockpit_v2_live`, `test_cockpit_v2_glossary`, `test_projects_root`, `test_cockpit_design`, `test_cockpit_polish_style`. The markup-contract fixture was regenerated only for `settings.html` (the run-control ids moved to the Run page; a test proves they are all there). The test map holds the 38 cases of this ticket and the docs tests that pin the map size follow it (1..N).

## Light sandbox (`kaggle_agent.sandbox`)

Level 1 of the design (step 6): run generated code in a child process with a timeout, a minimal environment and a SHA-256 hash of the protected files. There are no containers. `Sandbox` is the small interface (one method, `run(policy, request)`) that a container implementation can replace at level 3; `SubprocessSandbox` is the standard-library implementation (POSIX only). The bundle contract and runner (step 7) are in `kaggle_agent.bundle`.

```python
from pathlib import Path
from kaggle_agent.sandbox import (
    ProtectedPath, SandboxPolicy, SandboxRequest, SubprocessSandbox,
)

policy = SandboxPolicy(
    timeout_seconds=60,  # mandatory, no default
    protected=(
        ProtectedPath("src/kaggle_agent/evaluation", Path("src/kaggle_agent/evaluation")),  # child sees a read-only copy
        ProtectedPath("data/holdout.csv", Path("data/holdout.csv"), expose=False),  # hashed, never copied
    ),
    hidden_paths=(Path("data/holdout.csv"), Path.home() / ".kaggle"),  # never passed to the child
)
request = SandboxRequest(entry_point=Path("candidate.py"), args=("--seed", "3"), diff=None)
result = SubprocessSandbox().run(policy, request)
if result.status != "succeeded":
    print(result.status, result.failure_kind, result.reason)
```

A run goes in this order: a diff that touches a protected file is rejected (`diff_rejected`) and nothing starts; the protected files are hashed and compared with `expected_hashes` when given (a difference is `protected_modified` and nothing starts); the child starts in its own process group in an empty working directory with read-only copies under `SANDBOX_PROTECTED_DIR`; on timeout the whole group is killed (`timed_out`); leftover descendants are killed after a normal exit; stdout and stderr are kept up to `max_output_bytes`; the hashes are computed again on the originals and the copies, and any change is `protected_modified` even when the child exits with 0; a non-zero exit or a signal is `crashed`.

Failure kinds. No new kind was added: `timed_out` is `timeout`, and `crashed`, `protected_modified` and `diff_rejected` are `code_error`, with the precise cause in `result.status` and `result.reason`. **Callers must check `status`, not only `failure_kind`: `protected_modified` and `diff_rejected` are integrity failures and must never be retried as code fixes, even though they map to `code_error`.** Only `crashed` is a candidate for fix retries. Nothing in this ticket enforces that on the future caller, so step 7 and the round pipeline must keep it.

| Enforced | By convention only |
| --- | --- |
| Timeout, with the child and its process group killed | The child is not told about credentials, the holdout or the registry, but a readable absolute path is still readable |
| Minimal environment built from scratch: no Kaggle, Claude or other tokens, no `PYTHONPATH`; extra variables with secret-looking names are rejected | The caller lists the protected and hidden paths correctly |
| `HOME` and `TMPDIR` inside the run folder, so `~/.kaggle` does not resolve to the real home | Generated code is expected not to look for files outside its working directory |
| Read-only copies (files `0o444`, folders `0o555`) of the exposed protected files; the holdout is never copied | Callers retry only `crashed` results |
| SHA-256 before and after on the originals and on the copies; a change blocks the run | |
| Diffs touching protected files are rejected before running; arguments and variables that mention a hidden path are refused | |
| Output limit, stdin closed, working directory removed afterwards | |

On macOS the system adds `__CF_USER_TEXT_ENCODING` to every child process (and the interpreter may add `LC_CTYPE`): these are not set by the sandbox and are not credentials, and the sandbox tests allow them as platform-added keys. The sandbox tests also do not depend on `/proc`, which does not exist on macOS.

The child runs with `python -I` (and `-B`), which ignores `PYTHONPATH` and the user site, and the environment never carries import paths. So step 7 cannot rely on the environment for imports: it must pass every import path explicitly, for example through `SANDBOX_PROTECTED_DIR` or absolute paths in the arguments.

What the light sandbox does **not** guarantee:

- the child is the same OS user as the agent: it can chmod its own copies and write to original paths it can guess (this is detected afterwards by the hash, not prevented);
- no network isolation and no filesystem isolation: any absolute path the user can read, including credential files and the holdout, is readable if the code guesses it;
- as root, permissions do not block writes;
- a process that calls `setsid` escapes the group kill;
- on a Mac without containers the isolation is partial; real isolation needs level 3;
- diff parsing reads the paths declared in headers only.

## Bundle contract and runner (`kaggle_agent.bundle`)

Step 7 of the design, level 1. A bundle is a folder with the code, the declared dependencies and two entry points, `fit(train)` and `predict(bundle_id, X)`. `BundleRunner` is fixed code that runs it in a child process through `kaggle_agent.sandbox` (the only way a process is started) with the policy timeout, and implements the `Candidate` interface of the evaluation engine, so the frozen engine scores a bundle without changes. The bundle never reports a score: the parent computes every metric from the validated predictions.

Layout of a bundle folder:

```
my_bundle/
    bundle.json   {"bundle_id": "B1", "dependencies": ["pandas"],
                   "entry_points": {"fit": "model:fit", "predict": "model:predict"}}
    model.py      def fit(train): ...   def predict(bundle_id, X): ...
```

`fit(train)` gets a DataFrame with the features and the target column (training rows only) and returns nothing; `predict(bundle_id, X)` gets a DataFrame without the target column and returns one prediction per row. `fit` and `predict` run in two different child processes, so nothing kept in memory survives between them: `fit` saves the trained model under the directory in the environment variable `BUNDLE_MODEL_DIR` (any file format, pickle included, because only the bundle code in the child reads it) and `predict` loads it from the same directory. The signatures `fit(train)` and `predict(bundle_id, X)` and the manifest did not change. A bundle that keeps its model only in a module global now fails with `code_error` in the predict process. `load_bundle(folder)` rejects a folder with a missing or invalid manifest, without `fit` or `predict` (checked with `ast`, the code is not imported), with a path or link that escapes the folder, or with a static import of a third-party library that `dependencies` does not declare (a heuristic: dynamic imports are not seen; declared dependencies are not installed, that is level 2). The folder hash reuses the sandbox hashing helper.

```python
from pathlib import Path
from kaggle_agent.bundle import BundleRunner, load_bundle, score_bundle
from kaggle_agent.sandbox import SandboxPolicy, SubprocessSandbox

loaded = load_bundle(Path("my_bundle"))
runner = BundleRunner(
    SubprocessSandbox(), SandboxPolicy(timeout_seconds=120), loaded,
    target_column="y", input_kind="labels",  # the prediction kind of the metric
)
outcome = score_bundle(engine, runner, frame, attempt_id="A1", execution_id="E1",
                       config={}, data_hash="...")  # engine: a frozen EvaluationEngine
print(outcome.execution.outcome, outcome.execution.failure_kind)
```

Data passing. `fit_predict` (what the frozen engine calls) is `fit_model` then `predict_with_model`, two sandbox calls: the `fit` stage stages a temporary folder with `train.csv` (features and target of the training rows), the dtypes and a copy of the bundle, runs `python -I -B child.py STAGING fit` and copies the saved `bundle/model/` out; the `predict` stage stages `x.csv` (features of the rows to predict, no target column) and a copy of the model, and runs `... predict` in a fresh process. Both folders are removed afterwards. The folder hash ignores a top-level `model/` folder (it equals the sandbox `hash_path` for folders without one), so a persisted model never triggers `folder_changed`. Validation and holdout labels stay with the engine: they are never staged, never in the environment, and the tests prove it for the staging folder, the working directory, the environment and the captured output on both paths. Because the child starts with `python -I`, which ignores `PYTHONPATH`, the child script (`bundle/child.py`) adds the staged copy of the bundle to `sys.path` itself. Predictions come back as JSON, never pickle.

Validation before scoring: one value per row, no null; finite numbers for `values`, `scores` and `probabilities` (within [0, 1] for the last); scalar labels of one kind for `labels`. For `probabilities` and `scores` a rectangular matrix is also accepted (multiclass): one row per input row, the same width of at least 2 in every row, finite numbers, and for `probabilities` each cell within [0, 1] and each row summing to 1 within 1e-6. `values` and `labels` stay one-dimensional. Anything else is `malformed_predictions`. The engine scores a matrix as it is (`log_loss` works); multiclass `roc_auc` and `average_precision` are NOT supported, because the frozen metric spec allows no `multi_class` or `labels` parameter and adding it means editing `evaluation/` and changing the hash of every frozen protocol (a decision for the lead): such a run is a recorded failure with `sandbox_status` `scoring_error`.

Failures become a failed `ExecutionRecord` (`score_bundle` catches `BundleRunError` and a `ValueError` of the metric; a protocol hash problem and a `ValidationError` still propagate):

| Cause | `resources.sandbox_status` | `failure_kind` | Retry as code fix |
| --- | --- | --- | --- |
| time limit | `timed_out` | `timeout` | no |
| exception, non-zero exit | `crashed` | `code_error` | yes |
| wrong length, NaN, null, invalid matrix, wrong type | `malformed_predictions` | `code_error` | yes |
| the metric cannot score the predictions (e.g. multiclass `roc_auc`) | `scoring_error` | `code_error` | no |
| protected file changed (before or during the run) | `protected_modified` | `code_error` | never retried |
| diff touching protected files | `diff_rejected` | `code_error` | never retried |
| bundle folder changed since registration | `folder_changed` | `code_error` | never retried |

`protected_modified` and `diff_rejected` are integrity failures: they map to `code_error` only because no new kind exists, and are never retried as code fixes (`resources.retryable` is False). The runner protects its own package and the evaluation package (named `kaggle_agent/bundle` and `kaggle_agent/evaluation`) next to the caller's protected paths, and takes the hashes when it is built: it passes them as `expected_hashes` on every run, so a protected file edited after that blocks the run before the child starts. A caller path with the same name and the same location is kept once; the same name with another location raises `BundleError`. `register_bundle` stores the `BundleRecord` (id, folder hash, reference, schema) and `attempt_with_bundle` sets `Attempt.bundle_id` (the bundle must be stored before the attempt). The evaluation package is unchanged, so its code hash is unchanged.

## Role agents (`kaggle_agent.agents`)

The five roles (coordinator, data, feature engineering, modeling, reviewer) as prompts with a typed input and a typed output on `LlmClient`. Each role has a typed input made of summaries (`DataSummary`, `RegistrySummary`, ...: numbers and short text, never labels, holdout data, credentials, paths or the registry), a typed output that reuses the proposal types (`CoordinatorOutput` with `ShortPlan` and `GoalCriteria`; `DataFindings`; `Attempt` for feature engineering and modeling; `ReviewerReport`), a `build_<role>_prompt` and a `run_<role>` function. `run_<role>` calls `LlmClient.ask` with the role and a purpose, validates the output, and relies on the client for retries (`rejection_reason`) and rate limits. Invalid output after the retries raises `RoleRejectedError` (role, attempts and the sanitized reason; never the model text). The model is the caller's choice (`model=` argument).

- Roles do not call or import each other: the caller passes the output of one role to the next (the pipeline is a later step).
- The reviewer writes text only: the model fills `ReviewerNotes(text)` and `run_reviewer(..., report_id=...)` builds the `ReviewerReport` with the given id, the round of the input and the date. No field of it can decide anything.
- **Run limits.** `CoordinatorInput`, `FeatureEngineeringInput`, `ModelingInput` and `ReviewerInput` have an optional `limits: RunLimits` (default `None`, omitted from `to_dict` when `None`, so old stored inputs and traces parse and read as before). `RunLimits` holds `rounds`, `candidates`, `stagnation_k`, `fix_retries`, `current_round` (0 is planning and the baseline, n is round n), `threshold_k`, `validation_scheme`, `repetitions`, `allowed_libraries` and the derived `significance_rule` (an improvement counts only if the mean paired difference exceeds `threshold_k` times the baseline dispersion). The loop builds it with `loop.role_limits(ctx, current_round)` from the cycle's stored `Cycle.parameters` (falling back to `ctx.limits`) and from the frozen protocol, so a resumed cycle sends the same values. When `limits` is set the prompt gets a short note: plan only for the given rounds and candidates, fit tuning inside them, never plan beyond the last round, use only the listed libraries. Without `limits` the prompt is byte-identical to the old one.
- **Allowed libraries.** One list, `proposals.ALLOWED_LIBRARIES`: numpy, pandas, scikit-learn, xgboost, lightgbm and catboost. The writer checks (`writer.DEFAULT_DEPENDENCIES`), the writer prompt and the role prompts all read it (a configured `runtime.allowed_dependencies` reaches the writer and the roles together). The boosting libraries are used through their scikit-learn-compatible classes `XGBClassifier`, `LGBMClassifier` and `CatBoostClassifier`; the prompts add the bundle rules (catboost `allow_writing_files=False`, model files only under `BUNDLE_MODEL_DIR`, explicit thread counts `thread_count`/`n_jobs`, explicit seeds), generated from `proposals.LIBRARY_APIS` and `LIBRARY_RULES`, so a library removed from the list loses its text. torch, tensorflow and anything else not listed are not allowed: a bundle that imports them is rejected by `load_bundle` or `check_bundle`.
- **CatBoost isolation.** A bundle that forgets `allow_writing_files=False` still runs: CatBoost writes `catboost_info/` into the working directory of the sandbox child, a temporary `work/` folder that is removed with the run. The registered bundle folder, the copied model folder and the caller's working directory stay clean (`tests/test_bundle_libraries.py`).
- Known limits: the limits and library guidance is advice in the prompt, not a validator (a plan that says 'Round 4 onward' in a 3-round cycle is accepted); explicit seeds and thread counts are asked, not enforced; the versions of xgboost, lightgbm and catboost are not recorded in the protocol hash (the evaluation engine records only pandas, numpy and scikit-learn, and `evaluation/` is frozen).
- Feature engineering and modeling get their `id` from the caller (`candidate_id` in the input), not from the model.
- Every call writes a `RoleTrace` (typed input and output, outcome, link to the `llm_calls` row). Feature engineering and modeling return a `CandidateRoleResult` with a `PendingTrace`: register the attempt, then call `record_trace(registry, result.trace, candidate_id=attempt.id)`. Nothing is written for a successful candidate call until you do. A failed or rejected call is always traced at once, with no candidate and no output.
- The helpers store the `llm_calls` rows themselves (the trace needs their id). Do not also build the client with `on_call=functools.partial(record_call, registry, ...)` for the same registry: that is refused with `RoleConfigurationError`. Other wrappers (a lambda, a custom function) are not detected and would store every row twice.

```python
import tempfile
from datetime import datetime, timezone

from kaggle_agent.agents import (
    AttemptDigest, ColumnSummary, DataInput, DataSummary, FeatureEngineeringInput,
    DataFindings, RegistrySummary, TraceContext, record_trace, run_data, run_feature_engineering,
)
from kaggle_agent.llm import FakeLlmClient, Reply, ToolPermissions, valid_attempt_json, valid_plan_json
from kaggle_agent.proposals import Round, ShortPlan
from kaggle_agent.registry import Cycle, SqliteRegistry

registry = SqliteRegistry(":memory:")
plan = ShortPlan.from_json(valid_plan_json())
registry.add_cycle(Cycle(id="C1", plan=plan, iterations=10, stagnation_k=3, state="ITERATING"))
registry.add_round("C1", Round("R1", ("task",)))
context = TraceContext("C1", "R1")
permissions = ToolPermissions(working_dir=tempfile.gettempdir())
summary = DataSummary(100, "y", (ColumnSummary("age", "int64", 0.1, 40),))

# a one-step role: the call and its trace are written together
reply = '{"profile": "100 rows", "quality_issues": [], "leakage_hints": [], "proposed_cleaning": []}'
findings = run_data(FakeLlmClient([Reply(reply)]), registry, context,
                    DataInput(summary, "profile the data"), permissions)
assert isinstance(findings, DataFindings) and len(registry.list_role_traces("C1", role="data")) == 1

# a role with a candidate: the trace is written after the attempt is registered
role_input = FeatureEngineeringInput("A1", plan, findings, "add features", RegistrySummary())
result = run_feature_engineering(FakeLlmClient([Reply(valid_attempt_json(id="ignored"))]),
                                 registry, context, role_input, permissions)
assert result.output.id == "A1" and registry.list_role_traces("C1", role="feature_engineering") == []
registry.add_attempt("C1", result.output, "fingerprint-A1")
record_trace(registry, result.trace, candidate_id="A1")
assert registry.list_role_traces("C1", role="feature_engineering")[0].candidate_id == "A1"
```

Known limits of the roles: the prompts, `PURPOSES` and the shape of the inputs are provisional until the round pipeline; the output contract was not measured with the real model (no Claude call here), so first-try rejections may still happen; the coordinator covers plan, tasks and goal criteria but not yet the final report; nothing stops a caller from putting sensitive data in a free-text field of a summary (the guarantee is by structure); a trace of a successful candidate call that is never committed with `record_trace` cannot be repaired later (traces are append-only).

## Round pipeline and guidance (`kaggle_agent.loop`, `budget`, `review`)

The autonomous cycle (design sections 2 and 11, step 9, level 1) is fixed code. `CycleMachine` in `loop` runs the states of the design (`PLANNING`, `AWAITING_PLAN_APPROVAL`, `SPLITTING`, `BASELINE`, `ITERATING`, `AWAITING_GUIDANCE`, `REPORTING`, `AWAITING_REVIEW`, `STOPPED`) and saves `Cycle.state` in the registry after every transition. All progress inside a state is derived from the registry (`CycleView`), so a crash, a suspension or a rate limit resumes from the saved state without losing work and without repeating a finished step; a cycle in `STOPPED` is inert. `run()` returns a `CycleOutcome`: `stopped`, `waiting` (the lead has not answered: there is never an implicit approval) or `suspended` (rate limit, quota, CLI failure or a rejected coordinator, state intact).

**A round.** The coordinator sets the tasks (it reads a compact `RegistrySummary`, the reviewer reports and all the guidance). For each of C candidates the loop runs the data role, feature engineering and modeling (the loop passes the outputs between them; roles never call each other), asks the `BundleWriter` for a bundle, loads and registers it, adds the attempt and then writes the deferred traces of the two candidate roles with `candidate_id` set. The bundle runs through the runner and the frozen evaluation engine; every run is an execution record. A code error is fixed inside the same attempt (the writer gets a `FixRequest`, each fix is a new bundle) up to the cap, then the attempt is closed `failed` with `code_error`. A timeout closes `failed(timeout)`; `protected_modified`, `diff_rejected` and `folder_changed` are never retried. An invalid or duplicate proposal goes back to the roles with the rejection reason; after the cap on consecutive rejections the candidate is recorded as an inconclusive placeholder (an exploratory attempt with one `inconclusive` execution whose reason starts with `no valid proposal after`). Then the reviewer writes its report (never a gate: a fixed-code report replaces a rejected one), one paired comparison per round is recorded (the best candidate against the best so far; the baseline attempt for round 1), and the stop rules run in a fixed priority: target (the goal criteria of the frozen protocol, all met on validation), cap on consecutive failed attempts (fires at once, mid-round), N, K. A stop goes to `REPORTING`, which only calls an injected hook (the report itself is step 11).

**Setup round.** The planning and baseline traces and the baseline attempt belong to a setup round `<cycle>-R0`, created at start and excluded from N, K and M. Iteration rounds are `<cycle>-R1`, `-R2`, ... and ids are deterministic (`<round>-c2`, `<candidate>-b1`, `<candidate>-b1-f2`, `<candidate>-e3`, `<round>-rep`, `<round>-g`).

**Parameters.** `budget.CycleLimits`: N rounds (default 5), C candidates (3), K rounds without real improvement (2), M rounds in a row without a pause for guidance (1), fix retries per attempt (3), cap on consecutive failed attempts (3) and cap on consecutive rejected proposals per candidate (3). The defaults are provisional and configurable. N, K and the fix cap live in the dedicated `Cycle` fields; C, M and the two caps are stored once on the cycle (`Cycle.parameters`, written by the machine at the first start), and a resumed run always uses the stored values: the injected limits are only a fallback for a cycle that has none. A pause for guidance is due after every M-th round, also after the last one (the guidance then feeds the next cycle).

**Guidance.** At `AWAITING_GUIDANCE` the injected `LeadInput` answers with `LeadResponse`: `continue` (also an input), `guidance` (recorded with `add_guidance`, which also creates the `Suggestion`, id `<round>-g`, and read by the coordinator in the next round) or `protocol_change`. A protocol change is not guidance: the pipeline refuses it and tells the lead through `notice` that it needs a new plan approval. `None` means no answer yet. The plan is approved through `plan_decision` (`Approve` freezes the protocol once, on the transition to `SPLITTING`; `Revise` goes back to `PLANNING`) and the report through `review_decision`.

**Open interfaces.** Bundle production is an open interface, not a feature: `BundleWriter` gets the attempt and the role outputs and must write a folder that satisfies the bundle contract. Only `FakeBundleWriter` (a minimal valid bundle) exists. **A Claude-driven code writer and real command or file input for the lead are not built: they need tools and a workspace and belong to step 12. Until then the cycle runs only with fakes, and this is an open question for the lead.**

```python
from kaggle_agent.loop import CycleContext, CycleMachine, FakeBundleWriter, RoleSet
from kaggle_agent.review import SimulatedLead

# registry, engine, frame, data summary, roles (client_roles(...) or fake callables), a runner
# factory (LoadedBundle -> Candidate) and a clock are injected; nothing external is touched
# (tests/loop_helpers.py `make_setup` builds a complete fake setup):
#     ctx = CycleContext(registry=..., cycle_id=..., engine=..., frame=..., data_hash=...,
#                        data_summary=..., roles=RoleSet(...), writer=FakeBundleWriter(),
#                        runner_factory=..., lead=SimulatedLead(), workspace=..., now=...)
#     outcome = CycleMachine(ctx).run()      # CycleOutcome(status='stopped', state='STOPPED', ...)
```

Known limits of the pipeline:

- A crash between `add_attempt` and the writing of the two candidate traces leaves that candidate's feature engineering and modeling traces absent (the pending traces live in memory); nothing is repeated and the cycle goes on.
- The placeholder convention (outcome plus reason prefix) is conventional; placeholders use up an iteration number in the registry, which is harmless because N counts rounds. Orphan bundle records of rejected proposals stay in the registry.
- The change requests of a `Revise` are kept in memory until the plan is approved. After a resume the data findings given to a fix request are rebuilt from the traces, if present.
- Roles must leave a trace for the coordinator (the real ones do): the loop reads it to know that a call happened and what tasks it set. When the protocol has no goal, the reviewer is shown "beat the baseline" as a stand-in goal.
- The defaults, the prompts and the sizes of the summaries are provisional and not measured with a real model. The tests run on fakes and were not run on macOS (they avoid platform-specific paths by design).

## Final report and pipeline (`kaggle_agent.pipeline`)

Step 11 of the design, level 1. After a cycle stops the `pipeline` package finishes the work. `run_pipeline(ctx, pctx)` runs the unchanged `CycleMachine` and installs one hook, `Hooks.report`, unless the caller already set one (then the caller's hook is used and nothing else changes). `start_cycle(registry, id, plan, limits, project_id=None, from_suggestion=None)` creates the cycle in `PLANNING`.

**Flow at `REPORTING`**, each step idempotent and driven by the registry and the output folder, so a crash resumes without a second holdout read or duplicate records:

1. choose the bundle: `CycleView.reference()`, the best so far (none if every candidate failed);
2. persist it: fit on the development data only (never the holdout) with the seed the engine uses for the holdout, and write `<out>/persisted/<bundle_id>/` with `code/` (a copy of the bundle), `model/` (what `fit` saved under `BUNDLE_MODEL_DIR`) and `persisted.json` (ids, hashes of the code and of the model, seed, protocol, protocol hash, data hash, metric, validation mean and dispersion); `load_persisted` refuses a changed code or model file and names it; a valid copy is reused;
3. link it to the chosen attempt: the artifact `pipeline:<persisted dir>` is appended to the last execution of the attempt with `Registry.add_execution_artifact` (the convention `kaggle_agent.web.views` already reads, so the attempt page shows the reference instead of "no pipeline yet"); it is written as soon as the persisted bundle is valid, also if the holdout later fails;
4. evaluate the holdout once: the engine opens the one session, reads the holdout and scores `PersistedModelCandidate` (predict from the stored model, features only). Whatever happens a `HoldoutOutcome` is recorded: `succeeded` (score, rows), `failed` (a failure kind and a one-line reason, never raw stderr: a crash, malformed predictions, a changed protocol hash, a session error) or `skipped` (`no usable attempt`, no session is opened). A crash after the session opened but before the outcome was written is recorded as `failed` with `interrupted before an outcome was recorded` and the holdout is never read again;
5. derive and store the suggestions, build and store the report (`Registry.add_final_report` and `<out>/reports/<cycle>.md`), once.

**Report fields** (`FinalReport`, read back with `get_final_report` and `FinalReport.from_dict`): cycle, stop reason, metric and direction, protocol hash, the chosen bundle (attempt, bundle, hypothesis, frozen-protocol validation mean and dispersion, executions), the baseline score, the holdout outcome, every round (tasks, reviewer text, candidates with outcome, score and failure kind, comparison, any guidance), what worked, failure counts by kind, the suggestions (id and text), the persisted folder and the reproduce command. `render_text` gives a Markdown form.

**Suggestions** are derived by fixed code, with no model call, ids `<cycle>-sg-<kind>`: `stop` (a different text for stagnation, rounds used up, target reached, failure cap), `failures` (the most frequent failure kind, if it occurred at least twice), `holdout` (a failed holdout run with its reason, or a holdout worse than validation by more than the validation dispersion), `guidance-r<n>` (a lead guidance after round n that the next round did not turn into a real improvement, quoted). The guidance itself is already stored as a suggestion by `add_guidance` and is listed, not duplicated. The thresholds are provisional.

**Commands.**

```bash
python -m kaggle_agent.pipeline reproduce --persisted DIR --db registry.db --data data.csv
python -m kaggle_agent.pipeline predict --persisted DIR --input x.csv --output predictions.json
```

- `reproduce` verifies the hashes of the persisted bundle (the only place where the stored `model/` is checked, by hash), opens the registry read-only, rebuilds the protocol, checks it against the frozen hash and re-runs the frozen-protocol validation with a real `BundleRunner`, then compares the mean with the metric in the report: exit 0 and both values printed if they are equal within 1e-9, non-zero with a reason otherwise. **What it proves:** the metric is retrained from the persisted bundle *code*, partition by partition (fit and predict in separate processes, a fresh temporary model each time). It does not use the stored `model/`, which was fitted on the whole development set and belongs to no partition. So it shows that the stored code, protocol and data give the reported metric, not that the stored trained model does; a changed `model/` makes it fail only through the hash check. A different CSV shows up as a different metric (the `data_hash` in `persisted.json` is shown, not verified).
- `predict` is the command that uses the stored model: it runs only the predict stage on `model/` in a fresh process and writes a JSON list, never pickle.
- The holdout is read once per cycle, so neither command re-reads it: the holdout score is read from the registry, not recomputed.

```python
from kaggle_agent.pipeline import PipelineContext, run_pipeline, start_cycle
from kaggle_agent.pipeline.fake import FakeModelStore

# with the loop fakes (tests/loop_helpers.py `make_setup`) and a fake model store:
#     store = FakeModelStore()
#     pctx = PipelineContext(out_dir, lambda loaded: store)          # BundleRunner in production
#     result = run_pipeline(ctx, pctx)       # PipelineResult(outcome=stopped, report=FinalReport)
#     result.report.holdout, result.report.suggestions, result.report.reproduce_command
```

Known limits of the pipeline: a suggestion links a new cycle to its origin (`start_cycle(..., from_suggestion=id)` calls `link_cycle`) but does not carry over the best model or the history; spawning the next cycle by itself is the orchestrator of step 12. Level 1 does not generate the end-to-end pipelines with data loading and submission: the persisted bundle with the two commands is the deliverable. Fit and predict in two processes roughly double the evaluation time (each imports pandas). The persisted model files are bundle-defined: only bundle code in the child reads them, the parent checks a hash, and a bundle may still load untrusted bytes (the level 1 risk of the design). A resume on another machine without the output folder fits the model again. A crash between the holdout read and the write of its outcome uses up the single holdout session of that cycle. Nothing was run on macOS here: run the real-subprocess tests there (`tests/test_pipeline_command.py`, `tests/test_bundle_persistence.py`).

## Bundle writer (`kaggle_agent.writer`)

Step 12 of the design, part 1, level 1. `ClaudeBundleWriter` implements the open `loop.BundleWriter` interface with Claude: `write(BundleRequest)` returns the folder of a verified bundle. The orchestrator, the command line, the lead input file and the real Kaggle submission are the second part (see "Running a competition").

```python
from kaggle_agent.llm.real import RealClaudeClient
from kaggle_agent.writer import ClaudeBundleWriter, WriterTask

# summary: the DataSummary of the development data (schema only, no rows, no labels)
task = WriterTask(target="y", metric="accuracy", direction="maximize", input_kind="labels", summary=summary)
writer = ClaudeBundleWriter(client, registry, cycle_id, workspace_root, task, max_repairs=2)
folder = writer.write(request)   # a verified bundle folder, or a BundleError / LlmError
```

`client` is an `LlmClient` that does not record to `registry` itself; `workspace_root` is where the staging directories are created and removed; `protected` defaults to the `bundle` and `evaluation` packages; `model`, `allowed_dependencies` and `limits` are optional. Known limit: the final Claude message is ignored (the files are the output), and a bundle that passes the static checks can still crash at run time, which the loop's fix path handles.

- **Prompt.** Built by a pure function from the role outputs and the attempt (hypothesis, rationale, what changed, measure, data findings), the schema of the development data (`DataSummary`: columns, dtypes, missing share, distinct values; never rows or labels), the target, the metric, its direction and the prediction kind, and the bundle contract: `fit(train)` and `predict(bundle_id, X)`, the model saved under `BUNDLE_MODEL_DIR` and loaded in another process, JSON-only predictions (1-D or a probability matrix), `bundle.json` with the requested `bundle_id`, the allowed imports. The writer gets no DataFrame, engine or holdout accessor.
- **Tools.** Claude gets exactly `Read`, `Write`, `Edit` and `Glob` (`WRITER_TOOLS`), no Bash and no network tool, in a fresh staging directory under `workspace_root`. No tool runs code, so the bundle is never executed by the writer.
- **Verification and repairs.** After every turn the writer checks the staged bundle with `load_bundle` (manifest, entry points, links, undeclared imports) plus: the manifest `bundle_id` equals `request.bundle_id`, every dependency is allowed (default numpy, pandas, scikit-learn), no `model/` folder, caps on files and bytes. On a failed check it makes a repair turn that carries the exact check error, at most `max_repairs` (default 2, so at most 3 Claude calls); then `InvalidBundleError`. Only a verified bundle is copied to `request.folder`. The writer never runs the evaluation and never touches the holdout.
- **Fix requests.** With `request.fix` the prompt adds the previous bundle code (`bundle.json` and `.py` files, capped) and the failure reason, and asks for a corrected bundle under the new id. The previous bundle is looked up in the registry first (the `reference` of its `BundleRecord`) and, only if there is no usable record, in the sibling folder `request.folder.parent / previous_bundle_id`; `PreviousBundleError` if neither is readable. The old folder is only read, never modified.
- **Errors and the loop.** Every writer error is a `bundle.BundleError`, so the loop maps it as before: a rejection in the propose phase, bounded fix retries then a non-retryable failed execution (`invalid_fix_bundle`) in the fix phase. `loop/` is not edited. A Claude error (`LlmError`: rate limit, quota, CLI failure) propagates unchanged, so the cycle is suspended and can be resumed. A write outside the staging directory or to a protected path is a `WorkspaceViolationError`, detected at once and not repaired; it is treated by the loop as a rejection or a fix failure, not as a stop.
- **Isolation limits.** Confinement relies on the CLI flags and the working directory. After each turn the writer compares hashes of the protected paths (the `bundle` and `evaluation` packages), of everything under `workspace_root` outside the staging directory and of `request.folder`. This is best effort: a write elsewhere on disk, or a read outside the workspace, is not detected without an OS sandbox. How the real CLI behaves with `Write` outside its directory is not verified: the manual test below should confirm it.
- **Recording.** Every Claude call of the writer becomes an `llm_calls` row (tokens, model, outcome), also when it fails. The purpose reads `bundle writer: <bundle_id> turn <n> prompt <hash12>`, where the hash is the first 12 hex characters of the SHA-256 of the prompt; the writer also keeps the full hashes in its `calls` list. The client must not also record to the same registry (`WriterConfigurationError`). The dollar cost of the writer calls is NOT recorded (`CallRecord` and the `llm_calls` table have no cost field); tokens, model and prompt hash are recorded. Adding cost needs a follow-up decision.
- **Tests.** All run without network with a scripted fake Claude (`tests/writer_helpers.py`); a valid written bundle is scored by the real `BundleRunner` in a subprocess under a frozen protocol. One MANUAL test, `tests/test_writer_manual_claude.py`, runs the real Claude on a toy dataset and is skipped unless the environment variable `KAGGLE_AGENT_RUN_CLAUDE=1` is set (it spends subscription quota).

## Running a competition (`kaggle_agent.orchestrator`)

Step 12 of the design, level 1. One command line runs a tabular Kaggle competition end to end. The lead decides through a file, and the submission is sent only on the lead's explicit command after the review.

**Install.** `python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'`. Python 3.12 or newer, and pandas, numpy, scikit-learn, xgboost, lightgbm and catboost must be importable by the interpreter (the bundles run with `python -I`); all are pinned with `==` in `pyproject.toml` (xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10; wheels checked for macOS arm64, Linux x86_64 and aarch64, Python 3.12 and 3.14). xgboost and LightGBM need the OpenMP runtime: on macOS `brew install libomp` if it is missing, on Linux the system `libgomp` (`libgomp.so.1`, package `libgomp1` on Debian and Ubuntu). A machine without it cannot import lightgbm, and the lightgbm bundle test is then skipped with the import error as reason (this is the case of the Linux container used for development). catboost, scipy, matplotlib, graphviz and the other transitive dependencies come in with `pip` and are not pinned individually. `six` is an explicit pin (`six==1.17.0`) because `kaggle==2.2.4` imports it at import time without declaring it, so `import kaggle` fails in a clean virtualenv without it.

**Credentials** (nothing secret goes into the configuration; a key that looks like a secret is refused). Kaggle: `KAGGLE_USERNAME` and `KAGGLE_KEY`, or `~/.kaggle/kaggle.json`, or the access token, as in the Kaggle client section. Accept the competition rules on the Kaggle site first. Claude: the `claude` CLI logged in with the subscription (as in the Claude adapter section).

**Configuration** (`config.toml`, strict: an unknown key, a wrong type or a direction that contradicts the metric is an error that names the key):

```toml
[competition]
slug = "titanic"
target = "Survived"              # or "from_submission_spec" (the 2nd column of the sample submission)
metric = "accuracy"              # or "from_competition_info" (refused if the text is ambiguous)
# direction = "from_metric"      # or "maximize" / "minimize"
# train_file = "train.csv"  test_file = "test.csv"

[project]
folder = "runs/titanic"          # relative to the config file

[limits]                         # N rounds, C candidates, K stagnation, M pause, fix retries
rounds = 3
candidates = 2
stagnation = 2
pause_every = 1
fix_retries = 1

[protocol]                       # optional; defaults: random 5-fold, random holdout 20%, seed 0
seed = 0

[models]                         # optional model name per role (coordinator, data, feature_engineering,
# modeling = "claude-sonnet-5-5" #   modeling, reviewer, writer)

[runtime]                        # bundle_timeout, writer_max_repairs, wait_seconds, poll_interval
wait_seconds = 600
```

**The seed plan.** The plan stored on the cycle is generated from the configuration, not by the coordinator. Its baseline text is `simplest sensible model for <metric> on <target>`, taken from `competition.metric` and `competition.target` (there is no separate key). The baseline attempt is built from that text (`Baseline: simplest sensible model for accuracy on Survived`), not from the coordinator's plan that the lead approves; the approved plan is the coordinator's output, which `start` and `status` print from its role trace.

**The lead file.** `lead.toml` in the project folder (or `[lead] file`). The program never edits it; it is read again at every call, so you can edit it while the cycle waits. `lead.example.toml` shows the keys. A missing file or table means "keep waiting"; an invalid file is exit code 12 and changes nothing.

```toml
[plan]                    # asked at plan approval
decision = "approve"      # or "revise", with: text = "what to change"  and  plan = 1 (1, then 2, ...)

[guidance]                # asked after each round; addressed to the round it answers
round = 1
action = "guidance"       # or "continue"
text = "try target encoding"

[review]                  # asked after the final report
decision = "accept"
```

Entries are addressed (guidance to a round, a revision to a plan number), so a stale entry left in the file is ignored with a notice and never applied twice. There is no `submit` key: an unknown key is an error, and nothing is ever submitted from the file.

**Step by step.**

1. `python -m kaggle_agent.orchestrator start --config config.toml` downloads the data, creates the project and the cycle, plans, and stops waiting for the plan approval (exit 10). A second `start` on the same project creates nothing.
2. Fill `[plan]` in `lead.toml`, then `resume`. The cycle runs the rounds and waits after each one for `[guidance]`.
3. Fill `[guidance]` for the round being asked, then `resume`, until the cycle waits for `[review]`. The final report is in `out/reports/<cycle>.md`.
4. Fill `[review]` with `accept` and `resume`: the holdout is read once, the report and the persisted bundle are written and the cycle is STOPPED (exit 0).
5. `status` at any time (no network, no Claude) prints the state, round i of N, the best score, the pending question with the exact table and keys to fill, the lead file path, the notices and report paths, and the submissions.
6. `submit --config config.toml` is a dry run: it builds the file from the persisted bundle's stored model (the `predict` command, never pickle), validates it against the competition's submission spec and prints the file, sha256, rows, columns, message, chosen bundle with validation and holdout scores and the daily limit left. It sends nothing, writes no marker and no registry row.
7. `submit --config config.toml --confirm-submit` sends it, waits (bounded by `runtime.wait_seconds`) for the public score, records the submission and the score in the registry and adds a `Submission` section to the Markdown report; the web interface shows it on the cycle page. If the wait times out (exit 23) run the same command again: it waits again and never sends twice.

**Resume.** After a Claude quota or rate limit (exit 11, the message gives the reason and the reset time when known), an expired Claude login (also exit 11: the message says to run `claude auth login` in a normal Terminal, then `resume`), a crash (exit 13, the registry is intact) or while waiting for the lead (exit 10), run `resume`. Completed calls and records are not repeated. A changed competition, target, metric, protocol or data is refused; model names and timeouts may change. Resume makes no Kaggle call.

**Exit codes.** 0 finished (or dry run or submitted); 10 waiting for the lead; 14 paused by the DS from the page at a safe checkpoint (`resume` continues); 15 interrupted by a stop (SIGTERM, `resume` continues); 11 suspended (quota, rate limit or an expired Claude login: run `claude auth login`, then `resume`); 12 lead file invalid; 13 crash, run `resume`; 2 usage or configuration error; 1 other error. `submit`: 20 the review is not accepted yet; 21 the submission file is invalid; 22 daily limit reached; 23 sent, score still pending; 24 a previous send may have reached Kaggle.

**The pending marker (exit 24).** Before sending, `out/submissions/<cycle>.pending.json` is written atomically in state `sending`; after the registry row it becomes `recorded`. If a run stopped in between, a `sending` marker without a registry row makes `submit --confirm-submit` refuse: check the Kaggle submissions page by hand. If the file did not arrive, delete the marker or pass `--assume-not-sent`. If it arrived, do not send again. The program never resends by itself. Residual risk: a lead who passes `--assume-not-sent` without checking, and a crash between writing the marker and the send (a false positive that costs one manual check).

**Where things live** (under the project folder): `registry.db` (SQLite registry), `data/`, `workspace/` (bundle staging), `out/reports/<cycle>.md`, `out/persisted/<bundle>/` (the deliverable, usable with `python -m kaggle_agent.pipeline reproduce|predict`), `out/submissions/<cycle>.csv` and its marker, `lead.toml`, `NOTICES.txt`, `lead-ledger.json` (plan revisions already applied), `project.json`.

**Manual real test** (never run by pytest). `KAGGLE_AGENT_RUN_REAL=1 .venv/bin/pytest -q tests/test_orchestrator_manual_real.py` runs `start` and then an accepted cycle with a dry-run `submit` on titanic with N=1, C=1. It needs the credentials above and the accepted rules. Expected cost: about 10 to 15 Claude calls (the five roles, the writer with its repair turns, a reviewer) of roughly 7k input tokens each, so on the order of 100k to 200k tokens of subscription quota; this is an estimate to be confirmed by the first manual run, and the dollar cost of the writer calls is not recorded. A real confirmed submission is a manual step: after the dry run, `submit --config config.toml --confirm-submit` (it uses one of the daily submissions).

**Known limits.** The submission is predicted by the model fitted on the development data only, not retrained on development plus holdout, because the persisted model is the one validated and scored on the holdout; this can cost some leaderboard score. The submission builder supports competitions whose sample submission is an id column plus prediction columns whose width matches the model output; others are refused with a message. The metric from the competition page is a keyword match and refuses anything ambiguous. A "continue" guidance answer and a plan "approve" are not recorded as separate registry rows (the loop records guidance, the frozen protocol and the state; plan revisions are kept in `lead-ledger.json`). Level 1 only: web input is only the basic set of the cockpit (ticket 27), no budget in money or time, no ensembling across bundles and one competition per project folder. The writer's isolation is best effort, and nothing was run on macOS here: run the tests that start real child processes there.

## Deliverable and traceability

The output of every cycle is an end-to-end Python pipeline that runs with a single command and is reproducible (or several pipelines, to compare variants), linked to the attempt it comes from. Every attempt records hypothesis and rationale, originating attempt and what changed, configuration, metrics, duration, outcome and artifacts; a web interface (list/timeline, metric chart, detail, suggestions and cycles) makes them consultable without reading code. The polished graphic design is deferred to a later ticket.

## Installation and tests

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q
```

The tests do not use the network.

## Structure

- `docs/design.md`: design in 16 sections (cycle, frozen evaluation, registry, Kaggle, ticket plan).
- `src/kaggle_agent/`: package with the subpackages `proposals` (data model), `registry` (attempt registry), `evaluation` (protocol, split, holdout, threshold), `loop` (cycle state machine and round pipeline), `pipeline` (final report and end-to-end flow), `writer` (Claude-driven bundle writer), `orchestrator` (command line, lead file, submission), `kaggle`, `llm`, `agents`, `sandbox`, `bundle`, `review` (lead interface), `budget` (limits and stop rules), `web`; `evaluation` holds the evaluation engine, `kaggle` the Kaggle client (interface, fake, credentials, submission rules, recording, real adapter) and `llm` the Claude adapter (interface, fake, structured output, environment, recording, real adapter); `agents` holds the five roles; `sandbox` holds the light sandbox (interface, subprocess implementation, protected files, environment); `bundle` holds the bundle contract, the loader, the fixed-code runner and the scoring helpers; `loop`, `review` and `budget` hold the cycle, the lead interface and the limits; `pipeline` holds the end of the cycle (holdout outcome, persisted bundle, final report, suggestions, flow and the `reproduce` and `predict` commands); `web` holds the read-only web interface; `orchestrator` holds the configuration, the project folder, the context builder, the lead file and the submit command.
- `tests/`: check the 16 sections of the design, the data model and its examples, the language convention, the test map, that the package imports, and the registry behavior (deduplication, fix retries, queries, persistence), the evaluation engine (protocol, schemes, split, holdout session, threshold, hash), the Kaggle client on the fake and on a stub of the library, the Claude adapter on the fake and on a fake process runner, and that third-party libraries are imported only by `evaluation` and by `kaggle/real.py`.

Result of a manual run on macOS (Claude Code with the subscription, Python 3.14; the CLI version on that machine was not recorded): a fake `ANTHROPIC_API_KEY` was removed with a WARNING that names only the variable; the call used the subscription; the success envelope was read correctly (model `claude-sonnet-4-6`, usage reported); the result was a valid `ShortPlan`. So the format of the success envelope assumed in the design is confirmed. The first answer, however, was rejected (`invalid_output`, 7113 input and 545 output tokens) and only the retry succeeded (`ok`, 7139 and 271): about 7k input tokens per call, so a first-try failure doubles the cost. This motivated the rich contract and `rejection_reason` above; the benefit is not yet measured.

## Known limits

- The placeholder import in `load_api_class()` depends on the internals of the pinned `kaggle` version (it skips the package `__init__` and supplies only `__version__`). Recheck it, together with the source-scan test in `tests/test_kaggle_real.py`, whenever the pin in `pyproject.toml` changes.
- Adding the goal and the new modules changes the hash of the `evaluation` sources, so a protocol frozen earlier in an open cycle no longer passes `verify`.
- `Kaggle` needed no change; the data hash and the per-file SHA-256 are already in `DownloadResult`, and there is no separate snapshot accessor (the data role of a later ticket will read these).
- The runnable command of the agent is `python -m kaggle_agent.orchestrator` (see "Running a competition"); it has been exercised only with fakes until the manual real test is run.
- The real Kaggle adapter is checked only by the manual smoke test: its mapping of responses is tested against a stub built from the source of the official package, and the exact error for unaccepted rules is to be confirmed by hand. The policy of when a submission is worthwhile and the reserve for the last hours are not implemented (loop and review tickets); the key-like-string check of the artifacts belongs to the tickets that save artifacts. The official package has several transitive dependencies that are not pinned individually.
- The holdout guarantee is one of interface and log (one session per cycle, every read logged in the registry). The light sandbox (ticket 6) only partly isolates generated code, see its section.
- The hash covers the bytes of the `evaluation` sources: any edit of the package invalidates the frozen protocols of open cycles. Library versions are outside the hash and recorded in `resources`. Raising the threshold with the number of comparisons is not implemented; the count is only recorded.
- The registry is meant for a single process; multi-process access is not tested. The cycle `state` is free text; the loop writes the states of section 2 of the design, and an iteration recorded `inconclusive` after repeated rejected proposals is a placeholder (section 7 of the design). The semantic level of deduplication (section 7) is left to the loop ticket.
- The tests on the design check structure and keywords, not the quality of the content. The language test is a heuristic (Italian function words and identifiers), not a proof that every sentence is English.
- The word count of the plan (split on whitespace) is a simple proxy for "one page". `id` and `phase` have no format constraints yet: they belong to the registry and loop tickets.
- The web interface is read-only and meant for localhost (default `127.0.0.1`, no login). A registry file created by an older version is not migrated in read-only mode and some views may fail on it: open it once with the current version first.
- The web interface has no pagination and finds the metric partitions with one registry read per attempt: fine for tens of candidates, not for thousands. It has no login, so do not expose it on a network.
- The guard on third-party dependencies is relaxed one package at a time: `evaluation` may import pandas, numpy and scikit-learn, and only `kaggle/real.py` may import the official `kaggle` package.
- The Claude adapter was designed against the CLI help and an error envelope only (the CLI was not logged in when it was written). The envelope of a successful call and the reported model are now verified by a manual run (`claude-sonnet-4-6`). The reporting of rate limit and quota and the effect of `CLAUDE_CODE_OAUTH_TOKEN` (it is unclear whether the run used the token or the login) are *not verified*; the tests use canned envelopes built from those assumptions, so only a manual run can confirm them. The contract may still not prevent every first-try rejection: `rejection_reason` tells which constraint is missing. Session resume is documented but not used (the validation retry is stateless). The backoff defaults are provisional until the budget ticket, and the WARNING for a stripped variable appears at every call. Tool isolation relies on CLI flags and the working directory until the sandbox exists.
- The bundle child needs pandas (and numpy) to be importable by `sys.executable` without the user site and without `PYTHONPATH`, because the child runs with `python -I`: a virtual environment or a system install works, a user-site install does not. Data crosses the process boundary as CSV, so exotic dtypes (categoricals, datetimes, mixed types) and the row index can be lost; predictions are matched by position. Fit and predict of one partition run in two child processes, each with the policy timeout, and the model goes through a temporary folder between them. Multiclass `roc_auc` and `average_precision` are not supported (see the bundle section). Isolation is the partial isolation of the light sandbox; the undeclared-import check is a static heuristic. The hashes taken when the runner is built are the baseline, so a protected file edited legitimately afterwards blocks every later run until a new runner is built.
