# Contributing to Dark Factory

This is guidance for changing dark-factory **itself** — the orchestrator,
fused-memory, escalation server, dashboard, shared libs, skills, hooks. If
you're instead running dark-factory *against* another project, see that
project's own docs (or `dark-factory-orchestrator.yaml` at its root) — this
file is about the factory, not its targets.

License: **AGPL-3.0** (`LICENSE`). By contributing you agree your changes
are distributed under it. No CLA or sign-off is required.

Related docs: `README.md` (what this is, quickstart), `OPERATIONS.md`
(runbook — config reload, fleet redeploy, model routing), `ARCHITECTURE.md`
(process topology and seams), `docs/task-authoring.md` (task metadata
vocabulary, deterministic/milestone task kinds), `CLAUDE.md` (the
agent-facing operating manual — session lifecycle, memory usage,
in-checkout working rules).

---

## 1. Ways to contribute

There are two legitimate paths in. Pick whichever fits the change; don't
mix them for the same piece of work.

### (a) Let the factory do it (preferred — dogfooding)

Dark Factory builds itself the same way it builds any target project: file
the work as a PRD, decompose it into tasks, let the orchestrator implement.

1. `/prd` — author (conversational drafting) or decompose (gates → filed
   tasks) mode. See §6 below for the gates that apply.
2. The orchestrator picks up pending tasks, runs PLAN → EXECUTE → VERIFY →
   [DEBUG] → REVIEW → MERGE per task, each in its own worktree on branch
   `task/<id>`.
3. `/escalation-watcher` triages anything the per-task steward and the L1
   auto-watcher couldn't resolve.
4. `/review` audits landed work end-to-end and files follow-up tasks.

This is the native path and the one most changes to this repo actually take
— including this file. Prefer it for anything a PRD can describe: new
features, refactors with a clear shape, bug fixes with a reproducible
signal.

### (b) Direct human changes

For small, mechanical, or urgent changes (a typo, a one-line config fix, an
emergency hotfix) it's fine to edit directly:

1. Create a **worktree outside `.worktrees/`** — that directory is
   reaped/recovered by the orchestrator's crash-recovery path, so a
   human-owned worktree parked there can be deleted out from under you. A
   sibling directory works well:
   ```bash
   git worktree add ../dark-factory.<short-name> -b task/<short-slug>
   ```
2. Branch from `main`. The merge queue accepts **any** branch name — the
   worker resolves the prefixed form (`task/<what-you-submitted>`) first
   and falls back to the literal name — but prefer **`task/<short-slug>`
   with a non-numeric slug** (e.g. `task/docs-user-docs`), the same
   convention `/do` and `/warm` produce: a couple of ancillary paths (the
   submit-time already-merged fast path, and `merge_status`'s
   git-authority recovery tier after an orchestrator restart) derive the
   ref by blindly prepending `task/`, so only prefixed branches get their
   full benefit. Never use a bare number as the slug: numeric `task/<id>`
   branches are orchestrator task ids, and reusing a real task's id can
   corrupt that task's merge bookkeeping.
3. Make your change, run the quality gates (§4), then merge via
   `/merge-queue` (§5) — not a direct `git merge --no-ff` into `main`
   whenever the orchestrator might be running.

---

## 2. Repo layout & conventions

This is a `uv` workspace (`pyproject.toml`); the current members are:

```
client-feed, cockpit, dashboard, escalation, fused-memory, orchestrator, sampler, shared
```

**`<pkg>/src/<pkg>/` double-nesting.** Every package follows this
convention — e.g. `orchestrator/src/orchestrator/`,
`fused-memory/src/fused_memory/` (directory hyphenated, package name
underscored), `escalation/src/escalation/`, `shared/src/shared/`. Don't
flatten a package to `<pkg>/*.py` or nest it differently; the root
`conftest.py` adds each `<pkg>/src` to `sys.path` and pre-imports the
package by this exact shape so pytest's importlib collection doesn't
shadow it with a namespace package.

**Sharing a pytest fixture between orchestrator test modules.** A fixture
whose name means one thing suite-wide lives in
`orchestrator/tests/conftest.py`, or in
`orchestrator/tests/_orch_suite_fixtures.py` when its definition needs a
first-party import that `conftest.py` does not already make, and the modules
that request it bind nothing. A fixture whose name means different things
in different modules (`git_repo`, `config`, `harness` and similar scene
names) is bound in each consuming
module as `from <home> import <name> as <name>`. Never bind a fixture that
tests request by name with a `# noqa: F401` import or a module-level
assignment: ruff F811 is enforced under `orchestrator/tests`. Autouse
fixtures are the exception, because importing one is how it is scoped to a
single module.

Other top-level dirs:

- **`skills/`** — in-repo skill source (`/prd`, `/orchestrate`, `/review`,
  `/merge-queue`, etc.), distinct from `~/.claude/skills` on any given
  machine, which symlinks to (or copies) these.
- **`plans/`** — design docs and PRDs for in-flight and past work; the
  working/scratch area (200+ files, not all landed or current).
- **`docs/prds/`** — the **committed** copy of a PRD once decomposed and
  queued, alongside its capability-manifest artifacts (`<prd-stem>.md`,
  `<prd-stem>.capability-manifest.md`, and the machine-readable
  `<prd-stem>.capability-manifest.yaml` sidecar — schema in
  `shared/src/shared/capability_manifest.py`). This is the durable record;
  `plans/` is not.
- **`docs/legibility/`** — `design-invariants.md` (gates
  `/prd` decompose and `/review` phase 2 — see §6) plus its calibration
  fixtures and the confusion-codebook incident taxonomy.
- **`dashboard/`** — web UI for task/escalation state.
- **`scripts/`** — operator and CI helper scripts (systemd unit templates,
  watchdog, host setup).
- **`hooks/`** — git hooks (`pre-commit`, `pre-merge-commit`,
  `reference-transaction`, see §4-§5), install via `hooks/setup.sh`.

**Where repo-wide gates live.** There are two homes, chosen by what the gate
reads. `tests/repo_guards/` hosts every guard whose subject is the committed
tree outside its own module: the whole-first-party-tree *source* gates, and the
drift checks and parity pins that read a sibling tree. A workspace member's
verify-cache key covers only that member, its closure and root-level blobs
(`orchestrator/src/orchestrator/verify_cache/keys.py::unit_input_paths`), so
such a guard inside a member suite could pass on a stale cached result. The
module config declares `verify_cache: never` instead, so every merge gate runs
it in full; `tests/scripts/test_repo_guards_module_placement.py` pins this
placement from outside the module. At task role a leg runs only its own
family, so a diff confined to one member does not run these gates
(`docs/task-role-pytest-floor.md`).

Every gate there that walks the Python tree takes the session-scoped
`first_party_tree` fixture (`tests/repo_guards/conftest.py`), which parses
`tests/repo_guards/silent_fallthrough_scan.py::SCOPE_ROOTS` once per session,
at collection time (`tests/repo_guards/session_prebuild.py`). A new gate over
that tree takes the fixture instead of growing a private parse;
`tests/repo_guards/test_tree_scan_sharing.py::TestNoRegrownWholeTreeParse`
ratchets this. The module's `test_command` is serial, with no `-n auto`: every
xdist worker collects every item and would pay the parse, whose CPU and
resident-memory cost `silent_fallthrough_scan.py::parse_first_party_tree`'s
docstring measures. `tests/scripts/` hosts the repo-level sweeps that bring
their own reader — config, doc, systemd-unit and toolchain parity, and
`tests/scripts/test_atomic_write_regrowth.py`, whose `_SRC_TREES` is not
`SCOPE_ROOTS`. Like `tests/repo_guards/`, it belongs to no workspace member.

These gates presume a full dark-factory checkout, and nothing runs them any
other way. So they **hard-fail, never skip**, when a tree they scan is absent:
`iter_first_party_files` raises `ScopeRootsMissingError` naming every missing
root (pinned by
`tests/repo_guards/test_tree_scan_sharing.py::TestEveryScopeRootIsRequired`),
and in the other direction
`tests/repo_guards/test_auth_failed_parser_ownership.py::TestSingleResetsParserOwnership::test_shared_tree_spans_every_production_src_root`
reds when a new `<pkg>/src` is missing from `SCOPE_ROOTS`. A skip is a green
run over less code — the silent fallthrough the flagship gate exists to catch
— so do not add one.

An allowlist keyed on a sibling's `(path, qualname)` goes red when you rename
an allowlisted function in `orchestrator/` or `fused-memory/`. That follows
from the keying, not the placement: relocating the gate would move the red,
not remove it. The gate's failure message names the allowlist to edit.
Reversing this placement means updating this paragraph together with the
enumerator's required-root check.

<!-- line-pin-policy:begin
     The repo's decision on bare `file.py:NNN` citations (esc-3815-7).
     Mirrored in CLAUDE.md and pinned by
     tests/scripts/test_line_pin_policy.py — that guard asserts these
     markers still delimit non-empty prose and that nothing enforces the
     convention mechanically. It deliberately asserts nothing about the
     WORDING below, so this paragraph can be rewritten freely. -->

**Cite code by symbol, not by line number.** The blessed form for a
cross-file reference in a source comment or docstring is
`path/to/module.py::symbol`. It is greppable and it survives edits above
the site; a bare `module.py:1234` does neither.

**The existing bare pins are tolerated drift, not debt.** Measured for
esc-3815-7 (2026-08-24): **428 bare `file.py:NNN` pins** across the four
`src` trees, 1842 repo-wide in `.py`. A 49-pin hand-adjudicated sample put
**~80% of them wrong** (Wilson 95% CI 66–89%) with a median time-to-rot of
about **six days**, and two of eight blame-traced pins were wrong at the
commit that authored them. A task proposing to sweep them — repo-wide or
over some subset — is correctly closable as won't-fix, and so is an
escalation re-reporting the population.

A repo-wide sweep was considered and declined for four reasons.
**No realised harm has ever been found**: a search of 9,579 agent
transcripts, 5,629 escalation records and full `git log --all` bodies
returns zero cases of a wrong pin misleading a reader, against a
same-method control that returns 25 for `git stash`. Wrong pins are
useless rather than deceptive — 0% cite past end-of-file, ~32% land on a
blank line, import or comment, and nearly all sit beside a symbol name the
reader greps in seconds. **The repair is mostly not mechanical**: only 78
of the 428 can be rewritten by script, and 143 name no symbol at all —
they describe a behaviour, so a sweep would either drop information or
invent it. **The diff conflicts with most in-flight work**: 476 files
carry a pin, and 58% of the branches active in a given three-day window
touch one — the objection §3 records for `ruff format`, with a worse
ratio. And **a one-off sweep buys about a week** before the six-day rot
half-life catches up.

**The rule, scoped deliberately to the change in front of you:** cite by
symbol in prose *this change introduces or edits*. Don't de-number a file
you are merely passing through. An unscoped sweep is the expensive gate
that gets routed around rather than applied — the same reasoning
`skills/prd/references/author-mode.md` gives for session-scoping the
identical rule over PRD prose, which
`skills/prd/references/decompose-mode.md` states for `delivered_check`s.
This paragraph extends both to source comments and docstrings.

**Nothing enforces this mechanically, by choice.** A write-time guard was
designed and costed (diff-scoped, zero violations on today's corpus) and
declined: with zero measured harm it does not earn its ~700 lines, and the
one prior attempt at a class-level citation guard (task 4240) burned
$35.97 over 18 `recovery_vetoed` events without landing. Where a line
number *is* load-bearing — a gate key, or guard prose an assertion pins —
it gets fixed structurally instead; see task 1910's re-key of
`tests/repo_guards/silent_fallthrough_allowlist.py` to
`(relpath, qualname, content_hash)`, which notes that keys "omit `lineno`
entirely".

Reversing this decision means updating this section, `CLAUDE.md` and
`tests/scripts/test_line_pin_policy.py` together.
<!-- line-pin-policy:end -->

---

## 3. Environment

- **Python 3.13** (`.python-version`; `pyproject.toml` accepts `>=3.11,<4`
  but the pinned interpreter is 3.13).
- **`uv`** manages the workspace. Sync one package:
  ```bash
  cd orchestrator && uv sync
  ```
  Sync everything (needed before a full-repo test run):
  ```bash
  uv sync --all-packages
  ```
- **Tests** run per-package with `pytest`, e.g.:
  ```bash
  cd orchestrator && uv run pytest tests/ --timeout=300
  ```
  `dark-factory-orchestrator.yaml`'s `test_command` fans this out across
  every subproject in its own venv (`shared`, `escalation`, `orchestrator`,
  `fused-memory`, `dashboard`, `sampler`, `client-feed`, optionally `cockpit`) — a bare
  repo-root `pytest` instead collects everything into one process against
  only the root `pyproject.toml`, which is slower and less isolated. Mirror
  the fan-out when running the full suite yourself.
<!-- pytest-timeout-mirror:begin
     Mirrors [tool.pytest.ini_options].timeout, which every pyproject.toml in
     the repo declares at the same value. Pinned by
     tests/scripts/test_pytest_per_test_timeout_policy.py — change the configs
     and this paragraph goes red until it is updated to match. -->
  Every pytest config caps a single test at `420` seconds of WALL CLOCK (not CPU
  time), a value DERIVED FROM MEASUREMENT rather than picked — see
  `plans/pytest-per-test-timeout-measurement-2026-09-17.md` for the corpus and
  the arithmetic, and `shared/pyproject.toml` for why the cap exists at all.
  All nine configs carry it, the repo root included, so a bare root-bound
  `pytest` is no longer uncapped: pytest reads exactly ONE inifile — the
  rootdir's — and never merges across `pyproject.toml` files, so a member's
  setting does nothing for a run rooted elsewhere. Opt a slow test up with
  `@pytest.mark.timeout(N)`, but note that the marker OVERRIDES the budget in
  both directions rather than raising a floor under it, so an `N` below the
  value silently TIGHTENS the run — `orchestrator/tests/_orch_helpers.py`'s
  constant block is the single home of that reasoning.
  One caveat with teeth, because it decides what the MERGE GATE enforces: every
  verify leg passes `--timeout=300` on its CLI, and a CLI `--timeout` overrides
  the ini. So verify currently runs TIGHTER than a bare local or agent `pytest`
  — an unmarked test taking 310 seconds passes locally and reds the gate, and
  the test the value is now derived from (45.48s) runs at only ~6.6x headroom
  under verify's 300, short of the 8x the measurement demands. Aligning that
  yaml knob is outside the scope that set these configs and is filed as residue 2 of
  `plans/pytest-per-test-timeout-measurement-2026-09-17.md`.
<!-- pytest-timeout-mirror:end -->
<!-- lint-command-mirror:begin
     Mirrors the `ruff check` leg of `lint_command` in
     dark-factory-orchestrator.yaml. Pinned by
     tests/scripts/test_contributing_lint_command_drift.py — widen the yaml
     head and this line goes red until it is updated to match. -->
- **Lint**: `uv run ruff check shared escalation fused-memory orchestrator dashboard sampler cockpit client-feed conftest.py df_pytest_isolation.py df_pytest_child_env.py df_pytest_cost_class.py df_verify_cache_plugin.py skills`
<!-- lint-command-mirror:end -->
  That bullet mirrors the `ruff check` leg only; `lint_command` chains one
  more leg the merge gate also runs —
  `fused-memory/scripts/check_bare_magicmock_config.py` over each package's
  `tests/`, where a directory scan covers `test_*.py`, `conftest.py` and
  `_*.py` helper modules — so see `lint_command` in
  `dark-factory-orchestrator.yaml` for the full chain. Despite its legacy
  filename that script now carries **four
  independent test-quality rules** — two about mock-spec discipline, one
  about wait deadlines and one about timing dependence, neither of the last
  two a mock rule at all. The first three each have their own suppression
  code, and all three take the form `# noqa: <code> — <reason>` on the
  **preceding** non-blank line; the reason is mandatory and an inline
  trailing comment is deliberately not honored. The fourth is escaped by a
  marker instead:
  - `bare-magicmock` — a config-named variable (`config`, `cfg`, `*_config`,
    `*_cfg`) assigned an unspecced `MagicMock()`. Remedy: the
    `mock_orch_config` fixture or `MagicMock(spec_set=pydantic_spec(...))`.
  - `bare-dataclass-double` — an unspecced `MagicMock` shaped like a
    registered stdlib dataclass (`VerifyResult` today), flagged in **any**
    syntactic position including `return MagicMock(...)`. Remedy:
    `fake_verify_result(...)` (from
    `orchestrator/tests/_verify_result_doubles.py`) or
    `MagicMock(spec=VerifyResult)`.
    This rule has **no baseline** and is hot for every scanned file — the
    transitional debt list was retired once its 95 grandfathered sites were
    migrated (task 4354), so the per-site `# noqa: bare-dataclass-double —
    <reason>` pragma above is its only suppression.
  - `wall-clock-deadline` — a **load-bearing** synchronisation point awaited on
    a wall-clock deadline: a `MergeRequest.result` future (`req.result`) or a
    zero-argument `.wait()` barrier on any receiver, reached either through a
    bare `asyncio.wait_for(...)` or carrying a raw numeric literal bound
    (`timeout=`, `max_wall_s=`, or `asyncio.wait_for`'s positional timeout).
    The same deadline written two more ways is flagged too: an
    `asyncio.timeout(...)`/`asyncio.timeout_at(...)` block wrapping a poll or
    a load-bearing await, and an async poll loop whose comparison reads a
    wall clock directly (`loop.time() < deadline`,
    `deadline - time.monotonic() > 0` and the like); a clock read held in a
    variable and compared later is not seen yet.
    Remedy: `wait_responsive(...)` with a descriptive `label=` — or, for a
    poll, `poll_responsive(predicate, ...)` from
    `orchestrator/tests/_poll_responsive.py` — and a bound
    derived from `MERGE_RESULT_TIMEOUT` rather than a written number — a
    deadline expiry on such a wait fails a test whose awaited event did
    happen. Both legs are pure **shape**: no receiver name, no class list
    and no budget threshold decides which sites are scanned, and the teardown
    join in `stop_merge_worker` (`orchestrator/tests/_merge_worker_drive.py`)
    is exempt structurally (a bare `ast.Name` target).
    `wait_responsive` and `MERGE_RESULT_TIMEOUT` live in
    `orchestrator/tests/_orch_helpers.py`, and like `poll_responsive` are
    importable only under `orchestrator/tests`, so in any other package the
    per-site `# noqa: wall-clock-deadline — <reason>` is the remedy. See the
    script's Rule C docstring. Pre-existing debt, across five packages, is
    grandfathered in the script's `_WALL_CLOCK_DEADLINE_DEBT` baseline —
    **shrink-only** and opt-out, so a new offending file fails the gate by
    default. It is an **exact budget** rather than a bare list: a listed file is
    silent only at EXACTLY its recorded count. Above it the checker reports the
    overrun; below it the checker reports the slack, naming the one-line edit,
    in the owning package's own `lint_command`. So a number must be lowered in
    the same change that removes a site, and is never raised.
  - `timing-dependence` — a test whose verdict moves with host load: a real
    `time.sleep`/`asyncio.sleep`, an assert comparing a real elapsed time with
    a written number, or a numeric literal bound to a wall-clock deadline
    (`timeout=` on any call but a constructor or a pytest mark,
    `asyncio.wait_for`'s positional timeout, `asyncio.timeout`'s delay, or a
    real clock read plus a literal). A literal sleep of 60 s or more, or
    `inf`, simulates a hang and is not a site. It has **no `# noqa` code**:
    its only escape is `@pytest.mark.timing(reason=...)` with a non-blank
    literal reason, on any enclosing def or class, a class-body `pytestmark`
    or the module `pytestmark`, and only when a deadline is itself the
    behaviour under test. A `@virtual_clock_test` span covers every kind but
    a real-thread `time.sleep`. Rule C has precedence: a wait Rule C reports
    is not also reported here. Remedy: wait on the event the code under test
    signals; to advance time, take the `fake_clock` fixture
    (`shared.pytest_fake_clock.fake_clock`, bound in every scanned package's
    conftest) or run the scenario on `shared.testing_virtual_clock`; bound a
    real child process by its own time with
    `shared.testing_own_time.run_on_own_time` / `wait_on_own_time`.
    Pre-existing debt is grandfathered in the same shrink-only, exact-budget
    shape, in `fused-memory/scripts/_timing_dependence_debt.py`.
- **Formatting**: this repo runs `ruff check` only. **`ruff format` is not part
  of the toolchain** and is not enforced anywhere — not in `hooks/pre-commit`,
  not in any `orchestrator.yaml` `lint_command`, not in verify. There is no CI.

  As of task 3441, 1125 of 1357 first-party package `.py` files (83%) are not
  `ruff format`-clean. **That is the expected steady state, not debt.** A task
  proposing to "fix formatting" over some subset of files is correctly closable
  as won't-fix. A repo-wide sweep was considered and declined for three
  reasons: it reverses the deliberate `ignore = ["E501"]` that every package
  sets, which tolerates long lines on purpose while the formatter exists to
  rewrap them; a 1125-file diff conflicts with every in-flight branch in a repo
  whose normal mode is many concurrent agent branches against a
  continuously-draining merge queue; and it rewrites the blame history that
  this repo's incident forensics and reconciliation lean on.

  The `[tool.ruff.format]` block in each package's `pyproject.toml` is **style
  config, not a gate**. It is retained so that an ad-hoc or editor-on-save
  `ruff format` produces a single-quoted, repo-consistent diff — measured
  ~4.5x smaller than the same run under ruff's own defaults.

  Reversing this decision means updating this section, `CLAUDE.md` and
  `tests/scripts/test_ruff_format_policy.py` together.
- **Type-check** (pyright, run from each configured package directory so it
  picks up that package's `[tool.pyright]` block) — the same eight workspace
  members the merge gate checks:
  <!-- type-check-command-mirror:begin
       Mirrors the package DIRECTORIES walked by `type_check_command` in
       dark-factory-orchestrator.yaml. The RUNNER deliberately differs —
       `uv run pyright` here, `npx pyright` there — and both resolve the
       same pinned version (see below). Pinned by
       tests/scripts/test_contributing_type_check_command_drift.py: widen
       the yaml chain and this block goes red until it is updated to
       match. -->
  ```bash
  cd fused-memory && uv run pyright && cd ../orchestrator && uv run pyright && cd ../dashboard && uv run pyright && cd ../shared && uv run pyright && cd ../escalation && uv run pyright && cd ../sampler && uv run pyright && cd ../cockpit && uv run pyright && cd ../client-feed && uv run pyright
  ```
  <!-- type-check-command-mirror:end -->
  `dark-factory-orchestrator.yaml`'s `type_check_command` runs the same eight
  workspace members via `npx pyright` (needs Node 22+) — either invocation
  works, and both resolve the SAME pyright version: `uv run pyright` resolves
  the pyright-python wheel `uv.lock` pins, `npx pyright` resolves the repo-root
  `package.json` pin that `npm ci` installs into `node_modules/`. Run `npm ci`
  once locally, or a bare `npx pyright` fetches whatever is current instead.
  `tests/scripts/test_pyright_version_pin.py` holds the two lanes together.

Treat `dark-factory-orchestrator.yaml`'s `test_command` / `lint_command` /
`type_check_command` as the source of truth if these drift.

---

## 4. Quality gates before submitting

Whether you're an orchestrator-dispatched agent or a human on a direct
branch, before any merge submission:

1. `pytest` — for every package you touched (and its dependents; `shared`
   and `escalation` are imported by most of the others, so a change there
   should trigger a broader run).
2. `uv run ruff check <touched packages>`.
3. `uv run pyright` in each touched, pyright-configured package — any of the
   eight workspace members the §3 **Type-check** command walks.

Every test has a cost class (small, medium, large or host), enforced at run
time and by where it runs: see `docs/test-cost-classes.md`.

**Defect fixes** start from a test that fails without the fix, for a human
committing directly as much as for an agent. The rule's one home is
`orchestrator/src/orchestrator/agents/roles.py::DEFECT_TEST_RULE`, the text the
factory's fixing agents are given. The excerpt below is rendered
from it and kept equal to it by `tests/scripts/test_defect_rule_mirror.py`.

<!-- defect-test-rule-mirror:begin  rendered from orchestrator/src/orchestrator/agents/roles.py::DEFECT_TEST_RULE; pinned by tests/scripts/test_defect_rule_mirror.py -->
```text
## Fixing a defect

A defect is wrong runtime behaviour. A defect fix starts from a test that fails
without the fix and passes with it: write that test first and watch it fail.
In a pytest project, when the defect is declared, mark that test
`@pytest.mark.defect("<ref>")` with the defect's ref. A test carrying
`@pytest.mark.defect` is a defect's reproducing test.

Never weaken a failing test (loosen or delete an assertion, skip it, mark it
xfail, or delete the test) without stating in the commit message why the test,
not the code, was wrong.
```
<!-- defect-test-rule-mirror:end -->

The inline-suppression ratchet guard,
`scripts/tests/test_inline_suppression_ratchet.py`, runs with the suite. A
malformed disposition marker turns it red now. A new `type: ignore`, `noqa`
or similar suppression with no disposition marker turns it red only once the
operator has seeded `scripts/inline_suppression_baseline.json` (step κ1 of
`plans/inv12-exceptions-owned-or-ratified-prd.md`). Until then that check
skips and its skip reason says so, so a green suite does not yet mean your
suppressions were checked.

The merge-lane quality ratchet, `orchestrator/tests/test_merge_lane_ratchet.py`,
also runs with the suite. Lowering a merge-lane measure is the point; it
regenerates `orchestrator/tests/merge_lane_ratchet_baseline.json` in the same
commit (`python scripts/merge_lane_metrics.py --write-baseline <that path>`).
A raise is never silent: add `--authorize-raise <task-id> --reason "<why>"`,
which records it as ONE NEW FILE under
`orchestrator/tests/merge_lane_ratchet_raises/`. The pre-commit auditor
`scripts/check_staged_ratchet_raise.py` refuses a commit whose raises its own new
entry files do not cover, and one that modifies, deletes or renames a recorded
entry. A new entry's task id must be one the branch works on -- the id in its
name (`task/<id>`, `carry/<id>`, or a name ending `-<id>`) or one an earlier commit
on the branch cites (`fix(<id>): ...` or `task <id>`) -- and its reason may not
be blank; the commit being made cannot cite itself. The baseline itself merges through a structured 3-way driver (installed
by `scripts/setup-host.sh` step 9), so two branches moving different code no
longer conflict on it. A rebase or a clean merge skips pre-commit, so
`hooks/reference-transaction` runs `scripts/check_ratchet_advance.py` on every
move of `main`, the merge worker's `git update-ref` included: it refuses a move
whose baseline rises over the merge base's beyond what the entry files the move
adds cover. The merge lane reports that refusal as "CAS retry limit
exhausted", with the `ratchet advance gate:` lines in the orchestrator log
(task 6892 tracks classifying it); the remedy is to record the raise on the
branch, against main's baseline, with the flags above.

Do this **before** `merge_request`/`/merge-queue`, not after — a red
post-merge verify blocks or reverts the merge, which is more expensive than
catching it locally.

**`hooks/pre-commit`** additionally runs on every commit to `main`
(installed via `hooks/setup.sh`, which points `core.hooksPath` at `hooks/`):
it strips any staged `.task/` files (see §8), then on `main` runs `ruff
check`, the asyncmock/bare-MagicMock style checks on staged test files, and
**the merge gate's own checks for what the commit stages** (task 8531, via
`scripts/hook_module_checks.py`). Each registered module that a staged `.py`
maps to runs its `lint_command` and `type_check_command` verbatim. A staged
`.py` under `shared` or `escalation` runs the type check of every module. A
staged repo-root `.py` (`conftest.py`, `df_pytest_isolation.py`), which no
module can own, runs the hook's own `root:type` unit, pyright over those files
(`scripts/hook_module_checks.py::root_units`); a root module other than
`conftest.py` also runs every module's type check, like `shared`/`escalation`. A
staged file under `plans/`, `docs/` or `review/`, or a `*.yaml`/`*.json`/`*.md`
outside a workspace package, runs the `scripts/merge_screen.yaml` screen. A
staged file that `scripts/hook_file_readers.yaml` maps runs a `reader:<id>`
unit: the tests that read that file, scoped from the entry module's
`test_command` (task 12714). A commit that maps to none of these prints
`pre-commit: merge-gate checks skipped (no staged file maps to a module, a
reader or the screen) in Ns` and finishes in seconds. A commit that runs a
module type check or a reader unit can take minutes. Give it a timeout of at
least `300000`ms, or run it detached via `setsid` and poll,
rather than letting a default 2-minute timeout kill it mid-hook; the skip
case needs no bumped timeout.
Never `--no-verify` this hook to skip pyright/ruff on a code change; the
two narrow documented exceptions are the *pre-merge-commit* emergency
bypass (§5) and a **docs-only** commit landing under index-lock contention
in the machine-operated main checkout (see `OPERATIONS.md` §"Working in
the main checkout").

These gates are the **floor**. The **bar** is `docs/code-quality.md` — the
single normative definition of code quality (quality as the cost and risk of
the next change, fourteen named heuristics, and the comment and test
stances). Reviewers cite its heuristics by name; a change can pass every gate
above and still be correctly rejected against it.

---

## 5. Git workflow

- Branch from `main`. The merge queue merges **any** branch name (the
  worker tries `task/<submitted>` first, then the literal name), but
  prefer a `task/<short-slug>` branch with a **non-numeric** slug
  (`task/docs-user-docs`, `task/fix-merge-liveness`, …) so the
  already-merged fast path and post-restart status recovery — which
  derive the ref by prepending `task/` — work for your branch too.
  Numeric `task/<id>` names are orchestrator task ids — treat those as
  reserved.
- **Never `git stash` in the main checkout** (`/home/leo/src/dark-factory`
  or wherever `project_root` points). The merge worker's advance path
  consumes the stash stack as part of its own bookkeeping — a stash you
  push can be popped out from under you by an unrelated concurrent
  process. Park WIP as commits on a branch instead.
- If you must commit directly to `main` under contention (rare — prefer
  §1(b)'s worktree + merge-queue flow), use
  `git commit --only <path> [<path> ...]`, never a bare `git commit`, so
  you don't sweep up unrelated staged/dirty state some concurrent process
  left behind.
- **Merge via `/merge-queue`**, not raw `git merge --no-ff`, whenever the
  orchestrator might be running. `hooks/pre-merge-commit` actively blocks a
  direct merge commit on `main` outside the merge worker's own
  `_merge-*` worktrees — the queue's `merge_request` → `merge_status`
  submit/poll protocol (an explicit bounded `wait_secs`, never omitted) is
  the only way in without racing the orchestrator's own merge worker.
  Pre-rebase your branch onto `main` first to reduce the odds of a
  `conflict` result.
- If the escalation MCP isn't reachable at all (orchestrator not running),
  `/merge-queue` falls back to a direct merge for you — you don't need to
  hand-roll that fallback.

---

## 6. Design invariants & PRD gates

Every PRD authored or decomposed through `/prd` runs a fixed gate sequence
(`skills/prd/references/gates.md`):

- **G1** consumer named — no producer-orphans (a mechanism nothing wires in).
- **G2** user-observable leaf signal — every leaf task names a real,
  user-visible completion signal, not just a passing unit test.
- **G3** assumed-substrate verified — every capability the PRD assumes
  (endpoint, schema column, flag, function) is confirmed to exist or filed
  as an explicit prerequisite task.
- **G4** cross-PRD seam ownership — contested integration points get a
  named owner, recorded in a `## Cross-PRD relationship` table.
- **G5** design-first for high-stakes/complex work (contract section +
  boundary-test sketch) vs. a bare vertical slice.
- **G6** premise validity — numeric bounds, exactness claims, and rejection
  assertions must be substantiated, not guessed.
- **G7** design invariants — every task in a batch is re-checked against the
  named, checkable invariants in `docs/legibility/design-invariants.md` (the
  single normative list; slugs are stable ids, so read it rather than a copy).
  An unresolved, unwaived hit blocks the batch;
  a deliberate exception is a `G7 waiver: <slug> — <rationale>` line in the
  PRD plus `metadata.g7_waivers` on the filed task.
- **Capability manifest** — mechanizes G3/G6 per leaf task, committed
  beside the PRD in `docs/prds/` as a `.md` + `.yaml` sidecar pair.
- **META** — "would this PRD, decomposed and queued without further
  oversight, produce a complete, coherent, good design?"

`design-invariants.md` also gates `/review` phase 2's cross-module audit —
it's the single normative copy; don't restate them elsewhere (a restatement
here went stale once already — task 3802, and
`tests/repo_guards/test_design_invariants_consistency.py` now fails if a copy
comes back; citing one invariant by name is still fine). If you're hand-writing a task (not going through
`/prd`) for a nontrivial design change, walk it against the same checklist
yourself before filing.

---

## 7. Commit messages

Match the observed convention (`git log --oneline -30` is the fastest way
to recalibrate — style drifts over time). Common shapes in this repo:

```
feat(<scope>): <what> (task <id> step-<n>)
test(<scope>): RED — <what this pins> (task <id> step-<n>)
feat(<scope>): GREEN — <what turned it green> (task <id> step-<n>)
docs(<scope>): <what>
fix(<scope>): <what>
amend: <small follow-up correction, no scope needed>
chore: <housekeeping>
```

- `<scope>` is usually the package or subsystem (`orchestrator`, `recon`,
  `legibility`, `prd`).
- RED/GREEN pairs come from the orchestrator's TDD steps — a failing test
  commit followed by the commit that makes it pass. Reuse this shape for
  hand-written TDD work too; it's what reviewers expect.
- Reference the task id where one exists — `(task 2904 step-6)` — so a
  commit is traceable back to its PRD/task record. Merge commits are the
  plain `Merge task/<id> into main` produced by the merge queue; don't
  hand-write those.

---

## 8. What NOT to do

- **Don't hand-edit machine-operated state.** `data/`, `.worktrees/` (and
  `.worktrees-orphaned/`, `.eval-worktrees/`), `.task/`, `.task-meta/`,
  `.taskmaster/` are runtime scratch/state owned by the orchestrator, the
  merge worker, and reconciliation — not source. `.task/` in particular must
  **never** be committed on any branch (dedicated `pre-commit` guard, plus
  post-merge scrubbing in `git_ops.py`); don't work around it.
- **Don't casually edit `evals/runner.py`'s exit-code semantics**
  (`orchestrator/src/orchestrator/evals/runner.py`). Its exit-code contract
  is load-bearing for eval scoring elsewhere — exit 0 does not mean
  "success" in the naive sense there; read `docs/plan-scoring-and-judge.md`
  first.
- **Don't add a new top-level `metadata` key without the blessing
  process.** `parse_metadata` (`shared/src/shared/task_metadata.py`) logs a
  `task_metadata.schema_warning ... code=unknown_key` line for anything not
  on the `_BLESSED_METADATA_KEYS` allowlist. A one-off key belongs under the
  `x_`-prefixed namespace or a generic `annotations` field, not as a bespoke
  top-level key — see `docs/task-authoring.md` for the vocabulary and
  promotion process.
- **Don't `--no-verify` the pre-commit hook** to skip ruff/pyright — if it's
  genuinely too slow, raise the timeout instead (§4).
- **Don't file a cleanup task — or an escalation — for a stale
  `file.py:NNN` citation** in a comment or docstring. It is tolerated drift
  (§2): ~80% of the 428 existing pins are already wrong and none has ever
  been shown to mislead a reader. Fix a pin in prose you are already
  editing; leave the rest. Twenty tasks, $141.77 and 31 escalations (14 of
  them human-facing) have gone into this class one file at a time, against
  a population that grows about 20x faster than the lane clears it.
- **Don't use a bare task number as a branch slug**, or reuse a
  blocked/in-flight task's id for unrelated work — either can corrupt that
  task's merge bookkeeping (non-numeric `task/<slug>` branches are the
  preferred interactive form — §5).
