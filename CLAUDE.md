# Dark Factory

Software factory with unified memory + task management. Three subsystems — Graphiti (temporal knowledge graph), Mem0 (vector memory), Taskmaster AI (task management) — unified behind the **fused-memory** MCP server.

This file is the agent-facing operating context for sessions working in
this repo. The user-facing documentation lives in `README.md` (entry
point), `SETUP.md` (install), `OPERATIONS.md` (operator runbook),
`ARCHITECTURE.md` (system design), `docs/task-authoring.md` (task metadata
reference), and `CONTRIBUTING.md` — prefer pointing humans there, and
consult those docs yourself rather than re-deriving what they cover.

## Repo Map

Package dirs follow a `<pkg>/src/<pkg>/` double-nesting convention:
`orchestrator/src/orchestrator/`, `fused-memory/src/fused_memory/`,
`escalation/src/escalation/`, `shared/src/shared/`. `skills/` is the
**in-repo** skill source (distinct from `~/.claude/skills`).

Every project targeted by Dark Factory — this repo included — must expose
its top-level orchestrator config at
`<project_root>/dark-factory-orchestrator.yaml`. That is the canonical,
required filename: it's what the dashboard's escalation-URL discovery
(`_discover_escalation_urls`) keys on. Discovery reads no other name (task
7138 retired the legacy spellings `orchestrator.yaml`,
`orchestrator-config.yaml` and `orchestrator/config.yaml`). A project still
using one keeps its dashboard row and its tasks still show, but until renamed
its escalation-backed views (escalations, merge queue and halt status, task
runtime state) go dark and its burndown run-slot capacity reads as unknown.

This repo uses `ruff check` only; `ruff format` is deliberately NOT adopted
and most files are not format-clean. Do not file or perform
formatting-cleanup work — see `CONTRIBUTING.md` section 3 (task 3441).

<!-- line-pin-policy:begin — mirrors CONTRIBUTING.md §2; pinned by
     tests/scripts/test_line_pin_policy.py (markers + non-enforcement only,
     never the wording). -->
Cite cross-file references in comments and docstrings as
`path/to/module.py::symbol`, never `module.py:1234`. The **428** existing
bare line pins are **tolerated drift, not debt** — ~80% are already stale
(hand-adjudicated n=49) and none has ever been shown to mislead a reader.
**Do not file or perform pin-cleanup work, and do not escalate the
population**; a task or escalation proposing a sweep is correctly closable
as won't-fix. Fix a pin only in prose your own change introduces or edits.
Nothing enforces this mechanically, by choice — see `CONTRIBUTING.md` §2
(esc-3815-7).
<!-- line-pin-policy:end -->

## Code quality

`docs/code-quality.md` is the single normative definition of code quality
for this repo and for every project the factory operates: quality is the
cost and risk of the next change, and here the next change is made by an
agent; fourteen named heuristics with their agreed readings; comments as a
clarity smell; tests reaching a module's internals as an interface smell.
Review, refactor and PRD work cite those heuristics by name from that file.
Do not restate them elsewhere (INV-9). The `CONTRIBUTING.md` §4 gates are
the floor, not the bar.

`docs/quality-findings-contract.md` is the single normative contract for
the instruments that produce quality findings (`/review`,
`/hotspot-survey`, `/census`, `/review-all`): finding key, area and
severity vocabularies, what a report pins, the dedup protocol before
filing, where a disposition lives (the task store, never a new ledger), and
the task-completion trigger chain that schedules the next run. Skills point
at it and do not restate it. `/review-all` (`skills/review-all/SKILL.md`) is
the whole-project instrument built on it, human-attended and launched by
the contract §11 human-gate task.

## Prerequisites

```bash
# Start backing stores (FalkorDB + Qdrant)
cd fused-memory/docker && docker-compose up -d

# Python environment
uv sync --all-packages    # from the repo root

# Required env vars (inherit from shell):
# OPENAI_API_KEY  (for embeddings; ANTHROPIC_API_KEY is NOT needed — agents use OAuth)
```

Full fresh-machine walkthrough: `SETUP.md`.

Production FalkorDB (`docker-falkordb-1`, `:6379`) takes no experiments,
clones or index work, and ad-hoc access to it is `redis-cli` reads only. The
rule, and the stopword IN-list crash it guards against, are in `OPERATIONS.md`
§"FalkorDB settings and the recreate gate" → "Experiments never touch
production FalkorDB".

### Locating installed code

The uv workspace has ONE root `.venv` per tree — `<project_root>/.venv` (CPython
3.13.9, uv 0.11.6 in the main checkout). No workspace member
carries its own. A task worktree gets an INDEPENDENT root `.venv`, not a share
of main's, once it has been cold-verified — `verify_cold_preprovision_command`
(`uv sync --all-packages && npm ci …`) runs *inside* the worktree, and such a
venv can even be a different interpreter (measured: several `.worktrees/*/.venv` are CPython
3.14.0 against main's 3.13.9). Before that it has no `.venv` at all. A
dispatched agent's shell has no venv: every agent spawn path drops
`VIRTUAL_ENV`, uv's project vars and the venv's `bin` from `PATH`
(`shared/src/shared/python_env.py::without_python_env_selection`, which Claude
spawns reach via `shared/src/shared/secret_env.py::agent_subprocess_env`).
There a bare `python` is the system interpreter (3.12 on this host), so name
the checkout's own `.venv/bin/python` instead in the recipes below. An interactive session keeps its launching
shell's env, often main's `VIRTUAL_ENV` even in a worktree.

So the venv path is **not derivable from your cwd**. Ask the interpreter; never
guess a path.

<!-- package-source-lookup:begin
     This command is EXECUTED verbatim by
     tests/scripts/test_package_source_lookup_convention.py. Edit it into
     anything that is not a `python -c` interpreter query and that guard goes
     red — that is deliberate, and it is what keeps this recipe honest. -->
- **Third-party package source**: `python -c 'import uvicorn, os; print(os.path.dirname(uvicorn.__file__))'`
<!-- package-source-lookup:end -->

That prints `<venv>/lib/python3.13/site-packages/uvicorn` in ~0.4s (measured
0.396s); grep inside that directory for whatever you actually wanted.

**Never `find /` for an installed package.** The scan this replaces —
`find / -path '*/uvicorn/config.py'` — blew through the Bash tool's 120000ms
default `timeout` and returned nothing (exit 143). That `timeout` can be raised,
but raising it is the wrong fix: the scoped query above is ~300x faster.

Third-party packages resolve under `<venv>/lib/python3.X/site-packages/`.
First-party workspace members do NOT: they are installed **editable**, so they
resolve into a checkout's `src/` tree instead. WHICH checkout matters — main's
interpreter hands you MAIN's source, not your worktree's edits: from an
interactive shell that inherited main's `VIRTUAL_ENV`, or from a dispatched
agent naming main's `.venv/bin/python` because its worktree has no `.venv` yet.
Verify applies the same scrub through
`orchestrator/src/orchestrator/verify.py::_target_subprocess_env`, so a
hand-run import can disagree with verify — when it does, verify is the one
reading your worktree. That asymmetry is the mechanism behind the
`OPERATIONS.md` Troubleshooting row for an agent reporting an `AttributeError`
in its own shell for code it just wrote.

<!-- import-provenance-check:begin
     Also EXECUTED verbatim by
     tests/scripts/test_package_source_lookup_convention.py, which asserts the
     INVERSE of the check above: this one must resolve into a checkout's `src/`
     tree, never under `site-packages`. -->
- **First-party import provenance**: `python -c 'import shared; print(shared.__file__)'`
<!-- import-provenance-check:end -->

Any workspace member works; `shared` is used because it is the one member every
`uv run --project shared` environment installs. A cold-verified worktree
resolves to its OWN tree, an un-synced one to the main checkout — both are
correct, and knowing which you are in is the whole point of asking.

**Never `find .`, nor `Glob` with no `path`, from the main checkout root to
locate a first-party file.** That root holds a full copy of the tree per
worktree under `.worktrees/`, `.worktrees-orphaned/`, `.eval-worktrees/` and
`.claude/worktrees/`, all four in the root `.gitignore`, so a walk times out
printing every copy. `Glob` passes `--no-ignore` and fails the same way;
`Grep` honours `.gitignore`. Ask git's index instead:
`git ls-files -- '*<name>'`, adding `--others --exclude-standard` for untracked
files. Inside a task worktree both walks are fine.

### Locating a session transcript

A session id is enough to find its transcript, so **never `find /` for one**:
two census-verifier sessions on 2026-08-16 scanned the whole filesystem for a
session id and outran the Bash tool's 2-minute default `timeout`, though both
transcripts were in the archive. Dispatched agents' sessions are archived at
the MAIN checkout (`data/` is untracked, so no worktree has one) as
`data/orchestrator/agent-transcripts/<task_id>/<encoded-cwd>/<session-id>.jsonl`,
subagents under `<session-id>/subagents/`; the first component can be a run key
such as `recon-<run_id>`. The files are plain `.jsonl` since task 3618, so the
`.jsonl.gz` in `plans/agent-transcript-archival-prd.md` is historical. A
session is archived when its invocation ends; until then it is in its
worktree's `.task/claude-config-<task_id>/projects/`. Interactive sessions are
never archived and stay at `~/.claude/projects/<encoded-cwd>/<session-id>.jsonl`.
The layout's one home is `shared/src/shared/transcript_archive.py::durable_archive_path`.

<!-- session-transcript-lookup:begin
     EXECUTED by tests/scripts/test_session_transcript_lookup_convention.py from a
     linked worktree, against an archive the real writer built. Turn it into a
     hand-written glob or `find` and that guard goes red. -->
- **Session transcript**: `python3 scripts/locate_session_transcript.py <session-id>`
<!-- session-transcript-lookup:end -->

It prints every match, one path per line; on a miss it exits 1, naming each
root it searched. It takes full ids only. Another project's sessions are in
that project's own archive (`--project-root <root>`). It searches only the
archive and `~/.claude/projects`, so it misses a session still in flight in a
worktree's `.task/` config or one run under another `CLAUDE_CONFIG_DIR`.

### Anchoring ad-hoc paths

In an interactive session the Bash working directory PERSISTS across calls, and
any earlier `cd` moved it — including one buried in a compound command several
turns ago. An orchestrator-dispatched Claude session is launched with
`CLAUDE_BASH_MAINTAIN_PROJECT_WORKING_DIR=1`
(`orchestrator/src/orchestrator/agents/invoke.py::apply_bash_cwd_reset_env`),
which the CLI reads as a request to put its shell back at the dispatch root,
silently, after every call.

Measured 2026-10-18 on CLI 2.1.302 in a dispatched session (task 5987):
`CLAUDE_BASH_MAINTAIN_PROJECT_WORKING_DIR` reached the shell as `1`, a `cd` was
undone silently before the next call, and a relative `Grep` path and `Glob`
pattern both resolved from the worktree root afterwards.

The anchor below is correct whether or not that reset happens; use it
regardless. Your own command text does not show where the command will run: in
the transcript behind `plans/confusion-census-2026-09-20.md` §1.4, two adjacent
Bash calls in one session carried different tracked cwds.

So a bare or repo-relative path in an ad-hoc probe is a guess, and a wrong guess
arrives as a bare `FileNotFoundError: [Errno 2] No such file or directory:
'test_foo.py'`, which names neither the directory you assumed nor the one you
actually got. Your cwd is **not derivable from your command text**. Ask git;
never assume you are still where you last were.

<!-- checkout-root-anchor:begin
     EXECUTED verbatim by
     tests/scripts/test_checkout_root_anchor_convention.py from a subdirectory
     of a temp checkout, asserting it answers with the checkout ROOT and not
     with cwd. Edit it into `pwd` or a hard-coded path and that guard goes
     red — which is the point. -->
- **Checkout root**: `git rev-parse --show-toplevel`
<!-- checkout-root-anchor:end -->

Two measured properties are why this and not `pwd`: it answers the same from
every directory inside the checkout, and from a directory inside no checkout it
refuses loudly — exit 128, `fatal: not a git repository`, nothing on stdout —
rather than handing back a path that is silently wrong.

It answers with the checkout you are STANDING IN, which inside a linked
worktree is that worktree's own root — the right answer for your task's files,
and the wrong one when you specifically need the MAIN checkout (`.taskmaster/`,
`claim_warm_worktree`'s `project_root`). `skills/do/SKILL.md` owns that other
derivation; take it from there rather than adapting this one.

Knowing the root is not enough on its own: a root printed in some earlier turn
does not reach inside a heredoc you write in a later one. Carry the anchor WITH
the probe.

<!-- anchored-probe-idiom:begin
     Also EXECUTED verbatim by
     tests/scripts/test_checkout_root_anchor_convention.py, which runs it from
     a subdirectory holding no CLAUDE.md of its own and then runs it AGAIN with
     the `cd` prefix stripped — the second run must fail with the
     FileNotFoundError this subsection exists to stop. -->
- **Anchor an ad-hoc probe**: `cd "$(git rev-parse --show-toplevel)" && python3 -c 'import pathlib; print(pathlib.Path("CLAUDE.md").read_text().splitlines()[0])'`
<!-- anchored-probe-idiom:end -->

Prefixing a probe this way puts every path inside it on repo-relative footing
no matter which directory the call started in — including inside a
`python3 - <<'PY'` heredoc, which is exactly where the sighting behind this
subsection failed. It does not have to be re-derived per path, and it is
cheaper than reasoning about where you currently are.

The `Read`, `Glob` and `Grep` tools need the same care: give them an ABSOLUTE
path. `Read` with one is unaffected by the Bash cwd, but a relative or omitted
`path` given to `Grep` or `Glob` resolves against that same drifted cwd —
measured 2026-09-27 (CLI 2.1.283), `Grep` answered "Path does not exist:
orchestrator/src/orchestrator. Note: your current working directory is
.../orchestrator/src".

Leave a directory before you delete it. In an interactive session, a shell
that `cd`'d into a scratch worktree or a `mktemp -d` dir and then removed it is
stranded: the next call is refused unrun ("Working directory ... no longer
exists, so this command was not run"), even one that opens with an absolute
`cd`. Neither `cd ..` from a subdirectory of the removed tree nor the anchor
above gets you out of a scratch worktree: both leave the shell inside it. Do the
entered work in a subshell, `( cd "$D" && ... )`, or pass the directory
instead (`git -C`, `uv run --directory`). Another process can strand the
shell the same way: a `.worktrees/<id>` task worktree is removed when its task
merges or is cleaned up, and another session can `git worktree remove` a
scratch tree. So inspect a checkout you do not own through `git -C` or
absolute paths rather than `cd`-ing into it. The full rule's single home is
`orchestrator/src/orchestrator/agents/bash_cwd_guidance.py::DELETED_CWD_GUIDANCE`.

## Memory Usage

### When to read memory
- **Session start** — build the briefing in `/memory` → "Context Briefing" (`.claude/commands/memory.md`): the conventions of the area you will work in, and the context of your task.
- **Encountering unfamiliar entities** — `get_entity` to understand relationships
- **Before architectural decisions** — search for prior decisions and rationale
- **Tasks with memory_hints** — only if you can actually see them. `metadata.memory_hints`
  is currently a **reconciliation-internal** channel: the sole consumer is recon Stage 1's
  context assembler, and no orchestrator-dispatched task role holds `get_task`, so a
  dispatched agent cannot read its own hints. An interactive session (which does hold
  `get_task`) can read and execute them. Dispatched agents get their memory context from
  the briefing's `# Context` block instead. Task **3254** decides whether to wire hints
  through to agents or retire the channel; until it lands, don't plan around them.

### When to write memory
- **Decisions made** — immediately, don't wait until session end
- **Conventions discovered** — coding patterns, naming rules, project norms
- **Session end** — reflect and write observations, summaries of what was accomplished
- **What to record** — what happened, with its date, and the task it is about, declared in `entities`. Leave a task's status to the task store: status words go stale. A write reply that names or declares a task carries `task_facts`, that task's live facts; read it. Full text: `/memory` (`.claude/commands/memory.md`).
- **Tagging a write** — `add_memory` takes an optional `metadata` dict with five reserved keys: `topic`, `canonical`, `kind`, `parent_id`, `supersedes`. A small blessed set of conventional keys (`task_id`, `source`, `transition`, `stage` and a few more) is already known and does not warn — use those spellings rather than an `x_` variant; any key outside that set warns to a census line unless you prefix it `x_`. `fused-memory/src/fused_memory/memory_metadata.py` is the single normative source for their shapes and rules (contract: `docs/prds/memory-metadata-vocabulary.md` V1) — read it there rather than from a summary.
- **Before writing a gotcha-class `procedural_knowledge` or `preferences_and_norms` entry** — `search()` first for existing coverage; if a near-duplicate already exists, consolidate into/update it instead of writing a new one. (`fused-memory/scripts/audit_duplicate_memories.py` is the automated backstop sweep for whatever slips through.) `add_memory` now ENFORCES this at write time with two guards of different scope: (1) a deterministic topic-cluster guard covering BOTH categories, which soft-blocks content matching a known-contradictory topic cluster (error_type `ProceduralKnowledgeKnownTopicClusterWriteRejected`); and (2) a cosine near-duplicate guard that remains `procedural_knowledge`-only, which soft-blocks content matching an existing entry at high similarity. Both guards fire only on an explicit `category=` argument — a `category=None` write that auto-classifies to `procedural_knowledge` is covered by neither. Override either with `metadata={'allow_near_duplicate': True}` only for genuinely distinct content. Full statement: `fused-memory/src/fused_memory/server/tools.py::add_memory` docstring.

### Write operations

Prefer `add_memory` (0-3 LLM calls) over `add_episode` (5-15); category
routing is in the fused-memory server instructions.

```
add_memory(content="Task 3127 moved retries into the caller because they hid latency",
           category="decisions_and_rationale", project_id="dark_factory",
           agent_id="claude-interactive", entities=[{'kind': 'task', 'id': 3127}])
```

## Write-Tagging Convention

Always pass these parameters on write operations:
- **`project_id`**: `"dark_factory"`
- **`agent_id`**: descriptive identifier, e.g. `"claude-interactive"`, `"claude-task-7"`, `"reconciliation-stage-1"`
- **`entities`**: declare what the write is about (`[]` if nothing), e.g. `[{'kind': 'task', 'id': 3127}]`. Omitting it always succeeds; a declaration your own content contradicts is rejected.

## Task Routing

All task operations go through **fused-memory MCP tools** — not the
Taskmaster CLI or Taskmaster MCP directly. This ensures the
TaskInterceptor emits reconciliation events for state transitions. Use
`project_root: "/home/leo/src/dark-factory"` for all task operations on
this repo. Status transitions (`done`, `blocked`, `cancelled`, `deferred`)
trigger targeted reconciliation automatically.

**When filing a task with dependencies, wire them under
`planning_mode=True` → `add_dependency` → `commit_planning`** — a plain
`submit_task` followed by `add_dependency` races the scheduler. Verify a
filed batch with `get_task`, not `search_tasks`. The search corpus holds
every task `submit_task` filed outside planning mode, whatever its status
since (`deferred` included), but it gains a planning-mode batch only at
`commit_planning`
(`fused-memory/src/fused_memory/middleware/task_interceptor.py::TaskInterceptor.index_committed_tasks`),
and its hits are ranked by similarity rather than looked up by id.

The full task-authoring reference — field shapes, validation rules, and
dispatch policies for cross-project `"project_id:task_id"` external deps,
`metadata.delivered_checks` capability gates, the `complexity='simple'`
fast path, `task_kind='deterministic'` (before_done, always_escalates,
predicate checks), `metadata.milestone` (dated/delayed), per-task
`metadata.model_overrides` pins, `done_provenance` kinds, and the
metadata vocabulary/census (Tier-A blessed keys, Tier-B canonical
spellings, Tier-C `x_` namespace) — lives in **`docs/task-authoring.md`**.
Consult it before authoring any of those fields; the shapes are
validated at write time and a malformed spec is rejected.

### Forensic reads of tasks.db

Read-only sqlite against the live store is the right tool for FORENSICS —
asking what the store says right now, mid-incident or mid-census. Operations
still go through the MCP tools above; a direct write skips the reconciliation
events the interceptor exists to emit.

Two things about that store are not derivable from your cwd or your memory.
WHERE it is: `.taskmaster/` is not tracked in git, so it exists only at the
MAIN checkout and never inside your worktree — and the `.taskmaster/tasks.db`
one directory above the real `.taskmaster/tasks/tasks.db` is a 0-byte decoy
whose every query answers `no such table: tasks`. WHAT SHAPE it is: neither
its columns (`no such column: created_at`) nor its value types (an INTEGER
column hands you an `int`, so a string method on a task id raises
`AttributeError`) survive being remembered. Ask the database; never guess.

<!-- tasks-db-schema-lookup:begin
     EXECUTED verbatim by tests/scripts/test_tasks_db_schema_convention.py.
     Degrade it into a hand-written sqlite query and that guard goes red —
     which is the point: the recipe stays certified to actually run. -->
- **Task store shape**: `python scripts/tasks_db_schema.py`
<!-- tasks-db-schema-lookup:end -->

It resolves the live store from wherever you are standing (`--db` and
`--project-root` override), prints every table with each column's declared
type and the Python type its values arrive as, and refuses loudly rather than
reporting an empty schema. It states no column names of its own, deliberately:
the store is the only copy of them that cannot be stale.

The reconciliation TICKET store, which holds the `tkt_…` ids `submit_task`
returns, is a second store with the same two traps. WHERE it is: one
fused-memory server serves every project on this host, so ONE ticket store
serves them all, in that server's reconciliation data dir:
`/home/leo/src/dark-factory/data/reconciliation/tickets.db`. `data/` is
untracked, so no worktree has one, and `fused-memory/data/tickets.db` is a
0-byte decoy. The location's one home is
`fused-memory/src/fused_memory/config/checkout_anchor.py::resolve_data_dir`
(`reconciliation.data_dir` in `fused-memory/config/config.yaml`, overridable by
`RECONCILIATION_DATA_DIR`). WHAT SHAPE it is: its key is not a task store's
`id`, and the same tool answers with `--db`.

<!-- tickets-db-schema-lookup:begin
     EXECUTED by tests/scripts/test_tasks_db_schema_convention.py, with the
     store swapped for a fixture. Degrade it into a hand-written sqlite query
     and that guard goes red. -->
- **Ticket store shape**: `python scripts/tasks_db_schema.py --db /home/leo/src/dark-factory/data/reconciliation/tickets.db`
<!-- tickets-db-schema-lookup:end -->

## Model Routing

The orchestrator resolves `(model, effort, budget_usd, max_turns)` for
every LLM invocation through a single layered resolver
(`orchestrator.routing.resolve_route`): per-task
`metadata.model_overrides` pin → first matching `routing.rules` policy
rule → per-role config → role default, each layer validated fail-safe
against `routing.allowed_models` (a dispatch is never blocked by a
routing mis-config; rejections are recorded on the `routing_decision`
event and `task.metadata.routing`). `claude-fable-5` is deliberately not
yet in the stock allowlist. The operator-facing `routing.*` config
reference (rule vocabulary, ladder bumps, per-model ceilings,
`usage_cap.scoped_cap_models`) is in **`OPERATIONS.md` §"Model routing"**;
the task-author pin is in `docs/task-authoring.md`.

## Session Lifecycle

### Starting a session
1. Build the context briefing in `/memory` → "Context Briefing" (`.claude/commands/memory.md`). Its query phrasing has one home, `shared/src/shared/briefing_queries.py`; this file does not restate it. There is no project-overview search: for orientation read the documents that section's "Two queries are absent on purpose" paragraph names.
2. Read task state narrowly, as item 3 of that section says. Never call `get_tasks` without `statuses` and `fields`.
3. If working on a specific task, read it with `get_task` — and if it carries
   `memory_hints`, execute the hint queries. This works in an **interactive** session;
   an orchestrator-dispatched task agent holds no `get_task` and cannot do it (see
   "When to read memory" above, and task 3254).

### During a session
- Write decisions and discoveries immediately via `add_memory` — don't batch until the end
- Use `search` before making architectural choices to check for prior decisions

### Ending a session
Reflect and write each as a separate `add_memory` call:
- What decisions were made and why
- What conventions were discovered or established
- Brief session summary (what was accomplished, what's left)

Use `/memory` for detailed guidance on writing effective memories.

## Orchestrator Config Reload

`mcp__escalation__reload_config` hot-applies an
`dark-factory-orchestrator.yaml` edit to a **running** orchestrator
without a restart (it always re-reads that process's own
`ORCH_CONFIG_PATH`, never another project's). **Reloaded ≠ everything took
effect** — always read the returned `applied` / `restart_required`
dispositions, not just the top-level `reloaded` flag. Full tier lists and
workflow: **`OPERATIONS.md` §"Config reload vs restart"** and
`plans/config-hot-reload-prd.md`.

Confirm that a name IS an orchestrator config key before you plan around
it: its tier, how an edit lands, what depends on it.

- **Config key**: `uv run --project orchestrator orchestrator describe-config-key <dotted.path>`
Exit 0 prints the key's type, accepted values and reload tier. Exit 1 means no
such key, and the output names any field that takes the name as a value or
holds a key of that name under another parent. A name in a PRD, or in a
field's value, is not a key until this says it is. Detail: `OPERATIONS.md` §6.

## Orchestrator Fleet Redeploy

Three deliberately orthogonal restart mechanisms act on the fleet:
watchdog **liveness** probes (revive a wedged unit immediately, no clock),
the watchdog **staleness** backstop and the merge-landed **coordinator**
(both invoke `scripts/restart-all-orchestrators.sh` and read one 72h
fleet-deploy clock; the long window is deliberate, amortizing the throughput
cost of deploys, and deliberate deploy tasks are allowed for high-value
changes). Don't conflate them when debugging a
restart, and run `scripts/orchestrator-watchdog.py --report` (strictly
read-only) before manually restarting anything. Full model, `--report`
column reference, and the soak signal to watch:
**`OPERATIONS.md` §"Fleet redeploy & watchdog"**.

Restart sweeps hold a lease, with known residuals: read `--report`'s
`FLEET-LEASE:` line rather than assuming. `--drain` mechanics:
`OPERATIONS.md` §"Reading a drain".

## Working in the main checkout

The `project_root` checkout (`/home/leo/src/dark-factory`) is **machine-operated**
— the merge worker, the startup reconciler, and git hooks all act on it
directly, not just interactive agents.

- For a direct-to-main commit under contention, use `git commit --only <path>`
  (not a bare `git commit`) so you don't sweep up unrelated staged/dirty state
  from a concurrent process.
- `pre-commit` runs the merge gate's module checks **only for modules with
  staged `.py` changes**, plus `root:type` for a staged repo-root `.py`
  (`hooks/project-checks` via
  `scripts/hook_module_checks.py`, task 8531). A commit mapping to none prints
  `merge-gate checks skipped (...)` and is quick. A docs-only commit runs the
  `scripts/merge_screen.yaml` screen instead (about 10 s warm) when it stages
  anything under `plans/`, `docs/` or `review/`, or a `*.yaml`/`*.json`/`*.md`
  outside a workspace package, root-level docs such as this file included;
  other docs-only commits skip the merge-gate checks. A staged file that
  `scripts/hook_file_readers.yaml` maps also runs the tests that read it
  (`reader:` units; about a minute for `dark-factory-orchestrator.yaml`).
  When a commit stages Python or such a file, pass `timeout: 300000` (or
  higher) to `Bash`, or run detached via `setsid` and poll, rather than
  letting the default timeout kill it mid-hook.
- `git commit --only` holds `.git/index.lock` for that **entire** hook run,
  and under a held lock `git stash create` fails silently (rc=1, empty
  stdout *and* stderr). The merge worker therefore **stands off** for up to
  `git.merge_park_lock_grace_seconds` (default 300s, matching the pre-commit
  budget above) whenever `project_root` has main checked out and the index
  lock is held: a docs-direct-commit-on-main now merely *delays* a merge
  instead of halting the queue, and no operator rescue is needed for this
  case. If the grace still expires, that one merge is blocked per-task (see
  `park_lock_contended` in `OPERATIONS.md`) — the queue keeps running.
- A direct-to-main commit may land while a merge verify is in flight; it
  costs that merge one full re-verify, about what the same change would pay
  going through the merge queue (INV-1 runs the full gate on a docs-only
  merge). However disjoint the files, the re-verify is forced:
  `orchestrator/src/orchestrator/merge_lane/gates.py::_disjoint_skip_blockers`
  refuses the disjoint skip here on two counts — this project's
  `merge_verify_breadth: "full"` (a whole-tree gate), and drift the queue did
  not itself land green (commit `fa95988c8e`). A train pays the same price:
  it re-verifies its rebased tip, then lands (task 5070), so a moved main no
  longer derails a train. Batch direct commits rather than landing a burst:
  each one restarts the in-flight merge's re-verify, and more than
  `MAX_CAS_RETRIES` (5) in one flight blocks that merge. What the lane must
  never do is jam tasks in a hard-to-notice way; one extra verify is
  acceptable.
- **Never** run `git stash` in **any** dark-factory checkout — `project_root`
  or a `.worktrees/<id>` task worktree. `refs/stash` is a single ref in the
  shared `.git` dir and is *not* per-worktree, so every checkout pushes onto
  the same stack, which the merge worker's advance path also consumes
  (incident `13674d3c68`). A stash you push can be popped out from under you
  by an unrelated process, and a `stash pop` on a clean tree can apply another
  task's WIP into yours. Park WIP as commits on a branch instead.

## Killing processes on this host

- **Never** kill by a bare program or script name. `pkill -f PATTERN` and
  `kill $(pgrep -f PATTERN)` match the full command line of **every** process
  on this shared host: every project's merge verifies, the offline lane, and
  production systemd timers. On 2026-11-02 a read-only `/team` investigation
  subagent stopped its own `/tmp/s2/c.sh` loops by killing whatever
  `pgrep -f 'c\.sh'` returned. `c\.sh` matches any "gc.sh", so that one
  command SIGTERMed the offline lane's
  `orchestrator/tests/warm-lane/test_warm_lane_gc.sh` run and reify's
  production `reify-warm-lane-gc.service` (task 8231).
- Stop what you launched by the pid, process group or session id you captured
  at launch: `setsid` plus a recorded session id, or the task id `Bash`'s
  `run_in_background` returns. Failing that, anchor the pattern on your own
  absolute path and preview it with `pgrep -af` before killing. A `pkill -f`
  whose pattern appears in your own command line also kills the shell running
  it ("Exit code 144").
- The full rule's single home is
  `orchestrator/src/orchestrator/agents/pkill_guidance.py::PKILL_SELF_MATCH_GUIDANCE`.

## Reference

- **Design docs**: `DESIGN.md` (fused-memory architecture),
  `fused-memory/src/fused_memory/reconciliation/prompts/` (reconciliation
  stage/judge prompt sources), `RECONCILIATION_PLAN.md`
- **Memory skill**: `/memory` — detailed reference for memory operations, categories, search patterns
- **Config**: `fused-memory/config/config.yaml`, `.mcp.json`
- **Design invariants**: `docs/legibility/design-invariants.md` — checkable invariants gating `/prd` decompose (G7) and `/review` phase 2
- **Verify-result cache**: `OPERATIONS.md` §11a "Verify-result cache" — per-role modes, unit outcomes, audit and kill switch, R-cache-1/2 pointers
