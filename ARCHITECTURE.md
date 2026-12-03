# Architecture

This document explains how dark-factory is put together: what processes run,
how a task moves from submission to `done`, who the agents are, how code
lands on `main`, how escalations reach a human, and what to watch out for. It
is written for someone who has cloned this repo and is about to point it at
their own project.

For narrower or deeper detail, see:
- [README.md](README.md) — what dark-factory is and how to try it.
- [SETUP.md](SETUP.md) — installing backing stores and wiring a new project.
- [OPERATIONS.md](OPERATIONS.md) — the operator runbook (config reload, fleet
  redeploy, model routing, troubleshooting).
- [docs/task-authoring.md](docs/task-authoring.md) — how to write tasks
  (dependencies, `task_kind`, milestones, metadata vocabulary).
- [DESIGN.md](DESIGN.md) — the fused-memory subsystem (Graphiti + Mem0) in
  detail.
- [RECONCILIATION_PLAN.md](RECONCILIATION_PLAN.md) — how memory and tasks
  stay consistent with each other and with git history.

---

## 1. System overview

dark-factory is an autonomous software factory: long-running processes that
pull tasks from a queue, dispatch them to Claude agents that plan and
implement changes in isolated git worktrees, verify and review the result,
and land it on `main` through a merge queue — with a three-tier escalation
ladder surfacing anything an agent can't resolve to a human.

Three kinds of long-lived process:

- **One orchestrator process per target project** — the thing that actually
  runs tasks against a codebase, one instance per onboarded project (see
  [SETUP.md](SETUP.md)). It is a single Python process
  (`orchestrator/src/orchestrator/harness.py`, class `Harness`) running
  roughly a dozen cooperating asyncio components: a scheduler, a speculative
  merge worker, an in-process escalation/merge-queue server, a watcher
  supervisor that spawns Claude CLI subprocesses, an offline test lane, and
  several background sweeps. §2 breaks this down.
- **One shared fused-memory service for the whole fleet** — a single process
  (`fused-memory/src/fused_memory/server/main.py`) every orchestrator, the
  dashboard, and interactive Claude sessions talk to. It fuses a temporal
  knowledge graph (Graphiti, backed by FalkorDB) with a vector memory store
  (Mem0, backed by Qdrant) and proxies task management (Taskmaster AI) — see
  [DESIGN.md](DESIGN.md). It also runs its own reconciliation harness and a
  separate escalation queue for reconciliation-integrity findings.
- **One dashboard process** that reads (never writes) the state produced by
  the above — active tasks, merge queue, escalations, costs, burndown — over
  a web UI.

Humans and human-driven agents interact with all of this through Claude Code
**skills** (`/orchestrate`, `/unblock`, `/prd`, `/escalation-watcher`,
`/review`, etc. — see `skills/`), not by calling the underlying processes
directly.

### Process topology

```mermaid
flowchart TB
    subgraph orch["orchestrator-&lt;project&gt;.service (Harness, one process)"]
        direction TB
        SCHED["Scheduler<br/>(dispatch loop)"]
        MERGE["SpeculativeMergeWorker<br/>(merge-worker)"]
        ESC["Escalation + merge-queue<br/>FastMCP/uvicorn server<br/>(in-process, port 8100/8102)"]
        WSUP["Watcher supervisor<br/>(spawns L1 rotations)"]
        OFFL["Offline lane<br/>(heavy tests, off hot path)"]
        SWEEPS["Background sweeps<br/>(stranded-reconcile, main-tip-sweep,<br/>no-landings-breaker, orphan-l0-reaper, ...)"]
        RESTART["StaleServiceRestartCoordinator"]
    end

    L1["escalation-watcher-auto<br/>(Claude CLI subprocess,<br/>spawned per rotation)"]
    WORKTREES[(".worktrees/&lt;task&gt;/<br/>per-task git worktrees")]

    subgraph fm["fused-memory.service (one process, shared)"]
        direction TB
        MCP8002["MCP tool surface<br/>:8002"]
        RECON8003["recon_report namespace<br/>:8003"]
        RECONESC["Reconciliation harness +<br/>its own escalation server<br/>:8103"]
    end

    FALKOR[("FalkorDB<br/>:6379<br/>(graph store)")]
    QDRANT[("Qdrant<br/>:6333-6334<br/>(vector store)")]

    DASH["dashboard.service<br/>:8080<br/>(read-only web UI)"]
    WATCHDOG["orchestrator-watchdog.timer<br/>(TCP-probes escalation ports,<br/>fleet staleness redeploy)"]

    HUMAN(("Human /<br/>interactive Claude session"))
    L2WATCH["/escalation-watcher<br/>(interactive, port 8102/8100)"]
    RECONWATCH["/recon-escalation-watcher<br/>(interactive, port 8103)"]

    SCHED --> MERGE
    WSUP -- "spawns subprocess" --> L1
    L1 -- "promote_to_l2 /<br/>get_pending_escalations" --> ESC
    SCHED --> WORKTREES
    MERGE --> WORKTREES

    orch -- "task/memory reads & writes" --> MCP8002
    fm -- "consumed by every orchestrator,<br/>dashboard, interactive sessions" --> orch

    MCP8002 --> FALKOR
    MCP8002 --> QDRANT

    DASH -- "reads project configs for ports" --> ESC
    DASH -- "reads" --> MCP8002
    WATCHDOG -- "TCP probe /<br/>systemctl restart" --> ESC
    RESTART -. "detached restart scripts<br/>(fused-memory, dashboard)" .-> fm

    ESC -- "L2 escalations" --> HUMAN
    L2WATCH --> ESC
    HUMAN --> L2WATCH
    RECONWATCH --> RECONESC
    HUMAN --> RECONWATCH
```

---

## 2. Process topology in detail

### 2.1 The orchestrator process (`Harness`)

Entry point: `orchestrator/pyproject.toml` (`orchestrator = "orchestrator.cli:main"`)
→ `orchestrator/src/orchestrator/cli.py` `main()` → `Harness.run()`
(`orchestrator/src/orchestrator/harness.py`, class `Harness`).

It is **one process** — no separate scheduler daemon, merge daemon, or
escalation server binary; all of it is asyncio tasks inside `Harness`.
`Harness._build_lifecycle_registry()` registers an ordered `LifecycleRegistry`
(`orchestrator/src/orchestrator/background_service.py`) that starts, in
order: `escalation-server`, `merge-worker`, `offline-lane`,
`orphan-l0-reaper` (conditional), `terminal-status-watcher` (conditional),
`watcher-supervisor`, then the conditional sweeps `stranded-reconcile`,
`main-tip-sweep`, `no-landings-breaker`, `deterministic-recon-sweep`,
`warm-lane-gc`. `escalation-server` and `merge-worker` start first so the
rest of the system has somewhere to file problems and somewhere to land
code from the moment it comes up.

The **scheduler** (`scheduler.py`, class `Scheduler`) is not a lifecycle
entry — it's driven directly by `Harness.run()`'s own loop, calling
`Scheduler.acquire_next()` to decide what to dispatch next (§3.3).

**Escalation and the merge queue share one server.** The same in-process
FastMCP app (`escalation.server.create_server`, wired in
`Harness._start_escalation_server`) hosts both the escalation tools
(`escalate_blocker`, `resolve_issue`, `get_pending_escalations`, ...) and the
merge-queue tools (`merge_request`, `merge_status`, `get_merge_queue`,
`halt_merge_queue`), on `escalation.host`/`escalation.port` from the
project's config — default `127.0.0.1:8100`; this repo overrides it to
`8102` (port map in §2.3).

The **watcher supervisor** is on by default but does *not* run L1 triage
in-process: it periodically checks whether there's anything actionable to
triage, and if so spawns a **Claude CLI child process**
(`asyncio.create_subprocess_exec` in `agents/invoke.py`) running the
`escalation-watcher-auto` skill against the escalation server over loopback
HTTP, bounded by crashloop/backoff/cost-ceiling guards. This is a different
"watcher" from the inotify-based CLI helper
(`escalation/src/escalation/watcher.py`) that a per-task steward spawns just
to wake itself on new escalation files — don't conflate the two.

The **restart coordinator** (`service_restart.py`,
`StaleServiceRestartCoordinator`) also lives inside the harness, not as a
separate process — it arms on merge-landed events and fires detached
restart scripts for fused-memory, the dashboard and the orchestrator fleet
itself (the last passes `--drain`; see
[OPERATIONS.md](OPERATIONS.md)).

### 2.2 fused-memory (shared, one process, three ports)

A single long-lived process (typically `fused-memory.service`), one instance
for the whole fleet. Entry: `fused-memory/src/fused_memory/server/main.py`
`run_server()`. It binds **three HTTP servers in one process**:

- **`:8002`** — the primary MCP tool surface: Graphiti + Mem0 + Taskmaster,
  unified (see [DESIGN.md](DESIGN.md)).
- **`:8003`** — a second uvicorn instance serving the `recon_report` MCP
  namespace, run concurrently via `asyncio.gather` alongside `:8002`.
- **`:8103`** — the reconciliation harness's *own* escalation server, started
  in-process by `ReconciliationHarness._start_escalation_server`
  (`fused-memory/src/fused_memory/reconciliation/harness.py`) using the
  **same** `escalation.server.create_server` factory the orchestrator uses.
  Structurally it's a second, independent instance of the identical
  escalation-server code, scoped to reconciliation findings rather than
  task-pipeline findings (§6.1).

### 2.3 Everything else

- **Dashboard** — a separate process/systemd unit
  (`dashboard/dark-factory-dashboard.service`) plus a companion watchdog and
  load-sampler unit. Discovers orchestrator instances by reading each
  registered project's `dark-factory-orchestrator.yaml` (`escalation.port`);
  reads fused-memory and its own SQLite DBs read-only.
- **Client feed publisher** — `client-feed@<name>.service`, one instance per
  client project; setup-host renders the template and enables none. It reads
  that project's `tasks.db` and `runs.db` read-only, its verify archive, its
  git objects and its `in/` directory, and writes only its `out/`. Invariant
  and contract: `plans/client-feed-prd.md` §8 and §7. Operating it:
  [OPERATIONS.md](OPERATIONS.md) §"Client feed".
- **`scripts/orchestrator-watchdog.py`** — a systemd-timer oneshot
  (`OnBootSec=30`, `OnUnitActiveSec=60`). Its liveness pass TCP-probes each
  orchestrator's escalation port and revives a wedged unit immediately; its
  separate staleness pass *intends* at most one fleet-wide redeploy per 8
  hours (shared clock file `data/orchestrator/last_redeploy_orchestrator.json`,
  plus an in-flight lease), delegating to
  `scripts/restart-all-orchestrators.sh --drain`, a two-stage drain that,
  as the sweep reaches each unit, halts its merge admission and holds its
  restart while one of its merge verifies is in flight, until it ends or
  passes its own deadline (a per-unit cap and a sweep-wide ceiling bound the
  wait; units on pre-5371 code keep the old merge-idle gate). Full
  redeploy story (liveness vs. staleness vs. coordinator) in
  [OPERATIONS.md](OPERATIONS.md).

**Process → contains → talks-to**

| Process (unit) | Contains (in-process) | Talks to |
|---|---|---|
| `orchestrator-<project>.service` (`Harness`) | Scheduler; `SpeculativeMergeWorker`; escalation + merge-queue FastMCP/uvicorn server; watcher-supervisor loop (spawns `escalation-watcher-auto` subprocesses); offline-lane worker; conditional background sweeps; `StaleServiceRestartCoordinator` | fused-memory `:8002` (task store/memory); its own escalation server via loopback; detached restart scripts |
| `fused-memory.service` | Main MCP server (`:8002`); `recon_report` uvicorn (`:8003`); `ReconciliationHarness` incl. its own escalation server (`:8103`) | consumed by every orchestrator, the dashboard, and interactive sessions; `/recon-escalation-watcher` connects to `:8103` |
| `dark-factory-dashboard.service` | Dashboard web app (uvicorn `:8080`); companion watchdog + load-sampler units | reads project configs for ports; reads fused-memory `:8002`; reads SQLite DBs |
| `orchestrator-watchdog.timer`/`.service` | oneshot watchdog script | TCP-probes escalation ports; `systemctl --user` cycles wedged units; delegates fleet redeploys |
| interactive Claude sessions (`/escalation-watcher`, `/recon-escalation-watcher`) | separate CLI sessions, not a service | MCP clients to the escalation port (`:8100`/`:8102`) and/or `:8103`, plus `:8002` |

**Port map**

| Port | Owner | Purpose |
|---|---|---|
| 8002 | fused-memory (primary) | Main fused-memory MCP surface (Graphiti + Mem0 + Taskmaster) |
| 8003 | fused-memory (same process) | `recon_report` MCP namespace |
| 8100 | orchestrator (code default) | Default escalation + merge-queue MCP for projects that don't override it |
| 8102 | orchestrator (this repo's override) | This repo's escalation + merge-queue MCP; matches `.mcp.json` so interactive sessions share the same server |
| 8103 | fused-memory (reconciliation harness) | Reconciliation-integrity escalation queue (`recon_failure`, `recon_integrity_issue`, `recon_stale_run`, `recon_backlog_overflow`, `recon_cycle_stalled`), consumed by `/recon-escalation-watcher` |
| 8080 | dashboard | Web UI (uvicorn, bound to `127.0.0.1`) |
| 6379 | FalkorDB (docker) | Graph store backing Graphiti |
| 6333–6334 | Qdrant (docker) | Vector store backing Mem0 |

Each onboarded project gets its own unique escalation port (lowest free port
≥ 8100, allocated by `/factory-init`'s port finder), so multiple projects'
orchestrators can run concurrently without colliding.

### 2.4 Worktrees and sandboxing

Every in-progress task gets its own git worktree under
`.worktrees/<task-id>/` on branch `task/<id>` (`GitConfig.worktree_dir`,
default `.worktrees`), alongside ephemeral merge/probe/sweep worktrees
(`_merge-<uuid>`, `_mainprobe-<hex>`, `_mainsweep-<hex>`). Warm lanes
(pre-created, reused worktrees) exist in code (`warm_lane_pool.py`) but
default off and are not enabled for this project.

An OS-level write sandbox for the implementer, debugger and simple_task
agents is **enabled on this fleet** (`SandboxConfig`,
`agents/sandbox_dispatch.py`), with `backend: landlock` pinned in each
project's config. The shipped default stays off, so enablement is explicit
per-project config. Status and census: `docs/sandbox-fleet-status.md`; what
it does not cover: §9. This is separate from fused-memory's reconciliation
confinement (`reconciliation/sandbox_guard.py`), which is likewise enabled
and fail-closed in production.

---

## 3. Task lifecycle

### 3.1 Status vocabulary

Every task's status is one of (`shared/src/shared/task_statuses.py`):
`pending`, `in-progress`, `blocked`, `deferred`, `review`, `merge-deferred`,
`infra-hold`, `done`, `cancelled`. `done` and `cancelled` are terminal.
`deferred`, `blocked`, and `merge-deferred` are "workflow-preserve" states —
the task's in-flight plan and artifacts are kept, not discarded, while it
waits.

```mermaid
stateDiagram-v2
    %% entry
    [*] --> deferred: planning_mode submit
    [*] --> pending: normal submit (via curator)
    %% dispatch
    pending --> in_progress: dispatch
    %% completion
    in_progress --> done: merge lands
    merge_deferred --> done
    blocked --> done
    pending --> done
    deferred --> done
    infra_hold --> done
    review --> done
    %% park (atomic train)
    in_progress --> merge_deferred: parked in an atomic train
    %% requeue / re-pend
    in_progress --> pending: requeue
    blocked --> pending: re-pend
    merge_deferred --> pending
    deferred --> pending
    infra_hold --> pending
    review --> pending
    %% block
    in_progress --> blocked: unresolved failure
    pending --> blocked: deterministic gate (born-at-L2)
    merge_deferred --> blocked
    deferred --> blocked
    infra_hold --> blocked
    review --> blocked
    %% cancel (any non-terminal)
    pending --> cancelled
    in_progress --> cancelled
    blocked --> cancelled
    deferred --> cancelled
    merge_deferred --> cancelled
    infra_hold --> cancelled
    review --> cancelled
    %% infra hold
    in_progress --> infra_hold
    blocked --> infra_hold
    infra_hold --> in_progress
    blocked --> in_progress: resume (infra)
    %% review
    in_progress --> review
    review --> in_progress
    %% deferred (planning / park)
    pending --> deferred
    in_progress --> deferred
    blocked --> deferred
    %% terminal
    done --> [*]
    cancelled --> [*]
```

Legal transitions are a closed table (`shared/src/shared/task_transitions.py`)
enforced by fused-memory's `TaskInterceptor`, keyed by the actor making the
change — e.g. reconciliation is never allowed to transition a task *out of*
`in-progress`. The diagram above is that table in full, not a happy-path
sketch: every edge in it is a `TRANSITIONS` pair. `task_transitions.py` is the
authority — where the two disagree the table is right and the diagram is
stale, so an edge added there must be drawn here too (the diagram had lost 19
of them before this redraw). Many of the drawn edges are operator or sweep
recovery paths rather than normal flow —
`blocked --resume(infra)--> in-progress`, the `infra_hold`/`review` fan-outs,
and reconciliation's any-non-terminal → `cancelled` family. One recovery path
is deliberately *absent* from the table and so cannot be drawn: the rare,
audited `done`/`cancelled --reopen--> *` (requiring an explicit
`reopen_reason`), which `is_legal_transition` gates on its `reopen` flag
instead of on a `(from, to)` pair.

### 3.2 Submit

Tasks reach the queue through `mcp__fused-memory__submit_task`
(`fused-memory/src/fused_memory/server/tools.py`), in two modes:

- **Ticket/curator path (default).** `submit_task` persists a ticket
  (`{"ticket": "tkt_..."}`) and returns immediately; an async `TaskCurator`
  (`fused-memory/src/fused_memory/middleware/task_curator.py`) dedupes,
  combines, or creates the real task row in the SQLite backend
  (`<project_root>/.taskmaster/tasks/tasks.db`). When the curator cannot judge
  a submission (the reasons are
  `fused-memory/src/fused_memory/middleware/curation_deferral.py::DeferReason`),
  the ticket parks as `awaiting_curation` and the ticket janitor retries it
  until it gets a verdict; every create the curator did not judge is marked
  `metadata.dedupe_skipped`.
- **`planning_mode=True` path.** Used by `/prd` batch decomposition: writes
  the task directly in status `deferred`, bypassing the curator, so a whole
  batch of interdependent tasks can be authored and wired together (deps,
  metadata) before a single `commit_planning` call releases them all to
  `pending` at once.

Workflow roles (architect, implementer, steward, deep_reviewer) also file
fire-and-forget follow-up tasks via `submit_task` as they work.

### 3.3 Scheduler tick

`Scheduler.acquire_next()` runs a **23-phase pipeline** every tick
(`orchestrator/src/orchestrator/scheduler.py`, `_TICK_PHASE_ORDER`):

```
backfill_dep_status → backfill_terminal_dep_records → stale_sweep →
cooldown_gc → redispatch_stranded_blocked → external_dep_policy →
delivered_check_gate → drain_park_eviction → park_gc → stamp_milestone →
override_snapshot_gc → compute_priorities → reserve_now → override_diff →
build_candidates → landed_outbox_gate → already_landed_gate → starvation →
empty_candidate_gate → psi_gate → select_pins → select_timed_gates →
select_scored
```

The first phase that short-circuits ends the tick early; otherwise
`select_pins`/`select_timed_gates`/`select_scored` produce the next
`TaskAssignment`. A deterministic predicate or pure gate whose milestone has
opened dispatches ahead of the tier-scored candidates
(`orchestrator/src/orchestrator/timed_gates.py`). A task
becomes dispatch-eligible only once every dependency gate is satisfied:

- **Local dependencies** — must be `done`/`cancelled` (terminal); a
  dependency parked mid-atomic-train as `merge-deferred` is also accepted.
- **External (cross-project) dependencies** (`metadata.external_deps`) —
  resolved via `get_external_statuses`; satisfied only on exactly `done`
  (cancelled → immediate escalate-and-block; unresolvable → grace-then-
  escalate; resolver error → fail-safe wait). Full field reference:
  [docs/task-authoring.md](docs/task-authoring.md).
- **Delivered-checks** (`metadata.delivered_checks`) — a per-tick sweep
  (`_compute_delivered_check_cache`) asserts a claimed capability is
  actually present on the committed `main` tree, not just that the
  dependency's status reached `done`.
- **Milestones** (`metadata.milestone`) — a `dated` or `delayed` time gate,
  independent of `task_kind`.

Beyond dependency gates, a live-claimant check, a dispatch cooldown, and
fairness/starvation logic (skip-threshold parking for repeatedly-passed-over
tasks) all factor into whether a ready task is actually selected. Eligible
tasks are scored by
`score = TIER_BASE[priority] + min(age_alpha·age + cpm_beta·log1p(transitive_dependents), TIER_WIDTH-1)` —
tier-bucketed so priority dominates, with age and downstream fan-out
breaking ties within a tier.

### 3.4 Dispatch

`Harness._run_slot` first checks `scheduler.is_deterministic(task)` **before**
any worktree, branch, or agent is created. Deterministic tasks
(`task_kind='deterministic'`) go straight to the `DeterministicRunner` — a
small state machine with no git/agent involvement at all (§3.8). Everything
else builds a `TaskWorkflow`, scheduled under a semaphore bounding total
concurrent tasks (`max_concurrent_tasks`; the shipped package defaults
(`orchestrator/src/orchestrator/defaults.yaml`) set 24 for every project,
over a bare-schema fallback of 3).

### 3.5 PLAN / EXECUTE / VERIFY / REVIEW / MERGE (`TaskWorkflow._drive`)

For a normal task, `TaskWorkflow._drive()`
(`orchestrator/src/orchestrator/workflow.py`) runs, in order:

1. **Setup.** Pre-empt-race check → `set_task_status('in-progress', ...)` →
   `git_ops.create_worktree` (branch `task/<id>`, worktree
   `.worktrees/<id>/`) → task artifacts, kept outside the worktree so they
   survive a worktree reset and an orchestrator restart. Task-lifetime state
   (plan, iteration log, reviews, verdicts) lives in the task root
   `.worktrees/.task-meta/task-<id>/`, and per-dispatch exits in the lane
   root `.worktrees/.task-meta/<lane>/`. The two shapes are owned by
   `orchestrator/src/orchestrator/artifacts.py::TaskArtifacts.task_root_for`
   and `orchestrator/src/orchestrator/artifacts.py::TaskArtifacts.meta_root_for`,
   and each artifact's root by the routing table
   `orchestrator/src/orchestrator/artifacts.py::ARTIFACT_ROOTS`. The
   worktree's `.task/plan.json` and `.task/iterations.jsonl` are absolute
   symlinks into the task root
   (`orchestrator/src/orchestrator/artifacts.py::LANE_SYMLINKED_ARTIFACTS`),
   and each link dangles until its target is written: the plan link until
   the architect creates the plan, the iterations link until the first
   iteration is logged. A ghost-loop check (`_recover_if_already_merged`) sends an already-landed
   branch straight to `done`.
2. **Simple-task fast path (optional).** If `metadata.complexity == 'simple'`
   and no hard-blocker token vetoes it (`migration`, `architecture`,
   `integration test`, `design ... new`, `implement ... new feature`) and
   `metadata.force_full_path` isn't set, `_run_simple_task()` runs: **one**
   Sonnet agent (role `simple_task`) explores, plans, implements, and
   commits in a single session. Success falls through to VERIFY; any other
   verdict ends the dispatch there — done, blocked, or a requeue when the
   plan's file scope needs a module lock another task holds. Only a give-up
   (no plan, no step marked done, agent failure) discards the plan and runs
   the full architect path instead.
3. **PLAN.** `architect` explores the codebase, verifies its premises, and
   builds a step-by-step TDD plan (alternating test-step, implementation-
   step) via plan-tools (`create_plan`/`add_plan_step`/`confirm_plan`).
   Escape hatches let it report the task already done, blocked on a real
   dependency, unactionable, or built on a false premise, instead of forcing
   a plan.
4. **EXECUTE.** `_execute_iterations()` runs `implementer` iteratively over
   the plan: RED test → GREEN implementation → commit → mark the step done.
   In evals only, a cheap, read-only `judge` agent verdicts after each
   iteration whether the diff actually represents substantive completion —
   deliberately distrusting the plan's own step-done bookkeeping — and a
   substantive-completion verdict ends EXECUTE early. The eval runner turns
   it on through `judge_after_each_iteration`
   (`orchestrator/src/orchestrator/evals/runner.py::build_eval_orch_config`,
   shadow cells included); production leaves it off, so no production task
   is judged. Before EXECUTE, and
   again before the implementer resumes after each escalation resolution,
   the workflow checks that the lane `.task/plan.json` reads the task's plan
   (`orchestrator/src/orchestrator/artifacts.py::TaskArtifacts.lane_plan_fault`).
   It relinks once, and blocks the task as `infra_issue` if the link still
   does not. The relink WARNING records the size and sha256 of any regular
   file the relink replaces, and whether its bytes matched the plan.
5. **VERIFY.** Scoped test/lint/typecheck commands are derived per-module
   and run through a `VerifyRunnerPool` (prefers a remote runner, falls back
   to local). A failure hands off to `debugger` to fix it and re-verify,
   capped at `max_verify_attempts` (default 5) before escalating.
6. **REVIEW.** `reviewer_comprehensive` — currently the sole reviewer
   (historically several specialists, since consolidated) — reads the diff
   read-only and submits a verdict via a stdio verdict-tools MCP. Blocking
   issues trigger a bounded replan/amendment cycle (`max_review_cycles`/
   `max_amendment_rounds`). Independently, every `review.interval` merges
   (default 40), a `ReviewCheckpoint` runs `deep_reviewer` across recently-
   merged modules for cross-task integration issues, filing its own
   tasks/escalations if it finds any. Before its Phase 1 verification the
   checkpoint runs any project-declared `review.pre_test_commands` (e.g.
   rebuilding the frontend bundles e2e tests serve) in the main checkout,
   fail-soft: a failed or timed-out command is reported to the reviewer and
   in the saved report, never aborting the review
   (`orchestrator/src/orchestrator/review_pre_test.py`).
7. **MERGE.** `_submit_to_merge_queue()` hands the branch to the merge lane
   (§5).
8. **DONE.** `_finalise_merged_done()` refreshes `metadata.files` from the
   merge diff and calls `scheduler.mark_done(kind='merged', sha=...)`. Every
   write of `done` must carry a `done_provenance` (`kind='merged'` or
   `'found_on_main'` on the normal code paths — see
   [docs/task-authoring.md](docs/task-authoring.md) for the
   deterministic/operational provenance kinds) — enforced server-side and
   backstopped by `git merge-base --is-ancestor`.

### 3.6 Escalation on failure

An unresolved failure at any stage moves the workflow to `ESCALATED` and
starts a per-task `TaskSteward`
(`orchestrator/src/orchestrator/steward.py::TaskSteward`) — opus-backed, with
a lifetime budget, and owning every escalation for that task. Under the
default `steward_session_mode: fresh_per_l0` it handles each L0 in a fresh
Claude session, briefed in full plus a digest of the L0s it already concluded
and a count of the sessions that already ran on this L0 without concluding it
(both rendered by `orchestrator/src/orchestrator/agents/steward_digest.py`);
`resume` keeps one resumed session across L0s, the comparison arm of the
steward shadow eval (task 5820). `steward` is the **only** role permitted to
call `set_task_status` (enforced by an `AgentRole` capability assertion at
import time — §4). The
steward tries to resolve the issue itself; if it can't (budget exhaustion,
retry/timeout/empty-output cap, a missing worktree at preflight), it
auto-escalates to a human, starting the L1→L2 promotion path in §6.

`ESCALATED` has exactly **two** dispositions, and which one a task takes is
what decides whether its row stays `in-progress` or lands in `blocked`:

- **(a) In-slot bounded wait.** The workflow keeps its slot and its live
  claimant while `_ensure_steward_started()` → `_wait_for_resolution()` runs,
  so an `in-progress` row here is legitimate rather than stranded — the row
  still matches a live, heartbeating claimant (INV-6 `status-matches-liveness`,
  [docs/legibility/design-invariants.md](docs/legibility/design-invariants.md)).
  The wait is bounded by a **progress-refreshed idle window**, not a wall-clock
  deadline (task 3170): every observed advance of the steward's progress
  counter buys another full window, so the hold is one window for a silent
  producer and at most `steward_max_attempts +
  steward_max_timeouts_per_escalation` windows for a steward that keeps
  invoking its agent — bounded by the steward's own attempt ceilings, which is
  the property that makes it INV-7 `holds-owned-and-bounded`-legal. A record
  that is born-at-L2 (severity `critical`/`urgent`) or a non-info record at
  `level ≥ 2` (the predicate is `escalation/src/escalation/pins.py::needs_human`)
  short-circuits the wait immediately: the orchestrator does not hold a slot
  waiting on a human. This now covers **every** phase, MERGE entry included —
  `_handle_merge_gate_escalations`
  (`orchestrator/src/orchestrator/workflow.py`) replaced the old
  steward-less bail, which returned `ESCALATED` with no steward, no wait and no
  status write, leaving `in-progress` + NULL claimant + an open gating record
  with nothing running to advance it (task 3536 / PRD γ1 / spec §8-E1). An
  info L2 never short-circuits the wait, in any phase.
- **(b) Blocked exit.** When the wait concludes without resolution — idle-window
  expiry, steward re-escalation, or a gating record still open on the
  single-shot re-check — `_mark_blocked` parks the row `blocked` and frees the
  slot. The block reason names the hand-off that fired: 'Steward re-escalated
  to human' only when this wait's steward filed the hand-off
  (`orchestrator/src/orchestrator/workflow.py::_StewardReescalated`), otherwise
  'Gated by open L2 <ids>; no steward applicable' (`_NoStewardApplicable`,
  which also lists the L1 ids when an L1 hand-off ended the wait). The open
  escalation record then *is* the ownership token and the wake
  edge: resolving it re-pends the task (§6). The gate predicate itself
  (`_is_gating_escalation`) is untouched stop-the-line either way — nothing
  merges past an open gating record. An info record is never a gating record
  at any level, because the predicate consults `needs_human`, so a green,
  reviewed branch whose only open records are info merges.

**Info notes have a consumer chain, not a gate.** An `escalate_info` record
(severity `info`) never moves the workflow to `ESCALATED`, never gates, never
short-circuits the wait, and never vetoes recovery: the recovery sites read
`classify_pins`, where info is non-pinning (§3.7). Its consumers, in order:

1. The comprehensive reviewer. It is briefed with its own task's open
   agent-filed notes and returns a `note_dispositions` list in its verdict,
   which `TaskWorkflow._apply_note_dispositions` applies through
   `orchestrator/src/orchestrator/escalation_router.py::apply_reviewer_disposition`.
2. A steward that is already running for a blocking record.
3. The info-L0 router, run as the `disposition_info_l0s` entry of
   `TaskWorkflow._on_terminal_cleanups` — after `stop_steward`, before
   `release_lane` — on DONE, MERGE_DEFERRED, BLOCKED/ESCALATED and CANCELLED
   exits. A requeued (or plan-only) exit leaves its notes pending for the
   next incarnation's reviewer, and the orphan reaper backstops them (§6).

The post-merge success tail starts a steward only for a pending blocking L0
(`TaskWorkflow._pending_steward_l0s`). The decision table is
`escalation/src/escalation/disposition.py::route_info_l0`, and the rationale
is [plans/info-l0-disposition-router-prd.md](plans/info-l0-disposition-router-prd.md)
D1–D3 and D7.

Which exit status each outcome must write is specified normatively in
[docs/task-escalation-state-spec.md](docs/task-escalation-state-spec.md) §4
(the state × owner table) and §5 (the outcome contract).

### 3.7 Recovery and failure paths

The normative specification of the task-status × escalation-state graph is
[docs/task-escalation-state-spec.md](docs/task-escalation-state-spec.md) — §4
is the state × owner table, §5 the outcome contract, §7 the recovery and sweep
contract. This section is the *descriptive* introduction to it: where the two
disagree, the spec states the intent and the divergence is a defect (the spec's
§8 keeps the live divergence register). The two invariants this section leans
on, INV-6 `status-matches-liveness` and INV-7 `holds-owned-and-bounded`, are
stated normatively in
[docs/legibility/design-invariants.md](docs/legibility/design-invariants.md)
and are not restated here.

- **What `_mark_blocked` actually is.** `_mark_blocked`
  (`orchestrator/src/orchestrator/workflow.py`) is the choke point for
  `TaskWorkflow`'s **own** failure parks, and the only `blocked` writer that
  also spawns the dry-run unblock proposal. It is **not** the only writer of
  the status — every family below stamps `blocked` without it (anchors are
  function + file, deliberately not line numbers: these are god-files whose
  line numbers rot within days).
  - **Sibling workflow paths** — `_persist_blocked_row` (whose docstring says
    it deliberately bypasses `_mark_blocked` to avoid spawning
    `_spawn_dry_run_unblock`), train attribution `_attribute_train_failure`,
    and `_handle_terminal_exit_on_block`, reachable both from `_mark_blocked`
    *and* independently from the dispatch-time `TerminalExitRejection`
    handler.
  - **Harness escalate-and-block gates** (`harness.py`) —
    `_block_and_escalate_external_dep`, `_block_and_escalate_delivered_check`,
    `_block_and_escalate_cross_repo`, `_block_and_escalate_substrate_flip`.
  - **Table B `park`** — `_action_teardown_and_set_status` (`harness.py`), the
    human-resolution effect in §6.
  - **`DeterministicRunner`** — the `_file_*_and_block` family
    (`deterministic_runner.py`: `_file_infra_issue_and_block`,
    `_file_stop_instruction_and_block`,
    `_file_curator_adjudication_missing_and_block`,
    `_file_milestone_gate_and_block`,
    `_file_predicate_escalation_and_block`). Each wraps the status write in
    `try`/`except` and *log-and-swallows* a failure (the escalation is already
    durable), so it can file the record and still not write `blocked`. These
    are also the `pending → blocked` edge §3.8 depends on — no workflow, and
    so no `_mark_blocked`, is ever involved.
  - **Scheduler retry caps** — `trigger_retry_cap_exhausted`
    (`scheduler.py`).
  - **Human `release_workflow`** — `escalation/src/escalation/server.py`,
    which parks only on the no-live-claimant arm.
  - **Reconciliation** — `_sweep_block_orphan`
    (`fused-memory/.../reconciliation/targeted.py`), the `deferred → blocked`
    edge.
  - And the generic MCP surface: `set_task_status` validates only that the
    status string is in the vocabulary, so any client can write `blocked` with
    zero orchestrator involvement.

  The invariant that actually makes a block non-silent is therefore **not**
  single-writership but ownership: every `blocked` row is expected to carry an
  open escalation record or gate marker that owns its re-entry (spec §3-S3;
  INV-7 `holds-owned-and-bounded`), with the deterministic-MILESTONE park as
  the sanctioned carve-out. `infra-hold`, unlike `blocked`, *does* have a
  single production writer — `_mark_blocked(block_status='infra-hold')`, called
  from the infra-resume path in `workflow.py`.
- **Stranded tasks.** `Harness._reconcile_stranded_in_progress` (`harness.py`)
  sweeps `in-progress` tasks with no live claimant, delegating per task
  to `_reconcile_one_stranded`. Liveness is not guessed: it is the
  `claimant_run_id` + `heartbeat_at` + `is_stranded` oracle in
  `shared/src/shared/task_claimant.py`. The classification itself is a single
  table, `_RECOVERY` in
  `orchestrator/src/orchestrator/task_ground_truth.py`, keyed by
  (status × live-claimant × branch-state × escalation-veto × deploy-phase) and
  defaulting fail-safe to `LEAVE` for any shape it does not recognize —
  including every shape with a live claimant. The escalation element is the
  shared classifier's conservative done-flip answer
  (`classify_pins(...).vetoes_done_flip`, via
  `orchestrator/src/orchestrator/task_ground_truth.py::_shape`; see "Pin
  discrimination" below), not "any open record", so an `info`-severity-only
  record does not key it. `RecoveryAction` has five members:
  `MARK_DONE_WITH_PROVENANCE` (branch on `main` or carrying a merge
  marker → `found_on_main`, behind the provenance and delivered-checks gates),
  `REVERT_TO_PENDING` (branch off-main or gone, no vetoing record),
  `CONVERT_TO_BLOCKED` (a stranded, unclaimed `in-progress` row whose open
  record vetoes a done-flip, in any of the four branch states → `blocked`; see
  "Converting a pinned strand" below), `RE_FILE_ESCALATION` (a row that lost
  its record — re-files a `stranded_blocked` L1 and deliberately changes
  **no** status), and `LEAVE`.
  The matching sweep for stranded `blocked` rows is the scheduler phase
  `_phase_redispatch_stranded_blocked` (`scheduler.py`).
- **Pin discrimination — the sweeps and gates consume the shared
  classifier.** `escalation/src/escalation/pins.py::classify_pins`
  distinguishes a **dead own-L0** (`DEAD_L0`) from a **queue-backed L1/L2
  handoff** (`QUEUE_HANDOFF`) from a non-pinning `info` annotation, fails safe
  *to* pinning on an unknown severity, and treats an unreadable store as a
  distinguishable third result (`classify_pins(records=None)` →
  `store_unavailable`) rather than as "no records". One classification answers
  two questions. `PinReport.pins` is the recovery/redispatch veto: a
  dead-filer L0 does not pin, because its handoff has no consumer left.
  `PinReport.vetoes_done_flip` is the conservative MARK_DONE veto: a dead L0
  still vetoes, because a done-flip is terminal.
  The sweep-side predicates over that classification live in
  `orchestrator/src/orchestrator/recovery_pins.py`.
  - **Done-flip question (`vetoes_done_flip`).** `_RECOVERY`'s escalation
    element (`task_ground_truth.py::_vetoes_done_flip`, read by `_shape`), the
    done-flip gate `Harness._already_landed_dispatch_gate`, and
    `Harness._reconcile_one_stranded`'s blocked-arm MARK_DONE upgrade (branch
    on `main` or carrying a merge marker), the last through
    `recovery_pins.py::records_pin_blocked_done_flip`. This is why a
    genuinely-landed task carrying a lone `escalate_info` record does not
    re-dispatch forever (task 3534).
  - **Recovery question (`.pins`).** `Harness._reconcile_one_stranded`'s
    in-progress arm; its blocked-arm RE_FILE upgrade (branch off-main) and
    its CONVERT scoping clause, together with
    `Scheduler._phase_redispatch_stranded_blocked` (`scheduler.py`), through
    `recovery_pins.py::records_pin_blocked_recovery`; and the re-file dedup in
    `Harness._recover_stranded_deterministic_task`, through
    `records_pin_recovery` — so, unlike the stranded sweep's re-file dedup
    below, a dead-filer L0 does not suppress that re-file.
  - **Both blocked-arm predicates** carry the `MERGE_REMEDIABLE_ESC_CATEGORIES`
    relaxation, so a record set made up entirely of `stranded_blocked`
    records does not veto the merge it asks for. The recovery predicate
    applies it only while no record needs a human
    (`escalation/src/escalation/pins.py::needs_human`): a re-dispatch would
    meet the workflow gate that stops on that record, and the off-main
    verified-green submit goes straight to the merge queue and would merge
    past it, which repend-PRD D4 stop-the-line forbids (task 6145). They differ
    on exactly three inputs: a dead-filer L0 holds the done-flip but not the
    recovery; a lone `preexisting_main_break` record holds the recovery but
    not the on-main done-flip; and a human-held `stranded_blocked` record
    holds the recovery but not the done-flip.
  - **Owned-record question.** `Harness._reconcile_one_stranded`'s re-file
    dedup asks `records_would_duplicate_a_handoff`, which counts a dead-filer
    L0 even though it does not pin: the orphan-L0 reaper will promote it, so a
    second L1 filed now would duplicate it.

  Every site reads one classification, so the sites cannot disagree on how a
  record classifies by level, severity or liveness (INV-5
  `no-lockstep-duplication`); they differ only in which question they ask.
  The store's third
  state travels beside it: `TaskGroundTruth._resolve_open_escalations` reports
  an unreadable or absent store as a distinct flag
  (`TruthReport.escalation_store_unavailable`), never as a bare empty list,
  and it surfaces as `recovery_left` with reason
  `escalation_store_unavailable`. It is deliberately not folded into the
  disposition — an unreadable store alone does not pin, a standing decision
  documented at `task_ground_truth.py::_vetoes_done_flip` — and the
  scheduler's blocked sweep never flips a row when its queue is absent or its
  read raises.
- **Converting a pinned strand.** `_RECOVERY` maps a stranded, unclaimed
  `in-progress` row whose open record vetoes a done-flip to
  `CONVERT_TO_BLOCKED` in all four branch states, landed-but-pinned rows
  included; the normative rule is spec §7.2. The applier,
  `Harness._reconcile_one_stranded` (`harness.py`), writes `blocked`, files
  nothing and writes no `done_provenance`. It stamps `metadata.strand_converted`
  (`shared/src/shared/strand_conversion.py::StrandConverted`: `at`, `shape`,
  `pinning_escalation_ids`) and emits one `strand_converted` event naming the
  same records (`orchestrator/src/orchestrator/strand_conversion.py`).
  Conversion is a legibility action, not a recovery: the row keeps its pin
  and does not self-heal. Its exit is
  its record's resolution — by a human, or, for a dead-filer L0, by the
  supervised consumer that takes it once the orphan-L0 reaper has promoted it
  to L1 ("Orphaned L0 records" below) — where a `resume` re-pends it (§6).
  Every CONVERT row is keyed `in-progress`, so a converted row can never
  match one again: conversion is one-shot. A row that the
  blocked-arm upgrade clauses would move again on the next sweep —
  `orchestrator/src/orchestrator/recovery_pins.py::records_pin_blocked_recovery`
  is False, because it is pinned only by merge-remediable `stranded_blocked`
  records that no human holds, or only by dead-filer L0s — would not be at rest in `blocked`, so it
  is held at `LEAVE` instead. The write is observe-before-enforce, gated by
  `convert_to_blocked_enforce`
  (`orchestrator/src/orchestrator/config.py::OrchestratorConfig`). With it
  off, the sweep logs the conversion it would perform and holds the row at
  `LEAVE`, emitting the same `recovery_vetoed` row (reason
  `escalation_pinned`); with it on, it writes `blocked`. Which mode is live is
  that field's default plus any `dark-factory-orchestrator.yaml` override;
  promoting it is operator gate μ (task 3546,
  `plans/task-escalation-state-graph-prd.md`).
- **Orphaned worktrees.** `Harness._reap_orphan_worktrees` (`harness.py`)
  quarantines, then reaps, `.worktrees/*` directories left behind by a
  crashed or killed workflow.
- **Orphaned L0 records.** A *separate* sweep,
  `Harness._reap_orphan_l0_escalations` (`harness.py`), takes any L0
  escalation *record* older than `orphan_l0_timeout_secs` whose **filing**
  incarnation is provably dead, judged by the classifier's L0 liveness link:
  it routes a note the info-L0 router owns through that router and promotes
  any other record to L1 (§6 has the full predicate). A newer live workflow
  on the same task does not keep a prior incarnation's L0 alive. The two are easily conflated — one reaps
  directories, the other reaps queue rows.
- **Retry caps** bound every retryable failure mode (`requeue_cap`,
  `transient_requeue_cap`, `max_consecutive_infra_resumes`,
  `max_consecutive_merge_thrash`, `max_failure_signature_repeat`; shipped
  values in `orchestrator/src/orchestrator/defaults.yaml`) — past the cap,
  the task escalates instead of looping.
- **Park-and-stop.** If 15 or more distinct tasks land in `blocked` within
  an hour, the scheduler pauses itself entirely (in-flight work and the
  merge queue drain, then dispatch halts) until a human calls
  `resume_scheduler` — a circuit breaker against systemic breakage, not a
  per-task response.

### 3.8 Deterministic tasks (no LLM in the loop)

`task_kind='deterministic'` skips the pipeline above entirely — no worktree,
no branch, no agent, no diff. `DeterministicRunner` runs a small state
machine: an optional committed script (`metadata.before_done`), then an
optional born-at-L2 escalation (`metadata.always_escalates`), then `done`.
This expresses auto-deploys, act-then-ask gates, pure human gates, and (via
`before_done.kind='predicate'`) time-delayed autonomous checks — see
[docs/task-authoring.md](docs/task-authoring.md)'s "Deterministic tasks" and
"Milestones" sections for the full field reference; that's task-author-facing
configuration, not architecture, so it isn't repeated here.
The runner's internal dispatch state machine (idempotency and quiescence,
the `before_done` sub-paths, the pure gate's proof ladder) is documented in
[docs/deterministic-runner.md](docs/deterministic-runner.md).

---

## 4. Agent roles

All roles are declared in one registry
(`orchestrator/src/orchestrator/agents/roles.py`, `ROLES`), each an
`AgentRole` dataclass carrying its allowed MCP tool families, model, effort,
budget, and turn cap. `AgentRole.__post_init__` enforces at import time that
a role's `mcp_families` and `allowed_tools` stay consistent. Two invariants
matter most for reasoning about safety:

- **Only `steward` may call `set_task_status`.** Every other role reaches
  `done`/`blocked`/etc. indirectly, through the workflow's own choke points
  (`_mark_blocked`, `_finalise_merged_done`, `DeterministicRunner`) — no
  other agent can unilaterally declare a task's fate.
- **`sandboxed=True`** is set on `implementer`, `debugger` and
  `simple_task`. For those roles it is an OS-enforced write boundary on this
  fleet (Landlock; `docs/sandbox-fleet-status.md`), not just a scope
  declaration. §9 lists what it does not cover.

| Role | Stage | Purpose | Model / effort / budget / turns |
|---|---|---|---|
| `architect` | PLAN | Explores the codebase, verifies premises, builds the TDD plan | opus / xhigh / $15 / 180 |
| `implementer` | EXECUTE | RED test → GREEN implementation → commit, per plan step; sandboxed | sonnet / xhigh / $10 / 80 (routed to opus above ~12 steps or ~3 modules) |
| `debugger` | VERIFY failure loop | Fixes test/lint/typecheck failures with minimal changes; sandboxed | sonnet / xhigh / $5 / 50 |
| `reviewer_comprehensive` | REVIEW | Sole reviewer: test quality, reuse, architecture, performance, robustness; read-only | opus / high / $5 / 30 (config resolves `reviewer_comprehensive` → the `reviewer` config key) |
| `judge` | Post-EXECUTE-iteration, evals only (never in production) | Read-only completion verdict on the diff vs. the plan | sonnet / medium / $0.50 / 15 |
| `merger` | Merge-conflict resolution | Conservative conflict resolution with a drop-aware protocol | opus / xhigh / $5 / 50 |
| `steward` | ESCALATED (persistent, per task) | L0 escalation handling; the only role that may set task status | opus / high / $5 / 100 |
| `deep_reviewer` | ReviewCheckpoint (every ~40 merges) | Cross-task integration review; can file its own tasks/escalations | opus / xhigh / $15 / 100 |
| `simple_task` | Fast path (`complexity='simple'`) | Single-agent explore → plan → implement → commit; sandboxed | sonnet / high / $2.50 / 50 |
| `triage` (defined in `agents/triage.py`, outside `ROLES`) | Steward pre-triage of large suggestion batches | ACCEPT/SKIP classification of review suggestions | sonnet / medium / $2 / 25 |
| `module_tagger` (no `AgentRole`) | Pre-dispatch batch | Predicts `metadata.files` for module-lock prediction | haiku / medium / $2 / 30 |
| `unblock_auto` (skill-level) | `/unblock-low-risk`, watcher dry-run | Read-only, risk-labelled fix proposal | sonnet / high / $5 / 50 / 1200s |
| `escalation-watcher-auto` (skill-level) | L1 rotations | Triage loop over pending escalations; rotates on a time/count limit | sonnet / high / $40 per rotation / 400 turns |

A shared staging convention (`git add -- .`) and a background-task warning
apply to `implementer`/`debugger` specifically — both work inside a worktree
where other concurrent processes may also be touching files, so they're
told explicitly not to assume they're alone.

Every LLM invocation's `(model, effort, budget_usd, max_turns)` is actually
resolved by a separate layered resolver (per-task pin → policy rule →
per-role config → role default, each validated fail-safe against an
allowlist) — the table above gives each role's *default*; see
[OPERATIONS.md](OPERATIONS.md)'s "Model routing" section for the full
resolver and rule vocabulary.

---

## 5. The merge lane

Code lands on `main` through a **two-layer speculative merge queue**
(`orchestrator/src/orchestrator/merge_lane/worker.py`, class
`SpeculativeMergeWorker`, run inside the `merge-worker` lifecycle entry —
there is no separate merge process).

### 5.1 Submit/poll protocol

`merge_request` (on the escalation server, §2.1) takes a bounded wait
(`wait_secs`, capped at 100s — never unbounded) and either returns
`already_merged` immediately (fast path) or enqueues via
`coalesce_or_enqueue_merge_request`, which dedupes an in-flight branch by
marking the new request `attached` rather than double-queuing it.
`merge_status(request_id)` answers one of three kinds of `state`:

<!-- merge-state-vocab:begin partition=LIVE_STATES
     Mirrors shared/src/shared/merge_state.py::LIVE_STATES. Pinned by
     scripts/tests/test_merge_state_vocabulary_consistency.py. -->
- **live** (`queued`, `verifying`, `gate`, `finalizing`) — keep polling;
<!-- merge-state-vocab:end -->
<!-- merge-state-vocab:begin partition=TERMINAL_STATES
     Mirrors shared/src/shared/merge_state.py::TERMINAL_STATES. Pinned by
     scripts/tests/test_merge_state_vocabulary_consistency.py. -->
- **terminal** (`done`, `conflict`, `blocked`, `abandoned`, `superseded`);
<!-- merge-state-vocab:end -->
<!-- merge-state-vocab:begin partition=EPISTEMIC_STATES
     Mirrors shared/src/shared/merge_state.py::EPISTEMIC_STATES. Pinned by
     scripts/tests/test_merge_state_vocabulary_consistency.py. -->
- **epistemic** (`no_record`, `stale_record`, `journaled`, `unknown`) — what
  the server knows rather than what happened, each paired with a closed
  `reason`.
<!-- merge-state-vocab:end -->

`merge_request`'s own `status` is a separate vocabulary
(`shared/src/shared/merge_state.py::MergeSubmitStatus`), and `merge_status`
collapses its submit-only terminal values onto the poll terminal states
(`escalation/src/escalation/merge_status_answer.py::map_terminal_state`).
`merge_cancel` is the only way to actually
cancel a request — a disconnected client does **not** implicitly cancel; the
intent persists. The `/merge-queue` skill implements the correct
submit→poll contract for both humans and agents; prefer it over raw
`git merge`.

### 5.2 Two layers

- **Layer 1 — the speculative suffix.** A reorderable graph of queued
  requests, ordered by conflict footprint. A younger request that conflicts
  with an older one is bounced (a mechanical speculative rebase is tried
  first, and a clean rebase simply stays queued); a request whose rebase hits
  a real conflict, or that is bounced more than `MERGE_BOUNCE_CAP` times,
  resolves `blocked` with a needs-rebase `reason` (block category
  `merge_needs_rebase`).
- **Layer 2 — the frozen verify frontier.** The prefix of
  `{verifying} ∪ {landed}` requests is immutable; the actively-verifying
  request's tests run against that frozen prefix's tip, not a
  constantly-moving `main`.

**Speculation** lets a merger coroutine merge request N+1 against N's
*speculative* SHA while a verifier is still processing N, so verification
isn't serialized behind the slowest test suite in the queue. If N fails
verification, N+1 is re-merged against real `main` and re-verified. Requests
with disjoint file footprints bypass conflict ordering; conflicting
requests are resolved oldest-first by submission time. A
`NoLandingsCircuitBreaker` force-halts the scheduler and files an L2-info
escalation if the landing rate goes to ~zero while disk space is also
shrinking, auto-resuming once a clean landing happens or disk recovers.

### 5.3 Merge, post-merge verify, and red main

`classify_and_merge` checks branch presence, detects an already-merged
branch (preferring a snapshot-tip comparison to avoid false negatives),
performs the merge, and applies a drop-guard. `_run_post_merge_verify` then
re-runs the verify suite against the new `main` tip through the same
`VerifyRunnerPool`, bounded by retry budgets for timeouts, disk-full, and
narrowed-scope retries. `merge_verify_breadth` defaults to `full` (every
registered module's full suite at merge); `scoped` (touched modules only) is
the per-project opt-down, and task verify stays scoped by policy. The paired
policy is stated in the `merge_verify_breadth` comment of
`orchestrator/src/orchestrator/defaults.yaml`; see §9 for the cost caveat.

If post-merge verify goes red, the worker classifies whether `main` is
*genuinely* broken (vs. a transient host issue) via a deferred,
off-critical-path re-probe. A confirmed red `main` files a deduplicated L1
escalation and triggers auto-heal attempts. A specific fail-closed gate — an
unscoped post-merge typecheck failure — hard-aborts the autonomous
low-risk-unblock path entirely; fixing a genuinely red `main` from this
state is a human/steward-only action (see [OPERATIONS.md](OPERATIONS.md) and
the `unblock` skill).

### 5.4 Offline lane and halt tools

The offline lane (`orchestrator/src/orchestrator/offline_lane.py`) is a
singleton background worker that runs heavy test suites off the merge hot
path, snapshotting `main` at run start and coalescing advances — it never
gates a merge, and defaults to disabled (`git.offline_lane_enabled: false`). Each pass writes a record; each failing
test is a per-test episode that is filed as one fix task once reproduced on
`git.offline_lane_persist_passes` spaced passes, with one bounded level-1
escalation if the fix stays unlanded. Every non-outage red pass is recorded in
the flake ledger at call site `offline_lane`, and a cleared test, or a held red
that failed and passed at one head with no fix task filed, owes flake debt
whose de-flake task the ledger's drain files (`plans/offline-lane-red-path-prd.md`
D6). A command that declares an outage probe
(`outage_probe`) runs it after a red detection, and a probe that exits 75
naming a dependency makes the pass an outage, which is escalated, not filed.
The lane re-runs the probe alone until it passes, then closes its own
escalation and runs the command again (`plans/offline-lane-red-path-prd.md`;
runbook in `OPERATIONS.md`).
Operators can inspect and pause the merge lane directly: `get_merge_queue()`
gives a live snapshot (lane states, conflict graph, frozen prefix, metrics)
that the event store alone can't reconstruct; `halt_merge_queue`/
`unhalt_merge_queue`/`get_merge_halt_status` are operator-only controls, as is
`merge_relane`, which moves a request still waiting for the merger (or a
coalesced member's whole train) between the normal and high lanes.

A remote verify host never runs whatever code its checkout happens to hold.
Each dispatcher pushes its own deployed commit to the host as `refs/gate/<sha>`
and verifies in an immutable per-sha gate checkout built from it
(`orchestrator/src/orchestrator/remote_gate.py`, `remote_gate/ensure-gate.sh`),
reached through the host's `orchestrator` shim via `ORCH_GATE_BIN`. Before any
verify is spent a `gate-identity` handshake compares the gate's commit and
verify-wire fingerprint with the dispatcher's. A host that fails it, or whose
verify yields no usable verdict, is benched in the `skew` class (distinct from
an unreachable `ru` bench) and re-admitted by a passing `ensure-gate`; see
`OPERATIONS.md` §"Reading a verify-host bench".

---

## 6. The three-tier escalation ladder

Every escalation is one row in a single model
(`escalation/src/escalation/models.py`, class `Escalation`), distinguished
by `level`:

```
L0  level=0   producer: agent             consumer: blocking → steward (per-task, interactive-equivalent review)
                                                    info     → reviewer → running steward → info-L0 router
L1  level=1   producer: steward/workflow  consumer: escalation-watcher-auto (automated triage)
L2  level=2   producer: auto-watcher      consumer: human (direct — bypasses the auto-watcher)
```

```mermaid
flowchart LR
    A["Agent hits a problem<br/>it can't resolve"] --> L0["L0 escalation<br/>(per-task TaskSteward)"]
    L0 -- "steward resolves it" --> DONE1["resolved, task continues"]
    L0 -- "budget/retry/timeout cap,<br/>or missing worktree" --> L1["L1 escalation<br/>(escalation-watcher-auto rotation)"]
    L1 -- "watcher resolves it<br/>(incl. close_only carve-out)" --> DONE2["resolved"]
    L1 -- "promote_to_l2" --> L2["L2 escalation<br/>(root-cause deduped,<br/>members = contributing L1s)"]
    SENT["Sentinel roles<br/>(orchestrator-scheduler,<br/>orchestrator-deterministic, ...)<br/>severity critical/urgent"] -. "born at L2 directly" .-> L2
    L2 --> HUMAN["Human via resolve_issue<br/>(resume/restart/park/abandon/close_only)"]
```

- **L0.** A per-task `TaskSteward`
  (`orchestrator/src/orchestrator/steward.py::TaskSteward`), with a lifetime
  budget (§4), is the first responder for any workflow failure. Under the
  default `steward_session_mode: fresh_per_l0` it handles each L0 in a fresh
  Claude session with a full briefing plus a digest of the L0s it already
  concluded and a count of the sessions that already ran on this L0 without
  concluding it (both rendered by
  `orchestrator/src/orchestrator/agents/steward_digest.py`);
  `resume` keeps one resumed session across L0s, the comparison arm of the
  steward shadow eval (task 5820). An info L0 is consumed by
  the chain in §3.6, not by the steward ladder.
- **L0 → L1.** Two routes for a blocking record, and a third for info.
  Automatically,
  `TaskSteward._auto_escalate_to_human` files a fresh `level=1` escalation and
  dismisses the L0 when the steward exhausts its budget, hits a
  retry/timeout/empty-output cap, or finds its worktree missing at preflight.
  Deliberately, a steward that judges an L0 beyond its own reach re-escalates
  by calling `escalate_blocker(..., level=1)` (task 3236); `level` accepts only
  `{0, 1}`, since an agent must not self-mint an L2. `level=1` is **observed,
  not role-gated**: `agent_role` is a caller-supplied MCP argument, so a gate
  on it would be defeated by passing the string, and a hard reject would drop a
  legitimate steward re-escalation filed under an unexpected role spelling —
  the very swallow task 3236 fixes. A `level=1` from a role that is neither
  `steward` nor a harness sentinel is therefore filed *and* logged at WARNING
  naming the role and task_id. (Contrast the severity axis, which fails safe by
  *downgrading* rather than rejecting — see Born-at-L2 below.) Either way the record is
  outside the workflow's level=0 dismissal sweeps by construction, is visible
  to the level-filtering auto-watcher, and pins the task as a `QUEUE_HANDOFF`
  (`escalation/src/escalation/pins.py::classify_pins`) regardless of the
  filer's liveness — unless it is `info` severity, which never pins at any
  level. `TaskSteward._auto_escalate_to_human`
  (`orchestrator/src/orchestrator/steward.py`) carries the L0's severity onto
  the L1. The third route, for info only, is the info-L0 router filing its
  own L1s. A work-shaped note it cannot convert into a task is dismissed and promoted to
  one fallback L1 under agent_role `harness-info-l0-router` with
  suggested_action `convert_to_task`, with the author's text kept in
  `detail`. The router also files one status-info aggregate L1 per mechanical
  class per sweep. OPERATIONS.md §5 "Info notes, deliberate holds, and the
  info-L0 router" says how to read both.

  *Orphan sweep and restart amnesty, as built*
  ([plans/info-l0-disposition-router-prd.md](plans/info-l0-disposition-router-prd.md)
  D6/D7). The orphan sweep (`Harness._reap_orphan_l0_escalations`) acts only
  on L0s older than `orphan_l0_timeout_secs`, and dismisses an eval-lane
  record outright. The rest split on whether the info-L0 router owns the
  record (`orchestrator/src/orchestrator/escalation_router.py::router_owns`:
  an info L0 outside the eval lane, while `info_l0_router_enabled` is on). A
  router-owned note already held on a curator ticket is finished first, even
  with a live workflow. Otherwise the sweep skips a record while a workflow
  attends the task (`_escalation_events`) or the scheduler holds it
  (`Scheduler.is_actively_held`), unless `classify_pins` proves the filing
  incarnation gone (§3.7). A router-owned record is then routed
  (`escalation_router.py::InfoL0Sweep`, exit kind `orphan`). A record the
  router does not own (every blocking record, and any info record while
  `info_l0_router_enabled` is off) keeps the old path: covered-by-open-L1
  dismissal (`EscalationQueue.dismiss_if_covered`), the done-step-commit
  rebase-superseded dismissal, then verbatim promotion to L1 with
  `manual_intervention`. The done-step tripwire files `info`, so that middle
  arm is reached only with the router off. The startup amnesty
  `Harness._dismiss_stale_escalations` first routes the router-owned notes
  and finishes their holds (`_route_info_l0s_across_restart`, exit kind
  `restart`). Its `dismiss_all_pending` then keeps those notes for the
  reaper, so only L0s the router does not own are dismissed and counted as
  stale strands.
- **L1 auto-watcher.** A repeatedly-spawned Claude CLI rotation (§2.1) that
  only launches when there's an actionable pending L1, running the
  `escalation-watcher-auto` skill.
- **L1 → L2 (`promote_to_l2`).** The auto-watcher promotes by minting or
  updating a root-cause-deduplicated `level=2` escalation whose `members`
  list references the contributing L1 escalation ids (which stay at level
  1). Promotion is gated to the watcher's own identity or an unauthenticated
  (human) caller. A promote with `severity` omitted over a cluster whose
  members are all info is refused —
  `{'status': 'refused', 'code': 'info_only_cluster', …}` — and nothing is
  minted or folded (`escalation/src/escalation/server.py::promote_to_l2`). The
  auto-watcher then closes the members at L1, or re-issues with an explicit
  blocking severity when its RCA judges the cluster collectively blocking
  (the rung is in `skills/escalation-watcher-auto/SKILL.md`, "Info-only
  cluster"), so the L2 queue holds no inherited-info records.
- **Born-at-L2.** `escalate_blocker`/`escalate_info` called with severity
  `critical` or `urgent` are stamped `level=2` immediately — but **only**
  when the filer's `agent_role` is a recognized harness sentinel (e.g.
  `orchestrator-scheduler`, `orchestrator-deterministic`,
  `orchestrator-watcher-supervisor`, `orchestrator-main-sweep`). A
  non-sentinel filer claiming critical/urgent is silently downgraded to an
  ordinary `blocking` L0 — this prevents an ordinary agent from
  self-promoting straight to human attention.
- **Human resolution (`resolve_issue`)**:

  | Action | Effect on the task |
  |---|---|
  | `resume` | → `pending`, `resume_from_pause` (only when no live claimant — see below) |
  | `restart` | → `pending`, `restart_from_scratch` |
  | `park` | → `blocked`; the L2 escalation stays open |
  | `abandon` | → `cancelled` |
  | `close_only` | no task effect — closes the escalation without touching the task |

  The table is Table B (`escalation/src/escalation/action_effects.py`), and
  `resolve_issue` itself writes **no** task status — it changes only the
  escalation record and consults `effect_for` purely as a legality gate
  (`escalation/src/escalation/server.py`); the task-status effect is applied by
  the orchestrator harness. `resume_from_pause` is the *disposition* name that
  routes the effect, not a second target status: the row is
  `('resume', ANY, ANY) → TaskEffect('pending', 'resume_from_pause')`, and the
  one production comparison against it (`WORKFLOW_RESUME`, in
  `Harness._on_escalation_resolved`) routes to `_cascade_unblock_member`, which
  sources its target from that same row and so writes `pending`. There is no
  distinct paused-workflow target.

  `resume` is gated on **claimant liveness**, at every level (normative rule:
  [docs/task-escalation-state-spec.md](docs/task-escalation-state-spec.md)
  §7.4). `Harness._on_escalation_resolved` routes an L0's `resume` exactly as
  it routes an L1's or L2's: it schedules `_cascade_unblock_member`
  (`harness.py`) for an L2-cascade member, or for any record whose task has
  no live workflow in this process (`_escalation_events`) — a live workflow
  was already woken and owns its own re-pend. `_cascade_unblock_member` flips
  only a row whose status is in `_RESUME_REPEND_STATUSES` (`blocked`,
  `in-progress` — an allow-list, so terminal, parked, queue-owned, human-only
  and already-`pending` rows are skipped) **and** that has no live claimant.
  It re-derives both from one corroborating `get_task` snapshot immediately
  before the write, and aborts on disagreement. The flip sits behind the
  same-signature re-block guard. `infra-hold` has its own pre-gate ahead of
  that gate, which re-pends to `pending` (task 3538). So resolving a stranded
  `in-progress` row's record with `resume` re-pends it immediately, whatever
  its branch shape, instead of leaving it to the stranded sweep.

  A level cap prevents the watcher's own MCP connection from resolving
  anything at L2 (`level_forbidden`) — except a narrow, evidence-gated
  `close_only` carve-out for three specific classes
  (`superseded_main_sweep`, `self_cleared_infra`, `stale_task_scoped`),
  itself denylisted for human-judgment-only categories like
  `design_concern` and `milestone_gate`. An unauthenticated human caller is
  never restricted by level.

### 6.1 A separate ladder for reconciliation (port 8103)

fused-memory's reconciliation harness runs its **own**, structurally
identical escalation server on `:8103` (§2.2), for a different problem
domain: integrity findings about the memory/task store itself
(`recon_failure`, `recon_integrity_issue`, `recon_stale_run`,
`recon_backlog_overflow`) rather than task-pipeline failures. It is consumed
by the `/recon-escalation-watcher` skill, not `/escalation-watcher` — don't
point one skill at the other's queue. See
[RECONCILIATION_PLAN.md](RECONCILIATION_PLAN.md) for what reconciliation
actually checks.

---

## 7. Memory subsystem (pointer)

fused-memory fuses two stores behind one MCP surface: **Graphiti**, a
temporal knowledge graph (backed by FalkorDB) for entities, relationships,
and decisions that change over time, and **Mem0**, a vector memory store
(backed by Qdrant) for conventions, procedures, and summaries. A single
write router classifies each memory into one of six categories and sends it
to the right store; task management (Taskmaster AI) is proxied through the
same server so task writes emit reconciliation events automatically. The
full design — schema, tool surface, category taxonomy, write-routing rules —
is in [DESIGN.md](DESIGN.md); this document only covers where the process
runs and what ports it exposes (§2.2).

Reconciliation is the separate background process that keeps memory, task
state, and actual git history from silently drifting apart — a three-stage
sleep-mode design that periodically compares what the task store believes
against what's actually true on `main` and in the event log, and files
findings on its own escalation queue (§6.1) when they disagree. The full
design is in [RECONCILIATION_PLAN.md](RECONCILIATION_PLAN.md).

---

## 8. Observability

| Source | Where | Holds |
|---|---|---|
| Event store | `data/orchestrator/runs.db`, table `events` | Append-only structured events: invocation start/end, routing decisions, phase enter/exit, escalation created/resolved, merge events, train events, scheduler paused/resumed, worktree quarantined/reaped, retry-cap-exhausted, external-dep-gate-held, config-reload, and more |
| Run/task results | same DB, tables `runs`/`task_results`/`scheduler_state` | Per-run rollups, per-task outcome/cost/duration, persisted scheduler pause state |
| Cost ledger | same DB, tables `invocations`/`account_events` | Per-LLM-call cost, tokens, role, account; `model` is the routing lineage alias (`opus`), `model_id` the exact CLI-served version (`claude-opus-5`, NULL when unknown); `capped`/`capped_reason` record which ceiling ended a run (`shared/src/shared/cost_store.py::CapReason`). Enforces daily cost ceilings |
| Merge queue (live) | `mcp__escalation__get_merge_queue` | In-flight/queued requests, conflict graph, frozen prefix, metrics — the blind spot the event store alone misses |
| Task runtime snapshot | `mcp__escalation__get_task_runtime_state` | Live per-task phase/loop/attempt projection |
| Escalations | `data/escalations/` + `get_pending_escalations`/`get_escalation` | Open L0/L1/L2 escalations, categories, resolution history |
| Reconciliation findings | `data/reconciliation/`, consumed via `/recon-escalation-watcher` | Integrity findings from the `:8103` queue |
| Dashboard | `dashboard/src/dashboard/data/*.py` (read-only pool over the same SQLite DBs) | Web UI: active tasks, merge queue, halt state, escalation analytics, task runtime, scheduler state, costs, burndown, recon status |
| Verify artefacts | `data/verify-logs/<task_id>/` | Per-leg logs + summary JSON for RED verifies; the verify plan (scope decision) and — only under `merge_verify_breadth: full` (the shipped default; a project that opts down to `scoped` archives none) — gzipped merge-lane junit reports, both for green AND red, so cost/scope questions get an unconditioned sample. Callers passing no `archive_root` write nothing. Age + size pruned — see OPERATIONS.md §"Reading the verify artefact archive" for the join and counting caveats |
| journalctl | systemd units (`StandardOutput=journal`) | Raw process logs — the event store is the durable structured record; journalctl is for live tailing and crash forensics |

When debugging, prefer the event store and `get_merge_queue`/
`get_task_runtime_state` over grepping logs — they're the structured,
queryable record; journalctl is for the raw process narrative logs don't
capture (crashes, startup, stack traces).

---

## 9. Known limitations

Being direct about what's built but not (yet) turned on, so you don't assume
a defense is active when it isn't:

- **The OS sandbox confines writes only, and only for three roles.**
  `implementer`, `debugger` and `simple_task` run under Landlock on this
  fleet, with the whole worktree as their write scope. Reads and network are
  unscoped, and `merger`, `steward` and `architect` Bash are not confined
  (`plans/os-sandbox-worktree-containment-prd.md` §"Out of scope
  (explicit)"). A landlock backend that fails its probe refuses
  sandboxed-role dispatches rather than running them unconfined;
  `backend: none` is the escape hatch. Landlock enforcement is validated on
  x86_64 only. Status and census: `docs/sandbox-fleet-status.md`. (Separately,
  fused-memory's reconciliation confinement is enabled and fail-closed — a
  different subsystem, not covered by this caveat.)
- **An agent's shell in a worktree can import first-party code from main,
  not the worktree.** Each worktree gets its own independent root `.venv`,
  never a shared one, once cold-verified. A project can set
  `verify_cold_preprovision_command` to build it explicitly (this repo's
  value is `uv sync --all-packages && npm ci …`); the knob defaults to
  empty, in which case the `.venv` is instead materialized as a side
  effect of the verify test leg's `cd <module> && uv run pytest`
  (`orchestrator/src/orchestrator/verify.py::_preprovision_shared_venv`).
  Either way, there's no `.venv` at all before that first cold verify.
  The real edge: an interactive session's shell keeps its launching
  shell's environment, often main's `VIRTUAL_ENV`, so a first-party
  `import` there can resolve main's editable source instead of the
  worktree's edits. A dispatched agent's shell carries no Python-env
  selection (`shared/src/shared/python_env.py::without_python_env_selection`,
  which Claude spawns reach via
  `shared/src/shared/secret_env.py::agent_subprocess_env`; task 7399), so it
  meets this only by naming main's `.venv/bin/python` in a
  worktree with no `.venv` yet; its bare `python` is the system
  interpreter. Verify is unaffected —
  `orchestrator/src/orchestrator/verify.py::_target_subprocess_env` applies
  the same scrub so the target always resolves its own `.venv`. See
  `### Locating installed code` in `CLAUDE.md` for the one-line
  provenance check.
- **Merge verify runs the whole registered suite by default.**
  `merge_verify_breadth` defaults to `full`, so merge-gate cost scales with
  the repo, not the diff; a project with a long gate can opt down to
  `scoped` (see the `merge_verify_breadth` comment in
  `orchestrator/src/orchestrator/defaults.yaml`). Separately, task-role
  verify derivation can still fall back wider than the minimal touched set:
  slower than necessary, and a source of unrelated flakiness bleeding into a
  task's verify result.
- **Warm lanes (pre-created, reused worktrees) are off by default.**
  `warm_lane_pool` and the persistent merge/offline-deep worktree options
  all default to `False` in this project's config — every dispatch pays the
  cost of a fresh worktree checkout. Other projects in the fleet do enable
  these; this repo currently doesn't.

None of these are secret — they're deliberate, documented trade-offs (see
`docs/sandbox-fleet-status.md` for the sandbox rollout status specifically)
rather than bugs. If you're adopting dark-factory for a project with
stronger isolation requirements, treat sandbox enablement as a prerequisite
to evaluate, not an assumption.
