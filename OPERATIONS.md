# Operations

The operator's runbook for running Dark Factory day-to-day: starting and
stopping a project, watching a run, unblocking stuck work, merging, config
reload, model routing, fleet redeploy, nightly maintenance timers, and
troubleshooting.

This document assumes the factory is already installed and at least one
project has been onboarded. For first-time setup see [README.md](README.md)
and [SETUP.md](SETUP.md). For architecture background see
[ARCHITECTURE.md](ARCHITECTURE.md). For the task-metadata authoring
reference (deterministic task kinds, milestones, delivered-checks,
model pins, metadata vocabulary) see
[docs/task-authoring.md](docs/task-authoring.md) — this document only
covers the *operator* surface of those features (config knobs, dispatch
policy tables), not how to author them into a task.

---

## 1. The operating model

Dark Factory runs as a small set of long-lived processes plus a set of
Claude Code skills that a human drives interactively:

- **One orchestrator process per project**, normally a per-project systemd
  user unit (`orchestrator-<name>.service`). Each orchestrator owns its
  own scheduler, merge queue, and escalation server, and drives that one
  project's task tree end to end (plan → implement → verify → review →
  merge).
- **One shared fused-memory process** for the whole fleet — the unified
  memory + task-management backend (Graphiti temporal graph, Mem0 vector
  store, and the task database), consumed by every orchestrator, the
  dashboard, and every interactive Claude session.
- **One shared dashboard process** — a read-only web UI that polls every
  registered project's state (tasks, escalations, merge queue, costs,
  scheduler) and fused-memory's own state (memory, reconciliation).
- **Humans drive the loop via Claude Code skills**, not by calling MCP
  tools directly in the common case: `/prd` to author and queue work,
  `/orchestrate` to run and check status, `/escalation-watcher` to babysit
  a run, `/unblock` to fix a stuck task, `/review` to audit landed code.
  Skills are listed in full in [§2](#2-which-skill-when).

Work escalates up a three-level ladder, and *you* (or your standing
`/escalation-watcher` session) are the top of it:

```
L0  agent's own steward     → tries to resolve the issue itself, budget-capped
L1  escalation-watcher-auto → automated triage rotation (a Claude CLI subprocess
                              the orchestrator's watcher supervisor spawns on demand)
L2  human                   → you, or your long-running /escalation-watcher session
```

An issue a task's own steward can't resolve climbs to L1 (an automatic
triage rotation the orchestrator spawns for itself); if that can't resolve
it either — or if it's a category that's a human call by policy (design
concerns, risk judgments) — it climbs to L2. Some categories are **born at
L2** and skip the climb entirely — filed directly at level 2 because they
represent an infrastructure-level condition (e.g. a scheduler-level
capability check failing repeatedly) that should never wait behind
automated triage. See [§4](#4-watching-a-run) and [§5](#5-unblocking-work).

**Posture:** production operation is the long-running per-project systemd
unit (§3). The `/orchestrate` skill's direct `orchestrator run --config`
invocation is the *ad-hoc* path — first runs, debugging, one-off sessions —
not how a project should run once it's stable and unattended.

---

## 2. Which skill when

All operator-facing workflows are Claude Code skills, invoked as
`/<skill-name>` inside a Claude Code session. This is the core map: what
each does, and when to reach for it.

| Skill | Category | Invoke when | What it does |
|---|---|---|---|
| `/factory-init` | Setup | Onboarding a new or existing repo as an orchestrator target | Picks a project_id + free escalation port, writes the per-project config, registers the project with fused-memory, then routes to review or PRD authoring |
| `/review-briefing` | Setup | Creating or updating a project's review context | Captures durable truths a review can't infer from code alone — purpose, key scenarios, decisions, conventions, known gaps — that seed `/review` |
| `/prd` | Authoring | Writing a new PRD, or decomposing/queuing one into tasks | Author mode (conversational → committed PRD) or decompose mode (gates for a named consumer, an observable leaf signal, a verified substrate, cross-PRD seam ownership, design-first for high-stakes work, and premise validity) before tasks are queued |
| `/orchestrate` | Running | Running the orchestrator, checking status, resuming after a stop | Drives the concurrent plan→implement→verify→review→merge pipeline against a target project's config; also the entry point for checking status and stopping gracefully |
| `/merge-queue` | Running | Merging a task branch to main while the orchestrator might be running | submit→poll protocol against the merge queue MCP tools; falls back to a direct merge only if the escalation MCP is unreachable |
| `/escalation-watcher` | Monitoring / unblocking | Babysitting a running orchestrator | Long-running loop draining and triaging L2 escalations; spawns `/unblock` sessions or resolves categories directly per policy |
| `/recon-escalation-watcher` | Monitoring / unblocking | Babysitting fused-memory's reconciliation queue (port 8103) | Sole closer of `recon_integrity_issue` / `recon_failure` / `recon_stale_run` findings — a separate queue from the orchestrator's task-pipeline escalations |
| `/unblock` | Monitoring / unblocking | A specific task is blocked, stuck, or escalated | Gathers context, investigates in parallel, presents findings to you for a decision, then fixes/merges or resolves the escalation |
| `/spawn` | Monitoring / unblocking | Another skill needs a fresh interactive terminal | Opens a new terminal running the Claude CLI with a given prompt (e.g. escalation-watcher spawning `/unblock <task>` for a human) |
| `/review` | Quality | Post-orchestrator "does it actually work" check | Three-phase deep review: integration verification, architectural coherence, then triage findings into new tasks |
| `/reflect` | Quality | End of a session | Writes decisions, discoveries, and a session summary to fused-memory |
| `/study` | Quality | Before a hard discussion or design decision | Loads a deep, discussion-ready understanding of a specific piece of code |
| `/hotspot-survey` | Quality | Deciding what to refactor based on bug history | Multi-agent survey (~25-30 agents, 60-90 min) mining git/task/postmortem history for bug-cluster root causes, feeding `/prd` |
| `/census` | Quality | Sweeping for confusion sightings against the legibility codebook | Saturation-mines confusion sightings, updates the codebook, files remediation |
| `/review-all` | Quality | Deep, infrequent, human-attended review of a whole project against `docs/code-quality.md`; launched from the `Run /review-all on <project>` human-gate task, never unattended | Pins one tree, snapshots whole-repo metrics (report, not gate), refreshes stale instruments in delta mode and consumes the census, runs one seat per area plus cross-area seats against all fourteen heuristics with blinded skeptics, then synthesis, a critic, deliberation → program doc → `/prd` per stream (~40 seats, 5–8M tokens, 4–5 h machine on dark-factory) |
| `/do` | Other | You've just agreed on a direction and want it executed autonomously | Distills the conversation into a self-contained plan plus the fixed worktree → `/merge-queue` → `/reflect` execution recipe, run in a fresh context |
| `/warm` | Other | Ad-hoc interactive work that wants a pre-seeded worktree | Claims a copy-on-write warm worktree; falls back to a cold worktree if none is available |

**Internal-only — never type these yourself:** `escalation-watcher-auto`
(the L1 automated triage rotation the orchestrator spawns for itself),
`unblock-auto` (a read-only investigation sub-agent that produces a
risk-labelled fix proposal but mutates nothing), and `unblock-low-risk`
(the unattended counterpart to `/unblock`, launched only by the
escalation-watcher's AFK gate when a proposal is labelled `low` risk — see
[§4](#4-watching-a-run)). These exist as sub-agents other skills invoke,
not as things an operator runs directly.

**Wiring:** `scripts/setup-host.sh` installs the skills via two mechanisms
— flat `~/.claude/commands/*.md` symlinks for most, and whole-directory
`~/.claude/skills/<name>` symlinks for the four that carry their own
`references/`/`scripts/` (`factory-init`, `prd`, `hotspot-survey`, `review-all`). If a
slash command turns out to be missing (e.g. a skill added after your last
bootstrap), re-run the installer or symlink it by hand — see
[SETUP.md](SETUP.md) §"Skill wiring".

---

## 3. Running the factory

### Starting a project (production posture: systemd)

Each project's orchestrator runs as its own `orchestrator-<name>.service`
user unit:

```bash
systemctl --user status orchestrator-<name>.service
systemctl --user start  orchestrator-<name>.service
systemctl --user stop   orchestrator-<name>.service
journalctl --user -u orchestrator-<name>.service --since '1 min ago'
```

The unit's `ExecStart` is always an explicit
`orchestrator run --config <path-to-dark-factory-orchestrator.yaml>` —
**never a bare `orchestrator run`**. This is deliberate: `orchestrator run`
has no cwd auto-discovery and no default config. Running it without
`--config` or `ORCH_CONFIG_PATH` set is a hard, educational error, not a
convenience default — a past incident had an orchestrator run 12 hours
against the wrong project and lose work, hence the guard.

**Cold-start hazard:** an orchestrator started against a task tree with
*zero* `pending` tasks logs an idle banner and sits in "run-until-stopped"
mode waiting for work — it does not crash. But if the unit is freshly
created and something else (a missing dependency, a config error) makes it
actually exit, and the unit is `enabled` with the watchdog probing it, you
get a 60-second crash-loop. **Create + enable + start the unit only after
the project already has ≥1 `pending` task** (a `/prd` batch landed, or
`/review` filed work) — confirm with `orchestrator status --config <path>`
first. If you must install the unit earlier, leave it `disabled` until
tasks exist; the watchdog skips disabled units.

### Ad-hoc / one-off runs

For a first run, a debugging session, or work you want to watch directly
in a foreground terminal, use the `/orchestrate` skill or invoke the CLI
directly:

```bash
cd <dark-factory-repo>
uv run --project orchestrator orchestrator run --config /path/to/target/dark-factory-orchestrator.yaml [--prd <prd.md>]
```

This is the ad-hoc path, not the recommended steady-state posture — once a
project is stable and you want it running unattended, move it to the
systemd unit above.

### Checking status

```bash
cd <dark-factory-repo>
uv run --project orchestrator orchestrator status --config /path/to/target/dark-factory-orchestrator.yaml
```

Prints each task's status and title (`No tasks found.` if the tree is
empty). This does not require a running orchestrator process — it reads
the task tree directly. For status of a *running* orchestrator's live
state, prefer the fused-memory/escalation MCP reads in [§4](#4-watching-a-run)
or the dashboard.

### Inspecting a unit's live environment

Do not read `/proc/<pid>/environ` of the `systemd --user` manager, the pid
`systemctl show -p MainPID --value user@$(id -u).service` names. It is the
wrong place to look, twice over:

- Whether the read is permitted at all depends on the manager's capability
  state. Measured: `Permission denied` on 2026-09-27, while the manager's
  `CapPrm` held `CAP_WAKE_ALARM`, which a normal shell lacks; readable on
  2026-11-14, after a re-exec had dropped it.
- When it is readable, it holds the manager's own exec-time environment, not
  the block the manager hands units. On 2026-11-14 its `PATH` lacked
  `~/.local/bin`, while the unit block's `PATH` began with it.

Inside an agent sandbox any `/proc/<pid>/environ` read may also be denied: on
2026-11-14 a dispatched agent got `EACCES` on the orchestrator unit's own
MainPID.

A unit's environment has three layers. `Environment=` overrides the manager
block, and an `EnvironmentFile=` overrides `Environment=`. To eyeball them:

- the manager's block now, which a restart inherits:
  `systemctl --user show-environment`;
- the unit's overlay:
  `systemctl --user show <unit> -p Environment -p EnvironmentFiles`. It
  space-joins the assignments, so a value containing a space cannot be split
  back out;
- the running process:
  `tr '\0' '\n' < /proc/$(systemctl --user show <unit> -p MainPID --value)/environ`.
  It is readable at the same uid for a service holding no capabilities.

One command reads all three and compares them:

<!-- unit-environment-recipe:begin
     EXECUTED verbatim by tests/scripts/test_systemd_unit_environment.py against a fake busctl; edit the command and that guard runs the new one. -->
- **Unit environment, layer by layer**: `cd "$(git rev-parse --show-toplevel)" && python3 scripts/systemd_unit_environment.py orchestrator-dark-factory.service`
<!-- unit-environment-recipe:end -->

Substitute any `--user` service unit, and add `--var NAME` (repeatable;
default `PATH`). It asks systemd over `busctl --user --json=short`, so no value
is split back out of space-joined text, and it needs only the system
`python3`. Per variable it prints the manager value, the unit's value, the
value a restart would give, the live value, and a verdict:

| Verdict | Meaning | Action |
|---|---|---|
| `MATCHES` | The running process has the value a restart would give | None; the environment is not the problem |
| `DRIFTED` | The running process predates the current value | Restart the unit |
| `NOT_RUNNING` | `MainPID` is 0: stopped, or an idle oneshot | None; the next start gets the restart value |
| `UNREADABLE` | The process's environ could not be read, or read empty; the report names the path, and the errno for a failed read | `EACCES`: re-run outside the sandbox, as the unit's uid. `ENOENT`: the process exited mid-read, so re-run. Read empty: the process was mid-exec, just (re)started, so re-run |
| `INDETERMINATE` | The unit has `EnvironmentFile=`, `PassEnvironment=` or `UnsetEnvironment=`, whose effect is not visible over D-Bus; the report names them | Read the named inputs by hand; the live value is still reported |
| `SET_AT_SPAWN` | systemd sets the variable anew each time it spawns the process, as it does `INVOCATION_ID`, `JOURNAL_STREAM`, `NOTIFY_SOCKET` and `LISTEN_FDS` (systemd.exec(5), "Environment Variables in Spawned Processes"), and the unit's `Environment=` does not set it | None; it is not configuration, and a restart replaces it |

Exit codes: `0`, report printed; `3`, nothing read (busctl missing, failing,
timed out or malformed, or the unit not loaded), with the reason on stderr and
nothing on stdout; `4`, report printed but the live layer unreadable.

A later `show-environment`, or an interactive `which`, cannot refute a unit's
`ENOENT`: a running unit keeps its exec-time environment until it restarts.
That is how `fused-memory.service` stayed degraded from 08:59 to 18:22 on
2026-08-18. `DRIFTED` is that condition, and restarting the unit is the fix.

The live layer is an exec-time snapshot. A change a process makes to its own
environment afterwards, such as a `load_dotenv()`, never appears in
`/proc/<pid>/environ`.

The orchestrator units are immune to the manager's `PATH`: they pin
`Environment=PATH=` (`scripts/orchestrator-dark-factory.service`). The
host-side fix for every other unit is the untracked
`~/.config/environment.d/995-user-path.conf`, whose own header gives the
`995-` ordering rationale.

### Reading the flake ledger

```bash
cd <dark-factory-repo>
uv run --project orchestrator orchestrator flake-ledger --config /path/to/target/dark-factory-orchestrator.yaml
```

Prints three things: **open flake debt** (each suppressed test with its
owning task id and how long the debt has been open), **per-test recurrence
chains** (how many times a test has been re-suppressed, and when and by
which commit it was last resolved), and **three health counters** — gate
blind, non-convergence, and systemic. It also reads each open debt row's
owner status live from fused-memory when it can; when it cannot, it still
prints the whole ledger and says `owner liveness: READ FAILED`. Like
`orchestrator status`, it needs no running orchestrator.

Gate blind and systemic are printed per call site, one block for each
`FlakeCallSite` member and for any other spelling stored in the ledger; a
call site that has never written a row says `no rows ever written from this
call site`, which is not the same as having no rows in the window, and
non-convergence stays ledger-wide.

It is strictly read-only: it opens no debt, files no task, resolves
nothing and escalates nothing. It will not create a ledger DB for a
project that has none, and it will not add the flake tables to a
`runs.db` that lacks them — it prints `NO LEDGER` / `NO FLAKE TABLES`
and exits 0 instead. On a ledger that predates the due list, its first read adds that one empty table, as every ledger entry point does.

**The due list and `filing pending`.** A suppressed test no longer gets its de-flake task during the merge. The merge writes the test's occurrence row and one item on the ledger's due list (`flake_debt_due`, in the same `runs.db`) in one local transaction, and the orchestrator's `flake-debt-drain` background service files the owner afterwards, every 30 seconds, through the same `open_debt` rule as before. Beside it, the `flake-debt-resolution` service closes, hourly, the cycle of every open row whose owner reads back done (see `OWNER DONE` below). Until that filing completes, an open debt row with no owner and an item on the due list reads `filing pending since <time>` (its oldest item's enqueue time): expected, and normally gone within a minute. An ownerless row with no item still reads `*** NO OWNER (invariant breach) ***`. The `due list:` line gives the list's size and the age of its oldest item, and says `PAST THE 30-MINUTE BOUND` once that item has waited longer. A failed filing is retried after 5 minutes, then 10, 20, 40, and hourly after that; nothing is dropped, and nothing caps how many de-flake tasks a burst files. A suppression at a merge sha that does not contain a finished de-flake task's fix closes that task's cycle without a regression escalation.

**Owner markers.** A stored owner is only a pointer, so the report reads every open row's owner live and marks the row when no live task owns the test. Each marker is a §5.9 breach, and the non-convergence line counts them as `owner_done=` and `owner_closed=`.

- `OWNER DONE, DEBT CYCLE NOT CLOSED`: the de-flake task finished, but the ledger has not closed its cycle yet. The orchestrator's `flake-debt-resolution` background service closes such cycles hourly, as does the test's next suppression. Each pass writes one `flake_debt_resolution_pass` event (`examined`, `resolved`, `owner_unreadable`, `stop`), an empty pass included, so an hour with no event means the service is not running. A pass reads at most 50 owned rows, resuming where the last pass stopped, so a larger backlog takes more than one pass. It stops at the first owner it cannot read, so `owner_unreadable` is 0 or 1, never a count, and `stop` is then `task_client_failed`; `stop` is `ledger_unreadable` when `runs.db` could not be read, which is not an empty backlog. The first pass runs an hour after the orchestrator starts, and the resume point lives in memory, so a restart starts the walk again from the first row. A marker that survives a pass that reached its row means `get_task` kept failing, and the orchestrator log's `could not read owner` warning says why.
- `OWNER CANCELLED OR GONE`: the next suppression files a replacement.
- `(deferred: filed, never released)` is a note, not a breach.
- `owner liveness: READ FAILED`: no row carries a marker because nothing could be read, not because the owners are healthy, and both counts read `n/a`.

**The drain's escalation.** When any item has waited on the due list for more than 30 minutes, the drain opens one level-1 `infra_issue` escalation (task id `__flake_debt_due_stale__`, role `orchestrator-flake-debt-drain`) naming how many items are stale, the oldest, its test and its last error, amends it as that changes, and resolves it itself once no item is stale. The usual cause is fused-memory being unreachable (`last_error` reads `task_client_failed`): restore fused-memory and the drain catches up on its own; nothing needs re-filing. A `no_owner` that persists means the task store refused the filing (the orchestrator log carries its reply), which the drain cannot cure: escalate to the operator, since `orchestrator flake-ledger` is read-only and cannot set an owner. `ancestry_unreadable` means the drain could not tell whether the observation's merge sha contains the finished de-flake task's fix (`git merge-base --is-ancestor` failed, for example because the sha is gone); `owner_deferred` means a filed task has not left `deferred`. If you resolve the escalation while items are still stale, the drain does not re-open it for those items; it opens a new one only for items that become stale later.

**The health sweep's escalations.** The report escalates nothing; the orchestrator's `flake-ledger-health` background service does, from the same counters. It wakes every minute and runs a pass once `flake_ledger.health_sweep_interval_secs` (default 900, 15 minutes) has passed since its last one. Each pass files born-at-L2 `critical` records under role `orchestrator-flake-ledger-health`, each with a task id beginning `flake-ledger-`, in exactly three categories. An individual suppression never escalates.

- `flake_ledger_gate_blind`: at one call site, the unconfirmable share of its flake verdicts over the last `gate_blind_window_hours` (168) is above `gate_blind_rate_threshold` (0.25), with at least `gate_blind_min_observations` (8) verdicts. Call sites are never summed. One record per call site per window, so a site that stays blind files again in the next window.
- `flake_ledger_systemic`: at one call site, at least `systemic_distinct_tests` (4) distinct tests suppressed or cleared inside `systemic_window_minutes` (60). The distinct count is the whole predicate, so one test suppressed six times is not systemic. The record quotes the peak CPU PSI recorded on that window's rows, or `n/a (not measured)`: look at the host, not the suite. This class reads only the last systemic window plus one sweep interval, so an old escalated spike cannot hide a new one. One record per call site per episode.
- `flake_ledger_non_convergence`: an open debt row older than `debt_age_escalate_days` (3) days. Before filing, the sweep re-reads the row and its owner's live status. An owner that reads done gets its cycle closed instead and is never escalated; if that close fails, the pass treats the owner as one it cannot read. The detail names the owner's liveness and the origin (call site, trigger, command) read from the owner's metadata. An ownerless row still on the due list is the drain's escalation, not this one. One record per debt row per cycle. A pass skips rows a record already covers and re-reads at most 50 not-yet-escalated rows; the rest are reached on later passes. The first owner it cannot read stops this class for that pass; the other two classes have already run. A test that re-enters debt after a resolution is reported at once as `regressed_after_resolution`, by the drain; the sweep does not re-fire it.

Resolving a record does not make the next pass re-file it: a resolved record still covers its window, or its debt cycle. All eight `flake_ledger.*` knobs come back `applied` from `reload_config` and take effect at the next pass, the `enabled` kill switch included. `debt_age_escalate_days` and the gate-blind thresholds are provisional and are re-derived after about 30 days live (`plans/flake-ledger-prd.md` §5.6, §11). The report prints its counters against the `flake_ledger` thresholds of the config it is given, the ones the sweep acts on, so the two agree about what is over threshold.

**Read the header line before the counters.** A report only measures
anything when the ledger was actually readable. If the header says
`NO LEDGER`, `NO FLAKE TABLES`, or `LEDGER UNREADABLE` (a corrupt,
truncated, or locked `runs.db`), every counter below it reads
`status: not measured` and none of the numbers are a reading — that is
a broken or absent ledger to go fix, not a clean bill of health. A
`WARNING: … TRUNCATED` line means the opposite problem: the window held
more occurrences than one read returns, so the counters cover a partial
window.

### The PTODO liveness sweep (reify)

A project that ships `crates/reify-audit` (reify) turns on the `ptodo-liveness-sweep` background service with `ptodo_liveness_sweep_enabled: true` in its own `dark-factory-orchestrator.yaml`. It is off by default and restart-only: a hot reload neither starts nor stops it. Every `ptodo_liveness_sweep_interval_secs` (default 21600, 6 h; the first pass runs one interval after start) it runs `nice -n 5 target/release/reify-audit --project-root <project_root> --pattern PTODO --require-tasks-db` in the project's main checkout, bounded at 30 minutes. An existing binary is used as it is, never rebuilt; an absent one is first built with `nice -n 5 cargo build --release -p reify-audit`, bounded at 45 minutes. Each pass logs one INFO line to grep for: `ptodo-liveness-sweep: reify-audit exit=… outcome=… findings=… db_dependent=… new=… -> …`. A vacuous pass logs `findings=unknown db_dependent=unknown new=unknown -> vacuous (<reason>), nothing filed`, and `-> nothing new` appears only on a pass whose reify-audit run completed. The sweep keeps the task-DB-dependent PTodo findings, which is every kind except the ratchet's structural `untracked`, `malformed-cite`, `phantom-tracking` and `bare-ignore`. For those no open task already carries, it files at most one healing task per pass, grouped by file with a fix rubric. Each healing task records its findings' fingerprints in `metadata.ptodo_fingerprints`, and the dedupe compares only against open carriers, so closing a healing task forgets its fingerprints and a finding that is still live is filed again on the next pass. One healing task carries at most about 32 KB of fingerprints, so `find_tasks_by_metadata` never elides its set; a larger batch is filed across consecutive passes. A pass that cannot read every open carrier's set (a failed lookup, or an elided or malformed set) files nothing. The sweep never edits the tree, and never cancels, blocks or halts anything.

**The sweep's escalation.** A run that proves nothing files no task. It opens one level-1 `infra_issue` escalation instead (task id `__ptodo_liveness_sweep__`, role `orchestrator-ptodo-liveness-sweep`), quoting reify-audit's first stderr line and its stderr tail. That covers exit 255 (`--require-tasks-db` could not use the task DB at the path the quoted line names), exit 125 or any other exit with no findings array, a findings array with an entry that is not reify's `Finding` shape, a timeout, a failed or overrun build, and a missing binary with no crate to build it from. The record is amended while the failure persists and resolved by the next completed run. The current known cause of exit 125 is reify task 10211: fused-memory rejects reify-audit's `get_tasks(with_subtasks=true)`, so until it lands every run is vacuous and this record stays open. A completed run whose new findings were not filed, because the open carriers could not be read or `submit_task` did not yield a new task, holds a second record open on the same task id with role `orchestrator-ptodo-liveness-sweep-filing`, naming the read error or the refusal. It is amended while that persists and resolved by the next completed run that files what is new or finds nothing new. Both records restate a persisting failure with `RepeatScope.ROLE_LATEST`, so an unchanged restatement adds no amendment even after a steward amends. With no escalation queue wired, either failure is a WARNING in the orchestrator log.

### The offline lane's red path

What the offline lane does with a red test, from the pass that sees it to
the fix task and its escalation, is specified in
`plans/offline-lane-red-path-prd.md`; this subsection is only where to look.

**Where a pass is recorded.** Every pass writes
`data/orchestrator/offline-lane/<command-slug>/<YYYYmmddTHHMMSS-head6>/record.json`
(the slug is the command name lower-cased with runs of other characters
turned into `-`; the legacy legs use `legacy_numeric` and `legacy_infra`),
next to the per-phase `detect.log`, `confirm.log` and `*.junit.xml`.
`record.json` names the command, leg, head, pass id, the `detect` and
`confirm` run blocks (`null` for a phase that did not run), the `outcome`,
and `effect`: `tests_counted`, `episodes_started`,
`episodes_extended`, `episodes_ended`, `threshold_reached`, `stale_heads`,
`no_decision`, `tasks_filed`, `escalations_raised`, `debts_offered` (the tests
this pass put on the flake ledger's due list, each with its trigger, `cleared`
or `recovered`, and the head of its evidence) and `debts_undecided` (the cleared
tests it did not offer because their covering fix task's status could not be
read; the orchestrator log names each at ERROR). `effect` is `null` while
a pass is still running, and stays `null` if the pass was cut short (it is
written after the engine observes).

**Where a held red is remembered.** `data/orchestrator/guards/offline_lane_episodes.json`
holds one record per command, with one `episodes[]` element per failing
test. A red held at 1 of 2 looks like an element with one entry in
`counted_passes`, `covering_task_id: null`, `filed_at: null` and
`ended_at: null`. Once the test has been reproduced on enough counted
passes, the same element has `covering_task_id` and `filed_at` set; a
cleared test gets `ended_at`. A filing that could not be made is kept as
`filing_due: true` (with `filing_failure`) and retried at the start of every
pass as well as on the poll tick.

**The three knobs**, all under `git:` and all hot-reloadable with
`mcp__escalation__reload_config` (read `applied` in the reply):

- `git.offline_lane_persist_passes` (2): spaced counted passes a test must be
  reproduced on before one fix task is filed for it. `1` restores filing on
  the first reproduced pass.
- `git.offline_lane_recheck_secs` (1800): the least spacing between two counted
  passes, and how long a held red waits before the lane re-runs the command
  (that recheck applies to generic commands only; the legacy numeric and infra
  legs do not recheck); also how long a filing may stay due before it is
  escalated.
- `git.offline_lane_red_unlanded_hours` (24): how long a held episode may go
  unextended before it expires, and how long after a fix task was filed a
  still-red test counts as unlanded.

**A run that hangs.** Every detect and confirm run is bounded by
`git.offline_lane_run_timeout_secs` (28800, 8 h; hot-reloadable like the knobs
above, read when each run starts). A run past it has its whole process group
killed, and so does every other process group still at work under the run's
working directory: a child that started its own session (as
`verify-cache-audit`'s per-module pytest runs do) escapes the group kill, so
the lane finds it by path. A group killed that way gets one WARNING naming
its processes. The journal then carries one WARNING:
`offline-lane: <command> <phase> run head=<head> timed out after <N>s; its process group was killed`.
If a group outlives its SIGKILL, an ERROR names each pgid and its
`reap_process_groups` outcome, and the WARNING ends `not every process it
left could be killed` instead. A child that started its own session and works
outside the run's directory is not found.
Its run block in `record.json` says `ended_by: timeout`, and the pass outcome
is unconfirmable with reason `detect_timed_out` or `confirm_timed_out`
(`orchestrator/src/orchestrator/offline_lane_confirm.py::UnconfirmableReason`),
so a held hang counts against the command's `::unconfirmable` pseudo-test, never
against the tests its partial output named. That holds even when the cut-off
shell exits 0, as one that traps SIGTERM can: the pass reads a cut-off
detection as red, whatever its exit code. The next command in the pass
still runs.

**Escalations.** The lane files them as role `orchestrator-offline-lane`,
level 1, against a per-command sentinel task id `__offline_lane__<command-slug>`
(look them up with `mcp__escalation__get_task_escalations`). Category
`dependency_discovered` means a fix task has not landed its fix
`red_unlanded_hours` after it was filed; the detail names the task, its live
status and the record directories. Category `infra_issue` is one of three records the lane keeps for itself.
The stuck-write record means a fix-task filing has stayed due for
`recheck_secs` and every retry failed; the detail carries the reason. The lane
resolves that record itself once no filing is due. The outage and broken-probe
records are described under *Outages* below.

**Retention.** Pass directories older than 60 days are pruned, except those an
episode (live or ended) still counts. At the lane's measured ~3.5 MB a day that
is about 210 MB. Entries in the episode store expire
after 14 days without a write.

#### Outages and the flake ledger

**Outages.** A command may declare `outage_probe`; dark-factory's `qdrant-integration` runs `python scripts/lane_dependency_probe.py` in `fused-memory/`. After a red detection run the lane runs the probe once, at normal priority, bounded by `outage_probe_timeout_secs` (180). If it exits 0 the red goes on to the confirm as usual. If it exits 75 with a first stdout line `<dependency>: <reason>`, the pass is an outage: no confirm, no fix task and no ledger row, and each held episode gets `had_outage_pass: true`. The lane then opens one `infra_issue` level-1 escalation on the command's sentinel, naming the dependency and the pass directory, and amends it only when the probe's answer changes. While the command's `last_probe_result` reads `outage`, the lane re-runs the probe alone every `recheck_secs` on its idle poll, and held reds are not rechecked. When the probe exits 0, the lane resolves its own record and any level-2 whose only member it is (a level-2 with other members is amended instead), then runs the command again. The lane also closes the outage record when the probe turns broken, or when the probe or the command is removed or disabled. You do not need to close it. If you resolve it while the dependency is still down, the lane opens nothing until the next red pass whose probe fails. Any other probe result is a broken probe: another exit code, 75 with no line, a crash, or the timeout. The red is then handled as if no probe were declared, and a second `infra_issue` record says the probe is broken until a probe next exits 0, or 75 with a name. To run the probe by hand: `cd fused-memory && python scripts/lane_dependency_probe.py; echo $?`. Name dependencies (`qdrant falkordb embedder chat-model`) to check only those. Exit 75 means "this dependency is not usable", and the printed line names it. Any other non-zero exit is a defect in the probe. The command's record in `offline_lane_episodes.json` carries `last_probe_result` (the probe object), `last_probe_at`, `outage_escalation_id` and `probe_broken_escalation_id`.

**The flake ledger.** The lane's rows are read by call site with `orchestrator flake-ledger` (see *Reading the flake ledger*), listed under `offline_lane`, apart from the merge gate's; the de-flake task a lane debt opened is found by its metadata (`flake_debt_call_site: offline_lane`, `flake_debt_trigger: cleared` or `recovered`, `flake_debt_command: <command>`), for example with `find_tasks_by_metadata`. Every non-outage red pass writes one row per test it examined, at the pass's head and start. A cleared test, or a held red that failed and passed at one head with no fix task filed, owes flake debt, and the ledger's drain files its de-flake task; a cleared test that an open or deferred fix task covers owes none. When a fix task is filed for a test that owes debt, its details name the live de-flake owner under `Live de-flake owners:`.

### Reading the verify artefact archive (`data/verify-logs/<task_id>/`)

**A non-empty directory no longer means the task had a verify failure.**
Red verifies archive their per-leg `attempt-N[.<module>].<label>-<ts>.log`
output and an `attempt-N[.<module>].summary-<ts>.json` beside it; GREEN and
red alike archive `attempt-N.plan-<ts>.json` (the scope decision — which
legs ran full-suite rather than file-scoped, and why) and, on the merge
lane, a gzipped `attempt-N[.<module>].junit-<ts>.xml.gz` per-test report.
The greens are deliberate: a failures-only corpus answers questions about
cost and scope with a red-conditioned sample.

Three things a census must not assume:

- **Junit exists only under `merge_verify_breadth: full`.** That is the
  shipped default (`orchestrator/src/orchestrator/defaults.yaml`). A project
  that opts down to `scoped` archives plans and logs but no junit at all.
- **The stem joins per-ATTEMPT, not per-module.** Merge verifies carry no
  attempt id, so their files stem at `attempt-1`. Logs and junit carry a
  `.<module>` infix; the plan does not — under per-module fan-out one plan
  sits against N junit reports.
- **Several merge-path callers archive nothing at all**, because they pass
  no `archive_root`: the pre-existing-main baseline probe, the shadow/drift
  runners, the unscoped type-check gate, the workflow pre-merge re-verify
  (it runs only when `pre_merge_reverify` is rolled back on),
  and the flake gate's isolated re-run
  (`verify.py::confirm_isolated_rerun_verdict`) — so a module's archived
  report is always the leg's own, never the re-run's. `archive_root is None`
  is the whole rule — absence from this tree is not evidence a verify did
  not run.

Retention is one policy for the whole tree: `.log`, `.json` and `.gz` are
deleted past 30 days, then oldest-first until the tree is under 500MB
(`verify.py::_prune_archive`). `flaky-ledger.jsonl` sits one level up, in
`data/verify-logs/` itself, and is deliberately outside that sweep.

### Per-leg pytest temp roots (tasks 10939, 11079)

- **Where they live.** Every verify leg and every offline-lane sub-run runs
  pytest with `PYTEST_DEBUG_TEMPROOT` set to its own directory
  `<tmp>/dfpt-<uid>/<4 hex chars>`, one per running leg, created at leg
  start. `<tmp>` is Python's `tempfile.gettempdir()`, normally `/tmp`. The
  code is `orchestrator/src/orchestrator/pytest_temp_root.py::private_pytest_temp_root`.
  The path is kept short so that a test's `tmp_path` plus a socket name stays
  under the 108-byte AF_UNIX path limit (task 12494).
  `orchestrator/tests/test_pytest_temp_root.py::test_a_socket_in_a_tests_tmp_path_under_a_root_leaves_10_bytes_under_the_af_unix_limit`
  pins that headroom.
- **When they go.** A leg's directory is removed when the leg ends, so verify
  legs and lane sub-runs no longer write to or clean `/tmp/pytest-of-<user>`.
  Only pytest runs outside verify still use that root: agent shells and
  interactive sessions.
- **Every session keeps its tree until the leg ends.** Every pytest session
  in a verify leg or offline-lane sub-run keeps its numbered dir until the leg
  removes the root. The leg also exports `-o tmp_path_retention_count=…` in
  `PYTEST_ADDOPTS`, appended after whatever `PYTEST_ADDOPTS` the leg would
  otherwise see
  (`orchestrator/src/orchestrator/pytest_temp_root.py::KEEP_EVERY_SESSION_ADDOPTS`,
  task 11079). So no later session's exit deletes an earlier session's tree,
  on the unsegmented merge chain too, and per-session durations no longer
  include such deletes.
  `orchestrator/tests/test_verify_pytest_temp_root.py::test_a_later_session_in_a_chained_leg_keeps_an_earlier_sessions_tree_until_the_leg_ends`
  pins this.
- **Nested pytest launchers in tests.** A launcher whose child drops or
  replaces `PYTEST_ADDOPTS` but keeps `PYTEST_DEBUG_TEMPROOT` loses that
  option. If the child creates a basetemp (`tmp_path`, `-n N`, or a
  df_pytest_isolation-armed conftest), its exit sweeps the leg's retained
  trees, so such a launcher must give its child a private `--basetemp`, cf.
  `tests/scripts/nested_pytest_session.py::run_nested_pytest`. Pin it by
  pointing the child's `PYTEST_DEBUG_TEMPROOT` at a root seeded with
  `shared/src/shared/testing_pytest_temp_root.py::seed_dead_session_dirs` and
  asserting its `listing` is unchanged after the child exits. Nothing yet
  catches a new such launcher mechanically: task 12756 owns that guard.
- **Leaks.** A cancelled leg does not leak: it ends only once its directory
  is gone. A directory leaks only when its process dies without unwinding: a
  SIGKILL from cancel-verify's tree kill, the stdin watchdog's `os._exit`, or
  a host crash. The next leg to end normally on that host removes it once its
  mtime is older than
  `orchestrator/src/orchestrator/pytest_temp_root.py::STALE_ROOT_AGE_SECS`;
  on a host where no leg ends, the systemd-tmpfiles rule for `/tmp`
  (`D /tmp 1777 root root 30d`) still ages it out. Measure them with
  `du -sh /tmp/dfpt-$(id -u)`. A live leg's root holds every one of its
  sessions' trees until the leg ends, so a reading taken mid-leg is larger
  than before task 11079 and is not a leak.
- **Roots from before task 12494** sit in `<tmp>/df-pytest-temproots-<uid>/`.
  Legs reap that directory by the same age rule and remove it once it is
  empty, so `du` it too until it has gone.
- **Reaping.** Legs reap stale roots on exit (task 12088); there is no
  periodic reaper. A leg first renames each stale root to `.reaping-<hex>`,
  so exactly one leg removes it. A leftover `.reaping-*` entry is a reap
  whose process died; it is reaped a day later like any other root. A
  cancelled leg, or one that leaves by an exception, skips the reap, and a
  cancel during the reap ends the leg without stopping the removal.
- **Suspend caveat.** Age is wall-clock mtime age. A leg still running
  across a host suspend longer than `STALE_ROOT_AGE_SECS` looks stale on
  resume, because leg timeouts run on monotonic time, which stops during
  suspend. The next leg to end then removes the live leg's root, and that
  leg's pytest session loses its `tmp_path` dirs. Only hosts that suspend,
  such as laptops, are exposed.

### Reading a task-verify admission wait

Before a gated verify leg (role `task`, a task's own verify, or role
`background`, the main-tip sweep and the review checkpoint) takes its
cross-process flock slot in `shared.verify_admission`, it queues in an
in-process admission gate (`orchestrator/src/orchestrator/verify_admission_gate.py`).
The gate decides whose turn it is. The flock stays behind it as the
cross-process safety net. Merge verifies are ungated and touch neither. Design
and contract: `plans/verify-admission-fifo-prd.md`.

**The knobs.** All three are green-tier through `reload_config`:

| Knob | Default | Meaning |
|------|---------|---------|
| `verify_admission_order` | `unordered` | `unordered`: the turn goes to a random waiter, as the flock's poll race did before the gate. `arrival`: the lowest (role class, plan arrival, leg sequence), so task legs go before background legs. A verify call's legs, retries included, share one arrival stamp. |
| `verify_admission_background_promote_secs` | `7200` | A background waiter queued this long ranks with the task class but keeps its original arrival: it never overtakes a task that arrived before it, and later tasks stop overtaking it. |
| `verify_admission_wait_alarm_secs` | `43200` | The waiter age that raises `verify_admission_wait_aged`. |

The order and the slot count (`verify_admission_task_slots`) apply from the
next grant, the promotion age from the next ranking, and the alarm age from the
next watch tick.

**The events.** They are written to `<project_root>/data/orchestrator/runs.db`,
table `events`, keyed by `event_type`, with the payload as JSON in `data`. Each
payload shape is stated once, in the comment on its `EventType` member in
`orchestrator/src/orchestrator/event_store.py`, and a plan's legs are
`orchestrator/src/orchestrator/verify_admission_record.py::AdmissionLeg`:

- `verify_admission_plan`: one row per gated verify call, written when it
  returns with an admitted leg (`outcome` `returned`), or when it raises while
  admission is on (`outcome` `raised`). A cancelled call writes none. `legs`
  holds one entry per admitted test leg, retries and env-recovery re-runs
  included.
- `verify_admission_heartbeat`: written by the harness `verify-admission-watch`
  service every 300s, and only while a waiter is queued.
- `verify_admission_wait_aged`: written by the same watch when the oldest
  waiter past the alarm age first appears, and again only when that waiter
  changes. It only reports the age; nothing times a wait out.

**Reading a task stuck in `phase=verify`.** Start with the latest heartbeats:

```bash
sqlite3 data/orchestrator/runs.db <<'SQL'
SELECT timestamp,
       json_extract(data, '$.depth')                              AS depth,
       json_extract(data, '$.oldest.task_id')                     AS oldest_task,
       round(json_extract(data, '$.oldest_wait_secs') / 3600, 1)  AS oldest_h,
       json_extract(data, '$.holders')                            AS holders,
       json_extract(data, '$.order')                              AS "order"
FROM events
WHERE event_type = 'verify_admission_heartbeat'
ORDER BY id DESC LIMIT 5;
SQL
```

- `depth` is how many legs are queued, `oldest` is the longest waiter, and
  `holders` shows who has the turns now and for how long. A task listed among
  the holders is running, not waiting. On a running orchestrator, no heartbeat
  newer than about 300s means nothing is queued.
- `verify_admission_wait_aged` names the oldest waiter that has passed the
  alarm age.
- After the verify returns, its `verify_admission_plan` legs split each
  leg's wait in two. `waited_secs` is the time queued in this process's gate.
  `flock_wait_secs` is the time from the gate's grant until the cross-process
  flock slot was held, so a slot held by another process shows up there.
  `held_secs` runs from the grant until the turn was handed back, the flock
  wait included. `slot_held = false` means the flock failed open, so that leg
  ran without cross-process gating. `order` records which ordering admitted
  it:

```bash
sqlite3 data/orchestrator/runs.db <<'SQL'
SELECT e.timestamp,
       json_extract(leg.value, '$.module')           AS module,
       json_extract(leg.value, '$.waited_secs')      AS waited_secs,
       json_extract(leg.value, '$.flock_wait_secs')  AS flock_wait_secs,
       json_extract(leg.value, '$.held_secs')        AS held_secs,
       json_extract(leg.value, '$.slot_held')        AS slot_held,
       json_extract(leg.value, '$.order')            AS "order"
FROM events AS e, json_each(e.data, '$.legs') AS leg
WHERE e.event_type = 'verify_admission_plan' AND e.task_id = '<task_id>'
ORDER BY e.id DESC;
SQL
```

A call that raised, typically a `VerifyInfraError` that the workflow then
retries as a new call, writes a row with `outcome` `raised` and no legs. Its
wait is not measured, and this leg query shows nothing for it.

**Measuring the ordering.** Split the rows by each event's `order` field, never
by date: a reload can flip the order at any moment, and a plan whose legs ran
under both orders records `order` as null. Arrival order targets the tail of
the wait (p90 and max), not the mean wait or the throughput. Leg statistics
leave out every raised call, so count the `outcome` `raised` rows in the same
window before treating a p90 or a max as complete.

### Reading a dispatch-admission hold (`psi_admission`)

Each scheduler tick, the dispatch-admission gate reads one load sample. It
holds new HEAVY agent dispatch while any configured arm is at or over its
threshold and this orchestrator already has at least `min_inflight_floor`
tasks in flight. Deterministic tasks and main-health fixes (tasks carrying
`metadata.main_health_signature`) are exempt, so a `dispatch_deferred` event
never names a fix (DA-D10 of `docs/prds/dispatch-admission-load-cap.md`).
The floor is per orchestrator, so the gate never holds with nothing running.
Design:
`docs/prds/dispatch-admission-load-cap.md`, amended by
`plans/load-throttle-harmonisation-prd.md`.

**The knobs.** The leaf set, types, code defaults and ranges are stated in
`orchestrator/src/orchestrator/config.py::PsiAdmissionConfig` and in PRD
`plans/load-throttle-harmonisation-prd.md` §6.2. Three rules apply when you
change them:

- `null` switches one arm off, and `enabled: false` switches the whole gate
  off. A leaf left out of the yaml keeps its code default.
- Every leaf is green-tier through `reload_config`.
- An out-of-range value is refused at load and at reload, and the live config
  is kept. Read the reload's `error`. Out of range means a percentage outside
  0–100, or a `runqueue_ratio` that is not above 0. Never use an extreme value
  as an off switch.

**The events.** Each held tick writes one `dispatch_deferred` row to
`<project_root>/data/orchestrator/runs.db`, table `events`. The payload shape
is stated once, in the comment on `EventType.dispatch_deferred` in
`orchestrator/src/orchestrator/event_store.py`. `metric` is the
highest-ranked arm that tripped; PRD D10 owns the rank. `sample` is the whole
reading, with every component's `read_ok`. The row's `task_id` is only the
first heavy candidate that tick skipped, so per-task counts say nothing about
targeting.

```bash
sqlite3 data/orchestrator/runs.db <<'SQL'
SELECT timestamp, task_id,
       json_extract(data, '$.metric')                AS metric,
       json_extract(data, '$.in_flight')             AS in_flight,
       json_extract(data, '$.sample.runqueue_ratio') AS runqueue_ratio,
       json_extract(data, '$.sample.own_cgroup')     AS own_cgroup,
       json_extract(data, '$.sample.own_read_ok')    AS own_read_ok
FROM events
WHERE event_type = 'dispatch_deferred'
ORDER BY id DESC LIMIT 20;
SQL
```

Rows written before task 3590 carry `$.value`, the tripping reading, and no
`$.sample`. There is one row per held TICK, so cut hold episodes at a multiple
of the tick interval, not at a fixed gap in seconds.

**The WARNINGs.** The orchestrator journal carries two rate-limited
dispatch-admission WARNING streams:

- `deferring heavy task <id> — PSI <metric> tripped` comes with a hold.
- `load component unreadable — …` names each degraded component behind an arm
  that is on. If it is host PSI, the gate fails open for that tick and nothing
  is held. If it is the `/proc/stat` runqueue, the `runqueue_ratio` arm is
  inert. If it is the own cgroup, the WARNING gives the cgroup path (or
  `(unresolved)`) and the `own_cpu_some_avg10` arm is inert. A degraded
  component behind an arm that is off is not reported, but its `read_ok` still
  shows in every row's `sample`. Each component has its own rate-limit window,
  so a component that newly degrades is reported at once, even inside another
  component's window.

**What a hold buys.** `verify_admission_task_slots` is back at 1, so the
task-verify lane is already bounded by the admission gate above. The dispatch
gate therefore bounds how many agents are in flight (memory, spend, per-task
duration) rather than shedding CPU load.

### Reading the merge-lane throughput baseline

```bash
cd <dark-factory-repo>
uv run --project shared python scripts/merge_lane_throughput.py \
  --project-root /home/leo/src/dark-factory \
  --project-root /home/leo/src/reify \
  --window 14d
```

`--project-root` is **repeatable**, and that is the only way to get a
per-project view: the `events` table has no project column, and the
`project_id` that does exist belongs to `account_events` in a different
store with a disjoint event vocabulary and no join key. Each root
resolves its own `<root>/data/orchestrator/runs.db`, and every row is
labelled with the root it came from — the projects are never pooled into
one tally. A root whose store is missing or unreadable is reported as a
named per-project error with **empty** sections (never a bundle of
zeros), the remaining projects still print, and the exit code is 1.

Prints six sections per project — landings/day, the lead-time split
(queue wait → re-queued → verify → finalize+CAS residual, plus a
non-additive verify->land row), verify duration by runner, host occupancy, heartbeat queue depth, and the
`merge_attempt`/`merge_finalized` outcome mixes — plus two behind flags:
`--speculation` (depth distributions, the chain-dead void rate, and a
cross-project void-rate block) and `--chains` (deep merge-ahead chain
landings and observed chain lengths — see
[§"Deep merge-ahead chains"](#deep-merge-ahead-chains-merge_deepchain_cap)
for the mechanism those numbers measure). `--json` emits the same numbers
keyed by project root and nothing else on stdout.

`--chains` reads three event fields, and naming them is how you get from
the report back to the raw `runs.db` rows: `merge_finalized.state`, which
defines a landing (`state == 'done'` — every other row is skipped outright)
and so supplies the denominator in both the chain-landed share and the "of
N" on the same report line; `merge_finalized.landed_via_chain` (an int **per
landed item**, summed to give items-landed-via-chain — it is neither a
boolean flag nor the chain size); and `merge_verify.chain_items` (the
1-indexed count of items in the verified tree, so a two-link chain reads
`chain_items == 3`, and a non-chained verify is a chain of *one* rather than
a missing measurement). Two readings
`scripts/merge_lane_throughput.py::compute_chains` already encodes will
otherwise catch you out: the mean chain length averages only the **deep**
verifies (`chain_items > 1`), because including the chains of one would drag
it toward 1 and hide how long real chains get; and a non-numeric
`landed_via_chain` — a bool included, deliberately, since a payload written
as a flag would sum to a wrong number — is counted in
`n_unusable_landed_via_chain` rather than coerced. A float *is* numeric and
*is* coerced (truncated), so a non-zero unusable count means a bool or a
non-number, never a fraction. `chain_items` supersedes the probe-era `depth`
label (PRD decision 8) — historical `depth >= 2` events stay excluded from
calibration.

It is strictly read-only: every connection is a `mode=ro` SQLite URI. It
writes nothing, files nothing, escalates nothing and emits no events, so
it is safe to run against a live store while the orchestrator is
merging.

**Five caveats, all of which change how you read the output.**
*(a) Match the window to the row you are reading.* The
`plans/merge-lane-throughput-prd.md` § Background table is not
single-windowed: most rows are a 14-day window, but four are explicitly
30-day (speculative merges/verdicts voided, the speculative-ahead
landing share, the `merge_attempt` outcome mix, and the 30d occupancy
parenthetical). Pass `--window 14d` or `--window 30d` to match the row,
and `--window <iso>..<iso>` (e.g.
`2026-08-20T16:10:00+00:00..2026-09-03T16:10:00+00:00`) to reproduce a
dated baseline exactly — `14d` resolves against *now*, so it covers a
different fortnight every day and cannot reproduce a table with a fixed
date in its header. Every section header is stamped with the concrete
resolved window for exactly this reason. *(b) The three occupancy
estimators disagree by design.* LOCF integral, raw-sample fraction and
verify-duration sum measure different things and are printed side by
side, unreconciled; none is authoritative, and the spread between them
is itself the finding. *(c) The script asserts no numeric target.* It
reproduces a dated baseline and prints what it measures — it does not
check the numbers against the PRD's, and no test asserts a live-store
number. Do not "fix" it until a 30d run matches a 14d row; that would
corrupt the baseline the PRD's decompositions inherit. *(d) `n/a` is not
zero.* Every unmeasured figure prints as `n/a` and never as `0.0` —
"the laptop ran no verify this window" and "the laptop's verifies took
0.0 minutes" are different findings, and reading the first as the second
is the most consequential misreading this report can produce. A real
measured zero (four complete day buckets in which nothing landed) does
print as `0.0`. Two lines exist to keep that honest: a host that ran
verifies but appeared in no heartbeat is still listed, with `0 sample(s)`
and both sample-based estimators `n/a`, rather than dropped; and if the
lead-time split fails to decompose for some landing, a `WARNING …
NEGATIVE finalize+CAS residual` line names the count instead of letting
it average away inside the residual percentile. *(e) Reading the
lead-time split.* For every landing with an in-span dequeue, lead =
queue wait + re-queued + verify + finalize+CAS. An internal re-queue
(`orchestrator/src/orchestrator/merge_lane/worker.py::SpeculativeMergeWorker._requeue_request`,
reached from the dead-verify no-progress abort among its other callers)
emits no `merge_queued`, so it shows as a further `merge_dequeued` under
the same joined queue row. The time from the first to the last in-span
dequeue, the aborted attempts plus their re-queue waits, is reported as
re-queued, and verify counts only the landing attempt's `merge_verify`
rows. A dequeue stamped after the landing (a stale duplicate request
later found `already_merged`) belongs to no segment. Finalize+CAS still
holds the gap between the final dispatch and the start of its verify, so
read verify->land (the landing minus the landing attempt's last
`merge_verify`) for finalize time alone. Reports produced before task
5195 put the re-queue time inside finalize+CAS, so compare a dated
report's residual row only with one produced by the same script version.

### Stopping gracefully

Send `SIGTERM` to the **innermost `orchestrator` process**, not the shell
wrapper or the `uv` process:

```bash
pgrep -af 'orchestrator run --config'   # find the PID; the chain is bash → uv → orchestrator
kill <orchestrator_pid>
```

On `SIGTERM` the orchestrator: interrupts its main loop, cancels in-flight
agent tasks, then runs its shutdown `finally` block (finalizes metrics,
stops the in-process MCP server, shuts down the merge worker and
escalation server) before exiting. Task results are persisted
**incrementally** as each task completes — not batched at the end — so
completed work survives even an ungraceful termination. If child agent
subprocesses are left orphaned, kill them by specific PID; never use a
broad `pkill` pattern, which can hit other projects' orchestrators running
on the same host.

Stopping via `systemctl --user stop orchestrator-<name>.service` does the
same thing under the hood (systemd sends `SIGTERM`, waits up to
`TimeoutStopSec` before `SIGKILL`).

### The no-auto-discovery rule

There is no default project and no cwd-based discovery, anywhere in the
CLI. Every invocation needs an explicit `--config <path>` or an
`ORCH_CONFIG_PATH` environment variable pointing at that specific project's
`dark-factory-orchestrator.yaml`. Do not set `ORCH_CONFIG_PATH` globally in
your shell profile — it will silently redirect an unrelated invocation at
the wrong project. Prefer a per-project `.envrc` (direnv) instead, and note
that direnv isn't installed by default on a fresh host.

### Client feed

#### What the publisher is

One long-running `client-feed publish --config <policy>` per client project,
run as `client-feed@<name>.service`. Every pass writes that project's
client-safe evidence to its `out/` (`feed.jsonl`, `state.json`,
`cursor.json`) and reads its `in/` (`inbox.jsonl`, `engagement.json`), which
the client portal writes. `scripts/setup-host.sh` renders the unit from
`scripts/client-feed.service.template` and never enables it. To install or
refresh only this unit, use the targeted render under "Enabling an instance". The design is
`plans/client-feed-prd.md`; what the publisher may open and write is its
isolation invariant, §8.

#### The policy file

Each instance reads `~/.config/client-feed/<name>.yaml` (PRD §7.6). The schema
and every default live in `client-feed/src/client_feed/policy.py::Policy`. The
worked example for this repository is `client-feed/examples/dark-factory.yaml`.
From the checkout root:

```bash
install -D -m 0600 client-feed/examples/dark-factory.yaml ~/.config/client-feed/dark-factory.yaml
```

For a client project, install it under the project's name, then edit
`project_id`, `project_root`, `out_dir`, `in_dir` and `visible_globs`. The
publisher refuses to start on a file it cannot read, parse or validate, on a
`project_root` that is not the top of a git work tree, and on an `out_dir` that
is missing, a symlink, or not the running user's
(`client-feed/src/client_feed/policy.py::PolicyProblem`).

#### The two directories

| Directory | Owner:group | Mode | Written by |
|---|---|---|---|
| `<root>/<name>/out` | `leo:scoping-intake` | 2750, setgid | the publisher; its files are 0640 (`client-feed/src/client_feed/feed_io.py::FILE_MODE`) |
| `<root>/<name>/in` | `scoping-intake:scoping-intake` | 2750, setgid | the portal; Leo reads it through the group |

`<root>` is `/var/lib/scoping-intake-feeds` unless moved, and `scoping-intake`
is the portal account's group. The portal repository creates both directories
(`sudo ~leo/src/scoping-intake/deploy/install.sh feed <name>`), and the portal
PRD owns them. The authoritative layout is that repository's
`deploy/README.md` §"Feeds". If the root moves, point the policy's `out_dir`
and `in_dir` at the new paths and restart the instance.

`install.sh` adds Leo to the group (`usermod -aG scoping-intake leo`). The
publisher's user units see the new membership only once Leo's user manager
restarts. A reboot restarts it; with linger on, logging out does not.
`sudo systemctl restart user@$(id -u).service` also restarts it, but that
stops every user unit, the orchestrators and fused-memory included, so treat
it as a fleet restart and drain first (§8). To check, and to keep the units
running without a login:

```bash
systemd-run --user --pipe --wait id -nG   # must list scoping-intake
loginctl enable-linger leo
```

#### Enabling an instance

From inside the main checkout (`/home/leo/src/dark-factory`), never a task
worktree: the render writes the checkout it runs in into the unit's
`WorkingDirectory`, and the unit runs that tree's `.venv`.

```bash
# render client-feed@.service with the arguments setup-host.sh §7a passes; enables nothing.
# Writes nothing if uv is not on PATH (an empty --uv-path renders an ExecStart systemd rejects):
command -v uv >/dev/null || { echo 'uv is not on PATH' >&2; false; } \
  && repo="$(git rev-parse --show-toplevel)" \
  && python3 "$repo/scripts/render_systemd_unit.py" --unit client-feed \
       --template "$repo/scripts/client-feed.service.template" \
       --repo-root "$repo" --uv-path "$(command -v uv)" \
       --output ~/.config/systemd/user/client-feed@.service \
  && systemctl --user daemon-reload
# install the policy (above), then publish one pass; a refusal prints on stderr and exits 1:
uv run --no-sync --project client-feed client-feed snapshot --config ~/.config/client-feed/<name>.yaml
systemctl --user enable --now client-feed@<name>.service
systemctl --user cat client-feed@<name>.service                # the template, repo root and uv path substituted
systemctl --user show -p ExecStart client-feed@<name>.service  # --config resolved to ~/.config/client-feed/<name>.yaml
journalctl --user -u client-feed@<name>.service
```

The unit runs `uv run --no-sync`, so the shared `.venv` must already hold
`client-feed`. setup-host's sync installs it, and so does
`scripts/sync-orchestrator-env.sh`. After a template change, re-run the render
command above and restart the instance. Do not use a full
`scripts/setup-host.sh` run just for this: it restarts fused-memory
(`systemctl --user stop fused-memory`, then start) whenever `fused-memory/.env`
exists, which bounces the server behind every orchestrator, the dashboard and
MCP sessions. A clean stop exits 0. A refusal exits 1, and systemd
retries it with a 5s→60s backoff until the cause is fixed.

#### The defect filer

One `client-feed file-defects --config <policy>` per client project, run as
`client-feed-filer@<name>.service`. It reads the project's `in/inbox.jsonl`
and files each portal `defect_reported` line in that project, through
fused-memory, as a fix task plus the human gate it waits on
(`plans/client-feed-prd.md` §14). What it may open, connect to and write is
its isolation invariant, §14.5. `scripts/setup-host.sh` renders the unit from
`scripts/client-feed-filer.service.template` beside the publisher's, and never
enables it.

It reads the same policy file as the publisher. That file must carry a
`filer:` block, whose schema and defaults live in
`client-feed/src/client_feed/policy.py::FilerPolicy`:

- `state_dir` is required and has no default. Use
  `~/.local/state/client-feed/<name>/filer/`, owned by Leo. It must lie
  outside `out_dir`, `in_dir` and `project_root`. That rule is checked again at
  start with every symlink resolved, before the directory is made (mode 0700)
  and after. The directory holds only `filer.lock` and `cursor.json`. The
  cursor is an optimisation: every report is re-derived from the task store,
  so a deleted cursor re-reads the inbox from its start and files nothing
  twice.
- `auto_dispatch` stays `false` until gate σ5 flips it. While it is false,
  every fix waits on a gate.

The filer runs no git, so unlike the publisher it does not check the
`project_root` git work tree or `out_dir`. It refuses a policy without a
`filer:` block, and a `state_dir` that reaches one of the three directories.
Each refusal exits 1.

One filer holds a state dir at a time, through an exclusive lock on
`filer.lock`. A second filer on the same policy, the unit or a hand run,
exits 3 (`client-feed/src/client_feed/cli.py::EXIT_LOCK_HELD`) before it makes
any request. To run one by hand, stop the instance first.

- `--once` runs one pass and prints its report as JSON. It exits 0 even when
  a report could not be filed. Such a report is named under `unconverged`, by
  the refusing tool and its code, and is retried on the next pass. Each entry
  there also carries its record's `attempts`, `last_tool` and `last_code`, and
  `stalled` (see "A stalled ref" below). An
  unreachable fused-memory exits 1. The loop instead counts it as a
  transient pass and backs off.
- `--check` is σ4's install check. It takes the lock and handshakes with
  `fused_memory_url`. It names any tool of the closed set
  (`client-feed/src/client_feed/filer_tools.py::CLOSED_TOOLS`) the server does
  not list. It looks up `portal:<project_id>:check:1`, a ref the portal never
  mints. Then it prints the calls one pass would make over the inbox: reads
  performed, writes withheld. It writes nothing but the lock file, and stores
  no cursor. It exits 0 only when every tool is listed, nothing refused, and
  no stored ref is stalled.

Inbox lines that fail the inbox contract are logged as a WARNING with their
byte offsets, never their text: such a line may carry raw client text.

Before enabling the filer for a live client, Leo confirms σ4's six checks
(`plans/client-feed-prd.md` §14.8, row σ4):

1. The portal runs as its dedicated account.
2. P2's check passes on this host.
3. A probe from the portal account to the fused-memory URL, and to every
   escalation port named in the registered projects'
   `dark-factory-orchestrator.yaml`, is refused.
4. The client project's orchestrator is running and its L2 queue is watched.
5. Its feed declares criteria.
6. `client-feed file-defects --config <policy> --check` passes.

Then, from inside the main checkout, as for the publisher:

```bash
# render client-feed-filer@.service with the arguments setup-host.sh §7a passes; enables nothing.
# Writes nothing if uv is not on PATH (an empty --uv-path renders an ExecStart systemd rejects):
command -v uv >/dev/null || { echo 'uv is not on PATH' >&2; false; } \
  && repo="$(git rev-parse --show-toplevel)" \
  && python3 "$repo/scripts/render_systemd_unit.py" --unit client-feed-filer \
       --template "$repo/scripts/client-feed-filer.service.template" \
       --repo-root "$repo" --uv-path "$(command -v uv)" \
       --output ~/.config/systemd/user/client-feed-filer@.service \
  && systemctl --user daemon-reload
# check the install; it prints its report as JSON and exits 1 on any problem:
uv run --no-sync --project client-feed client-feed file-defects --config ~/.config/client-feed/<name>.yaml --check
systemctl --user enable --now client-feed-filer@<name>.service
journalctl --user -u client-feed-filer@<name>.service
```

A report Leo rules on in the portal arrives as a `defect_ruled` line
(decision 14). The filer then acts on its own fix and gate only. What it writes
on the fix's defect depends on where that defect stands:

- A defect still open is withdrawn as not a defect, and Leo's acceptance is
  recorded.
- A defect already proven is not withdrawn, and neither is one already exempted
  or pending on another closure. The state machine lets a closure leave only an
  open defect, and no closure may follow a proof
  (`shared/src/shared/defects.py::DEFECT_TRANSITIONS`). So the filer makes no
  defect write and logs a WARNING naming the ref.

In every case a pending fix is still cancelled, a started fix is left running,
and a done fix is left untouched. The gate is cancelled after the fix's step,
because cancelling a gate first would release the fix.

**A stalled ref.** Every refusal that a retry alone will not clear counts an
attempt against the ref in `cursor.json`'s `refs`, at whichever step it came,
filing or ruling. Transport, HTTP-status and reconciliation-backlog refusals
do not count; the loop backs off for those instead. The record names the
refusing tool (`last_tool`) and its code (`last_code`), and is dropped once
the ref converges. Its `restatements` counts only the refusals of the fix's
restatement: the typed-facts fallback is taken once those reach
`client-feed/src/client_feed/filer.py::FALLBACK_AFTER_RESTATEMENTS`, or at
once for a fallback-class code. Refusals at any other step move `attempts` and
the stall, never the fallback. At
`client-feed/src/client_feed/filer_state.py::STALLED_AFTER_ATTEMPTS` attempts
the ref is stalled. Each pass then logs it at ERROR rather than WARNING, and
still retries it at the normal interval, so it converges on the pass after its
cause is cleared. The ERROR line names that cause, the record's `last_tool` and
`last_code`, before the refusal of the pass itself: a transient refusal of a
stalled ref leaves its record, and so its cause, unchanged.

```bash
journalctl --user -u client-feed-filer@<name>.service -p err
```

With the instance stopped, `--check` names the stored stalled refs under
`stalled`, each with its last tool and code, and exits 1.

`FALLBACK_AFTER_RESTATEMENTS` and `STALLED_AFTER_ATTEMPTS` are equal, so a ref
refused only at its restatement reaches the stall on the pass that first takes
the fallback. If a later step of that pass is refused too, the ref is logged
as stalled before its fallback has had a pass of its own.

Two refusals stall a ref until an operator acts:

- `commit_planning` refused `deferral_invalid`: another hold, not the filer's
  planning hold, sits on the fix or its gate, and `commit_planning` releases
  only a planning hold. Check who holds it. Once it may go, release it with a
  plain `set_task_status pending`.
- `set_task_status` refused `FollowupHolderProtectedError`: the fix or gate is
  its project's follow-up holder. Cancelling it releases every held follow-up,
  which is a human act made with `release_holder`.

A report the filer has not filed in time shows as the `filer` source under
"Reading the heartbeat's degraded list" below.

#### Reading the heartbeat's degraded list

```bash
uv run --no-sync --project client-feed client-feed dump-state --out-dir <out>
```

prints the fold of the feed. Its `degraded` is the last heartbeat's list of
`{source, reason}`, and its `as_of` is that heartbeat's time. An empty list is
healthy; an `as_of` older than a few intervals means the publisher is not
running. The sources are `client-feed/src/client_feed/contract.py::Source`.
What a degraded source holds back is stated in `plans/client-feed-prd.md`
§12:

- `engagement`: reveals are disabled for the pass (δ entry (d)).
- `inbox`: the inbox offset is held (δ entry (e)), and so is the defect
  scan's `defect_scan_offset`. `pending_reports` gains no new report, but it
  still loses any report whose carrier appears.
- `filer`: a `defect_reported` line older than `filer_grace_seconds`
  (`client-feed/src/client_feed/policy.py::Policy`, default 600) still has no
  non-deferred carrier. The reason names each such ref, and the report waits
  in `cursor.json`'s `pending_reports` until its carrier appears or a
  `defect_ruled` line rules it. It is raised while the engagement is unusable,
  and while `tasks` is degraded, too. A second reason, `… waiting on a deferred
  gate past …`, names a filed report whose unfinished fix depends on its gate
  while that gate is still `deferred`, so the gate is never dispatched to Leo's
  L2 queue. Such a ref waits in `cursor.json`'s `deferred_gate_reports` from
  the first pass that saw it so, until the gate leaves `deferred` or the fix
  finishes. It too is kept while `tasks` is degraded (PRD §12, 2026-11-26,
  task 11885).
- `git`: a merge commit git cannot read holds the landing batch (γ entry (f)).
  Unparseable git output and a timed-out `git cat-file --batch` read degrade
  `git` too (task 7484 entry (c)).
- `archive`: only that run's archived details are lost (γ entry (f)).
- `tasks`, `events`: rows that cannot be projected are counted as
  `skipped N rows: …` (γ entry (f)).

The same failures are WARNING lines in the unit's journal.

#### Rolling back the publisher

1.0 code refuses a 1.1 `cursor.json`, because `Cursor` is `extra='forbid'`
(`client-feed/src/client_feed/feed_io.py::Cursor`), and then restarts every
source from the beginning. So before starting 1.0 code, stop the instance and
delete the `defect_scan_offset`, `pending_reports` and `deferred_gate_reports`
keys from `out/cursor.json`, keeping the file 0640. Rewriting it in place keeps
its mode and owner:

```bash
systemctl --user stop client-feed@<name>.service
python3 -c 'import json, sys; p = sys.argv[1]; c = json.load(open(p)); c.pop("defect_scan_offset", None); c.pop("pending_reports", None); c.pop("deferred_gate_reports", None); open(p, "w").write(json.dumps(c))' <out>/cursor.json
```

1.0 code refolds the `state.json` a 1.1 publisher wrote from the feed. A
`defect_filed` line is an unknown type to it and is skipped. A heartbeat whose
`degraded` names `filer` is not skipped: `filer` is not a 1.0 `Source`, so 1.0
code refuses to open a feed holding one, with a contract violation at that
line. Roll back only while `grep -c '"source":"filer"' <out>/feed.jsonl`
prints 0; once a heartbeat has named `filer`, fix forward instead.

Rolling back to a feed 1.1 build from before task 11885 needs the same stop and
one key popped. Every cursor a later build writes carries
`deferred_gate_reports`, as `{}` when nothing is held, and the earlier build's
`Cursor` refuses that key whatever it holds. The other two keys are 1.1 keys,
so they stay. The `filer` caveat above does not apply: `filer` is a `Source` in
every 1.1 build.

```bash
systemctl --user stop client-feed@<name>.service
python3 -c 'import json, sys; p = sys.argv[1]; c = json.load(open(p)); c.pop("deferred_gate_reports", None); open(p, "w").write(json.dumps(c))' <out>/cursor.json
```

#### The isolation check

The isolation gate is ζ's `client-feed/tests/test_isolation.py` (task 6973;
PRD §10 row ζ, B1, B2, B15 and B22). The deployment canary is the portal
repository's `deploy/README.md` §"Check": step 4 (the portal account cannot
list `/home/leo`) and step 7 (the canary feed).

#### What evidence exists

- Test and criteria evidence exists for pytest projects only: junit
  injection is pytest-only (PRD §2).
- Per-test results for merge runs exist unless the client project's
  `dark-factory-orchestrator.yaml` opts down to
  `merge_verify_breadth: scoped`. On such a project only task legs carry
  `test_results`.

---

## 4. Watching a run

### The standing `/escalation-watcher` session

For any project running unattended, keep one long-running
`/escalation-watcher` Claude Code session open per project. Its loop:

1. Claims a single-owner lease for that project (so two watcher sessions
   never fight over the same queue).
2. Re-arms a background watcher process, then drains
   `get_pending_escalations(level=2)` — only L2 items; L0/L1 are handled
   automatically inside the orchestrator itself.
3. Handles each pending escalation, dispatching by category:
   - `review_issues` / `task_failure` / `wip_conflict` / `unmerged_state` /
     `stash_failed` / unmatched `dependency_discovered` / blocking
     `cleanup_needed` → spawn an interactive `/unblock` session via `/spawn`.
   - `scope_violation` / matched `dependency_discovered` → resolve
     directly.
   - `design_concern` / `risk_identified` → always a human judgment call —
     never auto-resolved.
4. Waits for the next escalation to fire (or for a spawned sub-agent to
   finish), heartbeats its lease, and repeats.

**Inspecting and repairing a watcher lease.** Use the `lease-show` verb, not
`cat` — the lease body carries the holder's slug/pid and an immutable
`start_ts`, but the heartbeat is the file's **mtime**, so `cat` alone cannot
tell you whether a holder is still beating:

```bash
python3 orchestrator/src/orchestrator/session_registry.py lease-show --name watcher-df
```

It prints `key=value` lines — `state`, `holder_slug`, `holder_pid`,
`holder_pid_alive`, `heartbeat_ts`, `heartbeat_age_secs`, `reclaimable`,
`holder_record`, and `holder_record_slug` when the body carries one —
computed by the same reader `lease-claim` decides with, and never touches the
lease. A lease is stale only when the holder pid is dead **and** the heartbeat
is past `LEASE_HEARTBEAT_TTL` (2h); a live holder is never reclaimable however
quiet it has been.

`lease-claim`'s `holder_liveness=<none|held|orphaned>` line is a **pid check
only** — `orphaned` means the pid recorded in the lease body is not running,
nothing more; `none` means the claim was acquired and there is no contending
holder at all. Treat `orphaned` as one diagnostic, never as grounds to
force-release on its own: a quiet-but-live holder that reads as dead is the
duplicate-spawn incident. `holder_record=<unlinked|absent|unreadable|active|exited>`
(printed by both `lease-claim` and `lease-show`) is the second, independent
axis: the state of the holder's session-registry record, found through the
`record_slug` the lease body carries. `exited`/`absent` corroborate an
`orphaned` pid, and `unlinked` (a lease claimed before that field existed) is no
evidence either way. `lease-claim` also prints `slug=<resolved>`: the slug the
CLI derived for **this caller**, never the holder's. It is a diagnostic to
compare against `lease-show`'s `holder_slug` when a later heartbeat comes back
`result=refused`, not a value to carry into a later verb, and it is printed on
the fail-open `decision=proceed` path too, where `holder_liveness=` is not
(`orchestrator/src/orchestrator/session_registry.py::_run_lease_claim`).

A holder whose lease body says `holder_pid=0` claimed it on the **degraded**
pid path: from a shared `claude agents` host, whose pid outlives every session
it hosts and so cannot vouch for one, or with `$CLAUDE_PID` unset, which since
4248 also needs an explicit `--slug` to claim at all. The CLI records 0, a
never-alive sentinel, and logs a WARNING
(`orchestrator/src/orchestrator/session_identity.py::lease_liveness_pid`).
Such a lease is protected only by its heartbeat and always reads `orphaned`;
that is deliberate, because recording some other durable pid (the shell)
instead would make it unreapable forever.

`lease-heartbeat` and `lease-release` act only for the lease's holder and
**refuse** anyone else (`result=refused`, nothing touched), so no session can
evict another's lease or keep a stranger's alive. The holder is identified by a
slug the CLI derives afresh on every lease verb
(`orchestrator/src/orchestrator/session_leases.py::default_lease_slug`;
`watcher-df-1430433` is a typical one, and `lease-claim`'s `slug=` line shows
yours). Pass `--slug` only as an operator override. When the slug cannot be
derived and no `--slug` is given, all three lease verbs exit 2 naming the
unusable variable, rather than invent a token that a second degraded session
would share. `--force` is the deliberate operator-recovery override: it acts
anyway and logs at WARNING naming both the forcing slug and the displaced
holder.

`result=absent` differs by verb: on a **release** it is plain idempotence, but
on a **heartbeat** it means that session's lease is gone (reaped, or
force-released by you) and the session is now running un-leased — a duplicate
can claim the name freely. Both watcher skills tell a heartbeating session to
re-claim on `absent` rather than continue; if you force-release a live
watcher's lease, expect it to re-claim on its next cycle.

**Rollout note (tasks 3994, 4248).** Between 3994 and 4248, a
`lease-heartbeat`/`lease-release` with no `--slug` exited 2 (argparse) instead
of mutating. Since 4248 such a call derives the slug, so it no longer exits 2
whenever the session's identity resolves, and exit 2 now means the slug is
underivable. A derived slug that does not match the holder's is still
`result=refused`. For the two watcher leases (`watcher-<project>`,
`recon-watcher-<project>`) the derived slug is byte-identical to the one the
skills used to build in shell, so an in-flight watcher keeps its lease.
`/unblock`'s slug changed shape, from `unblock-<project>-<TASK_ID>-<pid>` to
`unblock-<project>#<TASK_ID>-<pid>`, so a pre-4248 `/unblock` that releases
without a slug gets `result=refused`: loud and non-destructive. Its recovery is
the one-time rollout note in
`skills/unblock/SKILL.md`'s release step (pass the original `--slug`, or wait
for the lease to go stale). Any watcher session still running on the pre-3994
prescription must be **restarted** so it re-reads its skill. Nothing is
stranded — a lease that stops being heartbeated, or whose release is refused,
becomes reapable by the same rule as any other: once its holder pid is dead
**and** its heartbeat is past `LEASE_HEARTBEAT_TTL`. A pre-4248 `/unblock`
lease from a non-hosted session records that session's long-lived
`$CLAUDE_PID`, so a refused one lingers for as long as that claude process
lives, and up to the TTL after.

Its priority order when triaging is: infra stability first, software
quality second, task progress third. Clear-cut issues get acted on
immediately; ambiguous-but-consequential ones are left pending with a
recorded decision rationale and a digest entry rather than guessed at.

**Merges never block the watcher.** Merge requests it issues use the same
bounded `wait_secs=100` submit → poll protocol as everything else (§5) —
the watcher polls with backoff rather than sitting on an unbounded wait.

**AFK mode.** When you've told the watcher (or it's inferred) that no
human is at a terminal, `task_failure` / `review_issues` escalations route
through the **B3 low-risk gate** instead of spawning an interactive
`/unblock`:
- The gate first runs a read-only `unblock-auto` investigation, which
  returns a risk-labelled fix proposal (`risk_label`, `files_referenced`,
  proposal text).
- If the proposal is **fresh** and labelled **`low`** risk, the watcher
  launches `/unblock-low-risk` as a background sub-agent: it re-derives
  the fix, applies it scoped to the referenced files, runs the project's
  verify suite, and merges through the queue — aborting cleanly (leaving
  the escalation pending) on any doubt: non-low risk, a stale proposal,
  scope creep, a rebase conflict, a verify failure, or any merge-queue
  outcome other than `done`. A merge the worker has already picked up is
  never cancelled at the sub-agent's 20-minute polling ceiling: the
  sub-agent hands its `request_id` back to the watcher, which resumes
  polling it to terminal in a fresh background sub-agent. Only an entry
  still queued at the ceiling is cancelled. A submission superseded by a
  successor (a generation advance or a coalesce train) that has not
  resolved by the ceiling is handed back and resumed the same way, never
  cancelled.
- Anything else (drift, an aborted low-risk attempt, a capped budget) is
  left pending, written to the project's `afk-digest.md`, and recorded as
  a decision for the next human return-triage pass. A handed-off merge
  still live after the resume backstop is left pending the same way, with
  a decision record, and is never cancelled.
- `unblock-low-risk` never touches main directly, never skips verification,
  and never retries — one clean attempt or a pending escalation. A resume
  is not a retry: it never resubmits or re-charges.

### `/recon-escalation-watcher` for the reconciliation queue

fused-memory's own reconciliation harness runs a **separate** escalation
queue on port **8103** — integrity findings about the memory/task
reconciliation process itself (`recon_integrity_issue`, `recon_failure`,
`recon_stale_run`), not orchestrator task-pipeline escalations. Keep a
`/recon-escalation-watcher` session running per fleet (it watches the one
shared fused-memory instance, not per-project) — it is the **sole**
closer of this queue; the reconciliation harness never resolves its own
findings.

### Dashboard

The dashboard (typically `http://127.0.0.1:8080`, a shared process for the
whole fleet) covers every registered project. Every few seconds the browser
polls only the endpoints the open tab renders, plus an always-on set behind
the rail badges, the topbar and the filters, whose task counts come from
`/api/v2/dashboard/tasks?projection=census`. Switching tabs fetches the
newly-needed data at once. It presents these tabs: **Overview**, **Orchestrators**, **Tasks**, **Scheduler**,
**Curator**, **Performance**, **Memory**, **Reconciliation**, **Merge
Queue**, **Costs**, **Burndown**, **Escalations**, **Analytics**
(escalation analytics), and **Quality**. It's read-only situational awareness across the
whole fleet at a glance — reach for direct MCP reads (below) when you need
a specific answer right now.

#### Quality tab

The **Quality** tab shows one project at a time, over a window counted in landings (100, 300 or
all), not in days. Opening it, or changing the project, window or module, reads
`GET /api/v2/dashboard/quality?project=&window=&module=` once; the tab is never polled. The project
selector starts at the first configured project and remembers the last one chosen in the browser's
localStorage (`df.quality.project`). Every figure comes from `data/burndown/quality.db`, which the
dashboard's 600 s quality loop fills from each project's runs.db and git, its quality-metrics
snapshot files and `dashboard/regime-markers.yaml`
(`dashboard/src/dashboard/loops.py::_quality_loop`; `plans/quality-dashboard-prd.md` decision 14 and
its β Correction).

Each section and where its rules live (decisions are in `plans/quality-dashboard-prd.md`):

- **Headline tiles**: always the last 100 measured landings, whatever the window (decision 13).
- **Outcomes**: decisions 3–4. **Change cost** and its cost model: decisions 5–8 and the served `cost_model`.
- **Before / after each marker**: decision 13. **Modules**: decision 6; a row click re-reads with `?module=`.
- **Snapshots**: decision 20 and its ι Correction. The files come from §"Nightly quality snapshot (03:45)".
- **Markers** on the charts: decisions 11–12 and §Contract → Markers, Correction (δ). Curated entries,
  artefact ranges among them, live in `dashboard/regime-markers.yaml`.

This runbook restates no counting rule. Each metric serves its own `rule` (decision 22), shown as the
panel caption and the tile tooltip. The producers are `shared/src/shared/quality_series/rows.py::Outcomes`
and `::Cost`.

Reading the states (decision 15, Correction (γ)):

- **stale** names its cause: "N landings not yet sampled" (cleared by the next tick), the reason of a
  gap sample that followed the newest value, or a value sample older than the freshness bound.
- **unknown** is never a zero. Either the source has not written for this project ("no producer has
  written here"), or the reason names too few measured landings, or the project has only gap
  samples. A root with no runs.db shows the gap's reason verbatim.
- The line under the headline tiles is decision 1's git first-parent cross-check. It reports the newest
  sample's counts, not the window's.

The PRD's "Boundary-test results" section holds the live evidence for each of these behaviours.

#### Payload budgets

Every dashboard API request has a byte budget, so payload growth fails a
check instead of a browser tab. The budgets live in one table,
`dashboard/src/dashboard/payload_budgets.json`. Each entry is one REQUEST
(a path plus its query), and its budget is the last entry of its `history`.

- **The history is append-only.** To raise OR lower a budget, append
  `{budget_bytes, task, reason}`. Never edit, reorder or delete a recorded
  entry: the verify lane compares the table against the merge base and
  refuses that. The table's `_README` states the headroom convention.
- **Exemptions are for templated routes only**, each with a reason. Today
  that is one route, the per-task prose route. Every literal GET route
  under `/api/v2/dashboard/` must carry an entry.

There are two enforcement points:

1. **Pre-merge**: `dashboard/tests/test_payload_budget_sweep.py` serves
   every entry through the real app over a synthetic fleet sized to the live
   census. It fails on an overage, and on a budget that is slack against the
   fleet.
2. **Live**: `scripts/check_dashboard_payload_budgets.sh`, a launcher for
   `dashboard/src/dashboard/payload_check.py`, measures the running
   dashboard. Exit codes: 0 means within budget; 1 means over budget; 2
   means the instrument failed (unreachable, timeout, non-200, a request not
   reached before the run deadline, unreadable table, or the checker itself
   raised). It runs daily as the `dashboard-payload-budgets` recurrence
   chain. The fixture sweep cannot see organic growth from more tasks
   existing; this check is what sees it.

**Reading a failed link.** A link that exits non-zero files a born-at-L2
`milestone_check_failed`. The checker prints one line per request, then each
overage with its largest leaf fields and the task and reason behind the
current budget, worst overage last, then a JSON summary. The detail keeps
only the last 2,000 characters of that output. So what reliably survives is
the summary and usually the worst overage just above it. The summary names
the worst ratio and the over-budget requests, as many as fit its
`dashboard/src/dashboard/payload_check.py::SUMMARY_MAX_CHARS` cap, then
`+N more`. One overage runs to 1,100-1,400 characters, so the per-request
lines and every other overage are usually cut. For the full report, run
`scripts/check_dashboard_payload_budgets.sh` by hand. The remedy is one of:

- shrink the payload; or
- merge a raise appended to that request's history, naming your task and
  why the larger size is right.

Then resolve the escalation. That re-runs the check, and the chain moves on
only when it passes.

**The seed link** is task 10120, filed by task 5835 on 2026-11-14 for a
first run at 18:15 UTC. It could only be filed once the script was on
main, because `deterministic_task_guard` rejects a `before_done.script`
that does not exist yet. The seed is only the first link: every link
carries the recurrence key `dashboard-payload-budgets`, and the `chains`
section of `/api/v2/dashboard/invariants` names the chain's current link
and its state. The hourly re-mint sweep repairs a broken chain, so file a
new seed only for a chain that has ended (its current link `cancelled`).
The link's metadata:

```
task_kind:   deterministic
milestone:   {mode: dated, at: <first run>}
before_done: {kind: predicate, script: scripts/check_dashboard_payload_budgets.sh, timeout_secs: <payload_check.py::PREDICATE_TIMEOUT_SECS>}
recurrence:  {key: dashboard-payload-budgets, interval_secs: 86400}
```

The checker bounds itself. Each request is bounded end to end, connect to
last byte, by `--timeout` (60 s by default). The whole run is bounded by
`--run-deadline`, whose default,
`dashboard/src/dashboard/payload_check.py::RUN_DEADLINE_SECONDS`, is
`PREDICATE_TIMEOUT_SECS` less a margin for start-up and one overage
breakdown. A request not reached before the run deadline is NOT MEASURED,
exit 2. So a stalled dashboard ends in the checker's own exit 2, never a
no-verdict `ScriptTimeout`, however many requests the table holds. Seed the
link with exactly
`dashboard/src/dashboard/payload_check.py::PREDICATE_TIMEOUT_SECS` as
merged: a smaller `timeout_secs` re-opens the no-verdict case. Minting renews
the chain every interval. See
`docs/task-authoring.md` §6 for the predicate contract and §6.1 for
recurring chains.

### Claimant-invariant gauge

`GET http://127.0.0.1:8080/api/v2/dashboard/invariants` returns one record
per root on the dashboard's roster, read directly and read-only from that
root's `tasks.db`. The record shape is
`dashboard/src/dashboard/data/root_invariants.py::RootInvariants.to_wire`,
with `terminal_tier`, `hygiene_tier` and `chains` sections, and the
per-project chip in the **Tasks** tab renders it. The contract is E-1 of
`docs/prds/claimant-invariant-detection.md`.

**Blind is never clean.** A `status: blind` root makes no count claim (its
tier sections are `null`), and its `error` names the cause: `tasks.db` not
found, could not be opened read-only, a scan error, or `scanned 0 rows`. A
curl or HTTP failure means there is no reading at all. Neither is ever a
zero (detection PRD D-2).

**What to act on.** A nonzero `terminal_tier.unledgered_count`, or a blind
root. Ledgered rows are sanctioned C4-E2 exceptions and need nothing;
neither does the hygiene tier. The digest to read, what counts as a
finding, and how to triage and file one are stated once, in
`skills/_shared/reading-the-invariants-gauge.md` — read them there.

To look at the rows behind a finding, run the ζ census from the main
checkout:

```bash
cd /home/leo/src/dark-factory
uv run --project fused-memory python scripts/clear_leaked_claimants.py --project-root <root> --json
```

The default dry run is read-only and never dials MCP. `--apply` clears the
terminal tier's claimants through `set_task_claimant` (`--repair-hygiene`
adds the hygiene tier). Exit 3 means nothing was read. Run the script
directly, never via `python -m`.

The census reports sanctioned C4-E2 exceptions separately: a terminal row
whose `metadata.claimant_exception` names its claimant is tier `ledgered`.
So the census `terminal` tier is the same set as the gauge's unledgered rows.
`--apply` never writes a ledgered row. A row that becomes ledgered between
the census and the write is skipped as `skipped_changed_under_us`.

**The mint-time tripwire.** A `set_task_claimant` write that stamps a
claimant onto a terminal row logs an ERROR whose discriminator is
`claimant_stamped_on_terminal`. Find it in the fused-memory journal with a
bounded window (`--grep` reads every line the unit logged in it, so a wide
window is slow):

```bash
journalctl --user -u fused-memory --since -1h --no-pager -o cat --grep claimant_stamped_on_terminal
```

Exit 1 means no matching line, which is an answer, not a failure. The stamp
is journal-only and retention is short; the gauge and the census stay
authoritative.

**The re-arm trigger.** There is deliberately no unattended alarm. Any
observation, after ζ's repair has cleared the pre-existing residue, of a
nonzero unledgered terminal tier mandates that the observer file ε.2, the
escalation-grade alarm, at observation time. Its shape is pre-chosen in
detection PRD D-7. The recorded downgrade is C4-E7 of
`docs/prds/claimant-invariant-enforcement.md`.

### Useful MCP reads

These are read-only and safe to call at any time from an interactive
session:

| Tool | Use for |
|---|---|
| `mcp__escalation__get_pending_escalations` | List open escalations (filter by `level`) |
| `mcp__escalation__get_escalation` | One full escalation record by id, archive included |
| `mcp__escalation__get_task_escalation_history` | Every escalation ever filed for one task, archive included; its `count: 0` is attributable to the query, and it answers for this server's queue only |
| `mcp__escalation__get_merge_queue` | Live merge-queue snapshot: in-flight/queued items, conflict graph, frozen verify prefix |
| `mcp__escalation__merge_status` | One merge request's state, by `request_id` / `task_id` / `branch` |
| `mcp__escalation__get_merge_halt_status` | Whether the merge queue is currently halted, and by which escalation |
| `mcp__escalation__get_task_runtime_state` | Live per-task phase/loop/attempt projection (what a task is doing *right now*) |
| `mcp__fused-memory__get_tasks` / `get_task` | Full task tree, or one task's full record |
| `mcp__fused-memory__get_statuses` | Compact `{id: status}` map — cheap when you only need status, not full records |
| `mcp__fused-memory__get_status_counts` | Per-status task counts plus total in one request — use for a census instead of paging get_statuses |
| `mcp__fused-memory__find_tasks_by_metadata` | Which tasks carry metadata key K (with value V), every status incl. deferred/cancelled — paged |
| `mcp__fused-memory__get_status` | Backend health, plus `reconciliation_halt` — whether reconciliation is halted, why, since when, and whether the cooldown has expired. Pass no `project_id` for the fleet-wide `halted_projects` list |
| `mcp__fused-memory__get_queue_stats` | Durable-write-queue counts, plus (per-project) `reconciliation_backlog` **and** `reconciliation_halt` — read both together, see below |

An orchestrator-spawned agent's escalation tools are the ones its grant
names: the steward's in
`orchestrator/src/orchestrator/agents/roles.py::STEWARD`, the L1
rotation's in `orchestrator/src/orchestrator/harness.py::_WATCHER_ALLOWED_TOOLS`.

### Is reconciliation halted, or just behind?

A large `reconciliation_backlog` has two causes with **opposite remedies**,
and they look identical from the number alone — that ambiguity cost two days
of mis-triage on 2026-07-20.

- Read `reconciliation_halt.halted` from the **same** `get_queue_stats` /
  `get_status` probe; `halt_reason` and `halted_at` say why and since when.
- **Halted** → `mcp__fused-memory__unhalt_reconciliation(project_id=...)`.
- **Not halted** → it's capacity; the backlog is draining too slowly (task 3049).

`trigger_reconciliation` on a halted project now answers `status='halted'`
(with the reason and remedy) instead of `'requested'` — it used to report
success while the harness skipped every cycle.

This deployment runs `reconciliation.auto_unhalt_after_cooldown: true`
(`fused-memory/config/config.yaml`, where the rationale sits next to the
knob): a halt auto-resumes once its cooldown expires, and the judge re-halts
if the pipeline is still sick. So a halt you find with an already-expired
cooldown is about to clear itself on the next ~5s tick — in that one window a
manual trigger IS consumed, and the tool says so.

### Has the reconciliation judge hit its turn cap?

Any retune of the judge's `max_turns` waits for the first production
`error_max_turns` (esc-4344-6, option C; task 6573). Every `claude_cli` judge
invocation records one row in the `judge_invocations` table of
`data/reconciliation/reconciliation.db`. That path is this deployment's
`reconciliation.data_dir` in `fused-memory/config/config.yaml`; a relative
value is anchored at the checkout by
`fused-memory/src/fused_memory/config/checkout_anchor.py::anchor_at_checkout`.

- **Is the tripwire armed?** Check this first:

      sqlite3 -readonly data/reconciliation/reconciliation.db "SELECT COUNT(*), MAX(completed_at) FROM judge_invocations;"

  Zero rows means no judge invocation has ever been recorded: the judge is
  disabled, its provider is not `claude_cli`, or fused-memory has not
  restarted onto this code. The tripwire is then NOT armed, which is a
  different state from "no hit".
- **Has it fired?** Any row means the trigger has fired:

      sqlite3 -readonly data/reconciliation/reconciliation.db "SELECT ji.completed_at, ji.run_id, r.project_id, ji.schema_salvaged, ji.num_turns, ji.rejected_tool_calls FROM judge_invocations ji LEFT JOIN runs r ON r.id = ji.run_id WHERE ji.ended_error_max_turns = 1 ORDER BY ji.completed_at LIMIT 1;"

  A schema-salvaged run counts too: the turn cap ended it, even though its
  verdict was recovered. The `schema_salvaged` column tells the two apart: 1
  is a run whose verdict was recovered, 0 is a verdict-less one, which also
  shows up as a `JUDGE_INFRA_FAILURE` no-verdict. A NULL `num_turns` means
  the CLI reported no turn count (a timed-out or killed run), not zero turns,
  so leave those rows out of any turn distribution.
- **Rejected tool calls.** The judge registers no tool but `StructuredOutput`,
  so the CLI rejects every other call it makes:

      sqlite3 -readonly data/reconciliation/reconciliation.db "SELECT COUNT(*), SUM(rejected_tool_calls), SUM(rejected_tool_calls IS NULL) FROM judge_invocations;"

  NULL means the transcript was unreadable, not zero.
- **Live signals.** Grep the fused-memory journal with a bounded window:

      journalctl --user -u fused-memory --since -1h --no-pager -o cat --grep 'reconciliation.judge_(turn_cap_hit|invocation_record_failed)'

  The user journal is tens of GB, so widen `--since` with care; the table,
  not the journal, is the durable record. Each WARNING's message reads
  `reconciliation.judge_turn_cap_hit run_id='…' num_turns=… max_turns=… rejected_tool_calls=… schema_salvaged=…`,
  logged on every hit even when the row write fails, or
  `reconciliation.judge_invocation_record_failed run_id='…' ended_error_max_turns=…`,
  logged when a row was lost. So the table is a lower bound, and the log is
  the backstop. String values print quoted, so no value can split into
  further `key=value` fields.
- **Next action on a hit.** Re-run
  `fused-memory/scripts/probe_schema_max_turns.py --shape judge` before
  changing `_JUDGE_CLI_MAX_TURNS`
  (`fused-memory/src/fused_memory/reconciliation/judge.py`).

### Is the curator deduping, or just creating?

The ticket janitor files a dedup-outage escalation when a window shows that
the curator is creating tasks with no curator verdict behind them, so semantic
dedup is off. The escalation is `infra_issue` / `blocking`, from agent role
`fused-memory/ticket-janitor` with task id `task-curator`. Its summary reads
`curator dedup outage signature for project …: F of N tickets created with no
curator verdict (<modes>), C combined`. It means that in the last
`curator.janitor.dedup_outage.window_seconds`, at least `min_samples` tickets
resolved and at least `min_fail_open_share` of them were created with no
curator verdict behind them, as recorded in `tickets.fail_open_mode`. The
detail's `fail_open_modes` lists which: `zero-output-hang`,
`degraded-decision`, `no-curator-decision` or `curator-unavailable`.
`no-curator-decision` is a submission with no title, which the curator cannot
read and so never judges: a share of those means some caller is filing past
dedup, not that the curator is down. Latency is not part of the signature
(task 11620; `plans/curator-dedup-outage-2026-08-15-rca.md` §10).

The janitor records each filing in `tickets.db` (table
`dedup_outage_filings`), so it does not refile a signature it already
reported, across restarts or after the record is closed, benign or not. It
refiles only when the window turns over, when a fail-open mode appears that
the last filing did not name, or when the curator makes a real (model-verdict)
combine and a fresh signature then builds among the tickets resolved after it.
The detail's `evidence_since` says where the filed evidence begins.

- **First look.** The detail's `fail_open_modes` names the failure family, and
  its `top_create_reasons` names the path directly: `create: parse-failed: …`,
  `create: llm-error-escalated` or `create: curator-failed: <ExcType>: …` (a
  zero-output hang),
  `create: curator-unavailable: construction-failed: <ExcType>: <first line>`,
  and so on. A raising LLM call and an open zero-output breaker create
  nothing: their tickets park as `awaiting_curation`, and the janitor's
  curation-backlog escalation reports them
  (`curation_deferral.py::backlog_severity`), not this record.
  Then look for task 4448's
  `curator_consecutive_degraded` escalation from `fused-memory/task-curator`,
  one pending record per project whose `dedupe_count` counts later runs. The
  record shows the first run's cause; each later run's is in the fused-memory
  log at ERROR, as `consecutive-degraded run for project … folded into <id>`.
  If it is absent while this one fires, suspect the `curator-unavailable` path,
  where no curator exists to count its own failures.
- **Corroborate.** First check whether, and when, the curator last really
  called the model, by role (`task_curator`, `task_curator_batch`; the same
  rows appear in the dashboard **Costs** tab):

      sqlite3 -readonly data/reconciliation/curator_events.db "SELECT role, COUNT(*), MAX(completed_at) FROM invocations WHERE completed_at >= strftime('%Y-%m-%dT%H:%M:%S','now','-1 day') GROUP BY role;"

  Then check the signature itself, the last 6h of created tickets by
  fail-open mode (an empty mode is a create a curator verdict stands behind):

      sqlite3 -readonly data/reconciliation/tickets.db "SELECT fail_open_mode, COUNT(*) FROM tickets WHERE status='created' AND resolved_at >= strftime('%Y-%m-%dT%H:%M:%S','now','-6 hours') GROUP BY 1;"

  And the daily mix, created vs combined per day, with mean resolve seconds:

      sqlite3 -readonly data/reconciliation/tickets.db "SELECT substr(resolved_at,1,10) d, SUM(status='created'), SUM(status='combined'), ROUND(AVG((julianday(resolved_at)-julianday(created_at))*86400.0),1) FROM tickets WHERE resolved_at >= date('now','-7 days') AND status IN ('created','combined') GROUP BY d;"

  A missing CLI binary raises before any call is recorded. So no
  `invocations` rows next to a steady ticket rate is itself the signal. The
  ledger is written only while `usage_cap.enabled`; without it the table
  stays empty whatever the curator does, so skip this check. The same table
  also carries `recon_stage_memory_consolidator`,
  `recon_stage_task_knowledge_sync`, `recon_stage_integrity_check`,
  `recon_judge`, `recon_verify` and `link_adjudicator` rows (task 10414). The
  recon roles are written by the server, under the same `usage_cap.enabled`
  caveat; `link_adjudicator` rows come from the operator-run
  `fused-memory/scripts/link_heal.py`, which opens the file itself.
- **It does not fire during an all-accounts-capped period, by design.** Capped
  tickets park as `awaiting_curation` (outside the window), and a later
  verdict's latency includes the parked time. Caps show in `get_curator_state` and on
  the dashboard. A project filing fewer than `min_samples` tickets per window
  is below the detector's floor. Nor is the detector wired while
  `curator.enabled` is false: a disabled curator creates every ticket fast
  with no combine, and its tickets read `create: curator-unavailable: disabled`.

Incident, back-test and residual risks:
[`plans/curator-dedup-outage-2026-08-15-rca.md`](plans/curator-dedup-outage-2026-08-15-rca.md).

### Is a curator guard registry loaded?

The curator's three pre-LLM guards (the cancelled-premise `blocklist`, the
`recon-premise` registry and the `operational-ask` registry) each read a YAML
list named by a `curator.*_path` setting. `get_curator_state`'s `registries`
list gives each one's `state`, with `path`, `entry_count`, `error` and
`failures`:

- `failed` means that guard fails open: its curations look exactly like a
  healthy curator with an empty registry. While an orchestrator is running
  for the project, the curator's startup self-check also files a
  `curator_registry_load_failed` escalation from `fused-memory/task-curator`,
  one pending record per project and registry label that folds across
  restarts
  (`fused-memory/src/fused_memory/middleware/curator_escalator.py::CuratorEscalator.report_registry_load_failed`).
  With no orchestrator running it only logs an ERROR, so a missing
  escalation does not prove the registries loaded.
- A fix to the file at the reported `path` is picked up, with no restart, by
  the first curation at least `curator.registry_load_retry_seconds`
  (default 300) after the failed attempt. A change to the configured path
  itself needs a fused-memory restart.
- `loaded` with `entry_count: 0` is a registry that loaded empty, not a
  failure. `unconfigured` means its path is unset, which disables that
  guard on purpose. `not_loaded` means it has not been used yet.

The load contract lives in
`fused-memory/src/fused_memory/middleware/curator_registry.py::CuratorRegistry`.

### Which resolutions are absorbing refiles?

A resolved or dismissed escalation gains one `refiles_suppressed` each time its
resolution suppresses an identical refile. What the counter means, and why it
never escalates, is in
`escalation/src/escalation/queue.py::EscalationQueue.note_suppressed_refile`.
Two producers bump it, both on the per-project orchestrator queue
`<project_root>/data/escalations`, not the reconciliation queue:

- `orchestrator/src/orchestrator/merge_lane/landing_evidence.py::file_unattributed_landing_escalation`:
  `provenance_unattributed`, keyed on `citation_sha`.
- `fused-memory/src/fused_memory/reconciliation/harness.py::ReconciliationHarness._file_finding_task_escalation`:
  `recon_task_finding`, with no `citation_sha`.

List them from the repo root. The command is read-only; add `--json` for
machine output:

    uv run --directory escalation python -m escalation.refile_absorption --queue-dir <project_root>/data/escalations

Each project has its own queue, so for the fleet:

    for q in /home/leo/src/*/data/escalations; do echo "== $q"; uv run --directory escalation python -m escalation.refile_absorption --queue-dir "$q"; done

- **Reading it.** Rows come largest count first. The last line,
  `total_absorbed=… records=… scanned=… skipped_vanished=… skipped_unreadable=… skipped_unparsable=…`,
  always prints. A non-zero `skipped_*` is records the scan lost, not noise;
  stderr names each unreadable or unparsable file. Open a row with
  `mcp__escalation__get_escalation(<id>)` for the full record. Exit 2 means
  `--queue-dir` is not a directory.
- **Limits.** The counter is a lifetime total per record, not windowed. It is
  deliberately unthresholded, so nothing pages on it and this query is how you
  hear about it. A record whose dated archive subdir has been pruned
  (`escalation/src/escalation/archive.py::prune_archive`) is gone, so the
  listing covers only what the archive still holds.

---

## 5. Unblocking work

### `/unblock` flow

`/unblock <task-id>` is the standard interactive path for a stuck task
(blocked on review issues, a merge failure, or an open escalation):

1. Gathers context in parallel — the task's worktree artifacts
   (`.task/plan.json`, `iterations.jsonl`, review verdicts), any open
   escalation record, the task record itself, and the worktree's git state
   (diff, rebase state).
2. Runs parallel investigation sub-agents per distinct issue found,
   classifying each as a real blocker or safely deferrable, consulting
   memory for prior similar issues.
3. **Presents findings to you and waits** — this is the human decision
   point; a stop instruction from you at this point hard-aborts the flow.
4. Once you've approved a direction: for a blocked task, it releases the
   workflow, rebases, runs the full verify loop, submits through the merge
   queue with `verified_green=True`, polls to a terminal outcome, then
   marks the task `done` with provenance and cleans up. For an escalated
   task, it resolves the escalation with `action='resume'` (the fix
   addresses the concern) or `action='restart'` (a redesign is needed), or
   does a manual fix-and-merge.
5. Ends with a mandatory `/reflect` — decisions and discoveries from the
   unblock session get written to memory before the session closes.

### A task waiting on a peer's park (`park_refused`, task 6328)

Only the scored scan's top candidate earns skips and fairness parks. A task
below it that is refused its locks by a same-tier (or lower-tier) park earns
nothing and waits as long as that park's owner does, which can be days when
the owner itself waits on a holder. The scheduler reports that wait as
`park_refused`: a dispatch candidate refused by parks alone, none of which
outranks it. The first event comes once the refusal has lasted
`park_refused_emit_interval_secs` (default 1800 s, green tier, hot-reloadable),
then at most once per interval. A dispatch, a refusal by anything else, or the
task leaving the dispatch candidates ends the episode.

Read it with
`mcp__fused-memory__get_scheduler_events(project_root=..., event_types=['park_refused'])`.
The payload is `{task_id, priority, episode_secs, blockers, park_owners}`:

- `blockers` — `[{module, owner, kind: 'parked'}]`, every park that refused
  the acquire;
- `park_owners` — one entry per blocking owner: `owner`, its park priority
  (`source` plus `tier`, or `pin_order`), `park_age_secs`, and `waiting_on`,
  the owner's own blockers (`null` when the owner is not in the tick's task
  list).

The lever is to pin the waiting task B:

1. `set_task_priority_override(project_root, task_id=<B>, pinned=True, ttl_secs=<a few hours>)`.
2. If other pins exist, `reorder_pin_queue` with B first. Only the first
   `pin_reservation_max_active` (default 1) eligible lock-blocked pins
   reserve; `get_pin_queue` shows the order.
3. On the next tick B's pin reservation shadows the peer's park on the shared
   keys and B dispatches.

What the lever leaves alone: the peer's park comes back the moment B
dispatches, its park on keys B does not need is never touched, and a held lock
is never taken. So pinning does not help while any blocker reads
`kind: 'held'`: B then waits on that holder, and `park_refused` stops naming
it. Clear the pin afterwards with
`clear_task_priority_override(project_root, task_id=<B>, field='pinned')` if
you set no ttl.

The heavier alternative is to defer the park owner. Since task 6518 a deferred
owner drops its whole footprint, including keys B never needed.

The automatic backstop is the starvation watchdog's `lock_refused` gate (knobs
`starvation_watchdog.skip_threshold` and `starvation_watchdog.idle_only_secs`;
`dark-factory-orchestrator.yaml` overrides them). It auto-pins the starving
task, but only while an auto-pin slot (`starvation_watchdog.auto_pin_max_concurrent`)
is free.

While the `fairness.skip_threshold` TRIAL block in
`dark-factory-orchestrator.yaml` is in force (review: gate task 10128),
skip-earned fairness parks are effectively off, but `reserve_now` still
installs tier-ranked parks, and those can produce this event.

### Merging: the submit → poll protocol

**Never** `git merge --no-ff` directly into a project's main while its
orchestrator might be running — you'll race the orchestrator's own merge
worker for the same ref. Always go through `/merge-queue`:

1. Rebase your branch on main and run verification (test/lint/typecheck)
   first — this reduces conflict odds and lets you honestly pass
   `verified_green=True`.
2. Confirm the escalation MCP is reachable with any lightweight read (e.g.
   `get_pending_escalations`). If it errors or times out, the orchestrator
   isn't running — fall back to a direct merge (step 4 below) as the
   **only** sanctioned exception to "always use the queue."
3. Submit:
   ```
   mcp__escalation__merge_request(
     task_id="<id>", branch="<id>", worktree="<worktree path>",
     wait_secs=100, verified_green=True
   )
   ```
   `wait_secs=100` is always passed explicitly — it's the server's maximum
   bounded wait, so a fast or idle-queue merge often resolves terminally in
   this same call. The result is one of two kinds:

   <!-- merge-state-vocab:begin partition=SUBMIT_TERMINAL
        Mirrors shared/src/shared/merge_state.py::SUBMIT_TERMINAL. Pinned by
        scripts/tests/test_merge_state_vocabulary_consistency.py. -->
   - A **terminal** result (`done`, `already_merged`, `done_wip_recovery`,
     `conflict`, `blocked`, `unknown_branch`, `unmerged_state`,
     `stash_failed`, `wip_halted`, `wip_recovery_no_advance`, `error`,
     `superseded`) needs no further polling (except `superseded` — see below).
   <!-- merge-state-vocab:end -->
     The worker-internal outcomes among them are rare; handle all of them
     but `done_wip_recovery` (which landed — treat it as `done`) as
     `blocked`, per `/merge-queue` step 3.
   <!-- merge-state-vocab:begin partition=SUBMIT_NON_TERMINAL
        Mirrors shared/src/shared/merge_state.py::SUBMIT_NON_TERMINAL. Pinned by
        scripts/tests/test_merge_state_vocabulary_consistency.py. -->
   - A **non-terminal** result (`queued`, `attached`) means the request was
     accepted as durable intent; poll for it.
   <!-- merge-state-vocab:end -->
4. Poll `merge_status(request_id)` on a 15s→60s backoff (or the server's
   `eta_seconds` if given) until terminal. `state: "superseded"` means your
   request was absorbed into an in-flight coalesced train — poll
   `superseded_by` instead of falling back to a direct merge, which would
   race the train.
5. **Direct-merge fallback** is only for the escalation MCP being
   genuinely unreachable (orchestrator not running) — never as a shortcut
   when the queue is merely slow.

### Landing a file change from another project's script

A target project's own script, such as a cadence job, lands a file change on
its main through its own merge queue with `scripts/merge_queue_landing_cli.py`.
The script runs under this checkout's venv:

```
uv run --no-sync --project /home/leo/src/dark-factory/shared python \
  /home/leo/src/dark-factory/scripts/merge_queue_landing_cli.py <op> ...
```

Both operations take `--repo <target checkout>`, `--port <its escalation MCP
port>`, `--label <label>` and `--main-branch` (default `main`).

- **`submit`** `--base <sha> --message <msg> --file PATH CONTENT_FILE`
  (`--file` repeats) commits every pair as one commit on
  `task/deploy-<label>-<UTC stamp>`, in a worktree outside the checkout. It
  submits that branch to the normal lane, unverified, with `wait_secs=0`, and
  returns at once. The request is left in flight with its deploy kept; the
  command never waits for it and never cancels it. Before it submits, it
  tears down every earlier deploy of the label that can no longer land, and
  does not report them, so call `status` first to collect their results.
  The outcomes:
  - `submitted`, with `request_id`, `branch`, `tip_sha` and `state`. When the
    submit's reply was lost, `request_id` is null and `state` is `unknown`.
  - `landed`, with `landed_as`, when the queue settled the request within the
    call.
  - `refused`, with a `failure` tag. The tags are `invalid_change` (an
    unreadable content file among them), `checkout_dirty`, `submit_rejected`
    (with the queue's `reason`), and `deploy_in_flight`. `deploy_in_flight`
    means an earlier deploy of the label may still land: `in_flight` lists
    those deploys' statuses, and no second request is submitted. The other
    tags are `scripts/_merge_queue_landing.py::LandingFailure`'s.
- **`status`** answers `{"deploys": [...]}`, one entry per deploy of the
  label, each with `branch`, `tip_sha`, `outcome`, `state`, `request_id`,
  `landed_as` and `reason`. The outcomes:
  - `landed`: main carries the deploy. `landed_as` is read from git: the
    merge that brought it in, the fast-forwarded tip, or a rebased copy.
  - `in_flight`: the queue reports the request live, or the poll was dropped.
    The deploy is kept.
  - `not_landed`: the request settled without landing. It carries the
    queue's `state` and `reason`.

  `status` tears down only deploys that can no longer land.

Stdout carries exactly one JSON object; stderr carries the operator
narration. Exit 0 means the operation answered. Exit 1 means it was refused,
and the object is `{"outcome": "refused", "failure", "state", "reason",
"detail"}`. Exit 2 is a usage error. Exit 3 means the command crashed: the
object is `{"outcome": "crashed", "error"}`, and the traceback is on stderr.
A run that prints no object never reached an answer, whatever its exit
status, so read stdout before branching on the code. Branch on `outcome` and
`failure`; `detail` is for the operator.

The cadence pattern is to call `status` first. While any deploy of the label
is `in_flight`, skip the run; a `submit` would be refused as
`deploy_in_flight` anyway. A `landed` or `not_landed` entry is an earlier
run's result to report.

This repo's own scripts keep the waiting form,
`scripts/_merge_queue_landing.py::land_files`. It polls the request until it
settles and cancels it at its ceiling (see "Deploying a knob flip" below).

### Deep merge-ahead chains (`merge_deep.chain_cap`)

Ordinarily one merge verify covers one item. When the queue holds **two or
more** mergeable items and `merge_deep.chain_cap > 0`, the second verify
slot instead builds a **chain**: it claims one pooled `_spec-N` lane, merges
the queued items onto the head in submission order inside that single lane
(truncating at the first textual conflict), verifies only the resulting
**tip**, and on a pass CAS-lands the whole verified prefix in submission
order. One passing verify can therefore land k items — and it is not a
statistical bet, because the suite that passed ran on the exact cumulative
tree being landed.

**The knob.** `merge_deep.chain_cap` is the **kill switch** and nothing
more: `0` is off, and any positive value is on. It no longer bounds how deep
a chain goes. The stock default is `0`. At `0` the gate can never open, so
no chain code executes on any dispatch path and merging is byte-identical to
pre-feature behaviour.
Every `merge_deep` leaf, `depth_table` included, is green-tier
hot-reloadable (see [§6](#6-config-reload-vs-restart)), so enabling,
retuning and killing the feature are each one `reload_config` away — no
restart, no drained queue.

**Depth comes from the pass estimate, not a cap.** Cap staging is retired:
task 3191 (promote the cap to 32) is cancelled, and task 3190 was superseded
on 2026-11-17. Each round's depth is read off `merge_deep.depth_table`
(shipped: one row per depth from 12, at an estimate of 0.992, down to 3, at 0.75; below the
last row, one item; the rows and their derivation are in `plans/merge-lane-policy-prd.md` D7)
against the rolling per-item pass estimate over the last 30 tip verdicts of
the rounds the policy sized, and is never more than the queue holds. The
window lives in memory and is seeded at worker start from the newest
`merge_verify` rows.
To learn whether chains are live on a unit, read that project's
`dark-factory-orchestrator.yaml`.

**Failure policy: each member verifies alone.** A tip failure says nothing
about *which* item broke, so the failed tip lands nothing, its owner is
requeued, and the owner and every link are marked. A marked task is neither
chained nor offered as a link: its next verify covers its own tree alone. A
passer lands and the bad item is blocked with its findings. The mark lasts
until the task's request leaves the lane (landed, blocked or dropped), so a
verify the cascade cancels or voids does not clear it. Requests that are not
marked keep chaining at the table's depth. A chain verify that RAISES is not
a verdict: it marks its owner the same way (task 3185). Each `merge_verify`
row's `chain_depth_reason` records the basis, the estimate, the table row
and the queue depth; it is null when the policy did not size the round (a
marked task, a dispatch that may not chain, the kill switch), and such a
round does not feed the pass estimate.

**What you do with it.** To stop chains on a live unit, set `chain_cap: 0`
and `reload_config`; that is the whole intervention, and it takes effect on
the next dispatch round. To judge whether to deepen or shallow the table,
read the `--chains` report (see
[§"Reading the merge-lane throughput baseline"](#reading-the-merge-lane-throughput-baseline)).
The authoritative contracts are `plans/merge-lane-policy-prd.md` D6/D7 for
depth and the failure policy, and `plans/deep-merge-ahead-prd.md` for the dispatch and
landing invariants, truncate-at-conflict semantics and the stale-CAS abort;
this section is the operator's summary of them, not a second copy.

**Deploying a knob flip.** `scripts/merge-deep-set-cap.sh`, like its sibling
`scripts/merge-pytest-n-ab-switch.sh`, lands its yaml edit through the
**target project's own merge queue** (`scripts/_merge_queue_landing.py`) and
hot-reloads only once that landing is confirmed on main. It never commits to
the target's main directly. Such a commit is drift that queue never verified,
so every merge in flight there re-verifies in full
(`orchestrator/src/orchestrator/merge_lane/gates.py::_disjoint_skip_blockers`).
The landing pays one full merge verify of its own, so it can take hours.
`MERGE_QUEUE_LANDING_TIMEOUT_SECS` (default 10800) bounds the wait. A
request still in flight at that ceiling, or when the script is stopped, is
cancelled. Every outcome short of a confirmed landing exits non-zero, naming
the request's merge state.

Set a calling deploy task's `before_done.timeout_secs` to at least the
ceiling plus 300 s, not merely above it. The ceiling is checked only between
polls, so a queue call in flight when it passes runs to its own reply
timeout (130 s for the submit, 30 s for a poll), and the cancel after it can
take 30 s more. The landing step can therefore end about 190 s past the
ceiling (`scripts/_merge_queue_landing.py::land_file`), and the reload comes
after a landing. A `before_done` timeout SIGKILLs the process group, so too
tight a margin kills the script mid-cancel and leaves a live request that
nothing reports.

### `resolve_issue` actions

Resolving an L2 escalation takes an `action`, which maps to a specific
task-status effect:

| Action | Task effect | Use when |
|---|---|---|
| `resume` | → `pending` (resumes in place) | Your fix addresses the concern; let the task continue from here |
| `restart` | → `pending` (restart from scratch) | The approach needs a redesign, not a patch |
| `park` | → `blocked`; the L2 stays **open** | You need to leave it blocked but haven't resolved the underlying issue yet. Refused on an `info` record (code `park_on_info`, nothing changed), because an info record never pins its task |
| `abandon` | → `cancelled` | The task should not be pursued |
| `close_only` | no task effect | The escalation itself is stale/moot but the task's own status is already correct — closes the escalation record without touching the task |

Always read the returned `resolution_action` back to confirm it matches
what you intended — the parameter ordering matters (`action` before a long
free-text `resolution`) and a mis-ordered call can silently record the
wrong action.

### Info notes, deliberate holds, and the info-L0 router

An `info` record is a note with a consumer, never a hold: only a non-info
record can keep a task from merging. The design home is
[plans/info-l0-disposition-router-prd.md](plans/info-l0-disposition-router-prd.md).

- **Holds are explicit.** To hold a task deliberately, `park` a non-info
  record (the L2 stays open and the row stays `blocked`), or leave an open
  non-info record on the task. An info record at any level never gates a
  merge (`orchestrator/src/orchestrator/workflow.py::_is_gating_escalation`,
  via `escalation/src/escalation/pins.py::needs_human`), never vetoes
  recovery, never pins, and cannot be parked. For a task whose only records
  are info, defer the task instead. A green, reviewed branch whose only open
  records are info merges. A `blocked` row whose reason reads 'Gated by open
  L2 <ids>; no steward applicable' was held by a non-info record that no
  steward acted on; 'Steward re-escalated to human' appears only when a
  steward actually filed the hand-off.
- **Who consumes an info note.** In order: the reviewer (its verdict's
  `note_dispositions`), then a steward already running for the task, then
  the router at the workflow's exit. A requeued exit leaves the note pending
  for the next incarnation. The orphan reaper and the startup amnesty route
  whatever is left. The chain is described in ARCHITECTURE.md §3.6 and §6,
  and the decision table lives in
  `escalation/src/escalation/disposition.py::route_info_l0`.
- **Reading a routed note.** A dispositioned note is closed under one of
  four `resolution_class` values:

  | `resolution_class` | What happened | Task exists? |
  |---|---|---|
  | `addressed` | The reviewer verified it fixed on this branch; resolved_by `reviewer-comprehensive/workflow` | No |
  | `observation-consumed` | A pure observation: the reviewer said `no_action`, or the author's `suggested_action` opened with a no-action declaration | No |
  | `converted` | The curator created or combined a follow-up task. The resolution text carries `converted:<task id>` and the curator ticket; the submit carried `metadata.escalation_id=<source id>`, so `find_tasks_by_metadata` finds a task it created | Yes |
  | `status-info` | A mechanical harness notice (filer listed in `escalation/src/escalation/classify.py::INFO_L0_MECHANICAL_ROLES`) or a done-step-commit orphan. It is listed in its class's aggregate L1: sentinel task id `__info_l0_status_info_<class>__`, agent_role `harness-info-l0-router`, suggested_action `acknowledge_status_info`, one per class per sweep, amended rather than re-filed while open | No |

  A pending info note stamped `triaged_by='info-l0-router'`, whose triage
  note starts 'info-l0-router hold: ', is waiting on a curator ticket. The
  orphan reaper owns it and finishes it within
  `info_l0_router_ticket_timeout_secs`, so leave it alone.
- **The `convert_to_task` fallback L1.** A note the router could not convert
  is dismissed and promoted to one L1 under agent_role
  `harness-info-l0-router` with suggested_action `convert_to_task`. Its
  summary reads 'Info note not converted to a task (<reason>): …' and its
  `detail` starts with the author's original text. The reason is one of
  `escalation/src/escalation/disposition.py::PromoteReason`:
  `ticket_refused`, `ticket_failed`, `ticket_timeout`, `conversion_cap`,
  `router_error`, `no_convertible_content`. It is never
  `manual_intervention`. The instruction to file the task with
  `metadata.escalation_id=<source id>` or close the L1 with a rationale
  lives in the L1's own `detail`
  (`orchestrator/src/orchestrator/escalation_router.py::_fallback_detail`);
  `skills/escalation-watcher-auto/SKILL.md` has no rung for
  `convert_to_task` or `acknowledge_status_info`. The consumer of both L1
  kinds is owned by task 3726 (router PRD D5). Overflow past the per-sweep
  conversion cap is listed in one aggregate under
  `__info_l0_conversion_overflow__`.
- **The auto-watcher's info-only-cluster rung.** `promote_to_l2` with
  `severity` omitted over an all-info cluster returns
  `{'status': 'refused', 'code': 'info_only_cluster', 'members': […], 'unusable': […], 'derived_severity': 'info'}`.
  Nothing is minted and nothing is folded into a pending L2. The watcher
  closes `members` at L1 with a digest line, or re-issues with an explicit
  blocking severity when it judges the cluster collectively blocking; it
  never re-issues with `severity='info'`. The recipe is
  `skills/escalation-watcher-auto/SKILL.md`, section "Info-only cluster". So
  the L2 queue the standing `/escalation-watcher` drains holds no
  inherited-info records.
- **Telemetry and knobs.** Every disposition is one `info_l0_dispositioned`
  event, whose payload fields are defined by
  `orchestrator/src/orchestrator/escalation_router.py::_emit`, and the
  dashboard's Analytics tab counts the four classes
  above under `dispositioned`. The four `info_l0_*` config keys
  (`info_l0_router_enabled`, `info_l0_router_ticket_timeout_secs`,
  `info_l0_router_max_conversions_per_sweep`, `info_l0_note_detail_chars`)
  are green-tier hot-reloadable; `info_l0_router_enabled` is the kill switch.
  Their defaults live in
  `orchestrator/src/orchestrator/config.py::OrchestratorConfig`.

### Merge-halt semantics (`wip_conflict` / `unmerged_state` / `stash_failed`)

These three escalation categories mean the **entire merge queue is halted**
— no other task can merge until the one escalation that owns the halt is
resolved. The orchestrator tracks exactly one "halt owner" escalation
internally; resolving any *other* escalation, even another `wip_conflict`,
does **not** release the halt.

- `wip_conflict` — the merge queue tripped over uncommitted work sitting in
  the project's main checkout (`project_root`). A recovery branch
  preserving that WIP is named in the escalation detail.
- `unmerged_state` — `project_root` already had unresolved merge markers
  (`UU`/`AA`/`DD`) *before* the merge queue tried to advance — pre-existing
  corruption, not caused by the attempted merge. Needs `git mergetool`,
  manual resolution, or `git reset`, depending on intent.
- `stash_failed` — the merge queue could not park `project_root`'s dirty
  tracked WIP before advancing (task 2758). Like the other two this is a
  shared main-checkout-hygiene fault rather than a fault of the merging task,
  so the queue halts once instead of failing task after task. Inspect the main
  checkout's uncommitted work and commit it — or get its owner to. **Do not
  reach for `git stash`**: it is forbidden in *any* dark-factory checkout,
  `project_root` or task worktree, for the reasons stated canonically in
  CLAUDE.md § "Working in the main checkout" (incident 13674d3c68). Park WIP as
  commits on a branch instead.

Resolve the halt-owner escalation specifically (check `get_merge_halt_status`
if unsure which one owns it) — `resolve_issue` on it un-halts the whole
queue. If the log shows the halt cleared but the escalation record still
shows `pending`, that's a genuine bug, not something to dismiss.

**Across a restart.** A pending halt-owner record survives an orchestrator
restart, but its halt is re-asserted only while `project_root` still has
tracked uncommitted WIP or unmerged (`UU`/`AA`/`DD`) entries, or while that
predicate cannot be measured
(`orchestrator/src/orchestrator/merge_halt_rehydration.py::rehydrate_merge_halt`,
task 3876). A record measured clean does **not** halt the queue: the journal
carries a WARNING beginning `Merge halt NOT rehydrated`, and the record is
stamped `halt_released_at` / `halt_release_note`, so it never re-owns a halt at
any later restart. A conflict confined to a task worktree does not by itself
re-halt the queue; such a record re-owns the halt only if `project_root` is
itself dirty, unmerged or unmeasurable at the restart. A released record still
needs its human disposition (for example, a WIP recovery branch to reapply),
but it no longer appears as `owner_esc_id` in `get_merge_halt_status`.

#### `park_lock_contended` — a blocked merge, **not** a halt

Contrast the two categories above, and `stash_failed` (which *does* halt:
`project_root` carries dirty tracked files that could not be parked — a
shared hygiene fault that recurs identically for every subsequent task).
`park_lock_contended` is the opposite and **never halts the queue**: a
foreign git process held `project_root`'s `.git/index.lock` — dominantly a
`git commit --only` holding it across its pre-commit hook (see CLAUDE.md
§"Working in the main checkout"). `advance_main` stands off for up to
`git.merge_park_lock_grace_seconds` (default 300s) and, if the lock is
still held, gives up having modified **nothing** — no ref move, no tree
write, no park, and the foreign lock left strictly alone.

That one merge is reported as a per-task **blocked** merge whose reason
names the lock path, how long it had been held, and how long we waited.
This is the ordinary, self-clearing shape — note that it ends there, with
**no** recovery sentence:

> `advance_main deferred: a foreign git process held /…/.git/index.lock
> for 301s (waited 300s). The merge did NOT land and NOTHING in
> project_root was modified. … transient and will be retried on
> re-dispatch.`

If the foreign lock appeared *mid-park* — after the pre-snapshot gate
probed it clear — `advance_main` already knew which uncommitted tracked
files it was about to park, and the reason names them so you can see
whether real WIP is implicated:

> `… Uncommitted tracked WIP in project_root at the moment of contention:
> CLAUDE.md, docs/task-authoring.md.`

That clause is absent on the ordinary gate path, where the dirty snapshot
has not been taken yet and no WIP is known to be at risk.

A normal `git commit --only` whose pre-commit hook outlives the 300s
grace produces exactly that: a blocked merge, **no** destructive advice,
and **nothing for you to do** — it is retried on re-dispatch.

The reason's last sentence comes from a holder check on the lock
(`orchestrator/src/orchestrator/index_lock_liveness.py::diagnose_index_lock`),
which has three outcomes:

- **A live git process may hold it.** The merge worker looks for
  processes named `git` whose cwd is in `project_root`'s own work tree
  (nested worktrees excluded) **and** which started before the lock was
  last written, and the reason names each one by pid and command:

  > … A live git process that started before the lock was written is
  > running in project_root's work tree and may hold it: pid 728900
  > (`git commit --only plans/x.md -m …`). A long pre-commit hook is
  > normal, so do NOT remove the lock: wait for that process to exit,
  > then re-submit the merge.

  When it names several processes it says "wait for those processes to
  exit".

  A `git` that started *after* the lock was written cannot have created
  it and is ignored. The common case is the merge worker's own read-only
  `git cherry` / `git log` children, which sit in `project_root` much of
  the time; they never mask a crashed leftover.

  A listed process wins **whatever the lock's age**: it may hold the
  lock, so wait and re-submit; never `rm -f` it. A reify pre-commit runs
  `verify.sh` for 10-60+ minutes, so a lock an hour old with a live
  holder is a healthy commit, not a crash (task 5229).
- **A complete scan found no live git process, and the lock was already
  older than the staleness floor when the merge worker first observed
  it.** This is the only case that gets the `rm -f` sentence:

  > `… The lock was ALREADY 3600s old when the merge worker FIRST
  > observed it, past the 300s staleness floor, and a complete /proc scan
  > found no git process in project_root's work tree, so it is likely a
  > crashed-git leftover: confirm no git process is running in
  > project_root, then clear it with rm -f /…/.git/index.lock and
  > re-submit the merge.`
- **Anything else** gets no recovery sentence: a young lock, or a scan
  that could not place a `git` that started before the lock was written
  (another user's, say, whose cwd it may not read). Unknown is never read
  as "nobody holds it". A `git` it cannot place that started *after* the
  lock cannot have written it, so it does not block the proof.

The age that counts is the one at the merge worker's **first
observation**, not the age in the line above. That post-wait age
necessarily exceeds the grace whenever we waited the grace out (it is the
initial age *plus* the wait), so the 301s example above is a perfectly
live commit. The floor is `max(git.merge_park_lock_grace_seconds, 300s)`,
**not** the configured grace alone. Tuning the grace *down* (including to
`0`, the probe-only fail-fast off-switch) shortens how long the worker
**waits**; it must never widen what counts as a crashed leftover. Tuning
the grace *up* does raise the bar. And the floor is only the second
condition: age alone never earns `rm -f`.

Do not check for a holder with `lsof` or `fuser` on the lock. git closes
the lockfile's descriptor before it runs hooks, so for the whole of a
pre-commit hook **no process has `index.lock` open**, and those tools
report nobody for a perfectly live commit. Look for the `git` process
itself: the pid the reason names, or any `git` whose cwd is
`project_root`. A candidate must also have started before the lock's
mtime: compare `ps -o lstart= -p <pid>` with `stat -c %y <lock>`. Removing a live commit's index lock corrupts that
in-flight commit, which is also why `advance_main` never removes the lock
itself.

A proven crashed leftover **skips the wait entirely**: it is reported
immediately, with the same `rm -f` sentence, and its reason reads
`waited 0s`, which is correct, not a mis-report. That reason is rendered
from the same scan that skipped the wait, so a `git` that appears a moment
later cannot turn it into "wait for that process". After a full wait, the
reason instead names whoever held the lock at the deadline. Waiting cannot clear a
lock nobody holds, and the merge worker is serialized, so burning the
full grace on every queued task until you clear the file would just be a
slow-motion version of the stall this whole mechanism removes. A lock
with a live holder, or one the scan cannot prove unowned, always gets the
full wait, however old it is.

One window the gate cannot cover: it is a *probe*, so a foreign process
can still grab the index between it and the post-advance
`read-tree -u --reset HEAD` that syncs `project_root` to the new HEAD. By
then main has already landed, so this is **not** reported as
`park_lock_contended`; instead the sync stands off for the same grace and
**retries in place**. If both attempts fail you get a
`read-tree failed after advancing main — working tree is stale` ERROR in
the log with the merge still reported as `advanced` — at which point
`project_root`'s tree is genuinely out of sync with `main` and a manual
`git -C <project_root> read-tree -u --reset HEAD` (after confirming no
git process is running there) is the fix. Left alone, the next advance
reads the whole old-main→new-main delta as dirty WIP.

The stand-off budget is **green tier** — retune it live with
`mcp__escalation__reload_config`, no restart (the value is re-read per
advance).

### Abandoned merge-deferred members (task 4737)

A task parks at `merge-deferred` to wait for a train. Train state lives only
in the merge worker's memory, so a restart, or a train derail that raced the
member's own park write, can leave members parked with nothing that will ever
move them again. The generic stranded reconcile still never touches
`merge-deferred`. This sweep owns that status instead. It runs as the last
step of every stranded-reconcile pass (`stranded_reconcile_interval_secs`,
default 900s). It has no config knob of its own.

**What counts as abandoned.** A `merge-deferred` member with **none** of
these owners:

- a train the merge worker still holds lists it;
- a live `merge_request` or workflow submit under the member's own task id
  holds it, from the submit until the request resolves (task 7022);
- a live workflow holds it;
- a live claimant holds it (`claimant_run_id` with a heartbeat inside
  `claimant_liveness_ttl_secs`);
- an open escalation pins it;
- a peer of its declared train (`metadata.train`) is still active in any
  other non-terminal status (`pending`, `in-progress`, `blocked`,
  `infra-hold`, …), or is itself held.

A member must be abandoned on **two consecutive passes** before anything
happens. A failed task listing resets that count.

**What recovery does.** It runs through the merge lane's own re-drive, so the
outcomes match a train derail:

- **Branch already on main, landing attributable** → `done`, provenance kind
  `found_on_main`.
- **Branch already on main, landing not attributable** (no commit cites the
  task) → a `provenance_unattributed` escalation, and the member is
  re-pended rather than credited with a landing nobody can attribute.
- **Branch already on main, but a `metadata.delivered_checks` capability
  check withholds the done-write** → the member is reverted to `pending` and
  re-dispatched normally.
- **Branch not on main** → un-stacked off any unlanded train base (from the
  durable stack-base ledger refs) and re-pended.
- **Declared train** → re-driven through its **tip** (the last member by
  train order), **not** un-stacked, because only the tip's branch carries
  every member's commits. If the tip is not on main it is re-pended and the
  other members stay parked: when the re-dispatched tip parks again, it finds
  every member `merge-deferred` and enqueues the train's group merge itself.
  If the tip is already on main, the train landed, so the other members are
  re-driven in the same pass, each settled from git by the outcomes above.

**The escalation.** Each target the sweep acted on gets one
`merge_deferred_abandoned` record from `harness-merge-deferred-recovery`
(on the tip, for a declared train), deduped only against an open record of
the same category **and** severity, so an open receipt never hides a later
failure:

- an `info` L0 (`close_only`) when every member was recovered. It is a
  receipt: it never pins, and at L0 it is invisible to the open-L1 checks a
  workflow treats as a human hand-off, so the re-dispatched member runs
  normally.
- a `blocking` L1 (`investigate_stranded_merge_deferred`) when any member was
  not: a re-drive error, stale done-evidence, or a memoized provenance
  conflict. That record pins the member, so the sweep leaves it alone until
  you resolve it. Inspect the branch against main, settle the member's status
  by hand, then close the escalation.

**Holding a member during a hand-carry.** `merge-deferred` is no longer a
hold the sweep ignores, and Table A still refuses `merge-deferred → deferred`.
To keep the sweep off a member you are carrying by hand, do one of these:

- set a live claimant with `set_task_claimant` and keep its heartbeat fresh;
- keep a non-`info` escalation at L1 or above open on it. An `info` record
  never pins, and neither does an L0 whose filing incarnation is dead.

A carrier walked to `merge-deferred` and submitted with `merge_request` is
held for as long as its request is live. The two-pass count starts only once
the request resolves without landing (blocked, cancelled, or superseded into
a train that derailed). Re-read the task after any non-landed outcome.

### Bringing up or checking a verify host (roster file, task 11733)

The roster file, the contract and both scripts are described in SETUP.md §12;
this is the order to run them in. `<host>` is the host's name in the roster.

1. **Write its roster entry** in `~/.config/orchestrator/verify-hosts.yaml`
   (or the file `ORCH_VERIFY_HOSTS_FILE` names), shaped like
   `config/verify-hosts.example.yaml`. Add the ssh alias first: the scripts
   reach the host only through it. A project's hosts have one home, so before
   the entry names a project under `projects:`, remove that project's inline
   `verify_runners` block and any `ORCH_VERIFY_RUNNERS` entry. In the other
   order every load of its config fails and names both: its orchestrator's
   start, restart and reload, and the pre-commit hook in each of its
   checkouts. Removing the inline list first costs at most a restart that
   verifies locally.
2. **Provision:** `scripts/deploy/provision_verify_host.sh <host>`. Run it
   with `--dry-run` first to see each step and the parameters it resolved
   without touching the host. A full run ends with the checker and returns
   its exit code.
3. **Check:** `scripts/deploy/check_verify_host.py <host>` on its own, at any
   later time; `--json` for a record.
4. **Restart the project's orchestrator.** The roster entry is its runner
   list, and the roster is restart-tier.
5. **Preflight** with `orchestrator verify-host-preflight --runner <host>`
   once task β has landed: it runs the project's full gate on the host
   through the production dispatch path.
6. **After a `host_config` edit**, run
   `provision_verify_host.sh <host> --sync-config`, which installs only the
   re-rendered per-host YAML files. Never edit them on the host: the next
   sync overwrites the edit, and the checker fails it until then.

**Reading a row.** `observed` says what was found and `needed` what the
contract wants. A `fail` makes the check exit 1. Most are fixed by
re-running the provisioning script, whose steps are idempotent and named
after the rows. Three rows have no step that can fix them, so fix those on
the host by hand: `kernel` (Landlock off in the host's kernel), `disk` (too
little free space) and `no_credentials` (a credential file in the verify
user's home, which no script deletes). A `network` fail means the dispatcher
could not reach the host either: add or repair the ssh alias and pin its host
key. An `observed` of `not observed: <reason>` means the observation itself
failed, not the requirement. A `warn` does not fail the check: `memory` warns
when no project states `verify_cgroup_memory.max_gib`, and `disk` when no
project states `disk_footprint_gib` or a synchronous write is slower than
the contract's provisional threshold. A `waived` row failed its requirement,
but the host's roster entry records a ruled exception for it (SETUP.md §12);
it prints the reason and does not fail the check. A `not observed` row is
never waived. Re-read the reason when its `observed` value changes.

### Reading a verify-host bench (`quarantine_class`, task 6565)

A remote verify host leaves the pool in one of three classes, shown per host
as `quarantine_class` in the `get_merge_queue()` snapshot (with `kind`,
`sticky` and `identity`):

- **`ru`**: unreachable (`kind` `transport`): the ssh client itself failed
  (rc 255), or a push could not connect to the host or lost it mid-push (a
  laptop going to sleep). Re-probed by `ssh <host> true`; a pass re-admits it.
- **`skew`**: reached, but it could not run this dispatcher's gate, or a
  verify there produced no usable verdict (`kind` is `gate`, `unparseable`,
  `no_verdict` or `wire_shape`); a push the host refused, a push still
  running after the 600 s bound (the host was reached and its receive-pack
  hung), or any non-zero exit of a command it ran, is `gate`. Re-probed by the
  full `ensure-gate`
  (publish the deployed commit, build or reuse the gate checkout, identity
  handshake); a pass re-admits it. A `wire_shape` bench carries both gate
  identities (`code_sha` and wire fingerprint, local and remote) in
  `identity`. Its L1 is category `verify_host_skew`, sentinel
  `__verify_host_skew__<host>` (the deployed commit is in its detail), and is
  resolved on re-admission. When a restarted orchestrator's merge worker
  starts, it resolves the skew L1s its predecessor left open for every host
  in its `verify_runners` config (a host since removed from config is not
  covered).
- **`divergence`**: held after a local/remote verdict divergence. It has no
  stored reason today and is cleared only by an operator.

A skew bench is **sticky** once a host benches a second time on the same
deployed commit after a passing probe: it is then never re-probed or
re-admitted automatically, and files its L1 at once. It returns at the next
orchestrator restart, or via the operator clear. A transport failure never
makes a bench sticky and never downgrades a skew bench.

The operator clear is the escalation MCP tool
`clear_verify_host_quarantine(host)`. It frees the host without probing it
(use it once the cause is fixed), resolves the open unreachability and skew
L1s, and returns `{host, cleared, quarantine_class, was_sticky}`. A PARKED
slot is still freed only after a clean probe shows no stale verify running
there. Like a restart, a clear resets the host's per-commit sticky count, so
its next skew bench is a first one again.

**When an L1 names the shim** ("the orchestrator shim on the verify host does
not honour ORCH_GATE_BIN"): the host's `/usr/local/bin/orchestrator` wrapper
runs the shared tree instead of the gate. Run
`scripts/deploy/install_laptop_gate_shim.sh` (add `--check` to only verify),
then clear the bench. Other skew reasons name the failing step (uv, disk, the
gate root, the remote config): fix it on the host and let the reprobe re-admit
it.

**Low-battery guard on leo-laptop** (task 9051):
`scripts/deploy/install_laptop_battery_guard.sh` installs a root
`laptop-battery-guard.timer` (add `--check` to only print the current reading),
then runs the service once and requires `Result=success`, so a broken drop-in
fails the install rather than the guard. Every 30 s it reads BAT* and ignores AC online, which stays 1 on a weak USB-C
supply. At Discharging <= 10 % it stops `df-verify-*.scope` and powers off; at
11–15 % it warns in the journal and on the desktop. Tune with `systemctl edit`
drop-ins (`BATTERY_GUARD_FLOOR_PERCENT`, `BATTERY_GUARD_WARN_MARGIN_PERCENT`,
or the timer's `OnUnitActiveSec`), which the installer never overwrites. After
an unexpected poweroff, `journalctl -b -1 -u laptop-battery-guard.service`
shows the reading that triggered it.

`scripts/orchestrator-watchdog.py --report` shows a `CODE-SHA` column per
unit: the commit each unit's verify wire path was imported from, read from
its fleet heartbeat. Units at different commits build different gate
directories; they never share or overwrite one.

### The remote gate reaper and its `gate_reaper_stale` L1 (task 8520)

The merge lane's reprobe sweep launches
`orchestrator/src/orchestrator/remote_gate/reap-gates.sh` over ssh on each
in-pool remote, at most hourly
(`orchestrator/src/orchestrator/merge_lane/host_quarantine.py::HostQuarantine._reap_idle_gates`);
a benched host is skipped. No systemd timer or cron runs it on the host, and
none should be installed: the dispatcher sends the script text inline, and the
host keeps no copy of it.

The rule: a sha dir idle more than 7 days by mtime, measured to the minute, is
reaped; every ensure refreshes that mtime. A reaped sha's `.build-<sha>.lock`
is unlinked with it, under that lock, by the protocol whose one home is the
`reap-gates.sh` header. `.trash-*` older than a day is removed too. A run that
completes touches `<gate_checkouts_path>/.last-reap` as its last step. To check
it on leo-laptop:

```bash
ssh leo-laptop stat -c %y /home/leo/src/dark-factory-gate/.last-reap
```

Each launch first reads that stamp in the same ssh round trip
(`orchestrator/src/orchestrator/remote_gate/reap-stamp.sh`), so each reading
judges the run the previous launch started
(`orchestrator/src/orchestrator/merge_lane/gate_reaper_watch.py::GateReaperWatch`).
After two consecutive launches whose previous run never completed, it files one
L1: category `gate_reaper_stale`, sentinel `__gate_reaper_stale__<host>`. The
L1 resolves itself at the next completed run. A reply the host gave but that
does not parse counts as a launch with no completed run, so a probe that keeps
failing raises the same L1; its detail carries the parse error and ssh's
stderr, since ssh exits with the launch's status rather than the probe's. A
launch that failed to reach the host neither counts nor resets the streak (an
unreachable host has its own `verify_host_unreachable` alarm), and the first
reading after an orchestrator restart is not judged. A failure of the
escalation queue itself is logged and retried at the next launch; it never
stops another host's reaper launch.

To see why a run fails, run the script in the foreground, from a dark-factory
checkout, with the `bash -s <` recipe the L1's detail gives:

```bash
ssh leo-laptop env GATE_ROOT=/home/leo/src/dark-factory-gate bash -s < orchestrator/src/orchestrator/remote_gate/reap-gates.sh
```

Never delete sha dirs or lock files by hand.

### Remote task verifies (`verify_task_*`, task 6670)

An implement-phase task verify can run on a `verify_runners` host instead of
locally. The orchestrator keeps one quarantine set and one queue per remote
host for its whole process life. A host either lane benches is benched for
both, as the same `ru`/`skew`/`divergence` bench above. A readmission on the
merge lane (reprobe or operator clear) re-offers the host to its waiting
task verifies at once, in `verify_admission_order`. While a task holds a host, that host's
`get_merge_queue()` row carries `task_held_by: 'task:<id>'`. A task hold
takes no merge slot. Four keys, all green tier, read per dispatch and at each
remote grant (contract: `plans/remote-task-leg-verify-prd.md` §5.7):

- `verify_task_host_policy` (default `local`): `local` runs every task
  verify locally, byte-identical to before, and writes no dispatch record.
  `data/verify-logs` is unchanged. `remote_modules` makes a verify eligible
  when its executed module set intersects `verify_task_remote_modules`.
  `remote_all` makes every verify eligible.
- `verify_task_remote_modules` (default `[]`): the module prefixes eligible
  under `remote_modules`. An empty list there is rejected at load and at
  reload, naming both keys.
- `verify_task_remote_red_confirms_locally` (default `false`): a remote red
  re-runs the ordinary local verify, and the local verdict is returned.
- `verify_task_remote_cross_check_every_n` (default `0`, off): every n-th
  verify that returns a remote verdict, green or red, is re-run locally, with
  the local verdict authoritative. The count is per orchestrator process and
  covers exactly the verifies whose dispatch record has `reason` `remote`,
  `cross_check` or `red_confirm`. A verify that ran local for any other
  reason does not advance it.

Off `local`, each verify the dispatcher considers leaves
`data/verify-logs/<task>/attempt-N.dispatch-<stamp>.json`. Its `decision`
(`remote`/`local`), `runner` and `reason` say where the verdict came from,
and a remote run's streams sit beside it as `attempt-N.remote-<host>.*`.
Every parsed remote verdict, task or merge, also leaves
`attempt-N.remote-<host>[.<module>][.<segment>].timings-<stamp>.json`: its test
legs' per-test rows at or above
`shared/src/shared/testing_ceiling_anchors.py::evidence_floor_secs`, plus every
timed-out or crashed row, which `scripts/timeout_headroom_selfcheck.py` judges
beside the local junits and reports per runner.
The workflow's `workflow_verify` row records the same `runner`. **Rollback**
is one edit, `verify_task_host_policy: local`, then
`mcp__escalation__reload_config`. The next dispatch runs locally, and a leg
already running finishes where it is.

### Task-verify lanes on a verify host (task 10738)

Design: `plans/task-verify-lanes-prd.md`. With `git.task_verify_lanes` above 0
in a host's per-project YAML, a remote task verify runs in a persistent lane
under `git.task_verify_lane_root` and keeps its build directories from one run
to the next. With it at 0 (the default) the verify runs in a throwaway
`_merge-*` tree. Lanes are a host-side setting: nothing changes on the
workstation's orchestrator.

**Enabling.** Run `scripts/deploy/install_laptop_task_verify_lanes.sh` on the
workstation. It reads the host's ssh alias, its per-project YAML path, the
project checkout and the worktree base from the roster entry. On the host it
then refuses unless three things hold: the lane root lies outside the worktree
base, its nearest existing directory is on the filesystem mounted at
`LANE_MOUNT`, and any marker already there names this checkout. An unmounted
disk leaves the mount point an empty directory on `/`, and the mount check
catches that. It creates the lane root and its `.task-verify-lane-root`
marker. It then writes `task_verify_lanes`, `task_verify_lane_root` and
`task_verify_lane_min_free_gib` into the roster entry's `host_config.git`,
backing the roster up to `<roster>.bak-<label>` first. Last, it runs
`provision_verify_host.sh <host> --sync-config` to install the render.

The keys go in the roster, not the host file, because the host file is a
render of that entry. An edit on the host fails `check_verify_host.py` until
the next sync overwrites it. Once overwritten, lanes are off with no alarm:
a result with every lane field at its default counts as healthy.

The env inputs and their defaults (the laptop's reify values) are in the
script's header: `ROSTER_HOST`, `ROSTER_PROJECT`, `LANE_ROOT`, `LANE_MOUNT`,
`LANE_COUNT`, `LANE_MIN_FREE_GIB` and `BACKUP_LABEL`.

```bash
scripts/deploy/install_laptop_task_verify_lanes.sh --check   # read-only; exit 0 when all is in place
scripts/deploy/install_laptop_task_verify_lanes.sh           # apply; idempotent
```

The roster is rewritten from its parsed data, so comments are dropped. The
script says so when the roster had any, and the backup keeps them. Nothing is
restarted: `verify-task` reads the host YAML on every run, so the next remote
task verify uses the lanes. **Rollback:** set `task_verify_lanes: 0` in the
roster entry's `host_config.git`, then run
`scripts/deploy/provision_verify_host.sh <host> --sync-config`. The lane
directories stay where they are.

**Running `verify-lanes` on a host.** Run the command through the gate binary
for the project's running commit. This is the dispatcher's own remote shape
(`orchestrator/src/orchestrator/verify_runner.py::RemoteRunner._gate_command`):

```bash
ssh leo-laptop env ORCH_GATE_BIN=/home/leo/src/dark-factory-gate/<code-sha>/.venv/bin/orchestrator \
    orchestrator verify-lanes status --config /home/leo/.config/orchestrator/reify-laptop.yaml
ssh leo-laptop env ORCH_GATE_BIN=/home/leo/src/dark-factory-gate/<code-sha>/.venv/bin/orchestrator \
    orchestrator verify-lanes reset --config /home/leo/.config/orchestrator/reify-laptop.yaml
```

`<code-sha>` is the full 40-digit sha of the commit reify's orchestrator
runs, which names its gate directory. The CODE-SHA column of
`scripts/orchestrator-watchdog.py --report` shows only its first 12 digits,
sometimes followed by a `?` or `*` flag, so pasting CODE-SHA in as it stands
gives a path that does not exist. Drop any flag and list the full name:
`ssh leo-laptop ls -d '/home/leo/src/dark-factory-gate/<CODE-SHA>*'`. The
gate directory exists only once that orchestrator has run a remote verify on
that commit, so `No such file or directory` means none has yet. A plain
`orchestrator` with no `ORCH_GATE_BIN` runs the shared `df_checkout_path`
tree instead. That tree is not the code that runs verifies and may lack the
command. `status` is read-only and prints one JSON object: the lane root,
whether the marker is valid, and per lane whether it exists, is locked, is
in use by a live process and has kept directories. `reset` drops each free
lane's kept build directories and stops no process. It exits 0 when every
lane was reset, 3 when a busy lane was skipped (re-run it when that lane is
idle), and 1, touching nothing, when the lane root is unusable.

**Reading lane facts.** Each dispatch record,
`data/verify-logs/<task>/attempt-N.dispatch-<stamp>.json`, carries
`host_lane`, `host_lane_kept`, `host_lane_note`, `remote_runner` and
`recorded_at` (UTC). `remote_runner` names the host whose remote verdict the
attempt obtained. `runner` names the host whose verdict was returned, which
is the workstation on a cross-check or a red-confirm. `remote_runner` is null
when there was no remote verdict. The lane fields show one of three states:

- **Off:** `host_lane` empty, `host_lane_kept` false and `host_lane_note`
  empty. Lanes are switched off, or the host's gate predates lanes.
- **In a lane:** `host_lane` names the lane, for example `_task-verify-0`.
  `host_lane_kept` is true when the run reused the lane's kept build
  directories. It is false on the lane's first run, and when the note says
  they were recreated or dropped.
- **Configured but throwaway:** `host_lane` empty with a note. The run fell
  back to a `_merge-*` tree.

The note values are those of
`orchestrator/src/orchestrator/task_verify_lane.py::LaneNote`.

**The in-service check.** Run it against the project's verify-log archive,
with `--host` set to the runner name (the roster host, as in `runner`) and
`--since` set to the time lanes were enabled:

```bash
scripts/deploy/check_task_verify_lanes_in_service.py --verify-logs /home/leo/src/reify/data/verify-logs \
    --host laptop --since <ISO time> --min-runs 5
```

The exit table is in its `--help` and in PRD C10. In short: 1 diverged or
fell back, 0 in service, 2 not lane-configured, 75 not yet, 64 usage. Its
JSON line also carries the window's counts and the latest record. It gives
the median `remote_wall_secs` of the lane runs and of the host's records
before `--since`, the throwaway-tree baseline. Compare those by eye: no
threshold on them changes the exit.

**The degraded-lane alarm.** A remote result is degraded when it is
lane-configured and `host_lane_kept` is false. The dispatcher counts
consecutive degraded results per host. At 2 it files an L1 `infra_issue`
escalation with the sentinel `__task_verify_lane_degraded__<host>`. Every 2
further degraded results it files again if none is pending. At 10 it files
an L2 and resolves the L1. A healthy result resolves either: lane kept, or
lanes off. The ladder lives in
`orchestrator/src/orchestrator/task_verify_lane_alarm.py`. The streak is held
in memory, so a restart starts it again. When the alarm fires, check:

- `verify-lanes status`: a valid marker, and no lane stuck locked or in use;
- the marker file, which must name the host's resolved checkout;
- the mount: `findmnt -T <lane root>` on the host;
- free space under the lane root against `task_verify_lane_min_free_gib`.
  A `kept_dropped_low_disk` note means the floor was hit.

**When to reset lanes.** A reset makes the next run in each lane start from
fresh build directories. That costs one degraded result, which the alarm's
threshold of 2 absorbs. Reset after:

- a cross-check or red-confirm that disagrees on a lane run (the in-service
  check exits 1 with `diverged`);
- a power loss on the host, which can leave half-written build outputs;
- a clock step on the host, which breaks the timestamps that freshness
  checks read.

The in-service check exits 1 with `diverged` when any lane run in its window
disagreed, so after a reset that follows a divergence, re-run it with
`--since` set to the time of the reset.

### Verify-host disk hygiene (leo-laptop, task 7269)

A remote verify host keeps DF-owned leftovers whenever a verify dies before its
cleanup. What bounds each class:

| Class | Generated by | Bounded by |
|---|---|---|
| `_merge-<8hex>` worktrees and `.merge_verify_pgids` records on a remote host | a `verify-merge`/`verify-task` killed before its `finally` | task 4196 (pending); until it lands, `scripts/verify_host_hygiene.py`. `orchestrator/src/orchestrator/merge_lane/worker.py::SpeculativeMergeWorker.reap_orphaned_merge_worktrees` runs only where a merge worker runs |
| `df-verify-*.scope` on a remote host | a verify controller that died while its scope ran | nothing automatic: this tool, or a reboot. 2829's `orchestrator/src/orchestrator/verify.py::reap_leftover_verify_scopes` sweeps only the orchestrator's own host (follow-up ticket `tkt_0RX7YZB882KPFAWE04DKAKQ81X`) |
| gate checkouts under `dark-factory-gate/` | one per gate sha | 6565's `orchestrator/src/orchestrator/verify_runner.py::RemoteRunner.reap_idle_gates`, 7 days idle. A reaped sha's `.build-<sha>.lock` is unlinked with it, under that lock, and a failed ensure unlinks its own (task 8519). Only an ensure killed before its clone creates the sha dir leaves an orphan lock; the protocol is in the header of `orchestrator/src/orchestrator/remote_gate/reap-gates.sh`. |
| reify `_merge-verify/target` | reify merge verifies | the 7042 trim timer (reify-owned) |
| `_mainsweep-*` / `_mainprobe-*` | main-tip sweeps and probes | 5584 / 6794, on the workstation warm-lanes pool, not the laptop |
| numeric task worktrees from 2026-03..04 | one-time residue; no orchestrator runs on the laptop | this tool; no live generator. The tool refuses any repo holding a task store, so it cannot reach a live orchestrator's task worktrees; `--class verify-scope` alone still runs on an orchestrator host |

The tool never touches a checkout's untracked paths (SETUP.md §12), which
include `fused-memory/data`, mounted by the laptop's running `docker-qdrant-1`
and `docker-falkordb-1`. It never touches `_merge-verify` or any other `_`/`.`
band except `_merge-<8hex>`, nor sccache. It leaves `.merge_verify_pgids`
records alone and only counts them (`total=`, `dead=`), because they are task
4196's to collect and their leftover count is its self-kill signal.

    scripts/verify_host_hygiene.py --host leo-laptop --repo /home/leo/src/dark-factory --repo /home/leo/src/reify [--apply]

It is report-only unless `--apply` is given. `--class merge-worktree`,
`task-worktree` or `verify-scope` (repeatable) narrows it, and
`--min-age-hours` moves the age floor (default 24). Each verdict is one
tab-separated line, `kind action reason bytes target`. `action` is `reclaim` or
`keep` in a report, and `reclaimed`, `failed` or `keep` under `--apply`.
`bytes` is counted only for reclaims. Each repo then gets a `pgid-records` line
and a `free` line (`now=`, or `before=`/`after=`), and each controller-less
scope gets one `scope-member pid comm` line per process it held. Exit codes: 0 ok, 1 some
reclaim failed, 2 usage (a `--repo` that is not a checkout top level, or,
whenever a worktree class is requested, one holding
`.taskmaster/tasks/tasks.db`, in report mode too), otherwise ssh's own code.
Under `--apply`, a store that appears mid-run turns the pending removals into
`failed` (exit 1).

A worktree is kept by the first of these that holds: git `locked`; a live
`.merge_verify_pgids` record naming it; a process cwd inside it; a touch within
the age floor; a held `<dir>.lock`; and, for task worktrees only, being
unregistered or dirty. A signal that cannot be read keeps the dir as
`unreadable`, with one stderr line naming the path and the error. `--apply`
takes `<dir>.lock` only for a dir that reads stale, then re-checks and removes
it under that lock, so a kept dir never gains a `.lock` file, and a dir any
earlier signal keeps never has its lock touched. Dirty means `git status --porcelain` output, so ignored files such as
`.task/` do not count, and a non-force `git worktree remove` deletes them. That
is why both worktree classes refuse a repo holding `.taskmaster/tasks/tasks.db`,
an orchestrator's project root: there a clean, idle task worktree can still
belong to a blocked, queued or in-review task, and a `_merge-*` dir belongs to
that host's merge worker and its
`orchestrator/src/orchestrator/merge_lane/worker.py::SpeculativeMergeWorker.reap_orphaned_merge_worktrees`. A scope
is reclaimed only when it is `failed`, or `active` with no member whose
out-of-scope parent is anything but PID 1 or a systemd instance. An unreadable
cgroup or parent keeps the scope, and so does any other state
(`unit-transitioning`, `unit-inactive`, `unit-state-unknown`). A controller-less
scope still holding an `sccache` process is kept as `shared-daemon`: reify's
`verify_env` sets `RUSTC_WRAPPER=sccache`, so a verify can leave the server it
started in its scope, other live verifies use that server, and it exits on its
own idle timeout. A failed unit is `reset-failed`; an orphaned one is
SIGKILLed, stopped, and confirmed `inactive` or `failed` by `is-active`. Human
gate task 11145 runs the first `--apply` on leo-laptop.

---

## 5a. Reify's canonical build path and shared build cache

Reify builds at one canonical path, `/opt/reify-canon/ws` (CANON), so that one
compiler cache, a WebDAV store on the workstation, serves both hosts. The design
and its rationale are in `plans/canonical-build-path-shared-cache-prd.md`; C13
there specifies the tools below. This section is the runbook.

### Provisioning `/opt/reify-canon/ws`

Once per host, as root. It stays root-owned and empty; nothing ever populates it.

```bash
sudo install -d -o root -g root -m 0755 /opt/reify-canon /opt/reify-canon/ws
```

### The store (workstation)

```bash
scripts/deploy/install_build_cache_store.sh          # idempotent apply
scripts/deploy/install_build_cache_store.sh --check  # read-only; exit 0 = healthy
```

It installs, as user units in `~/.config/systemd/user`:

- `~/.cache/build-cache-store`, with its 4,368 directories down to the 4,096
  `<k0>/<k1>/<k2>` leaves pre-created;
- `build-cache-store.service`: `rclone serve webdav` on port **4227**, bound to
  127.0.0.1 and the tailscale address only, `Restart=always`;
- `~/.config/build-cache-store/credentials` (mode 0600, `RCLONE_USER=` and
  `RCLONE_PASS=`), the unit's `EnvironmentFile`, so the password is in neither
  argv nor the unit;
- `build-cache-store-prune.service` and its daily `.timer`, running a copy of
  the pruner in `~/.local/lib/build-cache-store/`.

Preflight writes nothing and refuses when lingering is off, when
`tailscale ip -4` gives no address or `0.0.0.0`, or when rclone is not on
`PATH`. A re-run writes only what differs. It restarts the store only when its
unit changed, when the credentials differ from those it was last started with
(their digest is kept in `~/.local/state/build-cache-store/`), or when it is
not running, so a re-run that changes nothing never cuts in-flight builds. To rotate the
password, edit `RCLONE_PASS=` in the credentials file and re-run the
installer. Re-copy the credentials file to every other host (the `scp` and
`chmod 600` of the laptop steps below), then re-run `--host-config` and
`--check --host-config` on each host. `--check` also reports a
hand-edited unit as drift. Overrides: `BUILD_CACHE_STORE_PORT`,
`BUILD_CACHE_STORE_CAP_BYTES`, `BUILD_CACHE_STORE_DIR`,
`BUILD_CACHE_STORE_CREDENTIALS`.

Boot order rests on `Restart=always`, not on unit ordering. A user manager
cannot see `tailscaled.service` or `network-online.target`, so the unit has no
`After=`. Until tailscaled assigns its address, rclone fails to bind it, and
that failure takes the loopback address down too. The unit retries every 2 s,
and `StartLimitIntervalSec=0` keeps a slow tailscale start from tripping the
start limit. Why one process serves both addresses: PRD open question 10.

### The host configuration file

`~/.config/reify-canon/host.toml`, mode 0600, is read by reify's primitive
(`REIFY_CANON_HOST_CONFIG` overrides the path). Its seven keys are C13's:
`enabled`, `store_url`, `store_user`, `store_password`, `fallback_dir`,
`fallback_cap` and `policy`. The keys, their defaults and their value rules
have one home, `scripts/deploy/reify_canon_host_config.py`. The installer's
`--host-config` mode calls it to write the file, and installs no store:

```bash
REIFY_CANON_ENABLED=true REIFY_CANON_POLICY=shared \
  scripts/deploy/install_build_cache_store.sh --host-config
scripts/deploy/install_build_cache_store.sh --check --host-config
```

| Variable | Key |
|---|---|
| `REIFY_CANON_ENABLED` | `enabled` |
| `REIFY_CANON_POLICY` | `policy` |
| `BUILD_CACHE_STORE_URL` | `store_url` |
| `REIFY_CANON_FALLBACK_DIR` | `fallback_dir` |
| `REIFY_CANON_FALLBACK_CAP` | `fallback_cap` |
| `BUILD_CACHE_STORE_CREDENTIALS` | the file `store_user` and `store_password` are always read from |

An unset variable keeps the existing file's value, so a re-run changes only
what you pass, and each change is logged old -> new. Defaults apply only where
there is no file yet. Among them, `enabled = false` and a loopback `store_url`,
which is why the laptop passes `BUILD_CACHE_STORE_URL`. `--check --host-config`
checks the file's mode, keys and values under the same rules. It then proves
the store accepts this host's credentials over `store_url`: 404 for a missing
key with them, 401 without.

On the laptop, copy the workstation's credentials file, then point at the
workstation's tailscale address:

```bash
install -d -m 0700 ~/.config/build-cache-store
scp <workstation>:.config/build-cache-store/credentials ~/.config/build-cache-store/credentials
chmod 600 ~/.config/build-cache-store/credentials
REIFY_CANON_ENABLED=true BUILD_CACHE_STORE_URL=http://<workstation tailscale address>:4227 \
  scripts/deploy/install_build_cache_store.sh --host-config
```

### Enabling, disabling and rolling back a host

To enable:

1. Provision `/opt/reify-canon/ws`.
2. Write host.toml with `REIFY_CANON_ENABLED=true` and pass
   `--check --host-config`.
3. Set `build_canon.root: /opt/reify-canon/ws` and
   `build_canon.shim_dir: ~/.local/share/reify-canon/bin` (absolute) in the
   host's own reify orchestrator yaml, never in `verify_env`. Apply with
   `mcp__escalation__reload_config`; the section is hot-reloadable.
4. Reset the host's task-verify lanes so their build directories are
   recreated at CANON, with `verify-lanes reset` as in
   [Task-verify lanes on a verify host](#task-verify-lanes-on-a-verify-host-task-10738)
   (exit 3 means a busy lane was skipped, so re-run it). Then drop the merge
   lane's build directory, as in
   [Rebuilding the warm base](#rebuilding-the-warm-base).
5. Once verifies have run, compare the drift probe on both hosts and run the
   in-service check. Only when it exits 0, set `build_canon.expect_canon: true`.

To disable or roll back, follow PRD decision 22's order:

1. Write host.toml with `enabled = false` (`--host-config` with
   `REIFY_CANON_ENABLED=false`). New build directories are then real-path.
2. Rebuild the warm base ([below](#rebuilding-the-warm-base)).
3. Only then unset `build_canon.root` and `expect_canon`, and reload.

Existing CANON directories keep working throughout. A leg about to run
unprefixed in a CANON-stamped directory gets a fresh build directory (C8).

### Changing a host's policy

1. Re-run `--host-config` with the new `REIFY_CANON_POLICY`; every other value
   is kept.
2. [Rebuild the warm base](#rebuilding-the-warm-base) under the new policy.

Every workspace unit's identity changes with the policy (C12). Old units are
never reused, which is why the base is dropped.

### Rebuilding the warm base

The persistent merge lane's build directory is what the warm base is refreshed
from, so dropping it rebuilds the base under the host's current host.toml:

1. Halt the merge queue (`mcp__escalation__halt_merge_queue`) and wait for it
   to be idle.
2. In reify's main checkout, `rm -rf .worktrees/_merge-verify/target`.
3. Release the queue (`mcp__escalation__unhalt_merge_queue`).

The next merge verify builds it cold, through `canon_run.py exec` (C12). On
landing, reify's `scripts/refresh-warm-base.sh` refreshes
`$REIFY_WARM_LANE_MOUNT/base/target` from it. To rebuild before the next
merge, run reify's `scripts/seed-warm-base-initial.sh` between steps 2 and 3.

### Reading observations

- `<project>/data/verify-logs/build-cache-observations.jsonl` holds one row per
  verify result that carried a `build_cache` fact. Its keys are `time`, `host`,
  `role`, the task id or merge commit, and `build_cache` (C9: `mode`,
  `backend`, `policy`, `reason`, the counters, `wall_secs` and `cpu_secs`).
  The in-service check reads only `time`, `host` and `build_cache`; the names'
  home is its `ROW_*` constants
  (`scripts/deploy/check_build_cache_in_service.py::ROW_TIME` and siblings).
- `<build dir>/.reify-canon-journal.jsonl` holds the same record plus the cargo
  subcommand for every outermost invocation. That includes agent and
  interactive builds, which emit no event (C6).

### The in-service check

```bash
scripts/deploy/check_build_cache_in_service.py \
  --observations <project>/data/verify-logs/build-cache-observations.jsonl \
  --host leo-laptop --since 2026-11-20T00:00:00Z --min-runs 5 \
  --canon-root /opt/reify-canon/ws --status-json <file holding canon_run.py status output>
```

Exit 0 means in service. PRD C13 specifies the exit table.
`check_build_cache_in_service.py --help` prints it, with the order it is
evaluated in and the tool's own codes for a usage error and an unreadable
observations file. Stdout is one JSON line carrying `verdict`, the counts,
`latest` and `per_policy` sums of runs, hits, misses and cpu_secs.

### The alarm

Each executing host has the sentinel `__build_cache_degraded__<host>`, category
`infra_issue`. Its ladder is PRD decision 18's, and "degraded" is defined by
C10. When it fires: run `--check` on the workstation and
`--check --host-config` on the host, then read that host's latest rows.

When the store is unreachable on the workstation, check `tailscale ip -4`
first. The store is one rclone process bound to both addresses, so with no
tailscale address it serves neither, and the workstation's own builds fall
back too (PRD open question 10).

### Pruning

`build-cache-store-prune.timer` runs daily, delayed at random by up to an hour,
and catches up after downtime. It prunes to `BUILD_CACHE_STORE_CAP_BYTES`
(default 300 GiB, PRD open question 5):

- least recently used first, by the later of atime and mtime;
- never a file modified in the last ten minutes, and never a directory.

After removing anything it sends the store's main process SIGHUP, so rclone
drops its directory cache. Without it, rclone serves a removed object as a
truncated 200. To change the cap, re-run the installer with
`BUILD_CACHE_STORE_CAP_BYTES`. A dry run, and the last real one:

```bash
~/.local/lib/build-cache-store/build_cache_store_prune.py ~/.cache/build-cache-store \
  --cap-bytes $((300 << 30)) --check
journalctl --user -u build-cache-store-prune.service -n 20
```

It exits 0 even when still over cap: the young files age out, and the JSON
says `over_cap`.

### The drift probe

On each host, against its reify checkout, then diff the two outputs:

```bash
scripts/deploy/build_cache_drift_probe.sh ~/src/reify > /tmp/drift-$(hostname).tsv
diff /tmp/drift-<workstation>.tsv /tmp/drift-leo-laptop.tsv
```

Zero differences outside `#info` lines are required before gates ι and κ.
When `#info.cargo.registry-sources-missing` names a crate on one host only, run
`cargo fetch` in that host's reify checkout and probe again.

It exits 0 when it printed every line, 1 when deriving the pkg-config module
lines from `Cargo.lock` failed, and 2 when the checkout is not a directory or
has no `Cargo.lock`. `REIFY_PROBE_DEEP=1` adds the digests of the C++
wrappers' header closures. PRD C13 says what each line covers and why.

### Shrinking the old host sccache cache

The workstation's host sccache, the `sccache.service` user unit on port 4226
with `SCCACHE_CACHE_SIZE=500G` over `~/.cache/sccache`, still serves real-path
builds. Lower its cap once the store holds a week of builds:

```bash
systemctl --user edit sccache.service   # [Service] Environment=SCCACHE_CACHE_SIZE=<new>
```

Restart it only with the merge queue halted and idle. The home filesystem was
91% full when this was planned, and the store replaces that cache rather than
adding to it.

---

## 5b. Warm-lane script resolution

Each warm-lane wrapper in `GitOps` runs the project's `scripts/<name>` if it
exists, else dark-factory's `orchestrator/scripts/warm-lane/<name>`. The
order, and the WARNING when neither exists, are described in
`orchestrator/scripts/warm-lane/README.md` "Resolution order"; the design is
PRD `plans/warm-lane-infra-repatriation-prd.md` D3.

`git.warm_lane_df_preferred_scripts` reverses the order per script, so a
project can run dark-factory's copy without deleting its own. It accepts
`warm-lane-disk-guard.sh` (both the hard and the soft guard),
`warm-lane-audit.sh`, `warm-lane-gc.sh`, `warm-lane-degenerate-ref-check.sh`
and `thin-warm-lane.sh`; any other name fails config load. Default `[]`.

```yaml
git:
  warm_lane_df_preferred_scripts: [warm-lane-gc.sh]
```

- **Confirm it.** Every invocation logs the resolved copy at INFO. Grep the
  orchestrator journal for `resolved warm-lane-gc.sh -> ... (dark-factory)`.
  If dark-factory's copy is absent, the project copy runs and the line reads
  `(project)`.
- **Revert it.** Delete the line and call `mcp__escalation__reload_config`.
  The knob is green tier: check that `applied` names
  `git.warm_lane_df_preferred_scripts`. The next wrapper invocation resolves
  project-first again; a script already running is unaffected.
- **The systemd sweep is not governed by this knob.** Repointing reify's
  `reify-warm-lane-gc.service` at dark-factory's sweep (PRD leaf η) also needs
  `REIFY_WARM_LANE_GC_SEED_SCRIPT` in the unit's environment.

## 5c. Cold-build fallbacks

A verify that wanted a warm lane and did not get one still builds cold, and
it also escalates (Leo's ruling, 2026-11-23, task 11488). Which cold builds
count as fallbacks, and which are deliberate, is stated once, in
`orchestrator/src/orchestrator/cold_fallback.py`'s module docstring.

- **The escalation.** One L1 `cold_build_fallback` per (project, site,
  reason), under the sentinel `__cold_build_fallback__<site>__<reason>`.
  Later occurrences raise its `dedupe_count` and add occurrence lines. A
  `task_verify_lane` occurrence names the remote verify host. The L1
  watcher investigates it; the procedure is
  `skills/_shared/cold-build-fallback-investigation.md`. A healthy run never
  closes it, and a closed one re-files at the next occurrence.
- **The count.** Every occurrence is one `cold_build_fallback` event in the
  project's `data/orchestrator/runs.db`. Per site and reason per day:

```bash
sqlite3 -readonly <project_root>/data/orchestrator/runs.db "
  SELECT date(timestamp) AS day,
         json_extract(data, '$.site') AS site,
         json_extract(data, '$.reason') AS reason,
         count(*) AS fallbacks
  FROM events
  WHERE event_type = 'cold_build_fallback'
  GROUP BY day, site, reason
  ORDER BY day DESC, fallbacks DESC;"
```

  The goal is zero rows. A row naming `spec_lane`/`pool_exhausted` on most
  days means the spec pool is too small or leaking; the event's
  `pool_census` field says which.

---

## 6. Config reload vs restart

`mcp__escalation__reload_config` hot-applies an edited
`dark-factory-orchestrator.yaml` to an **already-running** orchestrator
process — no restart, no dropped in-flight agents or verify suites. It
takes no arguments: it always re-reads that process's own
`ORCH_CONFIG_PATH`, never another project's.

### Is it a key, and which tier?

Before you plan around a config name, ask the schema whether it is a key:

```bash
uv run --project orchestrator orchestrator describe-config-key <dotted.path>
```

`<dotted.path>` is the key's YAML path, e.g. `git.spare_warm_lanes`. Matching
is exact, as YAML loading is: `case_sensitive=False` applies only to `ORCH_*`
env overrides. So a spelling that differs only in case is not a key (a YAML
file that sets it has it ignored, or rejected in an `extra='forbid'` section),
and the output names the declared spelling. The command reads the
`OrchestratorConfig` schema and no config file, so it gives the same answer
from any project's session. It exits
**0** for a key or section and prints the type, accepted values, a deprecation
flag, the description, and the reload tier: `green`, `restart`, or `mixed` for
a section whose keys differ (describe a child key for its own tier). The tier
comes from `orchestrator/src/orchestrator/config.py::RELOADABLE_FIELDS`, the
allowlist `reload_config` applies. It exits **1** when the path is not a key,
and says what a config file setting it would get: silently ignored, rejected
by validation (sections declared `extra='forbid'`, such as `verify_cache`), or
data inside a field's value (e.g. `verify_env.FOO`). Up to four hints follow:

- **keys are case-sensitive; declared as** — the name differs from a declared
  path only in case, e.g. `VERIFY_HOST_POLICY` → `verify_host_policy`.
- **accepted as a VALUE of** — the name is one of a field's allowed values.
  Worked example (task 5973, refiling reify #7931): a session planned around
  a `prefer_local` key that does not exist. `prefer_local` is a value of
  `verify_host_policy`, and the lookup says so.
- **a key of that name exists at** — the same leaf name under another parent,
  as with the 2026-07-22 top-level `spare_warm_lanes`, whose home is
  `git.spare_warm_lanes`.
- **nearest existing key** — the longest prefix that resolves, for a typo under
  a real section (`git.bogus` → `git`).

`check-config` ([§6a](#6a-unknown-config-key-census)) lints a whole file
after it is written. `describe-config-key` answers for one name before you
write it.

**Green tier (hot-reloadable):**

- Per-role `models` / `budgets` / `max_turns` / `effort` / `timeouts` /
  `backends`
- `routing.*` (`allowed_models`, `ladder`, `per_model_daily_ceiling_usd`,
  `rules` — see [§7](#7-model-routing))
- Steward (`steward_completion_timeout`, `steward_lifetime_budget`,
  `steward_session_mode`: `fresh_per_l0` | `resume`, applies from the next L0
  a steward handles)
- Scheduler and watcher tuning knobs
- `digest_enabled`, `digest_every_n_escalations`, `digest_dir`,
  `digest_ewa_alpha` and `digest_ewa_threshold` (task 4559): the
  per-N-escalation digest, and the EWA breaker that pauses the scheduler
  (reason `ewa_trip_<value>`) when the EWA of escalation submissions per
  done task exceeds `digest_ewa_threshold`. Read fresh at each digest check.
  Green-tier on purpose: a breaker that halts fleet-wide dispatch must be
  retunable without a fleet restart, the argument
  `orchestrator/src/orchestrator/config.py::RELOADABLE_FIELDS` records for
  `zero_progress_requeue` and `recovery_emission`. This is a tier statement,
  not an invitation to retune: the threshold's default stays 24.6, which the
  field's own comment in that file calls a held constant, not an empirical
  number (task 4559 deliberately declined a retune).
- `park_stop_enabled`, `park_stop_parked_threshold`,
  `park_stop_parked_window_hours`, `park_stop_streak_threshold` and
  `park_stop_streak_window_secs` (tasks 4688, 12749): the park-stop trip, which
  files a `park_stop_exceeded` escalation on `__park_stop__` (its streak record
  on `__park_stop_streak__`) when that many distinct tasks go blocked within the
  window. It never pauses dispatch. All five are read fresh. Each blocked write
  reads the window in
  `orchestrator/src/orchestrator/scheduler.py::Scheduler._record_blocked_transition`
  and the enable flag and threshold in
  `orchestrator/src/orchestrator/scheduler.py::Scheduler._maybe_fire_park_stop_trip`.
  Each trip reads the two streak knobs in
  `orchestrator/src/orchestrator/harness.py::Harness._escalate_park_stop_trip`.
  Green-tier for the same reason as the `digest_*` knobs: a detector you can
  only retune by restarting gets silenced by ignoring it. A widened window does
  not restore transitions already evicted under the narrower one; the count
  catches up over the new window.
- `review.*` checkpoint knobs
- `unblock_auto.*`
- `session_resume.*` (whole submodel, including the `restore_from_archive`
  rehydration kill switch — see [§14](#14-transcript-preservation--the-archival-guard) —
  and the `enabled` circuit-breaker that stops resuming entirely — see
  [Turning session resume off](#turning-session-resume-off-the-session_resumeenabled-circuit-breaker))
- `scoring.*` (whole submodel: the dispatch-score sub-budgets `cpm_budget`,
  `cpm_d_cap`, `age_budget`, `age_half_secs` and `continuity_credit`, plus
  the anchor-coverage arming threshold `new_scoring_min_anchor_coverage`, and
  the work-product probe's `continuity_probe_ttl_secs` and
  `continuity_credit_max_age_secs`), so
  scoring is retuned without a fleet restart (PRD D8). A retune that breaks
  the no-tier-crossing or continuity-subordination invariant is rejected and
  rolled back whole. Normative homes:
  `orchestrator/src/orchestrator/config.py::ScoringConfig` and
  `plans/scheduler-dispatch-scoring-and-lock-layer-prd.md` §C2. The legacy
  formula's `age_alpha` / `cpm_beta` stay restart-only.
- `deterministic.predicate_recheck_stall_cap` (default 30, `>= 1`): how many
  consecutive exit-75 "not yet" verdicts a re-arming predicate may return
  before the runner files `milestone_check_stalled`. Read whenever a
  deterministic slot builds its runner, so a reload applies from the next
  dispatch. Calibrate it from `predicate_recheck_stalled` events. Normative
  homes: `orchestrator/src/orchestrator/config.py::DeterministicConfig` and
  `plans/completion-driven-triggers-prd.md` C1.
- `verify_env`
- `verify_allow_no_tests_ran` (default false). It applies when a task's diff
  matches no module config and the fallback's test slot runs nothing (bare
  `pytest` default, task role, no test touched): the verify then fails as
  `no_tests_ran` unless this is true. Green-tier because it is read fresh per
  verify. Rationale: `docs/fallback-test-floor.md`.
- `verify_cgroup_cpu_weight_merge` / `_task` / `_background` (the per-role
  cgroup `CPUWeight` a verify scope is spawned with when
  `verify_use_cgroup_scope` is on; read at each scope spawn, so a reload
  applies from the next verify leg — a scope already running keeps the weight
  it started with)
- `verify_cgroup_memory.high_gib` / `.max_gib` / `.swap_max_gib` (the
  integer-GiB `MemoryHigh` / `MemoryMax` / `MemorySwapMax` every verify scope
  is spawned with when `verify_use_cgroup_scope` is on, one value for every
  role; an unset leaf adds no property, and high may not exceed max; read at
  each scope spawn, so a reload applies from the next verify leg). Normative
  home: `orchestrator/src/orchestrator/config.py::VerifyCgroupMemoryConfig`.
- `git.merge_park_lock_grace_seconds` (the `advance_main` index-lock
  stand-off budget — re-read per advance, see
  [§"Merge-halt semantics"](#merge-halt-semantics-wip_conflict--unmerged_state))
- `git.warm_lane_df_preferred_scripts` (warm-lane scripts that resolve
  dark-factory's copy first — read per wrapper invocation, see
  [§5b](#5b-warm-lane-script-resolution))
- The `git.offline_lane_*` leaf tunables
- `config_key_census.*` (the unknown-key census escape hatch — see
  [§6a](#6a-unknown-config-key-census); green-tier on purpose, so a
  false-positive L2 can be cleared on a live unit)
- `merge_disjoint_skip_requires_verified_drift` (the soundness gate on the
  merge queue's disjoint-delta fast path — see
  [§"Merge-halt semantics"](#merge-halt-semantics-wip_conflict--unmerged_state)'s
  neighbourhood and `merge_lane/gates.py::_disjoint_skip_blockers`). When `true`
  (the default) a rebase whose footprint is disjoint from the intervening
  main delta is re-verified anyway unless that delta is a main tip **this
  queue landed green**; drift from any other writer — an unattended nightly
  job, a direct commit, a push — has unknown health. Green-tier on purpose
  and for the same reason as the two bullets above: it is a safety kill
  switch, it only ever ADDS one verify before an advance, and it cannot
  split an in-flight merge's breadth. Contrast its **restart-only**
  neighbour `merge_verify_breadth`, which does change breadth mid-merge.
- `merge_gate_history_pure` (tasks 6647, 7248; default `false`). Declares that
  every leg of the project's merge gate judges the tree alone, except the
  tests `merge_gate_history_test_command` selects. Only then does
  `merge_lane/gates.py::_reverify_rebased_tree` forgo the full re-verify of a
  rebased tree byte-identical to the tree that just passed. With no history
  leg declared the gate skips (`merge_reverify_gate` row `reason: same_tree`,
  `gate_retry` row `gate_clearance: same_tree`). Dark-factory ships it `true`
  with a history leg, so a same-tree rebase runs only that leg (`reason:
  same_tree_history_leg`, `gate_clearance: history_leg`). The leg runs through
  `merge_lane/worker.py::_run_post_merge_verify` (runner `history-leg`, with
  its own `merge_verify` row), so a red or unrunnable leg gets the same disk
  guard, ENOSPC and infra-transient retry, transient-infra hold, main-health
  probe, timeout loop-breaker and task-fault reason as a red re-verify. The
  main-health probe re-runs the task's own scoped commands on bare main, not
  the leg, so a leg red that main shares is classified main-red only when
  those commands reproduce its failure signature; otherwise it blocks as a
  task fault.
  Green-tier for the same reason as the bullet above: read per gate
  evaluation, and it only decides whether one more verify runs.
- `merge_gate_history_test_command` (task 7248; default unset). The shell
  command, run from the merge worktree root, that runs exactly the gate's
  history-reading tests. Dark-factory's leg runs the `reads_git_history`
  marker per owning package;
  `tests/scripts/test_merge_gate_history_leg.py::test_every_history_reader_in_the_gate_is_accounted_for`
  fails on an unmarked reader,
  `tests/scripts/test_merge_gate_history_leg.py::test_every_test_file_importing_a_history_helper_is_accounted_for`
  on an unmarked test file importing a history-reading helper, and
  `tests/scripts/test_merge_gate_history_leg.py::test_the_leg_runs_exactly_the_roots_that_own_marked_tests`
  keeps the leg's segments on the packages that own marked tests. Every
  module's `lint_command` also runs `tests/scripts/git_history_census.py` over
  that module's gate test roots, so an unaccounted history reader, or a
  registry entry under those roots that is stale or doubles another
  accounting, fails at task verify and in the pre-commit hook rather than
  first at the merge gate;
  the throwaway-repo registry now lives at
  `tests/scripts/git_history_census.py::READS_ONLY_THROWAWAY_REPOS`. Green-tier
  for the same reason as `merge_gate_history_pure`.
- `merge_deep.*`, including `chain_cap` and `depth_table` (deep merge-ahead
  chains — see
  [§"Deep merge-ahead chains"](#deep-merge-ahead-chains-merge_deepchain_cap);
  `chain_cap` is the feature's kill switch, `0` off). Green-tier on
  purpose, for the reason the `config_key_census.*` bullet above and the
  `mem0_update.enabled` bullet below both give: a kill switch you can only
  pull by restarting the unit is not a kill switch. Enable, retune and
  kill all land on the next dispatch round.
- `plan_text_fp_gate_enabled` (task 4031 amendment gate; OFF = pre-4031
  Lever-B skip).
- `defect_tests.*` (whole submodel: `mode`, `max_plan_repairs`,
  `max_proof_replans`, `proof_timeout_secs`, `streak_threshold`,
  `test_file_pattern`). `mode` (`off` / `shadow` / `enforce`, shipped
  `shadow`) governs only the plan, proof and merge gates
  (`plans/defect-tests-prd.md` I5); `mode: off` also stops the verify test
  legs injecting `-p _df_defect_plugin`, from the next verify leg. Normative
  home: `orchestrator/src/orchestrator/defect_tests_config.py::DefectTestsConfig`.
- `flake_ledger.*` (whole submodel, task 3792): the flake-ledger health
  sweep's `enabled` kill switch, its `health_sweep_interval_secs` cadence and
  its six thresholds. Each pass reads them all, so a retune applies from the
  next pass; the service wakes on a fixed one-minute tick so that the cadence
  itself can be retuned live. See
  [§"Reading the flake ledger"](#reading-the-flake-ledger). Normative home:
  `orchestrator/src/orchestrator/config.py::FlakeLedgerConfig`.
- `verify_task_host_policy`, `verify_task_remote_modules`,
  `verify_task_remote_red_confirms_locally` and
  `verify_task_remote_cross_check_every_n` (task 6670; default `local`, which
  keeps every task verify local and writes nothing new). Read per dispatch and
  at each remote grant, so rollback is one reload to `local`. See
  [§"Remote task verifies"](#remote-task-verifies-verify_task_-task-6670).
- `pre_merge_reverify` (default `false`; task 6580, Leo ruling 2026-10-09).
  The workflow merge phase rebases the task branch onto main and submits it
  with no task-role verify: the merge gate verifies every landing (task 1724),
  so that verdict had no reader. `true` restores the advisory post-rebase
  re-verify — a rollback switch only, read at each merge attempt.
- `implementer_brief_variant` (default `whole-plan`; task 5385). `one-step`
  makes each EXECUTE iteration's implementer complete exactly one plan step:
  the iteration cap becomes the plan's item count + 3, and the implementer's
  `max_turns`/`budget_usd` are a third of its resolved route — on every
  implementer-role pass, so the amender and post-escalation resume passes are
  cut too, and per-iteration eval metrics must count EXECUTE iterations
  apart from them. An eval axis
  (`<candidate>@one-step`, `plans/live-shadow-eval-prd.md` decision 14); no
  production config sets it. Read at each brief, cap check and route.

**Red tier (restart-only — the edit is accepted into the file but has no
effect until a full restart):**

- `max_concurrent_tasks`
- `main_health_fix_reserved_slots`
- Pool sizes / `verify_runners`
- `escalation` bind host/port
- `sandbox.backend`
- `project_root`
- The merge-lane `git.*` structural fields
- `usage_cap.*` (the whole multi-account failover config, including
  `scoped_cap_models` — see [§7](#7-model-routing))

**Always read the returned `applied` / `restart_required` dispositions**
from the reload call — not just its top-level `reloaded` flag. A reload
can report success while individual fields you cared about landed in the
restart-only bucket. See `plans/config-hot-reload-prd.md` for the
authoritative allowlist.

**Fused-memory has its own, separate green tier.** Everything above is the
*orchestrator*'s (`dark-factory-orchestrator.yaml`, applied by
`mcp__escalation__reload_config`). The fused-memory server keeps a second
allowlist over `fused-memory/config/config.yaml`, applied by
`mcp__fused-memory__reload_config` — same tier discipline, different
process, different file. Do not look for one config's leaves in the
other's list. Its green tier currently covers several `reconciliation.*`
leaves (the near-dup/topic-guard knobs, `stale_run_recovery_seconds` and
the `live_workflow_max_worktree_age_hours` leaf below),
`write_triage.*`, and the in-place-update (`mem0_update.*`) and entity-mint
(`entity_mint.*`) leaves below — read
`RELOADABLE_FIELDS` in `fused-memory/src/fused_memory/config/reload.py` as
the authoritative list rather than treating this enumeration as exhaustive.
`server.*` (the bind host, the port and `recon_report_port`) is not in it, so
a bind change is restart-only in both processes (the orchestrator's
`escalation` bind host/port is red tier above), and a port held by
`fused-memory.socket` needs `scripts/restart-fused-memory.sh --rebind-socket`
([§8 Socket activation](#socket-activation-mcp-ports-survive-restarts)):

- `mem0_update.enabled` — **the kill switch for `update_memory`**, the
  in-place Mem0 amend tool. Green-tier on purpose: this is what you flip
  to stop an in-flight silent-rewrite incident, and a restart-only kill
  switch is no kill switch. Flipping it to `false` denies every caller on
  the next call, allowlisted or not.
- `mem0_update.content_amend_allowed_agent_prefixes` and
  `mem0_update.metadata_patch_allowed_agent_prefixes` — two independently
  configurable `agent_id`-prefix allowlists. The content-amend list ships
  as `['recon-stage-', 'curator-']` and the metadata-patch list as
  `['recon-stage-', 'curator-', 'link-heal-']`: `recon-stage-` admits every
  reconciliation stage agent, and `curator-` admits the interactive
  memory-consolidation sitting defined by `skills/curate-fused-memories`
  (esc-3524-1 ruling (b), promoted to an all-deployments schema default on
  2026-08-12; it deliberately holds both arms because retain-and-tag
  stamps retained peers via metadata-only patches). `link-heal-` admits the
  link-heal executor's metadata-only heals
  (`plans/write-triage-link-healing-prd.md` H1) and never content amends.
  Task 6431 (2026-11-25) moved `link-heal-` out of `config.yaml` into this
  schema default, so that change takes effect on a fused-memory restart
  (`scripts/restart-fused-memory.sh`); do not run
  `mcp__fused-memory__reload_config` between its merge and that restart. A
  reload in that window rebuilds the old in-memory two-item default, applies
  it green-tier, and drops `link-heal-` from the live metadata arm until the
  next restart (fail-closed: link-heal writes are refused with
  `Mem0UpdateNotAuthorized`). The lists are separate
  because the arms carry different risk: widening
  **`metadata_patch_allowed_agent_prefixes` alone** remains the supported
  way to admit a new interactive tagging flow without granting anyone
  content-amend authority. A mistagged record is cheap to notice and cheap
  to correct; a silent content rewrite is neither. (`agent_id` is
  self-reported, so this is a misuse deterrent for cooperating callers,
  not a security boundary.)
- `mem0_update.agent_prefix_sanctioned_use` — the prefix-to-role map. A
  `Mem0UpdateNotAuthorized` refusal renders, for each prefix on the
  refusing arm's list, the role that prefix declares, together with the
  norm: adopt a prefix only if you are that role, and a caller refused in
  the middle of other work escalates rather than renaming itself. A listed
  prefix with no entry renders as undocumented ("do not adopt it").
  Documenting a prefix here is part of widening either list. The shipped
  default (`Mem0UpdateConfig.agent_prefix_sanctioned_use`) documents every
  prefix on either default allowlist; a YAML value replaces that map
  wholesale, so restate every entry. Green-tier,
  reloaded as one atomic leaf. This makes the norm legible, not the gate
  enforceable: `agent_id` stays self-reported, and the storm alarm below
  remains the backstop.
- `mem0_update.storm_threshold` and `mem0_update.storm_window_seconds` —
  the content-amend burst alarm (escalates, never blocks; metadata-only
  calls do not count toward it). Genuinely reload-safe because the shared
  `StormCounter` takes both values per `record()` call rather than
  capturing them at construction.
- `entity_mint.enabled` — **the kill switch for `ensure_entity_node`**, the
  MCP tool that mints a Graphiti Entity node (task 4932). Green-tier for the
  reason the `mem0_update.enabled` bullet above gives. Flipping it to
  `false` denies EVERY caller on the very next call, allowlisted prefix or
  not, with no restart: this is the knob for a runaway-mint incident.
  Shipped default `true`.
- `entity_mint.allowed_agent_prefixes` — the `agent_id`-prefix allowlist
  for minting, shipped as `['recon-stage-', 'curator-']`. Widening it on a
  running server is the supported way to admit a new repair flow.
  (`agent_id` is self-reported, so this is a misuse deterrent for
  cooperating callers, not a security boundary.)
- `entity_mint.storm_threshold` and `entity_mint.storm_window_seconds` —
  the mint burst alarm (defaults: 10 mints by one `agent_id` in one project
  within 3600 s). It escalates and never blocks: crossing it files an
  `entity_mint_storm` escalation, and minting is not halted while that
  escalation is open. Resolves and refusals do not count toward it.
  Reload-safe for the same per-`record()` reason as the `mem0_update` storm
  leaves above.
- `identity_lock.acquire_timeout_seconds` — the bound (default 5.0 s) on the
  wait for the per-`group_id` write-identity lock, taken by `merge_entities`,
  `rename_entity`, `delete_entity`, `reassign_edge`, `ensure_entity_node` and
  the cross-graph moves. On expiry an MCP tool returns an `IdentityLockBusy`
  refusal naming the group and changes nothing. The cross-graph moves, which
  scripts call in-process, raise `IdentityLockBusy` before touching any graph.
  Read per call, so a reload applies from the next call.
- `reconciliation.live_workflow_max_worktree_age_hours` — the age (default
  168 h, 7 days) past which a registered task worktree whose branch has no
  recent own commit counts as stale (task 4341). Staleness downgrades
  `is_live` when the project lock is not live-evidence for the task, so this
  knob moves recon write-guard rejections (`recon_write_policy` Gate 2),
  stranded-escalation eligibility (the harness integrity gate) and the rows
  of the Stage 1/2 Live-Workflow Signals section. The incident move: set it
  to `null` in `fused-memory/config/config.yaml` to disable the gate, or
  raise it to retune, then run `mcp__fused-memory__reload_config` and read
  `applied`. No restart is needed: every reader takes the leaf per call. A
  non-positive value is rejected; `null` is the one way to disable.
- `consolidation_auto.*` — the adjudicated auto-consolidation executor
  (`plans/consolidation-adjudicator-prd.md`). `enabled` is **the kill
  switch**: `false` stops its writes within one cycle. Removing a project
  from `enabled_projects` also stops its adjudicator calls. Both are green
  tier through `mcp__fused-memory__reload_config`; read `applied`.
  - The newest Stage 1 cycle summary reports the project's mode as
    `auto_consolidation_mode`: `unstaged`, `uncalibrated`, `dry_run` or
    `live`. The switches are
    `fused-memory/src/fused_memory/reconciliation/consolidation_auto_switches.py::resolve_switches`
    and the PRD's K4 table; read them there.
  - To read what it did or refused:
    `python scripts/report_auto_consolidations.py [--run-id R | --since T] [--json]`.
    It runs read-only from any worktree. Exit 0 means rows were listed, 2
    none, 3 an unreadable ledger. "no producer has written here" means the
    executor or calibration has never written for that project. `--json`
    adds what the adjudicator was shown.
  - `--revert <ledger_key>` undoes one execution, with the key copied from
    the watcher record's detail. It works while `enabled` is false.
  - `adjudicator_calibration_failed`: the executor is off for every project
    until the adjudicator identity changes. Someone with model access revises
    the prompt on the dev split and ships a new identity, which calibrates
    afresh (PRD K5).
  - `adjudicator_calibration_stalled`: three runs in a row ended inconclusive
    or crashed, so calibration backs off for 24 h. Check provider
    reachability; it retries by itself.
  - The other blocking findings the recon watcher hands you.
    `adjudicator_unreachable`: three Stage 1 cycles tried the adjudicator
    and got no verdict, so check provider reachability.
    `adjudicator_eval_set_invalid`: the packaged eval set differs from its
    pinned sha, and the executor is skipped until it matches.
    `store_inconsistent`: the store, not the proposal, is wrong about the
    topic's canonicals; repair them in a `/curate-fused-memories` sitting.
    `refusal_streak`: one topic was refused `refusal_streak_threshold` times
    in a row; read its rows to judge whether the cluster or Stage 1's
    re-proposal is wrong. `closure_failed_revert_failed`: run `--revert`
    on the record's `ledger_key`.

A full restart is expensive by comparison: a graceful stop (SIGTERM, up to
90s before SIGKILL) cancels in-flight agent tasks and verify suites, then
the cold start pays a warm-lane reseed, a module-tagger pass, and up to a
few minutes waiting on fused-memory to answer. For a pure tuning-knob
change, reload buys you all of that for free — reserve a restart for
red-tier changes.

---

## 6a. Unknown-config-key census

`OrchestratorConfig` uses pydantic `extra='ignore'`, which **discards
unknown keys before validation** — on the top-level model *and* on every
nested one. A misplaced key is therefore accepted silently, with no error
and no log line. On 2026-07-22 a top-level `spare_warm_lanes: 8` in a
project YAML did nothing for three weeks for exactly this reason: the
field lives on `git.`, so the top-level spelling was dropped.

Pydantic can never detect this itself (it never sees the dropped keys), so
a **separate raw-YAML-vs-model pass** walks the project config and reports
keys with no matching model field. It runs in three places, all off the
same single walk:

- **at startup** — a clean census resolves any prior escalation; a dirty
  one files a born-at-L2 (`critical`, `agent_role`
  `orchestrator-config-key-guard`), deduped on the unknown-key-set
  signature so an unchanged key-set files exactly once;
- **on `reload_config`** — the report carries `unknown_config_keys` and
  `ignored_config_keys`, and files/self-heals the L2 symmetrically with
  startup;
- **offline**, via the gate below.

### The offline gate

```bash
uv run --project orchestrator orchestrator check-config \
    --config /path/to/dark-factory-orchestrator.yaml
```

Exit codes:

| Code | Meaning |
|---|---|
| **0** | No unknown keys and no *hard* ignore-entry findings. Excused keys and **advisory** findings are still listed — they are exit-neutral. A legitimately **empty** project YAML (meaning "use all defaults") is a clean result and lands here. |
| **1** | At least one genuinely-unknown key, **or** the file could not be read or parsed *at all*. **Dominates 2** when both are present, so the two signals stay distinguishable to a caller. |
| **2** | No unknown keys, but at least one **hard** ignore-entry finding (see *Auditing the reasons* below). |

The unparseable half of exit **1** covers malformed YAML, a directory, an
unreadable file (permission-denied, or bytes that are not valid UTF-8), and
a top-level document that is not a mapping. A census of nothing is not a
clean census, so the gate refuses to print `OK` and instead names the file
and the underlying fault (a YAML error renders line and column). It returns
there **before** the excused-key listing and the ignore-entry audit alike —
both are vacuous for a file that was never parsed.

It calls the census directly rather than building a validated config, so it
still reports phantom keys when the config has an unrelated value-level
validation error that a full load would raise on first.

That fail-closed behaviour is what makes "Verify with `check-config`
first" (under [Clearing the escalation](#clearing-the-escalation), below)
trustworthy: the gate speaks for a config only when it actually inspected
one.

Each unknown key may carry a placement hint (`→ did you mean
git.spare_warm_lanes?`). **Hints are advisory**: a hint is a *name* match
against the model tree and can be a coincidental collision. Confirm the
key is really misplaced before moving it — see the worked example below
for a case where following the hint would take the unit down.

### Excusing an intentional key

A project YAML may legitimately carry keys for **non-orchestrator**
consumers — knobs the project's own scripts read. Those must not be
deleted, and must not file a permanent L2. Two opt-outs, both classified
at the same point in the walk:

| Opt-out | Scope | Use for |
|---|---|---|
| Reserved `x_` / `x-` name prefix | any depth, case-insensitive, no config ceremony | **new** non-orchestrator knobs — mirrors the task-metadata Tier-C `x_` namespace in `docs/task-authoring.md` |
| `config_key_census.ignore` | dotted paths in the same YAML, fnmatch globs | **existing** key names other tooling already greps for, where renaming would be a breaking change |

An ignore entry is an **assertion** that some non-orchestrator consumer
reads the key, so it must carry a `reason:` naming that consumer:

```yaml
config_key_census:
  ignore:
    - path: 'cpu_governance.*'      # `*` spans dots → whole namespace
      reason: read verbatim by scripts/cpu-governed-exec.sh
    - path: 'warm_lane_pool'        # top-level dict key — MUST be exact
      reason: temporary — pending #5908, which deletes this entry
    - 'fairness.scheduler_v2'       # bare form: accepted, reports as debt
```

> **fnmatch trap:** `<name>.*` does **not** match the bare parent key
> `<name>`. Opting out a top-level dict key requires listing it exactly.
> Getting this wrong leaves the L2 firing.

> **Order matters:** matching is **first-match-wins**, so a specific entry
> listed before a broad glob keeps its own reason.

Excused keys are **listed by `check-config`** with both their
classification label (`reserved prefix` / `config_key_census.ignore`) and
the operator `reason:` you wrote — or an explicit `no reason given
(undocumented debt)` marker when there is none — and reported as
`ignored_config_keys` by `reload_config` (the reason travels as `note`), so
an over-broad glob stays auditable instead of becoming an invisible blind
spot.

### Auditing the reasons

A bare-string entry is an **unfalsifiable** claim: nothing re-checks it, and
the grammar cannot express "temporary, until task X lands". `check-config`
therefore grades every reason. The citation grammar and this taxonomy are
adopted from reify's `docs/prds/reify-audit-ptodo-detector.md` §8 rather
than invented separately; `skills/review-briefing/SKILL.md` states the same
invariant in prose.

The canonical citation form is **`#NNNN`**, strictly.

| Kind | Trigger | Severity |
|---|---|---|
| `unreasoned` | bare string, or a blank `reason:` | advisory |
| `malformed-cite` | only a non-canonical form (`task 5908`, `task-5`) | advisory |
| `unknown-id` | `#NNNN` parses but the id is absent from the task DB | advisory |
| `parked-on-anchor` | cited task is non-terminal but `metadata.do_not_complete` | advisory |
| `self-refuting` | the reason names dark-factory / the orchestrator / `OrchestratorConfig` as the consumer | **hard** |
| `missing-cite` | not-yet-landed prose (`pending`, `until … lands`, `will be …`) with no `#NNNN` | **hard** |
| `orphaned` | every cited task has closed (`done` / `cancelled`) | **hard** |

Advisory kinds are exit-neutral **by design**: the grandfathered bare
entries surface as visible debt without turning a currently-green config
red on upgrade, and a task-DB sync artifact (`unknown-id`) can never
hard-fail a gate.

**Why `self-refuting` is rejected outright.** dark-factory owns the schema,
so a key dark-factory consumed would be a *field on the model*, hence
classified `known`, hence never in need of an ignore entry. Membership in
the ignore list therefore **proves** dark-factory does not read the key —
an entry claiming otherwise is wrong by construction. The remedy is the
schema-field route: add the key to the model, don't excuse it. This is the
check that *could* have caught reify's `cpu_governance.DF_AGENT_CPU_GOVERN`
weeks before the outage was found by hand — but only under two conditions
that do not hold today: the reasoned form would have to be **mandatory**
(that entry is a bare string, so as shipped it grades `unreasoned`, advisory,
and nothing else), and its author would have to have written a reason that
names dark-factory as the consumer. The grader reads the `reason:` prose
only — never the key name — so a `DF_`-prefixed key is never itself the
evidence.

**Why an orphaned citation is its own diagnostic** (and exit **2**) rather
than being reclassified as an `unknown` key: reclassifying would wire an
unrelated task-status change into a gate that can hard-fail orchestrator
startup, and would make the census signature non-deterministic w.r.t. the
YAML — the same file would produce different signatures on different days,
re-filing the L2 as statuses move. The census stays a **pure function of
the config file**; the born-at-L2 stays keyed on unknown keys alone.

**When the task DB is unavailable** — no `project_root`, or a machine
without that project's `.taskmaster/tasks/tasks.db`, which is the normal
case when linting another project's YAML — the liveness kinds
(`orphaned` / `unknown-id` / `parked-on-anchor`) simply **do not fire**,
while the structural kinds are still reported in full. Absence means
"cannot know", never "clean"; a breadcrumb names the path that was looked
for. The audit is loudest where it knows most, never where it knows least.

`load_config` logs a WARNING for **hard** findings on every startup and
every hot-reload. Advisory findings are deliberately not logged there — a
warning that always fires is one operators learn to ignore.

### The sanctioned alternative: `verify_env`

Before adding an ignore entry at all, check whether the value belongs in
`verify_env:`. It is a **dict DATA field**, so `_walk_unknown_keys`
deliberately does not descend into it — arbitrary keys there are operator
data, never phantom keys. A value a project wants handed to
framework-spawned processes belongs there rather than as a bespoke
top-level key that then needs excusing. reify already carries ~10 custom
keys under `verify_env:` with no census entries and no noise.

### Worked example: a mixed-consumer namespace

`reify`'s config puts reify-owned knobs in the *same YAML blocks* as real
model fields — `cpu_governance.enabled` is an `OrchestratorConfig` field,
while its siblings `cpu_governance.weights` / `agent_admit` /
`DF_AGENT_CPU_GOVERN` / `fleet_load_detector` are read verbatim by
`scripts/cpu-governed-exec.sh` and friends. Same for
`fairness.skip_threshold` (model) vs `fairness.scheduler_v2` (reify).

Its top-level `warm_lane_pool:` is the cautionary case: the census hints at
`git.warm_lane_pool`, but that field is a **`bool`** and reify already sets
it correctly — the top-level key is an unrelated reify-owned *dict*.
Following the hint would feed a dict to a bool field and hard-fail config
validation, taking the unit down. It belongs in the allowlist (listed
exactly), not moved.

Its five entries are all still the **bare** form, so `check-config` reports
them as `unreasoned` debt (advisory — exit stays 0). That cleanup is owned
by reify task **#5908**, which deletes `cpu_governance.DF_AGENT_CPU_GOVERN`
outright — the entry asserted dark-factory did not read the key while it
was added in the expectation that it would, which is what made the
CPU-governance outage permanent and silent — and gives the remaining
`cpu_governance.*` entries real reasons. dark-factory ships the mechanism
only; it does not edit reify's YAML.

### Clearing the escalation

Fix the config — move/remove a genuinely misplaced key, or excuse an
intentional one — then **restart, or hot-reload** (`config_key_census.*`
is green-tier, see [§6](#6-config-reload-vs-restart)). Either path re-runs
the census, and an empty census **auto-resolves** the pending L2; no manual
resolve is needed. Verify with `check-config` first.

**Scope:** the census walks the **top-level project config only**.
`defaults.yaml` is version-controlled and trusted, and the per-package
`orchestrator.yaml` files found by module discovery are not censused —
a typo in one of those is still silently dropped. Extending the walk to
module configs is a known follow-up, not an oversight.

---

## 7. Model routing

The orchestrator resolves `(model, effort, budget_usd, max_turns)` for
every LLM invocation through one layered resolver
(`orchestrator.routing.resolve_route`). This section is the operator-facing
`routing.*` config surface; the task-author knob
(`metadata.model_overrides`, set per task) is documented in
[docs/task-authoring.md](docs/task-authoring.md).

### Config block (`routing.*`)

```yaml
routing:
  allowed_models: [haiku, sonnet, opus]   # fail-fast admission list
  ladder: [haiku, sonnet, opus]           # weakest -> strongest, for "+N" bumps
  per_model_daily_ceiling_usd: {}         # optional per-model trailing-24h USD ceiling
  rules: []                               # ordered policy table, first match wins
```

- **`allowed_models`** — the fail-fast admission list every claude-backend
  role's configured model, and `unblock_auto.model`, is validated against.
  A model string outside this list raises a validation error at config
  load or reload. Defaults to `haiku`, `sonnet`, `opus`.
- **`ladder`** — models ordered weakest → strongest; consulted **only**
  for a policy rule's ladder-relative `"+N"` bump. A bump clamps at the top
  of the ladder; a model absent from `ladder` can't be bumped from.
- **`per_model_daily_ceiling_usd`** — optional per-model trailing-24h USD
  spend ceiling. Empty by default (no ceiling check, no extra cost-store
  read).
- **`rules`** — the ordered policy-rule table, first match wins. Empty in
  the base schema; any shipped default rule lives in the orchestrator's
  own defaults file so it can be retuned without a code change.

### Closed condition/override vocabulary

Each rule is `{id, match, set}`. Both `match` and `set` reject unrecognized
keys — a typo in a rule raises a structured error at load time or reload
time, rather than silently matching nothing (or everything).

`match` (all optional; a rule matches iff every condition it sets holds):

| Condition | Matches when |
|---|---|
| `role` | The invoking role is a member of this list |
| `task_complexity` | `task_metadata['complexity']` equals this value |
| `task_priority` | `task_metadata['priority']` equals this value — **caveat:** this reads `metadata['priority']`, not the task's top-level `priority` field; you must populate `metadata['priority']` explicitly for this condition to ever fire |
| `plan_min_steps` | The task's plan has at least this many steps (a task with no plan yet fails this and the other plan conditions) |
| `plan_min_modules` | The plan touches at least this many modules |
| `module_prefix` | At least one plan module path starts with this string |
| `min_routing_tier` | The task's persisted routing-tier counter is at least this value |
| `min_dispatch_count` | The task's dispatch count is at least this value |
| `simple_saturated` | The task's routing metadata's `simple_saturated` flag equals this bool |
| `split` | `{salt, buckets, bucket}`: the task is in arm `bucket` of a `buckets`-way split keyed on a salted sha256 of its task id (`shared/src/shared/routing_split.py::split_bucket`); an invocation with no task id is in no arm. `buckets >= 2` and `0 <= bucket < buckets` are checked at load and reload. The arm is not recorded on the event: it is recomputed from (salt, task id) |

`set` (all optional — a rule may set any subset; unset fields fall through
to the next-lower layer):

| Field | Notes |
|---|---|
| `model` | Absolute model string, or ladder-relative `"+N"` |
| `effort` | Reasoning effort |
| `budget_usd` | Per-invocation USD budget |
| `max_turns` | Per-invocation turn cap |

### Layered precedence

Resolved highest-precedence first; `effort`/`budget_usd`/`max_turns` are
each resolved independently from the highest layer that specifies them:

1. **Per-task model pin** — a task's `metadata.model_overrides[role]`, if
   set (see [docs/task-authoring.md](docs/task-authoring.md)). Sets
   `model` only.
2. **Policy rule** — the first matching rule in `routing.rules`.
3. **Config** — the role's configured `models` / `budgets` / `max_turns` /
   `effort`.
4. **Role default** — the role's own built-in defaults. Always available
   and unconditional — the resolver never raises, because this layer is
   never subject to the fail-safe validation below.

### Fail-safe validation

Whenever a higher layer would set `model`, the candidate is checked
against `routing.allowed_models` and `per_model_daily_ceiling_usd`. On
failure, that layer's model assignment is skipped — the next-lower layer's
already-validated model is kept — and a reason string
(`model-not-in-allowlist`, `model-ceiling-exhausted`, or
`model-capacity-exhausted` — see below) is recorded on the routing
decision. **A dispatch is never blocked by a routing misconfiguration.**
This validation applies only to claude-backend roles.

### Model-scoped account caps (`usage_cap.scoped_cap_models`)

`usage_cap.scoped_cap_models` (default `['claude-fable-5']`) gives the
multi-account usage gate a per-(account, model) cap dimension layered on
top of its existing per-account failover. An invocation's *scope* is its
model string if that string is in `scoped_cap_models`, else "general".
Setting `scoped_cap_models: []` is the kill switch — no scope state is
ever allocated and the gate behaves exactly like the pre-scope gate.

- A cap hit on a scoped invocation marks only that account's scope — the
  account-level state is untouched, so it keeps serving general-scope
  invocations normally.
- **Scoped failover:** an invocation in scope `m` skips any account whose
  scope `m` is capped (and not yet past its `resets_at`), landing on an
  account with headroom in that scope; the resulting `failover` cost event
  carries `scope: m` in its details.
- An account-level cap (or auth failure) excludes that account for
  **every** scope; a scope cap excludes only that one scope.
- If every account is capped for a given scope, a caller in that scope
  waits on its own wake mechanism (or the routing resolver degrades per
  the fail-safe rule above) — it never freezes the fleet's general
  dispatch.

`usage_cap.*` (including this field) is **restart-tier**, not
hot-reloadable — see [§6](#6-config-reload-vs-restart).

### Observability

Every resolved invocation emits a `routing_decision` event (model, effort,
budget, turns, which layer set the model, which rule matched, any
rejections) and mirrors the latest decision onto the task's own
`metadata.routing` — a bounded history (last 5), a routing-tier counter,
and a `simple_saturated` flag. The event row's `phase` column carries the
workflow phase the invocation ran in (the live phase inside a task
workflow, `escalated` for steward and triage, `blocked` for unblock_auto),
so a per-role cap or cost cohort splits by phase from `runs.db` alone; it
is NULL for the project-level deep_reviewer and the batch module_tagger.
In-workflow roles, the steward and unblock_auto also emit an
`invocation_end` row with the same phase. Triage emits none, and its
`routing_decision` row is written before the lifetime-budget check, so the
row also exists when that check skips the triage. Today this is
what you read directly (`routing_decision` events, `metadata.routing` per
task), alongside the per-(model×role) rollup described below.

### Adaptive-routing and experiment substrate

The resolver's `min_routing_tier` and `simple_saturated` match conditions,
ladder-relative bumps and the `metadata.routing` counters are all driven
automatically on main:

- **Retry-tier increment.** A terminal failure bumps the task's routing tier
  (`orchestrator/src/orchestrator/harness.py::_maybe_bump_routing_tier`), and
  the `retry-tier-up` rule, kept last in the rule list, moves the retry of an
  implementer, debugger or architect up the ladder.
- **Simple-saturated stamp.** A `complexity=simple` task whose SIMPLE_TASK dispatch
  exhausts its turn cap is stamped `simple_saturated` automatically
  (`orchestrator/src/orchestrator/workflow.py::_stamp_simple_saturated`); its
  later dispatches take the full architect path, and the
  `simple-saturated-full-path` rule routes that architect to `opus`.
- **Models beyond `haiku`/`sonnet`/`opus`.** dark-factory's `allowed_models`
  admits `claude-fable-5-1`, capped by a `per_model_daily_ceiling_usd`.
- **Per-(model×role) rollup.**
  `orchestrator/src/orchestrator/digest.py::model_role_rollup` aggregates
  invocation count, done, blocked and cap-hit rates, cost and cost-per-done
  for each (model, role) cell, plus per-role turn-cap saturation. The digest
  renders it, and the dashboard serves it as the `by_model_role` block of
  `GET /api/v2/dashboard/costs`, drawn on the overview tab.

**What the rollup does and does not attribute.** It counts per invocation: one
row per invocation, joined to its run's `task_results` outcome, so a task's
done or blocked outcome is credited to every role (and model) that touched
that run, not only the one that decided it. It carries no plan-size covariate:
a cell holding mostly large plans reads worse than one holding small ones
regardless of the model. Read it as a descriptive cost and outcome table, not
as a causal comparison of models.

The `split` condition (see the condition table above) is the experiment
substrate on main: it assigns tasks to arms deterministically. Its reader,
`scripts/routing_experiment_readout.py`, is not on main yet; task 8374 adds
it. That script computes per-task, per-arm metrics (with the plan-size
covariates the rollup lacks) across every project ledger. Once it lands,
compare arms with the readout, not the rollup.

---

## 8. Fleet redeploy & watchdog

**Cadence: 72 hours (Leo, 2026-10-19).** The merge-landed coordinator's
window is 72h (`orchestrator_restart_min_interval_secs: 259200`), not the
8h it was: at 8h every boundary's drained restart cancelled all in-flight
workflows. On this host the watchdog's staleness tier is also 72h, through
the drop-in `orchestrator-watchdog.service.d/72h-restart-cadence.conf`
(the committed unit still says 24h). When landed code must go live sooner,
file an explicit deploy task (`task_kind='deterministic'`, `before_done`
`scripts/restart-all-orchestrators.sh --drain`, as tasks 2776/5049/7175 do)
rather than waiting for the window. Where the text below gives the
orchestrator fleet's window as 8h, read 72h; fused-memory's own window is
still 8h.

Three restart mechanisms act on the orchestrator fleet. They're
deliberately kept orthogonal — don't conflate them when debugging a
restart:

- **Liveness = brokenness.** `main()`'s pass over the **`WATCHED`
  orchestrator units** revives a dead unit on either of two signals. It is
  capped to one revive per unit per `ORCH_LIVENESS_RESTART_MIN_INTERVAL_SECS`
  (900s), on per-unit clocks under `data/orchestrator/liveness-restart/`, and
  the one cap covers both signals. It is not gated by any fleet-wide clock and
  never stamps one. The port-probe signal (wedged or port-down) is
  unchanged. Under systemd socket activation each unit's escalation port is
  held by its own `.socket` unit, so it can keep reading LISTEN across a
  dead service; `main()` therefore also asks systemd's ActiveState
  (`_unit_active_state()`) whenever the port IS up, and revives on
  `inactive`/`failed` (`UNIT_DEAD_ACTIVE_STATES`) exactly as it would a down
  port — a transitional state (`activating`/`deactivating`/`reloading`) is
  never treated as dead, since a unit mid-restart can take up to 90s to
  settle. Reviving no longer calls `systemctl stop`: `restart_unit()` is
  `reset-failed` (targeting the unit AND its `.socket` sibling) then
  `restart --no-block`, so a revive never closes a socket-activated unit's
  listening socket out from under an open MCP connection. A single
  wedged-unit revive is not a fleet deploy. A unit in
  `Result=start-limit-hit` is **not** revived: no `reset-failed`, no restart.
  It stays down with its crash-loop page open (see "Crash loop" below). The
  cap is sized so a unit that dies again straight after each revive is revived
  at most four times an hour, not once per 60s tick, while a genuinely wedged
  unit still waits at most 15 minutes after an earlier revive. This cap and
  the start-limit-hit hold are scoped to those units: `fused-memory.service`
  is deliberately kept out of `WATCHED` and has had its own streak-gated,
  rate-capped liveness pass since task 3764 — see
  [fused-memory liveness revive](#fused-memory-liveness-revive) below.
- **Staleness = a scheduled fleet deploy.** The watchdog's staleness pass
  is the backstop: *intended* to cap the fleet at one redeploy per 72 hours
  (`orchestrator_restart_min_interval_secs`, default 259200) via a shared
  clock file (`data/orchestrator/last_redeploy_orchestrator.json`) — see
  the correction below for why that cap does not currently hold,
  delegating the actual restart to
  `scripts/restart-all-orchestrators.sh --drain` — a two-stage drain (task
  5371, see [Reading a drain](#reading-a-drain)) that, unit by unit as the
  sweep reaches it, halts that unit's merge admission and holds its restart
  while one of its merge verifies is in flight on any host, until it ends or
  passes its own deadline (a per-unit cap and a sweep-wide ceiling bound the
  wait). Units still on pre-5371 code, and units that refuse the request, keep
  the legacy merge-idle gate: defer while busy, then force-restart after
  `ORCH_RESTART_FORCE_FIRE_AFTER_SECS` (10 minutes, the settled default of
  that legacy gate; it was 75 minutes until 2026-08-26, and the script's
  sweep-wide verify ceiling is derived counting it). The script stamps the clock only
  once the restart is fully verified (the script exits 0). Note this env
  knob is a *different* setting from the coordinator's
  `orchestrator_restart_force_fire_after_secs` config field below, despite
  the near-identical name — one bounds a per-unit drain wait inside the
  script, the other bounds how long the coordinator stays pending before
  it force-fires. Separately, the backstop holds a 30-minute head start
  AFTER the 8h window opens before it will act, so the event-driven
  coordinator gets first refusal at each boundary (task 4754). Neither
  force-fire setting above is that head start.
- **Coordinator = the polite, event-driven trigger for that same deploy.**
  It fires on a clean idle window, or force-fires after
  `orchestrator_restart_force_fire_after_secs` (default 4500s / 75 min) of
  eligibility — bypassing the idle/debounce gates — but honors the same
  shared 8-hour clock. Since task 5371 it passes `--drain` too (it is still
  disabled by config until task 5020).

**Crash loop (task 8270).** On every tick `main()` reads
`systemctl --user show -p NRestarts,Result` for every `WATCHED` unit before
the enabled and startup-grace gates, because the grace window is what hid the
2026-10-26 loop. Disabled units are sampled too. The samples are kept in
`data/orchestrator/watchdog-restart-rate.json`. The watchdog files one
born-at-L2 `critical` escalation, task `orchestrator-crash-loop-<unit>`
(agent role `orchestrator-watchdog`, category `infra_issue`), into
dark-factory's `data/escalations` via `escalation submit` when either holds:

- NRestarts grew by at least `ORCH_RESTART_RATE_ALARM_COUNT` (5) within
  `ORCH_RESTART_RATE_ALARM_WINDOW_SECS` (1800s);
- systemd reports `Result=start-limit-hit`.

NRestarts counts only `Restart=` restarts, and any manual start (a watchdog
revive, a sweep) resets it to 0. The growth count therefore adds the new value
whenever the counter drops, rather than taking a plain difference. At most one
page attempt is made per window per unit, whichever kind. A start-limit-hit
episode counts as paged only once `escalation submit` has succeeded, so a
failed submit of either kind retries at window cadence until it lands. This
matters because one fault can do both at once: an import error under
`escalation/` or a broken workspace venv can crash-loop the orchestrators and
break the submit. The unit stays down meanwhile, so the retry is the only
path to a page. Once a start-limit-hit page has landed, no further one is
filed until the unit leaves start-limit-hit. To find the cause, read
`journalctl --user -u <unit>`, then the project's runs.db `exit_reason` /
`startup_completed_at` columns (startup-hardening task γ). Once the cause is fixed, restore the unit with
`systemctl --user reset-failed <unit> && systemctl --user start <unit>`.
`WATCHED` is the detector's unit set; the `--report` RESTARTS column covers
every running orchestrator unit. Code:
`scripts/_watchdog_crash_loop.py::crash_loop_pass`; the reader is
`scripts/orchestrator-watchdog.py::_unit_restart_status`.

Env knobs for the crash-loop detector and the orchestrator revive cap. All
are read with a fallback, so a typo'd value cannot crash the oneshot watchdog:

| var | default | meaning of `<=0` |
|---|---|---|
| `ORCH_RESTART_RATE_ALARM_COUNT` | `5` | **Clamped to >=1.** `0` would page every unit on zero growth. |
| `ORCH_RESTART_RATE_ALARM_WINDOW_SECS` | `1800` | **Clamped to >=1.** Also the one-page-per-unit dedup window. |
| `ORCH_LIVENESS_RESTART_MIN_INTERVAL_SECS` | `900` | Disables the per-unit revive cap, without even reading the clock. |
| `ORCH_RESTART_RATE_STATE` | `data/orchestrator/watchdog-restart-rate.json` | Path override for the detector's samples (not a duration). |
| `ORCH_CRASH_LOOP_QUEUE_DIR` | `data/escalations` | Path override for the queue pages are filed into (not a duration). |
| `ORCH_LIVENESS_RESTART_CLOCK_DIR` | `data/orchestrator/liveness-restart` | Path override for the per-unit revive clocks (not a duration). |
| `ORCH_WATCHDOG_UV_BIN` | `/home/leo/.local/bin/uv` | The uv that runs `escalation submit`. Absolute, because the watchdog unit sets no PATH. |

**Module-removal fast path (task 7198).** A watched commit that deletes or
renames a `.py` module under `orchestrator/src`, `escalation/src` or
`shared/src` arms a `ModuleNotFoundError` in every running orchestrator that
started before it and imports it lazily (the 2026-10-17 `merge_disposition`
incident, task 7098). Once `ORCH_MODULE_REMOVAL_GRACE_SECS` (default 600s) has
passed since the first such commit landed on main after the oldest running,
enabled orchestrator unit started, the staleness backstop waives its
min-interval, head start and commit grace and delegates the same
`restart-all-orchestrators.sh --drain` sweep. The anchor is that unit's start,
not the deploy clock: the clock is stamped when a sweep finishes, so a removal
landing mid-sweep would predate it while units restarted earlier still run the
old callers. A held fleet lease still blocks it, and a failed probe logs a
WARNING (throttled like the skip lines) and waives nothing. Turning a module
into a package (`foo.py` to `foo/__init__.py`) also reads as a removal and
costs one early redeploy. Journal signature: `delegating fleet-wide
module-removal redeploy`. Code:
`scripts/orchestrator-watchdog.py::_due_module_removals`; the git probe is
`scripts/_watched_module_removals.py::removals_since`.

Both staleness and the coordinator invoke the same
`restart-all-orchestrators.sh` chokepoint, so **clock-stamping** is defined
once: the script is the sole on-disk writer of the shared clock, and only on
its all-units-verified-fresh exit-0 path.

**What a clock file contains.** The stamp is
`{ts, iso, source, pytest_session}`. `ts` (integer epoch) is the only field
any reader extracts; `iso` is the same instant rendered for a human. The two
provenance fields are for triage:

- `source` — which writer stamped it, `restart-all-orchestrators.sh` or
  `orchestrator-watchdog.py`.
- `pytest_session` — empty for every genuine deploy. It is non-empty ONLY
  when a pytest session was an ancestor of the write, i.e. a test suite
  falsified a real clock. A non-empty value in a clock file on this machine
  means the 8h staleness backstop was disarmed by a test, not by a deploy.

**Triage: a deploy-clock message in a verify or merge-lane run.** A
`DeployClockRedeployWarning` means a real redeploy stamped a protected clock
while that run was in flight — the branch is not at fault and no action is
needed. A run that still ERRORs at teardown with `falsified a REAL deploy
clock` is either a genuine test-side falsification or an unattributable
(provenance-free) write; the message's `Attribution:` line names which.
`df_pytest_isolation.py::deploy_clock_change_report` is the authority on both
verdicts and on why the two are told apart the way they are.

**Drain behavior is NOT defined once, and the two tiers CAN both redeploy
inside one 8-hour window.** Two corrections measured 2026-08-24/25:

- Historical, fixed by task 5371: only the staleness backstop passed
  `--drain`. The coordinator invoked the script with no arguments
  (`script_args=[]`), so it restarted a mid-merge unit with no drain gate at
  all (the transient units' command lines showed it:
  `orch-fleet-staleness-redeploy.service` carried `--drain`,
  `orch-selfrestart-on-merge-N.service` did not). Both tiers now pass it, from
  one definition in
  `orchestrator/src/orchestrator/harness.py::Harness._build_orchestrator_restart_coordinator`.
- Because the clock is stamped only when a sweep *completes*, a long sweep
  leaves the clock reading the previous deploy for its whole duration, and any
  other tier's min-interval check then legitimately passes. At the time (before
  5371's verify-aware drain), with one unit stuck
  reporting `merge_idle:false`, sweeps ran ~81 minutes and the fleet was
  redeployed twice per window — dark_factory runs of 1.26h / 0.92h / 1.33h.
  Task **4754** has since landed the head-start half: both staleness tiers now
  hold their 30-minute head start until *after* their own min-interval
  expires, so the backstop no longer wins the boundary race purely on poll
  cadence.
- Task **4755** landed the other half — an **in-flight lease**, the state the
  clock structurally cannot carry. `scripts/restart-all-orchestrators.sh`
  writes `data/orchestrator/fleet_redeploy_lease.json` at sweep start,
  advances its `current_unit` as it works, and removes it on every catchable
  exit path (success, verify failure, no-units, a trapped SIGTERM/SIGINT).
  Three readers honor it: the staleness backstop and the merge-landed
  coordinator both stand down while it is held, and the liveness probe skips
  its restart for `current_unit` **only** — so a genuinely wedged *other* unit
  is still revived immediately. A lease counts as held only while its recorded
  pid is alive **and** it is younger than
  `orchestrator_restart_lease_max_age_secs` (14400s since task 5371), so a SIGKILLed sweep —
  the one exit no trap can catch — costs at most one delayed window rather
  than wedging the fleet.

  **Still not guaranteed.** The lease max-age is fixed, and a `--drain` sweep
  is kept inside it by the sweep-wide verify-wait ceiling, whose default is
  derived to fit under it in one place:
  `scripts/restart-all-orchestrators.sh::DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS`.
  One residual remains: a unit that never acknowledges its drain request while
  merge-busy (pre-5371 code, a refused request, or an unwritable request)
  waits out its busy grace after the ceiling, and enough of them overrun the
  lease. A sweep that overruns it loses its lease mid-sweep and degrades to
  exactly the pre-4755 collision. And the
  **fused-memory tier has no lease at all** — `fused_memory_staleness_pass`
  can still collide with its own in-flight `restart-fused-memory.sh`, because
  fm's clock is likewise stamped only on completion. So "one deploy per 8h" is
  now the normal case rather than merely the intent, but read the clock file's
  timestamp and the `FLEET-LEASE:` line rather than assuming it.

### Reading a drain

`--drain` (task 5371) runs in two stages, both per unit, when the sweep
reaches that unit (task 7297; until then every unit was halted up front, and
on 2026-10-20 dark-factory, restarted last, sat with its lane halted for
2 h 13 m while the sweep awaited reify). **Stage A**: the script writes
`data/fleet/<unit>.drain.json`. The unit's 15 s merge-heartbeat service
honours the request only for its own systemd `INVOCATION_ID`, a live sweep
pid, and an age within `orchestrator_restart_lease_max_age_secs`; it then
halts merge *admission* (no new merges or verify dispatches) without aborting
in-flight verifies. Every unit later in the order keeps admitting merges
meanwhile. **Stage B**: the script classifies the heartbeat
(`scripts/drain_check.py::classify`) as one of

- `idle` — acknowledged, halted, nothing in flight: restart.
- `verifying` — a merge verify is inside its own deadline: wait, with no busy
  grace, until it finishes, goes `overdue`, or the per-unit cap
  `ORCH_DRAIN_VERIFY_MAX_WAIT_SECS` (counted from this unit's own request)
  expires, or the sweep-wide ceiling `ORCH_DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS`
  (counted from sweep start) is spent. At the defaults the ceiling binds first:
  it is the smaller of the two and starts earlier, so the per-unit cap matters
  only when set lower. The ceiling trips once per sweep, with the line
  `sweep-wide drain verify-wait ceiling of …s spent after …s, at <unit>; this
  and later units are force-restarted at their first acknowledged poll`. From
  then on every unit still gets its drain request, so its lane halts while the
  sweep is on it, and is restarted as soon as it acknowledges: at once if
  `verifying`, instead of awaited.
- `overdue` — every in-flight verify is past its own command timeout: restart
  at once.
- `busy` / `refused` — not acknowledged yet, or the unit declined the request:
  the legacy merge-idle gate with the 600 s force-fire. A fresh request is
  usually still unacknowledged at the first poll, so a `deferring restart …
  mid-merge` line followed one poll later by `awaiting` or `resuming` is
  normal. A unit still on pre-5371 code never acknowledges, so it stays on
  this gate.
- `stale` / `absent` — the unchanged unknown-grace handling.

The **first** sweep after this lands still runs against old-code units, so the
first drained restart where the new behaviour applies is the second one.

The halt only ever protected the unit being restarted: `classify` reads that
unit's own `verifies_in_flight`, and a restart kills only that unit's
verifies. No unit's restart waits on another unit's verify on a shared host
(the laptop), before task 7297 or since. In a unit's journal, `Merge
admission halted: fleet restart drain requested_ts=…` comes shortly before its
own `Stopping` line, and its `fleet_drain` event's `waited_secs` covers only
its own wait.

**Where to read it:**

- The unit's heartbeat (`data/fleet/<unit>.json`) carries `drain`
  (`null`, or `requested_ts` / `admission_halted` / `refused`) and
  `verifies_in_flight` (task, host, kind, start and deadline per verify).
- `get_merge_queue` shows the halt under `restart_drain`
  (`admission_halted`, `admission_halt_reason`, `verifies_in_flight`).
- One `fleet_drain` event is emitted per honoured request, with outcome
  `drained` (nothing was in flight at restart), `verifies_killed` (SIGTERM
  arrived with verifies still in flight) or `abandoned` (the request went away
  without a restart, e.g. the sweep died).

**A stranded halt is bounded, not impossible.** The request is re-evaluated
on every heartbeat pass and honoured only while the `sweep_pid` recorded IN
the request file is alive and the request is younger than
`orchestrator_restart_lease_max_age_secs` (4 h). Once the sweep dies, the next
pass lifts the halt within about 15 s — unless the dead sweep's pid has been
reused by another process, which reads as alive and keeps the halt until the
age bound. If `restart_drain.admission_halted` stays true while no sweep is
running (`--report`'s `FLEET-LEASE:` line shows none, and no
`restart-all-orchestrators.sh` process exists), remove
`data/fleet/<unit>.drain.json`: the next pass resumes admission. The
`--report` MERGE-IDLE columns are unchanged: the watchdog classifies without a
drain request.

### Reading a staleness redeploy's registration

Both staleness redeploys — fleet and fused-memory — are fired as named
transient units via `systemd-run`, and since task 4131 the watchdog reports
what became of that registration. Before it, the outcome was discarded
entirely, so a persistently failing registration was invisible: the journal
looked identical whether the redeploy had been submitted or had never
started. (This covers the STALENESS redeploy only — the liveness revive below
is a different mechanism on a different clock and does not go through here.)

**The exit code is not the discriminator, and that is the whole point.**
Measured: `systemd-run --user --collect --no-block --unit=X` exits 1 for a
name collision, 1 for an unrecognised option and 1 for a missing executable
alike. So on any non-zero exit the watchdog asks systemd whether that
transient unit is currently active, and reports one of two lines:

- **`<unit> is already in flight; this tick's registration is a no-op`** — the
  previous redeploy is still running and the fixed unit name did its job as an
  overlap guard. **No action.** This is expected rather than exceptional: a
  redeploy routinely outlives the 60s tick — `restart-fused-memory.sh`'s
  default defer-if-busy path alone can hold up to `RECON_GATE_TIMEOUT` (2100s
  / 35 min), and fleet sweeps of ~81 minutes are on record above. The next
  tick retries.
- **`systemd-run registration of <unit> failed with exit <N>: <stderr>`** —
  the unit is not running and the submission did not take. **Actionable**: the
  line carries systemd-run's own captured stderr, so it names the actual
  reason rather than leaving you a bare number.

A probe that cannot answer (missing `systemctl`, a timeout) is reported as a
failure, never quietly as a collision — an unclassifiable registration is the
loud case by design.

Classification lives in
`scripts/orchestrator-watchdog.py::_register_transient_unit`; the state probe
is `scripts/orchestrator-watchdog.py::_unit_is_active`.

### Socket activation (MCP ports survive restarts)

Every MCP port an interactive Claude session talks to is owned by a systemd
socket unit, so it stays bound while its service restarts: clients connecting
mid-restart wait in the kernel backlog and are served by the new process.

| Socket unit | Ports | Service |
|---|---|---|
| `fused-memory.socket` | `127.0.0.1:8002` (MCP), `127.0.0.1:8103` (recon escalation queue) | `fused-memory.service` |
| `orchestrator-<project>.socket` | that project's `escalation.port` (8100–8108) | `orchestrator-<project>.service` |

fused-memory binds its third port, the recon-report port 8003
(`server.recon_report_port`), itself, on `server.host`, which is loopback too.

The servers adopt the socket via
`shared/src/shared/systemd_listeners.py::take_systemd_listeners`; without
socket activation they bind the port themselves, as before. The units are
committed as `scripts/<unit>.socket.template` — only because `.socket` is not
in the lock-charter extension allowlist; they have no placeholders — and
installed as `<unit>.socket` by `scripts/setup-host.sh` (fused-memory in
section 4, orchestrators in section 5, both parity-gated).

Why: Claude Code's HTTP MCP client (≥2.1.280) treats refused connections as
terminal, retries 5 times over ~15s, then withdraws the server's tools until
a manual `/mcp`. A fused-memory restart kept 8002 closed 41–63s (~9/day), an
orchestrator restart its escalation port 6–97s. Measured 2026-09-25 on
2.1.282 with a 45s restart: without the socket the client gave up at +16s;
with it, one connection reset and nothing else, and tool calls kept working.

**Stopping still stops.** Each service's `ExecStopPost`
(`scripts/stop-socket-unless-restarting.sh`) stops its socket when the service
has a `stop` job, so the port closes and no later connection — the
dashboard polls every escalation port every ~3s — can start a stopped or
disabled service again. A `restart` job, or a crash awaiting auto-restart,
keeps the socket bound. `Also=` in each service's `[Install]` makes
`enable`/`disable` cover its socket.

| Command | Effect |
|---|---|
| `systemctl --user restart <service>` | Restarts the process; the port never closes. |
| `systemctl --user stop <service>` / `disable --now <service>` | Stops the process **and** its socket; the port closes. |
| a crash under `Restart=on-failure` | The port stays bound; clients queue until the automatic restart. |

The watchdog revives with `reset-failed` + `restart --no-block` (never
`stop`, which would close the port), and treats an enabled unit whose port
listens but whose `ActiveState` is `inactive`/`failed` as dead — under socket
activation a listening port no longer proves the process is alive.

Migrating a host: run `scripts/setup-host.sh`, or install the units by hand
and `systemctl --user daemon-reload` + `enable` the sockets. The next
`systemctl --user restart` of each service completes the switch — systemd
orders the old process's stop before the socket's start, so the socket binds
the port the old process just released.

Changing the ports of a socket that is already listening (adding or moving a
`ListenStream=`) is different. The running service still holds the old
listener, so the socket cannot rebind until the process exits, and a combined
`systemctl --user restart <x>.socket <service>` is refused (`Socket service
<service> already active, refusing`). Run `systemctl --user stop <service>`
(its stop hook stops the socket too), then
`systemctl --user start <x>.socket <service>` — what `scripts/setup-host.sh`
section 4 does for fused-memory. The port is closed for that stop, so
connected sessions may drop once. Before restarting fused-memory by hand,
check `systemctl --user is-active fm-staleness-redeploy.service`: the
fused-memory tier has no restart lease, so a staleness redeploy in flight
restarts it again underneath you (seen 2026-09-29).

For fused-memory, `scripts/restart-fused-memory.sh --rebind-socket` is the
procedure: it installs the committed `scripts/fused-memory.socket.template`
and runs that stop then start. It refuses with exit 3 while
`fm-staleness-redeploy.service` is active, exits 1 if `/health` never
answers, and otherwise exits with `scripts/check_network_exposure.py`'s
status. The script's header gives the exact sequence and how the mode
composes with `--now` and `--drain`.

### Network exposure check

`scripts/check_network_exposure.py` checks that every factory port is
reachable on loopback only, by real TCP connects; it reads no firewall rules
(contract: `plans/mcp-network-exposure-prd.md` §3). It probes the ports of the
active `fused-memory.socket` and `orchestrator-*.socket` units, the compose
publishes and the recon-report port, on every address `ip -j addr` lists
outside scope `host` and on `127.0.0.1`. `scripts/setup-host.sh` §11 runs it.

One loopback refusal is not a failure. fused-memory starts without the compose
services in the script's `OPTIONAL_COMPOSE_SERVICES` (today `embedder`, whose
`ExecStartPre` in `scripts/fused-memory.service.template` is `-`-prefixed), so
on a host that has never created such a service's container nothing is meant
to serve its port. When a port refuses on `127.0.0.1` and every owner of it is
such a service, the check asks docker, read-only, whether the service has a
container in any state: `docker container ls --all --quiet`, filtered on the
labels `com.docker.compose.project=docker` (compose's default project name,
the compose file's directory) and `com.docker.compose.service=<service>`. With
no container, the port gets an informational `[no-container]` line instead of
a failure. Once the container exists, a refusal fails again, even while the
container is stopped. Off-loopback findings and a loopback timeout are never
excused, and if docker cannot be read the refusal stays a failure.

To run it by hand (no sudo; the connects are read-only):
`python3 scripts/check_network_exposure.py [--connect-timeout SECS]`. Exit 0
means loopback only, and may carry informational `[no-container]` lines; 1
means a finding. Every line carries the `[network_exposure]` tag, and each
finding line names its kind in brackets, then the port, its owners and the
address. What each kind means and how to clear it is in the
[§10 Troubleshooting](#10-troubleshooting) row for a `Network exposure:` FAIL.

### fused-memory liveness revive

`fused-memory.service` has its own liveness pass —
`scripts/orchestrator-watchdog.py::fused_memory_liveness_pass` — run on
the same 60s timer tick, immediately after `main()`. It is **not** one of
the three fleet mechanisms above: it targets a single unit, never invokes
`restart-all-orchestrators.sh`, and never touches the shared fleet clock.
Its kill decision is bounded on two independent axes — a detection streak
and a revive rate cap — described below.

**The verdict** comes from
`scripts/orchestrator-watchdog.py::_fused_memory_liveness_verdict`, which
classifies fm three ways: `port-down` (the port probe fails), `healthy`
(the zero-I/O `/alive` route answers within 15s), or `wedged` (the port is
up but `/alive` does not answer — the asyncio loop is hung). Under
[socket activation](#socket-activation-mcp-ports-survive-restarts)
`port-down` does **not** mean the process is gone: the probe sees
`fused-memory.socket`, which stays bound through a restart or a crash awaiting
auto-restart. It closes only on a deliberate stop or disable, or when a crash
loop exhausts the service's `StartLimitBurst`
(`scripts/fused-memory.service.template`): systemd then fails the socket with
result `service-start-limit-hit`. That second case is the
permanently-unstartable unit the revive cap below exists to bound. A dead process behind a live socket is
restarted by the next connection, and one that does not answer in time reads
as `wedged`. `/health` is deliberately not
consulted for the verdict: it awaits two sequential backing-store
round-trips, which would make a slow FalkorDB/Qdrant read as a wedge and
get the shared MCP server restarted for nothing. `/health` is still the
readiness signal, and still feeds the `--report` row's recon-busy column.

**Layer 1 — a persisted consecutive-failure streak.** A revive requires
`FM_LIVENESS_STREAK_THRESHOLD` (default 3) *consecutive* non-healthy
verdicts: ~3 minutes of continuous non-response at the 60s cadence. A
single `healthy` verdict clears the streak outright. The count is
persisted to `data/fused-memory/fm_liveness_streak.json` rather than held
in memory because `orchestrator-watchdog.service` is `Type=oneshot` — the
process exits between probes, so an in-memory counter could never
accumulate. The streak is **shared across both non-healthy classes** on
purpose: on a host without `fused-memory.socket`, an fm instance dying
mid-probe can legitimately alternate `port-down`/`wedged` from tick to
tick, and per-class counters would each keep resetting, so a genuinely
broken process would reach neither threshold. Socket activation changes
what each class means (see **The verdict** above), not the case for one
shared streak.

**Layer 2 — a revive cap**, on its own clock file
`data/fused-memory/last_liveness_restart_fused_memory.json`. That is
deliberately a *different* file from fm's deploy clock, and the separation
holds in both directions: sharing one would let a wedge revive silence the
fm staleness backstop for 8h (a merged fm change sitting undeployed
because the watchdog once revived a wedge), and conversely would let a
scheduled deploy license an immediate extra liveness kill.

**One window, `FM_LIVENESS_RESTART_MIN_INTERVAL_SECS` (3600s), for every
non-healthy class.** It is sized strictly above the 3180s (53 min)
worst-observed pathological instance lifetime, so even a wrong verdict
cannot reproduce that pathology, and it bounds watchdog-initiated fm
liveness revives to <=24/day. Lowering it was rejected, not overlooked: a
shorter window re-exposes wedges to the kill-flapping task 3764 removed.

READ THAT FIGURE CORRECTLY, because it has been misread before. 3180s is
NOT the duration of a wedge episode. It is the longest of the fm instance
*lifetimes* recorded in task 3764's evidence paragraph — "instance
lifetime had collapsed to 45-53 min ... since 07-28" — measured while the
pre-3764 detector was killing fm on a single non-healthy verdict,
uncapped. So it characterises a KILL CADENCE against a process that was
alive and serving, and the cap's job is to guarantee a minimum inter-kill
interval above it. An instance does not "exhibit" a lifetime; sizing
arguments phrased that way are reasoning about the wrong object.

The cap is *shorter* than the staleness pass's 8h deploy cadence but never
*absent*, and that matters: `restart_unit` runs `systemctl reset-failed`,
which defeats systemd's own `StartLimitBurst` backstop, so an uncapped
lane would re-restart a permanently-unstartable unit (bad config, missing
dependency, corrupt venv) every ~180s forever.

**No port-down fast lane — closed (task 5739).** A shorter, 600s
port-down-specific lane was designed under task 4131 and dropped by Leo's
2026-09-21 ruling on esc-4131-9. Task 5739 re-measured after task 5550 and
closed it: the single shared `FM_LIVENESS_RESTART_MIN_INTERVAL_SECS` window
is the permanent answer. The pre-5550 baseline, syslog 2026-08-23..09-21,
had 57 `wedged` threshold-crossings against 1 `port-down` crossing, and
that one was a race with an external restart already in flight. The
post-5550 window, the whole syslog rotation set from 2026-10-18 to
2026-11-15 (28 days, starting 23 days after the 2026-09-25 merge), had 0
crossings of either class, 0 capped ticks, 0 `restart issued` lines and 0
`port-down` verdicts at any streak; its 21 sub-threshold `wedged` ticks (20
at 1/3, 1 at 2/3) never reached threshold. So the cap was never armed in the
window and hid nothing, and `port-down` did not occur even below threshold.
The lane's target class is also gone. The lane was built to revive a
crashed process sooner, and since `fused-memory.socket` (2026-09-29) a crash
no longer reads `port-down`. Both of the causes **The verdict** above gives
for a socket-era `port-down` argue against a lane. A deliberate stop needs
no revive. A crash loop that exhausted `StartLimitBurst` is the
permanently-unstartable unit the cap exists to bound, and a faster lane
would only make it worse. Reopen only if either holds:

- fm runs on a host without its socket unit, so `port-down` again means
  "process gone";
- a syslog re-measure over >=4 weeks finds more than ~1 `port-down`
  crossing per week that is not a crash loop. A crossing that coincides with
  `fused-memory.socket` failing with result `service-start-limit-hit` in
  `journalctl --user -u fused-memory.socket` is one: it calls for fixing the
  crash, not for a lane. Count each episode once, at its threshold tick,
  whether it revived or was capped:
  `for f in /var/log/syslog*; do echo "$f $(zgrep -cE "verdict 'port-down' \(streak ([0-9]+)/\1\)(; restarting| but a liveness restart is capped)" "$f")"; done`
  The backreference matches only a streak equal to its threshold, so a
  capped episode's later revive is not counted twice and a non-default
  `FM_LIVENESS_STREAK_THRESHOLD` still works. zgrep reads plain and `.gz`
  files alike. Unlike the literal `(streak 3/3); restarting` form used to
  compare against the esc-4131-9 baseline, it also counts a capped episode
  that recovered before its window expired.

A reopened lane must also meet task 5739's constraints:

- Detection stays class-blind: the shared streak above, pinned by
  `tests/scripts/test_orchestrator_watchdog.py::test_liveness_pass_mixed_non_healthy_verdicts_reach_threshold`.
- The lane is resolved from the WHOLE streak, via a sticky "saw a wedge"
  bit in the streak file (the esc-4131-7 shape), so a mixed streak always
  arms the 3600s window and no class's cap is ever left un-armed.
- The true aggregate revive bound is stated here and on the constant's
  comment. Separate clocks ADD: the 4131 design silently moved <=24/day to
  <=168/day.
- It is justified on probe semantics, not on the 3180s figure (READ THAT
  FIGURE CORRECTLY, above).
- `--report` shows a revive COUNT, not just an age.
- `NRestarts` is not evidence of quiet: watchdog revives are manual
  restarts, which it never counts (the crash-loop paragraph in
  [§8](#8-fleet-redeploy--watchdog)).

**A failed — or raising — restart still arms the cap.** `restart_unit`
passes `check=False`, so a non-zero `systemctl` exit has always armed it;
since task 4131 a restart that *raises* (a fork/exec `OSError` under
memory pressure, a `PermissionError`, a mid-tick `systemctl` swap) arms it
too, via a `finally`. The failure is still logged loudly. So an operator
who sees a non-healthy verdict and then no repeat attempt for the rest of
the window is looking at the cap working as designed, not a stuck
watchdog — check `LIVENESS-RESTART-AGE` in
`--report` to see how much of the window remains.

**Env knobs.** All are read once at import, each with a fallback so a
typo'd value cannot crash the oneshot watchdog:

| var | default | meaning of `<=0` |
|---|---|---|
| `FM_LIVENESS_STREAK_THRESHOLD` | `3` | **Clamped to >=1 — cannot be disabled.** `0` would make the gate `streak < threshold` never hold, silently restoring the one-verdict-per-kill behaviour task 3764 exists to remove. To get unbounded revives, zero a min-interval knob instead. |
| `FM_LIVENESS_STREAK_MAX_AGE_SECS` | `300` | No age-based expiry: the count survives any gap, and continuity is then enforced only by a `healthy` verdict and by the instance-boundary expiry (which stays in force, so evidence about a dead fm process still cannot count toward killing its successor). Before task 4131 this knob was the one place `<=0` was *unsafe* — `0` expired every entry, pinning the count at 1, so at the default threshold fm could never be revived at all. |
| `FM_LIVENESS_RESTART_MIN_INTERVAL_SECS` | `3600` | Disables the revive cap, without even reading the clock. |
| `FM_LIVENESS_STREAK` | `data/fused-memory/fm_liveness_streak.json` | Path override for the streak file (not a duration). |
| `FM_LIVENESS_RESTART_CLOCK` | `data/fused-memory/last_liveness_restart_fused_memory.json` | Path override for the revive clock (not a duration). |

Two gates run *before* any of this and return early without reading or
writing streak state: `is_unit_enabled` (operator intent) and the 120s
`STARTUP_GRACE_SECS` window after the unit starts (a not-yet-bound port is
neither failure evidence nor recovery).

### FalkorDB settings and the recreate gate

FalkorDB's durable settings live in `fused-memory/docker/docker-compose.yml`
and nowhere else: `REDIS_ARGS` turns the AOF on (`appendonly yes`,
`appendfsync everysec`), `FALKORDB_ARGS` sets the query `TIMEOUT 30000`, and
the image is pinned by digest (FalkorDB 4.18.0; `:latest` is now the 6.0
engine). The image runs `redis-server` with no config file, so a runtime
`CONFIG SET` or `GRAPH.CONFIG SET` lasts only until the next container
restart, and a crash restart drops it silently (task 6330, 6848; the 10-26
segfault reset both). Use `CONFIG SET` only as a stop-gap, never as the fix.

fused-memory checks both at startup and logs a WARNING naming the shortfall
when `TIMEOUT` is below `graphiti.falkordb.expected_graph_timeout_ms` or
`appendonly` is not `yes`. `get_status` reports the live values on every call
under `graphiti.server_settings` (`ok`, `shortfalls`, `read_errors`). It never
sets them.

While running, fused-memory re-reads both settings and `INFO server` every
`graphiti.falkordb.server_alarm.check_interval_seconds` (60 s) and files ONE
escalation, never one per project, into the primary project's queue (L1,
`risk_identified`, `blocking`) in three cases (task 7797). First, FalkorDB's
uptime is shorter than fused-memory's: anchor `falkordb-restart`, one record
per restart, keyed on `run_id`. The gate's recreate runs in `ExecStartPre`,
before fused-memory starts, so a firing is a crash or a manual restart; the
next step is `docker logs docker-falkordb-1 | grep -a 'crashed by signal'`.
Second, a settings shortfall: anchor `falkordb-settings-shortfall`, once per
distinct shortfall text. Third, reads failing for longer than
`unreadable_alarm_after_seconds` (600 s; a restart's LOADING window answered
errors for 165 s on 2026-10-30): anchor `falkordb-unreadable`. A transient
failure or a LOADING window only logs a WARNING. It never sets anything.

The unit's `ExecStartPre` (and `scripts/setup-host.sh`) runs
`scripts/falkordb_aof_gate.py` instead of a bare compose-up, and the
fused-memory parity checker reports a unit that does not as drift. A recreate
starts the new server with `appendonly yes`, which loads only the AOF and
ignores `dump.rdb`, so a stale AOF would drop every write made since it went
stale. The gate therefore decides as follows:

| falkordb container | Gate action |
|---|---|
| any, but the compose file binds a different host data dir than the container mounts | not touched, qdrant comes up, ERROR |
| running, AOF current | `compose up -d falkordb qdrant` (a recreate goes ahead) |
| running, AOF not current or unreadable | left running, qdrant comes up, ERROR with each problem's remedy |
| created / exited, its `REDIS_ARGS` enable `--appendonly yes` | `docker start` it unchanged and bring qdrant up; any pending recreate waits for the next restart |
| created / exited, AOF not enabled at boot | not started (it would load a stale `dump.rdb`), qdrant comes up, ERROR; fused-memory then fails at its port wait |
| restarting / paused / dead / removing | left alone, qdrant comes up, ERROR |
| absent, data dir empty | `compose up -d falkordb qdrant` (fresh install) |
| absent, `dump.rdb` or `appendonlydir` present | not created, qdrant comes up, ERROR; fused-memory then fails at its port wait |

"AOF current" means the live server reports `appendonly yes`, `aof_enabled:1`,
`loading:0`, `aof_last_write_status:ok` and `aof_rewrite_in_progress:0`. It
also means the base and incr files in the host-side manifest total exactly
the server's `aof_current_size`, bracketed by two `INFO` reads. Size is used
rather than mtime because an idle server's incr file mtime does not move.

**When it refuses**, the journal line names each problem and its remedy:

| Problem | Remedy |
|---|---|
| `appendonly` no, `aof_enabled:0`, no manifest on the host | `docker exec docker-falkordb-1 redis-cli CONFIG SET appendonly yes`, wait for `aof_rewrite_in_progress:0`, restart fused-memory |
| `loading:1` or `aof_rewrite_in_progress:1` | wait until both read 0, then restart fused-memory |
| `aof_last_write_status:err` | the AOF write failed: check free space and IO errors on the disk holding `fused-memory/data/falkordb`, then restart |
| compose file and container disagree on the data dir | run the gate with the main checkout's compose file, never a worktree's (a worktree's binds an empty data dir) |
| container restarting / paused / dead | wait for it to settle (`docker ps -a`), then restart fused-memory |
| stopped without AOF at boot, absent over data, or an `import-data.sh` refusal | "Deciding which FalkorDB copy is newest" below, BEFORE removing any container |
| host AOF size disagrees with the server, or state unreadable | inspect by hand before restarting anything |

To check the verdict without acting, run the gate with the main checkout's
paths (exit 0 means a recreate is allowed):

```bash
python3 /home/leo/src/dark-factory/scripts/falkordb_aof_gate.py \
  --compose-file /home/leo/src/dark-factory/fused-memory/docker/docker-compose.yml --check-only
```

The recovery dumps under `fused-memory/data/{cgl-eta,cgl-iota,solar-ns-merge}`
and `data/backups/2026-07-02-ops-purge-prune` are retained under a ruling:
[docs/falkordb-recovery-dumps.md](docs/falkordb-recovery-dumps.md).

#### Experiments never touch production FalkorDB

Production has segfaulted three times, and two of the crashes were ad-hoc
probes. Both probes crash it again every time they run:

- 2026-08-05: an `EVAL` that `RESTORE`d a `DUMP` of `dark_factory` on the
  same server. This is fixed upstream in 4.22.1, but production runs 4.18.0.
- 2026-10-04: an Entity read with `uuid IN ['a','b']` (FalkorDB#3348).

So:

1. **Experiments, clones and index work go to "The scratch FalkorDB" below.**
   Scratch is shared by every test session, so a probe that you expect to
   crash the server goes somewhere else. Run it in a private throwaway
   container of the image production runs, with no `-p`:

   ```bash
   docker run -d --name <unique> "$(docker inspect -f '{{.Config.Image}}' docker-falkordb-1)"
   docker exec <unique> redis-cli GRAPH.QUERY <graph> '<query>'
   docker rm -f <unique>
   ```

2. **On production, ad-hoc access is reads through
   `docker exec docker-falkordb-1 redis-cli`, and nothing else.** This rule
   covers hand-run access. It does not cover this section's own remedy and
   recovery procedures, or committed tooling, whose access to production is
   settled when it is reviewed. The eval harness and
   `seed_scratch_reference_graph.py` in "The scratch FalkorDB" below, and
   `fused-memory/scripts/cleanup_litter_graphs.py` in "Deleting test litter
   from production" below, are committed tooling of that kind.
3. **Never clone a graph on production.** That means no `RESTORE` onto it and
   no `EVAL`. The one sanctioned `DUMP` is
   `fused-memory/scripts/seed_scratch_reference_graph.py`, and its `RESTORE`
   goes to scratch.
4. **No IN-list, and no OR of equalities, on an indexed property of Entity,
   Episodic or Community,** unless every value has first been checked
   against `graphiti_core.driver.falkordb.STOPWORDS`. The check ignores case.
   This applies to reads too, because `GRAPH.RO_QUERY` crashes the same way.
   A single `=` and a property map are safe. The measured shape matrix, the
   other safe forms and the code-site audit are in
   `plans/falkordb-stopword-in-list-audit.md`.
5. **Never construct a graphiti driver for a probe.** graphiti_core's
   `FalkorDriver.__init__` schedules `build_indices_and_constraints()`, which
   writes `CREATE INDEX` to the graph the driver names. This was seen on
   2026-10-29 on `default_db`.

#### Deciding which FalkorDB copy is newest

A data dir can hold two copies of the graph: the AOF (`appendonlydir/`, base
plus incr) and `dump.rdb`. A server started with `appendonly yes` loads only
the AOF, and one started without it loads only `dump.rdb`. Whichever copy is
older loses every write made after it. Do not assume `dump.rdb` is newer.
Take a container whose runtime AOF was on and stop it: the AOF is fsynced
first, and the final RDB save is SIGKILLed at compose's 10 s grace, so the AOF
holds writes that `dump.rdb` lacks. Decide before any `docker rm`, because a
stopped container's log is the best evidence. Everything below uses the main
checkout.

1. **Set aside a copy first**, so that a wrong choice can be undone. The files
   are root-owned, so copy them inside a container. This needs free space
   equal to their size.

   ```bash
   D=/home/leo/src/dark-factory/fused-memory/data/falkordb
   IMG=falkordb/falkordb@sha256:58a95a33d591b25648bbb13268a23329aa39e70b4cbeff0752c65f8b4beba6db
   docker run --rm --entrypoint sh -v "$D":/d "$IMG" -c \
     'cp -a /d/appendonlydir /d/appendonlydir.pre-bootstrap; cp -a /d/dump.rdb /d/dump.rdb.pre-bootstrap'
   ```

2. **Read the stopped container's log**, if a container exists:
   `docker logs --tail 50 docker-falkordb-1`. If "Saving the final RDB
   snapshot" is followed by "DB saved on disk", the final save finished and
   `dump.rdb` is current.
3. **Otherwise, compare mtimes**: `stat -c '%y %n' "$D"/dump.rdb
   "$D"/appendonlydir/*.incr.aof`. After an `import-data.sh` refusal, run this
   on the export's files.
4. **If the AOF is newer**, start onto it. No bootstrap is needed:

   ```bash
   docker rm docker-falkordb-1      # the stopped container, if one exists
   docker compose -f /home/leo/src/dark-factory/fused-memory/docker/docker-compose.yml up -d falkordb
   ```

   Then record the graph counts below and check them against what you expect.
5. **Only if `dump.rdb` is newer**, follow the bootstrap below.

**Graph counts.** Record these from the first server that loads the data, and
compare them after each later step:

```bash
C=docker-falkordb-1   # or falkordb-bootstrap during the bootstrap
for g in $(docker exec $C redis-cli GRAPH.LIST); do
  printf '%s %s\n' "$g" "$(docker exec $C redis-cli GRAPH.RO_QUERY "$g" 'MATCH (n) RETURN count(n)' | sed -n 2p)"
done > /tmp/falkordb-graph-counts-$(date +%s).txt
```

#### Deleting test litter from production

`fused-memory/scripts/cleanup_litter_graphs.py` deletes test and probe graphs
from the FalkorDB the config names, which is production. An operator runs it,
never an agent. Its `LITTER_PATTERNS` allowlist is its whole blast radius: a
graph is deleted only if its name fully matches a pattern and the reviewed
listing names it. Registered project graphs, `evalmem_lme_ref_incumbent_a`
(the graph `seed_scratch_reference_graph.py` copies to scratch), `default_db`
and every other name stay, and the listing shows them under `keep`.

1. **Halt the merge queue** (`mcp__escalation__halt_merge_queue`) and wait for
   it to be idle.
2. **Confirm no offline-lane pass is running**: the newest
   `data/orchestrator/offline-lane/qdrant-integration/*/record.json` has a
   non-null `effect` (see "The offline lane's red path"):

   ```bash
   R=$(ls -td /home/leo/src/dark-factory/data/orchestrator/offline-lane/qdrant-integration/*/ | head -1)
   python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["effect"] is not None)' "${R}record.json"
   ```

3. **Set aside a copy.** Once `docker exec docker-falkordb-1 redis-cli INFO
   persistence` reads `aof_rewrite_in_progress:0`, run step 1 of "Deciding
   which FalkorDB copy is newest" above with the suffix `.pre-litter-cleanup`
   in place of `.pre-bootstrap`.
4. **List**, from `fused-memory/` in the main checkout, with `FALKORDB_URI`
   unset. This deletes nothing:

   ```bash
   uv run python scripts/cleanup_litter_graphs.py list --out ~/litter-listing.json
   ```

   Check that the printed `target` is production (port 6379), then review the
   listing's `delete` and `keep` sections.
5. **Delete** what was reviewed:

   ```bash
   uv run python scripts/cleanup_litter_graphs.py delete \
     --reviewed ~/litter-listing.json --record ~/litter-record.json
   ```

   It refuses a listing whose `delete` section names a graph that is not on
   `LITTER_PATTERNS`. Otherwise it deletes one graph at a time,
   `--pace-seconds` apart (default 10), and only graphs in that section that
   are still present. Litter that appeared after the listing is reported in the
   record's `unreviewed`, not deleted, and reviewed graphs already gone in its
   `already_absent`. The record also holds every graph's node count before the
   run and each kept graph's count after it.
6. **Read the exit code**:

   | Exit | Meaning | Next |
   |---|---|---|
   | 0 `ok` | Every reviewed graph still present was deleted, and no kept graph shrank. | Step 7. |
   | 1 `failed` | No connection, a Redis or file error, or an interrupt (Ctrl-C). A record written before the error has `outcome: failed` and names what was deleted. The `deleted N graphs` count on stderr is right even when the last record write failed. | If the record exists, first compare the server's current `run_id` (`docker exec docker-falkordb-1 redis-cli INFO server \| grep run_id`) with the record's `run_id_before`. If they differ, or the server does not answer, treat the run as row 4 (a crash), not as a cause to fix and list again. Otherwise fix the cause, then list again. If no record was written, nothing was deleted. |
   | 2 | A usage error. | Fix the arguments. |
   | 3 `refused` | The listing is unreadable, was taken on another target, or names under `delete` a graph that is not on `LITTER_PATTERNS` (stderr names it). Nothing was deleted. | List again against this target. A graph off the allowlist, such as `default_db`, is deleted only after a reviewed change adds it to `LITTER_PATTERNS`. |
   | 4 `server_restarted` | The server's `run_id` changed during the run, so the run stopped. The record's `run_id_after` is the new id, and its `after` is empty when the restarted server could not yet be counted. | Treat it as a crash: read `docker logs --tail 50 docker-falkordb-1`, then, once `docker exec docker-falkordb-1 redis-cli INFO persistence` reads `loading:0`, take the counts with `list` and compare them with the record's `before`. Do not run `delete` again until the crash is understood. |
   | 5 `kept_graph_shrank` | A kept graph's node count fell during the run; the record's `shrank` names it. With no restart, `GRAPH.DELETE` of a litter graph cannot touch another graph, so the likely cause is live fused-memory work: entity merges and deletes remove nodes. | Count the nodes fused-memory removed since `delete` started (below). If they cover the drop, the shrink is that work. Otherwise treat it as damage. Either way, investigate before unhalting. |

   Each entity merge or delete logs one `delete_entity_node: deleted node=`
   line, which does not name the graph. To count them for row 5:

   ```bash
   journalctl --user -u fused-memory --since '<when delete started>' --no-pager -o cat -q \
     --grep 'delete_entity_node: deleted node=' | wc -l
   ```

   A record whose `outcome` is `null` comes from a run that was killed before
   it finished, for example by a closed terminal. Its `deleted` names what was
   removed, but may miss the last delete. Treat it as row 1.

7. **Unhalt the merge queue** (`mcp__escalation__unhalt_merge_queue`).
8. **Remove the set-aside copy** once a `list` run after two lane passes shows
   no delete candidates, with `D` and `IMG` from step 1 of "Deciding which
   FalkorDB copy is newest":

   ```bash
   docker run --rm --entrypoint sh -v "$D":/d "$IMG" -c \
     'rm -rf /d/appendonlydir.pre-litter-cleanup /d/dump.rdb.pre-litter-cleanup'
   ```

#### Bootstrapping FalkorDB's AOF from dump.rdb

Use this only when the decision above found `dump.rdb` to be the newest copy,
for example an RDB-only export. It loads `dump.rdb` into one container that has
no `REDIS_ARGS` (so the AOF is off and `dump.rdb` is what loads), then turns
the AOF on, so that Redis rewrites the AOF from the loaded data. That rewrite
replaces the old AOF; the set-aside copy from step 1 is the way back.

```bash
systemctl --user stop fused-memory
docker rm docker-falkordb-1            # only if it exists and is stopped; never a running one
docker run -d --name falkordb-bootstrap -p 6379:6379 -v "$D":/var/lib/falkordb/data \
  -e FALKORDB_ARGS="MAX_QUEUED_QUERIES 25 TIMEOUT 30000 RESULTSET_SIZE 10000" "$IMG"
docker exec falkordb-bootstrap redis-cli INFO persistence   # repeat until loading:0
# record the graph counts (C=falkordb-bootstrap)
docker exec falkordb-bootstrap redis-cli CONFIG SET appendonly yes
docker exec falkordb-bootstrap redis-cli INFO persistence   # repeat until aof_rewrite_in_progress:0, aof_last_write_status:ok
docker stop falkordb-bootstrap && docker rm falkordb-bootstrap
docker compose -f /home/leo/src/dark-factory/fused-memory/docker/docker-compose.yml up -d falkordb
# record the graph counts again (C=docker-falkordb-1): every graph's count must match
systemctl --user start fused-memory
```

The compose-up by hand is deliberate: with no container and data on disk, the
gate refuses to create one. Here the AOF was written moments ago from the
loaded data, so it is current. Delete the `.pre-bootstrap` copies once the
counts match.

### The scratch FalkorDB

Integration tests, the offline lane and the local-memory-models eval harness
write to a second FalkorDB, never to production (task 7792). It is the compose
service `falkordb-scratch` in `fused-memory/docker/docker-compose.yml`, on
`127.0.0.1:6380`. It runs the same pinned image and `FALKORDB_ARGS` as
`falkordb`, and a test pins the two equal. Its data lives in the named volume
`falkordb-scratch-data`, not a bind mount, and it persists by RDB only
(`--appendonly no --save 3600 1`). Everything on it is disposable except the
seeded reference graph below.

**Who starts it.** `scripts/setup-host.sh` starts it on a fresh host. On an
existing host, start it once by hand:

```bash
docker compose -f /home/leo/src/dark-factory/fused-memory/docker/docker-compose.yml up -d --no-deps falkordb-scratch
```

`--no-deps` leaves every other service alone. Because the volume is named,
every checkout's compose file reaches the same container and data (compose
project `docker`, volume `docker_falkordb-scratch-data`). Use the main
checkout's anyway, as for `falkordb`.

**Who keeps it running.** Docker does, through `restart: unless-stopped`,
across crashes, daemon restarts and reboots. A `docker stop` keeps it down
until someone starts it again. The fused-memory unit does not start it. Its
gate brings up `falkordb` and `qdrant` and a second hook brings up `embedder`.
Another hook would break the unit's start budget (280 s + 15 s = 295 s <
`TimeoutStartSec=300`, `scripts/fused-memory.service.template`), and a scratch
outage must never hold up production's start.

**How tests reach it.** Through `FALKOR_HOST`/`FALKOR_PORT`, default
`localhost:6380`, resolved by
`fused-memory/src/fused_memory/config/falkordb_endpoints.py::scratch_falkordb_from_env`.
At session start a fused-memory test session sets `FALKORDB_URI` to the same
address
(`fused-memory/tests/_fm_falkor_live.py::prepare_scratch_falkordb_session`),
so config-built backends follow it too.

**What fails loudly.**

- A test session whose `FALKOR_HOST`/`FALKOR_PORT` aim at production (`:6379`
  on a loopback host) exits 4 at session start, inside the lane or out of it.
- Under the offline lane (`DF_VERIFY_ROLE=offline`), an unreachable scratch
  server ends the session at start, so a pass cannot go green by skipping
  every FalkorDB test. The lane's outage probe
  (`fused-memory/scripts/lane_dependency_probe.py`) checks FalkorDB on the
  scratch server too, so the pass is recorded as an outage whose line starts
  `falkordb: `. Outside the lane, an unreachable server still skips the
  FalkorDB tests.

**The reference graph.** The eval harness's embedding runs and `probe-set`
copy and read `evalmem_lme_ref_incumbent_a`, so it must exist on scratch. Seed
it from `fused-memory/`, and seed it again after a `docker compose down -v` or
a rebuilt reference:

```bash
uv run python scripts/seed_scratch_reference_graph.py
```

The script reads the graph from the FalkorDB the config names (`FALKORDB_URI`,
production) with `DUMP` and read-only queries. It `RESTORE`s the graph on
scratch under the same name, checks the copy's topology hash and index
definitions against the source, and saves. A graph's name travels inside its
`DUMP` payload, so a restore under any other name is not a faithful copy.
The script refuses a graph the scratch server already holds: remove that one
first with `GRAPH.DELETE`. Exit 3 is a refusal. Exit 4 is a copy that did not
match its source; the copy has been deleted again. Exit 1 is a run that could
not complete: an unreachable server, a bad `FALKORDB_URI`, a copy that failed
verification and could not be deleted (the message names it), or a failed
`SAVE` (the verified copy is live but unsaved; run `SAVE` on scratch).

**The harness reads production and writes scratch.** `harness.py` reads its
corpus (`dark_factory`, over `GRAPH.RO_QUERY`) from the FalkorDB the config
names, the only store that holds it. Every write, copy, index build and
teardown goes to scratch (`fused-memory/scripts/local_memory_models_eval/README.md`).

Check it:

```bash
docker exec docker-falkordb-scratch-1 redis-cli ping              # PONG
docker exec docker-falkordb-scratch-1 redis-cli CONFIG GET save    # save / 3600 1
docker exec docker-falkordb-scratch-1 redis-cli GRAPH.LIST         # lists evalmem_lme_ref_incumbent_a
```

### FalkorDB index provisioning: expected set, drift, the BM25 canary, the composite trap

fused-memory builds the range and fulltext indices on every registered project
graph itself (`docs/prds/falkordb-index-provisioning.md`). Until it did, no
graph had them, and BM25 returned nothing without anyone noticing. Nothing
here asks you to create or drop an index by hand.

**Who provisions, and when.** At startup `GraphitiBackend.initialize` calls
`GraphitiBackend.provision_registered_graphs`, which provisions every
registered graph that already exists
(`fused-memory/src/fused_memory/backends/graphiti_client.py`). A registered
graph's first write in a process goes through `GraphitiBackend._ensure_indices`,
so a registered project with no graph key yet is provisioned on its first
write, with no restart. Each run reads `list_indices()`, diffs it against the
expected set and creates only what is missing
(`fused-memory/src/fused_memory/backends/falkor_indices.py::plan_index_statements`).
A provisioning failure fails neither the write nor the rest of the sweep. A
failed statement is logged at WARNING and the graph is still cached, so only a
restart retries it. A provisioning run that raises or times out is left
uncached, so the next write or a restart retries it.

The scope is the project registry, `taskmaster.project_root` plus
`DASHBOARD_KNOWN_PROJECT_ROOTS`, not a graph name. Probe, test and scratch
graphs are never provisioned. A live graph that should carry indices but is not
registered gets REGISTERED, never special-cased (PRD D5).

The `pass` override on `_MultiTenantFalkorDriver.build_indices_and_constraints`
stays, deliberately. It suppresses the implicit build every `clone()` would
otherwise fire, which caused the `723ec915c3` storm (PRD D4). Do not delete it.

**Repair** is a fused-memory restart:
`/home/leo/src/dark-factory/scripts/restart-fused-memory.sh`, whose default
path runs `systemctl --user restart fused-memory` between reconciliation
cycles. It is one shared process, so a manual restart needs operator sign-off.
Provisioning is cached per process, so an index that disappears while
fused-memory runs is not rebuilt until the next restart. A
`recon_missing_index` escalation's `suggested_action` says to provision with
`ensure_indices(group_id=...)`. No MCP tool or script exposes that method to an
operator; a restart is how you reach it.

**The expected set.** Its single home is
`fused-memory/src/fused_memory/backends/falkor_indices.py::expected_index_set`,
parsed from graphiti's own `get_range_indices` / `get_fulltext_indices` output
for `GraphProvider.FALKORDB`. It holds RANGE and FULLTEXT specs in the normal
form `(label, entity_type, field, index_type)`, one tuple per property. Its
members move with a graphiti-core bump (`fused-memory/pyproject.toml` pins it
open-ended), so they are not listed here. Print them; the command imports no
driver and touches no graph:

```bash
cd /home/leo/src/dark-factory/fused-memory && uv run python -c 'from fused_memory.backends.falkor_indices import expected_index_set as e; print(*("\t".join(s) for s in sorted(e())), sep="\n")'
```

An upstream statement the parser does not recognise raises
`UnparsedIndexStatementError` rather than shortening the set. That failure is
loud in the journal only: provisioning logs `did not complete` and the drift
detector logs `_detect_index_drift failed`, and no escalation is filed. After a
graphiti-core bump, read the journal, not the queue.

**Checking for drift.** One detector,
`fused-memory/src/fused_memory/reconciliation/harness.py::_detect_index_drift`,
runs at startup over the registered projects and on every reconciliation
cycle. For each drifted graph it files one L1 `recon_missing_index` escalation
on the reconciliation queue (port 8103, see
[§4](#recon-escalation-watcher-for-the-reconciliation-queue)). Its `task_id` is
`graph:<group_id>`, an opaque dedup key and NOT a task. The structured payload
is `index_health.group_id`, `index_health.missing` and
`index_health.unexpected`, and the exit owner is `/recon-escalation-watcher`.
An open one is the standing signal, which is why it files once rather than
once per cycle. No open one means either every registered graph was healthy as
of its last cycle, or its health could not be determined: a failed read, a
detector that raised, or a failed dedup read files nothing. A registered
graph with no key yet is also not checked, by design. Read the journal lines
below before taking an empty queue as healthy.

In `journalctl --user -u fused-memory`:

| Line | Level | Means |
|---|---|---|
| `reconciliation.index_drift_detected` | WARNING | a graph's missing set changed; logged on change only |
| `reconciliation.index_unexpected_present` | INFO | indices outside the expected set, such as operator-added ones; reported, never acted on |
| `Provisioned indices on graph` | INFO | provisioning created or failed to create something; read the `created=` and `failed=` counts. Logged only when something changed, so silence means nothing was missing |
| `Index provisioning statement failed on graph` | WARNING | one statement failed; the line names it. The graph stays cached, so only a restart retries it |
| `Index provisioning on graph ... did not complete` | WARNING | that graph's provisioning raised or timed out; it stays uncached, so the next write or restart retries it |
| `_detect_index_drift failed for project_id=`, `_check_index_health_at_startup ... failed` | WARNING | the detector raised, so health is UNKNOWN and no escalation is filed. An `UnparsedIndexStatementError` lands here |
| `_check_index_health failed for group_id=`, `_check_index_health could not determine whether graph` | WARNING | the index read failed, so health is UNKNOWN and no escalation is filed |
| `index_drift_detector: dedup read failed`, `index_drift_detector: failed to escalate` | WARNING | drift was found but not filed this cycle; the next cycle re-observes it |

To check on demand, call the fused-memory MCP tool
`trigger_reconciliation(project_id=...)`. It runs a FULL reconciliation cycle
for that project, which includes this detector; the harness picks it up within
about 5 s, and a halted project answers `status='halted'` and runs nothing.

A raw, read-only glance:

```bash
docker exec docker-falkordb-1 redis-cli GRAPH.RO_QUERY <graph> 'CALL db.indexes()'
```

FalkorDB merges every index on a label into ONE record with a list-valued
`properties`, so comparing it by eye with the per-property expected set
misreads composites. The `status` column is the part worth reading by eye.

**What the BM25 canary means.** Present in `db.indexes()` is not serving.
CREATE returns in milliseconds, but the index builds in the background and
reads `UNDER CONSTRUCTION` until `OPERATIONAL`, measured up to 594.5 ms after
creation (PRD §"Measured cost and benefit"). A fulltext query against a missing
or still-building index returns 0 rows WITH NO ERROR, so `rrf([[], cosine])`
degenerates to pure cosine. That is how BM25 returned nothing, unnoticed, until
this PRD. `fused-memory/tests/test_bm25_serving_integration.py::bm25_canary`
judges service, not metadata: its tests seed a known token on an ephemeral
scratch graph and assert that graphiti's own fulltext query returns at least
one row once the index is `OPERATIONAL`. They are `integration`-marked, so the
default addopts deselect them, and they run against the scratch FalkorDB
([§8 The scratch FalkorDB](#the-scratch-falkordb)), never production:

```bash
cd /home/leo/src/dark-factory/fused-memory && uv run pytest tests/test_bm25_serving_integration.py -m integration
```

Never treat a successful CREATE as serving.

**The composite trap**, so nobody re-introduces it. FalkorDB rejects a
composite `CREATE INDEX FOR (n:L) ON (n.a, n.b, …)` WHOLESALE when any listed
property is already indexed, with `Attribute 'uuid' is already indexed`.
graphiti swallows that error:
`graphiti_core/driver/falkordb_driver.py::FalkorDriver.execute_query` ignores
any error containing `already indexed`. Every property in the statement is lost
silently while the logs read as success. Measured on a replica of the trap
graphs' starting state, Entity's composite would lose all 4 of its range
properties and RELATES_TO's all 7 (PRD §"The crux"). The fix is one range statement per property
(`fused-memory/src/fused_memory/backends/falkor_indices.py::range_create_statement`),
with fulltext statements issued as upstream emits them. Per-property
statements converge to the same index state the composite builds on a virgin
graph (PRD D1). So:

- Never "simplify" provisioning back to upstream's statements or to
  `build_indices_and_constraints()`.
- `CREATE INDEX IF NOT EXISTS` is a FalkorDB syntax error. Idempotence comes
  from the diff, not the statement.
- Experiment on the scratch FalkorDB, never by hand on production graphs.

### The local embedder (`embedder` compose service)

`embedder` is a service in `fused-memory/docker/docker-compose.yml`, beside
`falkordb`, `qdrant` and `fused-mcp`: vLLM serving
`ibm-granite/granite-embedding-english-r2` (768 dims) as a pooling runner under
the served name `granite-embedding-english-r2`. The image is pinned by the digest
that `scripts/local-model-serving/arms.yaml` carries for the granite arm, the GPU
share is the literal `--gpu-memory-utilization 0.062`, and Hugging Face runs
offline from the host cache (`~/.cache/huggingface`). It publishes on
`127.0.0.1:8420` only. Compose restarts it `on-failure:5`, so a crash-looping
container stops instead of churning the shared GPU. `lms-arm@` units stay
eval-only; nothing here calls `lms_serve.py`.

Unlike the stores (`unless-stopped`), the embedder does not come back by itself
after a docker daemon restart, a host reboot included, or after its fifth
crash: Docker's `on-failure` policy skips both. It stays down until the next
fused-memory start runs its `up`, or until you bring it back by hand:

```bash
docker compose -f fused-memory/docker/docker-compose.yml up -d --pull=never --no-deps embedder
```

Check it:

```bash
curl -s http://127.0.0.1:8420/v1/models      # readiness: lists granite-embedding-english-r2
ss -ltn 'sport = :8420'                      # bound on 127.0.0.1, not 0.0.0.0
docker compose -f fused-memory/docker/docker-compose.yml ps embedder
```

The `curl` is the readiness check. `ss -ltn` only shows the loopback bind, and
the port is bound before the model serves.

**Start and wait.** `fused-memory.service` carries two `-`-prefixed `ExecStartPre`
lines for it. `up -d --pull=never --no-deps embedder` runs before the store wait,
so the 107-123 s cold model load starts as early as possible. `--pull=never`
makes a missing image fail fast instead of starting a multi-GB pull that would
outlive `TimeoutStartSec`. `--no-deps` keeps that `up` from starting any other
service, so falkordb still comes up only through the AOF gate. The `up` runs
under `timeout 10`, which turns a hang (a stalled GPU hook, a wedged dockerd)
into a failed exit. A 5 s `wait-for-port` on `127.0.0.1:8420` runs after the
store wait; it shows the docker-published port is up, not that the model is
loaded. Both lines carry `-`, so any embedder failure, including a hang the
`timeout` cut short, leaves fused-memory starting degraded rather than failing
its start.

Worst case, the embedder hooks add 15 s to a start (10 s + 5 s). That fits
inside the 20 s the 280 s store wait leaves under `TimeoutStartSec=300`, as
`fused-memory/tests/test_systemd_unit_config.py::TestEmbedderStartHooks` pins.
The sum leaves out the gate and the init path, so it bounds what the embedder
adds, not the whole start. No wait inside that budget covers the cold load, so
on a cold boot fused-memory starts before granite finishes loading, and β1's
startup probe (task 6798) reports the gap. A restart of fused-memory alone finds
the embedder already serving.

`scripts/check_fused_memory_unit_parity.py` accepts an `ExecStartPre` compose `up`
that names only `embedder` (its `UNGATED_COMPOSE_SERVICES`) and still flags any
other compose `up` beside the FalkorDB AOF gate. The `[drift]` report prints
each flagged line and the tokens it read as services. An option's separate value
is read as a service too, so write options as one token (`--pull=never`).

**The cutover hold.** `scripts/fused-memory-cutover-hold.conf` is a drop-in whose
one `ConditionPathExists=!` directive names the cutover lock file. That file is
the lock path's only definition: read the path there, never from a copy. `%h` in
it is systemd's home specifier, which δ's `live` profile (task 6805) must expand
when it reads the path. The drop-in is installed on both `fused-memory.service`
and `fused-memory.socket`. While the lock file exists, systemd refuses to start
either; with no lock it does nothing. The embedder cutover writes the lock at
quiesce and removes it at release. The path is under the state directory rather
than `$XDG_RUNTIME_DIR` or `/tmp` so it survives a reboot: the installed
`orchestrator-*.service` units carry `Wants=fused-memory.service` and would start
a held unit at boot if the lock vanished.

Once α2 installs the drop-in, it stays installed; only the lock comes and goes.
So from then on, every run of `scripts/check_fused_memory_unit_parity.py`
reports an `[override]` naming it and exits 1, and exit 1 alone no longer
separates real drift from this drop-in. Read the report. If its only finding is
the `[override]` for the cutover hold, with no `[drift]` line and no other
drop-in, the unit is at parity. A follow-up filed from task 6797 (ticket
`tkt_0RWV3564630WNF15APKKRXVZMJ`) is to teach the checker to recognise this
drop-in.

Installing the compose service, the template lines and the drop-in on the host is
a separate attended step (α2, task 6801); the tracked files alone change nothing
on the host. Until α2 (task 6801) creates the embedder's container,
`scripts/check_network_exposure.py` (whose `COMPOSE_PUBLISHED_PORTS` mirrors
every compose publish, 8420 included) reports 8420 as an informational
`[no-container]` line and does not fail on it, because `embedder` is in its
`OPTIONAL_COMPOSE_SERVICES`. Once the container exists, a refusing 8420 is a
`[not-listening]` failure again, even while the container is stopped.

### Dashboard unit-parity check

Each orchestrator-watchdog tick also runs
`scripts/check_dashboard_unit_parity.py`, read-only, comparing the three
installed dashboard units (`dark-factory-dashboard.service` and the
`dark-factory-dashboard-watchdog` `.service`/`.timer` pair) against their
committed copies. It runs at most once per
`ORCH_UNIT_PARITY_MIN_INTERVAL_SECS` (default `3600`; `<=0` disables the
throttle), gated by its own clock `ORCH_UNIT_PARITY_CLOCK` (default
`data/orchestrator/last_unit_parity_check.json`). That clock is independent
of every deploy clock, and it is stamped on each *attempt*, so a broken
checker is retried hourly rather than on every tick. The pass logs a
`WARNING` only on the checker's exit 1 (the `drift` verdict below), one
plain line when the checker could not run or did not report, and nothing on
parity or when the dashboard units are not installed on the host:

```bash
journalctl --user -t orchestrator-watchdog | grep 'unit parity'
```

**Why it runs here, not on a new timer.** `orchestrator-watchdog.service`
runs the script from the repo checkout on an already-armed timer, so the
check went live on merge with no install action. A new unit starts working
only once someone runs the installer, and that is the very condition that
let the installed dashboard unit drift unreported for weeks while the check
ran only under `scripts/setup-host.sh`.

**Scope.** The checker compares a registered set of directives, plus four
uvicorn flags inside `ExecStart` (`--host`, `--port`,
`--timeout-graceful-shutdown`, `--timeout-keep-alive`). The test suite
guards that set for completeness: every directive a committed unit declares
must be compared or explicitly waived with a reason. Other `ExecStart`
tokens, such as `uv run --no-sync`, are not compared.

**Remediation.** The check is detection only; there is no `--fix`.
`[override]` and `[vanished]` findings name their own fix in the checker's
report. On a `[drift]` finding, take one of two safe paths:

- Re-run `scripts/setup-host.sh`. Since task 4793 it renders the dashboard
  unit through `scripts/render_systemd_unit.py`, which preserves this host's
  local `DASHBOARD_KNOWN_PROJECT_ROOTS`.
- Edit the installed unit surgically, then run `systemctl --user
  daemon-reload`.

Never re-render the template with a bare `sed`: that drops every locally
added project root.

### Reading `--report`

```bash
scripts/orchestrator-watchdog.py --report
```

Strictly read-only — zero mutating `systemctl` calls, no clock write, and it
never creates or removes the in-flight lease either. Above the table it prints
one fleet-wide line, and in addition to the unit / start-time /
newest-watched-commit / verdict columns, per unit:

- **`FLEET-LEASE:`** — whether a fleet sweep is in flight right now, in one of
  four states. `none` (no sweep). `live (pid N, unit U, age Xm)` — a sweep is
  running and currently restarting U; the backstop and the coordinator are
  standing down, and U's liveness probe is suppressed. `stale (pid N not
  running, age Xm)` — the holder died, almost always a SIGKILL; the lease is
  already being ignored by every reader. `expired (pid N, age Xh > Yh bound)`
  — the holder is *still alive* but has overrun the max-age bound, so the
  sweep has lost its protection and a collision is once again possible. The
  last two are deliberately distinct: both mean "not live", but only the
  second says a sweep is still running. `unreadable` means the file exists and
  could not be parsed.
- **DEPLOY-AGE** — time since the last *verified* fleet deploy (the shared
  clock), fleet-wide, in hours; `unknown` if the clock has never been
  stamped.
- **RESTARTS** — the unit's systemd `NRestarts/Result` as one token, `?`
  where a field could not be read, placed just left of VERDICT. NRestarts
  counts only `Restart=` restarts and resets on any manual start; see "Crash
  loop" above for what the watchdog does with it.
- **MERGE-IDLE** — the unit's current heartbeat classification
  (`idle` / `busy` / `stale` / `absent`) — the same classification the
  drain gate itself uses.
- **WOULD-DEFER** — `yes` iff MERGE-IDLE is `busy`: the one case the next
  drain-aware deploy would actually hold back. `idle` proceeds
  immediately; `stale` / `absent` proceed after a short unknown-grace.

A final labelled `fused-memory.service liveness` row follows the unit
table. It is **informational only and never alters `--report`'s exit
code** (which stays report()'s own: 0 = all fresh, 1 = at least one stale
unit), and every field degrades independently to `unknown` rather than
costing you the whole row:

- **verdict** — `healthy` / `wedged` / `port-down`, from the same
  port + `/alive` probe the revive pass uses, shown ungated (no
  enabled/grace filtering), exactly as the unit rows show raw verdicts.
- **DEPLOY-AGE** — hours since fm's own *deploy* clock was stamped. This
  is the staleness backstop's clock, not the revive cap's.
- **recon-busy** — from `/health`, so this column can read degraded while
  the verdict reads `healthy`. That combination is the point of the
  aliveness/readiness split, not an inconsistency.
- **streak** — `<count>/<threshold>` or `none`. This is what answers "why
  hasn't the watchdog restarted fused-memory yet" without hand-reading
  JSON.
- **LIVENESS-RESTART-AGE** — hours since the most recent revive, or
  `unknown` if the watchdog has never revived fm. This is the reason a
  revive can be suppressed: read it against
  `FM_LIVENESS_RESTART_MIN_INTERVAL_SECS` to see how much of the window
  remains.

A last labelled `dashboard unit parity` row follows, on the same terms: it
is **informational only, never alters `--report`'s exit code**, and writes
no clock. Unlike the hourly pass it is **not** clock-gated: it runs the
checker now. Its `CHECKER:` field names the script that ran. The verdict is
one of:

- **`parity`** — the installed units match their committed copies on every
  registered directive.
- **`drift`** — the checker exited 1, which covers three findings: a
  compared directive disagrees (`[drift]`), an installed unit carries a
  drop-in override (`[override]`), or a committed unit was not found
  (`[vanished]`). The checker's own report follows the row; its tag says
  which, and each tag's block names its own remediation.
- **`absent`** — the dashboard units are not installed on this host. This is
  benign, the same reading `setup-host.sh` gives a *tagged* exit 2 from the
  checker.
- **`unknown`** — the checker could not be run, or ran but produced no report
  of its own (a moved or renamed script, a rejected flag, a crash). The
  reason follows the row. This is a tooling problem, not a parity claim.

Run `--report` before manually restarting a unit, to check whether an
upcoming fleet deploy is likely to be held up by an in-flight merge, to
see why fused-memory has (or has not) been revived, or to check that the
installed dashboard units match their committed copies.

### Known gap: the watched list is hardcoded

The watchdog's `WATCHED` list — which (port, systemd-unit-name) pairs it
probes — is a **hardcoded Python list** in
`scripts/orchestrator-watchdog.py`, one entry per project. Onboarding a new
project's supervised unit onto watchdog coverage means editing that list
by hand (and updating the drift test that cross-checks it against each
project's configured escalation port) — it is not auto-discovered from
registered projects. This is fine and common to skip entirely (a unit can
rely on `Restart=on-failure` alone without watchdog coverage) — see
[SETUP.md](SETUP.md) for adding a project to the watched list.

### Soak signal to monitor

The whole scheme assumes the 8-hour window comfortably exceeds the longest
single merge-verify in the fleet (at the time of writing, the fleet's
longest verifies run over 30 minutes but well under 8 hours). If any
project's verify time ever approaches 8 hours, the guarantee that a merge
started right after a deploy survives to the next boundary weakens. This
isn't enforced in code — it's an operational soak signal worth watching as
the fleet grows; see
`plans/orchestrator-fleet-redeploy-throughput-prd.md` for the full
rationale.

---

## 9. Working in the main checkout

The dark-factory repo's own `project_root` checkout is **machine-operated**
— the merge worker, the startup reconciler, and git hooks all act on it
directly, not just interactive sessions. Treat it accordingly:

- For a direct-to-main commit under contention, use
  `git commit --only <path>` (not a bare `git commit`) so you don't sweep
  up unrelated staged or dirty state from a concurrent process.
- On main, `pre-commit` runs the merge gate's own checks for what the
  commit stages, plus the hook's own `root:type` unit for repo-root Python
  that no module owns (task 8531; `scripts/hook_module_checks.py` derives
  the list, `hooks/project-checks` runs it in parallel), so what a commit
  costs depends on what it stages:
  - **Staged `.py` under a registered module** — that module's
    `lint_command` and `type_check_command` run verbatim, exactly as the
    merge gate would run them, so a staged `scripts/*.py` now runs
    `module:scripts:type`.
  - **Staged `.py` under `shared/` or `escalation/`** — every module
    imports them, so the type check of EVERY registered module runs. This
    is the worst case.
  - **Staged `.py` at the repo root** (`conftest.py`,
    `df_pytest_isolation.py`) — no module can own a repo-root path, so
    `root:type` runs pyright over those files
    (`scripts/hook_module_checks.py::root_units`). A root module other than
    `conftest.py` also runs the type check of every registered module, as
    `shared/` and `escalation/` do.
  - **A staged file `scripts/hook_file_readers.yaml` maps** — each
    matching entry's `reader:<id>` unit runs the tests that read that
    file: the entry module's `test_command` scoped to its node ids, serial
    (task 12714). Measured on a loaded host on 2026-12-04:
    `dark-factory-orchestrator.yaml` runs the lifecycle-registry tests,
    about 35-75 s; `fused-memory/config/config.yaml` about 10-30 s; a
    `*.json`/`*.jsonl`/`*.csv` about 7 s; an edit to the map itself about
    50 s. A file the map does not name costs what it did before, and a
    mapped file the screen also reads runs both.
  - **A staged file under `plans/`, `docs/` or `review/`, or a
    `*.yaml`/`*.json`/`*.md` outside a workspace package** — the
    whole-tree screen runs the `scripts/merge_screen.yaml` checks: about
    10 s warm and 45 s cold, as measured in
    `plans/merge-pre-verify-screen-prd.md` §3, decision 4.
  - **Nothing above** — the hook prints `pre-commit: merge-gate checks
    skipped (no staged file maps to a module, a reader or the screen) in Ns`. A
    commit like that needs no bumped timeout: reach for a plain gated
    `git commit --only <paths>` first.

  The hook prints each unit it runs and the elapsed time. A module type
  check can take minutes: the measurements are recorded at
  `scripts/orchestrator.yaml::type_check_command` and
  `shared/orchestrator.yaml::type_check_command` (orchestrator's pyright).
  For any commit that runs a module check, pass a generous timeout (five
  minutes or more) to whatever runs the commit, or run it detached and
  poll, so a default timeout does not kill it mid-hook. `--no-verify` still
  bypasses the hook, as it does for any git hook.
- **Never run `git stash`** in the main checkout: the stash stack is
  consumed by the merge worker's own advance path, so a stash you push can
  be popped out from under you by an unrelated process. Park work-in-progress
  as commits on a branch instead.
- A pure docs-only commit landing under contention (index lock held by a
  concurrent process) may use `--no-verify` — docs changes don't need the
  code-quality hooks, and retrying past a lock contest is safe for a
  no-code change. Reach for `--only` first regardless. A docs-only commit
  pays for the screen (about 10 s warm) when it stages anything under
  `plans/`, `docs/` or `review/`, or a `*.yaml`/`*.json`/`*.md` outside a
  workspace package, root-level docs such as this file included. A
  yaml or data file the reader map names also runs its `reader:` unit, up
  to about a minute for `dark-factory-orchestrator.yaml`, so pass a
  `300000` ms timeout for that commit. Other docs-only commits skip the
  merge-gate checks. Either way, `--no-verify`
  is a last resort for genuine index-lock contention, not a way to dodge
  a slow hook.

---

## 9a. Cross-repo lock-charter reconciliation

dark-factory and the sibling **reify** repo each carry a copy of the
lock-charter file-path allowlist (`FILE_EXTENSIONS` /
`EXTENSIONLESS_FILENAMES`). They must agree. Until task 11623 that agreement
was checked *live, in-suite*, on the merge-verify critical path, so a verdict
depended on whichever reify HEAD the verifying host had checked out. That is
why the 2026-07-29 incident happened (reify widened its allowlist 36 → 58 with
no dark-factory change involved, and every dark-factory worktree's full suite
went red), and why reify's 2026-11-23 `sccache` addition reddened unchanged
main on one host and a correct mirror fix on another.

**The merge gate no longer reads any reify checkout.** The lock-charter suites
pin committed data only: each vector copy against the literals in its own test
file (`shared/tests/test_locking.py`,
`fused-memory/tests/test_lock_charter_guard.py`), fused-memory's copy against
`shared.locking` (`test_gamma_vectors_match_shared_locking`), and this
checkout's own tracked corpus
(`tests/repo_guards/test_lock_charter_tracked_corpus.py`). A reify-side change
to its extension or extension-less list no longer reds any dark-factory merge,
on any host.

The cross-repo comparison runs **nightly at 01:45** instead, through
`lock-charter-drift-check.timer` ([§12](#12-nightly-maintenance-timers)). Its
wrapper, `scripts/lock-charter-drift-check.sh`, runs
`scripts/lock_charter_drift_heal.py` against `/home/leo/src/reify`
(`REIFY_REPO` overrides that path), which routes the outcome:

- **`drift`** files **one** heal task, deduped on metadata
  `x_lock_charter_drift`. It names every drifted name, split into
  only-in-reify and only-in-dark-factory, and the four files a mirror edit
  touches (`HEAL_SITES`: both vector copies and both test vectors). While that
  task is open, a persisting drift adopts it instead of filing again; once it
  is done or cancelled, renewed drift files a fresh one.
- **`unavailable`** files one `escalate_info` (category `infra_issue`) in slot
  `lock-charter-drift:unavailable`, skipped while one is pending there.
- **`ok`** calls nothing.

To see what the nightly run would route, without calling either MCP server:

```bash
uv run --project shared python scripts/lock_charter_drift_heal.py --dry-run
```

The comparison itself still runs by hand. Run it whenever either repo's
allowlist changes, and to confirm a heal task's mirror edit is complete (it
exits 0):

```bash
uv run --project shared python scripts/check_lock_charter_drift.py
uv run --project shared python scripts/check_lock_charter_drift.py --json
uv run --project shared python scripts/check_lock_charter_drift.py \
    --reify-repo /path/to/reify
```

Both scripts locate the reify checkout by `--reify-repo`, then `$REIFY_ROOT`,
then a marker-bound nearest-ancestor walk — the single-sourced resolution in
`shared/src/shared/reify_checkout.py`.

### The three exit codes

There is deliberately **no skip state**: an absent or unrunnable sibling is
reported as loudly as real drift, so a comparison that did not happen can
never read as a pass.

| Exit | Status | Meaning |
|---|---|---|
| `0` | `ok` | Both vectors agree and reify's tracked corpus is fully covered by the allowlist. |
| `1` | `drift` | The two repos disagree, a tracked reify path has an extension the allowlist rejects, or (the `extensionless` part) a tracked reify file with no extension is not allowlisted or an allowlisted name is also a reify directory. |
| `2` | `unavailable` | The comparison **did not happen** — no reify checkout found, no guard script, the guard exited non-zero, it timed out, or the corpus sweep could not run. |

### Attribution contract

Read the outcome as a statement about the *pair of repos*, not about
whatever dark-factory branch happens to be under test:

- **`drift` is a cross-repo MIRROR gap, owned by the heal task the nightly
  run files. It is NEVER a fault in any dark-factory branch.** Do not debug,
  revert, or re-dispatch a task on the strength of a drift result; advance the
  heal task instead.
- **`unavailable` is not a pass.** Nothing was compared. Fix the
  availability problem (check out the sibling, correct `$REIFY_ROOT`, repair
  the guard script) and re-run before drawing any conclusion.

### A SKIP is no longer readable as a PASS

The same "absence is not evidence" rule now holds inside the bare-main
health probe (task 3226). The probe records **skipped** test ids separately
from failing ones (`verify._BASELINE_SKIPPED_IDS_CACHE`, seeded from the
same single probe that seeds the failing baseline), because a test's absence
from the failing baseline conflates two different worlds:

- main **ran** it and it passed → the branch broke it (task fault);
- main **never ran** it → the id diff is evidence of nothing.

"Skipped" means never executed: an xfail ran, so it is not in that baseline.

`verify.partition_new_failing_ids` splits the new branch-failing ids into
attributable ones and ones main skipped, and both consumers use it. When
**every** new id was skipped on main,
`verify.verify_failure_is_preexisting_on_main` does not return the task-fault
verdict from the id diff. It logs the ids and falls through to the
`(category, cause_hint)` signature comparison. A single id that main ran
green still blames the branch. The merge-queue branch-block reason uses the
same split: "N new failing test(s) not present on main" counts only tests
main actually ran, and skipped-on-main ids get their own clause saying they
are not evidence of a branch fault.

Both refinements are **cache-only** — they never trigger a probe on the
critical path — so a cold cache degrades to the previous behaviour exactly.

---

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Orchestrator won't start; dirty-tree escalation filed | The `project_root` checkout has uncommitted tracked changes at startup (the dirty-tree guard) | If a live human/agent session owns those changes, wait for it — never commit or stash over live work-in-progress. If it's genuinely stray state, resolve manually then restart the unit |
| Orchestrator won't start; systemd shows the unit failed/inactive repeatedly | A stale `orchestrator.lock` file is held by a dead (zombie) PID from a previous crash | `systemctl --user stop orchestrator-<name>.service` then `start` — the stop path clears the lock; starting fresh re-acquires it |
| Newly-created unit crash-loops every ~60s with "No pending tasks" | The unit was enabled/started before any task existed in `pending` (see [§3](#3-running-the-factory)) | Confirm `orchestrator status --config <path>` shows ≥1 pending task before enabling the unit; disable it in the meantime |
| Escalation MCP calls time out or connect-refuse from a Claude session | The target project's `.mcp.json` escalation port doesn't match its `dark-factory-orchestrator.yaml`'s `escalation.port` | Sync the two files — the port is per-project and must match exactly; see [SETUP.md](SETUP.md) for the onboarding step that sets both |
| Escalation MCP calls (`get_pending_escalations`, `resolve_issue`, `merge_request`) time out for minutes while the orchestrator process is alive, and the journal shows starlette `ClientDisconnect` tracebacks | The orchestrator's single event loop is blocked by synchronous work, and the in-process escalation server shares that loop | `journalctl --user -u orchestrator-<name>.service \| grep loop_stall:` — the `blocked for Ns so far` WARNING from `shared/src/shared/loop_stall.py::LoopStallMonitor` carries the loop thread's stack, which names the blocking call. File it as an INV-8 defect with that stack (recursive deletes already run off-loop through `orchestrator/src/orchestrator/tree_removal.py::remove_tree`). A call that failed during a stall may still have applied, so re-read state before retrying a `resolve_issue` |
| Reconciliation escalation queue looks permanently poisoned for a project | The project's `project_id` was never registered on fused-memory's `DASHBOARD_KNOWN_PROJECT_ROOTS` before its first task was queued | This must be prevented, not fixed after the fact — always complete project registration (factory-init Stage 6) before queuing any task. If it's already happened, this needs an operator-level fused-memory intervention, not a task-level fix |
| A task blocks at VERIFY with failures unrelated to its own changes | Verification currently runs test/lint/typecheck **repo-wide** by default, not scoped to the task's own modules | Check whether the failures are pre-existing on main outside the task's scope; if so, fix main's cleanliness first (module-scoped verification is planned but not yet implemented) |
| An agent reports `AttributeError` / assertion mismatches **in its own shell** for code it just wrote in a worktree | An interactive session inherits its launching shell's environment, often the MAIN checkout's `VIRTUAL_ENV`, so a first-party `import` resolves main's editable source rather than the worktree's edits. Dispatched agents are scrubbed of Python-env selection (`shared/src/shared/python_env.py::without_python_env_selection`, which Claude spawns reach via `shared/src/shared/secret_env.py::agent_subprocess_env`; task 7399), so they hit this only by naming main's `.venv/bin/python` in a worktree without its own `.venv`; a bare `python` there is the system interpreter, which fails the import instead. A worktree gets its own `.venv` only once it has been cold-verified (`verify_cold_preprovision_command`, `uv sync --all-packages && npm ci …`, runs inside it). **Verify itself is insulated and this cannot cause a VERIFY-stage failure**: every verify command is spawned through `orchestrator/src/orchestrator/verify.py::_target_subprocess_env`, which strips `VIRTUAL_ENV` and drops the venv's `bin` from `PATH` so the target resolves its OWN `.venv` (the 2026-05-29 ghost-venv fix) | Trust verify's result over a hand-run import — verify is the one reading the worktree. In a dispatched agent, name the worktree's own `.venv/bin/python`. Use the one-line provenance check in `### Locating installed code` in `CLAUDE.md` to see which tree a shell import actually came from. A genuine verify-stage interpreter fault looks nothing like this (hundreds of `could not be resolved` imports, `pytest` among them); it is detected by `orchestrator/src/orchestrator/verify_classify.py::is_interpreter_missing_workspace_packages` and held as an infra issue rather than blamed on the branch |
| A fused-memory offline-lane pass is recorded as an outage on a line starting `falkordb: ` (with the container stopped, measured: `falkordb: connect: ConnectionError`), or a fused-memory test session under the lane exits 4 at start with `the scratch FalkorDB at redis://localhost:6380 is not reachable` | The scratch FalkorDB (compose service `falkordb-scratch`, `127.0.0.1:6380`) is not running. Docker restarts it on its own unless someone stopped it, and nothing else starts it; see [§8 The scratch FalkorDB](#the-scratch-falkordb) | `docker compose -f /home/leo/src/dark-factory/fused-memory/docker/docker-compose.yml up -d --no-deps falkordb-scratch`, then `docker exec docker-falkordb-scratch-1 redis-cli ping`. If `GRAPH.LIST` there lacks `evalmem_lme_ref_incumbent_a`, seed it with `scripts/seed_scratch_reference_graph.py`. The next lane pass runs normally |
| All work across the fleet stalls; every account shows capped | The multi-account usage gate is **all-or-nothing per scope**: capacity in a scope only frees up once at least one account is uncapped for it | Check account-level cap/reset times; this self-heals once any single account resets — it is not a per-request failure to retry individually |
| A burst of zero-output invocations across many tasks at once | Usually a transient upstream 5xx (529 overloaded), not a real failure. Since task 3316 an execute-phase zero-output result carrying a 5xx requeues through the scheduler's transient lane instead of blocking | Read the task's evidence under its TASK root, `<worktree base>/.task-meta/task-<id>/` (for this repo `.worktrees/.task-meta/task-<id>/`; path owner `orchestrator/src/orchestrator/artifacts.py::TaskArtifacts.zero_output_evidence_path`): execute writes `zero_output_evidence-iter<N>.json` and planning writes `zero_output_evidence-plan<N>.json`, and both carry `proc_tree` (its WCHAN column shows where a local wedge is blocked). A `ZERO_OUTPUT_HANG_REASON` block's detail names the exact glob. `api_error_status` in 500-599, with the provider's error in `output_tail`, is a provider outage: wait it out, and do not switch accounts or treat it as a code regression. `api_error_status: null` with `transcript_turns: 0` is a local wedge: read `proc_tree` and `stderr_tail`. Check host health via PSI (`full` pressure), not load average |
| Every open Claude session's fused-memory MCP calls fail at once, each within a second, with the harness's `Unable to connect. Is the computer able to access the url?`; on Claude Code ≥2.1.280 the server's tools can then be withdrawn from the session until a manual `/mcp` | Port 8002 is **closed**: the request never reaches the server, so no backing store is involved, and nothing is worktree-specific (8002 is host-global). Under socket activation a `restart`, a watchdog revive (`scripts/orchestrator-watchdog.py::restart_unit`) or a crash keeps 8002 bound, and a client waits rather than being refused. The port closes only on a deliberate `systemctl --user stop`/`disable` of `fused-memory.service` (its `ExecStopPost` stops the socket), on the port-change stop-then-start, when a crash loop exhausts the service's `StartLimitBurst` (systemd fails the socket with result `service-start-limit-hit`; the crash is in `journalctl --user -u fused-memory.service`), or on a host where `fused-memory.socket` is not installed — see [§8 Socket activation](#socket-activation-mcp-ports-survive-restarts) and [§8 fused-memory liveness revive](#fused-memory-liveness-revive). Before 2026-09-29 every restart closed it for the whole restart; the 2026-09-19 sighting (codebook `entry-cand-20260919-3`) was two calls refused during a watchdog revive's 40s start | Check that `systemctl --user show fused-memory.service -p TriggeredBy` prints `TriggeredBy=fused-memory.socket`; if it does not, install the socket per [§8 Socket activation](#socket-activation-mcp-ports-survive-restarts). Prefer `restart` over `stop` then `start`. Run `/mcp` in any session whose fused-memory tools were withdrawn, then retry the failed call: its payload never left the client. A **manual** stop or restart of fused-memory still needs explicit operator sign-off, because it is one shared process and affects the whole fleet, not one project |
| `Permission denied` reading `/proc/<pid>/environ` while diagnosing a systemd --user unit's `PATH` or environment, or a unit failing `ENOENT` on a binary that `which` finds | That pid is the user manager, whose environ is readable or not depending on its capabilities, and is the wrong layer anyway. Or the unit is `DRIFTED`: it still has the environment of its last start | [§3 Inspecting a unit's live environment](#inspecting-a-units-live-environment) |
| `escalation-watcher-auto` rotations respawn continuously while the L1 queue shows only `esc-task-path-guard*` records, and each rotation resolves nothing | The path-scope guard files its rejection / advisory audit records at `level=1` under a **synthetic anchor** `task_id` — no such task exists. Until the record reaches a terminal state it stays `pending`, and the supervisor's pre-boot precheck (`orchestrator/src/orchestrator/harness.py::_watcher_has_actionable_l1`) counts any pending un-promoted L1 whose triage stamp is not current as actionable, so it keeps spawning rotations. The respawn symptom therefore comes from UNSTAMPED records: a `stamp_triage` hides a record from the precheck for up to `escalation/src/escalation/triage_ack.py::TRIAGE_ACK_STALENESS` (6 h), after which a rotation's carve-out closes it | Expected, and clears on the first rotation that actually reaches the record — the watcher's `scope_violation` recipe has an audit-only branch that closes these `close_only`/`benign` (see `skills/escalation-watcher-auto/SKILL.md`). **Do not `stamp_triage` these records**: a stamp reaches no terminal state, so the record only sits uncleared, hidden from the precheck, until the stamp goes stale, and a rotation that does run before then drops it at the drain filter before the auto-close branch is consulted. The recipe carves these out of that skip; a rotation running an older copy will not. If they persist beyond that, check the drain-filter carve-out is present, then compare the branch's tokens against `_ANCHOR_TASK_ID` / `_AGENT_ROLE` in `fused-memory/src/fused_memory/middleware/scope_violation_escalator.py` for producer drift. Do **not** "fix" this by re-gating the producer — the guard is the census, and the one deliberate bypass (`routing_override_reason`) already returns before any verdict or escalation fires (`fused-memory/src/fused_memory/middleware/task_interceptor.py::TaskInterceptor._path_guard_or_skip`), so there is nothing left to gate |
| Two branches that each moved `orchestrator/tests/merge_lane_ratchet_baseline.json` conflict on it (a probe bounce or a stopped merge), although they moved different code | The structured merge driver `.gitattributes` names (`merge=ratchet-baseline`) is not installed in this host's `.git/config`, so git falls back to its line merge, which conflicts whenever two branches touch one baseline row; or the driver REFUSED this pair (it says why on stderr: two different changes to one scalar, a row deleted on one side and changed on the other, two insertions at one place in a path list) and wrote git's own text merge with markers. The probe (`git merge-tree` at `project_root`) reads attributes from `project_root`'s working tree, so it composes only once `.gitattributes` is on main and `project_root` has re-synced | `git config --get merge.ratchet-baseline.driver` on the host: empty means run `python3 scripts/merge_lane_ratchet_merge.py install` from the main checkout (it writes the shared `.git/config`, so it covers every linked worktree; `scripts/setup-host.sh` step 9 does the same on a new host). A merge or probe that instead DIES with `fatal: custom merge driver ratchet-baseline lacks command line` (exit 128) means a `merge.ratchet-baseline` section without its `driver` key: `git config --remove-section merge.ratchet-baseline`, then install. A refusal is an ordinary conflict: resolve the code, then regenerate the baseline with `python scripts/merge_lane_metrics.py --write-baseline orchestrator/tests/merge_lane_ratchet_baseline.json`. While a driver merge runs under the probe, git leaves transient `.merge_file_*` files in `project_root`; they are untracked and gone when the probe returns. A raise is never authorized in the baseline file itself: it is one new file under `orchestrator/tests/merge_lane_ratchet_raises/`, which never conflicts |
| `git commit` finishing a merge (one stopped on another file) is refused by the ratchet commit gate for a baseline raise over its 3-way bound, and `--write-baseline --authorize-raise` then prints `no measure rose; nothing recorded` | The staged baseline holds more than merging both parents can (`scripts/merge_lane_ratchet.py::_both_moved_bound`; two raises of one measure compose, so the ratchet-baseline merge driver's own `ours + theirs - base` passes), and the excess is the merge's own raise; but the file on disk already holds that value, so the write gate sees nothing rising | `git checkout HEAD -- orchestrator/tests/merge_lane_ratchet_baseline.json` (ours; `--ours` does nothing once the driver resolved the file), then `python scripts/merge_lane_metrics.py --write-baseline orchestrator/tests/merge_lane_ratchet_baseline.json --authorize-raise <task-id> --reason "<why>"`: it measures from ours, records the merge's own entry file, and the commit passes. The gate's refusal prints the same recipe |
| `scripts/setup-host.sh` §11 prints a `Network exposure:` FAIL, or `python3 scripts/check_network_exposure.py` exits 1 | Read the kind on each tagged line. `[exposed]`: a listener is bound to a wildcard address. That is `fused-memory.socket`'s `ListenStream` (`scripts/fused-memory.socket.template`), fused-memory's `server.host`, which binds `:8003` itself (`fused-memory/config/config.yaml`), or a compose `ports` entry without a `127.0.0.1:` prefix (`fused-memory/docker/docker-compose.yml`). `[not-listening]`: the named owner is down, or bound somewhere other than `127.0.0.1`. `[timed-out]`: an off-loopback connect was neither accepted nor refused, typically because a DROP rule hides whatever listens there; a timeout counts as a failure. `[unverified]`: an off-loopback connect failed with the errno the line names, so that address was not checked. `[source-error]`: `systemctl`, `ip` or the `docker container ls` query could not be read, usually because there is no user bus for `systemctl --user`, no `ip` binary, or no reachable docker daemon; every port it could still find was probed, and when the docker query failed, the port it asked about stays a `[not-listening]` failure. `[no-container]` is informational and never the cause of exit 1: an optional compose service has no container on this host, so nothing is expected on its port yet ([§8 Network exposure check](#network-exposure-check)) | Bind the named owner to `127.0.0.1` in its committed home and restart it. A socket's `ListenStream` change needs the stop-then-start in [§8 Socket activation](#socket-activation-mcp-ports-survive-restarts); for fused-memory that is `scripts/restart-fused-memory.sh --rebind-socket`. `plans/mcp-network-exposure-prd.md` tracks the loopback flip of today's known wildcard binds. Start a not-listening owner. For an unverified address, read the errno (a link going down, say) and rerun once the link has settled. For a source error, run the check as the login user with `XDG_RUNTIME_DIR` set; for the docker query, also check that this user can run `docker ps`. How to run the check: [§8 Network exposure check](#network-exposure-check) |
| A `recon_missing_index` escalation appears on the reconciliation queue (port 8103, `task_id` `graph:<group_id>`) | A registered graph lacks indices in the expected set, typically because a provisioning statement failed or the graph was born after the last restart and its first-write provisioning did not complete. `index_health.missing` names the specs | Read the `Index provisioning statement failed on graph` (or `did not complete`) journal line for that graph in `journalctl --user -u fused-memory`, fix what it names, then restart fused-memory (`scripts/restart-fused-memory.sh`, with operator sign-off): startup provisioning creates only what is missing. That restart is how the escalation's `ensure_indices(group_id=...)` suggestion is carried out, since no tool exposes it. The next reconciliation cycle re-checks it. See [§8 FalkorDB index provisioning](#falkordb-index-provisioning-expected-set-drift-the-bm25-canary-the-composite-trap) |
| A `recon_cycle_stalled` escalation appears on the reconciliation queue (port 8103, `task_id` `recon-<run8>`) | A reconciliation full cycle stopped advancing (no stage transition and no stage-CLI transcript write for longer than `reconciliation.cycle_progress_stall_threshold_seconds`) while `/alive` and `/health` stay green: a half-wedge. The detail names `project_id`, `run_id`, `stage`, `stage_run_id` and `last_progress_at` | First record whether the run is still in flight: from the checkout root, `curl -s --max-time 5 http://127.0.0.1:8002/health | python3 scripts/recon_busy_check.py` prints `busy` with one `recon_busy_cycle` line per run, or `idle`. Then read the journal (`journalctl --user -u fused-memory`) around `last_progress_at` for that `run_id`. A `cycle_progress_alarm: a check is still running` WARNING there means the alarm's own worker thread is blocked on transcript or queue I/O. No tool on this host shows the stuck coroutine's await chain: `py-spy dump --pid <pid>` shows thread stacks only, which helps when a worker thread is blocked, not when a coroutine awaits forever. Do not send SIGUSR1 for a stack dump: in fused-memory it starts a harness drain (`fused-memory/src/fused_memory/server/main.py::_register_drain_signal_handler`), which changes the state you are diagnosing. Do not restart without a diagnosis: a restart destroys the in-flight cycle and the evidence. The alarm never resolves its own record; `/recon-escalation-watcher` closes it once the run has advanced or ended. See `fused-memory/src/fused_memory/reconciliation/cycle_progress_alarm.py::CycleProgressAlarm` |
| A `durable_write_dead_letter` escalation appears (`esc-durable-write-dead-letter-N`, agent_role `fused-memory/dead-letter-guard`) | A durably-queued memory write exhausted its attempts and was **permanently abandoned** — `add_episode`, `add_memory`'s Graphiti leg, or a derived `mem0_classify_and_add` fact. The caller was already told it succeeded: the record's `reported_to_caller=` line says exactly what it was told (`add_episode` returned `status='queued'`; `add_memory` returned `stores_queued` containing graphiti), or says plainly that no synchronous claim was made — an `add_memory_graphiti` death carrying that neutral line came from `replay_from_store`, the operation's second producer, which has no caller and mints no `write_op_id`, so there is nobody to warn. One record folds every death sharing `(project_id, operation, error class)` — deliberately keyed on the error CLASS, not its message, because the esc-3561-3 errors carried a different uuid per write — so `dedupe_count` is the VOLUME, not the record count: 28 lost writes page once | Read **`post_execute` first**; it decides the remedy and the two are opposites. `True` means the backend write LANDED and only the post-write callback kept failing (`durable_queue.py::POST_EXECUTE_DEAD_PREFIX`), so a blind replay **duplicates** it — check `backend_ops` joined on `write_op_id`, never on `backend_ops.operation`, which is the literal `'add_episode'` for both the add_episode and add_memory_graphiti paths, before acting. `False` means the write never landed: `replay_dead_letters` is the safe default once the cause is fixed, `delete_dead_letters` only when the item is known unrecoverable. The escalation is self-sufficient for triage by design — corroborating PULL surfaces exist but are not substitutes: `dead_by_operation` on `get_queue_stats` / `memory_service.py::MemoryService.get_status`, and `reconciliation/queue_health.py::summarize_graphiti_queue_health`'s aggregate `dead_count`, both read the LIVE `write_queue` table and go to zero once `delete_dead_letters` sweeps the rows (that sweep had already erased 26 of the 28 rows in esc-3561-3). `dead_by_operation` is also GROUP-scoped, so a `project_id`-scoped call covers that project's Graphiti group only: a dead `mem0_classify_and_add` for the same project appears under group `mem0_<project_id>` or in the unscoped call, and `{}` from the scoped probe does not contradict the alarm. Anyone holding a `write_op_id` can read the durable per-write record via `write_journal.py::WriteJournal.get_write_op` (`terminal_status`/`terminal_error`, task 3582) |
| A reviewer verdict carried `note_dispositions` that were not applied: the info note is still pending after the review, or was later closed by the router or promoted instead of carrying the reviewer's class | One of four mechanisms. (i) The workflow rejected the entry: `orchestrator/src/orchestrator/escalation_router.py::reviewer_note_refusal` admits only a pending, router-owned info L0 of the reviewed task that is agent-filed, not mechanical, and not already held on a curator ticket, so an unknown id, another task's record, a non-info or eval-lane record, a harness or mechanical notice, or a router-disabled config is refused; a refusal logs the WARNING `info-l0-router: rejected the reviewer disposition` with the reason and emits `info_l0_dispositioned` with class `rejected_disposition`. (ii) `work` never closes a note, by design: it stamps the reviewer mark (triaged_by `reviewer-comprehensive/workflow`) and the exit router converts the note. (iii) The verdict was lost or errored, so nothing was applied: `TaskWorkflow._salvageable_verdict_payload` drops a malformed payload whole, and an ERROR verdict carries no dispositions (`orchestrator/src/orchestrator/review_payload.py::normalize_review`). (iv) Applying raised, which logs an exception and emits class `router-error` | Read the task's `info_l0_dispositioned` events (`class`, `reason`) and the journal WARNING to see which case applied. Nothing needs repairing, and a pending note must not be hand-closed: the exit finalizer, or the orphan reaper or startup amnesty, routes it, which is the designed backstop (`plans/info-l0-disposition-router-prd.md` boundary row 17). A `convert_to_task` L1 under `harness-info-l0-router` with reason `router_error` means the router already dismissed the note (`orchestrator/src/orchestrator/escalation_router.py::_promote` dismisses before it files the L1), so act on that L1, not the note. If the journal shows the ERROR `could not file its fallback L1`, the note is dismissed and its text survives only in that log line. A recurring (i) for the reviewer's own notes points at a briefing/eligibility mismatch; file it against `reviewer_notes` / `reviewer_note_refusal` |
| A `legibility census commit did not land`, `legibility census refused by its landing gate` or `legibility trickle codebook commit failed` escalation, or one that repeats nightly | The target's pre-commit hook or the census landing gate refused a machine-written legibility write, which was quarantined and rolled back | [§12 Unlanded legibility writes and the quarantine](#unlanded-legibility-writes-and-the-quarantine) |
| An orchestrator unit restarts every ~100 s | A startup step, or a crash site between steps, raises a process-killing fault on every start (a `BaseException` such as `SystemExit`, or a fatal step's refusal), so systemd's `Restart=` loops the unit. A non-fatal step that raises an ordinary `Exception` is reported on `orchestrator-startup-<step>` and skipped instead, and does not loop | `journalctl --user -u orchestrator-<name>.service` for the traceback. Then `sqlite3 <project_root>/data/orchestrator/runs.db "SELECT run_id, started_at, startup_completed_at, exit_reason FROM runs ORDER BY rowid DESC LIMIT 10"`: `startup_crash:<site>` names the step, or `before-first-step` / `after-<step>` for a crash between steps; `cancelled` is a SIGTERM; `startup_completed_at` is written the moment startup finishes (`orchestrator/src/orchestrator/run_store.py::RunStore.mark_startup_completed`), so a NULL `exit_reason` with it set is a start that came up: still live, returned cleanly, or killed later (SIGKILL included). Both NULL is a start still in startup, or one killed before it came up, unless the journal shows the WARNING `Failed to record startup completion for run <run_id>`: that start came up but its stamp failed (`orchestrator/src/orchestrator/harness.py::Harness._stamp_startup_completed`). `cat <project_root>/data/orchestrator/startup_failures.json` shows the current streak. After 3 consecutive crashes at one non-fatal step, the next start skips that step and files the born-at-L2 `orchestrator-startup-crash-loop` (`orchestrator/src/orchestrator/startup_steps.py::page_crash_loop`); a fatal step, or a crash outside any step, still runs and pages the same way. The `finish_startup` of a start that comes up clears the journal, so fix the cause before the next restart. A crash the process cannot record itself (SIGKILL, an import error) is the [§8](#8-fleet-redeploy--watchdog) watchdog's `orchestrator-crash-loop-<unit>` page instead |

---

## 11. Cost & capacity

**Daily cost ceilings** — trailing-24h USD trip wires that pause the
scheduler (`cost_ceiling_watcher_exceeded` / `cost_ceiling_orch_exceeded`)
when crossed. Both are **restart-tier** (not in the hot-reload allowlist —
unlike the per-role `budgets.*` knobs, which are green-tier; when in doubt,
check `applied`/`restart_required` on your reload call, per
[§6](#6-config-reload-vs-restart)):

| Knob | Default | Scope |
|---|---|---|
| `watcher_daily_cost_ceiling_usd` | `150.0` | All `escalation-watcher` (L1 auto-triage) invocations for the day |
| `orch_daily_cost_ceiling_usd` | `10000.0` | All orchestrator invocations (every role) for the day |

**Multi-account failover (`usage_cap.*`)** is on in every shipped config. A
pool whose roster resolves no token is EMPTY, and every invocation then raises
in `UsageGate.before_invoke`: the gate never adopts the operator's `~/.claude`
login unless told to (ruling 2026-11-01, task 8161). A single-user setup has two
supported routes: `usage_cap.enabled: false`, or
`usage_cap.fallback_to_default_credential: true` (interactive or single-user
only: the whole fleet then rides that login). The pool
(`usage_cap.accounts_file` → an external YAML of `oauth_token_env` entries
resolved from `.env`) gives the orchestrator per-account failover when
one account gets capped, plus the per-(account, model) scoped-cap
dimension described in [§7](#7-model-routing). This whole block is
restart-tier, not hot-reloadable.

**Park-and-stop breaker.** If ≥15 distinct tasks transition to `blocked`
within a rolling 1-hour window, the scheduler pauses itself entirely — no
new dispatch, and the merge queue drains what's in flight but accepts
nothing new. This is a circuit breaker against a systemic problem causing
a blocking cascade, not a per-task limit. Recovery is **not** automatic:
an operator must call `mcp__escalation__resume_scheduler` once the
underlying cause is understood and addressed. Check `get_pending_escalations`
first — a park-and-stop trip is usually accompanied by a cluster of related
escalations worth triaging before you resume, not just resuming blind.

### The allowance reserve (`reserve:` in `config/usage-accounts.yaml`)

The shared accounts file names one account, `max-h`, as a reserve (design:
`plans/allowance-reserve-by-account-prd.md`; rulings Leo 2026-11-16, amended
2026-11-17). Until 36 hours before its Monday 21:00 UTC reset, `max-h` serves
only `pinned`, `critical` and `high` tasks and essential calls. From then
until the reset it serves everyone, and is tried first. `max-b` stays listed
too (ruling 2026-10-06: never disabled or commented out).

- **It takes effect per process.** The accounts file is read only at process
  start, so each orchestrator, the memory service's curator and the nightly
  jobs pick the block up at their next restart. Until the next redeploy
  ([§8](#8-fleet-redeploy--watchdog)) the fleet is mixed.
- **Turning it off.** Remove the `reserve:` block from the accounts file and
  restart. `max-h` stays listed and returns to being an ordinary last-in-order
  account. To stop admitting pinned work only, remove `pinned` from
  `admit_tiers`.
- **What is admitted.** A task with an operator pin and, once task 9939 lands,
  the unfinished prerequisites of one. A pin set by the starvation watchdog
  does not admit a task, because that pin is dropped the moment the task
  starts; such a task is judged by its own tier.
- **A held task** keeps its fairness parks. A held pinned task loses its pin
  reservation.
- **Report** (delivered by task 10433).
  `scripts/allowance_reserve_report.py` prints one section per
  reserve week (reset to reset). `--state --since TIME` prints only the state
  each store's process last reported, and exits non-zero if any store has no
  `active` row newer than `--since`: use it to see which processes have picked
  the block up.
- **Events.** In each caller's `account_events`: `reserve_config` (`active` or
  `invalid`, with the next reset and release), `reserve_wait_started` and
  `reserve_wait_ended`, `reserve_served`, `reserve_schedule_drift` and
  `reserve_account_unavailable`. In the orchestrator's event store:
  `dispatch_reserve_hold` and `reserve_slot_wait`.

Check what the live file says, from the repo root. It prints the details the
`reserve_config` event records (state, reason, next reset, release time), or
`no reserve: block` when the block is absent or the file does not resolve.
From a Wednesday the release is a Sunday at 09:00 UTC; a `release_at` in the
past means the reserve is released now, until `next_reset`:

```bash
uv run --project shared python -c "from datetime import UTC, datetime; from shared.config_models import UsageCapConfig; from shared.account_reserve import config_event_details; r = UsageCapConfig(accounts_file='config/usage-accounts.yaml').reserve; print(config_event_details(r, datetime.now(UTC)) if r else 'no reserve: block')"
```

### Per-write telemetry (duration + tokens)

Every Layer-2 `backend_ops` row in the fused-memory write journal records how
long its backend call took. Every graphiti write that ran the LLM extraction
pipeline also records the tokens its LLM client recorded for it. To read both
per write:

```bash
uv run --frozen --project fused-memory python \
    fused-memory/scripts/telemetry_query.py --since 2026-10-04T00:00:00Z --limit 50
```

It prints one JSON object per row, most recent first. `--since` is the lower
`created_at` bound, any ISO-8601 timestamp (a naive one is UTC), and defaults to
24 hours ago. `--limit` defaults to 50. The script runs
`fused-memory/src/fused_memory/services/write_journal.py::OPERATOR_TELEMETRY_QUERY`,
the only copy of the SQL, over a read-only connection. The query range-seeks
`idx_bo_created`, so it is safe against the serving instance's live journal.
That journal is the script's default `--journal`:
`/home/leo/src/dark-factory/data/reconciliation/write_journal.db`. A journal
that no serving instance has opened since this column shipped has not been
migrated yet, and the script reports `no such column: bo.duration_ms`.

How to read the columns:

- **`duration_ms`**: NULL means the row predates the column, since it is not
  backfilled. A value is the measured backend-call time in milliseconds. It
  excludes durable-queue wait and identity-lock wait, so it is the backend's
  own latency.
- **`input_tokens` / `output_tokens` / `total_tokens` / `llm_calls`**: populated
  only on graphiti writes that ran the LLM extraction pipeline (`add_episode`
  and `add_memory_graphiti`). They are NULL everywhere else, including on every
  historical row. Attribution is exact: each write is credited by asyncio
  context, so concurrent writes sharing the one LLM client do not bleed into
  each other. What gets credited is what upstream graphiti's client records,
  which is not every token spent. On the OpenAI-shaped arms (the shipped
  `openai` default and both `openai_generic` modes), a call records only its
  successful attempt, as one `llm_calls`. An attempt that failed validation and
  was re-prompted is not counted, and a call that exhausted its retries records
  nothing. So on a retried or failed write these columns under-count the real
  spend. Other providers follow their own upstream client's accounting.
- **`operation`** comes from `write_ops`, joined through `write_op_id`, so
  `add_episode` and `add_memory_graphiti` stay distinct.
  `backend_ops.operation` reads `add_episode` for both.

### Rejected add_memory writes (`rejected_writes`)

The same write journal,
`/home/leo/src/dark-factory/data/reconciliation/write_journal.db` (the server's
`reconciliation.data_dir`), has a `rejected_writes` table. Each row is one
add_memory write that a gate soft-blocked: the full submitted content and
metadata, the project and agent, the session where it is known, which gate
refused it, and what the caller was told.

- **`gate`** holds one of the nine
  `fused-memory/src/fused_memory/services/rejected_writes.py::RejectingGate`
  values: `mcp_markup` (the boundary markup guard), the six recon and flag
  gates in the add_memory tool body, `topic_cluster` and `near_duplicate`.
- **`refusal`** is the JSON block or guard payload the caller received, and
  **`error_type`** is its `error_type`. `near_duplicate` rows also fill
  `matched_memory_id` and `similarity` (the cosine the block reported).
- **`mcp_markup`** rows are recorded at the dispatch boundary, before the
  add_memory body runs. Their `category`, `project_id`, `agent_id`,
  `session_id` and `metadata` are what the caller sent or, for a parameter the
  leak swallowed into the content, the value the guard recovered into
  `refusal`'s `repaired_call`. `project_id` is canonicalized as the tool-body
  gates record it, except a path-shaped one, which is kept as sent. `content`
  is always the raw submission. Unlike
  the eight tool-body gates they get no fallback from the MCP session: no
  client-name `agent_id` and no `mcp-session-id` `session_id`
  (`fused-memory/src/fused_memory/server/tools.py::_resolve_identity`), so a
  markup row's `session_id` is usually empty.
- The startup retention sweep never prunes the table
  (`fused-memory/src/fused_memory/services/journal_retention.py::TABLES_WITHOUT_RETENTION`).

In code, read it with `WriteJournal.get_rejected_writes(since=..., until=...,
gate=...)` or `WriteJournal.count_rejected_writes_by_gate(since=..., until=...)`
(`fused-memory/src/fused_memory/services/write_journal.py`). Ad hoc, a read-only
sqlite3 query works against the live journal; `created_at` is indexed:

```bash
sqlite3 -readonly /home/leo/src/dark-factory/data/reconciliation/write_journal.db \
    "SELECT gate, COUNT(*) FROM rejected_writes
     WHERE created_at >= '2026-12-01T00:00:00+00:00' GROUP BY gate ORDER BY gate"
```

To get a guard's false-positive rate without agent transcripts, read its rows'
`content` and `refusal` and judge each refusal. The two procedural_knowledge
guards (`topic_cluster`, `near_duplicate`) fire only where `write_triage` is
off. Production runs it on, and there an explicit Mem0-primary write is
redirected instead of refused, so expect few such rows.

---

## 11a. Verify-result cache

The verify-result cache replays a unit's recorded green instead of re-running
it, when the unit's spec hash and every keyed input are identical. It never
narrows a plan: the plan is computed exactly as without the cache, and the
cache only decides whether a planned unit executes or replays. Design, keys,
registry and amendments A1–A6 are in
[`plans/verify-result-cache-prd.md`](plans/verify-result-cache-prd.md); this
section is the operator surface only.

**Rulings.** R-cache-1 (Leo, 2026-09-19): a per-unit green replay is evidence,
not a skipped gate. R-cache-2 (Leo, 2026-11-14): greens serve across hosts. The
ruling text has one home, the PRD's § "Pre-conditions for activating"; read the
conditions there.

### Modes

`verify_cache` in `dark-factory-orchestrator.yaml`
(`orchestrator/src/orchestrator/config.py::VerifyCacheConfig`) holds one mode
per verify role. Each is its own green-tier reload leaf, so
`mcp__escalation__reload_config` applies a change without a restart.

| Key | Values | Default |
|---|---|---|
| `verify_cache.task_mode` | `off` \| `log` \| `on` | `off` |
| `verify_cache.merge_mode` | `off` \| `log` \| `on` | `off` |
| `verify_cache.remote_task_mode`, `verify_cache.remote_merge_mode` | `off` \| `log` \| `on` | `off` (arrive with task 9123, γ2) |
| `verify_cache.remote_candidates_per_unit` | int cap on shipped candidates per unit | arrives with task 9123 |

- `off`: no decision, no recording.
- `log`: every unit still runs and its green is recorded; a unit whose key
  matched a recorded green is stamped `would_hit`. A matched unit that then
  runs red is stamped `ran_red` with the matched green's `evidence_event_id`:
  a red the cache would have landed
  (`orchestrator/src/orchestrator/verify_evidence.py::VerifyUnit.would_have_leaked`).
  Nothing is replayed.
- `on`: a matching unit is replayed and not run.

Each mode rolls out `off` → `log` for three days → `on`, per role and (once
γ2 lands) per remote mode, each with its own three-day `log` window.

**Task and merge are independent values.** The task role may go `on` before the
audit (task 5655) lands while the project's merge gate runs
`merge_verify_breadth: "full"` (the default): that gate still runs every unit a
task-role replay skipped, so a task-role false hit cannot land a red on main. A
project set to `scoped` keeps `task_mode` behind the audit too. The merge role (and `remote_merge_mode`) stays
behind the audit: `merge_mode: on` waits for task 5655 and task 9094. The audit
runs test legs only, and
`orchestrator/src/orchestrator/merge_lane/gates.py::_type_covered_modules`
counts a `cache_hit` type unit as coverage, so a replayed pyright unit would be
neither audited nor re-checked by the pre-advance unscoped type gate. Before flipping a role
to `on`, check its `log` window for a `ran_red` unit carrying an
`evidence_event_id` for a cause the branch's own diff explains; spurious reds (infra kill, worker crash,
deploy clock, known load flake) do not block the flip.

A remote dispatch (verify on a `verify_runners` host) runs under the more
conservative of the role's mode and the remote mode, so a runner never replays
while the role is still in `log`. A runner's own config cannot turn replay on:
the mode and the kill-switch state ride the dispatch. The runner decides against
a view of recorded greens the dispatcher ships; the dispatcher re-reads the
registry before it uses a returned hit. These keys arrive with task 9123; until
it lands, a remote dispatch carries no view and every cacheable remote unit
reports `unavailable` (see "Reading a verify event" for the units that do not).

Current state: `orchestrator verify-cache status --config <path>` prints each
role's mode, the registry's recorded greens by tier, and the kill switch. It is
read-only and never creates a registry.

### Reading a verify event

`merge_verify` and `workflow_verify` events carry `plan_hash`, `cache_mode` and
`units: [{unit, tier, key, outcome, evidence_event_id, reason}]` (shape:
`orchestrator/src/orchestrator/verify_evidence.py::VerifyUnit.to_dict`). A unit's
`key`, `evidence_event_id` and `reason` can be null. `plan_hash`, `cache_mode`
and `units` are all null on a verify with no verdict
(`orchestrator/src/orchestrator/verify_evidence.py::verify_event_fields`);
`plan_hash` is also null when no plan ran, and `units` when the result recorded
none (an older remote's). The pre-merge re-verify emits its own
`workflow_verify` row, distinguished by its site.

| Unit outcome | Meaning |
|---|---|
| `ran_green` / `ran_red` | The unit executed; nothing was replayed. Without an `evidence_event_id` there was no cache involvement (`off` mode, a miss, or a never-cache class), or the red ran under an `unavailable` or `disabled` decision, which the unit's `reason` names. In `log` mode a `ran_red` may carry `evidence_event_id`, naming the green a replay would have served: that unit is a leak the cache would have landed (`VerifyUnit.would_have_leaked`) |
| `cache_hit` | Replayed, not run. `evidence_event_id` names the verify event whose green it replays; that event names the host that ran it, so a cross-host replay is traceable through it |
| `would_hit` | `log` mode: the key matched a recorded green, and the unit ran anyway and passed. A matched unit that ran red is a `ran_red` with `evidence_event_id` (row above) |
| `unavailable` | The cache could not decide, and the unit ran and passed. Causes include no registry on this host, an unreadable registry, a code identity its keys need was missing, a working copy that differed from HEAD, a toolchain (venv, lockfile) that could not be read, and a decision that itself failed (`orchestrator/src/orchestrator/verify_cache/replay.py::plan_replay`, `orchestrator/src/orchestrator/verify_cache/policy.py::decide`). The unit's `reason` names the actual cause and is the authority. A red is `ran_red`, with no `evidence_event_id`. It is never an error |
| `disabled` | A decision, never an event value. Under the kill switch every unit runs, and a cacheable unit shows as `unavailable` if green or `ran_red` if red, the unit's `reason` naming the disable deadline (`orchestrator/src/orchestrator/verify_cache/policy.py::_decide`) |

Some units are settled before the registry or the kill switch is read, so they
show plain `ran_green`/`ran_red` under the kill switch and on a host with no
registry alike:

- every unit of a role in `off`, which decides nothing
  (`orchestrator/src/orchestrator/verify_cache/replay.py::plan_replay`);
- a never-cache module's units, settled as misses
  (`orchestrator/src/orchestrator/verify_cache/policy.py::_decide`);
- a unit with no planned run, whose `reason` begins `not keyed:`
  (`orchestrator/src/orchestrator/verify_cache/replay.py::ReplayPlan.settle`).

The last two show `unavailable` only when the whole verify could not be keyed
(a dirty working copy, an unreadable toolchain, a missing code identity).
Elsewhere in this section a "cacheable unit" is any other unit.

A **no-verdict naming an unbacked cache hit** (γ2) means a remote runner
returned a `cache_hit` for a `(unit_id, key)` the dispatcher's registry does
not hold. The dispatcher refuses the whole result as a no-verdict
(`orchestrator/src/orchestrator/verify_runner.py::RunnerUnavailable`) and the
existing re-dispatch path runs it again with a fresh view, so the same unbacked
hit cannot recur. It needs no action; repeated no-verdicts on one runner are the
signal to look at that runner's toolchain or registry sync. Arrives with task
9123 (γ2); until then no green crosses hosts.

### Cross-host replay

A green recorded on any host serves any host whose own computed key is equal
(R-cache-2, Leo 2026-11-14; PRD § Amendment — 2026-11-14, A6). The runner's name
is not a keyed input. Each runner computes its keys from its own worktree and
toolchain, so a host whose interpreter, lockfile, pyright, ruff or `verify_env`
overlay differs has a different toolchain fingerprint and misses. Whether the
two hosts' fingerprints are equal today has not been measured; the remote `log`
window shows it, as a remote `would_hit` unit whose evidence event ran on another
host. Arrives with task 9123 (γ2); until then no green crosses hosts: a runner
reaches no registry, so its cacheable units report `unavailable` and nothing it
runs is recorded.

### Audit and recording lanes

Both are `LaneCommand` entries on `git.offline_lane_commands`, run by the
offline lane at idle nice against the latest landed head. The lane coalesces:
heads that land while a pass runs collapse into one re-run at the then-current
head, so an intermediate head gets no pass of its own
(`orchestrator/src/orchestrator/offline_lane.py::OfflineLaneWorker`). The
table names the task that landed each command.

| Lane command | Task | What it does |
|---|---|---|
| `verify-cache-audit` | 5655 (ε) | Runs every module's test leg uncached (`DF_VERIFY_CACHE=off`) at the head each lane pass runs from (above). Lint and type legs are not audited until task 9094. A red attributable to a `cache_hit` unit evicts that unit's entries, bumps the streak and returns the leak record as an evidence note; the lane renders it into the fix task it files once the red persists. A repeated pass of the same leak is counted once |
| `verify-cache-record` | 5656 (ζ1) | Runs every module's test leg with per-test recording on (`orchestrator/src/orchestrator/verify_cache/record_run.py::run_record`). Only a green module is recorded, and its recordings replace that module's earlier ones wholesale. A red module is reported `not recorded` and left to the audit. It exits 1 only when recording itself failed (no verdict, no shard, a malformed shard, or an unreadable tree or registry), never for a red test. It consumes green runs only, so it does not wait for the audit |

The audit plugs into the offline lane's red path through the `on_pass_outcome`
hook ([`plans/offline-lane-red-path-prd.md`](plans/offline-lane-red-path-prd.md)
§5.7). When the lane files a fix task and when it escalates are decided in that
PRD (D5, D11); the runbook is "The offline lane's red path" above. A red not
attributable to a replay (main was red anyway) returns no notes and takes that
path untouched. The blocker the audit files itself when it trips the kill switch
is under "Kill switch and re-enabling".

### Per-test recordings

The `verify-cache-record` report prints, per module, one
`# <module>: recorded N` line, ending `, refused <reason>=<n> …` when any test
was refused; then, per test whose run saw an unkeyable input, one
`# unkeyable <module> <nodeid>: <reason>` line.
Node ids are printed with `::` as `:`, so the lane lifts none of them.
`orchestrator verify-cache status` prints `recordings: <total> (<module>=<n> …)`.
A recording keys its test only while it is at most 30 days old and was
recorded under the current interpreter and uv.lock blob
(`orchestrator/src/orchestrator/verify_cache/recording.py::liveness`).

`record-run` writes a coverage rc per module
(`orchestrator/src/orchestrator/verify_cache/recording.py::coverage_rc`) and
sets `COVERAGE_PROCESS_START` to it, so coverage's installed `a1_coverage.pth`
starts ctrace coverage at interpreter startup, in pytest and in every xdist
worker. The root plugin `df_verify_cache_plugin.py`, which every test-root
conftest arms, records on that coverage and never starts coverage itself. A
recording keys its test by:

- its test file and conftest chain, by object id (as
  `orchestrator/src/orchestrator/verify_cache/tree_objects.py::keyed_ids` reads
  it: an executable or a symlink's id is led by its git mode, so a mode-only
  change moves it);
- the files it covered, by object id, including the setup of every fixture
  scoped wider than a test that is visible from it (defined in its file, or
  in a conftest whose directory holds it);
- its repository reads, by object id (a path absent when read keys as absent;
  a read through a symlink keys the link and also the file it leads to whenever
  either end lies in the repository, so a tracked link leading outside the
  repository and the scratch dirs is unkeyable), existence and stat probes (`os.path.exists`/`isfile`/`isdir`/
  `lexists`/`islink`/`getsize`/`getmtime`/`getatime`/`getctime`, `os.access`,
  `Path.exists`/`is_file`/`is_dir`/`stat`/`lstat`/`is_symlink`, and `os.stat`/
  `os.lstat` called by repository code) among them;
- each tracked repository directory it listed (`os.scandir`, `os.listdir`,
  and through them `os.walk`, `glob` and `Path.glob`/`rglob`/`iterdir`), by
  tree object id, so a file added there moves the key;
- the session reads, by object id: the root plugins, the ini file, files read
  at collection, and files a function body of which may have run at import or
  collection (see the one-line def residual below);
- the import print
  (`orchestrator/src/orchestrator/verify_cache/keys.py::import_print`) of every
  other imported module that is not a collected test module. The print keeps
  each function's name, signature (defaults and annotations included),
  decorators and docstring and drops its body, so a body-only edit reruns only
  the tests that ran it.

An unkeyable access at collection, or an import of an untracked repository
file, refuses every test of that shard as unkeyable. So does, for its test, a
listing of a repository directory git tracks nothing in, and a subprocess
that runs in the repository, runs Python (a child imports repository code
through the editable install), or names a repository path in its argv or in
`GIT_DIR`/`GIT_WORK_TREE`, wherever it runs. The plugin hides
`DF_VERIFY_CACHE_RECORD`, `DF_VERIFY_CACHE_RECORD_DIR`,
`DF_VERIFY_CACHE_ENFORCE_REPO_STATE` and `COVERAGE_PROCESS_START` from each
test, so a test's child processes neither record nor enforce.
An access a test makes through a helper in `df_pytest_isolation.py` or
`df_pytest_child_env.py` (`run_in_new_session` and its siblings) is the test's;
their guard fixtures and hooks, which pytest calls, are attributed to no test.
Work a test hands to a thread or to the event loop (`asyncio.to_thread`, an
executor, a gathered Task under pytest-asyncio) is the test's too.
An access the observer itself cannot place (a relative path, or a spawn with no
`cwd`, after the test removed its working directory) is unkeyable; the call it
observed runs exactly as it would unobserved.

Known residuals:

- Function bodies run during a lazy first import inside a test are attributed
  to that test only.
- A shared fixture's teardown is attributed to the test whose teardown ran it.
- A test module's import-time side effects on other files' tests are not keyed.
- A listing of a tracked directory is keyed by its tree, so untracked or
  ignored entries there (`__pycache__`, a stray untracked file) are not keyed.
- A non-Python child that reads the repository without naming a repository
  path (a path it derives itself, or one passed on stdin) is not seen.
- `os.stat`/`os.lstat` called by library code are not probes (`realpath`
  lstats every ancestor of what it resolves), so a library helper without its
  own patch that stats a repository path on a test's behalf is not seen.
- Any thread whose stack holds only library frames is attributed to the test
  running when it acts: a thread or loop callback still running work of an
  earlier test, and equally a background thread a library starts on its own
  (a telemetry or exporter thread), which is no test's work. An unkeyable
  access by such a thread refuses, and once enforcement is on fails, whichever
  test it lands in, nondeterministically. Before marking a test
  `repo_state` (task 11957), check that its flag repeats across record runs
  and names its own access, not such a thread's.
- A one-line def (`def m(self) -> int: ...`, `def f(): return x`) shares its
  def line with its body, so line data cannot tell defining it at import from
  calling it. A file whose import defines one is therefore a session read keyed
  by object id, and a body-only edit to any function of it reruns every test of
  the shard, not only the tests that ran it. That costs hit rate, never
  soundness; ζ2's hit-rate measurement should expect it (77 source files under
  `orchestrator/`, `shared/` and `fused-memory/` hold a one-line def).
- Accesses made before the plugin is armed (modules imported by initial
  conftests, data files read in `pytest_configure` hooks) are not observed;
  startup coverage keys their code, but not a data file they read.

Setting `DF_VERIFY_CACHE_ENFORCE_REPO_STATE: "1"` in
`verify_env` makes a **task-role** verify fail an unmarked test that reads
outside the tracked tree, runs a subprocess in the repository or opens a
network connection. It is OFF until the tests the record report flags carry
`@pytest.mark.repo_state`. Design:
[`plans/verify-result-cache-prd.md`](plans/verify-result-cache-prd.md)
§ Per-test tier (DF), amendments A3 and A4.

### Kill switch and re-enabling

Two attributable leaks within seven days set `policy_state.disabled_until` (14
days from the second leak, with a reason and the leak evidence) and file an L2
blocker naming both. If that filing fails, every later reproduced audit red
files it from the policy row
(`orchestrator/src/orchestrator/verify_cache/audit_hook.py::VerifyCacheAuditHook`);
a green pass asks no hook, so a queue still broken when the audit goes green
leaves the blocker unfiled until the audit's next reproduced red. An audit with
no escalation queue wired files on the project's on-disk queue
(`orchestrator/src/orchestrator/offline_lane_pass.py::lane_pass_outcome_hooks`).
While `disabled_until` is in the future **both roles run every unit**,
whatever the modes say, and remote dispatches carry it. A cacheable unit shows
as `unavailable` (or `ran_red`; see the `disabled` row above). The units settled
before the switch is read (listed under "Reading a verify event") show plain
`ran_green`/`ran_red`; seeing them does not mean the switch failed to take
effect. The switch lives in the
registry, not in config, so a reload does not clear it.

To re-enable once the leaks are fixed, an operator runs `orchestrator
verify-cache enable --reason "<why the cache is safe again>" --config <path>`,
which clears `disabled_until` with that reason and resolves the pending
blocker. Resolving the blocker by hand (`resolve_issue`) does **not** re-enable
the cache: while `disabled_until` is in the future, the audit re-files a
hand-resolved blocker at its next reproduced red. Waiting out `disabled_until`
also re-enables, and the audit's next reproduced red resolves that disable's
blocker. `orchestrator verify-cache status` shows the switch meanwhile
(`policy: DISABLED until …` with the reason and leaks).

### Never cached

- Flake-suppressed greens, truncated sessions and TRIVIAL runs: refused at
  recording, so they can never serve.
- Units of a module flagged `verify_cache: never` in the module table: the
  repo-wide guard module, which runs at every gate.
- A red: the registry stores and serves greens only.
- A remote dispatch that carries no view decides nothing; its cacheable units
  report `unavailable`.
- An entry recorded under a different spec hash never serves another spec's unit.
- Per-test tier (recordings from task 5656, ζ1; replay arrives with task 5657, ζ2):
  - Tests marked `repo_state`, and tests whose recorded run saw an unkeyable
    input: neither has a recording.
  - A test whose file or conftest chain differs in object id from the one it
    was recorded against has no recording and runs.

The registry is derived state in its own sqlite file; deleting it is a cold
start, not a data loss.

### Pointer table

| Item | Disposition |
|---|---|
| R-cache-1 (2026-09-19), R-cache-2 (2026-11-14) | Rulings; text in the PRD § "Pre-conditions for activating" |
| Task 5294 (duplicate pyright leg) | Superseded by γ (task 5653): γ's unscoped-typecheck consult, `orchestrator/src/orchestrator/merge_lane/gates.py::_type_covered_modules`, is its dedupe. Closing 5294 as superseded is an operator action; its status lives in the task store |
| Task 5410 (task-leg disjoint-rebase skip) | Cancelled 2026-10-09 (Leo) as superseded: task 6580 removed the merge-phase verify it targeted, and its predicate never fired (0/40 DF, 0/20 reify). The per-test tier (task 5657, ζ2) remains the long-run owner of green reuse. No retirement action remains; the reasoning is in task 5410's `details` |

---

## 12. Nightly maintenance timers

Recurring maintenance runs as systemd **user** timers, not as orchestrator
work. Each job is the same four files — a committed wrapper `.sh` (all the
logic, so it is testable and runnable by hand), a thin `Type=oneshot`
`.service` whose `ExecStart` is that wrapper, a `.timer` carrying the
cadence, and an idempotent self-verifying `install-*-timer.sh`. On-demand
sweeps that have no timer, and so none of those four files, are grouped after
the timer jobs at the end of this section.

The cadence lives in the unit's `OnCalendar` — **not** in
`dark-factory-orchestrator.yaml`. The orchestrator process is not the thing
being scheduled, and that file loads once at startup with no hot-reload, so
a re-cadence there would cost a cross-repo commit plus a fleet redeploy
instead of a one-line unit edit and a re-run of the installer.

### The nightly ladder

Slots are staggered deliberately: these jobs share one machine and, in two
cases, the same backing stores. **Check this table before adding a job** —
04:00 is already double-booked.

**A row here is a claim about the host, not about `scripts/`.** An installer
committed to main installs nothing; only running it does. So a timer job is
done when its timer is armed, not when its installer lands.
`scripts/user_timers.py check` reads every timer declared in
`scripts/expected_user_timers.py` (each row here, plus the load sampler and
the ten-minute [declared-files remap](#declared-files-remap-every-10-minutes-outside-the-ladder)) and
exits non-zero naming each one that is not loaded, enabled and active, with
the installer that arms it. `scripts/user_timers.py arm` runs the installer of
each unarmed one and leaves a masked one alone; `scripts/setup-host.sh` §7b
runs it, and a deterministic `before_done` deploy can run it too. Adding a row
here means adding a `scripts/expected_user_timers.py::EXPECTED_TIMERS` entry,
which `scripts/tests/test_expected_user_timers.py` enforces for every
committed `.timer`. Both commands bind a templated `@` unit to the main
checkout's own `@<project_id>` instance; an instance for any other project
remains that project's own deploy task. `systemctl --user list-timers --all`
stays the manual cross-check. An agent cannot run an installer, because
`~/.config/systemd/user/` is outside the sandbox write-set
(`orchestrator/src/orchestrator/agents/write_set.py`). The deploy is therefore
a `task_kind='deterministic'` `before_done` task, one per project, paired with
a liveness predicate so that a timer which stops firing is loud. History:
tasks 2901, 4557 and 5351 (rows that were never installed); task 5400 (the
declared registry and its `LoadState`-aware detector).

| Slot | Job | Units |
|---|---|---|
| 01:15 | Transcript archive retention sweep (age/count prune; escalates off its JSON report) | `transcript-retention-sweep.timer` |
| 01:30 | Timeout-headroom self-check (per-test ceiling anchors and family leg budgets against the verify archive; files `escalate_info`) | `timeout-headroom-selfcheck.timer` |
| 01:45 | Cross-repo lock-charter drift check (reify vs dark-factory allowlists; files one heal task / escalate_info) | `lock-charter-drift-check.timer` |
| 02:00 | Shared-repo incremental repack + commit-graph (every orchestrator root, one at a time) | `shared-repo-git-maintenance.timer` |
| 02:15 | link-heal sweep (adjudicate new triage children; records + report; writes gated) | `fused-memory-link-heal.timer` |
| 02:30 | Transcript secret sweep (leo-laptop runs its own copy) | `transcript-secret-sweep.timer` |
| 03:00 | Legibility trickle coder | `legibility-trickle@.timer` |
| 03:15 | Scheduled memory evals (produce, judge, file `eval_regression`); runs for hours because of e6, see its section | `fused-memory-memory-eval.timer` |
| 03:30 | fused-memory flag-marker drain | `fused-memory-flag-marker-sweep.timer` |
| 03:45 | Quality-metrics snapshot of main, one instance per Python project (no LLM, never commits) | `quality-snapshot@.timer` |
| 04:00 | Orphaned-worktree reclaim | `reclaim-orphaned-worktrees.timer` |
| 04:00 | Legibility transcript check | `legibility-transcript-check@.timer` |
| 04:30 | Legibility trickle health probe | `legibility-trickle-health@.timer` |
| 05:00 | Canonical/topic coverage census + retro-stamp rehearsal | `memory-metadata-coverage-census.timer` |
| 05:30 | Cross-project return brief (Fable prepare + render) | `return-brief.timer` |
| 06:00 | INV-12 owner sweep | `exception-owner-sweep.timer` |
| Sun 06:30 (weekly) | Duplicate-cluster report (detector per category, report + regrowth diff; files nothing) | `fused-memory-duplicate-audit.timer` |

All ladder timers carry `Persistent=true` (a night missed to a sleeping laptop is
caught up on next boot/login rather than silently skipped) and
`RandomizedDelaySec=300`.

Per-job docs: [Transcript retention sweep (01:15)](#transcript-retention-sweep-0115)
for the 01:15 job; [Timeout headroom self-check (01:30)](#timeout-headroom-self-check-0130)
for the 01:30 job; [§9a Cross-repo lock-charter reconciliation](#9a-cross-repo-lock-charter-reconciliation)
for the 01:45 job; [docs/shared-repo-git-maintenance.md](docs/shared-repo-git-maintenance.md)
for the 02:00 job; [docs/flag-marker-sweep-recurring.md](docs/flag-marker-sweep-recurring.md)
for the 03:30 job; [Nightly link-heal sweep (02:15)](#nightly-link-heal-sweep-0215) for the
02:15 one; the sections below for the 02:30, 03:00, 03:15, 03:45, 04:00 and 05:00 ones,
[Cross-project return brief (05:30)](#cross-project-return-brief-0530) for the 05:30 one, and
[The owner sweep timer (06:00) and its age](#the-owner-sweep-timer-0600-and-its-age) in §12a
for the 06:00 one, and
[Weekly duplicate-cluster report (Sun 06:30)](#weekly-duplicate-cluster-report-sun-0630)
for the weekly one.

**The 03:30 job is an adjunct, not the collector.** Both Mem0 marker pools
are already drained in-cycle, unconditionally and per-project, by
reconciliation itself — task 2853 for the `source`-tagged pool this timer
targets, task 2966 for the `flag_for_stage2` relay pool. So a night that
deletes **zero** records is the healthy steady state, not evidence the
timer is broken. A zero is not self-certifying either: since task 3897 each
run emits a `cross_check` block whose `blind_spot: true` means "saw
nothing" rather than "there was nothing" — see the per-job doc's "Reading
the output" section before reading a clean count as a clean bill. The
nightly run passes no `--check`, so it reports a blind spot in `cross_check` and never
goes `failed` on one; since task 3923 an observed blind spot fails an
ad-hoc `--check` run by default.
`scripts/fused-memory-flag-marker-check.sh` is the read-only ad-hoc census
counterpart for running that same probe by hand (its `before_done` gate
role was retired by task 3923; it refuses `--apply` outright).

**04:30 was freed by task 5247 and is taken as of task 4514** by the legibility
trickle health probe (see below). The nightly reify closure-staleness sweep and
its `consume_redispatch_requests` drain that used to hold that slot were retired
by task 5247 (Leo's 2026-09-09 ruling): the sweep's `gate_closure` predicate was a
second, opposite-policy owner of the stranded-blocked population, and over the
15 retained journal runs it cancelled 7 reify tasks as collateral. Its tracked
units, wrapper, consumer and installer are deleted; the timer is **disabled**
on this machine, but its unit files are **still installed** at
`~/.config/systemd/user/reify-closure-staleness-sweep.{service,timer}` — the
retirement ran sandboxed and could not remove them (esc-5247-1 carries the
`rm` + `systemctl --user daemon-reload` an operator should run to finish the
job). Until that runs, `systemctl --user enable --now
reify-closure-staleness-sweep.timer` still re-arms the unit; its `ExecStart`
names the deleted wrapper, so once this retirement is on main it fails
`203/EXEC` nightly rather than sweeping anything. That population is now owned
by the orchestrator scheduler's `_phase_redispatch_stranded_blocked`, the
harness deterministic-recon sweep, and fused-memory's Stage 2 task-knowledge
reconciliation. Those residual units do **not** collide with the new 04:30 job:
they carry a different unit name, and a re-armed sweep would merely fail
`203/EXEC` alongside it rather than contend for anything.

### Transcript retention sweep (01:15)

Each night this job prunes the agent-transcript archive,
`data/orchestrator/agent-transcripts/` in the main checkout (task 5278). The
script is `scripts/gc_agent_transcripts.py`. Its four files are
`scripts/transcript-retention-sweep.{sh,service,timer}` and
`scripts/install-transcript-retention-sweep-timer.sh`, which kicks no immediate
run. It runs ahead of the 02:30 secret sweep, so that sweep never redacts files
this one is about to delete. Arming it is a separate deploy step, as described
above; this section does not claim the timer is armed.

- **What it prunes.** Each `<task_id>` dir is aged by its newest transcript's
  mtime. A dir is pruned when it is older than 90 days (`max_age_days`) or
  falls outside the newest 100,000 dirs (`max_task_dirs`): the union of the
  two, oldest first. The caps are `RetentionConfig`'s defaults, mirrored in the
  script.
- **The report is the signal.** The sweep never raises and always exits 0, and
  so does the wrapper, for the reason every §12 job shares. The sweep prints
  one JSON report line; the wrapper journals it and hands the same line to
  `scripts/gc_agent_transcripts_alarm.py` on stdin, then narrates
  `transcript-retention-sweep: done (sweep=<rc> alarm=<rc>)`. The alarm exits
  2 when an escalation it owed did not land, and 3 when a dry run would have
  filed one. It needs Python to start, though:
  when the wrapper cannot resolve `uv`, or `uv run` cannot start Python, the
  alarm fails with the sweep and files nothing. That narrated line, both codes
  non-zero (`sweep=127 alarm=127` for an unresolvable `uv`), is then the only
  trace in the journal.
- **What the alarm files.** One `escalate_info` per reason, under task id and
  agent role `transcript-retention-sweep`, with the kind as its evidence `ref`.
  A condition that still holds files again the next night.

  | Kind (`ref`) | Category | Keyed on |
  |---|---|---|
  | `report-unreadable` | `infra_issue` | No report line, or one missing a field the alarm reads: the sweep did not run to its end. |
  | `prune-failures` | `infra_issue` | `failed > 0`; the detail quotes the first 20 of `failed_paths`. |
  | `window-truncated` | `risk_identified` | `count_cap.bound` and not `count_cap.age_axis_disabled`: the count cap dropped dirs the age policy keeps. |
  | `derived-bound-breached` | `risk_identified` | `derived_bound.breached`: the cap is below `required_max_task_dirs` at the raw-max daily peak x 3, a warning before it binds. |

  `derived_bound` breaches above 100,000 / (90 x 3) = 370.4 dirs/day. It is the
  nightly form of the live guard that used to run in every merge verify
  (`plans/transcript-preservation-seam-prd.md` D11). To act on either risk,
  re-derive the cap as the alarm's detail says: record the peak in
  `scripts/gc_agent_transcripts.py::MEASURED_PEAK_PER_DAY`, and raise every
  site `git grep -n max_task_dirs` finds in one commit (D8).
- **A dry run files nothing.** The wrapper passes `--check` to the alarm as well
  as to the sweep, so the alarm prints what it would file, on stderr, and posts
  nothing, even when the sweep died before printing a report. A `check: true`
  report is a dry run for the alarm too.

To look now, deleting nothing and filing nothing:

```bash
/home/leo/src/dark-factory/scripts/transcript-retention-sweep.sh --check
```

**First enablement.** The archive has never been pruned, so the first real run
deletes the whole >90-day backlog at once. The reading taken 2026-12-02 00:36Z
from task 5278's branch (base main `b41d0999c5`): 7,321 task dirs scanned,
1,121 would be pruned, all by age (`reason_counts` `{"age": 1121}`),
`count_cap.bound` false, `failed` 0. `derived_bound` measured a raw-max peak of
170/day over 136 complete days, requiring 45,900 against the 100,000 cap, so
not breached. That reading is days old by the time anyone arms the timer, so
the installer takes its own. It dry-runs the sweep and refuses to arm, exiting
non-zero with `transcript-retention-sweep.timer NOT armed`, while the dry run's
alarm would file anything: no readable report, `window-truncated` or
`derived-bound-breached`. What it would file is printed above that line. A
`window-truncated` refusal means the first run would delete history the age
policy keeps: re-derive the cap first.

**Installing** is a post-merge operational deploy:
`scripts/install-transcript-retention-sweep-timer.sh`, or
`scripts/user_timers.py arm`, which runs that installer and so the same gate.
Neither kicks a run; for one now,
`systemctl --user start transcript-retention-sweep.service`, and read it with
`journalctl --user -u transcript-retention-sweep.service`.

### Timeout headroom self-check (01:30)

Each night this job re-measures the figures that the per-test timeout ceilings
and the family verify-leg budgets were sized from (task 10940). The script is
`scripts/timeout_headroom_selfcheck.py`. Its four files are
`scripts/timeout-headroom-selfcheck.{sh,service,timer}` and
`scripts/install-timeout-headroom-selfcheck-timer.sh`, which kicks no immediate
run. Arming it is a separate deploy step: the deterministic `before_done` deploy
or `scripts/user_timers.py arm`, as described above. This section does not
claim the timer is armed; `scripts/user_timers.py check` answers that.

- **What it reads.** The main checkout's verify archive,
  `data/verify-logs/<task>/`: the archived junits, the attempt summaries and
  the dispatch records. Each junit row is judged at its own run's tree, which
  is the dispatch's `tip_sha`, else its `base_sha`, else `HEAD`. An xdist
  worker-crash row and a row pytest-timeout killed carry no duration of their
  own, so each anchor lists them as `censored` and `timed_out` and never judges
  them: a hung test's junit time says where the timeout fired, not how long the
  test takes. A judged worst row names its outcome. Nothing is kept between runs. The archive holds about seven
  days, so the nightly scan sees every run about seven times before it ages
  out.
- **Check 1, per-test headroom.** Each anchor in
  `shared/src/shared/testing_ceiling_anchors.py::registered_anchors` has a
  population: the tests whose closest `timeout` mark is spelled through the
  anchor's constant, or the unmarked tests for the ini default. The worst
  member's per-test total must not exceed the ceiling divided by
  `shared/src/shared/testing_timeout_headroom.py::UNDER_LOAD_HEADROOM_FACTOR`.
- **Check 2, leg budget.** A registered verify leg whose tracked tree holds a
  whole-tree guard family member must declare a `verify_command_timeout_secs`
  of at least
  `shared/src/shared/whole_tree_guard_family.py::min_leg_budget_for_family(W)`.
  W is the leg's longest green `test` command in the archived summaries. A leg
  with no green run is reported `no_run` and is not judged.
- **Where findings go.** Each breach is one `escalate_info` (`risk_identified`,
  agent role `timeout-headroom-selfcheck`). Its opaque `task_id` slot is
  `timeout-headroom:<kind>:<subject>:<bound>`, where `<kind>` is
  `per_test_headroom` or `leg_budget`. `<subject>` is the anchor id or the
  leg's archive infix (`tests/scripts` files as `tests_scripts`), because the
  escalation server mints `esc-<slot>` files from the slot, so it must be one
  file-name component. A run skips any slot that has escalation
  history (archive-inclusive), so an unresized breach is filed once however
  its 7-day window worst drifts, up or down; the required value travels in the
  record. A re-size changes `<bound>` and re-arms the check. The info-L0 router turns each record
  into owned work. Ceiling re-sizing belongs to task 9396; the ini default and
  the headroom factor belong to task 7013.
- **The stamp.** A real run writes `data/timeout-headroom-selfcheck/state.json`
  in the main checkout. It holds `ok`, `measured_at`, `failure`, `findings`,
  `filed`, `skipped` and the full report of every anchor and leg. A run that
  could not measure or act records `ok` false with the stage that failed
  (`config`, `tree`, `archive` or `escalation`, or `unexpected` for an
  exception none of those anticipated) and exits 2. The wrapper still
  exits 0, for the reason every §12 job shares, and narrates `selfcheck=<rc>`
  in `journalctl --user -u timeout-headroom-selfcheck.service`. Nothing
  watches the stamp's age.

To look now, without filing or stamping anything:

```bash
cd /home/leo/src/dark-factory
uv run --no-sync --project shared python scripts/timeout_headroom_selfcheck.py --dry-run          # one line per anchor and leg
uv run --no-sync --project shared python scripts/timeout_headroom_selfcheck.py --dry-run --json   # the structured report
```

The default `--project-root` is the main checkout even from a task worktree,
so a dry run always reads the host's archive.

### Nightly link-heal sweep (02:15)

The sweep asks the link adjudicator about the write-triage links made since
the last complete sweep, and heals the misfiled ones. The contract is
`plans/write-triage-link-healing-prd.md` H1 and H2 (task 7159). Its four files are
`scripts/fused-memory-link-heal.{sh,service,timer}` and
`scripts/install-link-heal-timer.sh`, which kicks no immediate run. Installing
it is the post-merge deterministic deploy described above. This section does
not claim the timer is installed: `systemctl --user list-timers --all` is the
check.

- **What one run examines.** `fused-memory/scripts/link_heal.py sweep` plans
  over every link in each project of `link_heal.projects` (else the home
  project) whose child was created inside the run window. The window runs up
  to now from the earliest start over the run's projects. A project's start is
  the end of its unbroken run of complete sweeps, or
  `link_heal.sweep_window_hours` back for a project no sweep has completed. A
  run with a read or adjudication failure does not move the window, so the
  next run examines those links again; when a project's first run was the
  failed one, the next run starts from that run's start. A writing run's
  report also counts the heals it wrote that earlier runs staged. A run over fewer projects leaves the
  other projects' windows for the next run. A run starting after a project's
  start (`--since`) leaves the gap before it, so the next run covers that gap.
  A parent missing from its child's project is looked for in every project of
  `link_heal.projects` as well as the ones examined, and one found there is
  reported cross-project, never detached. A parent hosted in a project outside
  `link_heal.projects` reads as absent, so list every project that hosts
  parents there.
  Examining a link again is harmless: verdicts are reused and pending heals are
  deduped. A pending heal that a later run's verdict on the same link, at the
  same texts, no longer supports is recorded `superseded` and never written:
  the newest ruling stands. Only the heals in `link_heal.sweep_actions` (default `detach`,
  `relabel`) are staged; every other heal is recorded as `not_enabled`.
  A run asks the adjudicator about at most `link_heal.max_adjudications_per_run`
  (200) pairs it has no verdict for; verdicts it reuses do not count. The pairs
  are taken from each project in turn, so one project's backlog cannot starve
  the others. The rest are recorded `unexamined`, the run is partial
  (`adjudication_capped`, exit 0) and does not move the window, so later runs
  drain a backlog a batch at a time (task 6188).
- **When it writes.** It writes only when `link_heal.writes: true` is set, no
  `--dry-run` is given, and the latest calibration of the adjudicator's exact
  model and prompt version passed. The prompt version is the sha256 of the
  rendered system prompt together with `link_heal.field_chars`, the cap the
  pair texts are cut to. The model is keyed as `link_heal.adjudicator_model`
  spells it: an alias such as the default `opus` stays the same key when the
  Claude CLI moves the alias to a newer model, so the old calibration and old
  verdicts keep counting. Re-run `calibrate` after a CLI upgrade moves the
  alias, or set `link_heal.adjudicator_model` to an exact model id.
  Otherwise the report's Writes line says `dry-run` or
  `withheld (uncalibrated)` / `withheld (calibration_failed)`, or
  `withheld (plan_stopped)` when the run's own plan document could not be
  written: nothing is written after that, older pending heals included. A writing run
  keeps the per-run cap and the backlog, share-ceiling and write-failure
  escapes, and also files the adjudicator failure storm. A verdict is reused
  only by the same model and prompt version, so a model or brief change asks
  again. At write time
  (`fused-memory/src/fused_memory/maintenance/link_heal_executor.py::run_apply`)
  every sweep heal whose verdict came from an adjudicator without a passing
  calibration is withheld, not written. That includes a heal staged before a
  model or brief change. Each one is recorded as `withheld_uncalibrated`, and the
  report's Writes line counts them. A writing sweep withholds them before it
  stages its own heals, so a link its window re-examines under a newly
  calibrated adjudicator is staged afresh and written in the same run. A link
  outside the window is not re-examined: after a recalibration, run
  `link_heal.py sweep --since <the oldest withheld child's created_at>`. The
  report's Writes line and its `withheld_heals.oldest_child_created_at` give
  that time, and its tables count every heal the run withheld or superseded.
- **Calibrate first, and again after any change of model, alias target, brief
  or `link_heal.field_chars`.** From the
  main checkout (the soak data is gitignored there), in the same environment
  as `scripts/fused-memory-link-heal.sh`:

  ```bash
  CONFIG_PATH=fused-memory/config/config.yaml \
  uv run --no-sync --project fused-memory python fused-memory/scripts/link_heal.py calibrate \
      --ratings data/write-triage-soak-2026-10-19/correctness/adjudications.jsonl \
      --items data/write-triage-soak-2026-10-19/correctness/items_all.json
  ```

  A bare `python` is the system interpreter, which has no `fused_memory`. Without
  `CONFIG_PATH`, calibrate reads the default config, so a `config.yaml` override of
  `link_heal.adjudicator_model`, `link_heal.field_chars` or
  `reconciliation.data_dir` would record the calibration under a key or ledger
  that the sweep never checks, and nothing would report the mismatch.

  It asks the adjudicator about every rated pair and scores the misfile and
  CORRECTS binaries against the final rater verdict. A binary passes when its
  kappa is at least the raters' own kappa, minus
  `link_heal.calibration_kappa_margin` (0.10). The raters' kappa is the second
  rater against the primary, recomputed from the file. That floor applies
  pooled, and to each project with at least
  `link_heal.calibration_min_project_items` (60) rated pairs. At most 5% of
  pairs may go unanswered. Exit 0 is a pass. Exit 1 is a fail, and files a
  blocking `link-heal-calibration` escalation naming the report.
- **Run it by hand.** `link_heal.py sweep [--dry-run] [--project P ...]`. The
  one-off backlog run, covering everything since triage went live, is
  `link_heal.py sweep --since 2026-10-11T00:00:00+00:00`. `--since` needs a UTC
  offset. The write cap, `link_heal.max_actions_per_run`, drains a large
  backlog over several nights. To drain it at once, review the latest sweep plan document that `status` lists, then run
  `link_heal.py apply --sweep --approved-plan-sha <its sha>`. `apply --sweep`
  is refused (exit 2) while `link_heal.writes` is off, and applies the same
  write-time calibration gate.
- **Undo.** A report whose run applied anything names that apply run as
  `undo_run_id`, with the literal command
  `fused-memory/scripts/link_heal.py undo --run <apply run id>`. The run-report
  escalation prints the same command, from
  `fused-memory/src/fused_memory/maintenance/link_heal_executor.py::undo_command`.
- **What it leaves.**
  - A JSON and a Markdown report,
    `<reconciliation.data_dir>/link-heal-reports/link-heal-sweep-<date>-<run8>.{json,md}`.
    They give counts by project × decision × verdict × action, the escapes
    filed and would-escape, the window, the calibration status and the undo
    run.
  - One info escalation per run naming the report, or naming why the report
    could not be written (the run then exits 1): category
    `link_heal_run_report`, anchor `link-heal-run-report`, never folded.
    Filing it dismisses the previous run's record if that is still pending, so
    only the newest report is open work; every report stays on disk.
  - The records, in `<reconciliation.data_dir>/link_heal.db`. Each examined
    link has its child and parent exactly as read, the verdict with its
    model, prompt version and reason, the decision and its disposition, and
    each write's before and after snapshots. An undone heal keeps its action
    and after-state and names the undo run that took it back. The records are
    append-only and never pruned.
  - The run's M1 metric series, through `shared.memory_eval_metrics`, in the
    main checkout's `fused-memory/data/memory-evals/link-heal/metrics-<STAMP>.json`
    (with `report-<STAMP>.txt`), its `limits-current.json` and the rolling
    `summary.json` beside it. Every metric is a reported scalar, so the limits
    artifact never alarms; it is there because the dashboard reads a
    memory-eval directory with runs and no limits as a failed evaluator. The
    summary holds eight contract numbers over the runs stamped in the last 7
    days: `runs_7d`, `run_days_7d`, `writing_runs_7d`, `would_escape_7d`,
    `would_escape_non_backlog_7d`, `adjudication_failure_rate_7d`,
    `actions_planned_7d` and `skipped_cap_7d`, plus `would_escape_backlog_7d`,
    `adjudications_asked_7d`, `adjudication_failed_7d` and
    `adjudication_capped_7d`. Gate θ (task 6191) reads `run_days_7d`,
    `would_escape_non_backlog_7d` and `adjudication_failure_rate_7d`.
    `would_escape_non_backlog_7d` is `would_escape_7d` less the count of the
    backlog anchor (`link-heal-backlog`), so a series written before task 10218
    counts all its would-escapes as non-backlog until it leaves the 7-day
    window. Every sweep run counts,
    `--dry-run` and `--since` runs included, so a burst of hand runs raises
    `runs_7d`; `run_days_7d`, the distinct UTC days with a run, does not.
    `skipped_cap_7d` stays 0 while writes are off. The rate is 0.0 when nothing
    was asked, and `adjudications_asked_7d` shows the denominator. The run-report
    escalation names `summary.json`, and its summary line also names the failure
    when the metrics could not be written (`metrics_unwritten`). The summary
    also carries `expires_at`, 28 h after its window ends
    (`fused-memory/src/fused_memory/maintenance/link_heal_metrics.py::SUMMARY_TTL`).
    That is the longest gap between two 02:15 runs (25 h, at the autumn clock
    change) plus the 5-minute jitter, and leaves a run just under 3 h to write
    its summary. `scripts/check_write_triage_readiness_gate.py` fails any gate
    on a report past its `expires_at`, so θ's own predicate run fails closed on
    a summary no run has replaced, whether the run was refused (exit 2),
    crashed, or the timer stopped firing; one missed night is enough. θ's
    delivered-checks re-run fails closed only once main next advances: the
    scheduler caches a passing delivered check per main SHA
    (`orchestrator/src/orchestrator/scheduler.py::Scheduler._compute_delivered_check_cache`).
    A summary without `expires_at`, as written before task 11287, never
    expires; the first run that writes its metrics replaces it. A run whose metrics could
    not be written also removes the previous `summary.json`, because it no
    longer counts tonight. If even that removal fails, the run-report
    escalation's detail (not its summary line) and the sweep's JSON output
    name the failure as `stale_summary_unremoved`.
- **Exit codes.** 0 when the run is complete, or partial only by the write or
  adjudication cap or stale skips. 1 on a read, adjudication or write failure,
  a stopped run, or a report or metrics it could not write.
  2 when the run was refused before it started.

### Transcript secret sweep (02:30)

Agent subprocesses inherit no secret-bearing variable except the credentials
their backend names (`shared/src/shared/secret_env.py::agent_subprocess_env`).
A Claude child keeps only its own `CLAUDE_CODE_OAUTH_TOKEN`. codex, gemini and
pi keep only their provider keys
(`orchestrator/src/orchestrator/agents/invoke.py::CODEX_CREDENTIAL_VARS`,
`GEMINI_CREDENTIAL_VARS`, `PI_CREDENTIAL_VARS`). The `CLAUDE_OAUTH_TOKEN_*`
pool never reaches any agent child. Verify and
offline-lane children, a target project's build and test runs, inherit every
credential except the `CLAUDE_OAUTH_TOKEN_*` account pool
(`shared/src/shared/secret_env.py::without_account_pool`, task 6828); that
governs what they inherit, not what a test later loads into its own process.
Transcripts are redacted as they are archived (task 6820). This sweep is the backstop for
everything already on disk.

- **What it scans.** Every regular `*.jsonl` file under each orchestrator
  unit's `data/orchestrator/agent-transcripts` (the roots
  `scripts/orchestrator_projects.py` reads from
  `~/.config/systemd/user/orchestrator-*.service`) and under
  `~/.claude/projects`, subagent transcripts included. It also scans the
  `*.jsonl.archive-tmp` staging copies a hard kill can strand mid-archive,
  which are redacted only after they are staged. Under each of those project
  roots it also scans `data/verify-logs` and `data/orchestrator/offline-lane`.
  In both it scans `*.log`, `*.json` and `*.xml`, and the gzipped junit
  `*.xml.gz`. A `*.xml.gz` is redacted by decompressing it, replacing the
  value and recompressing it, with mode and mtime kept. These logs were added
  after failing pytest env assertions printed live tokens into them (task
  10144). `~/.claude/projects` is still scanned for transcripts only. Last,
  it scans pytest's per-user base temp (`/tmp/pytest-of-<user>`,
  `--pytest-tmp-dir`), where env-capturing tests leave raw environment
  dumps, but only files named like one
  (`scripts/transcript_secret_sweep.py::PYTEST_ENV_DUMP_SUFFIXES`). Reading
  every file there is not cheap: the 2026-11-15 run read 821,808 files, and
  every one of its hits had one of those names. A file or directory pytest
  prunes mid-walk is passed over, not reported unreadable. An orchestrated
  project's transcript archive and `~/.claude/projects` are required roots;
  `data/verify-logs`, `data/orchestrator/offline-lane` and the pytest base
  temp are optional, because most projects have no offline lane, a project
  has no verify logs before its first verify, and a host that has not run
  pytest has no base temp. The full tree list, with each root's required
  flag, is `scripts/transcript_secret_sweep.py::swept_trees`.
- **What it matches.** Only the live values the sweep's own environment holds.
  The wrapper sources the repo `.env` for them. It never matches a token-shaped
  pattern. A value is matched in the form the file holds it: JSON-escaped in
  `*.jsonl` and `*.json`, raw or JSON-escaped in a `*.log`, a `*.bin` or an
  `env-dump`, and entity-escaped in junit text and attribute values. A value a
  log cut short is matched too: at least
  `shared/src/shared/secret_redaction.py::MIN_TRUNCATED_PREFIX_LEN` leading
  characters of it, followed by `...`, `…` or a closing quote or bracket (in
  the file's escaped form), are replaced by a placeholder of the same length.
  Each hit is replaced in place, by the
  2026-10-11 method: a
  `<redacted:VAR>` placeholder padded with `x` to the same length, mode and
  mtime kept, no backup. In XML the placeholder is entity-escaped
  (`&lt;redacted:VAR&gt;`), so a junit report still parses and reads as
  `<redacted:VAR>`. `scripts/suite_census_evidence.py` reads these reports as
  census evidence. A rewrite that would break a JSON line is refused
  for that line only: the line keeps its value, the rest of the file is still
  redacted, and the escalation names the path, the line and the variable.
- **What it cannot see.** A secret defined only in another factory project's
  own `.env` (simple-algo's `KRAKEN_API_KEY`, say). The wrapper sources
  dark-factory's `.env` alone, so such a value is never matched. Task 6820
  filed this gap as a follow-up.
- **What it files.** One `risk_identified` info escalation per sweep that
  redacted or refused anything. Its detail lists each refused line first
  (path, line number, variable), then one line per directory group: the first
  directory under the swept root (an archive or verify-logs task dir, an
  offline-lane lane, a `~/.claude/projects` session dir, a pytest `pytest-N`
  session dir), with its file count, occurrence count and variable names. The
  detail is bounded at `scripts/transcript_secret_sweep.py::MAX_DETAIL_BYTES`
  UTF-8 bytes and `MAX_DETAIL_LINES` lines. When it overflows, its last line
  gives the `journalctl ... -o json | jq ... | head -n 1` command that rejoins
  the run's full record and prints it alone, even when the next night's run
  falls in the same window: journald splits that line into 48 KB entries and
  keeps it about three weeks. The record line names each path with its per-variable counts.
  It prints one JSON record line to the journal, and never prints a value.
  A `*.xml.gz` that does not decompress is listed under `unreadable` in that
  record line and left as found.
- **What it files when it cannot cover its roots.** When the sweep cannot run
  (no secret-bearing values in its environment, e.g. `.env` moved or its
  variables renamed), cannot find a required root, cannot read an
  orchestrator unit, or finds no unit naming a project root (a renamed or
  moved unit), it files one `infra_issue` info escalation (task_id
  `transcript-secret-sweep-shortfall`) naming each shortfall, and exits 2.
  The wrapper still exits 0, as every §12 job does, so the escalation is the
  signal. A failing night re-files: one escalation per night until it is
  fixed. The archive directory is created when a project archives its first
  transcript, so a newly onboarded project reports its archive missing until
  then; that shortfall clears itself. A root a host config names
  (`--host-configs-dir`, the laptop) has no archive requirement: a verify host
  archives no agent transcripts, and none of the laptop's four roots had an
  archive when measured on 2026-11-19. Under `--dry-run` or `--no-escalation`
  a shortfall is printed and exits 2 but is not filed. The wrapper resolves
  `uv` via `scripts/lib/resolve_uv.sh`, so a boot catch-up run without the
  login PATH still finds it.
- **What it skips.** Files modified in the last 15 minutes, which a live
  session or test run may still be appending to. The next night picks them up.
- **A dry run.** `--dry-run` rewrites nothing and files nothing. Its record
  line lists under `matched` every file a real run would redact, with
  per-variable counts. The wrapper forwards its arguments and sources `.env`,
  so on the workstation run
  `/home/leo/src/dark-factory/scripts/transcript-secret-sweep.sh --dry-run`.
  After a real run, a dry run should list nothing.

Installing it is a post-merge deterministic deploy
(`scripts/install-transcript-secret-sweep-timer.sh`, which kicks no immediate
run). For a run now: `systemctl --user start transcript-secret-sweep.service`.

At archive time a refused redaction is counted like any other archival
failure (`transcript_archive: failed to redact` WARNING), and the transcript is
held rather than archived with its value. At teardown, its other lines are
still redacted in place.

**On leo-laptop.** The laptop runs the same timer, service and wrapper from
its own checkout. They are installed from the workstation by
`scripts/deploy/install_laptop_transcript_secret_sweep.sh`, a post-merge
deterministic deploy (run it with `--check` first). The laptop sweep sources
the laptop's own `.env`, which holds a different slice of the pool, so no
value crosses the wire. A drop-in (`scripts/transcript-secret-sweep.laptop.conf`)
adds two flags:

- `--host-configs-dir /home/leo/.config/orchestrator`, because the laptop has
  no orchestrator units. Its verify configs there name its project roots.
- `--no-escalation`, because the escalation server binds 127.0.0.1 on the
  workstation. Laptop findings are therefore in the laptop journal only:
  `ssh leo-laptop journalctl --user -u transcript-secret-sweep.service`.

It is a user timer, so it fires only while leo's user manager runs. Lingering
was off on the laptop when measured on 2026-11-16, and `Persistent=true`
catches up a missed night. A laptop dry run:
`ssh leo-laptop 'PATH=$HOME/.local/bin:$PATH /home/leo/src/dark-factory/scripts/transcript-secret-sweep.sh --host-configs-dir /home/leo/.config/orchestrator --no-escalation --dry-run'`
(uv is not on a non-login ssh PATH).

### Legibility trickle accounts (03:00)

**Which accounts it uses, and how it calls them.** Every model call of the
night goes through the orchestrator's own session runner,
`shared.cli_invoke.invoke_with_cap_retry`, over the shared seven-account pool in
`config/usage-accounts.yaml` and the same `shared.usage_gate.UsageGate` the
orchestrator uses (task 6042). That covers each digest the coder codes, and,
when the trigger fires, every census stage and its headroom probe.
`scripts/legibility/session_runner.py` is the one boundary that does it. Each
call runs `claude` in JSON mode under a per-process `CLAUDE_CONFIG_DIR`, into
which the runner writes the leased account's token, so no call reads the
operator's own `~/.claude` login. The pool never falls back to that login
either: an empty pool defers. Nothing waits for a reset. When no account is
admissible the call fails at once with a typed exhaustion (below), so a capped
night still ends inside the 03:00 run.

Accounts are taken first-available in roster order, the same order the
orchestrator uses; the trickle's old drain-from-the-end order is retired. Since
2026-09-29 the roster lists its org-disabled accounts last, so the trickle
reaches them only once the live ones are capped. Each then costs one rejected
call before the gate marks it AUTH_FAILED for the rest of the process (task
5947). The trickle builds one pool for its digests. The census is a separate
process and builds its own, so the census starts with no memory of the
trickle's caps. Before task 5488 the trickle had no pool at all: it rode
whatever login `~/.claude` happened to hold, so one capped account deferred a
whole night while six live ones sat idle.

**What the unit must supply, and the API-key policy.** This paragraph is the
one statement of that policy; the unit file, `account_pool.build_pool` and the
unit-template test cite it rather than re-argue it.
`legibility-trickle@.service` pins **no** account (choosing one is the gate's
job, per call) and carries three directives:

- `Environment=PATH=...`, an absolute list with `/home/leo/.local/bin` ahead of
  `/usr/bin`. The runner spawns the bare name `claude`, resolved against this
  PATH, and the census grandchild inherits it. It replaces the old
  `LEGIBILITY_CLAUDE_BIN` pin, which nothing reads any more. The reason it is
  pinned is unchanged: on 2026-08-18 the `systemd --user` manager started at
  boot without `~/.local/bin` on its PATH, and the catch-up run failed every
  digest with ENOENT.
- `EnvironmentFile=-/home/leo/src/dark-factory/.env`. This is belt and braces,
  not the pool's lifeline, and the leading `-` makes it optional (task 5635).
  `build_pool` `load_dotenv`s that same file itself and resolves all seven
  accounts even with no `CLAUDE_OAUTH_TOKEN_*` in the environment (measured).
  A missing file must therefore not stop the unit starting: an empty pool
  becomes a recorded deferral. The directive is there so the unit states the
  dependency it runs on instead of burying it in Python.
- `UnsetEnvironment=ANTHROPIC_API_KEY`. This one is load-bearing. The CLI
  prefers an API key over the OAuth token, so a key inherited from the
  `systemd --user` manager would authenticate every call as that one identity.
  The pool's failover would still *look* like it worked.

That `.env` *also* defines `ANTHROPIC_API_KEY`, so the key is stripped at three
points, and none of them covers another's scope:

1. systemd's `UnsetEnvironment=`, for the unit's own process. It is applied
   after `EnvironmentFile=`, so it removes the `.env`'s copy too.
2. `account_pool.build_pool`, in-process, immediately after its own
   `load_dotenv` of that same file. Without it, the load would put the key
   straight back into this process's environment, and from there into the
   census grandchild that inherits it.
3. `shared/src/shared/cli_invoke.py::_invoke_claude`, for every `claude` the
   runner spawns.

**The 2026-09-14 max-h pin is retired.** `legibility-trickle@.service.d/
10-account-pin.conf` reset `ExecStart` and re-spelled it with one account's
token inline. `install-trickle-timer.sh` now deletes that one named drop-in
(and the directory, if that empties it) on every run, leaving any other
`*.conf` there untouched. Confirm with `systemctl --user cat
legibility-trickle@<project>.service`: no drop-in section should appear below
the unit. A drop-in's `ExecStart=` reset REPLACES the unit's own, so one left
behind keeps the trickle pinned and makes the pool inert.

**Reading a night in the journal** (`journalctl --user -u
legibility-trickle@<project>`). The runner's own lines carry its label:
`legibility-trickle[<project>][trickle-coder]` for a digest, and
`legibility-census[<project>][census-mining]` (or `census-verify`,
`census-synthesis`) for the census.

- `legibility account pool: 7 of 7 configured accounts resolved (configured:
  max-b, ...)` at startup. Names only, never tokens.
- `<label>: dispatching on account 'max-b'`, once per call.
- `Account max-b CAPPED: <banner>`, then `<label>: cap hit (1 consecutive),
  ...` and a dispatch on the next account. This is ordinary weather: the same
  digest is retried on the next account, not lost.
- `<label>: account max-h auth-failed (HTTP 403) — failing over`, alongside
  the gate's own `Account max-h AUTH-FAILED: ...`. The account's credentials
  were rejected (for example `Your organization has disabled Claude
  subscription access ...`). The digest is retried on the next account, and
  the gate skips the rejected one for the rest of the process: unlike the
  orchestrator's gate, the legibility pool never re-probes it, because a
  re-probe reloads `.env` into the process. This is **not**
  weather: the account needs an operator or billing decision, and retiring it
  means editing `config/usage-accounts.yaml` (cf. task 5944). An auth
  rejection is recognised from the CLI's JSON `api_error_status` (401 or 403)
  by the same classifier the orchestrator uses,
  `shared.invocation_outcome.classify_invocation`. No wording table is
  involved, so a new rejection text fails over like any other.

When no account is left, every remaining digest fails with one of six typed
exhaustions, each prefixed with the label:

- `legibility trickle coder DEFERRED: N/M digests found no pool account with
  headroom`, where each per-digest reason reads `<label>: all 7 pool accounts
  capped`. The run exits **0**: a deferral rather than an incident (task
  4736), with a WARNING-level escalation. It self-clears at the weekly reset,
  and the deferred date is retried automatically once a night finishes (see
  "Retried nights" under "Legibility trickle health probe (04:30)"), so there
  is nothing to do.
- `<label>: no pool accounts resolved — check that the unit's EnvironmentFile
  supplies the CLAUDE_OAUTH_TOKEN_* vars named in config/usage-accounts.yaml`.
  This is a config fault and will never clear on its own. It is paired with a
  loud `legibility account pool resolved NO usable accounts` warning naming the
  roster, or with `legibility account pool could not load its roster` when the
  file is unreadable or malformed. The night is still recorded as DEFERRED
  rather than crashing (task 5635), so after a week of it the trickle health
  probe's deferred-streak verdict fires.
- `<label>: no account completed this invocation in one pass over the
  7-account pool and the gate still considers max-c usable — so this is not a
  capacity limit ...`. This is neither weather nor a missing token: every
  account was tried and every one refused, while the gate says the pool is
  fine. Nothing will clear at the weekly reset, because nothing is capped. Read
  the run's per-digest failures for what each account actually reported.
- `<label>: every one of the 7 pool accounts had its credentials rejected
  (HTTP 401/403): max-d, ... — this is not a capacity limit and will not clear
  at the weekly reset; those accounts' access or tokens need operator action`.
  Every digest fails with this, so the night is a `legibility trickle coder
  storm: N/N digests failed` that exits **1** with an ERROR escalation. That
  is deliberate. It is never a DEFERRED night, because nothing here clears at
  the weekly reset.
- `<label>: all 7 pool accounts unavailable — 4 capped, which clears at the
  weekly reset, and max-b, max-c, max-h with credentials rejected (HTTP
  401/403), which will not clear without operator action`. This is a mixed
  exhaustion. The night is DEFERRED as for an all-capped pool, but the reason
  names the auth-failed accounts that will not come back with the rest.
- `<label>: model scope 'claude-fable-5' is exhausted on every admissible one
  of the 7 pool accounts — that clears at the scope's reset, and the fleet
  stays open for other models`. Only a model the gate caps in its own scope
  (`UsageCapConfig.scoped_cap_models`, default `claude-fable-5`) can produce
  it, and only when a stage passes that full id; the shipped stages pass
  aliases such as `fable`. It is weather, and the night is DEFERRED. Any
  auth-failed accounts are named as in the mixed case.

One failure is not an exhaustion. `<label>: claude CLI could not be started
(model='haiku', cwd=...): [Errno 2] ...` means `claude` is missing from the
unit's PATH. Every digest fails with it, so the night is a storm that exits
1. Check the unit's `Environment=PATH=` pin.

### Scheduled memory evals (03:15)

**What it does.** Measures the memory subsystem once a day and files
regressions where the recon-escalation-watcher sees them. The runner
(`fused-memory/scripts/memory_eval_runner.py`, contract in
`docs/prds/memory-eval-program.md` M2/M3) runs each registered producer
read-only, judges each new series against its trailing window, writes the
verdicts and a run report, then files `eval_regression` escalations on the
reconciliation queue (port 8103, `data/reconciliation/escalations`). It never
resolves one: the watcher is the sole closer.

| File | Role |
|---|---|
| `scripts/fused-memory-memory-eval.sh` | Wrapper: service env, then `uv run --no-sync` of the runner |
| `scripts/fused-memory-memory-eval.service` | `Type=oneshot` around the wrapper |
| `scripts/fused-memory-memory-eval.timer` | `OnCalendar=*-*-* 03:15:00` |
| `scripts/install-memory-eval-timer.sh` | Installer |
| `fused-memory/scripts/memory_eval_runner.py` | The runner and its producer registry |
| `fused-memory/config/memory-eval.yaml` | Every threshold, including the storm limit K; `runs_per_quarter` must count the timer's cadence (a test pins it). Also each producer's wall-clock bound: `producer_timeout_secs`, which `producer_timeout_secs_by_eval` overrides per eval |

**Artifacts** live under `fused-memory/data/memory-evals/`: one directory per
eval (its M1 series, reports and `limits-current.json`), plus
`verdicts-<STAMP>.json`, `verdicts-current.json` (what the dashboard reads)
and `run-report-<STAMP>.txt` at the root.

**A run takes hours, because of e6.** `e6-corpus-health` has its own bound in
`producer_timeout_secs_by_eval`: its lexical sweep of all three Mem0
categories runs for hours (task 9961). The runner writes the verdicts and the
run report only after the last producer finishes, so a run's verdicts land
hours after 03:15. e6 finishes its Qdrant reads in its first few minutes. The
rest is single-core CPU, so it overlaps the later ladder slots on CPU only.
To check e6 against its bound in the scheduled context, look in
`journalctl --user -u fused-memory-memory-eval.service` under
`--- producer e6-corpus-health output ---`. Read the timestamps inside its
log lines, not the journal's own, because the runner relays a producer's
output only after the producer exits, and relays its stdout (e6's JSON plan,
which has no timestamps) before its stderr log. The first timestamped line
starts the sweep, and its `Wrote metrics artifact` line marks the end. A
`TimeoutExpired` for e6 in the run report means its sweep ran past the bound.
That run never logs `Wrote metrics artifact`, so it gives only a lower bound,
the bound itself. Size the new bound from the last run that completed, or
raise it and re-measure.

**The first run is the grandfather snapshot.** An eval with no
`limits-current.json` records today's failures as known-bad and alarms on
nothing; its run report lists them under "Initial-state baseline". Deleting an
eval's `limits-current.json` re-snapshots it on the next run. The installer
therefore starts nothing: the first run happens on schedule.

**Exit status and what a failed run means.** 0 means the run completed, even
if it alarmed. 1 means something failed to run: a producer, an evaluation or
the runner itself. Every such failure in one run collapses into one
`eval_regression` (task id `memory-eval-program`) on the 8103 queue, and the
unit is left `failed`. 2 means preflight refused: a bad config, a recon queue
directory that is missing or empty, a malformed `MEMORY_EVAL_RUN_STAMP`, or
another run holding the artifact root's `.runner.lock`. The refusal names
that run's pid and stamp. Two runs at once could file the same fingerprint
twice or interleave a `limits-current.json` update, so the second run writes
nothing.
Nothing is filed then, so the unit state and the journal are the only signal.
A relative `--artifact-root` is resolved against the caller's directory.
Unlike the 05:00 and 05:30 wrappers, this one does not mask a failure with
exit 0: the escalation is the alarm. A failed
unit does not stop its timer. `fused-memory-flag-marker-sweep.service`
failed with status 127 on 2026-08-18, and its timer ran it again on
2026-08-19 (journal excerpt in that unit file).

```bash
journalctl --user -u fused-memory-memory-eval.service -n 100
systemctl --user list-timers fused-memory-memory-eval.timer
```

The run's last stdout line is a JSON summary:
`{"alarms": …, "failures": …, "filed": …, "run_stamp": …, "suppressed": …}`.

**Re-filing.** While a record is pending, the runner files nothing for its
`dedupe_fingerprint`. A regression's fingerprint and the runner-failure
fingerprint carry no stamp, so each stays one record across runs. The storm
aggregate's fingerprint is scoped to its run
(`shared/src/shared/memory_eval_verdicts.py::storm_fingerprint`). So a storm
that persists, such as a corpus migration that trips more than K metrics for
several days, files one new aggregate per run. The watcher folds those into
the oldest one.

**Install.**

```bash
scripts/install-memory-eval-timer.sh
```

**Deploy is a separate task.** An agent cannot run that installer, because
`~/.config/systemd/user/` is outside the sandbox write-set (see "The nightly
ladder" above). The host install is a `task_kind='deterministic'`
`before_done` task of kind `deploy` that runs
`scripts/install-memory-eval-timer.sh`. It can be filed only once the
installer is on main, because
`fused-memory/src/fused_memory/middleware/deterministic_task_guard.py` rejects
a `before_done` script that main does not have yet. The job is done when
`systemctl --user list-timers --all` lists `fused-memory-memory-eval.timer`.

That deploy task must depend on task 3217. The runner writes one verdict
entry per tripwire item. The dashboard reader
(`dashboard/src/dashboard/data/memory_evals.py::_read_verdicts`) still keys
verdicts by `(eval_id, metric_id)` and keeps the first, so it would show an
alarming tripwire as clear whenever its first item passes. Task 3217 re-keys
that reader. Until it lands, the first scheduled run would publish a verdicts
file the Memory tab misreads.

### Nightly quality snapshot (03:45)

**What it does.** Measures each project's `main` once a night, through
`scripts/quality_snapshot_cadence.py` (its module docstring and `--help`), with
the factory instrument the tree's structure selects
(`scripts/quality_snapshot_cadence.py::_instrument_for`). A root
`pyproject.toml` means `scripts/quality_metrics_snapshot.py`. Otherwise a root
`Cargo.toml` means `scripts/rust_metrics_snapshot.py` under the rules file
`scripts/rust_metrics_rules/<project_id>.toml`. A tree with neither fails the
run. The skip of a sha already measured at the same identity, and the pinned
tree the measurement runs in, are `plans/quality-dashboard-prd.md` decisions
18-19. It is pure CPU: no LLM, and it never commits. It is deliberately not
coupled to the legibility trickle.

| File | Role |
|---|---|
| `scripts/quality-snapshot@.timer` | the 03:45 cadence, one instance per project |
| `scripts/quality-snapshot@.service` | runs the wrapper; `OnFailure=` starts the alarm |
| `scripts/quality-snapshot-alarm@.service` | runs the alarm in a unit of its own |
| `scripts/quality_snapshot_alarm.py` | files the failure escalation |
| `scripts/install-quality-snapshot-timer.sh` | installs one project's instance |

**Instances.** The Python projects `dark_factory`, `solar_challenge`,
`solar_challenge_platform` and `scoping_intake`, and the Cargo project `reify`,
whose install is task 11691, the operator gate filed from task 10131.

**What the Rust path needs.**
- tokei and cargo on the systemd user manager's PATH.
  `~/.config/environment.d/995-user-path.conf` puts `~/.cargo/bin` there from
  boot (Linger=yes), so both resolve at 03:45 even after an unattended
  reboot. A missing tokei fails the run naming `cargo install --locked tokei`.
- rustup resolves cargo per tree, from the project's `rust-toolchain.toml`.
  Its version is not part of the identity: cargo supplies only package names
  and manifest paths.
- lizard from the factory `.venv`. It is in orchestrator's dev group, so
  `uv sync --all-packages` installs it, and it runs as `python -m lizard`
  under the measuring interpreter, whose lizard version params record.
- A rules file per Cargo project. A missing one fails the run naming the path;
  write it from the project's `/review-all` overlay, as
  `scripts/rust_metrics_rules/reify.toml` was.

A reify point costs about 10 minutes of wall clock (9m51s measured on a shared
clone, 2026-11-25), well inside the unit's `TimeoutStartSec=2h`.

**Where snapshots land.**
`/home/leo/src/dark-factory/data/quality-metrics/<project_id>/<as_of_sha>.json`,
which is gitignored. The pinned trees live under
`~/.local/state/dark-factory/quality-snapshot/<project_id>/` and are removed
after each run, but a run killed by `TimeoutStartSec` can leave one there:
remove the directory, then run `git -C <project_root> worktree prune`. Nothing
is committed by machine. `/review-all` copies its own baseline to
`plans/quality-metrics/` in its Phase 5, and its Phase 1 reads both homes
(`skills/review-all/SKILL.md`). The dashboard charts Python snapshots only. It
lists a Rust snapshot under "Not placed", with the Python instrument's refusal
naming the `rust-metrics-snapshot` instrument, until the Rust series of task
11692 lands. Until then reify's list grows one line per night.

**Deploy.** From the main checkout after landing, once per project:
`scripts/install-quality-snapshot-timer.sh <project_root>`. The project id
derives from the root, and the instance's root lives in
`~/.config/dark-factory/quality-snapshot/<project_id>.env`. An agent cannot
run it (see "The nightly ladder" above); this landing's deploy is task 9986.
reify's is `scripts/install-quality-snapshot-timer.sh /home/leo/src/reify`,
after `uv sync --all-packages` in the main checkout installs lizard (task
11691). It is done when `systemctl --user list-timers --all` lists
`quality-snapshot@<project_id>.timer`.

**When it fails.** The wrapper's `quality_snapshot_cadence:` line is in
`journalctl --user -u quality-snapshot@<project_id>.service`, and the
`OnFailure=` handler files one `infra_issue` info escalation, task id
`quality-snapshot-<project_id>`, on the dark_factory escalation server. A
handler that could not post shows as a failed
`quality-snapshot-alarm@<project_id>.service`.

**What is not watched.** A timer that stops firing pages no one: the alarm
covers only a run that fires and fails. No liveness predicate watches this
timer yet, which departs from the ladder rule above. Its deploy, task 9986, is
an operational human gate rather than a deterministic `before_done` task,
because `submit_task` refuses a `before_done` script that is not yet on main,
and 9986's morning-after check runs once. The predicate is a follow-up filed
from task 8464, modelled on `scripts/legibility/check_trickle_liveness.sh`.
Until it lands, check `systemctl --user list-timers 'quality-snapshot@*'`.

**Run now.** `systemctl --user start quality-snapshot@<project_id>.service`.

**Backfill.** Measure given shas through the same wrapper, at the unit's
priority:

```bash
systemd-run --user --wait --collect -p Nice=19 -p CPUWeight=10 \
  /home/leo/src/dark-factory/.venv/bin/python \
  /home/leo/src/dark-factory/scripts/quality_snapshot_cadence.py \
  --root <project_root> --project-id <project_id> --sha <sha> ...
```

A point costs about 200 CPU-s for dark_factory. The weekly point for a date is
main's first-parent sha as of 03:45 that day:
`git -C <project_root> log -1 --first-parent --before='<date> 03:45' --format=%H main`.
dark_factory's one-off backfill since 2026-10-08 is task 9986.

### Legibility trickle health probe (04:30)

**What it does.** Runs the three trickle probes once a night and files one
escalation if the pipeline has stopped producing, or if a census the trigger
fired never advanced census-state.

**Why it exists** — this section is the single home for that argument; the
code, unit and test sites cite it rather than restating it. Before task 4514
nothing ran either probe. Every repo-wide reference to them was prose, a
docstring, a test or PRD text, and the only bindings either ever had were the
one-shot `before_done` milestone predicates on tasks 2587/2615 (both `done`;
a completed milestone predicate never runs again). A probe nobody invokes is
documentation. That absence is also why the `classify_run` vocabulary hole
task 4514 closed stayed latent so long: nothing was reading the verdict that
would have shown it.

**Shipping an installer is not binding a probe**, which is why deploying this
is tracked separately from landing it. The adjacent precedent:
`legibility-transcript-check@.{service,timer}` and its installer shipped under
task 2901 ("wire the transcript-persistence detector to run periodically"),
and that task went `done` while the timer stayed uninstalled on this host
until deterministic deploy tasks 5855/5856 installed it on 2026-09-24.
Once the timer below is installed for a project, the "nothing runs the
probes" claim becomes historical **for that project only** — a second project
without the timer is back to the pre-4514 state.

**Five artefacts, five different questions.** Do not merge them again:

| Artefact | Answers |
|---|---|
| `scripts/legibility/check_trickle_liveness.sh` | Did the UNIT run? (reads `legibility-trickle@<project>.service`'s `Result`) |
| `scripts/legibility/check_trickle_progress.py` | Did SIGNAL flow? (reads the recorded run state) |
| `scripts/legibility/check_census_progress.py` | Did a FIRED census advance census-state? (reads the recorded census-fire streak plus the project's `docs/legibility/census-state.json`) |
| `scripts/legibility/check_trickle_health.py` | Runs the three on a timer and escalates |
| `scripts/legibility/check_trickle_health_liveness.sh` | Did the HEALTH unit run and reach a verdict? (reads `legibility-trickle-health@<project>.service`'s `Result` and `ExecMainStatus`) |

`check_trickle_health.py` **executes** the first three as subprocesses rather
than re-deriving any verdict, so there is no lockstep duplication to keep
in sync and `check_trickle_liveness.sh` stays byte-identical as its own
header comment requires.

It also runs in its **own** unit rather than as a second `ExecStart` on
`legibility-trickle@` — a failing probe must not flip the nightly's unit to
`Result=failed`, which is the very thing `check_trickle_liveness.sh` reads.
The full argument lives where the change it forbids would be made, in
`scripts/legibility-trickle-health@.service`.

**Run it by hand:**

```bash
uv run --project shared python scripts/legibility/check_trickle_health.py --project-id <project>
python3 scripts/legibility/check_census_progress.py <project> [N]
```

**Deploy it** — once per project, from the MAIN checkout after this change
has landed on main (the unit templates hardcode
`WorkingDirectory=/home/leo/src/dark-factory`, so a timer enabled against a
checkout without `check_trickle_health.py` goes `Result=failed` nightly):

```bash
scripts/legibility/install-trickle-health-timer.sh <project_id>
```

An agent session cannot run the installer: `~/.config/systemd/user/` is
outside the sandbox write-set
(`orchestrator/src/orchestrator/agents/write_set.py::compute_write_set`), so
each project's deploy is a `task_kind='deterministic'` `before_done` task.
dark_factory's is task 6205; reify's is task 6312. A project's deploy is
done when `systemctl --user list-timers --all` lists
`legibility-trickle-health@<project_id>.timer`, not when the installer lands
on main.

**Liveness.** `check_trickle_health.py` exits 0 when healthy, 3
(`scripts/legibility/check_trickle_health.py::EXIT_DEGRADED`) when every probe
ran and at least one failed, and 1 when it reached no verdict: an unresolved
project id, or any uncaught exception including an `ImportError`, since 1 is
Python's own crash status. So a DEGRADED night leaves the unit `failed` with
status 3. That is the alarm, not a broken unit.
`check_trickle_health_liveness.sh <project_id> <hours>` counts
`Result=success`/`ExecMainStatus=0` and `Result=exit-code`/`ExecMainStatus=3`
as ALIVE. Never-ran, staleness, an abnormal `Result`, or any other status (1,
2 = a usage error or uv, 203 = exec failure) all FAIL. DEGRADED is not exit 1
because a crash would then read as a finding. The probe does not accept 0
alone because it would then fail a health unit that is correctly reporting a
broken trickle, as happened nightly from 2026-09-29 (task 6205). Binding: task
6902 filed one delayed-milestone predicate per project, each running
`check_trickle_health_liveness.sh <project_id> 72` with `after_secs=604800`:
task 10103 for dark_factory (after deploy 6205) and task 10104 for reify (after
deploy 6312). These milestones are one-shot: a `done` predicate never runs
again.

**Reading the verdict.** Each door has its own remedy, and conflating them
is how an operator ends up tuning the sampler for a crashed coder:

- **`failed` streak** — the run did not complete. Read `journalctl --user -u
  legibility-trickle@<project>`. Raising `budgets.max_daily_digest_bytes` or
  `sampling.top_fraction` will **not** help. The verdict reports
  `selected_count` and says only what that counter supports: above zero,
  signal DID reach the digest stage and the pipeline broke downstream of it;
  at zero the night is simply unfinished and where signal stopped is
  **unknown** (the nightly records its crash sentinel before the digest
  stage, so a `failed` night with nothing selected is ordinary).
- **owed date past recovery** — the retry backlog holds an owed date that the
  next night will abandon as older than `RETRY_MAX_AGE_DAYS` (7) days
  (`scripts/legibility/trickle_state.py::unrecoverable_owed_date`); the verdict
  names it. Retries run only after a finished pass, one per night, so it takes
  about a week of passes that did not finish. A pure deferral reaches it on its
  seventh consecutive night. The check reads the backlog, not a streak count,
  so one failed night inside the deferral counts the same, as does a finished
  night whose retry was itself capped, and a manual `nightly.py run --date`
  pass moves it only through what it does to the backlog. One deferred night
  is weather; a week has outlasted a
  weekly cap reset, and each further night that does not finish loses one more
  date. The verdict reports `consecutive_deferred_runs`,
  `consecutive_failed_runs` and the last recorded outcome and exit code. Read
  the DEFERRED reason in `journalctl --user -u legibility-trickle@<project>`
  (the verdict prints the `--since` window), and for a failed run its error.
  `no pool accounts resolved` is a config fault that never clears on its own
  (task 5635), and accounts named with credentials rejected need operator
  action; see the pool exhaustions under "Legibility trickle accounts
  (03:00)". Only an all-capped pool is weather, and then there is nothing to
  do. The abandoned dates' sessions stay minable by the census within
  `census.ledger_retention_days`. A failed streak takes precedence over this
  verdict, and this verdict takes precedence over the barren ones; it names no
  door and reports the carried `consecutive_barren_runs`.
- **`barren` streak** — the run completed and the sampler's doors dropped
  everything. Compare `budgets.max_daily_digest_bytes` against
  `sampling.top_fraction` / `per_stratum_min`; the verdict names which door
  the records went out of.
- **barren streak *carried forward*** — the streak is at threshold but the
  last recorded run was `failed`, not `barren` (the recorder carries the
  barren streak across a crash rather than advancing or resetting it). Both
  findings are real and the crash is the one you can act on: clear it from
  the journal first, then re-read the probe once a run has completed and
  re-observed the doors. The verdict deliberately names **no** door — the
  counters in that record belong to the crashed night, which legitimately
  has none.
- **barren streak *carried under a deferral*** — the streak is at threshold
  but the last recorded run was `deferred`: the usage cap deferred its
  coding, so it re-observed neither door. The streak is still unresolved.
  There is no crash to clear and no door to name; the deferral clears at the
  cap reset, so re-read the probe once a run has completed. This applies only
  while no owed date is past recovery; once one is, the owed-date verdict
  above replaces it.
- **`missing` / `malformed` / stale** — the recorder itself stopped. The
  nightly is not writing state at all, so neither streak means anything yet.
- **`quiet`** — a legitimately quiet night. Never alarms, by construction.
- **`deferred`** — a usage-cap night (`coder.is_cap_deferral`): its digests
  were selected and the cap deferred their coding. No action; it self-clears
  at the reset. It keeps `last_productive_at`, the barren streak and the
  failed streak unchanged, adds one to `consecutive_deferred_runs`, and owes
  its date a retry (see "Retried nights"). A finished night resets
  `consecutive_deferred_runs` and a failed one carries it. No verdict reads
  that count; the OK line reports it.
- **census fired without advancing** — the census trigger FIREd on at least N
  (default 3) consecutive recorded trickle nights while `last_census_at`
  stayed put, and every such night launches a paid census. A census deferred
  for usage headroom **counts**, so check the census's own `legibility census
  deferred` info escalations first. Otherwise read `journalctl --user -u
  legibility-trickle@<project> --since <since>` for the census child's lines;
  the verdict names `<since>` and the outcome lines to look for. Nights where
  the trigger was not evaluated (a failed or capped trickle) neither break nor
  extend the streak. A census that advances clears the verdict at once,
  because the probe re-reads census-state live. For the `census: commit did
  not land` and landing-gate shapes, see
  [Unlanded legibility writes and the quarantine](#unlanded-legibility-writes-and-the-quarantine).

**Retried nights** (task 5678). A night that did not finish (a non-zero exit,
or a usage-cap DEFERRED night) leaves its date in the `retry_backlog` key of
`trickle-state.json`, as `{date: unfinished attempts}`. A DEFERRED night
records `outcome: deferred` and `capped: true`, and leaves
`last_productive_at` unchanged, since it coded nothing.
The next night whose own pass finishes runs one extra pass for the oldest
owed date, with its own byte budget. That pass skips sessions the session
ledger already holds and never launches a census. It rewrites only `retry_backlog`, so the rest of the
file, and the progress probe's verdict, still describe the scheduled night. A
failed retry exits the unit non-zero, exactly like a failed night. In the
journal, grep `retrying <date> from the retry backlog`, and the WARNING
`abandoning <date>`: a date past `RETRY_MAX_AGE_DAYS` or `RETRY_MAX_ATTEMPTS`
(`scripts/legibility/trickle_state.py`) is dropped from the backlog. Its
sessions stay minable by the census within `census.ledger_retention_days`.
A date the timer never ran at all (the host down across several 03:00s, or a
catch-up that starts after UTC midnight) enters `retry_backlog` with 0
attempts (task 6548). The gap is measured from `last_scheduled_target_date`,
the target of the last SCHEDULED pass
(`scripts/legibility/trickle_state.py::never_run_dates`). A manual
`nightly.py run --date` pass never moves that cursor, so a backfill is not
mistaken for a gap. When every later night finishes, an outage of up to
`RETRY_MAX_AGE_DAYS` missed nights is fully recovered, one date per night;
each later night that does not finish costs the oldest owed date. Never-run
dates already past the window are abandoned in one WARNING,
`abandoning <n> never-run date(s) <first>..<last>`.
The 03:00 scheduled pass after a post-midnight catch-up re-targets the date
the catch-up already ran. Because the schedule cursor has already reached
that date, that pass draws the night's full sample again and codes only the
selected sessions the session ledger does not hold, so it never re-codes a
session the catch-up ledgered (task 7025;
`scripts/legibility/nightly.py::_ledger_skips`). Its journal says how many
it left out: `<k> of <n> selected session(s) already-coded, not re-coded`.
The sample is not guaranteed to be the catch-up's: a session that was still
running at the catch-up has grown by 03:00, which can change its stratum,
its dedupe representative or the budget cut, so the pass may code a session
the catch-up did not select. A manual `--date` pass still re-codes
everything.
The progress probe's OK line prints `consecutive_deferred_runs=<n>` and
`retry_backlog=<n> owed (oldest <date>, window 7 days)` (`retry_backlog=0 owed`
when nothing is owed), so a growing deferral or backlog is visible before any
verdict fires.

**The escalation it files.** `task_id=legibility-trickle-health-<project_id>`
(deliberately distinct from the nightly's own
`legibility-trickle-<project_id>`, so the two histories stay separately
readable), `category=infra_issue`, `severity=info`. It stays **silent** in two
cases: a liveness-only failure (a unit that ran and failed is already owned by
the nightly's own escalation for that same run), and a night for which
`trickle-state.json` **records** `barren_escalated: true` — the nightly posted
its barren-streak escalation and wrote down that the post landed — **and only
while that record is still fresh** (within the same `max_age_hours` window the
progress probe uses). The probe never re-derives the nightly's threshold, so a
nightly whose post failed, or one running at another threshold, does not
silence it; and a recorder that stops on the threshold night goes stale, so
nothing silences it permanently. A document written before the field existed
reads `barren_escalated unrecorded` and does not suppress: at most one extra
info escalation, on the first night after deploy, and its detail says why.
Those silence cases apply to the progress and liveness probes only: a
census-probe failure **always** posts, because nothing else escalates an
unadvanced-fire streak. A non-zero exit is the authoritative signal whether or
not the POST landed. The owed-date-past-recovery verdict posts like any other
failing progress verdict. When its last night was deferred or failed, that
night recorded `barren_escalated: false`, so nothing suppresses it.

The nightly escalates when the barren streak reaches its threshold
(`trickle_state.DEFAULT_MAX_BARREN_RUNS` (3), or
`nightly.py run --max-barren-runs N`), again on a bounded doubling of it (the
threshold times each entry of
`scripts/legibility/trickle_state.py::BARREN_ESCALATION_MULTIPLES`), and then
not again for that streak. The schedule counts streak values, not nights: a
failed or deferred night carries the streak without advancing it. A productive
or quiet night resets the schedule. On
every other night of a streak at or past the threshold this health probe posts,
because that night's record says `barren_escalated: false`. To read whether the
nightly escalated, run
`python3 scripts/legibility/check_trickle_progress.py <project> <N>`: every
verdict on a readable record, and its OK line, prints `barren_escalated=` as
`True`, `False`, or `unrecorded`.

**Where the state file lives.**

```
<passwd home>/.local/state/dark-factory/legibility/<project_id>/trickle-state.json
```

Resolved from the invoking user's **passwd entry**, and deliberately **not**
from `XDG_STATE_HOME` or `HOME`. This looks like an XDG violation and is not:
the file's identity is "this host's legibility state for this user and
project", not "this process's state dir", and two processes that must agree on
one file cannot each resolve it from their own environment. The writer is
`legibility-trickle@<project>.service` under the `systemd --user` manager
(user-record `HOME`, no shell rc); the reader is this timer, a dev shell, or a
future orchestrator-exec'd `before_done` predicate inheriting whatever shell
launched the orchestrator. Nothing pinned those to agree, and under the old
resolution they silently read and wrote different files.

`DARK_FACTORY_LEGIBILITY_STATE_ROOT` is the single supported relocation
lever. **No shipped unit sets it** — production always takes the anchored
branch — and if you do set it, set it for **both** units at once: pinning one
half is exactly how the writer/reader divergence comes back.

### Unlanded legibility writes and the quarantine

**What happens.** The trickle's codebook dump
(`scripts/legibility/nightly.py::_commit_stage`) and the census's outputs
(`scripts/legibility/census_run.py::persist`: the report `.md`, its `.json`
record, the codebook, `census-state.json`, and the payloads file under
`--dry-run-filing`) are committed into the target's main checkout by
`scripts/legibility/unlanded.py::commit_only`, which never skips the hooks. A
write does not land when the pre-commit hook refuses it, when a lock is still
contended after `unlanded.py::COMMIT_ATTEMPTS` attempts, when git fails for
any other reason, or, for the census only, when its `census.landing_gate`
command does not pass (`scripts/legibility/landing_gate.py`).

Then `unlanded.py::roll_back` copies every written file into a fresh
quarantine dir FIRST, and only then restores those paths to HEAD in the index
and the worktree; a path HEAD does not track is deleted. If the copy cannot be
made, the checkout is left untouched (dirty) instead. `census-state.json`
rolls back with the rest, so `last_census_at` and the session watermark do not
move, and the trigger fires again on its next evaluation. Three effects are
not undone, or were never made:

- Census remediation tickets are filed before the commit; the escalation
  lists them.
- Census sessions are ledgered only after a landed commit, so none are
  ledgered.
- A trickle night is recorded `failed`, and neither its ledger nor its census
  stage runs. Its date is re-coded later (see "Retried nights" under
  [Legibility trickle health probe (04:30)](#legibility-trickle-health-probe-0430)).

**Reading the escalation.** Each is an `escalate_info` with
`category=infra_issue` and `severity=info`
(`scripts/legibility/alarm.py::raise_alarm`), under
`task_id=legibility-census-<project_id>` or
`legibility-trickle-<project_id>`. Summaries
(`census_run.py::_unlanded`, `_commit_refusal`, `_gate_refusal`;
`nightly.py::_commit_stage`):

- `legibility census commit did not land (<project_id>): outputs rolled back, census-state NOT advanced`
- `legibility census refused by its landing gate (<project_id>): outputs rolled back, census-state NOT advanced`
- either census headline followed by `(<project_id>): rollback INCOMPLETE, outputs still dirty in the checkout`
- `legibility trickle codebook commit failed`

The detail opens with git's diagnostic (the trickle's may be the committer's
traceback instead), or with the gate command's verdict and its output tail. Next
comes `refused content quarantined at <dir>; restored to HEAD: <paths>`, or
`rollback INCOMPLETE: <why>`, either one ending with a pointer to this section.
A census detail then lists the tickets filed before the commit. The census
child's own stderr line (`census: commit did not land -- ...` or
`census: landing gate refused the census -- ...`; census.py exits 1) is in
`journalctl --user -u legibility-trickle@<project_id>`.

**Where the quarantine is.** `<quarantine root>/<label>-<random>/<repo-relative path>`,
where `<quarantine root>` is `quarantine/` in the directory holding
`trickle-state.json`; its resolution and the
`DARK_FACTORY_LEGIBILITY_STATE_ROOT` lever are in "Where the state file lives"
above. Print it from its one home, `scripts/legibility/unlanded.py::quarantine_root`,
in a dark-factory checkout root:
`python3 -c 'import sys; sys.path.insert(0, "scripts"); from legibility import unlanded; print(unlanded.quarantine_root("<project_id>"))'`.
`<label>` is `trickle-<target date>` or `census-<census date>`. Use the dir the
escalation names. To list them newest first, `ls -lt <quarantine root>`; to see
what one holds, `find <dir> -type f`.

**Recovering.**

1. Fix why the write did not land first: the escalation names git's
   diagnostic or the gate command, which you can re-run by hand in the
   checkout.
2. Diff before you copy, for each file:
   `git diff --no-index <project_root>/<path> <dir>/<path>`. Lines the copy
   would REMOVE (`-` lines) are content that landed after the refusal, such as
   a later trickle night's sightings; then do not overwrite. Never re-apply a
   census's `census-state.json` once a later census has landed.
3. Decide whether to re-apply at all. For the trickle it is optional: the
   retry backlog re-codes the date. For the census it is optional too, since
   the next fire re-mines the window, but that pays for another census and
   files its tickets again, relying on the curator's dedup. Re-applying keeps
   the codebook's back-links to the tickets already filed
   (`census_run.py::_after_filing`). It does not ledger the census's sessions,
   which only a run whose own commit landed does
   (`census_run.py::_ledger_census_codings`), so the next census re-mines any
   of them its window still covers, the same re-mine cost a failed ledger
   write has.
4. Re-apply with a normal hooked commit, per
   [§9](#9-working-in-the-main-checkout): copy the files to their repo paths,
   then `git -C <project_root> add -- <paths>` and
   `git -C <project_root> commit --only -m '<msg>' -- <paths>`. **Never
   `--no-verify`.** If the hook refuses again, the cause is not fixed: put the
   paths back with
   `git -C <project_root> restore --source=HEAD --staged --worktree -- <paths HEAD tracks>`
   and `git -C <project_root> rm -f -- <paths HEAD does not track>`, and
   return to step 1.

**Cleaning up.** Once the content is on main, or you have decided to drop it,
`rm -r <dir>`. Nothing else reads a quarantine dir, and nothing expires one.

**Rollback INCOMPLETE.** The paths are still dirty in the main checkout, which
blocks the target's redeploys and trips the dirty-tree guard
([§10](#10-troubleshooting)), so fix this first. If a quarantine dir is named,
confirm it holds every written file by comparing it with the checkout; if none
is named, copy the files out yourself. Then restore those paths to HEAD as in
step 4.

**Breaking a repeated-unlanded-census loop.** The signs: the same census
escalation recurs on every FIRE night, each adding a `census-<date>-*` dir
(`ls -d <quarantine root>/census-*` counts them), and after
`trickle_state.DEFAULT_MAX_UNADVANCED_CENSUS_FIRES` fires the 04:30 probe's
"census fired without advancing" verdict appears. Each repeat pays again for
mining, verify and synthesis. Two levers:

1. **Fix the cause** in the target repo (its hook, or the gate's failing
   tests) through a normal task. If the gate refuses the census's OWN output,
   that is a census defect: file it, and do not loosen the gate.
2. **Pause.** `legibility.yaml` has no census-only switch, so stop the trickle
   timer, which pauses the trickle and the census it launches:
   `systemctl --user stop legibility-trickle@<project_id>.timer`, or
   `disable --now` to survive a reboot. Do not stop a running
   `legibility-trickle@<project_id>.service`: that kills a census mid-run.
   While paused, the 04:30 probe reports the recorder stale, as expected.
   Resume only after lever 1, with `systemctl --user start` (or
   `enable --now`) on the timer, or by re-running
   `scripts/legibility/install-trickle-timer.sh <project_id>`.
   `Persistent=true` then starts a catch-up run at once, and the missed
   nights enter the retry backlog ("Retried nights").

Do not edit `legibility.yaml` uncommitted in the main checkout to pause it:
that trips the same dirty-tree guard.

### Nightly legibility transcript check (04:00)

**What it does.** Runs `check_transcript_persistence.py`, task 2893's
registry-to-transcript reconciliation detector, once a day per project. It
alarms on "a session ran but left no transcript". Exit 0 means clean. Exit 1
means a lost-transcript finding; the detector also best-effort POSTs an
`escalate_info`, but the non-zero exit is the authoritative signal, since a
down escalation server is swallowed. So a night with a finding leaves the
unit `failed`. That is the alarm, not a broken unit, and the liveness probe
below tells the two apart. A record the session reaper marked orphaned
(exit_code 200, `orchestrator/src/orchestrator/session_reaper.py::ORPHAN_EXIT_CODE`)
that no session hook ever bound (no `claude_session_id` or
`claude_launch_session_id`) is not checked, because nothing shows its
session started. The unit's output line counts such records ("N unbound
orphan record(s) not checked") without changing the exit code. A sudden rise
in that count means hooks stopped binding session ids, which would also hide
lost transcripts from sibling-mode spawns.

**Why no `--check-preventer`.** With the flag, the detector also exits 1 when `skills/spawn/spawn-claude.sh` stops
exporting `CLAUDE_CODE_FORCE_SESSION_PERSISTENCE=1`. Task 5859 decided to
leave it off. The reason task 2901 gave (DD2: the guard regex missed the
script's mid-line export, so the timer would exit 1 every night) has been
false since task 2923 fixed the regex on 2026-07-23, and
`scripts/tests/test_legibility_transcript_persistence.py::test_main_check_preventer_passes_on_committed_spawn_script`
now pins that the guard recognises the committed script. The current
reasons:

- **The export is already a merge gate.**
  `tests/scripts/test_spawn_claude.py::test_spawn_exports_session_and_parent_ids`
  and `::test_spawn_id_exports_fail_soft_when_registry_faults` run the real
  script against a fake `claude` and assert the child sees the variable set
  to `1`, so a change that drops the export cannot land. The nightly guard
  would only re-check a tracked file after the fact, by regex.
- **A preventer-only failure files nothing.** `run_check` POSTs only when
  there is a lost-transcript finding, and the liveness probe reads exit 1 as
  ALIVE, so no reader is bound to that exit.
- **It would give exit 1 a second meaning**, where this section and the
  probe read it as a lost-transcript finding.
- **It is not per-project.** The guard reads the dark-factory checkout's
  spawn script whatever `%i` names, so the `dark_factory` and `reify`
  instances would both report the same fact.

The r6 chain carrier (task 4681, below) runs the same command without the
flag and inherits this decision.

| File | Role |
|---|---|
| `scripts/legibility/check_transcript_persistence.py` | The detector |
| `scripts/legibility-transcript-check@.service` | `Type=oneshot`, `%i` = project_id |
| `scripts/legibility-transcript-check@.timer` | `OnCalendar=*-*-* 04:00:00` |
| `scripts/legibility/install-transcript-check-timer.sh` | Idempotent, self-verifying installer |
| `scripts/legibility/check_transcript_check_liveness.sh` | The "did the unit run?" probe |

**Deploy.** `scripts/legibility/install-transcript-check-timer.sh
<project_id>`, run from `/home/leo/src/dark-factory` once per project
(`dark_factory`, `reify`). It runs as a deterministic `before_done` task,
because the sandbox cannot write `~/.config/systemd/user/`: task 5855
(dark_factory) and task 5856 (reify).

**Liveness.** Tasks 5857 (dark_factory) and 5858 (reify) are delayed-milestone
predicates. Each runs `check_transcript_check_liveness.sh <project_id> 72`
seven days after its project's deploy lands. Both a clean run
(`Result=success`, `ExecMainStatus=0`) and a firing run (`Result=exit-code`,
`ExecMainStatus=1`) count as ALIVE, because for this detector exit 1 is the
normal alarm. Never-ran, staleness, an abnormal `Result`, or `ExecMainStatus`
empty or ≥2 all FAIL. That is the opposite of `check_trickle_liveness.sh`,
where exit 1 means the pipeline broke. These milestones are one-shot: a `done`
predicate never runs again.

**Superseded by a recurring chain.** This timer is the interim runner. The
recurring-deterministic-tasks PRD
([docs/prds/recurring-deterministic-tasks.md](docs/prds/recurring-deterministic-tasks.md),
r6 = task 4681) makes transcript-check a chain of predicate tasks. When that
chain is seeded, retire this timer and `check_transcript_check_liveness.sh` in
the same change, or every finding is filed twice. Do not add a second
recurring probe here.

### Nightly canonical/topic coverage census (05:00)

**What it does.** Measures how much of the memory corpus actually carries
the `topic` / `canonical` metadata the vocabulary contract specifies, trends
that against the previous runs, and then **rehearses** the sweep that would
close the gap — one job, in that order, so an operator reads the shortfall
and the proposed stamping in the same journal entry. None of it runs until
the timer is armed on the host — see **First run: arm the timer.** below.

The measurement is a deterministic paginated Qdrant `count` + `scroll`, not
a semantic search: a coverage number derived from ranked retrieval could not
distinguish "the record is absent" from "the record ranks below *k*", which
is the exact ambiguity this instrument exists to resolve.

**Why its own timer, and not task 3136's report.** The charter strongly
preferred emitting these columns from task 3136's duplicate-audit report over
standing up a second timer, and made that conditional on 3136's state. 3136 is
still `pending` — neither its report script
(`fused-memory/scripts/duplicate_cluster_report.py`) nor its timer
(`scripts/fused-memory-duplicate-audit.timer`) exists — so there is no report
to add columns to and no cadence to borrow, and a dedicated timer is what ships
a measurement now. Should 3136 land later, folding this census into its report
and retiring this timer is the cheaper shape and is the preferred follow-up.

| File | Role |
|---|---|
| `scripts/memory-metadata-coverage-census.sh` | Wrapper: census, rehearse, then land through the merge queue |
| `scripts/memory-metadata-coverage-census.service` | `Type=oneshot` around the wrapper |
| `scripts/memory-metadata-coverage-census.timer` | `OnCalendar=*-*-* 05:00:00` |
| `scripts/install-memory-metadata-coverage-census-timer.sh` | Installer |
| `fused-memory/scripts/census_memory_metadata.py` | The census (the gauge) |
| `fused-memory/scripts/retro_stamp_topics.py` | Task 3201's retro sweep (the mechanism) |

**The artifacts**, all committed, all regenerated by every run:

| Path | What it carries |
|---|---|
| `plans/memory-metadata-census-report.json` | Full report: every value, every named row |
| `plans/memory-metadata-census-report.md` | The human twin, rendered from that same dict |
| `plans/memory-metadata-coverage-history.json` | Append-only trend — headline **scalars only** |

The history file carries scalars and no per-topic tables on purpose: a
nightly timer appending a full topic breakdown would grow a committed file
without bound. Retention is capped at 90 runs and any drop is **disclosed in
the file** rather than silently truncated. Measured on the committed file
(16,022 bytes for 3 runs at the current two-project shape): **~5.2 KiB per
run, so ~470 KiB once the retention window is full** — the bound the cap
buys, worth knowing before reading the per-night figure below, because the
file is rewritten whole every night rather than appended to in place.

**Reading the `kind` vocabulary drift block.** The JSON's top-level
`kind_registry_drift` (schema 6) and the markdown's `## Kind vocabulary drift`
score the live `kind` population against the frozen
`memory_metadata.KIND_REGISTRY`. `unregistered` lists live values that are not
in the registry; `absent_from_corpus` lists registry values with no live
record. A growing unregistered count is the **expected** steady state: PRD §10
open question 1 was ruled option (b), so `kind` membership only warns (a
non-str `kind` is still a fatal type defect under `memory_metadata.enforce`).
Do not top up the registry, regenerate the frozen oracle fixture, or file a
"registry is stale" task. What is worth a look is a step change in `unregistered_records`
concentrated on a few values. That means a first-party writer started emitting
an unregistered kind, as `fused-memory/scripts/cleanup_pin_queue_edges.py` does
with `pin_queue_edge_cleanup_audit`. The trend is
`git log -p plans/memory-metadata-census-report.md`. The old
`memory_metadata.enforce_kind_registry` key is retired: a fused-memory config
still carrying it loads with a `retired key(s)` WARNING, so delete the line.

**What landing all three nightly costs, stated rather than assumed.** The
two report artifacts are full rewrites every run (measured: JSON 1.04 MiB /
markdown 223 KiB raw; 90 KiB / 47 KiB zlib-compressed, which is what git
stores loose), against 5.2 KiB for the history *today* — the history is
rewritten whole each night too, so its share of the nightly write grows with
the series toward the ~470 KiB full-window bound above, rather than staying
at one row's worth. Counts shift nightly on a live corpus, so a quiet night
is rare and the job writes roughly **140 KiB of new loose object content per
night, ~50 MiB per year** before `git gc` delta-compresses the
near-identical successive versions. That is deliberate,
not an oversight: the JSON is a **cited, read** artifact —
`fused-memory/scripts/memory_eval_retrieval_probe.py`
(`DEFAULT_CENSUS_PATH`) reads it from the repo, so a snapshot that is
only regenerated on demand would be silently stale for whoever reads it
next. Each drift night also costs **one full-gate merge**: the landing takes
the normal lane unverified, so it pays the project's whole merge gate (no
docs gate exists until task 5411 lands; `land_files` special-cases nothing,
so the census inherits one through that module when it does). If the growth
or the gate cost ever needs bounding, the `ARTIFACTS` array in the wrapper
is the single place that decides which paths are landed — change it there,
and update this paragraph.

**The regen command** — what the report's own `regen` line reproduces, and
the invocation the wrapper makes, on the generation worktree's own copy of
the script (below), so the report's recorded paths stay repo-relative:

```bash
uv run --no-sync --project fused-memory python \
    fused-memory/scripts/census_memory_metadata.py --top-n 400
```

`--top-n 400` matches the committed artifact's recorded params, so a
regeneration diffs as content drift and never as a rendering-width change.
For an **ad-hoc look that must not enter the trend**, add `--no-history`:
the committed series belongs to the nightly run.

**The job lands its artifacts through the merge queue.** The history file
is append-only and *is* the trend, so a night's row has to reach main. It
must get there without writing the machine-operated `project_root`
checkout: uncommitted state at a landed path there makes the lane refuse to
advance main, which halts the whole queue (`wip_overlap`).

- The census measures a **generation worktree**, a detached `git worktree
  add` of main's tip under a scratch directory, running that worktree's own
  copy of the script under `project_root`'s uv project. The census writes
  its artifacts beside its own file, so `project_root`'s working tree is
  never written. The worktree is removed on exit.
- The artifacts that changed there are landed by
  `scripts/_merge_queue_landing.py::land_files` as one commit,
  `chore(census): nightly canonical/topic coverage census <UTC date>`, on a
  unique `task/deploy-memory-metadata-census-<UTC stamp>` branch, through
  one **normal-lane**, unverified merge request. There is no carrier task:
  the deploy branch is both the request's task id and its branch.
- The run **waits** for its landing to settle, confirmed by git, before it
  exits. The request is named on stderr as soon as the queue accepts it.
  `CENSUS_LANDING_TIMEOUT_SECS` (72000 in the unit) bounds the wait, and
  `TimeoutStartSec=82800` bounds the run, measuring included, so the next
  05:00 finds the oneshot inactive. A stop (a unit stop, or that timeout)
  cancels the request first and ends the run 143.
- **One census request at a time.** Before main's tip is taken, the wrapper
  calls `scripts/_merge_queue_landing.py::reclaim_retained_deploys`. A
  census deploy an earlier run *retained* (its cancel refused, or the
  orchestrator down at a stop) is torn down once main carries it or the
  queue reports it settled, so a row that lands just then is under
  tonight's rather than in conflict with it. One that may still land makes
  the night `skipped:landing-in-flight`: it measures and lands nothing, so
  two requests never conflict on the append. A worktree of such a branch
  that the landing did not make is never force-removed; stderr names it.

Like both other steps it is **best-effort**: a refused or failed landing is
narrated and never propagated. A night that cannot land, because the queue
cannot be asked or an earlier landing may still land, measures nothing
(`census=skipped`). A night with no retained deploy whose corpus did not
drift asks the queue nothing. `CENSUS_COMMIT=0` skips the reclaim, measures
and rehearses in the generation worktree but lands nothing, and its
artifacts are discarded with the worktree. For an **ad-hoc look**, run the
regen command above directly, with `--no-history`.

**Reading the output.** Every line is prefixed
`memory-metadata-coverage-census:` and the run ends with one summary line
carrying all three steps' exit codes:

```
memory-metadata-coverage-census: done (census=0 stamp=0 commit=0 commit-step=landed:mr-…)
```

| `commit-step=` | Meaning |
|---|---|
| `landed:<request id>` | Landed on main; the deploy branch when the queue named no request id |
| `skipped:no-drift` | Nothing changed; no queue call was made |
| `skipped:disabled` | `CENSUS_COMMIT=0` |
| `skipped:landing-in-flight` | An earlier night's census deploy may still land (stderr names it); `census=skipped` |
| `skipped:not-a-git-repo` | `$REPO` is inside no checkout; measured in place |
| `refused:repo-not-toplevel` | `$REPO` is not its checkout's root; `census=skipped` |
| `refused:no-escalation-port` | `$REPO/dark-factory-orchestrator.yaml` names no `escalation.port`; `census=skipped` |
| `failed:generation-worktree` | No main, or the worktree could not be added; `census=skipped` |
| `failed:<tag>` | `land_files` refused, or the reclaim before measuring failed (then `census=skipped`); `<tag>` is a `scripts/_merge_queue_landing.py::LandingFailure` value (`not_landed`, `timed_out`, `checkout_dirty`, …) |
| `failed:no-verdict` | A landing step printed no token |

A landing is confirmed by its request: `merge_status` on the id answers
`done` and its `merge_finalized` event carries `state: done`, while
`git log --first-parent main` shows a `Merge
task/deploy-memory-metadata-census-… into main` commit.

```bash
journalctl --user -u memory-metadata-coverage-census.service -n 100
systemctl --user list-timers memory-metadata-coverage-census.timer
```

**`census=1` is routine, not a fault.** The census exits 1 whenever
`coverage.complete` is false — the corpus is live and orchestrators write to
it *during* the scroll, so unsynchronised reads disagree on some nights. The
artifacts are written anyway and carry the evidence of exactly which cell
fell short. The wrapper always exits 0 for the reason the whole §12 family
shares: a recurring `oneshot` that can fail enters systemd `failed` state
and stays there, silently ending the trend. A red run is found by reading
the summary line, not the unit state — and a `commit=` other than 0, narrated
as `commit-step=refused:*` or `commit-step=failed:*`, is the one worth acting
on. Almost always that night's row did not reach main; two tags differ.
`failed:checkout_not_synced` means the row DID land, and only
`project_root`'s copy of the artifacts lags main's. `failed:timed_out` or
`failed:interrupted` whose stderr says the deploy was kept may still land;
the next night's reclaim reports it in flight, or tears it down.
`scripts/memory-metadata-coverage-census.sh` is the source of the full
`commit-step=` token vocabulary.

**A census deploy reported in flight for several nights** is one the queue
still answers live, or one it cannot be reached about. Ask the queue with
`merge_status(branch="deploy-memory-metadata-census-<stamp>")` (the branch
stderr names, without `task/`). If it is not going to land, cancel it with
`merge_cancel(request_id=…)`. The next night's reclaim then tears the
branch and worktree down and lands.

**Is it producing readings?** One command answers it, and it is the runbook
predicate of verify gate task **5864**:

```bash
scripts/check_memory_metadata_census_reporting.py 72
```

Exit 0 means the service's last run succeeded inside the window *and* the
newest history row is inside it too. Non-zero means escalate, with one named
verdict on stderr: `NOT INSTALLED` (LoadState `not-found`; run the
installer), `MASKED` (the timer cannot start a masked service; unmask it if
the mask is not deliberate, then run the installer), `NOT LOADED` (any other
LoadState; `systemctl --user status` names why systemd rejected the unit
file), `NEVER RAN` or `STALE LAST RUN` (both carry the `list-timers`
check for whether the timer is armed), `FAILED LAST RUN` or
`UNREADABLE LAST RUN` (read the journal; a run that failed is reported as
failed even when it is also stale), `STALE HISTORY ROW` or an unreadable
history artifact, and `UNREADABLE UNIT STATE` (`systemctl` itself failed).
The probe reads only the service's state, so a timer that is not armed
surfaces as `NEVER RAN` or `STALE LAST RUN` rather than as a verdict of its
own.

It reads `$REPO/plans/memory-metadata-coverage-history.json` with the
wrapper's own `REPO` default, so **run it with `REPO` unset**. The service
sets no `REPO`, so every nightly landing reaches the main checkout's file;
pointed at a task worktree, the probe reads that worktree's older committed
copy and reports a false `STALE HISTORY ROW`.

**Why it reads the history row, not just the unit state.** The wrapper
always exits 0, so systemd reports `Result=success` for every night that
ran, whatever the census did — and `census=1` is ambiguous: it is the
routine incomplete-coverage exit above, where the row *is* appended, and
also the exit of a census that aborted before appending anything
(`CensusScanIncomplete`, an unreadable history file, a backend fault). Only
the newest row's age tells those apart, so a stale row behind a healthy unit
means the census is aborting; look for `ABORT` in the journal. The probe
now sees landing health too: the row reaches `project_root`'s file only
through the landing (the census writes the generation worktree's copy), so
a landing that fails or is skipped night after night also surfaces as
`STALE HISTORY ROW` once the window passes. `commit-step=` on the summary
line names which. This paragraph is the single home of the argument; the
probe's docstring points here.

**The rehearsal is never `--apply`.** Committing bulk `canonical: true`
stamps stays an operator decision, run by hand after reading the rehearsal:

```bash
uv run --no-sync --project fused-memory python \
    fused-memory/scripts/retro_stamp_topics.py --apply
```

Under the shipped `memory_metadata.enforce: false`, the write-time
per-(project, topic) uniqueness check censuses a violation and lets the
write through, so an unattended bulk stamp could manufacture exactly the
violations this census counts.

**First run: arm the timer.** On this host the timer is armed by
deterministic deploy task **5863**, not from an agent session: an agent
cannot write `~/.config/systemd/user/`, which is outside the sandbox
write-set (`orchestrator/src/orchestrator/agents/write_set.py`). An operator
can still run the installer by hand; it is idempotent and exits non-zero if
the timer is missing from `list-timers --all` afterwards:

```bash
scripts/install-memory-metadata-coverage-census-timer.sh
```

The installer kicks no immediate run — that would put an unreviewed,
off-cadence row into the trend the nightly job owns — so the first reading
lands at the next 05:00, and until then the reporting probe above says
`NEVER RAN`.

**Reading the uniqueness-violation count.** A non-zero
`topics_with_multiple_canonical` is **partly backlog, not purely a live
defect**: task 3198 ships warn-mode-first. The report therefore prints the
live `memory_metadata.enforce` state beside the count, plus the standing
preconditions for flipping it, so "the guard is off" is never misread as
"the guard broke". The report is also the standing instrument for gate
**3626**'s re-measurement — it emits both slug-conformance partitions that
gate's recipe asks for. The obligation, the target and the honest baseline
are owned in `docs/prds/memory-metadata-vocabulary.md` §9.

### Cross-project return brief (05:30)

**What it does.** Writes `data/return-brief.md`, the page Leo pulls on return:
what needs him across every project, then what the fleet did while he was
away. It has six sections: decisions needed, rulings made under standing
policy, landed, stuck and why, spend and cap hits, and autonomous closes. It
supersedes `data/afk-digest.md`, which was last written 2026-08-19.

| File | Role |
|---|---|
| `scripts/return-brief.sh` | Wrapper: prepare, then render |
| `scripts/return-brief.service` | `Type=oneshot` around the wrapper |
| `scripts/return-brief.timer` | `OnCalendar=*-*-* 05:30:00` |
| `scripts/install-return-brief-timer.sh` | Installer |
| `scripts/sitting/nightly_prepare.py` | Step 1: the prepare-sitting mode, headless on Fable |
| `scripts/sitting/return_brief.py` | Step 2: the deterministic render |

**Two steps, in order.**

1. **Prepare.** A headless `claude --print` run on Fable follows the
   prepare-sitting mode's nightly form and records its judgement (options,
   ramifications, a recommendation or an explicit no-lean). It writes JSON
   batch files to a per-run inbox, `data/sitting/inbox/<run>/`, and runs
   `prepare_sitting.py record --from <file>`. Three layers confine it, all
   in `nightly_prepare.py`. The write boundary is Landlock: the CLI runs
   under it with the tree read-only except `data/sitting/`, `~/.cache/uv`,
   `/tmp` and `.task/` (Landlock always grants its cwd's `.task/`, and the
   run's cwd is the repo root because its prepare command is
   repo-relative). Without Landlock the run is refused (`prepare=2`), never
   launched unconfined; bwrap is not a fallback, since its mount order
   leaves the host `/tmp` read-only. The CLI rules are the first gate, not the boundary: it runs
   under `--permission-mode dontAsk` with an allowlist and an explicit
   denylist of every apply verb, reading no settings file
   (`--setting-sources ''`); the CLI matches those rules against raw
   command text, so a shell-quoted spelling can pass a deny. Its
   environment sets `SITTING_NIGHTLY_CONFINED` to the run's inbox, under
   which `prepare_sitting.py` confines in code what
   `record` reads (a `.json` file directly in that inbox, never stdin or
   another path, so never an earlier night's batch) and where it writes
   (the default store in `data/sitting/`), and refuses everything but `brief`
   and `record`, including `--apply-closes` and `--ledger`. Its only MCP
   servers are the `escalation` and `fused-memory` blocks of the checkout's
   `.mcp.json`, passed with `--strict-mcp-config`, so its reads never depend
   on the project config being approved for a headless run, and playwright
   never starts. Its account comes from the shared pool, through the same
   runner as every other session (`shared.cli_invoke.invoke_with_cap_retry`),
   in roster order. A seat at its usage limit, or one whose credentials are
   rejected (401/403), hands the run to the next seat, and a capped session
   that had made progress resumes there. It never parks: after one pass
   over the pool it gives up. Its `CLAUDE_CONFIG_DIR` is a per-run directory
   under `data/sitting/config/` holding the session transcript; the current
   seat's token reaches the CLI only as `CLAUDE_CODE_OAUTH_TOKEN` and is never
   written to disk. With no pool account resolved
   the night is skipped (`prepare=1`, `no pool account resolved; skipping`):
   the run never uses the host's own login. It stops itself after 2700s,
   failovers and the cooldowns between them included.
2. **Render.** This step is deterministic and runs whatever prepare
   returned. Every figure on the page comes from its own fresh measurement
   and carries a stamp, and a store it cannot read is a stated shortfall in
   its section. The model states no figure the page prints.

**The artifacts are NOT committed.** `.gitignore` anchors `/data/`, so there
is no commit seam, unlike the 05:00 census:

| Path | What it carries |
|---|---|
| `data/return-brief.md` | The page |
| `data/sitting/ledger-nightly.json` | The night's item numbering, carried over from the night before so an item keeps its number; a watcher seeds its sitting from it |
| `data/sitting/preparation.json` | The prepared judgement, per open item |
| `data/sitting/inbox/<run>/` | The night's batch files, kept for forensics |
| `data/sitting/config/claude-config-nightly-prepare-<run>/` | The night's CLI config dir and session transcript, kept for forensics |

**The regen commands**, which are the two invocations the wrapper makes, run
from the repo root:

```bash
uv run --no-sync --project shared python scripts/sitting/nightly_prepare.py
uv run --no-sync --project shared python scripts/sitting/return_brief.py --output data/return-brief.md
```

The first spends a Fable budget. For a **no-cost re-render**, skip it:
`RETURN_BRIEF_SKIP_PREPARE=1 scripts/return-brief.sh`.

**Reading a night.** Every wrapper line is prefixed `return-brief:`, and the
run ends with one summary line:

```
return-brief: done (prepare=0 brief=0)
```

```bash
journalctl --user -u return-brief.service -n 100
systemctl --user list-timers return-brief.timer
```

- `prepare=1` means the Fable run was skipped (no pool account resolved),
  failed, timed out, found no seat that could take it, or recorded nothing.
  A failed run's log line carries the tail of the CLI's `result` text and
  of its stderr. A run no seat could take logs `no pool account could take
  the run: capped [<seats>], auth-failed [<seats>]; earliest reset <ts>`.
  A run that recorded nothing logs the counts of what the inbox offered and
  could not decode. That is routine, not an incident:
  the page is still written, and items the run did not reach show as
  `awaiting preparation`. The page's header says how fresh the preparation
  is. Two exceptions. A line listing every seat as auth-failed means those
  tokens need operator action, and no reset clears them. A line whose
  earliest reset is `unknown` while seats are listed as capped may be a
  local fault rather than a quota: the shared runner reads a failure that
  cost nothing, took at most one turn and exited within 5s as a cap, so a
  broken sandbox wrapper or a CLI rejecting a flag caps every seat in turn.
  Read the runner's `suspicious zero-cost instant exit` lines above it,
  which quote the CLI's output. A run that finished
  well logs `nightly_prepare: done (... account=<seat>, ... recorded=<n> of
  <m>, undecodable=<u>)`; a high `undecodable` means the agent's entries
  failed validation even though some were recorded.
- `prepare=2` is a configuration error, such as no `claude` on the unit's
  PATH, or no Landlock (`refusing to run unconfined`).
- `brief=` other than 0 means the page was not written. That is the one
  worth acting on.

The wrapper always exits 0, for the reason the whole §12 family shares: a
failing recurring `oneshot` stays in `failed` state and silently ends the job.

**API key.** The unit carries `UnsetEnvironment=ANTHROPIC_API_KEY` under the
policy stated in "Legibility trickle accounts (03:00)" above.
`nightly_prepare.py` runs the CLI through the shared runner, which builds
the child's env as `shared.secret_env.agent_subprocess_env` of its own (no
API keys or other secrets, no endpoint selection, no Python-env selection),
with the current seat's `CLAUDE_CODE_OAUTH_TOKEN` on top.

**First run: arm the timer.** The installer kicks no immediate run, because
an off-cadence run would spend a Fable budget nobody scheduled.

```bash
scripts/install-return-brief-timer.sh
```

**Which projects sections 2–5 list.** Every measured project that is active.
A project is active when its orchestrator unit is running, or when anything
landed or was escalated in the window. The render finds a root's unit from
the unit files in `--units-dir` (default `~/.config/systemd/user`, read
through `scripts/orchestrator_projects.py`) and reads its state with
`systemctl --user show`. A signal the render cannot read keeps the project
listed, so an unreadable store never hides one. A paused project keeps its
rows, each flagged `scheduler paused: <reason>` from its runs.db
`scheduler_state`. One line closing the page, `Inactive projects (not in
sections 2–5): ...`, names every other project with its root and reason.
Section 3, "Landed", counts landings on main per
`shared/src/shared/quality_series/landings.py::landings` (merge commits and
fast-forwards, each train member counted), not orchestrator runs that
finished done. Beside that count it states the unit's state and the window's
new escalations. So the render runs one `git rev-list` per measured root and
one `systemctl --user show` per orchestrator unit naming one. It makes no
network call.

**The preparer trial line.** The header carries one trial line per measured
project, of the form `<project>: 14-day agreement a/b (r%) over n=N prepared
(...); lifetime agreement ...; resolution_turns ... in the window`.
Agreement counts Leo choosing the prepared recommendation, read from the
`x_prepared` and `x_agreed` markers (`skills/escalation-watcher/SKILL.md`,
"Sitting markers"). The 14-day figure covers records resolved in the
trailing 14 days, whatever `--window-days` is
(`scripts/sitting/fleet_state.py::TRIAL_WINDOW_DAYS`). Lifetime covers every
resolved record the project's queues still hold, in the root tier and the
archive. It therefore reaches back only as far as
`escalation/src/escalation/archive.py::prune_archive` keeps archive subdirs.
`resolution_turns` stays on the page window. The trial's exit criterion reads
its agreement from this line (`skills/escalation-watcher/SKILL.md`, "Trial
and kill criteria").

**Adding a project.** The brief measures every project root that holds a
queue the night scanned: each configured root's own queues, plus every queue
the decision registry has recorded. So a project appears once the registry
has seen it. The configured list is what
`_task_db_scan.discover_project_roots` returns. Set
`DASHBOARD_KNOWN_PROJECT_ROOTS` (comma-separated) in the unit's environment
only for a project the registry has never seen and whose root holds no
queue. The header names those roots on its `configured roots holding no
scanned queue` line. The variable replaces the default root rather than
adding to it, so list dark-factory too.

**The apply half is agent work, not timer work.** Leo's answers are applied
by a watcher session, following `skills/escalation-watcher/SKILL.md`,
"Sitting preparer (`prepare-sitting` mode)".

### Weekly duplicate-cluster report (Sun 06:30)

**What it does.** Measures, once a week, how fast duplicate Mem0 clusters
regrow. It files nothing. For each project in
`fused-memory/config/duplicate-audit.yaml`, the report script runs the
detector (`fused-memory/scripts/audit_duplicate_memories.py`) once per
category as a read-only subprocess, with `--no-metrics` and never `--apply`.
It saves each stdout plan, builds one report from them, and diffs that report
against the project's previous one. Because of `--no-metrics`, the e6 metric
series keeps the memory-eval runner's `e6-corpus-health` producer as its only
writer. Runs are long. In the 2026-08-11 T0 runs one project took about 75 to
90 minutes, so `detector_timeout_secs` bounds one category run, not the job.

| File | Role |
|---|---|
| `scripts/fused-memory-duplicate-audit.sh` | Wrapper: service env, then `uv run --no-sync` of the report script |
| `scripts/fused-memory-duplicate-audit.service` | `Type=oneshot` around the wrapper |
| `scripts/fused-memory-duplicate-audit.timer` | `OnCalendar=Sun *-*-* 06:30:00` |
| `scripts/install-duplicate-audit-timer.sh` | Installer |
| `fused-memory/scripts/duplicate_cluster_report.py` | The report: detector runs, cluster inventory, regrowth diff |
| `fused-memory/config/duplicate-audit.yaml` | Projects, categories, `scan_limit`, timeouts, cadence and the recall caveat. `cadence.on_calendar` must equal the timer's `OnCalendar`, and a test pins that |

**Artifacts** live under
`fused-memory/data/duplicate-cluster-reports/<project>/`. That directory is
gitignored, like the rest of `fused-memory/data/`, so it exists only in the
checkout that ran the job:

- `plan-<STAMP>-<category>.json`: the detector's stdout plan for one
  category, verbatim;
- `plan-<STAMP>-<category>.stderr.log`: that category's detector stderr,
  written as the detector runs and kept for a failed category too. `tail -f`
  it to follow a run in progress: the journal gets a category's stderr only
  once that category finishes;
- `report-<STAMP>.json`: the cluster inventory, child rankings, scan
  coverage, the regrowth diff and `failed_categories`;
- `summary-<STAMP>.txt`: the readable digest, which is also printed to the
  journal.

**What the report is for.** It measures regrowth. Re-emissions are
near-verbatim, and the detector catches those. The report is
`authoritative: false`. **Gate filing from it is descoped** by Leo's
2026-11-17 ruling (esc-10244-1), and nothing is waiting to wire it.
Duplicate detection stays with reconciliation Stage 1
(`plans/memory-auto-consolidation-prd.md` D1). The measured numbers and the
ruling (`gate_filing_ruling`) are `recall_caveat` in `duplicate-audit.yaml`,
and every report carries a copy. Read them there.

**Reading the diff.** Each cluster carries a `cluster_key` and a `lineage`
status: `baseline`, `new`, `unchanged`, `grew`, `shrank` or `split`. A key is
inherited by member overlap within one category. Members a cluster gained
are split by `created_at` against the previous run stamp. `re_emitted`
members were written since that run, and that is the regrowth. `preexisting`
members are older: newly detected, or moved in from another cluster. That is
not regrowth. `unknown` members have no `created_at`. A naive `created_at` is
read as UTC. `rate_per_day` is re-emitted members per elapsed day.
`regrowth.previous_overdue` is true when the previous report is more than
twice `cadence.resweep_interval_days` old.

`regrowth.by_category` gives each category its own totals. The headline
totals leave out `regrowth.excluded_categories`, the categories the previous
report did not sweep. Every cluster there would otherwise count as `new`, for
example in the week after that category's detector run failed.

Each entry in the report's `categories` carries `incomparable_reasons`. An
empty list means this run and the previous one compare like with like for
that category. A reason discloses a difference; the diff is still computed.

| Reason | Meaning |
|---|---|
| `previous_missing_category` | The previous report did not sweep this category. Every category of a project's first report has it |
| `coverage_unknown` | One of the two runs recorded no scan coverage. This holds for every category of the first diff against the T0 seed, whose plans predate scan coverage |
| `scan_truncated` | A run hit `scan_limit`, so its counts are floors |
| `scan_limit_changed` | The two runs scanned at different limits |
| `lexical_threshold_changed` / `ann_cutoff_changed` | The detector clustered at a different cutoff |

`observations_and_summaries` held more than 5000 records in both projects at
the 2026-08-11 T0 run, so at `scan_limit: 5000` its cluster counts are floors
and it reports `scan_truncated`. Compare its deltas only between runs at the same limit.

Each `child_rankings` row names its `category`. Its `previous_count` and
`delta` are null unless the previous report counted children in that
category, that is, unless its `categories` entry has `child_counts_known:
true`. A category that failed or was absent last run is excluded, and so is
one swept from a T0 legacy plan. A null means unknown, not zero. A row's
category ties it to that category's `incomparable_reasons`.

**Exit status.**

- 0: every report was written, and every detector run succeeded.
- 1: a partial report or a failed write. A detector run could not start,
  exited non-zero, timed out, printed non-JSON, or its stderr log or plan
  could not be written. The report is still written, and it lists that
  category under `failed_categories` with a stderr tail. Its `error_type` is
  one of `stderr_log_failed`, `spawn_failed`, `timed_out`, `detector_exit`,
  `bad_plan_output` or `plan_write_failed`, and `exception_type` names the OS
  error behind a log, spawn or plan-write failure. Exit 1 also covers a
  report that could not be written. It also covers a previous report that
  cannot be read as a report: that is checked before the project's sweep, so
  that project is skipped with an `ABORT:` line naming the file, and the
  other projects still run.
- 2: bad input or config, such as an invalid `duplicate-audit.yaml`, a
  malformed `--run-stamp`, an unconfigured `--project-id`, or a `--plan`
  file that is missing or not JSON.

Nothing is filed on any status, so the unit state and the journal are the
only signal.

```bash
journalctl --user -u fused-memory-duplicate-audit.service -n 100
systemctl --user list-timers fused-memory-duplicate-audit.timer
```

**One-time T0 seeding.** Seed each project's history with the 2026-08-11
baseline before the first scheduled run, so that first weekly report diffs
against it. `--plan` mode builds a report from saved plans with no store
access. The baseline plans exist only in the main checkout (gitignored):

```bash
B=/home/leo/src/dark-factory/fused-memory/data/memory-evals/duplicate-cluster-baseline-20260811
for p in dark_factory reify; do
  /home/leo/src/dark-factory/scripts/fused-memory-duplicate-audit.sh \
    --project-id "$p" --run-stamp 20260811T120000Z \
    --plan "$B/audit_${p}_procedural_knowledge_20260811.stdout.json" \
    --plan "$B/audit_${p}_preferences_and_norms_20260811.stdout.json" \
    --plan "$B/audit_${p}_observations_and_summaries_20260811.stdout.json"
done
```

Each project then has one `report-20260811T120000Z.json`. The dark_factory
one lists 145 clusters, the count measured on 2026-08-11.

**Install.** The installer starts nothing, so the first run happens on
schedule, after the seed:

```bash
scripts/install-duplicate-audit-timer.sh
```

The ladder row above is a host claim. An agent cannot run the installer (see
"The nightly ladder"), so the job is installed only once
`systemctl --user list-timers --all` lists
`fused-memory-duplicate-audit.timer`.

### Declared-files remap (every 10 minutes, outside the ladder)

This job has no ladder slot. It runs every ten minutes (`OnCalendar=*:0/10`,
`Persistent=true`, `RandomizedDelaySec=60`), so that a task whose declared
file just lost code to another file has its `metadata.files` follow before it
is dispatched (task 12717). The script is
`scripts/remap_declared_files_after_move.py`, which decides with
`scripts/declared_files_remap.py` on what `scripts/moved_symbols.py` reports a
landing moved. Its four files are
`scripts/declared-files-remap.{sh,service,timer}` and
`scripts/install-declared-files-remap-timer.sh`, which kicks no immediate run.
Which citations decide replace, add or unchanged is the authoring contract in
`docs/task-authoring.md` §9, "Declared files follow moved code".

- **What it writes.** It reads main's first-parent landings, oldest first, so
  every route to main is covered: merges, trains and direct commits. For each
  landing that moved top-level definitions out of a `.py` file, or deleted or
  renamed one, it reads the open tasks (every status but `done` and
  `cancelled`) declaring that file. A task whose files would change gets
  `update_task(metadata={'files': [...]}, metadata_mode='merge')` under agent
  id `declared-files-remap`, through the reconciling write path. No text field
  is supplied, so no `amendment_advisory` fires. A running task (`in-progress`,
  or a live claimant) and a lock holder named in
  `data/orchestrator/scheduler_state.json` are skipped, not written.
- **The ledger.** Every outcome is appended to
  `data/orchestrator/declared_files_remap.jsonl` in the main checkout: one
  `remapped` record per changed task (old and new files, and the moves that
  justified them), one `skipped` record per skipped task with its `reason`
  (`running`, `holds_locks`, `write_refused`, `write_failed` or
  `lock_state_unknown`, a refused or failed write also carrying the reply's
  `error` and `error_type`), and one `landing_processed` record per landing
  with its moves. A task whose files would not change gets no record.
- **The cursor.** A follow run starts after the newest follow-mode
  `landing_processed` or `cursor_initialized` record in the ledger. With no
  ledger it starts after the first-parent commit that added the script to
  main, so its first run covers every landing since. A `--range` run never
  moves the cursor.
- **Exit status.** The script exits 0 when every landing was processed. It
  exits 2 when an MCP tool call or a git call failed, or when a task needing a
  write was skipped as `lock_state_unknown` (`scheduler_state.json`
  unreadable) or `write_failed` (`update_task` answered an error that is not a
  deliberate refusal). That landing then stays unprocessed and the next tick
  retries it, so a write that keeps failing narrates `remap=2` every tick
  until its cause is fixed. The wrapper always exits 0, for the reason every
  §12 job shares, and narrates `declared-files-remap: done (remap=<rc>)` in
  the journal.
- **Skips that are not retried.** A task skipped as `running`, `holds_locks`
  or `write_refused` (a deliberate refusal: `LockCharterViolation`, for a task
  whose files already hold a directory entry) is not revisited: its landing
  counts as processed and the cursor moves on. If such a task is later
  requeued still declaring the old file, re-run its landing by hand with
  `--range <landing>~1..<landing>`, taking `<landing>` from its `skipped`
  record.
- **Lock keys can lag.** Once a running orchestrator has scored a task, it
  serves that task's lock keys from memory
  (`orchestrator/src/orchestrator/scheduler.py::Scheduler._get_modules`). A
  remapped task that was already scored keeps its old lock keys until the
  orchestrator restarts. A task not yet scored sees the new files at once. The
  metadata is correct either way.

To look now, writing nothing, run this from the main checkout. It prints each
record a run would write:

```bash
uv run --no-sync --project shared python scripts/remap_declared_files_after_move.py --follow --dry-run
```

`--range BASE..HEAD` in place of `--follow` covers an explicit range, such as
landings from before the timer was armed. For a real run now,
`systemctl --user start declared-files-remap.service`, and read it with
`journalctl --user -u declared-files-remap.service`.

**Installing** needs no human: `scripts/user_timers.py arm` runs the installer
of every unarmed timer in `scripts/expected_user_timers.py`, this one
included, and a deterministic deploy task filed by task 12717 runs it after
this lands. This section does not claim the timer is armed.

### Plan-decision cross-pairing scan (on demand, no timer)

To look for plans whose `design_decisions` entries pair a decision with the
wrong rationale, re-run the read-only scanner rather than quote the dated
figures: `python scripts/scan_plan_decision_pairing.py`. It sees only the
mis-pairings someone noticed and documented in a later correction entry, so
every count it reports, zero included, is a strict lower bound and never
evidence that plans are clean. Unattended, use
`python scripts/scan_plan_decision_pairing.py --fail-on-hit --require-scanned 1`;
plain `--fail-on-hit` exits 0 when the sweep read nothing (exit 3 is the
coverage floor). That gate is red from day one and stays red: on 2026-11-15,
against the default root, it exited 1 on 27 historical mis-pairings in 24
plans, and those cannot be repaired. For a gate that starts green, pass
`--require-scanned 1` without `--fail-on-hit`, or compare the `--json` hit
count against a recorded baseline. The findings, why repair is impossible, and
why no write-time containment exists are in
[docs/plan-decision-cross-pairing.md](docs/plan-decision-cross-pairing.md); see
the CHANGELOG entry for task 3967.

---

## 12a. INV-12 `exceptions-owned-or-ratified`: the exception register and owner sweep

Every allow-list entry and inline suppression that silences a detector carries
a disposition: a live owner (`Debt`) or an operator ruling (`Policy`). The rule
itself is in [docs/legibility/design-invariants.md](docs/legibility/design-invariants.md).
The accepted spellings are `shared.governed_exceptions.INLINE_MARKER_FORMS` and
`DECLARATION_FORMS`. The `x_inv12_*` task keys are described in the Tier-C
paragraph of [docs/task-authoring.md](docs/task-authoring.md). This section
covers only what an operator runs and reads.

### Reading exception_register.py --report

```bash
cd /home/leo/src/dark-factory
uv run --project shared python scripts/exception_register.py --report
# from a task worktree, read the host's stamp, not the worktree's absent one:
uv run --project shared python scripts/exception_register.py --report \
    --sweep-state /home/leo/src/dark-factory/data/exception-owner-sweep/state.json
```

Without `--sweep-state`, a worktree run reads its own absent
`data/exception-owner-sweep/state.json` and prints `last sweep: never run`.

| Block, in report order | Meaning |
|---|---|
| `grandfathered (unowned): N` | Inline suppressions the baseline holds with no disposition. The baseline only shrinks, so this number may only fall, except when a new bare marker re-uses a `baseline slack` key; `--tighten` closes that. |
| `ratification table: …, N rows` | Rows of `docs/legibility/exception-ratifications.yaml`, the only ids a `Policy` may cite. |
| `governed lists: N declarations` | One block per declaration: `list_id` and `path:line`, its `rule`, its `default` disposition with how many keys it `covers`, and each per-key override. |
| `unregistered candidates (report-only)` | Allow-list-shaped symbols that no declaration governs. This is a review docket, not a failure. |
| `inline suppressions: …` | Sites and files, `kinds`, `ownership` (class, debt, policy, unowned), the inline gate's violations, then counts by kind and code and by file. |
| `baseline excess` | Keys the tree holds beyond the baseline. Non-zero is the merge gate's red. |
| `baseline slack` | Keys the baseline holds that the tree no longer uses. `--tighten` removes them. |
| `violations: N` | A `Policy` naming no table row, or a malformed disposition. Each is also printed on stderr. |
| `last sweep: …` | The owner sweep stamp's age with `(ok)` or `(FAILED)`, and `STALE` past 48 h; or `unreadable stamp`; or `never run`. A `FAILED` stamp under 48 h old still exits 0, so read `journalctl` and the sweep's `infra_issue` escalation. |

Exit codes: 0 clean; 1 violations; 2 an instrument failure, or a sweep stamp
that is stale past 48 h or unreadable. A sweep that has never run is not a
failure. `--json` publishes the same register as a document, and is what the
sweep reads.

The report does not check owner liveness. To list dead owners now, run
`uv run --project shared python scripts/exception_owner_sweep.py --dry-run`. It
reads the main checkout's task store from any checkout, but measures the
citations in the checkout it runs from: pass `--root /home/leo/src/dark-factory`
to measure main's. It prints one verdict and planned action per (scope, owner),
and writes, files and escalates nothing.

### The seed cutover, and what a red branch sees

The merge gate is `scripts/tests/test_inline_suppression_ratchet.py`. It
enforces only if `scripts/inline_suppression_baseline.json` exists. Task 5607
seeded that baseline once, on main, with the merge queue halted, and committed
it alone (2026-10-10). `inline_suppressions.py --seed` now refuses, because a
baseline exists. `--tighten` only ever shrinks it.

A branch that adds an undisposed marker goes red at verify. The failure names
`file:line`, the kind and code, the reason and the accepted forms. A marker
that no tool reads gets `delete this marker` instead, and no disposition
answers for it. The fix is a disposition in the same comment, or fixing the
code so the suppression can go. For early feedback, run
`uv run --project shared python scripts/inline_suppressions.py --check PATH...`.
It scans only those paths, and labels its green `partial`. A governed-list
entry with no disposition fails test collection with `UndisposedException`.
Rows of the ratification table are the operator's edit.

### The owner sweep timer (06:00) and its age

The units are `scripts/exception-owner-sweep.{sh,service,timer}`, installed by
`scripts/install-exception-owner-sweep-timer.sh`. The service runs from the
main checkout. It sweeps that checkout's tree against its task store, and
writes the stamp `data/exception-owner-sweep/state.json` there.

Check its age with any of:

```bash
uv run --project shared python scripts/exception_register.py --report   # the `last sweep:` line
systemctl --user list-timers exception-owner-sweep.timer
journalctl --user -u exception-owner-sweep.service
cat /home/leo/src/dark-factory/data/exception-owner-sweep/state.json
```

The stamp holds `last_run`, `ok`, `failure` and the last run's counts. The
wrapper always exits 0, for the reason every §12 job shares. A failed sweep
sends one `infra_issue` escalation, rewrites the stamp with `ok` false, and
leaves `last_run` unadvanced, so the stamp's age keeps growing.

### The residual: a dead timer pages no one

PRD D11 accepts this. If the timer stops firing, only someone who runs
`--report` sees it: the `last sweep:` age grows, and past 48 h the report exits
2. No watchdog and no predicate task watches the stamp.

### What the sweep files

Each finding has a key. A run skips a finding whose key a live task or a
pending escalation carries, or that a live task converted from one of the
key's escalations answers. That is an exact `metadata.escalation_id` match
against every escalation ever filed in the key's `task_id` slot, read
archive-inclusive, so the info-L0 router dismissing a note no longer makes the
next night file it again. The ladder is `scripts/exception_owner_sweep.py::decide`.

- **Dead owner, inline scope:** a task carrying `x_inv12_finding`. Its remedy
  is `scripts/exception_owner_sweep.py::_DEAD_OWNER_REMEDY`: re-own each site
  or fix the suppression, and never cite your own task.
- **Dead owner, named list:** a `design_concern` info escalation whose
  `task_id` is `inv12-finding:dead_owner:<list_id>:<owner>`. The decision is
  the operator's: re-own the declaration, or rule a `Policy` row.
- **Non-zero baseline slack:** a tighten task (run `--tighten`, then commit the
  baseline). It recurs by design.
- **More than `scripts/exception_owner_sweep.py::MAX_OUTPUTS_PER_RUN` outputs
  in one run:** one roll-up escalation. The rest wait for the next run.
- **A dead-owner task no longer open (closed or deferred) whose owner is still
  dead:** an escalation, never a re-file, whose summary names that task and its
  status. A task converted from one of the finding's escalations counts the
  same.
- **A live cited owner:** an `x_inv12_owns` note merged into its metadata.

The dead-owner and roll-up bodies name
`uv run --project shared python scripts/exception_owner_sweep.py --dry-run`,
which lists each cited owner's verdict and planned step now. `--report` lists
no findings.

**Residual.** A conversion the curator combined onto a task whose
`metadata.escalation_id` names none of the key's escalations is invisible to
the sweep. That finding is escalated again each night until a task carrying
one of its escalation ids appears, or the entry is re-owned. A home task that
closes or is deferred while the owner is still dead is escalated once per such
change. That escalation's summary names the home and its status, so the router
converts it into a new task instead of folding it onto the old one under the
store's candidate-key index, and the new task then answers the finding. The
curator's semantic drop is a second fold, and it excludes only cancelled tasks:
a re-raise the curator drops onto the home it names recurs nightly until the
entry is re-owned.

---

## 13. One-off: transcript archive gunzip migration

`scripts/migrate_transcript_archive_gunzip.py` converts the agent-transcript
archive (`data/orchestrator/agent-transcripts/`) from `.jsonl.gz` to one
plain, greppable `.jsonl` corpus. Task 3618, leaf α of
`plans/transcript-preservation-seam-prd.md`.

**This is a HUMAN-OPERATED step.** The task's implementer deliberately did not
run `--apply`: an autonomous agent must not delete thousands of live files
(the norm from task 1500, with precedents 1939/1945). The repo change and the
live migration are separate acts, and the second one is yours.

### The contract

| | |
|---|---|
| Default | **Dry-run.** A bare invocation changes nothing. |
| `--apply` | Opts into mutation. Without it, nothing is written or deleted. |
| `--root` | Archive root (default `data/orchestrator/agent-transcripts`). |
| Exit 0 | Every file migrated (or was already migrated). |
| Exit 1 | **At least one file failed** — act on it. Unlike the `gc_agent_transcripts` sweep, which always exits 0 so a watchdog does not alarm, this is a one-off whose failures need a human. |
| Exit 2 | **At least one conflict needs adjudication** (and nothing failed) — see below. Nothing is damaged; a `.gz` was retained next to a longer plain twin. Exit 1 wins when both are present. |

stdout is a single JSON summary (`scanned` / `migrated` / `skipped` /
`conflicts` / `conflict_paths` / `failed` / `failed_paths`); the LOUD lines go
to stderr, so `... --apply | jq` works while failures stay visible.

Per file it decompresses to a staging sibling (`<name>.jsonl.migrate-tmp`),
**reads the result back**, mirrors the `.gz` mtime, atomically renames it over
`<name>.jsonl`, and only then unlinks the source. A file it cannot corroborate
is never destroyed — it is retained, counted and named. The mtime mirror
matters: `gc_agent_transcripts` derives each task dir's retention age from its
newest descendant mtime, so stamping `now` would silently reset the whole
90-day retention window.

Nothing is ever written over a plain `.jsonl` in place, which is what makes the
re-run in step 5 safe when both forms coexist: if the `.gz` turns out to be
damaged, the existing plain twin is left whole rather than being truncated by
the attempt. A hard kill (SIGKILL, power loss) can strand a `.migrate-tmp`
file; it is inert — no reader's `*.jsonl` glob matches it — and the next
`--apply` rewrites it, so `find data/orchestrator/agent-transcripts -name
'*.migrate-tmp' -delete` is cleanup, never recovery.

It is **idempotent and re-runnable**. A `.gz` whose `.jsonl` twin already
reads back cleanly is skipped and its source dropped, so a run you kill
half-way resumes correctly — and so you can re-sweep later residue (see
below).

### The operator sequence

```bash
cd /home/leo/src/dark-factory

# 1. Baseline.
find data/orchestrator/agent-transcripts -name '*.gz' | wc -l

# 2. Dry-run first — READ-ONLY, and real validation: it decompresses and
#    UTF-8-decodes every source without writing anything.
python3 scripts/migrate_transcript_archive_gunzip.py | jq

#    Gate: `scanned` should equal the baseline count and `failed` MUST be 0.
#    A non-zero `failed` names the offending files in `failed_paths` —
#    investigate those before going further.
#    `conflicts` need NOT be 0 to proceed — the sweep leaves those files
#    untouched — but read `conflict_paths` first and resolve them per below.

# 3. Migrate.
python3 scripts/migrate_transcript_archive_gunzip.py --apply | jq

# 4. Confirm.
find data/orchestrator/agent-transcripts -name '*.gz' | wc -l
#    expect 0 — or exactly `conflicts + failed` from step 3. BOTH counters
#    leave their `.gz` on disk: conflicts are the files deliberately retained
#    for you to resolve, and a failed file retains its source precisely
#    because it could not be corroborated. Account for the residue against
#    that sum, not against `conflicts` alone, or a run that develops new
#    failures during `--apply` reads as an unexplained leftover. Resolve
#    both, then re-run 3 and 4.
```

**Run this only AFTER the fleet has redeployed** past the task-3618 merge
(§8). Until every orchestrator restarts, live units keep writing `.gz`, so a
migration run before then leaves transition-window residue. Re-run step 3
after the redeploy to sweep it — that is exactly what idempotency buys.

### Resolving a conflict

That re-run is also what produces conflicts, so expect them on the second
pass. A session in flight ACROSS the redeploy has BOTH forms on disk: the
pre-redeploy process archived `<sid>.jsonl.gz`, then the post-redeploy
producer hook wrote a plain `<sid>.jsonl` for the same session — resumed, and
therefore **longer**.

A residual `.gz` with a longer plain twin beside it is exactly that shape.
**The plain file is the authoritative copy.** The sweep refuses to gunzip over
it (that would overwrite a live transcript with stale content and roll its
mtime backwards, aging the task dir out early), and refuses to delete the
`.gz` on its own judgement — being longer proves the twin is not a truncated
stub, but never proves it *contains* the archived bytes. That last step is
yours:

```bash
# For each path in conflict_paths — confirm the plain twin really is a superset
# before deleting anything.
(
  set -o pipefail
  gzip -t <sid>.jsonl.gz \
    && n=$(zcat <sid>.jsonl.gz | wc -c) \
    && zcat <sid>.jsonl.gz | diff - <(head -c "$n" <sid>.jsonl) \
    && rm <sid>.jsonl.gz
)
```

**`gzip -t` and `pipefail` are load-bearing, not decoration.** A bare
`zcat ... | diff ... && rm` takes its exit status from `diff`, never from
`zcat`. A *damaged* `.gz` still emits a short prefix before it dies, so `diff`
would compare that prefix against the same-length head of the twin, succeed,
and the `&& rm` would delete the only copy of the unrecoverable tail — exactly
the unverified destruction the sweep refuses to do on its own judgement.
`gzip -t` rejects such a file up front; `pipefail` makes the comparison itself
fail loudly if `zcat` dies mid-stream anyway. A `.gz` that fails `gzip -t` is
not a conflict to resolve — it is a damaged archive copy, and the plain twin
beside it is all you have.

If the two disagree, do NOT delete: that is a genuinely divergent pair, and
the archive copy is the only record of the pre-redeploy content.

Expect roughly a 4x expansion (≈485 MB → ≈1.9 GB at the sampled 3.93x ratio),
a one-off cost against ~2.1 TB free.

### The accepted gap between merge and your run

The reader-side changes in task 3618 land at merge, but this migration runs
later. In that window the legibility toolchain **under-reports** the archive:
`_iter_archive_transcripts` now walks `rglob('*.jsonl')`, so a residual `.gz`
is not enumerated at all — skipped rather than loudly failed.

The gap announces itself rather than relying on you to remember it:

- `inventory._iter_archive_transcripts` counts the residue on every walk and
  emits one greppable WARNING — `rg 'residual \*.jsonl.gz'` over the nightly
  logs — naming the count and this runbook.
- `memory_eval_transcript_corpus`'s coverage JSON carries a `residual_gz`
  field, and its report says in words how many transcripts the run could not
  see. That is separate from `transcripts_found` and from `parse_failures`:
  the residue was never found, and never failed to parse.

Both are counts, not reads — no reader reopens a gzip stream — and both go to
zero on their own once you have run the sweep.

This is a known, accepted cost of not letting an agent delete live data, not
a defect. It closes when you complete the sequence above. Validation for the
migration itself was done at full scale: a dry run over all 4,574 live files
decompressed and decoded every one of them with zero failures.

### Also one-off: the write-journal read-rollup migration and reclaim

Moving `write_journal.db`'s per-read history into `read_op_counts`, then
VACUUMing the space back (task 5405), has its own runbook:
`fused-memory/scripts/README_roll_up_journal_reads.md`.

---

## 14. Transcript preservation & the archival guard

Agent transcripts are the only durable record of what an agent actually did,
and the substrate `--resume` reads. Task 3619 (leaf 2 of
`plans/transcript-preservation-seam-prd.md` §8) changed *when* they are made
durable. This is the operator-facing surface of that change.

### Archival is a precondition of deletion, not a step before it

Every path that deletes a per-task config dir now goes through
`shared.transcript_archive.archive_before_delete`, which archives first and
deletes only what it has made durable. The three sites are
`TaskWorkflow._cleanup_config_dir`, `_recycle_config_dir`, and the
`GitOps.cleanup_worktree` backstop.

Reconciliation runs are covered too (task 3972):
`fused-memory/src/fused_memory/reconciliation/cli_stage_runner.py::gc_run_config_dir`
archives each recon stage transcript to
`data/orchestrator/agent-transcripts/recon-<run_id>/<enc>/<sid>.jsonl` before it
removes `data/reconciliation/recon-config/claude-config-<run_id>/`, unless
`transcript_archive_enabled` is off. To list a day's archived runs, use
`python scripts/legibility/inventory.py --cwd-prefix <root> --date <d> --agent-transcript-root data/orchestrator/agent-transcripts`;
each line's path names its `recon-<run_id>`.

The call is **synchronous** on purpose. It used to be
`await asyncio.to_thread(...)`, which meant a SIGTERM arriving mid-teardown
cancelled the archive and destroyed the transcript anyway — the failure this
task exists to remove. There is nothing left to cancel: same-filesystem
archival is an `os.rename` (O(1) metadata), and the cross-device fallback is a
copy of a file whose median size is 381 KB.

**Consequence for you:** you can no longer lose a transcript by restarting the
orchestrator at the wrong moment. A transcript is either archived or still on
disk.

### A failed archive holds the transcript — and only the transcript

When a transcript cannot be made durable (disk full, permissions, read-only
remount), `archive_before_delete` **holds** that `.jsonl` in place rather than
deleting it. Everything else in the config dir is deleted **unconditionally**:
`.credentials.json`, the `~/.claude` settings symlinks (unlinked, never
followed), `sessions/`, `telemetry/`, and every other non-transcript member.

That scoping is the point. A permanently-failing archive must never convert
into an unbounded hold on a credential-bearing directory. If the purge itself
somehow leaves `.credentials.json` behind, that is reported loudly through the
same archival-failure counter — it is not allowed to be silent.

At the `cleanup_worktree` backstop a held transcript is destroyed moments
later by `git worktree remove --force`. That is deliberate: the guard's
promise is that *it* never deletes an un-archived transcript, and blocking
worktree removal would trade a bounded, counted, escalated transcript loss for
an unbounded hold on a worktree and its lane slot.

### The boot-time sweeper covers the SIGKILL tail

Nothing above runs when the process is SIGKILLed.
`Harness._sweep_orphaned_transcripts` runs at startup, inside crash recovery
(after the pool-storage guard, before any worktree is cleaned up), and
archives whatever transcripts survive in
`<worktree>/.task/claude-config-*/`. It also drains the held
backlog from the previous point — which is what bounds a hold to "until the
next process start".

It **only ever copies**. The worktrees it walks are the ones recovery is about
to adopt; moving a transcript out from under a session that is about to
`--resume` would degrade that resume to a fresh dispatch. Deletion stays with
the teardown sites, which know the session is finished.

The sweep is deadline-bounded (30s). A truncated pass logs a WARNING naming
itself `INCOMPLETE` with the examined/archived counts — if you see it, the
untouched worktrees are simply swept at the next start.

### The archival-storm L1

One failed archive is routine and only increments a counter. A **burst** files
one L1, deduped so a runaway files once, not hundreds of times:

| | |
|---|---|
| Sentinel / role | `__transcript_archival_storm__` / `orchestrator-transcript-archival-storm` |
| Severity | `blocking`, `category=infra_issue`, level 1 |
| Knobs | `transcript_archive.storm_threshold` (default 5), `transcript_archive.storm_window_secs` (default 600.0) |
| Tier | **Green** — both hot-reload via `reload_config`, and are read live on every failure (no restart needed) |

The escalation names the archive root, the failing paths, and the errnos
symbolically (`ENOSPC(28)`, `EACCES(13)`, …) — that distinction *is* the next
action. Check, in order: free space and inode headroom on the archive root;
that the path exists and is writable by this process (a read-only remount
looks exactly like a permissions failure); and that the archive root is on the
expected device. Held transcripts are retried automatically by the next
start's sweeper, so a fixed root self-heals on restart with no manual copy.

### Verifying the fix on your own host

The claim is scoped to the **post-fix cohort** — sessions preserved by a
restart that ran this code. Archive coverage of sessions preserved by a
SIGTERM restart should read 100%, against the 12.5% (2 of 16) measured
2026-08-04 before the guard existed. The historical cohort is not
retroactively recoverable, so do not expect an all-time number to move.

After a graceful restart with sessions in flight, from `project_root`:

```bash
for sc in .worktrees/*/.task/agent_session.json; do
  [ -e "$sc" ] || continue
  sid=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("session_id",""))' "$sc")
  [ -n "$sid" ] || continue
  if compgen -G "data/orchestrator/agent-transcripts/*/*/$sid.jsonl" >/dev/null; then
    echo "OK   $sid"
  else
    echo "MISS $sid  ($sc)"
  fi
done
```

Every preserved session should print `OK`. A `MISS` means that session will
fall back to a fresh dispatch on re-dispatch — check the orchestrator log for
`transcript_archive:` WARNINGs and for an open archival-storm L1.

Note this task makes the archive *exist*; whether a given session actually
resumes from it is task 3578's separate eligibility guard — see the next
subsection.

### Resuming from the archive, and measuring the resumes that are lost

Making the archive *exist* (above) is not the same as a session actually
resuming from it. Task 3578 wires the two together at the dispatch path and
instruments what still gets lost.

**What now happens on a resumed dispatch.** Immediately before arming
`--resume`, `TaskWorkflow._invoke` corroborates the recovered session against
`self._config_dir` — the directory it is about to export as
`CLAUDE_CONFIG_DIR`, which under a pooled warm lane is *not* the boot-time
path the harness eligibility guard checked. If the transcript is not there, it
is rehydrated from the durable archive (`restore_archived_transcript`, which
decompresses a legacy `.jsonl.gz` and publishes atomically). If it still is not
there, the resume is **vetoed**: the task dispatches FRESH with a new session
id rather than arming a `--resume` the CLI would reject before it ever contacts
the API. Both outcomes are journalled — INFO `rehydrated session … from the
durable archive`, WARNING `has no transcript under … — dispatching FRESH`.

**The knob.** `session_resume.restore_from_archive` (default `true`) is the
reversible kill switch for the rehydration *specifically*. **Green tier** — the
whole `session_resume` submodel hot-reloads via `reload_config` ([§6](#6-config-reload-vs-restart)).
Distinct from `session_resume.enabled`
([below](#turning-session-resume-off-the-session_resumeenabled-circuit-breaker)),
which kills the whole feature at the harness guard: turning restoration off alone keeps the veto, its WARNING and
the events below, so you do not go blind on the population while you have it
disabled. Since task 3730 it also withholds the archive from the *eligibility*
predicate ([below](#reachability-outranks-freshness-and-the-age-bound-that-outranks-reachability)),
so pulling it reverts that change in full — an archive-only-reachable session
goes back to falling back rather than being armed for a resume this same switch
has just told the arm site not to rehydrate. The `archive_available` field on
the fallback event is deliberately **not** withheld with it: that field is the
population you would otherwise go blind on, and it is the only thing in
`runs.db` that tells "no archive at all" from "restoration switched off". It deliberately does **not** consult `transcript_archive.enabled` —
with archival off there is simply nothing on disk to find, and gating on the
flag would add a second source of truth that can disagree with the filesystem
(archival on last week still leaves restorable archives today).

**The event.** `session_resume_failed` in `runs.db` records an adopted resume
that still failed to happen — a population that was previously journal-only and
runs.db-invisible, because the CLI exits before contacting the API so no cost,
cap or outcome row ever recorded the loss. `data.stage` splits it:

| `stage` | Meaning | `data` |
|---|---|---|
| `pre_flight` | We corroborated, found nothing (and could not rehydrate), and dispatched fresh. | `{stage, session_id, role, restore}` — `restore` is the rehydration **outcome**: `disabled` \| `miss` \| `fault` \| `published` (see below) |
| `cli` | The resume WAS armed and the CLI rejected it before any model turn; `invoke_with_cap_retry` retried fresh (a retry that can itself fail), so nothing else records the loss. A resumed run that did work and *then* ended non-success (the `ended_awaiting_background` downgrade, a budget kill) is **not** reported here: it is a surviving resume, returned to the caller. | `{stage, session_id, session_ids, role, fallbacks}` — `fallbacks` is the count of fresh retries this one invocation had to make, `session_ids` the ids they dropped (oldest first; `session_id` is the first, i.e. the resume the orchestrator adopted) |

```sql
SELECT json_extract(data, '$.stage') AS stage, COUNT(*)
  FROM events WHERE event_type = 'session_resume_failed'
 GROUP BY stage;
```

The steward emits `cli` rows too, carrying `role = 'steward'`. Those are
live-continuation resumes the `_run_slot` guard never adopted, so filter them
out of any ratio reading with
`AND json_extract(data, '$.role') != 'steward'`. Rows written before task 5579
also include completed-but-downgraded runs: the old branch counted every
resumed non-success, and 0 of 25 such rows measured on dark_factory and reify
were rejections.

`data.restore` on the `pre_flight` rows is what tells you *which* thing is
broken, so split on it before concluding anything:

| `restore` | What it means | What to do |
|---|---|---|
| `miss` | The durable archive holds no entry for that session. | **Archive-coverage problem, not a resume problem** — work the archival subsection above (`transcript_archive:` WARNINGs, archival-storm L1). |
| `fault` | The restore itself raised. Two classes: **archive-root composition** (malformed `transcript_archive.root`, a `None` `project_root`) and **restore-internal I/O** (unreadable archive, ENOSPC part-way, corrupt gzip member, an unwritable destination parent) — the second is the common one. | Grep the log for `session_resume_restore_fault` (dispatch layer: task, role, session) and `transcript_restore_fault` (helper layer: `errno`, `path`). The two fire as a **pair for one fault**, so count one of them, not their sum. It is a config/IO fault, and the dispatch degraded to FRESH rather than failing. |
| `disabled` | `session_resume.restore_from_archive` is off. | Expected while the kill switch is pulled; the veto and these events keep running so you do not go blind. |
| `published` | The restore reported success and the CLI-facing locator still could not see it. | Unreachable by construction — a real occurrence is a bug in the restore/locator pair, not an operations issue. Escalate with the session id. |

```sql
SELECT json_extract(data, '$.restore') AS restore, COUNT(*)
  FROM events WHERE event_type = 'session_resume_failed'
   AND json_extract(data, '$.stage') = 'pre_flight'
 GROUP BY restore;
```

**Do not add it to the per-dispatch ratio denominator.** `session_resume`,
`session_resume_fallback` and `session_resume_capped` are emitted by the
`_run_slot` guard exactly once per **dispatch**; `session_resume_failed` is
emitted by `_invoke`, once per **invocation**, and one dispatch invokes several
roles. Summing them compares populations counted on different units and
silently inflates the attempt count. Read it against `session_resume` alone:
*of the resumes we decided to make, how many did not survive to the agent?*

That reading holds because BOTH stages are subsets of the adopted-resume
population by construction: `pre_flight` fires only where a recovered session
was about to be armed, and a non-steward `cli` row fires only when `_invoke`
actually armed one.
The underlying `AgentResult.resume_fallbacks` counter is *wider* than that — it
also counts a resume `invoke_with_cap_retry` re-armed internally after a cap
hit, which a plain fresh dispatch can reach — so the emit is gated on the
orchestrator's own armed session id. Without that gate the ratio would count
invocations that never resumed anything and could exceed 1.

**Caveat U2 — the fallback rate will not go to zero.** What *removes* the live
transcript from a lane's config dir is still unknown. This work restores from
the archive; it does not stop the removal. So a steady `pre_flight` count is
expected; what matters is *why*, and the `restore` split above answers it
without a filesystem sweep. `restore='miss'` dominating means **archives are
missing** — the transcript was gone and there was nothing to rehydrate from, so
work archive coverage (the `OK`/`MISS` loop above) rather than the resume path.
That advice is sound *because* faults no longer land in `miss`: the restore is
called in strict mode, so a broken restore raises into `fault` instead of
returning the same empty-handed `None` an absent archive does.
`restore='fault'` dominating means the restore path itself is broken and
coverage is a red herring. Note `restore='published'` should never appear at
all: a published restore satisfies the corroboration, so no veto — and no
event — follows it. Its absence is not evidence about archive coverage.

### Reachability outranks freshness, and the age bound that outranks reachability

Task 3730 changed *what makes a recovered session eligible to resume*. Before
it, the harness guard asked "is this sidecar fresh, and is its transcript still
in the live config dir?" — and the live config dir is deleted on every
crash-recovery path: `TaskWorkflow.run` registers the `cleanup_config_dir`
teardown entry from
`orchestrator/src/orchestrator/workflow.py::TaskWorkflow._on_terminal_cleanups`,
which runs on every terminal exit, while `session_preserved` keeps the sidecar.
So the guard was asking a question that the crash it exists to recover from had
already answered "no".

**What it asks now.** A durable archive entry counts as *reachability*: if the
transcript is in the archive, the session is neither `stale` on age nor
uncorroborated, because an archived transcript does not decay with wall-clock.
`session_resume.freshness_window_secs` (24h) therefore applies **only when no
archive exists**. The lookup is done once per dispatch by the guard
(`orchestrator/src/orchestrator/harness.py::Harness._archive_available`) and
feeds both the eligibility decision and the `archive_available` field on the
fallback event, so the two can never disagree about what is on disk. They are
not the same reading: eligibility additionally requires
`session_resume.restore_from_archive` (the knob described in the previous
subsection), because an archive nothing will rehydrate does not make a session
reachable — while the event reports the on-disk answer either way.

**The backstop.** `session_resume.absolute_resume_age_secs` (default
`432000` = 5 days) rejects a sidecar past that age **regardless** of
reachability, reporting the reason `aged_out`. Without it "an archive outranks
freshness" would slide into "an archive means no age limit", and a sidecar that
survived an arbitrarily long outage would resume into a world that had moved
on. The two knobs are not redundant and neither is dead config: freshness is
the tighter, archive-suppressible one; the backstop is looser and
unconditional.

**It is DERIVED, not chosen.** The number answers "past what sidecar age can no
legitimate in-flight task still be running?", and a sidecar's `started_at` is
stamped per *invocation*, so its age at re-dispatch is two terms, both measured
from `runs.db` by
`orchestrator/src/orchestrator/resume_age_bound.py::observed_resume_age_inputs`:

Both terms are sampled over the same trailing 90 days, so neither can ratchet
the bound up off history the fleet has already left behind:

| term | what it is | measured 2026-09-07 |
|---|---|---|
| T1 in-flight | max `task_completed.duration_ms`, legitimate outcomes only (cancellations excluded — their durations reflect operator action) | 8.90 h over n=4,730 |
| T2 downtime | max gap between consecutive `events` rows: the sidecar ages while nothing runs | 56.99 h over n=303,040 gaps |

(The `n` for T1 is the pre-windowing population; scoping it to the same 90 days
narrows the count — 2,993 rows on 2026-09-10 — without moving the maximum, so
the derivation below is unchanged.)

`required = ceil((T1 + T2) × 1.5)` = 355,803 s = 4.12 days; the shipped default
is that rounded up to the next whole day. **T2 is why the bound must exceed the
freshness window** — a physical reason, not a multiplier tuned until it cleared
the constraint: T1 alone (8.90 h) cannot reach 24 h at any honest factor.

`orchestrator/tests/test_resume_age_bound.py` re-derives this against the live
`runs.db` on **every verify run** and goes red if the fleet outgrows the shipped
default (trip point: T1 + T2 above 80 h, roughly a 3.3-day outage). When it
fires it is telling the truth — re-derive the bound, do not raise the constant
to silence it; an anti-inflation clamp in the same file fails a default raised
high enough that no realistic fleet could trip the guard. **Green tier**: the
knob hot-reloads with the rest of the `session_resume` submodel via
`reload_config` ([§6](#6-config-reload-vs-restart)), with no `RELOADABLE_FIELDS`
edit.

**The reason vocabulary** on `session_resume_fallback`. `data.reasons` is a
**sorted list of every** reason the session was rejected, not a first match — so
a `GROUP BY 1` over it is a co-occurrence census, and a session can report two
at once:

| reason | means | actionable? |
|---|---|---|
| `stale` | Old **with no archive to redeem it** (age ≥ `freshness_window_secs` and nothing in the archive), *or* the sidecar could not be dated at all — a missing/unparseable `started_at` is never redeemed by an archive, because an age that cannot be computed cannot be bounded either. | Yes — ask why the archive is missing (work the archival subsection above). |
| `aged_out` | Age ≥ `absolute_resume_age_secs`. The backstop, and the one age check an archive does not suppress. | No — this is the backstop working. Expect a batch of them after a long outage. |
| `no_transcript` | No archive, and the live config dir survives but holds no transcript for this session (or no config dir / session id was ever stashed). | Yes — a genuine corroboration failure. |
| `reseeded` | No archive, and the stashed config dir is *provably* gone (ENOENT/ENOTDIR): warm-lane acquire always re-seeds from base, wiping `<lane>/.task/`. | No — expected. |
| `capped` | `resume_count` ≥ `max_resumes_per_task`. Deliberately **mediation-agnostic**: an archive-mediated resume is throttled by the same counter, because the archive is transport, not a fresh start. | No — by-design throttling. |

None of these feeds the fallback-storm escalation; all five are by-design
(`_BY_DESIGN_SESSION_RESUME_REASONS`), so a week-old batch of sidecars after an
outage cannot page you.

```sql
-- How often is the backstop firing, and with what beside it?
SELECT json_extract(data, '$.reasons') AS reasons,
       json_extract(data, '$.archive_available') AS archived,
       COUNT(*)
  FROM events
 WHERE event_type = 'session_resume_fallback'
   AND json_extract(data, '$.reasons') LIKE '%aged_out%'
 GROUP BY 1, 2 ORDER BY 3 DESC;
```

**Two baselines that are stale in the older task records, corrected here.** The
task 3730 record cites "0 successes against 217 fallbacks" and task 3221;
re-measured against `runs.db` on 2026-09-07 the true lifetime figures are **6**
`session_resume`, **432** `session_resume_fallback` and **6**
`session_resume_failed` (3221 is cancelled). And the archive-ignored rate — the
share of post-3578 fallbacks that carried a recoverable archive the predicate
never consulted, which is the measurement this change acts on — now stands at
**159 of 172 (92%)**, measured 2026-09-07. It has been re-measured three times
at growing sample size and has not moved: 32/34 in the original disposition,
92/101 (91%) on 2026-09-04, 159/172 (92%) today. A finding that stable is not
sampling noise. Expect the
fallback count to fall and `session_resume` to rise as the fleet redeploys onto
it; a `session_resume` that does **not** rise means the archive-mediated path is
not firing. Check `session_resume.restore_from_archive` first — with it off the
path is *meant* not to fire — then the query above (with `archive_available`
true beside a non-`aged_out` reason).

### Turning session resume off: the `session_resume.enabled` circuit-breaker

**The knob.** `session_resume.enabled` (default `true`) is the off switch for
the whole feature. With `false`, the `_run_slot` guard
(`orchestrator/src/orchestrator/harness.py::Harness._run_slot`) never injects `--resume`,
so every recovered session dispatches FRESH. It emits no `session_resume*`
event, feeds no fallback-storm streak and does no archive lookup. Its single
definition is the field description in
`orchestrator/src/orchestrator/config.py::SessionResumeConfig`. **Green tier**: it
hot-reloads with the rest of the `session_resume` submodel via `reload_config`
([§6](#6-config-reload-vs-restart)). Confirm with
`orchestrator describe-config-key session_resume.enabled`.

**When to pull it.** Pull it for a suspected regression in the resume path
itself, such as resumed sessions misbehaving, or a resume-failure storm you need
to stop while you investigate. When only rehydration is suspect, prefer the
narrower `restore_from_archive` ([above](#resuming-from-the-archive-and-measuring-the-resumes-that-are-lost)):
pulling `enabled` blinds you to the whole population.

**What it is NOT for: a deploy that changes agent prompts.** A resumed session
receives the CURRENT role prompt, because
`shared/src/shared/cli_invoke.py::build_claude_argv` re-passes
`--system-prompt-file` on every resume (task 3983). The old rationale, that a
resumed session runs under the pre-restart prompt, was false. The fused-memory
`reconciliation.resume_after_restart` knob this switch was modelled on no longer
exists: task 5514 deleted it together with recon adopt-and-resume.

---

## See also

- [README.md](README.md) — what Dark Factory is, quick start
- [SETUP.md](SETUP.md) — installing the factory and onboarding a project
- [ARCHITECTURE.md](ARCHITECTURE.md) — system design and component boundaries
- [docs/task-authoring.md](docs/task-authoring.md) — task-metadata authoring
  reference (deterministic task kinds, milestones, delivered-checks,
  model pins, metadata vocabulary)
- `plans/config-hot-reload-prd.md` — full config hot-reload allowlist
- `plans/orchestrator-fleet-redeploy-throughput-prd.md` — fleet redeploy
  design rationale
- `docs/legibility/design-invariants.md` — the invariants gating PRD
  decomposition and review
