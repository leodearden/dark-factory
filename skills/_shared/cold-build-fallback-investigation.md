# Cold-Build Fallback Investigation — Canonical Procedure

This document is the single statement of how a `cold_build_fallback` escalation is handled.
Three places point here:

- the record's own `suggested_action` (`orchestrator/src/orchestrator/cold_fallback.py::COLD_FALLBACK_RULING`)
- [`skills/escalation-watcher-auto/SKILL.md`](../escalation-watcher-auto/SKILL.md) — the L1 rotation, which investigates
- [`skills/escalation-watcher/SKILL.md`](../escalation-watcher/SKILL.md) — the L2 skill, for a record the L1 promoted

---

## The ruling

Leo, 2026-11-23 (task 11488): builds should not run on cold lanes, so drive the fallbacks to zero.
A verify that wanted a warm lane and did not get one still BUILDS COLD, so the verdict is never
blocked. It also ESCALATES, and the escalation is investigated until the cause is root-caused and
either linked to the task that owns it, filed as a fix task, or filed as a design-discussion gate.

## Reading the record

- **Class.** `category` is `cold_build_fallback`, `agent_role` is `orchestrator-cold-fallback`,
  `level` is 1 and `severity` is `blocking`.
- **Key.** `task_id` is the sentinel `__cold_build_fallback__<site>__<reason>`. The queue is per
  project, so there is at most one pending record per (project, site, reason).
- **Vocabulary.** `<site>` is a `ColdFallbackSite` and `<reason>` a `ShortfallReason`, both in
  `orchestrator/src/orchestrator/cold_fallback.py`. That module's docstring is the one statement of
  which cold builds are fallbacks (reported) and which are deliberate (never reported), cited by
  symbol path. Start there to find the code that fell back.
- **Repeats.** A later occurrence of the same key refreshes the pending record: `dedupe_count`
  counts the repeats, and `detail` is re-rendered with the occurrence lines. Each line names the
  time, host, commit and wanted lane, then the cause. A `task_verify_lane` occurrence names the
  REMOTE verify host that ran the build, not the dispatcher.
- **Pool census.** A `spec_lane` occurrence carries `census[size=… n_free=…]`, the spec pool's
  occupancy just before it went cold (`orchestrator/src/orchestrator/warm_lane_pool.py::WarmLanePoolCensus`).
  `n_free=0` means every lane was held. This site cannot tell a dispatched holder from a stuck
  one, so held lanes count as `n_unknown_dispatch`: a steady `n_free=0` with little merge traffic
  points at a leak.
- **The full series.** The record's occurrence lines cover only this record, as one
  orchestrator process saw them: the window restarts with the process and whenever a new record
  is filed. Every occurrence is one `cold_build_fallback` event in
  `<project_root>/data/orchestrator/runs.db`; OPERATIONS.md §"5c. Cold-build fallbacks" has the
  per-site-per-day count. That query is a `sqlite3` read, which only an operator can run: the
  L1 rotation holds no `sqlite3` grant.

## Investigating

Use the L1 rotation's read-only toolset
([Read-only investigation toolset](../escalation-watcher-auto/SKILL.md#read-only-investigation-toolset)):

1. `mcp__escalation__get_task_escalation_history(task_id=<the sentinel>)` — prior records of this
   key and how each was closed. A prior close names the task it cited.
2. `mcp__fused-memory__search_tasks` with cause words from the detail (e.g. "spec lane leak",
   "warm base absent"), then `mcp__fused-memory__get_task` on each candidate — is an open task
   already on this cause? Task 11485, which owned the `_spec-` pool leak, is the shape to look
   for.
3. Is this a burst, one host, one commit, or a steady rate? The rotation reads it from the
   record's occurrence lines and `dedupe_count`, and from the earlier records step 1 listed. The
   full series is the `cold_build_fallback` events, read with the OPERATIONS.md
   §"5c. Cold-build fallbacks" query (an operator runs it; the rotation has no `sqlite3` grant).
4. Read the code at the site the module docstring names for this `<site>`, and the cause text in
   the occurrence lines.
5. For `task_verify_lane`, the lane state lives on the named host:
   `orchestrator verify-lanes status --config <that host's yaml>` (an operator runs it; the
   rotation has no host access), and `orchestrator verify-lanes reset` clears a broken lane.

## Dispositions

Each ends terminal, per the L1 skill's
[Terminal dispositions — never park](../escalation-watcher-auto/SKILL.md#terminal-dispositions--never-park):

- **(a) The cause has an owning open task.** `resolve_issue(action="close_only",
  resolution_class="actionable")`, citing the task id and the evidence that it owns this cause.
- **(b) Unowned and clear-cut.** File a fix task through the L1 skill's
  [Convert to tracked work](../escalation-watcher-auto/SKILL.md#convert-to-tracked-work-file-and-resolve)
  (`submit_task`, then `resolve_ticket`), then close citing it with `resolution_class="converted"`.
  The description names the sentinel, site, reason, the occurrence lines verbatim and the code
  path.
- **(c) Complex or ambiguous.** File a design-discussion gate: `submit_task` with
  `metadata.execution_class="decision"`, which is converted at submit into a born-at-L2 human gate
  (`docs/task-authoring.md` §"`execution_class` routes to a HUMAN — it is not \"non-code work\"").
  Close citing the gate task with `resolution_class="converted"`.
- **(d) None of these is possible.** `promote_to_l2` with
  `root_cause="cold-build-fallback:<site>:<reason>"`, the record's detail as evidence, and options
  "A: name the owning task", "B: file a fix task", "C: file a design gate".

## Recurrence after a close

A close does not silence the key: the next occurrence files a new record by design, because the
goal is zero fallbacks. Re-check the task the prior disposition cited
(`get_task_escalation_history` names it). While that task is still open, close the new record
citing it again under (a). If it is done and the fallback still happens, its fix did not hold:
treat the record as new.
