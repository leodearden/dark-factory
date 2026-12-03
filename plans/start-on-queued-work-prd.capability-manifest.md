# Capability manifest: start a task on top of finished work that is waiting to merge

**PRD:** `plans/start-on-queued-work-prd.md` · **Sidecar:** `plans/start-on-queued-work-prd.capability-manifest.yaml`
**Code anchors** verified against main `05ed7b757d` (2026-12-03). Cited by symbol.

This file is rendered from the sidecar; the two carry the same bindings. Every `grep:` pointer was resolved
against main (the path exists; the dotted name was found by an AST walk of the file at main). Every mechanical
`delivered_check` was run with `git grep -E` at main and fails there as written (absent for `present`, present
for `absent`), and `shared.delivered_check_polarity.lint_delivered_checks` reported no blocking finding.

Legend: `producer:Tn upstream` names a task of this plan in the dependency closure; `producer:task-N` an existing
task. `built here` is delivered by the task itself and carries a `delivered_check`, mechanical where the plan or
this decompose fixes a name, manual otherwise.

**The check patterns are names the tasks must use.** The plan says its names are proposals, so each task's
description lists the patterns below as required names. Two names are fixed here, not in the plan: the merge
request's field `submitted_by_settle` (T6, read by T8) and the report script `scripts/start_wait_report.py` (T9).
Checks for harness- and workflow-level behaviour are scoped to `orchestrator/src/orchestrator/` and match use
sites (`EventType.<member>`, `.<config key>`), because the new logic lives in modules of its own whose names are
the architect's.

Signal leaves: Gate1 and Gate2 (Gate2 carries the end-to-end proof if Gate1 closed without a completed case).

---

## T1: Remove what has no caller

*Intermediate; unlocks T2 (scheduler.py, config.py). No prerequisites. Leaves lock_table.py, dependency_verdict.py and branch_stack.py to T2 and T3.*

- `borrowed-slot-code` → `grep:orchestrator/src/orchestrator/slot_lease.py::SlotLease.lend` `grep:orchestrator/src/orchestrator/harness.py::Harness._launch_borrowing_slot` the borrowed slot and its never-called launch, removed here (choice 2: ordinary slot). **PASS**.
- `task-picture-code` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler.build_task_picture` `grep:orchestrator/src/orchestrator/task_picture.py::TaskPicture` the picture with no caller, removed here; the read and write split of the pass stays. **PASS**.
- `selection-code` → `grep:orchestrator/src/orchestrator/early_start_selection.py` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._select_and_claim_early_start` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler.acquire_as_successor` the selection and its successor acquire, removed here. **PASS**.
- `early-start-config-group` → `grep:orchestrator/src/orchestrator/config.py::EarlyStartConfig` `grep:orchestrator/src/orchestrator/config.py::RELOADABLE_FIELDS` the group stays; four keys that served only the removed code go. **PASS**.
- `successor-acquire-removed` → built here; no production reference to the successor acquire. **PASS**.
  - delivered_check: grep absent, pattern `acquire_as_successor`, paths `orchestrator/src/orchestrator/scheduler.py`
- `borrowed-slot-removed` → built here; the borrowing launch and the lending error are gone. **PASS**.
  - delivered_check: grep absent, pattern `_launch_borrowing_slot`, paths `orchestrator/src/orchestrator/harness.py`
- `lending-removed` → built here; slot_lease.py keeps the ordinary lease and its release signal, not the lending. **PASS**.
  - delivered_check: grep absent, pattern `SlotLendingError`, paths `orchestrator/src/orchestrator/slot_lease.py`
- `task-picture-removed` → built here; the picture builder is gone from the scheduler. **PASS**.
  - delivered_check: grep absent, pattern `def build_task_picture`, paths `orchestrator/src/orchestrator/scheduler.py`
- `dead-config-keys-removed` → built here; pass_interval_secs, picture_max_age_secs, stop_streak_pause and stop_hard_cancel_secs leave EarlyStartConfig. **PASS**.
  - delivered_check: grep absent, pattern `stop_streak_pause|stop_hard_cancel_secs|pass_interval_secs|picture_max_age_secs`, paths `orchestrator/src/orchestrator/config.py`
- `ordinary-pass-unchanged` → built here; the ordinary pass decides as before on a recorded pass. **PASS**.
  - delivered_check: manual. A behavioural equality; the existing scheduler tests prove it.

---

## T2: The attempt register and the writers-only count

*Intermediate; unlocks T4. After T1 (scheduler.py).*

- `lock-table-relation-and-counter` → `grep:orchestrator/src/orchestrator/lock_table.py::SuccessorRelation` `grep:orchestrator/src/orchestrator/lock_table.py::ModuleLockTable._check_declarable` `grep:orchestrator/src/orchestrator/lock_table.py::ModuleLockTable._holders_counted_against` `grep:orchestrator/src/orchestrator/lock_table.py::ModuleLockTable._iter_blocking_park_owners` `grep:orchestrator/src/orchestrator/lock_table.py::ModuleLockTable.blockers` the one-to-one relation and the counter the edges and the count helper replace, and the readers that must use the helper. **PASS**.
- `merge-request-registry` → `grep:orchestrator/src/orchestrator/merge_lane/types.py::InFlightMergeRegistry` the live-request registry whose entries make an attempt sealed (section 5.2). **PASS**.
- `scheduler-readers` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler.restore_hold` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler.release` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler.get_state_snapshot` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._emit_lock_event` `grep:shared/src/shared/scheduler_state.py::SchedulerStateSnapshot` wired: the restore, release, snapshot and lock event that change with the count rule. **PASS**.
- `dependency-answer` → `grep:orchestrator/src/orchestrator/dependency_verdict.py::deps_verdict` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._deps_satisfied` the answer widened from one waiting predecessor to every unfinished dependency sealed. **PASS**.
- `attempt-register` → built here; a module of its own answering the state of every attempt (section 5.2, contract). **PASS**.
  - delivered_check: grep present, pattern `resubmitted_since`, paths `orchestrator/src/orchestrator/`
- `edges-replace-the-relation` → built here; edges (attempt, built-on attempt, kind) replace the one-to-one relation. **PASS**.
  - delivered_check: grep absent, pattern `SuccessorRelation`, paths `orchestrator/src/orchestrator/lock_table.py`
- `count-helper-knows-sealed` → built here; the one count helper of section 5.1, given the attempt state. **PASS**.
  - delivered_check: grep present, pattern `[Ss]ealed|SEALED`, paths `orchestrator/src/orchestrator/lock_table.py`
- `built-on-in-snapshot-and-lock-event` → built here; the state snapshot and lock_acquired carry built_on. **PASS**.
  - delivered_check: grep present, pattern `built_on`, paths `orchestrator/src/orchestrator/scheduler.py`
- `switch-off-is-today` → built here; with the switch off the helper reduces to today's count (invariant 12). **PASS**.
  - delivered_check: manual. Behavioural (row 38); no name marks it.

---

## T3: A base of several tips, and the ledger's edges

*Intermediate; unlocks T5. No prerequisites; touches files nothing else in this plan touches.*

- `ledger-and-trial` → `grep:orchestrator/src/orchestrator/branch_stack.py::StackBaseLedger` `grep:orchestrator/src/orchestrator/branch_stack.py::restack_trial` `grep:orchestrator/src/orchestrator/ref_ledger.py` the branch-to-base ledger and the object-store trial whose merge-tree use the base builder follows. **PASS**.
- `base-builder` → built here; build_base(main, tips) returns a commit or a refusal naming the tips, object store only. **PASS**.
  - delivered_check: grep present, pattern `build_base`, paths `orchestrator/src/orchestrator/`
- `edges-keyed-by-base` → built here; a base's edges (task, tip, kind) written once by the builder, read by base commit, pruned when no branch records the base. **PASS**.
  - delivered_check: manual. The ref namespace is the architect's; the T3 signal (read back by commit, pruned) proves it.

---

## T4: The claim

*Intermediate; unlocks T5. After T2 (scheduler.py).*

- `claim-path` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._phase_select_pins` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._phase_select_scored` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._confirm_claim` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._passes_dispatch_gates` wired: both phases claim through Scheduler._claim, and the re-check after the claim runs the dispatch gates. **PASS**.
- `claim` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._claim` the one uninterrupted claim step this task extends. **PASS**.
- `delivered-checks-at-a-ref` → `grep:orchestrator/src/orchestrator/delivered_checks.py::run_delivered_check` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._compute_delivered_check_cache` wired: a check evaluated at a given ref. **PASS**.
- `widening` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler.handle_blast_radius_expansion` `grep:orchestrator/src/orchestrator/workflow.py::TaskWorkflow._reconcile_scope_locks` wired: the plan-step widening that requeues on a refused key. **PASS**.
- `register-and-count` → producer:T2 upstream: the attempt register, the edges and the count helper. **PASS**.
- `storm-escape` → built here; requeue_streak_alert requeues in a row offer only ordinary starts, with one escalation (section 5.4). **PASS**.
  - delivered_check: grep present, pattern `\.requeue_streak_alert`, paths `orchestrator/src/orchestrator/`
- `refusals-with-reasons` → built here; each refusal of rows 9 to 12, 25, 33, 40, 43 records its reason. **PASS**.
  - delivered_check: manual. Reason names are the architect's; the rows prove them.

---

## T5: The launch

*Intermediate; unlocks T6. After T3 and T4.*

- `stacked-worktree-input` → `grep:orchestrator/src/orchestrator/git_ops.py::GitOps.create_worktree` `grep:orchestrator/src/orchestrator/branch_stack.py::StackTarget` existing: create_worktree takes any commit as stack input and records the base; git_ops.py is not edited. **PASS**.
- `slot-launch` → `grep:orchestrator/src/orchestrator/harness.py::Harness.run` `grep:orchestrator/src/orchestrator/harness.py::Harness._launch_slot` `grep:orchestrator/src/orchestrator/harness.py::Harness._run_slot` wired: the slot is held before the pass, then the task is launched. **PASS**.
- `event-vocabulary` → `grep:orchestrator/src/orchestrator/event_store.py::EventType` new members join this enum. **PASS**.
- `base-and-claim` → producer:T3 producer:T4 upstream: the base builder with its edges, and the claim. **PASS**.
- `dispatched-emitted` → built here; early_start_dispatched with the edges, the base and main's tip. **PASS**.
  - delivered_check: grep present, pattern `EventType\.early_start_dispatched`, paths `orchestrator/src/orchestrator/`
- `base-refused-emitted` → built here; early_start_base_refused with the reason and the tips. **PASS**.
  - delivered_check: grep present, pattern `EventType\.early_start_base_refused`, paths `orchestrator/src/orchestrator/`
- `paused-emitted` → built here; early_start_paused and one escalation after refusal_streak_pause faulted starts. **PASS**.
  - delivered_check: grep present, pattern `EventType\.early_start_paused`, paths `orchestrator/src/orchestrator/`
- `refusal-streak-read` → built here; the streak compared with early_start.refusal_streak_pause. **PASS**.
  - delivered_check: grep present, pattern `\.refusal_streak_pause`, paths `orchestrator/src/orchestrator/`
- `abandon-path` → built here; pending written before the keys are released, no retry counted, content refusals remembered. **PASS**.
  - delivered_check: manual. Behavioural (rows 13, 14, 41).

---

## T6: The settle

*Intermediate; unlocks T7 and T8. After T5 and task 10474.*

- `merge-phase-order` → `grep:orchestrator/src/orchestrator/workflow.py::TaskWorkflow._run_merge_phase` `grep:orchestrator/src/orchestrator/workflow.py::TaskWorkflow._stamp_first_merge_enqueue` `grep:orchestrator/src/orchestrator/workflow.py::TaskWorkflow._handle_merge_gate_escalations` `grep:orchestrator/src/orchestrator/workflow.py::TaskWorkflow._rebase_before_enqueue` `grep:orchestrator/src/orchestrator/workflow.py::TaskWorkflow._resolve_and_resubmit` wired: the merge phase the settle enters at its top and after its gating escalations. **PASS**.
- `merge-conflict-agent` → `grep:orchestrator/src/orchestrator/agents/briefing.py::BriefingAssembler.build_merger_prompt` the merge-conflict agent's brief the paused replay gets a case of. **PASS**.
- `queue-backstop` → `grep:orchestrator/src/orchestrator/merge_lane/worker.py::_unstack_before_merge` `grep:orchestrator/src/orchestrator/branch_stack.py::STACKED_ON_UNLANDED_BASE_REASON_PREFIX` the queue's un-stack whose blocked answer is routed to the settle's replay. **PASS**.
- `landed-question-and-pausing-replay` → producer:task-10474 upstream: the landed question asked per tip and the replay that pauses at a conflict. **PASS**.
- `launch-and-register` → producer:T5 producer:T2 upstream: edges in the ledger, the register driven from the merge-request registry. **PASS**.
- `settled-emitted` → built here; early_start_settled with the outcome per edge, restacks, waited_secs, conflict_resolved, verify_rerun. **PASS**.
  - delivered_check: grep present, pattern `EventType\.early_start_settled`, paths `orchestrator/src/orchestrator/`
- `waiting-emitted` → built here; early_start_waiting names the attempts waited on. **PASS**.
  - delivered_check: grep present, pattern `EventType\.early_start_waiting`, paths `orchestrator/src/orchestrator/`
- `returned-emitted` → built here; early_start_returned when a dependency the task was built on drops out. **PASS**.
  - delivered_check: grep present, pattern `EventType\.early_start_returned`, paths `orchestrator/src/orchestrator/`
- `merge-entry-alert` → built here; one escalation after early_start.merge_entry_alert_secs, open while the wait lasts. **PASS**.
  - delivered_check: grep present, pattern `\.merge_entry_alert_secs`, paths `orchestrator/src/orchestrator/`
- `unknown-streak-alert` → built here; one escalation after early_start.unknown_streak_alert unknown answers in a row. **PASS**.
  - delivered_check: grep present, pattern `\.unknown_streak_alert`, paths `orchestrator/src/orchestrator/`
- `settle-field-on-request` → built here; the merge request says a settle submitted it (required name submitted_by_settle). **PASS**.
  - delivered_check: grep present, pattern `submitted_by_settle`, paths `orchestrator/src/orchestrator/merge_lane/types.py`
- `way-back-to-debug-loop` → built here; a red verify at the settle goes back to the verify-and-debug loop (section 5.6 step 5). **PASS**.
  - delivered_check: manual. Behavioural (row 28).

---

## T7: A later start, and restart

*Intermediate; unlocks T9. After T6.*

- `recut` → `grep:orchestrator/src/orchestrator/recut_ruling.py::issue_ruling` the re-cut the automatic issuer goes through. **PASS**.
- `recovered-holds` → `grep:orchestrator/src/orchestrator/recovered_merge_holds.py::RecoveredMergeHolds.restore` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler.restore_hold` wired: the restore of a recovered request's hold. **PASS**.
- `settle-and-ledger-edges` → producer:T6 producer:T3 upstream. **PASS**.
- `recut-clears-place` → built here; a re-cut clears the stored first-enqueue time (row 47). **PASS**.
  - delivered_check: grep present, pattern `first_merge_enqueue|first_enqueue`, paths `orchestrator/src/orchestrator/recut_ruling.py`
- `automatic-issuer-named` → built here; recut_ruling.py names the automatic issuer (a dependency the task was built on will never land). **PASS**.
  - delivered_check: grep present, pattern `early.start|queued.work|[Bb]uilt.on`, paths `orchestrator/src/orchestrator/recut_ruling.py`
- `recovered-hold-is-an-attempt` → built here; each restored hold of a recovered request is a sealed attempt. **PASS**.
  - delivered_check: grep present, pattern `attempt`, paths `orchestrator/src/orchestrator/recovered_merge_holds.py`
- `restart-dispositions-declared` → built here; the dispositions of section 5.8 declared as INV-15 requires. **PASS**.
  - delivered_check: manual. The declaration's form follows task 11063's register; rows 34 and 35 prove the restored state.

---

## T8: A settled request joins the merge queue at its age

*Intermediate; unlocks T10. After T6 and tasks 11049, 11051, 11052, 11053 and 9935 (same merge-lane files).*

- `buffer-insertion` → `grep:orchestrator/src/orchestrator/merge_lane/intake_buffers.py::MergeIntake.buffer_owned_request` `grep:orchestrator/src/orchestrator/merge_lane/intake_buffers.py::MergeIntake._rebucket_relaned_requests` `grep:orchestrator/src/orchestrator/merge_lane/intake_buffers.py::MergeIntake.pop_next_pickable` the arrival that joins at the back today and the aged insertion the relane path already does. **PASS**.
- `settle-field` → producer:T6 upstream: submitted_by_settle on the merge request. **PASS**.
- `aged-insertion` → built here; a request with submitted_by_settle joins its buffer at its first-enqueue time. **PASS**.
  - delivered_check: grep present, pattern `submitted_by_settle`, paths `orchestrator/src/orchestrator/merge_lane/intake_buffers.py`
- `others-at-the-back` → built here; every other arrival joins at the back (row 46). **PASS**.
  - delivered_check: manual. Behavioural (row 46).

---

## T9: Operator views and the wait report

*Intermediate; unlocks T10. After T7.*

- `runtime-state` → `grep:orchestrator/src/orchestrator/harness.py::Harness.task_runtime_snapshot` `grep:orchestrator/src/orchestrator/task_runtime.py::TaskRuntimeState` `grep:shared/src/shared/task_runtime_state.py::TaskRuntimeEntry` wired: the runtime state the escalation server serves. **PASS**.
- `operations-doc` → `grep:OPERATIONS.md` a section on starts on queued work. **PASS**.
- `events-to-report` → producer:T5 producer:T6 upstream: the early_start_* events. **PASS**.
- `runtime-names-edges` → built here; the runtime entry of a task built on other work names its edges. **PASS**.
  - delivered_check: grep present, pattern `built_on`, paths `orchestrator/src/orchestrator/task_runtime.py`, `shared/src/shared/task_runtime_state.py`
- `operations-section` → built here; OPERATIONS.md explains starts on queued work, sealed holders and the wait at merge entry. **PASS**.
  - delivered_check: grep present, pattern `[Qq]ueued work`, paths `OPERATIONS.md`
- `wait-report-script` → built here; scripts/start_wait_report.py reports wait from ready to first start by priority and declared-file count. **PASS**.
  - delivered_check: grep present, pattern `priority`, paths `scripts/start_wait_report.py`

---

## T10: The default turned on

*Intermediate; unlocks T11 and Gate3. After T9 and T8.*

- `switch-home` → `grep:orchestrator/src/orchestrator/config.py::EarlyStartConfig` the one home of early_start.enabled. **PASS**.
- `enabled-by-default` → built here; early_start.enabled defaults to on; row 1 passes with no config override. **PASS**.
  - delivered_check: manual. A default value; a grep for its literal text is too brittle to gate the deployment on.

---

## T11: Deploy

*Intermediate; unlocks Gate1 and Gate2. Deterministic; after T10.*

- `fleet-restart` → `grep:scripts/restart-all-orchestrators.sh` the fleet restart the deterministic runner runs. **PASS**.
- `fleet-runs-the-code` → built here; every orchestrator unit reports a start time after T10's landing. **PASS**.
  - delivered_check: manual. A runtime fact checked by the runner's target unit, not a tree change.

---

## Gate1: Gate: the first real cases

*Signal leaf. Pure gate, delayed two days after T11.*

- `events-to-read` → `grep:orchestrator/src/orchestrator/event_store.py::EventType` producer:T2 producer:T5 producer:T6 upstream: lock_acquired with built_on, early_start_dispatched, early_start_waiting, early_start_settled, and the existing merge_queued and merge_finalized. **PASS**.
- `end-to-end-sequence` → built here; the ordered sequence of section 9, gate 1, read from the event store for one real task. **PASS**.
  - delivered_check: manual. A reading of production events; nothing in the tree changes.

---

## Gate2: Gate: fourteen days

*Signal leaf. Pure gate, delayed fourteen days after T11; carries gate 1's proof if gate 1 could not.*

- `report-and-events` → producer:T5 producer:T6 producer:T9 upstream: the events and the wait report. **PASS**.
- `fourteen-day-report` → built here; the figures of section 9, gate 2, and Leo's ruling on keep or switch off, the valve and gate 3's priority. **PASS**.
  - delivered_check: manual. A report for the operator.

---

## Gate3: Gate: author same-batch landing

*Decision gate; fires when tasks 11049 to 11057 are done and T10 has landed.*

- `batch-code-and-place` → producer:T10 upstream; the merge-queue batching tasks 11049 to 11057 of plans/merge-pool-batches-prd.md as built. **PASS**.
- `same-batch-prd` → built here; a /prd session on letting a task built on queued work join the batch of that work. **PASS**.
  - delivered_check: manual. A design session; its output is a committed plan.
