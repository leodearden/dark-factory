# Capability manifest: start a dependent early on its predecessor's branch

**PRD:** `plans/early-start-on-predecessor-branch-prd.md` · **Sidecar:** `plans/early-start-on-predecessor-branch-prd.capability-manifest.yaml`
**Code anchors** verified against main `783d0ba683` (2026-11-16). Cited by symbol.

This file is rendered from the sidecar; the two carry the same bindings. Every `grep:` pointer was resolved
against main (the path exists; the dotted name was found by an AST walk of the file at main). Every mechanical
`delivered_check` was run with `git grep -E` at main and found absent, and
`shared.delivered_check_polarity.lint_delivered_checks` reported no finding.

Legend: `producer:Tn upstream` names a task of this plan in the dependency closure. `built here` is delivered by
the task itself and carries a `delivered_check`, mechanical where the plan fixes a name, manual otherwise.

**The check patterns are names the tasks must use.** The plan says its names are proposals, so each task's
description lists the patterns below as required names; a task that picked other names would leave its
dependents waiting. Checks for harness- and workflow-level behaviour are scoped to the source package
`orchestrator/src/orchestrator/` and match only use sites (`EventType.<member>`, `.<config key>`), because the
plan does not fix whether that code stays in `harness.py` or moves to a new module.

**Trimmed 2026-12-03** at the decompose of `plans/start-on-queued-work-prd.md`, which replaces this plan's unbuilt
half. Sections T5b, T6a, T6b, T6c, T7, T8 and T9 (tasks 10478 to 10484) were removed with their cancelled tasks, and
the sidecar no longer names signal leaves; the signal now lives in that plan (Gate1, Gate2). Checks that plan's T1
(remove what has no caller) or T2 (the writers-only count) would make false were re-pointed: T1's `[Ss]uccessor`,
`successor_of` and dependency-answer patterns widened, its config-group pattern moved from `stop_streak_pause` to
`class EarlyStartConfig`; T3's `[Ll]ender`, T4's `[Pp]icture` and T5a's two refusal names became manual. The
remaining entries are the record of what was built.

---

## T1: The successor relation in the lock table and the early-start dependency answer

*Intermediate; unlocks T4 and T5a (shared scheduler.py). No prerequisites.*

- `lock-table-acquires-and-blocker-views` → `grep:orchestrator/src/orchestrator/lock_table.py::ModuleLockTable.try_acquire` `grep:orchestrator/src/orchestrator/lock_table.py::ModuleLockTable.try_acquire_additional` `grep:orchestrator/src/orchestrator/lock_table.py::ModuleLockTable.blockers` `grep:orchestrator/src/orchestrator/lock_table.py::ModuleLockTable.blocking_holders` `grep:orchestrator/src/orchestrator/lock_table.py::ModuleLockTable._count_conflicts` the two acquires, the two blocker views and the holder count the one helper replaces. **PASS**.
- `deps-verdict-and-its-callers` → `grep:orchestrator/src/orchestrator/dependency_verdict.py::deps_verdict` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._deps_satisfied` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._park_hold_refusal` `grep:orchestrator/src/orchestrator/pure_gate_resolution.py::_dependencies_satisfied` wired: the three callers that must keep today's answers bit for bit. **PASS**.
- `lock-event-and-release` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._emit_lock_event` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler.release` wired: the lock event writer and the release that drops the relation. **PASS**.
- `scheduler-state-snapshot` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler.get_state_snapshot` `grep:shared/src/shared/scheduler_state.py::SchedulerStateSnapshot` the snapshot that lists the dependent as a co-holder. **PASS**.
- `hot-reloadable-config-groups` → `grep:orchestrator/src/orchestrator/config.py::OrchestratorConfig` `grep:orchestrator/src/orchestrator/config.py::RELOADABLE_FIELDS` a submodel group is made hot-reloadable by adding it to RELOADABLE_FIELDS. **PASS**.
- `successor-relation-in-lock-table` → built here; ModuleLockTable declares and removes the successor relation, and its one holder-count helper skips the partner on a single-holder key. **PASS**.
  - delivered_check: grep present, pattern `[Ss]uccessor|built_on|[Ss]ealed|SEALED`, paths `orchestrator/src/orchestrator/lock_table.py`
- `successor-of-on-lock-event` → built here; lock_acquired for the dependent carries successor_of (contract, Events). **PASS**.
  - delivered_check: grep present, pattern `successor_of`, paths `orchestrator/src/orchestrator/scheduler.py`, `shared/src/shared/scheduler_state.py`
- `early-start-config-group` → built here; the early_start group with its seven keys, enabled off in the code until T7 (contract, Config). **PASS**.
  - delivered_check: grep present, pattern `class EarlyStartConfig`, paths `orchestrator/src/orchestrator/config.py`
- `early-start-group-hot-reloadable` → built here; early_start added to RELOADABLE_FIELDS (contract, Config: hot-reloadable). **PASS**.
  - delivered_check: grep present, pattern `["']early_start["']`, paths `orchestrator/src/orchestrator/config.py`
- `early-start-dependency-answer` → built here; deps_verdict's opt-in input of waiting predecessors and its not-satisfied answer naming the predecessor (contract, Dependency test). **PASS**.
  - delivered_check: grep present, pattern `waiting_predecessor|WAITING_PREDECESSOR|early_start|EARLY_START|[Ss]ealed|SEALED`, paths `orchestrator/src/orchestrator/dependency_verdict.py`
- `callers-without-the-input-unchanged` → built here; ordinary starts, pinned starts and the reservation clean-up get today's answers (invariant 9; the dependency half of test 32). **PASS**.
  - delivered_check: manual. A behavioural equality over recorded inputs; no text marks it.

---

## T2a: Stacked worktree, the re-stack, and own work

*Intermediate; unlocks T2b (T5b was cancelled 2026-12-03). After task 7736 (in progress, same worktree-reuse path). Supersedes task 7660.*

- `stack-base-ledger` → `grep:orchestrator/src/orchestrator/branch_stack.py::StackBaseLedger` `grep:orchestrator/src/orchestrator/git_ops.py::GitOps._record_stack_base` `grep:orchestrator/src/orchestrator/git_ops.py::GitOps.own_delta_upstream` wired: the train path's record writer and a reader. StackBaseLedger.record never raises and returns nothing; StackBaseLedger.base_of answers None both for no record and for a git error. **PASS**.
- `create-worktree-stacking-input` → `grep:orchestrator/src/orchestrator/git_ops.py::GitOps.create_worktree` its train argument branches an order > 0 member from the prior member's tip and writes no record (task 7660). **PASS**.
- `own-delta-rule` → `grep:orchestrator/src/orchestrator/git_ops.py::GitOps.own_delta_upstream` `grep:orchestrator/src/orchestrator/workflow.py::TaskWorkflow._solo_upstream` wired: the merge queue's use of the one rule that knows stack bases. **PASS**.
- `own-work-readers` → `grep:orchestrator/src/orchestrator/workflow.py::TaskWorkflow._own_work_base` `grep:orchestrator/src/orchestrator/workflow.py::TaskWorkflow._review` `grep:orchestrator/src/orchestrator/workflow.py::TaskWorkflow._context_complete_review_subject` `grep:orchestrator/src/orchestrator/workflow.py::TaskWorkflow._detect_committed_branch_work` `grep:orchestrator/src/orchestrator/branch_base.py::own_work_base` wired: review and the scope readers all take their range from _own_work_base. **PASS**.
- `replay-that-aborts` → `grep:orchestrator/src/orchestrator/branch_stack.py::rebase_own_delta` `grep:orchestrator/src/orchestrator/git_ops.py::GitOps._rebase_off_base` wired: replays the commits after cut onto a named commit and aborts on a conflict. **PASS**.
- `worktree-reuse-routes` → `grep:orchestrator/src/orchestrator/git_ops.py::GitOps._reattach_cold_worktree` `grep:orchestrator/src/orchestrator/git_ops.py::GitOps._reuse_warm_lane` `grep:orchestrator/src/orchestrator/git_ops.py::GitOps._rebase_requeued_onto_main` `grep:orchestrator/src/orchestrator/git_ops.py::GitOps.acquire_warm_lane` `grep:orchestrator/src/orchestrator/rebase_recovery.py::guarded_abort` the reuse routes that rebase an existing branch onto main today, the warm-worktree acquire a stacked worktree goes through, and the abort whose failure is only logged. **PASS**.
- `re-stack-in-reuse-routes` → built here; given the stack input on an existing branch each reuse route commits work in progress, cuts the own commits with the own_delta_upstream rule, replays them onto the named commit and re-records the base; a conflict, a refused start and a failed abort are told apart; a trial that touches nothing (section 5.3). **PASS**.
  - delivered_check: grep present, pattern `[Rr]estack|RESTACK|[^p]re_stack`, paths `orchestrator/src/orchestrator/`
- `stacked-create-worktree-writes-and-reads-back-record` → built here; create_worktree takes a stack-on-commit input, writes the ledger record before returning and returns the base; the train path uses it (closes task 7660). **PASS**.
  - delivered_check: manual. The input's name is the architect's; the T2 signal (the ledger answers the base of a branch create_worktree stacked) proves it.
- `ledger-read-tells-no-record-from-unreadable` → built here; a read of the record that answers no record, a base, or cannot read, for the guarding readers (section 5.3). **PASS**.
  - delivered_check: manual. Needed because StackBaseLedger.base_of folds a git error into None today; the name is the architect's.
- `own-work-through-stack-rule` → built here; _own_work_base answers through own_delta_upstream when the branch has a ledger record (test 28). **PASS**.
  - delivered_check: manual. own_delta_upstream already appears in workflow.py, so a grep would be green before T2 lands.
- `stacked-worktree-through-warm-pool` → built here; a stacked worktree comes from the warm-worktree pool where the project has one, with the record written and read back on that route; declared-train successors stay out (section 5.3). **PASS**.
  - delivered_check: manual. Behavioural; tests 50 and 47 (iii) prove it.
- `reuse-routes-un-stack-without-stack-input` → built here; without a stack input all three reuse routes un-stack before a rebase onto main, the registered cold worktree included. **PASS**.
  - delivered_check: manual. Behavioural; proved on a real repository.

---

## T2b: The landed question and the replay that pauses

*Intermediate; unlocks task T6 of `plans/start-on-queued-work-prd.md` (T6a, T6b and T6c here were cancelled 2026-12-03), which asks the landed question once per branch tip. After T2a.*

- `containment-classifier` → `grep:orchestrator/src/orchestrator/merge_lane/landing_evidence.py::classify_containment` `grep:orchestrator/src/orchestrator/merge_lane/landing_evidence.py::patch_content_contained` `grep:orchestrator/src/orchestrator/git_ops.py::GitOps.is_ancestor_checked` classify_containment is public and tested (task 10215) but has no production caller yet; T2 is its first consumer. Its git cherry core is wired through patch_content_contained. **PASS**.
- `ledger-and-own-commits` → producer:T2a upstream: the three-valued ledger read and the cut of own commits. **PASS**.
- `landed-question` → built here; one function answering landed as built on / landed, changed / not landed / unknown, taking the predecessor's recorded landings and main's tip at the early start as inputs (section 5.6). **PASS**.
  - delivered_check: grep present, pattern `[Ll]anded_?[Cc]hanged|LANDED_CHANGED`, paths `orchestrator/src/orchestrator/`
- `replay-that-pauses` → built here; replay a branch's own commits onto main, pause at a conflict, let the caller resolve and continue, drop the record only when complete and checked (contract, Worktree and git). **PASS**.
  - delivered_check: manual. The entry point name is the architect's; the T2b signal (a paused replay is continued and only then drops the record) proves it.

---

## T3: The borrowed slot

*Intermediate; unlocks T5b. No prerequisites. Keep the slot-ended signal in slot_lease.py so T3 stays off scheduler.py.*

- `slot-lease-and-its-exits` → `grep:orchestrator/src/orchestrator/slot_lease.py::SlotLease.release` `grep:orchestrator/src/orchestrator/harness.py::Harness._run_slot` wired: _run_slot builds the lease and releases it on every exit. **PASS**.
- `harness-waits-for-a-permit` → `grep:orchestrator/src/orchestrator/harness.py::Harness.run` `grep:orchestrator/src/orchestrator/harness.py::Harness._launch_slot` wired: run takes acquire_next's task, then waits on the semaphore, then launches. **PASS**.
- `borrowing-lease` → built here; a lease that takes no permit and names its lender; the lender's release hands its permit to a still-running borrower (contract, SlotLease). **PASS**.
  - delivered_check: manual. Removed by task T1 of `plans/start-on-queued-work-prd.md` (2026-12-03, choice 2: ordinary slot); the grep on `[Ll]ender` would read false after it.
- `slot-ended-signal` → built here; a per-task signal set at the release of a lease (open question 3). **PASS**.
  - delivered_check: manual. Where it lives and its name are decided in T3 (section 13, question 3).
- `permits-conserved` → built here; every permit released once on every exit in either order (invariant 4). **PASS**.
  - delivered_check: manual. Proved by the harness-loop tests over the five exits, not by a name.

---

## T4: The task picture and the claim-time check

*Intermediate; unlocks T5a. Serialized after T1 by scheduler.py.*

- `five-writing-steps` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._phase_backfill_dep_status` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._apply_external_dep_policy` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._compute_delivered_check_cache` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._phase_override_snapshot_gc` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._compute_effective_priorities` the steps whose read parts are split out (section 5.4). **PASS**.
- `ready-list-and-claims` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._eligible_for_dispatch` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._phase_select_scored` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._dispatch_pin` wired: the started-set is checked at the ready list and added to at the ranked and pinned claims. **PASS**.
- `task-picture` → built here; a picture built only by read parts and kept for picture_max_age_secs (section 5.4). **PASS**.
  - delivered_check: manual. Removed by task T1 of `plans/start-on-queued-work-prd.md` (2026-12-03): the picture had no caller.
- `claim-refuses-a-started-task` → built here; the ranked and pinned claims refuse a task already started (invariant 11). **PASS**.
  - delivered_check: manual. The started-set test already exists at the ready list, so a grep cannot tell the new claim-time check from it.
- `picture-writes-nothing` → built here; test 35 and an unchanged ordinary pass on a recorded pass. **PASS**.
  - delivered_check: manual. A behavioural property (invariant 12).
- `picture-event-loop-time-reported` → built here; the measured event-loop time of one picture in the task's result. **PASS**.
  - delivered_check: manual. A figure in the task's result, not code.

---

## T5a: The early-start selection in the scheduler

*Intermediate; unlocks T5b. After T1 and T4 (scheduler.py).*

- `delivered-checks-at-a-commit` → `grep:orchestrator/src/orchestrator/delivered_checks.py::run_delivered_check` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._compute_delivered_check_cache` wired: run_delivered_check takes a ref, read by the grep and path kinds. **PASS**.
- `system-holds` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._phase_psi_gate` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler.is_paused` `grep:orchestrator/src/orchestrator/harness.py::Harness._run_review_checkpoint` `grep:orchestrator/src/orchestrator/harness.py::Harness._probe_warm_base_health` `grep:orchestrator/src/orchestrator/harness.py::Harness.get_merge_halt_status` the host-load gate, pause, review checkpoint, warm-base health and merge halt the selection must honour. **PASS**.
- `fairness-bookkeeping` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._settle_fairness_on_dispatch` `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._bump_skip_and_maybe_park` the counter an early start must not bump. **PASS**.
- `eligibility-predicate` → `grep:orchestrator/src/orchestrator/scheduler.py::Scheduler._eligible_for_dispatch` `grep:orchestrator/src/orchestrator/harness.py::Harness._enforce_cost_ceilings` the one predicate ranked and pinned starts use, and the cost-ceiling check the main loop runs before each dispatch. **PASS**.
- `lock-rule-and-picture` → producer:T1 producer:T4 upstream: the successor relation, the early-start dependency answer, the picture and the claim-time check. **PASS**.
- `tier-condition-refusal` → built here; the higher_tier_waiting refusal naming the task (ruling 3). **PASS**.
  - delivered_check: manual. Removed by task T1 of `plans/start-on-queued-work-prd.md` (2026-12-03) with `early_start_selection.py`; the ordinary order now decides.
- `one-dependent-per-predecessor` → built here; a second dependent of one predecessor is refused predecessor_has_dependent (test 46). **PASS**.
  - delivered_check: manual. Removed by task T1 of `plans/start-on-queued-work-prd.md` (2026-12-03) with `early_start_selection.py`; any number of dependents now.
- `claim-in-one-step` → built here; request still live, file rule, tier condition, keys, relation and started mark in one uninterrupted step, with a release for a failed launch. **PASS**.
  - delivered_check: manual. Behavioural (tests 33, 34); no name marks it.
