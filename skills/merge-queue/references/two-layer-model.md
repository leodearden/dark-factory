# Two-Layer Merge Queue — Architectural Reference

**Status:** built and landed (2026-06-25, λ=1895 pipeline landed via `bbaec52696`)
**PRD:** [plans/two-layer-merge-queue-prd.md](../../../plans/two-layer-merge-queue-prd.md)
**Operator guide:** [skills/merge-queue/SKILL.md](../SKILL.md) (§ "The two-layer merge queue")

This document is the developer-facing architectural companion for the two-layer merge queue.  It covers the layer model, §5.3 invariants, the as-built symbol map, Greek→task-ID provenance, and the gain model.  The operator guide (SKILL.md) is the right starting point for day-to-day use; this doc is for contributors modifying the merge-queue implementation.

---

## 1. Layer model

The merge queue is divided into two structurally distinct layers:

| Layer | Role | Contents | Mutable? | Disk usage |
|-------|------|----------|----------|------------|
| **Layer 1: Speculative merge graph (suffix)** | Deep conflict-graph over all queued items not yet verifying | the lane buffers in `MergeIntake` (unfrozen suffix) | Fully reorderable | Disk-free — conflict graph is in-memory git-objects only; no `_merge-*` worktrees created |
| **Layer 2: Frozen verify frontier (prefix)** | Shallow, immutable set of items currently in verify or already landed | `_inflight` (frozen prefix) | Immutable — no reorder, no re-base | Each item holds a real `_merge-*` worktree for the in-flight verify |

The **frozen prefix** = {verifying} ∪ {landed}.  The **unfrozen suffix** = everything else in the lane.

---

## 2. Key design invariants (§5.3)

Three invariants and one detector.  I1, I3 and I4 are invariants and must hold simultaneously.  `two_layer_invariants(main_sha)` → `[]` when healthy; it reports the frozen-prefix half as INV-3 chain-intact (no frozen entry built on a recorded dead commit, `plans/merge-verdict-integrity-prd.md` §1), successor chain links and frozen∩suffix disjointness, plus the conflict-graph consistency checks.  I2 is a detector, judged once at dispatch, with its own surface (task 5302).

### I1. Frozen prefix immutable

An item in the frozen prefix (verifying or landed) is **never reordered or re-based** out from under an in-flight verify.  Its `_inflight` position and `base_sha` are set at dispatch time and do not change.

### I2 (detector). Verify base equals frozen-prefix tip at dispatch

Every real-verify dispatch should use **exactly the tip of the frozen prefix** as its base SHA (`frozen_prefix_tip(main_sha)`).  The rule is judged once, at dispatch, by `SpeculativeMergeWorker._verify_base_divergence_at_dispatch` against that dispatch's freshly fetched main; the policy, with the recovery re-merge carve-out, is `merge_lane/verify_base_detector.py::detect_verify_base_divergence`.  A hit is logged at WARNING, stamped on the in-flight entry as a `VerifyBaseDivergence`, surfaced in `snapshot()['verify_base_divergences']`, and filed as an L1 `merge_verify_base_divergence` unless one is already open.  It never refuses the dispatch (esc-3206-3): INV-3 voids a dead-base verdict at adoption.  It is not re-judged later, because main legitimately moves under an in-flight verify; re-judging it at snapshot time was the false positive behind the 2026-08-12 and 2026-08-28 recurrences (PRD §5.3).  The detector and `two_layer_invariants` are not disjoint.  At depth ≥ 1 (the frozen prefix already holds a real merge) the same divergent dispatch also reads in `two_layer_invariants` as a successor chain-link break ('frozen-prefix base-chain broken at <request_id>'), for as long as its predecessor stays frozen.  At depth 0 only the detector reports it: the head has no predecessor and is judged by INV-3 alone, so an off-tip base that is not a recorded dead commit raises no field string (`merge_lane/worker.py::SpeculativeMergeWorker::_chain_breaks`).

### I3. Reorder touches only the unfrozen suffix

`recompute_suffix_conflict_graph()` reads only the lane buffers; `_inflight` order and `base_sha` are unchanged.  Reordering is always disk-free (no `_merge-*` worktree side effects).

### I4. Liveness / no-starvation

An item in a conflict clique eventually becomes head of its clique and is picked (age-of-first-submission ordering ensures no item is permanently blocked by newer arrivals).  Items disjoint from all ahead bypass a blocked clique.

---

## 3. Graph-time bounce (`needs_rebase`, η=1892)

When `recompute_suffix_conflict_graph()` detects a textual conflict between two suffix items, it **bounces the younger item** (`MergeIntake.bounce_conflicting_suffix_items`) — at conflict-graph time, **disk-free**, before any verify slot is consumed or `_merge-*` worktree is created.

**Mechanical-rebase-first protocol:**

1. Attempt a speculative rebase of the younger item onto the frozen-prefix tip.
2. **Clean rebase** → item is re-queued; `merge_first_enqueued_at` is unchanged (aging priority preserved); no agent dispatched.
3. **Real conflict** → item is escalated with `NEEDS_REBASE_REASON_PREFIX` in the reason string.
4. **Bounce cap exceeded** (`MERGE_BOUNCE_CAP = 3`) → the 1688 thrash-backstop triggers: item is blocked without further rebase attempts.

Constant: `NEEDS_REBASE_REASON_PREFIX = 'Suffix item needs rebase onto frozen-prefix tip'`

**What a bounce records (task 7302):** both escalation arms (real conflict, cap exceeded) resolve the request `blocked` with `block_category = merge_needs_rebase`, which the workflow files as-is; before task 7302 it inferred the category from reason substrings and mislabelled every bounce `merge_ff_failed`. The `merge_blocked` row in runs.db also carries `conflicted_paths` / `conflicted_paths_total` (from the merge-tree probe of the item against the frozen-prefix tip) and `counterpart_task_ids` (the frozen-prefix task ids at probe time; `[]` = conflicted against main itself). The three keys are absent when that probe failed open, i.e. the paths are unknown. `merge_attempt` rows with `outcome = conflict` carry `conflicted_paths` / `conflicted_paths_total` too. The field names are spelled in one place: `orchestrator/src/orchestrator/merge_lane/outcome_facts.py::ConflictEvidence.to_event_payload`.

---

## 4. Conflict-clique aging order and disjoint throughput bypass (ζ=1891)

Within a footprint conflict clique, items are ordered by **age of first submission**:

```python
_aging_key(req) = (merge_first_enqueued_at or enqueued_at, request_id)
```

The item with the smallest `_aging_key` (oldest first submission) has priority.  This preserves the most expensive work — the branch that has been waiting longest gets the cleanest landing shot.

`merge_first_enqueued_at` (α=1886) is persisted **write-once** in task metadata at the per-task merge-submit chokepoint (`workflow.py`).  It survives orchestrator restarts.  Legacy entries without this field fall back to `enqueued_at`.

**Disjoint throughput bypass:** an item whose footprint overlaps no item ahead of it in the lane bypasses out-of-order — it never waits behind a blocked clique.  This preserves throughput for independent branches even when a conflict clique is stalled.

---

## 5. No-landings circuit-breaker (θ=1893)

`NoLandingsCircuitBreaker.observe()` fires when both conditions hold over a sliding window:
- **Landing rate ≈ 0** (no increase in `landings_total`)
- **Warm-lane free bytes falling** (disk pressure building)

On trigger, `NoLandingsCircuitBreaker.observe()` emits a `BreakerTrip` decision object.  The Harness pass (`_run_no_landings_breaker_pass`, harness.py) acts on that decision:
1. Calls `force_halt_scheduler` to stop dispatch.
2. Files an L2-INFO escalation (role `orchestrator-no-landings-breaker`).

The breaker itself is a pure read/decide component; the Harness pass owns all side effects.

**Auto-resume:** when a clean landing occurs (`landings_total` rises) or disk recovers, the breaker transitions to RECOVERING and emits a resume signal.

---

## 6. Operator-observable heartbeat keys

`SpeculativeMergeWorker.snapshot()` exposes these additive, backward-compatible keys:

| Key | Type | Description |
|-----|------|-------------|
| `suffix_conflict_graph` | dict | In-memory conflict-graph edges for unfrozen suffix items (δ=1889) |
| `frozen_prefix` | dict | `{request_ids, tip_merge_commit, verify_depth}` — current frozen-prefix state (ε=1890) |
| `metrics` | dict | `{retries_per_landing, drift_at_detection: {count, last, mean, max}, landings_total}` (ι=1894) |
| `two_layer_invariants` | list\[str\] | `[]` when the §5.3 invariants hold; otherwise INV-3 dead-link, successor chain-link, disjointness or graph-consistency violation strings (λ=1895; INV-3 head arm since task 5302) |
| `verify_base_divergences` | list\[dict\] | `[]` normally; one `{request_id, task_id, base_sha, expected_tip, verify_depth, observed_at}` record per in-flight verify dispatched off the frozen-prefix tip, judged once at dispatch (I2 detector, task 5302) |
| `hosts` | list\[dict\] | Per-verify-host state: `{name, is_local, slot_state: free\|busy\|parked\|null, quarantined, quarantine_class: ru\|divergence\|null, unavailable_since, unavailable_secs, streak, reason}` (task 3275) |

`hosts` is what makes an under-full `verifying N/M hosts` line diagnosable — it
has five possible causes, each with its own discriminator: **RU-quarantine**
(`quarantine_class == 'ru'` — auto-recovers via `merge_lane/host_quarantine.py::HostQuarantine._reprobe_quarantined_hosts`);
**divergence-quarantine** (`quarantine_class == 'divergence'` — held for verdict
parity, operator-cleared only); **untracked PARK** (`slot_state == 'parked'`
with `quarantine_class == null` — a cancel failed and its probe gave up;
auto-recovers via `HostAllocator.reprobe_parked_slots` once the host probes
clean); **leaked slot** (`slot_state == 'busy'` with no matching
`occupancy.inflight_by_host` occupant); and **free and never asked for**
(`slot_state == 'free'`, `quarantined == false`). `unavailable_since`
/ `unavailable_secs` / `streak` / `reason` are populated whenever the host is
RU-tracked, independent of quarantine, so a host accumulating failures below the
quarantine threshold is visible too — `unavailable_since` is an absolute epoch
(for log correlation), `unavailable_secs` the derived downtime relative to the
snapshot's own clock (the "how long has this host been down" form, matching every
other age field). `hosts == []` means the allocator has not been built yet (no
verify dispatched) — deliberately not a fabricated `local` entry.

An RU-tracked host with **no allocator slot** (an orphan — e.g. a remote dropped
from the pool while its failure streak was live; the streak map is pruned only on
recovery, and the allocator is built once per worker) is appended after the
managed hosts with `slot_state: null`, so an orphaned streak is never invisible.
Hence `len(hosts) == occupancy.hosts_total + <orphan count>`, the two being equal
in the steady state.

The `occupancy` block: `hosts_busy` is the count of **distinct busy hosts**, NOT
the number of verifies in flight — read `inflight_total` for that.
`inflight_by_host` is the authoritative lossless `{host: [task_id, ...]}` view
(finalize head first, then `_inflight` order); `by_host` is the
retained-for-compatibility lossy `{host: task_id}` map, which keeps only the last
occupant when two entries share a host. All four are **lease** occupancy, and a
lease is never evidence that its host is reachable: a finished verify holds its
lease until finalize, and a lease can sit on a host benched since it was taken.
Whether a verify really runs on a host is `leases[].activity` (`dispatching`,
`verifying`, `no_live_dispatch`, `finished`) with `leases[].host_quarantined`, and
`verifying_by_host`, which counts the live leases on unquarantined hosts and is
the `N` of the heartbeat's `verifying N/M hosts` line (task 5290).
`no_live_dispatch` is a remote lease whose verify task runs on THIS host with no
ssh dispatch live: either before the dispatch claims (the main-mirror push, which
can hang on an ssh connect) or after it returned (a cross-check or gate re-verify).

---

## 7. As-built symbol map

> **Where the code lives (tasks 5036 and 5037, PRD `plans/merge-lane-quality-prd.md` ζ2 and η).**
> The lane is the package `orchestrator/src/orchestrator/merge_lane/`; Location cells below are
> relative to it unless they name another file. The old `orchestrator.merge_*` module paths
> (`merge_queue`, `merge_types`, `merge_gates`, … directly under `orchestrator`) were deleted by
> task 5037 and no aliases remain, so importing one raises `ModuleNotFoundError`.
> Importers use `orchestrator.merge_lane.<submodule>`, or the façade `orchestrator.merge_lane`
> (`merge_lane/__init__.py`) for the names it exports: the public surface (`MergeLane`, the
> request entry points, the value types, the reason constants, the ports). `merge_queue.py`
> became `worker.py`; the other `merge_`-prefixed modules dropped the prefix. Every lane module
> logs under the one logger name `orchestrator.merge_lane`. `git_ops.py`, `lane_lifecycle.py`,
> `warm_lane_pool.py`, `offline_lane.py`, `recover_main.py` and `suffix_graph.py` stayed outside
> the package.

| Symbol | Location | Description |
|--------|----------|-------------|
| `NEEDS_REBASE_REASON_PREFIX` | merge_lane/worker.py | Prefix of the `needs_rebase` bounce reason string |
| `MERGE_BOUNCE_CAP` | merge_lane/worker.py | Max bounce count before thrash-backstop triggers (= 3) |
| `_aging_key(req)` | merge_lane/intake_buffers.py | Sort key: `(merge_first_enqueued_at or enqueued_at, request_id)` |
| `merge_first_enqueued_at` | merge_lane/types.py | Write-once field: epoch of first submission to the merge queue |
| `SuffixConflictGraph` | suffix_graph.py | In-memory conflict graph over the unfrozen suffix |
| `NoLandingsCircuitBreaker` | merge_lane/worker.py | No-landings circuit-breaker decision object (θ=1893) |
| `MergeIntake.pop_next_pickable()` | merge_lane/intake_buffers.py | Select next item using clique-scoped aging (ζ=1891) |
| `frozen_prefix()` | merge_lane/worker.py | Return ordered `request_id`s in the frozen prefix |
| `frozen_prefix_tip()` | merge_lane/worker.py | Return the base SHA for next verify dispatch |
| `check_frozen_prefix_invariant()` | merge_lane/worker.py | Frozen-prefix violations: INV-3 dead links (via `_chain_dead_link`), successor chain links, frozen∩suffix disjointness |
| `two_layer_invariants()` | merge_lane/worker.py | The §5.3 invariant violations: `check_frozen_prefix_invariant()` + graph consistency.  Not the I2 detector |
| `verify_base_divergences()` | merge_lane/worker.py | The I2 detector's records stamped on the frozen prefix, in frozen order (task 5302) |
| `detect_verify_base_divergence()` | merge_lane/verify_base_detector.py | Pure I2 policy: the `VerifyBaseDivergence` a dispatch commits, or None (task 5302) |
| `recompute_suffix_conflict_graph()` | merge_lane/worker.py | Worker delegator → `MergeIntake.recompute_suffix_conflict_graph()` → `SuffixConflictTracker.recompute()` (suffix_graph.py); recomputes the conflict graph |
| `MergeIntake.bounce_conflicting_suffix_items()` | merge_lane/intake_buffers.py | Delegator → `SuffixConflictTracker.bounce_conflicting_suffix_items()` (suffix_graph.py); graph-time disk-free bounce of the younger conflicting item |
| `_run_no_landings_breaker_pass()` | harness.py | Harness pass that acts on `BreakerTrip`: calls `force_halt_scheduler` + files L2-INFO escalation |
| `classify_and_merge()` | merge_lane/worker.py | Shared pre-merge guard + merge + drop-guard pipeline (branch-presence → already-merged → merge → conflict/non-conflict-failure → drop-guard), returning `MergedOk \| Decided`; `SpeculativeMergeWorker._merger_loop` and `SpeculativeMergeWorker._remerge` both delegate to it instead of each running its own duplicated inline copy (MQ-refactor task κ, task 1995) |
| `patch_content_contained()` | merge_lane/landing_evidence.py | Patch-id containment check: True iff every commit in `head` is already present in `upstream` (moved out of the worker, task 5036) |
| `MemberRedriver` | merge_lane/member_redrive.py | Per-member re-drive of parked train members: on-main fork, landing-evidence attribution, un-stack off an unlanded train base. Serves both the coalesce derail/unwind path and abandoned-member recovery (extracted from the worker, task 4737) |
| `MemberRedriveOutcome` | merge_lane/member_redrive.py | What the redriver decided for each member (`NOT_PARKED`, `NOT_ON_MAIN`, `ON_MAIN_ATTRIBUTED`, `ON_MAIN_UNATTRIBUTED`, `PROVENANCE_CONFLICT_MEMOIZED`, `STALE_EVIDENCE`, `ERRORED`, `HELD_BY_LIVE_TRAIN`); exported by the façade (task 4737) |
| `train_member_ids_in_custody()` | merge_lane/worker.py | Members of every train the worker still holds, i.e. every live (non-retired) registry entry (task 4737) |
| `InFlightMergeRegistry.task_ids_in_flight()` | merge_lane/types.py | The task id each live registered merge request was submitted under, from submit until its future resolves; the abandoned-member sweep reads it so a parked member with a live single request is owned (task 7022) |
| `redrive_abandoned_members()` | merge_lane/worker.py | Re-drives members no train holds through `MemberRedriver`, using the worker's own train callbacks; a member still in custody is refused as `HELD_BY_LIVE_TRAIN` (task 4737) |
| `AbandonedMemberSweep` | merge_deferred_recovery.py (outside the package) | Finds merge-deferred members with no owner on two consecutive passes, re-drives them through the lane and files one `merge_deferred_abandoned` record per target: an `info` L0 receipt when recovered, a pinning `blocking` L1 when not. Last step of `harness.py::Harness._run_stranded_reconcile_pass` (task 4737; runbook: OPERATIONS.md § "Abandoned merge-deferred members") |

### 7.1 merge_lane/types.py — request/outcome/item/entry types + registries (MQ-refactor task α)

The merge-queue data types and the registries that own them live in
`orchestrator/src/orchestrator/merge_lane/types.py` (task α of
`plans/merge-queue-modularization-invariants-prd.md`; moved from `merge_types.py` by task 5036).
Importers use `orchestrator.merge_lane.types`; the façade (`orchestrator/merge_lane/__init__.py`)
exports the public subset.

| Symbol | Location | Description |
|--------|----------|-------------|
| `MergeRequest` | merge_lane/types.py | A request to merge a task branch into main |
| `GroupMergeRequest` | merge_lane/types.py | `MergeRequest` subclass for an atomic linear-stacked train merge |
| `MergeOutcome` | merge_lane/types.py | Result delivered to the caller via the request's Future |
| `RealMergeItem` | merge_lane/types.py | REAL arm of the Merger→Verifier item union: a merge actually happened (`merge_result` + `merge_wt` required, no `immediate_outcome`) (MQ-refactor task ο, task 2000) |
| `DecidedItem` | merge_lane/types.py | DECIDED arm of the Merger→Verifier item union: a terminal `MergeOutcome` was already decided, delivered as a passthrough (`immediate_outcome` required, no `merge_result`/`merge_wt`) (MQ-refactor task ο, task 2000) |
| `SpeculativeItem` | merge_lane/types.py | `TypeAlias` for `RealMergeItem \| DecidedItem` — retained name for existing annotations/`isinstance` checks; no longer a constructible dataclass itself (MQ-refactor task ο, task 2000) |
| `item_merge_wt` | merge_lane/types.py | Helper returning the owned merge worktree for a `RealMergeItem` or `None` for a `DecidedItem`, via an `assert_never`-exhaustive match (MQ-refactor task ο, task 2000) |
| `MergedOk` | merge_lane/types.py | `classify_and_merge`'s REAL-arm return value (mirrors `SpeculativeItem`'s REAL/DECIDED split): `merge_result` + `merge_wt` + `branch_tip` for a merge that actually happened (MQ-refactor task κ, task 1995) |
| `Decided` | merge_lane/types.py | `classify_and_merge`'s DECIDED-arm return value: a terminal `MergeOutcome` (+ the failed `MergeResult`, when one was attempted) (MQ-refactor task κ, task 1995) |
| `InflightEntry` | merge_lane/types.py | An in-flight verify entry held in `SpeculativeMergeWorker._inflight` |
| `InflightVerifyResult` | merge_lane/types.py | Result returned by `merge_lane/verify_dispatch.py::VerifyDispatcher.run_inflight_verify` |
| `SoloVerifyResult` | merge_lane/types.py | Result of verifying a single train member's delta in isolation |
| `WaiterRecord` | merge_lane/types.py | Server-side durable-intent waiter record keyed by `request_id` |
| `MergeDispatchResult` | merge_lane/types.py | Structured return value from `coalesce_or_enqueue_merge_request` |
| `InFlightMergeRegistry` (+ `_InFlightEntry`) | merge_lane/types.py | Per-branch in-flight de-dup registry and its slot record |
| `TerminalOutcomeRetention` (+ `TerminalOutcomeRecord`) | merge_lane/types.py | Bounded ring of recent terminal merge outcomes and its record type |
| `MergeBounceRegistry` | merge_lane/types.py | Monotonic per-branch bounce counter (η=1892 needs-rebase bounce cap) |
| `MainHealthAutoHealRegistry` | merge_lane/types.py | Monotonic per-signature attempt counter for main-health auto-heal |
| `TrainCallbacks` / `TrainCallbackFactory` | merge_lane/types.py | Scheduler-backed per-train callbacks and their factory type alias |
| `MergeReadyPredicate` | merge_lane/types.py | Type alias for the injectable merge-ready confidence-gate predicate (δ/1720) |
| `_HostUnavailability` | merge_lane/types.py | Per-host `RunnerUnavailable` streak tracker entry (task 1795) |
| `_INFLIGHT_MERGE_ETA_ESTIMATE_SECS` | merge_lane/types.py | Coarse ETA estimate (seconds) used by `InFlightMergeRegistry.eta_seconds` |

### 7.2 merge_lane/gates.py — post-merge gates + finalize + reason prefixes (MQ-refactor task β)

The pre-/post-merge gate functions, the advance-finalize and advance-failure-mapping
functions, the `merge_attempt` event emitter they share with the worker, and their supporting
types and gate-owned reason-prefix constants live in
`orchestrator/src/orchestrator/merge_lane/gates.py` (task β of
`plans/merge-queue-modularization-invariants-prd.md`; moved from `merge_gates.py` by task 5036).
Also here since task 5036 (formerly worker-resident): `AUTO_CHAIN_GENERATIONS_ENABLED`,
`_run_unscoped_typechecks` + `_POST_MERGE_PYRIGHT_MAX_DETAIL`, `_emit_merge_attempt`,
`_elapsed_ms` and `_MAX_EVENT_EVIDENCE_ITEMS`.

**Open Q1 (resolved NO):** verify *execution* stays out of this module, which owns gate *policy*
only. Since task 5040 (§7.9) it lives in `merge_lane/post_merge_verify.py::run_post_merge_verify`,
`merge_lane/main_health_probe.py::classify_main_health_red` and
`merge_lane/verify_failure_outcome.py::verify_hit_enospc`; `_ensure_verify_disk_space` is still
`merge_lane/worker.py::_ensure_verify_disk_space`, handed to the verify as its disk guard. This
module never imports the worker: where a gate needs a worker function the worker injects it — the re-verify through `_reverify_rebased_tree`'s `run_post_merge_verify`
parameter, the γ2 auto-chain through `_GenerationChainContext`.

| Symbol | Location | Description |
|--------|----------|-------------|
| `DROPPED_PLAN_TARGETS_REASON_PREFIX` | merge_lane/gates.py | Reason prefix: drop-guard found branch work missing from the merge commit |
| `PLAN_FILES_NOT_TOUCHED_REASON_PREFIX` | merge_lane/gates.py | Reason prefix: pre-merge Decision-1 check found a declared plan file untouched by the branch |
| `POST_MERGE_EQUIVALENCE_FAILED_REASON_PREFIX` | merge_lane/gates.py | Reason prefix: post-merge Decision-2 content-equivalence gate failed |
| `POST_MERGE_PYRIGHT_BROKEN_REASON_PREFIX` | merge_lane/gates.py | Reason prefix: post-merge unscoped type-check found a cross-PR union break |
| `DropGuardResult` | merge_lane/gates.py | Structured return value from `_check_plan_targets_in_tree` |
| `PlanFilesTouchedResult` | merge_lane/gates.py | Structured return value from `_check_plan_files_touched_in_branch`; `touched_set_error` set means the branch history was unreadable, so every declared entry is listed unmeasured (task 3918) |
| `PostMergePyrightResult` | merge_lane/gates.py | Structured return value from `_check_post_merge_pyright` / `_run_unscoped_typechecks` |
| `_GenerationChainContext` | merge_lane/gates.py | Bundle passed into `_finalize_advanced_merge` for γ2 auto-chaining (queue + counters + retention) |
| `_OVERLAP_GIT_ERROR_SENTINEL` | merge_lane/gates.py | Fail-CLOSED sentinel returned by `_rebase_delta_touched_overlap` on a git error |
| `_check_plan_targets_in_tree()` | merge_lane/gates.py | Drop-guard: files on task HEAD but dropped from the merge commit |
| `_normalize_plan_path()` | merge_lane/gates.py | Git-canonical form of a declared plan path (helper of the plan-files-touched gate) |
| `_check_plan_files_touched_in_branch()` | merge_lane/gates.py | Pre-merge Decision-1: every declared plan file must be touched on the branch |
| `PLAN_DELIVERY_UNMEASURED_REASON_PREFIX` | merge_lane/unmeasured_delivery.py | Reason prefix: the Decision-1 range never measured the task's own work, so no non-delivery is claimed (task 3918) |
| `UnmeasuredCause` | merge_lane/unmeasured_delivery.py | Why a not-touched verdict measured nothing: unreadable history, a stopped rebase, merge, cherry-pick or revert, uncommitted declared edits, work on a sibling ref; one policy table maps each to its `suggested_action` and remedy |
| `UnmeasuredDelivery` | merge_lane/unmeasured_delivery.py | Frozen finding: the cause, the entries it explains, the rest still not touched, `block_reason()` |
| `diagnose_unmeasured_branch()` | merge_lane/unmeasured_delivery.py | Never-raises in-branch diagnosis (unreadable history, a stopped rebase, merge, cherry-pick or revert, uncommitted declared edits) on the gate's failing arm; runs BEFORE the already-landed carve-out, since a mid-rebase HEAD invalidates its empty-range signal, and again on the re-check after narrowing |
| `find_work_on_sibling_ref()` | merge_lane/unmeasured_delivery.py | Never-raises probe for declared work on a `task/<id>-*` ref, offered only when the measured HEAD has no commit beyond main; runs AFTER the already-landed carve-out declines and before narrowing, and skips any ref `recut_ruling.py::RecutSupersession` says an executed re-cut ruling superseded |
| `_check_post_merge_equivalence()` | merge_lane/gates.py | Post-merge Decision-2: branch-touched paths must match the advanced main tree |
| `_rebase_delta_touched_overlap()` | merge_lane/gates.py | Intersection of branch-touched and intervening-rebase-delta files (fail-closed) |
| `_reverify_rebased_tree()` | merge_lane/gates.py | Disjoint-delta re-verify gate; records each decision as a `merge_reverify_gate` event and, when it fires, delegates to `merge_lane/post_merge_verify.py::run_post_merge_verify` (forwarding `event_store`). On a same tree that declares a history leg, it passes that leg as `history_leg_command`, so only the leg runs through `run_post_merge_verify` |
| `_decide_reverify_gate()` | merge_lane/gates.py | Classifies a rebased tree into a `ReverifyGateDecision` (same tree, same tree with a history leg, disjoint, untrusted disjoint, overlap, unknown overlap) without verifying |
| `_log_reverify_gate_decision()` | merge_lane/gates.py | One log line per gate decision: INFO for a skip, WARNING for a fire |
| `GateClearance` | merge_lane/reverify_gate_decision.py | Why a rebased tree cleared the gate: `same_tree`, `disjoint`, `reverified` (task 6647; moved from gates.py by task 5064) or `history_leg` (task 7248) |
| `ReverifyGateReason` | merge_lane/reverify_gate_decision.py | Every way the gate decides; its `_SKIP_CLEARANCE` map is the one home of skip-vs-fire |
| `ReverifyGateDecision` | merge_lane/reverify_gate_decision.py | The facts one gate decision was made on; `event_data()` is the `merge_reverify_gate` payload |
| `emit_reverify_gate_decision()` | merge_lane/reverify_gate_decision.py | Writes a decision as a `merge_reverify_gate` event (no-op without a store) |
| `HistoryLegRunner` | merge_lane/history_leg.py | A `VerifyRunner` that runs only the project's `merge_gate_history_test_command`; `run_post_merge_verify` selects it by `history_leg_command` (task 7248) |
| `_check_post_merge_pyright()` | merge_lane/gates.py | Post-merge Decision-3: unscoped package-wide type-check against the advanced main SHA; skipped when a passed merge verify's type gate covers the landing (task 10998) |
| `PostLandingTypecheck` | merge_lane/typecheck_coverage.py | What a landing did about the post-landing type-check: `ran`, `skipped_tree_verified` or `skipped_vouched`; the done `merge_attempt` row's `post_landing_typecheck` key (task 10998) |
| `TypecheckCoverage` | merge_lane/typecheck_coverage.py | A passed merge verify's type gate: the commit it was dispatched on and the tree its fail-closed unscoped type gate passed on; travels from the verify to `_finalize_advanced_merge` (task 10998) |
| `post_landing_typecheck()` | merge_lane/typecheck_coverage.py | The pure decision: no coverage runs the check; the gate's tree skips it as tree verified; a landing below the gated commit whose own tree is the gate's skips it as vouched (task 10998) |
| `_resolve_second_parent()` | merge_lane/gates.py | Second parent (`sha^2`) of a `--no-ff` merge commit, for equivalence-gate tip resolution |
| `_commit_is_linear()` | merge_lane/gates.py | True iff a commit has ≤1 parent (task-1928 worktree-HEAD-fallback fail-safe gate) |
| `_finalize_advanced_merge()` | merge_lane/gates.py | Post-advance success block: runs the equivalence + pyright gates, returns `MergeOutcome` |
| `_map_advance_failure()` | merge_lane/gates.py | `advance_main` failure-result → `MergeOutcome` mapping shared by both workers |
| `AUTO_CHAIN_GENERATIONS_ENABLED` | merge_lane/gates.py | γ2 auto-chain kill switch (module-level bool, default `False`); moved out of the worker, task 5036 |
| `_run_unscoped_typechecks()` | merge_lane/gates.py | Unscoped package-wide type-check runner behind `_check_post_merge_pyright`; moved out of the worker, task 5036 |
| `_POST_MERGE_PYRIGHT_MAX_DETAIL` | merge_lane/gates.py | Character cap on `PostMergePyrightResult.detail` |
| `_emit_merge_attempt()` | merge_lane/gates.py | `merge_attempt` event emitter shared by the gates and the worker; moved out of the worker, task 5036 |
| `_elapsed_ms()` | merge_lane/gates.py | Milliseconds since a `time.monotonic()` start value, or `None` |
| `_MAX_EVENT_EVIDENCE_ITEMS` | merge_lane/gates.py | Cap on evidence items carried on a `merge_attempt` event |

### 7.3 merge_lane/shadow.py — warm-vs-cold shadow-compare detective (MQ-refactor task γ)

The per-test result parsers, the persisted shadow-compare cadence state, and the warm-vs-cold
shadow-compare functions (PRD §10 invariant 6(b)) live in
`orchestrator/src/orchestrator/merge_lane/shadow.py` (task γ of
`plans/merge-queue-modularization-invariants-prd.md`; moved from `merge_shadow.py` by task 5036).
The module imports the verify-pool cluster (`build_merge_verify_spec` / `VerifyRunnerPool` /
`LocalRunner`) directly from `orchestrator/verify_runner.py` and the worker only under
`TYPE_CHECKING`, so there is no reach-back into the worker.

| Symbol | Location | Description |
|--------|----------|--------------|
| `ShadowCompareState` | merge_lane/shadow.py | Persisted cadence state (`merges_since_last_shadow`, `last_shadow_run_at`) |
| `ShadowCompareDiff` | merge_lane/shadow.py | Per-test divergence buckets between a warm and a cold verify run |
| `_NEXTEST_TEST_LINE_RE` | merge_lane/shadow.py | Regex matching cargo-nextest human-output per-test result lines |
| `_LIBTEST_TEST_LINE_RE` | merge_lane/shadow.py | Regex matching plain `cargo test` (libtest) per-test result lines |
| `_NEXTEST_SUMMARY_LINE_RE` | merge_lane/shadow.py | Regex matching the cargo-nextest `Summary [..] N tests run:` footer |
| `_classify_test_status()` | merge_lane/shadow.py | Map a raw nextest/libtest status token to `'pass'`/`'fail'`/`'inconclusive'` |
| `parse_per_test_results()` | merge_lane/shadow.py | Parse verify output into a per-test verdict map (nextest or libtest format) |
| `_nextest_reported_test_count()` | merge_lane/shadow.py | Sum of `N tests run:` counts across all Summary footer lines, or `None` |
| `diff_per_test_results()` | merge_lane/shadow.py | Compute the `ShadowCompareDiff` between a warm and a cold per-test result map |
| `_persistent_alarm_tests()` | merge_lane/shadow.py | Intersection of alarm-worthy test ids across two `ShadowCompareDiff`s (Option-B re-confirmation) |
| `_load_shadow_compare_state()` | merge_lane/shadow.py | Fail-safe JSON load of the persisted cadence state |
| `_save_shadow_compare_state()` | merge_lane/shadow.py | Persist the cadence state to JSON |
| `_shadow_compare_due()` | merge_lane/shadow.py | OR-cadence gate: every-N-merges leg OR nightly-timer leg |
| `_WARM_COLD_SHADOW_SENTINEL` | merge_lane/shadow.py | Dedup sentinel task_id for the divergence escalation |
| `_WARM_COLD_SHADOW_UNPARSEABLE_SENTINEL` | merge_lane/shadow.py | Dedup sentinel task_id for the fail-closed unparseable-format escalation |
| `_submit_shadow_divergence_escalation()` | merge_lane/shadow.py | Born-at-L2 critical escalation for a warm/cold divergence |
| `_alarm_warm_shadow_unparseable()` | merge_lane/shadow.py | Fail-closed born-at-L2 alarm when the warm verify output is unparseable despite tests having run |
| `_run_cold_shadow_verify()` | merge_lane/shadow.py | From-scratch cold verify of a landed merge commit in a throwaway worktree |
| `_run_shadow_compare()` | merge_lane/shadow.py | Detective control: cold-vs-warm compare with Option-B re-confirmation and alarm/parity-ok emission |
| `_maybe_schedule_shadow_compare()` | merge_lane/shadow.py | Non-blocking cadence-gated scheduler; spawns `_run_shadow_compare` off the serial lane |

### 7.4 merge_lane/drift.py — drift-check detective (MQ-refactor task γ)

The Lever-C drift-check runner and its land-hook cadence gate live in
`orchestrator/src/orchestrator/merge_lane/drift.py` (task γ; moved from `merge_drift.py` by task
5036), together with the module-level `_build_remote_runners` legacy-pool builder (formerly in the
worker).

**Correction to the step-3 plan prose:** despite both being off-serial-lane detective controls
spawned from the same `'done'`-land hook, `_run_drift_check` does **not** call
`_run_cold_shadow_verify` / `_run_shadow_compare` — drift-check and shadow-compare are
independent sibling detectives, not caller/callee. Both modules import the verify-pool cluster
(`build_merge_verify_spec` / `VerifyRunnerPool` / `LocalRunner`, from `orchestrator/verify_runner.py`)
directly; the worker is imported only under `TYPE_CHECKING`.

| Symbol | Location | Description |
|--------|----------|--------------|
| `_run_drift_check()` | merge_lane/drift.py | Drift detective: `DriftDetector.check` in a throwaway worktree against a 2-host (local + remote) pool |
| `_maybe_run_drift_check()` | merge_lane/drift.py | Cadence gate + off-serial-lane spawn, called immediately after `_maybe_schedule_shadow_compare` |
| `_build_remote_runners()` | merge_lane/drift.py | Builds the remote-only `RemoteRunner` list from operator config (Lever C); moved out of the worker, task 5036 |

### 7.5 merge_lane/liveness.py — startup liveness margin, verify-host alarms, persistent-worktree guards (MQ-refactor task γ)

**Open Q5 resolution:** three subsystems — the startup liveness-margin guard (heartbeat-floor
vs. reaper-window safety check), the verify-host-unreachable alarm/recovery helpers, and the
persistent warm-merge-verify-worktree serial-lane guards — are folded into one module as
"operational guards" rather than split into their own modules (plan.json design_decisions #1):
none is individually large, and all three gate/monitor worker-level operational health rather
than verify-parity detection (the shadow/drift detective family in `shadow.py` / `drift.py`).
The module is `orchestrator/src/orchestrator/merge_lane/liveness.py` (task 5036 moved it from
`merge_liveness.py`); every target in it is a SYNC function.

**Constants:** `TOUCH_MISS_TOLERANCE`, `INFLIGHT_MERGE_WORKTREE_LIVENESS_SECS`, `_HEARTBEAT_POLL_S`
and `_MERGE_AHEAD_BOUND` are all defined in `liveness.py` itself; the worker imports them from
here. The module imports nothing from the worker.

**Engine-constant default-argument hazard:** `liveness_secs` (on `check_merge_liveness_margin` /
`enforce_merge_liveness_margin`) and `merge_ahead_bound` (on
`enforce_persistent_worktree_serial_lane`) default to a `None` sentinel, resolved in-body to
`INFLIGHT_MERGE_WORKTREE_LIVENESS_SECS` / `_MERGE_AHEAD_BOUND` (effective defaults 10800 / 1) —
default values are evaluated at *def time*, so a bare-constant default would freeze the value a
test or config patches later.

| Symbol | Location | Description |
|--------|----------|--------------|
| `MergeLivenessAssessment` | merge_lane/liveness.py | Return value from `check_merge_liveness_margin` (heartbeat-floor vs. threshold, `safe` verdict) |
| `check_merge_liveness_margin()` | merge_lane/liveness.py | WARNING-only heartbeat-floor-vs-reaper-window assessment |
| `MergeLivenessConfigError` | merge_lane/liveness.py | Raised by `enforce_merge_liveness_margin` when the margin is unsafe |
| `enforce_merge_liveness_margin()` | merge_lane/liveness.py | Fail-closed wrapper: raises `MergeLivenessConfigError` when not safe |
| `PersistentWorktreeConfigError` | merge_lane/liveness.py | Raised by `enforce_persistent_worktree_serial_lane` when per-host in-flight count would exceed 1 |
| `_safety_valve_due()` | merge_lane/liveness.py | Periodic cold-verify safety-valve gate (every Nth verifying attempt, PRD §10 invariant 6) |
| `_VERIFY_HOST_UNREACHABLE_SENTINEL_PREFIX` | merge_lane/liveness.py | Per-host dedup sentinel prefix for unreachability alarms (task 1795) |
| `_MERGE_WORKER_LOOP_DIED_SENTINEL` | merge_lane/liveness.py | Sentinel task_id base for the merge-worker supervisor loop-death escalation |
| `_verify_host_unreachable_sentinel()` | merge_lane/liveness.py | Per-host dedup sentinel task_id for unreachability alarms |
| `_alarm_verify_host_unreachable()` | merge_lane/liveness.py | Dedup'd L1 escalation when a remote verify host is persistently unreachable |
| `_clear_verify_host_unreachable()` | merge_lane/liveness.py | Resolve every pending record on the host's sentinel on named `RecoveryEvidence`, then emit `verify_host_recovered` |
| `_acquire_warm_verify_worktree()` | merge_lane/liveness.py | Swap the ephemeral merge worktree for the persistent warm worktree (or the `_spec-` warm lane) |
| `enforce_persistent_worktree_serial_lane()` | merge_lane/liveness.py | Fail-closed startup guard: per-host in-flight verify count must not exceed 1 |
| `TOUCH_MISS_TOLERANCE` | merge_lane/liveness.py | Consecutive heartbeat ticks a live worker's `_merge-*` worktrees may miss before mtime ages into the reaper window (= 20); moved out of the worker, task 5036 |
| `INFLIGHT_MERGE_WORKTREE_LIVENESS_SECS` | merge_lane/liveness.py | The reaper's liveness window in seconds (= 10800); moved out of the worker, task 5036 |
| `_HEARTBEAT_POLL_S` | merge_lane/liveness.py | How often the worker heartbeat loop wakes (30.0 s); moved out of the worker, task 5036 |
| `_MERGE_AHEAD_BOUND` | merge_lane/liveness.py | Max counted (non-speculative, non-train) items in the verifier queue at once (= 1; Mechanism 1, task 1646); moved out of the worker, task 5036 |

### 7.6 suffix_graph.py — SuffixConflictTracker (conflict graph + bounce state) (MQ-refactor task δ)

The two-layer suffix-conflict machinery — the `SuffixConflictGraph` immutable conflict-graph
dataclass and its `EMPTY_SUFFIX_CONFLICT_GRAPH` sentinel — were extracted verbatim, and a NEW
`SuffixConflictTracker` class that owns the state (`graph` / `signature` / `last_known_main_sha` /
`bounce_registry`) and logic (`recompute()` / `bounce_conflicting_suffix_items()`) was added, into
`orchestrator/src/orchestrator/suffix_graph.py` (task δ of `plans/merge-queue-modularization-invariants-prd.md`).
This module stayed OUTSIDE the `orchestrator/merge_lane/` package (task 5036).

Unlike α–γ's pure function/type extractions, this module also introduces a NEW owning class.
`SuffixConflictTracker` takes five narrow re-reading accessor callables — `git_ops`,
`lane_buffers`, `frozen_requests`, `frozen_prefix_tip`, `retire_item` — instead of a worker
reference, so it is fully unit-testable without a `SpeculativeMergeWorker`. A bounce escalation
removes the request from the lane buffer it was found in and retires it from the worker's
lifecycle registry through the required `retire_item` (wired to
`SpeculativeMergeWorker._retire_item`) before resolving it `blocked`, so it never lingers in the
census as queued. Since task 5305 the one instance is owned by `MergeIntake`
(`merge_lane/intake_buffers.py`, §7.8), beside the lane buffers it reads. The intake exposes the
tracker's state as read-only properties (`suffix_conflict_graph`, `suffix_conflict_signature`,
`last_known_main_sha`, `bounce_registry`), plus `note_main_sha()` and the two thin async methods
`recompute_suffix_conflict_graph()` and `bounce_conflicting_suffix_items()`.

**Reach-back convention:** `MERGE_LANES` is a module-top import from `merge_lane/intake.py`, which
loads neither the worker nor `suffix_graph.py`. The two tracker methods resolve the two
worker-resident constants they read, `MERGE_BOUNCE_CAP` and `NEEDS_REBASE_REASON_PREFIX` (both in
`merge_lane/worker.py`), through a function-local deferred import (`_worker_constants()`). This keeps
`suffix_graph.py` free of any top-level import of the worker, which would be a cycle, since the
worker imports this module.

| Symbol | Location | Description |
|--------|----------|--------------|
| `SuffixConflictGraph` | suffix_graph.py | Immutable conflict graph over the unfrozen suffix (moved verbatim from the monolith, now `merge_lane/worker.py`) |
| `EMPTY_SUFFIX_CONFLICT_GRAPH` | suffix_graph.py | Sentinel empty `SuffixConflictGraph` for the default/zero-suffix case (moved verbatim) |
| `SuffixConflictTracker` | suffix_graph.py | Owns `graph` / `signature` / `last_known_main_sha` / `bounce_registry`; constructed with `git_ops`/`lane_buffers`/`frozen_requests`/`frozen_prefix_tip`/`retire_item` callables |
| `SuffixConflictTracker.recompute()` | suffix_graph.py | Recompute and store the conflict graph over the unfrozen suffix (debounced, fail-open); `MergeIntake.recompute_suffix_conflict_graph()` delegates here |
| `SuffixConflictTracker.bounce_conflicting_suffix_items()` | suffix_graph.py | Graph-time disk-free bounce of the younger conflicting item (cap/escalation/TOCTOU); an escalation retires the item via `retire_item`; `MergeIntake.bounce_conflicting_suffix_items()` delegates here |

### 7.7 MergeWorker retirement — one merge worker, in production and in the tests (MQ-refactor task ν, merge-lane-quality δ)

The legacy serial `MergeWorker` — the single-coroutine worker with no lane-priority ordering
that predated the two-layer model — was retired from `orchestrator/src/orchestrator/merge_lane/worker.py` (then `merge_queue.py`)
by task ν of `plans/merge-queue-modularization-invariants-prd.md` (R7b). `SpeculativeMergeWorker`,
exported as `orchestrator.merge_lane.MergeLane`, is the sole merge worker.

R7b kept a frozen test-local copy of the serial class so the ~89 tests built on it kept running.
Task 5034 (`plans/merge-lane-quality-prd.md` task δ, decision 4: a fallback that is never
exercised is not a fallback) discarded that copy and re-homed the behaviours those tests checked
onto the production lane, driven through `orchestrator/tests/_merge_lane_fakes.py`
(`make_lane`, `merge_through_lane`, `FakeVerifier`). Behaviour that only the serial copy had —
the `_urgent` front-of-queue CAS re-enqueue, `_dequeue`/`_process` — went with it.
`orchestrator/tests/test_merge_worker_retired.py` pins that no `MergeWorker` class is defined in
production or anywhere under `orchestrator/tests`.

The shared pipeline pieces the serial worker used were never worker-specific, and remain:
`classify_and_merge()` (§7, task κ/1995), `_do_train_merge()` with its `_TrainMergeHost`
Protocol (the narrow statement of what the train pipeline touches), `merge_lane/post_merge_verify.py::run_post_merge_verify` (moved by task 5040, §7.9),
`_finalize_advanced_merge()`, `_map_advance_failure()`, `_emit_merge_queued()` (now in
`merge_lane/intake.py`), `_HALT_ADVANCE_RESULTS` and the lane halt state, now `HaltState` in
`merge_lane/halt.py`, which the worker composes (task 5305).


### 7.8 merge_lane/intake.py, intake_buffers.py and tip_relation.py — the request door and the merger's buffers (merge-lane-quality θ and ι, task 5305)

Task 5305 moved three concerns out of `merge_lane/worker.py`, and none of the three modules
imports the worker:

- `intake.py` is the caller-side request door. It holds the request entry points and the
  decomposed coalesce gate.
- `intake_buffers.py` holds `MergeIntake`, the merger-side sole writer of the lane buffers, the
  redispatch park and the suffix-conflict tracker. The worker composes one, hands it re-reading
  ports, and asks it for every buffer and park change. It is a separate module from `intake.py`
  so both stay under the 1500-line new-file ceiling (esc-5305-1).
- `tip_relation.py` holds the C3 tip-relation decisions that coalesce consults.

`train_selection.py` holds train-member selection by changed line ranges. It moved down from
`workflow.py`, so the worker no longer imports the workflow.

`halt.py::HaltState` owns the lane and operator halt state, and the worker keeps its public halt
API as one-statement delegators.

| Symbol | Location | Description |
|--------|----------|--------------|
| `enqueue_merge_request()` / `register_and_enqueue_merge_request()` | merge_lane/intake.py | Enqueue a request and emit `merge_queued`; the workflow-path variant first registers the branch in the in-flight registry |
| `coalesce_or_enqueue_merge_request()` | merge_lane/intake.py | De-dup gate for the `merge_request` MCP chokepoint, decomposed into named steps (registry fast path, C3 submit gate, disk scan, enqueue); façade-exported |
| `MERGE_LANES` / `normalize_lane()` | merge_lane/intake.py | Lane pick order (high → docs → normal; `docs` is queue-assigned, task 10996) and lane-name normalization |
| `_emit_merge_queued()` / `emit_merge_coalesced()` | merge_lane/intake.py | `merge_queued` / `merge_coalesced` event emitters |
| `select_train_members()` / `line_ranges_stackable()` | merge_lane/train_selection.py | Select a mutually-stackable train subset, capped at `max_members` (moved from `workflow.py`) |
| `MergeIntake` | merge_lane/intake_buffers.py | Sole writer of the lane buffers, the redispatch park and the `SuffixConflictTracker` |
| `IntakeLifecycle` | merge_lane/intake_buffers.py | Frozen port of the five lifecycle-registry operations the intake drives |
| `MergeIntake.buffer_owned_request()` | merge_lane/intake_buffers.py | Register at QUEUED, advance to LANE_BUFFERED, buffer and journal a fresh request; coalesces a re-entrant drain |
| `MergeIntake.drain_into_lanes()` | merge_lane/intake_buffers.py | Non-blocking queue drain; returns whether it consumed the shutdown sentinel |
| `MergeIntake.pop_next_pickable()` / `_aging_key()` | merge_lane/intake_buffers.py | The one pick from the lane buffers: lane priority, then the clique-minimal item by aging key |
| `MergeIntake.take_buffered()` / `restore_buffered()` | merge_lane/intake_buffers.py | δ chain-link walk: take a buffered link by task id, put it back at its exact slot |
| `MergeIntake.request_redispatch()` / `next_redispatch()` | merge_lane/intake_buffers.py | Park an item for re-dispatch (back, or front with `front=True`) and pop the next one |
| `MERGE_WORKER_SHUTDOWN_REASON` | merge_lane/intake_buffers.py | Shutdown reason whose `blocked` outcome keeps a request in the durable journal |
| `HaltState` | merge_lane/halt.py | Lane halts, their owners and the operator halt |
| `TipRelation` / `classify_tip_relation()` / `resolve_divergent()` | merge_lane/tip_relation.py | Topological relation of two branch tips (SAME / SUPERSET / SUBSET / DIVERGENT); a DIVERGENT pair is resolved by patch-id content comparison |
| `AttachAction` / `decide_attach_action()` / `resolve_attach_action()` | merge_lane/tip_relation.py | What a new submission for an already in-flight branch does (COALESCE / RESNAPSHOT / ATTACH_AND_CHAIN / ATTACH_CONTAINMENT) |
| `C3SubmitAction` / `decide_c3_submit_action()` | merge_lane/tip_relation.py | The SHA-sensitive `merge_request` submit-gate action (COALESCE / REPLACE / REJECT; PRD §4 C3) |
| `select_recovery_winner()` | merge_lane/tip_relation.py | Pick the descendant-most snapshot tip for recovery dedup |

### 7.9 The verify modules — hosts, post-merge verify, in-flight verify and the dispatcher (merge-lane-quality κ, task 5040)

Task 5040 moved the lane's verify execution out of `merge_lane/worker.py` into nine modules, and
none imports the worker. The concerns the dispatcher does not own reach it through the ports of
`dispatch_ports.py`, one concern each, built by the worker as callables that re-read its live
members.

| Module | Purpose |
|--------|---------|
| `merge_lane/host_quarantine.py` | `HostQuarantine`: which remote verify hosts are benched (RunnerUnavailable or verdict divergence), the re-probe that readmits them, and the operator clear. Sole owner of `_runner_unavailable` and `_runner_quarantine` |
| `merge_lane/main_health_probe.py` | Does a red verify fail the same way on bare main? `classify_main_health_red`, the deferred probe and its `preexisting_main_break` escalation |
| `merge_lane/retry_verify_env.py` | The narrowed env a failed-only infra-transient retry runs under |
| `merge_lane/post_merge_verify.py` | `run_post_merge_verify`: run one merge's verify and decide whether it may land |
| `merge_lane/verify_cross_check.py` | The land-time cross-check of a remote green on the local trust anchor; divergence quarantines the host and escalates |
| `merge_lane/verify_failure_outcome.py` | Turn a red post-merge verify into the blocked `MergeOutcome` it earns (`red_verify_outcome`, `verify_hit_enospc`) |
| `merge_lane/inflight_verify.py` | `InflightVerifyRun`: one dispatched item's verify on its held lease, polled for a verdict or one of the three mid-run abandonments (the interrupts live here), then settled |
| `merge_lane/verify_dispatch.py` | `VerifyDispatcher`: dispatch a merged item onto a free host, launch its in-flight verify, bind every post-merge verify to the lane context, run a parked gate's history leg; owns the verify tuning, attempt counts and the chain-invalidation flag |
| `merge_lane/dispatch_ports.py` | Request and entry custody `DispatchCustody` and the verify frontier `VerifyFrontier` (toward μ); `ChainPlanning`, `SpeculationPermits`, `DispatchRemerge` and `MainTip` (λ); the INV-3 dead-base ledger `DeadBases`; the merger's held base `MergerAnchor`; `DispatchWorktrees` (ν); `LeaseContention` (ξ); `LaneVerifyContext`, `VerifyRetryBudgets` |

Former worker symbols and their homes:

| Was | Now |
|-----|-----|
| `_run_post_merge_verify` | `merge_lane/post_merge_verify.py::run_post_merge_verify` |
| `_run_inflight_verify` | `merge_lane/verify_dispatch.py::VerifyDispatcher.run_inflight_verify`, running `merge_lane/inflight_verify.py::InflightVerifyRun` |
| `_dispatch_item` | `merge_lane/verify_dispatch.py::VerifyDispatcher.dispatch` |
| `_reprobe_quarantined_hosts` | `merge_lane/host_quarantine.py::HostQuarantine._reprobe_quarantined_hosts` |
| `_classify_main_health_red` | `merge_lane/main_health_probe.py::classify_main_health_red` |
| `_verify_hit_enospc` | `merge_lane/verify_failure_outcome.py::verify_hit_enospc` |

---

## 8. Greek→task-ID provenance table

| Greek | Task | Mechanism delivered |
|-------|------|---------------------|
| α | 1886 | `merge_first_enqueued_at` — write-once first-submission timestamp (aging priority, survives restart) |
| δ | 1889 | `SuffixConflictGraph` — in-memory conflict graph over the unfrozen suffix |
| ε | 1890 | Frozen-prefix / verify-frontier partition (`frozen_prefix()`, `frozen_prefix_tip()`, `check_frozen_prefix_invariant()`) |
| ζ | 1891 | Clique-scoped aging comparator (`_aging_key`, `_pop_next_pickable`) |
| η | 1892 | `needs_rebase` graph-time bounce (`_bounce_conflicting_suffix_items`, `NEEDS_REBASE_REASON_PREFIX`, `MERGE_BOUNCE_CAP`) |
| θ | 1893 | `NoLandingsCircuitBreaker` — no-landings auto-halt + L2-info escalation + auto-resume |
| ι | 1894 | Operator metrics (`retries_per_landing`, `drift_at_detection`, `landings_total`) |
| λ | 1895 | Integration gate + `two_layer_invariants()` — §5.3 invariant health surface |
| μ | 1896 | This documentation task (SKILL.md + design-doc companion) |
| ν | 1897 | Follow-on task (post-integration cleanup / companion) |
| — | 5302 | Frozen-prefix liveness (a vacated finalize head is not frozen); the I2 verify-base rule split out of `two_layer_invariants()` into the dispatch-time detector (`verify_base_divergences()`, L1 `merge_verify_base_divergence`) |

---

## 9. Gain model summary

The two-layer pipeline reduces the **loop gain G** of the merge-churn feedback spiral:

- **`needs_rebase` disk-free bounce** (η): conflicts caught at graph time before consuming a verify slot, reducing Δp (the per-failure coupling term).
- **Age-of-first-submission ordering** (ζ): the oldest, most-expensive-to-redo task gets priority within a conflict clique, improving p′ (retry success probability).
- **Frozen-prefix immutability** (ε): an in-flight verify is never disrupted, preventing wasted verify-slot churn.
- **No-landings circuit-breaker** (θ): stops the spiral before ENOSPC by halting dispatch when landing-rate ≈ 0 AND disk is falling.

Together: G < 1 (self-damping) under normal operating conditions.

---

## 10. Related work

- **Warm-lane Δp space-safety batch (1859–1861 / reify 4716–4719):** attacks Δp on the *task-dispatch* path (warm-lane disk-space gates before a task is dispatched).  Complementary to the merge-queue-path Δp attacked here; no shared seam between the two mitigations.
- **Merge-verify ENOSPC fail-soft (workflow.py `TRANSIENT_INFRA_REASON_PREFIX` branch → re-queue):** handles ENOSPC at the individual verify step by re-queuing as a transient infra failure.  This is a **separate symptom task** and is explicitly **out of scope** for the two-layer merge queue (PRD §10).  Referenced here for orientation; see the `TRANSIENT_INFRA_REASON_PREFIX` short-circuit branch in `workflow.py` for the implementation.
