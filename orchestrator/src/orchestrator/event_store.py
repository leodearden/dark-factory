"""Append-only SQLite event store for orchestrator observability.

Captures structured events throughout execution — agent invocations, phase
transitions, escalations, waste, and infrastructure events.  All writes are
fire-and-forget: failures are logged but never propagate to callers.

Modeled on fused-memory's WriteJournal pattern.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum, StrEnum, unique
from pathlib import Path
from typing import Any

from shared.sqlite_sync_base import CheckpointResult, apply_full_durability_pragmas_sync

logger = logging.getLogger(__name__)

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    run_id      TEXT    NOT NULL,
    task_id     TEXT,
    event_type  TEXT    NOT NULL,
    phase       TEXT,
    role        TEXT,
    data        TEXT    DEFAULT '{}',
    cost_usd    REAL,
    duration_ms INTEGER
);

CREATE INDEX IF NOT EXISTS idx_events_run  ON events(run_id);
CREATE INDEX IF NOT EXISTS idx_events_task ON events(run_id, task_id);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_ts   ON events(timestamp);
"""


class EventType(StrEnum):
    """Orchestrator event taxonomy."""

    # Agent invocations
    invocation_end = 'invocation_end'
    # Adaptive model routing (plans/adaptive-model-routing-prd.md, task γ) —
    # emitted once per LLM invocation by TaskWorkflow._invoke, immediately
    # after invocation_end.  Payload: the resolved model/effort/budget_usd/
    # max_turns, source_layer (which layer decided — e.g. 'config' or
    # 'policy_rule'), rule_id (the specific rule that fired, if any),
    # rejected (list of alternatives considered and turned down),
    # routing_tier (the current adaptive-retry tier counter),
    # inputs_digest (a stable hash of the salient resolution inputs), and
    # prompt_digest (64-hex, the role's constant prompt text, or null when it
    # cannot be computed, from
    # orchestrator/src/orchestrator/agents/prompt_digest.py::digest_for_role_or_none).  Pre-ε
    # this records a coarse approximation of source_layer/rule_id (only the
    # existing Rust-heuristic model upgrade is distinguishable from plain
    # config lookup); task ε swaps in the full RoutingDecision.
    routing_decision = 'routing_decision'

    # Workflow phases
    phase_enter = 'phase_enter'
    phase_exit = 'phase_exit'

    # Escalations
    escalation_created = 'escalation_created'
    escalation_resolved = 'escalation_resolved'
    # Stale-L0 strand swept at startup (task 3172, origin records esc-5189-7
    # pending 20h58m with a workflow parked on it vs esc-5685-1 pending ~90s).
    # Emitted by Harness._dismiss_stale_escalations, once per level-0 whose
    # pending age had already crossed the strand threshold when the restart
    # sweep closed it.  Keyed on the STRANDED escalation's REAL task_id so the
    # rows stay joinable against task_completed for that task.
    # data: {escalation_id, pending_secs, severity, workflow_blocked, category,
    #        agent_role, resolution_class}
    #
    # Why a dedicated member rather than a flag on escalation_resolved: the one
    # query this task exists to enable is "how many strands did this restart
    # destroy, and which" — a GROUP BY that must separate a strand from routine
    # restart noise.  `WHERE event_type = 'stale_l0_strand_dismissed'` answers
    # it directly; a json_extract discriminator over every resolution would not.
    stale_l0_strand_dismissed = 'stale_l0_strand_dismissed'
    # One info-severity L0 was dispositioned by the router or the reviewer leg
    # (plans/info-l0-disposition-router-prd.md D11).  The escalation record is
    # the fact's home; this row is telemetry naming it, keyed on the subject's
    # REAL task_id (a reviewer-leg row on the reviewing task's, which is the
    # subject's own whenever the disposition is applied).
    # data: {escalation_id, class, by, exit_kind, ticket, task_id, decided_at}
    #   class: the escalation.disposition class written (a RESOLUTION_CLASSES
    #   member when the record closed); by: the dispositioning actor;
    #   exit_kind: an escalation.disposition.ExitKind value, or null for a
    #   reviewer-leg disposition, which is made at no exit; ticket: the
    #   curator ticket id, or null; decided_at: ISO-8601 UTC.
    info_l0_dispositioned = 'info_l0_dispositioned'
    # A briefing carried the task's escalation rulings (task 4764).  Producer:
    # orchestrator/workflow.py::TaskWorkflow._record_rulings_briefed, once per
    # build that found any and, for a review round, which reads the rulings
    # once, once per reviewer briefed; the role column is the briefed role.
    # data: {escalation_ids, since}
    #   escalation_ids: the rulings listed, oldest first; since: the ISO-8601
    #   plan-confirmation cutoff they were selected after, or null for every ruling.
    escalation_rulings_briefed = 'escalation_rulings_briefed'

    # Waste detection
    waste_detected = 'waste_detected'

    # Infrastructure
    cap_hit = 'cap_hit'
    lock_acquired = 'lock_acquired'
    lock_released = 'lock_released'
    # A recovered merge request's task holds less than its journalled keys after
    # orchestrator/src/orchestrator/recovered_merge_holds.py::RecoveredMergeHolds.restore.
    # data: {request_id, cause (HoldShortfall there), restored: [keys],
    # unheld: [keys] (empty when underivable), blockers: [{module, owner, kind}],
    # error: repr of what failed, or None}
    recovered_merge_hold_incomplete = 'recovered_merge_hold_incomplete'
    # Durable persist of the plan-tightened lock set on the success branch of
    # handle_blast_radius_expansion. Payload: {files, released, acquired,
    # persisted: bool}. Complements lock_released (reason='plan_refinement')
    # by evidencing the DURABLE write; persisted=False means the in-memory
    # narrowing applied but the metadata write failed (non-critical).
    set_to_plan = 'set_to_plan'
    # A writer's scope moving past its declared files, one row per boundary
    # that had something to apply; the row's phase is the workflow phase the
    # boundary ran in.  Payload: {reason, boundary, role, iteration,
    # requested, acquired, contested: {path: holder}}.  The reasons and the
    # boundary kinds live in orchestrator/src/orchestrator/scope_drift.py
    # (ScopeDriftReason, ScopeBoundary); task 4371 adds its own reason there.
    scope_drift = 'scope_drift'
    # Declared-vs-landed at done, from
    # orchestrator/src/orchestrator/workflow.py::TaskWorkflow._stamp_landed_scope.
    # One row per done-time reconcile of a MEASURED merge diff.  data:
    # {merge_sha, landed, plan_files: BASIS | null, metadata_files: BASIS | null}
    # where BASIS is {declared, undeclared, undelivered}.  plan_files: plan.json
    # files as held at done (architect declaration plus steward scope grants;
    # the census basis), null when no plan was loaded.  metadata_files: the
    # last-persisted metadata.files this reconcile overwrites, null when the
    # backend read failed.  Coverage rule:
    # orchestrator/src/orchestrator/merge_lane/gates.py::declaration_coverage
    # (no rename arm).  Reading the series: docs/landed-scope-diff.md.
    landed_scope_diff = 'landed_scope_diff'
    # A task's declared scope against what its merge landed, from
    # orchestrator/src/orchestrator/declared_scope_outcome.py.  One row per
    # done-time reconcile of a MEASURED merge diff, beside landed_scope_diff.
    # data: {band, files_at_stamp, files_post_plan, files_landed, lines_total,
    # lines_nontest}.  band/files_at_stamp: metadata.declared_scope, null when
    # unstamped or unparseable (never 'undeclared').  files_post_plan: the
    # metadata.files count this reconcile overwrites, null when the backend
    # read failed.  lines_*: added+deleted lines of merge_sha^1..merge_sha,
    # null (never 0) when git fails.  Reader: θ.
    declared_scope_outcome = 'declared_scope_outcome'
    merge_attempt = 'merge_attempt'
    # The merge worker's POST-rebase verify verdict (task_id-keyed).  data:
    # {runner, merge_sha, passed, duration_ms, attempt, depth, speculative}
    # (depth/speculative always-present, None when absent — task 2340;
    # duration_ms, the dispatch wall time in ms, rides in data ONLY: the
    # events.duration_ms column stays NULL for this type), PLUS
    # two always-present retry-scope keys (task 2837, PRD verify-retry-
    # failed-only D5) derived from spec.verify_env — the D2 failed-only retry
    # contract the orchestrator ITSELF built and shipped to reify, NOT a reify
    # stdout marker:
    #   retry_scope        None | 'failed_only'.  None is unambiguously a full
    #                      green gate; 'failed_only' is a D2-narrowed retry.
    #   retry_subset_sizes None (full/legacy verify) | the per-suite subset
    #                      sizes {run_all, gui, nextest_debug, nextest_release}
    #                      (nextest_* are None if their filter file is absent/
    #                      unreadable — INV-2 honest degrade, never a crash).
    # Both keys are ALWAYS present (None when not narrowed) so the survey's
    # runtime mining (milestone 5254) reads a uniform data.get('retry_scope')
    # and can NEVER miscount a narrowed retry as a full green gate.
    # PLUS one always-present deep merge-ahead key (task 3185, PRD γ):
    #   chain_items  int, ALWAYS >= 1, NEVER None.  The count, in CHAIN-ITEM
    #                units, of the items contained in the tree this verify
    #                actually exercised: the dispatching item is chain item #1
    #                and each chained successor actually built adds one.
    #                1 = an ordinary single-item verify (head or
    #                adjacent speculative); >= 2 = a deep merge-ahead tip
    #                verify covering that many stacked items.
    #                DELIBERATELY FRONTIER-INDEPENDENT: an ordinary adjacent
    #                speculative verify is 1 no matter how many other verifies
    #                are in flight ahead of it (that height is `depth`'s job,
    #                below), so under the shipped merge_deep.chain_cap=0 kill
    #                switch NOTHING can emit >= 2.  That is precisely what
    #                scripts/merge-deep-canary-predicate.sh:84 depends on --
    #                it classifies a deep verify as `chain_items >= 2`, and
    #                that expression is both ζ's "first deep verify observed"
    #                deploy signal and η1's deep-fail-rate DENOMINATOR.  A
    #                frontier-inclusive reading would fire it on day one and
    #                count rounds that chained nothing.  The floor is 1
    #                rather than 0/None because every merge verify exercises
    #                at least the item it was created for, so there is no
    #                "absent" state to represent -- which is what lets a
    #                reader treat data['chain_items'] as unconditionally
    #                present and lets the deep-canary predicate count deep
    #                verifies as `chain_items >= 2`.
    #                SUPERSEDES reliance on `depth` as a depth signal: a
    #                firing speculation probe (task 2359) relabels `depth`
    #                into an attribution fact about a stack that was never
    #                verified (see ProbePlacement's known-limitation note), so
    #                probe-era `depth` values are excluded from calibration.
    #                `chain_items` is derived from the tree that actually ran
    #                and carries no such caveat.  PRD OQ#4 (task 3188 ε):
    #                `depth` keeps being emitted alongside `chain_items` for
    #                one release and task 4767 retires it; where both are
    #                present `chain_items` is authoritative, and a `depth`-only
    #                row is counted by
    #                orchestrator/src/orchestrator/chain_telemetry.py::_is_legacy_deep_label,
    #                never bucketed.
    # PLUS its always-present-but-NULLABLE companion (task 3185 amend,
    # reviewer_comprehensive performance):
    #   chain_build_ms  int | None.  Wall-clock milliseconds the deep chain
    #                build that produced this verify's tree cost.  None
    #                whenever no chain was built -- i.e. on every event with
    #                chain_items == 1, which under the shipped chain_cap=0
    #                kill switch is EVERY event.  Non-None therefore implies
    #                chain_items >= 2, and the two fields are read together.
    #                Nullable where chain_items is not, and correctly so: a
    #                verify that chained nothing paid no build, so there IS a
    #                genuine "absent" state here and 0 would be a lie rather
    #                than an absence (whereas every verify exercises at least
    #                one item, so chain_items has no absent state at all).
    #                WHY IT EXISTS: the chain is built inside the dispatched
    #                item's verify task (task 7824), on that verify's host
    #                lease, before its tip verify starts.  That is BUILD time,
    #                not verify time, and the PRD's whole justification for
    #                deep merge-ahead is throughput, so the cost must be
    #                measurable on its own; η1 reads it alongside drain-time
    #                for exactly that attribution.  Measured by
    #                _build_deep_chain, not by build_chain, so it covers the
    #                whole build: lane acquisition, the sequential merges, and
    #                the asyncio.timeout wrapper's overhead.
    # PLUS three always-present, nullable keys (task 5651): plan_hash,
    # cache_mode and units, defined by
    # orchestrator/src/orchestrator/verify_evidence.py::verify_event_fields.
    # PLUS two always-present, nullable keys (task 8523): runner_reason (why
    # the verify ran on that host) and base_relation (what the merge was built
    # on); vocabulary in orchestrator/src/orchestrator/merge_verify_facts.py,
    # rationale in plans/merge-lane-policy-prd.md D10.
    # PLUS chain_request_ids / chain_task_ids (task 9908): the requests the
    # verify covers as built, dispatching one first; absent where unknown
    # (trains, shadow and solo-attribution verifies). Built by
    # orchestrator/src/orchestrator/merge_pool_facts.py::with_chain_members.
    # PLUS chain_depth_reason (task 8528): always present, null when the
    # dispatch never consulted the deep policy (kill switch, not
    # chain-eligible, a task marked to verify un-chained, or a non-dispatch
    # emitter such as shadow, the history leg or a train re-verify);
    # otherwise the wire shape of
    # orchestrator/src/orchestrator/merge_verify_facts.py::ChainDepthReason.wire.
    merge_verify = 'merge_verify'
    # The merge lane cancelled a still-running merge verify (task 8523).
    # task_id-keyed, phase='merge'; emitted by
    # orchestrator/src/orchestrator/merge_lane/worker.py::
    # SpeculativeMergeWorker._teardown_verify_task.  data {elapsed_ms, fraction,
    # cause, host} per orchestrator/src/orchestrator/merge_lane/
    # verify_cancellation.py::merge_verify_cancelled_data: elapsed from the
    # entry's dispatch; fraction against the host's rolling median completed
    # verify, null until that host has completed one in this process.
    merge_verify_cancelled = 'merge_verify_cancelled'
    # A merge-role scoped-verify red that the isolated-rerun-confirm gate
    # (verify.apply_merge_flake_suppression, PRD task α) demonstrated was a
    # CPU-starvation flake and suppressed so the merge could proceed.
    # task_id-keyed; data carries {node_ids: list[str], merge_sha: str,
    # measured_at: ISO-8601 str} — the suppressed pytest node-ids, the merge
    # commit whose verify was suppressed, and when the suppression was decided.
    merge_flake_suppressed = 'merge_flake_suppressed'
    # One row per flake-debt resolution pass, zero-row passes included, so an hour
    # with no row means the service is not running.  Producer:
    # harness.py::Harness._run_flake_debt_resolution_pass; data:
    # flake_debt_drain.py::ResolutionPassReport.event_data.
    flake_debt_resolution_pass = 'flake_debt_resolution_pass'
    # One firing of Abort trigger 3 (no in-flight verify progress for a full
    # budget) in orchestrator/src/orchestrator/merge_lane/inflight_verify.py::
    # InflightVerifyRun._abort_no_progress, requeue and cap-out alike.
    # task_id-keyed, phase='merge'; data is defined by
    # orchestrator/src/orchestrator/merge_lane/no_progress_abort.py::
    # NoProgressAbort.event_data.
    merge_verify_progress_abort = 'merge_verify_progress_abort'
    # One decision of the post-rebase re-verify gate, skip and fire alike,
    # written before any re-verify runs. task_id-keyed, phase='merge'; data is
    # defined by orchestrator/src/orchestrator/merge_lane/reverify_gate_decision.py::
    # ReverifyGateDecision.event_data. A fire's verdict is the merge_verify row
    # with the same task_id and merge_sha.
    merge_reverify_gate = 'merge_reverify_gate'
    # The branch's OWN verify verdict at its tip, before any merge onto main —
    # distinct from merge_verify, the merge worker's verify of the branch
    # merged onto CURRENT main.  task_id-keyed; data is defined by
    # orchestrator/src/orchestrator/verify_evidence.py::workflow_verify_event_data,
    # and VerifySite there names every emitting site and what each reader
    # makes of its rows.  A 2752 checkpoint hit emits
    # phase_skipped(verify, reason='durable_verified_green') INSTEAD of this
    # row.  A non-orchestrator path (/merge-queue, /unblock, /do) emits it only
    # through merge_request(verified_green=True); without that vouch it is
    # absent, honestly, and the I5 branch-green fact
    # (orchestrator/src/orchestrator/merge_lane/disposition.py::
    # _branch_pre_merge_verify_green) degrades to INDETERMINATE by design.
    workflow_verify = 'workflow_verify'
    # Client-feed θ (plans/client-feed-prd.md §4 decision 16). Producer:
    # orchestrator/src/orchestrator/workflow.py::TaskWorkflow._emit_review_completed; data:
    # orchestrator/src/orchestrator/review_outcome.py::review_completed_payload.
    review_completed = 'review_completed'
    # Local-vs-remote verdict AGREEMENT.  THREE producers emit this member with
    # deliberately DIFFERENT data shapes — read the producer before the payload:
    #   - verify_runner.DriftDetector.check (the off-lane drift detective) emits
    #     {merge_sha, local_runner, remote_runner, passed, local_category,
    #     remote_category}.  The two *_category keys are ALWAYS present, carrying
    #     '' for a clean arm, so a consumer never has to tell an absent key apart
    #     from a clean result.  A non-empty value such as 'merge_flake_suppressed'
    #     marks an arm whose green came from a flake-suppression rerun
    #     (verify.apply_merge_flake_suppression) rather than a clean first pass —
    #     i.e. the two hosts agreed, but one of them only agreed on a retry.
    #   - merge_queue's land-time remote-green cross-check emits the same first
    #     four keys WITHOUT the categories.
    #   - merge_shadow's warm/cold compare emits a wholly different
    #     {merge_commit, shadow_compare, warm_test_count, cold_test_count}.
    verdict_parity_ok = 'verdict_parity_ok'
    # A due drift check could not acquire both host slots within its settle
    # window, or a warm lane where a pool is configured, so it ran nothing and
    # re-arms for the next landing.  Producer:
    # merge_lane/drift.py::_run_drift_check.  Payload {merge_sha,
    # consecutive_deferrals, hosts, cause, detail}, hosts being
    # HostAllocator.host_states(), cause a DriftDeferralCause value and detail
    # the cause's own report (why no warm lane could be seeded), else null.
    drift_check_deferred = 'drift_check_deferred'
    # Land-time remote-green cross-check (task 2822, fix b) telemetry. The
    # AGREE case reuses verdict_parity_ok above; these two give the divergence
    # and local-infra-inconclusive outcomes their own auditable types.
    # verify_cross_check_mismatch: remote PASS vs local trust-anchor FAIL — the
    # land is withheld (fail-closed), the remote runner quarantined, and a
    # blocking escalation filed. verify_cross_check_inconclusive: the local
    # cross-check runner was unavailable (RunnerUnavailable) so the remote green
    # is trusted (fail-safe) — the land proceeds but the skipped second opinion
    # is recorded.
    verify_cross_check_mismatch = 'verify_cross_check_mismatch'
    verify_cross_check_inconclusive = 'verify_cross_check_inconclusive'
    # Host-ENVIRONMENT parity at the drift-check cadence (task 4537, Lever C).
    # Sibling of verdict_parity_ok above, and deliberately NOT folded into it:
    # verdict_parity_ok says the two hosts reached the same verdict, which two
    # hosts running different tool versions do on almost every commit — right
    # up until the one where they don't.  These two say whether the hosts are
    # running the same TOOLS in the first place.
    #   verify_env_parity_ok: every compared probe matched.  Payload
    #     {local_runner, remote_runner, probe_keys: [str], dimensions: [str]}.
    #   verify_env_divergence: at least one probe differs.  Payload
    #     {local_runner, remote_runner, drift_dimensions: [str],
    #      diverging_probes: {key: {'local': str, 'remote': str}}} — both
    #     values are carried so an operator can read the skew straight off the
    #     event without re-probing either host.
    # Env divergence is a DETECTIVE control only: it alarms (one deduped L1)
    # and never quarantines, so a cosmetic probe difference cannot bench a
    # verify host.  Absent when verify_env_probes is [] (the shipped default).
    verify_env_parity_ok = 'verify_env_parity_ok'
    verify_env_divergence = 'verify_env_divergence'
    # data.queue_depth = depth-at-enqueue INCLUDING the newly-queued item
    # (CAS-retry: qsize()+len(urgent)+1; plain enqueue: qsize() after put)
    # PLUS the merge-pool facts of task 9908, always present and null when
    # unknown: orchestrator/src/orchestrator/merge_pool_facts.py::queued_request_fields.
    merge_queued = 'merge_queued'
    # data.queue_depth = remaining depth AFTER removal (excludes the dequeued item)
    # PLUS the pick record of task 9908 (absent if recording failed): the
    # picked request's id, lane, tier and pin and what still waited, from
    # orchestrator/src/orchestrator/merge_pool_facts.py::PickRecords.
    merge_dequeued = 'merge_dequeued'
    merge_coalesced = 'merge_coalesced'
    # Periodic queue-depth heartbeat: emitted while items wait in the pipeline.
    # Queue-scoped (task_id=None). Payload: {depth, oldest_age_secs, head_of_line,
    # verify_in_progress}.  Closes the journalctl blind spot during long queue waits.
    merge_heartbeat = 'merge_heartbeat'
    # Emitted when a remote verify host becomes persistently unreachable (after
    # crossing the streak or time threshold).  Payload: {host, reason}.
    verify_host_unreachable = 'verify_host_unreachable'
    # Emitted when a previously-unreachable remote verify host passes health()
    # and is cleared back into the live pool.  Payload: {host, downtime_s}; a
    # host re-admitted from a skew bench adds quarantine_class='skew'.
    verify_host_recovered = 'verify_host_recovered'
    # Task 6565 (design D6): a remote verify host was benched in the 'skew'
    # class — reached, but it could not run the dispatcher's gate or gave no
    # usable verdict.  Emitted by the merge worker on every such bench.
    # Payload: {host, kind, reason, sticky, code_sha, identity} where identity
    # is GateIdentityPair.to_wire() or null.
    verify_host_skew = 'verify_host_skew'
    # A verify wanted a warm lane and built cold (task 11488). Payload: cold_fallback.py::ColdFallback.event_data.
    cold_build_fallback = 'cold_build_fallback'
    # Emitted from enqueue_merge_request's terminal done-callback when a
    # MergeRequest future reaches its final state (resolved, cancelled, or
    # exception).  Payload shape: {request_id, branch, state, snapshot_tip,
    # merge_sha, superseded_by, generation, reason, landed_via_chain,
    # absorbed_request_ids, queue_to_land_secs, vouching_request_id,
    # vouching_merge_sha, vouching_host}.  state
    # is one of MergeOutcome.status values, 'abandoned' (cancelled future), or
    # 'error' (unexpected exception).  landed_via_chain is 1 on an item landed
    # by a deep merge-ahead chain walk and None otherwise (task 3186 δ); it is
    # what scripts/merge-deep-canary-predicate.sh sums for its items-landed-
    # per-deep-verify statistic.  (superseded_by/generation/reason had been
    # emitted but undocumented here; listed now rather than left stale.)
    # queue_to_land_secs (task 8523) is seconds on the monotonic clock from
    # this request's own enqueue to its finalize, present on every state;
    # readers filter state='done'.  The three vouching_* keys (task 7810) name
    # the verify a request landed on -- its request, verified commit and host
    # -- and are null unless that verify was another request's, not its own.
    # The serializer is merge_lane/types.py::TerminalOutcomeRecord.merge_finalized_data.
    merge_finalized = 'merge_finalized'
    # Unconditional observability of the generic merge-blocked fall-through in
    # TaskWorkflow._submit_to_merge_queue.  Emitted BEFORE _mark_blocked and
    # ungated by has_open_l1, so `merge_finalized state=blocked` can never again
    # be followed by total silence when an unrelated open L1 suppresses the
    # escalation (task 2757; Reify 5120 RCA RC-2).  task_id-keyed; payload shape:
    # {reason, category, failure_category, cause_hint}.
    merge_blocked = 'merge_blocked'
    # One merge pre-verify screen run (task 7919); payload: merge_lane/screen.py::MergeScreen.
    merge_screen = 'merge_screen'
    # A resumed task branch whose HEAD does not merge cleanly onto main, found at
    # dispatch start before planning (task 7736).  Sole emit site:
    # orchestrator/src/orchestrator/workflow.py::TaskWorkflow._settle_conflicting_base,
    # once per such dispatch.  task_id-keyed.  data, written by
    # orchestrator/src/orchestrator/dispatch_base.py::BaseConflict.to_event_payload:
    #   {main_sha, head_sha, conflicted_paths, conflicted_paths_total,
    #    counterpart_task_ids}
    # in task 7302's ConflictEvidence spelling; counterpart_task_ids is [] because
    # the conflict is against main itself.
    dispatch_base_conflict = 'dispatch_base_conflict'
    # PRD merge-worktree-lifecycle-integrity §4 C4 (task 2930/η): the serial-lane
    # TRIPWIRE — a second concurrent LOCAL merge verify was dispatched while the
    # _MERGE_AHEAD_BOUND-derived per-host in-flight bound is 1.  DETECTION ONLY:
    # the dispatch is NOT blocked (C4: "no hard block"); this is the cheap net for
    # a request-identity leak of the task/5326 class (two journal entries for one
    # branch, both enqueued — 2026-07-22 12:10:26).  Sole emit site:
    # merge_liveness.alarm_serial_lane_breach, reached from
    # SpeculativeMergeWorker._inflight_append.  data:
    #   {local_inflight, per_host_bound, merge_ahead_bound, num_hosts,
    #    branch, request_id, host}
    # task_id = the dispatching item's task_id; phase = 'merge'.
    merge_serial_lane_breached = 'merge_serial_lane_breached'
    speculative_merge = 'speculative_merge'
    speculative_discard = 'speculative_discard'
    # Emitted by verify.run_scoped_verification when the merge gate (the
    # adoptable post-merge verdict path: role='merge' AND is_merge_verify=True)
    # would otherwise return a "nothing to run" TRIVIAL PASS — no source files,
    # empty existing_files (e.g. an ENOENT-clobbered worktree), or an empty
    # command set.  INV-1 (plans/merge-verdict-integrity-prd.md §1, §3.2)
    # forbids a no-evidence PASS from a merge-role verify: the would-be trivial
    # pass is ESCALATED to the project's full merge gate, or — if no full-gate
    # command exists — FAILs loud (VerifyResult category 'merge_no_evidence').
    # task_id-keyed; data carries {reason, resolution, measured_at}.  reason ∈
    # {no_source_files, empty_existing_files, empty_command_set}; resolution ∈
    # {full_gate, loud_fail}; measured_at is an ISO-8601 str.  Only the
    # dispatch-side LocalRunner threads an event_store, so the remote
    # in-worktree path is None-safe (correctness fix still applies; only the
    # event is dispatch-local, mirroring merge_flake_suppressed).
    trivial_pass_escalated = 'trivial_pass_escalated'
    # Task 5411: the merge gate a post-merge verify took, narrow or full, and what it ran
    # (docs/narrow-merge-gate.md). task_id-keyed; data carries {resolution, miss_reason,
    # miss_path, changed_paths, commands (None on the full gate), passed, base_sha, merge_sha}.
    merge_gate_resolution = 'merge_gate_resolution'
    # Task 10996: a docs-lane request whose own change was not docs-only, at the merge or on the
    # rebased tree, returned to the normal lane (docs/narrow-merge-gate.md). task_id-keyed; data
    # carries {request_id, branch, reason, path}.
    merge_docs_lane_returned = 'merge_docs_lane_returned'
    # Contract-currency (INV-2, plans/merge-verdict-integrity-prd.md §1, §3.1)
    # telemetry: a RemoteRunner's verdict is adoptable only if the remote ran
    # the dispatcher's own gate code.  Since task 6565 every remote verify runs
    # in an immutable gate checkout of the dispatcher's deployed sha
    # (RemoteRunner.ensure_gate).  Both are runner-scoped (task_id optional).
    #
    # runner_stale: emitted by RemoteRunner.ensure_gate when the remote had no
    # ready gate of the deployed sha and ensure-gate.sh had to build one.  data
    # carries {runner, local_head: the deployed sha, remote_head: the sha this
    # runner's previous successful ensure used, or null}.
    #
    # runner_synced: emitted when the remote was brought current with the
    # dispatcher — a gate checkout built for the deployed sha (right after
    # runner_stale, kind='gate_checkout'), the project checkout's main ref
    # mirror-forced after a non-fast-forward (kind='project_main_mirror'), or
    # the project checkout's tags force-mirrored after a plain tag push was
    # refused twice, the retry ruling out a ref-lock race between roles
    # (kind='project_tag_mirror'; from_head/to_head null, a tag set has no
    # single head).  data carries {runner, kind, from_head, to_head, forced};
    # forced is True on both project mirror arms and False on gate_checkout.
    runner_stale = 'runner_stale'
    runner_synced = 'runner_synced'
    # Task 6565 (design D1): the process's deployed sha is flagged — HEAD moved
    # while the wire path was being imported (indeterminate), or a tracked
    # wire-path file was dirty.  Emitted once at startup by
    # Harness._announce_deployed_sha; data is DeployedSha.to_wire():
    # {sha, indeterminate, dirty_wire_path}.  The remote gate stays in use.
    deployed_sha_indeterminate = 'deployed_sha_indeterminate'
    # INV-3 chain-intact enforcement (PRD plans/merge-verdict-integrity-prd.md
    # §3.7 new vocab).  Emitted whenever a verdict (PASS or FAIL) is VOIDED
    # because its verified tree no longer chains onto a still-live prefix — the
    # item's base_sha points at a dead commit (failed/ejected/superseded/
    # re-merged since verify dispatch).  A distinct type (not speculative_discard)
    # so the phantom-block-avoided signal is separately countable via the event
    # census.  data: {dead_link, reason ('chain_dead'), point ('dispatch'|'adoption'),
    # item_commit (the voided item's own merge commit), killer ({site, task_id}:
    # the DeadBaseSite and task whose lane event recorded dead_link dead, null
    # when unknown; vocabulary in merge_lane/dead_base_ledger.py, task 8523)}.
    verdict_voided = 'verdict_voided'

    # Task lifecycle
    task_started = 'task_started'
    # Payload: outcome, the seven counters, reason, block_phase and charter_class
    # (a shared/src/shared/quality_series/rows.py::CharterClass value, or null when
    # the block has no architect-stage class).
    task_completed = 'task_completed'

    # Zero-progress requeue backstop (task 3068, origin incident reify
    # esc-5556-1).  Emitted when a task has been burning dispatch slots with
    # nothing to show for it — a class the requeue cap cannot see by design;
    # see orchestrator/src/orchestrator/zero_progress_requeue.py (module
    # docstring) for why.  This event is its only telemetry.  Both are keyed on
    # the REAL task_id (the escalation uses a synthetic sentinel id, but the
    # events must stay joinable against task_completed).
    # data: {streak, threshold, span_seconds, reason, block_phase}
    zero_progress_requeue = 'zero_progress_requeue'
    # ...and its recovery half, emitted when the streak breaks and the filed
    # blocking L1 is auto-resolved.  data: {streak, resolved}
    zero_progress_requeue_recovered = 'zero_progress_requeue_recovered'

    # Warm-lane session resume (task γ, plans/warm-lane-session-resume-prd.md).
    # Emitted by the _run_slot eligibility guard, only when a recovered agent
    # session was present for the dispatched task:
    #   session_resume          — an eligible session was injected as --resume.
    #   session_resume_fallback — an ineligible session degraded to fresh
    #                             dispatch; data.reasons is a SORTED list of
    #                             EVERY reason it was ineligible, drawn from
    #                             {stale, capped, no_transcript, reseeded}.
    #   session_resume_capped   — resume_count reached max_resumes_per_task and
    #                             was the ONLY disqualifier; by-design
    #                             throttling of an otherwise healthy session,
    #                             degrades to fresh dispatch. A capped session
    #                             that ALSO failed freshness or corroboration
    #                             emits session_resume_fallback instead, with
    #                             `capped` still present in data.reasons — it
    #                             would not have resumed anyway, so counting it
    #                             as throttling would overstate that population.
    # (enabled=False degrades silently — no event.)
    #
    # Of the fallback reasons, `reseeded` is EXPECTED, not a failure (task
    # 3256): warm-lane acquire ALWAYS re-seeds a lane from base, wiping
    # <lane>/.task/ and the whole claude-config transcript store with it, so a
    # session adopted at boot routinely finds its store gone by re-dispatch. The
    # event is still emitted so the rate stays measurable (PRD open question 3 —
    # lane-collision rate is read off these reasons post-deploy). Which reasons
    # feed the fallback-storm streak is a SEPARATE question from which event is
    # emitted; the _run_slot guard's streak branch in harness.py is the answer.
    #
    # Ratio recipe: there is no separate "attempt" row — attempts are the SUM of
    # the three outcome events (session_resume + session_resume_fallback +
    # session_resume_capped) for a window, since the guard emits exactly one per
    # dispatch that carried a recovered session. Read the fallback RATE as a
    # ratio against that denominator rather than as an absolute count, and split
    # the numerator by json_extract(data, '$.reasons'). Because the list is
    # SORTED, that expression is a stable string and a plain GROUP BY 1 is a
    # CO-OCCURRENCE census — '["no_transcript","stale"]' is its own bucket,
    # distinct from '["stale"]' — with no json_each needed. (enabled=False emits
    # nothing, so a zero total means either no recovered sessions or the kill
    # switch.)
    #
    # TIME SPLIT — rows emitted BEFORE task 3728 carry a SCALAR '$.reason'
    # holding only the FIRST matching reason, and no '$.reasons' at all. A naive
    # lifetime query therefore mixes two code generations: '$.reasons' silently
    # skips every pre-change row, and '$.reason' silently skips every one after,
    # each returning a confident partial answer rather than an error. Bound any
    # query by ts, or coalesce the two fields deliberately — and do not compare
    # a pre-change reason census against a post-change one, because the older
    # generation UNDER-counts every reason that lost a first-match race.
    #
    # session_resume_fallback additionally carries `data.archive_available: bool`
    # (task 3727) on EVERY fallback — reseeded and genuine alike —
    # answering "was this session actually RECOVERABLE from the durable
    # transcript archive?", i.e. did its transcript survive outside the wiped
    # worktree. Query it as json_extract(data, '$.archive_available') alongside
    # the '$.reasons' split, so the fallback population can be cut into
    # recoverable vs genuinely lost.
    #
    # session_resume and session_resume_capped deliberately do NOT carry the
    # field, so the ratio recipe's DENOMINATOR above is unchanged — the
    # instrument was added to exactly one of the three outcome events.
    #
    # The rate this field exposes is a MEASUREMENT, not a target: it quantifies
    # a recoverable population that nothing yet acts on (INV-3
    # instrument-before-acting). Task 3619 will deliberately move it upward, so
    # a rising archive_available rate is that work landing, not a regression.
    session_resume = 'session_resume'
    session_resume_fallback = 'session_resume_fallback'
    session_resume_capped = 'session_resume_capped'

    # session_config_dir_ambiguous (task 3620) — the surviving worktree holds
    # config-dir candidates but NOT the one this session's transcript would be
    # in, so the recovered session cannot be corroborated at all.
    #
    # Emitted by orchestrator/src/orchestrator/harness.py::Harness._adopt_recovered_session,
    # at BOOT during crash recovery — NOT by the _run_slot dispatch guard that
    # emits the three events above. The config dir is DERIVED from the adopted
    # task id (the sole creator, shared/src/shared/config_dir.py::TaskConfigDir,
    # names it `claude-config-<task_id>`); when that derived dir is absent but
    # other `claude-config-*` dirs are present, the worktree belongs to some
    # other owner — e.g. the `claude-config-<task_id>-unblock` dir created by
    # orchestrator/src/orchestrator/dry_run_unblock.py::dry_run_unblock. Nothing
    # is stashed, so the ensuing dispatch is a GUARANTEED 'no_transcript'
    # fallback. Before this event that outcome was silent: the resolver stashed
    # a lexically-first candidate, the dispatch-time re-glob found no transcript
    # there, and the session degraded with zero operator signal.
    #
    # NOT part of the ratio recipe's denominator above, and this is the one
    # thing to get right when querying it — the same trap
    # session_resume_failed's own comment warns about, restated because this
    # member sits inside the family block. The three outcome events are one per
    # DISPATCH that carried a recovered session; this one is one per ADOPTION
    # that could not resolve. Adding it to that sum would mix populations
    # counted on different units and inflate the attempt count.
    #
    # Emitted IF AND ONLY IF candidates exist and the derived dir is absent. An
    # empty `.task/` — no `claude-config-*` at all — stays SILENT: that is
    # ABSENCE, not ambiguity, and it is the dominant recovered-session
    # population (warm-lane acquire always re-seeds a lane from base, wiping the
    # transcript store, which is why `reseeded` is a by-design fallback reason
    # above). Emitting there would fire on nearly every recovered lane and put
    # the most-expected outcome in the same bucket as a genuine defect. That
    # population is already instrumented at dispatch by
    # session_resume_fallback's '$.archive_available'.
    #
    # data: {expected, found, session_id, task_id} — `expected` the derived
    # path, `found` a SORTED list of every candidate path as a string so
    # json_extract(data, '$.found') is a stable group key (same discipline as
    # '$.reasons'), `session_id` the sidecar's session, `task_id` the adopted
    # key (also passed as the row's task_id, so it stays joinable).
    #
    # SQL: which derived path was missing, and what was there instead —
    #   SELECT json_extract(data, '$.expected'), json_extract(data, '$.found'),
    #          COUNT(*)
    #     FROM events WHERE event_type = 'session_config_dir_ambiguous'
    #    GROUP BY 1, 2;
    # A nonzero count is a definite lost resume with a definite cause, unlike a
    # fallback census — which is why it also files a deduped L1 (one open at a
    # time, under harness.py::Harness._CONFIG_DIR_AMBIGUOUS_SENTINEL) rather
    # than being counted against a storm threshold.
    #
    # It consequently does NOT feed the session-resume fallback-storm streak,
    # and that exclusion is STRUCTURAL rather than a carve-out: this is
    # detected at BOOT during adoption, while the streak is only ever touched
    # in the _run_slot DISPATCH guard — unlike the by-design `capped` case,
    # which sits inside that same guard block and therefore does need an
    # explicit branch. So config.fallback_storm_threshold has no effect here
    # and an ambiguity L1 appearing alone is not evidence of a resume storm.
    session_config_dir_ambiguous = 'session_config_dir_ambiguous'

    # session_resume_failed (task 3578) — an ARMED resume that then failed to
    # happen. It closes the population that was previously journal-only and
    # runs.db-INVISIBLE: an armed --resume whose transcript the CLI could not
    # resolve exits before it ever contacts the API, so none of the three
    # events above, and no cost or cap row, ever recorded that the session was
    # lost.
    #
    # WHICH PRODUCER ARMED IT is not what this used to say. The original text
    # read "a resume that was ADOPTED by the _run_slot guard above", and the
    # data says otherwise: measured 2026-09-16 against runs.db, all 10 rows are
    # stage='cli', spanning 2026-08-24..2026-09-15, and NOT ONE of their
    # session ids (or task ids) appears among the 8 session_resume rows the
    # guard has ever emitted — whose nearest neighbours in time, 2026-08-20 and
    # 2026-09-16, fall outside the failure span entirely. The only other writer
    # of TaskWorkflow._pending_resume_session_id is the IN-WORKFLOW
    # progress-timeout re-arm (workflow.py::TaskWorkflow, the re-arm beside the
    # progress-timeout handler), so that is what armed all ten.
    #
    # That is also why this population, and not the guard's, is dense enough to
    # carry an alarm — see the streak note below.
    #
    # THE INV-4 STORM STREAK'S SOLE GENUINE FEEDER since task ε/3733. Every
    # TaskWorkflow row here is also reported to Harness.note_resume_failed,
    # which subtracts the by-design carve-out and counts what is left as a
    # chained run. FEEDS the streak: stage='cli' from a task workflow — since
    # task 5579 that means the CLI rejected the armed session before any model
    # turn (the restore ran a phase earlier and is not what failed) — and
    # stage='pre_flight' with restore 'fault' or 'published'. Does NOT feed it:
    # restore 'disabled' (the kill switch) and 'miss' (the archive-COVERAGE
    # signal, which belongs on a RATE watch rather than a consecutive-run
    # detector) — harness.py::_BY_DESIGN_RESTORE_OUTCOMES — and steward rows
    # (data.role == 'steward'), which never reach Harness.note_resume_failed.
    # A restore outcome added later is GENUINE by default and must be added to
    # that constant to be exempted. No new EventType was introduced for the
    # feeder and no fourth term was added to the ratio denominator below: these
    # rows already ARE the population, and a second event would be a second
    # source of truth for one fact.
    #
    # NOT part of the ratio recipe's denominator above, and this is the one
    # thing to get right when querying it. The three events above are emitted by
    # the _run_slot guard, exactly once per DISPATCH that carried a recovered
    # session. This one is emitted by TaskWorkflow._invoke (and by the steward),
    # i.e. once per INVOCATION — and a single dispatch invokes several roles —
    # so adding it to that sum would compare populations counted on different
    # units and silently inflate the attempt count.
    #
    # data.stage splits the two ways an adopted resume dies:
    #   pre_flight — _invoke corroborated the session against the config dir it
    #                was about to export as CLAUDE_CONFIG_DIR, found no
    #                transcript there (and could not rehydrate one from the
    #                durable archive), and dispatched FRESH instead of arming a
    #                --resume the CLI would reject. data: {stage, session_id,
    #                role, restore} — `restore` is the rehydration OUTCOME, one
    #                of 'disabled' (session_resume.restore_from_archive off),
    #                'miss' (the archive genuinely holds no entry for that
    #                session and nothing else — the archive-COVERAGE signal),
    #                'fault' (the restore raised: archive-root composition OR
    #                the restore's own I/O, the latter reaching this arm only
    #                because _invoke calls the helper with strict=True — see
    #                the restore_outcome vocabulary comment in workflow.py) or
    #                'published' (restore claimed success yet the CLI-facing
    #                locator still cannot see it: pathological, unreachable by
    #                construction, counted rather than assumed away).
    #   cli        — the resume WAS armed and the CLI REJECTED it before any
    #                model turn (shared/cli_invoke.py::is_resume_rejected), so
    #                invoke_with_cap_retry retried fresh — a retry that may
    #                itself fail — and nothing else anywhere records the loss.
    #                data, built by cli_resume_failed_data:
    #                {stage, session_id, session_ids, role, fallbacks}, where
    #                `fallbacks` is AgentResult.resume_fallbacks — the count of
    #                fresh retries this one invocation had to make — and
    #                `session_ids` are the ids those retries dropped, oldest
    #                first (`session_id` is the first of them, i.e. the resume
    #                the orchestrator itself adopted). Emitted ONLY when _invoke
    #                armed the resume: the shared/ counter also increments for a
    #                resume its retry loop re-armed internally after a cap hit,
    #                which a plain fresh dispatch can reach, and counting those
    #                would inflate the ratio below past 1.
    #                A resumed run that ran turns and THEN ended non-success
    #                (the ended_awaiting_background downgrade, a budget kill) is
    #                a SURVIVING resume: it emits nothing here and reports
    #                note_resume_succeeded (task 5579). Rows written before 5579
    #                are contaminated by exactly that population: 0 of 25
    #                measured were rejections.
    #                The steward also emits stage='cli' rows, data.role ==
    #                'steward'. Those are live-continuation resumes, never
    #                adopted by the _run_slot guard and never fed to the INV-4
    #                streak, so exclude them from the ratio below.
    #
    # SQL split, alongside session_resume_fallback's '$.reasons' /
    # '$.archive_available' ones:
    #   SELECT json_extract(data, '$.stage') AS stage, COUNT(*)
    #     FROM events WHERE event_type = 'session_resume_failed'
    #    GROUP BY stage;
    # Read it, without the steward rows, against session_resume (the
    # adopted-resume count) rather than against the three-event sum: it answers
    # "of the resumes we decided to make, how many did not survive to the
    # agent?".
    session_resume_failed = 'session_resume_failed'

    # Boot reap of a zombie agent_session.json (plans/session-resume-eligibility-seam-prd.md
    # γ/D7), producer harness.py::Harness._reap_zombie_sidecars. One row per
    # cleared sidecar; data: {sidecar_path, task_id, owner_pid, age_secs, status}.
    sidecar_reaped = 'sidecar_reaped'
    # One row per boot scan, zero-reap boots included; data:
    # agent_session_reaper.py::ReapTally.event_data.
    sidecar_reap_summary = 'sidecar_reap_summary'

    # Scheduler fairness
    task_skipped = 'task_skipped'
    # Producer: scheduler.py::Scheduler._journal_age_resets, for each reset
    # age_anchors.py::AgeAnchors.observe returns.  Payload
    # {anchor: int, pending_since: str}: the max_id the task's age now counts
    # from, and the stamp whose change signalled the reset.  Emitted once per
    # applied reset; restoring that anchor at a later process start emits
    # nothing.
    age_anchor_reset = 'age_anchor_reset'
    # Producer of both: scheduler.py::Scheduler._complete_parks (semantics there).
    # Every emitted reservation_* event carries data.source in {pin, fairness}
    # (task 6040): an operator pin's reservation, or the automatic machinery's.
    # Pin-sourced installed / shadowed / install_blocked carry pin_order in
    # place of the tier fields (priority, preempted_by_priority): a pin rank
    # lies above every tier, so no tier describes it.
    reservation_installed = 'reservation_installed'
    reservation_install_blocked = 'reservation_install_blocked'
    # reservation_expired reasons: owner-state ones on scheduler.py::Scheduler._park_hold_refusal,
    # pin-phase ones on pin_reservation.py::PinReleaseReason.
    reservation_expired = 'reservation_expired'
    reservation_evicted = 'reservation_evicted'
    reservation_shadowed = 'reservation_shadowed'
    reservation_restored = 'reservation_restored'
    reservation_used = 'reservation_used'
    reservation_force_evicted = 'reservation_force_evicted'
    reservation_force_evict_refused = 'reservation_force_evict_refused'
    # A pinned task failed to take its module locks (task 6040).  Producer:
    # scheduler.py::Scheduler._phase_select_pins.  Payload: {task_id,
    # pin_order, head, blockers: [{module, owner, kind: held|parked}]}, with
    # the blockers named BEFORE the head's own reservation installs.  Emitted
    # when the pin becomes blocked, then at most once per
    # pin_blocked_emit_interval_secs while it stays blocked.
    pin_blocked = 'pin_blocked'
    # A dispatch candidate was refused its locks by parks alone, none of which
    # outranks it (task 6328).  Producer, and the one statement of the payload:
    # scheduler.py::Scheduler._note_park_refusal.  Emitted once the refusal has
    # lasted park_refused_emit_interval_secs, then at most once per that interval.
    park_refused = 'park_refused'
    # The starvation watchdog fired on a task (task 3821).  Producer, and the
    # one statement of the payload: scheduler.py::Scheduler._deliver_starvation_finding,
    # whose pin fields come from starvation_watchdog.py::PinOutcome.as_payload;
    # predicate in starvation_watchdog.py::classify.  Emitted once per firing
    # (deduped by the watchdog's escalated set, which survives restarts), and
    # once more when a firing the auto-pin cap turned away gets a slot.
    starvation_detected = 'starvation_detected'
    # Emitted once per acquire_next tick when the fused-memory task read
    # FAILED (distinct from a genuinely empty project) and the park-eviction
    # drain was therefore SKIPPED (fail-safe, survey finding C3).
    # Scheduler-scoped (task_id=None). Payload: {consecutive_failures}.
    park_eviction_deferred_fm_unavailable = 'park_eviction_deferred_fm_unavailable'
    scheduler_tier_cap_idle = 'scheduler_tier_cap_idle'
    # EASY-backfill admission through parks (task 3823 / scheduler-scoring PRD
    # C7).  Emitted when a candidate blocked ONLY by another task's park is
    # admitted through it because its predicted hold, times the configured
    # safety factor, fits inside the gap that park is provably still waiting
    # on.  Payload: {predicted_hold, safety_factor, admission_bound,
    # provable_assembly_delay, park_owners, modules}.
    #
    # Predicted AND (via park_backfill_overstay) realized are both recorded so
    # the modelled 7-9% overstay rate at safety x2.5
    # (plans/evidence/scheduler-scoring-2026-08-06/PARKING_MODEL_REPORT.md:254-255)
    # is MEASURED in production rather than assumed.  backfill_safety_factor
    # is green-tier reloadable precisely so that measurement can retune it.
    park_backfill_granted = 'park_backfill_granted'
    # The settlement of the above: emitted at release when a back-filled hold
    # ran LONGER than the bound its admission promised.  Payload:
    # {predicted_hold, safety_factor, admission_bound, realized_hold,
    # overstay_secs, park_owners, modules}.  Predicted and realized both ride
    # on the event on purpose — the comparison is the finding, and nobody
    # should have to reconstruct it from log lines.
    #
    # NOT emitted through _emit_lock_event: that chokepoint is contractually
    # the lock-event single writer and raises on any other event type.
    park_backfill_overstay = 'park_backfill_overstay'
    # Anchor-coverage arming gate (task 3819 / scheduler-scoring PRD D12, I-6).
    # Producer: scheduler.py::Scheduler._note_anchor_coverage, once per tick whose
    # share of candidates carrying a parseable metadata.pending_since is below
    # scoring.new_scoring_min_anchor_coverage — the whole tick then scores on
    # the legacy formula.  Scheduler-scoped (task_id=None).  Payload:
    # {coverage, threshold, candidates, with_anchor, consecutive_ticks}.
    scoring_anchor_coverage_low = 'scoring_anchor_coverage_low'

    # Scheduler priority overrides
    #
    # Pin-order observation contract (decided in task 1290):
    #
    # These events are observability-only and may lag OverrideStore / MCP
    # writes by one scheduler tick.  ``pin_queue_reordered`` fires ONLY on a
    # pure reorder (tasks already pinned shifting position via
    # reorder_pin_queue) and carries the complete new ordering in
    # ``data['new_order']``.  It is intentionally NOT emitted on pin add
    # (task_pinned) or remove (task_unpinned), since those events already
    # fully describe the change.
    #
    # Consumer strategies for current pin order:
    #   (i)  Event recomposition — task_pinned → append task_id;
    #        task_unpinned → remove task_id;
    #        pin_queue_reordered → replace list with new_order.
    #   (ii) Authoritative snapshot (preferred) — call
    #        OverrideStore.get_pin_queue(project_root) or read
    #        snapshot.pin_queue from the scheduler's public API directly.
    #
    # See also: _emit_override_diff_events docstring in scheduler.py
    # (producer side) for full rationale and example consumer code.
    priority_override_set = 'priority_override_set'
    priority_override_cleared = 'priority_override_cleared'
    task_pinned = 'task_pinned'
    task_unpinned = 'task_unpinned'
    pin_queue_reordered = 'pin_queue_reordered'

    # Scheduler park-and-stop pause (AFK hardening, task 1322).
    # scheduler_paused: emitted when Harness.pause_scheduler() is called
    #   (whether by the park-stop trip, a sibling cost-ceiling watcher, or a
    #   human operator).  Data payload: {reason, threshold, window_hours}.
    # scheduler_resumed: emitted when Harness.resume_scheduler() clears the pause.
    # scheduler_pause_restored: emitted on orchestrator restart when a persisted
    #   pause is loaded from runs.db.  Distinct from scheduler_paused so the
    #   event timeline self-documents cross-run continuity.  Data payload:
    #   {reason, pause_at, restored_from_run_id, reasserted, ewa_value,
    #   ewa_threshold, disposition}.  reasserted=false ends the pause (read by
    #   digest.py::repended_during_current_pause).
    scheduler_paused = 'scheduler_paused'
    scheduler_resumed = 'scheduler_resumed'
    scheduler_pause_restored = 'scheduler_pause_restored'
    # A resolution re-pended a task while dispatch is paused (task 5311).
    #   Emitted by Harness._flag_repend_while_paused; payload {escalation_id, pause_reason}.
    repend_while_paused = 'repend_while_paused'

    # Plan revalidation
    plan_revalidated = 'plan_revalidated'
    # Task 4031 — the revalidation branch found the plan's _task_text_fp absent or unequal to the
    #   task's current text; the Lever-B skip is declined and the architect told.
    #   data: {drift, plan_text_fp, task_text_fp, plan_session_id}
    plan_text_drift = 'plan_text_drift'
    # Task 4032 — a revalidated plan dropped a done step without a descope record or newly
    #   shared a done commit, and one remedy architect pass did not fix it; the prior plan is
    #   restored and the task takes the no-plan hold.
    #   data: DoneStepIntegrityVerdict.to_dict()
    done_step_integrity_refused = 'done_step_integrity_refused'

    # Config hot-reload (plans/config-hot-reload-prd.md, task beta) — emitted
    # by Harness.reload_config() on every call, success or failure. Data
    # payload = the full reload report: {reloaded, config_path, applied,
    # restart_required, unchanged, error}.
    config_reload = 'config_reload'

    # Plan salvaged — the architect CLI run reported failure (e.g. budget/turn
    # cap) but had already written a finalized, valid plan to disk; the
    # workflow uses that plan instead of discarding it and re-planning.
    plan_salvaged = 'plan_salvaged'

    # Architect merge-landing-desync exit (plans/architect-already-complete-
    # exits.md §β) — emitted once per `.task/ready_to_merge.json` report by
    # TaskWorkflow._handle_ready_to_merge_report, on BOTH dispositions, so the
    # decision is legible without scraping logs:
    #   accepted  → data: {decision: 'enqueued', tip, main_sha, request_id,
    #                      evidence}
    #   duplicate → data: {decision: 'duplicate', tip, main_sha, marker}
    #   rejected  → data: {decision: 'rejected', predicate: <name>,
    #                      measured: {...}}  — `predicate` names the FIRST
    #               desync predicate that failed and `measured` carries the
    #               first-hand values it was judged against.
    architect_desync_merge = 'architect_desync_merge'

    # Phase skipped — emitted when an optimistic-path optimisation
    # short-circuits a workflow phase (B: revalidation skipped on overlap=0;
    # C: full architect+implementer skipped via SIMPLE_TASK).
    phase_skipped = 'phase_skipped'

    # Auto-eval — original task's branch + worktree renamed and a sibling
    # redo task dispatched on the full-architect path so the optimistic
    # path's outcome can be ground-truthed against a baseline.
    auto_eval_dispatched = 'auto_eval_dispatched'

    # Retry cap — per-task REQUEUED counter exceeded; emitted once per
    # cap-exhaustion event by Scheduler.trigger_retry_cap_exhausted.
    retry_cap_exhausted = 'retry_cap_exhausted'

    # Reserve-now lifecycle — emitted when a reserve_now flag transitions
    # False→True (armed) or when parks are installed for a reserve_now task
    # and the flag is cleared (consumed).
    #
    # BREAKING RENAME (task 1230, commits 4d45eecd9b / deb8f426ab):
    # reserve_now_consumed replaced the former reserve-now short-circuit form
    # of reservation_installed (which used data.reason == 'reserve_now').
    # The two reservation events are discriminated by EVENT NAME, not a
    # 'reason' field:
    #   threshold-based install  → reservation_installed
    #                               data: {modules, skip_count, priority}
    #                               no 'reason' key — UNCHANGED by task 1230
    #   reserve-now short-circuit → reserve_now_consumed
    #                               data: {modules, priority}
    # Audit (task 1333): exhaustive repo search found ZERO in-repo consumers
    # that ever filtered reservation_installed by data.reason == 'reserve_now'.
    # Downstream consumers outside this repo must migrate; see CHANGELOG.md.
    # reserve_now_refused (task 6518): producer
    # scheduler.py::Scheduler._phase_reserve_now, when the owner fails the
    # park-hold predicate; the flag is consumed and nothing installs.  Data
    # {reason}, in the owner-state reservation_expired vocabulary documented
    # on scheduler.py::Scheduler._park_hold_refusal.
    reserve_now_armed = 'reserve_now_armed'
    reserve_now_consumed = 'reserve_now_consumed'
    reserve_now_refused = 'reserve_now_refused'

    # Worktree hygiene (Fix B/C) — emitted when an orphaned or identity-
    # mismatched worktree is relocated to the sibling ``-orphaned`` base
    # (quarantine, WIP preserved) or removed (reap, provably-empty/clean).
    worktree_quarantined = 'worktree_quarantined'
    worktree_reaped = 'worktree_reaped'

    # Train formation (β former — emitted when the former selects a train)
    train_formed = 'train_formed'

    # Atomic train lifecycle (PRD 13.7)
    train_started = 'train_started'
    train_member_deferred = 'train_member_deferred'
    train_merged = 'train_merged'
    train_derailed = 'train_derailed'
    # Retroactive coalescing pass (γ/1719): waiting singles merged into one train.
    # data keys: train_id, absorbed_request_ids, member_task_ids, tip_task_id,
    # ejected (stacking-conflict ejects), size.
    train_coalesced = 'train_coalesced'

    # Service lifecycle — emitted when the post-merge staleness hook triggers
    # a restart of a backing service (e.g. fused-memory.service after a merge
    # whose landed diff touched fused-memory/src/).
    service_restart = 'service_restart'

    # Restart drain (task 5371) — one per honoured drain request, emitted by
    # orchestrator/src/orchestrator/fleet_drain.py::DrainEventTracker via the
    # harness. data keys: unit, requested_ts, sweep_pid, waited_secs, outcome
    # ('drained' | 'verifies_killed' | 'abandoned'), refused (the refusal that
    # abandoned it, else null), merge_verifies_awaited, merge_verifies_killed
    # (each a list of {task_id, host, kind, started_ts, deadline_ts}).
    fleet_drain = 'fleet_drain'

    # Cross-project external-dep gate held — emitted when a pending task's
    # external deps have been holding dispatch for ``threshold`` consecutive
    # ticks.  Makes the hold DASHBOARD-VISIBLE (telemetry) without escalating
    # (which would be premature for a legitimately-slow upstream).
    # cause values: 'resolver_degraded' (MCP resolver returned an unusable
    #   result) or 'deps_live' (deps returned a live non-done status).
    # data keys: {cause, ticks, detail}.
    external_dep_gate_held = 'external_dep_gate_held'

    # Delivered-check dep-gate held — emitted when a pending task's done/
    # cancelled local dep carries metadata.delivered_checks and its
    # per-(dep_task_id, main_sha) cache entry is NOT True (either the check
    # ran-and-FAILED, or it is absent — errored/over-budget/not-yet-run).
    # Unlike external_dep_gate_held, this fires on EVERY held tick (no
    # threshold gate) — task 2580 (delta) has no grace_cycles config yet;
    # task 2583 (epsilon) layers threshold-gated escalation on top with its
    # own counter. Pure dashboard visibility (capability-delivered-checks
    # PRD, plans/capability-delivered-checks-prd.md, task delta).
    # data keys: {ticks, detail}.
    #   detail: dict naming the failed check (name/dep_id/main_sha/kind) or
    #           None when _note_delivered_hold was called without one.
    delivered_check_gate_held = 'delivered_check_gate_held'

    # Dispatch-admission gate deferred a HEAVY (normal-kind) candidate this
    # tick because host PSI pressure is saturated (config.psi_admission) and
    # this orchestrator's own in-flight count (len(Scheduler._dispatched)) is
    # at/above the configured floor (task 2328, DA3 of
    # docs/prds/dispatch-admission-load-cap.md).  Deterministic-kind
    # candidates are exempt (DA-D4) and never produce this event.  Emitted at
    # most once per ``acquire_next`` tick — on the FIRST heavy candidate
    # skipped, across both the pinned and scored dispatch loops.
    # data keys: {metric, in_flight, floor, sample}
    #   metric:    the tripping PsiAdmissionConfig threshold field name, ranked
    #              by shared/src/shared/psi.py::PsiSample.tripping_metric (rank
    #              owned by plans/load-throttle-harmonisation-prd.md D10)
    #   in_flight: len(Scheduler._dispatched) at decision time (int)
    #   floor:     config.psi_admission.min_inflight_floor (int)
    #   sample:    dataclasses.asdict(PsiSample) — every reading, every
    #              per-component read_ok, and own_cgroup
    # Rows written before task 3590 carry `value` (the metric's reading)
    # instead of `sample`.
    dispatch_deferred = 'dispatch_deferred'

    # The allowance reserve held back dispatch this tick (task 10431,
    # plans/allowance-reserve-by-account-prd.md §6.4): every task that passed
    # every eligibility gate but whose agent calls the gate would refuse now,
    # because the only open account is the reserve in its protected window.
    # A held task the landed consults gate is driven to done instead, and is
    # not counted.  Emitted at most once per ``acquire_next`` tick, and only when
    # the tick held at least one task; scheduler-scoped, so task_id is None.
    # data keys: {held, tiers, task_ids, release_at}
    #   held:       the number of distinct tasks held (int)
    #   tiers:      {tier: count} of the held tasks' reserve tiers
    #   task_ids:   the held task ids, sorted
    #   release_at: ISO instant of the earliest release among the holds
    dispatch_reserve_hold = 'dispatch_reserve_hold'

    # The run loop waited for a general run slot while agent calls waited on
    # the allowance reserve, each holding its task's slot (task 10431,
    # reserve_slot_wait.py).  Emitted once per wait, when the first tick with a
    # general slot free ends it, and only for a wait of more than a minute in
    # which at least one call was seen waiting on the reserve.  task_id is the
    # task that tick picked, or None.
    # data keys: {waited_secs, reserve_waiters, slots, tier, outcome}
    #   waited_secs:     how long no general slot was free (int seconds)
    #   reserve_waiters: the most calls seen waiting on the reserve meanwhile
    #   slots:           config.max_concurrent_tasks
    #   tier:            the picked task's reserve tier, or None
    #   outcome:         started | put_back | nothing_picked
    reserve_slot_wait = 'reserve_slot_wait'

    # Per-tick latency breakdown for Scheduler.acquire_next, emitted once at
    # the END of every tick (including the ones that dispatch nothing) from a
    # `finally`, so a tick that short-circuits out of the phase loop is
    # measured too.  Scheduler-scoped: task_id is the dispatched task when the
    # tick produced an assignment, else None (same shape as
    # park_eviction_deferred_fm_unavailable).
    #
    # EXISTS BECAUSE THE TICK WAS PREVIOUSLY UNINSTRUMENTED.  There was no
    # perf_counter anywhere in scheduler.py or harness.py and no duration event
    # of any kind, so a regression that took the tick from seconds to ~14
    # MINUTES — one uncached full-history `git log` per candidate in the
    # already-landed gate — ran unnoticed for months and was only ever found by
    # reconstructing a clock from an unrelated WARNING's cadence.  Dispatch
    # rate is the orchestrator's headline throughput constraint; it should not
    # be inferred from log archaeology.
    #
    # duration_ms is carried INSIDE data, not as the emit() column kwarg,
    # because orchestrator/tests/_recording_event_store.py retains only
    # (event_type, {task_id, data}) — a column-only duration is invisible to
    # every existing test double.  verify_runner.py's merge_verify event sets
    # the same precedent.
    # data keys: {duration_ms, phases, terminal_phase, candidates}
    #   duration_ms:    whole-tick wall time in ms (int)
    #   phases:         {phase_label: ms} for each phase that ran (dict);
    #                   a short-circuiting tick lists only the phases reached
    #   terminal_phase: label of the phase that ended the tick, or None when
    #                   the loop ran to completion without dispatching
    #   candidates:     len(ctx.candidates) at the end of the tick, or None if
    #                   the tick ended before candidates were built
    scheduler_tick = 'scheduler_tick'

    # Paired (rebase → immediately-following verify) cost record.
    # Emitted once per real rebase (not short-circuit) in _verify_debugfix_loop.
    # Data payload: {
    #   old_base: str,           # SHA before rebase
    #   new_base: str,           # SHA after rebase (current main)
    #   distance_commits: int,   # git rev-list --count old_base..new_base (-1 = unknown)
    #   files_changed_on_main: int,  # len(changed_files) from the rebase return
    #   next_verify_wall_secs: float,  # VerifyResult.duration_secs of the following verify
    #   verify_scope: {          # context for cost normalisation
    #     n_task_files: int,
    #     n_modules: int,
    #     workspace: bool,       # True when self._train is not None
    #   },
    #   cohort: str,             # 'continuous' | 'post-unblock' | 'big-jump' | 'unknown'
    # }
    rebase_verify_cost = 'rebase_verify_cost'

    # Emitted by the post-amendment WIP guard (TaskWorkflow._commit_amendment_wip,
    # task 2760) when it rescues UNCOMMITTED amendment work by auto-committing it
    # as `wip: amendment round N` before the loop re-enters VERIFY/REVIEW — those
    # phases (and the merge queue) see only committed branch state, so a reviewed,
    # verified amendment can never silently fail to land.  Phase 'review'.
    # data keys: {amendment_round:int, recovery:'auto_commit', wip_sha:str|None}
    amendment_uncommitted_recovered = 'amendment_uncommitted_recovered'

    # OS-sandbox worktree containment (plans/os-sandbox-worktree-containment-prd.md
    # task β2, §Goal 3 / INV-2). Gives operators (and γ1's soak predicate) a
    # mechanical, per-invocation record of whether OS containment was active for
    # each sandboxed dispatch: every sandboxed invocation emits exactly one of
    # these two — a real/none-escape wrap emits sandbox_applied, a fail-closed
    # refusal emits sandbox_unavailable.
    #
    # sandbox_unavailable — emitted in TaskWorkflow._guard_sandbox's
    #   except-SandboxUnavailable branch on the β1 fail-closed refusal, ONCE PER
    #   REFUSAL (deliberately NOT deduped — unlike the accompanying blocking
    #   escalation, which stays deduped per backend-state change, INV-4). The
    #   event store is the per-invocation structured record γ1 queries ("0
    #   sandbox-attributed blocks" must see EACH refusal), so suppressing repeat
    #   events would blind the soak predicate. role/task_id are first-class
    #   columns. Payload: {backend} — the configured backend that failed to
    #   resolve (SandboxUnavailable.backend_state).
    sandbox_unavailable = 'sandbox_unavailable'
    # sandbox_applied — emitted once per sandboxed invocation by
    #   TaskWorkflow._invoke on the NON-refusing guard path: a real backend
    #   (landlock/bwrap) OR the explicit ``backend=none`` operator escape hatch
    #   (still emitted — data.backend lets γ1 distinguish deliberately-
    #   unsandboxed from real containment without a third event type).
    #   role/task_id are first-class columns. Payload:
    #   {backend, digest[, docs_main_paths]} —
    #   ``digest`` is WriteSet.digest(), the STABLE sha256 of the resolved
    #   writable set so an operator can diff exactly what a given invocation
    #   could touch (INV-2 structured facts). ``docs_main_paths`` is present
    #   only when the docs-only project_root grant fired. Consumed by γ1's
    #   soak predicate.
    sandbox_applied = 'sandbox_applied'

    # Recovery-decision emission (PRD plans/task-escalation-state-graph-prd.md
    # D5; spec docs/task-escalation-state-spec.md S6/E12; task beta 3535).  The
    # canonical WHY lives in orchestrator/src/orchestrator/recovery_emission.py
    # (module docstring) — every other site carries a pointer, never a copy.
    #
    # Both members share ONE payload key vocabulary:
    #   {task_id, site, shape, reason, escalation_ids, ages_secs, measured_at,
    #    store_unavailable, streak}
    #   site           — a RecoverySite member naming WHICH veto/LEAVE site
    #                    spoke (the deterministic-recon pair deliberately use
    #                    two distinct labels so their duplication is countable).
    #   shape          — the pipe-joined 5-tuple task_ground_truth._shape keys
    #                    the _RECOVERY table on, rendered by render_shape.
    #   reason         — the closed LeaveReason vocabulary: escalation_pinned,
    #                    escalation_store_unavailable, unmapped_shape,
    #                    live_claimant, deploy_phase_in_flight,
    #                    provenance_arbitration.
    #   escalation_ids — the open records that held it, bucketed by
    #                    escalation.pins.classify_pins
    #                    ({dead_l0, queue_handoff, non_pinning}).
    #   ages_secs      — {escalation_id: seconds}, a MAPPING (join by id, never
    #                    by position); an unparseable timestamp maps to null
    #                    rather than dropping the id.
    # task_id is ALSO a first-class column, so these rows stay joinable against
    # task_completed / escalation_created.
    #
    # The discriminator between the two:
    #   recovery_vetoed — an open escalation actively vetoed a recovery /
    #     redispatch / done-flip / dispatch that would OTHERWISE have been
    #     taken.  Something was held back, and the payload names by what:
    #     reason escalation_pinned, or provenance_arbitration for the
    #     already-landed gate's contested-task withhold.
    #   recovery_left   — a LEAVE fall-through for a NON-veto reason: an
    #     unmapped shape, an in-flight deploy phase, or escalation_store_
    #     unavailable.  Nothing was held back by a record; the site simply had
    #     no mapped action (or could not read the store to find out).
    #
    # Read these as STATE, not as a rate.  Emission is signature-transition-
    # gated (new-or-changed (site, task_id) veto signature, plus exactly once at
    # the streak threshold crossing) rather than one row per observation,
    # because two of the sites run per dispatch TICK and unconditional emission
    # would storm the store (INV-4).  Per-sweep cadence is carried by the
    # reconcile sweep's always-logged summary line instead.  The ABSENCE of
    # these rows for a stranded task is therefore meaningful: nothing held it.
    recovery_vetoed = 'recovery_vetoed'
    recovery_left = 'recovery_left'
    # strand_converted — one row per convert-to-blocked the stranded-task sweep
    # actually applied (task 6476).  Payload:
    # orchestrator/src/orchestrator/strand_conversion.py::strand_converted_payload.
    # An ACTION, not a hold, so not signature-gated: one row per conversion.
    # task_id is ALSO a first-class column.
    strand_converted = 'strand_converted'

    # A validate_landing_evidence reject at one of the two call sites that
    # file no escalation (the already-landed gate's ancestry arm, the reconcile
    # sweep's MARK_DONE arm).  data = the verdict probe verbatim plus
    # site/task_status; transition-gated per (site, task_id).  Canonical WHY:
    # orchestrator/src/orchestrator/landing_reject_emission.py (module docstring).
    landing_evidence_rejected = 'landing_evidence_rejected'

    # workflow_exit_contract — one row per run() exit whose contract verdict is
    # a violation or store-unavailable (spec docs/task-escalation-state-spec.md
    # §5/E11; task theta 3542).  The canonical WHY lives in
    # orchestrator/src/orchestrator/exit_contract.py (module docstring).
    # Payload vocabulary:
    #   {verdict, mode, check, outcome, status, report_phase, machine_state,
    #    failed_write, escalation_id}
    #   verdict       — 'violation' | 'store_unavailable'.
    #   mode          — 'log' | 'enforce' (workflow_exit_contract_enforce).
    #   check         — 'phase' | 'outcome_status' for a violation, else null.
    #   failed_write  — {target_status, error} for store_unavailable, else null.
    #   escalation_id — the L1 an enforce-mode violation filed; null when
    #                   deduped against an open one, or in log mode.
    # task_id is ALSO a first-class column.  Task mu's soak counts
    # verdict='violation' rows with mode='log' before flipping enforce on.
    workflow_exit_contract = 'workflow_exit_contract'

    # A wedged terminal cleanup (task 6660).
    # workflow_cleanup_abandoned — run()'s CancellationScope cut off on_terminal
    #   entries that were still running past their grace after a hard-cancel;
    #   the slot was still released.  Payload {entries}: the entry names, in
    #   order.
    # workflow_slot_force_released — the terminal-status watcher released the
    #   slot and module locks of a workflow that never ended after its
    #   hard-cancel (the row was already done/cancelled).  Payload
    #   {status, polls, modules}: the terminal status, the watcher's poll count
    #   and the modules held at release.  A workflow_slot_wedged L1 goes with it.
    # task_id is ALSO a first-class column on both.
    workflow_cleanup_abandoned = 'workflow_cleanup_abandoned'
    workflow_slot_force_released = 'workflow_slot_force_released'

    # Task-verify admission gate (task 5628; plans/verify-admission-fifo-prd.md).
    # Every payload carries `order`, so before/after a policy flip is read from
    # the rows themselves, never from dates. Wall-clock ISO times only.
    #
    # verify_admission_plan — one row per gated verify plan
    #   (verify.py::run_scoped_verification / run_full_verification) that
    #   returned with an admitted leg, or that raised while admission was on;
    #   a cancelled plan emits none. task_id and role are also first-class
    #   columns; phase 'verify'. Payload:
    #   {plan_id, task_id, role,
    #    outcome,           # 'returned' | 'raised'; a raised plan's legs never came back: []
    #    order,             # the legs' common order; null if a reload changed it mid-plan, or no legs
    #    plan_arrival_at, completed_at,
    #    priority_at_arrival,  # {tier, base_tier, pinned, age_secs, age_from} read when the plan
    #                          # began; null for a plan with no priority lookup or no task (task 8261)
    #    legs: [verify_admission_record.py::AdmissionLeg.to_dict()]}
    verify_admission_plan = 'verify_admission_plan'
    # verify_admission_heartbeat — from the harness watch
    #   (verify_admission_watch.py::AdmissionWatch), once per tick and only
    #   while any waiter is queued. Payload:
    #   {depth, oldest_wait_secs, oldest: {task_id, module, role, plan_id},
    #    holders: [{task_id, module, role, held_secs}], order}
    verify_admission_heartbeat = 'verify_admission_heartbeat'
    # verify_admission_wait_aged — from the same watch, when the oldest waiter
    #   past the alarm age first appears, and again only when that waiter's
    #   identity changes: one fact per change, never one per waiter per tick
    #   (INV-4). Age surfacing only; nothing times out. Payload:
    #   {waiter: {task_id, module, role, plan_id, wait_secs}, aged_count, alarm_secs}
    verify_admission_wait_aged = 'verify_admission_wait_aged'
    # predicate_rearmed / predicate_recheck_stalled — from DeterministicRunner
    #   when a declared predicate exits 75 ("not yet") and re-arms, or reaches
    #   deterministic.predicate_recheck_stall_cap and files milestone_check_stalled
    #   (plans/completion-driven-triggers-prd.md C1). Payload:
    #   {rc, consecutive, stall_cap, recheck_secs, next_check_at, verdict}
    predicate_rearmed = 'predicate_rearmed'
    predicate_recheck_stalled = 'predicate_recheck_stalled'

    # Shadow eval (plans/live-shadow-eval-prd.md C2). task_id is the PRODUCTION
    # task the cell shadows; shadow_cell_skipped's data.reason is a
    # ShadowSkipReason value. The payloads are owned by the coordinator (ε1).
    # shadow_cell_settled marks a cell whose settled_at was written (settled |
    # expired); shadow_cell_ended marks one that ended without it (failed | cap_excluded).
    shadow_cell_opened = 'shadow_cell_opened'
    shadow_cell_skipped = 'shadow_cell_skipped'
    shadow_cell_settled = 'shadow_cell_settled'
    shadow_cell_ended = 'shadow_cell_ended'

    # startup_step_failed — one row per startup step whose outcome is not ok
    #   (plans/startup-hardening-prd.md §3.1). Producer:
    #   orchestrator/src/orchestrator/startup_steps.py::run_startup_step. Payload:
    #   {step, status ('failed'|'partial'), exception_type, message,
    #    failed_entries: [{entry, exception_type, message}]}
    startup_step_failed = 'startup_step_failed'


def cli_resume_failed_data(
    *,
    armed_session_id: str | None,
    role: str,
    fallbacks: int,
    dropped_session_ids: Sequence[str],
) -> dict[str, Any] | None:
    """The ``session_resume_failed`` stage='cli' payload, or None unless the
    caller's own armed resume was rejected (see the
    ``EventType.session_resume_failed`` taxonomy note)."""
    if not (fallbacks and armed_session_id):
        return None
    ids = [str(s) for s in dropped_session_ids]
    return {
        'stage': 'cli',
        'session_id': ids[0] if ids else armed_session_id,
        'session_ids': ids,
        'role': role,
        'fallbacks': fallbacks,
    }


@unique
class ShadowSkipReason(StrEnum):
    """The closed vocabulary of why a shadow trigger opened no cell (INV-11).

    CREDITS_EXHAUSTED is also the reason that settles a running Coding Plan cell
    cap_excluded (PRD decision 16).
    """

    SAMPLED_OUT = 'sampled_out'
    NO_CREDENTIALS = 'no_credentials'
    ISOLATION_UNAVAILABLE = 'isolation_unavailable'
    BUDGET_EXHAUSTED = 'budget_exhausted'
    CREDITS_EXHAUSTED = 'credits_exhausted'
    CONCURRENCY_FULL = 'concurrency_full'
    HOST_SATURATED = 'host_saturated'
    SHAPE_DISABLED = 'shape_disabled'
    ALREADY_OPEN = 'already_open'
    PAUSED = 'paused'
    UNKNOWN_CANDIDATE = 'unknown_candidate'
    NO_BASE_SHA = 'no_base_sha'


_MERGE_FINALIZED_ROWS = f"event_type = '{EventType.merge_finalized.value}'"


@dataclass(frozen=True)
class _Lookup:
    """A partial index serves a read only if the read's WHERE implies it: reads repeat ``scope``."""

    indexed: str
    match: str
    narrowing: str | None = None

    @property
    def scope(self) -> str:
        if self.narrowing is None:
            return _MERGE_FINALIZED_ROWS
        return f'{_MERGE_FINALIZED_ROWS} AND {self.narrowing}'

    @classmethod
    def equality(cls, indexed: str) -> _Lookup:
        return cls(indexed, f'{indexed} = ?')


class MergeFinalizedKey(Enum):
    """The field a merge_finalized read matches on, with the partial index that serves it."""

    request_id = _Lookup.equality("json_extract(data, '$.request_id')")
    branch = _Lookup.equality("json_extract(data, '$.branch')")
    task_id = _Lookup.equality('task_id')
    superseded_by = _Lookup.equality("json_extract(data, '$.superseded_by')")
    absorbs = _Lookup(
        indexed='event_type',
        narrowing="json_array_length(data, '$.absorbed_request_ids') > 0",
        match=(
            "EXISTS (SELECT 1 FROM json_each(events.data, '$.absorbed_request_ids') "
            'WHERE json_each.value = ?)'
        ),
    )

    @property
    def index_ddl(self) -> str:
        return (
            f'CREATE INDEX IF NOT EXISTS idx_mf_{self.name} '
            f'ON events({self.value.indexed}) WHERE {self.value.scope};'
        )

    def select(
        self, value: str, *, run_id: str | None, latest_only: bool,
    ) -> tuple[str, tuple[str, ...]]:
        """The read's statement and parameters; ``run_id=None`` reads every run."""
        lookup: _Lookup = self.value
        if run_id is None:
            where, params = (lookup.scope, lookup.match), (value,)
        else:
            where, params = (lookup.scope, 'run_id = ?', lookup.match), (run_id, value)
        order = 'id DESC LIMIT 1' if latest_only else 'id'
        return (
            'SELECT run_id, task_id, data, timestamp FROM events '
            f'WHERE {" AND ".join(where)} ORDER BY {order}',
            params,
        )


_MERGE_FINALIZED_INDEXES = '\n'.join(key.index_ddl for key in MergeFinalizedKey)



def _event_row_dict(row: tuple) -> dict:
    """One ``events`` row selected as the fetch readers select it, ``data`` parsed."""
    (row_id, timestamp, run_id, task_id, evt_type, phase,
     role, raw_data, cost_usd, duration_ms) = row
    return {
        'id': row_id,
        'timestamp': timestamp,
        'run_id': run_id,
        'task_id': task_id,
        'event_type': evt_type,
        'phase': phase,
        'role': role,
        'data': json.loads(raw_data) if raw_data else {},
        'cost_usd': cost_usd,
        'duration_ms': duration_ms,
    }


class EventStore:
    """Append-only SQLite event store.

    One instance per orchestrator run, created in the harness and propagated
    to workflows, merge worker, steward, and scheduler.  Every ``emit()``
    call is fire-and-forget — failures log a warning but never raise.
    """

    def __init__(self, db_path: Path, run_id: str):
        self.db_path = db_path
        self.run_id = run_id
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        """Open a connection to the store's DB with the full durability pragma triad applied."""
        conn = sqlite3.connect(str(self.db_path))
        apply_full_durability_pragmas_sync(conn, busy_timeout_ms=5000)
        return conn

    def checkpoint(self) -> CheckpointResult:
        """Run ``PRAGMA wal_checkpoint(TRUNCATE)`` and return the result.

        Returns:
            A :class:`CheckpointResult` named-tuple ``(busy, log, checkpointed)``.
        """
        conn = self._connect()
        try:
            row = conn.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
        finally:
            conn.close()
        if row is None:
            raise RuntimeError('PRAGMA wal_checkpoint returned no rows')
        return CheckpointResult(int(row[0]), int(row[1]), int(row[2]))

    def _ensure_schema(self) -> None:
        try:
            conn = self._connect()
            try:
                conn.executescript(_SCHEMA + _MERGE_FINALIZED_INDEXES)
            finally:
                conn.close()
        except Exception:
            logger.warning('event_store: schema init failed', exc_info=True)

    def emit(
        self,
        event_type: EventType,
        *,
        task_id: str | None = None,
        phase: str | None = None,
        role: str | None = None,
        data: dict | None = None,
        cost_usd: float | None = None,
        duration_ms: int | None = None,
    ) -> int | None:
        """Write a single event row.  Never raises.

        Returns the inserted row's id, or None when the write failed.
        """
        try:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    'INSERT INTO events '
                    '(timestamp, run_id, task_id, event_type, phase, role, '
                    ' data, cost_usd, duration_ms) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (
                        datetime.now(UTC).isoformat(),
                        self.run_id,
                        task_id,
                        event_type.value,
                        phase,
                        role,
                        json.dumps(data) if data else '{}',
                        cost_usd,
                        duration_ms,
                    ),
                )
                conn.commit()
                return cursor.lastrowid
            finally:
                conn.close()
        except Exception:
            logger.warning('event_store.emit failed', exc_info=True)
            return None

    def latest_merge_finalized(
        self,
        request_id: str | None = None,
        branch: str | None = None,
        task_id: str | None = None,
        *,
        cross_run: bool = False,
        fire_safe: bool = True,
    ) -> dict | None:
        """Return the most-recent merge_finalized row matching the given key.

        Lookup precedence: request_id > branch > task_id.  When no key is
        provided, returns None immediately.

        Run-scoped by default: only rows this run (``self.run_id``) wrote are
        considered, because branches and task_ids are reused across runs and a
        prior run's terminal state must never read as this run's outcome.
        ``cross_run=True`` is the explicit opt-in for history.  Every row
        carries ``run_id`` and ``is_current_run``, so history is always
        labelled as such (plans/merge-status-durable-non-landed-prd.md D2).

        The returned dict has keys request_id, task_id, branch, state,
        snapshot_tip, merge_sha, superseded_by, reason, finished_at (the
        events-table timestamp), run_id, is_current_run and
        absorbed_request_ids (None on rows written before that key existed).

        Returns None on miss.  Fire-safe by default: an error is logged and
        reads as a miss.  ``fire_safe=False`` re-raises it instead, so a caller
        can tell a failed read from a miss.
        """
        if request_id is not None:
            key, value = MergeFinalizedKey.request_id, request_id
        elif branch is not None:
            key, value = MergeFinalizedKey.branch, branch
        elif task_id is not None:
            key, value = MergeFinalizedKey.task_id, task_id
        else:
            return None
        rows = self._select_merge_finalized(
            'latest_merge_finalized',
            key,
            value,
            cross_run=cross_run,
            latest_only=True,
            fire_safe=fire_safe,
        )
        return rows[0] if rows else None

    def merge_finalized_superseded_by(
        self, superseded_by: str, *, cross_run: bool = False, fire_safe: bool = True,
    ) -> list[dict]:
        """Return the member rows a coalesce-* train id or a gen-(n+1) request id superseded.

        Oldest first, in latest_merge_finalized's projection and run scope
        (plans/merge-status-durable-non-landed-prd.md D7).  Same read-failure
        policy as latest_merge_finalized; a fire-safe miss is [].
        """
        if not superseded_by:
            return []
        return self._select_merge_finalized(
            'merge_finalized_superseded_by',
            MergeFinalizedKey.superseded_by,
            superseded_by,
            cross_run=cross_run,
            latest_only=False,
            fire_safe=fire_safe,
        )

    def merge_finalized_absorbing(
        self, request_id: str, *, cross_run: bool = False, fire_safe: bool = True,
    ) -> dict | None:
        """Return the newest primary row whose absorbed_request_ids lists *request_id*.

        Resolves an attach or door-coalesced loser, which never gets a row of
        its own, to the primary's outcome: the durable, restart-surviving
        replacement for TerminalOutcomeRetention.record_alias
        (plans/merge-status-durable-non-landed-prd.md D6/D7).  Kept apart from
        latest_merge_finalized so a caller can tell an alias hit from a direct
        one.  Whole-id match; same projection, run scope and read-failure
        policy as latest_merge_finalized.
        """
        if not request_id:
            return None
        rows = self._select_merge_finalized(
            'merge_finalized_absorbing',
            MergeFinalizedKey.absorbs,
            request_id,
            cross_run=cross_run,
            latest_only=True,
            fire_safe=fire_safe,
        )
        return rows[0] if rows else None

    def _select_merge_finalized(
        self,
        reader: str,
        key: MergeFinalizedKey,
        value: str,
        *,
        cross_run: bool,
        latest_only: bool,
        fire_safe: bool,
    ) -> list[dict]:
        """Every merge_finalized read: runs *key*'s statement in this run's scope and projects it.

        *reader* names the public method in the warning a fire-safe read logs
        when it swallows an error; a strict read re-raises and logs nothing.
        """
        sql, params = key.select(
            value, run_id=None if cross_run else self.run_id, latest_only=latest_only,
        )
        try:
            conn = self._connect()
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()
            return [self._merge_finalized_row(*row) for row in rows]
        except Exception:
            if not fire_safe:
                raise
            logger.warning('event_store.%s failed', reader, exc_info=True)
            return []

    def _merge_finalized_row(
        self, run_id: str, task_id: str | None, raw_data: str | None, timestamp: str,
    ) -> dict:
        data = json.loads(raw_data) if raw_data else {}
        return {
            'request_id': data.get('request_id'),
            'task_id': task_id,
            'branch': data.get('branch'),
            'state': data.get('state'),
            'snapshot_tip': data.get('snapshot_tip'),
            'merge_sha': data.get('merge_sha'),
            'superseded_by': data.get('superseded_by'),
            'reason': data.get('reason'),
            'finished_at': timestamp,
            'run_id': run_id,
            'is_current_run': run_id == self.run_id,
            'absorbed_request_ids': data.get('absorbed_request_ids'),
        }

    def fetch_events_by_type(self, event_type: str | EventType) -> list[dict]:
        """Return all events of *event_type* emitted in the current run, ordered by id.

        The ``data`` column of every returned row is parsed from JSON back to a
        dict.  Returns an empty list when no rows match.  Errors are logged and
        return [] (read path is fire-safe).
        """
        try:
            type_str = event_type.value if isinstance(event_type, EventType) else str(event_type)
            conn = self._connect()
            try:
                rows = conn.execute(
                    'SELECT id, timestamp, run_id, task_id, event_type, phase, role, '
                    '       data, cost_usd, duration_ms '
                    'FROM events '
                    'WHERE event_type = ? AND run_id = ? '
                    'ORDER BY id',
                    (type_str, self.run_id),
                ).fetchall()
            finally:
                conn.close()
            result = []
            for row in rows:
                (row_id, timestamp, run_id, task_id, evt_type, phase,
                 role, raw_data, cost_usd, duration_ms) = row
                result.append({
                    'id': row_id,
                    'timestamp': timestamp,
                    'run_id': run_id,
                    'task_id': task_id,
                    'event_type': evt_type,
                    'phase': phase,
                    'role': role,
                    'data': json.loads(raw_data) if raw_data else {},
                    'cost_usd': cost_usd,
                    'duration_ms': duration_ms,
                })
            return result
        except Exception:
            logger.warning('event_store.fetch_events_by_type failed', exc_info=True)
            return []

    def fetch_recent_events_by_type(self, event_type: str | EventType, *, limit: int) -> list[dict]:
        """Return the newest *limit* events of *event_type* across ALL runs, oldest first.

        Rows are shaped as :meth:`fetch_events_by_type_all_runs` returns them.
        Errors are logged and return [] (read path is fire-safe).
        """
        try:
            type_str = event_type.value if isinstance(event_type, EventType) else str(event_type)
            conn = self._connect()
            try:
                rows = conn.execute(
                    'SELECT id, timestamp, run_id, task_id, event_type, phase, role, '
                    '       data, cost_usd, duration_ms '
                    'FROM events '
                    'WHERE event_type = ? '
                    'ORDER BY id DESC LIMIT ?',
                    (type_str, limit),
                ).fetchall()
            finally:
                conn.close()
            return [_event_row_dict(row) for row in reversed(rows)]
        except Exception:
            logger.warning('event_store.fetch_recent_events_by_type failed', exc_info=True)
            return []

    def fetch_events_by_type_all_runs(
        self, event_type: str | EventType, *, task_id: str | None = None,
    ) -> list[dict]:
        """Return all events of *event_type* across ALL runs, ordered by id.

        The restart-durable (run-agnostic) counterpart to
        ``fetch_events_by_type``: it drops the ``run_id`` scoping so a row
        emitted in a PRIOR orchestrator run (e.g. before a fleet redeploy) is
        still visible.  This is what the durable verified-green checkpoint
        (task 2752) relies on — the run-scoped ``fetch_events_by_type`` cannot
        see a prior run's ``workflow_verify`` green.

        When *task_id* is given, an additional ``task_id = ?`` predicate bounds
        the result set to that one task's rows (a handful, not the whole
        cross-run history).  The ``data`` column of every returned row is
        parsed from JSON back to a dict.  Returns an empty list when no rows
        match.  Errors are logged and return [] (read path is fire-safe).
        """
        try:
            type_str = event_type.value if isinstance(event_type, EventType) else str(event_type)
            sql = (
                'SELECT id, timestamp, run_id, task_id, event_type, phase, role, '
                '       data, cost_usd, duration_ms '
                'FROM events '
                'WHERE event_type = ?'
            )
            params: list = [type_str]
            if task_id is not None:
                sql += ' AND task_id = ?'
                params.append(task_id)
            sql += ' ORDER BY id'
            conn = self._connect()
            try:
                rows = conn.execute(sql, tuple(params)).fetchall()
            finally:
                conn.close()
            return [_event_row_dict(row) for row in rows]
        except Exception:
            logger.warning(
                'event_store.fetch_events_by_type_all_runs failed', exc_info=True
            )
            return []
