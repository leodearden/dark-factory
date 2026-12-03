"""Green-tier config hot-reload engine for fused-memory.

Ports the orchestrator's proven config-hot-reload engine (``diff_config`` /
``apply_reload`` / ``_iter_leaves`` / ``_set_leaf`` / ``RELOADABLE_FIELDS`` in
``orchestrator/config.py``) retargeted to :class:`FusedMemoryConfig`, per task
2718 / ``plans/fused-memory-restart-survey-2026-07-17.md`` task τ (finding A3).

Reload-safety rule (why ``RELOADABLE_FIELDS`` is code-owned, not
operator-tunable): a knob is only genuinely reload-safe if EVERY consumer reads
it LIVE from the same shared config object the tool mutates in place. A knob
captured by value at construction (e.g. copied into a worker or an event buffer
at startup) would NOT observe an in-place mutation and must stay restart-only.
The allowlist is therefore a code property, seeded ONLY with leaves verified to
be read live from the single shared ``FusedMemoryConfig`` held by
``MemoryService.config`` (and, for ``reconciliation.*`` leaves, the same
instance held as ``ReconciliationHarness.config``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from fused_memory.config.overlay import EMBEDDER_SPACE_UNITS, PROVENANCE_FIELD
from fused_memory.config.schema import FusedMemoryConfig

# Code-owned allowlist of dotted leaf paths safe to hot-apply in place. Seeded
# minimally; each entry is verified read-live from the shared config object
# (see the reload-safety rule in the module docstring). Near-dup guard knobs
# are added in a later step, driven by their own live-consumer test.
RELOADABLE_FIELDS: frozenset[str] = frozenset({
    # Read live by the reconciliation reaper via
    # ``self.config.stale_run_recovery_seconds`` (ReconciliationHarness holds
    # the same reconciliation submodel instance as memory_service.config),
    # never captured by value — a reload is observed on the next reaper pass.
    'reconciliation.stale_run_recovery_seconds',
    # Read live per add_memory write by resolve_near_dup_guard_enabled
    # (server/near_duplicate_guard.py) via memory_service.config.reconciliation.*
    # — the resolver re-reads the shared config object on every call, so an
    # in-place reload flips the guard without a restart (see
    # TestBehaviorChangesWithoutRestart).
    'reconciliation.procedural_knowledge_near_dup_guard_enabled',
    # Read live per add_memory write by resolve_near_dup_threshold
    # (server/near_duplicate_guard.py), same live-read path as the guard flag
    # above — reload-safe for the same reason.
    'reconciliation.procedural_knowledge_near_dup_threshold',
    # Read live per add_memory write by resolve_topic_guard_clusters
    # (server/near_duplicate_guard.py) off the shared
    # memory_service.config.reconciliation object — the resolver re-reads the
    # list on every call, so an in-place reload adds/tunes topic clusters
    # without a restart. Same live-read reload-safety path as the two near-dup
    # knobs above; _iter_leaves treats the whole list[ProceduralTopicCluster]
    # as a single atomic leaf, so the clusters list reloads atomically (task 2845).
    'reconciliation.procedural_knowledge_topic_guard_clusters',
    # Read live by resolve_topic_cluster_autoseed_enabled
    # (server/near_duplicate_guard.py) at BOTH of its consumers -- per
    # add_memory merge and per consolidate_memories seed -- off the shared
    # memory_service.config.reconciliation object, never at store construction
    # (main.py builds the store unconditionally). So False drops derived
    # clusters from the very next guard read and True restores them, both
    # without a restart (task 3135).
    'reconciliation.procedural_knowledge_topic_cluster_autoseed_enabled',
    # Read live by resolve_retired_derived_topic_ids
    # (server/near_duplicate_guard.py) at the same two consumers as the
    # switch above, off the same shared object, so retiring one misfiring
    # derived cluster is a reload, not a restart (task 3135 review).
    'reconciliation.procedural_knowledge_topic_cluster_autoseed_retired',
    # Read live per MemoryService.search by resolve_topic_anchor_enabled
    # (services/topic_anchor.py) off the shared memory_service.config.reconciliation
    # object — never captured at construction — so an in-place reload flips the
    # topic-anchored canonical pin on the NEXT search without a restart (task
    # 3111; see TestTopicAnchoredRecallReloadTier, which pins both the live-read
    # property and the resulting search behaviour change). Registration is
    # LOAD-BEARING, not cosmetic: anything absent from this frozenset silently
    # degrades to restart-only.
    'reconciliation.topic_anchored_recall_enabled',
    # Read per call off the shared object by its three readers: the Stage 1/2
    # renderer (stage self.config, the same ReconciliationConfig instance as
    # harness.config, stages built per cycle), the harness integrity gate
    # (harness self.config) and Gate 2 (TaskInterceptor
    # self._config.reconciliation), so a reload is observed on the next render,
    # pass or recon write (task 4341).
    'reconciliation.live_workflow_max_worktree_age_hours',
    # PRD C5's caller bar for `deterministic-*` done provenance (task 5237,
    # consumed by task epsilon). Green tier because the value an operator
    # reaches for during an incident is the EMPTY list -- deny every caller --
    # and a deny-all that needs a restart arrives after the writes it was meant
    # to stop. _iter_leaves yields the list WHOLE, so it reloads atomically: a
    # half-applied prefix list would admit a caller no operator ever wrote.
    'reconciliation.deterministic_provenance_allowed_agent_prefixes',
    # Recon transcript archival (task 3972); why green: the schema descriptions.
    'reconciliation.transcript_archive_enabled',
    'reconciliation.transcript_archive_root',
    # Write-triage band thresholds (task 3130). Written by
    # scripts/calibrate_write_triage.py --write-config, which derives them from
    # measured similarity distributions -- so hot-reload is what lets a
    # re-calibration take effect on a running server instead of waiting for a
    # restart. Read live off the shared memory_service.config.write_triage
    # object per add_memory write, the same live-read path as the near-dup
    # knobs above. None means UNCALIBRATED and triage fails open to `stored`,
    # so a reload that clears a threshold degrades safely.
    'write_triage.t_high',
    'write_triage.t_low',
    # Traceability pointer to the report that produced the two thresholds
    # above; reloaded alongside them so config never names a stale run.
    'write_triage.calibration_report_path',
    # Per-category cutoffs (task 3357), same green tier and same live-read
    # path as the pooled t_high above. _iter_leaves yields the dict WHOLE, so
    # the map reloads as ONE atomic leaf (same treatment as the
    # procedural_knowledge_topic_guard_clusters list): a half-applied set of
    # per-category cutoffs can never gate an audit_duplicate_memories sweep.
    # Replaced wholesale rather than merged, so a category the latest run
    # stopped deriving a cutoff for does not keep a stale one.
    'write_triage.t_high_by_category',
    # Per-project cutoffs (task 5547). No server-side consumer: the audit CLI
    # builds a fresh FusedMemoryConfig per run, so an in-place reload is safe
    # and restart_required would be a false alarm. Yielded whole by
    # _iter_leaves, so it reloads all-or-nothing like the map above.
    'write_triage_project_calibrations',
    # Config overlay provenance (task 6798). Read live off
    # memory_service.config by get_status (embedder/status.py), and it travels
    # with the overlay values it vouches for, so it reloads exactly when they do.
    'config_overlay',
    # The two write-triage OPERATOR KNOBS (task 3127), green-tier for a
    # different reason than the calibrated thresholds above: they are hand-set,
    # not derived, and both are read LIVE off the shared
    # memory_service.config.write_triage object on every add_memory write by
    # server/write_triage.py's resolvers -- nothing is captured at import or at
    # construction, which is what makes this registration real rather than
    # restart-only in disguise (the reload-safety rule this module documents).
    # `enabled` is the staged-rollout kill switch (D10, flipped by task 3169)
    # and MUST be green-tier for the same reason mem0_update.enabled below is:
    # it is what an operator flips to stop an in-flight triage incident, and a
    # restart-only kill switch is no kill switch. NOTE it lives in a section a
    # script rewrites -- scripts/calibrate_write_triage.py --write-config
    # replaces the calibration keys above and PRESERVES these two, precisely so
    # a hot-reloadable flag cannot be silently reverted to off by a
    # re-calibration.
    'write_triage.enabled',
    # Retrieval width, tuned against measured recall on a running server rather
    # than by redeploying. Read live per write, same path as the flag above.
    'write_triage.candidate_k',
    # The attach-guard knobs (task 7158): hand-set, read live per write by
    # server/write_triage.py's resolvers; None is each rule's hot off-switch.
    'write_triage.min_parent_cosine',
    'write_triage.hoist_max_cosine_gap',
    # The write-triage JUDGE knobs (task 3128, PRD leaf gamma). Green-tier
    # for exactly the reason the two operator knobs above are: every one of
    # them is read LIVE off the shared memory_service.config.write_triage
    # object per middle-band write by server/write_triage_judge.py's resolvers,
    # and nothing is captured at import or at construction -- which is what
    # makes this registration real rather than restart-only in disguise.
    # tests/test_config_reload.py::TestWriteTriageJudgeLeavesAreGreenTier pins
    # both halves, and derives the expected leaf set from
    # WriteTriageConfig.model_fields, so a further judge_* leaf added later
    # without a line here fails there rather than degrading silently.
    #
    # `judge_enabled` in particular MUST be green-tier, for the same reason
    # `write_triage.enabled` and `mem0_update.enabled` are: it is the lever an
    # operator flips to stop an in-flight JUDGE incident (spend, latency, a bad
    # model) WITHOUT disabling the deterministic bands, and a restart-only kill
    # switch is no kill switch. It is the strictly finer of the two levers, so
    # making it restart-only would leave `enabled` -- the blunt one -- as the
    # only hot response to a judge-specific problem.
    'write_triage.judge_enabled',
    'write_triage.judge_provider',
    'write_triage.judge_model',
    'write_triage.judge_api_url',
    'write_triage.judge_api_key',
    'write_triage.judge_timeout_seconds',
    'write_triage.judge_candidate_count',
    'write_triage.judge_reasoning_effort',
    'write_triage.judge_field_chars',
    # The traceability pointer to leaf gamma's committed accuracy report, the
    # exact sibling of calibration_report_path above: reloaded alongside the
    # knobs it describes so config never names a stale measurement run. This is
    # the one judge leaf with no live resolver -- it is read by the operator at
    # the task-3169 flip gate, not on the write path.
    'write_triage.judge_accuracy_report_path',
    # In-place update_memory authorization (task 3088). Read live per tool call
    # by resolve_mem0_update_enabled (server/mem0_update_authz.py) off the
    # shared memory_service.config.mem0_update object -- the resolver captures
    # nothing at import or construction, so an in-place reload flips the tool
    # off on the very next call. This is the one leaf that MUST be green-tier:
    # it is what an operator flips to stop an in-flight silent-rewrite
    # incident, and a restart-only kill switch is no kill switch.
    'mem0_update.enabled',
    # Read live per tool call by resolve_mem0_update_allowed_prefixes, same
    # live-read path as the kill switch above. The two lists are registered
    # SEPARATELY because they gate different arms: widening the metadata bar
    # alone is the supported way to admit an interactive curator-gate tagging
    # flow on a running server WITHOUT granting content-amend authority.
    'mem0_update.content_amend_allowed_agent_prefixes',
    'mem0_update.metadata_patch_allowed_agent_prefixes',
    # Read live per refusal by resolve_mem0_update_sanctioned_uses
    # (server/mem0_update_authz.py) off the shared memory_service.config.mem0_update
    # object. Rendering-only: it never changes an allow/deny decision. A dict,
    # so _iter_leaves yields it whole and it reloads all-or-nothing, like
    # write_triage.t_high_by_category.
    'mem0_update.agent_prefix_sanctioned_use',
    # Read live per shadow job by services/overreach_shadow.py::OverreachShadow,
    # whose settings() re-reads memory_service.config.overreach_guard on every
    # submit and judge call. shadow_enabled is the shadow's kill switch.
    'overreach_guard.shadow_enabled',
    'overreach_guard.judge_timeout_seconds',
    # Storm-alarm knobs, read live off the shared config by
    # MemoryService.update_memory and passed INTO StormCounter.record() on every
    # call. That per-call argument is the non-obvious part: the shared
    # StormCounter (shared/src/shared/storm_counter.py) deliberately does NOT
    # capture threshold/window in __init__, because a value captured at
    # construction cannot observe an in-place mutation (see this module's
    # reload-safety rule) -- which would make these two leaves restart-only
    # while sitting in this allowlist as if they were green-tier.
    'mem0_update.storm_threshold',
    'mem0_update.storm_window_seconds',
    # ensure_entity_node authorization (task 4932). Read live per tool call by
    # resolve_entity_mint_enabled (server/entity_mint_authz.py) off the shared
    # memory_service.config.entity_mint object -- the resolver captures nothing
    # at import or construction, so an in-place reload denies the very next
    # call. Same must-be-green-tier argument as mem0_update.enabled above: this
    # is what an operator flips to stop a runaway minter, and a restart-only
    # kill switch is no kill switch.
    'entity_mint.enabled',
    # Read live per tool call by resolve_entity_mint_allowed_prefixes, same
    # live-read path as the kill switch above. Widening this list on a running
    # server is the supported way to admit a new repair flow without a restart.
    # NOTE the bar gates on a SELF-REPORTED agent_id, so it deters misuse by
    # cooperating callers rather than enforcing a security boundary.
    'entity_mint.allowed_agent_prefixes',
    # Bound on the wait for the per-group_id write-time-identity lock, read live
    # off the shared config by MemoryService.ensure_entity_node and passed as
    # the timeout ARGUMENT to asyncio.wait_for on every call. That per-call
    # argument is the non-obvious part -- a timeout captured at construction
    # could not observe an in-place mutation, which would make this leaf
    # restart-only while sitting in this allowlist as if it were green-tier.
    'entity_mint.lock_timeout_seconds',
    # Mint-path storm-alarm knobs, read live off the shared config by
    # MemoryService.ensure_entity_node and passed INTO StormCounter.record() on
    # every call, for exactly the reason spelled out for the mem0_update storm
    # leaves above: the shared StormCounter
    # (shared/src/shared/storm_counter.py) deliberately does NOT capture
    # threshold/window in __init__.
    'entity_mint.storm_threshold',
    'entity_mint.storm_window_seconds',
    # ---- Deterministic auto-consolidation (task 5237, PRD Section 7/11) ----
    # The live-read consumers are
    # reconciliation/consolidation_auto_executor.py::run_auto_consolidation
    # (MemoryConsolidator.run reads memory.config.consolidation_auto once per
    # cycle, never at construction) and server/tools.py::propose_consolidation.
    # Registration is load-bearing: anything absent from this frozenset
    # silently degrades to restart-only.
    #
    # Two of these MUST be green tier for the PRD Section 11 rollout to work at
    # all. `enabled` is the kill switch -- what an operator flips to stop a
    # mis-consolidating cycle -- and a restart-only kill switch is no kill
    # switch (the mem0_update.enabled lesson above). `enabled_projects` is the
    # per-project staging lever, which is a rollout tool only if it moves on a
    # running server.
    'consolidation_auto.enabled',
    'consolidation_auto.enabled_projects',
    # Stamped onto every verdict and onto auto-execution provenance, read live
    # per verdict so a reload retags subsequent verdicts rather than needing a
    # restart to change what the corpus audit trail says.
    'consolidation_auto.predicate_version',
    # Proposal-shape bounds, enforced at the emit boundary by
    # server/consolidation.py::validate_consolidate_args. Green tier so the
    # supervised cycle can tighten or loosen what counts as a cluster from the
    # evidence it is producing, without a redeploy between observations.
    'consolidation_auto.member_min',
    'consolidation_auto.member_max',
    'consolidation_auto.claim_max_chars',
    # Blast-radius cap. It admits 0 as a narrow off switch, which is the value
    # an operator sets mid-incident to stop execution while leaving the rest of
    # the pipeline observing -- useless if it needed a restart.
    'consolidation_auto.max_auto_per_cycle',
    # Ranking + re-proposal tuning, calibrated against what the supervised
    # cycle actually produces (PRD Section 12 Q2), so they must move on a
    # running server or the calibration loop is a redeploy loop.
    'consolidation_auto.backlog_multiplier',
    'consolidation_auto.canonical_absent_bonus',
    'consolidation_auto.refusal_streak_threshold',
    'consolidation_auto.slug_collision_jaccard',
    'consolidation_auto.proposal_ttl_hours',
    # ATOMICITY NOTE for the two containers above and below: _iter_leaves
    # yields `enabled_projects` (list) and `category_weights` (dict) WHOLE,
    # never descending into them -- the same treatment as
    # reconciliation.procedural_knowledge_topic_guard_clusters and
    # write_triage.t_high_by_category. Each therefore reloads all-or-nothing,
    # which is why a partially-applied ranking map can never gate a cycle.
    'consolidation_auto.category_weights',
    # Adjudicator leaves (plans/consolidation-adjudicator-prd.md K7), read by
    # reconciliation/consolidation_adjudicator.py,
    # reconciliation/consolidation_adjudicator_calibration.py and the executor
    # (task gamma of that PRD).
    'consolidation_auto.max_adjudications_per_cycle',
    'consolidation_auto.adjudicator_model',
    'consolidation_auto.adjudicator_reasoning_effort',
    'consolidation_auto.adjudicator_timeout_seconds',
    'consolidation_auto.adjudicator_field_chars',
    'consolidation_auto.adjudicator_member_max',
    'consolidation_auto.outcome_retention_days',
    'consolidation_auto.memo_days',
    # ---- Link-heal executor caps and adjudicator knobs (tasks 6181, 6184;
    # plans/write-triage-link-healing-prd.md H1, H2) ----
    # The consumers are fused-memory/scripts/link_heal.py and
    # fused-memory/scripts/eval_link_adjudicator.py, which load config at each
    # run start. The server holds no copy, so an edit must never report
    # restart_required.
    'link_heal.max_actions_per_run',
    'link_heal.backlog_multiplier',
    'link_heal.write_failure_streak',
    'link_heal.adjudicator_model',
    'link_heal.shard_size',
    'link_heal.field_chars',
    'link_heal.misfile_share_ceiling',
    'link_heal.corrects_share_ceiling',
    'link_heal.shard_failure_streak',
    # The scheduled sweep, its calibration gate and its adjudication cap
    # (tasks 7159, 6188): same consumers.
    'link_heal.projects',
    'link_heal.writes',
    'link_heal.sweep_actions',
    'link_heal.sweep_window_hours',
    'link_heal.max_adjudications_per_run',
    'link_heal.calibration_kappa_margin',
    'link_heal.calibration_min_project_items',
    # The held-follow-up packing sweep (task 8452). PackSweep reads
    # self._config.curator.pack_sweep off the shared FusedMemoryConfig at every
    # tick and before every sleep, and captures nothing at construction
    # (server/main.py only logs the values at start), so ``mode: off`` is a hot
    # kill switch and every other leaf lands at the next tick or sleep.
    'curator.pack_sweep.mode',
    'curator.pack_sweep.interval_seconds',
    'curator.pack_sweep.max_pack_items',
    'curator.pack_sweep.max_union_keys',
    'curator.pack_sweep.max_packs_per_run',
    'curator.pack_sweep.max_judge_calls_per_run',
    'curator.pack_sweep.write_failure_streak',
})

# The nested submodels (``section.submodel``) whose own leaves are reloaded one by
# one, derived from the three-part allowlist entries: every other nested submodel
# stays one whole leaf, so its leaf path never changes.
_PER_LEAF_SUBMODELS: frozenset[str] = frozenset(
    path.rsplit('.', 1)[0] for path in RELOADABLE_FIELDS if path.count('.') == 2
)


# Defensive sentinel for a leaf structurally present on only ONE side of a diff.
# With annotation-based ``_iter_leaves`` (which compares nullable submodels
# whole), two same-class ``FusedMemoryConfig`` instances always yield identical
# leaf-path sets, so this is not reached in normal operation. It is retained as
# belt-and-suspenders: were ``_iter_leaves`` ever to regress to value-based
# descent (reintroducing the ``taskmaster``/``usage_cap`` None<->populated
# asymmetry), ``diff_config`` would degrade to bucketing the one-sided leaf as
# ``restart_required`` — rendered as the JSON-serializable string ``'<absent>'``
# so the report stays machine-checkable — rather than raising the KeyError of
# task 2718 review esc-2718-1.
_ABSENT = '<absent>'


# Any embedder leaf, not only model and dimensions: the overlay provenance
# vouches for every key the overlay merged, endpoint included, so it must
# never report a merge the live embedder is still waiting on a restart for.
_EMBEDDER_SECTION_PREFIX = 'embedder.'

# The leaves that wait with the embedder section: the overlay's embedder-space
# units and the provenance that vouches for them.
_EMBEDDER_SPACE_LEAVES: frozenset[str] = frozenset(
    {PROVENANCE_FIELD}
    | {
        f'{unit.section}.{key}'
        for unit in EMBEDDER_SPACE_UNITS if unit.keys is not None
        for key in unit.keys
    }
)
_EMBEDDER_SPACE_SECTIONS: frozenset[str] = frozenset(
    unit.section for unit in EMBEDDER_SPACE_UNITS if unit.keys is None
)


def _waits_with_the_embedder(path: str) -> bool:
    return (
        path in _EMBEDDER_SPACE_LEAVES
        or path.split('.', 1)[0] in _EMBEDDER_SPACE_SECTIONS
    )


def _hold_embedder_space_while_the_embedder_waits(
    applied_candidates: dict[str, dict[str, Any]],
    restart_required: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Move every embedder-space candidate to restart_required when an embedder leaf is there."""
    if not any(path.startswith(_EMBEDDER_SECTION_PREFIX) for path in restart_required):
        return applied_candidates, restart_required
    held = {
        path: entry for path, entry in applied_candidates.items()
        if _waits_with_the_embedder(path)
    }
    still_applied = {
        path: entry for path, entry in applied_candidates.items() if path not in held
    }
    return still_applied, restart_required | held


@dataclass
class ConfigDiff:
    """Result of :func:`diff_config`: every differing leaf, bucketed by allowlist."""

    applied_candidates: dict[str, dict[str, Any]]
    restart_required: dict[str, dict[str, Any]]
    unchanged: int


def _descends(path: str, annotation: Any) -> bool:
    """Whether the field at *path* is a submodel :func:`_iter_leaves` yields leaf by leaf."""
    is_submodel = isinstance(annotation, type) and issubclass(annotation, BaseModel)
    return is_submodel and ('.' not in path or path in _PER_LEAF_SUBMODELS)


def _iter_leaves(model: BaseModel, prefix: str = ''):
    """Yield ``(dotted_path, value)`` for every leaf field of *model*.

    Descends one level into a submodel field ONLY when its DECLARED
    annotation is a bare, non-Optional ``BaseModel`` subclass (e.g.
    ``reconciliation``, ``task_metadata``), and one level further only into the
    nested submodels :data:`_PER_LEAF_SUBMODELS` names (``curator.pack_sweep``);
    every other nested submodel is one whole leaf. The descent decision is driven by the
    annotation, NOT the runtime value — so an Optional/nullable submodel field
    (declared ``X | None``, e.g. ``taskmaster: TaskmasterConfig | None`` and
    ``usage_cap: UsageCapConfig | None``) is ALWAYS compared WHOLE as one atomic
    leaf, whether it is currently None or populated. Scalars, containers, and
    ``Optional[BaseModel]`` fields are all yielded whole.

    Anchoring descent to the annotation keeps ``_iter_leaves(live)`` and
    ``_iter_leaves(fresh)`` structurally identical regardless of an optional
    submodel's nullability state: a None<->populated toggle yields exactly ONE
    whole-object leaf on both sides, never a bare ``name`` on one side and
    descended ``name.<sub>`` sub-leaves on the other. That symmetry is what makes
    such a toggle diff to a single ``restart_required`` entry instead of the
    KeyError / half-missing-sub-path scatter of task 2718 review esc-2718-1.

    Values are read via ``__dict__`` (not ``getattr``) so a
    ``Field(deprecated=True)`` leaf does not fire a DeprecationWarning on every
    diff sweep — ``__dict__`` holds the same validated value pydantic already
    stored, so this only bypasses the deprecated-access warning wrapper, not
    validation.
    """
    fields = type(model).model_fields
    for name in fields:
        path = f'{prefix}{name}'
        value = model.__dict__[name]
        # Descend only into a REQUIRED (bare, non-Optional) submodel. An
        # ``X | None`` field has annotation ``Optional[X]`` — a typing Union, not
        # a ``type`` — so it fails this guard and is yielded whole. That is the
        # fix for the nullable-submodel leaf-path-set divergence (esc-2718-1).
        if _descends(path, fields[name].annotation):
            yield from _iter_leaves(value, prefix=f'{path}.')
        else:
            yield path, value


def diff_config(
    live: FusedMemoryConfig,
    fresh: FusedMemoryConfig,
    allowlist: frozenset[str] = RELOADABLE_FIELDS,
) -> ConfigDiff:
    """Structurally diff two fully-constructed FusedMemoryConfig instances.

    Every leaf where ``live != fresh`` is categorized into ``applied_candidates``
    (path in *allowlist*) or ``restart_required`` (otherwise); equal leaves are
    counted in ``unchanged``. Pure and synchronous — no I/O, no mutation of
    either argument.

    Iterates the UNION of both sides' leaf keys as defense-in-depth. In normal
    operation ``_iter_leaves`` (annotation-driven) yields identical leaf-path
    sets for two same-class configs — including for a nullable submodel toggled
    None<->populated, which is compared WHOLE and so lands as a SINGLE
    ``restart_required`` entry (neither the bare name nor its subfields are
    allowlisted). The union + ``_ABSENT`` fallback merely guarantees any residual
    one-sided leaf is still bucketed (never a ``KeyError``) if that symmetry were
    ever broken — see task 2718 review esc-2718-1.

    Embedder-space values (bands, calibrations) mean nothing outside the
    embedder's space, and the overlay provenance vouches for the embedder
    keys it merged, so when an ``embedder.*`` leaf waits for a restart, so
    do they.
    """
    live_leaves = dict(_iter_leaves(live))
    fresh_leaves = dict(_iter_leaves(fresh))
    applied_candidates: dict[str, dict[str, Any]] = {}
    restart_required: dict[str, dict[str, Any]] = {}
    unchanged = 0
    for path in live_leaves.keys() | fresh_leaves.keys():
        live_val = live_leaves.get(path, _ABSENT)
        fresh_val = fresh_leaves.get(path, _ABSENT)
        if live_val != fresh_val:
            entry = {'old': live_val, 'new': fresh_val}
            if path in allowlist:
                applied_candidates[path] = entry
            else:
                restart_required[path] = entry
        else:
            unchanged += 1
    applied_candidates, restart_required = _hold_embedder_space_while_the_embedder_waits(
        applied_candidates, restart_required,
    )
    return ConfigDiff(
        applied_candidates=applied_candidates,
        restart_required=restart_required,
        unchanged=unchanged,
    )


def _set_leaf(model: FusedMemoryConfig, path: str, value: Any) -> None:
    """Write *value* to dotted *path* on *model*, bypassing per-write validation.

    A one-component path (top-level field) is written via ``object.__setattr__``.
    A longer path (a submodel leaf, e.g.
    ``reconciliation.stale_run_recovery_seconds`` or
    ``curator.pack_sweep.mode``) is written via plain ``setattr`` on the
    EXISTING innermost submodel object — mutating it in place to preserve
    submodel identity (I3), so held references (e.g.
    ``ReconciliationHarness.config``) observe the update. The single
    authoritative check is the post-apply whole-config re-validation in
    :func:`apply_reload`.
    """
    *owners, leaf = path.split('.')
    if not owners:
        object.__setattr__(model, leaf, value)
        return
    target: BaseModel = model
    for name in owners:
        target = getattr(target, name)
    setattr(target, leaf, value)


def apply_reload(
    live: FusedMemoryConfig,
    fresh: FusedMemoryConfig,
    allowlist: frozenset[str] = RELOADABLE_FIELDS,
) -> dict[str, Any]:
    """Diff *live* against *fresh* and apply every allowlisted differing leaf to
    *live* in place.

    Hybrid re-validation: leaf-copies bypass per-write validation (see
    :func:`_set_leaf`), so after copying, the resulting *live* is re-validated as
    a whole via ``FusedMemoryConfig.model_validate(live.model_dump())``. Two
    individually-valid configs can still combine into an invalid hybrid (a field
    bound like ``gt=0``, or a cross-field ``model_validator``) — if that happens,
    every applied leaf is synchronously rolled back to its captured old value and
    the reload is reported failed. Nothing is left mutated on failure.

    Returns ``{reloaded, applied, restart_required, unchanged, error}``.
    ``config_path`` is intentionally omitted here; the MCP tool injects it.
    """
    d = diff_config(live, fresh, allowlist)
    applied: dict[str, dict[str, Any]] = {}
    try:
        for path, old_new in d.applied_candidates.items():
            _set_leaf(live, path, old_new['new'])
            applied[path] = old_new
        FusedMemoryConfig.model_validate(live.model_dump())
    except (ValidationError, ValueError) as exc:
        # Roll back every leaf applied so far (order-independent: each write
        # restores its own captured old value) so `live` is left exactly as it
        # was before this call, even on a mid-loop raise.
        for path, old_new in applied.items():
            _set_leaf(live, path, old_new['old'])
        return {
            'reloaded': False,
            'applied': {},
            'restart_required': d.restart_required,
            'unchanged': d.unchanged,
            'error': f'hybrid-invariant: {exc}',
        }
    return {
        'reloaded': True,
        'applied': applied,
        'restart_required': d.restart_required,
        'unchanged': d.unchanged,
        'error': None,
    }
