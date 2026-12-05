"""The referent repair pass of services/episode_identity.py::EpisodeIdentityReconciler.

Every test drives ``run()`` over an episode whose verification records known
findings (tests/_episode_identity_fixtures.py), so the repair acts on nothing
but what verification found. Per resolvable finding the repair is

    ensure_entity_node  ->  reassign_edge  ->  refresh_entity_summary

plus two edge cases (a degenerate both-ends-on-one-node edge is skipped WHOLE;
a node the repair emptied that parses as a canonical task label is deleted),
and the INV-4 consecutive-repair-streak escalation.

NEVER GUESS is the structural default: a finding whose correct target could
not be determined is RECORDED and LEFT ALONE. ``'failed'`` is a third
disposition, distinct from both: "we tried and the backend did not cooperate"
is an infrastructure signal, not a refusal to guess.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _episode_identity_fixtures import (
    EpisodeShape,
    assert_never_repaired,
    both_ends_misattached,
    build_reconciler,
    correctly_attached_edge,
    edge,
    episode_result,
    junk_fallback_edge,
    misattached_pairing_edge,
    misattached_task_edge,
    one_episode,
    quiet_graphiti,
    run_locked,
    task_node,
    unary_fact_on_the_other_end,
)
from _fm_helpers import MockNode
from _queued_write_fixtures import queued

from fused_memory.backends.graphiti_client import (
    ActiveEdgesError,
    AmbiguousEntityError,
    EdgeNotFoundError,
)
from fused_memory.services.episode_identity import (
    REFERENT_REPAIR_STREAK_THRESHOLD,
    ReconcileStats,
    ReferentRepair,
    ReferentRepairStats,
    RepairOutcome,
)
from fused_memory.utils.canonical_labels import Referent
from fused_memory.utils.referent_verification import _implausible_target_reason

#: The module logger the success-line assertions below scope their
#: `caplog.at_level` to, so an unrelated logger's INFO cannot leak in.
_EPISODE_IDENTITY_LOGGER = 'fused_memory.services.episode_identity'


def _record(**overrides) -> ReferentRepair:
    """A minimally-valid repair record; overrides tune whichever field a test pins."""
    fields: dict[str, Any] = {
        'edge_uuid': 'e1',
        'which_end': 'source',
        'outcome': 'repaired',
        'old_endpoint_uuid': 'n-3129',
        'check': 'set-membership',
    }
    fields.update(overrides)
    return ReferentRepair(**fields)


class TestReferentRepairRecordVocabulary:
    """INV-2: repairs are STRUCTURED RECORDS, not a log line."""

    def test_outcome_vocabulary_is_closed_and_exactly_the_four_dispositions(self):
        """The single normative site for "what happened to this finding"."""
        assert tuple(RepairOutcome) == (
            'repaired', 'unrepairable', 'degenerate', 'failed',
        )

    def test_required_fields_construct_and_defaults_are_inert(self):
        record = _record()

        assert record.edge_uuid == 'e1'
        assert record.which_end == 'source'
        assert record.outcome == 'repaired'
        assert record.old_endpoint_uuid == 'n-3129'
        assert record.check == 'set-membership'
        # Every optional field defaults to "nothing happened", so a record
        # never claims a write it did not perform.
        assert record.new_endpoint_uuid == ''
        assert record.intended_referent == ''
        assert record.minted is False
        assert record.moved is False
        assert record.summaries_refreshed == ()
        assert record.deleted_emptied_node == ''
        assert record.reason == ''

    def test_is_keyword_only(self):
        """Positional construction of a twelve-field evidence record is how a
        field silently lands in the wrong slot."""
        with pytest.raises(TypeError):
            ReferentRepair('e1', 'source', 'repaired')  # type: ignore[misc]

    def test_is_frozen(self):
        """A repair record is evidence for DESTRUCTIVE edge surgery — a
        consumer must not be able to rewrite which edge end it names."""
        record = _record()
        with pytest.raises(dataclasses.FrozenInstanceError):
            record.outcome = 'unrepairable'  # type: ignore[misc]

    def test_summaries_refreshed_is_a_tuple_not_a_list(self):
        """`frozen=True` blocks attribute REBINDING only — a list field would
        leave `record.summaries_refreshed.append(...)` open, letting a consumer
        quietly widen the evidence of what this pass actually refreshed."""
        record = _record(summaries_refreshed=('n-3129', 'n-3127'))
        assert isinstance(record.summaries_refreshed, tuple)

    @pytest.mark.parametrize('outcome', list(RepairOutcome))
    def test_every_registered_outcome_constructs(self, outcome):
        assert _record(outcome=outcome).outcome == outcome

    def test_an_unregistered_outcome_raises_naming_the_vocabulary(self):
        """Exactly as `ReferentFinding.__post_init__` does for `check`: a
        disposition no consumer can key off must not be recordable."""
        with pytest.raises(ValueError) as exc:
            _record(outcome='partially-repaired')
        message = str(exc.value)
        assert 'partially-repaired' in message
        for registered in RepairOutcome:
            assert registered in message

    def test_to_dict_is_json_safe_and_keyed_by_field_names(self):
        record = _record(
            new_endpoint_uuid='n-3127',
            intended_referent='Task 3127',
            minted=True,
            moved=True,
            summaries_refreshed=('n-3129', 'n-3127'),
            deleted_emptied_node='n-3129',
            reason='',
        )
        payload = record.to_dict()

        assert payload == {
            'edge_uuid': 'e1',
            'which_end': 'source',
            'outcome': 'repaired',
            'old_endpoint_uuid': 'n-3129',
            'new_endpoint_uuid': 'n-3127',
            'intended_referent': 'Task 3127',
            'check': 'set-membership',
            'minted': True,
            'moved': True,
            'summaries_refreshed': ['n-3129', 'n-3127'],
            'deleted_emptied_node': 'n-3129',
            'reason': '',
        }
        # The tuple renders as a LIST — the escalation detail carries this
        # verbatim through `json.dumps`, and a tuple is not JSON.
        assert isinstance(payload['summaries_refreshed'], list)
        json.dumps(payload)


class TestReferentRepairStats:
    """The counts are @property comprehensions, never stored fields, so they
    CANNOT drift from the list they summarize."""

    def test_an_empty_stats_reports_every_count_as_zero(self):
        stats = ReferentRepairStats()

        assert stats.repairs == []
        assert stats.repaired == 0
        assert stats.flagged_unrepairable == 0
        assert stats.degenerate_edges == 0
        assert stats.failed == 0
        assert stats.nodes_minted == 0
        assert stats.nodes_deleted == 0

    def test_repaired_counts_only_records_that_actually_moved_an_endpoint(self):
        """A `moved=False` result is `reassign_edge`'s own corroborate-before-
        acting no-op — the edge was ALREADY correct, which is the opposite of a
        repair, and must never feed the storm streak."""
        stats = ReferentRepairStats(repairs=[
            _record(edge_uuid='e1', moved=True),
            _record(edge_uuid='e2', moved=False),
        ])
        assert stats.repaired == 1

    def test_unrepairable_and_degenerate_share_one_flagged_bucket(self):
        """The task's NEVER GUESS rule assigns both the same disposition —
        recorded and left alone — so the operator reads one number for
        "we refused to act"."""
        stats = ReferentRepairStats(repairs=[
            _record(edge_uuid='e1', outcome='unrepairable'),
            _record(edge_uuid='e2', outcome='degenerate'),
            _record(edge_uuid='e2', outcome='degenerate'),
        ])
        assert stats.flagged_unrepairable == 3

    def test_degenerate_edges_counts_EDGES_not_findings(self):
        """A degenerate edge produces one record per END; the operator's
        question is "how many edges did we skip whole"."""
        stats = ReferentRepairStats(repairs=[
            _record(edge_uuid='e1', which_end='source', outcome='degenerate'),
            _record(edge_uuid='e1', which_end='target', outcome='degenerate'),
            _record(edge_uuid='e2', which_end='source', outcome='degenerate'),
            _record(edge_uuid='e2', which_end='target', outcome='degenerate'),
        ])
        assert stats.degenerate_edges == 2
        assert stats.flagged_unrepairable == 4

    def test_failed_is_a_third_disposition_counted_separately(self):
        """"We tried and the backend did not cooperate" is an infrastructure
        signal — never folded into the NEVER-GUESS bucket."""
        stats = ReferentRepairStats(repairs=[
            _record(edge_uuid='e1', outcome='failed', reason='falkor down'),
            _record(edge_uuid='e2', outcome='unrepairable'),
        ])
        assert stats.failed == 1
        assert stats.flagged_unrepairable == 1
        assert stats.repaired == 0

    def test_nodes_minted_and_nodes_deleted_are_derived_from_the_records(self):
        stats = ReferentRepairStats(repairs=[
            _record(edge_uuid='e1', minted=True, moved=True,
                    deleted_emptied_node='n-3129'),
            _record(edge_uuid='e2', minted=False, moved=True),
        ])
        assert stats.nodes_minted == 1
        assert stats.nodes_deleted == 1

    def test_nodes_deleted_counts_DISTINCT_nodes(self):
        """Two repairs moving endpoints off the same node produce one
        deletion, stamped onto both records."""
        stats = ReferentRepairStats(repairs=[
            _record(edge_uuid='e1', moved=True, deleted_emptied_node='n-3129'),
            _record(edge_uuid='e2', moved=True, deleted_emptied_node='n-3129'),
        ])
        assert stats.nodes_deleted == 1


class TestReconcileStatsCarriesTheRepairRecord:
    """The aggregate the reconcile chain returns grows an eta field alongside
    zeta's, so a caller reads detection AND repair off one object."""

    def test_repair_stats_defaults_to_an_empty_instance(self):
        stats = ReconcileStats()
        assert isinstance(stats.repair_stats, ReferentRepairStats)
        assert stats.repair_stats.repairs == []

    def test_the_default_is_per_instance_not_shared(self):
        """A mutable default shared across instances would let one episode's
        repairs show up on another's audit record."""
        first = ReconcileStats()
        second = ReconcileStats()
        first.repair_stats.repairs.append(_record())
        assert second.repair_stats.repairs == []


# ---------------------------------------------------------------------------
# The repair sequence: ensure_entity_node -> reassign_edge -> refresh_entity_summary
# ---------------------------------------------------------------------------


async def _every_task_node_exists(name: str, *, group_id: str) -> list[dict[str, str]]:
    """``get_nodes_by_exact_name``: one row 'n-N' for any 'Task N', so a target resolves rather than mints."""
    if name.startswith('Task '):
        return [{'uuid': 'n-' + name.removeprefix('Task ')}]
    return []


@pytest.fixture
def graphiti():
    """A cooperative backend: every target exists, and every repair primitive succeeds."""
    double = quiet_graphiti()
    double.get_nodes_by_exact_name = AsyncMock(side_effect=_every_task_node_exists)
    double.ensure_entity_node = AsyncMock(return_value='n-3127')
    double.reassign_edge = AsyncMock(return_value=_reassigned())
    double.refresh_entity_summary = AsyncMock(return_value={})
    double.delete_entity = AsyncMock(return_value={})
    return double


@pytest.fixture
def reconciler(graphiti):
    return build_reconciler(graphiti)


@pytest.fixture
def make_reconciler(graphiti):
    """Factory: a reconciler over the ``graphiti`` fixture, built with *collaborators*."""
    def _build(**collaborators):
        return build_reconciler(graphiti, **collaborators)
    return _build


async def _reconcile(
    reconciler, graphiti, *shapes: EpisodeShape,
    group_id: str = 'dark_factory', episode_uuid: str | None = None,
    referent_source: str = 'derived',
) -> ReconcileStats:
    """run() over one episode carrying *shapes*."""
    result, referents = one_episode(*shapes, episode_uuid=episode_uuid)
    return await run_locked(
        reconciler, graphiti, result, group_id=group_id, referents=referents,
        referent_source=referent_source,
    )


async def _repairs_of(
    reconciler, graphiti, *shapes: EpisodeShape,
    group_id: str = 'dark_factory', episode_uuid: str | None = None,
) -> ReferentRepairStats:
    """What run()'s repair pass did over one episode carrying *shapes*."""
    stats = await _reconcile(
        reconciler, graphiti, *shapes, group_id=group_id, episode_uuid=episode_uuid,
    )
    return stats.repair_stats


class _Unreadable:
    """A malformed ``reassign_edge`` result field: any truth test raises *exc*."""

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def __bool__(self) -> bool:
        raise self._exc


def _reassigned(**overrides) -> dict:
    """`reassign_edge`'s audit dict, defaulting to a real move whose internal
    summary refresh SUCCEEDED for both affected endpoints (the ~100% path)."""
    payload = {
        'uuid': 'e1',
        'which_end': 'source',
        'old_endpoint_uuid': 'n-3129',
        'new_endpoint_uuid': 'n-3127',
        'unchanged_endpoint_uuid': 'n-other',
        'moved': True,
        'refreshed_nodes': ['n-3129', 'n-3127'],
    }
    payload.update(overrides)
    return payload


def _repair_success_lines(caplog) -> list[logging.LogRecord]:
    """The pass's "Referent repair executed" announcements.

    Keyed on the FORMAT STRING, never on the rendered message, so the
    emptied-node delete — INFO, on this very path — cannot be miscounted as a
    repair announcement.
    """
    return [
        r for r in caplog.records
        if isinstance(r.msg, str)
        and r.msg.startswith('Referent repair executed')
    ]


def _repair_warnings(caplog) -> list[logging.LogRecord]:
    """The repair pass's WARNINGs, not the verification pass's finding lines."""
    return [
        r for r in caplog.records
        if r.levelno == logging.WARNING
        and isinstance(r.msg, str)
        and r.msg.startswith('Referent repair')
    ]


def _streaks(reconciler) -> dict[str, int]:
    """The storm gauge as an operator reads it."""
    return dict(reconciler.counts.repair_streaks)


async def _run_repairing_passes(
    reconciler, graphiti, count: int, *, group_id: str = 'dark_factory',
) -> None:
    """Build a real streak of *count*: one episode per pass, each repairing one
    endpoint against the fixture's cooperative backend."""
    for _ in range(count):
        await _repairs_of(reconciler, graphiti, misattached_task_edge(), group_id=group_id)


class TestTheEpisodeUuidReachesTheCleanupGuard:
    """The emptied-node cleanup's foreign-relationship guard excludes only the
    in-flight episode's own MENTIONS, and the uuid it excludes is the one
    ``EpisodeWriteResult`` read off ``result.episode.uuid``. An episode whose
    uuid cannot be read excludes nothing: ``''`` is the fail-closed value."""

    @pytest.mark.asyncio
    async def test_the_written_episodes_uuid_is_the_one_excluded(self, graphiti, reconciler):
        await _repairs_of(
            reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-1',
        )

        graphiti.count_foreign_relationships.assert_awaited_once_with(
            'n-3129', group_id='dark_factory', episode_uuid='ep-1',
        )

    @pytest.mark.asyncio
    async def test_an_unreadable_episode_uuid_excludes_nothing(self, graphiti, reconciler):
        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.count_foreign_relationships.assert_awaited_once_with(
            'n-3129', group_id='dark_factory', episode_uuid='',
        )
        assert stats.repaired == 1


class TestTheRepairSequence:
    """ensure_entity_node THEN reassign_edge, in that order, per resolvable finding."""

    @pytest.mark.asyncio
    async def test_ensure_then_reassign_in_order_with_the_contract_arguments(
        self, graphiti, reconciler,
    ):
        """The mint step graphiti_core will never do for us, then the lossless
        endpoint move — ORDER pinned, not just arguments."""
        manager = MagicMock()
        manager.attach_mock(graphiti.ensure_entity_node, 'ensure_entity_node')
        manager.attach_mock(graphiti.reassign_edge, 'reassign_edge')

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.ensure_entity_node.assert_awaited_once_with(
            'Task 3127', group_id='dark_factory', merge_duplicates=False,
        )
        graphiti.reassign_edge.assert_awaited_once_with(
            'e1', 'n-3127', which_end='source', group_id='dark_factory',
        )
        assert [c[0] for c in manager.mock_calls] == [
            'ensure_entity_node', 'reassign_edge',
        ]
        assert stats.repaired == 1

    @pytest.mark.asyncio
    async def test_the_reassign_target_comes_from_ensure_entity_node_not_from_zeta(
        self, graphiti, reconciler,
    ):
        """THE assertion that keeps a stale zeta lookup from becoming the repair
        target.  `ensure_entity_node` re-reads under the lock and COLLAPSES a
        duplicate-name group; `finding.new_endpoint_uuid` is audit metadata its
        own docstring already calls "an audit convenience"."""
        graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[{'uuid': 'n-stale'}])
        graphiti.ensure_entity_node = AsyncMock(return_value='n-3127')
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned())

        await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.reassign_edge.assert_awaited_once_with(
            'e1', 'n-3127', which_end='source', group_id='dark_factory',
        )

    @pytest.mark.asyncio
    async def test_ensure_entity_node_is_called_even_when_zeta_already_resolved_a_uuid(
        self, graphiti, reconciler,
    ):
        """UNCONDITIONALLY, not only on zeta's None branch: it is idempotent
        (the resolve path mints nothing), and branching would create a second
        site that can disagree about what the edge should point at."""
        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.repairs[0].minted is False
        graphiti.ensure_entity_node.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_the_repair_record_carries_every_contract_field(self, graphiti, reconciler):
        stats = await _repairs_of(
            reconciler, graphiti, misattached_pairing_edge(landed='3129', cited='3127'),
        )

        assert len(stats.repairs) == 1
        record = stats.repairs[0]
        assert record.edge_uuid == 'e1'
        assert record.which_end == 'source'
        assert record.outcome == 'repaired'
        assert record.moved is True
        assert record.old_endpoint_uuid == 'n-3129'
        assert record.new_endpoint_uuid == 'n-3127'
        assert record.intended_referent == 'Task 3127'
        # Carried through from the finding that justified the repair, so a
        # reader never has to join back to the ReferentStats to learn why.
        assert record.check == 'per-edge-pairing'
        assert stats.repaired == 1

    @pytest.mark.asyncio
    async def test_the_old_endpoint_is_read_from_reassign_edge_not_from_the_finding(
        self, graphiti, reconciler,
    ):
        """INV-3 corroborate-before-acting, preserved by DELEGATION:
        `reassign_edge` re-reads BOTH endpoints from topology, so its report of
        what the edge actually hung off outranks zeta's in-memory snapshot."""
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(old_endpoint_uuid='n-actually-3130'),
        )

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.repairs[0].old_endpoint_uuid == 'n-actually-3130'

    @pytest.mark.asyncio
    async def test_the_repair_writes_in_the_group_run_was_given(self, graphiti, reconciler):
        """Findings carry run()'s group, so every repair write lands there."""
        await _repairs_of(reconciler, graphiti, misattached_task_edge(), group_id='reify')

        graphiti.ensure_entity_node.assert_awaited_once_with(
            'Task 3127', group_id='reify', merge_duplicates=False,
        )
        graphiti.reassign_edge.assert_awaited_once_with(
            'e1', 'n-3127', which_end='source', group_id='reify',
        )

    @pytest.mark.asyncio
    async def test_no_findings_costs_nothing(self, graphiti, reconciler):
        """The ~99.8% clean path must issue ZERO backend calls inside the
        per-group identity lock."""
        stats = await _repairs_of(reconciler, graphiti)
        assert_never_repaired(graphiti)
        assert stats.repairs == []


class TestTheRefreshBackstop:
    """Step 3 is a CONDITIONAL backstop, not an unconditional third call.

    `reassign_edge` already refreshes both AFFECTED endpoint summaries after a
    real move — but per-node try/except that LOGS AND SWALLOWS, reporting only
    what actually succeeded in `refreshed_nodes`.  So an unconditional third
    call doubles the summary regeneration on the ~100% happy path (inside the
    per-group identity lock, where every extra round-trip serializes same-group
    writes), while omitting step 3 leaves the PRD's stated user-observable
    signal — "the `Task N±1` summary no longer contains it" — silently
    degradable whenever that swallowed exception fires.
    """

    @pytest.mark.asyncio
    async def test_the_backstop_fires_for_both_endpoints_when_the_internal_refresh_failed(
        self, graphiti, reconciler,
    ):
        """`refreshed_nodes == []` is reassign_edge reporting that its own
        best-effort refresh was swallowed.  This is what makes the PRD's
        observable signal a GUARANTEE rather than a best effort."""
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(refreshed_nodes=[]),
        )

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        refreshed = {
            c.args[0] for c in graphiti.refresh_entity_summary.await_args_list
        }
        assert refreshed == {'n-3129', 'n-3127'}
        for call in graphiti.refresh_entity_summary.await_args_list:
            assert call.kwargs == {'group_id': 'dark_factory'}
        assert set(stats.repairs[0].summaries_refreshed) == {'n-3129', 'n-3127'}

    @pytest.mark.asyncio
    async def test_no_double_work_when_reassign_edge_already_refreshed_both(
        self, graphiti, reconciler,
    ):
        """The happy path costs ZERO extra round-trips inside the identity
        lock — and the record still reports both, because it says what is true
        of the GRAPH, not what this method happened to call."""
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(refreshed_nodes=['n-3129', 'n-3127']),
        )

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.refresh_entity_summary.assert_not_awaited()
        assert set(stats.repairs[0].summaries_refreshed) == {'n-3129', 'n-3127'}

    @pytest.mark.asyncio
    async def test_a_partial_internal_refresh_re_refreshes_only_the_remainder(
        self, graphiti, reconciler,
    ):
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(refreshed_nodes=['n-3127']),
        )

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.refresh_entity_summary.assert_awaited_once_with(
            'n-3129', group_id='dark_factory',
        )
        assert set(stats.repairs[0].summaries_refreshed) == {'n-3129', 'n-3127'}

    @pytest.mark.asyncio
    async def test_the_inv3_no_op_arm_refreshes_nothing_and_is_not_a_repair(
        self, graphiti, reconciler,
    ):
        """`moved=False` is `reassign_edge`'s own corroborate-before-acting
        guard: the edge had ALREADY been repointed, so no summary can have
        changed and no repair happened.  A corroborated no-op must not later
        feed the storm streak."""
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(moved=False, refreshed_nodes=[]),
        )

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.refresh_entity_summary.assert_not_awaited()
        assert stats.repairs[0].outcome == 'repaired'
        assert stats.repairs[0].moved is False
        assert stats.repairs[0].summaries_refreshed == ()
        assert stats.repaired == 0

    @pytest.mark.asyncio
    async def test_a_failing_backstop_refresh_is_swallowed_and_the_repair_stands(
        self, graphiti, reconciler, caplog,
    ):
        """The topology move ALREADY COMMITTED.  Un-counting it because the
        cosmetic summary regeneration failed would report zero repairs for an
        episode that performed one."""
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(refreshed_nodes=['n-3127']),
        )
        graphiti.refresh_entity_summary = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        with caplog.at_level(logging.WARNING):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.repairs[0].outcome == 'repaired'
        assert stats.repairs[0].moved is True
        assert stats.repaired == 1
        # Only what actually succeeded — the record never claims a refresh
        # that raised.
        assert stats.repairs[0].summaries_refreshed == ('n-3127',)
        assert any('n-3129' in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'exc_type', [asyncio.CancelledError, KeyboardInterrupt, SystemExit],
    )
    async def test_the_backstop_never_swallows_cancellation(self, graphiti, reconciler, exc_type):
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(refreshed_nodes=[]),
        )
        graphiti.refresh_entity_summary = AsyncMock(
            side_effect=exc_type('interrupted'),
        )

        with pytest.raises(exc_type):
            await _repairs_of(reconciler, graphiti, misattached_task_edge())

    @pytest.mark.asyncio
    async def test_a_wholesale_backstop_failure_never_downgrades_a_committed_move(
        self, graphiti, reconciler, caplog,
    ):
        """THE GUARD SPLIT AT THE COMMIT POINT, pinned.

        The backstop swallows per node, so reaching THIS arm takes a wholesale
        failure — a malformed `reassign_edge` result, say.  What matters is
        that it happens AFTER the endpoint move committed, so it must not be
        caught by the write guard around `ensure_entity_node`/`reassign_edge`:
        that would record `outcome='failed'` with `moved` never set, booking a
        real repair as an infrastructure fault that did nothing.  The
        downstream damage is not cosmetic — the repair vanishes from
        `stats.repaired`, its streak increment is suppressed, and the node it
        emptied drops out of the cleanup's candidate set.
        """
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned(
            new_endpoint_uuid=_Unreadable(TypeError('malformed reassign_edge result')),
        ))

        with caplog.at_level(logging.WARNING):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-1')

        assert stats.repairs[0].outcome == 'repaired'
        assert stats.repairs[0].moved is True
        assert stats.repaired == 1
        # Falls back to what `reassign_edge` itself reported refreshing — the
        # recovery path reports the graph, and cannot itself raise.
        assert stats.repairs[0].summaries_refreshed == ('n-3129', 'n-3127')
        # The three downstream consequences of a wrong `'failed'`, all absent.
        assert _streaks(reconciler)['dark_factory'] == 1
        graphiti.delete_entity.assert_awaited_once()
        assert any('committed' in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'exc_type', [asyncio.CancelledError, KeyboardInterrupt, SystemExit],
    )
    async def test_the_wholesale_backstop_guard_never_swallows_cancellation(
        self, graphiti, reconciler, exc_type,
    ):
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned(
            new_endpoint_uuid=_Unreadable(exc_type('interrupted')),
        ))

        with pytest.raises(exc_type):
            await _repairs_of(reconciler, graphiti, misattached_task_edge())


class TestNeverGuess:
    """An unresolvable finding is RECORDED and LEFT ALONE.

    The PRD's live boundary row, verbatim: the unary fact "Umbrella task 2519
    was filed and then cancelled to avoid orphaning its vector" sitting on the
    `Task 2520` node.  There is no correct target — the fact names exactly one
    task and it is not the one the edge landed on — so zeta records it with
    `resolvable=False` and a reason, and eta must not invent one.
    """

    @pytest.mark.asyncio
    async def test_no_write_primitive_is_awaited_at_all(self, graphiti, reconciler):
        """Not "attempted and rolled back" — never attempted.  The refusal is
        decided before any backend call."""
        await _repairs_of(reconciler, graphiti, unary_fact_on_the_other_end('e-2520'))
        assert_never_repaired(graphiti)

    @pytest.mark.asyncio
    async def test_the_record_carries_zetas_own_reason_verbatim(self, graphiti, reconciler):
        """The operator must see zeta's explanation, not an eta-authored
        paraphrase — a paraphrase is a second site that can drift from the rule
        that actually fired."""
        reconciled = await _reconcile(
            reconciler, graphiti, unary_fact_on_the_other_end('e-2520'),
        )
        stats = reconciled.repair_stats

        assert len(stats.repairs) == 1
        record = stats.repairs[0]
        assert record.outcome == 'unrepairable'
        assert record.reason
        assert record.reason == reconciled.referent_stats.findings[0].reason
        assert record.edge_uuid == 'e-2520'
        assert record.which_end == 'target'
        assert record.old_endpoint_uuid == 'n-2520'
        assert record.check == 'set-membership'
        # Nothing was targeted, minted, moved or refreshed.
        assert record.new_endpoint_uuid == ''
        assert record.intended_referent == ''
        assert record.moved is False
        assert record.minted is False
        assert record.summaries_refreshed == ()
        assert record.deleted_emptied_node == ''

    @pytest.mark.asyncio
    async def test_it_lands_in_the_flagged_bucket_and_never_in_repaired(
        self, graphiti, reconciler,
    ):
        stats = await _repairs_of(
            reconciler, graphiti, unary_fact_on_the_other_end('e-2520'),
        )
        assert stats.flagged_unrepairable == 1
        assert stats.repaired == 0
        assert stats.failed == 0

    @pytest.mark.asyncio
    async def test_a_mixed_batch_repairs_the_resolvable_one_and_records_both(
        self, graphiti, reconciler,
    ):
        """Different EDGES, so the degenerate-edge guard is not what is being
        exercised here — one finding refusing to be guessed at must not stop
        an unrelated edge's repair. e1's fact cites its target, so the second
        declared referent leaves it resolvable."""
        stats = await _repairs_of(
            reconciler, graphiti,
            misattached_task_edge('e1', fact='Task 3127 was verified'),
            unary_fact_on_the_other_end('e-2520'),
        )

        graphiti.ensure_entity_node.assert_awaited_once_with(
            'Task 3127', group_id='dark_factory', merge_duplicates=False,
        )
        graphiti.reassign_edge.assert_awaited_once_with(
            'e1', 'n-3127', which_end='source', group_id='dark_factory',
        )
        assert len(stats.repairs) == 2
        assert {r.outcome for r in stats.repairs} == {'repaired', 'unrepairable'}
        assert stats.repaired == 1
        assert stats.flagged_unrepairable == 1


class TestDegenerateEdges:
    """EDGE CASE (a): both ends of one edge would sit on one node.  Skip the
    edge WHOLE — never half-move it.

    Moving one end leaves the edge half-attributed between two different
    referents, and moving the second makes `reassign_edge` raise its
    self-referential-RELATES_TO ValueError — by which point the FIRST end has
    already committed, so the exception arrives far too late to be a guard.
    The decision therefore has to be made BEFORE any write for that edge.
    """

    @pytest.mark.asyncio
    async def test_case_a_a_self_loop_on_the_wrong_node_is_skipped_whole(
        self, graphiti, reconciler, caplog,
    ):
        """The LITERAL shape: one edge whose source and target are the SAME
        node, producing two findings that share an `old_endpoint_uuid`.
        Reachable, not hypothetical — `get_valid_edges_for_node`'s own
        docstring documents that an A->A RELATES_TO edge exists in this graph
        and double-matches its undirected query."""
        with caplog.at_level(logging.WARNING):
            stats = await _repairs_of(
                reconciler, graphiti,
                both_ends_misattached('e1', source='2520', target='2520'),
            )

        # Decided BEFORE any write, not by catching the ValueError after one
        # end has already moved.
        assert_never_repaired(graphiti)
        assert len(stats.repairs) == 2
        for record in stats.repairs:
            assert record.outcome == 'degenerate'
            assert record.moved is False
            assert record.minted is False
        assert stats.flagged_unrepairable == 2
        assert stats.degenerate_edges == 1
        assert stats.repaired == 0

        warnings = [r for r in _repair_warnings(caplog) if 'e1' in r.getMessage()]
        assert len(warnings) == 1
        assert 'n-2520' in warnings[0].getMessage()

    @pytest.mark.asyncio
    async def test_case_b_two_ends_converging_on_one_target_is_skipped_whole(
        self, graphiti, reconciler, caplog,
    ):
        """The PROJECTED shape: different `old_endpoint_uuid`s, but the SAME
        `intended_referent`, so applying both would leave `source == target` —
        exactly the self-loop `reassign_edge` refuses.  Equally reachable
        through zeta's rules: `_candidate_targets` subtracts `endpoint` and
        `other_endpoint`, neither of which removes a THIRD referent both ends
        would move onto."""
        with caplog.at_level(logging.WARNING):
            stats = await _repairs_of(reconciler, graphiti, both_ends_misattached('e2'))

        assert_never_repaired(graphiti)
        assert [r.outcome for r in stats.repairs] == ['degenerate', 'degenerate']
        assert stats.degenerate_edges == 1
        assert stats.repaired == 0

        warnings = [r for r in _repair_warnings(caplog) if 'e2' in r.getMessage()]
        assert len(warnings) == 1
        assert 'n-2520' in warnings[0].getMessage()
        assert 'n-2521' in warnings[0].getMessage()

    @pytest.mark.asyncio
    async def test_an_unresolvable_second_finding_does_not_make_an_edge_degenerate(
        self, graphiti, reconciler,
    ):
        """The converging-target arm compares RESOLVABLE findings only: a
        finding eta will never act on cannot converge with anything. The fact
        cites the target end's own task, which corroborates that end and leaves
        it unresolvable, while the source end resolves to the cited Task 3127."""
        landed, cited = task_node('3129'), task_node('9999')
        shape = EpisodeShape(
            edges=(edge('e4', fact='Task 9999 was reviewed alongside Task 3127',
                        source=landed.uuid, target=cited.uuid),),
            nodes=(landed, cited),
            referents=(Referent(number='3127'),),
        )

        stats = await _repairs_of(reconciler, graphiti, shape)

        assert stats.degenerate_edges == 0
        assert stats.repaired == 1
        assert stats.flagged_unrepairable == 1


class TestEmptiedNodeCleanup:
    """EDGE CASE (b): delete a node this pass emptied — under THREE conditions,
    all of which must hold.

    Two situations the node can be in, and the narrow guard is what
    distinguishes them.  If the project GENUINELY OWNS the task, the node keeps
    its pre-existing edges after the repair and must never be deleted —
    deleting a real task entity to fix an attribution error would be a far more
    damaging bug than the one being fixed.  If the node was MINTED by this very
    episode out of the mis-resolved reference alone, the repair leaves it
    edgeless and semantically wrong, and it would otherwise persist as a
    phantom entity future writes keep re-colliding with — leaving the fix only
    half-working, and keeping the duplicate-name key that disables
    `dedup_helpers`' deterministic exact-match protection.
    """

    @pytest.mark.asyncio
    async def test_positive_an_emptied_canonical_task_node_is_deleted(self, graphiti, reconciler):
        """`force=False` SPECIFICALLY: it guards a genuine RACE on valid edges
        — a node that gains a live edge between our read and the delete — and
        `force=True` would discard that.

        It is NOT, however, an independent check of the emptiness this cleanup
        is predicated on: `delete_entity` re-checks by calling
        `get_valid_edges_for_node`, the SAME query, so it is blind to exactly
        what condition 4 exists to see. See
        `TestTheFourthConditionOnTheCleanup`.
        """
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.get_valid_edges_for_node.assert_awaited_once_with(
            'n-3129', group_id='dark_factory',
        )
        graphiti.delete_entity.assert_awaited_once_with(
            'n-3129', group_id='dark_factory', force=False,
        )
        assert stats.repairs[0].deleted_emptied_node == 'n-3129'
        assert stats.nodes_deleted == 1

    @pytest.mark.asyncio
    async def test_negative_1_a_node_the_project_genuinely_owns_is_never_deleted(
        self, graphiti, reconciler,
    ):
        graphiti.get_valid_edges_for_node = AsyncMock(
            return_value=[{'uuid': 'e-other', 'fact': 'unrelated', 'name': 'X'}],
        )

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.delete_entity.assert_not_awaited()
        assert stats.repairs[0].deleted_emptied_node == ''
        assert stats.nodes_deleted == 0
        assert stats.repaired == 1

    @pytest.mark.asyncio
    async def test_negative_2_a_node_verification_never_named_is_never_deleted(
        self, graphiti, reconciler,
    ):
        """Only a node the finding named, under a name `parse_node_name`
        accepts, is a deletion candidate. When `reassign_edge`'s re-read reports
        a different old endpoint (here the edge's non-task end), no name is
        known for it, and no name means no deletion."""
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(old_endpoint_uuid='n-x-e1'),
        )

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.delete_entity.assert_not_awaited()
        assert stats.repairs[0].deleted_emptied_node == ''

    @pytest.mark.asyncio
    async def test_negative_3i_a_no_op_move_is_not_even_a_candidate(self, graphiti, reconciler):
        """`moved=False` means no endpoint LEFT the node — this pass emptied
        nothing, so it has no business asking whether the node is empty."""
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(moved=False, refreshed_nodes=[]),
        )
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.get_valid_edges_for_node.assert_not_awaited()
        graphiti.delete_entity.assert_not_awaited()
        assert stats.repairs[0].deleted_emptied_node == ''

    @pytest.mark.asyncio
    async def test_negative_3ii_the_node_that_GAINED_the_edge_is_never_a_candidate(
        self, graphiti, reconciler,
    ):
        """Only the OLD endpoint lost an edge.  Deleting the repair TARGET
        would undo the repair."""
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])

        await _repairs_of(reconciler, graphiti, misattached_task_edge())

        deleted = [c.args[0] for c in graphiti.delete_entity.await_args_list]
        assert 'n-3127' not in deleted
        assert deleted == ['n-3129']

    @pytest.mark.asyncio
    async def test_negative_4_a_node_only_flagged_is_never_a_candidate(self, graphiti, reconciler):
        """Nothing moved off a node whose finding was recorded 'unrepairable'
        or 'degenerate' — by definition, since eta refused to act on it."""
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        stats = await _repairs_of(
            reconciler, graphiti,
            unary_fact_on_the_other_end('e-u'),
            both_ends_misattached('e-d', source='2521', target='2521'),
        )

        assert [r.outcome for r in stats.repairs] == [
            'unrepairable', 'degenerate', 'degenerate',
        ]
        graphiti.get_valid_edges_for_node.assert_not_awaited()
        graphiti.delete_entity.assert_not_awaited()
        assert stats.nodes_deleted == 0

    @pytest.mark.asyncio
    async def test_the_candidate_set_is_deduplicated(self, graphiti, reconciler):
        """Two repairs moving endpoints off the SAME node produce exactly ONE
        emptiness check and ONE delete — the check is a query inside the
        identity lock, and the delete is irreversible."""
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.ensure_entity_node = AsyncMock(return_value='n-3127')
        graphiti.reassign_edge = AsyncMock(side_effect=[
            _reassigned(uuid='e1'), _reassigned(uuid='e2'),
        ])

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge('e1'), misattached_task_edge('e2'))

        graphiti.get_valid_edges_for_node.assert_awaited_once_with(
            'n-3129', group_id='dark_factory',
        )
        graphiti.delete_entity.assert_awaited_once_with(
            'n-3129', group_id='dark_factory', force=False,
        )
        # Stamped onto BOTH records — each one is evidence for the same delete.
        assert [r.deleted_emptied_node for r in stats.repairs] == ['n-3129', 'n-3129']
        assert stats.nodes_deleted == 1

    @pytest.mark.asyncio
    async def test_a_lost_race_is_a_clean_skip_not_a_destroyed_entity(
        self, graphiti, reconciler, caplog,
    ):
        """`ActiveEdgesError` means the node GAINED an edge between our check
        and the delete.  `force=False` is exactly what turns that lost race
        into a refusal — and a refusal must not un-count the repair that
        already committed."""
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.delete_entity = AsyncMock(
            side_effect=ActiveEdgesError('Entity n-3129 has 1 valid active edge(s)'),
        )

        with caplog.at_level(logging.INFO):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.repairs[0].outcome == 'repaired'
        assert stats.repairs[0].deleted_emptied_node == ''
        assert stats.nodes_deleted == 0
        assert stats.repaired == 1
        assert any('n-3129' in r.getMessage() for r in caplog.records)


class TestTheFourthConditionOnTheCleanup:
    """The node must have NO relationship of ANY type or validity other than
    THIS episode's own `MENTIONS` link.

    THE DEFECT THIS CLOSES. The original three-condition guard could
    irreversibly destroy a real, project-owned task entity together with its
    entire temporal history, and the exposure is neither cross-episode nor
    hypothetical — it is reachable inside ONE critical section:

    * `get_valid_edges_for_node` is `MATCH (n:Entity {uuid:$uuid})-[e:RELATES_TO]-()
      WHERE e.invalid_at IS NULL`. It sees ONLY currently-valid RELATES_TO, and
      is blind to invalidated RELATES_TO history and to `MENTIONS` from
      Episodic nodes.
    * `delete_entity(force=False)` re-checks by calling THAT SAME function, so
      it supplies no independent protection here; a same-query recheck cannot
      see what the first query is blind to. It still guards a genuine race on
      VALID edges, which is worth keeping, and nothing more.
    * `delete_entity_node` issues a bare `MATCH (n:Entity {uuid:$uuid}) DETACH
      DELETE n`, destroying EVERY relationship.
    * `parse_node_name` cannot discriminate: a genuine `Task 3129` node passes
      that guard BY CONSTRUCTION, since it is exactly a canonical task label.

    `_invalidate_stale_superseded_ttl_edges` is sub-pass FOUR of the same
    `EpisodeIdentityReconciler.run` chain and this cleanup is sub-pass EIGHT. So a
    real, project-owned `Task N` node whose facts were TTL-invalidated at pass 4
    reads as "empty" at pass 8 the moment eta moves its one remaining valid edge
    away — and is deleted with its full history, inside one critical section.
    """

    @pytest.mark.asyncio
    async def test_a_node_whose_history_is_merely_INVALIDATED_is_never_deleted(
        self, graphiti, reconciler,
    ):
        """THE CONFIRMED DEFECT, pinned. `Task 3129` is a real task the project
        owns; sub-pass four TTL-invalidated its facts earlier in this very
        chain, so `get_valid_edges_for_node` reports it empty while its
        temporal history is still in the graph and DETACH DELETE would destroy
        it.

        Refusing the cleanup must never un-count the reassignment that already
        committed: the endpoint move is the correctness fix, the deletion is
        opportunistic hygiene, and their outcomes are independent.
        """
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.count_foreign_relationships = AsyncMock(return_value=2)

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-1')

        graphiti.delete_entity.assert_not_awaited()
        assert stats.repairs[0].deleted_emptied_node == ''
        assert stats.nodes_deleted == 0
        assert stats.repairs[0].outcome == 'repaired'
        assert stats.repaired == 1

    @pytest.mark.asyncio
    async def test_a_node_mentioned_by_a_DIFFERENT_episode_is_never_deleted(
        self, graphiti, reconciler,
    ):
        """`(ep:Episodic)-[:MENTIONS]->(n:Entity)` provenance from any episode
        other than the one in flight proves the node pre-existed this write.
        Those links are load-bearing content — `maintenance/cross_graph_move.py`
        recreates them precisely because losing them loses provenance — and are
        invisible to every RELATES_TO-typed query in the backend."""
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.count_foreign_relationships = AsyncMock(return_value=1)

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-1')

        graphiti.delete_entity.assert_not_awaited()
        assert stats.repairs[0].deleted_emptied_node == ''
        assert stats.nodes_deleted == 0
        assert stats.repaired == 1

    @pytest.mark.asyncio
    async def test_the_exclusion_is_LIVE_not_dead_code(self, graphiti, reconciler):
        """THE PHANTOM THE CLEANUP EXISTS TO REMOVE still gets removed.

        graphiti_core's extraction mints the mis-resolved node AND its
        `MENTIONS` link from the same episodic node in the same `add_episode`,
        so a strict zero-degree predicate would NEVER fire on it — shipping
        dead code while leaving the duplicate-name key that disables
        `dedup_helpers`' deterministic exact-match protection. Excluding only
        this episode's own MENTIONS is what makes the guard both safe and
        useful.
        """
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.count_foreign_relationships = AsyncMock(return_value=0)

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-live-1')

        graphiti.count_foreign_relationships.assert_awaited_once_with(
            'n-3129', group_id='dark_factory', episode_uuid='ep-live-1',
        )
        graphiti.delete_entity.assert_awaited_once_with(
            'n-3129', group_id='dark_factory', force=False,
        )
        assert stats.repairs[0].deleted_emptied_node == 'n-3129'
        assert stats.nodes_deleted == 1

    @pytest.mark.asyncio
    async def test_FAIL_CLOSED_an_unknown_episode_costs_a_deletion_never_grants_one(
        self, graphiti, reconciler,
    ):
        """With `episode_uuid=''` the exclusion is dropped, so the node's own
        in-flight MENTIONS now COUNTS and the delete is refused.

        Losing the episode identity must cost a deletion, never grant one. That
        is the whole reason the parameter defaults to `''` rather than to
        something permissive.
        """
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.count_foreign_relationships = AsyncMock(return_value=1)

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.count_foreign_relationships.assert_awaited_once_with(
            'n-3129', group_id='dark_factory', episode_uuid='',
        )
        graphiti.delete_entity.assert_not_awaited()
        assert stats.nodes_deleted == 0
        assert stats.repaired == 1

    # ---- call shape and ORDER --------------------------------------------

    @pytest.mark.asyncio
    async def test_it_is_consulted_with_the_candidate_uuid_and_group(self, graphiti, reconciler):
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])

        await _repairs_of(reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-1')

        graphiti.count_foreign_relationships.assert_awaited_once_with(
            'n-3129', group_id='dark_factory', episode_uuid='ep-1',
        )

    @pytest.mark.asyncio
    async def test_a_node_with_a_surviving_valid_edge_is_never_even_queried(
        self, graphiti, reconciler,
    ):
        """THE CHEAP GUARDS STAY FIRST. Condition 3 is the cheap typed query;
        condition 4 is a new UNTYPED degree query, and both run inside the
        per-group identity lock where every avoidable round-trip is contention
        every other writer pays for. The new query is an ADDITION to the
        existing conditions, never a substitute for them."""
        graphiti.get_valid_edges_for_node = AsyncMock(
            return_value=[{'uuid': 'e-other', 'fact': 'unrelated', 'name': 'X'}],
        )

        await _repairs_of(reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-1')

        graphiti.count_foreign_relationships.assert_not_awaited()
        graphiti.delete_entity.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_unnamed_old_endpoint_is_never_even_queried(self, graphiti, reconciler):
        """Condition 2 is a free local check and stays ahead of both queries:
        an old endpoint the findings never named has no name to parse."""
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(old_endpoint_uuid='n-x-e1'),
        )

        await _repairs_of(reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-1')

        graphiti.count_foreign_relationships.assert_not_awaited()
        graphiti.delete_entity.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_no_op_move_is_never_even_queried(self, graphiti, reconciler):
        """Condition 1 is a free local check: nothing left the node, so it has
        no business asking anything about the node's degree."""
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(moved=False, refreshed_nodes=[]),
        )
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])

        await _repairs_of(reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-1')

        graphiti.count_foreign_relationships.assert_not_awaited()
        graphiti.delete_entity.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_exactly_one_call_per_deduplicated_candidate(self, graphiti, reconciler):
        """Two repairs moving endpoints off the SAME node produce ONE degree
        query, matching the existing one-emptiness-check-per-candidate pin."""
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.reassign_edge = AsyncMock(side_effect=[
            _reassigned(uuid='e1'), _reassigned(uuid='e2'),
        ])

        await _repairs_of(reconciler, graphiti, misattached_task_edge('e1'), misattached_task_edge('e2'), episode_uuid='ep-1')

        graphiti.count_foreign_relationships.assert_awaited_once_with(
            'n-3129', group_id='dark_factory', episode_uuid='ep-1',
        )

    # ---- guarded exactly like its neighbours ------------------------------

    @pytest.mark.asyncio
    async def test_a_raise_is_a_clean_per_candidate_skip(self, graphiti, reconciler, caplog):
        """It shares the SAME per-candidate try/except as the other two cleanup
        primitives — no new guard is introduced. A degree query that cannot be
        read is a refusal to delete, which is the safe direction, and it must
        not touch the reassignment that already committed."""
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.count_foreign_relationships = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        with caplog.at_level(logging.WARNING):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-1')

        graphiti.delete_entity.assert_not_awaited()
        assert stats.repairs[0].outcome == 'repaired'
        assert stats.repairs[0].deleted_emptied_node == ''
        assert stats.repaired == 1
        assert stats.nodes_deleted == 0
        assert any(r.exc_info for r in caplog.records)

    @pytest.mark.asyncio
    async def test_one_unreadable_candidate_does_not_strand_the_rest(self, graphiti, reconciler):
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.reassign_edge = AsyncMock(side_effect=[
            _reassigned(uuid='e1', old_endpoint_uuid='n-3129'),
            _reassigned(uuid='e2', old_endpoint_uuid='n-3130',
                        refreshed_nodes=['n-3130', 'n-3127']),
        ])
        graphiti.count_foreign_relationships = AsyncMock(
            side_effect=[RuntimeError('falkor down'), 0],
        )

        stats = await _repairs_of(
            reconciler, graphiti,
            misattached_task_edge('e1'), misattached_task_edge('e2', landed='3130'),
            episode_uuid='ep-1',
        )

        graphiti.delete_entity.assert_awaited_once_with(
            'n-3130', group_id='dark_factory', force=False,
        )
        assert stats.repaired == 2
        assert stats.nodes_deleted == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'exc_type', [asyncio.CancelledError, KeyboardInterrupt, SystemExit],
    )
    async def test_it_never_swallows_cancellation(self, graphiti, reconciler, exc_type):
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.count_foreign_relationships = AsyncMock(
            side_effect=exc_type('interrupted'),
        )

        with pytest.raises(exc_type):
            await _repairs_of(reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-1')


class TestCleanupIsGuardedIndependently:
    """A cleanup failure must never discard or un-count reassignments that
    already succeeded.

    The guard is the CLEANUP's OWN try/except, not the outer `_run_pass`:
    `_run_pass` substitutes an EMPTY `ReferentRepairStats` on a raise, which
    would discard the structured record of every reassignment that had already
    committed to the graph — reporting zero repairs for an episode that
    performed several.  Cleanup is opportunistic hygiene; the reassignment is
    the correctness fix, and their failure domains must not be shared.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize('failing', [
        'get_valid_edges_for_node', 'count_foreign_relationships', 'delete_entity',
    ])
    async def test_a_cleanup_failure_leaves_every_reassignment_intact(
        self, graphiti, reconciler, caplog, failing,
    ):
        setattr(
            graphiti, failing,
            AsyncMock(side_effect=RuntimeError('falkor down')),
        )
        if failing != 'get_valid_edges_for_node':
            graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])

        with caplog.at_level(logging.WARNING):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        # Returns NORMALLY, with a POPULATED stats — proving the guard is the
        # cleanup's own, not `_run_pass`'s empty-default substitution.
        assert isinstance(stats, ReferentRepairStats)
        assert len(stats.repairs) == 1
        assert stats.repairs[0].outcome == 'repaired'
        assert stats.repairs[0].summaries_refreshed == ('n-3129', 'n-3127')
        assert stats.repaired == 1
        assert stats.nodes_deleted == 0
        assert any(r.exc_info for r in caplog.records)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('failing', [
        'get_valid_edges_for_node', 'count_foreign_relationships', 'delete_entity',
    ])
    @pytest.mark.parametrize(
        'exc_type', [asyncio.CancelledError, KeyboardInterrupt, SystemExit],
    )
    async def test_cleanup_never_swallows_cancellation(
        self, graphiti, reconciler, failing, exc_type,
    ):
        setattr(
            graphiti, failing, AsyncMock(side_effect=exc_type('interrupted')),
        )
        if failing != 'get_valid_edges_for_node':
            graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])

        with pytest.raises(exc_type):
            await _repairs_of(reconciler, graphiti, misattached_task_edge())

    @pytest.mark.asyncio
    async def test_one_bad_candidate_does_not_stop_the_remaining_candidates(
        self, graphiti, reconciler,
    ):
        """Per-CANDIDATE, so a single node whose emptiness cannot be read does
        not leave every other phantom node behind."""
        graphiti.ensure_entity_node = AsyncMock(return_value='n-3127')
        graphiti.reassign_edge = AsyncMock(side_effect=[
            _reassigned(uuid='e1', old_endpoint_uuid='n-3129'),
            _reassigned(uuid='e2', old_endpoint_uuid='n-3130',
                        refreshed_nodes=['n-3130', 'n-3127']),
        ])
        graphiti.get_valid_edges_for_node = AsyncMock(
            side_effect=[RuntimeError('falkor down'), []],
        )

        stats = await _repairs_of(
            reconciler, graphiti,
            misattached_task_edge('e1'), misattached_task_edge('e2', landed='3130'),
        )

        graphiti.delete_entity.assert_awaited_once_with(
            'n-3130', group_id='dark_factory', force=False,
        )
        assert stats.repaired == 2
        assert stats.nodes_deleted == 1


class TestPerFindingFailureContainment:
    """`'failed'` is a THIRD disposition, distinct from both `'repaired'` and
    `'unrepairable'`.

    Unrepairable means WE REFUSED TO GUESS; failed means WE TRIED AND THE
    BACKEND DID NOT COOPERATE.  Conflating them would let a FalkorDB outage
    read as a scanner regression in leaf iota's rate, and would feed a false
    repair-storm streak whose whole claim is "the scanner or the resolver has
    REGRESSED".

    Containment is per-FINDING because each finding names a distinct
    (edge, end): one failure carries no information about the others, and
    aborting the batch would leave the graph in a state neither zeta's findings
    nor eta's records describe.
    """

    @pytest.mark.asyncio
    async def test_a_failing_ensure_entity_node_contains_to_that_finding(
        self, graphiti, reconciler, caplog,
    ):
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=[RuntimeError('falkor down'), 'n-3127'],
        )
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned(uuid='e2'))

        with caplog.at_level(logging.WARNING):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge('e1'), misattached_task_edge('e2'))

        # No reassign for the failed finding; the OTHER one is fully repaired.
        graphiti.reassign_edge.assert_awaited_once_with(
            'e2', 'n-3127', which_end='source', group_id='dark_factory',
        )
        failed = [r for r in stats.repairs if r.outcome == 'failed']
        assert len(failed) == 1
        assert failed[0].edge_uuid == 'e1'
        assert 'falkor down' in failed[0].reason
        assert stats.repaired == 1
        assert stats.failed == 1
        # The operator sees WHICH edge end was left unrepaired.
        assert any('e1' in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('exc', [
        EdgeNotFoundError('edge e1 not found'),
        ValueError('reassign_edge: refusing to create a self-referential edge'),
    ])
    async def test_a_failing_reassign_edge_contains_to_that_finding(
        self, graphiti, reconciler, exc,
    ):
        """`EdgeNotFoundError` = the edge was tombstoned between zeta and eta.
        `ValueError` = the self-loop refusal.  Both contain identically."""
        graphiti.reassign_edge = AsyncMock(
            side_effect=[exc, _reassigned(uuid='e2')],
        )

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge('e1'), misattached_task_edge('e2'))

        assert stats.failed == 1
        assert stats.repaired == 1
        assert [r.outcome for r in stats.repairs] == ['failed', 'repaired']

    @pytest.mark.asyncio
    async def test_a_failed_reassign_leaves_the_node_out_of_the_cleanup_candidates(
        self, graphiti, reconciler,
    ):
        """Nothing moved off it, so there is nothing to clean up — and a node
        deleted on the strength of a move that did not happen would be the
        most damaging possible outcome of this pass."""
        graphiti.reassign_edge = AsyncMock(
            side_effect=ValueError('refusing to create a self-referential edge'),
        )
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.get_valid_edges_for_node.assert_not_awaited()
        graphiti.delete_entity.assert_not_awaited()
        assert stats.nodes_deleted == 0

    @pytest.mark.asyncio
    async def test_a_failed_record_never_counts_as_a_repair(self, graphiti, reconciler):
        """A broken backend must not masquerade as a repair storm."""
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.repaired == 0
        assert stats.flagged_unrepairable == 0, (
            "'failed' must not be folded into the NEVER-GUESS bucket"
        )
        assert stats.failed == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'primitive', ['ensure_entity_node', 'reassign_edge'],
    )
    @pytest.mark.parametrize(
        'exc_type', [asyncio.CancelledError, KeyboardInterrupt, SystemExit],
    )
    async def test_the_per_finding_guard_never_swallows_cancellation(
        self, graphiti, reconciler, primitive, exc_type,
    ):
        setattr(
            graphiti, primitive, AsyncMock(side_effect=exc_type('interrupted')),
        )

        with pytest.raises(exc_type):
            await _repairs_of(reconciler, graphiti, misattached_task_edge())


class TestADegradedTargetLookupDefersTheRepair:
    """"Could not look" is not "not there", so eta acts on neither reading.

    zeta stamps `uuid_lookup_degraded=True` when its lookup of the intended
    target raised, and always pairs it with `new_endpoint_uuid=None`. Read as
    "absent", that None would send the finding through resolve-or-MINT and book
    `minted=True` for a node nobody showed was missing. eta instead DEFERS it:
    nothing is written, and the record is `'failed'`, the infrastructure bucket,
    because the backend did not cooperate. It is never a refusal.
    """

    @pytest.fixture(autouse=True)
    def _the_lookup_of_task_3127_raises(self, graphiti):
        async def lookup(name, *, group_id):
            if name == 'Task 3127':
                raise RuntimeError('falkor down')
            return await _every_task_node_exists(name, group_id=group_id)

        graphiti.get_nodes_by_exact_name = AsyncMock(side_effect=lookup)

    @pytest.mark.asyncio
    async def test_a_degraded_finding_writes_nothing_and_books_failed(self, graphiti, reconciler):
        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert_never_repaired(graphiti)
        assert len(stats.repairs) == 1
        record = stats.repairs[0]
        assert record.outcome == 'failed'
        assert record.minted is False
        assert record.moved is False
        assert record.new_endpoint_uuid == ''
        assert record.intended_referent == 'Task 3127'
        assert 'Task 3127' in record.reason
        assert stats.failed == 1
        assert stats.nodes_minted == 0
        assert stats.repaired == 0
        assert stats.flagged_unrepairable == 0, (
            'infrastructure, not a refusal: it must stay out of the NEVER-GUESS '
            'bucket'
        )

    @pytest.mark.asyncio
    async def test_the_deferral_is_contained_to_that_finding(self, graphiti, reconciler):
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned(uuid='e2'))

        stats = await _repairs_of(
            reconciler, graphiti,
            misattached_task_edge('e1', fact='Task 3127 was verified'),
            misattached_task_edge('e2', intended='3128', fact='Task 3128 was verified'),
        )

        graphiti.ensure_entity_node.assert_awaited_once_with(
            'Task 3128', group_id='dark_factory', merge_duplicates=False,
        )
        graphiti.reassign_edge.assert_awaited_once_with(
            'e2', 'n-3127', which_end='source', group_id='dark_factory',
        )
        assert [r.outcome for r in stats.repairs] == ['failed', 'repaired']

    @pytest.mark.asyncio
    async def test_the_deferral_warns_once_naming_the_edge_and_announces_no_repair(
        self, graphiti, reconciler, caplog,
    ):
        with caplog.at_level(logging.INFO, logger=_EPISODE_IDENTITY_LOGGER):
            await _repairs_of(reconciler, graphiti, misattached_task_edge())

        warnings = [
            r for r in caplog.records
            if r.levelno == logging.WARNING and r.msg.startswith('Referent repair')
        ]
        assert len(warnings) == 1
        assert 'e1' in warnings[0].getMessage()
        assert _repair_success_lines(caplog) == []

    @pytest.mark.asyncio
    async def test_a_degraded_fallback_target_is_deferred_not_refused_as_implausible(
        self, graphiti, make_reconciler,
    ):
        """The plausibility guard reads target existence off the same lookup.
        Reading a degraded answer as "absent" would refuse with a reason saying
        no node of that name exists, a claim that lookup never checked."""
        graphiti.get_nodes_by_exact_name = AsyncMock(side_effect=RuntimeError('falkor down'))
        reconciler = make_reconciler(known_projects={'dark_factory': '/tmp/df-root'})

        stats = await _repairs_of(reconciler, graphiti, junk_fallback_edge())

        record = stats.repairs[0]
        assert record.outcome == 'failed'
        assert stats.flagged_unrepairable == 0
        graphiti.ensure_entity_node.assert_not_awaited()


class TestAnExecutedRepairEmitsOneStructuredSuccessLine:
    """The thing this pass EXISTS to do was the one thing it never said.

    zeta's findings are WARNINGs, and eta's refusals, failures and deletions
    all log — but moving an endpoint, the cure itself, was silent, so 4 of 5
    real repairs left zero trace and an operator reading syslog saw only the
    diagnosis. INFO rather than WARNING, matching the emptied-node DELETE line
    one arm over: a strictly more destructive COMPLETED action already at INFO,
    and the level `server/main.py` sets as the deployed root, so the line
    genuinely lands.
    """

    @staticmethod
    def _payload(record: logging.LogRecord) -> dict:
        """The structured dict, read off `record.args` rather than parsed back
        out of the message.

        `logging` unwraps a lone non-empty Mapping argument onto `record.args`
        directly instead of wrapping it in a 1-tuple, so this is the dict the
        call site passed, byte for byte.
        """
        assert isinstance(record.args, dict)
        return record.args

    @pytest.mark.asyncio
    async def test_one_info_line_carries_the_whole_repair_as_structured_data(
        self, graphiti, reconciler, caplog,
    ):
        with caplog.at_level(logging.INFO, logger=_EPISODE_IDENTITY_LOGGER):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.repaired == 1
        lines = _repair_success_lines(caplog)
        assert len(lines) == 1
        assert lines[0].levelno == logging.INFO
        payload = self._payload(lines[0])

        assert payload['edge_uuid'] == 'e1'
        assert payload['which_end'] == 'source'
        assert payload['old_endpoint_uuid'] == 'n-3129'
        assert payload['old_endpoint_name'] == 'Task 3129'
        assert payload['new_endpoint_uuid'] == 'n-3127'
        assert payload['intended_referent'] == 'Task 3127'
        assert payload['check'] == 'set-membership'
        assert payload['minted'] is False
        # The scope run() was called with: nine projects interleave in one log.
        assert payload['group_id'] == 'dark_factory'
        # The payload IS the audit record, MINUS the one field that is not yet
        # determined when the line is emitted, PLUS exactly the two facts the
        # record does not hold.
        assert set(payload) == (
            set(stats.repairs[0].to_dict()) - {'deleted_emptied_node'}
        ) | {'group_id', 'old_endpoint_name'}
        # `intended_referent` already IS the new endpoint's canonical
        # `node_name`, so a `new_endpoint_name` key would be the same value
        # twice in one payload under two names.
        assert 'new_endpoint_name' not in payload

    @pytest.mark.asyncio
    async def test_the_line_omits_the_field_that_is_not_settled_yet(
        self, graphiti, reconciler, caplog,
    ):
        """`deleted_emptied_node` is stamped onto the record by
        `_cleanup_emptied_nodes` STRICTLY AFTER this line is emitted, so on the
        line it would read `''` for every repair ever logged — including this
        one, whose old endpoint IS then deleted. A key that is constant by
        construction is worse than a missing one: it invites a consumer to
        aggregate over it and it contradicts the delete's own INFO line.
        """
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])

        with caplog.at_level(logging.INFO, logger=_EPISODE_IDENTITY_LOGGER):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        # The cleanup really did fire for this repair — otherwise the omission
        # below would be pinning the uninteresting half of the case.
        assert stats.repairs[0].deleted_emptied_node == 'n-3129'
        assert 'deleted_emptied_node' in stats.repairs[0].to_dict()
        payload = self._payload(_repair_success_lines(caplog)[0])
        assert 'deleted_emptied_node' not in payload
        # And the deletion still announces itself on its own line.
        assert any(
            isinstance(r.msg, str) and 'emptied' in r.msg
            for r in caplog.records
        )

    @pytest.mark.asyncio
    async def test_the_old_endpoint_uuid_is_the_reread_not_the_findings_copy(
        self, graphiti, reconciler, caplog,
    ):
        """`reassign_edge` re-reads the edge under the lock. The finding's copy
        is this episode's PRE-NORMALIZATION view and can name a node that lost
        a merge — so the line must say where the edge actually came FROM."""
        graphiti.reassign_edge = AsyncMock(
            return_value=_reassigned(old_endpoint_uuid='n-reread'),
        )

        with caplog.at_level(logging.INFO, logger=_EPISODE_IDENTITY_LOGGER):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert self._payload(_repair_success_lines(caplog)[0])[
            'old_endpoint_uuid'
        ] == 'n-reread'
        assert stats.repairs[0].old_endpoint_uuid == 'n-reread'

    @pytest.mark.asyncio
    async def test_the_line_count_equals_repair_stats_repaired(
        self, graphiti, reconciler, caplog,
    ):
        """Four records, ONE executed repair, one line.

        The gate is `moved` — the same discriminator
        `ReferentRepairStats.repaired` already uses — so "one line per executed
        repair" and that property agree BY CONSTRUCTION rather than by two
        sites staying in lockstep.
        """
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=['n-3127', 'n-3127', RuntimeError('falkor down')],
        )
        graphiti.reassign_edge = AsyncMock(side_effect=[
            _reassigned(uuid='e-moved'),
            _reassigned(uuid='e-noop', moved=False),
        ])

        with caplog.at_level(logging.INFO, logger=_EPISODE_IDENTITY_LOGGER):
            stats = await _repairs_of(
                reconciler, graphiti,
                misattached_task_edge('e-moved', fact='Task 3127 was verified'),
                misattached_task_edge('e-noop', fact='Task 3127 was verified'),
                misattached_task_edge('e-failed', fact='Task 3127 was verified'),
                unary_fact_on_the_other_end('e-unrepairable'),
            )

        assert [r.outcome for r in stats.repairs] == [
            'repaired', 'repaired', 'failed', 'unrepairable',
        ]
        # The no-op is `reassign_edge`'s corroborate-before-acting arm: the
        # edge was already correct and NOTHING was written, so it is not an
        # executed repair and announces nothing.
        assert [r.moved for r in stats.repairs] == [True, False, False, False]
        assert stats.repaired == 1

        lines = _repair_success_lines(caplog)
        assert len(lines) == stats.repaired
        assert self._payload(lines[0])['edge_uuid'] == 'e-moved'

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('new_endpoint_uuid', 'expected_minted'),
        [('n-3127', False), (None, True)],
    )
    async def test_minted_on_the_line_agrees_with_the_audit_record(
        self, graphiti, reconciler, caplog, new_endpoint_uuid, expected_minted,
    ):
        """`minted` is the one field an operator cannot re-derive from the
        graph afterwards, so the line must carry the RECORD's value rather than
        re-compute a second one that can drift from it."""
        if new_endpoint_uuid is None:
            graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])

        with caplog.at_level(logging.INFO, logger=_EPISODE_IDENTITY_LOGGER):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.repairs[0].minted is expected_minted
        assert self._payload(
            _repair_success_lines(caplog)[0],
        )['minted'] is expected_minted

    @pytest.mark.asyncio
    async def test_a_failed_finding_warns_exactly_as_before_and_announces_nothing(
        self, graphiti, reconciler, caplog,
    ):
        """ADDITIVE: the new line neither displaces nor duplicates the
        existing failure WARNING."""
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        with caplog.at_level(logging.INFO, logger=_EPISODE_IDENTITY_LOGGER):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.failed == 1
        assert stats.repaired == 0
        assert _repair_success_lines(caplog) == []
        warnings = _repair_warnings(caplog)
        assert len(warnings) == 1
        assert 'e1' in warnings[0].getMessage()

    @pytest.mark.asyncio
    async def test_a_committed_move_whose_backstop_failed_still_announces_itself(
        self, graphiti, reconciler, caplog,
    ):
        """BOTH lines, at their own levels: the WARNING that the summary
        regeneration is in doubt, and the INFO that the move stands."""
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned(
            new_endpoint_uuid=_Unreadable(TypeError('malformed reassign_edge result')),
        ))

        with caplog.at_level(logging.INFO, logger=_EPISODE_IDENTITY_LOGGER):
            stats = await _repairs_of(reconciler, graphiti, misattached_task_edge(), episode_uuid='ep-1')

        assert stats.repaired == 1
        assert len(_repair_success_lines(caplog)) == 1
        warnings = _repair_warnings(caplog)
        assert len(warnings) == 1
        assert 'committed' in warnings[0].getMessage()


@pytest.mark.asyncio
class TestReferentRepairStreakSemantics:
    """INV-4: the consecutive-repair streak, per group_id.

    The counter half of the storm escape.  It copies
    `MergeWorker._record_runner_unavailable` / `_record_runner_recovered`
    exactly, including their ASYMMETRY: the streak is cleared only by a
    POSITIVE health signal (a pass that actually looked and found nothing to
    repair), never by the mere absence of a failure.  A pass that checked
    nothing has produced no evidence either way, and letting it clear the
    streak would make the alarm unreachable in a corpus where most writes
    carry no referent set at all.
    """

    async def test_the_streak_map_is_constructed_unconditionally(self, graphiti, reconciler):
        """Like the three storm counters already in `__init__`: an alarm bound
        to a conditionally-constructed component goes dark in exactly the
        degraded configuration where a repair storm is least likely to be
        noticed any other way."""
        assert _streaks(reconciler) == {}

    async def test_a_pass_that_repaired_increments_the_streak_by_exactly_one(
        self, graphiti, reconciler,
    ):
        """The streak counts consecutive EPISODES; the per-episode repair count
        rides separately, so three repairs in one pass is still +1."""
        await _repairs_of(reconciler, graphiti, misattached_task_edge())
        assert _streaks(reconciler)['dark_factory'] == 1

        await _repairs_of(reconciler, graphiti, misattached_task_edge())
        assert _streaks(reconciler)['dark_factory'] == 2

    async def test_many_repairs_in_one_pass_still_increment_by_one(self, graphiti, reconciler):
        graphiti.reassign_edge = AsyncMock(side_effect=[
            _reassigned(uuid='e1'), _reassigned(uuid='e2'), _reassigned(uuid='e3'),
        ])

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge('e1'), misattached_task_edge('e2'), misattached_task_edge('e3'))

        assert stats.repaired == 3
        assert _streaks(reconciler)['dark_factory'] == 1

    async def test_a_pass_that_checked_and_repaired_nothing_resets_the_streak(
        self, graphiti, reconciler,
    ):
        """The POSITIVE health signal — we looked, the graph was clean. The
        run ends, so the group drops out of the gauge."""
        await _run_repairing_passes(reconciler, graphiti, 7)

        await _repairs_of(reconciler, graphiti, correctly_attached_edge())

        assert 'dark_factory' not in _streaks(reconciler)

    async def test_a_pass_that_checked_nothing_leaves_the_streak_unchanged(
        self, graphiti, reconciler,
    ):
        """"We did not look" is not evidence of health."""
        await _run_repairing_passes(reconciler, graphiti, 7)

        await _repairs_of(reconciler, graphiti)

        assert _streaks(reconciler)['dark_factory'] == 7

    async def test_a_checked_nothing_pass_does_not_even_create_the_key(
        self, graphiti, reconciler,
    ):
        await _repairs_of(reconciler, graphiti, group_id='reify')
        assert 'reify' not in _streaks(reconciler)

    async def test_an_unrepairable_only_pass_does_not_increment(self, graphiti, reconciler):
        await _run_repairing_passes(reconciler, graphiti, 3)

        stats = await _repairs_of(reconciler, graphiti, unary_fact_on_the_other_end())

        assert stats.repaired == 0
        assert 'dark_factory' not in _streaks(reconciler), (
            'it CHECKED an endpoint and performed no repair — that is the '
            'reset arm, not the unchanged arm'
        )

    async def test_a_degenerate_only_pass_does_not_increment(self, graphiti, reconciler):
        await _run_repairing_passes(reconciler, graphiti, 3)

        stats = await _repairs_of(
            reconciler, graphiti, both_ends_misattached(source='2520', target='2520'),
        )

        assert stats.degenerate_edges == 1
        assert stats.repaired == 0
        assert 'dark_factory' not in _streaks(reconciler)

    async def test_a_failed_only_pass_leaves_the_streak_unchanged(self, graphiti, reconciler):
        """A backend fault is no evidence either way. It must not masquerade
        as a storm, and it must not pass as the positive health signal the
        reset arm needs: "we looked and none needed moving" is false for an
        episode whose repair the backend refused."""
        await _run_repairing_passes(reconciler, graphiti, 2)
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.failed == 1
        assert _streaks(reconciler)['dark_factory'] == 2

    async def test_a_degraded_deferral_only_pass_leaves_the_streak_unchanged(
        self, graphiti, reconciler,
    ):
        await _run_repairing_passes(reconciler, graphiti, 2)
        graphiti.get_nodes_by_exact_name = AsyncMock(side_effect=RuntimeError('falkor down'))

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.failed == 1
        assert _streaks(reconciler)['dark_factory'] == 2

    async def test_a_failed_only_pass_does_not_create_the_streak_key(self, graphiti, reconciler):
        """No conclusion has been drawn about that group, exactly as on the
        checked-nothing arm."""
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        await _repairs_of(reconciler, graphiti, misattached_task_edge(), group_id='reify')

        assert 'reify' not in _streaks(reconciler)

    async def test_a_pass_that_repaired_and_failed_still_increments(self, graphiti, reconciler):
        """A real repair outranks a co-occurring failure."""
        await _run_repairing_passes(reconciler, graphiti, 2)
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=[RuntimeError('falkor down'), 'n-3127'],
        )
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned(uuid='e2'))

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge('e1'), misattached_task_edge('e2'))

        assert stats.repaired == 1
        assert stats.failed == 1
        assert _streaks(reconciler)['dark_factory'] == 3

    async def test_a_moved_false_no_op_pass_does_not_increment(self, graphiti, reconciler):
        """`reassign_edge`'s corroborate-before-acting no-op: the edge was
        ALREADY correct, so the graph is healthy, not storming."""
        await _run_repairing_passes(reconciler, graphiti, 3)
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned(
            moved=False, old_endpoint_uuid='n-3127', refreshed_nodes=[],
        ))

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.repaired == 0
        assert 'dark_factory' not in _streaks(reconciler)

    async def test_streaks_are_independent_per_group_id(self, graphiti, reconciler):
        """The escalation queue is per-project: a regression in one project's
        graph must not be masked by another project's clean writes."""
        await _repairs_of(reconciler, graphiti, misattached_task_edge())
        await _repairs_of(reconciler, graphiti, misattached_task_edge())
        assert _streaks(reconciler)['dark_factory'] == 2
        assert 'reify' not in _streaks(reconciler)

        # A clean pass in `reify` must not touch dark_factory's streak.
        await _repairs_of(reconciler, graphiti, correctly_attached_edge(), group_id='reify')
        assert 'reify' not in _streaks(reconciler)
        assert _streaks(reconciler)['dark_factory'] == 2

        # ...and a repair in `reify` does not increment dark_factory's.
        await _repairs_of(reconciler, graphiti, misattached_task_edge(), group_id='reify')
        assert _streaks(reconciler)['reify'] == 1
        assert _streaks(reconciler)['dark_factory'] == 2


@pytest.mark.asyncio
class TestTheRepairCounts:
    """``EpisodeIdentityReconciler.counts``: the repair totals, and the live
    streaks as their own field."""

    async def test_every_bucket_exists_from_construction(self, graphiti, reconciler):
        """A reader never has to distinguish "zero" from "absent"."""
        counts = reconciler.counts
        assert dict(counts.repairs) == {
            'repaired': 0,
            'flagged_unrepairable': 0,
            'failed': 0,
            'nodes_minted': 0,
            'nodes_deleted': 0,
        }
        assert dict(counts.repair_streaks) == {}

    async def test_totals_are_process_lifetime_not_per_episode(self, graphiti, reconciler):
        graphiti.reassign_edge = AsyncMock(side_effect=[
            _reassigned(uuid='e1'), _reassigned(uuid='e2'),
        ])

        await _repairs_of(reconciler, graphiti, misattached_task_edge('e1'))
        await _repairs_of(
            reconciler, graphiti,
            misattached_task_edge('e2', fact='Task 3127 was verified'),
            unary_fact_on_the_other_end('e9'),
        )

        counts = reconciler.counts.repairs
        assert counts['repaired'] == 2
        assert counts['flagged_unrepairable'] == 1

    async def test_totals_accumulate_across_group_ids(self, graphiti, reconciler):
        await _repairs_of(reconciler, graphiti, misattached_task_edge())
        await _repairs_of(reconciler, graphiti, misattached_task_edge(), group_id='reify')

        assert reconciler.counts.repairs['repaired'] == 2

    async def test_minted_and_deleted_are_reported(self, graphiti, reconciler):
        """`new_endpoint_uuid is None` is zeta reporting no pre-existing node,
        so `ensure_entity_node` took the MINT path; the emptied old endpoint is
        then a canonical task label with no valid edges left."""
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])

        await _repairs_of(reconciler, graphiti, misattached_task_edge())

        counts = reconciler.counts.repairs
        assert counts['nodes_minted'] == 1
        assert counts['nodes_deleted'] == 1

    async def test_failed_is_reported_separately_from_flagged(self, graphiti, reconciler):
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        await _repairs_of(reconciler, graphiti, misattached_task_edge())

        counts = reconciler.counts.repairs
        assert counts['failed'] == 1
        assert counts['flagged_unrepairable'] == 0

    async def test_live_streaks_ride_alongside_the_totals(self, graphiti, reconciler):
        await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert dict(reconciler.counts.repair_streaks) == {'dark_factory': 1}

    async def test_the_snapshot_cannot_be_used_to_mutate_state(
        self, graphiti, reconciler,
    ):
        """A read-only escape hatch a consumer can write through is not an
        escape hatch."""
        await _repairs_of(reconciler, graphiti, misattached_task_edge())

        counts = reconciler.counts
        with pytest.raises(TypeError):
            counts.repairs['repaired'] = 9999  # type: ignore[index]
        with pytest.raises(TypeError):
            counts.repair_streaks['injected'] = 1  # type: ignore[index]

        fresh = reconciler.counts
        assert fresh.repairs['repaired'] == 1
        assert dict(fresh.repair_streaks) == {'dark_factory': 1}


@pytest.fixture
def to_thread_spy(monkeypatch):
    """Records every `asyncio.to_thread` dispatch and whether it COMPLETED.

    Patching the real hop rather than the escalator seam is deliberate: the
    thing under test is that the blocking escalation I/O leaves the event loop
    at all, which a mock on the escalator alone cannot observe.
    """
    calls: list[tuple] = []
    completed: list[tuple] = []
    real_to_thread = asyncio.to_thread

    async def _spy(func, *args, **kwargs):
        calls.append((func, args, kwargs))
        if getattr(func, '__module__', '').startswith('fused_memory.middleware'):
            # Don't touch a real escalation queue from a unit test.
            completed.append((func, args, kwargs))
            return None
        result = await real_to_thread(func, *args, **kwargs)
        completed.append((func, args, kwargs))
        return result

    monkeypatch.setattr(asyncio, 'to_thread', _spy)
    _spy.calls = calls  # type: ignore[attr-defined]
    _spy.completed = completed  # type: ignore[attr-defined]
    return _spy


def _escalations(spy) -> list[tuple]:
    return [
        (args, kwargs) for func, args, kwargs in spy.calls
        if getattr(func, '__name__', '') == 'emit_referent_repair_storm_escalation'
    ]


@pytest.mark.asyncio
class TestTheStormGate:
    """INV-4: the alarm fires from the tail of the repair pass — and the
    repairs go right on happening while it does."""

    async def test_the_threshold_constant_is_ten(self):
        """The resolution of PRD Open Question 1, chosen against the measured
        ~0.22% base rate. Pinned so a silent retune is a test failure."""
        assert REFERENT_REPAIR_STREAK_THRESHOLD == 10

    async def test_below_the_threshold_nothing_is_escalated(
        self, graphiti, make_reconciler, to_thread_spy, monkeypatch,
    ):
        reconciler = make_reconciler(
            known_projects={'dark_factory': '/tmp/df-root'}, repair_streak_threshold=3,
        )

        for _ in range(2):
            await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert _escalations(to_thread_spy) == []

    async def test_the_predicate_is_ge_not_eq_so_every_breach_fires(
        self, graphiti, make_reconciler, to_thread_spy, monkeypatch,
    ):
        """Single-firing is the ESCALATOR's dedupe-fold job, not the counter's
        — the merge_liveness division of labour. A counter that fired only on
        the exact boundary would go permanently silent the moment one breach
        was missed."""
        reconciler = make_reconciler(
            known_projects={'dark_factory': '/tmp/df-root'}, repair_streak_threshold=3,
        )

        for _ in range(5):
            await _repairs_of(reconciler, graphiti, misattached_task_edge())

        fired = _escalations(to_thread_spy)
        assert [kwargs['streak'] for _, kwargs in fired] == [3, 4, 5]

    async def test_the_escalator_is_dispatched_off_the_event_loop_and_awaited(
        self, graphiti, make_reconciler, to_thread_spy, monkeypatch,
    ):
        """`EscalationQueue` construction, a directory scan and an fsync'd
        write would otherwise block the loop — inside the per-group identity
        lock, no less. Awaited rather than fire-and-forgotten so it can never
        outlive the write or be dropped by task GC."""
        reconciler = make_reconciler(
            known_projects={'dark_factory': '/tmp/df-root'}, repair_streak_threshold=1,
        )

        await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert len(_escalations(to_thread_spy)) == 1
        assert len(to_thread_spy.completed) == 1, (
            'the hop must have COMPLETED before the pass returned'
        )

    async def test_the_dispatch_carries_the_root_positionally_and_the_payload(
        self, graphiti, make_reconciler, to_thread_spy, monkeypatch,
    ):
        reconciler = make_reconciler(
            known_projects={'dark_factory': '/tmp/df-root'}, repair_streak_threshold=1,
        )

        repair_stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        (args, kwargs), = _escalations(to_thread_spy)
        assert args == ('/tmp/df-root',)
        assert kwargs['project_id'] == 'dark_factory'
        assert kwargs['streak'] == 1
        assert kwargs['threshold'] == 1
        assert kwargs['repairs'] == 1
        assert kwargs['records'] == [r.to_dict() for r in repair_stats.repairs], (
            'INV-2: the alarm ships the structured evidence, not a count'
        )

    async def test_repairs_continue_while_the_alarm_fires(
        self, graphiti, make_reconciler, to_thread_spy, monkeypatch,
    ):
        """The escalation is the ALARM, NOT A HALT."""
        reconciler = make_reconciler(
            known_projects={'dark_factory': '/tmp/df-root'}, repair_streak_threshold=1,
        )

        repair_stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.reassign_edge.assert_awaited_once()
        assert repair_stats.repaired == 1
        assert [r.outcome for r in repair_stats.repairs] == ['repaired']

    async def test_an_escalator_failure_is_caught_logged_and_never_propagates(
        self, graphiti, make_reconciler, monkeypatch, caplog,
    ):
        """Belt to the escalator's own never-raise braces: a raise here would
        fail an already-committed episode's reconcile chain because the
        COMPLAINT about the write failed."""
        reconciler = make_reconciler(
            known_projects={'dark_factory': '/tmp/df-root'}, repair_streak_threshold=1,
        )

        async def _boom(*_a, **_kw):
            raise OSError('queue exploded')

        monkeypatch.setattr(asyncio, 'to_thread', _boom)

        with caplog.at_level(logging.WARNING):
            repair_stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert repair_stats.repaired == 1
        assert [r.outcome for r in repair_stats.repairs] == ['repaired']
        assert caplog.records

    @pytest.mark.parametrize(
        'exc_type', [asyncio.CancelledError, KeyboardInterrupt, SystemExit],
    )
    async def test_the_gate_guard_never_swallows_cancellation(
        self, graphiti, make_reconciler, monkeypatch, exc_type,
    ):
        reconciler = make_reconciler(
            known_projects={'dark_factory': '/tmp/df-root'}, repair_streak_threshold=1,
        )

        async def _interrupted(*_a, **_kw):
            raise exc_type('interrupted')

        monkeypatch.setattr(asyncio, 'to_thread', _interrupted)

        with pytest.raises(exc_type):
            await _repairs_of(reconciler, graphiti, misattached_task_edge())

    async def test_a_reset_restarts_the_streak_so_the_next_alarm_needs_a_fresh_one(
        self, graphiti, make_reconciler, to_thread_spy, monkeypatch,
    ):
        reconciler = make_reconciler(
            known_projects={'dark_factory': '/tmp/df-root'}, repair_streak_threshold=3,
        )

        for _ in range(3):
            await _repairs_of(reconciler, graphiti, misattached_task_edge())
        assert len(_escalations(to_thread_spy)) == 1

        # A pass that LOOKED and found nothing — the positive health signal.
        await _repairs_of(reconciler, graphiti, correctly_attached_edge())
        assert 'dark_factory' not in _streaks(reconciler)

        for _ in range(2):
            await _repairs_of(reconciler, graphiti, misattached_task_edge())
        assert _streaks(reconciler)['dark_factory'] == 2
        assert len(_escalations(to_thread_spy)) == 1, (
            'the streak restarted at 1, so the next alarm needs a full fresh '
            'run to the threshold'
        )

    async def test_a_backend_blip_mid_storm_neither_pages_nor_disarms_the_alarm(
        self, graphiti, make_reconciler, to_thread_spy, monkeypatch,
    ):
        reconciler = make_reconciler(
            known_projects={'dark_factory': '/tmp/df-root'}, repair_streak_threshold=3,
        )

        await _run_repairing_passes(reconciler, graphiti, 2)
        assert _streaks(reconciler)['dark_factory'] == 2
        assert _escalations(to_thread_spy) == []

        graphiti.get_nodes_by_exact_name = AsyncMock(side_effect=RuntimeError('falkor down'))
        await _repairs_of(reconciler, graphiti, misattached_task_edge())
        assert _streaks(reconciler)['dark_factory'] == 2
        assert _escalations(to_thread_spy) == []

        graphiti.get_nodes_by_exact_name = AsyncMock(side_effect=_every_task_node_exists)
        await _run_repairing_passes(reconciler, graphiti, 1)
        assert _streaks(reconciler)['dark_factory'] == 3
        fired = _escalations(to_thread_spy)
        assert len(fired) == 1
        assert fired[0][1]['streak'] == 3

    async def test_a_checked_nothing_pass_never_re_pages_an_already_breached_streak(
        self, graphiti, make_reconciler, to_thread_spy, monkeypatch,
    ):
        """THE UNCHANGED ARM, which is not the reset arm.

        The gate thresholds the value `_record_referent_repair_pass` RETURNED
        for this pass, never a re-read of `_referent_repair_streaks`.  That
        distinction is the whole reason the recorder returns `int | None`, and
        only this case can tell the two formulations apart: an episode that
        checked nothing performs no repair and leaves a breached streak exactly
        where it was, so it has produced no evidence and must not re-page the
        alarm.  A gate rewritten as `if self._referent_repair_streaks.count(
        group_id) >= self._repair_streak_threshold:` would fire on every
        such no-op episode — and, without this test, would pass the whole
        suite: the reset arm above exercises `endpoints_checked > 0`, which
        zeroes the streak and therefore cannot distinguish them.
        """
        reconciler = make_reconciler(
            known_projects={'dark_factory': '/tmp/df-root'}, repair_streak_threshold=3,
        )
        await _run_repairing_passes(reconciler, graphiti, 5)
        assert len(_escalations(to_thread_spy)) == 3

        # Looked at nothing: no referents declared, no edges, no findings.
        await _repairs_of(reconciler, graphiti)

        assert len(_escalations(to_thread_spy)) == 3
        assert _streaks(reconciler)['dark_factory'] == 5, (
            'a pass that checked nothing is no evidence of health either — it '
            'leaves the streak alone rather than resetting it'
        )


@pytest.mark.asyncio
class TestTheStormGateProjectRoot:
    """Where the alarm is FILED, and the fallback that must not exist."""

    async def test_the_root_is_resolved_from_known_projects(
        self, graphiti, make_reconciler, to_thread_spy, monkeypatch,
    ):
        """graphiti `group_id == project_id` (models/scope.py), so the map
        the reconciler is constructed with is the correct resolution."""
        reconciler = make_reconciler(
            known_projects={
            'dark_factory': '/tmp/df-root', 'reify': '/tmp/reify-root',
        }, repair_streak_threshold=1,
        )

        await _repairs_of(reconciler, graphiti, misattached_task_edge(), group_id='reify')

        (args, _kwargs), = _escalations(to_thread_spy)
        assert args == ('/tmp/reify-root',)

    async def test_an_unknown_group_escalates_nothing_and_warns_structurally(
        self, graphiti, make_reconciler, to_thread_spy, monkeypatch, caplog,
    ):
        reconciler = make_reconciler(
            known_projects={'reify': '/tmp/reify-root'}, repair_streak_threshold=1,
        )

        with caplog.at_level(logging.WARNING):
            repair_stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert _escalations(to_thread_spy) == []
        message = '\n'.join(record.getMessage() for record in caplog.records)
        assert 'dark_factory' in message
        assert '1' in message
        # ...and the repairs still happened. An unfileable alarm is a lost
        # heads-up, never a lost repair.
        assert repair_stats.repaired == 1

    async def test_no_known_root_files_nothing(
        self, graphiti, make_reconciler, to_thread_spy,
    ):
        """The reconciler holds no config, so the registry is its only root:
        with none, no alarm is filed anywhere, and no root is guessed (the
        server's taskmaster project_root defaults to the server CWD, where no
        operator is watching)."""
        reconciler = make_reconciler(known_projects={}, repair_streak_threshold=1)

        await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert _escalations(to_thread_spy) == [], (
            'no root is a REFUSAL to file, never a guess at one'
        )


@pytest.mark.asyncio
class TestEndToEndThroughTheWritePath:
    """The PRD's user-observable signal, driven through `_execute_graphiti_write`.

    A write about Task 3127 whose edge landed on the `Task 3129` node: after
    the episode commits, the edge hangs off `Task 3127` and the `Task 3129`
    node's summary no longer carries the sentence. Every earlier test in this
    file drives `run()` directly; this one is the only
    proof that the chain actually reaches it, under the lock, on a real payload.
    """

    @pytest.fixture
    def service(self, mock_config, build_memory_service, graphiti):
        return build_memory_service(mock_config, graphiti=graphiti)

    @staticmethod
    def _payload() -> dict:
        return {
            'content': 'Task 3127 landed the referent repair path.',
            'group_id': 'dark_factory',
            'name': 'episode-1',
            'source': 'text',
            'referents': {
                'source': 'declared',
                'refs': [{'kind': 'task', 'project_id': '', 'number': '3127'}],
            },
        }

    @staticmethod
    def _result():
        from _fm_helpers import MockAddEpisodeResult, MockEdge, MockNode

        result = MockAddEpisodeResult(
            edges=[MockEdge(
                fact='the referent repair path landed on main',
                uuid='e1',
                source_node_uuid='n-3129',
                target_node_uuid='n-worker',
            )],
            nodes=[
                MockNode(name='Task 3129', uuid='n-3129'),
                MockNode(name='merge worker', uuid='n-worker'),
            ],
        )
        result.entity_edges = []
        return result

    async def test_the_whole_path_repairs_the_conflated_endpoint(self, graphiti, service):
        graphiti.add_episode = AsyncMock(return_value=self._result())
        graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])
        graphiti.ensure_entity_node = AsyncMock(return_value='n-3127')
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned(
            refreshed_nodes=[],
        ))
        graphiti.get_valid_edges_for_node = AsyncMock(return_value=[
            {'uuid': 'e-other'},
        ])

        await service._execute_graphiti_write(queued('add_episode', self._payload()))

        graphiti.ensure_entity_node.assert_awaited_once_with(
            'Task 3127', group_id='dark_factory', merge_duplicates=False,
        )
        graphiti.reassign_edge.assert_awaited_once_with(
            'e1', 'n-3127', which_end='source', group_id='dark_factory',
        )
        refreshed = {
            call.args[0]
            for call in graphiti.refresh_entity_summary.await_args_list
        }
        assert 'n-3129' in refreshed, (
            "the PRD's observable signal: the Task 3129 summary is regenerated "
            'so it no longer carries the sentence'
        )

    async def test_the_repair_is_structurally_recorded_on_the_aggregate(
        self, graphiti, service, monkeypatch,
    ):
        """INV-2 all the way out to the caller, not just inside the pass."""
        recorded: list[ReconcileStats] = []
        real_run = service.identity.run

        async def _capture(*args, **kwargs):
            stats = await real_run(*args, **kwargs)
            recorded.append(stats)
            return stats

        monkeypatch.setattr(service.identity, 'run', _capture)
        graphiti.add_episode = AsyncMock(return_value=self._result())
        graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])
        graphiti.ensure_entity_node = AsyncMock(return_value='n-3127')
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned())
        graphiti.get_valid_edges_for_node = AsyncMock(
            return_value=[{'uuid': 'e-other'}],
        )

        await service._execute_graphiti_write(queued('add_episode', self._payload()))

        stats, = recorded
        assert isinstance(stats.repair_stats, ReferentRepairStats)
        assert stats.repair_stats.repaired == 1
        record, = stats.repair_stats.repairs
        assert record.outcome == 'repaired'
        assert record.edge_uuid == 'e1'
        assert record.which_end == 'source'
        assert record.old_endpoint_uuid == 'n-3129'
        assert record.new_endpoint_uuid == 'n-3127'
        assert record.intended_referent == 'Task 3127'

    async def test_the_identity_lock_is_held_while_ensure_entity_node_runs(
        self, graphiti, service,
    ):
        """ALPHA'S LOCK CONTRACT, checked rather than assumed.

        `ensure_entity_node`'s docstring states that callers MUST hold
        `identity_lock(group_id)` — it performs no locking of its own, and
        a concurrent same-group writer between its resolve and its mint
        produces exactly the duplicate-name pair the identity gate exists to
        prevent. eta satisfies that by PLACEMENT, which is precisely the kind
        of guarantee that decays silently under refactoring unless a test
        observes it from INSIDE the call.
        """
        held: list[bool] = []

        async def _observe_lock(_name, *, group_id, **_kw):
            held.append(graphiti.identity_lock_held(group_id))
            return 'n-3127'

        graphiti.add_episode = AsyncMock(return_value=self._result())
        graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])
        graphiti.ensure_entity_node = AsyncMock(side_effect=_observe_lock)
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned())
        graphiti.get_valid_edges_for_node = AsyncMock(
            return_value=[{'uuid': 'e-other'}],
        )

        await service._execute_graphiti_write(queued('add_episode', self._payload()))

        assert held == [True], (
            'ensure_entity_node ran OUTSIDE the per-group identity lock — '
            "alpha's contract is violated by placement"
        )


# ---------------------------------------------------------------------------
# task 4985 step-3/4: a no-merge refusal lands as 'unrepairable', never 'failed'
# ---------------------------------------------------------------------------

class TestTheDuplicateNameRefusal:
    """Guard (c) at the repair pass: a >=2-match target is REFUSED, not merged.

    The repair pass passes `merge_duplicates=False`, so the backend raises
    AmbiguousEntityError rather than collapsing a duplicate-name group into a
    survivor.  A collapse is irreversible and is only ever a deliberate act,
    never a side effect of a repair (Ratified Decision 1).

    The disposition is a THIRD position beside 'failed' and the NEVER-GUESS
    'unrepairable': we did not refuse to guess — a target WAS determined — and
    the backend did not fail.  It REFUSED an irreversible collapse this path is
    not licensed to trigger.  Booking that as 'failed' would put a refusal in
    the same bucket as a FalkorDB outage and feed leaf iota's rate a fault that
    never happened.
    """

    @staticmethod
    def _ambiguous() -> AmbiguousEntityError:
        return AmbiguousEntityError(
            "Multiple entities found with name 'Task 3127': ['u-a', 'u-b']",
            name='Task 3127', group_id='dark_factory', uuids=('u-a', 'u-b'),
        )

    @pytest.mark.asyncio
    async def test_the_repair_pass_forbids_the_collapse_at_the_call(self, graphiti, reconciler):
        """(1) The refusal is WIRED, not merely available: merge_duplicates=False
        is on the awaited call."""
        await _repairs_of(reconciler, graphiti, misattached_task_edge())
        _, kwargs = graphiti.ensure_entity_node.await_args
        assert kwargs['merge_duplicates'] is False

    @pytest.mark.asyncio
    async def test_a_refusal_is_recorded_as_unrepairable_naming_the_group(self, graphiti, reconciler):
        """(2) The record names the duplicate-name group — both uuids and the
        name — so an operator can adjudicate it by hand without the log."""
        graphiti.ensure_entity_node = AsyncMock(side_effect=self._ambiguous())

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert len(stats.repairs) == 1
        record = stats.repairs[0]
        assert record.outcome == 'unrepairable'
        assert record.intended_referent == 'Task 3127'
        assert 'Task 3127' in record.reason
        assert 'u-a' in record.reason and 'u-b' in record.reason

    @pytest.mark.asyncio
    async def test_a_refusal_writes_absolutely_nothing(self, graphiti, reconciler):
        """(2) No edge moved, nothing merged, no summary touched."""
        graphiti.ensure_entity_node = AsyncMock(side_effect=self._ambiguous())

        await _repairs_of(reconciler, graphiti, misattached_task_edge())

        graphiti.reassign_edge.assert_not_awaited()
        graphiti.merge_entities.assert_not_awaited()
        graphiti.refresh_entity_summary.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_it_counts_as_flagged_unrepairable_not_failed(self, graphiti, reconciler):
        """(3) The disposition must read as "we refused", so a FalkorDB outage
        and a duplicate-name group stay distinguishable in leaf iota's rate."""
        graphiti.ensure_entity_node = AsyncMock(side_effect=self._ambiguous())

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.flagged_unrepairable == 1
        assert stats.failed == 0
        assert stats.repaired == 0

    @pytest.mark.asyncio
    async def test_the_refusal_contains_to_that_finding(self, graphiti, reconciler):
        """(4) Per-finding containment, not a batch abort: a sibling finding on
        a DIFFERENT edge still repairs."""
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=[self._ambiguous(), 'n-3127'],
        )
        graphiti.reassign_edge = AsyncMock(return_value=_reassigned(uuid='e2'))

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge('e1'), misattached_task_edge('e2'))

        assert stats.repaired == 1
        assert stats.flagged_unrepairable == 1
        graphiti.reassign_edge.assert_awaited_once_with(
            'e2', 'n-3127', which_end='source', group_id='dark_factory',
        )

    @pytest.mark.asyncio
    async def test_any_other_exception_still_records_failed(self, graphiti, reconciler):
        """(5) The new arm narrowed NOTHING: a backend fault is still 'failed'."""
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        stats = await _repairs_of(reconciler, graphiti, misattached_task_edge())

        assert stats.repairs[0].outcome == 'failed'
        assert 'falkor down' in stats.repairs[0].reason
        assert stats.failed == 1
        assert stats.flagged_unrepairable == 0


# ---------------------------------------------------------------------------
# task 4985 step-7/8: _implausible_target_reason — the pure plausibility rule
# ---------------------------------------------------------------------------

_LIVE_REGISTRY = {'dark_factory': '/tmp/df-root', 'reify': '/tmp/reify-root'}


class TestImplausibleTargetReason:
    """The pure rule deciding whether a nominated repair target is plausible.

    `_candidate_pool`'s whole-set fallback nominates a target from the DECLARED
    set with no test of its plausibility, so a junk derived referent surviving
    the pool's three vetoes becomes a phantom node with a real edge repointed
    onto it.  Executed live: referents={redis:6379}, cited={}, endpoint=Task
    1251 yields candidates=('redis:6379',) and resolvable=True.

    Unit-tested in isolation from the walk that drives it, the same discipline
    `_candidate_pool` / `_candidate_targets` / `_unresolvable_reason` follow and
    the stated reason those three are module-level.

    '' means PLAUSIBLE, so the fail-closed direction is the non-empty string.
    """

    def test_a_registered_qualifier_is_plausible(self):
        """(i) The qualifier names a project the registry knows, so the node
        belongs to a real cross-project reference."""
        assert _implausible_target_reason(
            Referent(number='132', project_id='reify'),
            known_projects=_LIVE_REGISTRY,
            target_node_exists=False,
        ) == ''

    def test_a_bare_own_project_task_is_plausible_whatever_the_registry_says(self):
        """(ii) The dominant live shape. A bare `Task N` referent names this
        project's own task, and no registry lookup can say otherwise."""
        for registry in (_LIVE_REGISTRY, {}):
            assert _implausible_target_reason(
                Referent(number='3127'),
                known_projects=registry,
                target_node_exists=False,
            ) == ''

    def test_an_existing_node_is_its_own_evidence(self):
        """(iii) A node with that exact name already exists in the group, so
        repointing onto it MINTS NOTHING — which is what the guard exists to
        prevent. The qualifier being unregistered does not outrank that."""
        assert _implausible_target_reason(
            Referent(number='6379', project_id='redis'),
            known_projects=_LIVE_REGISTRY,
            target_node_exists=True,
        ) == ''

    def test_an_unregistered_qualifier_with_no_node_is_refused(self):
        """THE LIVE DEFECT. 'redis:6379' names no project the registry knows and
        no node that exists, so a repair would MINT one."""
        reason = _implausible_target_reason(
            Referent(number='6379', project_id='redis'),
            known_projects=_LIVE_REGISTRY,
            target_node_exists=False,
        )
        assert reason
        assert 'redis:6379' in reason

    def test_the_reason_says_both_things_that_make_it_implausible(self):
        """(6) A whole sentence an operator can act on: the qualifier names no
        known project AND no such node exists, so the repair would mint one."""
        reason = _implausible_target_reason(
            Referent(number='6379', project_id='redis'),
            known_projects=_LIVE_REGISTRY,
            target_node_exists=False,
        )
        assert 'redis' in reason
        assert 'mint' in reason.lower()
        # Carried VERBATIM onto the record, like _unresolvable_reason's output:
        # no leading/trailing formatting of its own beyond the target name.
        assert reason == reason.strip()
        assert not reason.startswith(('-', '*', '['))

    def test_it_is_fail_closed_on_an_unpopulated_registry(self):
        """(5) A qualified referent is refused even when it names a project that
        WOULD be in a fully-populated registry. MemoryService is constructed
        before build_known_projects_map runs, so `{}` is a real window, and
        "permissive until populated" would leave exactly that window open."""
        assert _implausible_target_reason(
            Referent(number='132', project_id='reify'),
            known_projects={},
            target_node_exists=False,
        ) != ''


# ---------------------------------------------------------------------------
# task 4985 step-9/10: guard (b) wired into the repair pass
# ---------------------------------------------------------------------------

class TestTheTargetPlausibilityGuard:
    """The repair pass refuses an implausible target BEFORE any write.

    Applies ONLY on the whole-set-fallback arm (`not finding.target_cited`).
    The discrimination is exact and needs no new state: the pool is
    `cited & referents` whenever that is non-empty, so the fallback was taken
    iff the chosen target is NOT among the fact's citations.

    zeta is UNCHANGED — it still records these findings as `resolvable=True`.
    eta is what refuses, at the one place a mint can actually happen.
    """

    @pytest.fixture
    def reconciler(self, make_reconciler):
        return make_reconciler(
            known_projects={'dark_factory': '/tmp/df-root', 'reify': '/tmp/reify-root'},
        )

    @pytest.mark.asyncio
    async def test_route_1_a_junk_fallback_target_mints_nothing(self, graphiti, reconciler):
        """(1) THE HEADLINE. Nothing is minted, nothing is moved, no summary is
        touched, and the refusal is recorded naming the target."""
        stats = await _repairs_of(reconciler, graphiti, junk_fallback_edge())

        assert len(stats.repairs) == 1
        record = stats.repairs[0]
        assert record.outcome == 'unrepairable'
        assert 'redis:6379' in record.reason
        graphiti.ensure_entity_node.assert_not_awaited()
        graphiti.reassign_edge.assert_not_awaited()
        graphiti.refresh_entity_summary.assert_not_awaited()
        assert stats.nodes_minted == 0
        assert stats.flagged_unrepairable == 1
        assert stats.repaired == 0

    @pytest.mark.asyncio
    async def test_route_2_the_intersection_arm_still_repairs(self, graphiti, reconciler):
        """(2) A fact that NAMES the target is materially stronger evidence than
        the whole declared set, and that arm is out of scope by ratified
        decision. It must repair exactly as it does today."""
        stats = await _repairs_of(
            reconciler, graphiti, misattached_task_edge(fact='Task 3127 was verified'),
        )

        graphiti.ensure_entity_node.assert_awaited_once()
        graphiti.reassign_edge.assert_awaited_once()
        assert stats.repairs[0].outcome == 'repaired'
        assert stats.repairs[0].moved is True

    @pytest.mark.asyncio
    async def test_fallback_plus_a_registered_qualifier_still_repairs(self, graphiti, reconciler):
        """(3) Condition (i): the fallback arm is not closed wholesale — a
        qualified target whose project IS registered is a real cross-project
        reference."""
        stats = await _repairs_of(
            reconciler, graphiti,
            junk_fallback_edge(declared=Referent(number='132', project_id='reify')),
        )

        graphiti.ensure_entity_node.assert_awaited_once()
        assert stats.repairs[0].outcome == 'repaired'

    @pytest.mark.asyncio
    async def test_fallback_plus_a_bare_own_project_target_still_repairs(self, graphiti, reconciler):
        """(4) Condition (ii). THE DOMINANT LIVE SHAPE — this is what the
        referent-fidelity PRD exists to repair, and it must not regress."""
        stats = await _repairs_of(
            reconciler, graphiti, junk_fallback_edge(declared=Referent(number='3127')),
        )

        graphiti.ensure_entity_node.assert_awaited_once()
        assert stats.repairs[0].outcome == 'repaired'

    @pytest.mark.asyncio
    async def test_fallback_onto_an_existing_node_still_repairs(self, graphiti, reconciler):
        """(5) Condition (iii): zeta found exactly one node already carrying
        that name, so repointing onto it mints nothing."""
        graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[{'uuid': 'n-redis'}])

        stats = await _repairs_of(reconciler, graphiti, junk_fallback_edge())

        graphiti.ensure_entity_node.assert_awaited_once()
        assert stats.repairs[0].outcome == 'repaired'
        assert stats.repairs[0].minted is False

    @pytest.mark.asyncio
    async def test_the_guard_runs_ahead_of_the_write_guard(self, graphiti, reconciler):
        """(6) A junk target produces no 'failed' record even when the write
        would have raised — because the write is never reached."""
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        stats = await _repairs_of(reconciler, graphiti, junk_fallback_edge())

        assert stats.repairs[0].outcome == 'unrepairable'
        assert 'redis:6379' in stats.repairs[0].reason
        assert 'falkor down' not in stats.repairs[0].reason
        assert stats.failed == 0

    @pytest.mark.asyncio
    async def test_the_never_guess_arm_is_untouched(self, graphiti, reconciler):
        """(7) The new guard ADDED a disposition; it did not re-route the old
        one. An unresolvable finding still carries zeta's own reason verbatim."""
        reconciled = await _reconcile(reconciler, graphiti, unary_fact_on_the_other_end())
        stats = reconciled.repair_stats

        assert stats.repairs[0].outcome == 'unrepairable'
        assert stats.repairs[0].reason == reconciled.referent_stats.findings[0].reason
        assert 'not plausible' not in stats.repairs[0].reason
        assert stats.repairs[0].intended_referent == ''


class TestTheUserObservableSignalEndToEnd:
    """THE TASK'S HEADLINE: one run(), whose verification output reaches the
    repair pass unmodified.

    The pipeline property being pinned is a DIVISION OF LABOUR, not just an
    outcome: verification's detect-and-record contract still records the junk
    row as `resolvable=True`, and the repair pass is what refuses. A change
    that "fixed" the defect by making verification stop recording would pass
    an outcome-only test while silently deleting the detection the declaration
    rate is computed from.
    """

    @pytest.fixture
    def reconciler(self, make_reconciler):
        return make_reconciler(known_projects={'dark_factory': '/tmp/df-root'})

    @staticmethod
    def _paraphrased(endpoint_name='Task 1251', endpoint_uuid='n-1251'):
        """One edge on *endpoint_name*, whose fact cites NO task number.

        The routine extraction outcome, and the exact shape of the live defect:
        `_candidate_pool` has no citations to intersect with, so it falls back
        to the whole declared set and nominates whatever is in it.
        """
        return episode_result(
            edges=[edge('e1', fact='The deploy pipeline was retried.',
                        source=endpoint_uuid, target='n-x')],
            nodes=[MockNode(name=endpoint_name, uuid=endpoint_uuid),
                   MockNode(name='deploy pipeline', uuid='n-x')],
        )

    async def _pipeline(self, reconciler, graphiti, *, referents, source='derived',
                        endpoint_name='Task 1251', endpoint_uuid='n-1251'):
        stats = await run_locked(
            reconciler, graphiti, self._paraphrased(endpoint_name, endpoint_uuid),
            group_id='dark_factory', referents=referents, referent_source=source,
        )
        return stats.referent_stats, stats.repair_stats

    @pytest.mark.asyncio
    async def test_the_headline_row_records_and_mints_nothing(self, graphiti, reconciler):
        """(1) referents={redis:6379}, cited={}, endpoint=Task 1251 — executed
        live, and pre-fix this minted 'redis:6379' and repointed a real edge
        onto it."""
        found, stats = await self._pipeline(
            reconciler, graphiti, referents=(Referent(number='6379', project_id='redis'),),
        )

        # zeta is UNCHANGED: it still detects, and still calls it resolvable.
        assert len(found.findings) == 1
        assert found.findings[0].check == 'set-membership'
        assert found.findings[0].resolvable is True
        assert found.findings[0].intended_referent == Referent(
            number='6379', project_id='redis',
        )

        # eta REFUSES.
        assert len(stats.repairs) == 1
        assert stats.repairs[0].outcome == 'unrepairable'
        assert 'redis:6379' in stats.repairs[0].reason
        assert stats.nodes_minted == 0
        assert stats.repaired == 0
        assert stats.flagged_unrepairable == 1

        # No new node, no edge moved, nothing merged, nothing deleted.
        graphiti.ensure_entity_node.assert_not_awaited()
        graphiti.reassign_edge.assert_not_awaited()
        graphiti.merge_entities.assert_not_awaited()
        graphiti.delete_entity.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_declared_behaves_identically_to_derived(self, graphiti, reconciler):
        """(2a) The whole-set fallback is licensed for BOTH sources, so the
        guard that refuses its output must cover both."""
        _, stats = await self._pipeline(
            reconciler, graphiti, referents=(Referent(number='6379', project_id='redis'),),
            source='declared',
        )

        assert stats.repairs[0].outcome == 'unrepairable'
        assert 'redis:6379' in stats.repairs[0].reason
        assert stats.nodes_minted == 0
        graphiti.ensure_entity_node.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_metadata_still_stops_at_the_pre_existing_veto(self, graphiti, reconciler):
        """(2b) The new guard did not SHADOW an existing one.

        `source='metadata'` never reaches the plausibility rule at all: veto 2
        empties the pool one layer up, so zeta records the finding as
        UNRESOLVABLE and eta's pre-existing NEVER-GUESS arm carries veto 2's own
        words through verbatim. Reading the plausibility reason here would mean
        the new guard had taken over a case that was already handled — the same
        row booked under the wrong cause.
        """
        found, stats = await self._pipeline(
            reconciler, graphiti, referents=(Referent(number='6379', project_id='redis'),),
            source='metadata',
        )

        assert found.findings[0].resolvable is False
        assert stats.repairs[0].outcome == 'unrepairable'
        assert "metadata['task_id']" in stats.repairs[0].reason
        assert 'not plausible' not in stats.repairs[0].reason
        assert stats.repairs[0].intended_referent == ''
        assert stats.nodes_minted == 0

    @pytest.mark.asyncio
    async def test_the_control_route_still_repairs_end_to_end(self, graphiti, reconciler):
        """(3) THE CONTROL. The guards refuse the junk route without closing the
        legitimate one — a bare own-project Task-N target is plausible on the
        fallback arm (condition ii), which is the dominant live shape."""
        _, stats = await self._pipeline(
            reconciler, graphiti, referents=(Referent(number='3127'),),
            endpoint_name='Task 3129', endpoint_uuid='n-3129',
        )

        assert stats.repaired == 1
        assert stats.repairs[0].outcome == 'repaired'
        graphiti.ensure_entity_node.assert_awaited_once_with(
            'Task 3127', group_id='dark_factory', merge_duplicates=False,
        )
        graphiti.reassign_edge.assert_awaited_once()
        graphiti.merge_entities.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_degraded_zeta_lookup_defers_the_repair_end_to_end(self, graphiti, reconciler):
        """The control route with zeta's target lookup failing. zeta still
        records the finding and flags the lookup degraded; eta branches on
        that flag as zeta actually populates it, and writes nothing."""
        graphiti.get_nodes_by_exact_name = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        found, stats = await self._pipeline(
            reconciler, graphiti, referents=(Referent(number='3127'),),
            endpoint_name='Task 3129', endpoint_uuid='n-3129',
        )

        assert found.findings[0].uuid_lookup_degraded is True
        assert found.findings[0].resolvable is True
        assert stats.repairs[0].outcome == 'failed'
        assert stats.nodes_minted == 0
        assert stats.repaired == 0
        graphiti.ensure_entity_node.assert_not_awaited()
        graphiti.reassign_edge.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_duplicate_name_target_refuses_and_merges_nothing(
        self, graphiti, reconciler,
    ):
        """(4) The third pin, end to end: the legitimate route reaches the
        backend, and the backend REFUSES because the target name resolves to two
        nodes. A refusal is not a fault — it must not read as one."""
        graphiti.ensure_entity_node = AsyncMock(
            side_effect=AmbiguousEntityError(
                "2 nodes named 'Task 3127'",
                name='Task 3127', group_id='dark_factory',
                uuids=('u-a', 'u-b'),
            ),
        )

        _, stats = await self._pipeline(
            reconciler, graphiti, referents=(Referent(number='3127'),),
            endpoint_name='Task 3129', endpoint_uuid='n-3129',
        )

        assert stats.repairs[0].outcome == 'unrepairable'
        assert 'Task 3127' in stats.repairs[0].reason
        assert 'u-a' in stats.repairs[0].reason
        assert 'u-b' in stats.repairs[0].reason
        assert stats.failed == 0
        assert stats.repaired == 0
        assert stats.flagged_unrepairable == 1
        graphiti.merge_entities.assert_not_awaited()
        graphiti.reassign_edge.assert_not_awaited()
