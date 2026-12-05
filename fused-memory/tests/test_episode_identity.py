"""EpisodeIdentityReconciler: the nine identity passes behind run() (services/episode_identity.py)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import types
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from _episode_identity_fixtures import (
    awaited_backend_methods,
    build_reconciler,
    quiet_graphiti,
    run_locked,
)
from _fm_helpers import (
    MockAddEpisodeResult,
    MockEdge,
    MockNode,
    identity_lock_held_by_another_task,
)
from _queued_write_fixtures import queued

from fused_memory.services.episode_identity import (
    EpisodeWriteResult,
    IdentityLockNotHeld,
    ReconcileStats,
    ReferentRepair,
    RepairOutcome,
)
from fused_memory.services.write_journal import WriteJournal
from fused_memory.utils.canonical_labels import Referent
from fused_memory.utils.referent_resolution import REFERENT_SOURCES
from fused_memory.utils.referent_verification import REFERENT_CHECKS, REFERENT_FINDING_AXES

GROUP = 'g-identity'

_FAMILY_605 = [
    {'uuid': 'u-lower', 'name': 'task 605', 'created_at': 100,
     'edge_count': 13, 'mentions_count': 2, 'provenance_rank': 15},
    {'uuid': 'u-canon', 'name': 'Task 605', 'created_at': 50,
     'edge_count': 2, 'mentions_count': 1, 'provenance_rank': 3},
    {'uuid': 'u-plural', 'name': 'tasks 605', 'created_at': 150,
     'edge_count': 1, 'mentions_count': 0, 'provenance_rank': 1},
]


def _episode_touching_three_passes() -> MockAddEpisodeResult:
    """A duplicate edge pair, an invalidated dependency edge and a non-canonical task node."""
    return MockAddEpisodeResult(
        edges=[
            MockEdge(fact='Alpha uses Beta', uuid='e-1',
                     source_node_uuid='n-a', target_node_uuid='n-b'),
            MockEdge(fact='alpha  uses beta', uuid='e-2',
                     source_node_uuid='n-a', target_node_uuid='n-b'),
            MockEdge(fact='Task 7 depends on Task 3', uuid='e-dep',
                     source_node_uuid='n-7', target_node_uuid='n-3',
                     invalid_at=datetime(2026, 1, 1, tzinfo=UTC)),
        ],
        nodes=[MockNode(name='task 605', uuid='u-lower')],
    )


def _graphiti_over_family_605():
    graphiti = quiet_graphiti()
    graphiti.bulk_remove_edges = AsyncMock(return_value=1)
    graphiti.find_entity_nodes_by_name_substring = AsyncMock(return_value=list(_FAMILY_605))
    return graphiti


class TestRunFoldsThePasses:
    """PRD boundary row 9: one run() fills every pass's field, and a failing pass is recorded, not raised."""

    @pytest.mark.asyncio
    async def test_each_triggered_pass_fills_its_field(self):
        graphiti = _graphiti_over_family_605()

        stats = await run_locked(
            build_reconciler(graphiti), graphiti, _episode_touching_three_passes(),
            group_id=GROUP,
        )

        assert stats.edges_deduped == 1
        assert stats.dependency_edges_restored == 1
        assert stats.task_names_normalized == 3
        assert stats.errors == []
        graphiti.bulk_remove_edges.assert_awaited_once_with(['e-2'], group_id=GROUP)
        graphiti.update_edge.assert_awaited_once_with(
            'e-dep', group_id=GROUP, clear_invalid_at=True,
        )

    @pytest.mark.asyncio
    async def test_a_failing_pass_is_labelled_and_the_later_passes_still_run(self):
        graphiti = _graphiti_over_family_605()
        graphiti.bulk_remove_edges = AsyncMock(side_effect=RuntimeError('falkor down'))

        stats = await run_locked(
            build_reconciler(graphiti), graphiti, _episode_touching_three_passes(),
            group_id=GROUP,
        )

        assert stats.errors == ['_dedup_episode_edges']
        assert stats.edges_deduped == 0
        assert stats.dependency_edges_restored == 1
        assert stats.task_names_normalized == 3

    @pytest.mark.asyncio
    async def test_cancellation_inside_a_pass_propagates_out_of_run(self):
        graphiti = _graphiti_over_family_605()
        graphiti.bulk_remove_edges = AsyncMock(side_effect=asyncio.CancelledError)

        with pytest.raises(asyncio.CancelledError):
            await run_locked(
                build_reconciler(graphiti), graphiti, _episode_touching_three_passes(),
                group_id=GROUP,
            )


class TestRunRequiresTheIdentityLock:
    """PRD boundary row 10: run() refuses unless the calling task holds the group's identity lock."""

    @staticmethod
    async def _run_unlocked(reconciler):
        return await reconciler.run(
            _episode_touching_three_passes(), group_id=GROUP, referents=(),
            ambiguous=None, content='', referent_source='derived',
        )

    @pytest.mark.asyncio
    async def test_no_lock_held_is_refused_before_any_backend_call(self):
        graphiti = _graphiti_over_family_605()

        with pytest.raises(IdentityLockNotHeld) as refused:
            await self._run_unlocked(build_reconciler(graphiti))

        assert refused.value.group_id == GROUP
        assert GROUP in str(refused.value)
        assert awaited_backend_methods(graphiti) == []

    @pytest.mark.asyncio
    async def test_a_lock_held_by_another_task_is_refused_too(self):
        graphiti = _graphiti_over_family_605()

        async with identity_lock_held_by_another_task(graphiti, GROUP):
            with pytest.raises(IdentityLockNotHeld) as refused:
                await self._run_unlocked(build_reconciler(graphiti))

        assert refused.value.group_id == GROUP
        assert awaited_backend_methods(graphiti) == []


class _RaisingEpisode:
    @property
    def episode(self):
        raise RuntimeError('unreadable episode')


class TestEpisodeWriteResult:
    """The one defensive extraction of graphiti_core's add_episode result."""

    def test_edges_are_preferred_over_entity_edges(self):
        preferred, fallback = MockEdge(fact='a'), MockEdge(fact='b')

        write = EpisodeWriteResult.from_graphiti(
            SimpleNamespace(edges=[preferred], entity_edges=[fallback], nodes=[], episode=None),
        )

        assert write.edges == (preferred,)

    def test_entity_edges_are_the_fallback_when_edges_is_empty(self):
        fallback = MockEdge(fact='b')

        write = EpisodeWriteResult.from_graphiti(
            SimpleNamespace(edges=[], entity_edges=[fallback], nodes=[], episode=None),
        )

        assert write.edges == (fallback,)

    def test_none_gives_an_empty_write(self):
        assert EpisodeWriteResult.from_graphiti(None) == EpisodeWriteResult(
            episode_uuid=None, edges=(), nodes=(),
        )

    def test_edges_and_nodes_are_tuples_and_the_episode_uuid_is_read(self):
        edge, node = MockEdge(fact='a'), MockNode(name='Task 1')

        write = EpisodeWriteResult.from_graphiti(MockAddEpisodeResult(
            edges=[edge], nodes=[node], episode=SimpleNamespace(uuid='ep-1'),
        ))

        assert write == EpisodeWriteResult(episode_uuid='ep-1', edges=(edge,), nodes=(node,))
        assert isinstance(write.edges, tuple)
        assert isinstance(write.nodes, tuple)

    @pytest.mark.parametrize('uuid', [None, '', 42, AsyncMock()])
    def test_a_missing_or_non_str_episode_uuid_is_none(self, uuid):
        write = EpisodeWriteResult.from_graphiti(
            MockAddEpisodeResult(episode=SimpleNamespace(uuid=uuid)),
        )

        assert write.episode_uuid is None

    def test_an_episode_property_that_raises_gives_none(self):
        assert EpisodeWriteResult.from_graphiti(_RaisingEpisode()).episode_uuid is None


class TestRepairOutcome:
    """The closed vocabulary of what the repair pass did about one finding."""

    def test_the_vocabulary_and_its_order(self):
        assert tuple(RepairOutcome) == ('repaired', 'unrepairable', 'degenerate', 'failed')

    def test_an_unregistered_outcome_is_refused_naming_every_member(self):
        with pytest.raises(ValueError, match='partially-repaired') as refused:
            ReferentRepair(
                edge_uuid='e-1', which_end='source',
                outcome='partially-repaired',  # pyright: ignore[reportArgumentType]
                old_endpoint_uuid='n-1', check='set-membership',
            )

        for member in RepairOutcome:
            assert member.value in str(refused.value)

    def test_to_dict_serializes_the_outcome_as_a_plain_str(self):
        record = ReferentRepair(
            edge_uuid='e-1', which_end='source', outcome=RepairOutcome.REPAIRED,
            old_endpoint_uuid='n-1', check='set-membership',
        )

        payload = record.to_dict()

        assert type(payload['outcome']) is str
        assert json.loads(json.dumps(payload))['outcome'] == 'repaired'


class TestIdentityCounts:
    """The reconciler's process-lifetime counters, read as a frozen snapshot."""

    def test_record_referent_source_moves_its_bucket(self):
        reconciler = build_reconciler(quiet_graphiti())
        before = reconciler.counts.referent_sources['none']

        reconciler.record_referent_source('none')

        assert reconciler.counts.referent_sources['none'] == before + 1

    def test_every_bucket_exists_from_construction(self):
        counts = build_reconciler(quiet_graphiti()).counts

        assert dict(counts.referent_sources) == dict.fromkeys(REFERENT_SOURCES, 0)
        assert dict(counts.findings) == dict.fromkeys(
            (*REFERENT_CHECKS, *REFERENT_FINDING_AXES), 0,
        )
        assert dict(counts.repairs) == dict.fromkeys(
            ('repaired', 'flagged_unrepairable', 'failed', 'nodes_minted', 'nodes_deleted'), 0,
        )
        assert dict(counts.repair_streaks) == {}

    def test_the_snapshot_is_read_only(self):
        counts = build_reconciler(quiet_graphiti()).counts

        with pytest.raises(TypeError):
            counts.referent_sources['none'] = 5  # type: ignore[index]
        with pytest.raises(TypeError):
            counts.repairs['repaired'] = 5  # type: ignore[index]
        with pytest.raises(dataclasses.FrozenInstanceError):
            counts.findings = {}  # type: ignore[misc]

    def test_a_later_record_leaves_an_earlier_snapshot_unchanged(self):
        reconciler = build_reconciler(quiet_graphiti())
        earlier = reconciler.counts

        reconciler.record_referent_source('none')

        assert earlier.referent_sources['none'] == 0


def _episode_payload() -> dict:
    return {
        'name': 'episode-identity-wiring',
        'content': 'Alpha uses Beta',
        'source': 'text',
        'group_id': GROUP,
        'source_description': 'notes',
    }


class TestTheWritePathDrivesTheReconciler:
    """MemoryService counts the referent source before add_episode and runs the reconciler under its lock."""

    @pytest.mark.asyncio
    async def test_the_source_is_counted_even_when_add_episode_raises(
        self, mock_config, build_memory_service,
    ):
        service = build_memory_service(mock_config, graphiti=quiet_graphiti())
        service.graphiti.add_episode = AsyncMock(side_effect=RuntimeError('extraction failed'))

        with pytest.raises(RuntimeError, match='extraction failed'):
            await service._execute_graphiti_write(queued('add_episode', _episode_payload()))

        assert sum(service.identity.counts.referent_sources.values()) == 1

    @pytest.mark.asyncio
    async def test_a_successful_write_returns_after_run(
        self, mock_config, build_memory_service, monkeypatch,
    ):
        service = build_memory_service(mock_config, graphiti=quiet_graphiti())
        result = MockAddEpisodeResult(episode=SimpleNamespace(uuid='ep-wired'))
        service.graphiti.add_episode = AsyncMock(return_value=result)
        run = AsyncMock(wraps=service.identity.run)
        monkeypatch.setattr(service.identity, 'run', run)

        returned = await service._execute_graphiti_write(queued('add_episode', _episode_payload()))

        assert returned is result
        run.assert_awaited_once()
        await_args = run.await_args
        assert await_args is not None
        assert await_args.args == (result,)
        assert await_args.kwargs['group_id'] == GROUP
        assert await_args.kwargs['content'] == 'Alpha uses Beta'


def _episode_touching_every_pass() -> MockAddEpisodeResult:
    """One write whose shape triggers each of the nine passes once."""
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    return MockAddEpisodeResult(
        edges=[
            MockEdge(fact='Alpha uses Beta', uuid='e-1',
                     source_node_uuid='n-a', target_node_uuid='n-b'),
            MockEdge(fact='alpha uses beta', uuid='e-2',
                     source_node_uuid='n-a', target_node_uuid='n-b'),
            MockEdge(fact='Task 7 depends on Task 3', uuid='e-dep',
                     source_node_uuid='n-7', target_node_uuid='n-3', invalid_at=stamp),
            MockEdge(fact='Gamma was retired', uuid='e-sib',
                     source_node_uuid='n-g', target_node_uuid='n-h', invalid_at=stamp),
            MockEdge(fact='priority override TTL is 2h', uuid='e-ttl',
                     source_node_uuid='n-ttl', target_node_uuid='n-v'),
            MockEdge(fact='the deploy pipeline was retried', uuid='e-mis',
                     source_node_uuid='n-3129', target_node_uuid='n-x'),
            MockEdge(fact='Task 9 depends on Task 8', uuid='e-dir',
                     source_node_uuid='n-9', target_node_uuid='n-8'),
        ],
        nodes=[MockNode(name='Task 3129', uuid='n-3129'),
               MockNode(name='deploy pipeline', uuid='n-x')],
        episode=SimpleNamespace(uuid='ep-every-pass'),
    )


#: The first backend call each pass makes on _episode_touching_every_pass, in pass order.
_PASS_ORDER = [
    'bulk_remove_edges',                    # edge dedup
    'update_edge',                          # dependency restore, then sibling restore
    'get_valid_edges_for_node',             # stale TTL invalidation
    '_resolve_or_create_entity',            # node dedup
    'find_entity_nodes_by_name_substring',  # task-name normalization
    'get_nodes_by_exact_name',              # referent verification
    'ensure_entity_node',                   # referent repair
    'get_dependency_edges',                 # dependency direction
]


def _every_pass_rig(*, write_journal=None):
    graphiti = quiet_graphiti()
    graphiti.bulk_remove_edges = AsyncMock(return_value=1)
    graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[{'uuid': 'n-3127'}])
    graphiti.ensure_entity_node = AsyncMock(return_value='n-3127')
    graphiti.reassign_edge = AsyncMock(return_value={
        'uuid': 'e-mis', 'which_end': 'source', 'old_endpoint_uuid': 'n-3129',
        'new_endpoint_uuid': 'n-3127', 'moved': True, 'refreshed_nodes': ['n-3129', 'n-3127'],
    })
    taskmaster = MagicMock()
    taskmaster.get_dependency_edges = AsyncMock(return_value={})
    reconciler = build_reconciler(
        graphiti, taskmaster=taskmaster, known_projects={GROUP: '/projects/identity'},
        write_journal=write_journal,
    )
    recorder = MagicMock()
    for name in _PASS_ORDER[:-1]:
        recorder.attach_mock(getattr(graphiti, name), name)
    recorder.attach_mock(taskmaster.get_dependency_edges, 'get_dependency_edges')
    return graphiti, reconciler, recorder


async def _run_every_pass(graphiti, reconciler):
    return await run_locked(
        reconciler, graphiti, _episode_touching_every_pass(), group_id=GROUP,
        referents=(Referent(number='3127'),),
    )


class TestRunOrchestration:
    """run() awaits the nine passes in a fixed order and degrades each one alone."""

    @pytest.mark.asyncio
    async def test_the_passes_run_in_order(self):
        graphiti, reconciler, recorder = _every_pass_rig()

        stats = await _run_every_pass(graphiti, reconciler)

        first_calls = list(dict.fromkeys(name for name, _, _ in recorder.mock_calls))
        assert first_calls == _PASS_ORDER
        assert stats.errors == []
        assert (stats.edges_deduped, stats.dependency_edges_restored,
                stats.sibling_edges_restored) == (1, 1, 1)

    @pytest.mark.asyncio
    async def test_the_repair_consumes_exactly_the_verification_findings(self):
        graphiti, reconciler, _ = _every_pass_rig()

        stats = await _run_every_pass(graphiti, reconciler)

        found = [(f.edge_uuid, f.which_end) for f in stats.referent_stats.findings]
        assert found == [('e-mis', 'source')]
        assert [(r.edge_uuid, r.which_end) for r in stats.repair_stats.repairs] == found
        assert stats.repair_stats.repaired == 1

    @pytest.mark.asyncio
    async def test_no_referents_means_no_verification_and_no_repair_writes(self):
        graphiti, reconciler, _ = _every_pass_rig()

        stats = await run_locked(
            reconciler, graphiti, _episode_touching_every_pass(), group_id=GROUP,
        )

        assert stats.referent_stats.findings == []
        assert stats.repair_stats.repairs == []
        for name in ('get_nodes_by_exact_name', 'ensure_entity_node', 'reassign_edge',
                     'refresh_entity_summary', 'count_foreign_relationships', 'delete_entity'):
            getattr(graphiti, name).assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_failing_verification_yields_empty_stats_and_no_repair(self):
        journal = AsyncMock(spec=WriteJournal)
        journal.log_referent_findings.side_effect = RuntimeError('journal down')
        graphiti, reconciler, recorder = _every_pass_rig(write_journal=journal)

        stats = await _run_every_pass(graphiti, reconciler)

        assert stats.errors == ['_verify_episode_referents']
        assert stats.referent_stats.findings == []
        assert stats.repair_stats.repairs == []
        graphiti.ensure_entity_node.assert_not_awaited()
        assert 'get_dependency_edges' in [name for name, _, _ in recorder.mock_calls]

    @pytest.mark.asyncio
    async def test_a_failing_ttl_query_is_labelled_and_the_later_passes_still_run(self):
        graphiti, reconciler, _ = _every_pass_rig()
        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=RuntimeError('falkor down'))

        stats = await _run_every_pass(graphiti, reconciler)

        assert stats.errors == ['_invalidate_stale_superseded_ttl_edges']
        assert stats.stale_ttl_edges_invalidated == 0
        assert stats.repair_stats.repaired == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize('exc_type', [asyncio.CancelledError, KeyboardInterrupt, SystemExit])
    async def test_the_verification_and_repair_never_swallow_cancellation(self, exc_type):
        graphiti, reconciler, _ = _every_pass_rig()
        graphiti.ensure_entity_node = AsyncMock(side_effect=exc_type)

        with pytest.raises(exc_type):
            await _run_every_pass(graphiti, reconciler)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('exc_type', [KeyboardInterrupt, SystemExit])
    async def test_a_pass_raising_an_interrupt_propagates(self, exc_type):
        graphiti, reconciler, _ = _every_pass_rig()
        graphiti.bulk_remove_edges = AsyncMock(side_effect=exc_type)

        with pytest.raises(exc_type):
            await _run_every_pass(graphiti, reconciler)

    def test_a_fresh_reconcile_stats_is_all_zero(self):
        stats = ReconcileStats()

        assert (stats.edges_deduped, stats.dependency_edges_restored, stats.sibling_edges_restored,
                stats.stale_ttl_edges_invalidated, stats.nodes_resolved,
                stats.task_names_normalized, stats.dependency_direction_flagged) == (0,) * 7
        assert stats.errors == []


@pytest.fixture
def graphiti():
    return quiet_graphiti()


@pytest.fixture
def reconciler(graphiti):
    return build_reconciler(graphiti)


class TestDedupEpisodeEdges:
    """Unit tests for EpisodeIdentityReconciler._dedup_episode_edges.

    step-1: 3 edges sharing same (source_node_uuid, target_node_uuid, fact)
            → 2 duplicates removed via bulk_remove_edges, returns count=2

    step-3: all edges distinct → returns 0, bulk_remove_edges NOT called

    step-5: None result / empty edges list → returns 0, no backend calls

    step-6: normalization (case + whitespace) → 'Auth depends on Redis' and
            '  auth  depends  on  redis  ' treated as duplicates

    step-7: same fact but different source/target pairs → NOT duplicates
    """

    @pytest.mark.asyncio
    async def test_three_duplicate_edges_removes_two(self, graphiti, reconciler):
        """step-1: 3 edges with same (source, target, fact) → 2 removed."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        graphiti.bulk_remove_edges = AsyncMock(return_value=2)

        edges = [
            MockEdge(
                fact='Auth depends on Redis',
                uuid='uuid-1',
                source_node_uuid='src-A',
                target_node_uuid='tgt-B',
            ),
            MockEdge(
                fact='Auth depends on Redis',
                uuid='uuid-2',
                source_node_uuid='src-A',
                target_node_uuid='tgt-B',
            ),
            MockEdge(
                fact='Auth depends on Redis',
                uuid='uuid-3',
                source_node_uuid='src-A',
                target_node_uuid='tgt-B',
            ),
        ]
        result = MockAddEpisodeResult(edges=edges)
        # Clear the entity_edges mirror so we test the 'edges' path directly
        result.entity_edges = []

        removed = (await run_locked(reconciler, graphiti, result, group_id='test')).edges_deduped

        assert removed == 2
        graphiti.bulk_remove_edges.assert_called_once()
        deleted_uuids = graphiti.bulk_remove_edges.call_args[0][0]
        assert sorted(deleted_uuids) == ['uuid-2', 'uuid-3']

    @pytest.mark.asyncio
    async def test_no_duplicates_returns_zero_no_backend_call(self, graphiti, reconciler):
        """step-3: all edges distinct → 0 removed, bulk_remove_edges NOT called."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        graphiti.bulk_remove_edges = AsyncMock(return_value=0)

        edges = [
            MockEdge(
                fact='Auth depends on Redis',
                uuid='uuid-1',
                source_node_uuid='src-A',
                target_node_uuid='tgt-B',
            ),
            MockEdge(
                fact='Redis stores sessions',
                uuid='uuid-2',
                source_node_uuid='src-A',
                target_node_uuid='tgt-B',
            ),
            MockEdge(
                fact='Auth depends on Redis',
                uuid='uuid-3',
                source_node_uuid='src-C',   # different source — different relationship
                target_node_uuid='tgt-B',
            ),
        ]
        result = MockAddEpisodeResult(edges=edges)
        result.entity_edges = []

        removed = (await run_locked(reconciler, graphiti, result, group_id='test')).edges_deduped

        assert removed == 0
        graphiti.bulk_remove_edges.assert_not_called()

    @pytest.mark.asyncio
    async def test_none_result_returns_zero(self, graphiti, reconciler):
        """step-5a: None result → 0, no backend calls."""
        from unittest.mock import AsyncMock

        graphiti.bulk_remove_edges = AsyncMock(return_value=0)

        removed = (await run_locked(reconciler, graphiti, None, group_id='test')).edges_deduped

        assert removed == 0
        graphiti.bulk_remove_edges.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_edges_list_returns_zero(self, graphiti, reconciler):
        """step-5b: result with empty edges list → 0, no backend calls."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult

        graphiti.bulk_remove_edges = AsyncMock(return_value=0)

        result = MockAddEpisodeResult(edges=[])
        result.entity_edges = []

        removed = (await run_locked(reconciler, graphiti, result, group_id='test')).edges_deduped

        assert removed == 0
        graphiti.bulk_remove_edges.assert_not_called()

    @pytest.mark.asyncio
    async def test_normalization_treats_case_whitespace_variants_as_duplicate(self, graphiti, reconciler):
        """step-6: case + whitespace normalization catches near-duplicate facts."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        graphiti.bulk_remove_edges = AsyncMock(return_value=1)

        edges = [
            MockEdge(
                fact='Auth depends on Redis',
                uuid='uuid-1',
                source_node_uuid='src-A',
                target_node_uuid='tgt-B',
            ),
            MockEdge(
                fact='  auth  depends  on  redis  ',
                uuid='uuid-2',
                source_node_uuid='src-A',
                target_node_uuid='tgt-B',
            ),
        ]
        result = MockAddEpisodeResult(edges=edges)
        result.entity_edges = []

        removed = (await run_locked(reconciler, graphiti, result, group_id='test')).edges_deduped

        assert removed == 1
        graphiti.bulk_remove_edges.assert_called_once()
        deleted_uuids = graphiti.bulk_remove_edges.call_args[0][0]
        assert deleted_uuids == ['uuid-2']

    @pytest.mark.asyncio
    async def test_same_fact_different_node_pairs_not_duplicates(self, graphiti, reconciler):
        """step-7: same fact text but different source/target pairs → distinct edges."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        graphiti.bulk_remove_edges = AsyncMock(return_value=0)

        edges = [
            MockEdge(
                fact='depends on Redis',
                uuid='uuid-1',
                source_node_uuid='src-A',
                target_node_uuid='tgt-B',
            ),
            MockEdge(
                fact='depends on Redis',
                uuid='uuid-2',
                source_node_uuid='src-C',   # different source
                target_node_uuid='tgt-B',
            ),
            MockEdge(
                fact='depends on Redis',
                uuid='uuid-3',
                source_node_uuid='src-A',
                target_node_uuid='tgt-D',   # different target
            ),
        ]
        result = MockAddEpisodeResult(edges=edges)
        result.entity_edges = []

        removed = (await run_locked(reconciler, graphiti, result, group_id='test')).edges_deduped

        assert removed == 0
        graphiti.bulk_remove_edges.assert_not_called()


class TestDedupEpisodeNodes:
    """Unit tests for EpisodeIdentityReconciler._dedup_episode_nodes — the post-write
    node-identity sweep that routes each distinct touched entity name
    through α's (task 2198) write-time-identity chokepoint
    ``_resolve_or_create_entity``, instead of driving
    find_duplicate_entity_nodes/merge_entities directly (task 2202 / W6-β,
    step-1/2).

    core behavior — awaits _resolve_or_create_entity once per distinct
    touched name, de-dupes repeated names to a single call, no-ops on
    None/empty result, skips nodes with empty/missing name, counts only
    names that resolved to a non-None uuid.

    best-effort resilience — a _resolve_or_create_entity failure for one
    name does not propagate and does not stop subsequent names from being
    processed.

    B2 — a stateful fake demonstrates cross-episode convergence: two
    episodes that each mint a node named 'Foo' collapse to one survivor
    once _dedup_episode_nodes runs for each, and a further sweep on the
    already-converged state is idempotent.
    """

    @pytest.mark.asyncio
    async def test_resolves_each_distinct_name_once(self, graphiti, reconciler):
        """Repeated node names collapse to ONE _resolve_or_create_entity
        call per distinct name; each call resolving to a non-None uuid
        counts, so the total equals the number of distinct names."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        graphiti._resolve_or_create_entity = AsyncMock(
            side_effect=['uuid-a', 'uuid-b'],
        )

        result = MockAddEpisodeResult(nodes=[
            MockNode(name='ServiceA'),
            MockNode(name='ServiceA'),
            MockNode(name='ServiceB'),
        ])

        resolved = (await run_locked(reconciler, graphiti, result, group_id='test')).nodes_resolved

        assert resolved == 2
        assert graphiti._resolve_or_create_entity.await_count == 2
        calls = graphiti._resolve_or_create_entity.call_args_list
        assert calls[0][0] == ('ServiceA',)
        assert calls[0][1] == {'group_id': 'test'}
        assert calls[1][0] == ('ServiceB',)
        assert calls[1][1] == {'group_id': 'test'}

    @pytest.mark.asyncio
    async def test_none_result_returns_zero(self, graphiti, reconciler):
        """None result -> 0, no backend calls."""
        graphiti._resolve_or_create_entity = AsyncMock(return_value=None)

        resolved = (await run_locked(reconciler, graphiti, None, group_id='test')).nodes_resolved

        assert resolved == 0
        graphiti._resolve_or_create_entity.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_empty_nodes_returns_zero(self, graphiti, reconciler):
        """Empty result.nodes -> 0, no backend calls."""
        from _fm_helpers import MockAddEpisodeResult

        graphiti._resolve_or_create_entity = AsyncMock(return_value=None)

        result = MockAddEpisodeResult(nodes=[])
        resolved = (await run_locked(reconciler, graphiti, result, group_id='test')).nodes_resolved

        assert resolved == 0
        graphiti._resolve_or_create_entity.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skips_nodes_with_empty_or_missing_name(self, graphiti, reconciler):
        """Nodes with falsy or entirely absent 'name' are excluded from lookup."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        graphiti._resolve_or_create_entity = AsyncMock(return_value=None)

        result = MockAddEpisodeResult(nodes=[
            MockNode(name=''),
            MockNode(name=None),  # type: ignore[arg-type]  # deliberately invalid: exercises falsy-name skip
            types.SimpleNamespace(),  # type: ignore[arg-type]  # no .name attribute at all
        ])
        resolved = (await run_locked(reconciler, graphiti, result, group_id='test')).nodes_resolved

        assert resolved == 0
        graphiti._resolve_or_create_entity.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_none_resolve_result_not_counted(self, graphiti, reconciler):
        """A name that resolves to None (0 exact-name matches — a
        documented no-op per α's contract) is not counted as resolved."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        graphiti._resolve_or_create_entity = AsyncMock(return_value=None)

        result = MockAddEpisodeResult(nodes=[MockNode(name='Ghost')])
        resolved = (await run_locked(reconciler, graphiti, result, group_id='test')).nodes_resolved

        assert resolved == 0
        graphiti._resolve_or_create_entity.assert_awaited_once_with(
            'Ghost', group_id='test',
        )

    # best-effort resilience

    @pytest.mark.asyncio
    async def test_resolve_failure_is_swallowed_and_next_name_still_attempted(
        self, graphiti, reconciler, caplog,
    ):
        """A _resolve_or_create_entity failure for one name is swallowed;
        the next name is still attempted; only successful resolves count."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        async def fake_resolve(name, *, group_id):
            if name == 'ServiceA':
                raise RuntimeError('transient write timeout')
            return 'uuid-b'

        graphiti._resolve_or_create_entity = AsyncMock(side_effect=fake_resolve)

        result = MockAddEpisodeResult(nodes=[
            MockNode(name='ServiceA'),
            MockNode(name='ServiceB'),
        ])

        with caplog.at_level(logging.ERROR, logger='fused_memory.services.episode_identity'):
            resolved = (await run_locked(reconciler, graphiti, result, group_id='test')).nodes_resolved

        assert resolved == 1, 'Only ServiceB should count as resolved'
        assert graphiti._resolve_or_create_entity.await_count == 2, (
            'ServiceB must still be attempted after ServiceA raises'
        )
        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert error_records, 'Expected an exception/error log for the failed resolve'

    @pytest.mark.asyncio
    async def test_b2_cross_episode_duplicate_name_collapses_to_one_node(self, graphiti, reconciler):
        """B2: two episodes that each mint a node named 'Foo' converge to a
        single survivor once _dedup_episode_nodes runs for each; a further
        sweep on the already-converged state changes nothing (idempotent)."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        # Tiny in-memory name -> [uuid, ...] store simulating α's exact-name
        # collapse: resolving always returns uuids[0] (the survivor) and,
        # when more than one uuid is registered, collapses the list down to
        # just the survivor — mirroring graphiti_client.py's survivor-first
        # merge outcome without re-implementing it here.
        store: dict[str, list[str]] = {}
        next_uuid = [0]

        def mint(name: str) -> None:
            next_uuid[0] += 1
            store.setdefault(name, []).append(f'n{next_uuid[0]}')

        async def fake_resolve(name, *, group_id):
            uuids = store.get(name, [])
            if not uuids:
                return None
            survivor = uuids[0]
            store[name] = [survivor]
            return survivor

        graphiti._resolve_or_create_entity = AsyncMock(side_effect=fake_resolve)
        # find_duplicate_entity_nodes/merge_entities must NOT be driven by
        # the new _dedup_episode_nodes; left as harmless no-op mocks so a
        # regression to the old code path fails loudly via the store
        # assertions below rather than an unrelated crash.
        graphiti.find_duplicate_entity_nodes = AsyncMock(return_value=[])
        graphiti.merge_entities = AsyncMock(return_value={})

        # Episode A mints the first 'Foo' node, then the sweep runs.
        mint('Foo')
        resolved_a = (await run_locked(reconciler, graphiti, MockAddEpisodeResult(nodes=[MockNode(name='Foo')]), group_id='test')).nodes_resolved
        assert resolved_a == 1
        survivor = store['Foo'][0]
        assert store['Foo'] == [survivor]

        # Episode B mints a SECOND 'Foo' node (graphiti_core's hybrid-search
        # miss) — two nodes now share the name, until B's sweep collapses them.
        mint('Foo')
        assert len(store['Foo']) == 2, 'both nodes must exist before the sweep collapses them'

        resolved_b = (await run_locked(reconciler, graphiti, MockAddEpisodeResult(nodes=[MockNode(name='Foo')]), group_id='test')).nodes_resolved

        assert store['Foo'] == [survivor], 'duplicate Foo nodes must collapse to the one survivor'
        assert resolved_b == 1

        # Idempotency: a further sweep on the already-converged state
        # resolves the same survivor again and mutates nothing further.
        resolved_c = (await run_locked(reconciler, graphiti, MockAddEpisodeResult(nodes=[MockNode(name='Foo')]), group_id='test')).nodes_resolved
        assert store['Foo'] == [survivor]
        assert resolved_c == 1


# The fixture family every family-keyed test below is built on: three spellings
# of task 605, in the survivor-first order the backend's substring probe returns
# them (highest provenance_rank, then oldest, then uuid — where provenance_rank
# is edge_count + mentions_count, task 4986).
#
# The richest node is the LOWERCASE one, not the canonically-named one. That
# inversion is deliberate and is the tracked motivating case: it is exactly
# where the uniform family[0] survivor rule differs from the old
# "a canonically-named node wins regardless of provenance" policy, and it is
# why the rewrite moves 2 edges instead of 13.
#
# The mentions values are chosen so 'u-lower' still survives: task 4986 changed
# what RANKS a survivor, and re-deciding this tracked case while doing so would
# have silently retired the very scenario these tests exist to hold.
def _install_family_probe(graphiti, rows_by_substring):
    """Stand the backend's family probe over *rows_by_substring* and neutralize
    both mutating calls, so each test asserts on the calls the pass MADE rather
    than on a simulated graph.

    Keyed by substring because that is the pass's only read: one
    ``find_entity_nodes_by_name_substring(number, group_id=...)`` per distinct
    task number the episode touched.
    """
    async def fake_probe(substring, *, group_id):
        return list(rows_by_substring.get(substring, []))

    graphiti.find_entity_nodes_by_name_substring = AsyncMock(side_effect=fake_probe)
    graphiti.rename_entity_node = AsyncMock(return_value={})
    graphiti.merge_entities = AsyncMock(return_value={})


class TestNormalizeTaskNodeNames:
    """Unit tests for EpisodeIdentityReconciler._normalize_task_node_names — the post-write
    hook that collapses every spelling of one task's node onto the canonical
    'Task N' form (task 2110; rewritten family-keyed by task 5264).

    The pass is keyed on the FAMILY the episode touched, not on the spelling
    that happened to arrive. Arrival-keying had two structural blind spots: an
    already-canonical arrival returned before a single backend call, so an
    episode touching a fragmented task could not heal it at all; and even on
    the bad-name path only two exact names were ever probed, so a third
    spelling in the same family was never looked at and a 3-way split collapsed
    to 2 at best. One group-scoped substring probe on the task's verbatim
    digits replaces both.

    Survivor policy is now ONE rule: the family's first member under the
    backend's survivor-first ordering survives, every other member is merged
    into it, and it is renamed onto the canonical name last. The old "a
    canonically-named node wins regardless of provenance" special case is gone
    — it existed to avoid recreating the exact-name duplicate
    _dedup_episode_nodes resolves, and what rules that duplicate out now is the
    merge-before-rename ORDER rather than family-keying on its own.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize('arriving_name', ['Task 605', 'task 605', 'tasks 605'])
    async def test_outcome_is_identical_whichever_spelling_arrived(
        self, graphiti, reconciler, arriving_name,
    ):
        """THE acceptance assertion: the repair no longer depends on which
        spelling graphiti_core's extraction happened to mint.

        Under arrival-keying these three episodes produced three different
        outcomes — the canonical arrival did nothing at all, and each bad
        arrival saw only itself plus the canonical name. Here all three produce
        the same one rename and the same two merges, collapsing the family to a
        single canonical node.
        """
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(graphiti, {'605': _FAMILY_605})

        result = MockAddEpisodeResult(nodes=[MockNode(name=arriving_name)])
        count = (await run_locked(reconciler, graphiti, result, group_id='test')).task_names_normalized

        assert count == 3  # one rename + two merges
        graphiti.find_entity_nodes_by_name_substring.assert_awaited_once_with(
            '605', group_id='test',
        )
        graphiti.rename_entity_node.assert_awaited_once_with(
            'u-lower', 'Task 605', group_id='test',
        )
        assert [
            (c.args, c.kwargs) for c in graphiti.merge_entities.await_args_list
        ] == [
            (('u-canon', 'u-lower'), {'group_id': 'test'}),
            (('u-plural', 'u-lower'), {'group_id': 'test'}),
        ]

    @pytest.mark.asyncio
    async def test_the_family_is_merged_before_the_survivor_is_renamed(self, graphiti, reconciler):
        """The order is the guarantee, and it is only observable as an order.

        _FAMILY_605 holds both a high-edge non-canonical survivor and an
        already-canonically-named member, so renaming the survivor FIRST would
        leave two nodes named 'Task 605' until the merge landed. The pass is
        best-effort by design — a merge failing in that window would leave the
        exact-name pair behind, and _dedup_episode_nodes has already run by
        then (see the call-order tests below), so nothing later in the chain
        collapses it and the pair survives until some future episode mentions
        the task again.

        Both calls are recorded on one parent mock because each mock knows only
        its own await list; the interleaving is exactly what is under test.
        """
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(graphiti, {'605': _FAMILY_605})
        recorder = MagicMock()
        recorder.attach_mock(graphiti.merge_entities, 'merge')
        recorder.attach_mock(graphiti.rename_entity_node, 'rename')

        result = MockAddEpisodeResult(nodes=[MockNode(name='task 605')])
        await run_locked(reconciler, graphiti, result, group_id='test')

        assert [name for name, _, _ in recorder.mock_calls] == [
            'merge', 'merge', 'rename',
        ]

    @pytest.mark.asyncio
    async def test_a_failed_merge_leaves_no_exact_name_duplicate_behind(self, graphiti, reconciler):
        """The failure this ordering exists for, exercised end to end.

        The merge of the canonically-named member raises, so the family stays
        split — that much is unavoidable on a best-effort path. What must NOT
        happen is the survivor arriving at 'Task 605' alongside the member that
        already carries that name: the graph would then hold an exact-name pair
        with no later pass in this chain to resolve it.
        """
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(graphiti, {'605': _FAMILY_605})
        graphiti.merge_entities = AsyncMock(
            side_effect=RuntimeError('write timeout'),
        )

        result = MockAddEpisodeResult(nodes=[MockNode(name='task 605')])
        count = (await run_locked(reconciler, graphiti, result, group_id='test')).task_names_normalized

        assert count == 0
        graphiti.rename_entity_node.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_already_canonical_arrival_now_probes_and_collapses(self, graphiti, reconciler):
        """The direct inversion of the deleted test_already_canonical_name_is_noop.

        That test asserted ``find_duplicate_entity_nodes.assert_not_awaited()``
        for an arriving 'Task 605' — it ENCODED the bug rather than guarding
        against it. ``canonical == name`` returned before a single backend
        call, which is why an episode about a fragmented task was structurally
        unable to heal that task. Probing on the canonical spelling is not
        incidental extra cost; it is the fix.
        """
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(graphiti, {'605': _FAMILY_605})

        result = MockAddEpisodeResult(nodes=[MockNode(name='Task 605')])
        count = (await run_locked(reconciler, graphiti, result, group_id='test')).task_names_normalized

        graphiti.find_entity_nodes_by_name_substring.assert_awaited_once_with(
            '605', group_id='test',
        )
        assert count == 3
        assert graphiti.merge_entities.await_count == 2

    @pytest.mark.asyncio
    async def test_a_lone_canonical_node_costs_one_probe_and_no_writes(self, graphiti, reconciler):
        """A family already down to one canonically-named node is the common
        case, and it must stay cheap: the probe still runs (that is the only
        way to know the family is whole), and nothing is written."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(graphiti, {'700': [
            {'uuid': 'u-solo', 'name': 'Task 700', 'created_at': 10,
             'edge_count': 4, 'mentions_count': 0, 'provenance_rank': 4},
        ]})

        result = MockAddEpisodeResult(nodes=[MockNode(name='Task 700')])
        count = (await run_locked(reconciler, graphiti, result, group_id='test')).task_names_normalized

        assert count == 0
        graphiti.find_entity_nodes_by_name_substring.assert_awaited_once_with(
            '700', group_id='test',
        )
        graphiti.rename_entity_node.assert_not_awaited()
        graphiti.merge_entities.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_lone_non_canonical_node_is_still_renamed(self, graphiti, reconciler):
        """The other half of the skip condition: a one-member family is left
        alone only when its single member is ALREADY canonically named. A lone
        'task 800' is a real repair — nothing to merge, but a name to fix."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(graphiti, {'800': [
            {'uuid': 'u-solo', 'name': 'task 800', 'created_at': 10,
             'edge_count': 4, 'mentions_count': 0, 'provenance_rank': 4},
        ]})

        result = MockAddEpisodeResult(nodes=[MockNode(name='task 800')])
        count = (await run_locked(reconciler, graphiti, result, group_id='test')).task_names_normalized

        assert count == 1
        graphiti.rename_entity_node.assert_awaited_once_with(
            'u-solo', 'Task 800', group_id='test',
        )
        graphiti.merge_entities.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_non_task_name_is_never_probed(self, graphiti, reconciler):
        """'Alice' names no family, so it costs nothing — the pass must not
        turn every entity an episode touches into a backend query."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(graphiti, {})

        result = MockAddEpisodeResult(nodes=[MockNode(name='Alice')])
        count = (await run_locked(reconciler, graphiti, result, group_id='test')).task_names_normalized

        assert count == 0
        graphiti.find_entity_nodes_by_name_substring.assert_not_awaited()
        graphiti.rename_entity_node.assert_not_awaited()
        graphiti.merge_entities.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_project_qualified_candidate_is_never_folded_into_the_family(
        self, graphiti, reconciler,
    ):
        """'reify:605' is exactly what a CONTAINS '605' probe hands back, and
        merging it would have this hook commit the cross-project
        misattribution utils/cross_project_refs.py exists to DETECT — the
        normalization hook causing the very bug the split hook repairs."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        foreign = {'uuid': 'u-foreign', 'name': 'reify:605', 'created_at': 20,
             'edge_count': 7, 'mentions_count': 0, 'provenance_rank': 7}
        _install_family_probe(graphiti, {'605': [_FAMILY_605[0], foreign, *_FAMILY_605[1:]]})

        result = MockAddEpisodeResult(nodes=[MockNode(name='task 605')])
        count = (await run_locked(reconciler, graphiti, result, group_id='test')).task_names_normalized

        assert count == 3
        merged = [c.args[0] for c in graphiti.merge_entities.await_args_list]
        assert 'u-foreign' not in merged
        assert merged == ['u-canon', 'u-plural']
        graphiti.rename_entity_node.assert_awaited_once_with(
            'u-lower', 'Task 605', group_id='test',
        )

    @pytest.mark.asyncio
    async def test_unrelated_substring_matches_are_filtered_out_and_never_touched(
        self, graphiti, reconciler,
    ):
        """The probe is a deliberately dumb PREFILTER; precision comes from
        canonicalize_task_node_name afterwards.

        'Task 6051' leads the candidate list with 99 edges, so if the pass
        picked its survivor from the raw rows it would rename the WRONG node.
        Family grouping is what keeps survivor selection scoped to the family.
        """
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(graphiti, {'605': [
            {'uuid': 'u-6051', 'name': 'Task 6051', 'created_at': 5,
             'edge_count': 99, 'mentions_count': 0, 'provenance_rank': 99},
            _FAMILY_605[0],
            _FAMILY_605[1],
            {'uuid': 'u-notes', 'name': 'release 605 notes', 'created_at': 7,
             'edge_count': 2, 'mentions_count': 0, 'provenance_rank': 2},
            _FAMILY_605[2],
            {'uuid': 'u-1605', 'name': 'Task 1605', 'created_at': 9,
             'edge_count': 1, 'mentions_count': 0, 'provenance_rank': 1},
        ]})

        result = MockAddEpisodeResult(nodes=[MockNode(name='tasks 605')])
        count = (await run_locked(reconciler, graphiti, result, group_id='test')).task_names_normalized

        assert count == 3
        graphiti.rename_entity_node.assert_awaited_once_with(
            'u-lower', 'Task 605', group_id='test',
        )
        touched = {c.args[0] for c in graphiti.merge_entities.await_args_list}
        assert touched == {'u-canon', 'u-plural'}

    @pytest.mark.asyncio
    async def test_one_probe_per_task_number_however_many_spellings_arrived(self, graphiti, reconciler):
        """De-duplication is on the family's Referent, not on the raw spelling,
        so probe count is proportional to tasks touched rather than to
        spellings extraction produced."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(graphiti, {'605': _FAMILY_605})

        result = MockAddEpisodeResult(nodes=[
            MockNode(name='Task 605'),
            MockNode(name='task 605'),
            MockNode(name='tasks 605'),
        ])
        count = (await run_locked(reconciler, graphiti, result, group_id='test')).task_names_normalized

        assert count == 3
        graphiti.find_entity_nodes_by_name_substring.assert_awaited_once_with(
            '605', group_id='test',
        )

    @pytest.mark.asyncio
    async def test_none_result_returns_zero_without_probing(self, graphiti, reconciler):
        _install_family_probe(graphiti, {'605': _FAMILY_605})

        count = (await run_locked(reconciler, graphiti, None, group_id='test')).task_names_normalized

        assert count == 0
        graphiti.find_entity_nodes_by_name_substring.assert_not_awaited()
        graphiti.rename_entity_node.assert_not_awaited()
        graphiti.merge_entities.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_empty_nodes_returns_zero_without_probing(self, graphiti, reconciler):
        from _fm_helpers import MockAddEpisodeResult

        _install_family_probe(graphiti, {'605': _FAMILY_605})

        result = MockAddEpisodeResult(nodes=[])
        count = (await run_locked(reconciler, graphiti, result, group_id='test')).task_names_normalized

        assert count == 0
        graphiti.find_entity_nodes_by_name_substring.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_failure_on_one_family_still_leaves_the_next_one_processed(
        self, graphiti, reconciler, caplog,
    ):
        """Best-effort, unchanged by the rewrite: this runs AFTER the episode is
        already committed, so a transient backend error must neither propagate
        into an successful write nor abandon the families behind it.

        The failing call is the 605 family's RENAME, which merge-before-rename
        makes the last one — so that family's merges have already landed and
        are counted. What it is left in is the benign half-repaired state the
        ordering buys: one collapsed node still spelled 'task 605', with no
        second node holding the canonical name."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(graphiti, {
            '605': _FAMILY_605,
            '700': [
                {'uuid': 'u-700-lower', 'name': 'task 700', 'created_at': 10,
             'edge_count': 5, 'mentions_count': 0, 'provenance_rank': 5},
                {'uuid': 'u-700-canon', 'name': 'Task 700', 'created_at': 20,
             'edge_count': 1, 'mentions_count': 0, 'provenance_rank': 1},
            ],
        })

        async def fake_rename(node_uuid, new_name, *, group_id):
            if node_uuid == 'u-lower':
                raise RuntimeError('transient write timeout')
            return {}

        graphiti.rename_entity_node = AsyncMock(side_effect=fake_rename)

        result = MockAddEpisodeResult(nodes=[
            MockNode(name='task 605'),
            MockNode(name='task 700'),
        ])

        with caplog.at_level(logging.ERROR, logger='fused_memory.services.episode_identity'):
            count = (await run_locked(reconciler, graphiti, result, group_id='test')).task_names_normalized

        assert count == 4, "605's two merges landed before its rename failed, plus 700's pair"
        graphiti.rename_entity_node.assert_any_await(
            'u-700-lower', 'Task 700', group_id='test',
        )
        graphiti.merge_entities.assert_any_await(
            'u-700-canon', 'u-700-lower', group_id='test',
        )
        graphiti.merge_entities.assert_any_await(
            'u-canon', 'u-lower', group_id='test',
        )  # 605's canonical member was absorbed before the rename was attempted,
        # so the failure cannot leave two nodes sharing the canonical name.
        assert [r for r in caplog.records if r.levelno >= logging.ERROR], (
            'Expected an exception log for the failed family'
        )


class TestRestoreSupersededDependencyEdges:
    """_restore_superseded_dependency_edges must clear false dependency invalidations."""

    def _make_mock_edge(self, *, uuid, fact, invalid_at=None):
        edge = MagicMock()
        edge.uuid = uuid
        edge.fact = fact
        edge.invalid_at = invalid_at
        return edge

    @pytest.mark.asyncio
    async def test_restores_only_invalidated_dependency_edges(self, graphiti, reconciler):
        """Only edges that are (a) invalidated AND (b) dependency facts are restored."""
        from datetime import UTC, datetime
        ts = datetime(2026, 1, 1, tzinfo=UTC)

        edge_a = self._make_mock_edge(
            uuid='a', fact='Task 562 depends on Task 557', invalid_at=ts,
        )
        edge_b = self._make_mock_edge(
            uuid='b', fact='Task 562 reached status done', invalid_at=ts,
        )
        edge_c = self._make_mock_edge(
            uuid='c', fact='Task 563 depends on Task 558', invalid_at=None,
        )

        result = MagicMock()
        result.edges = [edge_a, edge_b, edge_c]

        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'a', 'fact': 'Task 562 depends on Task 557', 'refreshed_nodes': []}
        )

        stats = await run_locked(reconciler, graphiti, result, group_id='proj')

        assert stats.dependency_edges_restored == 1
        # 'b' is not a dependency fact: the sibling pass, which runs next,
        # restores it, and the valid 'c' is never touched.
        assert stats.sibling_edges_restored == 1
        assert graphiti.update_edge.await_args_list == [
            call('a', group_id='proj', clear_invalid_at=True),
            call('b', group_id='proj', clear_invalid_at=True),
        ]

    @pytest.mark.asyncio
    async def test_returns_zero_for_none_result(self, graphiti, reconciler):
        """Returns 0 and makes no calls when result is None."""
        graphiti.update_edge = AsyncMock()
        count = (await run_locked(reconciler, graphiti, None, group_id='proj')).dependency_edges_restored
        assert count == 0
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_zero_for_empty_edges(self, graphiti, reconciler):
        """Returns 0 and makes no calls when result.edges is empty."""
        result = MagicMock()
        result.edges = []
        graphiti.update_edge = AsyncMock()
        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).dependency_edges_restored
        assert count == 0
        graphiti.update_edge.assert_not_called()


class TestRestoreFalselySupersededSiblingEdges:
    """_restore_falsely_superseded_sibling_edges must clear invalid_at for any
    invalidated edge whose (source, target) node-pair is NOT restated by a
    surviving valid edge in the same add_episode result — and must leave
    same-node-pair invalidations (possible legitimate contradictions) alone.
    """

    @pytest.mark.asyncio
    async def test_restores_invalidated_edges_on_different_node_pairs(self, graphiti, reconciler):
        """Repro: a new valid edge on (E1,E2) plus two invalidated sibling
        edges on DIFFERENT node-pairs (E1,X) and (E2,Y) are both restored."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        new_valid = MockEdge(
            fact='E1 relates to E2 somehow', uuid='new1',
            source_node_uuid='E1', target_node_uuid='E2', invalid_at=None,
        )
        sibling_1 = MockEdge(
            fact='E1 is part of the stdlib-M8.2 project', uuid='sib1',
            source_node_uuid='E1', target_node_uuid='X', invalid_at=ts,
        )
        sibling_2 = MockEdge(
            fact='E2 maps each geometry function to its geometry-arg positions',
            uuid='sib2', source_node_uuid='E2', target_node_uuid='Y', invalid_at=ts,
        )

        result = MagicMock()
        result.edges = [new_valid, sibling_1, sibling_2]

        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'x', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).sibling_edges_restored

        assert count == 2, f'Expected both siblings restored, got {count}'
        restored_uuids = {c.args[0] for c in graphiti.update_edge.await_args_list}
        assert restored_uuids == {'sib1', 'sib2'}
        for c in graphiti.update_edge.await_args_list:
            assert c.kwargs == {'group_id': 'proj', 'clear_invalid_at': True}

    @pytest.mark.asyncio
    async def test_does_not_restore_same_node_pair_invalidation(self, graphiti, reconciler):
        """An invalidated edge whose node-pair IS restated by a surviving valid
        edge is left untouched — it may be a legitimate contradiction the LLM
        correctly resolved, and is left to the LLM's judgment."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        new_valid = MockEdge(
            fact='E1 now relates differently to E2', uuid='new1',
            source_node_uuid='E1', target_node_uuid='E2', invalid_at=None,
        )
        old_same_pair = MockEdge(
            fact='E1 used to relate to E2', uuid='old1',
            source_node_uuid='E1', target_node_uuid='E2', invalid_at=ts,
        )

        result = MagicMock()
        result.edges = [new_valid, old_same_pair]

        graphiti.update_edge = AsyncMock()

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).sibling_edges_restored

        assert count == 0
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_valid_edges_never_passed_to_update_edge(self, graphiti, reconciler):
        """Edges that are already valid (invalid_at is None) are never
        candidates for restoration, regardless of their node-pair."""
        from _fm_helpers import MockEdge

        valid_1 = MockEdge(
            fact='valid fact 1', uuid='v1',
            source_node_uuid='E1', target_node_uuid='E2', invalid_at=None,
        )
        valid_2 = MockEdge(
            fact='valid fact 2', uuid='v2',
            source_node_uuid='E3', target_node_uuid='E4', invalid_at=None,
        )

        result = MagicMock()
        result.edges = [valid_1, valid_2]

        graphiti.update_edge = AsyncMock()

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).sibling_edges_restored

        assert count == 0
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_zero_for_none_result(self, graphiti, reconciler):
        """Returns 0 and makes no calls when result is None."""
        graphiti.update_edge = AsyncMock()
        count = (await run_locked(reconciler, graphiti, None, group_id='proj')).sibling_edges_restored
        assert count == 0
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_zero_for_empty_edges(self, graphiti, reconciler):
        """Returns 0 and makes no calls when result.edges is empty."""
        result = MagicMock()
        result.edges = []
        graphiti.update_edge = AsyncMock()
        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).sibling_edges_restored
        assert count == 0
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_honors_entity_edges_fallback_when_edges_empty(self, graphiti, reconciler):
        """result.entity_edges is used when result.edges is absent/empty."""
        from datetime import UTC, datetime

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        new_valid = MockEdge(
            fact='E1 relates to E2', uuid='new1',
            source_node_uuid='E1', target_node_uuid='E2', invalid_at=None,
        )
        sibling = MockEdge(
            fact='E1 is part of the stdlib-M8.2 project', uuid='sib1',
            source_node_uuid='E1', target_node_uuid='X', invalid_at=ts,
        )

        result = MockAddEpisodeResult.__new__(MockAddEpisodeResult)
        result.edges = []
        result.entity_edges = [new_valid, sibling]

        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'sib1', 'fact': 'sibling', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).sibling_edges_restored

        assert count == 1
        graphiti.update_edge.assert_called_once_with(
            'sib1', group_id='proj', clear_invalid_at=True
        )

    @pytest.mark.asyncio
    async def test_does_not_restore_dependency_fact_edges(self, graphiti, reconciler):
        """An invalidated dependency-fact edge is exclusively
        _restore_superseded_dependency_edges's domain (it restores every
        invalidated dependency edge unconditionally, regardless of
        node-pair). This hook must not also restore it — even when its
        node-pair is unrestated — or the two hooks would double-call
        update_edge for the same edge."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        dep_edge = MockEdge(
            fact='Task 562 depends on Task 557', uuid='dep-edge-1',
            source_node_uuid='s1', target_node_uuid='t1', invalid_at=ts,
        )

        result = MagicMock()
        result.edges = [dep_edge]

        graphiti.update_edge = AsyncMock()

        stats = await run_locked(reconciler, graphiti, result, group_id='proj')

        assert stats.sibling_edges_restored == 0
        assert stats.dependency_edges_restored == 1
        graphiti.update_edge.assert_awaited_once_with(
            'dep-edge-1', group_id='proj', clear_invalid_at=True,
        )


class TestInvalidateStaleSupersededTtlEdges:
    """_invalidate_stale_superseded_ttl_edges is the mirror-image
    (under-invalidation direction) counterpart of
    _restore_falsely_superseded_sibling_edges (task 2111). When the current
    episode writes a fresh, valid priority-override/TTL fact for an entity,
    any OTHER currently-valid priority-override/TTL edge on that entity is a
    stale, same-subject single-valued-scalar contradiction that Graphiti's
    upstream LLM edge-resolver failed to invalidate. Unlike the sibling hook
    (which scans only result.edges, since graphiti touches the edges it
    falsely invalidates), this hook must re-query live graph state: the
    pre-existing stale edge was NOT touched by this episode, so it is
    generally absent from result.edges.
    """

    @pytest.mark.asyncio
    async def test_invalidates_stale_ttl_edge_after_fresh_write(self, graphiti, reconciler):
        """CORE repro: Task 2265's TTL is rewritten 10800 -> 86400. The fresh
        edge is valid (invalid_at=None) in result.edges; the pre-existing
        stale 10800 edge was never touched by this episode, so it is only
        discoverable via a live get_valid_edges_for_node query on the
        touched node."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 2265 priority override TTL updated to 86400 seconds',
            uuid='fresh-86400',
            source_node_uuid='Task2265', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task2265':
                return [
                    {'uuid': 'fresh-86400',
                     'fact': 'Task 2265 priority override TTL updated to 86400 seconds',
                     'name': ''},
                    {'uuid': 'stale-10800',
                     'fact': 'Task 2265 has priority override TTL of 10800 seconds',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-10800', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 1
        queried_uuids = {
            c.args[0] for c in graphiti.get_valid_edges_for_node.await_args_list
        }
        assert 'Task2265' in queried_uuids, (
            f'expected the touched node to be queried, got {queried_uuids!r}'
        )
        graphiti.update_edge.assert_awaited_once_with(
            'stale-10800', group_id='proj', invalid_at=ts,
        )
        invalidated_uuids = {c.args[0] for c in graphiti.update_edge.await_args_list}
        assert 'fresh-86400' not in invalidated_uuids

    @pytest.mark.asyncio
    async def test_invalidates_multiple_stale_ttl_edges(self, graphiti, reconciler):
        """Two pre-existing stale TTL edges (mirroring incident edges
        b00b805f/70ec54b4) are BOTH invalidated."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 2265 priority override TTL updated to 86400 seconds',
            uuid='fresh-86400',
            source_node_uuid='Task2265', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task2265':
                return [
                    {'uuid': 'fresh-86400',
                     'fact': 'Task 2265 priority override TTL updated to 86400 seconds',
                     'name': ''},
                    {'uuid': 'stale-A',
                     'fact': 'Task 2265 has priority override TTL of 10800 seconds',
                     'name': ''},
                    {'uuid': 'stale-B',
                     'fact': "Task 2265's priority-override TTL was updated to 3600 seconds",
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'x', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 2
        invalidated_uuids = {c.args[0] for c in graphiti.update_edge.await_args_list}
        assert invalidated_uuids == {'stale-A', 'stale-B'}

    @pytest.mark.asyncio
    async def test_leaves_non_ttl_override_edge_untouched(self, graphiti, reconciler):
        """A non-TTL override edge (e.g. boost_tier) on the same node is a
        distinct, legitimately-coexisting predicate — it must never be
        invalidated alongside the TTL fact."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 2265 priority override TTL updated to 86400 seconds',
            uuid='fresh-86400',
            source_node_uuid='Task2265', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task2265':
                return [
                    {'uuid': 'fresh-86400',
                     'fact': 'Task 2265 priority override TTL updated to 86400 seconds',
                     'name': ''},
                    {'uuid': 'boost-1',
                     'fact': 'Task 2265 priority override boost_tier set to high',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock()

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 0
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_fresh_ttl_edge_is_scoped_noop(self, graphiti, reconciler):
        """When this episode did not write a fresh priority-override/TTL
        fact, the hook must not query the graph at all — a cheap, surgical
        no-op that never scans unrelated writes."""
        from _fm_helpers import MockEdge

        unrelated = MockEdge(
            fact='Task 2265 reached status done', uuid='status-1',
            source_node_uuid='Task2265', target_node_uuid='done', invalid_at=None,
        )

        result = MagicMock()
        result.edges = [unrelated]

        graphiti.get_valid_edges_for_node = AsyncMock()
        graphiti.update_edge = AsyncMock()

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 0
        graphiti.get_valid_edges_for_node.assert_not_called()
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_zero_for_none_result(self, graphiti, reconciler):
        """Returns 0 and makes no calls when result is None."""
        graphiti.get_valid_edges_for_node = AsyncMock()
        graphiti.update_edge = AsyncMock()

        count = (await run_locked(reconciler, graphiti, None, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 0
        graphiti.get_valid_edges_for_node.assert_not_called()
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_zero_for_empty_edges(self, graphiti, reconciler):
        """Returns 0 and makes no calls when result.edges is empty."""
        result = MagicMock()
        result.edges = []

        graphiti.get_valid_edges_for_node = AsyncMock()
        graphiti.update_edge = AsyncMock()

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 0
        graphiti.get_valid_edges_for_node.assert_not_called()
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_honors_entity_edges_fallback_when_edges_empty(self, graphiti, reconciler):
        """result.entity_edges is used when result.edges is absent/empty."""
        from datetime import UTC, datetime

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 2265 priority override TTL updated to 86400 seconds',
            uuid='fresh-86400',
            source_node_uuid='Task2265', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )

        result = MockAddEpisodeResult.__new__(MockAddEpisodeResult)
        result.edges = []
        result.entity_edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task2265':
                return [
                    {'uuid': 'fresh-86400',
                     'fact': 'Task 2265 priority override TTL updated to 86400 seconds',
                     'name': ''},
                    {'uuid': 'stale-10800',
                     'fact': 'Task 2265 has priority override TTL of 10800 seconds',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-10800', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 1
        graphiti.update_edge.assert_awaited_once_with(
            'stale-10800', group_id='proj', invalid_at=ts,
        )

    @pytest.mark.asyncio
    async def test_idempotent_when_only_fresh_edge_survives(self, graphiti, reconciler):
        """A re-run after invalidation finds only the single fresh valid
        edge on the touched node, and no-ops."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 2265 priority override TTL updated to 86400 seconds',
            uuid='fresh-86400',
            source_node_uuid='Task2265', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task2265':
                return [
                    {'uuid': 'fresh-86400',
                     'fact': 'Task 2265 priority override TTL updated to 86400 seconds',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock()

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 0
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_only_subject_source_node_is_queried_never_target(self, graphiti, reconciler):
        """SUBJECT-SCOPED: the hook queries ONLY the subject/source node of a
        fresh priority-override/TTL edge, never the object/target node. The
        target of a TTL fact is a generic shared value/concept node ('TTL')
        and an undirected query on it would leak into other subjects' edges
        (see test_does_not_invalidate_other_subject_ttl_edge)."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 2265 priority override TTL updated to 86400 seconds',
            uuid='fresh-86400',
            source_node_uuid='Task2265', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task2265':
                return [
                    {'uuid': 'fresh-86400',
                     'fact': 'Task 2265 priority override TTL updated to 86400 seconds',
                     'name': ''},
                    {'uuid': 'stale-10800',
                     'fact': 'Task 2265 has priority override TTL of 10800 seconds',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-10800', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        # Only the subject/source node was queried — the target 'TTL' node was
        # NOT (undirected query on it would leak across subjects).
        queried_uuids = {
            c.args[0] for c in graphiti.get_valid_edges_for_node.await_args_list
        }
        assert queried_uuids == {'Task2265'}, (
            f'expected only the subject node to be queried, got {queried_uuids!r}'
        )
        assert count == 1
        graphiti.update_edge.assert_awaited_once_with(
            'stale-10800', group_id='proj', invalid_at=ts,
        )

    @pytest.mark.asyncio
    async def test_does_not_invalidate_other_subject_ttl_edge(self, graphiti, reconciler):
        """CROSS-ENTITY GUARD: a valid priority-override/TTL edge belonging to
        a DIFFERENT subject must never be invalidated, even though it shares
        the generic 'TTL' target node with the fresh edge. Because the hook
        queries only the subject/source node (Task2265), the other subject's
        edge (returned only by the shared 'TTL' target) is never seen. The
        genuine same-subject stale edge is still invalidated.

        This test FAILS against the prior both-endpoints implementation (which
        queried 'TTL' and invalidated the other subject's edge) and PASSES
        against the subject-scoped fix."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 2265 priority override TTL updated to 86400 seconds',
            uuid='fresh-86400',
            source_node_uuid='Task2265', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task2265':
                # Subject query: the fresh edge + the genuine same-subject stale edge.
                return [
                    {'uuid': 'fresh-86400',
                     'fact': 'Task 2265 priority override TTL updated to 86400 seconds',
                     'name': ''},
                    {'uuid': 'stale-10800',
                     'fact': 'Task 2265 has priority override TTL of 10800 seconds',
                     'name': ''},
                ]
            if node_uuid == 'TTL':
                # Undirected query on the SHARED target node also surfaces a
                # DIFFERENT subject's valid, current TTL edge. The old
                # both-endpoints impl would query this and destroy it.
                return [
                    {'uuid': 'fresh-86400',
                     'fact': 'Task 2265 priority override TTL updated to 86400 seconds',
                     'name': ''},
                    {'uuid': 'other-task-ttl',
                     'fact': 'Task 999 has priority override TTL of 3600 seconds',
                     'name': ''},
                    {'uuid': 'stale-10800',
                     'fact': 'Task 2265 has priority override TTL of 10800 seconds',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-10800', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        invalidated_uuids = {c.args[0] for c in graphiti.update_edge.await_args_list}
        # The other subject's valid edge is NEVER invalidated (no cross-entity leak).
        assert 'other-task-ttl' not in invalidated_uuids, (
            'cross-entity over-invalidation: a different subject has had its '
            f'valid TTL edge invalidated; invalidated={invalidated_uuids!r}'
        )
        # The genuine same-subject stale edge IS still invalidated.
        assert invalidated_uuids == {'stale-10800'}
        assert count == 1

    @pytest.mark.asyncio
    async def test_dedups_edge_reachable_from_two_subject_nodes(self, graphiti, reconciler):
        """A stale edge spanning TWO distinct subject nodes that this episode
        both wrote fresh facts for is returned by each subject's undirected
        query, but invalidated only ONCE via the processed-uuid dedup."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_a = MockEdge(
            fact='Task 2265 priority override TTL updated to 86400 seconds',
            uuid='fresh-a',
            source_node_uuid='NodeA', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )
        fresh_b = MockEdge(
            fact='Task 2266 priority override TTL updated to 86400 seconds',
            uuid='fresh-b',
            source_node_uuid='NodeB', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_a, fresh_b]

        # A stale edge whose endpoints are BOTH queried subject nodes — an
        # undirected per-node query returns it under either endpoint.
        shared_stale = {
            'uuid': 'stale-shared',
            'fact': 'Task 2265 has priority override TTL of 10800 seconds',
            'name': '',
        }

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid in ('NodeA', 'NodeB'):
                return [dict(shared_stale)]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-shared', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert graphiti.get_valid_edges_for_node.await_count == 2
        assert count == 1
        graphiti.update_edge.assert_awaited_once_with(
            'stale-shared', group_id='proj', invalid_at=ts,
        )

    @pytest.mark.asyncio
    async def test_per_subject_supersession_stamp(self, graphiti, reconciler):
        """Two DIFFERENT subjects get fresh TTL facts in the SAME episode at
        DIFFERENT valid_at times (Subject A at t1, Subject B at t2 > t1).
        Each subject's stale edge must be stamped with THAT subject's own
        valid_at, not a global max across every subject touched by the
        episode — else Subject A's stale edge would be stamped invalid_at=t2
        instead of t1, leaving a t1..t2 window where both A's fresh edge
        (valid from t1) and A's stale edge (valid until t2) are
        simultaneously live — reopening the same-subject overlap this hook
        exists to close."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        t1 = datetime(2026, 1, 1, tzinfo=UTC)
        t2 = datetime(2026, 6, 1, tzinfo=UTC)
        assert t1 < t2

        fresh_a = MockEdge(
            fact='Task A priority override TTL updated to 86400 seconds',
            uuid='fresh-a',
            source_node_uuid='TaskA', target_node_uuid='TTL',
            invalid_at=None, valid_at=t1,
        )
        fresh_b = MockEdge(
            fact='Task B priority override TTL updated to 86400 seconds',
            uuid='fresh-b',
            source_node_uuid='TaskB', target_node_uuid='TTL',
            invalid_at=None, valid_at=t2,
        )

        result = MagicMock()
        result.edges = [fresh_a, fresh_b]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'TaskA':
                return [
                    {'uuid': 'fresh-a', 'fact': fresh_a.fact, 'name': ''},
                    {'uuid': 'stale-a',
                     'fact': 'Task A has priority override TTL of 10800 seconds',
                     'name': ''},
                ]
            if node_uuid == 'TaskB':
                return [
                    {'uuid': 'fresh-b', 'fact': fresh_b.fact, 'name': ''},
                    {'uuid': 'stale-b',
                     'fact': 'Task B has priority override TTL of 3600 seconds',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'x', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 2
        stamps_by_uuid = {
            c.args[0]: c.kwargs['invalid_at']
            for c in graphiti.update_edge.await_args_list
        }
        assert stamps_by_uuid == {'stale-a': t1, 'stale-b': t2}, (
            "each subject's stale edge must be stamped with THAT subject's "
            f'own valid_at, not a global max across subjects; got {stamps_by_uuid!r}'
        )

    @pytest.mark.asyncio
    async def test_best_effort_continues_after_update_edge_failure(self, graphiti, reconciler):
        """A transient update_edge failure for one stale edge must not stop
        processing of the next stale edge, and must not raise — the episode
        write has already committed."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 2265 priority override TTL updated to 86400 seconds',
            uuid='fresh-86400',
            source_node_uuid='Task2265', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task2265':
                return [
                    {'uuid': 'fresh-86400',
                     'fact': 'Task 2265 priority override TTL updated to 86400 seconds',
                     'name': ''},
                    {'uuid': 'stale-A',
                     'fact': 'Task 2265 has priority override TTL of 10800 seconds',
                     'name': ''},
                    {'uuid': 'stale-B',
                     'fact': "Task 2265's priority-override TTL was updated to 3600 seconds",
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock(
            side_effect=[
                Exception('boom'),
                {'uuid': 'stale-B', 'fact': 'y', 'refreshed_nodes': []},
            ]
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 1
        assert graphiti.update_edge.await_count == 2

    # -- Task 2351: reserve_now-shaped priority-override facts ------------

    @pytest.mark.asyncio
    async def test_invalidates_stale_reserve_now_edge_after_fresh_write(self, graphiti, reconciler):
        """Same-subject repro for the reserve_now scalar (task 2351): a
        fresh reserve_now=false write leaves a pre-existing stale
        reserve_now=true edge on the SAME subject un-invalidated by
        Graphiti's upstream resolver; the guard must invalidate it."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 3001 priority override reserve_now set to false',
            uuid='fresh-reserve-false',
            source_node_uuid='Task3001', target_node_uuid='reserve_now',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task3001':
                return [
                    {'uuid': 'fresh-reserve-false',
                     'fact': 'Task 3001 priority override reserve_now set to false',
                     'name': ''},
                    {'uuid': 'stale-reserve-true',
                     'fact': 'Task 3001 has priority override reserve_now enabled',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-reserve-true', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 1
        graphiti.update_edge.assert_awaited_once_with(
            'stale-reserve-true', group_id='proj', invalid_at=ts,
        )

    @pytest.mark.asyncio
    async def test_does_not_invalidate_other_subject_reserve_now_edge(self, graphiti, reconciler):
        """CROSS-ENTITY GUARD for reserve_now: a valid priority-override
        reserve_now edge belonging to a DIFFERENT subject must never be
        invalidated, even though it shares the generic 'reserve_now' target
        node with the fresh edge. Because the hook queries only the
        subject/source node (Task3001), the other subject's edge (reachable
        only via the shared target node) is never seen."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 3001 priority override reserve_now set to false',
            uuid='fresh-reserve-false',
            source_node_uuid='Task3001', target_node_uuid='reserve_now',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task3001':
                return [
                    {'uuid': 'fresh-reserve-false',
                     'fact': 'Task 3001 priority override reserve_now set to false',
                     'name': ''},
                    {'uuid': 'stale-reserve-true',
                     'fact': 'Task 3001 has priority override reserve_now enabled',
                     'name': ''},
                ]
            if node_uuid == 'reserve_now':
                # Undirected query on the SHARED target node also surfaces a
                # DIFFERENT subject's valid, current reserve_now edge.
                return [
                    {'uuid': 'fresh-reserve-false',
                     'fact': 'Task 3001 priority override reserve_now set to false',
                     'name': ''},
                    {'uuid': 'other-task-reserve-now',
                     'fact': 'Task 3002 has priority override reserve_now enabled',
                     'name': ''},
                    {'uuid': 'stale-reserve-true',
                     'fact': 'Task 3001 has priority override reserve_now enabled',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-reserve-true', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        invalidated_uuids = {c.args[0] for c in graphiti.update_edge.await_args_list}
        assert 'other-task-reserve-now' not in invalidated_uuids, (
            'cross-entity over-invalidation: a different subject has had its '
            f'valid reserve_now edge invalidated; invalidated={invalidated_uuids!r}'
        )
        assert invalidated_uuids == {'stale-reserve-true'}
        assert count == 1

    @pytest.mark.asyncio
    async def test_leaves_non_reserve_now_override_edge_untouched(self, graphiti, reconciler):
        """A non-reserve_now override edge (e.g. boost_tier) on the same
        subject is a distinct, legitimately-coexisting predicate — it must
        never be invalidated alongside a fresh reserve_now fact."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 3001 priority override reserve_now set to false',
            uuid='fresh-reserve-false',
            source_node_uuid='Task3001', target_node_uuid='reserve_now',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task3001':
                return [
                    {'uuid': 'fresh-reserve-false',
                     'fact': 'Task 3001 priority override reserve_now set to false',
                     'name': ''},
                    {'uuid': 'boost-1',
                     'fact': 'Task 3001 priority override boost_tier set to high',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock()

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 0
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_fresh_reserve_now_does_not_invalidate_valid_ttl_edge(self, graphiti, reconciler):
        """CROSS-PREDICATE GUARD (esc-2351-1): a fresh reserve_now write on a
        subject that ALSO has a still-valid priority-override TTL edge must
        NOT invalidate that TTL edge. TTL and reserve_now are distinct,
        legitimately-coexisting single-valued scalars; a reserve_now write
        does not contradict a TTL value. The union scalar matcher would have
        collapsed them and wrongly invalidated the valid TTL edge."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 3001 priority override reserve_now set to false',
            uuid='fresh-reserve-false',
            source_node_uuid='Task3001', target_node_uuid='reserve_now',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task3001':
                return [
                    {'uuid': 'fresh-reserve-false',
                     'fact': 'Task 3001 priority override reserve_now set to false',
                     'name': ''},
                    # A DISTINCT, still-valid TTL scalar on the same subject.
                    {'uuid': 'valid-ttl-edge',
                     'fact': 'Task 3001 priority override TTL of 600 seconds',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock()

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 0, (
            'cross-predicate over-invalidation: a fresh reserve_now write '
            'invalidated a still-valid TTL override edge on the same subject'
        )
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_fresh_ttl_does_not_invalidate_valid_reserve_now_edge(self, graphiti, reconciler):
        """Symmetric CROSS-PREDICATE GUARD (esc-2351-1): a fresh TTL write on a
        subject that ALSO has a still-valid reserve_now edge must NOT
        invalidate that reserve_now edge."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_new = MockEdge(
            fact='Task 3001 priority override TTL of 600 seconds',
            uuid='fresh-ttl-edge',
            source_node_uuid='Task3001', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_new]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task3001':
                return [
                    {'uuid': 'fresh-ttl-edge',
                     'fact': 'Task 3001 priority override TTL of 600 seconds',
                     'name': ''},
                    # A DISTINCT, still-valid reserve_now scalar on the same subject.
                    {'uuid': 'valid-reserve-now-edge',
                     'fact': 'Task 3001 has priority override reserve_now enabled',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock()

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        assert count == 0, (
            'cross-predicate over-invalidation: a fresh TTL write invalidated '
            'a still-valid reserve_now override edge on the same subject'
        )
        graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_fresh_ttl_and_reserve_now_each_supersede_own_predicate(self, graphiti, reconciler):
        """When an episode writes BOTH a fresh TTL and a fresh reserve_now
        fact for the same subject, each fresh scalar supersedes only its own
        stale same-predicate edge — the stale TTL and stale reserve_now edges
        are BOTH invalidated, but neither fresh edge reaches across predicates."""
        from datetime import UTC, datetime

        from _fm_helpers import MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)

        fresh_ttl = MockEdge(
            fact='Task 3001 priority override TTL of 600 seconds',
            uuid='fresh-ttl-edge',
            source_node_uuid='Task3001', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )
        fresh_reserve = MockEdge(
            fact='Task 3001 priority override reserve_now set to false',
            uuid='fresh-reserve-false',
            source_node_uuid='Task3001', target_node_uuid='reserve_now',
            invalid_at=None, valid_at=ts,
        )

        result = MagicMock()
        result.edges = [fresh_ttl, fresh_reserve]

        def _valid_edges(node_uuid, *, group_id):
            if node_uuid == 'Task3001':
                return [
                    {'uuid': 'fresh-ttl-edge',
                     'fact': 'Task 3001 priority override TTL of 600 seconds',
                     'name': ''},
                    {'uuid': 'fresh-reserve-false',
                     'fact': 'Task 3001 priority override reserve_now set to false',
                     'name': ''},
                    {'uuid': 'stale-ttl-edge',
                     'fact': 'Task 3001 priority override TTL of 30 seconds',
                     'name': ''},
                    {'uuid': 'stale-reserve-true',
                     'fact': 'Task 3001 has priority override reserve_now enabled',
                     'name': ''},
                ]
            return []

        graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'x', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = (await run_locked(reconciler, graphiti, result, group_id='proj')).stale_ttl_edges_invalidated

        invalidated_uuids = {c.args[0] for c in graphiti.update_edge.await_args_list}
        assert invalidated_uuids == {'stale-ttl-edge', 'stale-reserve-true'}
        assert count == 2


class TestIsDependencyFact:
    """Module-level is_dependency_fact helper matches 'depends on' regardless of case/spacing."""

    def test_canonical_dependency_fact(self):
        from fused_memory.services.episode_identity import is_dependency_fact
        assert is_dependency_fact('Task 562 depends on Task 557') is True

    def test_depends_on_case_insensitive(self):
        from fused_memory.services.episode_identity import is_dependency_fact
        assert is_dependency_fact('X  Depends On  Y') is True

    def test_lowercase_depends_on(self):
        from fused_memory.services.episode_identity import is_dependency_fact
        assert is_dependency_fact('module a depends on module b') is True

    def test_non_dependency_status_fact(self):
        from fused_memory.services.episode_identity import is_dependency_fact
        assert is_dependency_fact('Task 562 reached status done') is False

    def test_non_dependency_owns_fact(self):
        from fused_memory.services.episode_identity import is_dependency_fact
        assert is_dependency_fact('Task 562 owns module X') is False

    def test_empty_string(self):
        from fused_memory.services.episode_identity import is_dependency_fact
        assert is_dependency_fact('') is False

    def test_none_value(self):
        from fused_memory.services.episode_identity import is_dependency_fact
        assert is_dependency_fact(None) is False  # type: ignore[arg-type]


class TestIsPriorityOverrideTtlFact:
    """Module-level is_priority_override_ttl_fact helper: True only when a
    fact expresses BOTH a priority-override phrase AND a TTL token — mirrors
    is_dependency_fact's shape (compiled regex + falsy-guarded bool helper).
    Requiring both tokens keeps distinct override sub-attributes (e.g.
    boost_tier, pinned) from being wrongly collapsed into the same
    single-valued TTL predicate.
    """

    def test_canonical_priority_override_ttl_fact(self):
        from fused_memory.services.episode_identity import is_priority_override_ttl_fact
        assert is_priority_override_ttl_fact(
            'Task 2265 has priority override TTL of 10800 seconds'
        ) is True

    def test_hyphenated_priority_override_ttl_fact(self):
        from fused_memory.services.episode_identity import is_priority_override_ttl_fact
        assert is_priority_override_ttl_fact(
            "Task 2265's priority-override TTL was updated to 86400 seconds"
        ) is True

    def test_multi_space_separator_priority_override_ttl_fact(self):
        """LLM-generated free text may insert extra whitespace (e.g. a
        double space) between 'priority' and 'override' — the separator
        must not require exactly one hyphen or one ASCII space, else the
        stale edge would silently survive undetected."""
        from fused_memory.services.episode_identity import is_priority_override_ttl_fact
        assert is_priority_override_ttl_fact(
            'Task 2265 has priority  override TTL of 10800 seconds'
        ) is True

    def test_case_insensitive(self):
        from fused_memory.services.episode_identity import is_priority_override_ttl_fact
        assert is_priority_override_ttl_fact(
            'TASK 2265 PRIORITY OVERRIDE ttl OF 10800 SECONDS'
        ) is True

    def test_priority_override_without_ttl_is_false(self):
        """A boost_tier/pinned override sub-attribute (no TTL token) is a
        distinct, legitimately-coexisting predicate — must not collapse."""
        from fused_memory.services.episode_identity import is_priority_override_ttl_fact
        assert is_priority_override_ttl_fact(
            'Task 2265 priority override boost_tier set to high'
        ) is False

    def test_bare_ttl_without_priority_override_is_false(self):
        from fused_memory.services.episode_identity import is_priority_override_ttl_fact
        assert is_priority_override_ttl_fact('idempotency TTL is 600 seconds') is False

    def test_dependency_fact_is_false(self):
        from fused_memory.services.episode_identity import is_priority_override_ttl_fact
        assert is_priority_override_ttl_fact('Task 562 depends on Task 557') is False

    def test_unrelated_fact_is_false(self):
        from fused_memory.services.episode_identity import is_priority_override_ttl_fact
        assert is_priority_override_ttl_fact('Task 562 reached status done') is False

    def test_empty_string(self):
        from fused_memory.services.episode_identity import is_priority_override_ttl_fact
        assert is_priority_override_ttl_fact('') is False

    def test_none_value(self):
        from fused_memory.services.episode_identity import is_priority_override_ttl_fact
        assert is_priority_override_ttl_fact(None) is False  # type: ignore[arg-type]


class TestIsPriorityOverrideReserveNowFact:
    """Module-level is_priority_override_reserve_now_fact helper: True only
    when a fact expresses BOTH a priority-override phrase AND a reserve_now
    token — mirrors is_priority_override_ttl_fact's shape/rationale for the
    reserve_now boolean scalar."""

    def test_canonical_priority_override_reserve_now_fact(self):
        from fused_memory.services.episode_identity import (
            is_priority_override_reserve_now_fact,
        )
        assert is_priority_override_reserve_now_fact(
            'Task 3001 has priority override reserve_now enabled'
        ) is True

    def test_hyphenated_priority_override_reserve_now_fact(self):
        from fused_memory.services.episode_identity import (
            is_priority_override_reserve_now_fact,
        )
        assert is_priority_override_reserve_now_fact(
            "Task 3001's priority-override reserve-now was set to true"
        ) is True

    def test_spaced_reserve_now_fact(self):
        from fused_memory.services.episode_identity import (
            is_priority_override_reserve_now_fact,
        )
        assert is_priority_override_reserve_now_fact(
            'Task 3001 priority override reserve now set to false'
        ) is True

    def test_case_insensitive(self):
        from fused_memory.services.episode_identity import (
            is_priority_override_reserve_now_fact,
        )
        assert is_priority_override_reserve_now_fact(
            'TASK 3001 PRIORITY OVERRIDE RESERVE_NOW SET TO TRUE'
        ) is True

    def test_priority_override_without_reserve_now_is_false(self):
        """A TTL/boost_tier override sub-attribute (no reserve_now token) is
        a distinct, legitimately-coexisting predicate — must not collapse."""
        from fused_memory.services.episode_identity import (
            is_priority_override_reserve_now_fact,
        )
        assert is_priority_override_reserve_now_fact(
            'Task 3001 priority override boost_tier set to high'
        ) is False

    def test_bare_reserve_now_without_priority_override_is_false(self):
        from fused_memory.services.episode_identity import (
            is_priority_override_reserve_now_fact,
        )
        assert is_priority_override_reserve_now_fact(
            'reserve_now is set to true'
        ) is False

    def test_dependency_fact_is_false(self):
        from fused_memory.services.episode_identity import (
            is_priority_override_reserve_now_fact,
        )
        assert is_priority_override_reserve_now_fact('Task 562 depends on Task 557') is False

    def test_unrelated_fact_is_false(self):
        from fused_memory.services.episode_identity import (
            is_priority_override_reserve_now_fact,
        )
        assert is_priority_override_reserve_now_fact('Task 562 reached status done') is False

    def test_empty_string(self):
        from fused_memory.services.episode_identity import (
            is_priority_override_reserve_now_fact,
        )
        assert is_priority_override_reserve_now_fact('') is False

    def test_none_value(self):
        from fused_memory.services.episode_identity import (
            is_priority_override_reserve_now_fact,
        )
        assert is_priority_override_reserve_now_fact(None) is False  # type: ignore[arg-type]


class TestIsPriorityOverrideScalarFact:
    """Module-level is_priority_override_scalar_fact combinator: True when
    either the TTL or reserve_now sibling matcher matches (task 2351)."""

    def test_ttl_fact_matches(self):
        from fused_memory.services.episode_identity import is_priority_override_scalar_fact
        assert is_priority_override_scalar_fact(
            'Task 2265 has priority override TTL of 10800 seconds'
        ) is True

    def test_reserve_now_fact_matches(self):
        from fused_memory.services.episode_identity import is_priority_override_scalar_fact
        assert is_priority_override_scalar_fact(
            'Task 3001 has priority override reserve_now enabled'
        ) is True

    def test_other_override_sub_attribute_is_false(self):
        from fused_memory.services.episode_identity import is_priority_override_scalar_fact
        assert is_priority_override_scalar_fact(
            'Task 3001 priority override boost_tier set to high'
        ) is False

    def test_unrelated_fact_is_false(self):
        from fused_memory.services.episode_identity import is_priority_override_scalar_fact
        assert is_priority_override_scalar_fact('Task 562 reached status done') is False

    def test_none_value(self):
        from fused_memory.services.episode_identity import is_priority_override_scalar_fact
        assert is_priority_override_scalar_fact(None) is False  # type: ignore[arg-type]
