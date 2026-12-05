"""EpisodeIdentityReconciler: the nine identity passes behind run() (services/episode_identity.py)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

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
    ReferentRepair,
    RepairOutcome,
)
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
                edge_uuid='e-1', which_end='source', outcome='partially-repaired',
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
        assert run.await_args.args == (result,)
        assert run.await_args.kwargs['group_id'] == GROUP
        assert run.await_args.kwargs['content'] == 'Alpha uses Beta'
