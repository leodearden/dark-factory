"""Tests for the memory service — unit tests with mocked backends."""

import asyncio
import json
import logging
import types
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import httpx
import pytest
from _fm_helpers import (
    _make_rate_limit_error,
    make_insufficient_quota_error,
    make_transient_rate_limit_error,
    wrap_like_graphiti,
)
from _mem0_record_shapes import mem0_record
from _qdrant_responses import missing_collection_404
from _queued_write_fixtures import (
    enqueued,
    envelope,
    episode_write,
    graphiti_memory_write,
    mem0_fact,
    queued,
)
from qdrant_client.http.exceptions import UnexpectedResponse
from shared.project_layout import KNOWN_PROJECT_ROOTS_ENV, escalation_queue_dir

from fused_memory.backends.falkor_server_settings import FalkorServerSettings
from fused_memory.config.schema import TaskmasterConfig
from fused_memory.middleware import dead_letter_escalator
from fused_memory.middleware import mem0_update_storm_escalator as storm_mod
from fused_memory.models.enums import MemoryCategory, SourceStore
from fused_memory.models.memory import render_add_memory_message
from fused_memory.models.scope import Scope, resolve_project_id_for_root
from fused_memory.services import memory_service
from fused_memory.services.memory_service import (
    MemoryService,
    ReferentRepairStats,
    _is_rate_limit_or_quota_error,
    _serialize_temporal,
    metadata_row_text,
)
from fused_memory.services.plan_route import PlanRouteSnapshot, PlanRouteStateName
from fused_memory.services.queued_writes import (
    QueueCallback,
    QueuedEpisodeWrite,
    QueuedGraphitiMemoryWrite,
    QueuedMem0Add,
    QueuedMem0Fact,
)
from fused_memory.services.write_journal import Mem0IntentStatus
from fused_memory.utils.referent_verification import ReferentStats

# A realistic stored Qdrant point payload: the mem0-owned keys mem0's own
# _update_memory recomputes-or-restores, plus this record's CUSTOM provenance
# keys (the ones a naive content amend silently destroys).
#
# 'category' is deliberately present: EVERY mem0 record carries it (both
# add_memory and add_system_record stamp it from the resolved MemoryCategory),
# and Mem0Backend.search pushes it down to Qdrant as a payload filter. A
# fixture that omitted it would model an unreal record and leave every
# replace-mode test blind to a delta that drops the key.
DEFAULT_POINT_PAYLOAD = {
    'data': 'original content',
    'hash': 'abc123hash',
    'created_at': '2026-01-01T00:00:00+00:00',
    'updated_at': '2026-01-02T00:00:00+00:00',
    'user_id': 'testproject',
    'category': 'observations_and_summaries',
    'kind': 'canonical',
    'src_project': 'dark_factory',
    'topic': 'docs-prd-landing',
}


_MATCHING_SERVER_SETTINGS = FalkorServerSettings(
    expected_graph_timeout_ms=30000, graph_timeout_ms=30000, appendonly='yes',
)


@pytest.fixture
def service(mock_config, build_memory_service):
    """MemoryService with mocked backends (no real DB needed)."""
    return _mocked_service(mock_config, build_memory_service)


def _mocked_service(config, build_memory_service) -> MemoryService:
    """Build a MemoryService over *config* with mocked backends.

    The ``service`` fixture's body, callable from a test body so a test can
    set the environment BEFORE the service is constructed.
    """
    svc = build_memory_service(config, graphiti=MagicMock(), mem0=MagicMock())
    _configure_mocked_backends(svc)
    return svc


def _mocked_service_with_env_seed(config) -> MemoryService:
    """The mocked service built by a bare ``MemoryService(config)``.

    Keeps the constructor's DASHBOARD_KNOWN_PROJECT_ROOTS seed, which the
    ``build_memory_service`` factory overwrites.
    """
    svc = MemoryService(config)
    svc.graphiti = MagicMock()
    svc.mem0 = MagicMock()
    _configure_mocked_backends(svc)
    return svc


def _configure_mocked_backends(svc) -> None:
    """Give the MagicMock ``svc.graphiti`` / ``svc.mem0`` their async surfaces."""
    from _fm_helpers import install_identity_mocks

    svc.graphiti.search = AsyncMock(return_value=[])
    svc.graphiti.search_nodes = AsyncMock(return_value=[])
    svc.graphiti.retrieve_episodes = AsyncMock(return_value=[])
    svc.graphiti.add_episode = AsyncMock(return_value=None)
    svc.graphiti.remove_episode = AsyncMock()
    svc.graphiti.remove_edge = AsyncMock()
    svc.graphiti.update_edge = AsyncMock(
        return_value={'uuid': 'test-uuid', 'fact': 'updated', 'refreshed_nodes': []}
    )
    svc.graphiti.get_edge_text = AsyncMock(return_value=('edge-name', 'updated'))
    svc.graphiti.get_edge_invalid_at = AsyncMock(return_value=None)
    svc.graphiti._require_client = MagicMock()
    svc.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])
    svc.graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
    svc.graphiti.get_node_names_by_uuids = AsyncMock(return_value={})
    svc.graphiti.read_server_settings = AsyncMock(return_value=_MATCHING_SERVER_SETTINGS)
    install_identity_mocks(svc.graphiti)

    svc.mem0.search = AsyncMock(return_value={'results': []})
    svc.mem0.add = AsyncMock(return_value={'results': [{'id': 'mem0-1'}]})
    svc.mem0.get_all = AsyncMock(return_value={'results': []})
    svc.mem0.delete = AsyncMock(return_value={'message': 'deleted'})
    # In-place update surface (task 3088). Without these the service's
    # update_memory path would reach bare non-awaitable MagicMocks and fail
    # with a confusing TypeError instead of a clean assertion.
    svc.mem0.update = AsyncMock(return_value={'message': 'Memory updated successfully!'})
    svc.mem0.set_payload = AsyncMock(return_value=True)
    svc.mem0.delete_payload = AsyncMock(return_value=True)
    svc.mem0.overwrite_payload = AsyncMock(return_value=True)
    # Default read payload carries BOTH mem0-owned keys and custom provenance
    # keys, so the preservation assertions have something to preserve.
    svc.mem0.get_point_by_id = AsyncMock(return_value=dict(DEFAULT_POINT_PAYLOAD))
    # REQUIRED SETUP, not decoration — do not delete.  TWO independent
    # consumers need this deterministic read surface, which is why the
    # defaults are shared:
    #
    #  * leaf ε (task 3198) — `svc.mem0` is a bare MagicMock, so the
    #    canonical-uniqueness re-check at
    #    `_apply_memory_metadata_validation` would hit
    #    `await svc.mem0.count_by_metadata(...)` → `TypeError: object
    #    MagicMock can't be used in 'await' expression`, breaking
    #    already-green tests that merely write `canonical: True` (e.g.
    #    TestMemoryMetadataValidationAtSeam::test_valid_metadata_round_trips_to_the_backend).
    #  * leaf δ (task 3197) — `delete_memory`'s child gate awaits
    #    `count_by_metadata` on EVERY mem0 delete, so without this every
    #    pre-existing delete test would fail the same confusing way.
    #
    # `0` / `[]` are the correct default for both: "no incumbent" for ε, and
    # CHILDLESS for δ — which also models the live corpus leaf α measured
    # (`metadata.parent_id` has zero footprint, so no existing record has
    # children).  `_mm_set_canonical_incumbent` and the child-gate tests
    # override them per-test.
    svc.mem0.count_by_metadata = AsyncMock(return_value=0)
    svc.mem0.scroll_by_metadata = AsyncMock(return_value=[])

    # Mock durable queue, not yet started
    svc.durable_queue = MagicMock()
    svc.durable_queue.started = False
    svc.durable_queue.enqueue = AsyncMock(return_value=1)
    svc.durable_queue.enqueue_batch = AsyncMock(return_value=[1, 2, 3])
    svc.durable_queue.get_stats = AsyncMock(return_value={'counts': {}, 'oldest_pending_age_seconds': None})
    svc.durable_queue.replay_dead = AsyncMock(return_value=0)
    svc.durable_queue.close = AsyncMock()


def _mem0_add_journal() -> MagicMock:
    """A write-journal double covering every call a Mem0 write leg makes."""
    journal = MagicMock()
    journal.log_write_op = AsyncMock()
    journal.log_backend_op = AsyncMock()
    journal.log_mem0_intent = AsyncMock()
    journal.resolve_mem0_intent = AsyncMock()
    return journal


class TestScope:
    def test_graphiti_group_id(self):
        scope = Scope(project_id='myproject')
        assert scope.graphiti_group_id == 'myproject'

    def test_mem0_collection_name(self):
        scope = Scope(project_id='myproject')
        assert scope.mem0_collection_name('fused') == 'fused_myproject'

    def test_mem0_user_id(self):
        scope = Scope(project_id='myproject')
        assert scope.mem0_user_id == 'myproject'


class TestAddMemory:
    @pytest.mark.asyncio
    async def test_graphiti_primary_enqueued(self, service):
        result = await service.add_memory(
            content='The auth service depends on Redis',
            category='entities_and_relations',
            project_id='test',
        )
        assert SourceStore.graphiti in result.stores_queued
        assert SourceStore.graphiti not in result.stores_written
        assert result.category == MemoryCategory.entities_and_relations
        # Graphiti write goes through durable queue, not directly
        service.durable_queue.enqueue.assert_called_once()
        service.graphiti.add_episode.assert_not_called()

    @pytest.mark.asyncio
    async def test_mem0_primary_category(self, service):
        result = await service.add_memory(
            content='Always use type hints in Python code',
            category='preferences_and_norms',
            project_id='test',
        )
        assert SourceStore.mem0 in result.stores_written
        assert result.category == MemoryCategory.preferences_and_norms
        # Mem0 is now a direct synchronous call — NOT enqueued
        service.mem0.add.assert_called_once()
        service.durable_queue.enqueue.assert_not_called()

    @pytest.mark.asyncio
    async def test_dual_write(self, service):
        result = await service.add_memory(
            content='We decided to use PostgreSQL for its JSON support',
            category='decisions_and_rationale',
            project_id='test',
            dual_write=True,
        )
        assert SourceStore.graphiti in result.stores_queued
        assert SourceStore.graphiti not in result.stores_written
        assert SourceStore.mem0 in result.stores_written
        # Graphiti still goes through the durable queue; Mem0 is now a direct call
        assert service.durable_queue.enqueue.call_count == 1
        values = [value for value, _ in enqueued(service.durable_queue.enqueue)]
        assert [type(v) for v in values] == [QueuedGraphitiMemoryWrite]
        service.mem0.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_dual_write_returns_mem0_memory_ids(self, service):
        """dual_write=True must still return Mem0 memory_ids synchronously."""
        result = await service.add_memory(
            content='We decided to use PostgreSQL for its JSON support',
            category='decisions_and_rationale',
            project_id='test',
            dual_write=True,
        )
        assert result.memory_ids == ['mem0-1'], (
            f'Expected memory_ids=[\'mem0-1\'] for dual_write, got {result.memory_ids!r}'
        )
        assert SourceStore.graphiti in result.stores_queued
        assert SourceStore.graphiti not in result.stores_written
        assert SourceStore.mem0 in result.stores_written

    @pytest.mark.asyncio
    async def test_auto_classification(self, service):
        result = await service.add_memory(
            content='The payment gateway depends on the billing API',
            project_id='test',
        )
        # Should auto-classify — with heuristic-only config, entities_and_relations
        assert result.category is not None

    @pytest.mark.asyncio
    async def test_mem0_primary_returns_memory_ids(self, service):
        """add_memory must return the server-assigned Mem0 IDs synchronously.

        The fixture has svc.mem0.add returning {'results': [{'id': 'mem0-1'}]}.
        After the fix (direct synchronous call instead of durable-queue enqueue),
        result.memory_ids must be ['mem0-1'].
        """
        result = await service.add_memory(
            content='Always use type hints',
            category='preferences_and_norms',
            project_id='test',
        )
        assert result.memory_ids == ['mem0-1'], (
            f'Expected memory_ids=[\'mem0-1\'], got {result.memory_ids!r}. '
            'The Mem0 write path must be synchronous so IDs are available to the caller.'
        )

    @pytest.mark.asyncio
    async def test_mem0_add_called_with_scope(self, service):
        """mem0.add must be called with correct scope and metadata kwargs."""
        from fused_memory.models.scope import Scope

        await service.add_memory(
            content='Always use type hints',
            category='preferences_and_norms',
            project_id='test',
            agent_id='a1',
            session_id='s1',
        )

        service.mem0.add.assert_called_once()
        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['content'] == 'Always use type hints'
        scope: Scope = call_kwargs['scope']
        assert scope.project_id == 'test'
        assert scope.agent_id == 'a1'
        assert scope.session_id == 's1'

    @pytest.mark.asyncio
    async def test_int_task_id_normalized_to_str(self, service):
        """metadata.task_id must persist as str even when passed as int (task 2620).

        count_memories_by_metadata/get_memories_by_metadata filters are
        exact-match on the string form — an int-typed task_id silently
        false-negatives against that convention (e.g. the stage2_suppress
        completion-guard gate), so add_memory must normalize at the write
        boundary regardless of what type a caller passes.
        """
        await service.add_memory(
            content='STAGE 2 SUPPRESS task_id=2614',
            category='observations_and_summaries',
            project_id='test',
            metadata={'task_id': 2614, 'stage2_suppress': True},
        )

        service.mem0.add.assert_called_once()
        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['task_id'] == '2614'
        assert isinstance(call_kwargs['metadata']['task_id'], str)

    @pytest.mark.asyncio
    async def test_str_task_id_unaffected(self, service):
        """An already-string task_id passes through unchanged (task 2620)."""
        await service.add_memory(
            content='STAGE 2 SUPPRESS task_id=2614',
            category='observations_and_summaries',
            project_id='test',
            metadata={'task_id': '2614', 'stage2_suppress': True},
        )

        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['task_id'] == '2614'
        assert isinstance(call_kwargs['metadata']['task_id'], str)

    @pytest.mark.asyncio
    async def test_missing_task_id_unaffected(self, service):
        """metadata with no task_id key is unaffected (task 2620)."""
        await service.add_memory(
            content='Always use type hints',
            category='preferences_and_norms',
            project_id='test',
            metadata={'other_key': 'value'},
        )

        call_kwargs = service.mem0.add.call_args[1]
        assert 'task_id' not in call_kwargs['metadata']
        metadata = call_kwargs['metadata']
        assert metadata.get('category') == 'preferences_and_norms'

    @pytest.mark.asyncio
    async def test_mem0_direct_error_surfaced_in_response(self, service):
        """Mem0 direct-call errors must appear in the response message."""
        service.mem0.add = AsyncMock(
            side_effect=RuntimeError('qdrant write failed')
        )

        result = await service.add_memory(
            content='Always use type hints',
            category='preferences_and_norms',
            project_id='test',
        )

        assert 'mem0_error' in result.message, (
            f'Expected mem0_error in response message, got: {result.message!r}'
        )

    @pytest.mark.asyncio
    async def test_success_false_when_only_targeted_store_fails(self, service):
        """success must be False when the only targeted store's direct call fails.

        For a Mem0-only write (preferences_and_norms), if mem0.add raises,
        _graphiti_error is None and _mem0_error is set.
        """
        service.mem0.add = AsyncMock(
            side_effect=ValueError('qdrant unreachable')
        )
        mock_journal = MagicMock()
        mock_journal.log_write_op = AsyncMock()
        mock_journal.log_mem0_intent = AsyncMock()
        mock_journal.resolve_mem0_intent = AsyncMock()
        service._write_journal = mock_journal

        await service.add_memory(
            content='Always use type hints',
            category='preferences_and_norms',
            project_id='test',
        )

        mock_journal.log_write_op.assert_called_once()
        call_kwargs = mock_journal.log_write_op.call_args[1]
        assert call_kwargs['success'] is False, (
            'Expected success=False when the only targeted store (Mem0) enqueue fails, '
            f'but got success={call_kwargs["success"]}'
        )

    @pytest.mark.asyncio
    async def test_memory_ids_logged_to_write_journal(self, service):
        """write_journal.log_write_op result_summary must contain the real memory_ids."""
        mock_journal = MagicMock()
        mock_journal.log_write_op = AsyncMock()
        mock_journal.log_backend_op = AsyncMock()
        mock_journal.log_mem0_intent = AsyncMock()
        mock_journal.resolve_mem0_intent = AsyncMock()
        service._write_journal = mock_journal

        await service.add_memory(
            content='Always use type hints',
            category='preferences_and_norms',
            project_id='test',
        )

        mock_journal.log_write_op.assert_called_once()
        call_kwargs = mock_journal.log_write_op.call_args[1]
        assert call_kwargs['result_summary']['memory_ids'] == ['mem0-1'], (
            f'Expected memory_ids=[\'mem0-1\'] in write journal, '
            f'got {call_kwargs["result_summary"]["memory_ids"]!r}'
        )

    @pytest.mark.asyncio
    async def test_memory_ids_emitted_in_reconciliation_event(self, service):
        """ReconciliationEvent payload must include the real memory_ids."""
        pushed_events: list = []

        class FakeBuffer:
            async def push(self, event):
                pushed_events.append(event)

        service.set_event_buffer(FakeBuffer())

        await service.add_memory(
            content='Always use type hints',
            category='preferences_and_norms',
            project_id='test',
        )

        assert len(pushed_events) == 1, f'Expected 1 event, got {len(pushed_events)}'
        event = pushed_events[0]
        assert event.payload['memory_ids'] == ['mem0-1'], (
            f'Expected memory_ids=[\'mem0-1\'] in reconciliation event, '
            f'got {event.payload["memory_ids"]!r}'
        )

    @pytest.mark.asyncio
    async def test_mem0_add_empty_result_logs_warning(self, service, caplog):
        """task 1974: a mem0.add call that returns {'results': []} WITHOUT
        raising is a silent dedup/no-op drop — the exact failure mode that
        made Stage 2's cycle_summary write go fully absent with no trace.
        add_memory() still does not raise, but the drop is no longer silent:
        it is logged as a WARNING, and the response does not claim mem0 as
        written.
        """
        service.mem0.add = AsyncMock(return_value={'results': []})

        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            result = await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='dark_factory',
                metadata={
                    'kind': 'cycle_summary',
                    'stage': 'task_knowledge_sync',
                    'run_id': 'run-x',
                },
                causation_id='run-x',
            )

        assert result.memory_ids == [], (
            f'Expected memory_ids=[] for an empty mem0 result, got {result.memory_ids!r}'
        )
        assert SourceStore.mem0 not in result.stores_written, (
            'stores_written must not claim mem0 when Mem0 returned no id — '
            'nothing was written.'
        )

        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warning_records) == 1, (
            f'Expected exactly 1 WARNING for the silent empty-result drop, '
            f'got {len(warning_records)}: {[r.message for r in warning_records]}'
        )
        record = warning_records[0]
        message = record.message.lower()
        assert 'mem0' in message and ('empty' in message or 'zero' in message), (
            f'Expected the WARNING to identify a silent mem0 empty-result drop, '
            f'got: {record.message!r}'
        )
        assert record.kind == 'cycle_summary'
        assert record.category == 'observations_and_summaries'
        assert record.causation_id == 'run-x'
        assert record.project_id == 'dark_factory'

    @pytest.mark.asyncio
    async def test_mem0_add_nonempty_result_no_empty_result_warning(self, service, caplog):
        """The happy path (fixture default, non-empty mem0 result) must NOT
        trigger the empty-result WARNING — no happy-path false positives."""
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            result = await service.add_memory(
                content='Always use type hints in Python code',
                category='observations_and_summaries',
                project_id='dark_factory',
                metadata={
                    'kind': 'cycle_summary',
                    'stage': 'task_knowledge_sync',
                    'run_id': 'run-y',
                },
                causation_id='run-y',
            )

        assert result.memory_ids == ['mem0-1']
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == [], (
            f'Expected no WARNING on the happy path, got: '
            f'{[r.message for r in warning_records]}'
        )

    @pytest.mark.asyncio
    async def test_mem0_add_empty_result_warning_gated_on_infer_pin(
        self, service, caplog, monkeypatch
    ):
        """The empty-result WARNING is only meaningful while Mem0Backend.add()
        pins infer=False (a successful write always returns exactly one
        result). It is gated on `_MEM0_ADD_INFER_PINNED_FALSE` so that if the
        pin is ever lifted or made configurable, flipping that one constant
        silences the warning instead of it becoming a recurring,
        non-actionable log line for a legitimate infer-driven no-op."""
        monkeypatch.setattr(memory_service, '_MEM0_ADD_INFER_PINNED_FALSE', False)
        service.mem0.add = AsyncMock(return_value={'results': []})
        mock_journal = _mem0_add_journal()
        service.set_write_journal(mock_journal)

        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            result = await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='dark_factory',
                metadata={
                    'kind': 'cycle_summary',
                    'stage': 'task_knowledge_sync',
                    'run_id': 'run-x',
                },
                causation_id='run-x',
            )

        # Nothing was written whatever the pin, so mem0 is never claimed. With
        # the pin lifted a zero-id return is a legitimate no-op: no anomaly is
        # reported and the intent completes.
        assert result.memory_ids == []
        assert SourceStore.mem0 not in result.stores_written
        assert 'empty_result' not in result.message
        mock_journal.resolve_mem0_intent.assert_awaited_once_with(
            ANY, Mem0IntentStatus.COMPLETED
        )

        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == [], (
            f'Expected no WARNING once the infer=False pin no longer holds, got: '
            f'{[r.message for r in warning_records]}'
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            'backend_mock_kwargs',
            'expected_stores',
            'expected_message_notes',
            'expected_journal_error',
        ),
        [
            pytest.param(
                {'return_value': {'results': [{'id': 'mem0-1'}]}},
                [SourceStore.mem0],
                {},
                None,
                id='landed',
            ),
            pytest.param(
                {'side_effect': RuntimeError('qdrant down')},
                [],
                {'mem0_error': 'qdrant down'},
                'qdrant down',
                id='raised',
            ),
            pytest.param(
                {'return_value': {'results': []}},
                [],
                {'mem0_empty_result': 'empty_result: mem0 add returned zero memory_ids'},
                'empty_result: mem0 add returned zero memory_ids',
                id='zero_ids',
            ),
        ],
    )
    async def test_stores_written_and_journal_stores_reflect_mem0_outcome(
        self,
        service,
        backend_mock_kwargs,
        expected_stores,
        expected_message_notes,
        expected_journal_error,
    ):
        """add_memory says mem0 was written — in the response, the journal and
        the message — only when Mem0 actually returned an id, and names every
        failure, a silent zero-id drop included."""
        service.mem0.add = AsyncMock(**backend_mock_kwargs)
        mock_journal = _mem0_add_journal()
        service.set_write_journal(mock_journal)

        result = await service.add_memory(
            content='cycle summary',
            category='observations_and_summaries',
            project_id='dark_factory',
            causation_id='c1',
        )

        expected_store_values = [s.value for s in expected_stores]
        assert result.stores_written == expected_stores
        journal_kwargs = mock_journal.log_write_op.call_args[1]
        assert journal_kwargs['result_summary']['stores'] == expected_store_values
        assert journal_kwargs['result_summary']['stores_queued'] == []
        assert journal_kwargs['success'] is (expected_journal_error is None)
        assert journal_kwargs['error'] == expected_journal_error
        assert result.message == render_add_memory_message(
            stores_written=expected_stores, **expected_message_notes
        )
        for error_text in expected_message_notes.values():
            assert error_text in result.message

    @pytest.mark.asyncio
    async def test_dual_write_zero_ids_claims_graphiti_alone_and_names_the_drop(
        self, service
    ):
        """A landed Graphiti leg does not mask a zero-id Mem0 leg: the write
        claims graphiti alone, and the journal and the message both name the
        Mem0 drop."""
        service.mem0.add = AsyncMock(return_value={'results': []})
        mock_journal = _mem0_add_journal()
        service.set_write_journal(mock_journal)

        result = await service.add_memory(
            content='We decided to use PostgreSQL for its JSON support',
            category='decisions_and_rationale',
            project_id='dark_factory',
            dual_write=True,
            causation_id='c1',
        )

        service.durable_queue.enqueue.assert_awaited_once()
        assert result.stores_written == []
        assert result.stores_queued == [SourceStore.graphiti]
        journal_kwargs = mock_journal.log_write_op.call_args[1]
        assert journal_kwargs['result_summary']['stores'] == []
        assert journal_kwargs['result_summary']['stores_queued'] == ['graphiti']
        assert journal_kwargs['success'] is False
        assert journal_kwargs['error'] == 'empty_result: mem0 add returned zero memory_ids'
        assert result.message == render_add_memory_message(
            stores_written=[],
            stores_queued=[SourceStore.graphiti],
            mem0_empty_result='empty_result: mem0 add returned zero memory_ids',
        )
        assert 'empty_result: mem0 add returned zero memory_ids' in result.message

    @pytest.mark.asyncio
    async def test_a_failed_graphiti_enqueue_appears_in_no_store_list(self, service):
        service.durable_queue.enqueue = AsyncMock(side_effect=RuntimeError('queue down'))
        mock_journal = _mem0_add_journal()
        service.set_write_journal(mock_journal)

        result = await service.add_memory(
            content='The auth service depends on Redis',
            category='entities_and_relations',
            project_id='dark_factory',
            causation_id='c1',
        )

        assert SourceStore.graphiti not in result.stores_written
        assert SourceStore.graphiti not in result.stores_queued
        assert SourceStore.graphiti not in result.stores_pending_retry
        assert '[graphiti_error: RuntimeError: queue down]' in result.message
        assert mock_journal.log_write_op.call_args[1]['success'] is False

    @pytest.mark.asyncio
    async def test_a_dual_write_whose_both_legs_fail_keeps_both_error_texts(self, service):
        service.durable_queue.enqueue = AsyncMock(side_effect=RuntimeError('queue down'))
        service.mem0.add = AsyncMock(side_effect=RuntimeError('qdrant down'))
        service.set_write_journal(_mem0_add_journal())

        result = await service.add_memory(
            content='We decided to use PostgreSQL for its JSON support',
            category='decisions_and_rationale',
            project_id='dark_factory',
            dual_write=True,
            causation_id='c1',
        )

        assert result.stores_written == []
        assert result.stores_queued == []
        assert result.stores_pending_retry == []
        assert '[graphiti_error: RuntimeError: queue down]' in result.message
        assert '[mem0_error: qdrant down]' in result.message


class TestAddSystemRecord:
    """MemoryService.add_system_record — dedup-exempt, Mem0-only (task 2222 / W5-δ)."""

    @pytest.mark.asyncio
    async def test_calls_dedup_exempt_backend_method_not_general_add(self, service):
        """Must go through mem0.add_system_record, never mem0.add."""
        service.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})

        await service.add_system_record(
            content='cycle summary',
            project_id='dark_factory',
            agent_id='recon-stage-task_knowledge_sync',
            category='observations_and_summaries',
            metadata={'kind': 'cycle_summary', 'run_id': 'r1'},
            causation_id='c1',
        )

        service.mem0.add_system_record.assert_awaited_once()
        service.mem0.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_stamps_category_into_backend_metadata(self, service):
        service.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})

        await service.add_system_record(
            content='cycle summary',
            project_id='dark_factory',
            agent_id='recon-stage-task_knowledge_sync',
            category='observations_and_summaries',
            metadata={'kind': 'cycle_summary', 'run_id': 'r1'},
            causation_id='c1',
        )

        assert service.mem0.add_system_record.await_args is not None
        call_kwargs = service.mem0.add_system_record.await_args.kwargs
        assert call_kwargs['content'] == 'cycle summary'
        assert call_kwargs['metadata']['category'] == 'observations_and_summaries'
        # Caller-supplied metadata keys must survive alongside the stamped category.
        assert call_kwargs['metadata']['kind'] == 'cycle_summary'
        assert call_kwargs['metadata']['run_id'] == 'r1'
        assert call_kwargs['scope'].project_id == 'dark_factory'
        assert call_kwargs['scope'].agent_id == 'recon-stage-task_knowledge_sync'

    @pytest.mark.asyncio
    async def test_returns_mem0_only_add_memory_response(self, service):
        """Response shape: memory_ids from mem0, stores_written=[mem0] only, category resolved."""
        service.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})

        result = await service.add_system_record(
            content='cycle summary',
            project_id='dark_factory',
            agent_id='recon-stage-task_knowledge_sync',
            category='observations_and_summaries',
            metadata={'kind': 'cycle_summary', 'run_id': 'r1'},
            causation_id='c1',
        )

        assert result.memory_ids == ['sys-1']
        assert result.stores_written == [SourceStore.mem0]
        assert result.category == MemoryCategory.observations_and_summaries

    @pytest.mark.asyncio
    async def test_never_routes_to_graphiti(self, service):
        """No Graphiti enqueue, regardless of category — Mem0-only by design."""
        service.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})

        await service.add_system_record(
            content='cycle summary',
            project_id='dark_factory',
            agent_id='recon-stage-task_knowledge_sync',
            category='observations_and_summaries',
            metadata={'kind': 'cycle_summary', 'run_id': 'r1'},
            causation_id='c1',
        )

        service.durable_queue.enqueue.assert_not_called()

    # -- Amendment (task 2222 review): same cycle_summary tagging as add_memory --

    @pytest.mark.asyncio
    async def test_recon_pool_inferred_for_cycle_summary(self, service):
        """A known stage must get the matching recon_pool auto-tagged (task 2077 parity)."""
        service.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})

        await service.add_system_record(
            content='cycle summary',
            project_id='dark_factory',
            agent_id='recon-stage-task_knowledge_sync',
            category='observations_and_summaries',
            metadata={'kind': 'cycle_summary', 'stage': 'task_knowledge_sync', 'run_id': 'r1'},
            causation_id='c1',
        )

        assert service.mem0.add_system_record.await_args is not None
        call_kwargs = service.mem0.add_system_record.await_args.kwargs
        assert call_kwargs['metadata']['recon_pool'] == 'stage2_cycle_summary'

    @pytest.mark.asyncio
    async def test_run_id_backfilled_from_causation_id(self, service):
        """A dropped run_id must be backfilled from causation_id (task 2109 parity)."""
        service.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})

        await service.add_system_record(
            content='cycle summary',
            project_id='dark_factory',
            agent_id='recon-stage-task_knowledge_sync',
            category='observations_and_summaries',
            metadata={'kind': 'cycle_summary', 'stage': 'task_knowledge_sync'},
            causation_id='c-xyz',
        )

        assert service.mem0.add_system_record.await_args is not None
        call_kwargs = service.mem0.add_system_record.await_args.kwargs
        assert call_kwargs['metadata']['run_id'] == 'c-xyz'

    @pytest.mark.asyncio
    async def test_missing_stage_logs_warning(self, service, caplog):
        """A cycle_summary write with no resolvable stage must still warn (task 2094/2109 parity)."""
        service.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})

        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_system_record(
                content='cycle summary',
                project_id='dark_factory',
                agent_id='recon-stage-task_knowledge_sync',
                category='observations_and_summaries',
                metadata={'kind': 'cycle_summary', 'run_id': 'r1'},
                causation_id='c1',
            )

        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warning_records) == 1, (
            f'Expected exactly 1 WARNING for a cycle_summary with missing stage, '
            f'got {len(warning_records)}: {[r.message for r in warning_records]}'
        )
        message = warning_records[0].message.lower()
        assert 'cycle_summary' in message and 'stage' in message

    # -- Amendment (task 2222 review): empty mem0 result must not journal success=True --

    @pytest.mark.asyncio
    async def test_empty_result_logs_warning_and_journals_failure(self, service, caplog):
        """An empty mem0 result is always a silent-drop anomaly under the hard-pinned
        infer=False (never inherited from the general add() pin), so it must be
        both logged as a WARNING and journaled as success=False — never a silent,
        unconditional success on the guaranteed-persistence system-write path."""
        service.mem0.add_system_record = AsyncMock(return_value={'results': []})
        mock_journal = _mem0_add_journal()
        service.set_write_journal(mock_journal)

        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            result = await service.add_system_record(
                content='cycle summary',
                project_id='dark_factory',
                agent_id='recon-stage-task_knowledge_sync',
                category='observations_and_summaries',
                metadata={'kind': 'cycle_summary', 'stage': 'task_knowledge_sync', 'run_id': 'r1'},
                causation_id='c1',
            )

        assert result.memory_ids == []

        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warning_records) == 1, (
            f'Expected exactly 1 WARNING for the silent empty-result drop, '
            f'got {len(warning_records)}: {[r.message for r in warning_records]}'
        )
        message = warning_records[0].message.lower()
        assert 'mem0' in message and ('empty' in message or 'zero' in message)

        mock_journal.log_write_op.assert_called_once()
        call_kwargs = mock_journal.log_write_op.call_args[1]
        assert call_kwargs['success'] is False, (
            f'Expected success=False when mem0 add_system_record returns zero ids, '
            f'got success={call_kwargs["success"]}'
        )
        assert call_kwargs['error'], 'Expected a non-empty error diagnostic on the journal entry'

    @pytest.mark.asyncio
    async def test_nonempty_result_journals_success_no_warning(self, service, caplog):
        """The happy path (non-empty mem0 result) must journal success=True with no warning."""
        service.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})
        mock_journal = _mem0_add_journal()
        service.set_write_journal(mock_journal)

        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_system_record(
                content='cycle summary',
                project_id='dark_factory',
                agent_id='recon-stage-task_knowledge_sync',
                category='observations_and_summaries',
                metadata={'kind': 'cycle_summary', 'stage': 'task_knowledge_sync', 'run_id': 'r1'},
                causation_id='c1',
            )

        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == []

        mock_journal.log_write_op.assert_called_once()
        call_kwargs = mock_journal.log_write_op.call_args[1]
        assert call_kwargs['success'] is True
        assert call_kwargs['error'] is None

    # -- Task 4045: stores_written must reflect the Mem0 outcome --

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('backend_mock_kwargs', 'expected_stores', 'expected_message_notes'),
        [
            pytest.param(
                {'return_value': {'results': [{'id': 'sys-1'}]}},
                [SourceStore.mem0],
                {},
                id='landed',
            ),
            pytest.param(
                {'side_effect': RuntimeError('qdrant down')},
                [],
                {'mem0_error': 'qdrant down'},
                id='raised',
            ),
            pytest.param(
                {'return_value': {'results': []}},
                [],
                {
                    'mem0_empty_result': (
                        'empty_result: mem0 add_system_record returned zero memory_ids'
                    ),
                },
                id='zero_ids',
            ),
        ],
    )
    async def test_stores_written_and_journal_stores_reflect_mem0_outcome(
        self, service, backend_mock_kwargs, expected_stores, expected_message_notes,
    ):
        """On the guaranteed-persistence system-write path, the response's
        stores_written and the journal's stores say mem0 only when Mem0
        actually returned an id, and every failure is named in the message
        itself (task 4045)."""
        service.mem0.add_system_record = AsyncMock(**backend_mock_kwargs)
        mock_journal = _mem0_add_journal()
        service.set_write_journal(mock_journal)

        result = await service.add_system_record(
            content='cycle summary',
            project_id='dark_factory',
            agent_id='recon-stage-task_knowledge_sync',
            category='observations_and_summaries',
            metadata={'kind': 'cycle_summary', 'stage': 'task_knowledge_sync', 'run_id': 'r1'},
            causation_id='c1',
        )

        expected_store_values = [s.value for s in expected_stores]
        assert result.stores_written == expected_stores
        journal_kwargs = mock_journal.log_write_op.call_args[1]
        assert journal_kwargs['result_summary']['stores'] == expected_store_values
        assert result.message == render_add_memory_message(
            stores_written=expected_stores, **expected_message_notes
        )
        for error_text in expected_message_notes.values():
            assert error_text in result.message

    # -- Amendment (task 2620 review): same task_id normalization as add_memory --

    @pytest.mark.asyncio
    async def test_int_task_id_normalized_to_str(self, service):
        """metadata.task_id must persist as str even when passed as int (task 2620
        amendment). add_system_record shares add_memory's exact-match read filters
        (count_memories_by_metadata/get_memories_by_metadata), so a task_id-keyed
        system record must not silently miss its own gate just because it bypassed
        add_memory."""
        service.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})

        await service.add_system_record(
            content='cycle summary',
            project_id='dark_factory',
            agent_id='recon-stage-task_knowledge_sync',
            category='observations_and_summaries',
            metadata={'kind': 'cycle_summary', 'run_id': 'r1', 'task_id': 2614},
            causation_id='c1',
        )

        assert service.mem0.add_system_record.await_args is not None
        call_kwargs = service.mem0.add_system_record.await_args.kwargs
        assert call_kwargs['metadata']['task_id'] == '2614'
        assert isinstance(call_kwargs['metadata']['task_id'], str)

    @pytest.mark.asyncio
    async def test_str_task_id_unaffected_add_system_record(self, service):
        """An already-string task_id passes through unchanged (task 2620 amendment)."""
        service.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})

        await service.add_system_record(
            content='cycle summary',
            project_id='dark_factory',
            agent_id='recon-stage-task_knowledge_sync',
            category='observations_and_summaries',
            metadata={'kind': 'cycle_summary', 'run_id': 'r1', 'task_id': '2614'},
            causation_id='c1',
        )

        assert service.mem0.add_system_record.await_args is not None
        call_kwargs = service.mem0.add_system_record.await_args.kwargs
        assert call_kwargs['metadata']['task_id'] == '2614'
        assert isinstance(call_kwargs['metadata']['task_id'], str)


class TestAddEpisode:
    @pytest.mark.asyncio
    async def test_episode_enqueued(self, service):
        result = await service.add_episode(
            content='User discussed auth changes',
            project_id='test',
        )
        assert result.status == 'queued'
        assert result.episode_id is not None
        service.durable_queue.enqueue.assert_called_once()
        [(value, callback)] = enqueued(service.durable_queue.enqueue)
        assert isinstance(value, QueuedEpisodeWrite)
        assert callback == QueueCallback.DUAL_WRITE_EPISODE
        assert value.envelope.project_id == 'test'


class TestExecuteGraphitiWrite:
    @pytest.mark.asyncio
    async def test_none_uuid_passed_to_graphiti_backend(self, service):
        """The enqueue->execute path must reach graphiti.add_episode with uuid=None.

        Inverted from the old contract ("must forward uuid from payload to
        graphiti.add_episode", task 3561). uuid=None is the only value
        graphiti_core's CREATE branch accepts — any other value is read as
        "LOAD this existing episode" and raises NodeNotFoundError.
        """
        await service.add_episode(content='test content', project_id='test')
        [(value, _)] = enqueued(service.durable_queue.enqueue)

        await service._execute_graphiti_write(value)
        service.graphiti.add_episode.assert_called_once()
        call_kwargs = service.graphiti.add_episode.call_args[1]
        assert call_kwargs.get('uuid') is None

    @pytest.mark.asyncio
    async def test_missing_uuid_passes_none(self, service):
        """Legacy payloads without uuid should pass uuid=None without error."""
        payload = {
            'name': 'episode_legacy',
            'content': 'legacy content',
            'source': 'text',
            'group_id': 'test',
            'source_description': '',
        }
        await service._execute_graphiti_write(queued('add_episode', payload))
        service.graphiti.add_episode.assert_called_once()
        call_kwargs = service.graphiti.add_episode.call_args[1]
        assert call_kwargs.get('uuid') is None


class TestDurableWriteDispatcher:
    @pytest.mark.asyncio
    async def test_routes_episode_write_to_graphiti(self, service):
        await service._execute_durable_write(episode_write())
        service.graphiti.add_episode.assert_called_once()

    @pytest.mark.asyncio
    async def test_routes_graphiti_memory_write_to_graphiti(self, service):
        await service._execute_durable_write(graphiti_memory_write())
        service.graphiti.add_episode.assert_called_once()

    @pytest.mark.asyncio
    async def test_routes_mem0_add(self, service):
        await service._execute_durable_write(
            QueuedMem0Add(
                envelope=envelope(),
                content='Always use type hints',
                metadata={'category': 'preferences_and_norms'},
            )
        )
        service.mem0.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_routes_mem0_fact_to_classify_and_add(self, service):
        service._execute_mem0_classify_and_add = AsyncMock()
        fact = mem0_fact(fact_text='Always format with black')
        await service._execute_durable_write(fact)
        service._execute_mem0_classify_and_add.assert_awaited_once_with(fact)

    @pytest.mark.asyncio
    async def test_a_value_outside_the_union_raises_at_dispatch(self, service):
        class NotAQueuedWrite:
            def __repr__(self) -> str:
                return 'NotAQueuedWrite()'

        with pytest.raises(AssertionError, match='NotAQueuedWrite'):
            await service._execute_durable_write(NotAQueuedWrite())
        service.graphiti.add_episode.assert_not_called()
        service.mem0.add.assert_not_called()


def _enqueued_facts(enqueue_mock: AsyncMock) -> list[QueuedMem0Fact]:
    facts = []
    for value, callback in enqueued(enqueue_mock):
        assert isinstance(value, QueuedMem0Fact)
        assert callback is None
        facts.append(value)
    return facts


class TestDualWriteCallback:
    @pytest.mark.asyncio
    async def test_callback_enqueues_facts_as_batch(self, service):
        """_dual_write_callback should batch-enqueue extracted facts."""
        from _fm_helpers import MockAddEpisodeResult, MockEdge

        result = MockAddEpisodeResult(entity_edges=[
            MockEdge(fact='Redis uses port 6379'),
            MockEdge(fact='Auth service depends on Redis'),
        ])
        episode = episode_write(
            envelope=envelope(agent_id='test-agent', causation_id='caus-1'),
            unverified_claim=True,
        )
        await service._dual_write_callback(episode, result)

        service.durable_queue.enqueue_batch.assert_called_once()
        facts = _enqueued_facts(service.durable_queue.enqueue_batch)
        assert len(facts) == 2
        assert all(fact.envelope.group_id == 'mem0_test' for fact in facts)
        assert all(fact.envelope.causation_id == 'caus-1' for fact in facts)
        assert all(fact.envelope.agent_id == 'test-agent' for fact in facts)
        assert all(fact.unverified_claim for fact in facts)
        assert facts[0].fact_text == 'Redis uses port 6379'

    @pytest.mark.asyncio
    async def test_callback_no_edges_is_noop(self, service):
        """No entity_edges → no enqueue."""
        from _fm_helpers import MockAddEpisodeResult

        result = MockAddEpisodeResult(entity_edges=[])
        await service._dual_write_callback(episode_write(), result)
        service.durable_queue.enqueue_batch.assert_not_called()

    @pytest.mark.asyncio
    async def test_callback_none_result_is_noop(self, service):
        """None result → no enqueue."""
        await service._dual_write_callback(episode_write(), None)
        service.durable_queue.enqueue_batch.assert_not_called()


class TestDualWriteCallbackTemporalContext:
    """step-7: _dual_write_callback propagates temporal_context to Mem0 batch items."""

    @pytest.mark.asyncio
    async def test_temporal_context_planning_propagated(self, service):
        """When payload has temporal_context='planning', each batch item includes it."""
        from _fm_helpers import MockAddEpisodeResult, MockEdge

        result = MockAddEpisodeResult(entity_edges=[
            MockEdge(fact='CostStore extends AgentResult'),
        ])
        await service._dual_write_callback(
            episode_write(temporal_context='planning'), result
        )

        service.durable_queue.enqueue_batch.assert_called_once()
        [fact] = _enqueued_facts(service.durable_queue.enqueue_batch)
        assert fact.temporal_context == 'planning'

    @pytest.mark.asyncio
    async def test_no_temporal_context_absent_from_batch(self, service):
        """When temporal_context is absent in payload, it should NOT appear in batch items."""
        from _fm_helpers import MockAddEpisodeResult, MockEdge

        result = MockAddEpisodeResult(entity_edges=[
            MockEdge(fact='Auth depends on Redis'),
        ])
        await service._dual_write_callback(episode_write(), result)

        service.durable_queue.enqueue_batch.assert_called_once()
        [fact] = _enqueued_facts(service.durable_queue.enqueue_batch)
        assert fact.temporal_context is None


class TestExecuteMem0ClassifyAndAddPlanningMetadata:
    """step-9: _execute_mem0_classify_and_add adds planned=True to metadata when planning."""

    @pytest.mark.asyncio
    async def test_planning_temporal_context_adds_planned_metadata(self, service):
        """When payload has temporal_context='planning', metadata must include planned=True.

        Forces Mem0 routing via classifier mock to remove the vacuous-assertion risk.
        """
        from fused_memory.models.enums import MemoryCategory
        mock_classification = MagicMock()
        mock_classification.primary = MemoryCategory.preferences_and_norms
        mock_classification.secondary = None
        mock_classification.confidence = 0.95
        service.classifier.classify = AsyncMock(return_value=mock_classification)

        payload = {
            'fact_text': 'Always use type hints',
            'project_id': 'test',
            'temporal_context': 'planning',
        }
        await service._execute_mem0_classify_and_add(queued('mem0_classify_and_add', payload))

        # Unconditional assertion — classifier is forced to Mem0 so this must be called
        service.mem0.add.assert_called_once()
        call_kwargs = service.mem0.add.call_args[1]
        metadata = call_kwargs.get('metadata', {})
        assert metadata.get('planned') is True, (
            f'Expected planned=True in metadata, got: {metadata}'
        )

    @pytest.mark.asyncio
    async def test_no_temporal_context_no_planned_metadata(self, service):
        """Without temporal_context, planned key must not be in metadata.

        Forces Mem0 routing via classifier mock to remove the vacuous-assertion risk.
        """
        from fused_memory.models.enums import MemoryCategory
        mock_classification = MagicMock()
        mock_classification.primary = MemoryCategory.preferences_and_norms
        mock_classification.secondary = None
        mock_classification.confidence = 0.95
        service.classifier.classify = AsyncMock(return_value=mock_classification)

        payload = {
            'fact_text': 'Always use type hints',
            'project_id': 'test',
            # no temporal_context
        }
        await service._execute_mem0_classify_and_add(queued('mem0_classify_and_add', payload))

        # Unconditional assertion — classifier is forced to Mem0 so this must be called
        service.mem0.add.assert_called_once()
        call_kwargs = service.mem0.add.call_args[1]
        metadata = call_kwargs.get('metadata', {})
        assert 'planned' not in metadata, (
            f'Unexpected planned key in metadata: {metadata}'
        )

    @pytest.mark.asyncio
    async def test_planning_routed_to_mem0_is_tagged(self, service):
        """Specifically test a fact that should route to Mem0 gets planned=True."""
        # Preferences/norms always route to Mem0; patch classifier to force it
        from unittest.mock import AsyncMock, MagicMock

        from fused_memory.models.enums import MemoryCategory
        mock_classification = MagicMock()
        mock_classification.primary = MemoryCategory.preferences_and_norms
        mock_classification.secondary = None
        mock_classification.confidence = 0.95
        service.classifier.classify = AsyncMock(return_value=mock_classification)

        payload = {
            'fact_text': 'Always use type hints in Python',
            'project_id': 'test',
            'temporal_context': 'planning',
        }
        await service._execute_mem0_classify_and_add(queued('mem0_classify_and_add', payload))

        service.mem0.add.assert_called_once()
        call_kwargs = service.mem0.add.call_args[1]
        metadata = call_kwargs.get('metadata', {})
        assert metadata.get('planned') is True


class TestReplayFromStore:
    @pytest.mark.asyncio
    async def test_replay_enqueues_mem0_memories(self, service):
        service.mem0.get_all = AsyncMock(return_value={
            'results': [
                {'memory': 'fact one', 'metadata': {'category': 'temporal_facts'}},
                {'memory': 'fact two', 'metadata': {'category': 'entities_and_relations'}},
                {'memory': '', 'metadata': {}},  # empty — should be skipped
            ]
        })
        count = await service.replay_from_store(source_project_id='reify')
        assert count == 2  # empty one skipped
        service.durable_queue.enqueue_batch.assert_called_once()
        batch = enqueued(service.durable_queue.enqueue_batch)
        assert len(batch) == 2
        for value, callback in batch:
            assert isinstance(value, QueuedGraphitiMemoryWrite)
            assert callback == QueueCallback.REFRESH_ENTITY_SUMMARIES
            assert value.envelope.project_id == value.envelope.group_id == 'reify'
            assert value.envelope.write_op_id is None


class TestSearch:
    @pytest.mark.asyncio
    async def test_search_returns_list(self, service):
        results = await service.search(query='test query', project_id='test')
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_search_with_store_override(self, service):
        results = await service.search(
            query='test', project_id='test', stores=['mem0']
        )
        assert isinstance(results, list)
        # Only Mem0 should have been queried
        service.graphiti.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_category_filter(self, service):
        # Mock Mem0 returning a result with a category
        service.mem0.search = AsyncMock(return_value={
            'results': [
                {
                    'id': 'm1',
                    'memory': 'Always use black for formatting',
                    'score': 0.9,
                    'metadata': {'category': 'preferences_and_norms'},
                },
                {
                    'id': 'm2',
                    'memory': 'The build system changed last week',
                    'score': 0.8,
                    'metadata': {'category': 'temporal_facts'},
                },
            ]
        })
        results = await service.search(
            query='formatting', project_id='test',
            stores=['mem0'],
            categories=['preferences_and_norms'],
        )
        assert len(results) == 1
        assert results[0].category == MemoryCategory.preferences_and_norms

    @pytest.mark.asyncio
    async def test_search_category_filter_includes_graphiti_when_graphiti_primary_requested(
        self, service
    ):
        """When filtering by a GRAPHITI_PRIMARY category, Graphiti results
        (which have category=None) must NOT be silently dropped."""
        from _fm_helpers import MockEdge

        # Mock Graphiti returning edges (category=None in MemoryResult)
        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Auth service depends on Redis',
                uuid='edge-uuid-1',
            ),
        ])
        # Mock Mem0 returning a result with matching category
        service.mem0.search = AsyncMock(return_value={
            'results': [
                {
                    'id': 'm1',
                    'memory': 'Redis is the caching layer',
                    'score': 0.8,
                    'metadata': {'category': 'entities_and_relations'},
                },
            ]
        })
        results = await service.search(
            query='Redis dependencies',
            project_id='test',
            categories=['entities_and_relations'],
        )
        # Both the Graphiti edge and the Mem0 result should be present
        source_stores = {r.source_store for r in results}
        assert SourceStore.graphiti in source_stores, (
            'Graphiti results were silently dropped by category filter'
        )
        assert SourceStore.mem0 in source_stores

    @pytest.mark.asyncio
    async def test_search_category_filter_excludes_graphiti_when_only_mem0_primary_requested(
        self, service
    ):
        """When filtering by only MEM0_PRIMARY categories (e.g. preferences_and_norms),
        Graphiti results (category=None) should be correctly excluded."""
        from _fm_helpers import MockEdge

        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Auth service depends on Redis',
                uuid='edge-uuid-1',
            ),
        ])
        service.mem0.search = AsyncMock(return_value={
            'results': [
                {
                    'id': 'm1',
                    'memory': 'Always use black for formatting',
                    'score': 0.9,
                    'metadata': {'category': 'preferences_and_norms'},
                },
            ]
        })
        results = await service.search(
            query='formatting preferences',
            project_id='test',
            categories=['preferences_and_norms'],
        )
        source_stores = {r.source_store for r in results}
        # Only Mem0 results should remain; Graphiti results must be excluded
        assert SourceStore.graphiti not in source_stores
        assert SourceStore.mem0 in source_stores
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_search_graphiti_results_get_inferred_category_when_single_primary(
        self, service
    ):
        """When exactly one GRAPHITI_PRIMARY category is in the filter,
        Graphiti results should have that category assigned (not left as None)."""
        from _fm_helpers import MockEdge

        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Auth service depends on Redis',
                uuid='edge-uuid-1',
            ),
        ])
        service.mem0.search = AsyncMock(return_value={'results': []})

        results = await service.search(
            query='Redis',
            project_id='test',
            categories=['entities_and_relations'],
        )
        assert len(results) == 1
        assert results[0].source_store == SourceStore.graphiti
        # Should have the inferred category, not None
        assert results[0].category == MemoryCategory.entities_and_relations

    @pytest.mark.asyncio
    async def test_search_graphiti_temporal_valid_at_only(self, service):
        """Graphiti search results with only valid_at set get temporal dict with null invalid_at."""
        from _fm_helpers import MockEdge

        dt_valid = datetime(2024, 3, 1, 10, 0, 0, tzinfo=UTC)
        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Service A started',
                uuid='edge-temporal-1',
                valid_at=dt_valid,
                invalid_at=None,
            ),
        ])
        service.mem0.search = AsyncMock(return_value={'results': []})

        results = await service.search(
            query='Service A',
            project_id='test',
            categories=['entities_and_relations'],
        )
        assert len(results) == 1
        assert results[0].temporal is not None
        assert results[0].temporal['valid_at'] == '2024-03-01T10:00:00+00:00'
        assert results[0].temporal['invalid_at'] is None

    @pytest.mark.asyncio
    async def test_search_graphiti_only_invalid_at_returns_temporal(self, service):
        """Invalidated edges (non-null invalid_at) are excluded from search results.

        Task 312: changed behavior — previously this test asserted that an edge
        with only invalid_at set was returned (len==1). After the fix, superseded
        edges are filtered out, so the result must be empty (len==0).
        """
        from _fm_helpers import MockEdge

        dt_invalid = datetime(2024, 9, 1, 10, 0, 0, tzinfo=UTC)
        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Service B deprecated',
                uuid='edge-temporal-2',
                valid_at=None,
                invalid_at=dt_invalid,
            ),
        ])
        service.mem0.search = AsyncMock(return_value={'results': []})

        results = await service.search(
            query='Service B',
            project_id='test',
            categories=['entities_and_relations'],
        )
        # Task 312: invalidated edges are now filtered out — expect empty results
        assert len(results) == 0, (
            'Edge with non-null invalid_at must be excluded from search results (task 312)'
        )

    @pytest.mark.asyncio
    async def test_search_graphiti_result_carries_created_at(self, service):
        """A Graphiti hit with no temporal context still carries its edge's creation time."""
        from _fm_helpers import MockEdge

        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Service C owns the ledger',
                uuid='edge-created-1',
                valid_at=None,
                invalid_at=None,
                created_at=datetime(2026, 8, 22, 9, 30, 0, tzinfo=UTC),
            ),
        ])
        service.mem0.search = AsyncMock(return_value={'results': []})

        results = await service.search(
            query='Service C',
            project_id='test',
            categories=['entities_and_relations'],
        )
        assert len(results) == 1
        assert results[0].temporal is None
        assert results[0].created_at == '2026-08-22T09:30:00+00:00', (
            'a Graphiti hit must carry a recency tiebreaker (esc-3578-5); created_at '
            'is dropped at memory_service.py::MemoryService._search_graphiti'
        )

    @pytest.mark.asyncio
    async def test_search_graphiti_created_at_is_canonical_utc(self, service):
        """An offset-aware stamp is converted to its UTC instant; a naive one is read as UTC."""
        from _fm_helpers import MockEdge

        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Service D runs in Karachi time',
                uuid='edge-offset',
                created_at=datetime(2026, 8, 22, 9, 30, 0, tzinfo=timezone(timedelta(hours=5))),
            ),
            MockEdge(
                fact='Service E stamps naive times',
                uuid='edge-naive',
                created_at=datetime(2026, 8, 22, 9, 30, 0),
            ),
        ])
        service.mem0.search = AsyncMock(return_value={'results': []})

        results = await service.search(
            query='Service',
            project_id='test',
            categories=['entities_and_relations'],
        )
        created = {r.id: r.created_at for r in results}
        assert created['edge-offset'] == '2026-08-22T04:30:00+00:00'
        assert created['edge-naive'] == '2026-08-22T09:30:00+00:00'

    @pytest.mark.asyncio
    async def test_search_graphiti_mixed_offset_created_at_sorts_chronologically(self, service):
        """Emitted created_at strings must sort lexically iff the instants do.

        topic_anchor.py::select_topic_canonical compares recency on the raw
        string, so a preserved offset would mis-order these two edges.
        """
        from _fm_helpers import MockEdge

        earlier_instant = datetime(2026, 8, 22, 8, 0, tzinfo=UTC)
        later_instant = datetime(2026, 8, 22, 9, 0, tzinfo=UTC)
        earlier_stored = earlier_instant.astimezone(timezone(timedelta(hours=5)))
        later_stored = later_instant.astimezone(timezone(timedelta(hours=-3)))
        assert earlier_stored.isoformat() > later_stored.isoformat()

        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Service F was renamed',
                uuid='edge-earlier',
                created_at=earlier_stored,
            ),
            MockEdge(
                fact='Service F was renamed again',
                uuid='edge-later',
                created_at=later_stored,
            ),
        ])
        service.mem0.search = AsyncMock(return_value={'results': []})

        results = await service.search(
            query='Service F',
            project_id='test',
            categories=['entities_and_relations'],
        )
        created = {r.id: r.created_at for r in results}
        assert created['edge-earlier'] < created['edge-later']

    @pytest.mark.asyncio
    async def test_search_category_false_negative_regression_task_1083(self, service):
        """E2E regression: category-scoped search must return the matching low-similarity
        memory even when higher-similarity non-matching memories exist.

        Without the pushdown fix (task 1083), the matching procedural_knowledge memory
        would never reach the Python-side post-filter because Mem0 returns top-N
        irrespective of category, saturating the result set with observations_and_summaries.
        With the fix, categories is forwarded to Mem0 server-side so only
        procedural_knowledge memories are returned, and the matching one is found.
        """
        high_sim_obs = [
            {
                'id': f'obs-{i}',
                'memory': f'observation {i}',
                'score': 0.9 - i * 0.01,
                'metadata': {'category': 'observations_and_summaries'},
            }
            for i in range(10)
        ]
        proc_memory = {
            'id': 'proc-1',
            'memory': 'Deploy via: uv run python -m app.deploy',
            'score': 0.4,
            'metadata': {'category': 'procedural_knowledge'},
        }

        def mem0_side_effect(**kwargs):
            cats = kwargs.get('categories') or []
            if cats == ['procedural_knowledge']:
                return {'results': [proc_memory]}
            return {'results': high_sim_obs}

        service.mem0.search = AsyncMock(side_effect=mem0_side_effect)

        results = await service.search(
            query='how do I deploy',
            project_id='test',
            categories=['procedural_knowledge'],
            stores=['mem0'],
        )
        assert len(results) == 1, (
            f'Expected 1 result but got {len(results)} — category pushdown may be broken'
        )
        assert results[0].id == 'proc-1'

    @pytest.mark.asyncio
    async def test_search_pushes_categories_to_mem0_backend(self, service):
        """categories kwarg must be forwarded from MemoryService.search → _search_mem0
        → Mem0Backend.search so the filter is applied server-side (task 1083)."""
        service.mem0.search = AsyncMock(return_value={'results': []})
        await service.search(
            query='x',
            project_id='test',
            categories=['preferences_and_norms'],
            stores=['mem0'],
        )
        call_kwargs = service.mem0.search.call_args.kwargs
        assert 'categories' in call_kwargs, (
            '_search_mem0 did not forward categories kwarg to mem0.search'
        )
        assert call_kwargs['categories'] == ['preferences_and_norms']


class TestDeleteMemory:
    @pytest.mark.asyncio
    async def test_delete_graphiti(self, service):
        result = await service.delete_memory(
            memory_id='00000000-0000-4000-8000-000000000001', store='graphiti', project_id='test'
        )
        assert result['status'] == 'deleted'
        assert result['store'] == 'graphiti'

    @pytest.mark.asyncio
    async def test_delete_mem0(self, service):
        result = await service.delete_memory(
            memory_id='00000000-0000-4000-8000-000000000002', store='mem0', project_id='test'
        )
        assert result['status'] == 'deleted'
        assert result['store'] == 'mem0'

    @pytest.mark.asyncio
    async def test_delete_memory_graphiti_calls_remove_edge(self, service):
        """delete_memory(store='graphiti') should call remove_edge (not remove_episode)
        because search returns edge UUIDs."""
        service.graphiti.remove_edge = AsyncMock()
        await service.delete_memory(
            memory_id='00000000-0000-4000-8000-000000000003', store='graphiti', project_id='test'
        )
        service.graphiti.remove_edge.assert_called_once_with(
            '00000000-0000-4000-8000-000000000003', group_id='test'
        )
        service.graphiti.remove_episode.assert_not_called()


class TestUpdateEdge:
    @pytest.mark.asyncio
    async def test_update_edge_success(self, service):
        result = await service.update_edge(
            edge_uuid='edge-1', fact='new fact', project_id='test'
        )
        assert result['status'] == 'updated'
        assert result['store'] == 'graphiti'

    @pytest.mark.asyncio
    async def test_update_edge_calls_backend(self, service):
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'new fact', 'refreshed_nodes': []}
        )
        await service.update_edge(edge_uuid='e-1', fact='new fact', project_id='proj')
        service.graphiti.update_edge.assert_called_once_with(
            'e-1', 'new fact', group_id='proj', invalid_at=None,
            clear_invalid_at=False,
        )

    @pytest.mark.asyncio
    async def test_update_edge_invalid_at_only(self, service):
        from datetime import UTC, datetime
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'unchanged', 'refreshed_nodes': []}
        )
        ts = datetime(2026, 4, 19, 12, 0, tzinfo=UTC)
        await service.update_edge(
            edge_uuid='e-1', project_id='proj', invalid_at=ts,
        )
        service.graphiti.update_edge.assert_called_once_with(
            'e-1', None, group_id='proj', invalid_at=ts,
            clear_invalid_at=False,
        )

    @pytest.mark.asyncio
    async def test_update_edge_requires_fact_or_invalid_at(self, service):
        with pytest.raises(ValueError, match='fact, invalid_at, or clear_invalid_at'):
            await service.update_edge(edge_uuid='e-1', project_id='proj')

    @pytest.mark.asyncio
    async def test_update_edge_not_found_propagates(self, service):
        from graphiti_core.errors import EdgeNotFoundError

        service.graphiti.update_edge = AsyncMock(
            side_effect=EdgeNotFoundError('e-missing')
        )
        with pytest.raises(EdgeNotFoundError):
            await service.update_edge(
                edge_uuid='e-missing', fact='x', project_id='test'
            )

    @pytest.mark.asyncio
    async def test_update_edge_returns_refreshed_nodes(self, service):
        service.graphiti.update_edge = AsyncMock(return_value={
            'uuid': 'e-1', 'fact': 'new', 'refreshed_nodes': ['n-src', 'n-tgt'],
        })
        result = await service.update_edge(
            edge_uuid='e-1', fact='new', project_id='test'
        )
        assert result['refreshed_nodes'] == ['n-src', 'n-tgt']


# The three arm shapes update_memory accepts, as (label, kwargs). Every
# assertion about the read leg must hold for ALL THREE: the two metadata-only
# shapes are the §5(b) fast paths, where Qdrant answers acknowledged/completed
# for an unknown point id — so they are precisely the arms an existence check
# omission would turn into a silent false success.
_UPDATE_MEMORY_ARMS = [
    ('content_amend', {'content': 'amended text', 'reason': 'test amend'}),
    ('metadata_patch', {'metadata_patch': {'topic': 'docs-prd-landing'}}),
    ('metadata_delete_keys', {'metadata_delete_keys': ['topic']}),
]


def _journal_mock():
    """A write journal double recording both journal layers update_memory writes."""
    journal = MagicMock()
    journal.log_write_op = AsyncMock()
    journal.log_backend_op = AsyncMock()
    return journal


class TestUpdateMemoryExistenceCheck:
    """MemoryService.update_memory §5(c) read leg — the anti-silent-success guard.

    Task 3088. Qdrant's ``set_payload``/``delete_payload`` return
    ``acknowledged``/``completed`` for an UNKNOWN point id rather than an error,
    so without an explicit existence check the metadata-only fast paths would
    manufacture a success envelope AND a journal row claiming a write that never
    touched anything.
    """

    @pytest.mark.asyncio
    async def test_set_known_projects_setter_exists(self, service):
        """Follows the set_event_buffer / set_write_journal injection shape.

        The {project_id: project_root} snapshot is built at server startup
        AFTER MemoryService is constructed, so it must arrive by setter.
        """
        assert hasattr(service, 'set_known_projects')
        mapping = {'dark_factory': '/home/leo/src/dark-factory'}
        assert service.set_known_projects(mapping) is None
        assert service._known_projects == mapping

    @pytest.mark.asyncio
    @pytest.mark.parametrize('arm,kwargs', _UPDATE_MEMORY_ARMS, ids=[a for a, _ in _UPDATE_MEMORY_ARMS])
    async def test_missing_memory_id_is_structured_rejection(self, service, arm, kwargs):
        """A confirmed-absent point is MemoryNotFound in EVERY arm, never a success."""
        service.mem0.get_point_by_id = AsyncMock(return_value=None)

        result = await service.update_memory(
            memory_id='missing-point-id', project_id='test', **kwargs,
        )

        assert result['error_type'] == 'MemoryNotFound', (
            f'{arm} arm returned {result!r} for an absent memory_id'
        )
        assert result.get('status') != 'updated'
        assert 'missing-point-id' in str(result.get('error', ''))

    @pytest.mark.asyncio
    @pytest.mark.parametrize('arm,kwargs', _UPDATE_MEMORY_ARMS, ids=[a for a, _ in _UPDATE_MEMORY_ARMS])
    async def test_missing_memory_id_writes_nothing(self, service, arm, kwargs):
        """No backend write and no journal row for a rejection.

        A journal row claiming a write that never landed is worse than no row:
        it converts an absent record into durable evidence of an edit.
        """
        service.mem0.get_point_by_id = AsyncMock(return_value=None)
        journal = _journal_mock()
        service._write_journal = journal

        await service.update_memory(
            memory_id='missing-point-id', project_id='test', **kwargs,
        )

        service.mem0.update.assert_not_called()
        service.mem0.set_payload.assert_not_called()
        service.mem0.delete_payload.assert_not_called()
        service.mem0.overwrite_payload.assert_not_called()
        journal.log_write_op.assert_not_called()
        journal.log_backend_op.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('arm,kwargs', _UPDATE_MEMORY_ARMS, ids=[a for a, _ in _UPDATE_MEMORY_ARMS])
    async def test_read_timeout_is_not_memory_not_found(self, service, arm, kwargs):
        """A read TIMEOUT is a distinct transient failure, never a confirmed absence.

        ``Mem0Backend.get_point_by_id`` deliberately propagates TimeoutError
        instead of swallowing it into None (unlike ``get()``); this pins that the
        service does not erase that distinction by catch-and-flattening the two
        into one outcome.
        """
        service.mem0.get_point_by_id = AsyncMock(side_effect=TimeoutError('qdrant read timed out'))
        journal = _journal_mock()
        service._write_journal = journal

        with pytest.raises(TimeoutError):
            await service.update_memory(
                memory_id='some-point-id', project_id='test', **kwargs,
            )

        service.mem0.update.assert_not_called()
        service.mem0.set_payload.assert_not_called()
        service.mem0.delete_payload.assert_not_called()
        service.mem0.overwrite_payload.assert_not_called()
        journal.log_write_op.assert_not_called()

    @pytest.mark.asyncio
    async def test_existence_check_reads_before_any_write(self, service):
        """The read leg runs first — one read against the right point id and scope."""
        service.mem0.get_point_by_id = AsyncMock(return_value=None)

        await service.update_memory(
            memory_id='point-1', project_id='dark_factory',
            metadata_patch={'topic': 'x'},
        )

        service.mem0.get_point_by_id.assert_called_once()
        call_args = service.mem0.get_point_by_id.call_args
        assert call_args.args[0] == 'point-1'
        scope = call_args.args[1]
        assert isinstance(scope, Scope)
        assert scope.project_id == 'dark_factory'


class TestUpdateMemoryContentArm:
    """MemoryService.update_memory content-amend arm (§5(b)).

    Routes through Mem0Backend.update — which re-embeds, rewrites updated_at
    and appends a mem0 history row. All three are correct for a genuine content
    change and inherent to mem0.update(), not design choices.
    """

    @staticmethod
    def _forwarded_metadata(service):
        """The ``metadata=`` kwarg the service forwarded to Mem0Backend.update."""
        service.mem0.update.assert_awaited_once()
        return service.mem0.update.await_args.kwargs['metadata']

    @pytest.mark.asyncio
    async def test_envelope_echoes_same_point_id(self, service):
        """Identity stability is assertable from the response, without re-fetching."""
        result = await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend',
        )

        assert result['status'] == 'updated'
        assert result['store'] == 'mem0'
        assert result['id'] == 'point-1'
        assert result['content_amended'] is True
        assert result['metadata_patched'] is False

    @pytest.mark.asyncio
    async def test_created_at_is_not_forwarded_so_mem0_preserves_it(self, service):
        """No mem0-owned key is forwarded — mem0 restores them from the stored point.

        ``_update_memory`` re-attaches created_at from the existing payload and
        regenerates updated_at/hash itself, so forwarding stale copies would at
        best be inert and at worst fight mem0 for ownership of its own keys.
        """
        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend',
        )

        forwarded = self._forwarded_metadata(service)
        from fused_memory.backends.mem0_client import MEM0_MANAGED_METADATA_KEYS
        assert not (set(forwarded) & MEM0_MANAGED_METADATA_KEYS), (
            f'mem0-owned keys must not be forwarded, got {sorted(forwarded)}'
        )
        assert 'created_at' not in forwarded

    @pytest.mark.asyncio
    async def test_custom_payload_keys_survive_a_bare_content_amend(self, service):
        """THE load-bearing regression test for the §2 payload-overwrite bug.

        mem0's ``_update_memory`` builds a FRESH payload from
        ``deepcopy(metadata) if metadata is not None else {}`` and re-attaches
        only its own nine keys — created_at among them. So an implementation
        that forgot the read-existing-payload-then-reforward-custom-subset dance
        still passes a created_at assertion while silently destroying every
        custom provenance key on the record. This test asserts on the keys mem0
        does NOT restore, and is the only one here that fails against that bug.
        Do not drop it as redundant.
        """
        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend',
        )

        forwarded = self._forwarded_metadata(service)
        assert forwarded is not None, (
            'metadata=None wipes every custom payload key — the exact bug'
        )
        assert forwarded == {
            'category': 'observations_and_summaries',
            'kind': 'canonical',
            'src_project': 'dark_factory',
            'topic': 'docs-prd-landing',
        }, f'expected the stripped custom subset verbatim, got {forwarded!r}'

    @pytest.mark.asyncio
    async def test_exactly_one_backend_write(self, service):
        """One write per call — the content arm never also touches the payload APIs."""
        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend',
        )

        service.mem0.update.assert_awaited_once()
        call_args = service.mem0.update.await_args
        assert call_args.args[0] == 'point-1'
        assert call_args.args[1] == 'amended text'
        service.mem0.set_payload.assert_not_called()
        service.mem0.delete_payload.assert_not_called()
        service.mem0.overwrite_payload.assert_not_called()

    @pytest.mark.asyncio
    async def test_one_journal_row_with_truncated_content(self, service):
        """One log_write_op row; content truncated like update_edge truncates fact."""
        journal = _journal_mock()
        service._write_journal = journal

        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='x' * 500, reason='test amend',
            agent_id='recon-stage-1', session_id='sess-1',
        )

        journal.log_write_op.assert_awaited_once()
        kwargs = journal.log_write_op.await_args.kwargs
        assert kwargs['operation'] == 'update_memory'
        assert kwargs['project_id'] == 'test'
        assert kwargs['agent_id'] == 'recon-stage-1'
        assert kwargs['session_id'] == 'sess-1'
        assert kwargs['success'] is True
        assert len(kwargs['params']['content']) == 200
        assert kwargs['params']['memory_id'] == 'point-1'
        assert kwargs['params']['reason'] == 'test amend'

    @pytest.mark.asyncio
    async def test_journal_row_carries_the_prior_text(self, service):
        """The audit row is a before/after, not just an after.

        The storm escalation tells an operator to inspect the affected records
        via the write journal. An in-place amend leaves NO other trace of what
        the record used to say — the point id is preserved and the old text is
        overwritten — so a row carrying only the new text gives the responder
        nothing to diff against, which is precisely the forensic evidence the
        alarm exists to make reachable. The read leg already fetched it.
        """
        journal = _journal_mock()
        service._write_journal = journal
        service.mem0.get_point_by_id = AsyncMock(
            return_value={**DEFAULT_POINT_PAYLOAD, 'data': 'y' * 500}
        )

        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend',
        )

        params = journal.log_write_op.await_args.kwargs['params']
        assert params['content_before'] == 'y' * 200, (
            'the prior text must be journaled, truncated like `content`'
        )
        assert params['content'] == 'amended text'

    @pytest.mark.asyncio
    async def test_metadata_only_route_journals_no_prior_text(self, service):
        """A patch does not change the text, so there is no before to record."""
        journal = _journal_mock()
        service._write_journal = journal

        await service.update_memory(
            memory_id='point-1', project_id='test',
            metadata_patch={'topic': 'cgl-eta'},
        )

        params = journal.log_write_op.await_args.kwargs['params']
        assert 'content_before' not in params
        assert 'content' not in params

    @pytest.mark.asyncio
    async def test_emits_memory_updated_event(self, service):
        """The amendment is announced — an in-place rewrite is otherwise invisible."""
        from fused_memory.models.reconciliation import EventType

        buffer = MagicMock()
        buffer.push = AsyncMock()
        service._event_buffer = buffer

        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend',
        )

        buffer.push.assert_awaited_once()
        event = buffer.push.await_args.args[0]
        assert event.type == EventType.memory_updated
        assert event.project_id == 'test'
        assert event.payload['memory_id'] == 'point-1'
        assert event.payload['store'] == 'mem0'

    @pytest.mark.asyncio
    async def test_content_only_amend_does_not_revalidate_existing_metadata(
        self, service, caplog
    ):
        """A content amend must never be judged on metadata it did not touch.

        Task 3523. The vocabulary seam now runs on the update path, and the
        line between "judging this write" and "re-validating the corpus" is
        the whole reason the seam is delta-scoped. A content amend leaves the
        record's metadata BYTE-IDENTICAL, so this write is responsible for
        none of it.

        The pre-image staged here is the real hazard, not a contrived one:
        `eval_worktree_plan_tools_missing` is the snake_case topic the live
        `dark_factory` canonical record actually carried, and
        `sweep_toolcall_xml_leak.py` enumerates the classes of legacy record
        that are fatal-invalid today. (Cited for that enumeration only — that
        sweep repairs by delete + re-add through `add_memory` and never
        reaches this arm.) Validating here would make a legacy record's TEXT
        uncorrectable under `enforce` because of metadata the amend never
        touched, and would quietly convert `enforce` from "rejects WRITES"
        into "re-validates the corpus", the model task 3626's flip
        measurement (~20 → ~19 false rejections/week) rests on.
        """
        service.config.memory_metadata.enforce = True
        service.mem0.get_point_by_id = AsyncMock(return_value={
            **DEFAULT_POINT_PAYLOAD,
            'topic': 'eval_worktree_plan_tools_missing',
        })
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)

        result = await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='fix typo',
        )

        assert result['status'] == 'updated'
        assert result['content_amended'] is True
        assert result['metadata_patched'] is False
        service.mem0.update.assert_awaited_once()
        # Not merely "did not raise": a censused violation would still be a
        # re-validation of the corpus, inflating the very census stream the
        # flip decision is measured from.
        assert _mm_census_codes(caplog) == []


class TestUpdateMemoryMetadataArm:
    """§5(b)'s routing decision table — which primitive each argument shape maps to.

    The three Qdrant primitives are not interchangeable: set_payload and
    delete_payload are native partial operations (no read-modify-write needed to
    COMPUTE the new payload), while overwrite_payload replaces the whole point
    payload and therefore needs the mem0-owned subset re-attached underneath.
    Every route is exactly ONE backend write.
    """

    @staticmethod
    def _assert_no_reembed(service):
        """The metadata-only arm must never route through mem0's Memory.update."""
        service.mem0.update.assert_not_called()

    @pytest.mark.asyncio
    async def test_patch_alone_is_one_set_payload(self, service):
        """merge mode, no deletes → Qdrant's native partial merge, nothing else."""
        result = await service.update_memory(
            memory_id='point-1', project_id='test',
            metadata_patch={'topic': 'cgl-eta'},
        )

        service.mem0.set_payload.assert_awaited_once()
        call = service.mem0.set_payload.await_args
        assert call.args[0] == 'point-1'
        assert call.args[1] == {'topic': 'cgl-eta'}
        assert isinstance(call.args[2], Scope)
        # Unlisted pre-existing custom keys survive because Qdrant merges
        # server-side — the service must NOT hand-roll a full payload here.
        assert 'kind' not in call.args[1]
        assert 'src_project' not in call.args[1]
        service.mem0.delete_payload.assert_not_called()
        service.mem0.overwrite_payload.assert_not_called()
        self._assert_no_reembed(service)
        assert result['status'] == 'updated'
        assert result['id'] == 'point-1'
        assert result['content_amended'] is False
        assert result['metadata_patched'] is True

    @pytest.mark.asyncio
    async def test_delete_keys_alone_is_one_delete_payload(self, service):
        """Exactly the named keys are removed, and nothing else is touched."""
        await service.update_memory(
            memory_id='point-1', project_id='test',
            metadata_delete_keys=['topic'],
        )

        service.mem0.delete_payload.assert_awaited_once()
        call = service.mem0.delete_payload.await_args
        assert call.args[0] == 'point-1'
        assert call.args[1] == ['topic']
        service.mem0.set_payload.assert_not_called()
        service.mem0.overwrite_payload.assert_not_called()
        self._assert_no_reembed(service)

    @pytest.mark.asyncio
    async def test_patch_and_delete_together_is_one_overwrite_payload(self, service):
        """NEVER set_payload-then-delete_payload: two round-trips can tear.

        A failed second call would leave the record half-patched while the
        journal row claims the whole edit landed — the torn-intermediate-state
        problem the unified tool exists to avoid, reintroduced inside it.
        """
        await service.update_memory(
            memory_id='point-1', project_id='test',
            metadata_patch={'topic': 'cgl-eta'},
            metadata_delete_keys=['src_project'],
        )

        service.mem0.overwrite_payload.assert_awaited_once()
        service.mem0.set_payload.assert_not_called()
        service.mem0.delete_payload.assert_not_called()
        self._assert_no_reembed(service)

        payload = service.mem0.overwrite_payload.await_args.args[1]
        assert payload['topic'] == 'cgl-eta', 'the merge must be applied'
        assert 'src_project' not in payload, 'the deletion must be applied'
        assert payload['kind'] == 'canonical', 'untouched custom keys survive'
        # overwrite_payload replaces the WHOLE point payload, so the mem0-owned
        # subset must ride along or the point becomes unreadable by mem0's own
        # get/search.
        assert payload['data'] == 'original content'
        assert payload['hash'] == 'abc123hash'
        assert payload['created_at'] == '2026-01-01T00:00:00+00:00'
        assert payload['user_id'] == 'testproject'

    @pytest.mark.asyncio
    async def test_replace_mode_replaces_custom_subset_only(self, service):
        """replace never means "replace the whole Qdrant payload"."""
        await service.update_memory(
            memory_id='point-1', project_id='test',
            metadata_patch={'topic': 'cgl-eta'},
            metadata_mode='replace',
        )

        service.mem0.overwrite_payload.assert_awaited_once()
        service.mem0.set_payload.assert_not_called()
        service.mem0.delete_payload.assert_not_called()
        self._assert_no_reembed(service)

        payload = service.mem0.overwrite_payload.await_args.args[1]
        assert payload['topic'] == 'cgl-eta'
        # The rest of the custom subset is GONE — that is what replace means.
        assert 'kind' not in payload
        assert 'src_project' not in payload
        # ...but 'category' is carried through: losing it would make the record
        # permanently invisible to every category-scoped search, silently.
        assert payload['category'] == 'observations_and_summaries'
        # ...and the mem0-owned subset survives underneath.
        assert payload['data'] == 'original content'
        assert payload['hash'] == 'abc123hash'
        assert payload['created_at'] == '2026-01-01T00:00:00+00:00'
        assert payload['updated_at'] == '2026-01-02T00:00:00+00:00'
        assert payload['user_id'] == 'testproject'

    @pytest.mark.asyncio
    @pytest.mark.parametrize('kwargs', [
        {'metadata_patch': {'topic': 'x'}},
        {'metadata_delete_keys': ['topic']},
        {'metadata_patch': {'topic': 'x'}, 'metadata_delete_keys': ['kind']},
        {'metadata_patch': {'topic': 'x'}, 'metadata_mode': 'replace'},
    ], ids=['patch', 'delete', 'patch_delete', 'replace'])
    async def test_no_reembed_and_updated_at_untouched(self, service, kwargs):
        """A cosmetic tag must not perturb ranking or rewrite updated_at.

        Routing through mem0's Memory.update would re-embed the content, stamp
        a fresh updated_at and append a history row — for a metadata edit that
        changed no text at all.
        """
        await service.update_memory(memory_id='point-1', project_id='test', **kwargs)

        self._assert_no_reembed(service)
        for mock in (service.mem0.overwrite_payload, service.mem0.set_payload):
            if mock.await_args is not None:
                payload = mock.await_args.args[1]
                assert payload.get('updated_at', '2026-01-02T00:00:00+00:00') == (
                    '2026-01-02T00:00:00+00:00'
                ), 'updated_at must be byte-identical across a metadata-only edit'

    @pytest.mark.asyncio
    @pytest.mark.parametrize('kwargs', [
        {'metadata_patch': {'topic': 'x'}},
        {'metadata_delete_keys': ['topic']},
        {'metadata_patch': {'topic': 'x'}, 'metadata_delete_keys': ['kind']},
        {'metadata_patch': {'topic': 'x'}, 'metadata_mode': 'replace'},
    ], ids=['patch', 'delete', 'patch_delete', 'replace'])
    async def test_no_event_emitted_by_default(self, service, kwargs):
        """No memory_updated event on a metadata-only route.

        The record still says the same thing, so there is nothing for a
        downstream consolidator to re-read. The service-layer emit_event flag
        exists for a future concrete consumer; no MCP argument surfaces it yet.
        """
        buffer = MagicMock()
        buffer.push = AsyncMock()
        service._event_buffer = buffer

        await service.update_memory(memory_id='point-1', project_id='test', **kwargs)

        buffer.push.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('kwargs', [
        {'metadata_patch': {'topic': 'x'}},
        {'metadata_delete_keys': ['topic']},
        {'metadata_patch': {'topic': 'x'}, 'metadata_delete_keys': ['kind']},
        {'metadata_patch': {'topic': 'x'}, 'metadata_mode': 'replace'},
    ], ids=['patch', 'delete', 'patch_delete', 'replace'])
    async def test_journal_row_written_on_every_route(self, service, kwargs):
        """Attribution is never optional at the journal layer.

        The lighter authorization bar for metadata patches is an
        argument-validation decision; it buys no exemption from the audit trail.
        """
        journal = _journal_mock()
        service._write_journal = journal

        await service.update_memory(
            memory_id='point-1', project_id='test',
            agent_id='recon-stage-1', **kwargs,
        )

        journal.log_write_op.assert_awaited_once()
        row = journal.log_write_op.await_args.kwargs
        assert row['operation'] == 'update_memory'
        assert row['agent_id'] == 'recon-stage-1'
        assert row['params']['memory_id'] == 'point-1'
        assert row['success'] is True

    @pytest.mark.asyncio
    async def test_emit_event_flag_opts_a_metadata_route_in(self, service):
        """The internal service-layer flag exists, defaulting off (no MCP surface)."""
        buffer = MagicMock()
        buffer.push = AsyncMock()
        service._event_buffer = buffer

        await service.update_memory(
            memory_id='point-1', project_id='test',
            metadata_patch={'topic': 'x'}, emit_event=True,
        )

        buffer.push.assert_awaited_once()


class TestFastPathPersistsSeamNormalizedValues:
    """The set_payload fast path must write the VALIDATED value, not the raw patch.

    Task 3523. The vocabulary seam's only in-place mutation is ``supersedes``
    scalar→list (PRD D2), and it lands in ``new_custom`` — which the
    ``overwrite_payload`` and content arms persist but the ``set_payload``
    fast path historically did not, handing Qdrant ``dict(metadata_patch)``
    raw. Left alone, wiring the seam in would persist a list on two routes
    and the raw scalar on a third: a NEW split in exactly the semantics
    ``TestMetadataFastPathEquivalence`` (below) exists to keep from drifting.
    """

    _SUPERSEDED = '3f2504e0-4f89-11d3-9a0c-0305e82c3301'

    @pytest.mark.asyncio
    async def test_scalar_supersedes_is_persisted_normalized(self, service):
        await service.update_memory(
            memory_id='point-1', project_id='test',
            metadata_patch={'supersedes': self._SUPERSEDED},
        )

        service.mem0.set_payload.assert_awaited_once()
        payload = service.mem0.set_payload.await_args.args[1]
        assert payload['supersedes'] == [self._SUPERSEDED], (
            'the fast path must persist what the seam normalized, or the '
            'legacy scalar shape survives on this route alone'
        )

    @pytest.mark.asyncio
    async def test_the_overwrite_arm_persists_the_identical_value(self, service):
        """The agreement this is really about — one shape, three routes."""
        await service.update_memory(
            memory_id='point-1', project_id='test',
            metadata_patch={'supersedes': self._SUPERSEDED},
            metadata_mode='replace',
        )

        service.mem0.overwrite_payload.assert_awaited_once()
        payload = service.mem0.overwrite_payload.await_args.args[1]
        assert payload['supersedes'] == [self._SUPERSEDED]

    @pytest.mark.asyncio
    async def test_the_fast_path_still_writes_only_the_patch_keys(self, service):
        """Reading the delta for VALUES must not turn this into a rebuild.

        Qdrant merges server-side; that is the whole reason this route can
        skip a read-modify-write. A payload that also carried the pre-image's
        `kind` / `src_project` / `category` would be reconstructing the
        record — costing nothing visible in a mock, but silently re-writing
        keys the caller never named and clobbering any concurrent edit to
        them.
        """
        await service.update_memory(
            memory_id='point-1', project_id='test',
            metadata_patch={'topic': 'cgl-eta'},
        )

        payload = service.mem0.set_payload.await_args.args[1]
        assert payload == {'topic': 'cgl-eta'}

    @pytest.mark.asyncio
    async def test_the_content_arm_persists_the_identical_value(self, service):
        """The THIRD route, and the one with the widest blast radius.

        A combined content+metadata call forwards the whole `new_custom` to
        `mem0.update`, whose backend rebuilds the point payload from scratch.
        Pinning only the two metadata-only routes would leave the agreement
        two-thirds established while reading as complete.
        """
        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text',
            metadata_patch={'supersedes': self._SUPERSEDED},
        )

        service.mem0.update.assert_awaited_once()
        metadata = service.mem0.update.await_args.kwargs['metadata']
        assert metadata['supersedes'] == [self._SUPERSEDED]

    @pytest.mark.asyncio
    async def test_a_patch_key_the_seam_removes_fails_loudly(
        self, service, monkeypatch
    ):
        """Unreachable today, and it must stay unreachable LOUDLY.

        The seam only ever assigns, never pops, so every patch key survives
        into `new_custom`. Were a future normalizer to drop one, filtering it
        out here would silently succeed while `set_payload` merged
        server-side and LEFT THE STALE VALUE in Qdrant — whereas the
        overwrite and content arms would drop it. That is the three-route
        split this change closed, reopened without a single failing test.
        """
        from fused_memory.services import memory_service as ms

        real = ms.validate_memory_metadata

        def _dropping(meta, **kwargs):
            meta.pop('x_dropped', None)
            return real(meta, **kwargs)

        monkeypatch.setattr(ms, 'validate_memory_metadata', _dropping)

        with pytest.raises(RuntimeError, match='x_dropped'):
            await service.update_memory(
                memory_id='point-1', project_id='test',
                metadata_patch={'x_dropped': 'gone'},
            )

        service.mem0.set_payload.assert_not_called()


class TestMetadataFastPathEquivalence:
    """The two fast paths must agree with ``_apply_metadata_delta``.

    ``update_memory`` computes ``new_custom`` once, but only two of its four
    write routes consume it (``mem0.update`` and ``overwrite_payload``). The
    ``set_payload`` / ``delete_payload`` fast paths hand the raw patch / key
    list to Qdrant and let it apply merge and delete SERVER-side — that is what
    lets them skip a read-modify-write, and it is also a SECOND implementation
    of the same semantics.

    So the single-home guarantee is not structural here, it is an agreement
    between two implementations, and this class is what turns that agreement
    into a test. A rule added to ``_apply_metadata_delta`` that Qdrant's
    primitives cannot reproduce (a second entry in
    ``_FUSED_MEMORY_OWNED_METADATA_KEYS`` needing protection in MERGE mode,
    say) would otherwise split the fast paths away from the combined path
    silently — nothing else in the suite compares them.

    Both models below are Qdrant's documented payload semantics, deliberately
    restated in the test rather than mocked off the backend: mocking the
    backend would only re-assert what the service passed it, which is what the
    routing tests already do.
    """

    @staticmethod
    def _qdrant_set_payload(payload: dict, patch: dict) -> dict:
        """Qdrant ``set_payload``: shallow merge of *patch* over the point."""
        return {**payload, **patch}

    @staticmethod
    def _qdrant_delete_payload(payload: dict, keys: list[str]) -> dict:
        """Qdrant ``delete_payload``: drop exactly the named keys."""
        return {k: v for k, v in payload.items() if k not in keys}

    @staticmethod
    def _via_delta(payload: dict, **delta) -> dict:
        """The full payload the read-modify-overwrite route would have written."""
        from fused_memory.backends.mem0_client import split_managed_metadata

        managed, custom = split_managed_metadata(dict(payload))
        return {
            **managed,
            **MemoryService._apply_metadata_delta(custom, **delta),
        }

    @pytest.mark.parametrize('patch', [
        {'topic': 'cgl-eta'},                       # overwrite an existing key
        {'parent_id': 'mem-9'},                     # add a new key
        {'topic': 'cgl-eta', 'parent_id': 'mem-9'}, # both at once
        {'category': 'procedural_knowledge'},       # a fused-memory-owned key
    ], ids=['overwrite', 'add', 'both', 'protected_key'])
    def test_set_payload_agrees_with_the_delta_helper(self, patch):
        """merge + patch-only: Qdrant's server-side merge == the helper's."""
        payload = dict(DEFAULT_POINT_PAYLOAD)

        assert self._qdrant_set_payload(payload, patch) == self._via_delta(
            payload,
            metadata_patch=patch,
            metadata_delete_keys=None,
            metadata_mode='merge',
        )

    @pytest.mark.parametrize('keys', [
        ['topic'],
        ['topic', 'kind'],
        ['not_present_at_all'],
        ['category'],                               # a fused-memory-owned key
        ['topic', 'category'],
    ], ids=['one', 'several', 'absent', 'protected_key', 'mixed_with_protected'])
    def test_delete_payload_agrees_with_the_delta_helper(self, keys):
        """merge + delete-only: Qdrant's server-side delete == the helper's."""
        payload = dict(DEFAULT_POINT_PAYLOAD)

        assert self._qdrant_delete_payload(payload, keys) == self._via_delta(
            payload,
            metadata_patch=None,
            metadata_delete_keys=keys,
            metadata_mode='merge',
        )


class TestUpdateMemoryCombinedArms:
    """content + metadata in ONE call — the one-write / one-row / one-event guarantee.

    §3 deliberately allows both arms in one call precisely to avoid the torn
    intermediate state a two-tool design would have: a record that briefly
    carries the new content but the stale metadata (or vice versa). That
    guarantee is only real if the metadata delta is FOLDED into the same
    Mem0Backend.update call rather than routed through a second write.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize('kwargs', [
        {'metadata_patch': {'topic': 'cgl-eta'}},
        {'metadata_delete_keys': ['src_project']},
        {'metadata_patch': {'topic': 'cgl-eta'}, 'metadata_delete_keys': ['src_project']},
        {'metadata_patch': {'topic': 'cgl-eta'}, 'metadata_mode': 'replace'},
    ], ids=['patch', 'delete', 'patch_delete', 'replace'])
    async def test_exactly_one_backend_write(self, service, kwargs):
        """The metadata delta rides along on the content write, never beside it."""
        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend', **kwargs,
        )

        service.mem0.update.assert_awaited_once()
        service.mem0.set_payload.assert_not_called()
        service.mem0.delete_payload.assert_not_called()
        service.mem0.overwrite_payload.assert_not_called()

    @pytest.mark.asyncio
    async def test_forwarded_metadata_reflects_merge_and_delete(self, service):
        """Both the new content and the metadata delta land in one update call."""
        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend',
            metadata_patch={'topic': 'cgl-eta'},
            metadata_delete_keys=['src_project'],
        )

        call = service.mem0.update.await_args
        assert call.args[1] == 'amended text'
        forwarded = call.kwargs['metadata']
        assert forwarded['topic'] == 'cgl-eta', 'the merge must be applied'
        assert 'src_project' not in forwarded, 'the deletion must be applied'
        assert forwarded['kind'] == 'canonical', 'untouched custom keys survive'
        # mem0 restores its own keys from the stored point; forwarding them
        # would be fighting it for ownership of its own payload.
        from fused_memory.backends.mem0_client import MEM0_MANAGED_METADATA_KEYS
        assert not (set(forwarded) & MEM0_MANAGED_METADATA_KEYS)

    @pytest.mark.asyncio
    async def test_replace_mode_drops_unnamed_custom_keys(self, service):
        """Combined replace uses the SAME delta semantics as the metadata-only path."""
        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend',
            metadata_patch={'topic': 'cgl-eta'}, metadata_mode='replace',
        )

        forwarded = service.mem0.update.await_args.kwargs['metadata']
        assert forwarded == {
            'topic': 'cgl-eta',
            'category': 'observations_and_summaries',
        }

    @pytest.mark.asyncio
    async def test_one_journal_row_and_one_event(self, service):
        """One call, one audit row, one announcement — content's event rule wins."""
        from fused_memory.models.reconciliation import EventType

        journal = _journal_mock()
        service._write_journal = journal
        buffer = MagicMock()
        buffer.push = AsyncMock()
        service._event_buffer = buffer

        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend',
            metadata_patch={'topic': 'cgl-eta'},
        )

        journal.log_write_op.assert_awaited_once()
        buffer.push.assert_awaited_once()
        assert buffer.push.await_args.args[0].type == EventType.memory_updated

    @pytest.mark.asyncio
    async def test_envelope_reports_both_arms(self, service):
        """A caller can tell from the response that both arms actually ran."""
        result = await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend',
            metadata_patch={'topic': 'cgl-eta'},
        )

        assert result['id'] == 'point-1'
        assert result['content_amended'] is True
        assert result['metadata_patched'] is True


class TestUpdateMemoryReplacePreservesCategory:
    """`category` survives a replace that never named it — on BOTH replace routes.

    `metadata_mode='replace'` decides the whole custom subset, so a caller that
    re-tags a record with ``metadata_patch={'topic': ...}`` drops every custom
    key it did not restate. For an ordinary provenance key that is exactly the
    documented contract. For `category` it is silent data loss: every mem0
    record carries the key (add_memory and add_system_record both stamp it from
    the resolved MemoryCategory), and ``Mem0Backend.search`` pushes it down to
    Qdrant as a payload filter — so a record that loses it drops out of every
    category-scoped search permanently, while ``update_memory`` returns
    ``{'status': 'updated'}``. No error, no other symptom.

    The key is therefore carried across a replace, in the same posture the
    boundary already takes for mem0-owned keys and for an empty replace: a
    caller cannot destroy it by omission. It stays freely PATCHABLE, so a
    deliberate re-categorization still works — that is the difference between
    protecting a key and freezing it.
    """

    CARRIED = 'observations_and_summaries'

    @staticmethod
    def _metadata_only_replace(service):
        """The custom subset a metadata-only replace actually wrote."""
        service.mem0.overwrite_payload.assert_awaited_once()
        return service.mem0.overwrite_payload.await_args.args[1]

    @staticmethod
    def _combined_replace(service):
        """The custom subset a combined content+metadata replace forwarded."""
        service.mem0.update.assert_awaited_once()
        return service.mem0.update.await_args.kwargs['metadata']

    async def _run(self, service, route, *, metadata_patch):
        """Drive one of the two replace routes and return what it wrote."""
        if route == 'metadata_only':
            await service.update_memory(
                memory_id='point-1', project_id='test',
                metadata_patch=metadata_patch, metadata_mode='replace',
            )
            return self._metadata_only_replace(service)
        await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='test amend',
            metadata_patch=metadata_patch, metadata_mode='replace',
        )
        return self._combined_replace(service)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('route', ['metadata_only', 'combined'])
    async def test_category_survives_a_replace_that_omits_it(self, service, route):
        """The bug: a routine tag edit must not evict the record from search."""
        written = await self._run(
            service, route, metadata_patch={'topic': 'cgl-eta'},
        )

        assert written.get('category') == self.CARRIED, (
            'a replace that never mentioned `category` must not drop it — the '
            'record would become permanently unreachable by every '
            f'category-scoped search; got {written!r}'
        )
        assert written['topic'] == 'cgl-eta', 'the replace itself must still apply'

    @pytest.mark.asyncio
    @pytest.mark.parametrize('route', ['metadata_only', 'combined'])
    async def test_ordinary_custom_keys_still_do_not_survive(self, service, route):
        """Replace still means replace — the fix must not become a merge.

        Carrying `category` through is a narrow exception justified by that one
        key being a search filter. If the seed were widened to the whole
        existing subset, `metadata_mode='replace'` would silently degrade into
        `'merge'` and its own tests would be the only thing left saying so.
        """
        written = await self._run(
            service, route, metadata_patch={'topic': 'cgl-eta'},
        )

        assert 'kind' not in written, 'replace must still drop unnamed custom keys'
        assert 'src_project' not in written

    @pytest.mark.asyncio
    @pytest.mark.parametrize('route', ['metadata_only', 'combined'])
    async def test_an_explicit_category_in_the_patch_wins(self, service, route):
        """Protected, not frozen: a deliberate re-categorization still lands."""
        written = await self._run(
            service, route,
            metadata_patch={'topic': 'cgl-eta', 'category': 'procedural_knowledge'},
        )

        assert written['category'] == 'procedural_knowledge', (
            'an explicit `category` in `metadata_patch` must override the '
            f'carried-through value, got {written!r}'
        )

    @pytest.mark.asyncio
    async def test_metadata_only_replace_still_reattaches_mem0_owned_keys(self, service):
        """The carry-through rides on the CUSTOM subset, not on the mem0-owned one.

        overwrite_payload replaces the entire point payload, so this pins that
        the new seed did not displace the mem0-owned keys that must ride along
        underneath.
        """
        written = await self._run(
            service, 'metadata_only', metadata_patch={'topic': 'cgl-eta'},
        )

        assert written['data'] == 'original content'
        assert written['hash'] == 'abc123hash'
        assert written['created_at'] == '2026-01-01T00:00:00+00:00'
        assert written['user_id'] == 'testproject'

    @pytest.mark.asyncio
    async def test_combined_replace_forwards_no_mem0_owned_keys(self, service):
        """The combined route's forwarded dict stays the stripped custom subset."""
        from fused_memory.backends.mem0_client import MEM0_MANAGED_METADATA_KEYS

        written = await self._run(
            service, 'combined', metadata_patch={'topic': 'cgl-eta'},
        )

        assert not (set(written) & MEM0_MANAGED_METADATA_KEYS), (
            f'mem0 restores its own keys; forwarding them fights it, got {written!r}'
        )
        assert written == {'topic': 'cgl-eta', 'category': self.CARRIED}

    @pytest.mark.asyncio
    async def test_a_record_without_a_category_is_unaffected(self, service):
        """Nothing is invented: the carry-through copies, it does not default.

        A legacy point with no `category` key must come out of a replace with
        no `category` key — manufacturing one here would stamp a guessed value
        onto a record whose real category nobody knows.
        """
        payload = {k: v for k, v in DEFAULT_POINT_PAYLOAD.items() if k != 'category'}
        service.mem0.get_point_by_id = AsyncMock(return_value=payload)

        written = await self._run(
            service, 'metadata_only', metadata_patch={'topic': 'cgl-eta'},
        )

        assert 'category' not in written, (
            f'a missing category must not be invented, got {written!r}'
        )


class _FakeClock:
    """Advanceable monotonic-ish clock — the 3600s window without sleeping."""

    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestUpdateMemoryStormCounter:
    """INV-4 storm-escape for the silent-rewrite primitive (§4).

    An agent stuck in a rewrite loop leaves no new records, no id churn and no
    failed calls, so this alarm is the ONLY signal it produces. It is a
    monitoring alarm, not a rate limiter: it never blocks the write.
    """

    @pytest.fixture
    def stormy(self, service):
        """A service with a fake clock and a stubbed escalator."""
        clock = _FakeClock()
        service._mem0_update_storm_time_provider = clock
        service._mem0_update_storm_escalator = MagicMock()
        service._mem0_update_storm_escalator.report_storm = MagicMock(return_value='esc-1')
        return service, clock

    async def _amend(self, service, agent_id='recon-stage-1', **kwargs):
        return await service.update_memory(
            memory_id='point-1', project_id='test',
            content='amended text', reason='consolidation',
            agent_id=agent_id, **kwargs,
        )

    @pytest.mark.asyncio
    async def test_burst_reports_exactly_once(self, stormy):
        """threshold calls in-window → one report, carrying the offending agent."""
        service, _clock = stormy
        threshold = service.config.mem0_update.storm_threshold

        for _ in range(threshold):
            await self._amend(service)

        service._mem0_update_storm_escalator.report_storm.assert_called_once()
        kwargs = service._mem0_update_storm_escalator.report_storm.call_args.kwargs
        assert kwargs['agent_id'] == 'recon-stage-1'
        assert kwargs['project_id'] == 'test'
        assert kwargs['count'] == threshold
        assert kwargs['threshold'] == threshold
        assert kwargs['window_seconds'] == service.config.mem0_update.storm_window_seconds

        # A sustained storm keeps writing but does not keep paging.
        for _ in range(threshold):
            await self._amend(service)
        service._mem0_update_storm_escalator.report_storm.assert_called_once()

    @pytest.mark.asyncio
    async def test_metadata_only_calls_never_count(self, stormy):
        """§4's differential bar, made mechanical.

        A mistagged patch is cheap to notice and cheap to correct; a runaway
        silent content rewrite is neither. Counting patches would drown the
        signal the counter exists to raise.
        """
        service, _clock = stormy
        threshold = service.config.mem0_update.storm_threshold

        for _ in range(threshold * 2):
            await service.update_memory(
                memory_id='point-1', project_id='test',
                metadata_patch={'topic': 'x'}, agent_id='recon-stage-1',
            )

        service._mem0_update_storm_escalator.report_storm.assert_not_called()

    @pytest.mark.asyncio
    async def test_counter_is_keyed_per_agent(self, stormy):
        """Two busy-but-innocent agents must not sum into a false alarm."""
        service, _clock = stormy
        threshold = service.config.mem0_update.storm_threshold

        # Each agent gets threshold-1 calls: individually innocent, jointly
        # well past the bar. A shared counter would page here.
        for i in range((threshold - 1) * 2):
            await self._amend(service, agent_id=f'recon-stage-{i % 2}')

        service._mem0_update_storm_escalator.report_storm.assert_not_called()

    @pytest.mark.asyncio
    async def test_breaching_call_still_succeeds_and_is_journaled(self, stormy):
        """Alarm, not rate limiter.

        Blocking would fail a legitimate large consolidation cycle mid-run over
        its own success count — and would do it precisely when the run is going
        well.
        """
        service, _clock = stormy
        journal = _journal_mock()
        service._write_journal = journal
        threshold = service.config.mem0_update.storm_threshold

        result = None
        for _ in range(threshold):
            result = await self._amend(service)

        assert result is not None
        assert result['status'] == 'updated'
        assert result['content_amended'] is True
        assert service.mem0.update.await_count == threshold
        assert journal.log_write_op.await_count == threshold

    @pytest.mark.asyncio
    async def test_calls_outside_the_window_are_evicted(self, stormy):
        """A slow steady rate never trips it."""
        service, clock = stormy
        threshold = service.config.mem0_update.storm_threshold
        window = service.config.mem0_update.storm_window_seconds

        for _ in range(threshold * 3):
            await self._amend(service)
            clock.advance(window)

        service._mem0_update_storm_escalator.report_storm.assert_not_called()

    @pytest.mark.asyncio
    async def test_threshold_change_takes_effect_on_the_next_call(self, stormy):
        """The green-tier leaf is only honest if it is read live per call.

        A threshold captured once at construction would leave
        mem0_update.storm_threshold registered as hot-reloadable while silently
        ignoring reloads — restart-only in disguise.
        """
        service, _clock = stormy
        service.config.mem0_update.storm_threshold = 3

        await self._amend(service)
        await self._amend(service)
        service._mem0_update_storm_escalator.report_storm.assert_not_called()

        service.config.mem0_update.storm_threshold = 2
        await self._amend(service)
        service._mem0_update_storm_escalator.report_storm.assert_called_once()
        assert service._mem0_update_storm_escalator.report_storm.call_args.kwargs[
            'threshold'
        ] == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize('recon', ['absent', 'disabled'])
    async def test_alarm_survives_reconciliation_being_off(self, stormy, recon):
        """The escape hatch must exist unconditionally.

        Reconciliation-disabled is exactly the degraded configuration where an
        unattended rewrite loop is least likely to be noticed any other way, so
        an alarm that vanished with it would be missing when it matters most.
        """
        service, _clock = stormy
        if recon == 'absent':
            service.config.reconciliation = None
        else:
            service.config.reconciliation.enabled = False
        threshold = service.config.mem0_update.storm_threshold

        for _ in range(threshold):
            await self._amend(service)

        service._mem0_update_storm_escalator.report_storm.assert_called_once()

    @pytest.mark.asyncio
    async def test_escalator_failure_never_reaches_the_caller(self, stormy, caplog):
        """The belt to the escalator's braces.

        The escalator is itself never-raise, but the service must not DEPEND on
        that: the write has already landed by the time the alarm runs, so a
        monitoring failure that propagated would turn a completed amendment
        into a tool exception — telling the caller its write failed when it
        did not, and inviting a retry that amends the record twice. Losing the
        signal is strictly the lesser harm, and it is still logged.
        """
        service, _clock = stormy
        service._mem0_update_storm_escalator.report_storm = MagicMock(
            side_effect=RuntimeError('boom')
        )
        threshold = service.config.mem0_update.storm_threshold

        result = None
        with caplog.at_level(logging.ERROR):
            for _ in range(threshold):
                result = await self._amend(service)

        assert result is not None
        assert result['status'] == 'updated'
        assert result['id'] == 'point-1'
        assert result['content_amended'] is True
        assert service.mem0.update.await_count == threshold
        service._mem0_update_storm_escalator.report_storm.assert_called_once()
        assert any(
            'storm escalation failed' in r.getMessage() for r in caplog.records
        ), 'the swallowed failure must still be logged, not silently dropped'

    @pytest.mark.asyncio
    async def test_dormant_agent_counters_are_evicted(self, stormy):
        """Counters are keyed by an UNBOUNDED, caller-supplied ``agent_id``.

        The gate is a self-reported prefix match, so a widened prefix admits
        arbitrary suffixes (``recon-stage-1-run-<uuid>`` mints a fresh key
        every run). Each counter self-prunes its deque, but without an eviction
        sweep the counter OBJECTS accumulate for the process lifetime — small
        each, unbounded in total, in a server that runs for weeks between
        restarts.
        """
        service, clock = stormy
        window = service.config.mem0_update.storm_window_seconds

        for i in range(5):
            await self._amend(service, agent_id=f'recon-stage-1-run-{i}')
        assert len(service.mem0_update_storm_tracked_agents) == 5

        # Every one of those agents has now gone quiet for a full window.
        clock.advance(window + 1)
        await self._amend(service, agent_id='recon-stage-2')

        assert service.mem0_update_storm_tracked_agents == {'recon-stage-2'}, (
            'a counter whose window has emptied carries no state that could '
            'change a later decision, so it must not survive'
        )

    @pytest.mark.asyncio
    async def test_a_malformed_storm_leaf_tracks_no_agent(self, stormy):
        """A bad leaf disables the alarm; it must not also leak a key per agent.

        The sweep never runs while the leaf is bad, so a counter minted per
        agent BEFORE the config check would accumulate without bound for as
        long as the leaf stays malformed.
        """
        service, _clock = stormy
        service.config.mem0_update.storm_threshold = 'ten'

        for i in range(3):
            await self._amend(service, agent_id=f'recon-stage-1-run-{i}')

        assert service.mem0_update_storm_tracked_agents == frozenset()

    @pytest.mark.asyncio
    async def test_eviction_does_not_disarm_a_live_burst(self, stormy):
        """The sweep must only ever drop counters that have gone quiet."""
        service, clock = stormy
        threshold = service.config.mem0_update.storm_threshold
        window = service.config.mem0_update.storm_window_seconds

        # A slow burst from one agent, interleaved with chatter from throwaway
        # agent_ids that each go dormant. The sweep runs on every amend.
        for i in range(threshold - 1):
            await self._amend(service, agent_id='recon-stage-1')
            await self._amend(service, agent_id=f'throwaway-{i}')
            clock.advance(window / (threshold * 2))

        service._mem0_update_storm_escalator.report_storm.assert_not_called()
        await self._amend(service, agent_id='recon-stage-1')

        service._mem0_update_storm_escalator.report_storm.assert_called_once()
        assert service._mem0_update_storm_escalator.report_storm.call_args.kwargs[
            'agent_id'
        ] == 'recon-stage-1'

    def test_escalator_is_constructed_unconditionally(self, service):
        """Owned by MemoryService — never borrowed from a conditional component."""
        from fused_memory.middleware.mem0_update_storm_escalator import (
            Mem0UpdateStormEscalator,
        )

        assert isinstance(service._mem0_update_storm_escalator, Mem0UpdateStormEscalator)


@pytest.mark.skipif(
    not storm_mod.HAS_ESCALATION,
    reason='escalation package not installed in this environment',
)
class TestUpdateMemoryStormFilesIntoTheProjectQueue:
    """An update_memory burst lands as a record in the right project's queue.

    Drives the REAL escalator into real queue files under tmp_path through the
    public surface, so it fails whichever link breaks: the registry seed, its
    forwarding to the escalator, or the project_id -> root resolution.
    """

    AGENT = 'recon-stage-memory_consolidator'

    @staticmethod
    def _filed(root):
        queue_files = sorted(escalation_queue_dir(root).glob('esc-*.json'))
        return [json.loads(path.read_text()) for path in queue_files]

    async def _amend(self, service, project_id, times):
        for _ in range(times):
            await service.update_memory(
                memory_id='point-1', project_id=project_id,
                content='amended text', reason='consolidation',
                agent_id=self.AGENT,
            )

    @pytest.mark.asyncio
    async def test_a_never_wired_service_files_into_an_env_registered_root(
        self, mock_config, monkeypatch, tmp_path,
    ):
        """The alarm defends itself: startup wiring is not its only registry source."""
        root = tmp_path / 'storm_proj'
        root.mkdir()
        monkeypatch.setenv(KNOWN_PROJECT_ROOTS_ENV, str(root))
        service = _mocked_service_with_env_seed(mock_config)
        service.config.mem0_update.storm_threshold = 3

        await self._amend(service, resolve_project_id_for_root(root), times=3)

        filed = self._filed(root)
        assert len(filed) == 1, filed
        assert filed[0]['category'] == 'mem0_in_place_update_storm'
        assert self.AGENT in filed[0]['summary']

    @pytest.mark.asyncio
    async def test_startup_wiring_replaces_the_env_seed(
        self, mock_config, monkeypatch, tmp_path,
    ):
        """The startup snapshot wins over the seed, and the setter reaches the escalator."""
        root_env = tmp_path / 'seeded' / 'storm_proj'
        root_env.mkdir(parents=True)
        root_wired = tmp_path / 'wired'
        root_wired.mkdir()
        monkeypatch.setenv(KNOWN_PROJECT_ROOTS_ENV, str(root_env))
        service = _mocked_service_with_env_seed(mock_config)
        service.config.mem0_update.storm_threshold = 3
        project_id = resolve_project_id_for_root(root_env)

        service.set_known_projects({project_id: str(root_wired)})
        await self._amend(service, project_id, times=3)

        assert len(self._filed(root_wired)) == 1
        assert self._filed(root_env) == []

    @pytest.mark.asyncio
    async def test_the_seed_never_consults_taskmaster_project_root(
        self, mock_config, tmp_path, caplog,
    ):
        """taskmaster.project_root defaults to '.', so seeding from it would misfile.

        With no env registry the burst must be logged and filed nowhere, even
        into a real directory the config names.
        """
        primary = tmp_path / 'primary_proj'
        primary.mkdir()
        mock_config.taskmaster = TaskmasterConfig(project_root=str(primary))
        service = _mocked_service_with_env_seed(mock_config)
        service.config.mem0_update.storm_threshold = 3
        project_id = resolve_project_id_for_root(primary)

        with caplog.at_level(logging.WARNING, logger=storm_mod.__name__):
            await self._amend(service, project_id, times=3)

        assert self._filed(primary) == []
        assert any(
            record.name == storm_mod.__name__
            and record.levelno == logging.WARNING
            and project_id in record.getMessage()
            for record in caplog.records
        ), [record.getMessage() for record in caplog.records]

    @pytest.mark.asyncio
    async def test_one_agent_amending_in_two_projects_files_a_per_project_count(
        self, mock_config, build_memory_service, tmp_path,
    ):
        """A recon stage id carries no project, so one agent amends in many.

        The count filed into a project's queue must be reproducible from that
        project's own journal rows, never pooled across projects.
        """
        root_a = tmp_path / 'a'
        root_b = tmp_path / 'b'
        root_a.mkdir()
        root_b.mkdir()
        service = _mocked_service(mock_config, build_memory_service)
        service.config.mem0_update.storm_threshold = 3
        service.set_known_projects({'proj_a': str(root_a), 'proj_b': str(root_b)})

        await self._amend(service, 'proj_a', times=2)
        await self._amend(service, 'proj_b', times=2)

        assert self._filed(root_a) == []
        assert self._filed(root_b) == []

        await self._amend(service, 'proj_b', times=1)

        filed = self._filed(root_b)
        assert len(filed) == 1, filed
        assert 'count=3' in filed[0]['detail'].splitlines()
        assert 'proj_b' in filed[0]['summary']
        assert self._filed(root_a) == []
        assert service.mem0_update_storm_tracked_agents == frozenset({self.AGENT})


class TestUpdateEdgeVerification:
    """Tests for the post-write persistence verification in update_edge (Guard 2)."""

    @pytest.mark.asyncio
    async def test_update_edge_returns_verified_true_when_readback_matches(self, service):
        """When get_edge_text returns the same fact text, verified must be True."""
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'new fact', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_text = AsyncMock(return_value=('Edge', 'new fact'))

        result = await service.update_edge(
            edge_uuid='e-1', fact='new fact', project_id='test'
        )

        assert result['verified'] is True
        service.graphiti.get_edge_text.assert_called_once_with('e-1', group_id='test')

    @pytest.mark.asyncio
    async def test_update_edge_returns_verified_false_when_readback_differs(self, service):
        """When get_edge_text returns a different fact text, verified must be False."""
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'new fact', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_text = AsyncMock(
            return_value=('Edge', 'old stale fact')
        )

        result = await service.update_edge(
            edge_uuid='e-1', fact='new fact', project_id='test'
        )

        assert result['verified'] is False

    @pytest.mark.asyncio
    async def test_update_edge_returns_verified_false_when_readback_raises(self, service):
        """When get_edge_text raises EdgeNotFoundError, verified must be False
        and verification_error must be a non-empty string mentioning EdgeNotFoundError.
        The save itself succeeded — do NOT re-raise the readback exception.
        """
        from graphiti_core.errors import EdgeNotFoundError

        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'new fact', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_text = AsyncMock(
            side_effect=EdgeNotFoundError('e-1')
        )

        result = await service.update_edge(
            edge_uuid='e-1', fact='new fact', project_id='test'
        )

        assert result['verified'] is False
        assert 'verification_error' in result
        assert 'EdgeNotFoundError' in result['verification_error']
        assert result['verification_error']  # non-empty string

    @pytest.mark.asyncio
    async def test_update_edge_invalid_at_only_returns_verified_true_without_readback(
        self, service
    ):
        """When only invalid_at is supplied (no fact), verified must be True
        and get_edge_text must NOT be called.
        """
        from datetime import UTC, datetime

        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'unchanged', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_text = AsyncMock()

        ts = datetime(2026, 5, 4, tzinfo=UTC)
        result = await service.update_edge(
            edge_uuid='e-1', project_id='test', invalid_at=ts
        )

        assert result['verified'] is True
        service.graphiti.get_edge_text.assert_not_called()

    @pytest.mark.asyncio
    async def test_update_edge_with_empty_string_fact_runs_verification(self, service):
        """fact='' is not None so get_edge_text must still be called and verified computed.

        Guards against an accidental future change from ``if fact is not None:``
        to ``if fact:`` which would silently skip verification for empty-string
        facts and regress the invalid_at-only bypass.
        """
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': '', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_text = AsyncMock(return_value=('Edge', ''))

        result = await service.update_edge(
            edge_uuid='e-1', fact='', project_id='test'
        )

        service.graphiti.get_edge_text.assert_called_once_with('e-1', group_id='test')
        assert result['verified'] is True

    @pytest.mark.asyncio
    async def test_update_edge_logs_verified_in_journal(self, service):
        """The verified field must appear in the result_summary logged to the write journal."""
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'new fact', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_text = AsyncMock(return_value=('Edge', 'new fact'))
        journal_mock = MagicMock()
        journal_mock.log_write_op = AsyncMock()
        journal_mock.log_backend_op = AsyncMock()
        service._write_journal = journal_mock

        # --- matching readback: verified=True ---
        await service.update_edge(edge_uuid='e-1', fact='new fact', project_id='test')

        call_args = journal_mock.log_write_op.call_args
        result_summary = call_args.kwargs.get('result_summary', {})
        assert result_summary.get('verified') is True
        assert result_summary.get('status') == 'updated'

        # --- mismatched readback: verified=False ---
        journal_mock.log_write_op.reset_mock()
        service.graphiti.get_edge_text = AsyncMock(return_value=('Edge', 'stale'))

        await service.update_edge(edge_uuid='e-1', fact='new fact', project_id='test')

        call_args = journal_mock.log_write_op.call_args
        result_summary = call_args.kwargs.get('result_summary', {})
        assert result_summary.get('verified') is False


class TestSearchDeleteRoundtrip:
    @pytest.mark.asyncio
    async def test_search_then_delete_graphiti_roundtrip(self, service):
        """End-to-end contract test: search returns edge UUIDs that work with delete_memory."""
        from _fm_helpers import MockEdge

        edge_uuid = '00000000-0000-4000-8000-000000000042'
        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Payment gateway depends on billing API',
                uuid=edge_uuid,
            ),
        ])
        service.mem0.search = AsyncMock(return_value={'results': []})

        # Step 1: Search
        results = await service.search(query='payment', project_id='test')
        assert len(results) >= 1
        graphiti_result = next(
            r for r in results if r.source_store == SourceStore.graphiti
        )
        assert graphiti_result.id == edge_uuid

        # Step 2: Delete using search result's id and source_store
        result = await service.delete_memory(
            memory_id=graphiti_result.id,
            store=graphiti_result.source_store.value,
            project_id='test',
        )
        assert result['status'] == 'deleted'
        assert result['store'] == 'graphiti'

        # Verify remove_edge was called with the correct edge UUID
        service.graphiti.remove_edge.assert_called_once_with(edge_uuid, group_id='test')
        # Verify remove_episode was NOT called (edge != episode)
        service.graphiti.remove_episode.assert_not_called()


class TestDeleteEpisode:
    @pytest.mark.asyncio
    async def test_delete_episode_still_uses_remove_episode(self, service):
        """Regression guard: delete_episode must continue to call remove_episode
        (not the new remove_edge), since episodes are EpisodicNodes."""
        await service.delete_episode(episode_id='ep-uuid-123', project_id='test')
        service.graphiti.remove_episode.assert_called_once_with('ep-uuid-123', group_id='test')
        service.graphiti.remove_edge.assert_not_called()


class TestClose:
    @pytest.mark.asyncio
    async def test_close_calls_all_sub_resource_close_methods(self, service):
        """Bug 3: close() must close durable_queue, graphiti, mem0,
        _write_journal, and _event_buffer — not just the first two.
        """
        # Wire up mock close() on all sub-resources
        service.graphiti.close = AsyncMock()
        service.mem0.close = AsyncMock()

        mock_journal = MagicMock()
        mock_journal.close = AsyncMock()
        service._write_journal = mock_journal

        mock_buffer = MagicMock()
        mock_buffer.close = AsyncMock()
        service._event_buffer = mock_buffer

        await service.close()

        service.durable_queue.close.assert_called_once()
        service.graphiti.close.assert_called_once()
        service.mem0.close.assert_called_once()
        mock_journal.close.assert_called_once()
        mock_buffer.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_close_closes_router_and_classifier(self, service):
        service.graphiti.close = AsyncMock()
        service.mem0.close = AsyncMock()
        service.router.close = AsyncMock()
        service.classifier.close = AsyncMock()

        await service.close()

        service.router.close.assert_awaited_once()
        service.classifier.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_durable_flush_closes_run_before_sdk_pool_releases(self, service):
        service._write_journal = MagicMock()
        service._event_buffer = MagicMock()
        service.planned_episode_registry = MagicMock()
        order: list[str] = []
        for label, resource in (
            ('durable_queue', service.durable_queue),
            ('graphiti', service.graphiti),
            ('mem0', service.mem0),
            ('write_journal', service._write_journal),
            ('event_buffer', service._event_buffer),
            ('planned_episode_registry', service.planned_episode_registry),
            ('classifier', service.classifier),
            ('router', service.router),
        ):
            resource.close = AsyncMock(side_effect=lambda label=label: order.append(label))

        await service.close()

        assert sorted(order) == sorted(
            [
                'durable_queue', 'graphiti', 'mem0', 'write_journal',
                'event_buffer', 'planned_episode_registry', 'classifier', 'router',
            ]
        )
        for durable in ('write_journal', 'event_buffer', 'planned_episode_registry'):
            for pool in ('classifier', 'router'):
                assert order.index(durable) < order.index(pool), order


# The logger MemoryService.close() reports sub-close failures on. Single-sourced
# so the caplog LEVEL scope (`at_level(logger=...)`) and the record FILTER below
# can never drift apart: caplog's handler sits on the ROOT logger, so `at_level`
# scopes only the level, not the capture. ERROR records emitted by unrelated
# loggers still land in caplog.records — notably asyncio's "Task exception was
# never retrieved", logged when the GC finalises a task leaked by an earlier test
# (e.g. an unclosed httpx.AsyncClient whose event loop is already closed). That
# arrives at a nondeterministic point in the session, so a count taken over every
# logger is a latent flake rather than a real assertion about close().
_CLOSE_LOGGER = 'fused_memory.services.memory_service'


class TestCloseLogsExceptions:
    """Tests that MemoryService.close() logs exceptions via logger.exception
    and continues closing remaining resources (failure isolation)."""

    def _make_resource_mocks(self, service):
        """Wire all six resources with AsyncMock close() methods and return a
        name-to-mock mapping for assertion convenience."""
        service.graphiti.close = AsyncMock()
        service.mem0.close = AsyncMock()

        mock_journal = MagicMock()
        mock_journal.close = AsyncMock()
        service._write_journal = mock_journal

        mock_buffer = MagicMock()
        mock_buffer.close = AsyncMock()
        service._event_buffer = mock_buffer

        mock_registry = MagicMock()
        mock_registry.close = AsyncMock()
        service.planned_episode_registry = mock_registry

        return {
            'durable_queue': service.durable_queue,
            'graphiti': service.graphiti,
            'mem0': service.mem0,
            '_write_journal': service._write_journal,
            '_event_buffer': service._event_buffer,
            'planned_episode_registry': service.planned_episode_registry,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'failing_resource,log_fragment',
        [
            ('durable_queue', 'durable_queue'),
            ('graphiti', 'graphiti'),
            ('mem0', 'mem0'),
            ('_write_journal', 'write_journal'),
            ('_event_buffer', 'event_buffer'),
            ('planned_episode_registry', 'planned_episode_registry'),
        ],
    )
    async def test_close_logs_exception_per_resource(
        self, service, caplog, failing_resource, log_fragment
    ):
        """Each resource failure is logged at ERROR (logger.exception) and
        does NOT prevent the remaining resources from being closed."""
        resources = self._make_resource_mocks(service)

        # Make ONLY the failing resource raise
        resources[failing_resource].close.side_effect = RuntimeError('boom')

        with caplog.at_level(logging.ERROR, logger=_CLOSE_LOGGER):
            # Must NOT raise
            await service.close()

        # All six resources must have been awaited (failure isolation)
        for _name, resource in resources.items():
            resource.close.assert_awaited_once()

        # Exactly one ERROR record *from close()* — see _CLOSE_LOGGER on why the
        # filter must scope by logger name and not by level alone.
        error_records = [
            r for r in caplog.records
            if r.levelno == logging.ERROR and r.name == _CLOSE_LOGGER
        ]
        assert len(error_records) == 1, (
            f'Expected 1 ERROR record, got {len(error_records)}: '
            f'{[r.message for r in error_records]}'
        )
        record = error_records[0]
        assert 'MemoryService.close' in record.message
        assert f'{log_fragment}.close failed' in record.message
        # logger.exception sets exc_info — verify traceback is captured
        assert record.exc_info is not None, (
            'Expected exc_info to be populated (use logger.exception, not logger.error)'
        )

    @pytest.mark.asyncio
    async def test_close_does_not_raise_when_every_resource_fails(self, service, caplog):
        """When all six resources raise, close() logs six ERROR records and never re-raises."""
        resources = self._make_resource_mocks(service)

        # Wire ALL resources to fail with distinct exceptions
        resources['durable_queue'].close.side_effect = RuntimeError('dq-fail')
        resources['graphiti'].close.side_effect = ValueError('graphiti-fail')
        resources['mem0'].close.side_effect = OSError('mem0-fail')
        resources['_write_journal'].close.side_effect = RuntimeError('journal-fail')
        resources['_event_buffer'].close.side_effect = TimeoutError('buffer-fail')
        resources['planned_episode_registry'].close.side_effect = RuntimeError('registry-fail')

        with caplog.at_level(logging.ERROR, logger=_CLOSE_LOGGER):
            # Must NOT raise even when every resource fails
            await service.close()

        # All six must have been attempted
        for _name, resource in resources.items():
            resource.close.assert_awaited_once()

        # Exactly six ERROR records *from close()* — see _CLOSE_LOGGER on why the
        # filter must scope by logger name and not by level alone.
        error_records = [
            r for r in caplog.records
            if r.levelno == logging.ERROR and r.name == _CLOSE_LOGGER
        ]
        assert len(error_records) == 6, (
            f'Expected 6 ERROR records, got {len(error_records)}'
        )
        # Every record has exc_info (logger.exception, not logger.error)
        for record in error_records:
            assert record.exc_info is not None, (
                f'Expected exc_info on record: {record.message}'
            )


class TestCloseBoundsSlowSubclose:
    """Task 2701: each sub-close is individually time-boxed so a hung
    network-driver teardown (graphiti/mem0) cannot consume the whole
    shutdown budget or starve the durable-flush closes that follow it."""

    def _wire_resources(self, service):
        """Wire the six storage sub-resources with AsyncMock close() methods
        and return a name->mock mapping (mirrors
        TestCloseLogsExceptions._make_resource_mocks). The classifier and
        router SDK-pool releases are left real."""
        service.graphiti.close = AsyncMock()
        service.mem0.close = AsyncMock()

        mock_journal = MagicMock()
        mock_journal.close = AsyncMock()
        service._write_journal = mock_journal

        mock_buffer = MagicMock()
        mock_buffer.close = AsyncMock()
        service._event_buffer = mock_buffer

        mock_registry = MagicMock()
        mock_registry.close = AsyncMock()
        service.planned_episode_registry = mock_registry

        return {
            'durable_queue': service.durable_queue,
            'graphiti': service.graphiti,
            'mem0': service.mem0,
            '_write_journal': service._write_journal,
            '_event_buffer': service._event_buffer,
            'planned_episode_registry': service.planned_episode_registry,
        }

    @pytest.mark.asyncio
    async def test_hung_subclose_is_bounded_and_does_not_starve_durable_flush(
        self, service, monkeypatch
    ):
        """A hung graphiti.close() is time-boxed at _SUBCLOSE_TIMEOUT, so
        close() still returns promptly AND every resource ordered after
        graphiti (mem0, write_journal, event_buffer, registry) is still
        closed (the durable flush is not starved)."""
        # Small per-sub cap keeps the test fast. raising=False so the RED
        # phase (constant not yet defined) still exercises close(), failing
        # at the behavioural 2.0s bound rather than at patch setup.
        monkeypatch.setattr(
            memory_service, '_SUBCLOSE_TIMEOUT', 0.2, raising=False
        )
        resources = self._wire_resources(service)

        async def _hang(*_args, **_kwargs):
            await asyncio.sleep(3600)

        service.graphiti.close = AsyncMock(side_effect=_hang)

        # Bounded: despite graphiti hanging, close() completes far under 2.0s.
        # Fails today (unbounded await) — wait_for raises TimeoutError.
        await asyncio.wait_for(service.close(), timeout=2.0)

        # durable_queue (ordered BEFORE graphiti) ran.
        resources['durable_queue'].close.assert_awaited_once()
        # Every resource ordered AFTER the hung graphiti still closed.
        for name in ('mem0', '_write_journal', '_event_buffer', 'planned_episode_registry'):
            resources[name].close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_subclose_overrun_emits_diagnostic_naming_culprit(
        self, service, caplog, monkeypatch
    ):
        """A sub-close overrun emits exactly one WARNING that names BOTH the
        overrunning sub-close (its label) and the timeout value, so the restart
        journal identifies which backend hung. close() still returns and the
        resources ordered after the culprit still close."""
        monkeypatch.setattr(
            memory_service, '_SUBCLOSE_TIMEOUT', 0.2, raising=False
        )
        resources = self._wire_resources(service)

        async def _hang(*_args, **_kwargs):
            await asyncio.sleep(3600)

        service.mem0.close = AsyncMock(side_effect=_hang)

        with caplog.at_level(
            logging.WARNING, logger='fused_memory.services.memory_service'
        ):
            await asyncio.wait_for(service.close(), timeout=2.0)

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1, (
            f'Expected exactly one overrun WARNING, got {len(warnings)}: '
            f'{[r.getMessage() for r in warnings]}'
        )
        msg = warnings[0].getMessage()
        assert 'mem0' in msg, f'WARNING must name the overrunning sub-close: {msg!r}'
        assert '0.2' in msg, f'WARNING must name the timeout value: {msg!r}'

        # Resources ordered AFTER the hung mem0 still closed (not starved).
        resources['_write_journal'].close.assert_awaited_once()
        resources['_event_buffer'].close.assert_awaited_once()
        resources['planned_episode_registry'].close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_two_hung_subcloses_each_warn_and_do_not_starve_the_rest(
        self, service, caplog, monkeypatch
    ):
        """Two simultaneously-hung sub-closes (graphiti AND mem0) are each
        independently time-boxed: close() still returns bounded, emits TWO
        distinct WARNINGs (one per culprit, each naming its own label), and every
        durable-flush close ordered after them still runs. Locks in the 'no single
        backend starves the rest' invariant across MULTIPLE concurrent hangs — the
        single-hang tests above would not catch a regression that let a second
        backend hang unbounded or that double-cancelled one culprit."""
        monkeypatch.setattr(
            memory_service, '_SUBCLOSE_TIMEOUT', 0.2, raising=False
        )
        resources = self._wire_resources(service)

        async def _hang(*_args, **_kwargs):
            await asyncio.sleep(3600)

        # Both network drivers hang. The two 0.2s caps apply sequentially
        # (~0.4s total), still far under the 2.0s bound.
        service.graphiti.close = AsyncMock(side_effect=_hang)
        service.mem0.close = AsyncMock(side_effect=_hang)

        with caplog.at_level(
            logging.WARNING, logger='fused_memory.services.memory_service'
        ):
            await asyncio.wait_for(service.close(), timeout=2.0)

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 2, (
            f'Expected two overrun WARNINGs (one per hung sub-close), got '
            f'{len(warnings)}: {[r.getMessage() for r in warnings]}'
        )
        messages = [r.getMessage() for r in warnings]
        # Each hung backend named in its own distinct WARNING (not one WARNING
        # naming both, nor a doubled WARNING for a single culprit).
        assert any('graphiti' in m for m in messages), (
            f'Expected a WARNING naming graphiti: {messages!r}'
        )
        assert any('mem0' in m for m in messages), (
            f'Expected a WARNING naming mem0: {messages!r}'
        )
        # Both WARNINGs carry the timeout value.
        for m in messages:
            assert '0.2' in m, f'WARNING must name the timeout value: {m!r}'

        # durable_queue (ordered BEFORE both hangs) ran, and every durable-flush
        # close ordered AFTER them still ran — neither hang starved the rest.
        resources['durable_queue'].close.assert_awaited_once()
        for name in ('_write_journal', '_event_buffer', 'planned_episode_registry'):
            resources[name].close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_hung_sdk_pool_release_is_bounded_below_the_backend_budget(
        self, service, caplog
    ):
        """An SDK connection-pool release only drops local idle sockets, so its
        real budget is far tighter than a storage backend's: a hung classifier
        release lets close() return inside 2.0s with no timeout monkeypatched,
        and the router release after it still runs."""
        resources = self._wire_resources(service)
        service.router.close = AsyncMock()

        async def _hang(*_args, **_kwargs):
            await asyncio.sleep(3600)

        service.classifier.close = AsyncMock(side_effect=_hang)

        with caplog.at_level(logging.WARNING, logger=_CLOSE_LOGGER):
            await asyncio.wait_for(service.close(), timeout=2.0)

        service.router.close.assert_awaited_once()
        for resource in resources.values():
            resource.close.assert_awaited_once()
        warnings = [
            r for r in caplog.records
            if r.levelno == logging.WARNING and r.name == _CLOSE_LOGGER
        ]
        assert len(warnings) == 1, [r.getMessage() for r in warnings]
        assert 'classifier' in warnings[0].getMessage()


class TestGraphitiBackendRemoveEdge:
    @pytest.mark.asyncio
    async def test_graphiti_backend_remove_edge(self, mock_config):
        """Unit test for GraphitiBackend.remove_edge — should call
        EntityEdge.get_by_uuid then edge.delete."""
        from fused_memory.backends.graphiti_client import GraphitiBackend

        backend = GraphitiBackend(mock_config)
        # Provide a mock driver so _require_driver succeeds
        mock_driver = MagicMock()
        mock_cloned_driver = MagicMock()
        mock_driver.clone = MagicMock(return_value=mock_cloned_driver)
        backend._driver = mock_driver
        backend.client = MagicMock()

        mock_edge = AsyncMock()
        mock_edge.delete = AsyncMock()

        with patch(
            'fused_memory.backends.graphiti_client.EntityEdge'
        ) as MockEntityEdge:
            MockEntityEdge.get_by_uuid = AsyncMock(return_value=mock_edge)
            await backend.remove_edge('test-edge-uuid', group_id='test')

            MockEntityEdge.get_by_uuid.assert_called_once_with(
                mock_cloned_driver, 'test-edge-uuid'
            )
            mock_edge.delete.assert_called_once_with(mock_cloned_driver)


class TestMem0BackendAddInferContract:
    """Mem0Backend.add must pin infer=False so Mem0 stores distilled
    content verbatim instead of silently dropping it when its LLM
    fact-extractor finds no declarative facts (the Task-360/1040 bug).
    """

    @pytest.mark.asyncio
    async def test_add_passes_infer_false_to_async_memory(self, mock_config):
        from fused_memory.backends.mem0_client import Mem0Backend

        backend = Mem0Backend(mock_config)

        mock_instance = MagicMock()
        mock_instance.add = AsyncMock(
            return_value={'results': [{'id': 'mem0-new', 'event': 'ADD'}]}
        )
        backend._instances = {'autopilot_video': mock_instance}

        scope = Scope(project_id='autopilot_video', agent_id='t')
        result = await backend.add(
            content='ATTRIBUTION_STUB_GUARDRAIL: do not fabricate...',
            scope=scope,
            metadata={'category': 'preferences_and_norms'},
        )

        mock_instance.add.assert_awaited_once()
        call_kwargs = mock_instance.add.call_args.kwargs
        assert call_kwargs.get('infer') is False, (
            'Mem0Backend.add must call AsyncMemory.add with infer=False; '
            'otherwise the LLM fact-extractor silently drops '
            'normative/procedural content and returns empty results.'
        )
        assert result == {'results': [{'id': 'mem0-new', 'event': 'ADD'}]}


class TestGraphitiBackendClose:
    @pytest.mark.asyncio
    async def test_close_awaits_close_on_all_cloned_drivers(self, mock_config):
        """GraphitiBackend.close() must await close() on every cached cloned driver."""
        from fused_memory.backends.graphiti_client import GraphitiBackend

        backend = GraphitiBackend(mock_config)

        # Primary driver mock
        backend._driver = MagicMock()
        backend._driver.close = AsyncMock()

        # Two cloned-driver mocks
        clone_a = MagicMock()
        clone_a.close = AsyncMock()
        clone_b = MagicMock()
        clone_b.close = AsyncMock()
        backend._cloned_drivers = {'group-a': clone_a, 'group-b': clone_b}

        await backend.close()

        clone_a.close.assert_awaited_once()
        clone_b.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_close_clears_cloned_drivers_dict(self, mock_config):
        """GraphitiBackend.close() must clear _cloned_drivers after closing them."""
        from fused_memory.backends.graphiti_client import GraphitiBackend

        backend = GraphitiBackend(mock_config)

        # Primary driver mock
        backend._driver = MagicMock()
        backend._driver.close = AsyncMock()

        # Two cloned-driver mocks
        clone_a = MagicMock()
        clone_a.close = AsyncMock()
        clone_b = MagicMock()
        clone_b.close = AsyncMock()
        backend._cloned_drivers = {'group-a': clone_a, 'group-b': clone_b}

        await backend.close()

        assert backend._cloned_drivers == {}

    @pytest.mark.asyncio
    async def test_close_resilient_to_cloned_driver_close_error(self, mock_config):
        """A failing clone.close() must not prevent other clones or the primary from closing."""
        from fused_memory.backends.graphiti_client import GraphitiBackend

        backend = GraphitiBackend(mock_config)

        # Primary driver mock — save close reference before close() nulls _driver
        primary_driver = MagicMock()
        primary_close = AsyncMock()
        primary_driver.close = primary_close
        backend._driver = primary_driver

        # clone_a raises, clone_b should still be closed
        clone_a = MagicMock()
        clone_a.close = AsyncMock(side_effect=RuntimeError('boom'))
        clone_b = MagicMock()
        clone_b.close = AsyncMock()
        backend._cloned_drivers = {'group-a': clone_a, 'group-b': clone_b}

        # Must not raise
        await backend.close()

        # clone_b still closed despite clone_a raising
        clone_b.close.assert_awaited_once()
        # Primary driver still closed
        primary_close.assert_awaited_once()
        # Dict cleared
        assert backend._cloned_drivers == {}
        # Primary driver nulled out
        assert backend._driver is None


class TestGetEpisodes:
    @pytest.mark.asyncio
    async def test_returns_list(self, service):
        episodes = await service.get_episodes(project_id='test')
        assert isinstance(episodes, list)

    @pytest.mark.asyncio
    async def test_none_created_at_returns_none(self, service):
        """When an episode has created_at=None, the dict value should be None (not 'None')."""
        mock_ep = MagicMock()
        mock_ep.uuid = 'ep-uuid-1'
        mock_ep.name = 'test episode'
        mock_ep.content = 'some content'
        mock_ep.created_at = None
        mock_ep.source = None
        mock_ep.group_id = 'test'
        service.graphiti.retrieve_episodes = AsyncMock(return_value=[mock_ep])

        episodes = await service.get_episodes(project_id='test')

        assert len(episodes) == 1
        assert episodes[0]['created_at'] is None, (
            f"Expected None but got {episodes[0]['created_at']!r} — str(None) bug"
        )

    @pytest.mark.asyncio
    async def test_non_utc_offset_normalized_to_canonical_utc_iso8601(self, service):
        """created_at with a non-UTC offset must be normalized, not str()-passthrough."""
        non_utc = datetime(2026, 5, 1, 9, 30, tzinfo=timezone(timedelta(hours=5)))
        mock_ep = MagicMock()
        mock_ep.uuid = 'ep-uuid-1'
        mock_ep.name = 'test episode'
        mock_ep.content = 'some content'
        mock_ep.created_at = non_utc
        mock_ep.source = None
        mock_ep.group_id = 'test'
        service.graphiti.retrieve_episodes = AsyncMock(return_value=[mock_ep])

        episodes = await service.get_episodes(project_id='test')

        created_at = episodes[0]['created_at']
        assert created_at == non_utc.astimezone(UTC).isoformat()
        assert 'T' in created_at
        assert created_at.endswith('+00:00')

    @pytest.mark.asyncio
    async def test_mixed_offsets_emit_lexically_non_increasing_created_at(self, service):
        """Emitted created_at strings must sort lexically iff the instants do.

        str(created_at) preserves each episode's stored UTC offset, so two
        episodes with the same *instant* ordering but different offsets can
        emit strings that compare out of order (an apparent non-monotonic
        result on the observed/serialized path). Constructing from explicit
        UTC instants and then converting to differing display offsets
        isolates that: the instants are non-increasing by construction, but
        the raw str() reprs (mismatched offsets) are not lexically
        non-increasing, while the canonical UTC ISO-8601 reprs are.
        """
        later_instant = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
        earlier_instant = datetime(2026, 6, 1, 8, 0, tzinfo=UTC)
        ep1_created = later_instant.astimezone(timezone(timedelta(hours=-3)))
        ep2_created = earlier_instant.astimezone(timezone(timedelta(hours=5)))

        mock_ep1 = MagicMock()
        mock_ep1.uuid = 'ep-1'
        mock_ep1.name = 'e1'
        mock_ep1.content = 'c1'
        mock_ep1.created_at = ep1_created
        mock_ep1.source = None
        mock_ep1.group_id = 'test'

        mock_ep2 = MagicMock()
        mock_ep2.uuid = 'ep-2'
        mock_ep2.name = 'e2'
        mock_ep2.content = 'c2'
        mock_ep2.created_at = ep2_created
        mock_ep2.source = None
        mock_ep2.group_id = 'test'

        service.graphiti.retrieve_episodes = AsyncMock(return_value=[mock_ep1, mock_ep2])

        episodes = await service.get_episodes(project_id='test')

        created_ats = [ep['created_at'] for ep in episodes]
        assert created_ats == [
            later_instant.astimezone(UTC).isoformat(),
            earlier_instant.astimezone(UTC).isoformat(),
        ]
        assert created_ats == sorted(created_ats, reverse=True)


class TestGetEpisodeContent:
    """Tests for MemoryService.get_episode_content() (task 2033).

    Thin passthrough to graphiti.get_episode_by_uuid that extracts just the
    episode's content string. Backs the reconciliation promotion-time
    batch-plan gate, which needs the original episode text (not just edge
    fact text, which is all MemoryResult carries) to run
    is_batch_plan_framing on.
    """

    @pytest.mark.asyncio
    async def test_returns_episode_content_string(self, service):
        service.graphiti.get_episode_by_uuid = AsyncMock(
            return_value=types.SimpleNamespace(
                content='Merge-queue batch queued as df 1985-2002'
            )
        )

        result = await service.get_episode_content('ep-x', 'proj')

        assert result == 'Merge-queue batch queued as df 1985-2002'
        service.graphiti.get_episode_by_uuid.assert_awaited_once_with(
            'ep-x', group_id='proj'
        )

    @pytest.mark.asyncio
    async def test_missing_episode_returns_none(self, service):
        """When graphiti returns None (episode not found), return None rather than raising."""
        service.graphiti.get_episode_by_uuid = AsyncMock(return_value=None)

        result = await service.get_episode_content('ep-missing', 'proj')

        assert result is None


class TestIsRateLimitOrQuotaError:
    """Classification contract for _is_rate_limit_or_quota_error (task 2448).

    Pins which exceptions count as an embedding-provider rate-limit/quota
    error (and therefore trigger get_entity's degraded fallback) versus
    which must keep propagating as hard errors. Note the predicate matches
    ANY openai.RateLimitError or duck-typed status_code==429 — it does not
    distinguish hard quota exhaustion (insufficient_quota) from a transient,
    retryable too-many-requests rate limit; both degrade get_entity the same
    way since it has no retry loop of its own.
    """

    def test_real_openai_rate_limit_error_matches(self):
        """A real openai.RateLimitError (429, code=insufficient_quota) matches."""
        exc = _make_rate_limit_error()
        assert _is_rate_limit_or_quota_error(exc) is True

    def test_duck_typed_status_code_429_matches(self):
        """A non-openai exception with a duck-typed status_code == 429 matches,
        even with no insufficient_quota code/message — this predicate matches
        transient/retryable 429s too, not just hard quota exhaustion."""

        class FakeQuotaError(Exception):
            status_code = 429

        assert _is_rate_limit_or_quota_error(FakeQuotaError('rate limited')) is True

    def test_message_containing_insufficient_quota_matches(self):
        """An exception whose str() contains 'insufficient_quota' matches."""
        exc = Exception('insufficient_quota: no credits left')
        assert _is_rate_limit_or_quota_error(exc) is True

    def test_runtime_error_does_not_match(self):
        """A plain RuntimeError unrelated to rate-limits/quota does not match."""
        assert _is_rate_limit_or_quota_error(RuntimeError('search failed')) is False

    def test_value_error_does_not_match(self):
        """A plain ValueError unrelated to rate-limits/quota does not match."""
        assert _is_rate_limit_or_quota_error(ValueError('nope')) is False

    def test_cancelled_error_does_not_match(self):
        """asyncio.CancelledError (a BaseException, not an Exception) never matches.

        Cancellation signals must never be classified as a rate-limit/quota
        error — they are structured-concurrency shutdown signals, not
        application failures.
        """
        assert _is_rate_limit_or_quota_error(asyncio.CancelledError()) is False

    def test_message_substring_does_not_match_when_status_code_contradicts(self):
        """A message merely quoting 'insufficient_quota' must NOT match when the
        exception also carries a concrete, non-429 status_code — a definitive
        status code contradicts the fuzzy message-substring fallback (e.g. a
        wrapped/log-echo error that quotes an upstream message verbatim but is
        itself a distinct, non-rate-limit failure) (task 2448 review)."""

        class WrappedError(Exception):
            status_code = 500

        exc = WrappedError('upstream said: insufficient_quota, but this is a 500')
        assert _is_rate_limit_or_quota_error(exc) is False

    def test_message_substring_does_not_match_when_code_attribute_present(self):
        """A message merely quoting 'insufficient_quota' must NOT match when the
        exception already carries an unrelated, non-empty `code` attribute — a
        concrete (even if non-matching) code classification takes precedence
        over the fuzzy message-substring fallback (task 2448 review)."""

        class WrappedError(Exception):
            code = 'some_other_code'

        exc = WrappedError('upstream said: insufficient_quota, but this is unrelated')
        assert _is_rate_limit_or_quota_error(exc) is False

    def test_graphiti_wrapped_insufficient_quota_matches(self):
        """graphiti_core re-raises the provider 429 as its own unstructured
        RateLimitError, so the quota code is reachable only on __cause__
        (task 10922)."""
        exc = wrap_like_graphiti(make_insufficient_quota_error())
        assert _is_rate_limit_or_quota_error(exc) is True


class TestGetEntity:
    # ------------------------------------------------------------------
    # baseline success regression test
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_success_returns_nodes_and_edges(self, service):
        """Baseline regression: get_entity returns correct node and edge data."""
        from _fm_helpers import MockEdge, MockNode

        mock_node = MockNode(name='Auth Service', uuid='node-uuid-1')
        mock_edge = MockEdge(fact='Auth service depends on Redis', uuid='edge-uuid-1')

        service.graphiti.search_nodes = AsyncMock(return_value=[mock_node])
        service.graphiti.search = AsyncMock(return_value=[mock_edge])

        result = await service.get_entity('Auth Service', project_id='test')

        assert isinstance(result, dict)
        assert 'nodes' in result
        assert 'edges' in result
        assert len(result['nodes']) == 1
        assert result['nodes'][0]['name'] == 'Auth Service'
        assert result['nodes'][0]['uuid'] == 'node-uuid-1'
        assert len(result['edges']) == 1
        assert result['edges'][0]['fact'] == 'Auth service depends on Redis'
        assert result['edges'][0]['uuid'] == 'edge-uuid-1'
        assert result['nodes'][0]['labels'] == []

    # ------------------------------------------------------------------
    # getattr fallback — missing attributes return None / [] defaults
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_getattr_fallback_missing_attributes(self, service):
        """Bare objects without optional attrs return None/[] defaults."""
        bare_node = types.SimpleNamespace(name='BareNode')
        bare_edge = types.SimpleNamespace()  # no attributes at all

        service.graphiti.search_nodes = AsyncMock(return_value=[bare_node])
        service.graphiti.search = AsyncMock(return_value=[bare_edge])

        result = await service.get_entity('BareNode', project_id='test')

        node = result['nodes'][0]
        assert node['uuid'] is None
        assert node['summary'] is None
        assert node['labels'] == []

        edge = result['edges'][0]
        assert edge['uuid'] is None
        assert edge['fact'] == str(bare_edge)

    @pytest.mark.asyncio
    async def test_getattr_labels_none_returns_empty_list(self, service):
        """labels=None (attribute present but explicitly None) must return []."""
        bare_node = types.SimpleNamespace(name='BareNode')
        bare_node.labels = None  # attribute IS present, value is None

        service.graphiti.search_nodes = AsyncMock(return_value=[bare_node])
        service.graphiti.search = AsyncMock(return_value=[])

        result = await service.get_entity('BareNode', project_id='test')

        assert result['nodes'][0]['labels'] == []

    @pytest.mark.asyncio
    async def test_getattr_labels_nonempty_passthrough(self, service):
        """Non-empty labels list passes through unchanged (or [] short-circuit does not fire)."""
        node = types.SimpleNamespace(name='AuthService')
        node.labels = ['Service', 'Auth']

        service.graphiti.search_nodes = AsyncMock(return_value=[node])
        service.graphiti.search = AsyncMock(return_value=[])

        result = await service.get_entity('AuthService', project_id='test')

        assert result['nodes'][0]['labels'] == ['Service', 'Auth']

    # ------------------------------------------------------------------
    # concurrent execution — both coroutines run in parallel
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_concurrent_execution(self, service):
        """Both Graphiti calls run concurrently — verified by asyncio.Event gates.

        Each side_effect sets its own started-event then waits on the other's.
        With sequential execution the first waiter times out (TimeoutError).
        With concurrent execution both events fire and the call completes.
        """
        search_nodes_started = asyncio.Event()
        search_started = asyncio.Event()

        async def search_nodes_gate(*args, **kwargs):
            search_nodes_started.set()
            # Wait for search() to start — only possible if both run concurrently
            await asyncio.wait_for(search_started.wait(), timeout=1.0)
            return []

        async def search_gate(*args, **kwargs):
            search_started.set()
            # Wait for search_nodes() to start — only possible if both run concurrently
            await asyncio.wait_for(search_nodes_started.wait(), timeout=1.0)
            return []

        service.graphiti.search_nodes = AsyncMock(side_effect=search_nodes_gate)
        service.graphiti.search = AsyncMock(side_effect=search_gate)

        # Concurrent execution allows both events to fire; sequential causes TimeoutError
        result = await service.get_entity('entity', project_id='test')
        assert result['nodes'] == []
        assert result['edges'] == []

    # ------------------------------------------------------------------
    # search_nodes failure — error propagates (concurrent gather)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_nodes_failure_raises_and_search_settles(self, service):
        """When search_nodes raises, exception propagates.

        With concurrent gather, search() settles (both coroutines run to
        completion before the exception is inspected).
        """
        service.graphiti.search_nodes = AsyncMock(
            side_effect=RuntimeError('search_nodes failed')
        )
        service.graphiti.search = AsyncMock(return_value=[])

        with pytest.raises(RuntimeError, match='search_nodes failed'):
            await service.get_entity('entity', project_id='test')

        # search() settles in the concurrent gather even though search_nodes failed
        service.graphiti.search.assert_called_once()

    # ------------------------------------------------------------------
    # search failure — search_nodes succeeds, search raises
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_search_failure_raises_and_search_nodes_settles(self, service):
        """When search() raises, exception propagates AND search_nodes() settles.

        With concurrent gather, both coroutines run to completion before any exception
        is inspected — search_nodes() settles even though search() raises.
        """
        service.graphiti.search_nodes = AsyncMock(return_value=[])
        service.graphiti.search = AsyncMock(
            side_effect=RuntimeError('search failed')
        )

        with pytest.raises(RuntimeError, match='search failed'):
            await service.get_entity('entity', project_id='test')

        # search_nodes() settles in the concurrent gather even though search() failed
        service.graphiti.search_nodes.assert_called_once()

    # ------------------------------------------------------------------
    # both calls fail — first exception is re-raised
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_both_failures_raises_first_exception(self, service):
        """When both calls fail, the first exception from gather results is re-raised.

        gather() returns results in positional order: search_nodes is index 0,
        search is index 1. The first exception found in that order is re-raised.
        """
        service.graphiti.search_nodes = AsyncMock(
            side_effect=RuntimeError('search_nodes failed')
        )
        service.graphiti.search = AsyncMock(
            side_effect=RuntimeError('search failed')
        )

        with pytest.raises(RuntimeError, match='search_nodes failed'):
            await service.get_entity('entity', project_id='test')

        # gather(return_exceptions=True) settles both coroutines — search() was called
        service.graphiti.search.assert_called_once()

    # ------------------------------------------------------------------
    # both calls fail — both warnings emitted before re-raise
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_both_failures_emits_two_warnings(self, service):
        """When both calls fail, logger.warning is called twice — once per exception.

        The exception filter iterates all gather results and logs each Exception
        before raising the first one. Both failures must be visible in logs.
        """
        service.graphiti.search_nodes = AsyncMock(
            side_effect=RuntimeError('search_nodes failed')
        )
        service.graphiti.search = AsyncMock(
            side_effect=RuntimeError('search failed')
        )

        with patch('fused_memory.services.memory_service.logger') as mock_logger, \
             pytest.raises(RuntimeError, match='search_nodes failed'):
            await service.get_entity('entity', project_id='test')

        assert mock_logger.warning.call_count == 2

    # ------------------------------------------------------------------
    # CancelledError propagation
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_cancelled_error_propagates(self, service):
        """asyncio.CancelledError raised by search_nodes must propagate unchanged.

        asyncio.gather(return_exceptions=True) captures ALL BaseException subclasses
        as values in the results list — including CancelledError, which is a BaseException
        but NOT an Exception.  The detection guard must use isinstance(r, BaseException)
        so CancelledError is recognised as a captured error value and re-raised.

        Without the fix (guard uses Exception instead of BaseException) the CancelledError
        value slips past the guard, code falls through to cast(list, results[0]), and
        'for n in nodes:' raises TypeError — silently converting cancellation into a
        confusing TypeError.
        """
        service.graphiti.search_nodes = AsyncMock(
            side_effect=asyncio.CancelledError()
        )
        service.graphiti.search = AsyncMock(return_value=[])

        with patch('fused_memory.services.memory_service.logger') as mock_logger, \
             pytest.raises(asyncio.CancelledError):
            await service.get_entity('entity', project_id='test')

        # CancelledError is BaseException, NOT Exception — the isinstance(r, Exception)
        # logging guard must NOT fire, so warning.call_count must be zero.
        assert mock_logger.warning.call_count == 0

    @pytest.mark.asyncio
    async def test_cancelled_error_from_search_propagates(self, service):
        """asyncio.CancelledError raised by search() must propagate unchanged.

        Symmetric to test_cancelled_error_propagates, but with search() raising
        CancelledError (gather index 1) and search_nodes() returning normally
        (gather index 0).  The detection guard must iterate ALL gather results
        regardless of which position holds the CancelledError.

        Also asserts logger.warning.call_count == 0 — CancelledError must NOT
        be logged via the isinstance(r, Exception) guard.
        """
        service.graphiti.search_nodes = AsyncMock(return_value=[])
        service.graphiti.search = AsyncMock(
            side_effect=asyncio.CancelledError()
        )

        with patch('fused_memory.services.memory_service.logger') as mock_logger, \
             pytest.raises(asyncio.CancelledError):
            await service.get_entity('entity', project_id='test')

        # CancelledError is BaseException, NOT Exception — logging guard must not fire.
        assert mock_logger.warning.call_count == 0

    @pytest.mark.asyncio
    async def test_cancelled_error_takes_precedence_over_exception(self, service):
        """CancelledError takes precedence over RuntimeError even when RuntimeError comes first.

        Scenario: search_nodes() raises RuntimeError('boom') — it is at results[0].
                  search() raises CancelledError — it is at results[1].

        Under the OLD code, `next((r for r in results if isinstance(r, BaseException)), None)`
        picks the first match by position: RuntimeError IS a BaseException subclass, so it
        wins and RuntimeError is raised.

        Under the NEW code (propagate_cancellations called first), the helper scans the
        full sequence for bare-BaseException (BaseException but NOT Exception). RuntimeError
        IS an Exception so it is skipped; CancelledError is not an Exception, so it is raised.

        This aligns get_entity with the convention in graphiti_client.rebuild_entity_summaries
        and context_assembler.assemble where cancellation signals always take precedence over
        per-call application errors — structured concurrency semantics.
        """
        service.graphiti.search_nodes = AsyncMock(
            side_effect=RuntimeError('boom')
        )
        service.graphiti.search = AsyncMock(
            side_effect=asyncio.CancelledError()
        )

        with patch('fused_memory.services.memory_service.logger') as mock_logger, \
             pytest.raises(asyncio.CancelledError):
            await service.get_entity('entity', project_id='test')

        # Cancellation propagates before the per-call warning loop executes.
        assert mock_logger.warning.call_count == 0

    # ------------------------------------------------------------------
    # temporal serialization in edge_data
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_edges_only_valid_at_has_null_invalid_at(self, service):
        """When edge has only valid_at, temporal['invalid_at'] is None (not 'None')."""
        from _fm_helpers import MockEdge

        dt_valid = datetime(2024, 3, 1, 10, 0, 0, tzinfo=UTC)
        mock_edge = MockEdge(
            fact='Service A calls Service B',
            uuid='edge-temporal-2',
            valid_at=dt_valid,
            invalid_at=None,
        )
        service.graphiti.search_nodes = AsyncMock(return_value=[])
        service.graphiti.search = AsyncMock(return_value=[mock_edge])

        result = await service.get_entity('Service A', project_id='test')

        assert len(result['edges']) == 1
        edge = result['edges'][0]
        assert edge['temporal'] is not None
        assert edge['temporal']['valid_at'] == '2024-03-01T10:00:00+00:00'
        assert edge['temporal']['invalid_at'] is None

    # ------------------------------------------------------------------
    # fuzzy branch drops invalidated edges (task 2726)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_fuzzy_branch_drops_invalidated_edges(self, service):
        """FUZZY branch must drop invalidated edges, matching the EXACT branch.

        The EXACT/topological branch excludes invalid_at-set edges at the Cypher
        level (get_valid_edges_for_node: WHERE e.invalid_at IS NULL), and search()
        already drops them too (task 312). Before this fix, the FUZZY/semantic
        branch (graphiti.search) had no such filter, so a superseded edge could
        leak through get_entity's fuzzy fallback and be silently acted on
        (task 2726).
        """
        from _fm_helpers import MockEdge, MockNode

        service.graphiti.search_nodes = AsyncMock(
            return_value=[MockNode(name='Svc', uuid='n1')]
        )
        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(fact='Svc valid fact', uuid='e-valid', invalid_at=None),
            MockEdge(
                fact='Svc superseded fact',
                uuid='e-invalid',
                invalid_at=datetime(2024, 9, 1, 10, 0, 0, tzinfo=UTC),
            ),
        ])

        result = await service.get_entity('Svc', project_id='test')

        assert len(result['edges']) == 1
        assert result['edges'][0]['uuid'] == 'e-valid'
        assert 'e-invalid' not in {e['uuid'] for e in result['edges']}, (
            'FUZZY branch must drop invalidated edges to match the EXACT/topological '
            'branch (task 2726)'
        )

    @pytest.mark.asyncio
    async def test_fuzzy_branch_keeps_restored_edges(self, service):
        """FUZZY branch keeps a restored edge — ``invalid_at`` None, ``expired_at``
        set — while still dropping a superseded one (task 4714, esc-4714-9).

        The restore hooks clear ``invalid_at`` and keep ``expired_at`` as the
        restored-edge signature; graphiti_core never sets ``expired_at`` without
        ``invalid_at``.  So ``expired_at`` alone marks a RESTORED fact, not a
        retired one, and dropping it would hide exactly what the hooks restored.
        """
        from _fm_helpers import MockEdge, MockNode

        # Empty exact-name result forces the FUZZY fallback.  search_nodes and
        # search are awaited concurrently through gather_or_raise, so both must
        # be stubbed or the gather raises.
        service.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])
        service.graphiti.search_nodes = AsyncMock(
            return_value=[MockNode(name='Svc', uuid='n1')]
        )
        retired = datetime(2024, 9, 1, 10, 0, 0, tzinfo=UTC)
        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(fact='Svc valid fact', uuid='e-valid', invalid_at=None, expired_at=None),
            MockEdge(
                fact='Svc superseded fact',
                uuid='e-superseded',
                invalid_at=retired,
                expired_at=retired,
            ),
            MockEdge(
                fact='Svc restored fact',
                uuid='e-restored',
                invalid_at=None,
                expired_at=retired,
            ),
        ])

        result = await service.get_entity('Svc', project_id='test')

        assert [e['uuid'] for e in result['edges']] == ['e-valid', 'e-restored'], (
            'FUZZY branch must drop the superseded edge (invalid_at set) and keep '
            'the restored one (invalid_at None, expired_at set) — esc-4714-9'
        )

    # ------------------------------------------------------------------
    # exact-first lookup (task-1975): get_nodes_by_exact_name precedes fuzzy search_nodes
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_exact_match_preferred_over_fuzzy(self, service):
        """An exact-name hit is returned as-is; fuzzy search_nodes is skipped entirely."""
        from _fm_helpers import MockNode

        service.graphiti.get_nodes_by_exact_name = AsyncMock(
            return_value=[{'uuid': 'u-115', 'name': 'Task 115', 'summary': 's', 'labels': []}]
        )
        service.graphiti.search_nodes = AsyncMock(
            return_value=[MockNode(name='Task 95', uuid='u-95')]
        )
        service.graphiti.search = AsyncMock(return_value=[])

        result = await service.get_entity('Task 115', project_id='test')

        assert len(result['nodes']) == 1
        assert result['nodes'][0]['name'] == 'Task 115'
        assert result['nodes'][0]['uuid'] == 'u-115'
        service.graphiti.search_nodes.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_exact_match_falls_back_to_fuzzy(self, service):
        """An empty exact-name result falls through to the existing fuzzy search_nodes path."""
        from _fm_helpers import MockNode

        service.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])
        service.graphiti.search_nodes = AsyncMock(
            return_value=[MockNode(name='Approx', uuid='u-1')]
        )
        service.graphiti.search = AsyncMock(return_value=[])

        result = await service.get_entity('Approx', project_id='test')

        assert result['nodes'][0]['name'] == 'Approx'
        service.graphiti.search_nodes.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_exact_match_multiple_returns_all(self, service):
        """Multiple exact-name matches are all returned (no ambiguity error)."""
        service.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[
            {'uuid': 'u-1', 'name': 'Alice', 'summary': 's1', 'labels': []},
            {'uuid': 'u-2', 'name': 'Alice', 'summary': 's2', 'labels': []},
        ])
        service.graphiti.search = AsyncMock(return_value=[])

        result = await service.get_entity('Alice', project_id='test')

        assert len(result['nodes']) == 2
        assert result['nodes'][0]['name'] == 'Alice'
        assert result['nodes'][1]['name'] == 'Alice'
        assert result['nodes'][0]['uuid'] == 'u-1'
        assert result['nodes'][1]['uuid'] == 'u-2'

    @pytest.mark.asyncio
    async def test_exact_match_edges_come_from_resolved_node_uuid(self, service):
        """On an exact node hit, edges come from the resolved node's uuid via
        get_valid_edges_for_node — NOT from a semantic graphiti.search() fact
        search, which can return edges belonging to unrelated nodes.
        """
        from _fm_helpers import MockEdge

        service.graphiti.get_nodes_by_exact_name = AsyncMock(
            return_value=[{'uuid': 'u-138', 'name': 'Task 138', 'summary': 's', 'labels': []}]
        )
        service.graphiti.get_valid_edges_for_node = AsyncMock(
            return_value=[
                {'uuid': 'e-own', 'fact': 'Task 138 depends on Task 5', 'name': 'DEPENDS_ON'}
            ]
        )
        # Decoy: if the (buggy) semantic search were still consulted, this
        # unrelated edge would leak into the result.
        service.graphiti.search = AsyncMock(
            return_value=[MockEdge(fact='Task 68 depends on Task 12', uuid='e-wrong-68')]
        )

        result = await service.get_entity('Task 138', project_id='test')

        assert len(result['edges']) == 1
        assert result['edges'][0]['uuid'] == 'e-own'
        assert result['edges'][0]['fact'] == 'Task 138 depends on Task 5'
        assert all(e['uuid'] != 'e-wrong-68' for e in result['edges'])
        service.graphiti.get_valid_edges_for_node.assert_awaited_once_with('u-138', group_id='test')
        service.graphiti.search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_exact_match_edges_union_across_duplicate_nodes(self, service):
        """When multiple nodes share an exact name (duplicate-name pathology),
        edges are fetched for EVERY resolved uuid and unioned, deduped by edge
        uuid, so `edges` stays consistent with the full `nodes` array.
        """
        service.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[
            {'uuid': 'u-1', 'name': 'Alice', 'summary': 's1', 'labels': []},
            {'uuid': 'u-2', 'name': 'Alice', 'summary': 's2', 'labels': []},
        ])

        edges_by_uuid = {
            'u-1': [
                {'uuid': 'e-a', 'fact': 'A', 'name': 'x'},
                {'uuid': 'e-shared', 'fact': 'S', 'name': 'y'},
            ],
            'u-2': [
                {'uuid': 'e-shared', 'fact': 'S', 'name': 'y'},
                {'uuid': 'e-b', 'fact': 'B', 'name': 'z'},
            ],
        }

        def fake_edges(node_uuid, *, group_id):
            return edges_by_uuid[node_uuid]

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=fake_edges)

        result = await service.get_entity('Alice', project_id='test')

        assert [e['uuid'] for e in result['edges']] == ['e-a', 'e-shared', 'e-b']
        service.graphiti.get_valid_edges_for_node.assert_any_await('u-1', group_id='test')
        service.graphiti.get_valid_edges_for_node.assert_any_await('u-2', group_id='test')
        assert service.graphiti.get_valid_edges_for_node.await_count == 2

    # ------------------------------------------------------------------
    # exact-match edge fetch failure — mirrors the fuzzy fallback's two-tier
    # gather(return_exceptions=True) discipline (task 2102 amendment)
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_exact_match_edge_fetch_failure_raises_and_settles_siblings(self, service):
        """When one concurrent get_valid_edges_for_node call fails, the exception
        propagates AND the sibling call still settles (return_exceptions=True)
        rather than being left running as an orphaned background task — the same
        discipline the fuzzy fallback already has (see
        test_both_failures_raises_first_exception / test_both_failures_emits_two_warnings).
        """
        service.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[
            {'uuid': 'u-1', 'name': 'Alice', 'summary': 's1', 'labels': []},
            {'uuid': 'u-2', 'name': 'Alice', 'summary': 's2', 'labels': []},
        ])

        async def fake_edges(node_uuid, *, group_id):
            if node_uuid == 'u-1':
                raise RuntimeError('u-1 failed')
            return [{'uuid': 'e-b', 'fact': 'B', 'name': 'z'}]

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=fake_edges)

        with patch('fused_memory.services.memory_service.logger') as mock_logger, \
             pytest.raises(RuntimeError, match='u-1 failed'):
            await service.get_entity('Alice', project_id='test')

        # Both coroutines settled under gather(return_exceptions=True) even
        # though one raised — no orphaned background task for 'u-2'.
        assert service.graphiti.get_valid_edges_for_node.await_count == 2
        assert mock_logger.warning.call_count == 1

    @pytest.mark.asyncio
    async def test_exact_match_edge_fetch_cancelled_error_propagates(self, service):
        """asyncio.CancelledError from get_valid_edges_for_node must propagate
        unchanged and must NOT be logged via the isinstance(r, Exception) guard —
        same structured-concurrency precedence as the fuzzy fallback's
        test_cancelled_error_propagates.
        """
        service.graphiti.get_nodes_by_exact_name = AsyncMock(
            return_value=[{'uuid': 'u-138', 'name': 'Task 138', 'summary': 's', 'labels': []}]
        )
        service.graphiti.get_valid_edges_for_node = AsyncMock(
            side_effect=asyncio.CancelledError()
        )

        with patch('fused_memory.services.memory_service.logger') as mock_logger, \
             pytest.raises(asyncio.CancelledError):
            await service.get_entity('Task 138', project_id='test')

        assert mock_logger.warning.call_count == 0

    @pytest.mark.asyncio
    async def test_exact_match_labels_default_empty(self, service):
        """An exact node dict with no/None labels yields labels == [] in the result."""
        service.graphiti.get_nodes_by_exact_name = AsyncMock(
            return_value=[{'uuid': 'u-115', 'name': 'Task 115', 'summary': 's', 'labels': None}]
        )
        service.graphiti.search = AsyncMock(return_value=[])

        result = await service.get_entity('Task 115', project_id='test')

        assert result['nodes'][0]['labels'] == []

    # ------------------------------------------------------------------
    # edge_limit parameter (task 2089): threads to graphiti.search num_results
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_edge_limit_threads_to_num_results_fuzzy_path(self, service):
        """edge_limit is forwarded as num_results to graphiti.search on the fuzzy-fallback path."""
        service.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])
        service.graphiti.search_nodes = AsyncMock(return_value=[])
        service.graphiti.search = AsyncMock(return_value=[])

        await service.get_entity('entity', project_id='test', edge_limit=25)

        service.graphiti.search.assert_awaited_once()
        assert service.graphiti.search.call_args.kwargs['num_results'] == 25

    @pytest.mark.asyncio
    async def test_edge_limit_does_not_reach_search_on_exact_path(self, service):
        """edge_limit is a fuzzy-path-only cap. On the exact-match path (task 2102)
        edges come from get_valid_edges_for_node(uuid) — an uncapped uuid traversal —
        so graphiti.search is never consulted and edge_limit does not thread anywhere.
        Regression guard: an exact hit must not fall back to the semantic edge search
        that could return edges belonging to unrelated nodes.
        """
        service.graphiti.get_nodes_by_exact_name = AsyncMock(
            return_value=[{'uuid': 'u-115', 'name': 'Task 115', 'summary': 's', 'labels': []}]
        )
        service.graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
        service.graphiti.search = AsyncMock(return_value=[])

        await service.get_entity('Task 115', project_id='test', edge_limit=25)

        service.graphiti.search.assert_not_awaited()
        service.graphiti.get_valid_edges_for_node.assert_awaited_once_with('u-115', group_id='test')

    @pytest.mark.asyncio
    async def test_edge_limit_defaults_to_ten(self, service):
        """Without an explicit edge_limit, num_results stays at 10 (regression guard)."""
        service.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])
        service.graphiti.search_nodes = AsyncMock(return_value=[])
        service.graphiti.search = AsyncMock(return_value=[])

        await service.get_entity('entity', project_id='test')

        service.graphiti.search.assert_awaited_once()
        assert service.graphiti.search.call_args.kwargs['num_results'] == 10

    # ------------------------------------------------------------------
    # exact-match-with-edges happy path through the restructured try/except
    # (task 2448 review) — the degraded-fallback wrap below (test_degraded_
    # fallback_on_exact_match_edge_fetch_quota_error) covers the failure
    # branch of this exact same concurrent-edge code path; this test covers
    # its success branch so a regression that silently dropped edges (or
    # leaked degraded keys onto the clean path) inside the reworked
    # `if exact:` block would be caught.
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_exact_match_with_edges_happy_path_omits_degraded_keys(self, service):
        """An exact-name hit whose edge fetch succeeds still returns real
        nodes/edges through the try/except-wrapped exact-match branch, with
        no 'degraded' or 'failed_stores' keys on the clean path."""
        service.graphiti.get_nodes_by_exact_name = AsyncMock(
            return_value=[{'uuid': 'u-115', 'name': 'Task 115', 'summary': 's', 'labels': []}]
        )
        service.graphiti.get_valid_edges_for_node = AsyncMock(
            return_value=[{'uuid': 'e-1', 'fact': 'Task 115 depends on Task 5', 'name': 'DEPENDS_ON'}]
        )

        result = await service.get_entity('Task 115', project_id='test')

        assert 'degraded' not in result
        assert 'failed_stores' not in result
        assert result == {
            'nodes': [{'uuid': 'u-115', 'name': 'Task 115', 'summary': 's', 'labels': []}],
            'edges': [{'uuid': 'e-1', 'fact': 'Task 115 depends on Task 5', 'temporal': None}],
        }

    # ------------------------------------------------------------------
    # degraded fallback on embedding-provider rate-limit/quota errors
    # (task 2448) — response SHAPE mirrors search()'s degraded/failed_stores
    # convention, but the TRIGGER is narrower: search() degrades on any
    # per-store Exception, get_entity only on a classified rate-limit/quota
    # error (see _is_rate_limit_or_quota_error). Everything else still
    # propagates — see test_non_quota_error_still_propagates below.
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_degraded_fallback_on_fuzzy_search_quota_error(self, service):
        """A quota/rate-limit error from graphiti.search (fuzzy fallback) degrades
        instead of raising: returns the degraded superset dict, no exception."""
        service.graphiti.search_nodes = AsyncMock(return_value=[])
        service.graphiti.search = AsyncMock(side_effect=_make_rate_limit_error())

        result = await service.get_entity('entity', project_id='test')

        assert result == {
            'nodes': [],
            'edges': [],
            'degraded': True,
            'failed_stores': ['graphiti'],
        }

    @pytest.mark.asyncio
    async def test_degraded_fallback_on_message_substring_quota_error(self, service):
        """A quota error classified ONLY via the message-substring fallback (no
        status_code, no code attribute) also degrades through get_entity
        end-to-end. The other degraded-fallback tests here all use either a
        real openai.RateLimitError or a duck-typed status_code==429, leaving
        this third classification branch of _is_rate_limit_or_quota_error
        untested through get_entity itself (task 2448 review)."""
        service.graphiti.search_nodes = AsyncMock(return_value=[])
        service.graphiti.search = AsyncMock(
            side_effect=Exception('insufficient_quota: no credits')
        )

        result = await service.get_entity('entity', project_id='test')

        assert result == {
            'nodes': [],
            'edges': [],
            'degraded': True,
            'failed_stores': ['graphiti'],
        }

    @pytest.mark.asyncio
    async def test_degraded_fallback_on_fuzzy_search_nodes_duck_typed_quota_error(self, service):
        """A duck-typed (non-openai) quota error from search_nodes also degrades —
        the predicate isn't limited to the concrete openai.RateLimitError type."""

        class FakeQuotaError(Exception):
            status_code = 429

        service.graphiti.search_nodes = AsyncMock(side_effect=FakeQuotaError('rate limited'))
        service.graphiti.search = AsyncMock(return_value=[])

        result = await service.get_entity('entity', project_id='test')

        assert result == {
            'nodes': [],
            'edges': [],
            'degraded': True,
            'failed_stores': ['graphiti'],
        }

    @pytest.mark.asyncio
    async def test_degraded_fallback_on_exact_match_quota_error(self, service):
        """A quota/rate-limit error from get_nodes_by_exact_name (exact-match path)
        also degrades instead of raising."""
        service.graphiti.get_nodes_by_exact_name = AsyncMock(
            side_effect=_make_rate_limit_error()
        )

        result = await service.get_entity('Task 115', project_id='test')

        assert result == {
            'nodes': [],
            'edges': [],
            'degraded': True,
            'failed_stores': ['graphiti'],
        }

    @pytest.mark.asyncio
    async def test_degraded_fallback_on_exact_match_edge_fetch_quota_error(self, service):
        """A quota/rate-limit error from get_valid_edges_for_node — reached only
        after get_nodes_by_exact_name resolves a hit, via the exact-match
        branch's gather_or_raise fan-out over resolved node uuids — also
        degrades instead of raising. Distinct code path from the exact-name
        lookup itself (test_degraded_fallback_on_exact_match_quota_error
        above): that one fails before any uuid is resolved, this one fails
        during the subsequent concurrent edge fetch."""
        service.graphiti.get_nodes_by_exact_name = AsyncMock(
            return_value=[{'uuid': 'u-115', 'name': 'Task 115', 'summary': 's', 'labels': []}]
        )
        service.graphiti.get_valid_edges_for_node = AsyncMock(
            side_effect=_make_rate_limit_error()
        )

        result = await service.get_entity('Task 115', project_id='test')

        assert result == {
            'nodes': [],
            'edges': [],
            'degraded': True,
            'failed_stores': ['graphiti'],
        }

    @pytest.mark.asyncio
    async def test_non_quota_error_still_propagates(self, service):
        """A non-quota RuntimeError from the fuzzy fallback still propagates unchanged —
        the degraded fallback is narrowly scoped to quota/rate-limit errors only."""
        service.graphiti.search_nodes = AsyncMock(return_value=[])
        service.graphiti.search = AsyncMock(side_effect=RuntimeError('boom'))

        with pytest.raises(RuntimeError, match='boom'):
            await service.get_entity('entity', project_id='test')

    @pytest.mark.asyncio
    async def test_cancelled_error_still_propagates_not_degraded(self, service):
        """asyncio.CancelledError must still propagate unchanged — cancellation is
        never treated as a degraded-fallback condition."""
        service.graphiti.search_nodes = AsyncMock(return_value=[])
        service.graphiti.search = AsyncMock(side_effect=asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            await service.get_entity('entity', project_id='test')


class TestEdgeToDict:
    """Unit tests for the module-level _edge_to_dict helper."""

    def test_edge_to_dict_normalizes_dict_shape(self):
        """A plain EdgeDict (from get_valid_edges_for_node) normalizes uuid/fact,
        drops 'name', and yields temporal=None (EdgeDict carries no valid_at/invalid_at).
        """
        result = memory_service._edge_to_dict({'uuid': 'e-1', 'fact': 'F', 'name': 'N'})
        assert result == {'uuid': 'e-1', 'fact': 'F', 'temporal': None}

    def test_edge_to_dict_dict_shape_with_temporal_serializes(self):
        """A dict input that DOES carry valid_at/invalid_at still serializes them via
        _serialize_temporal, locking in the docstring's forward-compatibility claim
        that the dict branch stays correct if EdgeDict is later enriched with
        temporal fields.
        """
        dt_valid = datetime(2024, 3, 1, 10, 0, 0, tzinfo=UTC)
        result = memory_service._edge_to_dict(
            {'uuid': 'e-1', 'fact': 'F', 'valid_at': dt_valid, 'invalid_at': None}
        )
        assert result == {
            'uuid': 'e-1',
            'fact': 'F',
            'temporal': {'valid_at': '2024-03-01T10:00:00+00:00', 'invalid_at': None},
        }


class TestSerializeTemporal:
    """Unit tests for the _serialize_temporal module-level helper."""

    def test_both_none_returns_none(self):
        """When both valid_at and invalid_at are None, returns None."""
        result = _serialize_temporal(None, None)
        assert result is None

    def test_both_set_returns_isoformat_dict(self):
        """When both are set, returns dict with ISO 8601 strings."""
        dt_valid = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)
        dt_invalid = datetime(2024, 6, 15, 12, 0, 0, tzinfo=UTC)
        result = _serialize_temporal(dt_valid, dt_invalid)
        assert result is not None
        assert result['valid_at'] == '2024-01-15T12:00:00+00:00'
        assert result['invalid_at'] == '2024-06-15T12:00:00+00:00'

    def test_only_valid_at(self):
        """When only valid_at is set, returns dict with valid_at string and invalid_at=None."""
        dt = datetime(2024, 3, 1, 0, 0, 0, tzinfo=UTC)
        result = _serialize_temporal(dt, None)
        assert result is not None
        assert result['valid_at'] == '2024-03-01T00:00:00+00:00'
        assert result['invalid_at'] is None

    def test_only_invalid_at(self):
        """When only invalid_at is set, returns dict with valid_at=None and invalid_at string.

        This covers the old truthiness bug: the original code used `if not valid_at and
        not invalid_at` as the outer guard — which would return None for falsy-but-not-None
        values. The fix uses identity checks (`is None`) for correctness.
        """
        dt = datetime(2024, 9, 1, 0, 0, 0, tzinfo=UTC)
        result = _serialize_temporal(None, dt)
        assert result is not None
        assert result['valid_at'] is None
        assert result['invalid_at'] == '2024-09-01T00:00:00+00:00'

    def test_string_input_uses_str_fallback(self):
        """Raw ISO 8601 strings pass through str() instead of raising AttributeError.

        Graphiti may return temporal values as pre-serialized strings rather than
        datetime objects. _serialize_temporal must not call .isoformat() on a string.
        """
        iso_valid = '2024-01-15T12:00:00+00:00'
        iso_invalid = '2024-06-15T12:00:00+00:00'
        result = _serialize_temporal(iso_valid, iso_invalid)
        assert result is not None
        assert result['valid_at'] == iso_valid
        assert result['invalid_at'] == iso_invalid

    def test_integer_timestamp_uses_str_fallback(self):
        """Integer timestamps pass through str() instead of raising AttributeError.

        If a caller passes an integer Unix timestamp, _serialize_temporal must not
        call .isoformat() on it. str(int) is returned as the fallback.
        """
        ts = 1705320000
        result = _serialize_temporal(ts, None)
        assert result is not None
        assert result['valid_at'] == str(ts)
        assert result['invalid_at'] is None


# ---------------------------------------------------------------------------
# Tests for _dedup_episode_edges  (steps 1, 3, 5, 6, 7)
# ---------------------------------------------------------------------------

class TestDedupEpisodeEdges:
    """Unit tests for MemoryService._dedup_episode_edges.

    step-1: 3 edges sharing same (source_node_uuid, target_node_uuid, fact)
            → 2 duplicates removed via bulk_remove_edges, returns count=2

    step-3: all edges distinct → returns 0, bulk_remove_edges NOT called

    step-5: None result / empty edges list → returns 0, no backend calls

    step-6: normalization (case + whitespace) → 'Auth depends on Redis' and
            '  auth  depends  on  redis  ' treated as duplicates

    step-7: same fact but different source/target pairs → NOT duplicates
    """

    @pytest.mark.asyncio
    async def test_three_duplicate_edges_removes_two(self, service):
        """step-1: 3 edges with same (source, target, fact) → 2 removed."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        service.graphiti.bulk_remove_edges = AsyncMock(return_value=2)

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

        removed = await service._dedup_episode_edges(result, group_id='test')

        assert removed == 2
        service.graphiti.bulk_remove_edges.assert_called_once()
        deleted_uuids = service.graphiti.bulk_remove_edges.call_args[0][0]
        assert sorted(deleted_uuids) == ['uuid-2', 'uuid-3']

    @pytest.mark.asyncio
    async def test_no_duplicates_returns_zero_no_backend_call(self, service):
        """step-3: all edges distinct → 0 removed, bulk_remove_edges NOT called."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        service.graphiti.bulk_remove_edges = AsyncMock(return_value=0)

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

        removed = await service._dedup_episode_edges(result, group_id='test')

        assert removed == 0
        service.graphiti.bulk_remove_edges.assert_not_called()

    @pytest.mark.asyncio
    async def test_none_result_returns_zero(self, service):
        """step-5a: None result → 0, no backend calls."""
        from unittest.mock import AsyncMock

        service.graphiti.bulk_remove_edges = AsyncMock(return_value=0)

        removed = await service._dedup_episode_edges(None, group_id='test')

        assert removed == 0
        service.graphiti.bulk_remove_edges.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_edges_list_returns_zero(self, service):
        """step-5b: result with empty edges list → 0, no backend calls."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult

        service.graphiti.bulk_remove_edges = AsyncMock(return_value=0)

        result = MockAddEpisodeResult(edges=[])
        result.entity_edges = []

        removed = await service._dedup_episode_edges(result, group_id='test')

        assert removed == 0
        service.graphiti.bulk_remove_edges.assert_not_called()

    @pytest.mark.asyncio
    async def test_normalization_treats_case_whitespace_variants_as_duplicate(self, service):
        """step-6: case + whitespace normalization catches near-duplicate facts."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        service.graphiti.bulk_remove_edges = AsyncMock(return_value=1)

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

        removed = await service._dedup_episode_edges(result, group_id='test')

        assert removed == 1
        service.graphiti.bulk_remove_edges.assert_called_once()
        deleted_uuids = service.graphiti.bulk_remove_edges.call_args[0][0]
        assert deleted_uuids == ['uuid-2']

    @pytest.mark.asyncio
    async def test_same_fact_different_node_pairs_not_duplicates(self, service):
        """step-7: same fact text but different source/target pairs → distinct edges."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        service.graphiti.bulk_remove_edges = AsyncMock(return_value=0)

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

        removed = await service._dedup_episode_edges(result, group_id='test')

        assert removed == 0
        service.graphiti.bulk_remove_edges.assert_not_called()


# ---------------------------------------------------------------------------
# task 2073 step-3: MemoryService._dedup_episode_nodes
# ---------------------------------------------------------------------------

class TestDedupEpisodeNodes:
    """Unit tests for MemoryService._dedup_episode_nodes — the post-write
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
    async def test_resolves_each_distinct_name_once(self, service):
        """Repeated node names collapse to ONE _resolve_or_create_entity
        call per distinct name; each call resolving to a non-None uuid
        counts, so the total equals the number of distinct names."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        service.graphiti._resolve_or_create_entity = AsyncMock(
            side_effect=['uuid-a', 'uuid-b'],
        )

        result = MockAddEpisodeResult(nodes=[
            MockNode(name='ServiceA'),
            MockNode(name='ServiceA'),
            MockNode(name='ServiceB'),
        ])

        resolved = await service._dedup_episode_nodes(result, group_id='test')

        assert resolved == 2
        assert service.graphiti._resolve_or_create_entity.await_count == 2
        calls = service.graphiti._resolve_or_create_entity.call_args_list
        assert calls[0][0] == ('ServiceA',)
        assert calls[0][1] == {'group_id': 'test'}
        assert calls[1][0] == ('ServiceB',)
        assert calls[1][1] == {'group_id': 'test'}

    @pytest.mark.asyncio
    async def test_none_result_returns_zero(self, service):
        """None result -> 0, no backend calls."""
        service.graphiti._resolve_or_create_entity = AsyncMock(return_value=None)

        resolved = await service._dedup_episode_nodes(None, group_id='test')

        assert resolved == 0
        service.graphiti._resolve_or_create_entity.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_empty_nodes_returns_zero(self, service):
        """Empty result.nodes -> 0, no backend calls."""
        from _fm_helpers import MockAddEpisodeResult

        service.graphiti._resolve_or_create_entity = AsyncMock(return_value=None)

        result = MockAddEpisodeResult(nodes=[])
        resolved = await service._dedup_episode_nodes(result, group_id='test')

        assert resolved == 0
        service.graphiti._resolve_or_create_entity.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skips_nodes_with_empty_or_missing_name(self, service):
        """Nodes with falsy or entirely absent 'name' are excluded from lookup."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        service.graphiti._resolve_or_create_entity = AsyncMock(return_value=None)

        result = MockAddEpisodeResult(nodes=[
            MockNode(name=''),
            MockNode(name=None),  # type: ignore[arg-type]  # deliberately invalid: exercises falsy-name skip
            types.SimpleNamespace(),  # type: ignore[arg-type]  # no .name attribute at all
        ])
        resolved = await service._dedup_episode_nodes(result, group_id='test')

        assert resolved == 0
        service.graphiti._resolve_or_create_entity.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_none_resolve_result_not_counted(self, service):
        """A name that resolves to None (0 exact-name matches — a
        documented no-op per α's contract) is not counted as resolved."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        service.graphiti._resolve_or_create_entity = AsyncMock(return_value=None)

        result = MockAddEpisodeResult(nodes=[MockNode(name='Ghost')])
        resolved = await service._dedup_episode_nodes(result, group_id='test')

        assert resolved == 0
        service.graphiti._resolve_or_create_entity.assert_awaited_once_with(
            'Ghost', group_id='test',
        )

    # best-effort resilience

    @pytest.mark.asyncio
    async def test_resolve_failure_is_swallowed_and_next_name_still_attempted(
        self, service, caplog,
    ):
        """A _resolve_or_create_entity failure for one name is swallowed;
        the next name is still attempted; only successful resolves count."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        async def fake_resolve(name, *, group_id):
            if name == 'ServiceA':
                raise RuntimeError('transient write timeout')
            return 'uuid-b'

        service.graphiti._resolve_or_create_entity = AsyncMock(side_effect=fake_resolve)

        result = MockAddEpisodeResult(nodes=[
            MockNode(name='ServiceA'),
            MockNode(name='ServiceB'),
        ])

        with caplog.at_level(logging.ERROR, logger='fused_memory.services.memory_service'):
            resolved = await service._dedup_episode_nodes(result, group_id='test')

        assert resolved == 1, 'Only ServiceB should count as resolved'
        assert service.graphiti._resolve_or_create_entity.await_count == 2, (
            'ServiceB must still be attempted after ServiceA raises'
        )
        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert error_records, 'Expected an exception/error log for the failed resolve'

    @pytest.mark.asyncio
    async def test_b2_cross_episode_duplicate_name_collapses_to_one_node(self, service):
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

        service.graphiti._resolve_or_create_entity = AsyncMock(side_effect=fake_resolve)
        # find_duplicate_entity_nodes/merge_entities must NOT be driven by
        # the new _dedup_episode_nodes; left as harmless no-op mocks so a
        # regression to the old code path fails loudly via the store
        # assertions below rather than an unrelated crash.
        service.graphiti.find_duplicate_entity_nodes = AsyncMock(return_value=[])
        service.graphiti.merge_entities = AsyncMock(return_value={})

        # Episode A mints the first 'Foo' node, then the sweep runs.
        mint('Foo')
        resolved_a = await service._dedup_episode_nodes(
            MockAddEpisodeResult(nodes=[MockNode(name='Foo')]), group_id='test',
        )
        assert resolved_a == 1
        survivor = store['Foo'][0]
        assert store['Foo'] == [survivor]

        # Episode B mints a SECOND 'Foo' node (graphiti_core's hybrid-search
        # miss) — two nodes now share the name, until B's sweep collapses them.
        mint('Foo')
        assert len(store['Foo']) == 2, 'both nodes must exist before the sweep collapses them'

        resolved_b = await service._dedup_episode_nodes(
            MockAddEpisodeResult(nodes=[MockNode(name='Foo')]), group_id='test',
        )

        assert store['Foo'] == [survivor], 'duplicate Foo nodes must collapse to the one survivor'
        assert resolved_b == 1

        # Idempotency: a further sweep on the already-converged state
        # resolves the same survivor again and mutates nothing further.
        resolved_c = await service._dedup_episode_nodes(
            MockAddEpisodeResult(nodes=[MockNode(name='Foo')]), group_id='test',
        )
        assert store['Foo'] == [survivor]
        assert resolved_c == 1


# ---------------------------------------------------------------------------
# task 2110 step-5: MemoryService._normalize_task_node_names
# ---------------------------------------------------------------------------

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
_FAMILY_605 = [
    {'uuid': 'u-lower', 'name': 'task 605', 'created_at': 100,
     'edge_count': 13, 'mentions_count': 2, 'provenance_rank': 15},
    {'uuid': 'u-canon', 'name': 'Task 605', 'created_at': 50,
     'edge_count': 2, 'mentions_count': 1, 'provenance_rank': 3},
    {'uuid': 'u-plural', 'name': 'tasks 605', 'created_at': 150,
     'edge_count': 1, 'mentions_count': 0, 'provenance_rank': 1},
]


def _install_family_probe(service, rows_by_substring):
    """Stand the backend's family probe over *rows_by_substring* and neutralize
    both mutating calls, so each test asserts on the calls the pass MADE rather
    than on a simulated graph.

    Keyed by substring because that is the pass's only read: one
    ``find_entity_nodes_by_name_substring(number, group_id=...)`` per distinct
    task number the episode touched.
    """
    async def fake_probe(substring, *, group_id):
        return list(rows_by_substring.get(substring, []))

    service.graphiti.find_entity_nodes_by_name_substring = AsyncMock(side_effect=fake_probe)
    service.graphiti.rename_entity_node = AsyncMock(return_value={})
    service.graphiti.merge_entities = AsyncMock(return_value={})


class TestNormalizeTaskNodeNames:
    """Unit tests for MemoryService._normalize_task_node_names — the post-write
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
        self, service, arriving_name,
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

        _install_family_probe(service, {'605': _FAMILY_605})

        result = MockAddEpisodeResult(nodes=[MockNode(name=arriving_name)])
        count = await service._normalize_task_node_names(result, group_id='test')

        assert count == 3  # one rename + two merges
        service.graphiti.find_entity_nodes_by_name_substring.assert_awaited_once_with(
            '605', group_id='test',
        )
        service.graphiti.rename_entity_node.assert_awaited_once_with(
            'u-lower', 'Task 605', group_id='test',
        )
        assert [
            (c.args, c.kwargs) for c in service.graphiti.merge_entities.await_args_list
        ] == [
            (('u-canon', 'u-lower'), {'group_id': 'test'}),
            (('u-plural', 'u-lower'), {'group_id': 'test'}),
        ]

    @pytest.mark.asyncio
    async def test_the_family_is_merged_before_the_survivor_is_renamed(self, service):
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

        _install_family_probe(service, {'605': _FAMILY_605})
        recorder = MagicMock()
        recorder.attach_mock(service.graphiti.merge_entities, 'merge')
        recorder.attach_mock(service.graphiti.rename_entity_node, 'rename')

        result = MockAddEpisodeResult(nodes=[MockNode(name='task 605')])
        await service._normalize_task_node_names(result, group_id='test')

        assert [name for name, _, _ in recorder.mock_calls] == [
            'merge', 'merge', 'rename',
        ]

    @pytest.mark.asyncio
    async def test_a_failed_merge_leaves_no_exact_name_duplicate_behind(self, service):
        """The failure this ordering exists for, exercised end to end.

        The merge of the canonically-named member raises, so the family stays
        split — that much is unavoidable on a best-effort path. What must NOT
        happen is the survivor arriving at 'Task 605' alongside the member that
        already carries that name: the graph would then hold an exact-name pair
        with no later pass in this chain to resolve it.
        """
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(service, {'605': _FAMILY_605})
        service.graphiti.merge_entities = AsyncMock(
            side_effect=RuntimeError('write timeout'),
        )

        result = MockAddEpisodeResult(nodes=[MockNode(name='task 605')])
        count = await service._normalize_task_node_names(result, group_id='test')

        assert count == 0
        service.graphiti.rename_entity_node.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_already_canonical_arrival_now_probes_and_collapses(self, service):
        """The direct inversion of the deleted test_already_canonical_name_is_noop.

        That test asserted ``find_duplicate_entity_nodes.assert_not_awaited()``
        for an arriving 'Task 605' — it ENCODED the bug rather than guarding
        against it. ``canonical == name`` returned before a single backend
        call, which is why an episode about a fragmented task was structurally
        unable to heal that task. Probing on the canonical spelling is not
        incidental extra cost; it is the fix.
        """
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(service, {'605': _FAMILY_605})

        result = MockAddEpisodeResult(nodes=[MockNode(name='Task 605')])
        count = await service._normalize_task_node_names(result, group_id='test')

        service.graphiti.find_entity_nodes_by_name_substring.assert_awaited_once_with(
            '605', group_id='test',
        )
        assert count == 3
        assert service.graphiti.merge_entities.await_count == 2

    @pytest.mark.asyncio
    async def test_a_lone_canonical_node_costs_one_probe_and_no_writes(self, service):
        """A family already down to one canonically-named node is the common
        case, and it must stay cheap: the probe still runs (that is the only
        way to know the family is whole), and nothing is written."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(service, {'700': [
            {'uuid': 'u-solo', 'name': 'Task 700', 'created_at': 10,
             'edge_count': 4, 'mentions_count': 0, 'provenance_rank': 4},
        ]})

        result = MockAddEpisodeResult(nodes=[MockNode(name='Task 700')])
        count = await service._normalize_task_node_names(result, group_id='test')

        assert count == 0
        service.graphiti.find_entity_nodes_by_name_substring.assert_awaited_once_with(
            '700', group_id='test',
        )
        service.graphiti.rename_entity_node.assert_not_awaited()
        service.graphiti.merge_entities.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_lone_non_canonical_node_is_still_renamed(self, service):
        """The other half of the skip condition: a one-member family is left
        alone only when its single member is ALREADY canonically named. A lone
        'task 800' is a real repair — nothing to merge, but a name to fix."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(service, {'800': [
            {'uuid': 'u-solo', 'name': 'task 800', 'created_at': 10,
             'edge_count': 4, 'mentions_count': 0, 'provenance_rank': 4},
        ]})

        result = MockAddEpisodeResult(nodes=[MockNode(name='task 800')])
        count = await service._normalize_task_node_names(result, group_id='test')

        assert count == 1
        service.graphiti.rename_entity_node.assert_awaited_once_with(
            'u-solo', 'Task 800', group_id='test',
        )
        service.graphiti.merge_entities.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_non_task_name_is_never_probed(self, service):
        """'Alice' names no family, so it costs nothing — the pass must not
        turn every entity an episode touches into a backend query."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(service, {})

        result = MockAddEpisodeResult(nodes=[MockNode(name='Alice')])
        count = await service._normalize_task_node_names(result, group_id='test')

        assert count == 0
        service.graphiti.find_entity_nodes_by_name_substring.assert_not_awaited()
        service.graphiti.rename_entity_node.assert_not_awaited()
        service.graphiti.merge_entities.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_project_qualified_candidate_is_never_folded_into_the_family(
        self, service,
    ):
        """'reify:605' is exactly what a CONTAINS '605' probe hands back, and
        merging it would have this hook commit the cross-project
        misattribution utils/cross_project_refs.py exists to DETECT — the
        normalization hook causing the very bug the split hook repairs."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        foreign = {'uuid': 'u-foreign', 'name': 'reify:605', 'created_at': 20,
             'edge_count': 7, 'mentions_count': 0, 'provenance_rank': 7}
        _install_family_probe(service, {'605': [_FAMILY_605[0], foreign, *_FAMILY_605[1:]]})

        result = MockAddEpisodeResult(nodes=[MockNode(name='task 605')])
        count = await service._normalize_task_node_names(result, group_id='test')

        assert count == 3
        merged = [c.args[0] for c in service.graphiti.merge_entities.await_args_list]
        assert 'u-foreign' not in merged
        assert merged == ['u-canon', 'u-plural']
        service.graphiti.rename_entity_node.assert_awaited_once_with(
            'u-lower', 'Task 605', group_id='test',
        )

    @pytest.mark.asyncio
    async def test_unrelated_substring_matches_are_filtered_out_and_never_touched(
        self, service,
    ):
        """The probe is a deliberately dumb PREFILTER; precision comes from
        canonicalize_task_node_name afterwards.

        'Task 6051' leads the candidate list with 99 edges, so if the pass
        picked its survivor from the raw rows it would rename the WRONG node.
        Family grouping is what keeps survivor selection scoped to the family.
        """
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(service, {'605': [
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
        count = await service._normalize_task_node_names(result, group_id='test')

        assert count == 3
        service.graphiti.rename_entity_node.assert_awaited_once_with(
            'u-lower', 'Task 605', group_id='test',
        )
        touched = {c.args[0] for c in service.graphiti.merge_entities.await_args_list}
        assert touched == {'u-canon', 'u-plural'}

    @pytest.mark.asyncio
    async def test_one_probe_per_task_number_however_many_spellings_arrived(self, service):
        """De-duplication is on the family's Referent, not on the raw spelling,
        so probe count is proportional to tasks touched rather than to
        spellings extraction produced."""
        from _fm_helpers import MockAddEpisodeResult, MockNode

        _install_family_probe(service, {'605': _FAMILY_605})

        result = MockAddEpisodeResult(nodes=[
            MockNode(name='Task 605'),
            MockNode(name='task 605'),
            MockNode(name='tasks 605'),
        ])
        count = await service._normalize_task_node_names(result, group_id='test')

        assert count == 3
        service.graphiti.find_entity_nodes_by_name_substring.assert_awaited_once_with(
            '605', group_id='test',
        )

    @pytest.mark.asyncio
    async def test_none_result_returns_zero_without_probing(self, service):
        _install_family_probe(service, {'605': _FAMILY_605})

        count = await service._normalize_task_node_names(None, group_id='test')

        assert count == 0
        service.graphiti.find_entity_nodes_by_name_substring.assert_not_awaited()
        service.graphiti.rename_entity_node.assert_not_awaited()
        service.graphiti.merge_entities.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_empty_nodes_returns_zero_without_probing(self, service):
        from _fm_helpers import MockAddEpisodeResult

        _install_family_probe(service, {'605': _FAMILY_605})

        result = MockAddEpisodeResult(nodes=[])
        count = await service._normalize_task_node_names(result, group_id='test')

        assert count == 0
        service.graphiti.find_entity_nodes_by_name_substring.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_failure_on_one_family_still_leaves_the_next_one_processed(
        self, service, caplog,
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

        _install_family_probe(service, {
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

        service.graphiti.rename_entity_node = AsyncMock(side_effect=fake_rename)

        result = MockAddEpisodeResult(nodes=[
            MockNode(name='task 605'),
            MockNode(name='task 700'),
        ])

        with caplog.at_level(logging.ERROR, logger='fused_memory.services.memory_service'):
            count = await service._normalize_task_node_names(result, group_id='test')

        assert count == 4, "605's two merges landed before its rename failed, plus 700's pair"
        service.graphiti.rename_entity_node.assert_any_await(
            'u-700-lower', 'Task 700', group_id='test',
        )
        service.graphiti.merge_entities.assert_any_await(
            'u-700-canon', 'u-700-lower', group_id='test',
        )
        service.graphiti.merge_entities.assert_any_await(
            'u-canon', 'u-lower', group_id='test',
        )  # 605's canonical member was absorbed before the rename was attempted,
        # so the failure cannot leave two nodes sharing the canonical name.
        assert [r for r in caplog.records if r.levelno >= logging.ERROR], (
            'Expected an exception log for the failed family'
        )


# ---------------------------------------------------------------------------
# Tests for _reconcile_episode_identity  (task 2202 / W6-β, step 3)
# ---------------------------------------------------------------------------

def _episode_result(episode):
    """An add_episode result carrying *episode* verbatim, however malformed.

    Built here rather than by extending `_fm_helpers.MockAddEpisodeResult`
    because the shapes under test are precisely the ones a dataclass field
    cannot express — an attribute that is ABSENT, not merely None.
    """
    from types import SimpleNamespace
    return SimpleNamespace(entity_edges=[], edges=[], nodes=[], episode=episode)


def _episode_result_uuid(uuid):
    """An add_episode result whose episode carries *uuid*, however malformed."""
    from types import SimpleNamespace
    return _episode_result(SimpleNamespace(uuid=uuid))


class TestReconcileEpisodeIdentity:
    """Unit tests for MemoryService._reconcile_episode_identity — the single
    orchestration point (task 2202 / W6-β) that folds the five post-write
    sweeps (_dedup_episode_edges, _restore_superseded_dependency_edges,
    _restore_falsely_superseded_sibling_edges, _dedup_episode_nodes,
    _normalize_task_node_names) into one call, run under α's (task 2198)
    per-group identity lock. Preserves the pre-existing chain order —
    dependency-restore before sibling-restore, per the ordering comment at
    the _execute_graphiti_write call site — and aggregates each sub-pass's
    int return into a ReconcileStats.
    """

    @pytest.mark.asyncio
    async def test_invokes_five_sub_passes_once_each_in_order(self, service):
        """All five sub-passes are awaited exactly once, each with
        (result, group_id='test'), in the preserved chain order, and their
        int returns land in the matching ReconcileStats field."""
        from unittest.mock import Mock

        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()

        service._dedup_episode_edges = AsyncMock(return_value=1)
        service._restore_superseded_dependency_edges = AsyncMock(return_value=2)
        service._restore_falsely_superseded_sibling_edges = AsyncMock(return_value=3)
        service._dedup_episode_nodes = AsyncMock(return_value=4)
        service._normalize_task_node_names = AsyncMock(return_value=5)
        service._verify_episode_referents = AsyncMock(return_value=ReferentStats())
        service._repair_episode_referents = AsyncMock(return_value=ReferentRepairStats())

        manager = Mock()
        manager.attach_mock(service._dedup_episode_edges, '_dedup_episode_edges')
        manager.attach_mock(
            service._restore_superseded_dependency_edges, '_restore_superseded_dependency_edges'
        )
        manager.attach_mock(
            service._restore_falsely_superseded_sibling_edges,
            '_restore_falsely_superseded_sibling_edges',
        )
        manager.attach_mock(service._dedup_episode_nodes, '_dedup_episode_nodes')
        manager.attach_mock(service._normalize_task_node_names, '_normalize_task_node_names')
        manager.attach_mock(service._verify_episode_referents, '_verify_episode_referents')
        manager.attach_mock(service._repair_episode_referents, '_repair_episode_referents')

        stats = await service._reconcile_episode_identity(mock_result, group_id='test')

        service._dedup_episode_edges.assert_awaited_once_with(mock_result, group_id='test')
        service._restore_superseded_dependency_edges.assert_awaited_once_with(
            mock_result, group_id='test'
        )
        service._restore_falsely_superseded_sibling_edges.assert_awaited_once_with(
            mock_result, group_id='test'
        )
        service._dedup_episode_nodes.assert_awaited_once_with(mock_result, group_id='test')
        service._normalize_task_node_names.assert_awaited_once_with(mock_result, group_id='test')

        expected_order = [
            '_dedup_episode_edges',
            '_restore_superseded_dependency_edges',
            '_restore_falsely_superseded_sibling_edges',
            '_dedup_episode_nodes',
            '_normalize_task_node_names',
            # Task 3671 (PRD leaf zeta) — LAST, and asserted rather than merely
            # tolerated: the `if c[0] in expected_order` filter below would let
            # an unlisted seventh pass slip in unpinned, and running last is
            # load-bearing (zeta keys on the canonical 'Task N' names
            # _normalize_task_node_names produces, and any repair it enables
            # must describe post-normalization topology).
            '_verify_episode_referents',
            # Task 3672 (PRD leaf eta) — EIGHTH and LAST, strictly after zeta
            # because it CONSUMES zeta's findings, and therefore also after
            # _normalize_task_node_names. Load-bearing in the same direction
            # zeta's placement is, and more so: eta MINTS nodes and REPOINTS
            # edges, so anything it creates must describe post-normalization
            # topology or it would mint exactly the duplicate-name pair
            # _normalize_task_node_names exists to collapse.
            '_repair_episode_referents',
        ]
        call_order = [c[0] for c in manager.mock_calls if c[0] in expected_order]
        assert call_order == expected_order, (
            f'sub-passes must run in the preserved chain order, got {call_order!r}'
        )

        assert stats.edges_deduped == 1
        assert stats.dependency_edges_restored == 2
        assert stats.sibling_edges_restored == 3
        assert stats.nodes_resolved == 4
        assert stats.task_names_normalized == 5

    @pytest.mark.asyncio
    async def test_returns_reconcile_stats_instance_with_no_errors_on_success(self, service):
        """The aggregated return value is a ReconcileStats instance (typed
        field access, not a bare dict/tuple) with an empty errors list when
        every sub-pass succeeds."""
        from _fm_helpers import MockAddEpisodeResult

        from fused_memory.services.memory_service import ReconcileStats

        mock_result = MockAddEpisodeResult()

        service._dedup_episode_edges = AsyncMock(return_value=0)
        service._restore_superseded_dependency_edges = AsyncMock(return_value=0)
        service._restore_falsely_superseded_sibling_edges = AsyncMock(return_value=0)
        service._dedup_episode_nodes = AsyncMock(return_value=0)
        service._normalize_task_node_names = AsyncMock(return_value=0)

        stats = await service._reconcile_episode_identity(mock_result, group_id='test')

        assert isinstance(stats, ReconcileStats)
        assert stats.errors == []

    # ------------------------------------------------------------------
    # Task 3671 / PRD leaf zeta: the verification sub-pass wiring
    # ------------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_the_declared_referent_set_is_forwarded_to_the_verification_pass(
        self, service,
    ):
        """The set leaf epsilon decoded off the queue payload reaches zeta
        verbatim — it is the only thing zeta has to test membership against."""
        from _fm_helpers import MockAddEpisodeResult

        from fused_memory.utils.canonical_labels import Referent

        mock_result = MockAddEpisodeResult()
        service._verify_episode_referents = AsyncMock(return_value=ReferentStats())

        await service._reconcile_episode_identity(
            mock_result, group_id='test', referents=(Referent(number='3127'),),
        )

        service._verify_episode_referents.assert_awaited_once_with(
            mock_result, group_id='test', referents=(Referent(number='3127'),),
            content='', referent_source='derived', ambiguous=None,
        )

    @pytest.mark.asyncio
    async def test_referents_defaults_to_empty_so_every_existing_caller_is_unchanged(
        self, service,
    ):
        """zeta still RUNS (and no-ops internally on the empty set) — the
        default is what keeps every pre-existing call site and test working."""
        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()
        service._verify_episode_referents = AsyncMock(return_value=ReferentStats())

        await service._reconcile_episode_identity(mock_result, group_id='test')

        service._verify_episode_referents.assert_awaited_once_with(
            mock_result, group_id='test', referents=(),
            content='', referent_source='derived', ambiguous=None,
        )

    @pytest.mark.asyncio
    async def test_the_referent_stats_are_carried_on_the_aggregate(self, service):
        """Leaf eta reads the findings off this field, in-process, inside the
        same identity-lock critical section — so the pass-through must be
        observable, not merely counted."""
        from _fm_helpers import MockAddEpisodeResult

        from fused_memory.utils.canonical_labels import Referent
        from fused_memory.utils.referent_verification import ReferentFinding

        populated = ReferentStats(edges_scanned=2, endpoints_checked=3)
        populated.findings.append(ReferentFinding(
            edge_uuid='e1', which_end='source', check='set-membership',
            old_endpoint_uuid='n-3129', old_endpoint_name='Task 3129',
            endpoint_referent=Referent(number='3129'),
            referent_set=('Task 3127',),
            group_id='test', project_id='test',
        ))
        mock_result = MockAddEpisodeResult()
        service._dedup_episode_edges = AsyncMock(return_value=1)
        service._verify_episode_referents = AsyncMock(return_value=populated)

        stats = await service._reconcile_episode_identity(mock_result, group_id='test')

        assert stats.referent_stats is populated
        assert stats.referent_stats.set_membership_findings == 1
        assert stats.edges_deduped == 1, 'the six int fields are unaffected'

    @pytest.mark.asyncio
    async def test_a_failing_verification_pass_degrades_to_a_typed_default(
        self, service,
    ):
        """The best-effort guard is ONE guard, not two: zeta is the first
        sub-pass returning a dataclass rather than an int, and its failure must
        leave a ReferentStats behind — a `0` there would blow up every consumer
        on exactly the error path the guard exists to survive."""
        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()
        service._dedup_episode_edges = AsyncMock(return_value=1)
        service._restore_superseded_dependency_edges = AsyncMock(return_value=2)
        service._restore_falsely_superseded_sibling_edges = AsyncMock(return_value=3)
        service._dedup_episode_nodes = AsyncMock(return_value=4)
        service._normalize_task_node_names = AsyncMock(return_value=5)
        service._verify_episode_referents = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        stats = await service._reconcile_episode_identity(mock_result, group_id='test')

        assert '_verify_episode_referents' in stats.errors
        assert stats.referent_stats == ReferentStats()
        assert stats.edges_deduped == 1
        assert stats.task_names_normalized == 5

    @pytest.mark.asyncio
    @pytest.mark.parametrize('exc_type', [asyncio.CancelledError, KeyboardInterrupt, SystemExit])
    async def test_the_verification_pass_never_swallows_cancellation(
        self, service, exc_type,
    ):
        """The generalized guard keeps the swallow/propagate rule identical for
        the object-returning pass — mirroring the contract test above."""
        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()
        service._verify_episode_referents = AsyncMock(side_effect=exc_type('interrupted'))

        with pytest.raises(exc_type):
            await service._reconcile_episode_identity(mock_result, group_id='test')

    # ---- leaf ETA: the repair pass (task 3672) ------------------------------

    @pytest.mark.asyncio
    async def test_the_repair_pass_is_fed_zetas_own_stats_object(self, service):
        """The EXACT object, not a reconstruction: eta acts on zeta's findings
        in-process, inside the same identity-lock critical section, and any
        copy in between is a second answer that can disagree with the one the
        write actually used."""
        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()
        populated = ReferentStats(edges_scanned=2, endpoints_checked=3)
        service._verify_episode_referents = AsyncMock(return_value=populated)
        service._repair_episode_referents = AsyncMock(return_value=ReferentRepairStats())

        await service._reconcile_episode_identity(mock_result, group_id='test')

        service._repair_episode_referents.assert_awaited_once_with(
            populated, group_id='test', episode_uuid='',
        )
        (args, _kwargs), = service._repair_episode_referents.await_args_list
        assert args[0] is populated

    @pytest.mark.asyncio
    async def test_the_repair_pass_is_told_which_episode_is_in_flight(self, service):
        """eta needs THIS episode's uuid to answer "was this node minted by
        this very write?" — the question the emptied-node cleanup's guard
        claims to ask and, until it had this datum, could not.

        `_reconcile_episode_identity` already receives `result` and forwards it
        verbatim to the other seven sub-passes, so the identifier is present at
        the call site; the eighth just has to be handed it.
        """
        mock_result = _episode_result_uuid('ep-live-1')
        populated = ReferentStats(edges_scanned=2, endpoints_checked=3)
        service._verify_episode_referents = AsyncMock(return_value=populated)
        service._repair_episode_referents = AsyncMock(return_value=ReferentRepairStats())

        await service._reconcile_episode_identity(mock_result, group_id='test')

        service._repair_episode_referents.assert_awaited_once_with(
            populated, group_id='test', episode_uuid='ep-live-1',
        )
        (args, _kwargs), = service._repair_episode_referents.await_args_list
        assert args[0] is populated, (
            'the exact-object identity pin must survive the new argument'
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'make_result, label',
        [
            (lambda: None, 'result is None'),
            (lambda: object(), 'result has no .episode at all'),
            (lambda: _episode_result(None), 'episode is None'),
            (lambda: _episode_result(object()), 'episode has no .uuid'),
            (lambda: _episode_result_uuid(''), 'uuid is empty'),
            (lambda: _episode_result_uuid(None), 'uuid is None'),
            (lambda: _episode_result_uuid(12345), 'uuid is a non-str'),
            (lambda: _episode_result_uuid(MagicMock()), 'uuid is an auto-mock'),
        ],
    )
    async def test_a_malformed_result_degrades_to_the_fail_closed_empty_uuid(
        self, service, make_result, label,
    ):
        """READING an identifier must never be able to lose the repair.

        This sub-pass runs AFTER the episode write is already durable, and
        `_run_pass` exists precisely so a sub-pass failure never fails that
        committed write. The other seven sub-passes already treat `result` as
        duck-typed, so an AttributeError raised while merely reading
        `result.episode.uuid` would forfeit the repair for a reason wholly
        unrelated to repairing.

        `''` does not mean "no exclusion is needed" — it means "we could not
        establish which episode this is, so exclude nothing and refuse more
        deletions". The fail-closed direction, matching
        `ReferentFinding.resolvable` defaulting to False.
        """
        service._verify_episode_referents = AsyncMock(return_value=ReferentStats())
        service._repair_episode_referents = AsyncMock(return_value=ReferentRepairStats())

        stats = await service._reconcile_episode_identity(
            make_result(), group_id='test',
        )

        (_args, kwargs), = service._repair_episode_referents.await_args_list
        assert kwargs['episode_uuid'] == '', label
        assert '_repair_episode_referents' not in stats.errors, (
            f'{label}: reading the episode uuid must not raise'
        )

    def test_the_extraction_helper_never_raises(self):
        """Pinned directly on the helper too, not only through the chain, so a
        future caller cannot reintroduce the raise by using it elsewhere."""
        from types import SimpleNamespace

        from fused_memory.services.memory_service import _episode_uuid_of

        class _Exploding:
            @property
            def episode(self):
                raise RuntimeError('boom')

        assert _episode_uuid_of(_Exploding()) == ''
        assert _episode_uuid_of(None) == ''
        assert _episode_uuid_of(SimpleNamespace(episode=SimpleNamespace(uuid='ep-1'))) == 'ep-1'

    @pytest.mark.asyncio
    async def test_the_repair_stats_are_carried_on_the_aggregate(self, service):
        """INV-2: the structured record of what was repaired must be
        observable on the return value, not merely logged."""
        from _fm_helpers import MockAddEpisodeResult

        from fused_memory.services.memory_service import ReferentRepair

        mock_result = MockAddEpisodeResult()
        repaired = ReferentRepairStats()
        repaired.repairs.append(ReferentRepair(
            edge_uuid='e1', which_end='source', outcome='repaired',
            old_endpoint_uuid='n-3129', new_endpoint_uuid='n-3127',
            check='set-membership', moved=True,
        ))
        service._verify_episode_referents = AsyncMock(return_value=ReferentStats())
        service._repair_episode_referents = AsyncMock(return_value=repaired)

        stats = await service._reconcile_episode_identity(mock_result, group_id='test')

        assert stats.repair_stats is repaired
        assert stats.repair_stats.repaired == 1

    @pytest.mark.asyncio
    async def test_a_failing_repair_pass_degrades_to_a_typed_default(self, service):
        """The repair pass WRITES, so its failure is the one most likely to be
        real — and it still must not fail an episode write that has ALREADY
        committed. Same one guard, same typed-default discipline as zeta."""
        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()
        service._dedup_episode_edges = AsyncMock(return_value=1)
        service._normalize_task_node_names = AsyncMock(return_value=5)
        service._verify_episode_referents = AsyncMock(return_value=ReferentStats())
        service._repair_episode_referents = AsyncMock(
            side_effect=RuntimeError('falkor down'),
        )

        stats = await service._reconcile_episode_identity(mock_result, group_id='test')

        assert '_repair_episode_referents' in stats.errors
        assert stats.repair_stats == ReferentRepairStats()
        assert stats.edges_deduped == 1
        assert stats.task_names_normalized == 5

    @pytest.mark.asyncio
    @pytest.mark.parametrize('exc_type', [asyncio.CancelledError, KeyboardInterrupt, SystemExit])
    async def test_the_repair_pass_never_swallows_cancellation(self, service, exc_type):
        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()
        service._verify_episode_referents = AsyncMock(return_value=ReferentStats())
        service._repair_episode_referents = AsyncMock(side_effect=exc_type('interrupted'))

        with pytest.raises(exc_type):
            await service._reconcile_episode_identity(mock_result, group_id='test')

    @pytest.mark.asyncio
    async def test_the_repair_pass_costs_nothing_on_the_clean_path(self, service):
        """The ~99.8% case: zeta found nothing, so eta must issue ZERO backend
        calls. This runs inside the per-group identity lock, where every
        avoidable round-trip is contention every other writer pays for."""
        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()
        service._verify_episode_referents = AsyncMock(return_value=ReferentStats())
        for name in ('ensure_entity_node', 'reassign_edge', 'refresh_entity_summary',
                     'get_valid_edges_for_node', 'delete_entity'):
            setattr(service.graphiti, name, AsyncMock())

        stats = await service._reconcile_episode_identity(mock_result, group_id='test')

        assert stats.repair_stats == ReferentRepairStats()
        for name in ('ensure_entity_node', 'reassign_edge', 'refresh_entity_summary',
                     'get_valid_edges_for_node', 'delete_entity'):
            getattr(service.graphiti, name).assert_not_awaited()

    # best-effort per-sub-pass guard

    @pytest.mark.asyncio
    async def test_generic_exception_in_one_sub_pass_is_swallowed_and_others_still_run(
        self, service,
    ):
        """A generic Exception raised by one sub-pass (_dedup_episode_nodes)
        does not propagate: the remaining sub-passes still run, the failed
        sub-pass's label lands in ReconcileStats.errors, and the other
        counts still reflect the sub-passes that succeeded."""
        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()

        service._dedup_episode_edges = AsyncMock(return_value=1)
        service._restore_superseded_dependency_edges = AsyncMock(return_value=2)
        service._restore_falsely_superseded_sibling_edges = AsyncMock(return_value=3)
        service._dedup_episode_nodes = AsyncMock(side_effect=RuntimeError('lock contention'))
        service._normalize_task_node_names = AsyncMock(return_value=5)

        stats = await service._reconcile_episode_identity(mock_result, group_id='test')

        service._normalize_task_node_names.assert_awaited_once_with(
            mock_result, group_id='test'
        )
        assert stats.edges_deduped == 1
        assert stats.dependency_edges_restored == 2
        assert stats.sibling_edges_restored == 3
        assert stats.nodes_resolved == 0, 'the failed sub-pass must leave its count at the default'
        assert stats.task_names_normalized == 5, 'sub-passes after the failure must still run'
        assert '_dedup_episode_nodes' in stats.errors

    @pytest.mark.asyncio
    @pytest.mark.parametrize('exc_type', [asyncio.CancelledError, KeyboardInterrupt, SystemExit])
    async def test_cancelled_keyboard_interrupt_system_exit_propagate(
        self, service, exc_type,
    ):
        """CancelledError/KeyboardInterrupt/SystemExit raised by a sub-pass
        DO propagate out of _reconcile_episode_identity (never swallowed),
        and a later sub-pass never runs."""
        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()

        service._dedup_episode_edges = AsyncMock(return_value=1)
        service._restore_superseded_dependency_edges = AsyncMock(return_value=2)
        service._restore_falsely_superseded_sibling_edges = AsyncMock(return_value=3)
        service._dedup_episode_nodes = AsyncMock(side_effect=exc_type('interrupted'))
        service._normalize_task_node_names = AsyncMock(return_value=5)

        with pytest.raises(exc_type):
            await service._reconcile_episode_identity(mock_result, group_id='test')

        service._normalize_task_node_names.assert_not_awaited()

    # ------------------------------------------------------------------
    # Task 2319 step-7: _invalidate_stale_superseded_ttl_edges wiring
    # ------------------------------------------------------------------

    def test_reconcile_stats_stale_ttl_edges_invalidated_defaults_to_zero(self):
        """ReconcileStats.stale_ttl_edges_invalidated defaults to 0."""
        from fused_memory.services.memory_service import ReconcileStats

        assert ReconcileStats().stale_ttl_edges_invalidated == 0

    @pytest.mark.asyncio
    async def test_invokes_invalidate_stale_ttl_edges_sub_pass(self, service):
        """The sixth sub-pass, _invalidate_stale_superseded_ttl_edges, is
        awaited exactly once with (result, group_id='proj'), its count lands
        in ReconcileStats.stale_ttl_edges_invalidated, and it runs after
        _restore_falsely_superseded_sibling_edges and before
        _dedup_episode_nodes (grouping the edge-temporal passes together)."""
        from unittest.mock import Mock

        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()

        service._dedup_episode_edges = AsyncMock(return_value=0)
        service._restore_superseded_dependency_edges = AsyncMock(return_value=0)
        service._restore_falsely_superseded_sibling_edges = AsyncMock(return_value=0)
        service._invalidate_stale_superseded_ttl_edges = AsyncMock(return_value=2)
        service._dedup_episode_nodes = AsyncMock(return_value=0)
        service._normalize_task_node_names = AsyncMock(return_value=0)

        manager = Mock()
        manager.attach_mock(
            service._restore_falsely_superseded_sibling_edges,
            '_restore_falsely_superseded_sibling_edges',
        )
        manager.attach_mock(
            service._invalidate_stale_superseded_ttl_edges,
            '_invalidate_stale_superseded_ttl_edges',
        )
        manager.attach_mock(service._dedup_episode_nodes, '_dedup_episode_nodes')

        stats = await service._reconcile_episode_identity(mock_result, group_id='proj')

        service._invalidate_stale_superseded_ttl_edges.assert_awaited_once_with(
            mock_result, group_id='proj'
        )
        assert stats.stale_ttl_edges_invalidated == 2

        expected_order = [
            '_restore_falsely_superseded_sibling_edges',
            '_invalidate_stale_superseded_ttl_edges',
            '_dedup_episode_nodes',
        ]
        call_order = [c[0] for c in manager.mock_calls if c[0] in expected_order]
        assert call_order == expected_order, (
            'new sub-pass must run after sibling-restore and before node-dedup, '
            f'got {call_order!r}'
        )

    @pytest.mark.asyncio
    async def test_invalidate_stale_ttl_edges_failure_is_best_effort(self, service):
        """A generic Exception raised by _invalidate_stale_superseded_ttl_edges
        does not propagate: the count stays at the ReconcileStats default (0),
        its label lands in stats.errors, and the other sub-passes (including
        those after it in the chain) are unaffected — mirroring the existing
        per-sub-pass best-effort guard test."""
        from _fm_helpers import MockAddEpisodeResult

        mock_result = MockAddEpisodeResult()

        service._dedup_episode_edges = AsyncMock(return_value=1)
        service._restore_superseded_dependency_edges = AsyncMock(return_value=2)
        service._restore_falsely_superseded_sibling_edges = AsyncMock(return_value=3)
        service._invalidate_stale_superseded_ttl_edges = AsyncMock(
            side_effect=RuntimeError('lock contention')
        )
        service._dedup_episode_nodes = AsyncMock(return_value=4)
        service._normalize_task_node_names = AsyncMock(return_value=5)

        stats = await service._reconcile_episode_identity(mock_result, group_id='proj')

        service._dedup_episode_nodes.assert_awaited_once_with(mock_result, group_id='proj')
        assert stats.stale_ttl_edges_invalidated == 0, (
            'the failed sub-pass must leave its count at the default'
        )
        assert '_invalidate_stale_superseded_ttl_edges' in stats.errors
        assert stats.edges_deduped == 1
        assert stats.dependency_edges_restored == 2
        assert stats.sibling_edges_restored == 3
        assert stats.nodes_resolved == 4, 'sub-passes after the failure must still run'
        assert stats.task_names_normalized == 5

    @pytest.mark.asyncio
    async def test_invalidate_stale_ttl_edges_query_failure_is_best_effort(self, service):
        """A generic Exception raised by graphiti.get_valid_edges_for_node
        itself — the live-graph re-query _invalidate_stale_superseded_ttl_edges
        performs and does NOT wrap in a per-call try/except (only the
        per-edge update_edge call is individually guarded) — is not
        swallowed inside the hook. It propagates out of
        _invalidate_stale_superseded_ttl_edges and is caught by
        _reconcile_episode_identity's outer best-effort _run_pass guard: the
        count stays at the ReconcileStats default (0), the label lands in
        stats.errors, and the already-committed episode write is not
        failed."""
        from _fm_helpers import MockAddEpisodeResult, MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)
        fresh_new = MockEdge(
            fact='Task 2265 priority override TTL updated to 86400 seconds',
            uuid='fresh-86400',
            source_node_uuid='Task2265', target_node_uuid='TTL',
            invalid_at=None, valid_at=ts,
        )
        mock_result = MockAddEpisodeResult(edges=[fresh_new])

        service._dedup_episode_edges = AsyncMock(return_value=1)
        service._restore_superseded_dependency_edges = AsyncMock(return_value=2)
        service._restore_falsely_superseded_sibling_edges = AsyncMock(return_value=3)
        service.graphiti.get_valid_edges_for_node = AsyncMock(
            side_effect=RuntimeError('backend timeout')
        )
        service._dedup_episode_nodes = AsyncMock(return_value=4)
        service._normalize_task_node_names = AsyncMock(return_value=5)

        stats = await service._reconcile_episode_identity(mock_result, group_id='proj')

        assert stats.stale_ttl_edges_invalidated == 0, (
            'the failed sub-pass must leave its count at the default'
        )
        assert '_invalidate_stale_superseded_ttl_edges' in stats.errors
        service.graphiti.update_edge.assert_not_called()
        assert stats.edges_deduped == 1
        assert stats.dependency_edges_restored == 2
        assert stats.sibling_edges_restored == 3
        assert stats.nodes_resolved == 4, 'sub-passes after the failure must still run'
        assert stats.task_names_normalized == 5


# ---------------------------------------------------------------------------
# Tests for _execute_graphiti_write integration with dedup  (steps 8, 10)
# ---------------------------------------------------------------------------

class TestExecuteGraphitiWriteWithDedup:
    """Integration tests for dedup wiring in _execute_graphiti_write.

    step-8: _execute_graphiti_write calls _dedup_episode_edges with result,
            duplicate edges are removed before returning

    step-10: _execute_graphiti_write returns normally when add_episode
             returns None (no edges to dedup, no crash)

    task 2073 step-7: _execute_graphiti_write also invokes the node-dedup
             sweep (_dedup_episode_nodes) with the add_episode result and
             group_id, alongside the existing edge-dedup/restore sweeps.
    """

    @pytest.mark.asyncio
    async def test_execute_graphiti_write_calls_dedup_and_removes_duplicates(self, service):
        """step-8: dedup is called after add_episode; duplicates are removed."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        dup_edges = [
            MockEdge(fact='X depends on Y', uuid='u1', source_node_uuid='s1', target_node_uuid='t1'),
            MockEdge(fact='X depends on Y', uuid='u2', source_node_uuid='s1', target_node_uuid='t1'),
        ]
        mock_result = MockAddEpisodeResult(edges=dup_edges)
        mock_result.entity_edges = []

        service.graphiti.add_episode = AsyncMock(return_value=mock_result)
        service.graphiti.bulk_remove_edges = AsyncMock(return_value=1)

        payload = {
            'name': 'ep_test',
            'content': 'test content',
            'source': 'text',
            'group_id': 'test',
            'source_description': '',
        }
        await service._execute_graphiti_write(queued('add_episode', payload))

        # dedup must have removed the second edge
        service.graphiti.bulk_remove_edges.assert_called_once()
        deleted_uuids = service.graphiti.bulk_remove_edges.call_args[0][0]
        assert deleted_uuids == ['u2']

    @pytest.mark.asyncio
    async def test_execute_graphiti_write_none_result_no_crash(self, service):
        """step-10: add_episode returns None → _execute_graphiti_write does not crash."""
        from unittest.mock import AsyncMock

        service.graphiti.add_episode = AsyncMock(return_value=None)
        service.graphiti.bulk_remove_edges = AsyncMock(return_value=0)

        payload = {
            'name': 'ep_test',
            'content': 'test content',
            'source': 'text',
            'group_id': 'test',
            'source_description': '',
        }
        result = await service._execute_graphiti_write(queued('add_episode', payload))

        # Should return None without crashing
        assert result is None
        service.graphiti.bulk_remove_edges.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_graphiti_write_calls_restore_hook_for_invalidated_dep_edges(self, service):
        """_execute_graphiti_write invokes the restore hook when add_episode returns
        an invalidated dependency edge — guards against the hook being accidentally removed.
        """
        from datetime import UTC, datetime
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        ts = datetime(2026, 1, 1, tzinfo=UTC)
        dep_edge = MockEdge(
            fact='Task 562 depends on Task 557',
            uuid='dep-edge-1',
            source_node_uuid='s1',
            target_node_uuid='t1',
        )
        dep_edge.invalid_at = ts  # falsely superseded

        mock_result = MockAddEpisodeResult(edges=[dep_edge])
        mock_result.entity_edges = []

        service.graphiti.add_episode = AsyncMock(return_value=mock_result)
        service.graphiti.bulk_remove_edges = AsyncMock(return_value=0)
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'dep-edge-1', 'fact': 'Task 562 depends on Task 557',
                          'refreshed_nodes': []}
        )

        payload = {
            'name': 'ep_restore',
            'content': 'Task 562 depends on Task 557',
            'source': 'text',
            'group_id': 'test',
            'source_description': '',
        }
        await service._execute_graphiti_write(queued('add_episode', payload))

        # The restore hook must have cleared the false invalidation
        service.graphiti.update_edge.assert_called_once_with(
            'dep-edge-1', group_id='test', clear_invalid_at=True
        )

    @pytest.mark.asyncio
    async def test_execute_graphiti_write_calls_node_dedup_sweep(self, service):
        """task 2073 step-7: the node-dedup sweep is invoked with the
        add_episode result and group_id, alongside the edge-dedup/restore
        sweeps already wired into _execute_graphiti_write."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockNode

        mock_result = MockAddEpisodeResult(nodes=[MockNode(name='Reify')])

        service.graphiti.add_episode = AsyncMock(return_value=mock_result)
        service.graphiti.bulk_remove_edges = AsyncMock(return_value=0)
        service._dedup_episode_nodes = AsyncMock(return_value=0)

        payload = {
            'name': 'ep_test',
            'content': 'test content',
            'source': 'text',
            'group_id': 'test',
            'source_description': '',
        }
        await service._execute_graphiti_write(queued('add_episode', payload))

        service._dedup_episode_nodes.assert_awaited_once()
        assert service._dedup_episode_nodes.call_args == ((mock_result,), {'group_id': 'test'})

    @pytest.mark.asyncio
    async def test_execute_graphiti_write_calls_normalize_task_node_names(self, service):
        """task 2110 step-7: the task-node-name normalization hook is invoked
        with the add_episode result and group_id, alongside the edge-dedup/
        restore/node-dedup sweeps already wired into _execute_graphiti_write."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockNode

        mock_result = MockAddEpisodeResult(nodes=[MockNode(name='task 132')])

        service.graphiti.add_episode = AsyncMock(return_value=mock_result)
        service.graphiti.bulk_remove_edges = AsyncMock(return_value=0)
        service._dedup_episode_nodes = AsyncMock(return_value=0)
        service._normalize_task_node_names = AsyncMock(return_value=0)

        payload = {
            'name': 'ep_test',
            'content': 'test content',
            'source': 'text',
            'group_id': 'test',
            'source_description': '',
        }
        await service._execute_graphiti_write(queued('add_episode', payload))

        service._normalize_task_node_names.assert_awaited_once()
        assert service._normalize_task_node_names.call_args == ((mock_result,), {'group_id': 'test'})

    @pytest.mark.asyncio
    async def test_normalize_task_node_names_runs_after_node_dedup(self, service):
        """task 2110 amendment: _normalize_task_node_names's rename-vs-merge
        decision depends on _dedup_episode_nodes having already collapsed
        exact-name duplicates. Pin the ordering (not just that both are
        awaited) so a future reordering of the two hooks is caught here
        rather than surfacing as a subtle rename/merge collision."""
        from unittest.mock import AsyncMock, Mock

        from _fm_helpers import MockAddEpisodeResult, MockNode

        mock_result = MockAddEpisodeResult(nodes=[MockNode(name='task 132')])

        service.graphiti.add_episode = AsyncMock(return_value=mock_result)
        service.graphiti.bulk_remove_edges = AsyncMock(return_value=0)
        service._dedup_episode_nodes = AsyncMock(return_value=0)
        service._normalize_task_node_names = AsyncMock(return_value=0)

        manager = Mock()
        manager.attach_mock(service._dedup_episode_nodes, '_dedup_episode_nodes')
        manager.attach_mock(service._normalize_task_node_names, '_normalize_task_node_names')

        payload = {
            'name': 'ep_test',
            'content': 'test content',
            'source': 'text',
            'group_id': 'test',
            'source_description': '',
        }
        await service._execute_graphiti_write(queued('add_episode', payload))

        call_order = [call[0] for call in manager.mock_calls]
        assert '_dedup_episode_nodes' in call_order and '_normalize_task_node_names' in call_order
        assert call_order.index('_dedup_episode_nodes') < call_order.index('_normalize_task_node_names'), (
            '_dedup_episode_nodes must run before _normalize_task_node_names — '
            f'got call order {call_order!r}'
        )

    @pytest.mark.asyncio
    async def test_execute_graphiti_write_calls_restore_hook_for_invalidated_sibling_edges(self, service):
        """task 2111 step-3: the sibling-edge restore hook
        (_restore_falsely_superseded_sibling_edges) is invoked with the
        add_episode result and group_id, alongside the dependency-restore/
        node-dedup/normalize sweeps already wired into _execute_graphiti_write.
        RED until step-4 wires the call in."""
        from unittest.mock import AsyncMock

        from _fm_helpers import MockAddEpisodeResult, MockEdge

        mock_result = MockAddEpisodeResult(edges=[MockEdge(fact='sibling fact', uuid='sib1')])
        mock_result.entity_edges = []

        service.graphiti.add_episode = AsyncMock(return_value=mock_result)
        service.graphiti.bulk_remove_edges = AsyncMock(return_value=0)
        service._restore_falsely_superseded_sibling_edges = AsyncMock(return_value=0)

        payload = {
            'name': 'ep_test',
            'content': 'test content',
            'source': 'text',
            'group_id': 'test',
            'source_description': '',
        }
        await service._execute_graphiti_write(queued('add_episode', payload))

        service._restore_falsely_superseded_sibling_edges.assert_awaited_once()
        assert service._restore_falsely_superseded_sibling_edges.call_args == (
            (mock_result,), {'group_id': 'test'},
        )


# ---------------------------------------------------------------------------
# Tests for the write-time identity gate (task 2202 step-5/6): the identity
# lock wraps add_episode + _reconcile_episode_identity as one critical
# section in _execute_graphiti_write.
# ---------------------------------------------------------------------------

class TestWriteTimeIdentityGate:
    """_execute_graphiti_write holds α's per-group identity lock
    (GraphitiBackend._identity_lock_for) across add_episode AND the new
    _reconcile_episode_identity, making entity identity a write-time
    guarantee (task 2202 / W6-β) instead of a best-effort post-hoc sweep.

    Boundary signals per the W6 PRD:
      B1 — two concurrent same-group_id writes serialize (their
           add_episode+reconcile critical sections do not interleave), no
           unhandled error, scoped to ONE group_id — group-scoped identity
           only. Cross-graph isolation is task 2115's concern and is NOT
           asserted here.
      B2 — cross-episode duplicate-name collapse via the reconcile's
           _resolve_or_create_entity sub-pass; exercised directly in
           TestDedupEpisodeNodes (step-1/2), not repeated here.
      B3 — a Mem0 write for the group is not serialized by the identity
           lock (_execute_mem0_write never touches it — the lock is
           Graphiti-only).
    """

    @pytest.mark.asyncio
    async def test_lock_held_across_add_episode_and_reconcile_then_released(self, service):
        """The SAME Lock object is held (locked() is True) both while
        add_episode runs and while _reconcile_episode_identity runs, and is
        released (locked() is False) once _execute_graphiti_write returns.
        _reconcile_episode_identity is awaited with the add_episode result.

        RED: today _execute_graphiti_write acquires no lock and never calls
        _reconcile_episode_identity (it calls the five sweeps directly), so
        the lock is never held and the reconcile awaited-with assertion
        also fails.
        """
        from _fm_helpers import MockAddEpisodeResult

        from fused_memory.services.memory_service import ReconcileStats

        mock_result = MockAddEpisodeResult()
        lock = service.graphiti._identity_lock_for('test')
        observed_locked: dict[str, bool] = {}
        observed_same_lock: dict[str, bool] = {}

        async def fake_add_episode(*args, **kwargs):
            observed_locked['add_episode'] = lock.locked()
            observed_same_lock['add_episode'] = (
                service.graphiti._identity_lock_for('test') is lock
            )
            return mock_result

        async def fake_reconcile(result, *, group_id, referents=(),
                                 content='', referent_source='derived',
                                 ambiguous=None):
            observed_locked['reconcile'] = lock.locked()
            observed_same_lock['reconcile'] = (
                service.graphiti._identity_lock_for(group_id) is lock
            )
            assert result is mock_result
            assert group_id == 'test'
            return ReconcileStats()

        service.graphiti.add_episode = AsyncMock(side_effect=fake_add_episode)
        service._reconcile_episode_identity = AsyncMock(side_effect=fake_reconcile)

        payload = {
            'name': 'ep_test',
            'content': 'test content',
            'source': 'text',
            'group_id': 'test',
            'source_description': '',
        }
        await service._execute_graphiti_write(queued('add_episode', payload))

        assert observed_locked.get('add_episode') is True, 'lock must be held during add_episode'
        assert observed_locked.get('reconcile') is True, (
            'lock must be held during _reconcile_episode_identity'
        )
        assert observed_same_lock.get('add_episode') is True
        assert observed_same_lock.get('reconcile') is True
        assert lock.locked() is False, 'lock must be released after _execute_graphiti_write returns'
        service._reconcile_episode_identity.assert_awaited_once_with(
            mock_result, group_id='test', referents=(),
            # zeta reads the producer's ambiguity set off the wire (`None` here:
            # this payload carries no 'referents' blob at all, the legacy shape),
            # falls back to the FULL body for such a row, and reads the source to
            # decide whether the declared-set fallback is licensed; all three ride
            # this same locked call.
            ambiguous=None,
            content='test content', referent_source='none',
        )

    @pytest.mark.asyncio
    async def test_concurrent_same_group_writes_serialize_b1(self, service):
        """B1: two concurrent _execute_graphiti_write calls for the SAME
        group_id='test' do not interleave their add_episode+reconcile
        critical sections, and neither raises. Scoped to one group_id only
        — cross-graph isolation is task 2115's concern, not asserted here.

        RED: with no lock, both calls' add_episode invocations overlap
        (each yields at ``await asyncio.sleep(0)``), so the overlap
        detector trips.
        """
        from _fm_helpers import MockAddEpisodeResult

        from fused_memory.services.memory_service import ReconcileStats

        active = 0
        max_active = 0
        overlap_detected = False

        async def _bump():
            nonlocal active, max_active, overlap_detected
            active += 1
            max_active = max(max_active, active)
            if active > 1:
                overlap_detected = True
            await asyncio.sleep(0)
            active -= 1

        async def fake_add_episode(*args, **kwargs):
            await _bump()
            return MockAddEpisodeResult()

        async def fake_reconcile(result, *, group_id, referents=(),
                                 content='', referent_source='derived',
                                 ambiguous=None):
            await _bump()
            return ReconcileStats()

        service.graphiti.add_episode = AsyncMock(side_effect=fake_add_episode)
        service._reconcile_episode_identity = AsyncMock(side_effect=fake_reconcile)

        def make_payload(name):
            return {
                'name': name,
                'content': 'test content',
                'source': 'text',
                'group_id': 'test',
                'source_description': '',
            }

        results = await asyncio.gather(
            service._execute_graphiti_write(queued('add_episode', make_payload('a'))),
            service._execute_graphiti_write(queued('add_episode', make_payload('b'))),
            return_exceptions=True,
        )

        assert not any(isinstance(r, BaseException) for r in results), results
        assert not overlap_detected, (
            'two concurrent same-group_id critical sections interleaved'
        )
        assert max_active == 1

    @pytest.mark.asyncio
    async def test_mem0_write_not_serialized_by_identity_lock_b3(self, service):
        """B3: a Mem0 write for the same group_id completes without
        blocking while the identity lock is held, and never touches
        _identity_lock_for at all — the lock is Graphiti-only.

        Not RED today: _execute_mem0_write never touched the Graphiti
        identity lock even before this task, so this is a non-regression
        guard for the invariant, pinned alongside (a)/(b) above."""
        lock = service.graphiti._identity_lock_for('test')
        service.graphiti._identity_lock_for.reset_mock()

        await lock.acquire()
        try:
            payload = {
                'content': 'some fact',
                'project_id': 'test',
                'agent_id': 'agent-1',
                'metadata': {},
            }
            result = await asyncio.wait_for(service._execute_mem0_write(queued('mem0_add', payload)), timeout=1.0)
        finally:
            lock.release()

        assert result == {'results': [{'id': 'mem0-1'}]}
        service.graphiti._identity_lock_for.assert_not_called()


# ---------------------------------------------------------------------------
# Tests for _dual_write_callback reading result.edges  (step 11)
# ---------------------------------------------------------------------------

class TestDualWriteCallbackEdgesField:
    """step-11: _dual_write_callback reads edges from result.edges (the real
    field name) not result.entity_edges.
    """

    @pytest.mark.asyncio
    async def test_callback_reads_real_edges_field(self, service):
        """result.edges (not result.entity_edges) drives dual-write enqueue."""
        from _fm_helpers import MockAddEpisodeResult, MockEdge

        # Build a mock where entity_edges is empty but edges has content.
        # After our pre-1 fix, MockAddEpisodeResult mirrors entity_edges→edges,
        # but here we explicitly set them to different values to verify the
        # callback reads from 'edges'.
        result = MockAddEpisodeResult.__new__(MockAddEpisodeResult)
        result.entity_edges = []
        result.edges = [
            MockEdge(fact='Auth depends on Redis', uuid='e1'),
            MockEdge(fact='Redis stores sessions', uuid='e2'),
        ]

        await service._dual_write_callback(episode_write(), result)

        service.durable_queue.enqueue_batch.assert_called_once()
        batch = enqueued(service.durable_queue.enqueue_batch)
        assert len(batch) == 2, (
            '_dual_write_callback must read from result.edges (got 2 edges) '
            f'but found {len(batch)} items — it may still be reading entity_edges'
        )


# ---------------------------------------------------------------------------
# Tests for _refresh_entity_summaries_from_result (task 1949, fix a)
# ---------------------------------------------------------------------------


class TestRefreshEntitySummariesFromResult:
    """step-01/02/03/04: helper that refreshes summaries for edge endpoints
    touched by an add_episode/add_memory_graphiti result."""

    @pytest.mark.asyncio
    async def test_dedups_and_skips_empty_uuids(self, service):
        """Refreshes each unique non-empty edge endpoint uuid exactly once."""
        from _fm_helpers import MockAddEpisodeResult, MockEdge

        service.graphiti.refresh_entity_summary = AsyncMock(return_value={})

        result = MockAddEpisodeResult(edges=[
            MockEdge(fact='a', source_node_uuid='n1', target_node_uuid='n2'),
            MockEdge(fact='b', source_node_uuid='n2', target_node_uuid='n3'),
            MockEdge(fact='c', source_node_uuid='', target_node_uuid=''),
        ])

        await service._refresh_entity_summaries_from_result(result, group_id='proj')

        assert service.graphiti.refresh_entity_summary.await_count == 3, (
            'Expected exactly 3 refresh calls (n1, n2, n3 — n2 deduped, empty uuids skipped), '
            f'got {service.graphiti.refresh_entity_summary.await_count}'
        )
        called_uuids = {
            call.args[0] for call in service.graphiti.refresh_entity_summary.call_args_list
        }
        assert called_uuids == {'n1', 'n2', 'n3'}
        for call in service.graphiti.refresh_entity_summary.call_args_list:
            assert call.kwargs['group_id'] == 'proj'

    @pytest.mark.asyncio
    async def test_best_effort_continues_past_failure(self, service, caplog):
        """A refresh failure for one uuid must not stop refreshes for the rest."""
        from _fm_helpers import MockAddEpisodeResult, MockEdge

        async def _raise_for_n1(uuid, *, group_id):
            if uuid == 'n1':
                raise RuntimeError('boom')
            return {}

        service.graphiti.refresh_entity_summary = AsyncMock(side_effect=_raise_for_n1)

        result = MockAddEpisodeResult(edges=[
            MockEdge(fact='a', source_node_uuid='n1', target_node_uuid='n2'),
            MockEdge(fact='b', source_node_uuid='n2', target_node_uuid='n3'),
        ])

        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            # Must NOT raise despite n1's refresh failing
            await service._refresh_entity_summaries_from_result(result, group_id='proj')

        assert service.graphiti.refresh_entity_summary.await_count >= 3, (
            'Expected refresh to be attempted for n1 (fails), n2, and n3 (both succeed), '
            f'got {service.graphiti.refresh_entity_summary.await_count} attempts'
        )
        called_uuids = {
            call.args[0] for call in service.graphiti.refresh_entity_summary.call_args_list
        }
        assert {'n1', 'n2', 'n3'} <= called_uuids

        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warning_records) == 1, (
            f'Expected 1 WARNING record for the n1 failure, got {len(warning_records)}: '
            f'{[r.message for r in warning_records]}'
        )
        assert 'n1' in warning_records[0].message


class TestDualWriteCallbackRefreshesSummaries:
    """step-05/06: _dual_write_callback also triggers a post-ingestion summary
    refresh for edge endpoints touched by add_episode, in addition to its
    existing Mem0 batch-enqueue side effect."""

    @pytest.mark.asyncio
    async def test_callback_refreshes_endpoints_and_still_enqueues_mem0(self, service):
        """refresh_entity_summary is awaited for each edge endpoint, and the
        existing Mem0 batch-enqueue side effect is preserved."""
        from _fm_helpers import MockAddEpisodeResult, MockEdge

        service.graphiti.refresh_entity_summary = AsyncMock(return_value={})

        result = MockAddEpisodeResult(edges=[
            MockEdge(
                fact='Auth depends on Redis',
                source_node_uuid='auth',
                target_node_uuid='redis',
            ),
        ])
        await service._dual_write_callback(
            episode_write(envelope=envelope(agent_id='a', causation_id='c')), result
        )

        service.durable_queue.enqueue_batch.assert_called_once()

        assert service.graphiti.refresh_entity_summary.await_count == 2, (
            'Expected refresh for both edge endpoints (auth, redis), got '
            f'{service.graphiti.refresh_entity_summary.await_count}'
        )
        called_uuids = {
            call.args[0] for call in service.graphiti.refresh_entity_summary.call_args_list
        }
        assert called_uuids == {'auth', 'redis'}
        for call in service.graphiti.refresh_entity_summary.call_args_list:
            assert call.kwargs['group_id'] == 'test'


class TestRefreshSummariesCallback:
    """step-07/08: dedicated refresh-only callback for the add_memory_graphiti /
    replay_from_store ingestion paths. Unlike _dual_write_callback, this must
    NOT enqueue a Mem0 batch — those paths already write Mem0 directly, so a
    second enqueue here would double-write."""

    @pytest.mark.asyncio
    async def test_refreshes_without_mem0_enqueue(self, service):
        """Refreshes both edge endpoints and never touches the Mem0 queue."""
        from _fm_helpers import MockAddEpisodeResult, MockEdge

        service.graphiti.refresh_entity_summary = AsyncMock(return_value={})

        result = MockAddEpisodeResult(edges=[
            MockEdge(fact='x', source_node_uuid='e1', target_node_uuid='e2'),
        ])
        await service._refresh_summaries_callback(
            graphiti_memory_write(envelope=envelope(project_id='proj', group_id='proj')),
            result,
        )

        assert service.graphiti.refresh_entity_summary.await_count == 2, (
            'Expected refresh for both edge endpoints (e1, e2), got '
            f'{service.graphiti.refresh_entity_summary.await_count}'
        )
        called_uuids = {
            call.args[0] for call in service.graphiti.refresh_entity_summary.call_args_list
        }
        assert called_uuids == {'e1', 'e2'}
        for call in service.graphiti.refresh_entity_summary.call_args_list:
            assert call.kwargs['group_id'] == 'proj'
        service.durable_queue.enqueue_batch.assert_not_called()

    @pytest.mark.asyncio
    async def test_none_result_is_noop(self, service):
        """None result → no refresh attempts, no raise."""
        service.graphiti.refresh_entity_summary = AsyncMock(return_value={})

        await service._refresh_summaries_callback(
            graphiti_memory_write(envelope=envelope(project_id='proj', group_id='proj')),
            None,
        )

        service.graphiti.refresh_entity_summary.assert_not_called()
        service.durable_queue.enqueue_batch.assert_not_called()


class TestAddMemoryGraphitiRefreshWiring:
    """step-09/10: the add_memory_graphiti enqueue must carry
    QueueCallback.REFRESH_ENTITY_SUMMARIES so ingestion-time edge
    resolution on this path also triggers a post-write summary refresh."""

    @pytest.mark.asyncio
    async def test_add_memory_graphiti_enqueue_carries_refresh_callback_type(self, service):
        await service.add_memory(
            content='Auth depends on Redis',
            category='entities_and_relations',
            project_id='test',
        )

        graphiti_calls = [
            (value, callback)
            for value, callback in enqueued(service.durable_queue.enqueue)
            if isinstance(value, QueuedGraphitiMemoryWrite)
        ]
        assert len(graphiti_calls) == 1, (
            f'Expected exactly 1 add_memory_graphiti enqueue, got {len(graphiti_calls)}'
        )
        assert graphiti_calls[0][1] == QueueCallback.REFRESH_ENTITY_SUMMARIES


class TestReplayFromStoreRefreshWiring:
    """step-11/12: replay_from_store's add_memory_graphiti batch items must
    carry QueueCallback.REFRESH_ENTITY_SUMMARIES so bulk re-ingestion also
    triggers a post-write summary refresh."""

    @pytest.mark.asyncio
    async def test_replay_batch_items_carry_refresh_callback_type(self, service):
        service.mem0.get_all = AsyncMock(return_value={
            'results': [
                {'memory': 'Auth depends on Redis', 'metadata': {'category': 'entities_and_relations'}},
            ]
        })

        await service.replay_from_store('test')

        service.durable_queue.enqueue_batch.assert_called_once()
        batch = enqueued(service.durable_queue.enqueue_batch)
        graphiti_items = [
            callback for value, callback in batch
            if isinstance(value, QueuedGraphitiMemoryWrite)
        ]
        assert graphiti_items, 'Expected at least one add_memory_graphiti batch item'
        assert set(graphiti_items) == {QueueCallback.REFRESH_ENTITY_SUMMARIES}


class TestExecuteGraphitiWritePlanningRegistration:
    """step-5: _execute_graphiti_write registers episodes when temporal_context='planning'."""

    @pytest.mark.asyncio
    async def test_planning_episode_registered_in_registry(self, service):
        """After successful graphiti.add_episode with temporal_context='planning',
        the MINTED episode UUID (result.episode.uuid) is registered.

        Task 3561: registration used to key on payload['uuid'], a caller-minted
        value that named no graph node — so the search filter could never match
        it. It now keys on the uuid graphiti_core actually created.
        """
        from types import SimpleNamespace

        from _fm_helpers import MockAddEpisodeResult

        mock_registry = MagicMock()
        mock_registry.register = AsyncMock()
        service.planned_episode_registry = mock_registry
        service.graphiti.add_episode = AsyncMock(
            return_value=MockAddEpisodeResult(episode=SimpleNamespace(uuid='real-uuid'))
        )

        payload = {
            'name': 'episode_plan',
            'content': 'PRD content',
            'source': 'text',
            'group_id': 'myproject',
            'source_description': '[temporal:planning] plan',
            'temporal_context': 'planning',
        }
        await service._execute_graphiti_write(queued('add_episode', payload))

        mock_registry.register.assert_called_once_with('real-uuid', 'myproject')

    @pytest.mark.asyncio
    async def test_no_temporal_context_skips_registration(self, service):
        """Without temporal_context, no registration should occur."""
        mock_registry = MagicMock()
        mock_registry.register = AsyncMock()
        service.planned_episode_registry = mock_registry

        payload = {
            'uuid': 'episode-normal-uuid',
            'name': 'episode_normal',
            'content': 'Regular content',
            'source': 'text',
            'group_id': 'myproject',
            'source_description': 'normal',
        }
        await service._execute_graphiti_write(queued('add_episode', payload))

        mock_registry.register.assert_not_called()

    @pytest.mark.asyncio
    async def test_current_temporal_context_skips_registration(self, service):
        """temporal_context='current' should NOT trigger registration."""
        mock_registry = MagicMock()
        mock_registry.register = AsyncMock()
        service.planned_episode_registry = mock_registry

        payload = {
            'uuid': 'episode-current-uuid',
            'name': 'episode_current',
            'content': 'Current content',
            'source': 'text',
            'group_id': 'myproject',
            'source_description': 'current',
            'temporal_context': 'current',
        }
        await service._execute_graphiti_write(queued('add_episode', payload))

        mock_registry.register.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_registry_no_error_on_planning(self, service):
        """If planned_episode_registry is None (not wired), no error on planning episode."""
        # Ensure attribute is None (default)
        service.planned_episode_registry = None

        payload = {
            'uuid': 'episode-orphan-uuid',
            'name': 'episode_orphan',
            'content': 'PRD content',
            'source': 'text',
            'group_id': 'myproject',
            'source_description': 'plan',
            'temporal_context': 'planning',
        }
        # Should not raise
        await service._execute_graphiti_write(queued('add_episode', payload))

    @pytest.mark.asyncio
    async def test_empty_group_id_skips_registration(self, service):
        """When group_id is empty string in payload, register() must NOT be called.

        Currently FAILS because the code calls register(uuid, '') with an empty
        group_id, silently making the episode invisible to search filtering which
        queries by actual project_id (never matches '').
        """
        mock_registry = MagicMock()
        mock_registry.register = AsyncMock()
        service.planned_episode_registry = mock_registry

        await service._execute_graphiti_write(
            episode_write(
                envelope=envelope(group_id=''),
                temporal_context='planning',
                source_description='[temporal:planning] plan',
            )
        )

        # Registration must be skipped — not called with empty group_id
        mock_registry.register.assert_not_called()


class TestSearchGraphitiFiltering:
    """step-11: _search_graphiti excludes edges whose ALL episodes are in planned registry."""

    @pytest.fixture
    def service_with_registry(self, service):
        """Service with a mocked planned_episode_registry."""
        from unittest.mock import AsyncMock, MagicMock
        mock_registry = MagicMock()
        mock_registry.get_planned_uuids = AsyncMock(return_value=set())
        service.planned_episode_registry = mock_registry
        return service

    @pytest.mark.asyncio
    async def test_edge_with_all_planned_episodes_excluded_by_default(
        self, service_with_registry
    ):
        """Edge whose ALL episode UUIDs are in the planned registry is excluded by default."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        ep1, ep2 = 'plan-ep-1', 'plan-ep-2'
        service_with_registry.planned_episode_registry.get_planned_uuids = AsyncMock(
            return_value={ep1, ep2}
        )
        service_with_registry.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='PRD: CostStore extends AgentResult',
                uuid='edge-planned-1',
                episodes=[ep1, ep2],
            ),
        ])

        scope = Scope(project_id='test')
        results = await service_with_registry._search_graphiti('CostStore', scope, 10)

        assert len(results) == 0, (
            'Edge with all-planned episodes must be excluded from default search results'
        )

    @pytest.mark.asyncio
    async def test_edge_with_mixed_episodes_not_excluded(
        self, service_with_registry
    ):
        """Edge with mixed episodes (some planned, some not) is NOT excluded."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        ep_planned = 'plan-ep-1'
        ep_real = 'real-ep-2'
        service_with_registry.planned_episode_registry.get_planned_uuids = AsyncMock(
            return_value={ep_planned}
        )
        service_with_registry.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Fact confirmed in both plan and reality',
                uuid='edge-mixed-1',
                episodes=[ep_planned, ep_real],
            ),
        ])

        scope = Scope(project_id='test')
        results = await service_with_registry._search_graphiti('fact', scope, 10)

        assert len(results) == 1, (
            'Edge with mixed episodes must NOT be excluded (only exclude all-planned)'
        )

    @pytest.mark.asyncio
    async def test_edge_with_no_episodes_not_excluded(
        self, service_with_registry
    ):
        """Edge with no episode provenance is NOT excluded (not a planned edge)."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        service_with_registry.planned_episode_registry.get_planned_uuids = AsyncMock(
            return_value={'plan-ep-1'}
        )
        service_with_registry.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Fact with no provenance',
                uuid='edge-no-ep-1',
                episodes=[],
            ),
        ])

        scope = Scope(project_id='test')
        results = await service_with_registry._search_graphiti('fact', scope, 10)

        assert len(results) == 1, 'Edge with no episodes must NOT be excluded'

    @pytest.mark.asyncio
    async def test_edge_with_non_planned_episodes_not_excluded(
        self, service_with_registry
    ):
        """Edge with all non-planned episodes is NOT excluded."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        service_with_registry.planned_episode_registry.get_planned_uuids = AsyncMock(
            return_value={'plan-ep-1'}
        )
        service_with_registry.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Implemented fact',
                uuid='edge-real-1',
                episodes=['real-ep-a', 'real-ep-b'],
            ),
        ])

        scope = Scope(project_id='test')
        results = await service_with_registry._search_graphiti('fact', scope, 10)

        assert len(results) == 1, 'Edge with non-planned episodes must NOT be excluded'

    @pytest.mark.asyncio
    async def test_no_registry_does_not_filter(self, service):
        """When planned_episode_registry is None, no filtering occurs."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        service.planned_episode_registry = None
        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(fact='Some fact', uuid='edge-1', episodes=['ep-1']),
        ])

        scope = Scope(project_id='test')
        results = await service._search_graphiti('fact', scope, 10)

        assert len(results) == 1, 'Without registry, all edges must be returned'


class TestSearchGraphitiIncludePlanned:
    """step-13: _search_graphiti with include_planned=True includes planned edges and marks them."""

    @pytest.fixture
    def service_with_registry(self, service):
        """Service with a mocked planned_episode_registry."""
        from unittest.mock import AsyncMock, MagicMock
        mock_registry = MagicMock()
        mock_registry.get_planned_uuids = AsyncMock(return_value=set())
        service.planned_episode_registry = mock_registry
        return service

    @pytest.mark.asyncio
    async def test_planned_edges_included_when_include_planned_true(
        self, service_with_registry
    ):
        """With include_planned=True, edges that would normally be filtered are included."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        ep1, ep2 = 'plan-ep-1', 'plan-ep-2'
        service_with_registry.planned_episode_registry.get_planned_uuids = AsyncMock(
            return_value={ep1, ep2}
        )
        service_with_registry.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='PRD: CostStore extends AgentResult',
                uuid='edge-planned-1',
                episodes=[ep1, ep2],
            ),
        ])

        scope = Scope(project_id='test')
        results = await service_with_registry._search_graphiti(
            'CostStore', scope, 10, include_planned=True
        )

        assert len(results) == 1, (
            'With include_planned=True, planned edges must be returned'
        )

    @pytest.mark.asyncio
    async def test_planned_edges_marked_in_metadata(
        self, service_with_registry
    ):
        """With include_planned=True, planned edges have metadata['planned'] = True."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        ep1 = 'plan-ep-1'
        service_with_registry.planned_episode_registry.get_planned_uuids = AsyncMock(
            return_value={ep1}
        )
        service_with_registry.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='PRD: planned fact',
                uuid='edge-planned-2',
                episodes=[ep1],
            ),
        ])

        scope = Scope(project_id='test')
        results = await service_with_registry._search_graphiti(
            'planned', scope, 10, include_planned=True
        )

        assert len(results) == 1
        assert results[0].metadata.get('planned') is True, (
            "Planned edges must have metadata['planned'] = True when include_planned=True"
        )

    # task 3658: the RRF stamping must not clobber the planned marker, and a
    # planned edge that survives include_planned=True DOES consume a rank.
    @pytest.mark.asyncio
    async def test_planned_marker_survives_alongside_rrf_fields(
        self, service_with_registry
    ):
        """metadata['planned'] coexists with store_rank/store_score stamping."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope
        from fused_memory.services.memory_service import RRF_K

        ep1 = 'plan-ep-1'
        service_with_registry.planned_episode_registry.get_planned_uuids = AsyncMock(
            return_value={ep1}
        )
        service_with_registry.graphiti.search = AsyncMock(return_value=[
            MockEdge(fact='Real fact', uuid='edge-real', episodes=['real-ep']),
            MockEdge(fact='PRD: planned fact', uuid='edge-planned', episodes=[ep1]),
        ])

        scope = Scope(project_id='test')
        results = await service_with_registry._search_graphiti(
            'planned', scope, 10, include_planned=True
        )

        assert [r.id for r in results] == ['edge-real', 'edge-planned']
        assert 'planned' not in results[0].metadata
        assert results[1].metadata['planned'] is True, (
            'RRF stamping must not clobber the planned marker'
        )
        # Both edges survive, so both consume a rank.
        assert [r.metadata['store_rank'] for r in results] == [1, 2]
        assert [r.metadata['store_score'] for r in results] == [None, None]
        assert results[1].relevance_score == pytest.approx(1.0 / (RRF_K + 2))


class TestSearchMem0Filtering:
    """step-15: _search_mem0 filtering — exclude planned=True by default, include with flag."""

    @pytest.mark.asyncio
    async def test_planned_result_excluded_by_default(self, service):
        """Result with metadata.planned=True is excluded from default search."""
        from fused_memory.models.scope import Scope

        service.mem0.search = AsyncMock(return_value={
            'results': [
                {
                    'id': 'm-planned-1',
                    'memory': 'PRD: system will use GraphQL',
                    'score': 0.9,
                    'metadata': {'category': 'decisions_and_rationale', 'planned': True},
                },
            ]
        })

        scope = Scope(project_id='test')
        results = await service._search_mem0('GraphQL', scope, 10)

        assert len(results) == 0, (
            'Result with planned=True must be excluded from default Mem0 search'
        )

    @pytest.mark.asyncio
    async def test_planned_result_included_when_include_planned_true(self, service):
        """Result with metadata.planned=True is included when include_planned=True."""
        from fused_memory.models.scope import Scope

        service.mem0.search = AsyncMock(return_value={
            'results': [
                {
                    'id': 'm-planned-2',
                    'memory': 'PRD: system will use GraphQL',
                    'score': 0.9,
                    'metadata': {'category': 'decisions_and_rationale', 'planned': True},
                },
            ]
        })

        scope = Scope(project_id='test')
        results = await service._search_mem0('GraphQL', scope, 10, include_planned=True)

        assert len(results) == 1, (
            'Result with planned=True must be included when include_planned=True'
        )

    @pytest.mark.asyncio
    async def test_non_planned_result_not_excluded(self, service):
        """Result without planned metadata is NOT excluded."""
        from fused_memory.models.scope import Scope

        service.mem0.search = AsyncMock(return_value={
            'results': [
                {
                    'id': 'm-real-1',
                    'memory': 'We use PostgreSQL for persistence',
                    'score': 0.85,
                    'metadata': {'category': 'decisions_and_rationale'},
                },
            ]
        })

        scope = Scope(project_id='test')
        results = await service._search_mem0('PostgreSQL', scope, 10)

        assert len(results) == 1, 'Non-planned result must NOT be excluded'


class TestSearchMem0RrfFields:
    """Task 3658: _search_mem0 stamps store_rank/store_score and scores via RRF.

    The Mem0 cosine no longer reaches relevance_score at all — it moves to
    metadata['store_score'], the honest per-store signal the E1 retrieval probe
    and the task 3212 telemetry read.  relevance_score becomes the ordinal
    fused value.
    """

    @pytest.mark.asyncio
    async def test_rank_is_contiguous_over_survivors_and_score_is_rrf(self, service):
        """Ranks are 1-based over survivors; a planned skip does not consume one."""
        from fused_memory.models.scope import Scope
        from fused_memory.services.memory_service import RRF_K

        service.mem0.search = AsyncMock(return_value={
            'results': [
                {
                    'id': 'm-1', 'memory': 'Postgres for persistence', 'score': 0.79,
                    'metadata': {'category': 'decisions_and_rationale'},
                },
                {
                    # Skipped (planned) — must NOT consume rank 2.
                    'id': 'm-planned', 'memory': 'PRD: maybe GraphQL', 'score': 0.71,
                    'metadata': {'category': 'decisions_and_rationale', 'planned': True},
                },
                {
                    'id': 'm-3', 'memory': 'Qdrant for vectors', 'score': 0.62,
                    'metadata': {'category': 'decisions_and_rationale'},
                },
            ]
        })

        scope = Scope(project_id='test')
        results = await service._search_mem0('storage', scope, 10)

        assert [r.id for r in results] == ['m-1', 'm-3']
        assert [r.metadata['store_rank'] for r in results] == [1, 2], (
            'A result skipped for planned=True must not consume a rank'
        )
        assert [r.metadata['store_score'] for r in results] == [0.79, 0.62], (
            'store_score must carry the raw Mem0 cosine verbatim'
        )
        for r in results:
            assert isinstance(r.metadata['store_score'], float)
            assert r.relevance_score == pytest.approx(
                1.0 / (RRF_K + r.metadata['store_rank'])
            )
            assert r.relevance_score != pytest.approx(r.metadata['store_score']), (
                'The cosine must no longer reach relevance_score'
            )

    @pytest.mark.asyncio
    async def test_preexisting_metadata_keys_survive_stamping(self, service):
        """category/planned and other backend keys coexist with the two new keys."""
        from fused_memory.models.scope import Scope

        service.mem0.search = AsyncMock(return_value={
            'results': [
                {
                    'id': 'm-p', 'memory': 'PRD: planned thing', 'score': 0.88,
                    'metadata': {
                        'category': 'procedural_knowledge',
                        'planned': True,
                        'topic': 'docs-prd-landing',
                    },
                },
            ]
        })

        scope = Scope(project_id='test')
        results = await service._search_mem0('planned', scope, 10, include_planned=True)

        meta = results[0].metadata
        assert meta['category'] == 'procedural_knowledge'
        assert meta['planned'] is True
        assert meta['topic'] == 'docs-prd-landing'
        assert meta['store_rank'] == 1
        assert meta['store_score'] == 0.88
        assert results[0].category == MemoryCategory.procedural_knowledge

    @pytest.mark.asyncio
    async def test_stamping_does_not_mutate_the_backend_response_dict(self, service):
        """_search_mem0 must COPY the backend metadata dict before stamping.

        `meta` is the dict object lifted straight out of the Mem0Backend.search
        response; stamping into it would mutate the caller's response structure
        in place — invisible in the common path, and exactly the kind of
        aliasing bug no other test would catch.
        """
        from fused_memory.models.scope import Scope

        meta_1 = {'category': 'observations_and_summaries'}
        meta_2 = {'category': 'observations_and_summaries'}
        service.mem0.search = AsyncMock(return_value={
            'results': [
                {'id': 'm-a', 'memory': 'A', 'score': 0.9, 'metadata': meta_1},
                {'id': 'm-b', 'memory': 'B', 'score': 0.8, 'metadata': meta_2},
            ]
        })

        scope = Scope(project_id='test')
        results = await service._search_mem0('anything', scope, 10)

        for original in (meta_1, meta_2):
            assert 'store_rank' not in original, (
                'store_rank leaked into the backend response dict (aliasing bug)'
            )
            assert 'store_score' not in original, (
                'store_score leaked into the backend response dict (aliasing bug)'
            )
        # The results carry the stamped copies.
        assert results[0].metadata is not meta_1
        assert results[0].metadata['store_rank'] == 1
        assert results[1].metadata['store_rank'] == 2

    @pytest.mark.asyncio
    async def test_missing_score_defaults_to_zero_and_still_gets_a_rank(self, service):
        """A result with no 'score' key keeps the existing 0.0 default."""
        from fused_memory.models.scope import Scope
        from fused_memory.services.memory_service import RRF_K

        service.mem0.search = AsyncMock(return_value={
            'results': [
                {'id': 'm-noscore', 'memory': 'No score field', 'metadata': {}},
            ]
        })

        scope = Scope(project_id='test')
        results = await service._search_mem0('anything', scope, 10)

        assert len(results) == 1
        assert results[0].metadata['store_score'] == 0.0
        assert results[0].metadata['store_rank'] == 1
        assert results[0].relevance_score == pytest.approx(1.0 / (RRF_K + 1))


class TestSearchMem0CreatedAt:
    """step-1 (task-1369): _search_mem0 propagates Mem0 server-stamped created_at to MemoryResult."""

    @pytest.mark.asyncio
    async def test_created_at_populated_from_top_level_field(self, service):
        """When mem0.search returns a result with top-level created_at, MemoryResult.created_at is set."""
        from fused_memory.models.scope import Scope

        service.mem0.search = AsyncMock(return_value={
            'results': [
                {
                    'id': 'm1',
                    'memory': 'x',
                    'score': 0.9,
                    'created_at': '2026-05-15T10:00:00+00:00',
                    'metadata': {'category': 'observations_and_summaries'},
                },
            ]
        })

        scope = Scope(project_id='test')
        results = await service._search_mem0('x', scope, 10)

        assert len(results) == 1
        assert results[0].created_at == '2026-05-15T10:00:00+00:00', (
            'MemoryResult.created_at must be populated from the Mem0 top-level created_at field'
        )

    @pytest.mark.asyncio
    async def test_created_at_is_none_when_key_absent(self, service):
        """When mem0.search returns a result without created_at, MemoryResult.created_at is None."""
        from fused_memory.models.scope import Scope

        service.mem0.search = AsyncMock(return_value={
            'results': [
                {
                    'id': 'm2',
                    'memory': 'y',
                    'score': 0.8,
                    'metadata': {'category': 'observations_and_summaries'},
                },
            ]
        })

        scope = Scope(project_id='test')
        results = await service._search_mem0('y', scope, 10)

        assert len(results) == 1
        assert results[0].created_at is None, (
            'MemoryResult.created_at must be None when created_at is absent in the Mem0 result'
        )


class TestSearchIncludePlannedPassthrough:
    """step-17: MemoryService.search passes include_planned to _search_graphiti and _search_mem0."""

    @pytest.mark.asyncio
    async def test_include_planned_true_passes_through_to_graphiti(self, service):
        """search(include_planned=True) passes the flag to _search_graphiti."""
        from unittest.mock import patch

        captured_kwargs = {}

        async def mock_search_graphiti(query, scope, limit, include_planned=False):
            captured_kwargs['include_planned'] = include_planned
            return []

        with patch.object(service, '_search_graphiti', side_effect=mock_search_graphiti):
            await service.search(
                query='test', project_id='test', stores=['graphiti'],
                include_planned=True
            )

        assert captured_kwargs.get('include_planned') is True, (
            'include_planned=True must be forwarded to _search_graphiti'
        )

    @pytest.mark.asyncio
    async def test_include_planned_false_passes_through_to_mem0(self, service):
        """search(include_planned=False) [default] passes False to _search_mem0."""
        from unittest.mock import patch

        captured_kwargs = {}

        async def mock_search_mem0(query, scope, limit, include_planned=False, categories=None):
            captured_kwargs['include_planned'] = include_planned
            return []

        with patch.object(service, '_search_mem0', side_effect=mock_search_mem0):
            await service.search(
                query='test', project_id='test', stores=['mem0'],
            )

        assert captured_kwargs.get('include_planned') is False, (
            'include_planned=False (default) must be forwarded to _search_mem0'
        )

    @pytest.mark.asyncio
    async def test_include_planned_true_passes_through_to_mem0(self, service):
        """search(include_planned=True) passes True to _search_mem0."""
        from unittest.mock import patch

        captured_kwargs = {}

        async def mock_search_mem0(query, scope, limit, include_planned=False, categories=None):
            captured_kwargs['include_planned'] = include_planned
            return []

        with patch.object(service, '_search_mem0', side_effect=mock_search_mem0):
            await service.search(
                query='test', project_id='test', stores=['mem0'],
                include_planned=True
            )

        assert captured_kwargs.get('include_planned') is True, (
            'include_planned=True must be forwarded to _search_mem0'
        )


class TestInitializeLifecycleConflict:
    """step-29/30: initialize() must not overwrite an externally-set registry."""

    @pytest.mark.asyncio
    async def test_external_registry_preserved_after_initialize(self, service, mock_config):
        """If set_planned_registry() was called before initialize(), the external
        registry must be preserved. Currently FAILS because initialize() unconditionally
        creates a new registry, replacing the external one.
        """
        # Simulate external wiring via set_planned_registry()
        external_registry = MagicMock()
        external_registry.initialize = AsyncMock()
        service.set_planned_registry(external_registry)

        # Patch DurableWriteQueue and PlannedEpisodeRegistry so we can call initialize()
        # without real backends. The key contract: when planned_episode_registry is already
        # set externally, initialize() must NOT create a new one.
        mock_registry_inst = MagicMock()
        mock_registry_inst.initialize = AsyncMock()
        MockRegistryCls = MagicMock(return_value=mock_registry_inst)

        mock_dq_inst = MagicMock()
        mock_dq_inst.initialize = AsyncMock()
        mock_dq_inst.register_callback = MagicMock()

        with (
            patch.object(service.graphiti, 'initialize', new_callable=AsyncMock),
            patch('fused_memory.services.memory_service.DurableWriteQueue', return_value=mock_dq_inst),
            patch(
                'fused_memory.services.planned_episode_registry.PlannedEpisodeRegistry',
                MockRegistryCls,
            ),
        ):
            await service.initialize()

        # The externally-set registry must be the one that's still in place
        assert service.planned_episode_registry is external_registry, (
            'initialize() must not replace an externally-set registry'
        )
        # PlannedEpisodeRegistry constructor must NOT have been called
        MockRegistryCls.assert_not_called()


class TestInitializeQueueTransientConfigWiring:
    """Task 1936: initialize() must forward QueueConfig's error-aware retry
    fields (transient_max_attempts, transient_error_names) into the
    DurableWriteQueue construction.
    """

    @pytest.mark.asyncio
    async def test_transient_retry_config_forwarded(self, service, mock_config):
        mock_config.queue.transient_max_attempts = 999
        mock_config.queue.transient_error_names = ['SentinelTransientError']

        mock_registry_inst = MagicMock()
        mock_registry_inst.initialize = AsyncMock()
        MockRegistryCls = MagicMock(return_value=mock_registry_inst)

        mock_dq_inst = MagicMock()
        mock_dq_inst.initialize = AsyncMock()
        mock_dq_inst.register_callback = MagicMock()

        with (
            patch.object(service.graphiti, 'initialize', new_callable=AsyncMock),
            patch(
                'fused_memory.services.memory_service.DurableWriteQueue',
                return_value=mock_dq_inst,
            ) as MockDurableWriteQueueCls,
            patch(
                'fused_memory.services.planned_episode_registry.PlannedEpisodeRegistry',
                MockRegistryCls,
            ),
        ):
            await service.initialize()

        MockDurableWriteQueueCls.assert_called_once()
        kwargs = MockDurableWriteQueueCls.call_args.kwargs
        assert kwargs['transient_max_attempts'] == 999
        assert kwargs['transient_error_names'] == ['SentinelTransientError']


class TestSearchGraphitiInvalidatedFiltering:
    """Task 312: _search_graphiti filters out edges where invalid_at is not None."""

    # step-1: edge with invalid_at set is excluded
    @pytest.mark.asyncio
    async def test_edge_with_invalid_at_excluded(self, service):
        """Edge with non-null invalid_at is excluded from _search_graphiti results."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        dt_invalid = datetime(2024, 9, 1, 10, 0, 0, tzinfo=UTC)
        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Service B deprecated',
                uuid='edge-invalidated-1',
                valid_at=None,
                invalid_at=dt_invalid,
            ),
        ])

        scope = Scope(project_id='test')
        results = await service._search_graphiti('Service B', scope, 10)

        assert len(results) == 0, (
            'Edge with non-null invalid_at must be excluded from search results'
        )

    # step-3: edge with invalid_at=None is NOT excluded
    @pytest.mark.asyncio
    async def test_edge_without_invalid_at_not_excluded(self, service):
        """Edge with invalid_at=None (valid fact) is included in _search_graphiti results."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        dt_valid = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Service A is healthy',
                uuid='edge-valid-1',
                valid_at=dt_valid,
                invalid_at=None,
            ),
        ])

        scope = Scope(project_id='test')
        results = await service._search_graphiti('Service A', scope, 10)

        assert len(results) == 1, (
            'Edge with invalid_at=None must be included in search results'
        )
        assert results[0].id == 'edge-valid-1'

    # step-5: mixed valid and invalidated edges — only valid ones survive
    @pytest.mark.asyncio
    async def test_mixed_valid_and_invalidated_edges_filtered(self, service):
        """3 edges (2 valid, 1 invalidated) → exactly 2 results, invalidated excluded."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        dt_valid = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        dt_invalid = datetime(2024, 9, 1, 0, 0, 0, tzinfo=UTC)
        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(fact='Current fact A', uuid='edge-valid-a', valid_at=dt_valid, invalid_at=None),
            MockEdge(fact='Superseded fact B', uuid='edge-invalid-b', valid_at=dt_valid, invalid_at=dt_invalid),
            MockEdge(fact='Current fact C', uuid='edge-valid-c', valid_at=dt_valid, invalid_at=None),
        ])

        scope = Scope(project_id='test')
        results = await service._search_graphiti('fact', scope, 10)

        assert len(results) == 2, (
            'Only 2 of 3 edges are valid; 1 invalidated edge must be excluded'
        )
        result_ids = {r.id for r in results}
        assert 'edge-invalid-b' not in result_ids, (
            'Invalidated edge must not appear in results'
        )
        assert 'edge-valid-a' in result_ids
        assert 'edge-valid-c' in result_ids

    # step-7: _search_graphiti over-fetches from Graphiti to compensate for filtered edges
    @pytest.mark.asyncio
    async def test_overfetch_compensates_for_filtered_edges(self, service):
        """_search_graphiti calls graphiti.search with num_results=int(limit*1.5)+1."""
        from fused_memory.models.scope import Scope

        service.graphiti.search = AsyncMock(return_value=[])

        scope = Scope(project_id='test')
        await service._search_graphiti('query', scope, limit=10)

        service.graphiti.search.assert_called_once()
        call_kwargs = service.graphiti.search.call_args
        actual_num_results = call_kwargs.kwargs.get('num_results', call_kwargs.args[2] if len(call_kwargs.args) > 2 else None)
        expected_num_results = int(10 * 1.5) + 1  # = 16
        assert actual_num_results == expected_num_results, (
            f'graphiti.search must be called with num_results={expected_num_results} '
            f'(int(limit * 1.5) + 1 for limit=10), got {actual_num_results}'
        )

    # step-9: results are truncated to limit after filtering
    @pytest.mark.asyncio
    async def test_results_truncated_to_limit(self, service):
        """When Graphiti returns more valid edges than limit, results are capped at limit."""
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        dt_valid = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        # 15 valid edges returned by Graphiti
        edges = [
            MockEdge(fact=f'Fact {n}', uuid=f'edge-valid-{n}', valid_at=dt_valid, invalid_at=None)
            for n in range(15)
        ]
        service.graphiti.search = AsyncMock(return_value=edges)

        scope = Scope(project_id='test')
        results = await service._search_graphiti('fact', scope, limit=10)

        assert len(results) == 10, (
            'Results must be truncated to limit=10 when Graphiti returns more valid edges'
        )

    # step-11 (task 3658): scores are ORDINAL RRF values over the SURVIVING rank.
    # Supersedes the pre-RRF contract this test used to pin (synthesized
    # score = max(0, 1 - i*0.05), keyed on the raw pre-filter index i), which
    # task 3658 deleted: Graphiti exposes no scores at all, so a synthesized
    # similarity was never an honest number to merge against Mem0 cosines.
    @pytest.mark.asyncio
    async def test_scores_are_rrf_over_surviving_rank(self, service):
        """Surviving edges are scored 1/(RRF_K + rank), rank contiguous over survivors.

        Graphiti returns 5 edges at positions 0-4; the edges at positions 1 and
        3 are invalidated (invalid_at set).  The three survivors must take
        ranks 1, 2, 3 — NOT 1, 3, 5 — because a filtered edge must not consume
        a rank: RRF maps rank directly to score, so a gap would silently
        penalize the store for facts the caller never sees.
        """
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope
        from fused_memory.services.memory_service import RRF_K

        dt_valid = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        dt_invalid = datetime(2024, 9, 1, 0, 0, 0, tzinfo=UTC)

        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(fact='Fact at pos 0', uuid='pos-0', valid_at=dt_valid, invalid_at=None),        # survivor -> rank 1
            MockEdge(fact='Superseded at pos 1', uuid='pos-1', valid_at=dt_valid, invalid_at=dt_invalid),  # filtered
            MockEdge(fact='Fact at pos 2', uuid='pos-2', valid_at=dt_valid, invalid_at=None),        # survivor -> rank 2
            MockEdge(fact='Superseded at pos 3', uuid='pos-3', valid_at=dt_valid, invalid_at=dt_invalid),  # filtered
            MockEdge(fact='Fact at pos 4', uuid='pos-4', valid_at=dt_valid, invalid_at=None),        # survivor -> rank 3
        ])

        scope = Scope(project_id='test')
        results = await service._search_graphiti('fact', scope, limit=10)

        assert len(results) == 3, 'Three edges should survive filtering'

        # Ranks are 1-based and contiguous over SURVIVORS, in Graphiti's order.
        assert [r.id for r in results] == ['pos-0', 'pos-2', 'pos-4']
        assert [r.metadata['store_rank'] for r in results] == [1, 2, 3], (
            'store_rank must be contiguous 1..N over surviving edges — a '
            'filtered edge must not consume a rank'
        )

        # Graphiti has no scores of its own: store_score is honestly absent.
        for r in results:
            assert r.metadata['store_score'] is None, (
                "Graphiti's public search() exposes no scores, so store_score "
                'must be None rather than a synthesized stand-in'
            )

        # relevance_score is the ordinal RRF value derived from that rank.
        for r in results:
            assert r.relevance_score == pytest.approx(
                1.0 / (RRF_K + r.metadata['store_rank'])
            ), f'{r.id}: relevance_score must be 1/(RRF_K + store_rank)'

        # The old synthesized sequence is gone entirely.
        for r in results:
            for stale in (1.0, 0.95, 0.90, 0.80):
                assert r.relevance_score != pytest.approx(stale), (
                    f'{r.id} still carries the pre-RRF synthesized score {stale}'
                )

        scores = [r.relevance_score for r in results]
        assert scores == sorted(scores, reverse=True) and len(set(scores)) == 3, (
            'RRF scores must be strictly decreasing in rank order'
        )

    @pytest.mark.asyncio
    async def test_restored_edge_with_expired_at_alone_is_returned(self, service):
        """A restored edge — ``invalid_at`` None, ``expired_at`` set — surfaces
        (task 4714, esc-4714-9).

        The restore hooks clear ``invalid_at`` and keep ``expired_at`` as the
        restored-edge signature, and graphiti_core never sets ``expired_at``
        without ``invalid_at``, so ``expired_at`` alone marks a restored fact.
        Three edges go in: one fully active, one superseded via ``invalid_at``
        (task 312), and one restored.  The active and restored facts come back,
        ranked contiguously over the survivors.
        """
        from _fm_helpers import MockEdge

        from fused_memory.models.scope import Scope

        dt_valid = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        dt_retired = datetime(2024, 9, 1, 0, 0, 0, tzinfo=UTC)

        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact='Current fact',
                uuid='edge-active',
                valid_at=dt_valid,
                invalid_at=None,
                expired_at=None,
            ),
            MockEdge(
                fact='Superseded fact',
                uuid='edge-invalid-at',
                valid_at=dt_valid,
                invalid_at=dt_retired,
                expired_at=None,
            ),
            MockEdge(
                fact='Restored fact',
                uuid='edge-restored',
                valid_at=dt_valid,
                invalid_at=None,
                expired_at=dt_retired,
            ),
        ])

        scope = Scope(project_id='test')
        results = await service._search_graphiti('fact', scope, limit=10)

        assert [r.id for r in results] == ['edge-active', 'edge-restored'], (
            'the superseded edge must be dropped (task 312) and the restored '
            'edge kept: expired_at alone does not retire an edge (esc-4714-9)'
        )
        assert [r.content for r in results] == ['Current fact', 'Restored fact']

        assert [r.metadata['store_rank'] for r in results] == [1, 2], (
            'store_rank must be contiguous over survivors — the dropped '
            'superseded edge must not consume a rank'
        )


class TestSearchRrfMerge:
    """Task 3658: MemoryService.search merges the two stores by RRF, not by precedence.

    This is the contract the merge lane actually gates.  The seeded
    real-embedder probe in tests/test_rrf_cross_store_merge.py is
    `integration`-marked and therefore deselected by the package's default
    addopts, so it corroborates the signal but cannot pin it — these unit tests
    must stand alone.

    Because the two stores never return the same result id (Graphiti edge uuid
    vs Mem0 memory id, and there is no cross-store dedup), every result's fused
    score is the single term 1/(RRF_K + its own store rank).  Merged order is
    therefore a rank INTERLEAVE, which is precisely what ends the Mem0
    shut-out: on the old (is_primary, -score) sort, five Graphiti results filled
    limit=5 and truncation dropped Mem0 entirely.
    """

    @staticmethod
    def _route(primary):
        """A deterministic two-store route, bypassing the real classifier."""
        from fused_memory.models.enums import QueryType
        from fused_memory.models.memory import ReadRouteResult

        return ReadRouteResult(
            query_type=QueryType.broad,
            stores=[SourceStore.graphiti, SourceStore.mem0],
            primary_store=primary,
        )

    @staticmethod
    def _seed_both_stores(service, *, graphiti_edges=5, mem0_results=5):
        """Seed N Graphiti edges and M Mem0 results with descending cosines."""
        from _fm_helpers import MockEdge

        dt_valid = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        service.graphiti.search = AsyncMock(return_value=[
            MockEdge(
                fact=f'Graphiti fact {n}', uuid=f'g-{n}',
                valid_at=dt_valid, invalid_at=None,
            )
            for n in range(1, graphiti_edges + 1)
        ])
        service.mem0.search = AsyncMock(return_value={
            'results': [
                {
                    'id': f'm-{n}',
                    'memory': f'Mem0 memory {n}',
                    # Descending, and deliberately high for m-1: under RRF its
                    # placement must come from its RANK, not its cosine.
                    'score': round(0.79 - 0.05 * (n - 1), 4),
                    'metadata': {'category': 'observations_and_summaries'},
                }
                for n in range(1, mem0_results + 1)
            ]
        })

    @pytest.mark.asyncio
    async def test_mem0_rank1_is_not_shut_out_under_graphiti_primary(self, service):
        """Boundary test 1: the Mem0 top hit reaches the merged top-5 at index 1.

        FAILS ON MAIN: the (is_primary, -relevance_score) sort put all five
        Graphiti results first and results[:limit] discarded every Mem0 result.
        """
        service.router.route = AsyncMock(return_value=self._route(SourceStore.graphiti))
        self._seed_both_stores(service)

        merged = await service.search('anything', project_id='test', limit=5)

        assert merged[0].id == 'g-1', 'Graphiti rank-1 still leads under a graphiti-primary route'
        assert merged[1].id == 'm-1', (
            'The Mem0 rank-1 result must land at merged index 1 — under RRF it '
            'ties Graphiti rank-1 and loses only the primary-store tiebreak'
        )
        assert 'm-1' in {r.id for r in merged}, 'Mem0 must not be shut out of the top-5'
        assert [r.source_store for r in merged] == [
            SourceStore.graphiti, SourceStore.mem0, SourceStore.graphiti,
            SourceStore.mem0, SourceStore.graphiti,
        ], 'Merged order must be a rank interleave'

        needle = next(r for r in merged if r.id == 'm-1')
        assert needle.metadata['store_score'] == pytest.approx(0.79), (
            'The Mem0 cosine must survive verbatim in metadata.store_score'
        )

    @pytest.mark.asyncio
    async def test_graphiti_is_not_shut_out_under_mem0_primary(self, service):
        """Boundary test 2: the interleave is symmetric — no reverse shut-out."""
        service.router.route = AsyncMock(return_value=self._route(SourceStore.mem0))
        self._seed_both_stores(service)

        merged = await service.search('anything', project_id='test', limit=5)

        graphiti_hits = [r for r in merged if r.source_store == SourceStore.graphiti]
        assert graphiti_hits, 'Graphiti must not be shut out under a mem0-primary route'
        assert [r.source_store for r in merged] == [
            SourceStore.mem0, SourceStore.graphiti, SourceStore.mem0,
            SourceStore.graphiti, SourceStore.mem0,
        ], 'The interleave must flip with the primary store'
        assert merged[0].id == 'm-1'
        assert merged[1].id == 'g-1'

    @pytest.mark.asyncio
    async def test_primary_store_is_a_tiebreak_not_precedence(self, service):
        """A higher-ranked secondary result beats a lower-ranked primary one."""
        service.router.route = AsyncMock(return_value=self._route(SourceStore.graphiti))
        self._seed_both_stores(service)

        merged = await service.search('anything', project_id='test', limit=10)

        order = [r.id for r in merged]
        assert order.index('m-1') < order.index('g-2'), (
            'Mem0 rank-1 (1/61) must outrank Graphiti rank-2 (1/62) even though '
            'graphiti is the primary store — primary is a tiebreak, not precedence'
        )
        # ...and the tie it does win is only against the SAME rank.
        assert order.index('g-1') < order.index('m-1')

    @pytest.mark.asyncio
    async def test_relevance_score_is_the_fused_ordinal(self, service):
        """Every merged result scores 1/(RRF_K + its own store_rank)."""
        from fused_memory.services.memory_service import RRF_K

        service.router.route = AsyncMock(return_value=self._route(SourceStore.graphiti))
        self._seed_both_stores(service)

        merged = await service.search('anything', project_id='test', limit=10)

        assert len(merged) == 10
        for r in merged:
            assert r.relevance_score == pytest.approx(
                1.0 / (RRF_K + r.metadata['store_rank'])
            ), f'{r.id}: relevance_score must be the fused ordinal'
            # No raw cosine leaks into the fused value.
            assert r.relevance_score != pytest.approx(0.79)
            assert r.relevance_score < 0.02, (
                'A fused RRF value is ordinal and lives in the 1/61..1/70 band'
            )
        # The seeded cosine is reachable, but only as per-store truth.
        assert next(r for r in merged if r.id == 'm-1').metadata['store_score'] == pytest.approx(0.79)
        # Graphiti has no cosine to report.
        for r in merged:
            if r.source_store == SourceStore.graphiti:
                assert r.metadata['store_score'] is None

    @pytest.mark.asyncio
    async def test_unequal_store_depths_fill_every_slot(self, service):
        """A shallow store simply stops contributing; no crash, no gap."""
        service.router.route = AsyncMock(return_value=self._route(SourceStore.graphiti))
        self._seed_both_stores(service, graphiti_edges=1, mem0_results=5)

        merged = await service.search('anything', project_id='test', limit=5)

        assert [r.id for r in merged] == ['g-1', 'm-1', 'm-2', 'm-3', 'm-4'], (
            'Once Graphiti is exhausted, Mem0 fills the remaining slots in rank order'
        )

    @pytest.mark.asyncio
    async def test_category_filter_and_inference_still_apply(self, service):
        """Regression guard: the category block (which runs AFTER the sort) is untouched."""
        service.router.route = AsyncMock(return_value=self._route(SourceStore.graphiti))
        self._seed_both_stores(service, graphiti_edges=2, mem0_results=2)

        merged = await service.search(
            'anything', project_id='test', limit=10,
            categories=['decisions_and_rationale'],
        )

        # Mem0 results carry observations_and_summaries and are filtered out;
        # the category=None Graphiti results survive and are assigned the
        # unambiguously inferred category.
        assert [r.id for r in merged] == ['g-1', 'g-2']
        for r in merged:
            assert r.category == MemoryCategory.decisions_and_rationale, (
                'An unambiguous Graphiti category must still be inferred'
            )

    @pytest.mark.asyncio
    async def test_degraded_and_failed_stores_still_reported(self, service):
        """Regression guard: per-store error absorption is unchanged by the new sort."""
        service.router.route = AsyncMock(return_value=self._route(SourceStore.graphiti))
        self._seed_both_stores(service)
        service.graphiti.search = AsyncMock(side_effect=RuntimeError('falkor down'))

        merged = await service.search('anything', project_id='test', limit=5)

        assert merged.degraded is True
        assert merged.failed_stores == ['graphiti']
        assert [r.id for r in merged] == ['m-1', 'm-2', 'm-3', 'm-4', 'm-5'], (
            "A single responding store returns its results in that store's own rank order"
        )


class TestGetStatusScoping:
    """get_status forwards project_id as group_id to durable_queue.get_stats."""

    @pytest.mark.asyncio
    async def test_get_status_with_project_id_passes_group_id_to_queue(self, service):
        """get_status(project_id='dark_factory') passes group_id='dark_factory'."""
        service.graphiti.list_graphs = AsyncMock(return_value=[])
        service.mem0.list_projects = AsyncMock(return_value=[])

        await service.get_status(project_id='dark_factory')

        service.durable_queue.get_stats.assert_any_await(group_id='dark_factory')

    @pytest.mark.asyncio
    async def test_get_status_without_project_id_passes_no_group_filter(self, service):
        """get_status() with no project_id passes group_id=None (unscoped)."""
        service.graphiti.list_graphs = AsyncMock(return_value=[])
        service.mem0.list_projects = AsyncMock(return_value=[])

        await service.get_status()

        service.durable_queue.get_stats.assert_called_once()
        call_kwargs = service.durable_queue.get_stats.call_args.kwargs
        assert call_kwargs.get('group_id') is None, (
            f'Expected group_id=None, got call_kwargs={call_kwargs}'
        )

    @pytest.mark.asyncio
    async def test_get_status_returns_queue_section_unchanged_shape(self, service):
        """The queue section returned by get_status equals get_stats mock output."""
        service.graphiti.list_graphs = AsyncMock(return_value=[])
        service.mem0.list_projects = AsyncMock(return_value=[])

        fixed_stats = {'counts': {'pending': 2, 'dead': 1}, 'oldest_pending_age_seconds': 5.0}
        service.durable_queue.get_stats = AsyncMock(return_value=fixed_stats)

        result = await service.get_status(project_id='proj1')

        assert 'queue' in result, f'Expected "queue" key in result; got {list(result)}'
        assert result['queue'] == fixed_stats, (
            f'queue section should equal get_stats output; got {result["queue"]}'
        )


class TestGetStatusPlanRoute:
    """get_status's plan_route reports the in-memory latch even when the queue cannot be counted."""

    @pytest.mark.asyncio
    async def test_a_queue_that_cannot_be_counted_costs_only_the_parked_count(self, service):
        service.graphiti.list_graphs = AsyncMock(return_value=[])
        service.mem0.list_projects = AsyncMock(return_value=[])
        service.durable_queue.get_stats = AsyncMock(side_effect=RuntimeError('queue db is locked'))
        capped_since = datetime(2026, 11, 24, 12, tzinfo=UTC)
        service.plan_route.state = MagicMock(return_value=PlanRouteSnapshot(
            state=PlanRouteStateName.CAPPED, proxy_host='127.0.0.1:8317',
            capped_since=capped_since, resets_at=capped_since + timedelta(days=3),
        ))

        result = await service.get_status()

        assert result['queue'] == {'error': 'queue db is locked'}
        plan_route = result['plan_route']
        assert plan_route['state'] == 'capped'
        assert plan_route['capped_since'] == capped_since.isoformat()
        assert plan_route['resets_at'] == (capped_since + timedelta(days=3)).isoformat()
        assert plan_route['parked_items'] is None


class TestGetStatusSurfacesFalkorServerSettings:
    """`get_status()['graphiti']['server_settings']` carries the live FalkorDB settings (task 6848)."""

    @pytest.mark.asyncio
    async def test_a_reset_timeout_is_visible_in_get_status(self, service):
        service.graphiti.list_graphs = AsyncMock(return_value=[])
        service.mem0.list_projects = AsyncMock(return_value=[])
        reset = FalkorServerSettings(
            expected_graph_timeout_ms=30000, graph_timeout_ms=1000, appendonly='no',
        )
        service.graphiti.read_server_settings = AsyncMock(return_value=reset)

        result = await service.get_status()

        assert result['graphiti']['server_settings'] == reset.to_status()
        assert result['graphiti']['server_settings']['ok'] is False

    @pytest.mark.asyncio
    async def test_server_settings_are_reported_even_when_graph_listing_fails(self, service):
        service.graphiti.list_graphs = AsyncMock(side_effect=ConnectionError('down'))
        service.mem0.list_projects = AsyncMock(return_value=[])

        result = await service.get_status()

        assert result['graphiti']['connected'] is False
        assert result['graphiti']['server_settings'] == _MATCHING_SERVER_SETTINGS.to_status()

class TestGetStatusSurfacesDeadByOperation:
    """`get_status()['queue']` must carry the per-operation dead breakdown.

    This is the health-probe half of the dead-letter signal: the escalation
    pushes, this confirms. `get_status` assigns `get_stats(group_id=project_id)`
    straight through, so a REAL queue is used here rather than the fixture's
    mocked `get_stats` — mocking the return value would assert only that a dict
    survives the assignment, which was already true before this key existed.
    """

    @pytest.mark.asyncio
    async def test_queue_section_carries_dead_by_operation(self, service, tmp_path):
        """A dead `add_episode` shows up attributed, scoped to the project."""
        from _fm_polling import poll_until

        from fused_memory.services.durable_queue import DurableWriteQueue

        async def always_fail(value):
            raise RuntimeError('forced fail')

        queue = DurableWriteQueue(
            data_dir=tmp_path / 'queue',
            execute_write=always_fail,
            workers_per_group=1,
            semaphore_limit=5,
            max_attempts=1,
            retry_base_seconds=0.01,
            write_timeout_seconds=2.0,
        )
        await queue.initialize()
        await queue.start()
        service.durable_queue = queue
        service.graphiti.list_graphs = AsyncMock(return_value=[])
        service.mem0.list_projects = AsyncMock(return_value=[])

        try:
            await queue.enqueue(
                episode_write(
                    envelope=envelope(project_id='proj1', group_id='proj1'),
                    content='ep',
                    name='ep',
                )
            )

            async def _has_a_dead_row():
                stats = await queue.get_stats(group_id='proj1')
                return stats['counts'].get('dead', 0) >= 1

            await poll_until(_has_a_dead_row, timeout=5.0, interval=0.05)

            result = await service.get_status(project_id='proj1')

            assert result['queue']['dead_by_operation'] == {'add_episode': 1}, (
                'get_status must pass the per-operation breakdown through; got '
                f'{result["queue"].get("dead_by_operation")!r}'
            )
        finally:
            await queue.close()


# ---------------------------------------------------------------------------
# Step 9: TRACK B.2 restore hook RED tests
# ---------------------------------------------------------------------------

class TestRestoreSupersededDependencyEdges:
    """_restore_superseded_dependency_edges must clear false dependency invalidations."""

    def _make_mock_edge(self, *, uuid, fact, invalid_at=None):
        edge = MagicMock()
        edge.uuid = uuid
        edge.fact = fact
        edge.invalid_at = invalid_at
        return edge

    @pytest.mark.asyncio
    async def test_restores_only_invalidated_dependency_edges(self, service):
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

        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'a', 'fact': 'Task 562 depends on Task 557', 'refreshed_nodes': []}
        )

        count = await service._restore_superseded_dependency_edges(result, group_id='proj')
        assert count == 1, f'Expected 1 restored edge, got {count}'
        service.graphiti.update_edge.assert_called_once_with(
            'a', group_id='proj', clear_invalid_at=True
        )

    @pytest.mark.asyncio
    async def test_returns_zero_for_none_result(self, service):
        """Returns 0 and makes no calls when result is None."""
        service.graphiti.update_edge = AsyncMock()
        count = await service._restore_superseded_dependency_edges(None, group_id='proj')
        assert count == 0
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_zero_for_empty_edges(self, service):
        """Returns 0 and makes no calls when result.edges is empty."""
        result = MagicMock()
        result.edges = []
        service.graphiti.update_edge = AsyncMock()
        count = await service._restore_superseded_dependency_edges(result, group_id='proj')
        assert count == 0
        service.graphiti.update_edge.assert_not_called()


# ---------------------------------------------------------------------------
# Task 2111 step-1: _restore_falsely_superseded_sibling_edges RED tests
# ---------------------------------------------------------------------------

class TestRestoreFalselySupersededSiblingEdges:
    """_restore_falsely_superseded_sibling_edges must clear invalid_at for any
    invalidated edge whose (source, target) node-pair is NOT restated by a
    surviving valid edge in the same add_episode result — and must leave
    same-node-pair invalidations (possible legitimate contradictions) alone.
    """

    @pytest.mark.asyncio
    async def test_restores_invalidated_edges_on_different_node_pairs(self, service):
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

        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'x', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = await service._restore_falsely_superseded_sibling_edges(result, group_id='proj')

        assert count == 2, f'Expected both siblings restored, got {count}'
        restored_uuids = {c.args[0] for c in service.graphiti.update_edge.await_args_list}
        assert restored_uuids == {'sib1', 'sib2'}
        for c in service.graphiti.update_edge.await_args_list:
            assert c.kwargs == {'group_id': 'proj', 'clear_invalid_at': True}

    @pytest.mark.asyncio
    async def test_does_not_restore_same_node_pair_invalidation(self, service):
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

        service.graphiti.update_edge = AsyncMock()

        count = await service._restore_falsely_superseded_sibling_edges(result, group_id='proj')

        assert count == 0
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_valid_edges_never_passed_to_update_edge(self, service):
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

        service.graphiti.update_edge = AsyncMock()

        count = await service._restore_falsely_superseded_sibling_edges(result, group_id='proj')

        assert count == 0
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_zero_for_none_result(self, service):
        """Returns 0 and makes no calls when result is None."""
        service.graphiti.update_edge = AsyncMock()
        count = await service._restore_falsely_superseded_sibling_edges(None, group_id='proj')
        assert count == 0
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_zero_for_empty_edges(self, service):
        """Returns 0 and makes no calls when result.edges is empty."""
        result = MagicMock()
        result.edges = []
        service.graphiti.update_edge = AsyncMock()
        count = await service._restore_falsely_superseded_sibling_edges(result, group_id='proj')
        assert count == 0
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_honors_entity_edges_fallback_when_edges_empty(self, service):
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

        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'sib1', 'fact': 'sibling', 'refreshed_nodes': []}
        )

        count = await service._restore_falsely_superseded_sibling_edges(result, group_id='proj')

        assert count == 1
        service.graphiti.update_edge.assert_called_once_with(
            'sib1', group_id='proj', clear_invalid_at=True
        )

    @pytest.mark.asyncio
    async def test_does_not_restore_dependency_fact_edges(self, service):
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

        service.graphiti.update_edge = AsyncMock()

        count = await service._restore_falsely_superseded_sibling_edges(result, group_id='proj')

        assert count == 0
        service.graphiti.update_edge.assert_not_called()


# ---------------------------------------------------------------------------
# Task 2319 step-3: _invalidate_stale_superseded_ttl_edges hook RED tests
# ---------------------------------------------------------------------------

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
    async def test_invalidates_stale_ttl_edge_after_fresh_write(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-10800', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 1
        queried_uuids = {
            c.args[0] for c in service.graphiti.get_valid_edges_for_node.await_args_list
        }
        assert 'Task2265' in queried_uuids, (
            f'expected the touched node to be queried, got {queried_uuids!r}'
        )
        service.graphiti.update_edge.assert_awaited_once_with(
            'stale-10800', group_id='proj', invalid_at=ts,
        )
        invalidated_uuids = {c.args[0] for c in service.graphiti.update_edge.await_args_list}
        assert 'fresh-86400' not in invalidated_uuids

    @pytest.mark.asyncio
    async def test_invalidates_multiple_stale_ttl_edges(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'x', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 2
        invalidated_uuids = {c.args[0] for c in service.graphiti.update_edge.await_args_list}
        assert invalidated_uuids == {'stale-A', 'stale-B'}

    @pytest.mark.asyncio
    async def test_leaves_non_ttl_override_edge_untouched(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock()

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 0
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_fresh_ttl_edge_is_scoped_noop(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock()
        service.graphiti.update_edge = AsyncMock()

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 0
        service.graphiti.get_valid_edges_for_node.assert_not_called()
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_zero_for_none_result(self, service):
        """Returns 0 and makes no calls when result is None."""
        service.graphiti.get_valid_edges_for_node = AsyncMock()
        service.graphiti.update_edge = AsyncMock()

        count = await service._invalidate_stale_superseded_ttl_edges(None, group_id='proj')

        assert count == 0
        service.graphiti.get_valid_edges_for_node.assert_not_called()
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_zero_for_empty_edges(self, service):
        """Returns 0 and makes no calls when result.edges is empty."""
        result = MagicMock()
        result.edges = []

        service.graphiti.get_valid_edges_for_node = AsyncMock()
        service.graphiti.update_edge = AsyncMock()

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 0
        service.graphiti.get_valid_edges_for_node.assert_not_called()
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_honors_entity_edges_fallback_when_edges_empty(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-10800', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 1
        service.graphiti.update_edge.assert_awaited_once_with(
            'stale-10800', group_id='proj', invalid_at=ts,
        )

    @pytest.mark.asyncio
    async def test_idempotent_when_only_fresh_edge_survives(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock()

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 0
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_only_subject_source_node_is_queried_never_target(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-10800', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        # Only the subject/source node was queried — the target 'TTL' node was
        # NOT (undirected query on it would leak across subjects).
        queried_uuids = {
            c.args[0] for c in service.graphiti.get_valid_edges_for_node.await_args_list
        }
        assert queried_uuids == {'Task2265'}, (
            f'expected only the subject node to be queried, got {queried_uuids!r}'
        )
        assert count == 1
        service.graphiti.update_edge.assert_awaited_once_with(
            'stale-10800', group_id='proj', invalid_at=ts,
        )

    @pytest.mark.asyncio
    async def test_does_not_invalidate_other_subject_ttl_edge(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-10800', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        invalidated_uuids = {c.args[0] for c in service.graphiti.update_edge.await_args_list}
        # The other subject's valid edge is NEVER invalidated (no cross-entity leak).
        assert 'other-task-ttl' not in invalidated_uuids, (
            'cross-entity over-invalidation: a different subject has had its '
            f'valid TTL edge invalidated; invalidated={invalidated_uuids!r}'
        )
        # The genuine same-subject stale edge IS still invalidated.
        assert invalidated_uuids == {'stale-10800'}
        assert count == 1

    @pytest.mark.asyncio
    async def test_dedups_edge_reachable_from_two_subject_nodes(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-shared', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert service.graphiti.get_valid_edges_for_node.await_count == 2
        assert count == 1
        service.graphiti.update_edge.assert_awaited_once_with(
            'stale-shared', group_id='proj', invalid_at=ts,
        )

    @pytest.mark.asyncio
    async def test_per_subject_supersession_stamp(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'x', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 2
        stamps_by_uuid = {
            c.args[0]: c.kwargs['invalid_at']
            for c in service.graphiti.update_edge.await_args_list
        }
        assert stamps_by_uuid == {'stale-a': t1, 'stale-b': t2}, (
            "each subject's stale edge must be stamped with THAT subject's "
            f'own valid_at, not a global max across subjects; got {stamps_by_uuid!r}'
        )

    @pytest.mark.asyncio
    async def test_best_effort_continues_after_update_edge_failure(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock(
            side_effect=[
                Exception('boom'),
                {'uuid': 'stale-B', 'fact': 'y', 'refreshed_nodes': []},
            ]
        )

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 1
        assert service.graphiti.update_edge.await_count == 2

    # -- Task 2351: reserve_now-shaped priority-override facts ------------

    @pytest.mark.asyncio
    async def test_invalidates_stale_reserve_now_edge_after_fresh_write(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-reserve-true', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 1
        service.graphiti.update_edge.assert_awaited_once_with(
            'stale-reserve-true', group_id='proj', invalid_at=ts,
        )

    @pytest.mark.asyncio
    async def test_does_not_invalidate_other_subject_reserve_now_edge(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'stale-reserve-true', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        invalidated_uuids = {c.args[0] for c in service.graphiti.update_edge.await_args_list}
        assert 'other-task-reserve-now' not in invalidated_uuids, (
            'cross-entity over-invalidation: a different subject has had its '
            f'valid reserve_now edge invalidated; invalidated={invalidated_uuids!r}'
        )
        assert invalidated_uuids == {'stale-reserve-true'}
        assert count == 1

    @pytest.mark.asyncio
    async def test_leaves_non_reserve_now_override_edge_untouched(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock()

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 0
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_fresh_reserve_now_does_not_invalidate_valid_ttl_edge(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock()

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 0, (
            'cross-predicate over-invalidation: a fresh reserve_now write '
            'invalidated a still-valid TTL override edge on the same subject'
        )
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_fresh_ttl_does_not_invalidate_valid_reserve_now_edge(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock()

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        assert count == 0, (
            'cross-predicate over-invalidation: a fresh TTL write invalidated '
            'a still-valid reserve_now override edge on the same subject'
        )
        service.graphiti.update_edge.assert_not_called()

    @pytest.mark.asyncio
    async def test_fresh_ttl_and_reserve_now_each_supersede_own_predicate(self, service):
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

        service.graphiti.get_valid_edges_for_node = AsyncMock(side_effect=_valid_edges)
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'x', 'fact': 'y', 'refreshed_nodes': []}
        )

        count = await service._invalidate_stale_superseded_ttl_edges(result, group_id='proj')

        invalidated_uuids = {c.args[0] for c in service.graphiti.update_edge.await_args_list}
        assert invalidated_uuids == {'stale-ttl-edge', 'stale-reserve-true'}
        assert count == 2


# ---------------------------------------------------------------------------
# Step 7: TRACK B.2 _is_dependency_fact helper RED tests
# ---------------------------------------------------------------------------

class TestIsDependencyFact:
    """Module-level _is_dependency_fact helper matches 'depends on' regardless of case/spacing."""

    def test_canonical_dependency_fact(self):
        from fused_memory.services.memory_service import _is_dependency_fact
        assert _is_dependency_fact('Task 562 depends on Task 557') is True

    def test_depends_on_case_insensitive(self):
        from fused_memory.services.memory_service import _is_dependency_fact
        assert _is_dependency_fact('X  Depends On  Y') is True

    def test_lowercase_depends_on(self):
        from fused_memory.services.memory_service import _is_dependency_fact
        assert _is_dependency_fact('module a depends on module b') is True

    def test_non_dependency_status_fact(self):
        from fused_memory.services.memory_service import _is_dependency_fact
        assert _is_dependency_fact('Task 562 reached status done') is False

    def test_non_dependency_owns_fact(self):
        from fused_memory.services.memory_service import _is_dependency_fact
        assert _is_dependency_fact('Task 562 owns module X') is False

    def test_empty_string(self):
        from fused_memory.services.memory_service import _is_dependency_fact
        assert _is_dependency_fact('') is False

    def test_none_value(self):
        from fused_memory.services.memory_service import _is_dependency_fact
        assert _is_dependency_fact(None) is False  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Task 2319 step-1: _is_priority_override_ttl_fact helper RED tests
# ---------------------------------------------------------------------------

class TestIsPriorityOverrideTtlFact:
    """Module-level _is_priority_override_ttl_fact helper: True only when a
    fact expresses BOTH a priority-override phrase AND a TTL token — mirrors
    _is_dependency_fact's shape (compiled regex + falsy-guarded bool helper).
    Requiring both tokens keeps distinct override sub-attributes (e.g.
    boost_tier, pinned) from being wrongly collapsed into the same
    single-valued TTL predicate.
    """

    def test_canonical_priority_override_ttl_fact(self):
        from fused_memory.services.memory_service import _is_priority_override_ttl_fact
        assert _is_priority_override_ttl_fact(
            'Task 2265 has priority override TTL of 10800 seconds'
        ) is True

    def test_hyphenated_priority_override_ttl_fact(self):
        from fused_memory.services.memory_service import _is_priority_override_ttl_fact
        assert _is_priority_override_ttl_fact(
            "Task 2265's priority-override TTL was updated to 86400 seconds"
        ) is True

    def test_multi_space_separator_priority_override_ttl_fact(self):
        """LLM-generated free text may insert extra whitespace (e.g. a
        double space) between 'priority' and 'override' — the separator
        must not require exactly one hyphen or one ASCII space, else the
        stale edge would silently survive undetected."""
        from fused_memory.services.memory_service import _is_priority_override_ttl_fact
        assert _is_priority_override_ttl_fact(
            'Task 2265 has priority  override TTL of 10800 seconds'
        ) is True

    def test_case_insensitive(self):
        from fused_memory.services.memory_service import _is_priority_override_ttl_fact
        assert _is_priority_override_ttl_fact(
            'TASK 2265 PRIORITY OVERRIDE ttl OF 10800 SECONDS'
        ) is True

    def test_priority_override_without_ttl_is_false(self):
        """A boost_tier/pinned override sub-attribute (no TTL token) is a
        distinct, legitimately-coexisting predicate — must not collapse."""
        from fused_memory.services.memory_service import _is_priority_override_ttl_fact
        assert _is_priority_override_ttl_fact(
            'Task 2265 priority override boost_tier set to high'
        ) is False

    def test_bare_ttl_without_priority_override_is_false(self):
        from fused_memory.services.memory_service import _is_priority_override_ttl_fact
        assert _is_priority_override_ttl_fact('idempotency TTL is 600 seconds') is False

    def test_dependency_fact_is_false(self):
        from fused_memory.services.memory_service import _is_priority_override_ttl_fact
        assert _is_priority_override_ttl_fact('Task 562 depends on Task 557') is False

    def test_unrelated_fact_is_false(self):
        from fused_memory.services.memory_service import _is_priority_override_ttl_fact
        assert _is_priority_override_ttl_fact('Task 562 reached status done') is False

    def test_empty_string(self):
        from fused_memory.services.memory_service import _is_priority_override_ttl_fact
        assert _is_priority_override_ttl_fact('') is False

    def test_none_value(self):
        from fused_memory.services.memory_service import _is_priority_override_ttl_fact
        assert _is_priority_override_ttl_fact(None) is False  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Task 2351: _is_priority_override_reserve_now_fact helper tests (follow-up
# to task 2319 / esc-2319-8, sibling of TestIsPriorityOverrideTtlFact)
# ---------------------------------------------------------------------------

class TestIsPriorityOverrideReserveNowFact:
    """Module-level _is_priority_override_reserve_now_fact helper: True only
    when a fact expresses BOTH a priority-override phrase AND a reserve_now
    token — mirrors _is_priority_override_ttl_fact's shape/rationale for the
    reserve_now boolean scalar."""

    def test_canonical_priority_override_reserve_now_fact(self):
        from fused_memory.services.memory_service import (
            _is_priority_override_reserve_now_fact,
        )
        assert _is_priority_override_reserve_now_fact(
            'Task 3001 has priority override reserve_now enabled'
        ) is True

    def test_hyphenated_priority_override_reserve_now_fact(self):
        from fused_memory.services.memory_service import (
            _is_priority_override_reserve_now_fact,
        )
        assert _is_priority_override_reserve_now_fact(
            "Task 3001's priority-override reserve-now was set to true"
        ) is True

    def test_spaced_reserve_now_fact(self):
        from fused_memory.services.memory_service import (
            _is_priority_override_reserve_now_fact,
        )
        assert _is_priority_override_reserve_now_fact(
            'Task 3001 priority override reserve now set to false'
        ) is True

    def test_case_insensitive(self):
        from fused_memory.services.memory_service import (
            _is_priority_override_reserve_now_fact,
        )
        assert _is_priority_override_reserve_now_fact(
            'TASK 3001 PRIORITY OVERRIDE RESERVE_NOW SET TO TRUE'
        ) is True

    def test_priority_override_without_reserve_now_is_false(self):
        """A TTL/boost_tier override sub-attribute (no reserve_now token) is
        a distinct, legitimately-coexisting predicate — must not collapse."""
        from fused_memory.services.memory_service import (
            _is_priority_override_reserve_now_fact,
        )
        assert _is_priority_override_reserve_now_fact(
            'Task 3001 priority override boost_tier set to high'
        ) is False

    def test_bare_reserve_now_without_priority_override_is_false(self):
        from fused_memory.services.memory_service import (
            _is_priority_override_reserve_now_fact,
        )
        assert _is_priority_override_reserve_now_fact(
            'reserve_now is set to true'
        ) is False

    def test_dependency_fact_is_false(self):
        from fused_memory.services.memory_service import (
            _is_priority_override_reserve_now_fact,
        )
        assert _is_priority_override_reserve_now_fact('Task 562 depends on Task 557') is False

    def test_unrelated_fact_is_false(self):
        from fused_memory.services.memory_service import (
            _is_priority_override_reserve_now_fact,
        )
        assert _is_priority_override_reserve_now_fact('Task 562 reached status done') is False

    def test_empty_string(self):
        from fused_memory.services.memory_service import (
            _is_priority_override_reserve_now_fact,
        )
        assert _is_priority_override_reserve_now_fact('') is False

    def test_none_value(self):
        from fused_memory.services.memory_service import (
            _is_priority_override_reserve_now_fact,
        )
        assert _is_priority_override_reserve_now_fact(None) is False  # type: ignore[arg-type]


class TestIsPriorityOverrideScalarFact:
    """Module-level _is_priority_override_scalar_fact combinator: True when
    either the TTL or reserve_now sibling matcher matches (task 2351)."""

    def test_ttl_fact_matches(self):
        from fused_memory.services.memory_service import _is_priority_override_scalar_fact
        assert _is_priority_override_scalar_fact(
            'Task 2265 has priority override TTL of 10800 seconds'
        ) is True

    def test_reserve_now_fact_matches(self):
        from fused_memory.services.memory_service import _is_priority_override_scalar_fact
        assert _is_priority_override_scalar_fact(
            'Task 3001 has priority override reserve_now enabled'
        ) is True

    def test_other_override_sub_attribute_is_false(self):
        from fused_memory.services.memory_service import _is_priority_override_scalar_fact
        assert _is_priority_override_scalar_fact(
            'Task 3001 priority override boost_tier set to high'
        ) is False

    def test_unrelated_fact_is_false(self):
        from fused_memory.services.memory_service import _is_priority_override_scalar_fact
        assert _is_priority_override_scalar_fact('Task 562 reached status done') is False

    def test_none_value(self):
        from fused_memory.services.memory_service import _is_priority_override_scalar_fact
        assert _is_priority_override_scalar_fact(None) is False  # type: ignore[arg-type]


class TestReconPoolAutoTag:
    """Module-level _infer_recon_pool helper + _CYCLE_SUMMARY_STAGE_TO_RECON_POOL map.

    recon_pool is the only key the pool-cap trim and prune script filter on
    (reconciliation/summary_pool.py, scripts/prune_recon_cycle_summaries.py).
    _infer_recon_pool derives it server-side from metadata.stage for
    kind == 'cycle_summary' writes only, so tagging no longer depends on LLM
    prompt compliance (task 2077).
    """

    def test_memory_consolidator_stage_maps_to_stage1_pool(self):
        from fused_memory.services.memory_service import _infer_recon_pool
        meta = {'kind': 'cycle_summary', 'stage': 'memory_consolidator'}
        assert _infer_recon_pool(meta) == 'stage1_cycle_summary'

    def test_task_knowledge_sync_stage_maps_to_stage2_pool(self):
        from fused_memory.services.memory_service import _infer_recon_pool
        meta = {'kind': 'cycle_summary', 'stage': 'task_knowledge_sync'}
        assert _infer_recon_pool(meta) == 'stage2_cycle_summary'

    def test_missing_stage_returns_none(self):
        """stage absent -> cannot infer; add_memory must leave any caller recon_pool alone."""
        from fused_memory.services.memory_service import _infer_recon_pool
        meta = {'kind': 'cycle_summary'}
        assert _infer_recon_pool(meta) is None

    def test_unknown_stage_returns_none(self):
        from fused_memory.services.memory_service import _infer_recon_pool
        meta = {'kind': 'cycle_summary', 'stage': 'unknown_stage'}
        assert _infer_recon_pool(meta) is None

    def test_non_cycle_summary_kind_returns_none(self):
        """Only kind == 'cycle_summary' writes are touched; other kinds pass through untouched."""
        from fused_memory.services.memory_service import _infer_recon_pool
        meta = {'kind': 'note', 'stage': 'memory_consolidator'}
        assert _infer_recon_pool(meta) is None

    def test_empty_metadata_returns_none(self):
        from fused_memory.services.memory_service import _infer_recon_pool
        assert _infer_recon_pool({}) is None

    def test_map_matches_canonical_per_stage_constants(self):
        """Sanity check: the per-stage constants and the map's values must be
        the SAME object (identity) as the leaf-module source of truth
        (recon_pool_map.py, task 2140) — i.e. every site aliases those
        objects today rather than defining its own copy.

        Caveat: 'stage1_cycle_summary' / 'stage2_cycle_summary' are
        identifier-like literals that CPython typically interns, so `is`
        can still hold even if a stage re-introduced its own literal
        definition — this assertion alone does not prove duplication is
        impossible. The real duplication guards are the
        `== 'stage1_cycle_summary'` / `== 'stage2_cycle_summary'` pins on
        the stage constants plus TestReconPoolMapImportOrder's fresh-
        subprocess import-order check; this test only pins that today's
        objects are aliased, not redefined."""
        from fused_memory.reconciliation.recon_pool_map import (
            STAGE1_CYCLE_SUMMARY_RECON_POOL,
            STAGE2_CYCLE_SUMMARY_RECON_POOL,
        )
        from fused_memory.reconciliation.stages.memory_consolidator import (
            _STAGE1_CYCLE_SUMMARY_RECON_POOL,
        )
        from fused_memory.reconciliation.stages.task_knowledge_sync import (
            _STAGE2_CYCLE_SUMMARY_RECON_POOL,
        )
        from fused_memory.services.memory_service import (
            _CYCLE_SUMMARY_STAGE_TO_RECON_POOL,
        )
        assert _STAGE1_CYCLE_SUMMARY_RECON_POOL is STAGE1_CYCLE_SUMMARY_RECON_POOL
        assert _STAGE2_CYCLE_SUMMARY_RECON_POOL is STAGE2_CYCLE_SUMMARY_RECON_POOL
        assert (
            _CYCLE_SUMMARY_STAGE_TO_RECON_POOL['memory_consolidator']
            is _STAGE1_CYCLE_SUMMARY_RECON_POOL
        )
        assert (
            _CYCLE_SUMMARY_STAGE_TO_RECON_POOL['task_knowledge_sync']
            is _STAGE2_CYCLE_SUMMARY_RECON_POOL
        )

    def test_map_is_the_shared_recon_pool_map_object(self):
        """_CYCLE_SUMMARY_STAGE_TO_RECON_POOL is imported from, not a copy of,
        the leaf module's canonical dict (task 2140)."""
        from fused_memory.reconciliation.recon_pool_map import (
            CYCLE_SUMMARY_STAGE_TO_RECON_POOL,
        )
        from fused_memory.services.memory_service import (
            _CYCLE_SUMMARY_STAGE_TO_RECON_POOL,
        )
        assert _CYCLE_SUMMARY_STAGE_TO_RECON_POOL is CYCLE_SUMMARY_STAGE_TO_RECON_POOL


class TestMissingCycleSummaryKeys:
    """Module-level _missing_cycle_summary_keys helper (task 2094).

    Returns which required keys among ('stage', 'run_id') are missing/invalid
    on a cycle_summary write, else []. stage is invalid when absent, non-str,
    or not a known key in _CYCLE_SUMMARY_STAGE_TO_RECON_POOL. run_id is
    invalid when absent, non-str, or empty/whitespace-only. Non-cycle_summary
    kinds (and empty metadata) are never flagged.
    """

    def test_known_stage1_and_run_id_present_returns_empty(self):
        from fused_memory.services.memory_service import _missing_cycle_summary_keys
        meta = {'kind': 'cycle_summary', 'stage': 'memory_consolidator', 'run_id': 'r1'}
        assert _missing_cycle_summary_keys(meta) == []

    def test_known_stage2_and_run_id_present_returns_empty(self):
        from fused_memory.services.memory_service import _missing_cycle_summary_keys
        meta = {'kind': 'cycle_summary', 'stage': 'task_knowledge_sync', 'run_id': 'r1'}
        assert _missing_cycle_summary_keys(meta) == []

    def test_valid_stage_missing_run_id_flags_run_id(self):
        meta = {'kind': 'cycle_summary', 'stage': 'memory_consolidator'}
        from fused_memory.services.memory_service import _missing_cycle_summary_keys
        assert _missing_cycle_summary_keys(meta) == ['run_id']

    def test_valid_stage_empty_run_id_flags_run_id(self):
        from fused_memory.services.memory_service import _missing_cycle_summary_keys
        meta = {
            'kind': 'cycle_summary',
            'stage': 'memory_consolidator',
            'run_id': '',
        }
        assert _missing_cycle_summary_keys(meta) == ['run_id']

    def test_valid_stage_whitespace_run_id_flags_run_id(self):
        from fused_memory.services.memory_service import _missing_cycle_summary_keys
        meta = {
            'kind': 'cycle_summary',
            'stage': 'memory_consolidator',
            'run_id': '   ',
        }
        assert _missing_cycle_summary_keys(meta) == ['run_id']

    def test_missing_stage_present_run_id_flags_stage(self):
        from fused_memory.services.memory_service import _missing_cycle_summary_keys
        meta = {'kind': 'cycle_summary', 'run_id': 'r1'}
        assert _missing_cycle_summary_keys(meta) == ['stage']

    def test_unknown_stage_present_run_id_flags_stage(self):
        from fused_memory.services.memory_service import _missing_cycle_summary_keys
        meta = {'kind': 'cycle_summary', 'stage': 'unknown_stage', 'run_id': 'r1'}
        assert _missing_cycle_summary_keys(meta) == ['stage']

    def test_both_missing_returns_stable_order(self):
        """Both absent -> ['stage', 'run_id'], deterministic order."""
        from fused_memory.services.memory_service import _missing_cycle_summary_keys
        meta = {'kind': 'cycle_summary'}
        assert _missing_cycle_summary_keys(meta) == ['stage', 'run_id']

    def test_non_cycle_summary_kind_returns_empty(self):
        from fused_memory.services.memory_service import _missing_cycle_summary_keys
        meta = {'kind': 'note'}
        assert _missing_cycle_summary_keys(meta) == []

    def test_empty_metadata_returns_empty(self):
        from fused_memory.services.memory_service import _missing_cycle_summary_keys
        assert _missing_cycle_summary_keys({}) == []


class TestCycleSummaryRunIdBackfillHelper:
    """Module-level _cycle_summary_run_id_backfill pure helper (task 2109).

    Auto-backfills a missing/invalid cycle_summary run_id from an
    authoritative causation id, server-side, independent of LLM prompt
    compliance — mirrors the _infer_recon_pool precedent (task 2077).

    Two candidate sources are checked, in order:
      1. meta['_causation_id'] — the task's literal wording; also what a
         direct in-process caller would set.
      2. the causation_id parameter — the production MCP-boundary path:
         server/tools.py::_extract_causation pops '_causation_id' out of the
         metadata dict into this parameter before MemoryService.add_memory
         runs, so on the real reconciliation stage-agent path
         meta['_causation_id'] is always absent and the run_id value lives
         only in this parameter.

    RED: the helper does not exist yet (ImportError).
    """

    def test_missing_run_id_backfills_from_meta_causation_id(self):
        from fused_memory.services.memory_service import _cycle_summary_run_id_backfill
        meta = {
            'kind': 'cycle_summary',
            'stage': 'memory_consolidator',
            '_causation_id': 'run-a',
        }
        assert _cycle_summary_run_id_backfill(meta, None) == 'run-a'

    def test_missing_run_id_backfills_from_causation_id_param(self):
        """The production MCP-boundary path: _extract_causation already
        popped _causation_id out of metadata into the causation_id
        parameter, so meta has no '_causation_id' key at all."""
        from fused_memory.services.memory_service import _cycle_summary_run_id_backfill
        meta = {'kind': 'cycle_summary', 'stage': 'memory_consolidator'}
        assert _cycle_summary_run_id_backfill(meta, 'run-b') == 'run-b'

    def test_both_sources_present_prefers_meta_causation_id(self):
        from fused_memory.services.memory_service import _cycle_summary_run_id_backfill
        meta = {
            'kind': 'cycle_summary',
            'stage': 'memory_consolidator',
            '_causation_id': 'run-a',
        }
        assert _cycle_summary_run_id_backfill(meta, 'run-b') == 'run-a'

    def test_run_id_already_valid_returns_none(self):
        """Nothing to repair — must not clobber a valid caller-supplied run_id."""
        from fused_memory.services.memory_service import _cycle_summary_run_id_backfill
        meta = {
            'kind': 'cycle_summary',
            'stage': 'memory_consolidator',
            'run_id': 'r1',
            '_causation_id': 'run-a',
        }
        assert _cycle_summary_run_id_backfill(meta, 'run-b') is None

    def test_empty_or_whitespace_run_id_backfills_stripped_value(self):
        """run_id present but empty/whitespace-only is treated as missing,
        and the backfilled value is stripped."""
        from fused_memory.services.memory_service import _cycle_summary_run_id_backfill
        meta = {
            'kind': 'cycle_summary',
            'stage': 'memory_consolidator',
            'run_id': '   ',
        }
        assert _cycle_summary_run_id_backfill(meta, '  run-c  ') == 'run-c'

    def test_no_source_available_returns_none(self):
        """run_id absent AND no causation source anywhere -> unrepairable, None."""
        from fused_memory.services.memory_service import _cycle_summary_run_id_backfill
        meta = {'kind': 'cycle_summary', 'stage': 'memory_consolidator'}
        assert _cycle_summary_run_id_backfill(meta, None) is None

    def test_non_cycle_summary_kind_returns_none(self):
        """Only kind == 'cycle_summary' writes are ever touched, even when a
        causation source is available."""
        from fused_memory.services.memory_service import _cycle_summary_run_id_backfill
        meta = {'kind': 'note'}
        assert _cycle_summary_run_id_backfill(meta, 'run-b') is None


# ---------------------------------------------------------------------------
# Task 2620 amendment: _normalize_task_id_metadata helper tests (extracted
# shared helper, sibling of _apply_cycle_summary_metadata_tagging above)
# ---------------------------------------------------------------------------

class TestNormalizeTaskIdMetadata:
    """Module-level _normalize_task_id_metadata helper (task 2620 amendment).

    Extracted from add_memory's inline task_id coercion so add_system_record
    (a parallel Mem0-only write path sharing the same exact-match read
    filters) gets identical treatment — see _normalize_task_id_metadata's
    docstring for the full false-negative rationale.
    """

    def test_int_task_id_normalized_to_str(self):
        from fused_memory.services.memory_service import _normalize_task_id_metadata
        meta = {'task_id': 2614}
        _normalize_task_id_metadata(meta)
        assert meta['task_id'] == '2614'

    def test_str_task_id_unaffected(self):
        from fused_memory.services.memory_service import _normalize_task_id_metadata
        meta = {'task_id': '2614'}
        _normalize_task_id_metadata(meta)
        assert meta['task_id'] == '2614'

    def test_missing_task_id_key_unaffected(self):
        from fused_memory.services.memory_service import _normalize_task_id_metadata
        meta = {'other_key': 'value'}
        _normalize_task_id_metadata(meta)
        assert 'task_id' not in meta

    def test_none_task_id_value_unaffected(self):
        """A present-but-None task_id (distinct from a missing key) must not
        be coerced to the string 'None'."""
        from fused_memory.services.memory_service import _normalize_task_id_metadata
        meta = {'task_id': None}
        _normalize_task_id_metadata(meta)
        assert meta['task_id'] is None


class TestReconPoolAutoTagInjection:
    """Integration: add_memory must inject recon_pool into the metadata dict
    handed to mem0.add for cycle_summary writes, server-side, independent of
    whether the caller passed recon_pool (task 2077).

    RED until _infer_recon_pool is wired into add_memory (step-4).
    """

    @pytest.mark.asyncio
    async def test_stage1_recon_pool_injected(self, service):
        await service.add_memory(
            content='Cycle 3 summary: completed steps 1-4',
            category='observations_and_summaries',
            project_id='test',
            metadata={
                'kind': 'cycle_summary',
                'stage': 'memory_consolidator',
                'run_id': 'r1',
            },
        )
        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['recon_pool'] == 'stage1_cycle_summary'

    @pytest.mark.asyncio
    async def test_stage2_recon_pool_injected(self, service):
        await service.add_memory(
            content='Cycle 3 summary: completed steps 1-4',
            category='observations_and_summaries',
            project_id='test',
            metadata={
                'kind': 'cycle_summary',
                'stage': 'task_knowledge_sync',
                'run_id': 'r1',
            },
        )
        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['recon_pool'] == 'stage2_cycle_summary'

    @pytest.mark.asyncio
    async def test_non_cycle_summary_kind_not_tagged(self, service):
        """metadata.kind != 'cycle_summary' -> recon_pool must not appear at all."""
        await service.add_memory(
            content='Always use type hints',
            category='observations_and_summaries',
            project_id='test',
            metadata={'kind': 'note'},
        )
        call_kwargs = service.mem0.add.call_args[1]
        assert 'recon_pool' not in call_kwargs['metadata']

    @pytest.mark.asyncio
    async def test_no_metadata_not_tagged(self, service):
        """No metadata at all -> recon_pool must not appear."""
        await service.add_memory(
            content='Always use type hints',
            category='observations_and_summaries',
            project_id='test',
        )
        call_kwargs = service.mem0.add.call_args[1]
        assert 'recon_pool' not in call_kwargs['metadata']

    @pytest.mark.asyncio
    async def test_authoritative_override_corrects_wrong_caller_value(self, service):
        """A known stage's derived recon_pool wins over a caller-supplied value."""
        await service.add_memory(
            content='Cycle 3 summary: completed steps 1-4',
            category='observations_and_summaries',
            project_id='test',
            metadata={
                'kind': 'cycle_summary',
                'stage': 'memory_consolidator',
                'recon_pool': 'WRONG',
            },
        )
        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['recon_pool'] == 'stage1_cycle_summary'

    @pytest.mark.asyncio
    async def test_unknown_stage_preserves_caller_recon_pool(self, service):
        """Stage unknown -> cannot infer -> caller-supplied recon_pool must survive untouched."""
        await service.add_memory(
            content='Cycle 3 summary: completed steps 1-4',
            category='observations_and_summaries',
            project_id='test',
            metadata={
                'kind': 'cycle_summary',
                'stage': 'unknown',
                'recon_pool': 'caller_val',
            },
        )
        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['recon_pool'] == 'caller_val'


class TestReconPoolAutoTagMissingStageWarning:
    """metadata.stage is itself LLM-supplied (see the reconciliation
    stage1/stage2 prompts), so a missing/unknown stage means recon_pool
    could not be derived server-side either — the same prompt-compliance
    failure task 2077 targets, just shifted from the recon_pool field to the
    stage field. A WARNING makes these writes observable instead of silently
    relying on whatever (if anything) the caller passed for recon_pool
    (amendment review, task 2077).
    """

    @pytest.mark.asyncio
    async def test_missing_stage_logs_warning(self, service, caplog):
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='dark_factory',
                metadata={'kind': 'cycle_summary', 'run_id': 'run-x'},
                causation_id='run-x',
            )

        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warning_records) == 1, (
            f'Expected exactly 1 WARNING for a cycle_summary with missing stage, '
            f'got {len(warning_records)}: {[r.message for r in warning_records]}'
        )
        record = warning_records[0]
        message = record.message.lower()
        assert 'cycle_summary' in message and 'stage' in message, (
            f'Expected the WARNING to name the missing/unknown-stage condition, '
            f'got: {record.message!r}'
        )
        assert record.stage is None
        assert record.caller_recon_pool is None
        assert record.causation_id == 'run-x'
        assert record.project_id == 'dark_factory'

    @pytest.mark.asyncio
    async def test_unknown_stage_logs_warning(self, service, caplog):
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='dark_factory',
                metadata={
                    'kind': 'cycle_summary',
                    'stage': 'unknown_stage',
                    'recon_pool': 'caller_val',
                    'run_id': 'run-x',
                },
                causation_id='run-x',
            )

        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warning_records) == 1, (
            f'Expected exactly 1 WARNING for a cycle_summary with an unknown stage, '
            f'got {len(warning_records)}: {[r.message for r in warning_records]}'
        )
        record = warning_records[0]
        assert record.stage == 'unknown_stage'
        assert record.caller_recon_pool == 'caller_val'

    @pytest.mark.asyncio
    async def test_known_stage_no_warning(self, service, caplog):
        """Happy path (known stage) must not trigger the missing-stage WARNING."""
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='dark_factory',
                metadata={
                    'kind': 'cycle_summary',
                    'stage': 'memory_consolidator',
                    'run_id': 'run-x',
                },
                causation_id='run-x',
            )
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == [], (
            f'Expected no WARNING when stage is known, got: '
            f'{[r.message for r in warning_records]}'
        )

    @pytest.mark.asyncio
    async def test_non_cycle_summary_kind_no_warning_even_without_stage(self, service, caplog):
        """Only kind == 'cycle_summary' writes are subject to this warning."""
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Always use type hints',
                category='observations_and_summaries',
                project_id='dark_factory',
                metadata={'kind': 'note'},
            )
        # Scoped to the logger this test names, matching its docstring: the
        # claim is about THIS warning (the missing-stage one), not about the
        # write being silent overall. caplog captures propagated records from
        # every logger, so an unscoped assertion here was really asserting
        # global silence — and task 3195's metadata census legitimately emits
        # a memory_metadata.schema_warning for kind='note', which is not in
        # KIND_REGISTRY. Narrowing preserves this test's actual claim exactly.
        warning_records = [
            r for r in caplog.records
            if r.levelno == logging.WARNING
            and r.name == 'fused_memory.services.memory_service'
        ]
        assert warning_records == [], (
            f'Expected no WARNING for a non-cycle_summary kind, got: '
            f'{[r.message for r in warning_records]}'
        )

    @pytest.mark.asyncio
    async def test_no_metadata_no_warning(self, service, caplog):
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Always use type hints',
                category='observations_and_summaries',
                project_id='dark_factory',
            )
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == [], (
            f'Expected no WARNING when no metadata is supplied, got: '
            f'{[r.message for r in warning_records]}'
        )


class TestNonCycleSummaryReconPoolStrip:
    """A Mem0 record carries recon_pool only if kind == 'cycle_summary' (task
    3239): both public write seams strip a caller-supplied recon_pool from any
    other write, loudly, so a stray tag can never join a reconciliation trim
    pool.
    """

    _LOGGER = 'fused_memory.services.memory_service'

    def _scoped_warnings(self, caplog):
        return [
            r for r in caplog.records
            if r.levelno == logging.WARNING and r.name == self._LOGGER
        ]

    async def _add_note_with_pool_tag(
        self, service, recon_pool: object = 'stage1_cycle_summary',
    ):
        await service.add_memory(
            content='An ordinary observation',
            category='observations_and_summaries',
            project_id='dark_factory',
            agent_id='recon-stage-memory_consolidator',
            metadata={'kind': 'note', 'recon_pool': recon_pool},
        )
        return service.mem0.add.call_args[1]['metadata']

    @pytest.mark.asyncio
    async def test_add_memory_strips_pool_recon_pool_from_non_cycle_summary_kind(self, service):
        backend_meta = await self._add_note_with_pool_tag(service)
        assert 'recon_pool' not in backend_meta
        assert backend_meta['kind'] == 'note'

    @pytest.mark.asyncio
    async def test_add_memory_strips_recon_pool_when_kind_absent(self, service):
        await service.add_memory(
            content='Cycle summary whose kind the LLM dropped',
            category='observations_and_summaries',
            project_id='dark_factory',
            agent_id='recon-stage-task_knowledge_sync',
            metadata={
                'stage': 'task_knowledge_sync',
                'recon_pool': 'stage2_cycle_summary',
                'run_id': 'r1',
            },
        )
        backend_meta = service.mem0.add.call_args[1]['metadata']
        assert 'recon_pool' not in backend_meta
        assert backend_meta['stage'] == 'task_knowledge_sync'
        assert backend_meta['run_id'] == 'r1'

    @pytest.mark.asyncio
    async def test_strip_logs_one_structured_warning(self, service, caplog):
        with caplog.at_level(logging.WARNING, logger=self._LOGGER):
            await self._add_note_with_pool_tag(service)

        warning_records = self._scoped_warnings(caplog)
        assert len(warning_records) == 1, (
            f'Expected exactly 1 strip WARNING, got {len(warning_records)}: '
            f'{[r.getMessage() for r in warning_records]}'
        )
        record = warning_records[0]
        assert record.project_id == 'dark_factory'
        assert record.agent_id == 'recon-stage-memory_consolidator'
        assert record.kind == 'note'
        assert record.caller_recon_pool == 'stage1_cycle_summary'
        assert 'recon_pool' in record.getMessage()

    @pytest.mark.asyncio
    async def test_strip_handles_unhashable_recon_pool_value(self, service):
        """Qdrant matches a scalar filter against ANY element of an array
        payload, so a list-valued tag would still join the pool — and it must
        not crash the strip either."""
        backend_meta = await self._add_note_with_pool_tag(
            service, recon_pool=['stage1_cycle_summary'],
        )
        assert 'recon_pool' not in backend_meta

    @pytest.mark.asyncio
    async def test_add_system_record_strips_recon_pool_from_non_cycle_summary(
        self, service, caplog,
    ):
        service.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})

        with caplog.at_level(logging.WARNING, logger=self._LOGGER):
            await service.add_system_record(
                content='system note',
                project_id='dark_factory',
                agent_id='recon-stage-task_knowledge_sync',
                category='observations_and_summaries',
                metadata={'kind': 'note', 'recon_pool': 'stage2_cycle_summary'},
                causation_id='c1',
            )

        assert service.mem0.add_system_record.await_args is not None
        backend_meta = service.mem0.add_system_record.await_args.kwargs['metadata']
        assert 'recon_pool' not in backend_meta
        warning_records = self._scoped_warnings(caplog)
        assert len(warning_records) == 1
        assert warning_records[0].agent_id == 'recon-stage-task_knowledge_sync'

    @pytest.mark.asyncio
    async def test_cycle_summary_write_keeps_recon_pool_without_strip_warning(
        self, service, caplog,
    ):
        """The stage-2 prompt's legitimate caller-supplied tag survives."""
        with caplog.at_level(logging.WARNING, logger=self._LOGGER):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='dark_factory',
                agent_id='recon-stage-memory_consolidator',
                metadata={
                    'kind': 'cycle_summary',
                    'stage': 'memory_consolidator',
                    'run_id': 'r1',
                    'recon_pool': 'stage1_cycle_summary',
                },
            )

        backend_meta = service.mem0.add.call_args[1]['metadata']
        assert backend_meta['recon_pool'] == 'stage1_cycle_summary'
        assert self._scoped_warnings(caplog) == []


class TestCycleSummaryRunIdGuard:
    """add_memory's cycle_summary run_id guard (task 2094), updated for the
    task-2109 auto-backfill.

    Task 2077/1653 only warned when recon_pool could not be inferred (i.e.
    stage missing/unknown) via an `elif` gated on `inferred_recon_pool is
    None`. A write with a VALID stage short-circuits into the `if` branch and
    never reaches a run_id check, so a dropped/empty run_id sailed through
    with zero warnings — invisible to the Path-2 triple-filter
    count_memories_by_metadata({kind, run_id, stage}) pre-check. Task 2094
    decoupled the check so it always ran, but only WARNED about the drop.

    Task 2109 replaces that warn-only behavior with server-side auto-backfill
    (see TestCycleSummaryRunIdBackfillInjection for the full backfill
    contract): a dropped/empty run_id with a usable causation_id ('run-x'
    here) is now REPAIRED rather than merely logged, so the two tests below
    assert the repair and the absence of a warning. The remaining control
    test documents the still-silent happy path (stage and run_id both
    present and valid).
    """

    @pytest.mark.asyncio
    async def test_run_id_dropped_with_valid_stage_is_backfilled(self, service, caplog):
        """Superseded by task 2109: a dropped run_id is now backfilled from
        causation_id rather than merely warned about."""
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='dark_factory',
                metadata={'kind': 'cycle_summary', 'stage': 'memory_consolidator'},
                causation_id='run-x',
            )

        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['run_id'] == 'run-x'
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == [], (
            f'Expected no WARNING once the dropped run_id is backfilled from '
            f'causation_id, got: {[r.message for r in warning_records]}'
        )

    @pytest.mark.asyncio
    async def test_empty_run_id_with_valid_stage_is_backfilled(self, service, caplog):
        """Superseded by task 2109: an empty run_id is now backfilled from
        causation_id rather than merely warned about."""
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='dark_factory',
                metadata={
                    'kind': 'cycle_summary',
                    'stage': 'memory_consolidator',
                    'run_id': '',
                },
                causation_id='run-x',
            )

        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['run_id'] == 'run-x'
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == [], (
            f'Expected no WARNING once the empty run_id is backfilled from '
            f'causation_id, got: {[r.message for r in warning_records]}'
        )

    @pytest.mark.asyncio
    async def test_stage_and_run_id_both_present_no_warning(self, service, caplog):
        """Control: known stage AND present run_id -> silent (happy path)."""
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='dark_factory',
                metadata={
                    'kind': 'cycle_summary',
                    'stage': 'memory_consolidator',
                    'run_id': 'run-x',
                },
                causation_id='run-x',
            )
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == [], (
            f'Expected no WARNING when both stage and run_id are present and valid, '
            f'got: {[r.message for r in warning_records]}'
        )


class TestCycleSummaryRunIdBackfillInjection:
    """Integration: add_memory must auto-backfill metadata.run_id for
    cycle_summary writes from an authoritative causation id, server-side,
    independent of LLM prompt compliance (task 2109 — replaces the
    warn-only guard from task 2094; see TestCycleSummaryRunIdGuard).

    RED until _cycle_summary_run_id_backfill is wired into add_memory
    (step-4).
    """

    @pytest.mark.asyncio
    async def test_backfills_from_meta_causation_id_no_warning(self, service, caplog):
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='test',
                metadata={
                    'kind': 'cycle_summary',
                    'stage': 'memory_consolidator',
                    '_causation_id': 'run-a',
                },
            )
        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['run_id'] == 'run-a'
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == [], (
            f'Expected no WARNING once run_id is backfilled from '
            f"meta['_causation_id'], got: {[r.message for r in warning_records]}"
        )

    @pytest.mark.asyncio
    async def test_backfills_from_causation_id_param_production_path(self, service, caplog):
        """The production MCP path: _extract_causation already popped
        _causation_id out of metadata into the causation_id parameter, so
        meta itself carries no '_causation_id' key."""
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='test',
                metadata={'kind': 'cycle_summary', 'stage': 'memory_consolidator'},
                causation_id='run-b',
            )
        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['run_id'] == 'run-b'
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == [], (
            f'Expected no WARNING once run_id is backfilled from the '
            f'causation_id parameter, got: {[r.message for r in warning_records]}'
        )

    @pytest.mark.asyncio
    async def test_empty_run_id_backfilled_from_causation_id_param(self, service, caplog):
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='test',
                metadata={
                    'kind': 'cycle_summary',
                    'stage': 'memory_consolidator',
                    'run_id': '',
                },
                causation_id='run-c',
            )
        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['run_id'] == 'run-c'
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == [], (
            f'Expected no WARNING once the empty run_id is backfilled, got: '
            f'{[r.message for r in warning_records]}'
        )

    @pytest.mark.asyncio
    async def test_no_causation_source_falls_back_to_warning(self, service, caplog):
        """Unrepairable: no meta['_causation_id'] and no causation_id param ->
        the pre-task-2109 warn-only fallback still fires."""
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='test',
                metadata={'kind': 'cycle_summary', 'stage': 'memory_consolidator'},
            )
        call_kwargs = service.mem0.add.call_args[1]
        run_id = call_kwargs['metadata'].get('run_id')
        assert not (isinstance(run_id, str) and run_id.strip()), (
            f'Expected no valid run_id when no causation source is available, '
            f'got {run_id!r}'
        )
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warning_records) == 1, (
            f'Expected exactly 1 fallback WARNING when run_id is unrepairable, '
            f'got {len(warning_records)}: {[r.message for r in warning_records]}'
        )
        assert 'run_id' in warning_records[0].missing_cycle_summary_keys

    @pytest.mark.asyncio
    async def test_backfill_does_not_suppress_missing_stage_warning(self, service, caplog):
        """run_id is backfillable, but stage is NOT — the fallback WARNING
        must still fire, scoped to ['stage'] only (run_id must no longer be
        flagged once repaired)."""
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='test',
                metadata={'kind': 'cycle_summary', '_causation_id': 'run-z'},
            )
        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['run_id'] == 'run-z'
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warning_records) == 1, (
            f'Expected exactly 1 WARNING (stage still missing/unrepairable), '
            f'got {len(warning_records)}: {[r.message for r in warning_records]}'
        )
        assert warning_records[0].missing_cycle_summary_keys == ['stage']


class TestCycleSummaryRunIdBackfillToolsBoundary:
    """Boundary-level coverage between server/tools.py::_extract_causation's
    UUID-generation fallback and the task-2109 run_id auto-backfill
    (reviewer finding from the task 2109 amendment pass).

    _extract_causation never actually passes a None causation_id through:
    when metadata carries no '_causation_id' (e.g. the reconciliation stage
    agent dropped it under the same kind of prompt-compliance failure this
    task's run_id backfill exists to paper over), it synthesizes a fresh
    str(uuid4()) on the spot (tools.py ~398-399). MemoryService.add_memory
    has no signal to tell that call-scoped synthetic value apart from a
    genuine run-scoped causation id — reconciliation/harness.py generates
    run_id the same way, via str(uuid4()) — so
    `_cycle_summary_run_id_backfill` backfills run_id from it regardless.

    This is a KNOWN, ACCEPTED-FOR-NOW LIMITATION, not intended long-term
    behavior: the write stops warning (looks healthy), but the backfilled
    run_id is a meaningless per-call value that will never match any
    sibling cycle_summary write from the same actual reconciliation run in
    the Path-2 triple-filter count_memories_by_metadata({kind, run_id,
    stage}) pre-check. Closing the gap requires _extract_causation to flag
    whether it synthesized (vs. received) the id and, for a synthesized id,
    skip the run_id backfill in favor of the fallback warning — a change to
    fused_memory/server/tools.py, outside this task's locked module scope
    (fused_memory/services + this test file). Tracked as a follow-up; this
    test pins today's (masking) behavior so a future fix must consciously
    come back and update it rather than silently regress.
    """

    @pytest.mark.asyncio
    async def test_synthesized_causation_id_is_still_backfilled_as_run_id(self, service, caplog):
        """Neither run_id nor metadata['_causation_id'] survive to the MCP
        boundary -> _extract_causation synthesizes a fresh UUID -> today
        that synthetic value is (mis)backfilled into run_id with no
        warning. See class docstring for why this is a tracked gap rather
        than intended behavior."""
        from fused_memory.server.tools import _extract_causation

        causation_id, _source, cleaned_meta = _extract_causation(
            {'kind': 'cycle_summary', 'stage': 'memory_consolidator'},
            'recon-stage-memory_consolidator',
        )
        assert cleaned_meta is not None
        assert '_causation_id' not in cleaned_meta, (
            "_extract_causation is expected to pop '_causation_id' out of "
            'metadata before returning it — this test only exercises the '
            'no-_causation_id-supplied fallback path.'
        )

        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.add_memory(
                content='Cycle 3 summary: completed steps 1-4',
                category='observations_and_summaries',
                project_id='test',
                metadata=cleaned_meta,
                causation_id=causation_id,
            )

        call_kwargs = service.mem0.add.call_args[1]
        assert call_kwargs['metadata']['run_id'] == causation_id, (
            'Documents the known gap: a causation_id synthesized by '
            '_extract_causation (no real relationship to any reconciliation '
            'run) is currently backfilled into run_id verbatim.'
        )
        warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warning_records == [], (
            'The write looks healthy (no warning) despite run_id being a '
            f'meaningless synthetic id, got: {[r.message for r in warning_records]}'
        )


# ---------------------------------------------------------------------------
# Step 3: TRACK B.1 service clear_invalid_at RED tests
# ---------------------------------------------------------------------------

class TestUpdateEdgeClearInvalidAt:
    """Service update_edge must forward clear_invalid_at through to the backend."""

    @pytest.mark.asyncio
    async def test_clear_invalid_at_forwards_to_backend(self, service):
        """service.update_edge(clear_invalid_at=True) calls backend with clear_invalid_at=True."""
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'unchanged', 'refreshed_nodes': []}
        )
        await service.update_edge(edge_uuid='e-1', project_id='proj', clear_invalid_at=True)
        service.graphiti.update_edge.assert_called_once_with(
            'e-1', None, group_id='proj', invalid_at=None, clear_invalid_at=True,
        )

    @pytest.mark.asyncio
    async def test_clear_invalid_at_result_is_verified_true(self, service):
        """Clear-only update is verified=True when the invalid_at readback confirms the clear.

        Revised (task 1940) from the old 'verified=True without a readback'
        contract: the no-fact branch used to hardcode verified=True even
        though the clear itself was never confirmed to have persisted.
        """
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'unchanged', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_text = AsyncMock(return_value=('edge', 'fact'))
        service.graphiti.get_edge_invalid_at = AsyncMock(return_value=None)
        result = await service.update_edge(
            edge_uuid='e-1', project_id='proj', clear_invalid_at=True
        )
        assert result.get('verified') is True, (
            'clear-only update must be verified=True when invalid_at readback is None'
        )
        service.graphiti.get_edge_invalid_at.assert_awaited_once_with(
            'e-1', group_id='proj'
        )
        service.graphiti.get_edge_text.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_clear_only_verified_false_when_still_invalid(self, service):
        """get_edge_invalid_at returning a non-None value means the clear did not persist."""
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'unchanged', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_invalid_at = AsyncMock(
            return_value='2026-01-01T00:00:00+00:00'
        )
        result = await service.update_edge(
            edge_uuid='e-1', project_id='proj', clear_invalid_at=True
        )
        assert result.get('verified') is False
        assert 'verification_error' in result
        assert result['verification_error']  # non-empty string

    @pytest.mark.asyncio
    async def test_fact_plus_clear_verified_false_when_not_cleared(self, service):
        """fact readback matches but invalid_at readback is non-None → verified False (AND)."""
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'new fact', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_text = AsyncMock(return_value=('Edge', 'new fact'))
        service.graphiti.get_edge_invalid_at = AsyncMock(
            return_value='2026-01-01T00:00:00+00:00'
        )
        result = await service.update_edge(
            edge_uuid='e-1', fact='new fact', project_id='proj', clear_invalid_at=True
        )
        assert result.get('verified') is False, (
            'verified must be the AND of the fact and invalid_at readbacks'
        )
        assert 'invalid_at' in result.get('verification_error', '')

    @pytest.mark.asyncio
    async def test_fact_plus_clear_verified_true_when_both_ok(self, service):
        """fact readback matches AND invalid_at readback is None → verified True."""
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'new fact', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_text = AsyncMock(return_value=('Edge', 'new fact'))
        service.graphiti.get_edge_invalid_at = AsyncMock(return_value=None)
        result = await service.update_edge(
            edge_uuid='e-1', fact='new fact', project_id='proj', clear_invalid_at=True
        )
        assert result.get('verified') is True

    @pytest.mark.asyncio
    async def test_fact_fail_plus_clear_ok_verified_false(self, service):
        """fact readback mismatches even though invalid_at readback clears → verified False (AND).

        Exercises the AND logic from the 'fact fails' side: a successful
        clear must not paper over a failed fact-text verification.
        """
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'new fact', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_text = AsyncMock(return_value=('Edge', 'stale fact'))
        service.graphiti.get_edge_invalid_at = AsyncMock(return_value=None)
        result = await service.update_edge(
            edge_uuid='e-1', fact='new fact', project_id='proj', clear_invalid_at=True
        )
        assert result.get('verified') is False, (
            'verified must stay False when the fact readback fails, even if invalid_at clears'
        )
        assert 'Readback fact mismatch' in result.get('verification_error', '')

    @pytest.mark.asyncio
    async def test_fact_fail_plus_clear_exception_preserves_fact_error(self, service):
        """An exception in the clear_invalid_at readback must not discard a prior fact-mismatch error.

        Regression test: the Guard-2b exception handler used to overwrite
        result['verification_error'] outright, discarding the fact-mismatch
        diagnostic set by the block above it.
        """
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'new fact', 'refreshed_nodes': []}
        )
        service.graphiti.get_edge_text = AsyncMock(return_value=('Edge', 'stale fact'))
        service.graphiti.get_edge_invalid_at = AsyncMock(side_effect=RuntimeError('boom'))
        result = await service.update_edge(
            edge_uuid='e-1', fact='new fact', project_id='proj', clear_invalid_at=True
        )
        assert result.get('verified') is False
        error = result.get('verification_error', '')
        assert 'Readback fact mismatch' in error, (
            'the earlier fact-verification error must be preserved, not overwritten'
        )
        assert 'RuntimeError: boom' in error

    @pytest.mark.asyncio
    async def test_clear_invalid_at_alone_does_not_raise(self, service):
        """Guard must allow clear_invalid_at=True even when fact and invalid_at are None."""
        service.graphiti.update_edge = AsyncMock(
            return_value={'uuid': 'e-1', 'fact': 'f', 'refreshed_nodes': []}
        )
        # Should NOT raise ValueError
        await service.update_edge(edge_uuid='e-1', project_id='proj', clear_invalid_at=True)

    @pytest.mark.asyncio
    async def test_all_none_still_raises(self, service):
        """ValueError must still be raised when all three (fact/invalid_at/clear_invalid_at) are falsy."""
        with pytest.raises(ValueError, match='fact, invalid_at, or clear_invalid_at'):
            await service.update_edge(
                edge_uuid='e-1', project_id='proj',
                fact=None, invalid_at=None, clear_invalid_at=False,
            )

    @pytest.mark.asyncio
    async def test_journal_params_include_clear_invalid_at(self, service):
        """Journal params dict must include clear_invalid_at when True."""
        logged_params = {}

        async def fake_journaled_call(**kwargs):
            logged_params.update(kwargs.get('payload', {}))
            return {'uuid': 'e-1', 'fact': 'f', 'refreshed_nodes': []}

        service._journaled_backend_call = fake_journaled_call
        await service.update_edge(
            edge_uuid='e-1', project_id='proj', clear_invalid_at=True
        )
        assert logged_params.get('clear_invalid_at') is True, (
            f'clear_invalid_at must appear in journal params; got {logged_params}'
        )


# ---------------------------------------------------------------------------
# Step 1 (task-1940): GraphitiBackend.get_edge_invalid_at RED tests
# ---------------------------------------------------------------------------

class TestGraphitiBackendGetEdgeInvalidAt:
    """GraphitiBackend.get_edge_invalid_at(uuid, group_id) reads back the raw invalid_at property.

    Used by MemoryService.update_edge's clear_invalid_at verification (task 1940) to
    confirm an edge was actually restored to active status, independent of the
    fact-text readback used for the ``fact`` verification path.
    """

    @pytest.mark.asyncio
    async def test_returns_none_when_invalid_at_is_null(
        self, mock_config, make_backend, make_graph_mock
    ):
        """A [[None]] row (invalid_at IS NULL) must return None."""
        backend = make_backend(mock_config)
        graph = make_graph_mock([[None]])
        backend._driver._get_graph = MagicMock(return_value=graph)
        result = await backend.get_edge_invalid_at('edge-uuid-1', group_id='test')
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_raw_invalid_at_value(
        self, mock_config, make_backend, make_graph_mock
    ):
        """A row carrying a stored invalid_at must be returned verbatim (no parsing)."""
        backend = make_backend(mock_config)
        ts = '2026-06-01T00:00:00+00:00'
        graph = make_graph_mock([[ts]])
        backend._driver._get_graph = MagicMock(return_value=graph)
        result = await backend.get_edge_invalid_at('edge-uuid-1', group_id='test')
        assert result == ts

    @pytest.mark.asyncio
    async def test_uses_ro_query_not_query(
        self, mock_config, make_backend, make_graph_mock
    ):
        """get_edge_invalid_at is a read — it must use ro_query and never call graph.query."""
        backend = make_backend(mock_config)
        graph = make_graph_mock([[None]])
        backend._driver._get_graph = MagicMock(return_value=graph)
        await backend.get_edge_invalid_at('edge-uuid-1', group_id='test')
        graph.ro_query.assert_awaited_once()
        graph.query.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_passes_uuid_param_and_matches_relates_to(
        self, mock_config, make_backend, make_graph_mock
    ):
        """The Cypher matches RELATES_TO and returns e.invalid_at; uuid is passed as a param."""
        from _fm_helpers import extract_cypher, extract_params

        backend = make_backend(mock_config)
        graph = make_graph_mock([[None]])
        backend._driver._get_graph = MagicMock(return_value=graph)
        await backend.get_edge_invalid_at('specific-edge-uuid', group_id='test')
        cypher = extract_cypher(graph.ro_query.call_args)
        params = extract_params(graph.ro_query.call_args)
        assert 'RELATES_TO' in cypher
        assert 'invalid_at' in cypher
        assert params == {'uuid': 'specific-edge-uuid'}

    @pytest.mark.asyncio
    async def test_raises_edge_not_found_when_missing(
        self, mock_config, make_backend, make_graph_mock
    ):
        """An empty result_set (no matching edge) must raise EdgeNotFoundError."""
        from graphiti_core.errors import EdgeNotFoundError

        backend = make_backend(mock_config)
        graph = make_graph_mock([])
        backend._driver._get_graph = MagicMock(return_value=graph)
        with pytest.raises(EdgeNotFoundError):
            await backend.get_edge_invalid_at('missing-edge-uuid', group_id='test')


class TestScanMemoryContent:
    """MemoryService.scan_memory_content delegates to mem0.scan_payload_text.

    Task 3083, WORK (b): a LITERAL substring scan over Qdrant payload text.
    Neither semantic (`search`) nor metadata equality (`scroll_by_metadata`) —
    the gap that made the tool-call XML leak corpus unsweepable, since a
    leaked fragment carries almost no semantic signal.

    Sentinel literals use the \x3c escape for "<" (plan pre-1).
    """

    _CLOSE_CONTENT = '\x3c/content>'

    @pytest.mark.asyncio
    async def test_delegates_to_scan_payload_text_with_scope(self, mock_config, build_memory_service):
        from fused_memory.models.scope import Scope
        svc = build_memory_service(mock_config, mem0=MagicMock())
        svc.mem0.scan_payload_text = AsyncMock(
            return_value={'matches': [], 'scanned': 3, 'truncated': False}
        )

        await svc.scan_memory_content(
            project_id='dark_factory',
            needles=[self._CLOSE_CONTENT],
            filters={'category': 'procedural_knowledge'},
            exhaustive=True,
            limit=500,
        )

        svc.mem0.scan_payload_text.assert_awaited_once()
        call = svc.mem0.scan_payload_text.call_args
        scope = call.kwargs.get('scope') or call.args[0]
        assert isinstance(scope, Scope)
        assert scope.project_id == 'dark_factory'
        assert call.kwargs['needles'] == [self._CLOSE_CONTENT]
        assert call.kwargs['filters'] == {'category': 'procedural_knowledge'}
        assert call.kwargs['exhaustive'] is True
        assert call.kwargs['limit'] == 500

    @pytest.mark.asyncio
    async def test_returns_the_backend_result_unchanged(self, mock_config, build_memory_service):
        expected = {
            'matches': [{'id': 'a', 'created_at': None, 'matched_fragments': [],
                         'excerpt': 'x', 'metadata': {}}],
            'scanned': 19321,
            'truncated': False,
        }
        svc = build_memory_service(mock_config, mem0=MagicMock())
        svc.mem0.scan_payload_text = AsyncMock(return_value=expected)

        assert await svc.scan_memory_content(project_id='dark_factory') == expected

    @pytest.mark.asyncio
    async def test_does_not_call_semantic_search(self, mock_config, build_memory_service):
        """This is deterministic detection, not similarity ranking. Falling back
        to search would silently drop matches off the bottom of a top-N cut."""
        svc = build_memory_service(mock_config, mem0=MagicMock())
        svc.mem0.scan_payload_text = AsyncMock(
            return_value={'matches': [], 'scanned': 0, 'truncated': False}
        )
        svc.mem0.search = AsyncMock(return_value={'results': []})

        await svc.scan_memory_content(project_id='dark_factory')

        svc.mem0.search.assert_not_called()
        svc.mem0.scroll_by_metadata.assert_not_called()

    @pytest.mark.asyncio
    async def test_does_not_mutate_the_callers_collections(self, mock_config, build_memory_service):
        svc = build_memory_service(mock_config, mem0=MagicMock())
        svc.mem0.scan_payload_text = AsyncMock(
            return_value={'matches': [], 'scanned': 0, 'truncated': False}
        )
        needles = [self._CLOSE_CONTENT]
        filters = {'category': 'procedural_knowledge'}

        await svc.scan_memory_content(
            project_id='dark_factory', needles=needles, filters=filters
        )

        assert needles == [self._CLOSE_CONTENT]
        assert filters == {'category': 'procedural_knowledge'}
        assert svc.mem0.scan_payload_text.call_args.kwargs['needles'] is not needles
        assert svc.mem0.scan_payload_text.call_args.kwargs['filters'] is not filters

    @pytest.mark.asyncio
    async def test_none_needles_and_filters_pass_through_as_none(self, mock_config, build_memory_service):
        """Defaulting belongs to the backend, which reads the shared sentinels —
        the service must not invent a second default list."""
        svc = build_memory_service(mock_config, mem0=MagicMock())
        svc.mem0.scan_payload_text = AsyncMock(
            return_value={'matches': [], 'scanned': 0, 'truncated': False}
        )

        await svc.scan_memory_content(project_id='dark_factory')

        assert svc.mem0.scan_payload_text.call_args.kwargs['needles'] is None
        assert svc.mem0.scan_payload_text.call_args.kwargs['filters'] is None

    @pytest.mark.asyncio
    async def test_timeout_propagates(self, mock_config, build_memory_service):
        svc = build_memory_service(mock_config, mem0=MagicMock())
        svc.mem0.scan_payload_text = AsyncMock(side_effect=TimeoutError('too slow'))

        with pytest.raises(TimeoutError):
            await svc.scan_memory_content(project_id='dark_factory')

    @pytest.mark.asyncio
    async def test_an_int_task_id_filter_is_normalized_to_str(self, mock_config, build_memory_service):
        """Matches the sibling metadata-matching read paths
        (count_memories_by_metadata / get_memories_by_metadata).

        The backend turns each filter entry into a MatchValue equality
        condition and Qdrant's payload filter is TYPE-SENSITIVE, while the
        write paths store task_id normalized to str. Without this,
        `filters={'task_id': 3083}` returns zero matches with no error — a
        silently-wrong empty result, which is the exact failure class this tool
        exists to eliminate.
        """
        svc = build_memory_service(mock_config, mem0=MagicMock())
        svc.mem0.scan_payload_text = AsyncMock(
            return_value={'matches': [], 'scanned': 0, 'truncated': False}
        )
        filters = {'task_id': 3083}

        await svc.scan_memory_content(project_id='dark_factory', filters=filters)

        assert svc.mem0.scan_payload_text.call_args.kwargs['filters'] == {'task_id': '3083'}
        # The normalization happens on the COPY, never the caller's dict.
        assert filters == {'task_id': 3083}


class TestGetMemoriesByMetadata:
    """MemoryService.get_memories_by_metadata delegates to mem0.scroll_by_metadata."""

    @pytest.mark.asyncio
    async def test_returns_scroll_result_unchanged(self, mock_config, build_memory_service):
        """get_memories_by_metadata returns the list from mem0.scroll_by_metadata verbatim."""
        svc = build_memory_service(mock_config, mem0=MagicMock())
        expected = [
            {
                'id': 'a',
                'created_at': '2026-01-01T00:00:00+00:00',
                'metadata': {'recon_pool': 'stage2_cycle_summary'},
            }
        ]
        svc.mem0.scroll_by_metadata = AsyncMock(return_value=expected)

        result = await svc.get_memories_by_metadata(
            project_id='dark_factory',
            filters={'recon_pool': 'stage2_cycle_summary'},
        )

        assert result == expected

    @pytest.mark.asyncio
    async def test_calls_scroll_with_correct_scope_and_filters(self, mock_config, build_memory_service):
        """get_memories_by_metadata builds Scope(project_id=...) and passes filters+limit."""
        mem0 = MagicMock()
        mem0.scroll_by_metadata = AsyncMock(return_value=[])
        svc = build_memory_service(mock_config, mem0=mem0)

        filters = {'recon_pool': 'stage2_cycle_summary'}
        await svc.get_memories_by_metadata(
            project_id='dark_factory',
            filters=filters,
            limit=42,
        )

        mem0.scroll_by_metadata.assert_awaited_once()
        call_args = mem0.scroll_by_metadata.call_args

        # scope must match project_id
        scope = call_args.args[0] if call_args.args else call_args.kwargs.get('scope')
        assert scope.project_id == 'dark_factory'

        # filters forwarded
        passed_filters = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get('filters')
        assert passed_filters == filters

        # limit forwarded
        passed_limit = call_args.args[2] if len(call_args.args) > 2 else call_args.kwargs.get('limit')
        assert passed_limit == 42

    @pytest.mark.asyncio
    async def test_does_not_use_semantic_search(self, mock_config, build_memory_service):
        """get_memories_by_metadata must NOT call mem0.search (semantic search path)."""
        mem0 = MagicMock()
        mem0.search = AsyncMock(return_value={'results': []})
        svc = build_memory_service(mock_config, mem0=mem0)
        mem0.scroll_by_metadata = AsyncMock(return_value=[])

        await svc.get_memories_by_metadata(
            project_id='dark_factory',
            filters={'recon_pool': 'stage2_cycle_summary'},
        )

        mem0.search.assert_not_awaited()

    # -- Amendment (task 2620 review): symmetric read-side task_id coercion --
    # count_memories_by_metadata/get_memories_by_metadata are exact-match
    # filters against Qdrant; the write-side normalization added in
    # add_memory/add_system_record only helps writes made AFTER this fix.
    # Coercing task_id here too closes the gap for historical int-typed
    # values and any writer that bypasses add_memory/add_system_record.

    @pytest.mark.asyncio
    async def test_int_task_id_in_filters_normalized_to_str(self, mock_config, build_memory_service):
        """An int-typed task_id filter is coerced to str before being sent to
        mem0.scroll_by_metadata, symmetric with the add_memory/add_system_record
        write-side normalization (task 2620 amendment)."""
        mem0 = MagicMock()
        mem0.scroll_by_metadata = AsyncMock(return_value=[])
        svc = build_memory_service(mock_config, mem0=mem0)

        await svc.get_memories_by_metadata(
            project_id='dark_factory',
            filters={'task_id': 2614, 'stage2_suppress': True},
        )

        call_args = mem0.scroll_by_metadata.call_args
        passed_filters = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get('filters')
        assert passed_filters['task_id'] == '2614'
        assert isinstance(passed_filters['task_id'], str)

    @pytest.mark.asyncio
    async def test_str_task_id_in_filters_unaffected(self, mock_config, build_memory_service):
        """An already-string task_id filter passes through unchanged."""
        mem0 = MagicMock()
        mem0.scroll_by_metadata = AsyncMock(return_value=[])
        svc = build_memory_service(mock_config, mem0=mem0)

        await svc.get_memories_by_metadata(
            project_id='dark_factory',
            filters={'task_id': '2614'},
        )

        call_args = mem0.scroll_by_metadata.call_args
        passed_filters = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get('filters')
        assert passed_filters['task_id'] == '2614'

    @pytest.mark.asyncio
    async def test_original_filters_dict_not_mutated(self, mock_config, build_memory_service):
        """get_memories_by_metadata must not mutate the caller's filters dict
        in place — the task_id normalization operates on a copy."""
        mem0 = MagicMock()
        mem0.scroll_by_metadata = AsyncMock(return_value=[])
        svc = build_memory_service(mock_config, mem0=mem0)

        filters = {'task_id': 2614}
        await svc.get_memories_by_metadata(project_id='dark_factory', filters=filters)

        assert filters['task_id'] == 2614
        assert isinstance(filters['task_id'], int)


class TestCountMemoriesByMetadata:
    """MemoryService.count_memories_by_metadata delegates to mem0.count_by_metadata.

    Amendment (task 2620 review): count_memories_by_metadata shares
    get_memories_by_metadata's exact-match Qdrant filter semantics, so it
    gets the same symmetric task_id str-coercion and the same pinning tests.
    """

    @pytest.mark.asyncio
    async def test_returns_count_result_unchanged(self, mock_config, build_memory_service):
        """count_memories_by_metadata returns the int from mem0.count_by_metadata verbatim."""
        mem0 = MagicMock()
        mem0.count_by_metadata = AsyncMock(return_value=3)
        svc = build_memory_service(mock_config, mem0=mem0)

        result = await svc.count_memories_by_metadata(
            project_id='dark_factory',
            filters={'recon_pool': 'stage2_cycle_summary'},
        )

        assert result == 3

    @pytest.mark.asyncio
    async def test_calls_count_with_correct_scope_and_filters(self, mock_config, build_memory_service):
        """count_memories_by_metadata builds Scope(project_id=...) and passes filters."""
        mem0 = MagicMock()
        mem0.count_by_metadata = AsyncMock(return_value=0)
        svc = build_memory_service(mock_config, mem0=mem0)

        filters = {'recon_pool': 'stage2_cycle_summary'}
        await svc.count_memories_by_metadata(project_id='dark_factory', filters=filters)

        mem0.count_by_metadata.assert_awaited_once()
        call_args = mem0.count_by_metadata.call_args

        scope = call_args.args[0] if call_args.args else call_args.kwargs.get('scope')
        assert scope.project_id == 'dark_factory'

        passed_filters = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get('filters')
        assert passed_filters == filters

    @pytest.mark.asyncio
    async def test_int_task_id_in_filters_normalized_to_str(self, mock_config, build_memory_service):
        """An int-typed task_id filter is coerced to str before being sent to
        mem0.count_by_metadata, symmetric with the add_memory/add_system_record
        write-side normalization (task 2620 amendment)."""
        mem0 = MagicMock()
        mem0.count_by_metadata = AsyncMock(return_value=0)
        svc = build_memory_service(mock_config, mem0=mem0)

        await svc.count_memories_by_metadata(
            project_id='dark_factory',
            filters={'task_id': 2614, 'stage2_suppress': True},
        )

        call_args = mem0.count_by_metadata.call_args
        passed_filters = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get('filters')
        assert passed_filters['task_id'] == '2614'
        assert isinstance(passed_filters['task_id'], str)

    @pytest.mark.asyncio
    async def test_str_task_id_in_filters_unaffected(self, mock_config, build_memory_service):
        """An already-string task_id filter passes through unchanged."""
        mem0 = MagicMock()
        mem0.count_by_metadata = AsyncMock(return_value=0)
        svc = build_memory_service(mock_config, mem0=mem0)

        await svc.count_memories_by_metadata(
            project_id='dark_factory',
            filters={'task_id': '2614'},
        )

        call_args = mem0.count_by_metadata.call_args
        passed_filters = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get('filters')
        assert passed_filters['task_id'] == '2614'

    @pytest.mark.asyncio
    async def test_original_filters_dict_not_mutated(self, mock_config, build_memory_service):
        """count_memories_by_metadata must not mutate the caller's filters dict
        in place — the task_id normalization operates on a copy."""
        mem0 = MagicMock()
        mem0.count_by_metadata = AsyncMock(return_value=0)
        svc = build_memory_service(mock_config, mem0=mem0)

        filters = {'task_id': 2614}
        await svc.count_memories_by_metadata(project_id='dark_factory', filters=filters)

        assert filters['task_id'] == 2614
        assert isinstance(filters['task_id'], int)


class TestMetadataReadsOnAbsentCollection:
    """Both service-level metadata reads inherit the backend's absent-collection
    degradation through their passthrough, so every caller of either one reads
    a never-provisioned project as empty while a real failure still raises
    (task 4858).

    ``svc.mem0`` stays the REAL ``Mem0Backend``; only its Qdrant client is faked.
    """

    _PROJECT = 'solar_challenge'
    _FILTERS = {'kind': 'project_status_correction'}
    _READS = ['get_memories_by_metadata', 'count_memories_by_metadata']
    _EMPTY_READ_RESULTS = [
        pytest.param('get_memories_by_metadata', [], id='get'),
        pytest.param('count_memories_by_metadata', 0, id='count'),
    ]

    @classmethod
    async def _read_with_qdrant_raising(
        cls, mock_config, build_memory_service, read: str, exc: BaseException,
    ):
        svc = build_memory_service(mock_config)
        client = AsyncMock()
        client.scroll = AsyncMock(side_effect=exc)
        client.count = AsyncMock(side_effect=exc)
        with patch.object(svc.mem0, '_get_async_qdrant', AsyncMock(return_value=client)):
            return await getattr(svc, read)(project_id=cls._PROJECT, filters=cls._FILTERS)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('read', 'empty'), _EMPTY_READ_RESULTS)
    async def test_absent_collection_reads_as_empty(
        self, mock_config, build_memory_service, read, empty,
    ):
        collection = Scope(project_id=self._PROJECT).mem0_collection_name(
            mock_config.mem0.collection_prefix,
        )

        result = await self._read_with_qdrant_raising(
            mock_config, build_memory_service, read, missing_collection_404(collection),
        )

        assert result == empty
        assert type(result) is type(empty)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('read', _READS)
    async def test_backend_failure_still_raises(self, mock_config, build_memory_service, read):
        failure = UnexpectedResponse(500, 'Internal Server Error', b'boom', httpx.Headers())

        with pytest.raises(UnexpectedResponse):
            await self._read_with_qdrant_raising(
                mock_config, build_memory_service, read, failure,
            )


# ---------------------------------------------------------------------------
# Task 1752: get_status uptime fields
# ---------------------------------------------------------------------------

class TestGetStatusUptime:
    """get_status() reports server started_at and uptime_seconds."""

    @pytest.mark.asyncio
    async def test_started_at_present_and_utc(self, service):
        """get_status() returns a top-level 'started_at' UTC ISO-format string."""
        from datetime import timedelta
        service.graphiti.list_graphs = AsyncMock(return_value=[])
        service.mem0.list_projects = AsyncMock(return_value=[])

        result = await service.get_status()

        assert 'started_at' in result, (
            f'Expected "started_at" in result; got keys={list(result)}'
        )
        dt = datetime.fromisoformat(result['started_at'])
        assert dt.utcoffset() == timedelta(0), (
            f'started_at must be UTC; utcoffset={dt.utcoffset()}'
        )
        assert result['started_at'] == service._started_at.isoformat(), (
            f'started_at should match construction-time stamp; '
            f'got {result["started_at"]!r}, expected {service._started_at.isoformat()!r}'
        )

    @pytest.mark.asyncio
    async def test_uptime_seconds_monotonic_int(self, service):
        """get_status() returns 'uptime_seconds' as a non-decreasing int."""
        # Override the monotonic baseline so we control the delta precisely
        service._start_monotonic = 1000.0
        service.graphiti.list_graphs = AsyncMock(return_value=[])
        service.mem0.list_projects = AsyncMock(return_value=[])

        with patch('fused_memory.services.memory_service.time.monotonic',
                   side_effect=[1005.4, 1010.9]):
            result1 = await service.get_status()
            result2 = await service.get_status()

        assert 'uptime_seconds' in result1, (
            f'Expected "uptime_seconds" in result; got keys={list(result1)}'
        )
        assert isinstance(result1['uptime_seconds'], int), (
            f'uptime_seconds must be int; got {type(result1["uptime_seconds"])}'
        )
        assert result1['uptime_seconds'] == 5, (
            f'Expected uptime_seconds=5 (int(1005.4-1000.0)); got {result1["uptime_seconds"]}'
        )
        assert result2['uptime_seconds'] == 10, (
            f'Expected uptime_seconds=10 (int(1010.9-1000.0)); got {result2["uptime_seconds"]}'
        )
        assert result2['uptime_seconds'] >= result1['uptime_seconds'], (
            f'uptime_seconds must be non-decreasing; '
            f'first={result1["uptime_seconds"]}, second={result2["uptime_seconds"]}'
        )


# ---------------------------------------------------------------------------
# step-11 (RED) / step-12 (GREEN): SearchResults in-band degrade marker
# step-13 (RED) / step-14 (GREEN): journal logs success=False when degraded
# ---------------------------------------------------------------------------


class TestSearchResultsDegradeMarker:
    """search() must return a SearchResults list-subclass carrying .degraded/.failed_stores.

    When a selected store raises, results are still returned (best-effort) but
    .degraded is True and the failing store name appears in .failed_stores.

    RED until step-12 defines SearchResults and wires it into search().
    """

    @pytest.mark.asyncio
    async def test_store_raise_sets_degraded_true(self, service):
        """When mem0.search raises, results.degraded is True and 'mem0' in results.failed_stores."""
        service.mem0.search = AsyncMock(side_effect=RuntimeError('mem0 boom'))

        results = await service.search(
            query='x', project_id='test', stores=['mem0']
        )

        # Must still be list-like
        assert hasattr(results, '__len__'), 'results must be list-like'

        degraded = getattr(results, 'degraded', None)
        assert degraded is True, (
            f'Expected results.degraded is True when store raises, got {degraded!r}. '
            'RED: search() returns a plain list with no .degraded attribute.'
        )

        failed = getattr(results, 'failed_stores', None)
        assert failed is not None, (
            'Expected results.failed_stores to exist, got None. '
            'RED: search() returns a plain list with no .failed_stores attribute.'
        )
        assert 'mem0' in failed, (
            f"Expected 'mem0' in results.failed_stores, got {failed!r}."
        )

    @pytest.mark.asyncio
    async def test_clean_search_sets_degraded_false(self, service):
        """When all stores succeed, results.degraded is False and failed_stores == []."""
        results = await service.search(
            query='x', project_id='test', stores=['mem0']
        )

        degraded = getattr(results, 'degraded', None)
        assert degraded is False, (
            f'Expected results.degraded is False on clean search, got {degraded!r}. '
            'RED: search() returns a plain list with no .degraded attribute.'
        )

        failed = getattr(results, 'failed_stores', None)
        assert failed == [], (
            f'Expected results.failed_stores == [] on clean search, got {failed!r}.'
        )


class TestSearchJournalSuccessFlagOnDegrade:
    """search() must log success=False to the journal when a store fails.

    RED until step-14 changes the hardcoded success=True to success=not degraded.
    """

    @pytest.mark.asyncio
    async def test_journal_logs_failure_when_store_raises(self, service):
        """When mem0 raises, journal.log_write_op is called with success=False."""
        service.mem0.search = AsyncMock(side_effect=RuntimeError('mem0 boom'))

        mock_journal = AsyncMock()
        mock_journal.log_write_op = AsyncMock()
        service._write_journal = mock_journal

        await service.search(
            query='x', project_id='test', stores=['mem0'],
            causation_id='run-123',
        )

        mock_journal.log_write_op.assert_called_once()
        call_kwargs = mock_journal.log_write_op.call_args.kwargs
        assert call_kwargs.get('success') is False, (
            f"Expected journal.log_write_op called with success=False when store raises, "
            f"got success={call_kwargs.get('success')!r}. "
            "RED: success is hardcoded to True."
        )

    @pytest.mark.asyncio
    async def test_journal_logs_success_true_on_clean_search(self, service):
        """When all stores succeed, journal.log_write_op is called with success=True."""
        mock_journal = AsyncMock()
        mock_journal.log_write_op = AsyncMock()
        service._write_journal = mock_journal

        await service.search(
            query='x', project_id='test', stores=['mem0'],
            causation_id='run-456',
        )

        mock_journal.log_write_op.assert_called_once()
        call_kwargs = mock_journal.log_write_op.call_args.kwargs
        assert call_kwargs.get('success') is True, (
            f"Expected success=True on clean search, got {call_kwargs.get('success')!r}."
        )


# ---------------------------------------------------------------------------
# task 2653: search() query-execution degradation self-describing diagnostics
#
# step-1 (RED) / step-2 (GREEN): _store_failure_diagnostics pure helper +
#   SearchResults.failure_diagnostics attribute
# step-3 (RED) / step-4 (GREEN): wired into search()'s raised-exception path
# step-5 (RED) / step-6 (GREEN): rate_limit_or_quota classification
# step-7 (RED) / step-8 (GREEN): outer-timeout diagnostic variant
# step-9 (RED) / step-10 (GREEN): structured search.store_failed warning
# ---------------------------------------------------------------------------


class TestStoreFailureDiagnosticsHelper:
    """Module-level _store_failure_diagnostics pure helper (task 2653).

    search()'s degraded path previously logged only {'store': ..., 'error':
    str(e)} — no exception type, no query shape, no rate-limit/quota
    classification — leaving a recurring degradation unattributable even
    though get_status/`/health` reported the store connected (a
    query-execution failure, not a connectivity loss). This helper builds
    the structured diagnostic dict search() attaches to a degraded
    SearchResults so the loud degrade is self-describing.

    RED: the helper does not exist yet (ImportError).
    """

    def test_exception_variant_fields(self):
        from fused_memory.services.memory_service import _store_failure_diagnostics

        diag = _store_failure_diagnostics(
            SourceStore.graphiti,
            RuntimeError('cypher boom'),
            query='dup nodes q',
            project_id='reify',
            reason='exception',
        )

        assert diag['store'] == 'graphiti'
        assert diag['reason'] == 'exception'
        assert diag['error_type'] == 'RuntimeError'
        assert 'cypher boom' in diag['error']
        assert diag['query_len'] == len('dup nodes q')
        assert diag['project_id'] == 'reify'

    @pytest.mark.asyncio
    async def test_search_raised_exception_populates_failure_diagnostics(self, service):
        """Reproduce the exact observed signature end-to-end via MemoryService.search:
        search() degrades on a graphiti query-execution failure while get_status
        (the connectivity/liveness probe) stays connected — NOT connectivity loss
        (ruling out prior tasks 382/98). graphiti.list_graphs/node_count succeed
        while graphiti.search (a full hybrid Cypher+embedding+BM25 query) raises.

        RED: search() does not populate failure_diagnostics yet.
        """
        from fused_memory.services.memory_service import SearchResults

        service.graphiti.search = AsyncMock(side_effect=RuntimeError('cypher boom'))
        service.mem0.search = AsyncMock(return_value={
            'results': [
                {'id': 'mem0-1', 'memory': 'some surviving fact', 'score': 0.8, 'metadata': {}},
            ],
        })
        service.graphiti.list_graphs = AsyncMock(return_value=['reify'])
        service.graphiti.node_count = AsyncMock(return_value=1)
        service.mem0.list_projects = AsyncMock(return_value=[])
        service.mem0.count = AsyncMock(return_value=0)

        res = await service.search(
            query='duplicate orchestrator Graphiti entity nodes', project_id='reify',
        )

        assert isinstance(res, SearchResults), f'Expected SearchResults, got {type(res)}'
        assert res.degraded is True
        assert res.failed_stores == ['graphiti']
        assert any(r.content == 'some surviving fact' for r in res), (
            f'Expected the mem0 result to still be present in res, got {list(res)!r}. '
            'mem0 must keep returning even though graphiti degrades.'
        )

        diagnostics = getattr(res, 'failure_diagnostics', None)
        assert diagnostics, (
            f'Expected a non-empty failure_diagnostics list, got {diagnostics!r}. '
            'RED: search() does not populate failure_diagnostics yet.'
        )
        graphiti_diag = next((d for d in diagnostics if d.get('store') == 'graphiti'), None)
        assert graphiti_diag is not None, f'Expected a graphiti entry in {diagnostics!r}'
        assert graphiti_diag['error_type'] == 'RuntimeError'
        assert graphiti_diag['reason'] == 'exception'
        assert graphiti_diag['store'] == 'graphiti'

        # The exact reported asymmetry: search degrades while get_status stays
        # connected — a query-execution failure, not a connectivity loss.
        st = await service.get_status(project_id='reify')
        assert st['graphiti']['connected'] is True, (
            f"Expected get_status to report graphiti connected=True even though "
            f"search degraded, got {st['graphiti']!r}."
        )

    @pytest.mark.asyncio
    async def test_search_rate_limit_error_classified_in_diagnostics(self, service):
        """A rate-limit/quota error from graphiti.search is classified the same way
        get_entity already classifies it (task 2448 parity): rate_limit_or_quota=True.

        RED: _store_failure_diagnostics does not yet emit rate_limit_or_quota.
        """
        service.graphiti.search = AsyncMock(side_effect=_make_rate_limit_error())

        res = await service.search(query='q', project_id='reify')

        assert res.degraded is True
        assert res.failed_stores == ['graphiti']
        graphiti_diag = next(
            (d for d in res.failure_diagnostics if d.get('store') == 'graphiti'), None
        )
        assert graphiti_diag is not None, (
            f'Expected a graphiti entry in {res.failure_diagnostics!r}'
        )
        assert graphiti_diag['error_type'] == 'RateLimitError'
        assert graphiti_diag.get('rate_limit_or_quota') is True, (
            f"Expected rate_limit_or_quota=True, got {graphiti_diag!r}. "
            "RED: _store_failure_diagnostics does not yet emit rate_limit_or_quota."
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('make_error', 'billing_exhausted'),
        [
            (make_insufficient_quota_error, 'api_key_credits'),
            (make_transient_rate_limit_error, None),
        ],
        ids=['credits-exhausted', 'transient-429'],
    )
    async def test_search_diagnostics_tell_exhausted_credits_from_a_transient_429(
        self, service, make_error, billing_exhausted,
    ):
        """Both are rate_limit_or_quota, but only exhausted credits name a
        billing source: it needs a human to pay, a 429 clears by itself
        (task 10922)."""
        service.graphiti.search = AsyncMock(side_effect=make_error())

        res = await service.search(query='q', project_id='reify')

        graphiti_diag = next(d for d in res.failure_diagnostics if d['store'] == 'graphiti')
        assert graphiti_diag['rate_limit_or_quota'] is True
        assert 'billing_exhausted' in graphiti_diag
        assert graphiti_diag['billing_exhausted'] == billing_exhausted

    @pytest.mark.asyncio
    async def test_search_outer_timeout_populates_failure_diagnostics(self, service):
        """A store whose task is still pending when the OUTER search_timeout_seconds
        deadline elapses (cancelled, not raised) must also get a failure_diagnostics
        entry — the second root-cause variant search() can hit, distinct from a
        store task raising an exception.

        Deterministic and fast: the outer asyncio.wait times out at 0.01s and
        cancels the pending task well before the 5s sleep would ever complete.

        RED: timed-out stores currently produce no diagnostic entry.
        """
        service.config.queue.search_timeout_seconds = 0.01

        async def _slow_graphiti_search(*args, **kwargs):
            await asyncio.sleep(5)
            return []

        service.graphiti.search = AsyncMock(side_effect=_slow_graphiti_search)

        res = await service.search(query='slow shape', project_id='reify')

        assert res.degraded is True
        assert 'graphiti' in res.failed_stores
        graphiti_diag = next(
            (d for d in res.failure_diagnostics if d.get('store') == 'graphiti'), None
        )
        assert graphiti_diag is not None, (
            f'Expected a graphiti entry in {res.failure_diagnostics!r}. '
            'RED: timed-out stores currently produce no diagnostic entry.'
        )
        assert graphiti_diag['reason'] == 'timeout'
        assert graphiti_diag['error_type'] == 'TimeoutError'

    @pytest.mark.asyncio
    async def test_search_store_failed_warning_carries_structured_diagnostics(
        self, service, caplog,
    ):
        """The 'search.store_failed' WARNING must carry the full structured
        diagnostic dict as `extra` (server-log legibility), not just the old
        {'store': ..., 'error': str(e)} pair.

        RED: the current warning's extra only has {'store', 'error'} (no
        error_type/query_len).
        """
        service.graphiti.search = AsyncMock(side_effect=RuntimeError('cypher boom'))

        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            await service.search(query='qshape', project_id='reify')

        matching = [r for r in caplog.records if r.message == 'search.store_failed']
        assert len(matching) == 1, (
            f"Expected exactly 1 'search.store_failed' WARNING, got "
            f'{len(matching)}: {[r.message for r in caplog.records]}'
        )
        record = matching[0]
        assert record.error_type == 'RuntimeError', (
            f'Expected the log record to expose error_type via extra, got '
            f'{record.__dict__!r}'
        )
        assert record.store == 'graphiti'
        assert record.query_len == len('qshape')

    @pytest.mark.asyncio
    async def test_search_mixed_timeout_and_exception_both_collected(self, service):
        """A single search() call can hit BOTH root-cause variants at once: one
        store's task is still pending when the outer deadline elapses (timeout)
        while the other store's task completes with a raised exception. Both
        diagnostic entries must be collected, correctly attributed to their own
        store, and neither store may be double-counted between the pending-loop
        (timed_out_stores) and the done-loop (per-task except block).
        """
        service.config.queue.search_timeout_seconds = 0.01

        async def _slow_graphiti_search(*args, **kwargs):
            await asyncio.sleep(5)
            return []

        service.graphiti.search = AsyncMock(side_effect=_slow_graphiti_search)
        service.mem0.search = AsyncMock(side_effect=RuntimeError('mem0 boom'))

        res = await service.search(
            query='mixed shape', project_id='reify', stores=['graphiti', 'mem0'],
        )

        assert res.degraded is True
        assert set(res.failed_stores) == {'graphiti', 'mem0'}
        assert len(res.failure_diagnostics) == 2, (
            'Expected exactly one diagnostic per failed store (no double-counting '
            f'between the pending/done loops), got {res.failure_diagnostics!r}'
        )
        stores_seen = sorted(d['store'] for d in res.failure_diagnostics)
        assert stores_seen == ['graphiti', 'mem0'], (
            f'Expected one entry per store with no duplicates, got {stores_seen!r}'
        )

        graphiti_diag = next(d for d in res.failure_diagnostics if d['store'] == 'graphiti')
        assert graphiti_diag['reason'] == 'timeout'
        assert graphiti_diag['error_type'] == 'TimeoutError'

        mem0_diag = next(d for d in res.failure_diagnostics if d['store'] == 'mem0')
        assert mem0_diag['reason'] == 'exception'
        assert mem0_diag['error_type'] == 'RuntimeError'


class TestGetMemoryMem0Fingerprint:
    """MemoryService.get_memory must read each field from the level mem0 puts it at.

    The record shapes below are not guessed — they are exactly what installed
    mem0 1.0.11 builds in ``mem0/memory/main.py::Memory.get`` /
    ``::AsyncMemory.get``:

      * ``promoted_payload_keys`` (``user_id``, ``agent_id``, ``run_id``,
        ``actor_id``, ``role``) are copied to the record's TOP LEVEL and are
        EXCLUDED from ``metadata`` via ``core_and_promoted_keys``;
      * every other payload key — ``category`` among them — STAYS inside
        ``metadata``;
      * ``created_at`` is top level, normalised through
        ``_normalize_iso_timestamp_to_utc``.

    The measured harm this pins: 5/5 real ``cite_memory`` calls returned
    ``{category: None, agent_id: None, created_at: <real>}`` against records
    whose raw payloads carried non-null values for both.
    """

    _UUID = '77a3f6bc-0000-0000-0000-000000000000'

    #: One stored Qdrant payload; the record below is DERIVED from it by
    #: mem0's own promotion rule rather than hand-written, so this module
    #: cannot drift from the two other test modules that need the same shape.
    _PAYLOAD = {
        'data': 'some text',
        'hash': 'h',
        'created_at': '2026-09-09T12:00:00+00:00',
        'updated_at': None,
        'user_id': 'dark_factory',
        'agent_id': 'claude-review-df-3200',
        'run_id': '0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0',
        'category': 'observations_and_summaries',
        'topic': 't',
    }

    @classmethod
    def _mem0_record(cls, **overrides) -> dict:
        """A record shaped exactly as installed mem0 1.0.11's get() returns it.

        See ``tests/_mem0_record_shapes.py`` for the promotion rule and why it
        is applied rather than transcribed.
        """
        record = mem0_record(cls._PAYLOAD, memory_id=cls._UUID)
        record.update(overrides)
        return record

    @pytest.mark.asyncio
    async def test_reads_every_field_from_the_level_mem0_puts_it_at(self, service):
        """The fingerprint is fully populated — no field is structurally None."""
        service.mem0.get = AsyncMock(return_value=self._mem0_record())

        result = await service.get_memory(self._UUID, 'mem0', 'dark_factory')

        assert result == {
            'category': 'observations_and_summaries',
            'agent_id': 'claude-review-df-3200',
            'created_at': '2026-09-09T12:00:00+00:00',
        }, (
            f'category must be read out of metadata and agent_id off the top level '
            f'(mem0 promotes it); got {result!r}'
        )

    @pytest.mark.asyncio
    async def test_metadata_literally_none_does_not_raise(self, service):
        """mem0 emits ``metadata: None``, not an absent key — handle it.

        ``MemoryItem.model_dump()`` ALWAYS emits ``metadata: None`` and
        ``result_item['metadata']`` is overwritten only ``if
        additional_metadata:``, so a record whose payload carried nothing but
        core and promoted keys arrives with ``metadata`` literally ``None``.
        This is why ``rec.get('metadata') or {}`` must be preserved over
        ``rec['metadata']`` — the ``or {}`` is load-bearing, not defensive
        decoration.
        """
        service.mem0.get = AsyncMock(return_value=self._mem0_record(metadata=None))

        result = await service.get_memory(self._UUID, 'mem0', 'dark_factory')

        assert result['category'] is None
        assert result['agent_id'] == 'claude-review-df-3200', (
            'a promoted key lives at the top level and must survive metadata being None'
        )
        assert result['created_at'] == '2026-09-09T12:00:00+00:00'

    @pytest.mark.asyncio
    async def test_absent_promoted_key_does_not_raise(self, service):
        """mem0 copies a promoted key only ``if key in memory.payload``.

        So ``agent_id`` can be absent from the record ENTIRELY — the read must
        be ``.get()``, never a subscript.
        """
        record = self._mem0_record()
        del record['agent_id']
        service.mem0.get = AsyncMock(return_value=record)

        result = await service.get_memory(self._UUID, 'mem0', 'dark_factory')

        assert result['agent_id'] is None
        assert result['category'] == 'observations_and_summaries'
        assert result['created_at'] == '2026-09-09T12:00:00+00:00'

    @pytest.mark.asyncio
    async def test_fingerprint_shape_is_not_widened(self, service):
        """The returned keys are EXACTLY {category, agent_id, created_at}.

        Contract guard.  The three-key shape is consumed by
        ``ReconReportState.cite_memory``, ``reconciliation/prompts/__init__.py``
        and ``cli_stage_runner``'s JSON schema.  The audit of mem0's
        ``promoted_payload_keys`` shows ``user_id`` / ``run_id`` / ``actor_id``
        / ``role`` also sit at the top level of the record, and ``agent_id`` is
        the only one this fingerprint touches — availability is not a reason to
        widen a downstream contract.
        """
        service.mem0.get = AsyncMock(return_value=self._mem0_record())

        result = await service.get_memory(self._UUID, 'mem0', 'dark_factory')

        assert set(result) == {'category', 'agent_id', 'created_at'}, (
            f'fingerprint shape is a downstream contract; got keys {sorted(result)!r}'
        )


class TestGetMemoryTimeoutNotCoercedToNotFound:
    """MemoryService.get_memory must PROPAGATE a mem0 read timeout, never coerce it.

    ``get_memory`` distinguishes exactly two outcomes on the mem0 path: a
    genuine miss (``rec is None`` -> ``MemoryNotFoundError``) and a fingerprint.
    A read timeout is NEITHER, and conflating it with the miss puts a FALSE
    ABSENCE into a durable reconciliation report via
    ``ReconReportState.cite_memory``'s ``memory_not_found``.  The full chain,
    and the corroboration gate in ``citation_repair`` that keeps it from
    becoming a deletion, are stated once at
    ``backends/mem0_client.py::Mem0Backend.get``.

    This is the pin that ``get_memory`` must never grow a ``try/except
    TimeoutError`` of its own, now that ``Mem0Backend.get`` propagates instead
    of returning ``None``.
    """

    @pytest.mark.asyncio
    async def test_mem0_read_timeout_propagates(self, service):
        from fused_memory.services.memory_service import MemoryNotFoundError

        uuid = '77a3f6bc-0000-0000-0000-000000000000'
        service.mem0.get = AsyncMock(
            side_effect=TimeoutError('Mem0 get timed out after 5.0s')
        )

        with pytest.raises(TimeoutError) as excinfo:
            await service.get_memory(uuid, 'mem0', 'dark_factory')

        assert not isinstance(excinfo.value, MemoryNotFoundError), (
            'a read timeout must never surface as MemoryNotFoundError — that is the '
            'signal repair_memory_citation deletes citations on'
        )
        assert 'timed out' in str(excinfo.value), (
            f'the backend message must survive to the caller; got {str(excinfo.value)!r}'
        )


class TestReplayFromStoreTimeoutIsNotAZero:
    """A mem0 ``get_all`` timeout must reach the caller, never read as "nothing".

    ``replay_from_store`` calls ``get_all`` unguarded and returns the count it
    queued, so under the old swallow a timeout produced ``{}`` -> no results ->
    a clean ``0``, and the ``replay_to_graphiti`` MCP tool reported "0 queued"
    for a replay that never ran.  That false-zero-to-loud-error transition is
    half the justification for making ``Mem0Backend.get_all`` propagate, and
    it was asserted nowhere: the behaviour is correct today only because no
    handler stands between the two, and an ``except Exception: return 0``
    added later for "robustness" would restore the false zero in silence.
    """

    @pytest.mark.asyncio
    async def test_get_all_timeout_propagates_rather_than_returning_zero(self, service):
        service.mem0.get_all = AsyncMock(
            side_effect=TimeoutError('Mem0 get_all timed out after 5.0s')
        )

        with pytest.raises(TimeoutError) as excinfo:
            await service.replay_from_store('dark_factory')

        assert 'timed out' in str(excinfo.value), (
            f'the backend message must survive to the caller; got {str(excinfo.value)!r}'
        )


class TestGetMemoryById:
    """MemoryService.get_memory_by_id: raw Mem0 point-id read (content + full payload).

    Non-semantic, distinct from the fingerprint-only get_memory — delegates to
    Mem0Backend.get_point_by_id and returns {'id', 'content', 'metadata'} (raw
    payload) or None on a genuine miss, propagating TimeoutError.
    """

    @pytest.mark.asyncio
    async def test_found_returns_id_content_metadata(self, service):
        """A present point → {'id', 'content'(=payload['data']), 'metadata'(=raw payload)}
        and get_point_by_id is called once with (memory_id, Scope(project_id=...))."""
        uuid = '77a3f6bc-0000-0000-0000-000000000000'
        payload = {'data': 'the content', 'category': 'observations_and_summaries', 'agent_id': 'x'}
        service.mem0.get_point_by_id = AsyncMock(return_value=payload)

        result = await service.get_memory_by_id(project_id='dark_factory', memory_id=uuid)

        assert result == {'id': uuid, 'content': 'the content', 'metadata': payload}
        # metadata must be the exact raw payload (nothing stripped/hidden)
        assert result['metadata'] is payload

        service.mem0.get_point_by_id.assert_called_once()
        call_args = service.mem0.get_point_by_id.call_args
        assert call_args.args[0] == uuid, f'expected memory_id positional, got {call_args!r}'
        scope = call_args.args[1]
        assert isinstance(scope, Scope)
        assert scope.project_id == 'dark_factory'

    @pytest.mark.asyncio
    async def test_content_fallback_to_memory_key(self, service):
        """When the payload has no 'data' key, content falls back to 'memory'."""
        payload = {'memory': 'm', 'category': 'observations_and_summaries'}
        service.mem0.get_point_by_id = AsyncMock(return_value=payload)

        result = await service.get_memory_by_id(project_id='dark_factory', memory_id='u')

        assert result is not None
        assert result['content'] == 'm', f'expected content from memory key, got {result!r}'
        assert result['metadata'] == payload

    @pytest.mark.asyncio
    async def test_content_fallback_to_content_key(self, service):
        """With neither 'data' nor 'memory', content falls back to the third and
        last key in the canonical ``fused_memory/utils/mem0_content_keys.py::MEM0_CONTENT_KEYS`` order ('content')."""
        payload = {'content': 'c', 'category': 'observations_and_summaries'}
        service.mem0.get_point_by_id = AsyncMock(return_value=payload)

        result = await service.get_memory_by_id(project_id='dark_factory', memory_id='u')

        assert result is not None
        assert result['content'] == 'c', f'expected content from content key, got {result!r}'
        assert result['metadata'] == payload

    @pytest.mark.asyncio
    async def test_no_recognized_content_key_returns_found_with_empty_content(self, service):
        """A present point whose payload carries NONE of ``fused_memory/utils/mem0_content_keys.py::MEM0_CONTENT_KEYS`` is still
        a hit (found), with content=='' and the full raw payload as metadata — the
        documented ('data'→'memory'→'content'→'') precedence's fall-through arm.

        This is a found-but-no-content-string result, NOT a miss: a consumer must
        not treat empty content as absence (that's what None / found:False is for).
        """
        payload = {'category': 'observations_and_summaries', 'agent_id': 'y'}
        service.mem0.get_point_by_id = AsyncMock(return_value=payload)

        result = await service.get_memory_by_id(project_id='dark_factory', memory_id='u')

        assert result is not None, 'a present point with no content key is still a hit, not a miss'
        assert result['content'] == '', f'expected empty content on fall-through, got {result!r}'
        assert result['metadata'] == payload
        assert result['metadata'] is payload

    @pytest.mark.asyncio
    async def test_not_found_returns_none(self, service):
        """get_point_by_id → None (genuine miss) propagates as a None service result."""
        service.mem0.get_point_by_id = AsyncMock(return_value=None)

        result = await service.get_memory_by_id(project_id='dark_factory', memory_id='missing')

        assert result is None

    @pytest.mark.asyncio
    async def test_timeout_propagates(self, service):
        """A backend TimeoutError propagates (NOT swallowed into None) so the MCP
        boundary can surface it as an error rather than a genuine not-found."""
        service.mem0.get_point_by_id = AsyncMock(side_effect=TimeoutError('qdrant retrieve timed out'))

        with pytest.raises(TimeoutError):
            await service.get_memory_by_id(project_id='dark_factory', memory_id='u')


class TestMetadataRowText:
    """metadata_row_text: the text of one get_memories_by_metadata row.

    Rows take the real scroll shape ``{'id', 'created_at', 'metadata'}`` of
    backends/mem0_client.py::Mem0Backend._normalise_point, where ``metadata``
    is the full payload.
    """

    def test_reads_the_text_from_the_payload_under_metadata(self):
        row = {
            'id': 'u',
            'created_at': '2026-01-01T00:00:00+00:00',
            'metadata': {'data': 'the text', 'topic': 't', 'created_at': '2026-01-01T00:00:00+00:00'},
        }

        assert metadata_row_text(row) == 'the text'

    def test_a_top_level_content_key_is_not_the_rows_text(self):
        row = {'id': 'u', 'content': 'stray', 'created_at': None, 'metadata': {'topic': 't'}}

        assert metadata_row_text(row) == ''

    @pytest.mark.parametrize(
        'row',
        [{'id': 'u'}, {'id': 'u', 'metadata': None}, {'id': 'u', 'metadata': 'not-a-dict'}],
        ids=['no-metadata-key', 'metadata-none', 'metadata-not-a-dict'],
    )
    def test_a_row_without_a_payload_dict_reads_as_empty(self, row):
        assert metadata_row_text(row) == ''


class _FakePointStore:
    """A minimal in-memory stand-in for the Qdrant point behind Mem0Backend.

    Real enough for the acceptance signal: payload merge/delete/overwrite with a
    STABLE point id, plus the deterministic metadata scroll. Deliberately not an
    AsyncMock — the whole claim under test is that a write on one side becomes
    visible to a read on the other, which only a fake carrying real state can
    demonstrate.
    """

    def __init__(self, memory_id: str, payload: dict):
        self.memory_id = memory_id
        self.payload = dict(payload)
        self.update = AsyncMock(return_value={'message': 'Memory updated successfully!'})

    async def get_point_by_id(self, memory_id, scope):
        return dict(self.payload) if memory_id == self.memory_id else None

    async def set_payload(self, memory_id, payload, scope):
        assert memory_id == self.memory_id
        self.payload.update(payload)

    async def delete_payload(self, memory_id, keys, scope):
        assert memory_id == self.memory_id
        for key in keys:
            self.payload.pop(key, None)

    async def overwrite_payload(self, memory_id, payload, scope):
        assert memory_id == self.memory_id
        self.payload = dict(payload)

    async def scroll_by_metadata(self, scope, filters, limit=1000):
        if all(self.payload.get(k) == v for k, v in filters.items()):
            return [{
                'id': self.memory_id,
                'created_at': self.payload.get('created_at'),
                'metadata': dict(self.payload),
            }]
        return []


class TestInPlaceTagAcceptanceSignal:
    """The signal the whole task exists to produce (task 3088 acceptance).

    Closes the loop from the write side added here to the deterministic read
    side that already shipped (`get_memories_by_metadata` → Qdrant scroll,
    `count_memories_by_metadata` → Qdrant count). That read side is what
    replaces the semantic-search gamble whose top-N cutoff produced four
    successive false closure claims on the reify docs-prd-landing cluster: a
    scroll by payload equality either finds the record or does not.
    """

    CLUSTER = 'reify-docs-prd-landing'
    MEMORY_ID = '9f2c1d40-0000-0000-0000-0000000000ac'

    @pytest.fixture
    def tagged_service(self, service):
        """A real MemoryService whose mem0 backend is a stateful fake, holding
        one UNTAGGED record (no `topic` key)."""
        store = _FakePointStore(self.MEMORY_ID, {
            'data': 'the original observation text',
            'hash': 'h-abc',
            'created_at': '2026-01-01T00:00:00+00:00',
            'updated_at': '2026-01-02T00:00:00+00:00',
            'user_id': 'dark_factory',
            'kind': 'observation',
            'src_project': 'dark_factory',
        })
        service.mem0 = store
        return service

    @pytest.mark.asyncio
    async def test_one_tag_call_makes_the_record_deterministically_findable(
        self, tagged_service,
    ):
        store = tagged_service.mem0

        # Not findable before — the premise, so a passing assertion below cannot
        # be an artefact of a fake that matches everything.
        assert await tagged_service.get_memories_by_metadata(
            project_id='dark_factory', filters={'topic': self.CLUSTER},
        ) == []

        result = await tagged_service.update_memory(
            memory_id=self.MEMORY_ID,
            project_id='dark_factory',
            metadata_patch={'topic': self.CLUSTER},
            agent_id='recon-stage-memory_consolidator',
        )
        assert result.get('error_type') is None, result
        assert result['status'] == 'updated'

        found = await tagged_service.get_memories_by_metadata(
            project_id='dark_factory', filters={'topic': self.CLUSTER},
        )
        assert [row['id'] for row in found] == [self.MEMORY_ID], (
            'the tagged record must be reachable by a deterministic metadata '
            'scroll — the read path that replaces the top-N semantic gamble'
        )

        # Identity, content and siblings all intact: the point was amended in
        # place, not deleted and re-added under a new id.
        read_back = await tagged_service.get_memory_by_id(
            project_id='dark_factory', memory_id=self.MEMORY_ID,
        )
        assert read_back is not None
        assert read_back['id'] == self.MEMORY_ID
        assert read_back['content'] == 'the original observation text'
        assert read_back['metadata']['kind'] == 'observation'
        assert read_back['metadata']['src_project'] == 'dark_factory'
        assert read_back['metadata']['created_at'] == '2026-01-01T00:00:00+00:00'
        assert read_back['metadata']['topic'] == self.CLUSTER

        # A metadata-only tag must not re-embed: mem0's Memory.update is the
        # expensive, history-appending path this arm exists to route around.
        store.update.assert_not_called()


def _tombstone_row(payload_json, created_at='2026-07-20T00:00:00+00:00'):
    """A ReconLedgerRecord as ReconLedgerStore.get_mem0_tombstone would return it."""
    from fused_memory.reconciliation.recon_ledger import (
        RECORD_KIND_MEM0_TOMBSTONE,
        ReconLedgerRecord,
    )

    return ReconLedgerRecord(
        project_id='dark_factory',
        record_kind=RECORD_KIND_MEM0_TOMBSTONE,
        task_id='mem-victim',
        payload_json=payload_json,
        state='deleted',
        created_at=created_at,
        expires_at='2026-08-19T00:00:00+00:00',
    )


class TestGetMem0DeletionTombstone:
    """MemoryService.get_mem0_deletion_tombstone: why a recon-deleted memory is gone.

    A strictly ADDITIVE sibling of get_memory_by_id (task 3041). It answers the
    question recon gate 165 dead-ended on: `get_memory_by_id` said
    {found: false} and there was no reachable path from a memory uuid to "who
    deleted it and why". get_memory_by_id's own None-on-miss contract is
    load-bearing for citation_verifier, reconciliation stage1 and recon_report's
    cite_memory, so it is deliberately NOT widened — see the last test here.
    """

    @pytest.mark.asyncio
    async def test_returns_decoded_payload_with_row_timestamps(self, service):
        """The decoded payload, plus the row's own created_at/expires_at.

        The row's timestamps are exposed under tombstone_-prefixed keys rather
        than merged bare: the payload's own 'created_at' is the VICTIM's (how
        old the evicted record was), while the row's created_at is when the
        tombstone was written. Merging them flat would silently clobber the
        former with the latter — precisely the deleting-run vs victim-run
        conflation that made the original finding unreadable.
        """
        payload = {
            'deleter': 'stage1_cycle_summary_trim',
            'deleting_run_id': 'run-deleter',
            'deleted_at': '2026-07-20T00:00:00+00:00',
            'created_at': '2026-07-01T00:00:00+00:00', # the VICTIM's
            'kind': 'cycle_summary',
            'record_type': 'ledger_stamp',
            'source': 'cycle_summary_mirror',
            'recon_pool': 'stage1_cycle_summary',
            'run_id': 'run-victim', # the VICTIM's, distinct from deleting_run_id
        }
        service.recon_ledger = MagicMock()
        service.recon_ledger.get_mem0_tombstone = AsyncMock(
            return_value=_tombstone_row(json.dumps(payload))
        )

        result = await service.get_mem0_deletion_tombstone('dark_factory', 'mem-victim')

        assert result is not None
        for key, value in payload.items():
            assert result[key] == value, f'payload field {key} not surfaced'
        assert result['tombstone_created_at'] == '2026-07-20T00:00:00+00:00'
        assert result['tombstone_expires_at'] == '2026-08-19T00:00:00+00:00'
        # The victim's created_at must survive the merge unclobbered.
        assert result['created_at'] == '2026-07-01T00:00:00+00:00'
        service.recon_ledger.get_mem0_tombstone.assert_awaited_once_with(
            'dark_factory', 'mem-victim'
        )

    @pytest.mark.asyncio
    async def test_no_row_returns_none(self, service):
        """No tombstone for this uuid → None (the ordinary never-deleted case)."""
        service.recon_ledger = MagicMock()
        service.recon_ledger.get_mem0_tombstone = AsyncMock(return_value=None)

        assert await service.get_mem0_deletion_tombstone('dark_factory', 'm') is None

    @pytest.mark.asyncio
    async def test_no_ledger_wired_returns_none_without_raising(self, service):
        """A deployment running recon_ledger_enabled=False degrades to None.

        Same getattr(self, 'recon_ledger', None) optional-store precedent as
        get_cycle_summary_presence and summary_pool.write_cycle_summary.
        """
        assert getattr(service, 'recon_ledger', None) is None
        assert await service.get_mem0_deletion_tombstone('dark_factory', 'm') is None

    @pytest.mark.asyncio
    async def test_malformed_payload_returns_none_and_warns(self, service, caplog):
        """Undecodable payload_json → None plus one WARNING, never a raise.

        A corrupt tombstone must not break the read of the record it documents:
        the auditor still gets a clean not-found rather than a stack trace.
        """
        service.recon_ledger = MagicMock()
        service.recon_ledger.get_mem0_tombstone = AsyncMock(
            return_value=_tombstone_row('{not json at all')
        )

        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            result = await service.get_mem0_deletion_tombstone('dark_factory', 'mem-victim')

        assert result is None
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1, f'expected exactly one WARNING, got {warnings!r}'
        assert 'mem-victim' in caplog.text

    @pytest.mark.asyncio
    async def test_raising_store_returns_none_and_warns(self, service, caplog):
        """A raising ledger read → None plus one WARNING with exc_info.

        The docstring promises "fail-safe throughout", so the guard belongs
        HERE and not only at the MCP boundary — otherwise any future
        in-process caller without its own try/except eats the raise. And it
        must be LOUD: a broken tombstone store returning a bare None is
        indistinguishable from "never deliberately deleted", which is exactly
        the undiscoverability class task 3041 was filed to fix (reviewer
        finding robustness, amendment pass).
        """
        service.recon_ledger = MagicMock()
        service.recon_ledger.get_mem0_tombstone = AsyncMock(
            side_effect=RuntimeError('database is locked')
        )

        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            result = await service.get_mem0_deletion_tombstone('dark_factory', 'mem-victim')

        assert result is None
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1, f'expected exactly one WARNING, got {warnings!r}'
        assert 'mem-victim' in caplog.text
        assert warnings[0].exc_info is not None, (
            'the WARNING must carry exc_info — the fault type is the diagnostic'
        )

    @pytest.mark.asyncio
    async def test_ordinary_absence_is_silent(self, service, caplog):
        """No ledger and no row are ordinary STATES, not faults — neither logs.

        The other half of the loud-over-silent split: if every never-deleted
        lookup warned, the fault WARNING above would drown in noise and stop
        meaning "the tombstone store is broken".
        """
        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            assert await service.get_mem0_deletion_tombstone('dark_factory', 'm') is None

            service.recon_ledger = MagicMock()
            service.recon_ledger.get_mem0_tombstone = AsyncMock(return_value=None)
            assert await service.get_mem0_deletion_tombstone('dark_factory', 'm') is None

        assert not [r for r in caplog.records if r.levelno >= logging.WARNING], (
            f'ordinary absence must be silent: {caplog.text!r}'
        )

    @pytest.mark.asyncio
    async def test_non_object_payload_returns_none_and_warns(self, service, caplog):
        """Valid JSON that isn't an object (e.g. a list) is treated as malformed."""
        service.recon_ledger = MagicMock()
        service.recon_ledger.get_mem0_tombstone = AsyncMock(
            return_value=_tombstone_row('[1, 2, 3]')
        )

        with caplog.at_level(logging.WARNING, logger='fused_memory.services.memory_service'):
            result = await service.get_mem0_deletion_tombstone('dark_factory', 'mem-victim')

        assert result is None
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1

    @pytest.mark.asyncio
    async def test_get_memory_by_id_contract_unchanged_by_a_present_tombstone(self, service):
        """LOAD-BEARING: get_memory_by_id still returns plain None on a miss, and
        still PROPAGATES a backend TimeoutError, even when a tombstone exists.

        Three in-process callers (reconciliation/citation_verifier.py,
        reconciliation stage1, server/recon_report.py's cite_memory) branch on
        `is None`; widening this return to a dict-with-tombstone would silently
        flip every one of them. The tombstone is surfaced at the MCP tool
        boundary instead (server/tools.py), not here.
        """
        service.recon_ledger = MagicMock()
        service.recon_ledger.get_mem0_tombstone = AsyncMock(
            return_value=_tombstone_row('{"deleter": "stage1_cycle_summary_trim"}')
        )

        service.mem0.get_point_by_id = AsyncMock(return_value=None)
        assert await service.get_memory_by_id(project_id='dark_factory', memory_id='mem-victim') is None

        service.mem0.get_point_by_id = AsyncMock(side_effect=TimeoutError('qdrant timed out'))
        with pytest.raises(TimeoutError):
            await service.get_memory_by_id(project_id='dark_factory', memory_id='mem-victim')


# --- Mem0 metadata vocabulary validation at the write seam (task 3195, leaf β) ---

_MM_UUID = '3f2504e0-4f89-11d3-9a0c-0305e82c3301'
_MM_CENSUS_LOGGER = 'fused_memory.services.memory_metadata_census'


def _mm_install_journal(svc):
    """Install a mock write journal on *svc* and return it.

    REQUIRED SETUP, not redundant boilerplate — do not delete it.
    ``MemoryService.__init__`` sets ``self._write_journal = None`` and only
    ``set_write_journal()`` populates it, which the shared ``service``
    fixture never calls. Without this install the entire
    ``if self._write_journal:`` write-ahead-intent branch is DEAD under the
    fixture, so any ``log_mem0_intent.assert_not_called()`` would either
    raise AttributeError on None or pass for the wrong reason — proving
    nothing about rejection ordering while looking like it did.

    An ``AsyncMock`` rather than a ``MagicMock`` with hand-picked async
    attributes, because the success path also awaits ``resolve_mem0_intent``
    and ``log_write_op``; a bare MagicMock would return non-awaitables there
    and fail the positive control for an unrelated reason.
    """
    journal = AsyncMock()
    svc.set_write_journal(journal)
    return journal


def _mm_set_canonical_incumbent(svc, incumbent_id, *, topic='some-topic', count=1):
    """Make *svc* report an existing canonical record and return it.

    REQUIRED SETUP for every canonical-uniqueness case, not decoration — do
    not delete it.  The shared ``service`` fixture stubs
    ``mem0.count_by_metadata``/``scroll_by_metadata`` to ``0``/``[]``, i.e.
    "no incumbent", which is the right default for every OTHER test but makes
    the uniqueness branch UNREACHABLE.  Without this flip a
    ``pytest.raises(CanonicalUniquenessViolation)`` case would fail, and an
    ``assert_not_called()`` case would pass for the wrong reason — proving
    nothing about the re-check while looking like it did.

    *count* is settable independently of the scroll result so the count/scroll
    race (count says 1, scroll comes back empty) can be staged explicitly.
    """
    record = {'id': incumbent_id, 'created_at': '2026-01-01T00:00:00Z',
              'metadata': {'topic': topic, 'canonical': True}}
    svc.mem0.count_by_metadata = AsyncMock(return_value=count)
    svc.mem0.scroll_by_metadata = AsyncMock(return_value=[record])
    return record


def _mm_configure_project_root(svc, root):
    """Give *svc* a ``taskmaster.project_root`` and return it.

    REQUIRED SETUP for the storm cases, not decoration — do not delete it.
    The shared ``mock_config`` fixture (``tests/conftest.py:184``) leaves
    ``taskmaster=None``, so ``configured_primary_root`` returns ``''``
    and ``_apply_memory_metadata_validation`` takes its documented
    "no project queue to file into — census only, do not escalate" branch.
    Without this install the storm escape is UNREACHABLE under the fixture:
    the crossing case never reaches the filer at all, and the no-crossing
    case would pass for the wrong reason while looking like it proved the
    detector gate.

    Nothing is ever written to *root* — both storm tests patch the filer.
    """
    from fused_memory.config.schema import TaskmasterConfig

    svc.config.taskmaster = TaskmasterConfig(project_root=str(root))
    return str(root)


#: The pre-image staged for the ``update_memory`` arm of :func:`_mm_write`.
#:
#: mem0-OWNED keys only (``MEM0_MANAGED_METADATA_KEYS``), so the record's
#: CUSTOM subset — the half ``split_managed_metadata`` hands to the seam — is
#: vocabulary-EMPTY.  That emptiness is load-bearing, not incidental: the
#: update seam judges a patch against the record's pre-image (task 3523), so
#: an empty pre-image makes the baseline subtraction a NO-OP and every shared
#: case below asserts exactly what it asserts on the two add paths.  Staging a
#: pre-image that carried violations would silently mask half of them and the
#: suite would still look green.
_MM_UPDATE_PRE_IMAGE = {
    'data': 'original content',
    'hash': 'abc123hash',
    'created_at': '2026-01-01T00:00:00+00:00',
    'updated_at': '2026-01-02T00:00:00+00:00',
    'user_id': 'darkfactory',
}

_MM_UPDATE_POINT_ID = 'mm-point-1'


async def _mm_write(svc, entry_point, *, metadata, category='observations_and_summaries',
                    project_id='dark_factory', agent_id='claude-task-3195',
                    dual_write=False):
    """Drive one write through any of the three seams.

    D8/§2 pin enforcement at the SERVICE seam precisely so
    ``add_system_record`` cannot bypass it, so every case runs against both.
    Task 3523 adds ``update_memory`` — the THIRD write path — for the same
    reason: an entry point the shared cases do not reach is an entry point
    that can drift away from the seam without failing anything.

    ``category`` rides in the PATCH on the update arm.  The two add paths
    stamp ``meta['category'] = resolved_category.value`` themselves because
    they are creating the record; an update has no category to resolve (the
    record already carries one), so the harness supplies it explicitly rather
    than leaving the shared "caller keys survive alongside category"
    assertion to pass vacuously on two seams and fail on the third.

    *dual_write* (task 3508) is forwarded ONLY on the ``add_memory`` arm:
    neither ``add_system_record`` nor ``update_memory`` has the parameter,
    because both always land in Mem0 whatever their ``category`` tag, so
    there is nothing for the flag to switch.  ``dual_write=True`` is the only
    state in which a Graphiti-primary category still reaches Mem0.
    """
    if entry_point == 'add_memory':
        return await svc.add_memory(
            content='some content',
            category=category,
            project_id=project_id,
            agent_id=agent_id,
            metadata=metadata,
            causation_id='c1',
            dual_write=dual_write,
        )
    if entry_point == 'update_memory':
        # The §5(c) existence check and leaf δ's parent-liveness lookup share
        # ONE backend primitive on this path — both run through
        # ``get_memory_by_id`` → ``mem0.get_point_by_id``. Route the record's
        # OWN id to the staged pre-image and delegate every OTHER id (i.e. the
        # parent) to whatever the case staged, then restore. Without the split
        # a case staging ``return_value=None`` would fail the existence check
        # and never reach the seam at all, one staging a ``TimeoutError`` would
        # die in the read leg, and every ``get_point_by_id.assert_awaited_once``
        # would be counting the existence check rather than the parent lookup.
        staged = svc.mem0.get_point_by_id

        async def _routed(point_id, scope, *args, **kwargs):
            if point_id == _MM_UPDATE_POINT_ID:
                return dict(_MM_UPDATE_PRE_IMAGE)
            return await staged(point_id, scope, *args, **kwargs)

        svc.mem0.get_point_by_id = _routed
        try:
            return await svc.update_memory(
                memory_id=_MM_UPDATE_POINT_ID,
                project_id=project_id,
                agent_id=agent_id,
                metadata_patch={'category': category, **metadata},
                causation_id='c1',
            )
        finally:
            svc.mem0.get_point_by_id = staged
    svc.mem0.add_system_record = AsyncMock(return_value={'results': [{'id': 'sys-1'}]})
    return await svc.add_system_record(
        content='some content',
        project_id=project_id,
        agent_id=agent_id,
        category=category,
        metadata=metadata,
        causation_id='c1',
    )


def _mm_backend_mock(svc, entry_point):
    """The backend write primitive this entry point must reach — or not.

    ``update_memory``'s metadata-only route with a patch and no delete keys
    lands on ``set_payload`` (the Qdrant server-side-merge fast path), which
    is what ``_mm_write`` above drives.
    """
    return {
        'add_memory': svc.mem0.add,
        'update_memory': svc.mem0.set_payload,
        'add_system_record': svc.mem0.add_system_record,
    }[entry_point]


def _mm_backend_meta(svc, entry_point):
    """The metadata dict the backend actually received."""
    call = _mm_backend_mock(svc, entry_point).call_args
    if entry_point == 'update_memory':
        # set_payload(memory_id, payload, scope) — positional, no metadata=.
        return call.args[1]
    return call.kwargs['metadata']


def _mm_census_codes(caplog):
    codes = []
    for record in caplog.records:
        message = record.getMessage()
        if 'memory_metadata.schema_warning' not in message:
            continue
        for token in message.split():
            if token.startswith('code='):
                codes.append(token.removeprefix('code='))
    return codes


_MM_ENTRY_POINTS = ['add_memory', 'add_system_record', 'update_memory']

#: The two CREATE paths only.  Used by the single case whose subject is the
#: ordering of the add path's server-side tagging helpers
#: (``_apply_cycle_summary_metadata_tagging``), which an in-place amendment
#: deliberately does not run: those stamps were applied when the record was
#: created, and re-deriving `recon_pool`/`run_id` on every patch would rewrite
#: provenance the patch never mentioned.  Scoped explicitly rather than by
#: shrinking ``_MM_ENTRY_POINTS``, so the default for a new shared case stays
#: "runs against all three".
_MM_ADD_ENTRY_POINTS = ['add_memory', 'add_system_record']

#: The entry points whose writes land in Mem0 REGARDLESS of the ``category``
#: tag, so they pass ``reaches_mem0=True`` unconditionally (task 3508).
#: ``add_memory`` is the only entry point whose routing depends on
#: category/``dual_write``.  A fourth write path must be classified here
#: explicitly rather than inheriting one side by accident.
_MM_MEM0_ONLY_ENTRY_POINTS = ['add_system_record', 'update_memory']


class TestMemoryMetadataValidationAtSeam:
    """PRD V1 enforcement at the MemoryService write seam (task 3195, leaf β)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_valid_metadata_round_trips_to_the_backend(self, service, entry_point):
        """Every caller-supplied key survives alongside the server stamps."""
        await _mm_write(service, entry_point, metadata={
            'topic': 'a-good-slug',
            'canonical': True,
            'kind': 'cycle_summary',
            'parent_id': _MM_UUID,
            'task_id': '3195',
            'x_experimental': 'ok',
        })
        meta = _mm_backend_meta(service, entry_point)
        assert meta['topic'] == 'a-good-slug'
        assert meta['canonical'] is True
        assert meta['kind'] == 'cycle_summary'
        assert meta['parent_id'] == _MM_UUID
        assert meta['task_id'] == '3195'
        assert meta['x_experimental'] == 'ok'
        assert meta['category'] == 'observations_and_summaries'

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_scalar_supersedes_is_normalized_before_the_backend(
        self, service, entry_point
    ):
        """The observable that proves the β-before-γ hazard is closed.

        The recon harness wrote a scalar until γ (task 3196) migrated it to a
        list, and γ landed AFTER β. If the seam had rejected — or passed
        through — the scalar form, the window between the two leaves would
        either have broken the recon harness's own writes or left the list
        contract unmet.

        Post-3196 this guards the LEGACY CORPUS rather than a live in-repo
        writer: γ shipped no corpus rewrite, so the 81 pre-migration records
        still carry scalars (PRD D2 defers retro normalization to leaf θ's
        stamping sweep), and out-of-repo writers are unbound by it.
        """
        await _mm_write(service, entry_point, metadata={'supersedes': _MM_UUID})
        assert _mm_backend_meta(service, entry_point)['supersedes'] == [_MM_UUID]

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_default_config_warns_and_proceeds_on_a_bad_slug(
        self, service, entry_point, caplog
    ):
        """THE census-refuted-premise safety default.

        This is the regression that would otherwise silently take the fleet
        down when someone flips a default: 98 of 352 distinct live `topic`
        values are snake_case, so a shipped-on enforce would reject a large
        slice of real traffic on day one.
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        assert service.config.memory_metadata.enforce is False

        await _mm_write(service, entry_point, metadata={'topic': 'bad_slug'})

        _mm_backend_mock(service, entry_point).assert_awaited_once()
        assert 'invalid_topic_slug' in _mm_census_codes(caplog)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_enforce_rejects_before_any_backend_call(self, service, entry_point):
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        service.config.memory_metadata.enforce = True
        with pytest.raises(MemoryMetadataValidationError):
            await _mm_write(service, entry_point, metadata={'topic': 'bad_slug'})
        _mm_backend_mock(service, entry_point).assert_not_called()

    @pytest.mark.asyncio
    async def test_enforce_rejects_before_the_write_ahead_intent(self, service):
        """A rejected write must leave NO pending intent to reconcile.

        ``recover_mem0_intents`` reconciles pending intents at startup, so a
        rejection raised after the intent was journalled would convert a
        clean structured rejection into permanent store-reconciliation debt.

        add_memory here; ``add_system_record``'s write-ahead intent (task
        7401), together with its other "no persistence side effect"
        observables, is asserted separately below.
        """
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        journal = _mm_install_journal(service)
        service.config.memory_metadata.enforce = True

        with pytest.raises(MemoryMetadataValidationError):
            await _mm_write(service, 'add_memory', metadata={'topic': 'bad_slug'})

        journal.log_mem0_intent.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ADD_ENTRY_POINTS)
    async def test_positive_control_valid_write_does_log_the_intent(
        self, service, entry_point
    ):
        """Without this, `not_called` cannot distinguish "rejected before the
        intent" from "the branch never runs at all"."""
        journal = _mm_install_journal(service)
        await _mm_write(service, entry_point, metadata={'topic': 'a-good-slug'})
        journal.log_mem0_intent.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_enforce_rejects_before_add_system_record_journals_anything(self, service):
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        journal = _mm_install_journal(service)
        service.config.memory_metadata.enforce = True

        with pytest.raises(MemoryMetadataValidationError):
            await _mm_write(service, 'add_system_record', metadata={'topic': 'bad_slug'})

        journal.log_backend_op.assert_not_called()
        journal.log_mem0_intent.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_unknown_kind_never_rejects_even_under_enforce(self, service, entry_point, caplog):
        """With `enforce=True` an unknown kind warns and the write PROCEEDS,
        while a bad slug under the same flag still raises.

        A census-only axis must not silently disable the shape checks: a
        validator that downgraded every violation alongside `kind` would pass
        a kind-only test while letting the bad slug through.
        """
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        service.config.memory_metadata.enforce = True

        await _mm_write(service, entry_point, metadata={'kind': 'invented_kind_xyz'})
        _mm_backend_mock(service, entry_point).assert_awaited_once()
        assert 'unknown_kind' in _mm_census_codes(caplog)

        with pytest.raises(MemoryMetadataValidationError):
            await _mm_write(service, entry_point, metadata={
                'kind': 'invented_kind_xyz', 'topic': 'bad_slug',
            })

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_unknown_key_censuses_but_x_prefixed_key_is_silent(
        self, service, entry_point, caplog
    ):
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)

        await _mm_write(service, entry_point, metadata={'totally_novel_key': 1})
        assert 'unknown_key' in _mm_census_codes(caplog)

        caplog.clear()
        await _mm_write(service, entry_point, metadata={'x_novel': 1})
        assert _mm_census_codes(caplog) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ADD_ENTRY_POINTS)
    async def test_validation_runs_after_the_existing_tagging_helpers(
        self, service, entry_point, caplog
    ):
        """A cycle_summary write must not census-warn on the SERVER's own stamps.

        ``_apply_cycle_summary_metadata_tagging`` writes recon_pool/run_id
        into meta. Validating before it would either warn on the server's own
        fields or force a second copy of the server-stamped key list, so the
        ordering is a real contract rather than an implementation detail.
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)

        # `stage` is what the helper infers recon_pool FROM, and it must be a
        # KNOWN stage (CYCLE_SUMMARY_STAGE_TO_RECON_POOL) or the helper no-ops
        # on recon_pool. Without a real one this test would pass vacuously,
        # never exercising the server-stamped key it exists to check.
        await _mm_write(service, entry_point, metadata={
            'kind': 'cycle_summary', 'run_id': 'r1', 'stage': 'task_knowledge_sync',
        })
        meta = _mm_backend_meta(service, entry_point)
        assert 'recon_pool' in meta, 'the tagging helper must have run'
        assert 'unknown_key' not in _mm_census_codes(caplog)

    @pytest.mark.asyncio
    async def test_graphiti_primary_writes_are_validated_too(self, service, caplog):
        """V1 covers the SEAM, not just the Mem0 branch.

        `entities_and_relations` never reaches Mem0, so a validator wired
        into the Mem0 branch instead of the seam would leave this whole
        category unvalidated and uncensused.
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)

        await _mm_write(
            service, 'add_memory',
            category='entities_and_relations',
            metadata={'topic': 'bad_slug'},
        )
        service.mem0.add.assert_not_called()
        assert 'invalid_topic_slug' in _mm_census_codes(caplog)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_storm_crossing_files_one_escalation_naming_the_writer(
        self, service, entry_point, tmp_path
    ):
        """The INV-4 escape: a drifting writer is heard, not logged into oblivion."""
        root = _mm_configure_project_root(service, tmp_path)
        filed = []

        def _fake_filer(project_root, *, project_id, agent_id, keys):
            filed.append((project_root, project_id, agent_id, list(keys)))
            return 'esc-memory-metadata-unknown-key-storm-1'

        crossing = MagicMock()
        crossing.record = MagicMock(return_value=True)
        service._metadata_storm_detector = crossing

        with patch.object(memory_service, 'file_unknown_key_storm_escalation', _fake_filer):
            await _mm_write(
                service, entry_point,
                metadata={'drifting_key': 1},
                agent_id='claude-drifter',
            )

        assert len(filed) == 1
        project_root, project_id, agent_id, keys = filed[0]
        # Asserted, not ignored: the filer resolves the escalation QUEUE from
        # this path, so a seam that passed the wrong root (or '') would file
        # into the wrong project — or nowhere — while every other assertion
        # here still passed.
        assert project_root == root
        assert project_id == 'dark_factory'
        assert agent_id == 'claude-drifter'
        assert keys == ['drifting_key']

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_storm_escalation_root_is_the_registry_normalised_root(
        self, mock_config, build_memory_service, entry_point, tmp_path
    ):
        """The storm escalation files under the same root the project registry holds."""
        target = tmp_path / 'Target-Proj'
        target.mkdir()
        link = tmp_path / 'Link-Proj'
        link.symlink_to(target)
        mock_config.taskmaster = TaskmasterConfig(project_root=str(link))
        mock_config.memory_metadata.unknown_key_storm_threshold = 1
        service = _mocked_service(mock_config, build_memory_service)
        filed = []

        def _fake_filer(project_root, *, project_id, agent_id, keys):
            filed.append(project_root)
            return 'esc-memory-metadata-unknown-key-storm-1'

        with patch.object(memory_service, 'file_unknown_key_storm_escalation', _fake_filer):
            await _mm_write(service, entry_point, metadata={'drifting_key': 1})

        assert filed == [str(target.resolve())]

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_storm_escalation_is_filed_off_the_event_loop(
        self, service, entry_point, tmp_path
    ):
        """The filer does blocking FS I/O; it must not run ON the loop.

        `file_unknown_key_storm_escalation` constructs an EscalationQueue,
        scans the queue directory and does a durable fsync-flushed write.
        Called inline from these coroutines that I/O would stall every other
        concurrent memory write for its duration. Pinned behaviourally by
        thread identity rather than by a comment, so a later leaf that
        re-inlines the call fails here instead of silently reintroducing the
        stall.
        """
        import threading

        _mm_configure_project_root(service, tmp_path)
        loop_thread = threading.get_ident()
        filer_threads = []

        def _fake_filer(project_root, *, project_id, agent_id, keys):
            filer_threads.append(threading.get_ident())
            return 'esc-x-1'

        crossing = MagicMock()
        crossing.record = MagicMock(return_value=True)
        service._metadata_storm_detector = crossing

        with patch.object(memory_service, 'file_unknown_key_storm_escalation', _fake_filer):
            await _mm_write(service, entry_point, metadata={'drifting_key': 1})

        assert filer_threads, 'the filer must still be called'
        assert filer_threads[0] != loop_thread

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_no_storm_no_escalation(self, service, entry_point, tmp_path):
        # Configured root, so this pins the DETECTOR gate rather than passing
        # vacuously on the unconfigured-project_root branch (see the helper).
        _mm_configure_project_root(service, tmp_path)
        with patch.object(memory_service, 'file_unknown_key_storm_escalation') as filer:
            await _mm_write(service, entry_point, metadata={'drifting_key': 1})
        filer.assert_not_called()

    @pytest.mark.asyncio
    async def test_detector_is_built_once_per_service(self, service):
        """Process-lifetime state: counts survive across writes.

        A detector rebuilt per write would reset its window every time and
        could never reach the threshold — the storm escape would be dead code
        that still looked wired up.
        """
        from fused_memory.services.memory_metadata_census import UnknownKeyStormDetector

        assert isinstance(service._metadata_storm_detector, UnknownKeyStormDetector)
        before = service._metadata_storm_detector
        await _mm_write(service, 'add_memory', metadata={'a_novel_key': 1})
        assert service._metadata_storm_detector is before

    @pytest.mark.asyncio
    async def test_enforce_flag_is_read_per_call_not_cached(self, service):
        """A config reload must take effect on the NEXT write.

        Caching the flag at __init__ would make the red-tier restart
        requirement worse than documented: even a restart-free reload path
        that did land the value would be ignored.
        """
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        await _mm_write(service, 'add_memory', metadata={'topic': 'bad_slug'})
        service.config.memory_metadata.enforce = True
        with pytest.raises(MemoryMetadataValidationError):
            await _mm_write(service, 'add_memory', metadata={'topic': 'bad_slug'})


#: A pre-image that is FATAL-invalid under the vocabulary as it sits.
#:
#: `eval_worktree_plan_tools_missing` is not invented — it is the snake_case
#: topic the live `dark_factory` canonical record carried, and
#: `sweep_toolcall_xml_leak.py` enumerates the classes of legacy record that
#: are fatal-invalid today (unknown `kind`, malformed `supersedes`, non-bool
#: `canonical`). Records like this exist; the update seam has to be able to
#: re-tag them.
_MM_LEGACY_INVALID_PRE_IMAGE = {
    **DEFAULT_POINT_PAYLOAD,
    'topic': 'eval_worktree_plan_tools_missing',
}


class TestUpdateMemoryValidatesTheDeltaNotTheCorpus:
    """A patch is judged on what it CHANGES, never on the record at rest.

    Task 3523. Wiring the seam into `update_memory` without this rule would
    make `enforce` start re-validating records at rest on every patch —
    silently contradicting a model the codebase both states in prose and
    MEASURES against. `_check_canonical_uniqueness`'s docstring and PRD §9
    leaf ε's 2026-08-04 amendment both say "`enforce` rejects WRITES and
    never re-validates the corpus", and quantify the flip's blast radius
    (~20 → ~19 false rejections/week) on exactly that basis; task 3626's
    flip decision rests on that number.

    The three cases below draw the line from both sides, which is the point:
    a pre-existing violation the patch did not cause is not this write's
    problem, but a violation the patch DOES cause is — including one that
    emerges from the combination and appears in neither the pre-image nor the
    patch keys alone.
    """

    _POINT = 'point-1'

    @staticmethod
    def _stage(service, payload):
        service.mem0.get_point_by_id = AsyncMock(return_value=dict(payload))

    @pytest.mark.asyncio
    async def test_patching_an_unrelated_key_is_not_judged_on_the_pre_image(
        self, service, caplog
    ):
        """The load-bearing case: routine re-tagging of a legacy record.

        Without delta scoping this raises, and `enforce` becomes an outage
        for exactly the records that most need re-tagging — including for
        `retro_stamp_topics.py`, the in-repo bulk re-tagger that actually
        drives this arm (one metadata-only patch per legacy record).
        """
        service.config.memory_metadata.enforce = True
        self._stage(service, _MM_LEGACY_INVALID_PRE_IMAGE)
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)

        await service.update_memory(
            memory_id=self._POINT, project_id='dark_factory',
            metadata_patch={'x_note': 'hi'},
        )

        service.mem0.set_payload.assert_awaited_once()
        # Empty, not merely "no invalid_topic_slug": re-censusing a
        # pre-existing violation on every patch would inflate the census
        # stream the flip is measured from, and would trip false unknown-key
        # storms on a record whose long-tail keys were already counted once.
        assert _mm_census_codes(caplog) == []

    @pytest.mark.asyncio
    async def test_a_violation_the_patch_itself_introduces_is_rejected(self, service):
        """The other side of the line — delta scoping is not a blanket pass."""
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        service.config.memory_metadata.enforce = True
        self._stage(service, _MM_LEGACY_INVALID_PRE_IMAGE)

        with pytest.raises(MemoryMetadataValidationError) as excinfo:
            await service.update_memory(
                memory_id=self._POINT, project_id='dark_factory',
                metadata_patch={'topic': 'Not A Slug'},
            )

        assert 'invalid_topic_slug' in {v.code for v in excinfo.value.violations}
        service.mem0.set_payload.assert_not_called()
        service.mem0.overwrite_payload.assert_not_called()
        service.mem0.delete_payload.assert_not_called()
        service.mem0.update.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_violation_that_emerges_from_the_combination_is_rejected(
        self, service
    ):
        """NEW is judged on the effective post-image, not on the patch keys.

        Neither half shows this violation alone: the pre-image is clean
        (`canonical` with a valid `topic`) and the delta names only `topic`.
        `canonical_without_topic` exists only in the record the write would
        leave behind — so a rule that diffed the PATCH against the vocabulary
        instead of the post-image against the pre-image would admit it.
        """
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        service.config.memory_metadata.enforce = True
        self._stage(service, {
            **DEFAULT_POINT_PAYLOAD, 'topic': 'a-good-slug', 'canonical': True,
        })

        with pytest.raises(MemoryMetadataValidationError) as excinfo:
            await service.update_memory(
                memory_id=self._POINT, project_id='dark_factory',
                metadata_delete_keys=['topic'],
            )

        assert 'canonical_without_topic' in {v.code for v in excinfo.value.violations}
        service.mem0.delete_payload.assert_not_called()

    @staticmethod
    def _stage_with_parent(service, pre_image, lookups):
        """Route the record's own id to *pre_image*; every other id is DEAD.

        The §5(c) existence check and leaf δ's parent lookup share ONE
        backend primitive (`get_memory_by_id` → `mem0.get_point_by_id`), so a
        flat `AsyncMock(return_value=None)` would fail the existence check and
        never reach the seam. *lookups* records the ids in order, which is how
        these cases assert the round-trip COUNT and not merely the verdict.
        """
        async def _routed(point_id, scope, *args, **kwargs):
            lookups.append(point_id)
            return dict(pre_image) if point_id == 'point-1' else None

        service.mem0.get_point_by_id = _routed

    @pytest.mark.asyncio
    async def test_a_dead_pre_existing_parent_is_not_this_writes_problem(
        self, service, caplog
    ):
        """Liveness is delta-scoped too — at its own gate, not by subtraction.

        The `(key, code)` subtraction cannot reach this rule: its baseline set
        comes from the PURE `validate_memory_metadata`, which structurally
        cannot emit `dead_parent_id` / `parent_id_liveness_unavailable`, so
        both codes would survive EVERY patch of a record carrying a
        `parent_id` — including one that never mentions it. That would make a
        record whose parent was since deleted permanently un-patchable under
        `enforce` (and census a line per patch under the shipped warn mode):
        corpus re-validation, the exact failure this class exists to prevent,
        reintroduced through the one rule the subtraction is blind to.
        """
        service.config.memory_metadata.enforce = True
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        lookups: list[str] = []
        self._stage_with_parent(
            service, {**DEFAULT_POINT_PAYLOAD, 'parent_id': _MM_UUID}, lookups,
        )

        await service.update_memory(
            memory_id=self._POINT, project_id='dark_factory',
            metadata_patch={'x_note': 'hi'},
        )

        service.mem0.set_payload.assert_awaited_once()
        assert _mm_census_codes(caplog) == []
        # Exactly ONE read — the existence check. The parent was never probed,
        # which is also ε's contracted zero-extra-round-trips property holding
        # for a patch that asserts no parent.
        assert lookups == [self._POINT]

    @pytest.mark.asyncio
    async def test_a_parent_id_this_write_asserts_still_fails_closed(self, service):
        """Delta scoping is not a liveness exemption.

        The other side of the same line: a write that ASSERTS a parent — a new
        one, or a different one — is answerable for it, pays the round-trip
        and still fails closed under `enforce`. INV-3 read literally.
        """
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        service.config.memory_metadata.enforce = True
        other_parent = '9c5b94b1-35ad-49bb-b118-8e8fc24abf80'
        lookups: list[str] = []
        self._stage_with_parent(
            service, {**DEFAULT_POINT_PAYLOAD, 'parent_id': _MM_UUID}, lookups,
        )

        with pytest.raises(MemoryMetadataValidationError) as excinfo:
            await service.update_memory(
                memory_id=self._POINT, project_id='dark_factory',
                metadata_patch={'parent_id': other_parent},
            )

        assert 'dead_parent_id' in {v.code for v in excinfo.value.violations}
        assert lookups == [self._POINT, other_parent]
        service.mem0.set_payload.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_combined_content_and_patch_rejection_writes_nothing(
        self, service
    ):
        """The widest-blast-radius arm, pinned for rejection ORDERING.

        Every other case here drives a metadata-only route, so their
        `mem0.update.assert_not_called()` passes vacuously — no content was
        ever supplied. This one supplies it: the content arm rebuilds the
        point payload from scratch, so a rejection that landed AFTER the
        write is the one that could leave a record carrying new text with
        stale metadata. The seam sits before `scope` and every journaled
        backend call precisely so that cannot happen.
        """
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        service.config.memory_metadata.enforce = True
        self._stage(service, _MM_LEGACY_INVALID_PRE_IMAGE)
        journal = _mm_install_journal(service)

        with pytest.raises(MemoryMetadataValidationError) as excinfo:
            await service.update_memory(
                memory_id=self._POINT, project_id='dark_factory',
                content='new text',
                metadata_patch={'topic': 'Not A Slug'},
            )

        assert 'invalid_topic_slug' in {v.code for v in excinfo.value.violations}
        service.mem0.update.assert_not_called()
        journal.log_mem0_intent.assert_not_called()
        journal.log_write_op.assert_not_called()


class TestCanonicalUniquenessAtSeam:
    """<=1 canonical memory per (project, topic) — the live INV-3 re-check.

    Task 3198 (leaf ε). This is the only half of `canonical` that needs
    live store state, so it lives at the async seam rather than in the
    pure validator. Every case runs against BOTH entry points: D8/§2 pin
    enforcement here precisely so `add_system_record` cannot bypass it.
    """

    _TOPIC = 'some-topic'
    _INCUMBENT = 'incumbent-uuid-1'

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_second_canonical_is_rejected_and_names_the_incumbent(
        self, service, entry_point
    ):
        """V1: the incumbent is NAMED, not merely counted.

        A bare "a canonical already exists" would leave the operator with
        nothing to go look at; naming the id is the contract-fixed
        obligation, and the reason the seam scrolls after counting.
        """
        from fused_memory.memory_metadata import CanonicalUniquenessViolation

        service.config.memory_metadata.enforce = True
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        with pytest.raises(CanonicalUniquenessViolation) as excinfo:
            await _mm_write(
                service, entry_point,
                metadata={'topic': self._TOPIC, 'canonical': True},
            )
        assert self._INCUMBENT in str(excinfo.value)
        assert excinfo.value.incumbent_id == self._INCUMBENT
        assert excinfo.value.topic == self._TOPIC
        assert excinfo.value.project_id == 'dark_factory'

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_rejection_happens_before_any_persistence(self, service, entry_point):
        """Nothing may reach the backend once the write is doomed."""
        from fused_memory.memory_metadata import CanonicalUniquenessViolation

        service.config.memory_metadata.enforce = True
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        with pytest.raises(CanonicalUniquenessViolation):
            await _mm_write(
                service, entry_point,
                metadata={'topic': self._TOPIC, 'canonical': True},
            )
        _mm_backend_mock(service, entry_point).assert_not_called()

    @pytest.mark.asyncio
    async def test_rejection_leaves_no_pending_mem0_intent(self, service):
        """A rejected write must leave nothing for `recover_mem0_intents`.

        The write-ahead intent is logged before the backend call, so a
        check that ran too late would reject the write and STILL leave a
        pending intent that recovery would later replay — resurrecting
        precisely the duplicate canonical this rule forbids.
        """
        from fused_memory.memory_metadata import CanonicalUniquenessViolation

        service.config.memory_metadata.enforce = True
        journal = _mm_install_journal(service)
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        with pytest.raises(CanonicalUniquenessViolation):
            await _mm_write(
                service, 'add_memory',
                metadata={'topic': self._TOPIC, 'canonical': True},
            )
        journal.log_mem0_intent.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_uniqueness_is_scoped_to_project_and_topic(self, service, entry_point):
        """INV-3 scoping is exact: the key is (project, topic), not global.

        A filter missing `canonical` would count every memory in the
        topic; one missing `topic` would make the rule global and reject
        the SECOND canonical anywhere. Both would pass a laxer assertion
        that only checked that a count happened.
        """
        from fused_memory.memory_metadata import CanonicalUniquenessViolation

        service.config.memory_metadata.enforce = True
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        with pytest.raises(CanonicalUniquenessViolation):
            await _mm_write(
                service, entry_point,
                metadata={'topic': self._TOPIC, 'canonical': True},
            )

        expected_filters = {'topic': self._TOPIC, 'canonical': True}

        service.mem0.count_by_metadata.assert_awaited_once()
        call = service.mem0.count_by_metadata.await_args
        filters = call.kwargs.get('filters', call.args[1] if len(call.args) > 1 else None)
        assert filters == expected_filters
        scope = call.kwargs.get('scope', call.args[0] if call.args else None)
        assert 'dark_factory' in str(scope), f'the count must be project-scoped, got {scope!r}'

        # The follow-up scroll must be scoped IDENTICALLY and bounded.
        # Unasserted, a regression that dropped `canonical` from these
        # filters would name a non-canonical record as the incumbent, and
        # one that dropped the limit would scroll the 1000-row default on
        # the failing path — both stay green against the stub, which
        # returns the same record no matter what it is asked for.
        service.mem0.scroll_by_metadata.assert_awaited_once()
        scroll = service.mem0.scroll_by_metadata.await_args
        scroll_filters = scroll.kwargs.get(
            'filters', scroll.args[1] if len(scroll.args) > 1 else None
        )
        assert scroll_filters == expected_filters
        scroll_scope = scroll.kwargs.get('scope', scroll.args[0] if scroll.args else None)
        assert 'dark_factory' in str(scroll_scope), (
            f'the scroll must be project-scoped, got {scroll_scope!r}'
        )
        scroll_limit = scroll.kwargs.get(
            'limit', scroll.args[2] if len(scroll.args) > 2 else None
        )
        assert scroll_limit == 1, (
            f'the incumbent lookup needs exactly one row, got limit={scroll_limit!r}'
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_first_canonical_for_a_topic_succeeds(self, service, entry_point):
        """POSITIVE CONTROL — without it the assert_not_called cases above
        cannot distinguish "correctly rejected" from "this branch is dead".

        The fixture default is count=0, i.e. no incumbent.
        """
        service.config.memory_metadata.enforce = True
        journal = _mm_install_journal(service)

        await _mm_write(
            service, entry_point,
            metadata={'topic': self._TOPIC, 'canonical': True},
        )
        meta = _mm_backend_meta(service, entry_point)
        assert meta['canonical'] is True
        assert meta['topic'] == self._TOPIC
        if entry_point == 'add_memory':
            journal.log_mem0_intent.assert_called()

    # -- shipped default: warn, do not reject -----------------------------

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_warn_mode_censuses_but_does_not_reject(
        self, service, entry_point, caplog
    ):
        """THE regression that protects the live fleet.

        Uniqueness must honour the same `enforce` flag every sibling fatal
        check honours. The one real `canonical: true` record in
        dark_factory carries topic `eval_worktree_plan_tools_missing`
        (snake_case), so a shipped-on enforce would start rejecting
        canonical writes against a corpus leaf θ has not normalized yet --
        exactly the census-refuted-premise outage the warn default exists
        to prevent.
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        assert service.config.memory_metadata.enforce is False, 'warn is the shipped default'
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        await _mm_write(
            service, entry_point,
            metadata={'topic': self._TOPIC, 'canonical': True},
        )

        _mm_backend_mock(service, entry_point).assert_awaited_once()
        assert 'canonical_uniqueness_violation' in _mm_census_codes(caplog)

    @pytest.mark.asyncio
    async def test_enforce_is_read_per_call_not_captured(self, service):
        """A config edit must take effect on the NEXT write."""
        from fused_memory.memory_metadata import CanonicalUniquenessViolation

        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)
        meta = {'topic': self._TOPIC, 'canonical': True}

        await _mm_write(service, 'add_memory', metadata=dict(meta))
        service.config.memory_metadata.enforce = True
        with pytest.raises(CanonicalUniquenessViolation):
            await _mm_write(service, 'add_memory', metadata=dict(meta))

    # -- no wasted I/O on the ordinary path --------------------------------

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    @pytest.mark.parametrize(
        ('metadata', 'expected_code'),
        [
            ({'topic': 'some-topic'}, None),
            ({'kind': 'cycle_summary'}, None),
            ({'canonical': False, 'topic': 'some-topic'}, None),
            ({'canonical': True}, 'canonical_without_topic'),
            ({'canonical': True, 'topic': 'bad_slug'}, 'invalid_topic_slug'),
        ],
    )
    async def test_no_round_trip_on_the_ordinary_path(
        self, service, entry_point, metadata, expected_code, caplog
    ):
        """The guards must short-circuit BEFORE any await.

        The last two cases also assert their census code, so "no query
        issued" is proven to be the guard working rather than the whole
        check being dead — an assertion that would otherwise pass just as
        happily against a deleted feature.
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        await _mm_write(service, entry_point, metadata=dict(metadata))

        service.mem0.count_by_metadata.assert_not_awaited()
        if expected_code is not None:
            assert expected_code in _mm_census_codes(caplog)

    # -- race resilience ---------------------------------------------------

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_count_scroll_race_still_yields_a_structured_rejection(
        self, service, entry_point
    ):
        """Count says 1, scroll comes back empty (concurrent delete).

        The rejection must survive with a sentinel id rather than dying on
        `records[0]` — an IndexError on the live write path would turn a
        clean policy rejection into an unhandled crash.
        """
        from fused_memory.memory_metadata import CanonicalUniquenessViolation

        service.config.memory_metadata.enforce = True
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)
        service.mem0.scroll_by_metadata = AsyncMock(return_value=[])

        with pytest.raises(CanonicalUniquenessViolation) as excinfo:
            await _mm_write(
                service, entry_point,
                metadata={'topic': self._TOPIC, 'canonical': True},
            )
        assert excinfo.value.topic == self._TOPIC
        assert excinfo.value.incumbent_id  # a sentinel, never empty or absent

    # -- the probe itself failing ------------------------------------------

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    @pytest.mark.parametrize('failing_probe', ['count', 'scroll'])
    async def test_probe_outage_does_not_fail_the_write_in_warn_mode(
        self, service, entry_point, failing_probe, caplog
    ):
        """A Qdrant blip must not fail an otherwise-valid canonical write.

        Both probes hit Qdrant and `count_by_metadata` PROPAGATES a read
        timeout by contract, so without handling, an unrelated Mem0 outage
        turns a valid write into an error at the MCP boundary — under the
        SHIPPED default, whose documented contract is "census the
        violation and let the write proceed". Worse, this seam runs before
        store routing, so it could fail a Graphiti-primary write that
        never touches Mem0 at all.
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        assert service.config.memory_metadata.enforce is False, 'warn is the shipped default'
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)
        getattr(service.mem0, f'{failing_probe}_by_metadata').side_effect = TimeoutError(
            'qdrant read timed out'
        )

        await _mm_write(
            service, entry_point,
            metadata={'topic': self._TOPIC, 'canonical': True},
        )

        _mm_backend_mock(service, entry_point).assert_awaited_once()
        codes = _mm_census_codes(caplog)
        assert 'canonical_uniqueness_check_unavailable' in codes, (
            'degradation must be LOUD — a swallowed probe failure is '
            'indistinguishable from a clean uniqueness check'
        )
        # It must NOT claim a duplicate it never observed.
        assert 'canonical_uniqueness_violation' not in codes

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    @pytest.mark.parametrize('failing_probe', ['count', 'scroll'])
    async def test_probe_outage_fails_closed_under_enforce(
        self, service, entry_point, failing_probe, caplog
    ):
        """Under enforce the operator asked for the invariant to HOLD.

        Admitting a canonical whose uniqueness could not be verified would
        be the silent fail-soft the house norm forbids. The real backend
        error surfaces as itself rather than as a
        CanonicalUniquenessViolation — "the store was unreachable" and "a
        duplicate exists" are different facts.
        """
        from fused_memory.memory_metadata import CanonicalUniquenessViolation

        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        service.config.memory_metadata.enforce = True
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)
        getattr(service.mem0, f'{failing_probe}_by_metadata').side_effect = TimeoutError(
            'qdrant read timed out'
        )

        with pytest.raises(TimeoutError) as excinfo:
            await _mm_write(
                service, entry_point,
                metadata={'topic': self._TOPIC, 'canonical': True},
            )
        assert not isinstance(excinfo.value, CanonicalUniquenessViolation)
        _mm_backend_mock(service, entry_point).assert_not_called()
        assert 'canonical_uniqueness_check_unavailable' in _mm_census_codes(caplog)

    # -- scope: closed by the routing refusal (task 3508) -------------------

    @pytest.mark.asyncio
    async def test_graphiti_only_canonical_is_refused_and_never_probes(
        self, service, caplog
    ):
        """The scope limit is CLOSED, and the probe is no longer spent on it.

        REWRITTEN, not deleted (task 3508): this test used to pin that the
        probe IS issued for a Graphiti-primary write and that the write is
        then ADMITTED. Both are now false, but the scope still needs a pin
        — it is just a different fact.

        The decisive fact, measured rather than inferred: on a write that
        reaches only Graphiti the metadata is DISCARDED, not merely
        uncounted — so `canonical`/`topic` are never stored, unreadable by
        pick_survivor and uncountable by this very probe, both of which
        read Mem0. (The graphiti_core measurement behind that is
        single-homed in `check_canonical_routing`'s docstring.) Admitting
        such a write would silently destroy the caller's assertion, so the
        seam refuses it instead (canonical_on_non_mem0_write).

        The probe is therefore SKIPPED: it could only ever return 0 on a
        write that is already doomed, and the seam promises the ordinary
        path issues zero wasted round-trips.

        Note the flag: this test runs in WARN mode, the shipped default,
        where "refused" means censused-and-still-written. The refusal only
        stops the write once `enforce` is on (task 3626).
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        service.config.memory_metadata.enforce = False
        # No Mem0 twin: exactly the state a Graphiti-only canonical leaves.
        service.mem0.count_by_metadata = AsyncMock(return_value=0)

        await _mm_write(
            service, 'add_memory',
            metadata={'topic': self._TOPIC, 'canonical': True},
            category='decisions_and_rationale',
        )

        codes = _mm_census_codes(caplog)
        # Refused at the seam for being unstorable...
        assert 'canonical_on_non_mem0_write' in codes
        # ...so the uniqueness probe is never issued. No second census line
        # either: reporting the one defect twice would render it as two.
        service.mem0.count_by_metadata.assert_not_awaited()
        assert 'canonical_uniqueness_violation' not in codes

    @pytest.mark.asyncio
    async def test_dual_write_canonical_is_rejected_when_a_mem0_twin_exists(
        self, service
    ):
        """POSITIVE CONTROL for the test above, RE-POINTED at dual_write.

        Without a control, "no probe for decisions_and_rationale" could not
        distinguish the routing refusal from the check simply being dead
        for Graphiti-primary categories.

        Re-pointed from dual_write=False to True (task 3508) because that
        is the state which genuinely makes such a write Mem0-reaching — and
        that makes this a strictly BETTER control than the one it replaces.
        It now pins the load-bearing property: the predicate is the routing
        OUTCOME, not category membership. A later reader who "simplifies"
        `reaches_mem0` to `resolved_category in MEM0_PRIMARY` would break
        dual_write silently, refusing canonical writes that do land in Mem0
        and are perfectly enforceable — this test is what stops that.
        """
        from fused_memory.memory_metadata import CanonicalUniquenessViolation

        service.config.memory_metadata.enforce = True
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        with pytest.raises(CanonicalUniquenessViolation):
            await _mm_write(
                service, 'add_memory',
                metadata={'topic': self._TOPIC, 'canonical': True},
                category='decisions_and_rationale',
                dual_write=True,
            )
        # The probe RAN — this write really does reach Mem0.
        service.mem0.count_by_metadata.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_no_probe_and_no_new_code_on_a_graphiti_only_ordinary_write(
        self, service, caplog
    ):
        """GUARD: the ordinary Graphiti-primary path is unregressed.

        `test_no_round_trip_on_the_ordinary_path` covers the Mem0-primary
        category only, so without this a change that made EVERY
        Graphiti-primary write pay a round-trip — or censused every one of
        them as a routing violation — would go unnoticed. Non-canonical
        writes are the overwhelming majority; they must be untouched.
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        await _mm_write(
            service, 'add_memory',
            metadata={'topic': self._TOPIC},
            category='decisions_and_rationale',
        )

        service.mem0.count_by_metadata.assert_not_awaited()
        assert 'canonical_on_non_mem0_write' not in _mm_census_codes(caplog)


class TestCanonicalRoutingAtSeam:
    """`canonical: True` on a write that cannot reach Mem0 (task 3508).

    The seam half of `check_canonical_routing`. Every case drives a REAL
    write through `_mm_write` rather than calling the rule directly, so
    what is pinned is the wiring — that the seam computes `reaches_mem0`
    and consults the rule — not the rule, which
    `TestCanonicalRoutingRule` (tests/test_memory_metadata.py) already
    owns.

    The predicate is "will this land in Mem0", NOT "is the category
    Mem0-primary": `dual_write=True` routes a Graphiti-primary category
    into Mem0 too, where `canonical` genuinely IS stored and IS
    enforceable. The CONTROL cases below exist so a later reader
    cannot collapse the entry points onto one expression.
    """

    _TOPIC = 'some-topic'
    _CODE = 'canonical_on_non_mem0_write'
    _GRAPHITI_PRIMARY = 'decisions_and_rationale'

    @pytest.mark.asyncio
    async def test_warn_mode_censuses_and_lets_the_write_through(self, service, caplog):
        """Warn mode's contract is census-and-proceed, not reject.

        This is the SHIPPED default (`enforce = False`), so it is the
        behaviour the live fleet actually gets: the new rule is inert on
        the write path until task 3626's measured flip. A version that
        raised here would be an outage on the day it landed.

        BOTH halves are asserted, not just the census. "Proceeds" verified
        only by the absence of a raise would still pass if a regression
        censused correctly and then silently dropped the write (say, an
        early `return` added after `emit_schema_warnings`) — and on this,
        the shipped path, the proceed half is the more valuable one. The
        category is Graphiti-primary, so the durable-queue enqueue IS the
        write.
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        assert service.config.memory_metadata.enforce is False

        await _mm_write(
            service, 'add_memory',
            metadata={'topic': self._TOPIC, 'canonical': True},
            category=self._GRAPHITI_PRIMARY,
        )

        assert self._CODE in _mm_census_codes(caplog)
        service.durable_queue.enqueue.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_enforce_mode_rejects_with_the_shape_error_not_the_uniqueness_one(
        self, service
    ):
        """The two rejection contracts must stay distinguishable by `except`.

        `CanonicalUniquenessViolation`'s contracted message asserts a NAMED
        incumbent exists — a fact this check never observes. "You asserted
        canonical where it cannot be stored" and "a duplicate already
        exists" are different facts, and the PRD contract-fixes the two as
        siblings, not subclasses, for exactly that reason.
        """
        from fused_memory.memory_metadata import (
            CanonicalUniquenessViolation,
            MemoryMetadataValidationError,
        )

        service.config.memory_metadata.enforce = True

        with pytest.raises(MemoryMetadataValidationError) as excinfo:
            await _mm_write(
                service, 'add_memory',
                metadata={'topic': self._TOPIC, 'canonical': True},
                category=self._GRAPHITI_PRIMARY,
            )
        assert self._CODE in {v.code for v in excinfo.value.violations}
        assert not isinstance(excinfo.value, CanonicalUniquenessViolation)

    @pytest.mark.asyncio
    async def test_rejection_happens_before_any_persistence(self, service):
        """Nothing may reach either store once the write is doomed.

        Mirrors `TestCanonicalUniquenessAtSeam`'s test of the same name.
        Both halves matter: a Mem0 call would persist the record the
        rejection just refused, and a Graphiti enqueue would durably
        commit the twin whose missing metadata is the entire defect.
        """
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        service.config.memory_metadata.enforce = True
        journal = _mm_install_journal(service)

        with pytest.raises(MemoryMetadataValidationError):
            await _mm_write(
                service, 'add_memory',
                metadata={'topic': self._TOPIC, 'canonical': True},
                category=self._GRAPHITI_PRIMARY,
            )
        # `assert_not_awaited` on all three, not `assert_not_called`: all are
        # AsyncMocks awaited in production, and the task-525 house convention
        # (enforced by test_check_asyncmock_assertion_style) forbids mixing
        # the two styles within one function.
        service.mem0.add.assert_not_awaited()
        service.durable_queue.enqueue.assert_not_awaited()
        journal.log_mem0_intent.assert_not_awaited()

    # -- controls: the code must not fire everywhere ------------------------

    @pytest.mark.asyncio
    @pytest.mark.parametrize('enforce', [False, True])
    async def test_a_mem0_primary_write_is_untouched(self, service, caplog, enforce):
        """CONTROL. Without it, "the code fires" cannot be told apart from
        "the code always fires".

        `observations_and_summaries` is Mem0-primary, so the marker IS
        stored and IS enforceable — the live uniqueness probe owns that
        case and this rule must stay silent, under EITHER flag.
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        service.config.memory_metadata.enforce = enforce

        await _mm_write(
            service, 'add_memory',
            metadata={'topic': self._TOPIC, 'canonical': True},
        )

        assert self._CODE not in _mm_census_codes(caplog)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('enforce', [False, True])
    @pytest.mark.parametrize('entry_point', _MM_MEM0_ONLY_ENTRY_POINTS)
    async def test_mem0_only_entry_points_are_untouched_even_for_a_graphiti_category(
        self, service, caplog, entry_point, enforce
    ):
        """CONTROL, and a deliberate pin of the ENTRY-POINT ASYMMETRY.

        `add_system_record` never routes to Graphiti, and `update_memory`
        amends a record that already lives in Mem0; on both, `category` is
        a metadata TAG, never a routing input. So their canonical markers
        are always stored, and they pass `reaches_mem0=True` rather than
        recomputing add_memory's expression — which would refuse a valid
        record on nothing but its tag.
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        service.config.memory_metadata.enforce = enforce

        await _mm_write(
            service, entry_point,
            metadata={'topic': self._TOPIC, 'canonical': True},
            category=self._GRAPHITI_PRIMARY,
        )

        assert self._CODE not in _mm_census_codes(caplog)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_MEM0_ONLY_ENTRY_POINTS)
    async def test_mem0_only_entry_points_still_probe_a_graphiti_tagged_canonical(
        self, service, entry_point
    ):
        """POSITIVE CONTROL for the case above.

        Without it, "no routing code" could not be told apart from "the
        uniqueness probe was skipped too" — guard 4's early return would
        make both invisible. On `update_memory` the probe is reachable
        because `_MM_UPDATE_PRE_IMAGE` holds no claim, so guard 3 is inert.
        """
        from fused_memory.memory_metadata import CanonicalUniquenessViolation

        service.config.memory_metadata.enforce = True
        _mm_set_canonical_incumbent(service, 'incumbent-uuid-1', topic=self._TOPIC)

        with pytest.raises(CanonicalUniquenessViolation):
            await _mm_write(
                service, entry_point,
                metadata={'topic': self._TOPIC, 'canonical': True},
                category=self._GRAPHITI_PRIMARY,
            )
        service.mem0.count_by_metadata.assert_awaited_once()


class TestCanonicalClaimChangeOnTheUpdatePath:
    """The probe fires only on a NEW claim — so a record is never its OWN incumbent.

    Task 3523. Wiring leaf ε's uniqueness re-check into `update_memory` raises
    a question the add paths never face: the record being patched may ALREADY
    hold the claim, and it is in the store, so a naive probe counts it and
    rejects the record against itself.

    Gating on the claim CHANGING dissolves that structurally rather than
    patching around it. A probe is issued only when the write is ACQUIRING a
    `(canonical, topic)` claim the record does not already hold — and a record
    that does not yet hold the claim in the store cannot appear in the
    store-side count. So no `exclude_id` is needed, and none should be added:
    it would cost an extra round-trip on every canonical patch, need
    `limit=2` to filter self out of the scroll, and risk over-excluding a real
    duplicate.

    It also preserves ε's contracted "ordinary writes issue ZERO extra
    round-trips": re-asserting a claim the record already holds is a no-op,
    and no-ops must not pay for I/O.
    """

    _TOPIC = 'some-topic'
    _INCUMBENT = 'incumbent-uuid-1'
    _POINT = 'point-1'

    @staticmethod
    def _stage(service, custom):
        service.mem0.get_point_by_id = AsyncMock(
            return_value={**DEFAULT_POINT_PAYLOAD, **custom}
        )

    @staticmethod
    def _assert_no_probe(service):
        """Neither half of the two-round-trip probe may have been spent."""
        service.mem0.count_by_metadata.assert_not_called()
        service.mem0.scroll_by_metadata.assert_not_called()

    @pytest.mark.asyncio
    async def test_reasserting_a_held_claim_issues_no_probe(self, service):
        """THE self-incumbency case, stated as the no-op it is.

        A foreign incumbent is staged, so a probe that ran WOULD find one —
        without that staging this would pass for the wrong reason.
        """
        service.config.memory_metadata.enforce = True
        self._stage(service, {'topic': self._TOPIC, 'canonical': True})
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        await service.update_memory(
            memory_id=self._POINT, project_id='dark_factory',
            metadata_patch={'canonical': True},
        )

        service.mem0.set_payload.assert_awaited_once()
        self._assert_no_probe(service)

    @pytest.mark.asyncio
    async def test_patching_an_unrelated_key_on_a_canonical_record_issues_no_probe(
        self, service
    ):
        """ε's zero-extra-round-trips property, on the update path.

        Every patch to an already-canonical record would otherwise pay a
        Qdrant count it can only ever answer with "yes, itself".
        """
        service.config.memory_metadata.enforce = True
        self._stage(service, {'topic': self._TOPIC, 'canonical': True})
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        await service.update_memory(
            memory_id=self._POINT, project_id='dark_factory',
            metadata_patch={'x_note': 'hi'},
        )

        service.mem0.set_payload.assert_awaited_once()
        self._assert_no_probe(service)

    @pytest.mark.asyncio
    async def test_acquiring_the_claim_does_probe_and_names_the_incumbent(
        self, service
    ):
        """POSITIVE CONTROL — without it the two `assert_not_called`s above
        cannot distinguish "correctly gated" from "the check is dead on this
        path".

        The pre-image carries the topic but NOT `canonical`, so this write is
        genuinely acquiring a claim it does not hold.
        """
        from fused_memory.memory_metadata import CanonicalUniquenessViolation

        service.config.memory_metadata.enforce = True
        self._stage(service, {'topic': self._TOPIC})
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        with pytest.raises(CanonicalUniquenessViolation) as excinfo:
            await service.update_memory(
                memory_id=self._POINT, project_id='dark_factory',
                metadata_patch={'canonical': True},
            )

        assert excinfo.value.incumbent_id == self._INCUMBENT
        service.mem0.set_payload.assert_not_called()

    @pytest.mark.asyncio
    async def test_moving_the_claim_probes_the_new_topic(self, service):
        """A claim that MOVES is acquired at the destination.

        Asserted on the filters, not merely on "a probe happened": a gate
        that compared only `canonical` would see no change here and skip the
        check entirely, letting a canonical record be re-homed onto a topic
        that already has one.
        """
        service.config.memory_metadata.enforce = True
        self._stage(service, {'topic': self._TOPIC, 'canonical': True})

        await service.update_memory(
            memory_id=self._POINT, project_id='dark_factory',
            metadata_patch={'topic': 'other-topic'},
        )

        service.mem0.count_by_metadata.assert_awaited_once()
        call = service.mem0.count_by_metadata.await_args
        filters = call.kwargs.get('filters', call.args[1] if len(call.args) > 1 else None)
        assert filters == {'topic': 'other-topic', 'canonical': True}

    @pytest.mark.asyncio
    @pytest.mark.parametrize('held', [1, 1.0, 'true'])
    async def test_a_non_bool_canonical_pre_image_is_not_a_held_claim(
        self, service, held
    ):
        """A pre-image whose canonical is not the bool True does not hold the
        claim under the strict meaning, so patching it to True ACQUIRES the
        claim and must be probed.

        Guard 3's tuple equality `(1, t) == (True, t)` let int and float
        pre-images skip the probe; 'true' is the companion row.
        """
        from fused_memory.memory_metadata import CanonicalUniquenessViolation

        service.config.memory_metadata.enforce = True
        self._stage(service, {'topic': self._TOPIC, 'canonical': held})
        _mm_set_canonical_incumbent(service, self._INCUMBENT, topic=self._TOPIC)

        with pytest.raises(CanonicalUniquenessViolation) as excinfo:
            await service.update_memory(
                memory_id=self._POINT, project_id='dark_factory',
                metadata_patch={'canonical': True},
            )

        assert excinfo.value.incumbent_id == self._INCUMBENT
        service.mem0.count_by_metadata.assert_awaited_once()
        service.mem0.set_payload.assert_not_called()


class TestParentIdLivenessAtSeam:
    """Write-time `metadata.parent_id` LIVENESS (task 3197, leaf δ).

    Leaf β pinned `validate_memory_metadata` as pure-by-construction — it
    takes a dict and structurally cannot reach a store — and reserved
    liveness for this leaf "at the seam". So the lookup lives in
    `_apply_memory_metadata_validation`, and every case runs against BOTH
    entry points: D8/§2 pin enforcement at the SERVICE seam precisely so
    `add_system_record` cannot bypass it.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_live_parent_resolves_in_the_writes_own_project(
        self, service, entry_point
    ):
        """One lookup, keyed by the WRITE's project_id.

        Same-project scoping is structural, not a filter: `Scope` selects a
        per-project Qdrant collection, so passing the write's own project_id
        is what makes "same-project" true. A parent living in another
        project's collection must not satisfy this check.
        """
        service.mem0.get_point_by_id = AsyncMock(
            return_value=dict(DEFAULT_POINT_PAYLOAD)
        )

        await _mm_write(
            service, entry_point,
            metadata={'parent_id': _MM_UUID},
            project_id='dark_factory',
        )

        _mm_backend_mock(service, entry_point).assert_awaited_once()
        service.mem0.get_point_by_id.assert_awaited_once()
        args, _ = service.mem0.get_point_by_id.call_args
        assert args[0] == _MM_UUID
        assert args[1].project_id == 'dark_factory'

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_dead_parent_rejects_under_enforce_before_any_backend_call(
        self, service, entry_point
    ):
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        journal = _mm_install_journal(service)
        service.mem0.get_point_by_id = AsyncMock(return_value=None)
        service.config.memory_metadata.enforce = True

        with pytest.raises(MemoryMetadataValidationError) as excinfo:
            await _mm_write(service, entry_point, metadata={'parent_id': _MM_UUID})

        assert 'dead_parent_id' in {v.code for v in excinfo.value.violations}
        _mm_backend_mock(service, entry_point).assert_not_called()
        # Rejection ordering: no write-ahead intent may be journalled for a
        # write that never happened.
        journal.log_mem0_intent.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_dead_parent_censuses_and_proceeds_in_warn_mode(
        self, service, entry_point, caplog
    ):
        """Warn mode never blocks a write — it produces the data that makes a
        later `enforce` flip informed rather than blind."""
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        assert service.config.memory_metadata.enforce is False
        service.mem0.get_point_by_id = AsyncMock(return_value=None)

        await _mm_write(service, entry_point, metadata={'parent_id': _MM_UUID})

        _mm_backend_mock(service, entry_point).assert_awaited_once()
        assert 'dead_parent_id' in _mm_census_codes(caplog)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_no_parent_id_costs_no_round_trip(self, service, entry_point):
        """The common write path pays nothing.

        `parent_id` is absent from essentially every live record (leaf α
        measured it at zero corpus footprint), so a lookup on every write
        would be pure overhead on the hot path.
        """
        service.mem0.get_point_by_id = AsyncMock(
            return_value=dict(DEFAULT_POINT_PAYLOAD)
        )

        await _mm_write(service, entry_point, metadata={'topic': 'a-good-slug'})

        _mm_backend_mock(service, entry_point).assert_awaited_once()
        service.mem0.get_point_by_id.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_shape_invalid_parent_id_never_reaches_the_store(
        self, service, entry_point, caplog
    ):
        """Liveness fires only AFTER the shape check passes.

        No store could resolve 'not-a-uuid', so spending a round-trip on it
        would be waste — and censusing `dead_parent_id` for it would blame
        the wrong rule.
        """
        caplog.set_level(logging.WARNING, logger=_MM_CENSUS_LOGGER)
        service.mem0.get_point_by_id = AsyncMock(
            return_value=dict(DEFAULT_POINT_PAYLOAD)
        )

        await _mm_write(service, entry_point, metadata={'parent_id': 'not-a-uuid'})

        service.mem0.get_point_by_id.assert_not_awaited()
        codes = _mm_census_codes(caplog)
        assert 'invalid_parent_id_shape' in codes
        assert 'dead_parent_id' not in codes
        assert 'parent_id_liveness_unavailable' not in codes

    # -- lookup FAILURE is not the same fact as a dead parent -------------

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_lookup_failure_censuses_unavailable_not_dead_in_warn_mode(
        self, service, entry_point, caplog
    ):
        """A timed-out read must never be reported as a dead parent.

        `get_point_by_id` deliberately PROPAGATES a Qdrant read timeout
        rather than collapsing it into None, precisely so the two facts stay
        distinguishable; folding both into `dead_parent_id` would discard
        that at the seam and tell an operator a live parent is dead. Warn
        mode also keeps its promise: validation never blocks a write.
        """
        caplog.set_level(logging.WARNING)
        assert service.config.memory_metadata.enforce is False
        service.mem0.get_point_by_id = AsyncMock(
            side_effect=TimeoutError('qdrant read timeout')
        )

        await _mm_write(service, entry_point, metadata={'parent_id': _MM_UUID})

        _mm_backend_mock(service, entry_point).assert_awaited_once()
        codes = _mm_census_codes(caplog)
        assert 'parent_id_liveness_unavailable' in codes
        assert 'dead_parent_id' not in codes

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_lookup_failure_logs_the_raw_backend_cause(
        self, service, entry_point, caplog
    ):
        """The backend cause is degraded, not discarded.

        The census code says only "could not be checked"; without the
        exception type in the log an operator debugging a burst of
        `parent_id_liveness_unavailable` has nothing to correlate against.
        """
        caplog.set_level(logging.WARNING, logger='fused_memory.services.memory_service')
        service.mem0.get_point_by_id = AsyncMock(
            side_effect=TimeoutError('qdrant read timeout')
        )

        await _mm_write(service, entry_point, metadata={'parent_id': _MM_UUID})

        text = '\n'.join(r.getMessage() for r in caplog.records)
        assert 'TimeoutError' in text

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_lookup_failure_fails_closed_under_enforce(
        self, service, entry_point
    ):
        """INV-3: an actor that cannot corroborate must not act.

        Blast radius is confined to writes that actually carry `parent_id`
        — a population leaf α measured at zero live records — and only when
        `enforce` is on.
        """
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        service.mem0.get_point_by_id = AsyncMock(
            side_effect=TimeoutError('qdrant read timeout')
        )
        service.config.memory_metadata.enforce = True

        with pytest.raises(MemoryMetadataValidationError) as excinfo:
            await _mm_write(service, entry_point, metadata={'parent_id': _MM_UUID})

        codes = {v.code for v in excinfo.value.violations}
        assert 'parent_id_liveness_unavailable' in codes
        assert 'dead_parent_id' not in codes
        _mm_backend_mock(service, entry_point).assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_backend_exception_never_leaks_past_the_seam(
        self, service, entry_point
    ):
        """The MCP boundary must report the metadata contract, not a backend
        detail: a raw TimeoutError there reads as a transport fault an agent
        should retry, when the actual state is "this write was rejected"."""
        from fused_memory.memory_metadata import MemoryMetadataValidationError

        service.mem0.get_point_by_id = AsyncMock(
            side_effect=TimeoutError('qdrant read timeout')
        )
        service.config.memory_metadata.enforce = True

        with pytest.raises(MemoryMetadataValidationError) as excinfo:
            await _mm_write(service, entry_point, metadata={'parent_id': _MM_UUID})
        assert type(excinfo.value) is MemoryMetadataValidationError

    @pytest.mark.asyncio
    @pytest.mark.parametrize('entry_point', _MM_ENTRY_POINTS)
    async def test_non_timeout_backend_failure_takes_the_same_arm(
        self, service, entry_point, caplog
    ):
        """The mapping is "liveness is UNKNOWN", not "the timeout case".

        Special-casing TimeoutError would leave every other transport fault
        — a connection reset, a serialization error — falling through to
        whatever the raw exception did.
        """
        caplog.set_level(logging.WARNING)
        service.mem0.get_point_by_id = AsyncMock(
            side_effect=RuntimeError('qdrant transport blew up')
        )

        await _mm_write(service, entry_point, metadata={'parent_id': _MM_UUID})

        _mm_backend_mock(service, entry_point).assert_awaited_once()
        assert 'parent_id_liveness_unavailable' in _mm_census_codes(caplog)


# --- delete_memory parent-lifecycle gate (task 3197, leaf δ) ---------------
#
# PRD V3: "no operation may silently orphan a child or dangle a pointer it
# could have seen." The gate is UNCONDITIONAL — deliberately not behind
# `memory_metadata.enforce`, unlike the V1 shape checks — because it is a
# lifecycle safety gate, not a vocabulary check, and behind a default-off
# flag the orphan hole would stay open exactly as long as the flag stayed
# off.

# Full 36-char UUIDs, not readable handles: `delete_memory` validates id
# SHAPE (`require_full_uuid`, task 3132) above the store branch, so a short
# handle is refused before the child gate is ever reached — every id the
# cascade re-enters with has to be well-formed too.
def _dm_uuid(suffix: str) -> str:
    """Build a canonical UUID ending in *suffix* (<=12 hex chars)."""
    return f'00000000-0000-4000-8000-{suffix.rjust(12, "0")}'


_DM_PARENT = _dm_uuid('d001')
_DM_CHILD_A = _dm_uuid('d00a')
_DM_CHILD_B = _dm_uuid('d00b')


def _dm_children(svc, child_ids, *, count=None):
    """Report *child_ids* as children of whatever is being deleted.

    *count* defaults to ``len(child_ids)``; pass it explicitly to model a
    count/scroll DISAGREEMENT (a bounded scroll, or a concurrent write
    between the two reads).
    """
    svc.mem0.count_by_metadata = AsyncMock(
        return_value=len(child_ids) if count is None else count
    )
    svc.mem0.scroll_by_metadata = AsyncMock(
        return_value=[{'id': cid, 'metadata': {}} for cid in child_ids]
    )


def _dm_event_buffer(svc):
    buffer = MagicMock()
    buffer.push = AsyncMock()
    svc._event_buffer = buffer
    return buffer


def _dm_deleted_ids(svc):
    """Ids passed to the mem0 backend delete, in call order."""
    return [call.args[0] for call in svc.mem0.delete.call_args_list]


class TestDeleteMemoryChildRefusal:
    """`delete_memory` refuses to orphan children (task 3197, leaf δ)."""

    @pytest.mark.asyncio
    async def test_refuses_and_names_every_child(self, service):
        """The refusal is the task's user-observable signal.

        An agent that trips it at the MCP wire receives only
        `{'error': str(e), 'error_type': ...}`, so the ids have to be in
        the message, not merely on the exception object.
        """
        from fused_memory.memory_metadata import ParentHasChildrenError

        _dm_children(service, [_DM_CHILD_A, _DM_CHILD_B])

        with pytest.raises(ParentHasChildrenError) as excinfo:
            await service.delete_memory(
                memory_id=_DM_PARENT, store='mem0', project_id='test'
            )

        assert excinfo.value.child_ids == [_DM_CHILD_A, _DM_CHILD_B]
        text = str(excinfo.value)
        assert _DM_CHILD_A in text
        assert _DM_CHILD_B in text

    @pytest.mark.asyncio
    async def test_refusal_leaves_no_delete_no_journal_row_no_event(self, service):
        """A refused delete must leave no trace claiming a deletion happened.

        The gate therefore runs BEFORE the backend call, before
        `log_write_op` and before the `memory_deleted` event — a journal row
        or a reconciliation event for a delete that never happened would
        make downstream recon act on a record that is still there.
        """
        from fused_memory.memory_metadata import ParentHasChildrenError

        journal = _mm_install_journal(service)
        buffer = _dm_event_buffer(service)
        _dm_children(service, [_DM_CHILD_A])

        with pytest.raises(ParentHasChildrenError):
            await service.delete_memory(
                memory_id=_DM_PARENT, store='mem0', project_id='test'
            )

        service.mem0.delete.assert_not_awaited()
        journal.log_write_op.assert_not_awaited()
        buffer.push.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_child_lookup_filter_and_project_scope(self, service):
        """The gate asks exactly one question, in the delete's own project."""
        from fused_memory.memory_metadata import ParentHasChildrenError

        _dm_children(service, [_DM_CHILD_A])

        with pytest.raises(ParentHasChildrenError):
            await service.delete_memory(
                memory_id=_DM_PARENT, store='mem0', project_id='dark_factory'
            )

        scope, filters = service.mem0.count_by_metadata.call_args.args[:2]
        assert filters == {'parent_id': _DM_PARENT}
        assert scope.project_id == 'dark_factory'

    @pytest.mark.asyncio
    async def test_childless_delete_is_unchanged_and_costs_one_count(self, service):
        """The common path pays one exact count and ZERO scrolls.

        `delete_memory` has six in-repo recon callers including bulk pool
        GC, so paying a full payload scroll per delete would be a real cost
        for a listing nobody reads when there is nothing to list.
        """
        journal = _mm_install_journal(service)
        buffer = _dm_event_buffer(service)
        service.mem0.count_by_metadata = AsyncMock(return_value=0)
        service.mem0.scroll_by_metadata = AsyncMock(return_value=[])

        result = await service.delete_memory(
            memory_id=_DM_PARENT, store='mem0', project_id='test'
        )

        assert result['status'] == 'deleted'
        assert _dm_deleted_ids(service) == [_DM_PARENT]
        journal.log_write_op.assert_awaited_once()
        buffer.push.assert_awaited_once()
        service.mem0.count_by_metadata.assert_awaited_once()
        service.mem0.scroll_by_metadata.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_graphiti_delete_pays_no_child_lookup(self, service):
        """`parent_id` is a Mem0 payload key — a Graphiti edge has none.

        Charging the graphiti arm a Qdrant count for a relationship that
        cannot exist there would be pure overhead.
        """
        service.mem0.count_by_metadata = AsyncMock(return_value=0)

        await service.delete_memory(
            memory_id=_dm_uuid('ed9e'), store='graphiti', project_id='test'
        )

        service.mem0.count_by_metadata.assert_not_awaited()
        service.mem0.scroll_by_metadata.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_count_is_re_read_live_on_every_delete(self, service):
        """INV-3: corroborate against the store, never against cached state.

        A child can be written between two deletes, so a gate that trusted
        a remembered "childless" answer would be checking history.
        """
        from fused_memory.memory_metadata import ParentHasChildrenError

        service.mem0.count_by_metadata = AsyncMock(return_value=0)
        service.mem0.scroll_by_metadata = AsyncMock(return_value=[])

        await service.delete_memory(
            memory_id=_DM_PARENT, store='mem0', project_id='test'
        )
        assert service.mem0.count_by_metadata.await_count == 1

        _dm_children(service, [_DM_CHILD_A])
        with pytest.raises(ParentHasChildrenError):
            await service.delete_memory(
                memory_id=_DM_PARENT, store='mem0', project_id='test'
            )
        assert service.mem0.count_by_metadata.await_count == 1

    @pytest.mark.asyncio
    async def test_scroll_shortfall_still_refuses_and_marks_truncated(self, service):
        """A disagreement between the two reads is never downgraded.

        If the scroll returns fewer ids than the live count — a bounded
        scroll or a concurrent write — reporting "no children" would be the
        exact silent orphan this gate exists to prevent, and reporting an
        exhaustive-looking list would understate it.
        """
        from fused_memory.memory_metadata import ParentHasChildrenError

        _dm_children(service, [_DM_CHILD_A], count=5)

        with pytest.raises(ParentHasChildrenError) as excinfo:
            await service.delete_memory(
                memory_id=_DM_PARENT, store='mem0', project_id='test'
            )

        assert excinfo.value.truncated is True
        assert 'at least' in str(excinfo.value)
        service.mem0.delete.assert_not_awaited()




class _DMGraph:
    """A minimal parent→children Mem0 double for cascade tests.

    Models the one relationship the gate reads (`metadata.parent_id`) plus
    the effect a delete has on it, so cascade ORDER and TERMINATION are
    exercised against state that actually changes — a static mock would let
    an unbounded loop or a parent-first delete pass.
    """

    def __init__(self, edges, *, page_size=None):
        #: parent id -> ids of records whose metadata.parent_id is that id
        self.edges = {k: list(v) for k, v in edges.items()}
        self.deleted = []
        self.page_size = page_size

    async def count(self, scope, filters):
        return len(self.edges.get(filters['parent_id'], []))

    async def scroll(self, scope, filters, limit):
        rows = self.edges.get(filters['parent_id'], [])
        bound = min(limit, self.page_size) if self.page_size else limit
        return [{'id': r, 'metadata': {}} for r in rows[:bound]]

    async def delete(self, memory_id, scope):
        self.deleted.append(memory_id)
        # A deleted record is nobody's child any more.
        for kids in self.edges.values():
            if memory_id in kids:
                kids.remove(memory_id)
        return {'message': 'deleted'}

    def install(self, svc):
        svc.mem0.count_by_metadata = AsyncMock(side_effect=self.count)
        svc.mem0.scroll_by_metadata = AsyncMock(side_effect=self.scroll)
        svc.mem0.delete = AsyncMock(side_effect=self.delete)
        return self


class TestDeleteMemoryCascade:
    """`cascade=True` — the explicit opt-in (task 3197, leaf δ)."""

    @pytest.mark.asyncio
    async def test_cascade_deletes_children_and_parent(self, service):
        graph = _DMGraph({_DM_PARENT: [_DM_CHILD_A, _DM_CHILD_B]}).install(service)

        await service.delete_memory(
            memory_id=_DM_PARENT, store='mem0', project_id='test', cascade=True
        )

        assert sorted(graph.deleted) == sorted([_DM_CHILD_A, _DM_CHILD_B, _DM_PARENT])

    @pytest.mark.asyncio
    async def test_children_are_deleted_strictly_before_the_parent(self, service):
        """THE load-bearing ordering assertion, not decoration.

        Parent-first would re-open precisely the orphan window this task
        closes: a crash between the parent's delete and the children's
        leaves live children whose parent_id points at a dead uuid — still
        recognised as children, still suppressed from grouped search,
        content unreachable while remaining in Qdrant. Children-first fails
        safe: the surviving state is "parent alive, some children gone",
        which the refusal gate still protects and an operator can retry.
        """
        graph = _DMGraph({_DM_PARENT: [_DM_CHILD_A, _DM_CHILD_B]}).install(service)

        await service.delete_memory(
            memory_id=_DM_PARENT, store='mem0', project_id='test', cascade=True
        )

        assert graph.deleted[-1] == _DM_PARENT
        assert graph.deleted.index(_DM_CHILD_A) < graph.deleted.index(_DM_PARENT)
        assert graph.deleted.index(_DM_CHILD_B) < graph.deleted.index(_DM_PARENT)

    @pytest.mark.asyncio
    async def test_every_child_gets_its_own_journal_row(self, service):
        """Re-entering the SAME guarded delete per child is what buys this.

        A second, unguarded `mem0.delete` loop would have deleted the same
        records while producing one row for the parent only — the PRD's
        "children deleted too, journalled" signal, silently absent.
        """
        journal = _mm_install_journal(service)
        _DMGraph({_DM_PARENT: [_DM_CHILD_A, _DM_CHILD_B]}).install(service)

        await service.delete_memory(
            memory_id=_DM_PARENT, store='mem0', project_id='test', cascade=True
        )

        rows = {
            call.kwargs['params']['memory_id']: call.kwargs
            for call in journal.log_write_op.call_args_list
        }
        assert set(rows) == {_DM_CHILD_A, _DM_CHILD_B, _DM_PARENT}
        for row in rows.values():
            assert row['operation'] == 'delete_memory'
            json.dumps(row['params'])  # rows are persisted as JSON
        for child in (_DM_CHILD_A, _DM_CHILD_B):
            assert rows[child]['params']['cascade'] is True
            # The row must say WHOSE cascade took this record; without it a
            # cascaded delete is indistinguishable from a direct one.
            assert rows[child]['params']['cascade_parent_id'] == _DM_PARENT
        parent_row = rows[_DM_PARENT]
        assert sorted(parent_row['result_summary']['cascaded_child_ids']) == sorted(
            [_DM_CHILD_A, _DM_CHILD_B]
        )

    @pytest.mark.asyncio
    async def test_reported_ids_name_the_whole_destroyed_set(self, service):
        """A grandchild is destroyed, so it must be NAMED as destroyed.

        `cascaded_child_ids` is the only account of the operation an MCP
        caller can read — they never see the server's journal. Reporting
        the DIRECT children only would tell them a three-level cascade
        A→B→C destroyed just B, leaving them to reconstruct the rest from a
        log they have no access to.
        """
        journal = _mm_install_journal(service)
        buffer = _dm_event_buffer(service)
        grandchild = _dm_uuid('9a9a')
        graph = _DMGraph(
            {_DM_PARENT: [_DM_CHILD_A], _DM_CHILD_A: [grandchild]}
        ).install(service)

        result = await service.delete_memory(
            memory_id=_DM_PARENT, store='mem0', project_id='test', cascade=True
        )

        assert graph.deleted == [grandchild, _DM_CHILD_A, _DM_PARENT]
        # Deepest-first, mirroring the order they were destroyed in.
        assert result['cascaded_child_ids'] == [grandchild, _DM_CHILD_A]
        parent_row = next(
            call.kwargs for call in journal.log_write_op.call_args_list
            if call.kwargs['params']['memory_id'] == _DM_PARENT
        )
        assert parent_row['result_summary']['cascaded_child_ids'] == [
            grandchild, _DM_CHILD_A,
        ]
        parent_event = next(
            call.args[0] for call in buffer.push.call_args_list
            if call.args[0].payload['memory_id'] == _DM_PARENT
        )
        assert parent_event.payload['cascaded_child_ids'] == [
            grandchild, _DM_CHILD_A,
        ]

    @pytest.mark.asyncio
    async def test_a_child_that_vanished_before_its_delete_is_not_reported_destroyed(
        self, service
    ):
        """`cascaded_child_ids` names what THIS cascade destroyed, nothing more.

        CHILD_B is deleted concurrently between the cascade's listing and its
        own delete, so its existence read misses and nothing is destroyed
        there. Reporting it would claim a deletion this call never made.
        """
        journal = _mm_install_journal(service)
        graph = _DMGraph({_DM_PARENT: [_DM_CHILD_A, _DM_CHILD_B]}).install(service)

        async def read_point(memory_id, scope):
            if memory_id == _DM_CHILD_B:
                for kids in graph.edges.values():
                    if memory_id in kids:
                        kids.remove(memory_id)
                return None
            return dict(DEFAULT_POINT_PAYLOAD)

        service.mem0.get_point_by_id = AsyncMock(side_effect=read_point)

        result = await service.delete_memory(
            memory_id=_DM_PARENT, store='mem0', project_id='test', cascade=True
        )

        assert result['status'] == 'deleted'
        assert graph.deleted == [_DM_CHILD_A, _DM_PARENT]
        assert result['cascaded_child_ids'] == [_DM_CHILD_A]
        parent_row = next(
            call.kwargs for call in journal.log_write_op.call_args_list
            if call.kwargs['params']['memory_id'] == _DM_PARENT
        )
        assert _DM_CHILD_B not in parent_row['result_summary']['cascaded_child_ids']

    @pytest.mark.asyncio
    async def test_self_parent_terminates_and_deletes_once(self, service):
        """A record whose own parent_id points at itself.

        Without a visited set this recurses until RecursionError; with a
        naive post-cascade count it would refuse forever, because the record
        is its own surviving child right up until it is deleted.
        """
        graph = _DMGraph({_DM_PARENT: [_DM_PARENT]}).install(service)

        await service.delete_memory(
            memory_id=_DM_PARENT, store='mem0', project_id='test', cascade=True
        )

        assert graph.deleted == [_DM_PARENT]

    @pytest.mark.asyncio
    async def test_parent_cycle_terminates_and_deletes_each_once(self, service):
        graph = _DMGraph(
            {_DM_PARENT: [_DM_CHILD_A], _DM_CHILD_A: [_DM_PARENT]}
        ).install(service)

        await service.delete_memory(
            memory_id=_DM_PARENT, store='mem0', project_id='test', cascade=True
        )

        assert graph.deleted == [_DM_CHILD_A, _DM_PARENT]

    @pytest.mark.asyncio
    async def test_fan_out_beyond_one_scroll_page(self, service):
        """The listing is bounded; the CASCADE must not be.

        Stopping at one page would delete the parent while later-page
        children survived — a silent orphan produced by the very operation
        meant to prevent one.
        """
        kids = [_dm_uuid(f'c{i}') for i in range(5)]
        graph = _DMGraph({_DM_PARENT: kids}, page_size=2).install(service)

        await service.delete_memory(
            memory_id=_DM_PARENT, store='mem0', project_id='test', cascade=True
        )

        assert sorted(graph.deleted) == sorted([*kids, _DM_PARENT])
        assert graph.deleted[-1] == _DM_PARENT

    @pytest.mark.asyncio
    async def test_partial_cascade_refuses_the_parent(self, service):
        """Corroborate AFTER acting.

        A child delete that DID NOT TAKE — the backend reported success and
        the record is still there — must stop the parent's deletion.
        Without this re-read the operation reports success while leaving an
        orphan, the exact silent partial-failure class INV-3 exists to
        close.

        Note the survivor is a child this cascade already TRIED to delete.
        A corroboration that excluded everything the cascade touched would
        explain this away as "already handled" and find nothing — which is
        why survivors are measured against the enclosing frames' in-flight
        set only. (A child that merely raced in AFTER the cascade started
        needs no refusal: the re-scroll loop picks it up and deletes it.)
        """
        from fused_memory.memory_metadata import ParentHasChildrenError

        graph = _DMGraph({_DM_PARENT: [_DM_CHILD_A]}).install(service)

        async def delete_that_silently_does_not_take(memory_id, scope):
            graph.deleted.append(memory_id)
            if memory_id == _DM_CHILD_A:
                return {'message': 'deleted'}  # ...but the record survives
            return await graph.delete(memory_id, scope)

        service.mem0.delete = AsyncMock(side_effect=delete_that_silently_does_not_take)

        with pytest.raises(ParentHasChildrenError) as excinfo:
            await service.delete_memory(
                memory_id=_DM_PARENT, store='mem0', project_id='test', cascade=True
            )

        assert excinfo.value.child_ids == [_DM_CHILD_A]
        assert _DM_PARENT not in graph.deleted

    @pytest.mark.asyncio
    async def test_cascade_on_a_childless_entry_is_a_plain_delete(self, service):
        graph = _DMGraph({}).install(service)

        await service.delete_memory(
            memory_id=_DM_PARENT, store='mem0', project_id='test', cascade=True
        )

        assert graph.deleted == [_DM_PARENT]
        service.mem0.scroll_by_metadata.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cascade_on_a_graphiti_delete_is_refused(self, service):
        """A request no store branch can honour is refused, not dropped.

        `parent_id` is a Mem0 payload key, so the graphiti arm has nothing
        to recurse on. Tolerating the flag deleted the edge and reported
        plain success — while `log_write_op` and the `memory_deleted` event
        still carried `cascade: True` with an empty `cascaded_child_ids`,
        recording a cascade as requested-and-satisfied when nothing
        recursive ever ran.
        """
        journal = _mm_install_journal(service)
        buffer = _dm_event_buffer(service)

        with pytest.raises(ValueError, match='cascade'):
            await service.delete_memory(
                memory_id=_DM_PARENT, store='graphiti', project_id='test',
                cascade=True,
            )

        service.graphiti.remove_edge.assert_not_awaited()
        journal.log_write_op.assert_not_awaited()
        buffer.push.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cascade_defaults_to_false(self, service):
        """The destructive path is opt-IN. A caller that never heard of this
        contract gets the refusal, not a silent recursive delete."""
        from fused_memory.memory_metadata import ParentHasChildrenError

        graph = _DMGraph({_DM_PARENT: [_DM_CHILD_A]}).install(service)

        with pytest.raises(ParentHasChildrenError):
            await service.delete_memory(
                memory_id=_DM_PARENT, store='mem0', project_id='test'
            )
        assert graph.deleted == []


class TestListDescendantIds:
    """The read-only enumeration the citation gate pre-flights on.

    The tool layer has to answer "what would this cascade destroy?" BEFORE
    deciding to destroy it, so this walk must see the same tree the cascade
    walks, in the same order, while mutating nothing.
    """

    @pytest.mark.asyncio
    async def test_two_level_tree_returns_every_descendant_deepest_first(
        self, service
    ):
        """Same order the cascade destroys in — grandchild before child.

        A gate that visited ids in a different order than the traversal it
        gates would be reasoning about a different sequence than the one
        that actually runs.
        """
        grandchild = _dm_uuid('9a1')
        _DMGraph(
            {
                _DM_PARENT: [_DM_CHILD_A, _DM_CHILD_B],
                _DM_CHILD_A: [grandchild],
            }
        ).install(service)

        scan = await service.list_descendant_ids(_DM_PARENT, project_id='test')

        assert sorted(scan.ids) == sorted([_DM_CHILD_A, _DM_CHILD_B, grandchild])
        assert scan.ids.index(grandchild) < scan.ids.index(_DM_CHILD_A)
        assert _DM_PARENT not in scan.ids

    @pytest.mark.asyncio
    async def test_fully_visible_tree_is_not_truncated(self, service):
        grandchild = _dm_uuid('9a1')
        _DMGraph(
            {
                _DM_PARENT: [_DM_CHILD_A, _DM_CHILD_B],
                _DM_CHILD_A: [grandchild],
            }
        ).install(service)

        scan = await service.list_descendant_ids(_DM_PARENT, project_id='test')

        assert scan.truncated is False

    @pytest.mark.asyncio
    async def test_childless_target_scans_empty(self, service):
        _DMGraph({}).install(service)

        scan = await service.list_descendant_ids(_DM_PARENT, project_id='test')

        assert scan == ([], False)

    @pytest.mark.asyncio
    async def test_scan_is_read_only(self, service):
        """It runs BEFORE the caller has decided to delete anything.

        A walk that deleted, journalled or emitted would turn the gate's
        look-before-you-leap into the leap.
        """
        journal = _mm_install_journal(service)
        buffer = _dm_event_buffer(service)
        graph = _DMGraph({_DM_PARENT: [_DM_CHILD_A]}).install(service)

        await service.list_descendant_ids(_DM_PARENT, project_id='test')

        service.mem0.delete.assert_not_awaited()
        assert graph.deleted == []
        journal.log_write_op.assert_not_awaited()
        buffer.push.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_self_parent_terminates(self, service):
        _DMGraph({_DM_PARENT: [_DM_PARENT]}).install(service)

        scan = await service.list_descendant_ids(_DM_PARENT, project_id='test')

        assert scan.ids == []

    @pytest.mark.asyncio
    async def test_cycle_terminates_and_lists_each_id_once(self, service):
        _DMGraph(
            {_DM_PARENT: [_DM_CHILD_A], _DM_CHILD_A: [_DM_PARENT]}
        ).install(service)

        scan = await service.list_descendant_ids(_DM_PARENT, project_id='test')

        assert scan.ids == [_DM_CHILD_A]

    @pytest.mark.asyncio
    async def test_partial_visibility_reports_truncated(self, service):
        """THE load-bearing case.

        A read-only walk cannot page past `_CHILD_SCAN_LIMIT` the way the
        cascade can — the cascade only ever sees the next page because
        deleting the previous one made it visible. So the enumeration has to
        be able to say "I could not see all of them"; silently returning the
        visible subset would let the gate read a partial set as complete and
        clear a cascade over records it never checked.
        """
        _DMGraph(
            {_DM_PARENT: [_DM_CHILD_A, _DM_CHILD_B]}, page_size=1
        ).install(service)

        scan = await service.list_descendant_ids(_DM_PARENT, project_id='test')

        assert scan.truncated is True
        assert scan.ids == [_DM_CHILD_A]


def _lci_children(svc, child_ids, *, count=None):
    """Report *child_ids* as DIRECT children, mocked at the service seam.

    Mocked one layer above `_dm_children` (which stubs the mem0 backend) so
    the `limit=` the scan passes down is observable at all — the bound is a
    `get_memories_by_metadata` keyword, invisible from the backend mock.

    *count* defaults to ``len(child_ids)``; pass it explicitly to model a
    count/scroll DISAGREEMENT (the `_CHILD_SCAN_LIMIT` bound, or a
    concurrent write landing between the two reads).
    """
    svc.count_memories_by_metadata = AsyncMock(
        return_value=len(child_ids) if count is None else count
    )
    svc.get_memories_by_metadata = AsyncMock(
        return_value=[{'id': cid, 'created_at': None, 'metadata': {}} for cid in child_ids]
    )


class TestListChildIds:
    """The DIRECT-children enumeration the consolidate op reparents from.

    Deliberately not `list_descendant_ids`: consolidation re-points a
    victim's immediate children onto the new canonical and then deletes only
    that victim, so the boundary it needs is one level deep. A transitive
    post-order walk would enumerate grandchildren the op never touches and
    invite reparenting records whose parent is still alive.
    """

    @pytest.mark.asyncio
    async def test_childless_target_costs_one_count_and_zero_scrolls(self, service):
        """The cheap exact count short-circuits before any payload fetch.

        The scroll pulls full payloads; the count is exact and cheap. A
        consolidation pre-flights this once per supersede, so paying a
        scroll for a listing that is empty by construction would be a real
        per-victim cost for nothing.
        """
        _lci_children(service, [])

        scan = await service.list_child_ids(_DM_PARENT, project_id='test')

        assert scan == ([], False)
        assert scan.truncated is False
        service.get_memories_by_metadata.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_child_ids_in_scroll_order(self, service):
        grandchild = _dm_uuid('9a1')
        _lci_children(service, [_DM_CHILD_A, _DM_CHILD_B, grandchild])

        scan = await service.list_child_ids(_DM_PARENT, project_id='test')

        assert scan.ids == [_DM_CHILD_A, _DM_CHILD_B, grandchild]
        assert scan.truncated is False

    @pytest.mark.asyncio
    async def test_asks_exactly_one_question_bounded_by_the_scan_limit(self, service):
        _lci_children(service, [_DM_CHILD_A])

        await service.list_child_ids(_DM_PARENT, project_id='dark_factory')

        count_args = service.count_memories_by_metadata.call_args
        assert count_args.args[0] == 'dark_factory'
        assert count_args.args[1] == {'parent_id': _DM_PARENT}
        scroll_args = service.get_memories_by_metadata.call_args
        assert scroll_args.args[0] == 'dark_factory'
        assert scroll_args.args[1] == {'parent_id': _DM_PARENT}
        assert scroll_args.kwargs['limit'] == MemoryService._CHILD_SCAN_LIMIT

    @pytest.mark.asyncio
    async def test_fan_out_past_the_scan_limit_reports_truncated(self, service):
        """THE load-bearing case: a partial listing must not read as complete.

        A caller that reparents the visible page and then deletes the parent
        would silently orphan every child it could not see.
        """
        visible = [_dm_uuid(f'c{n:03x}') for n in range(MemoryService._CHILD_SCAN_LIMIT)]
        _lci_children(service, visible, count=150)

        scan = await service.list_child_ids(_DM_PARENT, project_id='test')

        assert scan.truncated is True
        assert scan.ids == visible

    @pytest.mark.asyncio
    async def test_count_scroll_disagreement_is_never_downgraded(self, service):
        """A concurrent write between the two reads still reports truncated.

        Reconciling the disagreement toward the smaller answer would turn a
        "I could not see all of them" into a confident partial listing.
        """
        _lci_children(service, [_DM_CHILD_A, _DM_CHILD_B], count=3)

        scan = await service.list_child_ids(_DM_PARENT, project_id='test')

        assert scan.truncated is True
        assert scan.ids == [_DM_CHILD_A, _DM_CHILD_B]

    @pytest.mark.asyncio
    async def test_scan_is_read_only(self, service):
        journal = _mm_install_journal(service)
        buffer = _dm_event_buffer(service)
        _lci_children(service, [_DM_CHILD_A])

        await service.list_child_ids(_DM_PARENT, project_id='test')

        service.mem0.delete.assert_not_awaited()
        journal.log_write_op.assert_not_awaited()
        buffer.push.assert_not_awaited()


class TestQueueGroupIdToProjectId:
    """`_project_id_from_queue_group_id`: the queue's group_id -> a project_id.

    The dead-letter alarm needs a `project_root`, which resolves from a
    `project_id` through the injected `_known_projects` map. The item PAYLOAD
    cannot supply one uniformly — `add_episode`'s carries `project_id`,
    `add_memory_graphiti`'s does not — but `group_id` is present on EVERY queue
    item and is derivable: `Scope.graphiti_group_id` IS the project_id, and
    `_dual_write_callback` writes `f'mem0_{project_id}'`.
    """

    def test_a_graphiti_group_id_is_the_project_id(self, service):
        service.set_known_projects({'dark_factory': '/root/df'})
        assert service._project_id_from_queue_group_id('dark_factory') == 'dark_factory'

    def test_a_mem0_group_id_has_its_prefix_stripped(self, service):
        service.set_known_projects({'dark_factory': '/root/df'})
        assert (
            service._project_id_from_queue_group_id('mem0_dark_factory')
            == 'dark_factory'
        )

    def test_an_exact_registry_match_outranks_the_prefix_strip(self, service):
        """The load-bearing ambiguity.

        A project literally NAMED `mem0_thing` has a Graphiti group_id of
        `mem0_thing`, which is indistinguishable by shape from the Mem0 group
        of a project named `thing`. An exact match against the injected
        registry is the only evidence that settles it, so it wins.
        """
        service.set_known_projects({'mem0_thing': '/root/mem0_thing'})
        assert service._project_id_from_queue_group_id('mem0_thing') == 'mem0_thing'

    def test_the_prefix_strip_applies_when_only_the_stripped_form_is_known(
        self, service,
    ):
        service.set_known_projects({'thing': '/root/thing'})
        assert service._project_id_from_queue_group_id('mem0_thing') == 'thing'

    def test_an_unknown_group_id_is_returned_unchanged(self, service):
        """So the caller reaches its documented unresolvable-root WARNING
        rather than silently filing into the wrong project."""
        service.set_known_projects({'thing': '/root/thing'})
        assert service._project_id_from_queue_group_id('nobody') == 'nobody'

    def test_an_unknown_mem0_group_id_still_strips(self, service):
        """The map may be empty or stale, and a prefix the codebase itself
        writes is better evidence than nothing."""
        service.set_known_projects({})
        assert service._project_id_from_queue_group_id('mem0_ghost') == 'ghost'
        assert service._project_id_from_queue_group_id('ghost') == 'ghost'


class TestDeadLetterAlarmWiring:
    """`initialize()` wires the alarm; `_report_queue_dead_letter` files it."""

    @pytest.mark.asyncio
    async def test_initialize_wires_the_bound_report_method(self, service):
        """A BOUND METHOD, for the same call-time-resolution reason
        `_record_queue_terminal_outcome`'s docstring gives: `server/main.py`
        calls `initialize()` BEFORE `set_known_projects()`, so the map is still
        empty at the moment the hook is constructed."""
        service.graphiti.initialize = AsyncMock()
        await service.initialize()
        try:
            assert (
                service.durable_queue._on_dead_letter
                == service._report_queue_dead_letter
            )
        finally:
            await service.durable_queue.close()

    @pytest.mark.asyncio
    async def test_an_unresolvable_project_files_nothing_and_warns(
        self, service, caplog, monkeypatch,
    ):
        """No cwd fallback, ever.

        `config.taskmaster.project_root` defaults to `'.'`, so a fallback would
        file into the server's cwd where no operator watches and report success
        doing it — a silent misfile is strictly worse than a logged refusal,
        because it also destroys the evidence the alarm ever fired.
        """
        from fused_memory.services.durable_queue import DeadLetterEvent

        emitted = []
        monkeypatch.setattr(
            dead_letter_escalator, 'emit_dead_letter_escalation',
            lambda *a, **kw: emitted.append((a, kw)),
        )
        service.set_known_projects({'somewhere_else': '/root/elsewhere'})

        event = DeadLetterEvent(
            item_id=3, group_id='orphan', operation='add_episode', attempts=5,
            error='RuntimeError: boom', write_op_id='W1',
            value=episode_write(content='x'), raw_payload='{"content": "x"}',
            post_execute=False,
        )
        with caplog.at_level(logging.WARNING, logger=memory_service.__name__):
            await service._report_queue_dead_letter(event)

        assert emitted == [], 'nothing may be filed against a guessed root'
        assert caplog.records, 'the refusal must stay recoverable from logs'
        assert 'orphan' in caplog.text, caplog.text
        assert 'add_episode' in caplog.text, caplog.text

    @pytest.mark.asyncio
    async def test_a_resolvable_project_emits_off_the_event_loop(
        self, service, monkeypatch,
    ):
        """`EscalationQueue.submit` is blocking file I/O and this hook runs on
        the event loop inside the queue worker, so the emit must go through
        `asyncio.to_thread` — the same discipline as `_record_entity_mint`."""
        from fused_memory.services.durable_queue import DeadLetterEvent

        calls = []
        monkeypatch.setattr(
            dead_letter_escalator, 'emit_dead_letter_escalation',
            lambda *a, **kw: calls.append((a, kw)),
        )
        service.set_known_projects({'proj1': '/root/proj1'})

        threads = []
        real_to_thread = asyncio.to_thread

        async def spy_to_thread(fn, *a, **kw):
            threads.append(fn)
            return await real_to_thread(fn, *a, **kw)

        monkeypatch.setattr(asyncio, 'to_thread', spy_to_thread)

        event = DeadLetterEvent(
            item_id=3, group_id='proj1', operation='add_episode', attempts=5,
            error='RuntimeError: boom', write_op_id='W1',
            value=episode_write(content='lost content', correlation_id='corr-1'),
            raw_payload='{"content": "lost content"}', post_execute=False,
        )
        await service._report_queue_dead_letter(event)

        assert len(calls) == 1, calls
        args, kwargs = calls[0]
        assert args == ('/root/proj1',), 'project_root is passed positionally'
        assert kwargs['project_id'] == 'proj1'
        assert kwargs['operation'] == 'add_episode'
        assert kwargs['group_id'] == 'proj1'
        assert kwargs['item_id'] == 3
        assert kwargs['attempts'] == 5
        assert kwargs['write_op_id'] == 'W1'
        assert kwargs['post_execute'] is False
        assert kwargs['content_preview'] == 'lost content'
        assert kwargs['caller_reference'] == 'corr-1'
        assert dead_letter_escalator.emit_dead_letter_escalation in threads, (
            'the blocking escalation write must not run on the event loop'
        )

    @pytest.mark.asyncio
    async def test_a_raising_emit_never_reaches_the_queue_worker(
        self, service, monkeypatch, caplog,
    ):
        """Belt to the escalator's own never-raise braces."""
        from fused_memory.services.durable_queue import DeadLetterEvent

        def _explode(*_a, **_kw):
            raise OSError('escalation queue is on fire')

        monkeypatch.setattr(
            dead_letter_escalator, 'emit_dead_letter_escalation', _explode
        )
        service.set_known_projects({'proj1': '/root/proj1'})

        event = DeadLetterEvent(
            item_id=3, group_id='proj1', operation='add_episode', attempts=5,
            error='RuntimeError: boom', write_op_id=None,
            value=None, raw_payload='', post_execute=False,
        )
        with caplog.at_level(logging.ERROR, logger=memory_service.__name__):
            await service._report_queue_dead_letter(event)

        assert caplog.records, 'a swallowed failure must still be visible'

    @pytest.mark.asyncio
    async def test_a_missing_payload_still_files(self, service, monkeypatch):
        """`value` is None when the queue row would not decode; the alarm is
        needed MORE in that case, not less, and the preview is the raw row text."""
        from fused_memory.services.durable_queue import DeadLetterEvent

        calls = []
        monkeypatch.setattr(
            dead_letter_escalator, 'emit_dead_letter_escalation',
            lambda *a, **kw: calls.append((a, kw)),
        )
        service.set_known_projects({'proj1': '/root/proj1'})

        event = DeadLetterEvent(
            item_id=3, group_id='mem0_proj1',
            operation='mem0_classify_and_add', attempts=5,
            error='RuntimeError: boom', write_op_id=None,
            value=None, raw_payload='not json {', post_execute=False,
        )
        await service._report_queue_dead_letter(event)

        assert len(calls) == 1, calls
        assert calls[0][1]['project_id'] == 'proj1'
        assert calls[0][1]['content_preview'] == 'not json {'
        assert calls[0][1]['caller_reference'] is None

    @pytest.mark.asyncio
    async def test_a_mem0_fact_previews_its_fact_text(self, service, monkeypatch):
        from fused_memory.services.durable_queue import DeadLetterEvent

        calls = []
        monkeypatch.setattr(
            dead_letter_escalator, 'emit_dead_letter_escalation',
            lambda *a, **kw: calls.append((a, kw)),
        )
        service.set_known_projects({'proj1': '/root/proj1'})

        event = DeadLetterEvent(
            item_id=3, group_id='mem0_proj1',
            operation='mem0_classify_and_add', attempts=5,
            error='RuntimeError: boom', write_op_id=None,
            value=mem0_fact(fact_text='Redis uses port 6379'),
            raw_payload='{}', post_execute=False,
        )
        await service._report_queue_dead_letter(event)

        assert calls[0][1]['content_preview'] == 'Redis uses port 6379'
        assert calls[0][1]['caller_reference'] is None


class TestReferentScanNarrowsWithTheProjectRegistry:
    """The three producer call sites scan with `MemoryService._known_projects`.

    Asserted through BEHAVIOUR rather than introspection: each write path is
    driven with a body carrying a junk-qualified referent, and the assertion
    reads the ENCODED wire blob off the enqueued payload. That also pins the
    thing that actually matters downstream — the NARROWED set is what reaches
    the durable queue, and therefore what the verifier reads back.

    'evil_proj' is absent from every registry here, so it stands for the
    measured junk shapes ('localhost:6379', 'INFO:1234') without depending on
    a port number that also has to survive the ambiguity partition.
    """

    REGISTRY = {'test': '/src/test-project', 'reify': '/src/reify'}
    JUNK_BODY = 'mirrors evil_proj:132'
    GENUINE_BODY = 'mirrors reify:132'
    REIFY_REF = {'kind': 'task', 'project_id': 'reify', 'number': '132'}
    EVIL_REF = {'kind': 'task', 'project_id': 'evil_proj', 'number': '132'}

    @staticmethod
    def _enqueued_refs(service) -> list[dict]:
        [(value, _)] = enqueued(service.durable_queue.enqueue)
        assert isinstance(value, QueuedEpisodeWrite | QueuedGraphitiMemoryWrite)
        return value.referents.to_wire()['refs']

    @staticmethod
    def _batched_refs(service) -> list[dict]:
        value, _ = enqueued(service.durable_queue.enqueue_batch)[0]
        assert isinstance(value, QueuedGraphitiMemoryWrite)
        return value.referents.to_wire()['refs']

    @pytest.mark.asyncio
    async def test_add_memory_narrows_with_a_populated_registry(self, service):
        service.set_known_projects(self.REGISTRY)
        await service.add_memory(
            content=self.JUNK_BODY, category='entities_and_relations', project_id='test'
        )
        assert self._enqueued_refs(service) == []

    @pytest.mark.asyncio
    async def test_add_memory_stays_permissive_with_an_empty_registry(self, service):
        service.set_known_projects({})
        await service.add_memory(
            content=self.JUNK_BODY, category='entities_and_relations', project_id='test'
        )
        assert self._enqueued_refs(service) == [self.EVIL_REF]

    @pytest.mark.asyncio
    async def test_a_never_wired_service_narrows_with_an_env_registered_root(
        self, mock_config, monkeypatch, tmp_path,
    ):
        """The constructor's env seed reaches this consumer, not only the storm alarm."""
        root = tmp_path / 'reify'
        root.mkdir()
        monkeypatch.setenv(KNOWN_PROJECT_ROOTS_ENV, str(root))
        service = _mocked_service_with_env_seed(mock_config)

        await service.add_memory(
            content=self.JUNK_BODY, category='entities_and_relations', project_id='test'
        )

        assert self._enqueued_refs(service) == []

    @pytest.mark.asyncio
    async def test_add_memory_preserves_a_genuine_in_registry_foreign_ref(self, service):
        service.set_known_projects(self.REGISTRY)
        await service.add_memory(
            content=self.GENUINE_BODY, category='entities_and_relations', project_id='test'
        )
        assert self._enqueued_refs(service) == [self.REIFY_REF]

    @pytest.mark.asyncio
    async def test_add_episode_narrows_with_a_populated_registry(self, service):
        service.set_known_projects(self.REGISTRY)
        await service.add_episode(content=self.JUNK_BODY, project_id='test')
        assert self._enqueued_refs(service) == []

    @pytest.mark.asyncio
    async def test_add_episode_stays_permissive_with_an_empty_registry(self, service):
        service.set_known_projects({})
        await service.add_episode(content=self.JUNK_BODY, project_id='test')
        assert self._enqueued_refs(service) == [self.EVIL_REF]

    @pytest.mark.asyncio
    async def test_add_episode_preserves_a_genuine_in_registry_foreign_ref(self, service):
        service.set_known_projects(self.REGISTRY)
        await service.add_episode(content=self.GENUINE_BODY, project_id='test')
        assert self._enqueued_refs(service) == [self.REIFY_REF]

    @pytest.mark.asyncio
    async def test_replay_narrows_with_a_populated_registry(self, service):
        service.set_known_projects(self.REGISTRY)
        service.mem0.get_all = AsyncMock(return_value={
            'results': [{'memory': self.JUNK_BODY, 'metadata': {'category': 'temporal_facts'}}]
        })
        await service.replay_from_store(source_project_id='test')
        assert self._batched_refs(service) == []

    @pytest.mark.asyncio
    async def test_replay_stays_permissive_with_an_empty_registry(self, service):
        service.set_known_projects({})
        service.mem0.get_all = AsyncMock(return_value={
            'results': [{'memory': self.JUNK_BODY, 'metadata': {'category': 'temporal_facts'}}]
        })
        await service.replay_from_store(source_project_id='test')
        assert self._batched_refs(service) == [self.EVIL_REF]

    @pytest.mark.asyncio
    async def test_replay_preserves_a_genuine_in_registry_foreign_ref(self, service):
        service.set_known_projects(self.REGISTRY)
        service.mem0.get_all = AsyncMock(return_value={
            'results': [{'memory': self.GENUINE_BODY, 'metadata': {'category': 'temporal_facts'}}]
        })
        await service.replay_from_store(source_project_id='test')
        assert self._batched_refs(service) == [self.REIFY_REF]


class TestSetKnownProjectsLogsTheWireUp:
    """One INFO line per wire-up, naming whether referent narrowing is ACTIVE.

    `set_known_projects` is the single injection point every caller goes
    through (the constructor's env seed, `server/main.py` and tests), so a
    future second caller cannot bypass the report by wiring the registry
    somewhere else.

    The PERMISSIVE arm is logged too, and is the one an operator most needs:
    with DASHBOARD_KNOWN_PROJECT_ROOTS unset the constructor's seed is empty
    until startup wiring, so an empty registry is a real and easily-missed
    window — and while it lasts, every producer scan silently stays permissive.
    """

    @staticmethod
    def _records(caplog) -> list[logging.LogRecord]:
        return [
            r for r in caplog.records
            if r.levelno == logging.INFO and 'narrow' in r.getMessage().lower()
        ]

    @staticmethod
    def _fields(record: logging.LogRecord) -> dict:
        """The structured payload, not a prose sentence an operator must parse.

        Mirrors the sibling `logger.info` in `_verify_episode_referents`'
        unregistered-qualifier arm: a message template plus ONE dict argument.
        """
        assert record.args, f'no structured argument on the wire-up record: {record!r}'
        fields = record.args[0] if isinstance(record.args, tuple) else record.args
        assert isinstance(fields, dict), f'expected a structured dict, got {fields!r}'
        return fields

    def test_a_populated_registry_reports_narrowing_active(self, service, caplog):
        with caplog.at_level(logging.INFO):
            service.set_known_projects({f'proj{n}': f'/root/proj{n}' for n in range(9)})

        records = self._records(caplog)
        assert len(records) == 1, records
        fields = self._fields(records[0])
        assert fields['known_project_count'] == 9
        assert fields['referent_narrowing'] == 'active'

    @pytest.mark.parametrize('registry', [{}, None], ids=['empty', 'none'])
    def test_an_unpopulated_registry_still_reports_and_says_permissive(
        self, service, caplog, registry
    ):
        with caplog.at_level(logging.INFO):
            service.set_known_projects(registry)

        records = self._records(caplog)
        assert len(records) == 1, records
        fields = self._fields(records[0])
        assert fields['known_project_count'] == 0
        assert fields['referent_narrowing'] == 'permissive'

    def test_a_rewire_reports_the_last_call_not_a_stale_one(self, service, caplog):
        """Called twice, the second report describes the state the second call
        left behind — a re-wire must not read stale."""
        with caplog.at_level(logging.INFO):
            service.set_known_projects({'proj1': '/root/proj1'})
            service.set_known_projects({})

        records = self._records(caplog)
        assert len(records) == 2, records
        assert self._fields(records[-1])['known_project_count'] == 0
        assert self._fields(records[-1])['referent_narrowing'] == 'permissive'
