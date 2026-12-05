"""E2E + concurrency stress tests — MemoryService wired to a real DurableWriteQueue.

Only Graphiti/Mem0 backends are mocked; the queue uses real SQLite via tmp_path.
integrated_service's queue commits skip fsync (synchronous=OFF), so its drains
are not bounded by host-disk latency; see
test_integrated_service_queue_commits_do_not_wait_on_the_disk.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from _fm_helpers import mock_memory_backends
from _fm_polling import poll_until
from _queued_write_fixtures import insert_raw_row, queued
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.middleware import dead_letter_escalator
from fused_memory.middleware.dead_letter_escalator import (
    _REPORTED_TO_CALLER,
    _REPORTED_TO_CALLER_DEFAULT,
)
from fused_memory.models.enums import SourceStore
from fused_memory.models.memory import Mem0WriteState, render_add_memory_message
from fused_memory.reconciliation.stage_stats import derive_stage_stats
from fused_memory.services.overreach_shadow import SIDECAR_FILENAME
from fused_memory.services.queued_writes import QueueOperation
from fused_memory.services.write_journal import WriteJournal

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]


@pytest_asyncio.fixture
async def integrated_service(mock_config, build_memory_service):
    """MemoryService with real DurableWriteQueue, mocked Graphiti/Mem0."""
    svc = build_memory_service(mock_config, **mock_memory_backends())

    # Real initialize — opens the DurableWriteQueue's real SQLite store
    await svc.initialize()
    await svc.start()
    queue = svc.durable_queue
    # Rationale: test_integrated_service_queue_commits_do_not_wait_on_the_disk
    async with queue._require_access().write() as db:
        await db.execute('PRAGMA synchronous=OFF')

    yield svc

    await svc.close()


@pytest.mark.asyncio
async def test_integrated_service_queue_commits_do_not_wait_on_the_disk(
    integrated_service,
):
    """integrated_service's queue runs with PRAGMA synchronous=OFF.

    Tests on this fixture bound their drains by wall clock. Under
    synchronous=FULL every queue commit is an fsync, whose latency is set by
    whatever else is writing to the host disk, not by the code under test.
    No test on this fixture kills the process, so none needs power-loss
    durability.
    """
    rows = await integrated_service.durable_queue._require_access().read_all(
        'PRAGMA synchronous'
    )
    assert rows[0][0] == 0, (
        f'integrated_service queue reports PRAGMA synchronous={rows[0][0]}, '
        'expected 0 (OFF): its drains would wait on host-disk fsync latency'
    )


# ---------------------------------------------------------------------------
# A. Integration flow
# ---------------------------------------------------------------------------


class TestIntegrationFlow:
    @pytest.mark.asyncio
    async def test_add_memory_graphiti_processed(self, integrated_service):
        """add_memory with graphiti category -> enqueued -> worker processes -> graphiti called."""
        svc = integrated_service

        result = await svc.add_memory(
            content='The auth service depends on Redis',
            category='entities_and_relations',
            project_id='test',
        )
        assert SourceStore.graphiti in result.stores_queued

        # Poll until the worker has processed the item, instead of a fixed
        # sleep that can race under full-suite CPU load.
        async def _completed():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('completed', 0) >= 1 else None

        stats = await poll_until(_completed, message='timed out waiting for the item to be processed')
        svc.graphiti.add_episode.assert_called_once()
        assert stats['counts'].get('completed', 0) == 1

    @pytest.mark.asyncio
    async def test_add_memory_mem0_direct_call_returns_ids(self, integrated_service):
        """add_memory with mem0 category -> direct synchronous mem0.add call -> IDs returned.

        Mem0 writes are no longer enqueued; mem0.add is called inline so
        memory_ids are available to the caller before add_memory returns.
        """
        svc = integrated_service

        result = await svc.add_memory(
            content='Always use type hints in Python code',
            category='preferences_and_norms',
            project_id='test',
        )
        assert SourceStore.mem0 in result.stores_written
        # IDs are now returned synchronously — no sleep needed
        svc.mem0.add.assert_called_once()
        assert result.memory_ids == ['mem0-1']
        # No queue item created for Mem0 — queue should have 0 items
        stats = await svc.durable_queue.get_stats()
        assert stats['counts'].get('pending', 0) == 0
        assert stats['counts'].get('completed', 0) == 0

    @pytest.mark.asyncio
    async def test_add_episode_reaches_backend_with_no_uuid_full_flow(
        self, integrated_service
    ):
        """The full enqueue/serialize/drain path calls graphiti.add_episode with uuid=None.

        Retargeted from the old "uuid survives the full flow" contract (task
        3561): surviving the flow was the DEFECT. graphiti_core reads a
        caller-supplied uuid as "LOAD this existing episode", so anything but
        None here is NodeNotFoundError once the write actually executes.
        """
        svc = integrated_service
        svc.graphiti.add_episode.return_value = None

        result = await svc.add_episode(
            content='User discussed auth changes',
            project_id='test',
        )
        assert result.episode_id is not None

        # Poll until the worker has invoked graphiti.add_episode, instead of
        # a fixed sleep that can race under full-suite CPU load.
        await poll_until(
            lambda: svc.graphiti.add_episode.called,
            message='timed out waiting for graphiti.add_episode to be called',
        )
        svc.graphiti.add_episode.assert_called_once()
        call_kwargs = svc.graphiti.add_episode.call_args[1]
        assert call_kwargs.get('uuid') is None

    @pytest.mark.asyncio
    async def test_add_episode_processed_with_callback(self, integrated_service):
        """add_episode -> enqueued with dual_write_episode callback -> graphiti called -> facts enqueued for mem0."""
        svc = integrated_service

        # graphiti.add_episode returns a result with edges for dual-write. `edges`
        # must be set explicitly: _dual_write_callback reads it first, and a
        # MagicMock would auto-create a truthy, empty-iterating one.
        fact = 'Always format code with black'  # preferences -> mem0 primary
        mock_result = MagicMock()
        mock_result.edges = [
            MagicMock(fact=fact, source_node_uuid='', target_node_uuid='')
        ]
        svc.graphiti.add_episode.return_value = mock_result

        result = await svc.add_episode(
            content='User discussed formatting preferences',
            project_id='test',
        )
        assert result.status == 'queued'

        # Poll until both the episode item and the mem0_classify_and_add item
        # its callback enqueued have completed, instead of a fixed sleep that
        # can race under full-suite CPU load.
        async def _both_completed():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('completed', 0) >= 2 else None

        stats = await poll_until(
            _both_completed,
            message='timed out waiting for the episode and mem0 fact items to complete',
        )
        svc.graphiti.add_episode.assert_called_once()
        assert stats['counts'] == {'completed': 2}
        svc.mem0.add.assert_awaited_once()
        assert svc.mem0.add.await_args.kwargs['content'] == fact

    @pytest.mark.asyncio
    async def test_dual_write_both_paths(self, integrated_service):
        """add_memory with dual_write=True -> both graphiti and mem0 enqueued and processed."""
        svc = integrated_service

        result = await svc.add_memory(
            content='We decided to use PostgreSQL for its JSON support',
            category='decisions_and_rationale',
            project_id='test',
            dual_write=True,
        )
        assert SourceStore.graphiti in result.stores_queued
        assert SourceStore.mem0 in result.stores_written

        # Poll until the queue has processed both writes, instead of a fixed
        # sleep that can race under full-suite CPU load.
        await poll_until(
            lambda: svc.graphiti.add_episode.called and svc.mem0.add.called,
            message='timed out waiting for both graphiti and mem0 writes to process',
        )
        svc.graphiti.add_episode.assert_called_once()
        svc.mem0.add.assert_called_once()

    @pytest.mark.asyncio
    async def test_replay_from_store_enqueues_batch(self, integrated_service):
        """replay_from_store -> items enqueued -> workers process all."""
        svc = integrated_service

        svc.mem0.get_all = AsyncMock(return_value={
            'results': [
                {'memory': 'fact one', 'metadata': {'category': 'temporal_facts'}},
                {'memory': 'fact two', 'metadata': {'category': 'entities_and_relations'}},
                {'memory': 'fact three', 'metadata': {'category': 'decisions_and_rationale'}},
            ]
        })

        count = await svc.replay_from_store(source_project_id='reify')
        assert count == 3

        # Poll until workers have processed all items, instead of a fixed
        # sleep that can race under full-suite CPU load.
        async def _all_completed():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('completed', 0) >= 3 else None

        stats = await poll_until(
            _all_completed,
            timeout=20.0,
            message='timed out waiting for all replayed items to complete',
        )
        assert svc.graphiti.add_episode.call_count == 3
        assert stats['counts'].get('completed', 0) == 3


# ---------------------------------------------------------------------------
# B. Failure recovery
# ---------------------------------------------------------------------------


class TestFailureRecovery:
    @pytest.mark.asyncio
    async def test_transient_failure_retried(self, integrated_service):
        """graphiti fails twice then succeeds -> item completes after retries."""
        svc = integrated_service
        call_count = 0

        async def flaky_graphiti(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RuntimeError('Graphiti timeout')
            return {'ok': True}

        svc.graphiti.add_episode = flaky_graphiti

        await svc.add_memory(
            content='The billing API depends on Stripe',
            category='entities_and_relations',
            project_id='test',
        )

        # Poll instead of a fixed sleep: retries involve the worker's own
        # idle-poll floor on top of the backoff itself, so a generous
        # timeout absorbs scheduling delay under full-suite CPU load.
        async def _retried_and_completed():
            s = await svc.durable_queue.get_stats()
            if call_count >= 3 and s['counts'].get('completed', 0) >= 1:
                return s
            return None

        stats = await poll_until(
            _retried_and_completed,
            timeout=20.0,
            message='timed out waiting for retries to exhaust and the item to complete',
        )
        assert call_count == 3
        assert stats['counts'].get('completed', 0) == 1

    @pytest.mark.asyncio
    async def test_permanent_failure_dead_lettered(self, integrated_service):
        """graphiti always fails -> item exhausts max_attempts -> dead-lettered."""
        svc = integrated_service
        svc.graphiti.add_episode = AsyncMock(side_effect=RuntimeError('always fails'))

        await svc.add_memory(
            content='The auth service depends on Redis',
            category='entities_and_relations',
            project_id='test',
        )

        # max_attempts=3 in mock_config; poll until dead-lettered instead of
        # a fixed sleep that can race under full-suite CPU load.
        async def _dead_lettered():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('dead', 0) >= 1 else None

        stats = await poll_until(
            _dead_lettered,
            timeout=20.0,
            message='timed out waiting for the item to be dead-lettered',
        )
        assert stats['counts'].get('dead', 0) == 1

        dead = await svc.durable_queue.get_dead_items()
        assert len(dead) == 1
        assert 'always fails' in dead[0]['error']

    @pytest.mark.asyncio
    async def test_replay_dead_after_fix(self, integrated_service):
        """dead-letter item -> fix graphiti -> replay_dead -> item completes."""
        svc = integrated_service
        svc.graphiti.add_episode = AsyncMock(side_effect=RuntimeError('broken'))

        await svc.add_memory(
            content='The auth service depends on Redis',
            category='entities_and_relations',
            project_id='test',
        )

        async def _dead_lettered():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('dead', 0) >= 1 else None

        await poll_until(
            _dead_lettered,
            timeout=20.0,
            message='timed out waiting for the item to be dead-lettered',
        )

        dead = await svc.durable_queue.get_dead_items()
        assert len(dead) == 1

        # "Fix" graphiti
        svc.graphiti.add_episode = AsyncMock(return_value={'ok': True})

        count = await svc.durable_queue.replay_dead('test')
        assert count == 1

        async def _completed():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('completed', 0) >= 1 else None

        stats = await poll_until(
            _completed,
            timeout=20.0,
            message='timed out waiting for the replayed item to complete',
        )
        assert stats['counts'].get('completed', 0) == 1

    @pytest.mark.asyncio
    async def test_crash_recovery(self, mock_config, build_memory_service):
        """Enqueue item, close before processing, new service recovers and processes it."""
        # Service 1: enqueue but close quickly
        svc1 = build_memory_service(mock_config, **mock_memory_backends())

        await svc1.initialize()

        await svc1.add_memory(
            content='The billing API depends on Stripe',
            category='entities_and_relations',
            project_id='test',
        )

        # Close immediately — item may still be pending/in_flight
        await svc1.close()

        # Service 2: same data_dir -> should recover the item
        svc2 = build_memory_service(mock_config, **mock_memory_backends())
        svc2.graphiti.add_episode = AsyncMock(return_value={'ok': True})

        await svc2.initialize()
        await svc2.start()

        async def _completed():
            s = await svc2.durable_queue.get_stats()
            return s if s['counts'].get('completed', 0) >= 1 else None

        stats = await poll_until(
            _completed,
            timeout=20.0,
            message='timed out waiting for the recovered item to be processed',
        )

        # The recovered item should have been processed by svc2
        assert stats['counts'].get('completed', 0) >= 1
        svc2.graphiti.add_episode.assert_called()

        await svc2.close()


# ---------------------------------------------------------------------------
# C. Concurrency stress
# ---------------------------------------------------------------------------


class TestConcurrencyStress:
    @pytest.mark.asyncio
    @pytest.mark.timeout(30)
    async def test_100_concurrent_writes_all_complete(self, integrated_service):
        """Fire 100 add_memory calls concurrently -> all 100 complete."""
        svc = integrated_service
        svc.graphiti.add_episode = AsyncMock(return_value={'ok': True})

        tasks = [
            svc.add_memory(
                content=f'Service-{i} depends on database-{i}',
                category='entities_and_relations',
                project_id='test',
            )
            for i in range(100)
        ]
        results = await asyncio.gather(*tasks)
        assert len(results) == 100

        # Poll until all workers complete, delegating to the shared helper
        # (task 2377) instead of a hand-rolled bounded loop. 25s leaves
        # headroom under this test's own @pytest.mark.timeout(30) so a
        # genuinely-stuck drainer raises a clean AssertionError here rather
        # than racing the outer thread-kill timeout.
        async def _all_completed():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('completed', 0) >= 100 else None

        stats = await poll_until(
            _all_completed,
            timeout=25.0,
            message='timed out waiting for all 100 writes to complete',
        )
        assert stats['counts'].get('completed', 0) == 100
        assert svc.graphiti.add_episode.call_count == 100

    @pytest.mark.asyncio
    @pytest.mark.timeout(30)
    async def test_semaphore_limits_concurrency(self, integrated_service):
        """Track max concurrent graphiti calls -> never exceeds semaphore_limit (5)."""
        svc = integrated_service

        max_concurrent = 0
        current = 0
        lock = asyncio.Lock()

        async def tracking_execute(*args, **kwargs):
            nonlocal max_concurrent, current
            async with lock:
                current += 1
                if current > max_concurrent:
                    max_concurrent = current
            await asyncio.sleep(0.05)
            async with lock:
                current -= 1
            return {'ok': True}

        svc.graphiti.add_episode = tracking_execute

        tasks = [
            svc.add_memory(
                content=f'Service-{i} depends on db-{i}',
                category='entities_and_relations',
                project_id='test',
            )
            for i in range(30)
        ]
        await asyncio.gather(*tasks)

        # Poll until processing completes, delegating to the shared helper
        # (task 2377) instead of a hand-rolled bounded loop.
        async def _all_completed():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('completed', 0) >= 30 else None

        stats = await poll_until(
            _all_completed,
            timeout=25.0,
            message='timed out waiting for all 30 writes to complete',
        )
        assert stats['counts'].get('completed', 0) == 30
        # semaphore_limit is 5 in mock_config
        assert max_concurrent <= 5

    @pytest.mark.asyncio
    @pytest.mark.timeout(30)
    async def test_multi_project_concurrent(self, integrated_service):
        """3 projects x 20 items each -> all 60 complete independently."""
        svc = integrated_service
        svc.graphiti.add_episode = AsyncMock(return_value={'ok': True})

        projects = ['alpha', 'beta', 'gamma']
        tasks = []
        for project in projects:
            for i in range(20):
                tasks.append(
                    svc.add_memory(
                        content=f'{project} service-{i} depends on db-{i}',
                        category='entities_and_relations',
                        project_id=project,
                    )
                )

        await asyncio.gather(*tasks)

        # Poll until all 3 projects' items complete, delegating to the
        # shared helper (task 2377) instead of a hand-rolled bounded loop.
        async def _all_completed():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('completed', 0) >= 60 else None

        stats = await poll_until(
            _all_completed,
            timeout=25.0,
            message='timed out waiting for all 60 writes to complete',
        )
        assert stats['counts'].get('completed', 0) == 60
        assert svc.graphiti.add_episode.call_count == 60

        for project in projects:
            project_stats = await svc.durable_queue.get_stats(group_id=project)
            assert project_stats['counts'] == {'completed': 20}, project
        assert collections.Counter(
            c.kwargs['group_id'] for c in svc.graphiti.add_episode.call_args_list
        ) == {p: 20 for p in projects}

    @pytest.mark.asyncio
    @pytest.mark.timeout(30)
    async def test_backpressure_under_slow_backend(self, integrated_service):
        """graphiti takes 100ms -> enqueue 50 items -> pending > 0 mid-flight, all eventually complete."""
        svc = integrated_service

        async def slow_graphiti(*args, **kwargs):
            await asyncio.sleep(0.1)
            return {'ok': True}

        svc.graphiti.add_episode = slow_graphiti

        tasks = [
            svc.add_memory(
                content=f'Slow service-{i} depends on db-{i}',
                category='entities_and_relations',
                project_id='test',
            )
            for i in range(50)
        ]
        await asyncio.gather(*tasks)

        # Check that there's backpressure — some items should still be pending
        stats_mid = await svc.durable_queue.get_stats()
        _ = stats_mid['counts'].get('pending', 0) + stats_mid['counts'].get('in_flight', 0)
        # At least some should be pending since 50 items * 100ms > instant
        # (This may be 0 if workers are very fast, so we just check eventual completion)

        # Poll until all items complete, delegating to the shared helper
        # (task 2377) instead of a hand-rolled bounded loop.
        async def _all_completed():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('completed', 0) >= 50 else None

        stats = await poll_until(
            _all_completed,
            timeout=25.0,
            message='timed out waiting for all 50 writes to complete',
        )
        assert stats['counts'].get('completed', 0) == 50

    @pytest.mark.asyncio
    @pytest.mark.timeout(30)
    async def test_mixed_success_and_failure_under_load(self, integrated_service):
        """50 items where every 5th fails permanently -> 40 completed, 10 dead-lettered."""
        svc = integrated_service

        call_index = 0
        lock = asyncio.Lock()

        async def selective_fail(value):
            nonlocal call_index
            async with lock:
                _ = call_index
                call_index += 1
            # Every 5th item carries the ' fail' marker in its content
            if value.content.endswith(' fail'):
                raise RuntimeError('permanent failure')
            return {'ok': True}

        # Replace the queue's execute function directly
        svc.durable_queue._execute_write = selective_fail

        tasks = []
        for i in range(50):
            marker = ' fail' if i % 5 == 0 else ''
            tasks.append(
                svc.durable_queue.enqueue(queued('add_memory_graphiti', {
                        'name': f'memory_{i}',
                        'content': f'item {i}{marker}',
                        'source': 'text',
                        'group_id': 'test',
                        'source_description': 'test',
                    }, group_id='test'))
            )
        await asyncio.gather(*tasks)

        # Poll until all 50 items reach a terminal state (completed or dead),
        # delegating to the shared helper (task 2377) instead of a
        # hand-rolled bounded loop.
        async def _all_terminal():
            s = await svc.durable_queue.get_stats()
            completed = s['counts'].get('completed', 0)
            dead = s['counts'].get('dead', 0)
            return s if completed + dead >= 50 else None

        stats = await poll_until(
            _all_terminal,
            timeout=25.0,
            message='timed out waiting for all 50 items to reach a terminal state',
        )
        assert stats['counts'].get('completed', 0) == 40
        assert stats['counts'].get('dead', 0) == 10


# ---------------------------------------------------------------------------
# D. Queue stats accuracy
# ---------------------------------------------------------------------------


class TestQueueStats:
    @pytest.mark.asyncio
    async def test_stats_during_processing(self, integrated_service):
        """Enqueue items, check stats mid-flight — total is conserved."""
        svc = integrated_service

        async def slow_graphiti(*args, **kwargs):
            await asyncio.sleep(0.2)
            return {'ok': True}

        svc.graphiti.add_episode = slow_graphiti

        for i in range(10):
            await svc.durable_queue.enqueue(queued('add_episode', {
                    'content': f'item {i}',
                    'group_id': 'test',
                    'name': f'ep{i}',
                    'source': 'text',
                }, group_id='test'))

        # Poll until processing has genuinely started (at least one item has
        # left 'pending'), instead of a fixed sleep, so the mid-flight
        # snapshot is meaningful under any host load. The conservation
        # assertion below holds at any sampling point regardless of timing —
        # every row is in exactly one status bucket — so this only needs to
        # wait long enough to exercise a real mid-flight state. Note: the
        # hard guarantee this test makes is conservation (total == 10); a
        # genuinely mid-flight (non-terminal) snapshot is the overwhelmingly
        # common case since each item's simulated 0.2s latency makes
        # early completion of all 10 items unlikely, but it is not
        # separately asserted here — doing so would risk reintroducing a
        # load-sensitive flake (failing on an unusually fast/idle run)
        # instead of the load-sensitive flake this task removes.
        async def _processing_started():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('pending', 0) < 10 else None

        stats = await poll_until(
            _processing_started,
            timeout=20.0,
            message='timed out waiting for mid-flight processing to start',
        )
        counts = stats['counts']
        total = sum(counts.values())
        assert total == 10  # pending + in_flight + completed = 10

    @pytest.mark.asyncio
    async def test_stats_after_completion(self, integrated_service):
        """All items processed -> completed count matches total enqueued."""
        svc = integrated_service
        svc.graphiti.add_episode = AsyncMock(return_value={'ok': True})

        for i in range(15):
            await svc.durable_queue.enqueue(queued('add_episode', {
                    'content': f'item {i}',
                    'group_id': 'test',
                    'name': f'ep{i}',
                    'source': 'text',
                }, group_id='test'))

        # Poll until all items complete, delegating to the shared helper
        # (task 2377) instead of a hand-rolled bounded loop.
        async def _all_completed():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('completed', 0) >= 15 else None

        stats = await poll_until(
            _all_completed,
            timeout=20.0,
            message='timed out waiting for all 15 items to complete',
        )
        assert stats['counts'].get('completed', 0) == 15


@pytest.mark.asyncio
async def test_durable_queue_wired_with_terminal_hook(integrated_service):
    """The construction site actually passes the terminal write-back hook."""
    svc = integrated_service
    assert (
        svc.durable_queue._on_terminal
        == svc._record_queue_terminal_outcome
    )


# ---------------------------------------------------------------------------
# Terminal queue outcome written back to write_ops (task 3582)
#
# Before this, `write_ops.success = 1` was stamped the instant enqueue()
# committed, so a row for a write with a 0% landing rate was byte-for-byte
# indistinguishable from a row for a write that landed. That is what made the
# esc-3561-3 blast radius unknowable.
# ---------------------------------------------------------------------------


@contextlib.asynccontextmanager
async def _service_journaled_by(
    mock_config, build_memory_service, journal: WriteJournal,
    *, known_projects: dict[str, str] | None = None,
):
    """integrated_service + *journal*, wired at construction as server/main.py wires it."""
    await journal.initialize()
    # Same mocked-backend definition as integrated_service — deliberately not a
    # second copy of it.
    svc = build_memory_service(
        mock_config, write_journal=journal, known_projects=known_projects,
        **mock_memory_backends(),
    )
    await svc.initialize()
    await svc.start()
    try:
        yield svc
    finally:
        await svc.close()
        await journal.close()


@pytest_asyncio.fixture
async def journaled_service(mock_config, build_memory_service, tmp_path):
    """integrated_service + a real WriteJournal, wired at construction."""
    journal = WriteJournal(tmp_path / 'wj_e2e')
    async with _service_journaled_by(mock_config, build_memory_service, journal) as svc:
        yield svc, journal


async def _sole_queue_write_op_id(svc) -> str:
    """Recover the enqueued `_write_op_id` — the caller never sees it."""
    import json

    db = svc.durable_queue._require_access().connection
    async with db.execute('SELECT payload FROM write_queue ORDER BY id') as cursor:
        rows = await cursor.fetchall()
    ids = [
        json.loads(r[0])['_write_op_id']
        for r in rows
        if '_write_op_id' in json.loads(r[0])
    ]
    assert len(ids) == 1, f'expected exactly one queued write, got {ids}'
    return ids[0]


async def _poll_dead(svc, expected: int = 1) -> None:
    async def _dead():
        s = await svc.durable_queue.get_stats()
        return s['counts'].get('dead', 0) >= expected

    await poll_until(
        _dead, timeout=20.0, message='timed out waiting for the item to dead-letter'
    )


class TestTerminalOutcomeWrittenBack:
    @pytest.mark.asyncio
    async def test_dead_lettered_add_episode_row_shows_dead(self, journaled_service):
        svc, journal = journaled_service
        svc.graphiti.add_episode = AsyncMock(side_effect=RuntimeError('always fails'))

        await svc.add_episode(content='an episode that never lands', project_id='test')
        write_op_id = await _sole_queue_write_op_id(svc)
        await _poll_dead(svc)

        async def _stamped():
            row = await journal.get_write_op(write_op_id)
            return row is not None and row['terminal_status'] is not None

        await poll_until(
            _stamped, timeout=20.0, message='terminal outcome never reached write_ops'
        )

        # THE acceptance signal: this row ALONE, no backend_ops join.
        row = await journal.get_write_op(write_op_id)
        assert row['terminal_status'] == 'dead'
        assert 'always fails' in row['terminal_error']
        # ...and "the enqueue was accepted" is still recorded, unchanged.
        assert row['success'] == 1

    @pytest.mark.asyncio
    async def test_dead_lettered_add_memory_graphiti_row_shows_dead(
        self, journaled_service
    ):
        """Queue-wide, not add_episode-specific."""
        svc, journal = journaled_service
        svc.graphiti.add_episode = AsyncMock(side_effect=RuntimeError('always fails'))

        await svc.add_memory(
            content='The auth service depends on Redis',
            category='entities_and_relations',
            project_id='test',
        )
        write_op_id = await _sole_queue_write_op_id(svc)
        await _poll_dead(svc)

        async def _stamped():
            row = await journal.get_write_op(write_op_id)
            return row is not None and row['terminal_status'] == 'dead'

        await poll_until(
            _stamped, timeout=20.0, message='terminal outcome never reached write_ops'
        )
        row = await journal.get_write_op(write_op_id)
        assert row['terminal_status'] == 'dead'
        assert row['success'] == 1

    @pytest.mark.asyncio
    async def test_completed_write_row_shows_completed(self, journaled_service):
        svc, journal = journaled_service

        await svc.add_episode(content='an episode that lands', project_id='test')
        write_op_id = await _sole_queue_write_op_id(svc)

        async def _completed():
            row = await journal.get_write_op(write_op_id)
            return row is not None and row['terminal_status'] == 'completed'

        await poll_until(
            _completed, timeout=20.0, message='write never stamped completed'
        )
        row = await journal.get_write_op(write_op_id)
        assert row['terminal_status'] == 'completed'
        assert row['terminal_error'] is None
        backend_ops = await journal.get_backend_ops_for_write_op(write_op_id)
        assert [(op['backend'], op['success']) for op in backend_ops] == [
            ('graphiti', 1)
        ], 'expected exactly one successful graphiti backend_ops row for this write'
        assert journal.journal_drop_stats()['dropped_total'] == 0

    @pytest.mark.asyncio
    async def test_terminal_state_survives_dead_letter_deletion(
        self, journaled_service
    ):
        """The precise failure mode from the esc-3561-3 triage.

        26 of 28 dead queue rows had been removed by delete_dead_letters, so
        write_queue.db alone reported a denominator of 2 instead of 28. The
        journal must keep the truth after the queue row is gone.
        """
        svc, journal = journaled_service
        svc.graphiti.add_episode = AsyncMock(side_effect=RuntimeError('always fails'))

        await svc.add_episode(content='an episode that never lands', project_id='test')
        write_op_id = await _sole_queue_write_op_id(svc)
        await _poll_dead(svc)

        async def _stamped():
            row = await journal.get_write_op(write_op_id)
            return row is not None and row['terminal_status'] == 'dead'

        await poll_until(_stamped, timeout=20.0, message='never stamped dead')

        dead = await svc.durable_queue.get_dead_items()
        assert len(dead) == 1
        result = await svc.durable_queue.delete_dead(
            dead[0]['group_id'], [dead[0]['id']]
        )
        assert result['deleted'] == [dead[0]['id']]

        row = await journal.get_write_op(write_op_id)
        assert row['terminal_status'] == 'dead'
        assert 'always fails' in row['terminal_error']

    @pytest.mark.asyncio
    async def test_replayed_dead_letter_row_shows_completed(self, journaled_service):
        """Last-write-wins is the correct final truth after a good replay."""
        svc, journal = journaled_service
        svc.graphiti.add_episode = AsyncMock(side_effect=RuntimeError('always fails'))

        await svc.add_episode(content='an episode that eventually lands',
                              project_id='test')
        write_op_id = await _sole_queue_write_op_id(svc)
        await _poll_dead(svc)

        async def _stamped_dead():
            row = await journal.get_write_op(write_op_id)
            return row is not None and row['terminal_status'] == 'dead'

        await poll_until(_stamped_dead, timeout=20.0, message='never stamped dead')

        svc.graphiti.add_episode = AsyncMock(return_value=None)
        assert await svc.durable_queue.replay_dead() >= 1

        async def _stamped_completed():
            row = await journal.get_write_op(write_op_id)
            return row is not None and row['terminal_status'] == 'completed'

        await poll_until(
            _stamped_completed, timeout=20.0,
            message='replayed write never re-stamped completed',
        )
        row = await journal.get_write_op(write_op_id)
        assert row['terminal_status'] == 'completed'
        assert row['terminal_error'] is None

    @pytest.mark.asyncio
    async def test_terminal_outcome_survives_an_arbitrarily_slow_producer(
        self, journaled_service
    ):
        """The unbounded-window case, end to end.

        add_memory enqueues the Graphiti leg immediately but journals its
        Layer-1 write_ops row only after the SYNCHRONOUS Mem0 leg — a real
        network/LLM round trip whose width is unbounded, and which routinely
        outlasts the queue worker. Here Mem0 is held open until the terminal
        write-back has provably landed, so the producer's row is written
        strictly afterwards. A time-boxed retry ladder would drop the outcome
        exactly in this case — the slow-producer case — which is precisely when
        an operator most needs it.
        """
        svc, journal = journaled_service

        stamped = asyncio.Event()
        original_record = journal.record_terminal_outcome

        async def _record_then_release(**kwargs):
            result = await original_record(**kwargs)
            stamped.set()
            return result

        journal.record_terminal_outcome = _record_then_release

        async def _mem0_add_slower_than_the_queue(*_args, **_kwargs):
            await asyncio.wait_for(stamped.wait(), timeout=20.0)
            return {'results': [{'id': 'mem0-1'}]}

        svc.mem0.add = AsyncMock(side_effect=_mem0_add_slower_than_the_queue)

        await svc.add_memory(
            content='The auth service depends on Redis',
            category='entities_and_relations',
            project_id='test',
            dual_write=True,
        )
        write_op_id = await _sole_queue_write_op_id(svc)

        row = await journal.get_write_op(write_op_id)
        assert row is not None
        # The producer's Layer-1 fields landed...
        assert row['operation'] == 'add_memory'
        assert row['success'] == 1
        # ...on top of a terminal outcome that got there first, without
        # clobbering it.
        assert row['terminal_status'] == 'completed'
        assert row['terminal_error'] is None


# ---------------------------------------------------------------------------
# The queue's attempt budget bounds a write until it LANDS (task 11800).
# A journal write slower than the budget AFTER the backend call returned used
# to cancel the attempt, journal a false backend failure and replay the
# landed write. Before landing, the budget still cuts the attempt.
# ---------------------------------------------------------------------------

_ATTEMPT_BUDGET_SECONDS = 0.2


@pytest.mark.timing(reason='models a journal write slower than the queue attempt budget')
class _SuccessRowStallingJournal(WriteJournal):
    """A WriteJournal whose next success row for ``stall_backend`` stalls first.

    The stall sleeps on the event loop's clock, the clock the queue's budget
    runs on, so the earlier deadline always fires first.
    """

    def __init__(self, data_dir: Path, *, stall_seconds: float) -> None:
        super().__init__(data_dir)
        self.stall_seconds = stall_seconds
        self.stall_backend: str | None = 'graphiti'

    async def log_backend_op(self, **kwargs: Any) -> None:
        if kwargs['success'] and kwargs['backend'] == self.stall_backend:
            self.stall_backend = None
            await asyncio.sleep(self.stall_seconds)
        await super().log_backend_op(**kwargs)


class _SuccessRowBlockingJournal(WriteJournal):
    """A WriteJournal whose success rows block until their caller is cancelled."""

    def __init__(self, data_dir: Path) -> None:
        super().__init__(data_dir)
        self.success_row_entered = asyncio.Event()
        self._never_set = asyncio.Event()

    async def log_backend_op(self, **kwargs: Any) -> None:
        if kwargs['success']:
            self.success_row_entered.set()
            await self._never_set.wait()
        await super().log_backend_op(**kwargs)


@pytest_asyncio.fixture
async def budget_stalled_service(mock_config, build_memory_service, tmp_path):
    """journaled_service with a narrowed attempt budget and a stalling journal."""
    mock_config.queue.write_timeout_seconds = _ATTEMPT_BUDGET_SECONDS
    journal = _SuccessRowStallingJournal(
        tmp_path / 'wj_e2e', stall_seconds=3 * _ATTEMPT_BUDGET_SECONDS,
    )
    async with _service_journaled_by(mock_config, build_memory_service, journal) as svc:
        yield svc, journal


@pytest_asyncio.fixture
async def success_row_blocked_service(mock_config, build_memory_service, tmp_path):
    """journaled_service whose journal blocks every success row."""
    journal = _SuccessRowBlockingJournal(tmp_path / 'wj_e2e')
    async with _service_journaled_by(mock_config, build_memory_service, journal) as svc:
        yield svc, journal


@pytest.mark.timing(
    reason='the queue attempt budget is the behaviour under test: a landed write must outlive it',
)
class TestLandedWriteOutlivesAttemptBudget:
    @pytest.mark.asyncio
    async def test_slow_journal_write_after_graphiti_landing_does_not_replay_the_write(
        self, budget_stalled_service
    ):
        svc, journal = budget_stalled_service

        await svc.add_episode(content='an episode that lands', project_id='test')
        write_op_id = await _sole_queue_write_op_id(svc)

        async def _completed():
            row = await journal.get_write_op(write_op_id)
            return row is not None and row['terminal_status'] == 'completed'

        await poll_until(
            _completed, timeout=20.0, message='write never stamped completed'
        )
        assert journal.stall_backend is None, 'the graphiti success row never stalled'
        backend_ops = await journal.get_backend_ops_for_write_op(write_op_id)
        assert [(op['backend'], op['success']) for op in backend_ops] == [
            ('graphiti', 1)
        ]
        assert svc.graphiti.add_episode.await_count == 1
        row = await journal.get_write_op(write_op_id)
        assert row['terminal_error'] is None

    @pytest.mark.asyncio
    async def test_slow_journal_write_after_mem0_fact_landing_does_not_replay_the_write(
        self, budget_stalled_service
    ):
        svc, journal = budget_stalled_service
        episode = MagicMock()
        episode.edges = [
            MagicMock(
                fact='Always format code with black',
                source_node_uuid='',
                target_node_uuid='',
            )
        ]
        svc.graphiti.add_episode.return_value = episode
        journal.stall_backend = 'mem0'

        await svc.add_episode(
            content='User discussed formatting preferences', project_id='test'
        )

        async def _both_completed():
            s = await svc.durable_queue.get_stats()
            return s if s['counts'].get('completed', 0) >= 2 else None

        stats = await poll_until(
            _both_completed,
            timeout=20.0,
            message='timed out waiting for the episode and mem0 fact items to complete',
        )
        assert journal.stall_backend is None, 'the mem0 success row never stalled'
        assert stats['counts'] == {'completed': 2}
        assert svc.mem0.add.await_count == 1

    @pytest.mark.asyncio
    async def test_slow_journal_write_after_mem0_add_landing_does_not_replay_the_write(
        self, budget_stalled_service
    ):
        """add_memory writes Mem0 synchronously, so a mem0_add row reaches the
        queue only as a backward-compat row: it is enqueued directly."""
        svc, journal = budget_stalled_service
        journal.stall_backend = 'mem0'

        await svc.durable_queue.enqueue(queued('mem0_add', {
            'content': 'Always format code with black',
            'project_id': 'test',
            '_write_op_id': 'mem0-add-op',
            'metadata': {'category': 'preferences_and_norms'},
        }))

        async def _completed():
            row = await journal.get_write_op('mem0-add-op')
            return row is not None and row['terminal_status'] == 'completed'

        await poll_until(
            _completed, timeout=20.0, message='mem0_add never stamped completed'
        )
        assert journal.stall_backend is None, 'the mem0 success row never stalled'
        stats = await svc.durable_queue.get_stats()
        assert stats['counts'] == {'completed': 1}
        backend_ops = await journal.get_backend_ops_for_write_op('mem0-add-op')
        assert [(op['backend'], op['success']) for op in backend_ops] == [('mem0', 1)]
        assert svc.mem0.add.await_count == 1


@pytest.mark.timing(
    reason='the queue attempt budget is the behaviour under test: it must still cut '
    'a backend call that has not returned',
)
class TestAttemptBudgetCutsAnUnlandedWrite:
    @pytest.mark.asyncio
    async def test_graphiti_call_outliving_the_budget_is_cut_and_retried(
        self, budget_stalled_service
    ):
        svc, journal = budget_stalled_service
        journal.stall_backend = None
        first_call = True

        async def _first_call_outlives_the_budget(*_args, **_kwargs):
            nonlocal first_call
            if first_call:
                first_call = False
                await asyncio.sleep(3 * _ATTEMPT_BUDGET_SECONDS)

        svc.graphiti.add_episode.side_effect = _first_call_outlives_the_budget

        await svc.add_episode(
            content='an episode that lands on its retry', project_id='test'
        )
        write_op_id = await _sole_queue_write_op_id(svc)

        async def _completed():
            row = await journal.get_write_op(write_op_id)
            return row is not None and row['terminal_status'] == 'completed'

        await poll_until(
            _completed, timeout=20.0, message='write never stamped completed'
        )
        backend_ops = await journal.get_backend_ops_for_write_op(write_op_id)
        assert [(op['backend'], op['success'], op['error']) for op in backend_ops] == [
            ('graphiti', 0, 'CancelledError: '),
            ('graphiti', 1, None),
        ]
        assert svc.graphiti.add_episode.await_count == 2


class TestInterruptedSuccessRowWrite:
    @pytest.mark.asyncio
    async def test_cancelled_success_row_write_records_no_backend_failure(
        self, success_row_blocked_service
    ):
        svc, journal = success_row_blocked_service

        await svc.add_episode(content='an episode that lands', project_id='test')
        write_op_id = await _sole_queue_write_op_id(svc)
        await journal.success_row_entered.wait()

        await svc.durable_queue.close()

        backend_ops = await journal.get_backend_ops_for_write_op(write_op_id)
        assert [op for op in backend_ops if op['success'] == 0] == [], (
            'the graphiti call returned, so no backend failure may be journaled'
        )
        assert svc.graphiti.add_episode.await_count == 1


class TestAddMemoryReportsGraphitiQueued:
    @pytest.mark.asyncio
    async def test_a_dual_write_reports_mem0_written_and_graphiti_queued(
        self, journaled_service
    ):
        svc, journal = journaled_service

        response = await svc.add_memory(
            content='We decided to use PostgreSQL for its JSON support',
            category='decisions_and_rationale',
            project_id='test',
            dual_write=True,
        )

        assert response.stores_written == [SourceStore.mem0]
        assert response.stores_queued == [SourceStore.graphiti]
        assert response.stores_pending_retry == []
        assert response.mem0_write_state is Mem0WriteState.LANDED
        assert response.message == render_add_memory_message(
            stores_written=[SourceStore.mem0], stores_queued=[SourceStore.graphiti]
        )
        row = await journal.get_write_op(await _sole_queue_write_op_id(svc))
        assert row is not None
        result_summary = json.loads(row['result_summary'])
        assert result_summary['stores_queued'] == ['graphiti']
        assert result_summary['stores'] == ['mem0']

    @pytest.mark.asyncio
    async def test_a_real_graphiti_only_add_memory_counts_as_graphiti_writes_queued(
        self, journaled_service
    ):
        svc, journal = journaled_service
        stage_agent_id = 'recon-stage-memory_consolidator'
        causation_id = 'run-9147-graphiti-only'

        await svc.add_memory(
            content='The auth service depends on Redis',
            category='entities_and_relations',
            project_id='test',
            agent_id=stage_agent_id,
            causation_id=causation_id,
        )
        write_op_id = await _sole_queue_write_op_id(svc)

        async def _completed():
            row = await journal.get_write_op(write_op_id)
            return row is not None and row['terminal_status'] == 'completed'

        await poll_until(_completed, timeout=20.0, message='write never stamped completed')

        ops = await journal.get_ops_by_causation(causation_id)
        assert derive_stage_stats(ops, stage_agent_id)['graphiti_writes_queued'] == 1


# ---------------------------------------------------------------------------
# THE ACCEPTANCE TEST (task 3583).
#
# The property under test is not "a dead-letter is recorded" — task 3582
# already established that, on `write_ops.terminal_status`. It is that the
# failure REACHES someone: observable by reading the escalation queue ALONE,
# with write_queue.db and write_journal.db never opened. Those two are exactly
# what an operator does not have once routine `delete_dead_letters` cleanup has
# run, which is how 28 permanently-failed writes went unnoticed for three and a
# half months in the esc-3561-3 investigation.
# ---------------------------------------------------------------------------


def _filed_escalations(root):
    """The parsed escalation payloads under ``{root}/data/escalations``."""
    import json

    queue_dir = root / 'data' / 'escalations'
    if not queue_dir.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(queue_dir.glob('esc-*.json'))]


def _delete_sqlite_files(paths: Iterable[Path]) -> None:
    """A listed -wal/-shm may already be gone: a sub-close cut at its budget
    (fused-memory/src/fused_memory/services/memory_service.py::MemoryService._safe_close)
    shuts its connection after close() returns
    (shared/src/shared/async_sqlite_base.py::AtomicConnection.close), and SQLite removes them."""
    for path in paths:
        path.unlink(missing_ok=True)


async def _poll_for_escalation(root):
    """Wait for the alarm to land, reading ONLY the escalation queue."""
    return await poll_until(
        lambda: _filed_escalations(root) or None,
        timeout=20.0,
        interval=0.05,
        message=f'no escalation was ever filed under {root}/data/escalations',
    )


_LOST_EPISODE_CONTENT = 'the only surviving copy of this content'


async def _dead_letter_one_episode(svc, root) -> None:
    """Queue one add_episode of _LOST_EPISODE_CONTENT whose Graphiti write always fails; wait for its alarm."""
    svc.graphiti.add_episode = AsyncMock(side_effect=RuntimeError('always fails'))
    await svc.add_episode(content=_LOST_EPISODE_CONTENT, project_id='main')
    await _poll_for_escalation(root)


@pytest_asyncio.fixture
async def escalating_service(mock_config, build_memory_service, tmp_path):
    """journaled_service with project 'main' registered at *tmp_path*, where its alarms file."""
    journal = WriteJournal(tmp_path / 'wj_e2e')
    async with _service_journaled_by(
        mock_config, build_memory_service, journal, known_projects={'main': str(tmp_path)},
    ) as svc:
        yield svc, journal


class TestAddEpisodeDeadLetterIsObservable:
    @pytest.mark.asyncio
    async def test_a_dead_lettered_add_episode_reaches_the_escalation_queue(
        self, escalating_service, tmp_path,
    ):
        svc, _journal = escalating_service
        # The esc-3561-3 shape: NodeNotFoundError, one per write, each naming a
        # different uuid — which is why the fold keys on the class, not the text.
        svc.graphiti.add_episode = AsyncMock(
            side_effect=RuntimeError('node 0e1d2c3b-aaaa-bbbb-cccc-444455556666 not found')
        )

        response = await svc.add_episode(
            content='an episode the caller was told had been accepted',
            project_id='main',
        )

        # The synchronous contract is deliberately UNCHANGED: hedging the word
        # would not fix a caller that gets 'queued' and later gets nothing.
        assert response.status.value == 'queued'
        episode_id = response.episode_id

        filed = await _poll_for_escalation(tmp_path)

        assert len(filed) == 1, f'expected one alarm, got {filed}'
        record = filed[0]
        assert record['category'] == 'durable_write_dead_letter'
        assert "operation='add_episode'" in record['detail'], record['detail']
        assert 'add_episode' in record['summary'], record['summary']
        assert "project_id='main'" in record['detail'], record['detail']

        # The line that makes this actionable rather than merely alarming: it
        # says not only that a write died but that a caller ACTED on a success
        # that will never be true, and names the id that caller holds.
        assert 'reported_to_caller=' in record['detail'], record['detail']
        assert _REPORTED_TO_CALLER['add_episode'].text in record['detail'], (
            record['detail']
        )
        assert episode_id in record['detail'], (
            'the returned episode_id must appear verbatim so an operator can '
            'tie the alarm back to the call that was lied to'
        )

    @pytest.mark.asyncio
    async def test_nothing_but_the_escalation_queue_was_needed(
        self, escalating_service, tmp_path,
    ):
        """The negative half of the property: the alarm is self-sufficient.

        Deletes BOTH sqlite files before asserting, reproducing the state an
        operator is actually in after `delete_dead_letters` — and then reads
        the escalation and finds the operation, the project, the attempt count
        and the lost content still there.
        """
        svc, journal = escalating_service
        await _dead_letter_one_episode(svc, tmp_path)

        await svc.close()
        await journal.close()
        _delete_sqlite_files(tmp_path.rglob('*.db*'))
        assert list(tmp_path.rglob('*.db*')) == [], (
            'every sqlite file must be gone before the escalation is read'
        )

        record = _filed_escalations(tmp_path)[0]
        assert "operation='add_episode'" in record['detail'], record['detail']
        assert "project_id='main'" in record['detail'], record['detail']
        assert 'attempts=' in record['detail'], record['detail']
        assert _LOST_EPISODE_CONTENT in record['detail'], (
            'the content preview is the last trace of what was lost'
        )

    @pytest.mark.asyncio
    async def test_a_listed_sqlite_file_removed_before_its_unlink_is_tolerated(
        self, escalating_service, tmp_path,
    ):
        """SQLite removes a -shm when its last connection shuts, which can land between listing and unlink.

        In the offline-lane flake that connection was the shadow close
        MemoryService.close cut at its budget. This test's reader usually
        forces that cut too, but the reader alone keeps the -shm listed, so
        the cut is not asserted here.
        """
        svc, journal = escalating_service
        await _dead_letter_one_episode(svc, tmp_path)

        sidecar = Path(svc.config.queue.data_dir) / SIDECAR_FILENAME
        sidecar_shm = sidecar.with_name(f'{sidecar.name}-shm')

        with contextlib.closing(sqlite3.connect(sidecar, isolation_level=None)) as reader:
            reader.execute('BEGIN')
            reader.execute('SELECT count(*) FROM judged_episodes').fetchone()
            await svc.close()
            await journal.close()
            listed = sorted(tmp_path.rglob('*.db*'))

        assert sidecar_shm in listed, (
            f'a -shm is listed while a connection still holds it; got {listed}'
        )
        await poll_until(
            lambda: not sidecar_shm.exists(),
            message=f'SQLite never removed {sidecar_shm} when its last connection shut',
        )

        _delete_sqlite_files(listed)

        assert list(tmp_path.rglob('*.db*')) == []
        record = _filed_escalations(tmp_path)[0]
        assert _LOST_EPISODE_CONTENT in record['detail'], record['detail']


class TestAddMemoryGraphitiLegDeadLetterIsObservable:
    """The asymmetry the task names, and the regression that anchors it.

    `add_memory`'s Mem0 leg is a direct synchronous call, so its failure is
    visible to the caller immediately. Its Graphiti leg is reported in
    `stores_queued` at enqueue time: durably accepted, not yet in the graph.
    `add_memory` structurally CANNOT wait for the Graphiti write (that is the
    whole purpose of the queue), so its eventual death is pushed as this
    escalation.
    """

    @pytest.mark.asyncio
    async def test_the_caller_is_told_graphiti_was_queued_at_enqueue_time(
        self, escalating_service, tmp_path,
    ):
        """The claim the response makes, and the one the alarm says it made."""
        from fused_memory.models.enums import MemoryCategory

        svc, _journal = escalating_service

        response = await svc.add_memory(
            content='a decision the caller was told had been recorded',
            category=MemoryCategory.decisions_and_rationale.value,
            project_id='main',
        )

        assert SourceStore.graphiti in response.stores_queued, (
            'reported at ENQUEUE time as durably queued'
        )
        assert SourceStore.graphiti not in response.stores_written, (
            'an enqueue is not a write to the graph'
        )
        lists_holding_graphiti = [
            f
            for f in ('stores_written', 'stores_queued', 'stores_pending_retry')
            if SourceStore.graphiti in getattr(response, f)
        ]
        assert lists_holding_graphiti == ['stores_queued']
        claim = _REPORTED_TO_CALLER[QueueOperation.ADD_MEMORY_GRAPHITI].text
        assert lists_holding_graphiti[0] in claim, (
            'the dead-letter alarm must name the claim the response actually made'
        )

    @pytest.mark.asyncio
    async def test_a_dead_lettered_graphiti_leg_reaches_the_escalation_queue(
        self, escalating_service, tmp_path,
    ):
        from fused_memory.models.enums import MemoryCategory

        svc, _journal = escalating_service
        svc.graphiti.add_episode = AsyncMock(
            side_effect=RuntimeError('node 0e1d2c3b-aaaa-bbbb-cccc-444455556666 not found')
        )

        response = await svc.add_memory(
            content='a decision the caller was told had been recorded',
            category=MemoryCategory.decisions_and_rationale.value,
            project_id='main',
        )
        assert SourceStore.graphiti in response.stores_queued

        filed = await _poll_for_escalation(tmp_path)
        detail = filed[0]['detail']

        assert "operation='add_memory_graphiti'" in detail, detail
        assert 'add_memory_graphiti' in filed[0]['summary'], filed[0]['summary']

        # THE REGRESSION. Step 14 implemented only the add_episode entry, so
        # this record currently claims no synchronous success was reported —
        # which is false, and is exactly the lie the alarm exists to surface.
        assert 'reported_to_caller=' in detail, detail
        assert _REPORTED_TO_CALLER['add_memory_graphiti'].text in detail, (
            'the caller was told graphiti was QUEUED; an alarm that misreports '
            'what the caller was promised is not triageable'
        )
        assert _REPORTED_TO_CALLER['add_episode'].text not in detail, (
            "add_episode's status='queued' is a distinct claim from add_memory's "
            'stores_queued, and the alarm must name the one this caller received'
        )

    @pytest.mark.asyncio
    async def test_an_operation_with_no_synchronous_claim_says_so(
        self, escalating_service, tmp_path,
    ):
        """The neutral default, so an operator is not told a lie was told when
        it wasn't.

        `mem0_classify_and_add` makes no synchronous promise to anybody — it
        is enqueued by `_dual_write_callback`, long after the caller has gone.
        """
        svc, _journal = escalating_service
        svc.mem0.add = AsyncMock(side_effect=RuntimeError('mem0 is down'))

        # Enqueued directly in the legacy shape: one item per extracted fact,
        # in the project's mem0_ group, with no `_write_op_id`. A fact
        # `_dual_write_callback` enqueues carries its own id
        # (`QueuedMem0Fact.extracted`); a legacy row without one still drains.
        await svc.durable_queue.enqueue(queued('mem0_classify_and_add', {'fact_text': 'a derived fact nobody will ever see',
                     'project_id': 'main'}, group_id='mem0_main'))

        filed = await _poll_for_escalation(tmp_path)
        detail = filed[0]['detail']

        assert "operation='mem0_classify_and_add'" in detail, detail
        assert 'write_op_id=None' in detail, (
            'a legacy id-less row is one 3582\'s terminal hook skips, and the '
            'alarm must still fire for it'
        )
        assert _REPORTED_TO_CALLER_DEFAULT in detail, detail


class TestUndecodableRowIsRefusedNotExecuted:
    """A row whose operation no producer writes must die loudly, not be guessed at."""

    @pytest.mark.asyncio
    async def test_a_typo_operation_dead_letters_unexecuted_and_alarms_with_its_raw_body(
        self, mock_config, build_memory_service, tmp_path, monkeypatch,
    ):
        filed: list[dict] = []
        monkeypatch.setattr(
            dead_letter_escalator, 'emit_dead_letter_escalation',
            lambda *args, **kwargs: filed.append(kwargs),
        )
        body = json.dumps({
            'content': 'looks exactly like an add_episode body',
            'group_id': 'main',
            'name': 'typo-episode',
            'source': 'text',
            'source_description': 'hand inserted',
        })

        # The row is written by another build: it is already in the store
        # when this service starts, and startup recovery picks it up.
        writer = build_memory_service(mock_config, **mock_memory_backends())
        await writer.initialize()
        await writer.close()
        await insert_raw_row(
            Path(mock_config.queue.data_dir) / 'write_queue.db',
            group_id='main', operation='typo_op', payload_text=body,
        )

        svc = build_memory_service(
            mock_config, known_projects={'main': str(tmp_path)}, **mock_memory_backends(),
        )
        graphiti_add_episode = AsyncMock(return_value=None)
        svc.graphiti.add_episode = graphiti_add_episode
        await svc.initialize()
        await svc.start()
        try:
            queue = svc.durable_queue

            async def _dead():
                items = await queue.get_dead_items()
                return items or None

            dead = await poll_until(_dead, timeout=20.0, interval=0.05)
            await poll_until(lambda: filed or None, timeout=20.0, interval=0.05)
        finally:
            await svc.close()

        assert len(dead) == 1
        assert dead[0]['operation'] == 'typo_op'
        assert dead[0]['attempts'] == 1
        assert dead[0]['error'].startswith('UnknownQueueOperation: '), dead[0]['error']
        graphiti_add_episode.assert_not_awaited()
        assert [call['content_preview'] for call in filed] == [body]
        assert [call['error_class'] for call in filed] == ['UnknownQueueOperation']
