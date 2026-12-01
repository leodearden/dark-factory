"""MemoryService's lifecycle: construct with collaborators, initialize() opens, start() runs.

PRD S26 boundary rows 5, 5b, 6 and 7 at the service layer.  The constructor
takes every collaborator and builds the durable queue; initialize() opens the
queue store and starts no worker; writes before start() persist and wait; the
event buffer is the one collaborator wired after construction, and only before
start().  "No worker" is observed through asyncio task names.
"""

import asyncio
import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from _fm_helpers import mock_memory_backends, seed_queue_store
from _fm_polling import poll_until, poll_until_stable
from _queued_write_fixtures import envelope, episode_write
from shared.project_layout import escalation_queue_dir
from shared.testing_timeout_headroom import UNDER_LOAD_HEADROOM_FACTOR

from fused_memory.middleware.dead_letter_escalator import HAS_ESCALATION
from fused_memory.models.enums import SourceStore
from fused_memory.reconciliation.event_buffer import EventBuffer
from fused_memory.services.planned_episode_registry import PlannedEpisodeRegistry
from fused_memory.services.write_journal import WriteJournal

SERVICE_LOGGER = 'fused_memory.services.memory_service'
#: A write escalates only after every retry attempt has failed, so the wait
#: outlasts poll_until's default before it is scaled for a loaded host.
_DEAD_LETTER_ESCALATION_BUDGET_S = 20.0 * UNDER_LOAD_HEADROOM_FACTOR


def _worker_tasks() -> list[asyncio.Task]:
    return [t for t in asyncio.all_tasks() if t.get_name().startswith('dq-worker-')]


async def _counts(service) -> dict[str, int]:
    return (await service.durable_queue.get_stats())['counts']


@pytest_asyncio.fixture
async def service(mock_config, build_memory_service):
    svc = mock_memory_backends(build_memory_service(mock_config))
    yield svc
    await svc.close()


@pytest.mark.asyncio
async def test_initialize_opens_the_queue_and_starts_no_worker(service, mock_config):
    await seed_queue_store(mock_config.queue.data_dir, pending=3)

    await service.initialize()

    counts = await poll_until_stable(lambda: _counts(service), settle=0.3)
    assert counts == {'pending': 3}
    assert _worker_tasks() == []
    service.graphiti.add_episode.assert_not_awaited()


@pytest.mark.asyncio
async def test_writes_before_start_wait_and_drain_at_start(service, mock_config):
    await seed_queue_store(mock_config.queue.data_dir, dead=1)
    await service.initialize()

    result = await service.add_memory(
        content='The auth service depends on Redis',
        category='entities_and_relations',
        project_id='test',
    )
    replayed = await service.durable_queue.replay_dead()

    assert SourceStore.graphiti in result.stores_queued
    assert replayed == 1
    counts = await poll_until_stable(lambda: _counts(service), settle=0.3)
    assert counts == {'pending': 2}
    assert _worker_tasks() == []
    service.graphiti.add_episode.assert_not_awaited()

    await service.start()

    await poll_until(lambda: _all_completed(service, 2))
    assert service.graphiti.add_episode.await_count == 2


async def _all_completed(service, rows: int) -> bool:
    return await _counts(service) == {'completed': rows}


@pytest.mark.asyncio
async def test_event_buffer_is_wired_before_start_only(service):
    await service.initialize()
    service.set_event_buffer(MagicMock(spec=EventBuffer))

    await service.start()

    with pytest.raises(RuntimeError, match=r'event_buffer wired after start\(\)'):
        service.set_event_buffer(MagicMock(spec=EventBuffer))


@pytest.mark.asyncio
async def test_start_before_initialize_refuses(service):
    with pytest.raises(RuntimeError):
        await service.start()
    assert _worker_tasks() == []


@pytest.mark.asyncio
async def test_start_after_initialize_for_reads_refuses(service):
    await service.initialize_for_reads()

    with pytest.raises(RuntimeError):
        await service.start()
    assert _worker_tasks() == []


@pytest.mark.asyncio
async def test_a_second_start_is_a_no_op(service, caplog):
    await service.initialize()
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)

    await service.start()
    await service.start()

    started = [r for r in caplog.records if r.getMessage() == 'MemoryService started']
    assert len(started) == 1


@pytest.mark.asyncio
async def test_the_queue_exists_from_construction(service):
    """run_server hands ``durable_queue.get_stats`` to the event buffer unconditionally.

    The bound method taken before initialize() reads the store initialize()
    opens: the queue is built once, at construction, and never replaced.
    """
    queue_stats_fn = service.durable_queue.get_stats
    assert service.durable_queue.started is False

    await service.initialize()

    assert (await queue_stats_fn())['counts'] == {}


async def _terminal_row(journal: WriteJournal, write_op_id: str) -> dict | None:
    row = await journal.get_write_op(write_op_id)
    return row if row is not None and row['terminal_status'] is not None else None


@pytest.mark.asyncio
async def test_a_backlog_row_drained_at_start_stamps_the_journal(
    mock_config, build_memory_service, tmp_path,
):
    """Row 6: the journal is wired at construction, so start()'s drain is journaled."""
    journal = WriteJournal(tmp_path / 'journal')
    await journal.initialize()
    svc = mock_memory_backends(build_memory_service(mock_config, write_journal=journal))
    try:
        await svc.initialize()
        await journal.log_write_op(write_op_id='W-backlog', operation='add_episode')
        await svc.durable_queue.enqueue(
            episode_write(envelope=envelope(write_op_id='W-backlog')),
        )

        await svc.start()

        row = await poll_until(
            lambda: _terminal_row(journal, 'W-backlog'),
            message='the drained row never reached write_ops',
        )
        assert row['terminal_status'] == 'completed'
    finally:
        await svc.close()


def _filed_escalations(root: Path) -> list[dict]:
    return [
        json.loads(path.read_text())
        for path in sorted(escalation_queue_dir(root).glob('esc-*.json'))
    ]


@pytest.mark.skipif(not HAS_ESCALATION, reason='escalation package not installed')
@pytest.mark.asyncio
async def test_constructed_known_projects_reach_the_dead_letter_alarm(
    mock_config, build_memory_service, tmp_path,
):
    root = tmp_path / 'proj_x_root'
    root.mkdir()
    svc = mock_memory_backends(
        build_memory_service(mock_config, known_projects={'proj_x': str(root)}),
    )
    svc.graphiti.add_episode = AsyncMock(side_effect=RuntimeError('always fails'))
    try:
        await svc.initialize()
        await svc.start()

        await svc.add_memory(
            content='The auth service depends on Redis',
            category='entities_and_relations',
            project_id='proj_x',
        )

        filed = await poll_until(
            lambda: _filed_escalations(root),
            timeout=_DEAD_LETTER_ESCALATION_BUDGET_S,
            message='the dead-lettered write never escalated into proj_x',
        )
        assert len(filed) == 1, filed
        assert 'proj_x' in filed[0]['summary']
    finally:
        await svc.close()


def _registry_double() -> MagicMock:
    registry = MagicMock(spec=PlannedEpisodeRegistry)
    registry.initialize = AsyncMock()
    registry.close = AsyncMock()
    return registry


@pytest.mark.asyncio
@pytest.mark.parametrize('opening', ['initialize', 'initialize_for_reads'])
async def test_an_injected_planned_registry_is_the_one_kept(
    mock_config, build_memory_service, opening,
):
    registry = _registry_double()
    svc = mock_memory_backends(build_memory_service(mock_config, planned_registry=registry))
    try:
        await getattr(svc, opening)()

        assert svc.planned_episode_registry is registry
        registry.initialize.assert_not_awaited()
        assert not (Path(mock_config.queue.data_dir) / 'planned_episodes.db').exists()
    finally:
        await svc.close()
