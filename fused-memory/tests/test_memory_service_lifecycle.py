"""MemoryService's lifecycle: initialize() opens, start() runs, wiring precedes start().

PRD S26 boundary rows 5, 5b and 7 at the service layer.  initialize() opens the
queue store and starts no worker; writes before start() persist and wait; the
event buffer is the one collaborator wired after construction, and only before
start().  "No worker" is observed through asyncio task names.
"""

import asyncio
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from _fm_helpers import mock_memory_backends
from _fm_polling import poll_until, poll_until_stable
from _queued_write_fixtures import envelope, episode_write, insert_raw_row

from fused_memory.models.enums import SourceStore
from fused_memory.reconciliation.event_buffer import EventBuffer
from fused_memory.services.durable_queue import DurableWriteQueue

SERVICE_LOGGER = 'fused_memory.services.memory_service'


def _worker_tasks() -> list[asyncio.Task]:
    return [t for t in asyncio.all_tasks() if t.get_name().startswith('dq-worker-')]


async def _seed_queue_store(config, *, pending: int = 0, dead: int = 0) -> None:
    """Leave the service's queue store holding rows a previous process wrote."""
    queue = DurableWriteQueue(data_dir=config.queue.data_dir, execute_write=MagicMock())
    await queue.initialize()
    await queue.close()
    db_path = Path(config.queue.data_dir) / 'write_queue.db'
    for status, count in (('pending', pending), ('dead', dead)):
        for n in range(count):
            await insert_raw_row(
                db_path,
                group_id='test',
                operation='add_episode',
                payload_text=episode_write(envelope=envelope(), name=f'{status}-{n}').to_json(),
                status=status,
            )


async def _counts(service) -> dict[str, int]:
    return (await service.durable_queue.get_stats())['counts']


@pytest_asyncio.fixture
async def service(mock_config, build_memory_service):
    svc = mock_memory_backends(build_memory_service(mock_config))
    yield svc
    await svc.close()


@pytest.mark.asyncio
async def test_initialize_opens_the_queue_and_starts_no_worker(service, mock_config):
    await _seed_queue_store(mock_config, pending=3)

    await service.initialize()

    counts = await poll_until_stable(lambda: _counts(service), settle=0.3)
    assert counts == {'pending': 3}
    assert _worker_tasks() == []
    service.graphiti.add_episode.assert_not_awaited()


@pytest.mark.asyncio
async def test_writes_before_start_wait_and_drain_at_start(service, mock_config):
    await _seed_queue_store(mock_config, dead=1)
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
