"""DurableWriteQueue's lifecycle: initialize() opens the store, start() runs it.

PRD S26 boundary rows 5, 5b and 7 at the queue layer.  Before start() the queue
only persists: enqueue, enqueue_batch and replay_dead return ids or counts and
leave their rows pending, and an in_flight row left by a dead process stays
in_flight.  start() is the one call that flips in_flight rows to pending and
starts workers.  "No worker" is observed through asyncio task names, and the
execute double never being awaited.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from _fm_helpers import make_retry_budget_queue
from _fm_polling import poll_until, poll_until_stable
from _queued_write_fixtures import envelope, episode_write, insert_raw_row

from fused_memory.services.durable_queue import DurableWriteQueue

GROUP = 'lifecycle'


def _row_payload(name: str) -> str:
    return episode_write(envelope=envelope(group_id=GROUP), name=name).to_json()


def _worker_tasks() -> list[asyncio.Task]:
    return [t for t in asyncio.all_tasks() if t.get_name().startswith('dq-worker-')]


async def _counts(queue: DurableWriteQueue) -> dict[str, int]:
    return (await queue.get_stats())['counts']


async def _settled_counts(queue: DurableWriteQueue) -> dict[str, int]:
    return await poll_until_stable(lambda: _counts(queue), settle=0.3)


async def _seeded_store(tmp_path, *, pending: int, in_flight: int, dead: int = 0) -> None:
    """Leave a closed store holding rows a previous process wrote."""
    queue = make_retry_budget_queue(tmp_path, AsyncMock())
    await queue.initialize()
    await queue.close()
    db_path = tmp_path / 'queue' / 'write_queue.db'
    seeded = (('pending', pending), ('in_flight', in_flight), ('dead', dead))
    for status, count in seeded:
        for n in range(count):
            await insert_raw_row(
                db_path,
                group_id=GROUP,
                operation='add_episode',
                payload_text=_row_payload(f'{status}-{n}'),
                status=status,
            )


@pytest.fixture
def execute() -> AsyncMock:
    return AsyncMock(return_value=None)


@pytest_asyncio.fixture
async def opened(tmp_path, execute):
    await _seeded_store(tmp_path, pending=2, in_flight=1, dead=1)
    queue = make_retry_budget_queue(tmp_path, execute)
    await queue.initialize()
    yield queue
    await queue.close()


@pytest.mark.asyncio
async def test_initialize_recovers_nothing_and_starts_no_worker(opened, execute):
    counts = await _settled_counts(opened)

    assert counts == {'pending': 2, 'in_flight': 1, 'dead': 1}
    assert execute.await_count == 0
    assert _worker_tasks() == []
    assert opened.started is False


@pytest.mark.asyncio
async def test_writes_before_start_only_persist(opened, execute):
    item_id = await opened.enqueue(episode_write(envelope=envelope(group_id=GROUP)))
    batch_ids = await opened.enqueue_batch([
        (episode_write(envelope=envelope(group_id=GROUP), name='batch-a'), None),
        (episode_write(envelope=envelope(group_id='other'), name='batch-b'), None),
    ])
    replayed = await opened.replay_dead()

    assert isinstance(item_id, int)
    assert len(batch_ids) == 2
    assert replayed == 1
    stats = await poll_until_stable(opened.get_stats, settle=0.3)
    assert stats['counts'] == {'pending': 6, 'in_flight': 1}
    assert stats['oldest_pending_age_seconds'] is not None
    assert execute.await_count == 0
    assert _worker_tasks() == []


async def _completed(queue: DurableWriteQueue, rows: int) -> bool:
    return (await _counts(queue)).get('completed', 0) >= rows


def _executed_names(execute: AsyncMock) -> list[str]:
    return sorted(call.args[0].name for call in execute.await_args_list)


@pytest.mark.asyncio
async def test_start_recovers_in_flight_rows_and_drains(opened, execute):
    await opened.start()

    assert opened.started is True
    await poll_until(lambda: _completed(opened, 3))
    assert await _settled_counts(opened) == {'completed': 3, 'dead': 1}
    assert _executed_names(execute) == ['in_flight-0', 'pending-0', 'pending-1']


@pytest.mark.asyncio
async def test_start_is_idempotent(opened, execute):
    await opened.start()
    workers = set(_worker_tasks())
    await opened.start()

    assert set(_worker_tasks()) == workers
    await poll_until(lambda: _completed(opened, 3))
    assert await _settled_counts(opened) == {'completed': 3, 'dead': 1}
    assert _executed_names(execute) == ['in_flight-0', 'pending-0', 'pending-1']


@pytest.mark.asyncio
async def test_start_before_initialize_names_initialize(tmp_path):
    queue = make_retry_budget_queue(tmp_path, AsyncMock())

    with pytest.raises(RuntimeError, match=r'initialize\(\)'):
        await queue.start()


@pytest.mark.asyncio
async def test_start_after_close_names_close(tmp_path):
    queue = make_retry_budget_queue(tmp_path, AsyncMock())
    await queue.initialize()
    await queue.close()

    with pytest.raises(RuntimeError, match=r'close\(\)'):
        await queue.start()
