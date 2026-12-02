"""The pack sweep ``server/main.py`` builds judges through the filing curator and reads live config.

The built sweep runs on the real clock, so the seeded pack is a fileless recipe pack: a member with
no lock keys is never reserved for a rider host, however young it is.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from _curator_helpers import make_config
from _pack_sweep_fixtures import SweepWorld, sweep_world

from fused_memory.middleware.pack_ledger import SweepStop, default_ledger_path
from fused_memory.middleware.pack_sweep import PackSweep
from fused_memory.middleware.task_interceptor import TaskInterceptor
from fused_memory.middleware.ticket_store import TicketStore
from fused_memory.reconciliation.event_buffer import EventBuffer
from fused_memory.server.main import _build_pack_sweep, _pack_sweep_start_line, _start_pack_sweep
from fused_memory.utils.data_dir import DATA_DIR_ENV

_MAIN_LOGGER = 'fused_memory.server.main'


@pytest_asyncio.fixture
async def world(tmp_path: Path) -> AsyncIterator[SweepWorld]:
    async with sweep_world(tmp_path) as built:
        yield built


@pytest_asyncio.fixture
async def ticket_store(tmp_path: Path) -> AsyncIterator[TicketStore]:
    store = TicketStore(tmp_path / 'tickets.db')
    await store.initialize()
    yield store
    await store.close()


@pytest_asyncio.fixture
async def interceptor(world: SweepWorld, ticket_store: TicketStore) -> AsyncIterator[TaskInterceptor]:
    """The filing interceptor, given the world's curator as the server gives it its own."""
    buffer = EventBuffer(db_path=None)
    await buffer.initialize()
    filing = TaskInterceptor(
        world.backend, None, buffer, world.config, ticket_store=ticket_store, curator=world.curator,
    )
    yield filing
    await filing.close()
    await buffer.close()


async def _seed_recipe_pack(world: SweepWorld) -> tuple[int, int]:
    pack = (
        await world.seed(
            'Deduplicate the two copies of the retry helper', parent=601, files=(),
            metadata={'suggestion_hash': 'c1-hash'},
        ),
        await world.seed(
            'Deduplicate the copies of the backoff table', parent=602, files=(),
            metadata={'suggestion_hash': 'c2-hash'},
        ),
    )
    await world.hold_all()
    return pack


def _built(world: SweepWorld, ticket_store: TicketStore, interceptor: TaskInterceptor) -> PackSweep:
    return _build_pack_sweep(
        world.config,
        tasks=world.backend,
        ticket_store=ticket_store,
        interceptor=interceptor,
        known_projects={world.project_id: world.root},
        ledger=world.ledger,
    )


@pytest.mark.asyncio
async def test_the_built_sweep_judges_through_the_filing_curator(
    world: SweepWorld, ticket_store: TicketStore, interceptor: TaskInterceptor,
) -> None:
    pack = await _seed_recipe_pack(world)
    assert await interceptor.curator() is world.curator

    await _built(world, ticket_store, interceptor).tick()

    [row] = world.ledger.proposals(world.project_id)
    assert tuple(image.task_id for image in row.proposal.members) == pack
    world.invoke.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_pending_ticket_in_the_built_store_skips_the_project(
    world: SweepWorld, ticket_store: TicketStore, interceptor: TaskInterceptor,
) -> None:
    await _seed_recipe_pack(world)
    await ticket_store.submit(world.project_id, json.dumps({'title': 'Queued for curation'}))

    await _built(world, ticket_store, interceptor).tick()

    [run] = world.ledger.runs(world.project_id)
    assert run.tally is not None
    assert run.tally.stopped_reason == SweepStop.CURATOR_TICKETS_PENDING
    world.invoke.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_built_sweep_reads_the_config_object_it_was_given(
    world: SweepWorld, ticket_store: TicketStore, interceptor: TaskInterceptor,
) -> None:
    await _seed_recipe_pack(world)
    sweep = _built(world, ticket_store, interceptor)
    await sweep.tick()

    world.config.curator.pack_sweep.mode = 'off'
    await sweep.tick()

    assert len(world.ledger.runs(world.project_id)) == 1


def test_the_start_line_names_a_default_config_s_mode_and_interval(tmp_path: Path) -> None:
    line = _pack_sweep_start_line(make_config(), tmp_path / 'pack_sweep.db')

    assert line.startswith('Pack sweep: mode=off interval=86400s')


def _start_parts(
    world: SweepWorld, ticket_store: TicketStore, interceptor: TaskInterceptor,
) -> dict[str, Any]:
    return {
        'tasks': world.backend,
        'ticket_store': ticket_store,
        'interceptor': interceptor,
        'known_projects': {world.project_id: world.root},
    }


@pytest.mark.parametrize(('absent', 'named'), [
    ('tasks', 'task backend'), ('ticket_store', 'ticket store'), ('interceptor', 'task interceptor'),
])
@pytest.mark.asyncio
async def test_a_missing_part_leaves_the_sweep_unstarted_and_names_the_part(
    world: SweepWorld, ticket_store: TicketStore, interceptor: TaskInterceptor,
    caplog: pytest.LogCaptureFixture, absent: str, named: str,
) -> None:
    parts = {**_start_parts(world, ticket_store, interceptor), absent: None}

    with caplog.at_level(logging.INFO, logger=_MAIN_LOGGER):
        started = await _start_pack_sweep(world.config, **parts)

    assert started is None
    assert any(f'not started (no {named})' in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_a_ledger_that_does_not_open_is_logged_and_server_start_goes_on(
    world: SweepWorld, ticket_store: TicketStore, interceptor: TaskInterceptor,
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    regular_file = tmp_path / 'a-regular-file'
    regular_file.write_text('')
    monkeypatch.setenv(DATA_DIR_ENV, str(regular_file / 'data'))

    with caplog.at_level(logging.ERROR, logger=_MAIN_LOGGER):
        started = await _start_pack_sweep(world.config, **_start_parts(world, ticket_store, interceptor))

    assert started is None
    [failure] = [record for record in caplog.records if 'did not open' in record.getMessage()]
    assert failure.exc_info is not None
    assert str(default_ledger_path()) in failure.getMessage()


@pytest.mark.asyncio
async def test_a_started_sweep_is_the_pack_sweep_task_and_its_start_line_is_logged(
    world: SweepWorld, ticket_store: TicketStore, interceptor: TaskInterceptor,
    caplog: pytest.LogCaptureFixture,
) -> None:
    world.config.curator.pack_sweep.mode = 'off'

    with caplog.at_level(logging.INFO, logger=_MAIN_LOGGER):
        started = await _start_pack_sweep(world.config, **_start_parts(world, ticket_store, interceptor))

    assert started is not None
    try:
        assert started.get_name() == 'pack_sweep'
        start_line = _pack_sweep_start_line(world.config, default_ledger_path())
        assert any(record.getMessage().strip() == start_line for record in caplog.records)
    finally:
        started.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await started
