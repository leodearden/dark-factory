"""The pack sweep ``server/main.py`` builds judges through the filing curator and reads live config.

The built sweep runs on the real clock, so the seeded pack is a fileless recipe pack: a member with
no lock keys is never reserved for a rider host, however young it is.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from _curator_helpers import make_config
from _pack_sweep_fixtures import SweepWorld, sweep_world

from fused_memory.middleware.pack_ledger import SweepStop
from fused_memory.middleware.pack_sweep import PackSweep
from fused_memory.middleware.task_interceptor import TaskInterceptor
from fused_memory.middleware.ticket_store import TicketStore
from fused_memory.reconciliation.event_buffer import EventBuffer
from fused_memory.server.main import _build_pack_sweep, _pack_sweep_start_line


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
