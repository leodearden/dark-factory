"""MemoryService's holders of GraphitiBackend.identity_lock (task 9194, C6).

Every in-process identity mutator holds the group's identity lock around its
backend mutation, bounded by ``identity_lock.acquire_timeout_seconds`` read
live per call. The durable-queue write (``_execute_graphiti_write``) is the one
unbounded holder. One table covers the five MCP mutators; a holder added later
gains a row here.

TEST POSTURE: a MagicMock graphiti with ``install_identity_mocks``, which binds
the real ``identity_lock`` methods over a real per-group Lock registry.
Every case runs on the virtual clock, so a bounded wait expires only while the
loop is idle and never under host load. ``asyncio.timeout(_HANG_GUARD_S)``
guards every body against a deadlocking implementation.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock

import pytest
from _fm_helpers import (
    MockAddEpisodeResult,
    identity_lock_held_by_another_task,
    install_identity_mocks,
)
from _queued_write_fixtures import queued
from shared.testing_virtual_clock import virtual_clock_test

from fused_memory.backends.graphiti_client import IdentityLockBusy, IdentityLockReentry
from fused_memory.services.memory_service import MemoryService, ReconcileStats

_P = 'dark_factory'
_HANG_GUARD_S = 5


@dataclass(frozen=True)
class _Holder:
    name: str
    call: Callable[[MemoryService], Awaitable[object]]
    backend_mutation: str


_HOLDERS = [
    _Holder(
        'merge_entities',
        lambda s: s.merge_entities('dep', 'surv', project_id=_P),
        'merge_entities',
    ),
    _Holder(
        'rename_entity',
        lambda s: s.rename_entity(new_name='New', entity_uuid='n1', project_id=_P),
        'rename_entity_node',
    ),
    _Holder(
        'delete_entity',
        lambda s: s.delete_entity('n1', project_id=_P),
        'delete_entity',
    ),
    _Holder(
        'reassign_edge',
        lambda s: s.reassign_edge('e1', 'n2', 'source', project_id=_P),
        'reassign_edge',
    ),
    _Holder(
        'ensure_entity_node',
        lambda s: s.ensure_entity_node(name='Task 3222', project_id=_P, agent_id='curator-x'),
        '_mint_entity_node',
    ),
]


@pytest.fixture
def service(build_memory_service, mock_config):
    svc = build_memory_service(mock_config, graphiti=MagicMock(), mem0=MagicMock())
    install_identity_mocks(svc.graphiti)
    svc.graphiti.merge_entities = AsyncMock(return_value={'merged': True})
    svc.graphiti.rename_entity_node = AsyncMock(return_value={'renamed': True})
    svc.graphiti.delete_entity = AsyncMock(return_value={'deleted_uuid': 'n1'})
    svc.graphiti.reassign_edge = AsyncMock(return_value={'moved': False})
    svc.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])
    svc.graphiti._mint_entity_node = AsyncMock(return_value='uuid-new')
    return svc


async def _yield_to_the_loop(times: int = 5) -> None:
    for _ in range(times):
        await asyncio.sleep(0)


@pytest.mark.parametrize('holder', _HOLDERS, ids=[h.name for h in _HOLDERS])
class TestEveryMcpMutatorHoldsTheIdentityLock:

    @virtual_clock_test
    async def test_the_backend_mutation_runs_under_the_hold(self, service, holder):
        held_during: list[bool] = []
        mutation = getattr(service.graphiti, holder.backend_mutation)
        answer = mutation.return_value

        async def record(*_args, **_kwargs):
            held_during.append(service.graphiti.identity_lock_held(_P))
            return answer

        mutation.side_effect = record

        async with asyncio.timeout(_HANG_GUARD_S):
            await holder.call(service)

        assert held_during == [True]
        assert service.graphiti.identity_lock_held(_P) is False

    @virtual_clock_test
    async def test_a_busy_lock_refuses_within_the_live_bound(self, service, holder):
        service.config.identity_lock.acquire_timeout_seconds = 0.01
        mutation = getattr(service.graphiti, holder.backend_mutation)
        loop = asyncio.get_running_loop()

        async with asyncio.timeout(_HANG_GUARD_S):
            async with identity_lock_held_by_another_task(service.graphiti, _P):
                started = loop.time()
                with pytest.raises(IdentityLockBusy) as exc_info:
                    await holder.call(service)
                waited = loop.time() - started

        assert waited == pytest.approx(0.01)
        assert exc_info.value.group_id == _P
        mutation.assert_not_awaited()
        journal_row = service.write_journal.log_write_op.await_args.kwargs
        assert journal_row['success'] is False
        assert journal_row['error'].startswith('IdentityLockBusy')

    @virtual_clock_test
    async def test_re_entry_under_the_hold_raises_instead_of_deadlocking(self, service, holder):
        mutation = getattr(service.graphiti, holder.backend_mutation)

        async with asyncio.timeout(_HANG_GUARD_S):
            async with service.graphiti.identity_lock(_P, timeout=None):
                with pytest.raises(IdentityLockReentry) as exc_info:
                    await holder.call(service)

        assert exc_info.value.group_id == _P
        mutation.assert_not_awaited()


def _add_episode_payload() -> dict:
    return {
        'name': 'ep_test',
        'content': 'test content',
        'source': 'text',
        'group_id': _P,
        'source_description': '',
    }


def _stub_the_identity_reconcile(service: MemoryService, monkeypatch) -> None:
    """No-op the post-write reconcile the queue write runs under its hold.

    ``monkeypatch.setattr`` refuses a missing attribute, so when task 9168 (ε)
    moves the reconcile out of MemoryService this stub fails loudly instead
    of silently stubbing nothing.
    """
    monkeypatch.setattr(
        service, '_reconcile_episode_identity', AsyncMock(return_value=ReconcileStats()),
    )


class TestTheQueueWriteIsTheOneUnboundedHolder:

    @virtual_clock_test
    async def test_a_merge_waits_for_an_in_flight_queue_write(self, service, monkeypatch):
        service.config.identity_lock.acquire_timeout_seconds = 30
        order: list[str] = []
        gate = asyncio.Event()

        async def add_episode(*_args, **_kwargs):
            order.append('write-start')
            await gate.wait()
            order.append('write-end')
            return MockAddEpisodeResult()

        async def merge(*_args, **_kwargs):
            order.append('merge-start')
            order.append('merge-end')
            return {'merged': True}

        service.graphiti.add_episode = AsyncMock(side_effect=add_episode)
        _stub_the_identity_reconcile(service, monkeypatch)
        service.graphiti.merge_entities = AsyncMock(side_effect=merge)

        async with asyncio.timeout(_HANG_GUARD_S):
            write = asyncio.create_task(
                service._execute_graphiti_write(queued('add_episode', _add_episode_payload())),
            )
            merge_call = asyncio.create_task(service.merge_entities('dep', 'surv', project_id=_P))
            await _yield_to_the_loop()

            assert order == ['write-start']
            with pytest.raises(IdentityLockBusy):
                async with service.graphiti.identity_lock(_P, timeout=0.01):
                    pass

            gate.set()
            await asyncio.gather(write, merge_call)

        assert order == ['write-start', 'write-end', 'merge-start', 'merge-end']

    @virtual_clock_test
    async def test_the_queue_write_ignores_the_configured_bound(self, service, monkeypatch):
        service.config.identity_lock.acquire_timeout_seconds = 0.01
        service.graphiti.add_episode = AsyncMock(return_value=MockAddEpisodeResult())
        _stub_the_identity_reconcile(service, monkeypatch)

        async with asyncio.timeout(_HANG_GUARD_S):
            async with identity_lock_held_by_another_task(service.graphiti, _P):
                write = asyncio.create_task(
                    service._execute_graphiti_write(queued('add_episode', _add_episode_payload())),
                )
                await _yield_to_the_loop()
                with pytest.raises(IdentityLockBusy):
                    async with service.graphiti.identity_lock(_P, timeout=0.05):
                        pass
            await write

        service.graphiti.add_episode.assert_awaited_once()
