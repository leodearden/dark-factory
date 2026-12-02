"""The scheduler's dispatch gate over a follow-up holder and a held task, as fused-memory writes them.

plans/follow-up-filing-shape-prd.md boundary row 18: the holder never dispatches, a held task is
not ready while its holder is pending, and a promoted one is. Every row is minted or promoted by
fused-memory's own holder code in a real SQLite store and read back, so the gate judges the shape
fused-memory actually writes rather than a hand-built copy of it.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from _orch_helpers import HermeticMcpSession
from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import TaskmasterConfig
from fused_memory.middleware.followup_hold import FollowupHolders, hold_at_create, promote
from fused_memory.middleware.project_prefix_registry import ProjectPrefixRegistry
from fused_memory.middleware.task_interceptor import TaskInterceptor
from fused_memory.models.reconciliation import EventType
from fused_memory.models.scope import resolve_project_id
from fused_memory.reconciliation.event_buffer import EventBuffer

from orchestrator.config import OrchestratorConfig
from orchestrator.scheduler import Scheduler

_FOLLOWUP = {'source': 'agent-followup', 'spawn_context': 'agent_followup', 'spawned_from': '101'}


@dataclass(frozen=True)
class _Minted:
    backend: SqliteTaskBackend
    root: str
    holder: dict[str, Any]
    held: dict[str, Any]

    def status_map(self, *, holder_status: str | None = None) -> dict[str, str]:
        return {
            str(self.holder['id']): holder_status or self.holder['status'],
            str(self.held['id']): self.held['status'],
        }


async def _unannounced(project_root: str, holder_id: int) -> None:
    return None


async def _unrecorded(event_type: EventType, payload: Mapping[str, object]) -> None:
    return None


@pytest_asyncio.fixture
async def minted(tmp_path: Path) -> AsyncIterator[_Minted]:
    root = str(tmp_path / 'proj')
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=root), task_metadata_enforce=True)
    await backend.start()
    try:
        holder_id = await FollowupHolders(on_minted=_unannounced).ensure_holder(backend, root)
        kwargs, metadata = hold_at_create(
            {'title': 'Low follow-up', 'description': 'One observation.', 'priority': 'low'},
            _FOLLOWUP, holder_id, held_at='2026-11-19T00:00:00+00:00',
        )
        created = await backend.add_task(project_root=root, metadata=json.dumps(metadata), **kwargs)
        yield _Minted(
            backend=backend,
            root=root,
            holder=await backend.get_task(str(holder_id), root),
            held=await backend.get_task(str(created['id']), root),
        )
    finally:
        await backend.close()


@pytest.fixture
def scheduler(tmp_path: Path) -> Scheduler:
    return Scheduler(OrchestratorConfig(project_root=tmp_path))


def _eligible(scheduler: Scheduler, task: dict[str, Any], status_map: dict[str, str]) -> bool:
    eligible, _signal = scheduler._eligible_for_dispatch(task, str(task['id']), status_map)
    return eligible


def test_the_holder_never_dispatches(scheduler: Scheduler, minted: _Minted) -> None:
    assert minted.holder['status'] == 'pending'

    assert _eligible(scheduler, minted.holder, minted.status_map()) is False


def test_the_holder_is_held_back_by_its_deferred_watch_alone(scheduler: Scheduler, minted: _Minted) -> None:
    triggered = {**minted.holder, 'metadata': {**minted.holder['metadata'], 'trigger_met': True}}

    assert _eligible(scheduler, triggered, minted.status_map()) is True


def test_a_held_task_waits_while_its_holder_is_pending(scheduler: Scheduler, minted: _Minted) -> None:
    assert minted.held['status'] == 'pending'

    assert _eligible(scheduler, minted.held, minted.status_map()) is False


@pytest.mark.parametrize('holder_status', ['done', 'cancelled'])
def test_a_held_task_is_ready_once_its_holder_settles(
    scheduler: Scheduler, minted: _Minted, holder_status: str,
) -> None:
    assert _eligible(scheduler, minted.held, minted.status_map(holder_status=holder_status)) is True


def test_a_held_task_still_waits_on_a_deferred_holder(scheduler: Scheduler, minted: _Minted) -> None:
    assert _eligible(scheduler, minted.held, minted.status_map(holder_status='deferred')) is False


@pytest.mark.asyncio
async def test_a_promoted_task_is_ready_while_its_holder_is_pending(scheduler: Scheduler, minted: _Minted) -> None:
    held_id = int(minted.held['id'])
    await promote(minted.backend, minted.root, held_id, by='citation', ref='fk-1', emit=_unrecorded)
    promoted = await minted.backend.get_task(str(held_id), minted.root)

    assert minted.holder['status'] == 'pending'
    assert _eligible(scheduler, promoted, minted.status_map()) is True


async def _store_rows(minted: _Minted) -> list[dict[str, Any]]:
    return (await minted.backend.get_tasks(minted.root))['tasks']


async def _dispatch_candidates(tmp_path: Path, rows: list[dict[str, Any]]) -> list[str]:
    """Every task id a fresh scheduler over *rows* hands out through acquire_next, until it has none."""
    scheduler = Scheduler(OrchestratorConfig(project_root=tmp_path), mcp_session=HermeticMcpSession(tasks=rows))
    scheduler.finish_startup()
    acquired: list[str] = []
    while (assignment := await scheduler.acquire_next()) is not None:
        acquired.append(assignment.task_id)
        assert len(acquired) <= len(rows), acquired
    return acquired


async def _add_dependency_through_the_interceptor(minted: _Minted, tmp_path: Path, task_id: str, depends_on: str) -> None:
    event_buffer = EventBuffer(db_path=tmp_path / 'events.db')
    await event_buffer.initialize()
    interceptor = TaskInterceptor(
        minted.backend, None, event_buffer,
        prefix_registry=ProjectPrefixRegistry(project_to_root={resolve_project_id(minted.root): minted.root}),
    )
    try:
        answer = await interceptor.add_dependency(task_id, depends_on, minted.root)
    finally:
        await interceptor.close()
        await event_buffer.close()
    assert 'error' not in answer, answer


@pytest.mark.asyncio
async def test_row_18_the_held_task_is_a_candidate_only_once_promoted_and_the_holder_never(
    tmp_path: Path, minted: _Minted,
) -> None:
    created = await minted.backend.add_task(
        project_root=minted.root, title='Ship the retry budget', description='A pending medium task.',
        priority='medium', metadata=json.dumps({'files': ['src/app/budget.py']}),
    )
    dependent, held = str(created['id']), str(minted.held['id'])

    assert await _dispatch_candidates(tmp_path, await _store_rows(minted)) == [dependent]

    await _add_dependency_through_the_interceptor(minted, tmp_path, dependent, held)

    assert await _dispatch_candidates(tmp_path, await _store_rows(minted)) == [held]
