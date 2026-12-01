"""A real task-write stack driven through the public MCP tools.

A SqliteTaskBackend over a git-initialised project root, with a real EventBuffer,
WriteJournal and TicketStore behind a TaskInterceptor and ``create_mcp_server``.
Only the LLM is faked: pass a curator double to ``build_stack`` for submit_task,
and ``Stack.answer_after`` makes that double stage a race against the live store
before it answers.

Import the fixture in the explicit re-export form so pytest registers it in the
importing module:

    from _task_write_stack import BuildStack, Stack, payload_of
    from _task_write_stack import build_stack as build_stack

``combine_audit_records`` reads the combine audit where the interceptor writes
it, under ``DARK_FACTORY_DATA_DIR``.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest_asyncio
from _curator_helpers import answer_each_with
from _fm_git_repos import _init_git_repo

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import TaskmasterConfig
from fused_memory.middleware.curator_types import CandidateTask, CuratorDecision
from fused_memory.middleware.task_interceptor import TaskInterceptor
from fused_memory.middleware.ticket_store import ResolveReason, TicketStatus, TicketStore
from fused_memory.models.reconciliation import ReconciliationEvent
from fused_memory.models.scope import resolve_project_id
from fused_memory.reconciliation.event_buffer import EventBuffer
from fused_memory.server.tools import create_mcp_server
from fused_memory.services.write_journal import WriteJournal


@dataclass
class Stack:
    root: str
    backend: SqliteTaskBackend
    interceptor: TaskInterceptor
    event_buffer: EventBuffer
    server: Any
    curator: Any

    async def call(self, tool: str, **args: Any) -> Any:
        return await self.server._tool_manager.call_tool(
            tool, {'project_root': self.root, **args},
        )

    async def resolve(self, ticket: str) -> dict[str, Any]:
        """The first resolve_ticket answer that is not an expired wait.

        The caller rule of ``server/tools.py::resolve_ticket``: an expired wait
        is not a decision, so ask again with the same ticket.
        """
        while True:
            answer = await self.call('resolve_ticket', ticket=ticket)
            if (answer.get('status'), answer.get('reason')) != (
                TicketStatus.PENDING, ResolveReason.WAIT_TIMEOUT,
            ):
                return answer

    async def seed(
        self,
        *,
        title: str = 'Planned task',
        description: str,
        details: str | None = None,
        status: str = 'pending',
        metadata: dict[str, Any] | None = None,
    ) -> str:
        created = await self.backend.add_task(
            project_root=self.root,
            title=title,
            description=description,
            details=details,
            status=status,
            metadata=json.dumps(metadata) if metadata is not None else None,
        )
        return str(created['id'])

    async def amended_events(self) -> list[ReconciliationEvent]:
        buffered = await self.event_buffer.peek_buffered(resolve_project_id(self.root), 1000)
        return [event for event in buffered if event.type == 'task_text_amended']

    def answer_after(
        self, before_answer: Callable[[Stack], Awaitable[object]], decision: CuratorDecision,
    ) -> None:
        """Make the curator run ``before_answer`` on this stack, then answer each candidate."""
        assert self.curator is not None, 'build the stack with a curator double'

        async def verdict(_candidate: CandidateTask) -> CuratorDecision:
            await before_answer(self)
            return decision

        answer_each_with(self.curator, verdict)

    def combine_audit_records(self) -> list[dict[str, Any]]:
        path = Path(os.environ['DARK_FACTORY_DATA_DIR']) / 'combine_audit.jsonl'
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def payload_of(event: ReconciliationEvent) -> dict[str, Any]:
    """An event's payload as its writer built it, without the stack's routing key."""
    return {key: value for key, value in event.payload.items() if key != '_project_root'}


BuildStack = Callable[..., Awaitable[Stack]]


@pytest_asyncio.fixture
async def build_stack(tmp_path: Path) -> AsyncIterator[BuildStack]:
    closers: list[Callable[[], Awaitable[object]]] = []

    async def _build(*, curator: Any = None, event_queue: Any = None) -> Stack:
        _init_git_repo(tmp_path / 'proj')
        root = str((tmp_path / 'proj').resolve())
        backend = SqliteTaskBackend(TaskmasterConfig(project_root=root))
        await backend.start()
        closers.append(backend.close)
        event_buffer = EventBuffer(db_path=tmp_path / 'events.db', buffer_size_threshold=100)
        await event_buffer.initialize()
        closers.append(event_buffer.close)
        journal = WriteJournal(tmp_path / 'wj')
        await journal.initialize()
        closers.append(journal.close)
        ticket_store = TicketStore(tmp_path / 'tickets.db')
        await ticket_store.initialize()
        closers.append(ticket_store.close)
        interceptor = TaskInterceptor(
            backend, None, event_buffer,
            ticket_store=ticket_store, curator=curator, event_queue=event_queue,
        )
        interceptor.set_write_journal(journal)
        closers.append(interceptor.close)
        server = create_mcp_server(AsyncMock(), task_interceptor=interceptor)
        return Stack(
            root=root,
            backend=backend,
            interceptor=interceptor,
            event_buffer=event_buffer,
            server=server,
            curator=curator,
        )

    yield _build
    for close in reversed(closers):
        await close()
