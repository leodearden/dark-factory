"""A real submit stack driven through the public MCP tools: SQLite store, ticket store, interceptor.

Import the fixtures in the explicit re-export form so pytest registers them in the importing module
(the autouse ``passthrough_main_checkout`` included):

    from _submit_stack import Stack, TwoProjects, built_stack
    from _submit_stack import curator_creates as curator_creates
    from _submit_stack import curator_script as curator_script
    from _submit_stack import passthrough_main_checkout as passthrough_main_checkout
    from _submit_stack import stack as stack
    from _submit_stack import two_projects as two_projects

``two_projects`` is two project roots on one shared stack, whose interceptor knows both, so a
citation in one project can reach a task in the other.

``pending_promotion_escalations(root)`` reads a project's pending follow-up promotion-failure
escalations. It is a plain function, not a fixture: import it as ``from _submit_stack import
pending_promotion_escalations``.

``curator_creates`` creates every curated candidate as filed; ``curator_script`` answers each one
with the next scripted ``CuratorDecision`` (create when the script is empty) and never re-embeds.
A test uses one of the two, never both.

The stack's curator reads the store and an in-memory Qdrant corpus embedded to one constant vector,
never reaches a network service or the LLM, and takes its decisions from ``curator_creates`` /
``curator_script``.

``built_stack(tmp_path, invoke=...)`` builds the same stack without a fixture. Its *invoke* is the
curator's LLM boundary, so a test that hands it ``_curator_helpers.CuratorLlm().invoke`` runs every
curator stage for real and scripts only the LLM's verdicts:

    llm = CuratorLlm()
    async with built_stack(tmp_path, invoke=llm.invoke) as stack:
        ...
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from _curator_helpers import ExhaustibleEmbedder, file_as_one_batch, in_memory_corpus_curator
from escalation.categories import EscalationCategory
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from orchestrator.dependency_verdict import deps_verdict
from shared.followup_hold_records import FOLLOWUP_HOLDER_METADATA_KEY
from shared.project_layout import escalation_queue_dir

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import CuratorConfig, FusedMemoryConfig, TaskmasterConfig
from fused_memory.middleware.curator_types import CuratorDecision, PreparedCandidate
from fused_memory.middleware.followup_promotion_escalation import ANCHOR_TASK_ID
from fused_memory.middleware.project_prefix_registry import ProjectPrefixRegistry
from fused_memory.middleware.task_curator import TaskCurator
from fused_memory.middleware.task_interceptor import TaskInterceptor
from fused_memory.middleware.ticket_store import ResolveReason, TicketStatus, TicketStore
from fused_memory.models.reconciliation import EventType
from fused_memory.models.scope import resolve_project_id
from fused_memory.reconciliation.event_buffer import EventBuffer
from fused_memory.server.tools import create_mcp_server


def pending_promotion_escalations(root: str) -> list[Escalation]:
    return EscalationQueue(escalation_queue_dir(root)).get_by_task(ANCHOR_TASK_ID, status='pending')


@pytest.fixture(autouse=True)
def passthrough_main_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stack's project roots are tmp_path directories, not git checkouts."""
    monkeypatch.setattr('fused_memory.server.tools.resolve_main_checkout', lambda p: str(p))


@dataclass
class Stack:
    root: str
    backend: SqliteTaskBackend
    interceptor: TaskInterceptor
    curator: TaskCurator
    server: Any
    ticket_store: TicketStore
    event_buffer: EventBuffer

    async def call(self, tool: str, **args: Any) -> Any:
        return await self.server._tool_manager.call_tool(tool, {'project_root': self.root, **args})

    async def events(self, event_type: EventType) -> list[dict[str, Any]]:
        """The payloads of this project's journaled events of *event_type*, oldest first.

        The interceptor's ``_project_root`` envelope key is dropped, so a payload reads as emitted.
        """
        journaled = await self.event_buffer.peek_buffered(resolve_project_id(self.root), limit=10_000)
        return [
            {key: value for key, value in event.payload.items() if key != '_project_root'}
            for event in journaled if event.type == event_type
        ]

    async def task_count(self) -> int:
        return len((await self.call('get_tasks'))['tasks'])

    async def row(self, task_id: str) -> dict[str, Any]:
        result = await self.call('get_task', id=task_id)
        assert 'error' not in result, result
        return result

    async def metadata(self, task_id: str) -> dict[str, Any]:
        return (await self.row(task_id))['metadata']

    async def dependencies(self, task_id: str) -> list[str]:
        """The task's local dependency ids, as strings."""
        return [str(dependency) for dependency in (await self.row(task_id)).get('dependencies') or []]

    async def dependencies_satisfied(self, task_id: str) -> bool:
        """Whether the scheduler's own dependency predicate finds *task_id*'s dependencies satisfied."""
        statuses = {str(task['id']): task['status'] for task in (await self.call('get_tasks'))['tasks']}
        return deps_verdict(await self.row(task_id), statuses).satisfied

    async def holder_ids(self) -> list[str]:
        """Every task carrying the follow-up holder marker, in any status."""
        found = await self.call('find_tasks_by_metadata', key=FOLLOWUP_HOLDER_METADATA_KEY)
        assert 'error' not in found, found
        return [str(row['task_id']) for row in found['results']]

    async def held_ids(self) -> list[str]:
        """Every task with a dependency edge on a follow-up holder: the edge is what holds a task now."""
        holders = set(await self.holder_ids())
        return [
            str(task['id']) for task in (await self.call('get_tasks'))['tasks']
            if holders.intersection(str(dependency) for dependency in task.get('dependencies') or [])
        ]

    def escalation_queue(self) -> EscalationQueue:
        """This project's escalation queue."""
        return EscalationQueue(escalation_queue_dir(self.root))

    def pending_escalations(self) -> list[Escalation]:
        """Every pending escalation in this project's queue."""
        return self.escalation_queue().get_pending()

    def file_resolved_gate(self, task_id: str, resolution: str) -> str:
        """The id of a human gate on *task_id*, filed in this project's queue already resolved by *resolution*."""
        queue = self.escalation_queue()
        gate = Escalation(
            id=queue.make_id(task_id), task_id=task_id, agent_role='interactive', severity='blocking',
            category=EscalationCategory.MILESTONE_GATE, summary=f'Confirm task {task_id} landed', level=2,
        )
        return queue.submit_resolved(gate, resolution, resolved_by='interactive', resolution_class='addressed').id

    async def seed(self, title: str, metadata: dict[str, Any], **fields: str) -> str:
        """A row written straight to the store, past every submit-boundary guard.

        ``fields`` carries any of status, description, details and priority.
        """
        created = await self.backend.add_task(
            project_root=self.root, title=title, metadata=json.dumps(metadata), **fields,
        )
        return str(created['id'])

    async def submit(self, **args: Any) -> tuple[str, dict[str, Any]]:
        """File through submit_task and return the ticket with its resolve_ticket answer."""
        submitted = await self.call('submit_task', **args)
        assert 'ticket' in submitted, submitted
        return submitted['ticket'], await self.resolve(submitted['ticket'])

    async def submit_as_one_batch(self, filings: Sequence[Mapping[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
        """File each of *filings* through submit_task as one curator worker batch.

        Returns each ticket with its resolve_ticket answer, in filing order. The batch is formed by
        ``_curator_helpers.file_as_one_batch``, so the first filing must carry a title.
        """
        tickets = await file_as_one_batch(
            self.curator, filings, lambda filing: self.call('submit_task', **filing),
        )
        return [(ticket, await self.resolve(ticket)) for ticket in tickets]

    async def resolve(self, ticket: str, *, wait_seconds: float | None = None) -> dict[str, Any]:
        """The first resolve_ticket answer that is not an expired wait.

        The caller rule of ``server/tools.py::resolve_ticket``: an expired wait is not a decision, so
        ask again with the same ticket and never re-submit. ``None`` is the tool's own default wait.
        """
        while True:
            answer = await self.call('resolve_ticket', ticket=ticket, timeout_seconds=wait_seconds)
            if (answer.get('status'), answer.get('reason')) != (TicketStatus.PENDING, ResolveReason.WAIT_TIMEOUT):
                return answer

    async def file_normal(self, **args: Any) -> str:
        _ticket, resolved = await self.submit(**args)
        assert resolved.get('status') == 'created', resolved
        return str(resolved['task_id'])

    async def ticket_outcome(self, ticket: str) -> dict[str, Any] | None:
        """The persisted ticket outcome (result_json), read through the store's public row."""
        row = await self.ticket_store.get(ticket)
        assert row is not None, ticket
        result_json = row['result_json']
        return None if result_json is None else json.loads(result_json)

    async def file_planned(self, **args: Any) -> str:
        result = await self.call('submit_task', planning_mode=True, **args)
        assert 'error' not in result, result
        return str(result['task_id'])


@dataclass(frozen=True)
class TwoProjects:
    """Two project roots on one stack: every store, the interceptor and the server are shared."""

    home: Stack
    other: Stack


@asynccontextmanager
async def built_stack(
    tmp_path: Path, *, invoke: AsyncMock | None = None, prefix_registry: ProjectPrefixRegistry | None = None,
) -> AsyncIterator[Stack]:
    """A stack at ``tmp_path/'proj'``; with no *prefix_registry* its interceptor knows that root alone.

    The interceptor's own default knows the real dark-factory checkout, so a project id in a
    test's ``external_deps`` could otherwise open and write the production task store. *invoke*
    is the curator's LLM boundary, one that must never be reached by default. The root is a real
    directory, as a deployed project's is, so no startup pass skips it as a phantom root.
    """
    root = str(tmp_path / 'proj')
    Path(root).mkdir(parents=True, exist_ok=True)
    if prefix_registry is None:
        prefix_registry = ProjectPrefixRegistry(project_to_root={resolve_project_id(root): root})
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=str(tmp_path)), task_metadata_enforce=True)
    await backend.start()
    event_buffer = EventBuffer(db_path=tmp_path / 'events.db', buffer_size_threshold=100)
    await event_buffer.initialize()
    ticket_store = TicketStore(tmp_path / 'tickets.db')
    await ticket_store.initialize()
    config = FusedMemoryConfig()
    config.taskmaster = None
    config.curator = CuratorConfig()
    curator = in_memory_corpus_curator(
        ExhaustibleEmbedder(config.embedder.dimensions), config, taskmaster=backend, invoke=invoke,
    )
    interceptor = TaskInterceptor(
        backend, None, event_buffer, config,
        ticket_store=ticket_store, curator=curator, prefix_registry=prefix_registry,
    )
    server = create_mcp_server(AsyncMock(), task_interceptor=interceptor)
    try:
        yield Stack(
            root=root, backend=backend, interceptor=interceptor, curator=curator,
            server=server, ticket_store=ticket_store, event_buffer=event_buffer,
        )
    finally:
        await interceptor.close()
        await event_buffer.close()
        await backend.close()


@pytest_asyncio.fixture
async def stack(tmp_path: Path) -> AsyncIterator[Stack]:
    async with built_stack(tmp_path) as built:
        yield built


@pytest_asyncio.fixture
async def two_projects(tmp_path: Path) -> AsyncIterator[TwoProjects]:
    """``home`` at ``tmp_path/'proj'`` and ``other`` at ``tmp_path/'other'``; the interceptor knows both."""
    home_root, other_root = str(tmp_path / 'proj'), str(tmp_path / 'other')
    registry = ProjectPrefixRegistry(
        project_to_root={resolve_project_id(root): root for root in (home_root, other_root)},
    )
    async with built_stack(tmp_path, prefix_registry=registry) as home:
        yield TwoProjects(home=home, other=dataclasses.replace(home, root=other_root))


@pytest.fixture
def curator_creates(monkeypatch: pytest.MonkeyPatch) -> list[PreparedCandidate]:
    """Every curated candidate is created as filed; the candidates the curator was handed are kept."""
    handed: list[PreparedCandidate] = []

    async def _create_each(self, prepared, project_id, project_root):
        handed.extend(prepared)
        return [CuratorDecision(action='create', justification='submit-stack test') for _ in prepared]

    monkeypatch.setattr(TaskCurator, 'curate_prepared', _create_each)
    return handed


@dataclass
class CuratorScript:
    """Scripted curator answers: ``decisions`` are consumed first in, first out, one per candidate."""

    decisions: list[CuratorDecision] = field(default_factory=list)
    handed: list[PreparedCandidate] = field(default_factory=list)
    reembedded: list[str] = field(default_factory=list)


@pytest.fixture
def curator_script(monkeypatch: pytest.MonkeyPatch) -> CuratorScript:
    """Each curated candidate gets the next scripted decision; a combine records, never embeds."""
    script = CuratorScript()

    async def _scripted(self, prepared, project_id, project_root):
        script.handed.extend(prepared)
        return [
            script.decisions.pop(0) if script.decisions
            else CuratorDecision(action='create', justification='submit-stack script default')
            for _ in prepared
        ]

    async def _record_reembed(self, task_id, candidate, project_id):
        script.reembedded.append(task_id)

    monkeypatch.setattr(TaskCurator, 'curate_prepared', _scripted)
    monkeypatch.setattr(TaskCurator, 'reembed_task', _record_reembed)
    return script
