"""Token-budget context assembler for reconciliation payloads.

Replaces the fixed count-based chunking with dynamic, event-driven payload
assembly.  For each event in the backlog, fetches related context (memories,
entities, task details) and accumulates until the token budget is reached.

Context is deduplicated across events — if two events reference the same
entity, its context is counted only once.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from fused_memory.middleware.recall_annotation import bind_tasks, render_task_facts
from fused_memory.middleware.task_facts import read_task_facts
from fused_memory.models.reconciliation import (
    AssembledPayload,
    ContextFetchFailure,
    ContextItem,
    EventType,
    ReconciliationEvent,
)
from fused_memory.reconciliation.child_memory_link import render_parent_link
from fused_memory.services.read_telemetry import (
    summarize_search_query,
    summarize_search_results,
)
from fused_memory.utils.async_utils import gather_collect
from fused_memory.utils.clip_disclosure import elide_text

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fused_memory.backends.task_backend_protocol import TaskBackendProtocol
    from fused_memory.config.schema import ReconciliationConfig
    from fused_memory.models.memory import MemoryResult
    from fused_memory.services.memory_service import MemoryService

logger = logging.getLogger(__name__)

#: Per-query result limit for a memory_hints execution. Named because the value
#: is both PASSED to the search and JOURNALLED with it, and a journalled limit
#: that disagrees with the real one would misreport what the search could have
#: returned (SPOT).
_HINT_SEARCH_LIMIT = 3

#: How many leading memory_hints queries a reconciliation run executes.
#: audit_trail_rotation.py never sheds this prefix.
HINT_QUERIES_EXECUTED = 3

#: `write_ops.source` for a memory_hints execution. A distinct value from the
#: MCP boundary's 'mcp_tool' so a consumer can tell a reconciliation-originated
#: read from an agent-originated one without re-deriving it from `operation`.
_HINT_JOURNAL_SOURCE = 'reconciliation_hint'

#: Per-item render caps from the 2026-10 corpus measurement; reconciliation.token_budget is sized to
#: hold a measured backlog chunk at these values, so they change together (plans/recon-evidence-caps-measurement-2026-10.md).
_TASK_DESC_CHARS = 4_000
_MEMORY_BODY_CHARS = 2_000

#: Cap on a failed fetch's error text, which Stage 1 reads verbatim: a handler
#: exception can carry a whole JSON or stderr body.
_FETCH_ERROR_CHARS = 300


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for mixed English/JSON."""
    return len(text) // 4


def format_event(event: ReconciliationEvent) -> str:
    """Format an event the same way ``stage1_payload_format.py::format_events`` does."""
    return f'- [{event.type.value}] {event.timestamp.isoformat()}: {json.dumps(event.payload)}'


def _format_memory_result(result: MemoryResult) -> str:
    """Format a MemoryResult into a context line."""
    content = elide_text(result.content, _MEMORY_BODY_CHARS, field='content').text
    source = result.source_store.value if result.source_store else '?'
    cat = result.category.value if result.category else '?'
    return f'- [{result.id}]{render_parent_link(result.metadata)} ({source}/{cat}): {content}'


def _format_task(task: dict, *, display_id: str | None = None) -> str:
    """Format a task dict into a context line.

    Args:
        task: Task dict returned by taskmaster.get_task().
        display_id: When provided, use this as the rendered task ID instead of
            task.get('id').  Pass the qualified ID from the event payload (e.g.
            '450.2') so subtasks are cross-referenceable with the Active Task Tree
            section that already uses qualified IDs.
    """
    tid = display_id if display_id else task.get('id', '?')
    title = task.get('title', '?')
    status = task.get('status', '?')
    deps = task.get('dependencies', [])
    desc = elide_text(task.get('description'), _TASK_DESC_CHARS, field='description').text
    hints = task.get('metadata', {}).get('memory_hints', '')
    parts = [f'- [task:{tid}] ({status}) {title} deps={deps}']
    if desc:
        parts.append(f'  desc: {desc}')
    if hints:
        parts.append(f'  memory_hints: {json.dumps(hints)}')
    return '\n'.join(parts)


class ContextAssembler:
    """Builds a token-budgeted payload by iterating through events and
    fetching related context for each one."""

    def __init__(
        self,
        memory_service: MemoryService,
        taskmaster: TaskBackendProtocol | None,
        config: ReconciliationConfig,
        project_root: str = '',
        *,
        known_projects: Mapping[str, str],
    ):
        self.memory = memory_service
        self.taskmaster = taskmaster
        self.config = config
        self.project_root = project_root
        self.known_projects = known_projects
        self._search_limit = config.context_search_limit
        self._batch_size = config.context_fetch_batch_size

    async def assemble(
        self,
        events: list[ReconciliationEvent],
        project_id: str,
    ) -> AssembledPayload:
        """Build a token-budgeted payload from events with per-event context.

        Iterates through events oldest-first, fetching related context for
        each one.  Stops when the token budget is reached.  Returns an
        AssembledPayload with the events that fit and their deduplicated
        context.
        """
        budget = self.config.token_budget

        # Fixed overhead: system prompt (~950 tokens) + template chrome (~450)
        used = 1_400
        chunk_events: list[ReconciliationEvent] = []
        context_items: dict[str, ContextItem] = {}
        context_fetch_failures: list[ContextFetchFailure] = []

        # Process events in batches for parallelized context fetching
        event_idx = 0
        budget_reached = False
        while event_idx < len(events) and not budget_reached:
            batch = events[event_idx:event_idx + self._batch_size]
            event_idx += len(batch)

            # Fetch context for all events in batch concurrently
            fetch_tasks = [
                self._fetch_context(event, project_id)
                for event in batch
            ]
            # Two-tier check via gather_collect (fused_memory.utils.async_utils).
            # Pass 1 (inside gather_collect): re-raises structured-cancellation
            # signals — this preserves the structured-cancellation contract and
            # prevents the assembler from silently converting a shutdown signal
            # into an empty context list.
            # Pass 2 (below): an ordinary Exception degrades that event to empty
            # context AND is recorded, once the event is in the chunk, so the
            # consumer reads its context as unknown rather than absent.
            batch_contexts = await gather_collect(fetch_tasks)

            for event, ctx_result in zip(batch, batch_contexts, strict=True):
                fetch_failure = None
                if isinstance(ctx_result, Exception):
                    error = f'{type(ctx_result).__name__}: {ctx_result}'
                    logger.warning(f'Context fetch failed for event {event.id}: {error}')
                    fetch_failure = ContextFetchFailure(
                        event_id=event.id,
                        event_type=event.type.value,
                        error=elide_text(error, _FETCH_ERROR_CHARS, field='error').text,
                    )
                    ctx_result = []

                # Deduplicate context items
                new_items = [
                    item for item in ctx_result  # pyright: ignore[reportGeneralTypeIssues]  # Pass 1 already re-raised non-Exception BaseExceptions; pyright can't narrow past them
                    if item.id not in context_items
                ]

                # Estimate cost of this event + its new context
                event_text = format_event(event)
                event_cost = estimate_tokens(event_text)
                context_cost = sum(item.token_estimate for item in new_items)
                total_cost = event_cost + context_cost

                if used + total_cost > budget and chunk_events:
                    # Budget exceeded and we have at least one event — stop
                    budget_reached = True
                    break

                # Add event and its context
                chunk_events.append(event)
                if fetch_failure is not None:
                    context_fetch_failures.append(fetch_failure)
                for item in new_items:
                    context_items[item.id] = item
                used += total_cost

        events_remaining = len(events) - len(chunk_events)

        logger.info(
            f'Context assembly complete: {len(chunk_events)} events, '
            f'{len(context_items)} context items, '
            f'{used} estimated tokens, '
            f'{events_remaining} events remaining'
        )

        return AssembledPayload(
            events=chunk_events,
            context_items=context_items,
            total_tokens=used,
            events_remaining=events_remaining,
            token_budget=budget,
            context_fetch_failures=tuple(context_fetch_failures),
        )

    async def _fetch_context(
        self,
        event: ReconciliationEvent,
        project_id: str,
    ) -> list[ContextItem]:
        """Dispatch context fetching by event type."""
        dispatch = {
            EventType.memory_added: self._ctx_memory_added,
            EventType.memory_deleted: self._ctx_memory_deleted,
            EventType.task_status_changed: self._ctx_task_event,
            EventType.task_created: self._ctx_task_event,
            EventType.task_modified: self._ctx_task_event,
            EventType.task_deleted: self._ctx_task_deleted,
            EventType.episode_added: self._ctx_episode_added,
        }
        handler = dispatch.get(event.type)
        if handler is None:
            return []
        return await handler(event, project_id)

    async def _memory_items_with_task_facts(
        self, results: Sequence[MemoryResult], project_id: str, *, event_id: str,
    ) -> list[ContextItem]:
        """*results* as context items, then one block of the live facts of the tasks they name."""
        items = [
            ContextItem(id=r.id, source=r.source_store.value, formatted=_format_memory_result(r))
            for r in results
        ]
        bindings = bind_tasks(results, project_id=project_id, known_projects=self.known_projects)
        facts = await read_task_facts(
            [bound.ref for bound in bindings.tasks],
            reader=self.taskmaster, known_projects=self.known_projects,
        )
        block = render_task_facts(bindings, facts, project_id=project_id, read_at=datetime.now(UTC))
        if block:
            items.append(ContextItem(id=f'task-facts:{event_id}', source='task', formatted=block))
        return items

    async def _ctx_memory_added(
        self, event: ReconciliationEvent, project_id: str,
    ) -> list[ContextItem]:
        """Search for related/duplicate memories based on content preview."""
        preview = event.payload.get('content_preview', '')
        if not preview:
            return []
        category = event.payload.get('category')
        categories = [category] if category else None
        results = await self.memory.search(
            query=preview,
            project_id=project_id,
            categories=categories,
            limit=self._search_limit,
        )
        return await self._memory_items_with_task_facts(results, project_id, event_id=event.id)

    async def _ctx_memory_deleted(
        self, event: ReconciliationEvent, project_id: str,
    ) -> list[ContextItem]:
        """Search for references to the deleted memory."""
        memory_id = event.payload.get('memory_id', '')
        if not memory_id:
            return []
        results = await self.memory.search(
            query=f'memory {memory_id}',
            project_id=project_id,
            limit=3,
        )
        return await self._memory_items_with_task_facts(results, project_id, event_id=event.id)

    async def _ctx_task_event(
        self, event: ReconciliationEvent, project_id: str,
    ) -> list[ContextItem]:
        """Fetch task details and its memory hints."""
        task_id = event.payload.get('task_id', '')
        if not task_id or not self.taskmaster:
            return []
        task = await self.taskmaster.get_task(
            task_id=str(task_id),
            project_root=self.project_root,
        )
        if not task:
            return []
        items = [
            ContextItem(
                id=f'task:{task_id}',
                source='task',
                formatted=_format_task(task, display_id=str(task_id)),
            ),
        ]
        # If task has memory hints with queries, search for each
        hints = (task.get('metadata') or {}).get('memory_hints', {})
        queries = hints.get('queries', []) if isinstance(hints, dict) else []
        # Resolved ONCE, not per query, and via the public accessor rather than
        # MemoryService's private attribute. None means an unwired deployment,
        # which must journal nothing rather than fail.
        journal = getattr(self.memory, 'write_journal', None)
        _hint_exc_logged = False
        _hint_journal_exc_logged = False
        hint_results: list[MemoryResult] = []
        for query in queries[:HINT_QUERIES_EXECUTED]:
            try:
                results = await self.memory.search(
                    query=query,
                    project_id=project_id,
                    limit=_HINT_SEARCH_LIMIT,
                )
                hint_results.extend(results)
            except Exception:
                if not _hint_exc_logged:
                    logger.warning('memory.search failed for hint query; skipping', exc_info=True)
                    _hint_exc_logged = True
                else:
                    logger.warning('memory.search failed for hint query; skipping')
                continue
            if journal is None:
                continue
            try:
                # The THIRD producer of the shape whose single home is
                # fused_memory/services/read_telemetry.py::summarize_search_results
                # (INV-5).  Raw results — grouping is applied only at the MCP
                # boundary, and reconciliation reads below it.
                #
                # `caller_task_id` is the ONE identity in scope here: the
                # assembler has no run_id or causation_id at assemble() time,
                # and gaining one would mean another __init__ parameter that
                # every assembler stub in tests/test_harness.py must accept.
                #
                # degraded/failed_stores is recorded here exactly as the other
                # two producers record it.  Without it a hint search that ran
                # against a downed store journals a row indistinguishable from
                # one that genuinely found nothing — a wrong answer rather than
                # a missing one, in the field leaf eta reads first.  getattr
                # because a back-compat plain list carries no degrade metadata,
                # and a plain list never degrades.
                hint_failed_stores = getattr(results, 'failed_stores', None)
                await journal.log_write_op(
                    write_op_id=str(uuid.uuid4()),
                    source=_HINT_JOURNAL_SOURCE,
                    operation='search',
                    project_id=project_id,
                    kind='read',
                    params={
                        **summarize_search_query(query),
                        'limit': _HINT_SEARCH_LIMIT,
                        'caller_task_id': str(task_id),
                    },
                    result_summary=summarize_search_results(
                        results, failed_stores=hint_failed_stores,
                    ),
                    success=not getattr(results, 'degraded', False),
                )
            except Exception:
                # Telemetry must never cost the caller its hint results. The
                # rows lost here are counted by WriteJournal's drop counter, so
                # a burst is visible rather than silently starving leaf eta.
                if not _hint_journal_exc_logged:
                    logger.warning(
                        'journalling failed for hint query; hint results kept',
                        exc_info=True,
                    )
                    _hint_journal_exc_logged = True
                else:
                    logger.warning('journalling failed for hint query; hint results kept')
        items.extend(await self._memory_items_with_task_facts(hint_results, project_id, event_id=event.id))
        return items

    async def _ctx_task_deleted(
        self, event: ReconciliationEvent, project_id: str,
    ) -> list[ContextItem]:
        """Search for orphaned references to the deleted task."""
        task_id = event.payload.get('task_id', '')
        if not task_id:
            return []
        results = await self.memory.search(
            query=f'task {task_id}',
            project_id=project_id,
            limit=3,
        )
        return await self._memory_items_with_task_facts(results, project_id, event_id=event.id)

    async def _ctx_episode_added(
        self, event: ReconciliationEvent, project_id: str,
    ) -> list[ContextItem]:
        """Search for entities related to the new episode."""
        preview = event.payload.get('content_preview', '')
        if not preview:
            return []
        results = await self.memory.search(
            query=preview,
            project_id=project_id,
            limit=self._search_limit,
        )
        return await self._memory_items_with_task_facts(results, project_id, event_id=event.id)

