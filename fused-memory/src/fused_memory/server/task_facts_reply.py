"""The ``task_facts`` field of a read tool's reply: plans/live-task-facts-at-recall-prd.md C3."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from fused_memory.middleware.recall_annotation import BoundTask, TaskBindings, bind_tasks
from fused_memory.middleware.task_facts import (
    NO_TASK_STORE,
    Lookup,
    TaskFacts,
    TaskFactsReader,
    TaskRef,
    read_task_facts,
)
from fused_memory.models.enums import SourceStore
from fused_memory.models.memory import MemoryResult

logger = logging.getLogger(__name__)

__all__ = ['entity_reply_results', 'episode_results', 'node_result', 'task_facts_field']


async def task_facts_field(
    results: Sequence[MemoryResult],
    *,
    project_id: str,
    reader: TaskFactsReader | None,
    known_projects: Mapping[str, str],
) -> dict[str, Any]:
    """The live facts of the tasks *results* are about or mention, as the C3 JSON value.

    ``{'unavailable': reason}`` when no task store is configured or the join
    itself faulted; never raises.
    """
    if reader is None:
        return {'unavailable': NO_TASK_STORE}
    try:
        bindings = bind_tasks(results, project_id=project_id, known_projects=known_projects)
        read_at = datetime.now(UTC)
        facts = await read_task_facts(
            [bound.ref for bound in bindings.tasks], reader=reader, known_projects=known_projects,
        )
        return _serialize(bindings, facts, read_at)
    except Exception as exc:
        logger.warning('task_facts_field: the task facts join failed', exc_info=True)
        return {'unavailable': f'task facts join failed: {type(exc).__name__}: {exc}'}


def _serialize(
    bindings: TaskBindings, facts: Mapping[TaskRef, TaskFacts], read_at: datetime,
) -> dict[str, Any]:
    return {
        'read_at': read_at.isoformat(timespec='seconds'),
        'tasks': [_task_entry(bound, facts[bound.ref]) for bound in bindings.tasks],
        'ambiguous': list(bindings.ambiguous),
        'omitted_tasks': bindings.omitted_tasks,
        'results_not_scanned': bindings.results_not_scanned,
    }


def _task_entry(bound: BoundTask, fact: TaskFacts) -> dict[str, Any]:
    entry: dict[str, Any] = {
        'ref': _ref(bound.ref),
        'binding': bound.binding.value,
        'result_ids': list(bound.result_ids),
        'lookup': fact.lookup.value,
    }
    if fact.lookup is Lookup.FOUND:
        entry.update(
            status=fact.status,
            title=fact.title,
            waits_on=[{'ref': _ref(ref), 'status': status} for ref, status in fact.waits_on],
            finished=_finished(fact),
        )
    elif fact.lookup is Lookup.COULD_NOT_CHECK:
        entry['reason'] = fact.reason
    return entry


def _finished(fact: TaskFacts) -> dict[str, str | None] | None:
    if fact.finished_how is None and fact.finished_commit is None:
        return None
    return {'how': fact.finished_how, 'commit': fact.finished_commit}


def _ref(ref: TaskRef) -> str:
    return f'{ref.project_id}:{ref.task_id}'


def node_result(node: Mapping[str, Any]) -> MemoryResult:
    """A looked-up graph node as a result whose entities name the node itself."""
    name = node.get('name')
    return MemoryResult(
        id=str(node.get('uuid') or ''),
        content=node.get('summary') or '',
        source_store=SourceStore.graphiti,
        entities=[name] if isinstance(name, str) and name else [],
    )


def entity_reply_results(reply: Mapping[str, Any]) -> list[MemoryResult]:
    """get_entity's nodes, then its edges, as results."""
    return [
        *(node_result(node) for node in reply.get('nodes', [])),
        *(
            MemoryResult(
                id=str(edge.get('uuid') or ''), content=edge.get('fact') or '',
                source_store=SourceStore.graphiti,
            )
            for edge in reply.get('edges', [])
        ),
    ]


def episode_results(episodes: Sequence[Mapping[str, Any]]) -> list[MemoryResult]:
    """get_episodes' episodes as results."""
    return [
        MemoryResult(
            id=str(episode.get('uuid') or ''), content=episode.get('content') or '',
            source_store=SourceStore.graphiti,
        )
        for episode in episodes
    ]
