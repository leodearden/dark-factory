"""``task_facts_field``: the C3 ``task_facts`` reply field (plans/live-task-facts-at-recall-prd.md) over a real store."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from _out_of_band_task_writes import write_task_out_of_band

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.backends.task_backend_types import TaskFactsRow
from fused_memory.config.schema import TaskmasterConfig
from fused_memory.middleware.recall_annotation import MAX_RESULTS_SCANNED
from fused_memory.middleware.task_facts import TaskFactsReader
from fused_memory.models.enums import SourceStore
from fused_memory.models.memory import MemoryResult
from fused_memory.server.task_facts_reply import task_facts_field

PROJECT = 'dark_factory'


@dataclass
class Store:
    backend: SqliteTaskBackend
    root: str

    @property
    def known_projects(self) -> dict[str, str]:
        return {PROJECT: self.root}

    async def add(self, title: str) -> str:
        return (await self.backend.add_task(project_root=self.root, title=title))['id']

    async def field(self, results: Sequence[MemoryResult], reader: TaskFactsReader | None) -> dict[str, Any]:
        return await task_facts_field(
            results, project_id=PROJECT, reader=reader, known_projects=self.known_projects,
        )


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> AsyncIterator[Store]:
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=str(tmp_path)))
    await backend.start()
    try:
        yield Store(backend, str(tmp_path / 'proj'))
    finally:
        await backend.close()


class RaisingReader:
    async def get_task_facts(self, ids: Sequence[str], project_root: str) -> Mapping[str, TaskFactsRow]:
        raise RuntimeError('store is down')


def _note(id: str, content: str) -> MemoryResult:
    return MemoryResult(id=id, content=content, source_store=SourceStore.mem0)


def _edge(id: str, fact: str, entities: list[str]) -> MemoryResult:
    return MemoryResult(id=id, content=fact, source_store=SourceStore.graphiti, entities=entities)


def _merged(store: Store, task_id: str, commit: str) -> None:
    write_task_out_of_band(
        store.root, task_id, status='done',
        metadata=json.dumps({'done_provenance': {'kind': 'merged', 'commit': commit}}),
    )


@pytest.mark.asyncio
async def test_structural_and_mentioned_tasks_carry_their_live_facts(store: Store):
    done = await store.add('Ship the fix')
    pending = await store.add('Wire the reply')
    blocker = await store.add('Land the store read')
    await store.backend.add_dependency(pending, blocker, store.root)
    _merged(store, done, 'abc123def')

    reply = await store.field([
        _note('m1', f'Task {done} remains pending'),
        _edge('g1', 'Leo reviewed the wiring', [f'Task {pending}']),
    ], store.backend)

    read_at = datetime.fromisoformat(reply.pop('read_at'))
    assert read_at.tzinfo is not None and read_at.utcoffset() is not None
    assert reply == {
        'tasks': [
            {
                'ref': f'{PROJECT}:{pending}', 'binding': 'structural', 'result_ids': ['g1'],
                'lookup': 'found', 'status': 'pending', 'title': 'Wire the reply',
                'waits_on': [{'ref': f'{PROJECT}:{blocker}', 'status': 'pending'}], 'finished': None,
            },
            {
                'ref': f'{PROJECT}:{done}', 'binding': 'mentioned', 'result_ids': ['m1'],
                'lookup': 'found', 'status': 'done', 'title': 'Ship the fix',
                'waits_on': [], 'finished': {'how': 'merged', 'commit': 'abc123def'},
            },
        ],
        'ambiguous': [],
        'omitted_tasks': 0,
        'results_not_scanned': 0,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize('content', ['Task 12 remains pending', 'Nothing about work items'])
async def test_no_reader_is_unavailable_whatever_the_results_say(store: Store, content: str):
    reply = await store.field([_note('m1', content)], None)

    assert reply == {'unavailable': 'no task store configured'}


@pytest.mark.asyncio
async def test_results_naming_no_task_give_an_empty_task_list(store: Store):
    reply = await store.field([_note('m1', 'Leo prefers small commits')], store.backend)

    assert 'read_at' in reply
    assert {key: value for key, value in reply.items() if key != 'read_at'} == {
        'tasks': [], 'ambiguous': [], 'omitted_tasks': 0, 'results_not_scanned': 0,
    }


@pytest.mark.asyncio
async def test_an_id_the_store_lacks_is_no_such_task_with_no_facts(store: Store):
    reply = await store.field([_note('m1', 'Task 4242 was filed')], store.backend)

    assert reply['tasks'] == [
        {'ref': f'{PROJECT}:4242', 'binding': 'mentioned', 'result_ids': ['m1'], 'lookup': 'no_such_task'},
    ]


@pytest.mark.asyncio
async def test_a_failed_store_read_is_could_not_check_with_its_reason(store: Store):
    reply = await store.field([_note('m1', 'Task 77 was filed')], RaisingReader())

    [entry] = reply['tasks']
    assert {key: entry[key] for key in ('ref', 'binding', 'result_ids', 'lookup')} == {
        'ref': f'{PROJECT}:77', 'binding': 'mentioned', 'result_ids': ['m1'], 'lookup': 'could_not_check',
    }
    assert 'RuntimeError' in entry['reason']
    assert not {'status', 'title', 'waits_on', 'finished'} & entry.keys()


@pytest.mark.asyncio
async def test_results_past_the_scan_bound_are_counted(store: Store):
    results = [_note(f'm{i}', 'Leo prefers small commits') for i in range(MAX_RESULTS_SCANNED + 1)]

    reply = await store.field(results, store.backend)

    assert reply['results_not_scanned'] == 1


@pytest.mark.asyncio
async def test_a_fault_inside_the_join_is_reported_not_raised(store: Store):
    contentless = MemoryResult.model_construct(id='m1', source_store=SourceStore.mem0)

    reply = await store.field([contentless], store.backend)

    assert list(reply) == ['unavailable']
    assert reply['unavailable'].startswith('task facts join failed: ')
