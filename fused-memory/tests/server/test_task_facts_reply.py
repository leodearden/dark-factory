"""``task_facts_field``: the C3 ``task_facts`` reply field (plans/live-task-facts-at-recall-prd.md) over a real store."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from _task_facts_store import TaskFactsStore, open_task_facts_store
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.backends.task_backend_types import TaskFactsRow
from fused_memory.middleware.recall_annotation import MAX_RESULTS_SCANNED
from fused_memory.middleware.task_facts import TaskFactsReader
from fused_memory.models.enums import SourceStore
from fused_memory.models.memory import MemoryResult
from fused_memory.server.task_facts_reply import task_facts_field

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

PROJECT = 'dark_factory'


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> AsyncIterator[TaskFactsStore]:
    async with open_task_facts_store(tmp_path, PROJECT) as opened:
        yield opened


async def _field(
    store: TaskFactsStore, results: Sequence[MemoryResult], reader: TaskFactsReader | None,
) -> dict[str, Any]:
    return await task_facts_field(
        results, project_id=PROJECT, reader=reader, known_projects=store.known_projects,
    )


class RaisingReader:
    async def get_task_facts(self, ids: Sequence[str], project_root: str) -> Mapping[str, TaskFactsRow]:
        raise RuntimeError('store is down')


def _note(id: str, content: str) -> MemoryResult:
    return MemoryResult(id=id, content=content, source_store=SourceStore.mem0)


def _edge(id: str, fact: str, entities: list[str]) -> MemoryResult:
    return MemoryResult(id=id, content=fact, source_store=SourceStore.graphiti, entities=entities)


@pytest.mark.asyncio
async def test_structural_and_mentioned_tasks_carry_their_live_facts(store: TaskFactsStore):
    done = await store.add('Ship the fix')
    pending = await store.add('Wire the reply')
    blocker = await store.add('Land the store read')
    await store.backend.add_dependency(pending, blocker, store.root)
    store.merge(done, 'abc123def')

    reply = await _field(store, [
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
async def test_no_reader_is_unavailable_whatever_the_results_say(store: TaskFactsStore, content: str):
    reply = await _field(store, [_note('m1', content)], None)

    assert reply == {'unavailable': 'no task store configured'}


@pytest.mark.asyncio
async def test_results_naming_no_task_give_an_empty_task_list(store: TaskFactsStore):
    reply = await _field(store, [_note('m1', 'Leo prefers small commits')], store.backend)

    assert 'read_at' in reply
    assert {key: value for key, value in reply.items() if key != 'read_at'} == {
        'tasks': [], 'ambiguous': [], 'omitted_tasks': 0, 'results_not_scanned': 0,
    }


@pytest.mark.asyncio
async def test_an_id_the_store_lacks_is_no_such_task_with_no_facts(store: TaskFactsStore):
    reply = await _field(store, [_note('m1', 'Task 4242 was filed')], store.backend)

    assert reply['tasks'] == [
        {'ref': f'{PROJECT}:4242', 'binding': 'mentioned', 'result_ids': ['m1'], 'lookup': 'no_such_task'},
    ]


@pytest.mark.asyncio
async def test_a_failed_store_read_is_could_not_check_with_its_reason(store: TaskFactsStore):
    reply = await _field(store, [_note('m1', 'Task 77 was filed')], RaisingReader())

    [entry] = reply['tasks']
    assert {key: entry[key] for key in ('ref', 'binding', 'result_ids', 'lookup')} == {
        'ref': f'{PROJECT}:77', 'binding': 'mentioned', 'result_ids': ['m1'], 'lookup': 'could_not_check',
    }
    assert 'RuntimeError' in entry['reason']
    assert not {'status', 'title', 'waits_on', 'finished'} & entry.keys()


@pytest.mark.asyncio
async def test_results_past_the_scan_bound_are_counted(store: TaskFactsStore):
    results = [_note(f'm{i}', 'Leo prefers small commits') for i in range(MAX_RESULTS_SCANNED + 1)]

    reply = await _field(store, results, store.backend)

    assert reply['results_not_scanned'] == 1


@pytest.mark.asyncio
async def test_a_fault_inside_the_join_is_reported_not_raised(store: TaskFactsStore):
    contentless = MemoryResult.model_construct(id='m1', source_store=SourceStore.mem0)

    reply = await _field(store, [contentless], store.backend)

    assert list(reply) == ['unavailable']
    assert reply['unavailable'].startswith('task facts join failed: ')


_FIXTURE = Path(__file__).resolve().parents[3] / 'shared' / 'tests' / 'fixtures' / 'task_facts' / 'c3_field.json'


def _key_sets_by_lookup(entries: Sequence[Mapping[str, Any]]) -> dict[str, set[frozenset[str]]]:
    by_lookup: dict[str, set[frozenset[str]]] = {}
    for entry in entries:
        by_lookup.setdefault(entry['lookup'], set()).add(frozenset(entry))
    return by_lookup


def _nested_key_sets(entries: Sequence[Mapping[str, Any]], key: str) -> set[frozenset[str]]:
    nested: set[frozenset[str]] = set()
    for entry in entries:
        value = entry.get(key)
        items = value if isinstance(value, list) else [value] if isinstance(value, dict) else []
        nested.update(frozenset(item) for item in items)
    return nested


class TestFixtureMatchesTheProducer:
    """shared/tests/fixtures/task_facts/c3_field.json carries exactly the keys this serialiser emits,
    so a key rename here cannot leave the fixture, and the orchestrator parser it feeds, stale."""

    @pytest.mark.asyncio
    async def test_the_fixture_has_the_producers_keys_for_every_lookup_kind(self, store: TaskFactsStore):
        merged = await store.add('Ship the fix')
        waiting = await store.add('Wire the reply')
        blocker = await store.add('Land the store read')
        await store.backend.add_dependency(waiting, blocker, store.root)
        store.merge(merged, 'abc123def')

        reply = await _field(store, [
            _edge('g1', 'Leo merged the fix', [f'Task {merged}']),
            _edge('g2', 'Leo reviewed the wiring', [f'Task {waiting}']),
            _edge('g3', 'mirrors a task', ['reify:132']),
            _note('m1', 'Task 4242 was filed'),
        ], store.backend)
        fixture = json.loads(_FIXTURE.read_text())['task_facts']

        produced = _key_sets_by_lookup(reply['tasks'])
        assert set(produced) == {'found', 'no_such_task', 'could_not_check'}
        assert set(fixture) == set(reply)
        assert _key_sets_by_lookup(fixture['tasks']) == produced
        assert _nested_key_sets(fixture['tasks'], 'waits_on') == _nested_key_sets(reply['tasks'], 'waits_on')
        assert _nested_key_sets(fixture['tasks'], 'finished') == _nested_key_sets(reply['tasks'], 'finished')
