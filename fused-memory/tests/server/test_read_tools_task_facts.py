"""The ``task_facts`` field on the read tools' replies (plans/live-task-facts-at-recall-prd.md C3)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from _fm_helpers import _make_rate_limit_error
from _task_facts_store import TaskFactsStore, open_task_facts_store
from mcp.server.fastmcp import FastMCP

from fused_memory.backends.graphiti_client import NodeNotFoundError
from fused_memory.models.enums import SourceStore
from fused_memory.models.memory import MemoryResult
from fused_memory.server.tools import create_mcp_server
from fused_memory.services.memory_service import MemoryService, SearchResults

PROJECT = 'dark_factory'
NO_STORE = {'unavailable': 'no task store configured'}
NOT_TEXT = ['not', 'text']


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> AsyncIterator[TaskFactsStore]:
    async with open_task_facts_store(tmp_path, PROJECT) as opened:
        yield opened


def _served(store: TaskFactsStore, service: Any) -> FastMCP:
    interceptor = AsyncMock()
    interceptor.get_task_facts = store.backend.get_task_facts
    return create_mcp_server(service, task_interceptor=interceptor, known_projects=store.known_projects)


def _search_service(results: SearchResults) -> AsyncMock:
    service = AsyncMock()
    service.search = AsyncMock(return_value=results)
    service.count_memories_by_metadata = AsyncMock(return_value=0)
    service.get_memories_by_metadata = AsyncMock(return_value=[])
    return service


async def _search(server: FastMCP, **args: Any) -> dict[str, Any]:
    return await server._tool_manager.call_tool('search', {'query': 'q', 'project_id': PROJECT, **args})


def _assert_join_failed(field: dict[str, Any]) -> None:
    assert list(field) == ['unavailable'], field
    assert field['unavailable'].startswith('task facts join failed: ')


def _without_read_at(field: dict[str, Any]) -> dict[str, Any]:
    assert isinstance(field.get('read_at'), str), field
    return {key: value for key, value in field.items() if key != 'read_at'}


class TestSearch:
    @pytest.mark.asyncio
    async def test_b1_a_mentioned_task_carries_its_live_status_and_the_result_is_untouched(self, store: TaskFactsStore):
        task_id = await store.add('Ship the fix')
        store.merge(task_id, 'abc123def')
        text = f'Task {task_id} remains pending'
        service = _search_service(SearchResults([
            MemoryResult(id='m1', content=text, source_store=SourceStore.mem0, metadata={'x_marker': 'v'}),
        ]))

        reply = await _search(_served(store, service))

        assert reply['task_facts']['tasks'] == [{
            'ref': f'{PROJECT}:{task_id}', 'binding': 'mentioned', 'result_ids': ['m1'],
            'lookup': 'found', 'status': 'done', 'title': 'Ship the fix',
            'waits_on': [], 'finished': {'how': 'merged', 'commit': 'abc123def'},
        }]
        assert reply['results'][0]['content'] == text
        assert reply['results'][0]['metadata'] == {'x_marker': 'v'}

    @pytest.mark.asyncio
    async def test_b6_no_task_store_is_unavailable(self):
        service = _search_service(SearchResults([
            MemoryResult(id='m1', content='Task 12 remains pending', source_store=SourceStore.mem0),
        ]))

        reply = await _search(create_mcp_server(service))

        assert reply['task_facts'] == NO_STORE

    @pytest.mark.asyncio
    async def test_no_results_give_an_empty_task_list(self, store: TaskFactsStore):
        reply = await _search(_served(store, _search_service(SearchResults([]))))

        assert _without_read_at(reply['task_facts']) == {
            'tasks': [], 'ambiguous': [], 'omitted_tasks': 0, 'results_not_scanned': 0,
        }

    @pytest.mark.asyncio
    async def test_a_degraded_search_still_carries_task_facts(self, store: TaskFactsStore):
        service = _search_service(SearchResults([], degraded=True, failed_stores=['mem0']))

        reply = await _search(_served(store, service))

        assert reply['degraded'] is True
        assert reply['task_facts']['tasks'] == []

    @pytest.mark.asyncio
    async def test_a_validation_error_carries_no_task_facts(self, store: TaskFactsStore):
        reply = await _search(_served(store, _search_service(SearchResults([]))), limit=0)

        assert reply['error_type'] == 'ValidationError'
        assert 'task_facts' not in reply


@pytest.fixture
def graph_service(mock_config, build_memory_service) -> MemoryService:
    service = build_memory_service(mock_config, graphiti=MagicMock())
    service.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])
    return service


async def _get_entity(server: FastMCP, name: str) -> dict[str, Any]:
    return await server._tool_manager.call_tool('get_entity', {'name': name, 'project_id': PROJECT})


async def _get_entity_by_uuid(server: FastMCP, entity_uuid: str) -> dict[str, Any]:
    return await server._tool_manager.call_tool(
        'get_entity_by_uuid', {'entity_uuid': entity_uuid, 'project_id': PROJECT},
    )


class TestGetEntity:
    @pytest.mark.asyncio
    async def test_the_node_is_structural_and_an_edge_mention_is_mentioned(
        self, store: TaskFactsStore, graph_service: MemoryService,
    ):
        node_task = await store.add('Wire the reply')
        edge_task = await store.add('Land the store read')
        store.merge(edge_task, 'feedc0de')
        node = {'uuid': 'n1', 'name': f'Task {node_task}', 'summary': 's', 'labels': []}
        edge = {
            'uuid': 'e1', 'fact': f'Task {node_task} waits for task {edge_task}',
            'valid_at': None, 'invalid_at': None,
        }
        graph_service.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[node])
        graph_service.graphiti.get_valid_edges_for_node = AsyncMock(return_value=[edge])

        reply = await _get_entity(_served(store, graph_service), f'Task {node_task}')

        first, second = reply['task_facts']['tasks']
        assert (first['ref'], first['binding'], first['status']) == (
            f'{PROJECT}:{node_task}', 'structural', 'pending',
        )
        assert 'n1' in first['result_ids']
        assert (second['ref'], second['binding'], second['result_ids'], second['status']) == (
            f'{PROJECT}:{edge_task}', 'mentioned', ['e1'], 'done',
        )
        assert reply['nodes'] == [node]
        assert [(e['uuid'], e['fact']) for e in reply['edges']] == [('e1', edge['fact'])]

    @pytest.mark.asyncio
    async def test_a_degraded_lookup_still_carries_task_facts(self, store: TaskFactsStore, graph_service: MemoryService):
        graph_service.graphiti.search_nodes = AsyncMock(return_value=[])
        graph_service.graphiti.search = AsyncMock(side_effect=_make_rate_limit_error())

        reply = await _get_entity(_served(store, graph_service), 'X')

        assert reply['degraded'] is True
        assert reply['task_facts']['tasks'] == []

    @pytest.mark.asyncio
    async def test_no_task_store_is_unavailable(self, graph_service: MemoryService):
        node = {'uuid': 'n1', 'name': 'Task 12', 'summary': 's', 'labels': []}
        graph_service.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[node])
        graph_service.graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])

        reply = await _get_entity(create_mcp_server(graph_service), 'Task 12')

        assert reply['task_facts'] == NO_STORE

    @pytest.mark.asyncio
    async def test_a_node_the_join_cannot_read_keeps_the_reply_and_reports_the_join_failed(
        self, store: TaskFactsStore, graph_service: MemoryService,
    ):
        node = {'uuid': 'n1', 'name': 'Task 12', 'summary': NOT_TEXT, 'labels': []}
        graph_service.graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[node])
        graph_service.graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])

        reply = await _get_entity(_served(store, graph_service), 'Task 12')

        assert reply['nodes'] == [node]
        _assert_join_failed(reply['task_facts'])


class TestGetEntityByUuid:
    @pytest.mark.asyncio
    async def test_the_node_is_structural_with_its_live_status(self, store: TaskFactsStore):
        task_id = await store.add('Wire the reply')
        store.merge(task_id, 'abc123def')
        node = {'uuid': 'n1', 'name': f'Task {task_id}', 'summary': 's'}
        service = MagicMock()
        service.get_entity_by_uuid = AsyncMock(return_value=dict(node))

        reply = await _get_entity_by_uuid(_served(store, service), 'n1')

        assert reply['task_facts']['tasks'] == [{
            'ref': f'{PROJECT}:{task_id}', 'binding': 'structural', 'result_ids': ['n1'],
            'lookup': 'found', 'status': 'done', 'title': 'Wire the reply',
            'waits_on': [], 'finished': {'how': 'merged', 'commit': 'abc123def'},
        }]
        assert {key: reply[key] for key in node} == node

    @pytest.mark.asyncio
    async def test_a_missing_node_carries_no_task_facts(self, store: TaskFactsStore):
        service = MagicMock()
        service.get_entity_by_uuid = AsyncMock(side_effect=NodeNotFoundError('Entity node not found: n1'))

        reply = await _get_entity_by_uuid(_served(store, service), 'n1')

        assert reply['error_type'] == 'NodeNotFoundError'
        assert 'task_facts' not in reply

    @pytest.mark.asyncio
    async def test_a_node_the_join_cannot_read_keeps_the_reply_and_reports_the_join_failed(
        self, store: TaskFactsStore,
    ):
        node = {'uuid': 'n1', 'name': 'Task 12', 'summary': NOT_TEXT}
        service = MagicMock()
        service.get_entity_by_uuid = AsyncMock(return_value=dict(node))

        reply = await _get_entity_by_uuid(_served(store, service), 'n1')

        assert {key: reply[key] for key in node} == node
        _assert_join_failed(reply['task_facts'])


def _episode(content: object) -> SimpleNamespace:
    return SimpleNamespace(
        uuid='ep1', name='episode', content=content,
        created_at=datetime(2026, 11, 1, tzinfo=UTC), source='text', group_id=PROJECT,
    )


async def _get_episodes(server: FastMCP) -> dict[str, Any]:
    return await server._tool_manager.call_tool('get_episodes', {'project_id': PROJECT})


class TestGetEpisodes:
    @pytest.mark.asyncio
    async def test_a_task_an_episode_mentions_carries_its_live_status(
        self, store: TaskFactsStore, graph_service: MemoryService,
    ):
        task_id = await store.add('Land the store read')
        store.merge(task_id, 'abc123def')
        text = f'Merged after task {task_id} landed'
        graph_service.graphiti.retrieve_episodes = AsyncMock(return_value=[_episode(text)])

        reply = await _get_episodes(_served(store, graph_service))

        [entry] = reply['task_facts']['tasks']
        assert (entry['ref'], entry['binding'], entry['result_ids'], entry['status']) == (
            f'{PROJECT}:{task_id}', 'mentioned', ['ep1'], 'done',
        )
        [episode] = reply['episodes']
        assert (episode['uuid'], episode['content']) == ('ep1', text)

    @pytest.mark.asyncio
    async def test_no_task_store_is_unavailable(self, graph_service: MemoryService):
        graph_service.graphiti.retrieve_episodes = AsyncMock(return_value=[_episode('Task 12 merged')])

        reply = await _get_episodes(create_mcp_server(graph_service))

        assert reply['task_facts'] == NO_STORE

    @pytest.mark.asyncio
    async def test_an_episode_without_content_does_not_break_the_reply(
        self, store: TaskFactsStore, graph_service: MemoryService,
    ):
        graph_service.graphiti.retrieve_episodes = AsyncMock(return_value=[_episode(None)])

        reply = await _get_episodes(_served(store, graph_service))

        assert reply['task_facts']['tasks'] == []
        assert reply['episodes'][0]['content'] is None

    @pytest.mark.asyncio
    async def test_an_episode_the_join_cannot_read_keeps_the_reply_and_reports_the_join_failed(
        self, store: TaskFactsStore, graph_service: MemoryService,
    ):
        graph_service.graphiti.retrieve_episodes = AsyncMock(return_value=[_episode(NOT_TEXT)])

        reply = await _get_episodes(_served(store, graph_service))

        assert reply['episodes'][0]['content'] == NOT_TEXT
        _assert_join_failed(reply['task_facts'])
