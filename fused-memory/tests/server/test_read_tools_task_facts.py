"""The ``task_facts`` field on the read tools' replies (plans/live-task-facts-at-recall-prd.md C3)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from _out_of_band_task_writes import write_task_out_of_band
from mcp.server.fastmcp import FastMCP

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import TaskmasterConfig
from fused_memory.models.enums import SourceStore
from fused_memory.models.memory import MemoryResult
from fused_memory.server.tools import create_mcp_server
from fused_memory.services.memory_service import SearchResults

PROJECT = 'dark_factory'
NO_STORE = {'unavailable': 'no task store configured'}


@dataclass
class Store:
    backend: SqliteTaskBackend
    root: str

    @property
    def known_projects(self) -> dict[str, str]:
        return {PROJECT: self.root}

    def interceptor(self) -> AsyncMock:
        interceptor = AsyncMock()
        interceptor.get_task_facts = self.backend.get_task_facts
        return interceptor

    def server(self, service: Any) -> FastMCP:
        return create_mcp_server(
            service, task_interceptor=self.interceptor(), known_projects=self.known_projects,
        )

    async def add(self, title: str) -> str:
        return (await self.backend.add_task(project_root=self.root, title=title))['id']

    def merge(self, task_id: str, commit: str) -> None:
        write_task_out_of_band(
            self.root, task_id, status='done',
            metadata=json.dumps({'done_provenance': {'kind': 'merged', 'commit': commit}}),
        )


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> AsyncIterator[Store]:
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=str(tmp_path)))
    await backend.start()
    try:
        yield Store(backend, str(tmp_path / 'proj'))
    finally:
        await backend.close()


def _search_service(results: SearchResults) -> AsyncMock:
    service = AsyncMock()
    service.search = AsyncMock(return_value=results)
    service.count_memories_by_metadata = AsyncMock(return_value=0)
    service.get_memories_by_metadata = AsyncMock(return_value=[])
    return service


async def _search(server: FastMCP, **args: Any) -> dict[str, Any]:
    return await server._tool_manager.call_tool('search', {'query': 'q', 'project_id': PROJECT, **args})


def _without_read_at(field: dict[str, Any]) -> dict[str, Any]:
    assert isinstance(field.get('read_at'), str), field
    return {key: value for key, value in field.items() if key != 'read_at'}


class TestSearch:
    @pytest.mark.asyncio
    async def test_b1_a_mentioned_task_carries_its_live_status_and_the_result_is_untouched(self, store: Store):
        task_id = await store.add('Ship the fix')
        store.merge(task_id, 'abc123def')
        text = f'Task {task_id} remains pending'
        service = _search_service(SearchResults([
            MemoryResult(id='m1', content=text, source_store=SourceStore.mem0, metadata={'x_marker': 'v'}),
        ]))

        reply = await _search(store.server(service))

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
    async def test_no_results_give_an_empty_task_list(self, store: Store):
        reply = await _search(store.server(_search_service(SearchResults([]))))

        assert _without_read_at(reply['task_facts']) == {
            'tasks': [], 'ambiguous': [], 'omitted_tasks': 0, 'results_not_scanned': 0,
        }

    @pytest.mark.asyncio
    async def test_a_degraded_search_still_carries_task_facts(self, store: Store):
        service = _search_service(SearchResults([], degraded=True, failed_stores=['mem0']))

        reply = await _search(store.server(service))

        assert reply['degraded'] is True
        assert reply['task_facts']['tasks'] == []

    @pytest.mark.asyncio
    async def test_a_validation_error_carries_no_task_facts(self, store: Store):
        reply = await _search(store.server(_search_service(SearchResults([]))), limit=0)

        assert reply['error_type'] == 'ValidationError'
        assert 'task_facts' not in reply
