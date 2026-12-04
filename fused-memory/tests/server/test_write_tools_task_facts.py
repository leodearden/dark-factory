"""The ``task_facts`` field on the write tools' replies (plans/live-task-facts-at-recall-prd.md C3, write half)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from _task_facts_store import TaskFactsStore
from mcp.server.fastmcp import FastMCP

from fused_memory.config.schema import Mem0UpdateConfig
from fused_memory.models.memory import AddEpisodeResponse, EpisodeStatus
from fused_memory.server.tools import create_mcp_server
from server.task_facts_harness import NO_STORE, served, task_facts_store_fixture
from server.write_triage_harness import configure_pass_through_add_memory, configure_triage_config

PROJECT = 'dark_factory'
AGENT = 'claude-interactive'
MEMORY_IDS = ['mem-1']

store = task_facts_store_fixture(PROJECT)


def _failing(interceptor: AsyncMock) -> None:
    interceptor.get_task_facts.side_effect = RuntimeError('store is down')


def _assert_could_not_check(field: dict[str, Any], task_id: str) -> None:
    [entry] = field['tasks']
    assert (entry['ref'], entry['lookup']) == (f'{PROJECT}:{task_id}', 'could_not_check'), entry
    assert 'RuntimeError' in entry['reason'], entry


class TestAddMemory:
    @staticmethod
    def _service() -> AsyncMock:
        service = AsyncMock()
        configure_pass_through_add_memory(service, dump={'memory_ids': MEMORY_IDS, 'message': 'stored'})
        configure_triage_config(service, enabled=False, near_dup_guard_enabled=False)
        return service

    @staticmethod
    async def _call(server: FastMCP, content: str, **args: Any) -> dict[str, Any]:
        return await server._tool_manager.call_tool('add_memory', {
            'content': content, 'category': 'observations_and_summaries',
            'project_id': PROJECT, 'agent_id': AGENT, **args,
        })

    @pytest.mark.asyncio
    async def test_b12_a_stale_status_word_is_stored_and_the_reply_carries_the_live_status(
        self, store: TaskFactsStore,
    ):
        task_id = await store.add('Ship the fix')
        store.merge(task_id, 'abc123def')
        content = f'Task {task_id} is still pending'
        service = self._service()
        server, _ = served(store, service)

        reply = await self._call(server, content)

        service.add_memory.assert_awaited_once()
        assert service.add_memory.await_args.kwargs['content'] == content
        assert reply['task_facts']['tasks'] == [{
            'ref': f'{PROJECT}:{task_id}', 'binding': 'mentioned', 'result_ids': reply['memory_ids'],
            'lookup': 'found', 'status': 'done', 'title': 'Ship the fix',
            'waits_on': [], 'finished': {'how': 'merged', 'commit': 'abc123def'},
        }]

    @pytest.mark.asyncio
    async def test_a_declared_task_is_structural(self, store: TaskFactsStore):
        task_id = await store.add('Wire the reply')
        server, _ = served(store, self._service())

        reply = await self._call(
            server, f'Task {task_id} needs a second reviewer', entities=[{'kind': 'task', 'id': int(task_id)}],
        )

        [entry] = reply['task_facts']['tasks']
        assert (entry['ref'], entry['binding']) == (f'{PROJECT}:{task_id}', 'structural')

    @pytest.mark.asyncio
    async def test_text_naming_no_task_gets_no_field(self, store: TaskFactsStore):
        server, _ = served(store, self._service())

        reply = await self._call(server, 'Leo prefers small commits')

        assert 'task_facts' not in reply

    @pytest.mark.asyncio
    async def test_no_task_store_is_unavailable(self):
        server = create_mcp_server(self._service())

        reply = await self._call(server, 'Task 12 is still pending')

        assert reply['task_facts'] == NO_STORE

    @pytest.mark.asyncio
    async def test_a_rejected_write_gets_no_field_and_reads_no_task(self, store: TaskFactsStore):
        service = self._service()
        server, interceptor = served(store, service)

        reply = await self._call(server, 'Task 12 is still pending', category='not_a_category')

        assert reply.get('error_type') == 'ValidationError', reply
        assert 'task_facts' not in reply
        service.add_memory.assert_not_awaited()
        interceptor.get_task_facts.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_failed_task_store_read_still_returns_the_stored_write(self, store: TaskFactsStore):
        service = self._service()
        server, interceptor = served(store, service)
        _failing(interceptor)

        reply = await self._call(server, 'Task 12 is still pending')

        service.add_memory.assert_awaited_once()
        assert reply['memory_ids'] == MEMORY_IDS
        _assert_could_not_check(reply['task_facts'], '12')


class TestAddEpisode:
    @staticmethod
    def _service() -> AsyncMock:
        service = AsyncMock()
        service.add_episode = AsyncMock(
            return_value=AddEpisodeResponse(episode_id='corr_test', status=EpisodeStatus.queued),
        )
        return service

    @staticmethod
    async def _call(server: FastMCP, content: str, **args: Any) -> dict[str, Any]:
        return await server._tool_manager.call_tool('add_episode', {
            'content': content, 'project_id': PROJECT, 'agent_id': AGENT, **args,
        })

    @pytest.mark.asyncio
    async def test_a_stale_status_word_is_ingested_and_the_reply_carries_the_live_status(
        self, store: TaskFactsStore,
    ):
        task_id = await store.add('Ship the fix')
        store.merge(task_id, 'abc123def')
        content = f'Task {task_id} is still pending'
        service = self._service()
        server, _ = served(store, service)

        reply = await self._call(server, content)

        service.add_episode.assert_awaited_once()
        assert service.add_episode.await_args.kwargs['content'] == content
        [entry] = reply['task_facts']['tasks']
        assert {key: entry[key] for key in ('ref', 'binding', 'result_ids', 'status')} == {
            'ref': f'{PROJECT}:{task_id}', 'binding': 'mentioned', 'result_ids': ['corr_test'], 'status': 'done',
        }

    @pytest.mark.asyncio
    async def test_a_declared_task_is_structural(self, store: TaskFactsStore):
        task_id = await store.add('Wire the reply')
        server, _ = served(store, self._service())

        reply = await self._call(
            server, f'Task {task_id} needs a second reviewer', entities=[{'kind': 'task', 'id': int(task_id)}],
        )

        [entry] = reply['task_facts']['tasks']
        assert (entry['ref'], entry['binding']) == (f'{PROJECT}:{task_id}', 'structural')

    @pytest.mark.asyncio
    async def test_text_naming_no_task_gets_no_field(self, store: TaskFactsStore):
        server, _ = served(store, self._service())

        reply = await self._call(server, 'Leo prefers small commits')

        assert 'task_facts' not in reply

    @pytest.mark.asyncio
    async def test_no_task_store_is_unavailable(self):
        server = create_mcp_server(self._service())

        reply = await self._call(server, 'Task 12 is still pending')

        assert reply['task_facts'] == NO_STORE

    @pytest.mark.asyncio
    async def test_a_rejected_episode_gets_no_field_and_reads_no_task(self, store: TaskFactsStore):
        service = self._service()
        server, interceptor = served(store, service)

        reply = await self._call(server, 'Task 12 is still pending', temporal_context='someday')

        assert reply.get('error_type') == 'ValidationError', reply
        assert 'task_facts' not in reply
        service.add_episode.assert_not_awaited()
        interceptor.get_task_facts.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_failed_task_store_read_still_returns_the_queued_episode(self, store: TaskFactsStore):
        service = self._service()
        server, interceptor = served(store, service)
        _failing(interceptor)

        reply = await self._call(server, 'Task 12 is still pending')

        service.add_episode.assert_awaited_once()
        assert reply['episode_id'] == 'corr_test'
        _assert_could_not_check(reply['task_facts'], '12')


class TestUpdateMemory:
    MEMORY_ID = '77a3f6bc-0000-0000-0000-000000000000'
    # On the default content-amend allowlist, as in tests/test_update_memory_tool.py.
    AMENDER = 'recon-stage-memory_consolidator'

    AMENDED = {
        'status': 'updated', 'store': 'mem0', 'id': MEMORY_ID, 'content_amended': True, 'metadata_patched': False,
    }

    @classmethod
    def _service(cls, reply: dict[str, Any] | None = None) -> AsyncMock:
        service = AsyncMock()
        service.config.mem0_update = Mem0UpdateConfig()
        service.update_memory = AsyncMock(return_value=dict(reply or cls.AMENDED))
        return service

    @classmethod
    async def _call(cls, server: FastMCP, **args: Any) -> dict[str, Any]:
        return await server._tool_manager.call_tool('update_memory', {
            'memory_id': cls.MEMORY_ID, 'store': 'mem0', 'project_id': PROJECT, 'agent_id': cls.AMENDER,
            **args,
        })

    @pytest.mark.asyncio
    async def test_a_content_amend_naming_a_task_carries_its_live_status(self, store: TaskFactsStore):
        task_id = await store.add('Ship the fix')
        store.merge(task_id, 'abc123def')
        service = self._service()
        server, _ = served(store, service)

        reply = await self._call(server, content=f'Task {task_id} is still pending', reason='correction')

        assert {key: value for key, value in reply.items() if key != 'task_facts'} == self.AMENDED
        [entry] = reply['task_facts']['tasks']
        assert {key: entry[key] for key in ('ref', 'binding', 'result_ids', 'status')} == {
            'ref': f'{PROJECT}:{task_id}', 'binding': 'mentioned', 'result_ids': [self.MEMORY_ID], 'status': 'done',
        }

    @pytest.mark.asyncio
    async def test_text_naming_no_task_gets_no_field(self, store: TaskFactsStore):
        server, _ = served(store, self._service())

        reply = await self._call(server, content='Leo prefers small commits', reason='correction')

        assert reply == self.AMENDED

    @pytest.mark.asyncio
    async def test_no_task_store_is_unavailable(self):
        server = create_mcp_server(self._service())

        reply = await self._call(server, content='Task 12 is still pending', reason='correction')

        assert reply == {**self.AMENDED, 'task_facts': NO_STORE}

    @pytest.mark.asyncio
    async def test_a_failed_task_store_read_still_returns_the_amend(self, store: TaskFactsStore):
        service = self._service()
        server, interceptor = served(store, service)
        _failing(interceptor)

        reply = await self._call(server, content='Task 12 is still pending', reason='correction')

        service.update_memory.assert_awaited_once()
        assert {key: value for key, value in reply.items() if key != 'task_facts'} == self.AMENDED
        _assert_could_not_check(reply['task_facts'], '12')

    @pytest.mark.asyncio
    async def test_a_metadata_only_patch_gets_no_field(self, store: TaskFactsStore):
        service = self._service({
            'status': 'updated', 'store': 'mem0', 'id': self.MEMORY_ID,
            'content_amended': False, 'metadata_patched': True,
        })
        server, interceptor = served(store, service)

        reply = await self._call(server, metadata_patch={'topic': 'some-topic'})

        service.update_memory.assert_awaited_once()
        assert 'task_facts' not in reply
        interceptor.get_task_facts.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_error_envelope_gets_no_field(self, store: TaskFactsStore):
        task_id = await store.add('Ship the fix')
        service = self._service({'error': 'no such memory', 'error_type': 'MemoryNotFound'})
        server, interceptor = served(store, service)

        reply = await self._call(server, content=f'Task {task_id} is still pending', reason='correction')

        service.update_memory.assert_awaited_once()
        assert reply == {'error': 'no such memory', 'error_type': 'MemoryNotFound'}
        interceptor.get_task_facts.assert_not_awaited()
