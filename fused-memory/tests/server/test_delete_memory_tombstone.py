"""The MCP ``delete_memory`` tool tombstones every Mem0 record it destroys (task 4861).

Before this task, a delete issued through the MCP tool, which is the path every
LLM-issued delete takes, left no tombstone, so ``get_memory_by_id`` on the dead
id answered a bare ``{'found': False}``: the recon-gate-165 audit dead-end. These
tests drive the public tool against a stateful service fake and read tombstones
back from a REAL ``ReconLedgerStore``. The fake holds no citation gate (no
taskmaster is configured), which is the uncited case the gate never checks.
"""

from __future__ import annotations

import json
import logging
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from fused_memory.memory_metadata import ParentHasChildrenError
from fused_memory.reconciliation.recon_ledger import ReconLedgerStore
from fused_memory.server.delete_tombstone import MCP_DELETE_MEMORY_DELETER
from fused_memory.server.tools import create_mcp_server
from fused_memory.services.memory_service import DescendantScan, memory_not_found

PROJECT = 'dark_factory'
AGENT = 'recon-stage-task_knowledge_sync'
RUN = 'run-4861-deleter'
TARGET = '00000000-0000-4000-8000-0000000048a1'
CHILD_1 = '00000000-0000-4000-8000-0000000048c1'
CHILD_2 = '00000000-0000-4000-8000-0000000048c2'
SURVIVOR = '00000000-0000-4000-8000-0000000048f1'
ABSENT = '00000000-0000-4000-8000-0000000048e1'
TARGET_PAYLOAD = {
    'data': 'the doomed record',
    'kind': 'stage1_flag_marker',
    'source': 'recon-stage-memory_consolidator',
    'run_id': 'run-that-wrote-it',
    'created_at': '2026-11-01T00:00:00+00:00',
}


def _record(memory_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {'id': memory_id, 'content': payload.get('data', ''), 'metadata': payload}


class _Corpus:
    """The fake's state: live records, parent -> children links, call order."""

    def __init__(
        self,
        records: dict[str, dict[str, Any]],
        children: dict[str, list[str]] | None = None,
    ) -> None:
        self.records = records
        self.children = children or {}
        self.calls: list[tuple[str, str]] = []


def _make_service(corpus: _Corpus, ledger: Any) -> AsyncMock:
    async def get_memory_by_id(project_id: str, memory_id: str) -> dict | None:
        corpus.calls.append(('get_memory_by_id', memory_id))
        return corpus.records.get(memory_id)

    async def memory_exists(memory_id: str, *, store: Any, project_id: str) -> bool:
        corpus.calls.append(('memory_exists', memory_id))
        return memory_id in corpus.records

    async def delete_memory(
        *, memory_id: str, store: str, project_id: str, cascade: bool = False, **_: Any
    ) -> dict[str, Any]:
        corpus.calls.append(('delete_memory', memory_id))
        if store == 'graphiti':
            return {'status': 'deleted', 'store': 'graphiti', 'id': memory_id}
        if memory_id not in corpus.records:
            return memory_not_found(store, memory_id, project_id, nothing_was='deleted')
        result: dict[str, Any] = {'status': 'deleted', 'store': 'mem0', 'id': memory_id}
        if cascade:
            destroyed = corpus.children.get(memory_id, [])
            for child_id in destroyed:
                corpus.records.pop(child_id, None)
            if destroyed:
                result['cascaded_child_ids'] = list(destroyed)
        corpus.records.pop(memory_id)
        return result

    svc = AsyncMock()
    svc.get_memory_by_id = AsyncMock(side_effect=get_memory_by_id)
    svc.memory_exists = AsyncMock(side_effect=memory_exists)
    svc.delete_memory = AsyncMock(side_effect=delete_memory)
    svc.refuse_if_children = AsyncMock(return_value=None)
    svc.list_descendant_ids = AsyncMock(return_value=DescendantScan(ids=[], truncated=False))
    svc.recon_ledger = ledger
    return svc


def _corpus(**extra: dict[str, Any]) -> _Corpus:
    records = {
        TARGET: _record(TARGET, TARGET_PAYLOAD),
        CHILD_1: _record(CHILD_1, {'data': 'child one', 'parent_id': TARGET}),
        CHILD_2: _record(CHILD_2, {'data': 'child two', 'parent_id': TARGET}),
        SURVIVOR: _record(SURVIVOR, {'data': 'the canonical'}),
        **extra,
    }
    return _Corpus(records, children={TARGET: [CHILD_1, CHILD_2]})


async def _call_delete(svc: AsyncMock, **overrides: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        'memory_id': TARGET,
        'store': 'mem0',
        'project_id': PROJECT,
        'agent_id': AGENT,
        'metadata': {'_causation_id': RUN},
        **overrides,
    }
    result = await create_mcp_server(svc)._tool_manager.call_tool('delete_memory', args)
    if isinstance(result, list):
        return json.loads(result[0].text)
    return result


async def _tombstone(ledger: ReconLedgerStore, memory_id: str) -> dict[str, Any] | None:
    row = await ledger.get_mem0_tombstone(PROJECT, memory_id)
    return None if row is None else json.loads(row.payload_json)


async def _written_tombstone(ledger: ReconLedgerStore, memory_id: str) -> dict[str, Any]:
    payload = await _tombstone(ledger, memory_id)
    assert payload is not None, f'no tombstone was written for {memory_id}'
    return payload


def _tombstone_keys(envelope: dict[str, Any]) -> set[str]:
    return {key for key in envelope if key.startswith('tombstone')}


@pytest_asyncio.fixture
async def ledger(tmp_path):
    store = ReconLedgerStore(tmp_path / 'reconciliation.db')
    await store.initialize()
    yield store
    await store.close()


def test_the_deleter_tag_is_the_mcp_path():
    assert MCP_DELETE_MEMORY_DELETER == 'mcp_delete_memory'


class TestAConfirmedDeleteLeavesATombstone:
    @pytest.mark.asyncio
    async def test_a_plain_delete_tombstones_its_target(self, ledger):
        corpus = _corpus()
        svc = _make_service(corpus, ledger)

        envelope = await _call_delete(svc)

        payload = await _tombstone(ledger, TARGET)
        assert payload is not None
        assert payload['deleter'] == MCP_DELETE_MEMORY_DELETER
        assert payload['deleting_run_id'] == RUN
        assert payload['deleting_agent_id'] == AGENT
        assert payload['kind'] == 'stage1_flag_marker'
        assert payload['source'] == 'recon-stage-memory_consolidator'
        assert payload['run_id'] == 'run-that-wrote-it'
        assert payload['created_at'] == '2026-11-01T00:00:00+00:00'
        assert payload['absorbed_by'] is None
        assert envelope['status'] == 'deleted'
        assert envelope['tombstones_written'] == 1
        assert envelope['tombstones_expected'] == 1

    @pytest.mark.asyncio
    async def test_the_victim_is_read_while_it_still_exists(self, ledger):
        corpus = _corpus()
        svc = _make_service(corpus, ledger)

        await _call_delete(svc)

        assert corpus.calls.index(('get_memory_by_id', TARGET)) < corpus.calls.index(
            ('delete_memory', TARGET)
        )

    @pytest.mark.asyncio
    async def test_a_cascade_tombstones_every_record_it_destroys(self, ledger):
        corpus = _corpus()
        svc = _make_service(corpus, ledger)

        envelope = await _call_delete(svc, cascade=True)

        target = await _written_tombstone(ledger, TARGET)
        children = [await _written_tombstone(ledger, child) for child in (CHILD_1, CHILD_2)]
        assert target['kind'] == 'stage1_flag_marker'
        for child in children:
            assert child['kind'] is None
            assert child['created_at'] is None
        for payload in (target, *children):
            assert payload['deleter'] == MCP_DELETE_MEMORY_DELETER
            assert payload['deleting_run_id'] == RUN
            assert payload['deleting_agent_id'] == AGENT
        assert envelope['tombstones_written'] == 3
        assert envelope['tombstones_expected'] == 3


class TestNothingDestroyedMeansNothingTombstoned:
    @pytest.mark.asyncio
    async def test_a_missing_target(self, ledger):
        svc = _make_service(_corpus(), ledger)

        envelope = await _call_delete(svc, memory_id=ABSENT)

        assert envelope['error_type'] == 'MemoryNotFound'
        assert _tombstone_keys(envelope) == set()
        assert await _tombstone(ledger, ABSENT) is None

    @pytest.mark.asyncio
    async def test_a_refusal_for_children(self, ledger):
        svc = _make_service(_corpus(), ledger)
        svc.delete_memory = AsyncMock(
            side_effect=ParentHasChildrenError(parent_id=TARGET, child_ids=[CHILD_1, CHILD_2])
        )

        envelope = await _call_delete(svc)

        assert envelope['error_type'] == 'ParentHasChildrenError'
        assert _tombstone_keys(envelope) == set()
        assert await _tombstone(ledger, TARGET) is None

    @pytest.mark.asyncio
    async def test_a_graphiti_delete(self, ledger):
        svc = _make_service(_corpus(), ledger)

        envelope = await _call_delete(svc, store='graphiti')

        assert envelope['status'] == 'deleted'
        assert _tombstone_keys(envelope) == set()
        assert await _tombstone(ledger, TARGET) is None
        svc.get_memory_by_id.assert_not_awaited()


class TestTheTombstoneNeverVetoesTheDelete:
    @pytest.mark.asyncio
    async def test_no_ledger_wired(self):
        svc = _make_service(_corpus(), None)

        envelope = await _call_delete(svc)

        assert envelope['status'] == 'deleted'
        assert envelope['tombstones_written'] == 0
        assert envelope['tombstones_expected'] == 1

    @pytest.mark.asyncio
    async def test_a_raising_batch_write(self, caplog):
        failing_ledger = AsyncMock()
        failing_ledger.upsert_many = AsyncMock(side_effect=RuntimeError('disk I/O error'))
        svc = _make_service(_corpus(), failing_ledger)

        with caplog.at_level(logging.WARNING):
            envelope = await _call_delete(svc)

        assert envelope['status'] == 'deleted'
        assert envelope['tombstones_written'] == 0
        assert envelope['tombstones_expected'] == 1
        assert [
            r.getMessage() for r in caplog.records
            if r.name == 'fused_memory.server.delete_tombstone'
            and r.levelno == logging.WARNING
            and '0 of 1' in r.getMessage()
        ]

    @pytest.mark.asyncio
    async def test_a_failed_pre_read_leaves_an_id_only_tombstone(self, ledger):
        corpus = _corpus()
        svc = _make_service(corpus, ledger)
        svc.get_memory_by_id = AsyncMock(side_effect=TimeoutError('qdrant read timed out'))

        envelope = await _call_delete(svc)

        assert envelope['status'] == 'deleted'
        assert TARGET not in corpus.records
        payload = await _tombstone(ledger, TARGET)
        assert payload is not None
        assert payload['kind'] is None
        assert payload['created_at'] is None
        assert payload['deleter'] == MCP_DELETE_MEMORY_DELETER


class TestTheSurvivorPointerIsStampedOnlyWhenVerified:
    """`absorbed_by` names the replacement only once it resolves AFTER the delete.

    The citation gate reads `replacement_memory_id` only when live task citers
    exist. With none, as in this harness, a hallucinated id passes unread, and
    copying it would mint a 30-day audit row naming a survivor that does not
    exist.
    """

    @pytest.mark.asyncio
    async def test_a_surviving_replacement_is_the_absorber(self, ledger):
        svc = _make_service(_corpus(), ledger)

        envelope = await _call_delete(svc, replacement_memory_id=SURVIVOR)

        payload = await _tombstone(ledger, TARGET)
        assert payload is not None
        assert payload['absorbed_by'] == SURVIVOR
        assert 'tombstone_replacement_unverified' not in envelope

    @pytest.mark.asyncio
    async def test_a_cascade_stamps_the_absorber_on_every_row(self, ledger):
        svc = _make_service(_corpus(), ledger)

        envelope = await _call_delete(svc, cascade=True, replacement_memory_id=SURVIVOR)

        for memory_id in (TARGET, CHILD_1, CHILD_2):
            payload = await _tombstone(ledger, memory_id)
            assert payload is not None
            assert payload['absorbed_by'] == SURVIVOR
        assert 'tombstone_replacement_unverified' not in envelope

    @pytest.mark.asyncio
    async def test_a_replacement_absent_from_the_store_is_not_stamped(self, ledger):
        svc = _make_service(_corpus(), ledger)

        envelope = await _call_delete(svc, replacement_memory_id=ABSENT)

        payload = await _tombstone(ledger, TARGET)
        assert payload is not None
        assert payload['absorbed_by'] is None
        assert envelope['status'] == 'deleted'
        assert envelope['tombstone_replacement_unverified'] == ABSENT

    @pytest.mark.asyncio
    @pytest.mark.parametrize('replacement', [TARGET, CHILD_1])
    async def test_a_replacement_this_call_destroyed_is_not_stamped(
        self, ledger, replacement
    ):
        svc = _make_service(_corpus(), ledger)

        envelope = await _call_delete(svc, cascade=True, replacement_memory_id=replacement)

        for memory_id in (TARGET, CHILD_1, CHILD_2):
            payload = await _tombstone(ledger, memory_id)
            assert payload is not None
            assert payload['absorbed_by'] is None
        assert envelope['tombstone_replacement_unverified'] == replacement

    @pytest.mark.asyncio
    async def test_a_raising_existence_probe_is_not_stamped(self, ledger):
        corpus = _corpus()
        svc = _make_service(corpus, ledger)
        svc.memory_exists = AsyncMock(side_effect=TimeoutError('qdrant read timed out'))

        envelope = await _call_delete(svc, replacement_memory_id=SURVIVOR)

        payload = await _tombstone(ledger, TARGET)
        assert payload is not None
        assert payload['absorbed_by'] is None
        assert envelope['status'] == 'deleted'
        assert envelope['tombstones_written'] == 1
        assert envelope['tombstone_replacement_unverified'] == SURVIVOR
        assert TARGET not in corpus.records

    @pytest.mark.asyncio
    async def test_a_non_uuid_replacement_is_never_probed(self, ledger):
        corpus = _corpus()
        svc = _make_service(corpus, ledger)
        instruction = 'search(query="the canonical entry")'

        envelope = await _call_delete(svc, replacement_memory_id=instruction)

        payload = await _tombstone(ledger, TARGET)
        assert payload is not None
        assert payload['absorbed_by'] is None
        assert envelope['tombstone_replacement_unverified'] == instruction
        assert ('memory_exists', instruction) not in corpus.calls
