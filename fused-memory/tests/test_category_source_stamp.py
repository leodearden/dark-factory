"""Every stored memory records whether its category was the caller's or the classifier's."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from _queued_write_fixtures import mem0_fact

from fused_memory.memory_metadata import classify_unknown_keys
from fused_memory.models.enums import MemoryCategory
from fused_memory.models.memory import ClassificationResult
from fused_memory.services.write_journal import WriteJournal


class _RecordingMem0:
    """The ``Mem0Backend`` write seam: keeps the metadata each write method received."""

    def __init__(self) -> None:
        self.received: list[tuple[str, dict[str, Any]]] = []

    def _record(self, method: str, metadata: dict[str, Any]) -> dict[str, Any]:
        self.received.append((method, dict(metadata)))
        return {'results': [{'id': f'mem0-{len(self.received)}', 'event': 'ADD'}]}

    async def add(self, *, content: str, scope: Any, metadata: dict[str, Any]) -> dict[str, Any]:
        return self._record('add', metadata)

    async def add_system_record(
        self, *, content: str, scope: Any, metadata: dict[str, Any],
    ) -> dict[str, Any]:
        return self._record('add_system_record', metadata)


@pytest_asyncio.fixture
async def write_journal(tmp_path):
    j = WriteJournal(tmp_path / 'wj_category_source')
    await j.initialize()
    yield j
    await j.close()


@pytest.fixture
def mem0() -> _RecordingMem0:
    return _RecordingMem0()


@pytest.fixture
def service(build_memory_service, mock_config, write_journal, mem0):
    svc = build_memory_service(
        mock_config, graphiti=MagicMock(), mem0=mem0, write_journal=write_journal,
    )
    svc.durable_queue = MagicMock()
    svc.durable_queue.enqueue = AsyncMock(return_value=1)
    return svc


def _only_metadata(mem0: _RecordingMem0, method: str) -> dict[str, Any]:
    [(received_method, metadata)] = mem0.received
    assert received_method == method
    return metadata


@pytest.mark.asyncio
async def test_an_explicit_category_is_stamped_explicit(service, mem0):
    await service.add_memory(
        content='Always pass timeout: 300000 when a commit stages Python.',
        category='procedural_knowledge',
        project_id='test',
    )

    assert _only_metadata(mem0, 'add')['category_source'] == 'explicit'


@pytest.mark.asyncio
async def test_a_classified_category_is_stamped_auto(service, mem0):
    service.classifier.classify = AsyncMock(return_value=ClassificationResult(
        primary=MemoryCategory.preferences_and_norms, confidence=0.95,
    ))

    await service.add_memory(content='Prefer ruff check over ruff format here.', project_id='test')

    metadata = _only_metadata(mem0, 'add')
    assert metadata['category'] == 'preferences_and_norms'
    assert metadata['category_source'] == 'auto'


@pytest.mark.asyncio
async def test_a_fact_extracted_from_an_episode_is_stamped_auto(service, mem0):
    service.classifier.classify = AsyncMock(return_value=ClassificationResult(
        primary=MemoryCategory.procedural_knowledge, confidence=0.9,
    ))

    await service._execute_durable_write(mem0_fact(fact_text='Run ruff check before committing.'))

    metadata = _only_metadata(mem0, 'add')
    assert metadata['source'] == 'episode_extraction'
    assert metadata['category_source'] == 'auto'


@pytest.mark.asyncio
async def test_a_caller_cannot_forge_the_stamp(service, mem0):
    await service.add_memory(
        content='Never run git stash in a dark-factory checkout.',
        category='procedural_knowledge',
        project_id='test',
        metadata={'category_source': 'auto'},
    )

    assert _only_metadata(mem0, 'add')['category_source'] == 'explicit'


@pytest.mark.asyncio
async def test_a_system_record_is_stamped_explicit(service, mem0):
    await service.add_system_record(
        'a deterministic cycle summary for the merge lane',
        project_id='test',
        agent_id='recon-stage-9',
        category='observations_and_summaries',
    )

    assert _only_metadata(mem0, 'add_system_record')['category_source'] == 'explicit'


@pytest.mark.asyncio
async def test_a_graphiti_only_write_journals_the_stamp(service, write_journal, mem0):
    await service.add_memory(
        content='The merge lane re-verifies a train at its rebased tip.',
        category='temporal_facts',
        project_id='test',
    )

    assert mem0.received == []
    queued = service.durable_queue.enqueue.call_args.args[0]
    row = await write_journal.get_write_op(queued.envelope.write_op_id)
    assert row is not None
    assert json.loads(row['params'])['category_source'] == 'explicit'


def test_the_census_knows_the_servers_own_key():
    assert classify_unknown_keys({'category_source': 'explicit'}) == []
