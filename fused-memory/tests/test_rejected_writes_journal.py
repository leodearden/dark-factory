"""The write journal records every soft-blocked add_memory write in ``rejected_writes``."""

import logging
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio

from fused_memory.services.rejected_writes import RejectingGate, SubmittedWrite
from fused_memory.services.write_journal import WriteJournal

_LONG_CONTENT = (
    'Before running the merge gate, rebuild the worktree venv — the editable '
    'install points at main otherwise.\n'
    'Second line: ünïcödé survives, and so do embedded newlines.\n'
    'Third line pads the content well past the 200-character write_ops truncation '
    'so a truncating encoder would be caught by the byte-identical assertion.'
)

_NEAR_DUPLICATE_BLOCK = {
    'error': 'near-duplicate of an existing procedural_knowledge memory',
    'error_type': 'ProceduralKnowledgeNearDuplicateWriteRejected',
    'existing_memory_id': 'm-1',
    'similarity': 0.97,
}


@pytest_asyncio.fixture
async def journal(tmp_path):
    j = WriteJournal(tmp_path / 'test_wj')
    await j.initialize()
    yield j
    await j.close()


def _submitted(**overrides) -> SubmittedWrite:
    fields = {
        'content': _LONG_CONTENT,
        'category': 'procedural_knowledge',
        'metadata': {'topic': 'merge-gate', 'nested': {'list': [1, 2, 3], 'flag': True}},
        'project_id': 'dark_factory',
        'agent_id': 'claude-task-4870',
        'session_id': 'session-1',
    }
    return SubmittedWrite(**{**fields, **overrides})


def _past() -> datetime:
    return datetime.now(UTC) - timedelta(days=1)


@pytest.mark.asyncio
async def test_a_rejected_write_round_trips_byte_identical(journal):
    assert len(_LONG_CONTENT) > 200
    submitted = _submitted()
    before = datetime.now(UTC) - timedelta(seconds=1)

    await journal.log_rejected_write(submitted.rejected(
        RejectingGate.NEAR_DUPLICATE,
        _NEAR_DUPLICATE_BLOCK,
        matched_memory_id='m-1',
        similarity=0.97,
    ))

    rows = await journal.get_rejected_writes(since=before)
    assert len(rows) == 1
    row = rows[0]
    assert row['content'] == _LONG_CONTENT
    assert row['metadata'] == {'topic': 'merge-gate', 'nested': {'list': [1, 2, 3], 'flag': True}}
    assert row['gate'] == 'near_duplicate'
    assert row['error_type'] == 'ProceduralKnowledgeNearDuplicateWriteRejected'
    assert row['category'] == 'procedural_knowledge'
    assert (row['project_id'], row['agent_id'], row['session_id']) == (
        'dark_factory', 'claude-task-4870', 'session-1',
    )
    assert row['matched_memory_id'] == 'm-1'
    assert row['similarity'] == 0.97
    assert row['refusal'] == _NEAR_DUPLICATE_BLOCK
    assert datetime.fromisoformat(row['created_at']) >= before


@pytest.mark.asyncio
async def test_the_submitted_metadata_is_a_snapshot_of_the_callers_dict(journal):
    caller_metadata = {'k': 'v'}
    submitted = _submitted(metadata=caller_metadata)
    caller_metadata['k'] = 'mutated after submission'

    await journal.log_rejected_write(submitted.rejected(
        RejectingGate.TOPIC_CLUSTER, {'error_type': 'ProceduralKnowledgeKnownTopicClusterWriteRejected'},
    ))

    [row] = await journal.get_rejected_writes(since=_past())
    assert row['metadata'] == {'k': 'v'}


@pytest.mark.asyncio
async def test_rejections_are_counted_per_gate_inside_the_window(journal):
    topic_block = {'error_type': 'ProceduralKnowledgeKnownTopicClusterWriteRejected'}
    snapshot_block = {'error_type': 'ReconSnapshotWriteRejected'}
    await journal.log_rejected_write(_submitted().rejected(RejectingGate.TOPIC_CLUSTER, topic_block))
    await journal.log_rejected_write(_submitted().rejected(RejectingGate.TOPIC_CLUSTER, topic_block))
    await journal.log_rejected_write(
        _submitted(category='temporal_facts').rejected(RejectingGate.RECON_COUNT_SNAPSHOT, snapshot_block),
    )
    now = datetime.now(UTC)

    assert await journal.count_rejected_writes_by_gate(since=_past()) == {
        'recon_count_snapshot': 1,
        'topic_cluster': 2,
    }
    assert await journal.count_rejected_writes_by_gate(since=now + timedelta(days=1)) == {}
    assert await journal.count_rejected_writes_by_gate(
        since=now - timedelta(days=2), until=now - timedelta(days=1),
    ) == {}


@pytest.mark.asyncio
async def test_rejections_can_be_read_back_for_one_gate(journal):
    await journal.log_rejected_write(_submitted(content='topic one').rejected(
        RejectingGate.TOPIC_CLUSTER, {'error_type': 'ProceduralKnowledgeKnownTopicClusterWriteRejected'},
    ))
    await journal.log_rejected_write(_submitted(content='near dup').rejected(
        RejectingGate.NEAR_DUPLICATE, _NEAR_DUPLICATE_BLOCK, matched_memory_id='m-1', similarity=0.97,
    ))
    await journal.log_rejected_write(_submitted(content='topic two').rejected(
        RejectingGate.TOPIC_CLUSTER, {'error_type': 'ProceduralKnowledgeKnownTopicClusterWriteRejected'},
    ))

    rows = await journal.get_rejected_writes(since=_past(), gate=RejectingGate.TOPIC_CLUSTER)

    assert [row['content'] for row in rows] == ['topic one', 'topic two']
    assert {row['gate'] for row in rows} == {'topic_cluster'}


@pytest.mark.asyncio
async def test_a_non_json_serializable_payload_still_records(journal):
    class Opaque:
        def __repr__(self) -> str:
            return '<Opaque>'

    submitted = _submitted(metadata={'tags': {'a'}, 'obj': Opaque()})

    await journal.log_rejected_write(submitted.rejected(
        RejectingGate.FLAG_MARKER, {'error_type': 'ReconFlagMarkerWriteRejected', 'obj': Opaque()},
    ))

    [row] = await journal.get_rejected_writes(since=_past())
    assert row['content'] == _LONG_CONTENT
    assert row['metadata'] == {'tags': "{'a'}", 'obj': '<Opaque>'}
    assert row['refusal']['obj'] == '<Opaque>'


@pytest.mark.asyncio
async def test_logging_a_rejection_never_raises(journal, caplog):
    await journal.close()

    with caplog.at_level(logging.ERROR, logger='fused_memory.services.write_journal'):
        result = await journal.log_rejected_write(_submitted().rejected(
            RejectingGate.MCP_MARKUP, {'error_type': 'mcp_markup_detected'},
        ))

    assert result is None
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors, 'a failed rejected_writes insert must log at ERROR'
    assert 'mcp_markup' in errors[0].getMessage()
