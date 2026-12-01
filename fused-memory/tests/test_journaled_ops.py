"""The contract of ``journaled_op``: exactly one Layer-1 row per operation, written on exit."""

import asyncio

import pytest
import pytest_asyncio

from fused_memory.services.journaled_ops import journaled_op
from fused_memory.services.write_journal import WriteJournal


@pytest_asyncio.fixture
async def journal(tmp_path):
    j = WriteJournal(tmp_path / 'wj_journaled_ops')
    await j.initialize()
    yield j
    await j.close()


def _op(journal, **overrides):
    kwargs = {
        'source': 'mcp_tool',
        'project_id': 'proj',
        'agent_id': 'agent-1',
        'session_id': 'sess-1',
        'causation_id': 'cid-1',
    }
    kwargs.update(overrides)
    operation = kwargs.pop('operation', 'update_edge')
    params = kwargs.pop('params', {'edge_uuid': 'e1'})
    return journaled_op(journal, operation, params, **kwargs)


async def _write_op_rows(journal, causation_id='cid-1'):
    return [o for o in await journal.get_ops_by_causation(causation_id) if o['layer'] == 'write_op']


@pytest.mark.asyncio
async def test_a_clean_body_writes_one_successful_row(journal):
    async with _op(journal, kind='write') as op:
        op.result_summary = {'status': 'updated'}

    assert isinstance(op.write_op_id, str) and op.write_op_id
    rows = await _write_op_rows(journal)
    assert len(rows) == 1
    row = rows[0]
    assert row['id'] == op.write_op_id
    assert row['success'] == 1
    assert row['error'] is None
    assert row['result_summary'] == '{"status": "updated"}'
    assert row['params'] == '{"edge_uuid": "e1"}'
    assert row['operation'] == 'update_edge'
    assert row['source'] == 'mcp_tool'
    assert row['kind'] == 'write'
    assert row['project_id'] == 'proj'
    assert row['agent_id'] == 'agent-1'
    assert row['session_id'] == 'sess-1'
    assert row['causation_id'] == 'cid-1'


@pytest.mark.asyncio
async def test_a_carried_write_op_id_is_used_verbatim(journal):
    async with _op(journal, write_op_id='W-carried') as op:
        pass

    assert op.write_op_id == 'W-carried'
    rows = await _write_op_rows(journal)
    assert [r['id'] for r in rows] == ['W-carried']


@pytest.mark.asyncio
async def test_a_raising_body_journals_the_class_and_message_then_reraises(journal):
    with pytest.raises(ValueError, match='boom'):
        async with _op(journal) as op:
            op.result_summary = {'partial': True}
            raise ValueError('boom')

    rows = await _write_op_rows(journal)
    assert len(rows) == 1
    assert rows[0]['success'] == 0
    assert rows[0]['error'] == 'ValueError: boom'
    assert rows[0]['result_summary'] is None


@pytest.mark.asyncio
async def test_a_cancelled_body_journals_a_failure_then_reraises(journal):
    with pytest.raises(asyncio.CancelledError):
        async with _op(journal):
            raise asyncio.CancelledError()

    rows = await _write_op_rows(journal)
    assert len(rows) == 1
    assert rows[0]['success'] == 0
    assert rows[0]['error'].startswith('CancelledError')


@pytest.mark.asyncio
async def test_fail_journals_its_reason_verbatim_and_keeps_the_summary(journal):
    async with _op(journal) as op:
        op.result_summary = {'graphiti': 'failed'}
        op.fail('degraded: graphiti')

    rows = await _write_op_rows(journal)
    assert len(rows) == 1
    assert rows[0]['success'] == 0
    assert rows[0]['error'] == 'degraded: graphiti'
    assert rows[0]['result_summary'] == '{"graphiti": "failed"}'


@pytest.mark.asyncio
async def test_a_retried_carried_id_converges_on_one_row_in_its_final_state(journal):
    with pytest.raises(RuntimeError):
        async with _op(journal, write_op_id='W-retry'):
            raise RuntimeError('transient')
    async with _op(journal, write_op_id='W-retry') as op:
        op.result_summary = 'landed'

    rows = await _write_op_rows(journal)
    assert len(rows) == 1
    assert rows[0]['id'] == 'W-retry'
    assert rows[0]['success'] == 1
    assert rows[0]['error'] is None
    assert rows[0]['result_summary'] == 'landed'


@pytest.mark.asyncio
async def test_provenance_defaults_to_the_journals_own_default(journal):
    async with _op(journal, causation_id='cid-default') as default_op:
        pass
    async with _op(journal, causation_id='cid-derived', provenance='derived') as derived_op:
        pass

    default_row = await journal.get_write_op(default_op.write_op_id)
    derived_row = await journal.get_write_op(derived_op.write_op_id)
    assert default_row is not None and derived_row is not None
    assert default_row['provenance'] == 'original'
    assert derived_row['provenance'] == 'derived'


@pytest.mark.asyncio
async def test_a_failed_read_is_stored_per_row_as_a_read(journal):
    async with _op(journal, operation='search', params={'query': 'q'}, kind='read') as op:
        op.fail('degraded: failed_stores=[graphiti]')

    rows = await _write_op_rows(journal)
    assert len(rows) == 1
    assert rows[0]['operation'] == 'search'
    assert rows[0]['kind'] == 'read'
    assert rows[0]['success'] == 0


@pytest.mark.asyncio
async def test_params_are_snapshotted_at_entry(journal):
    params = {'edge_uuid': 'e1'}
    async with _op(journal, params=params):
        params['grown_mid_body'] = 'late'

    rows = await _write_op_rows(journal)
    assert rows[0]['params'] == '{"edge_uuid": "e1"}'
