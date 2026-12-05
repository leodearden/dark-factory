"""Integration tests verifying causation_id flows through all paths."""

import asyncio
import json
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from _fm_helpers import mock_memory_backends
from _queued_write_fixtures import enqueued, envelope, episode_write, queued

from fused_memory.backends.llm_token_usage import (
    AttributingTokenUsageTracker,
    measure_llm_tokens,
)
from fused_memory.middleware import dead_letter_escalator
from fused_memory.models.enums import MemoryCategory
from fused_memory.models.memory import ClassificationResult
from fused_memory.services.queued_writes import QueuedMem0Fact
from fused_memory.services.write_journal import WriteJournal
from fused_memory.utils.validation import InputValidationError

pytestmark = pytest.mark.medium


@pytest_asyncio.fixture
async def write_journal(tmp_path):
    j = WriteJournal(tmp_path / 'wj_integration')
    await j.initialize()
    yield j
    await j.close()


@pytest.fixture
def service(build_memory_service, mock_config, write_journal):
    """MemoryService with mocked backends and real WriteJournal."""
    from _fm_helpers import install_identity_mocks

    svc = build_memory_service(
        mock_config, graphiti=MagicMock(), mem0=MagicMock(), write_journal=write_journal,
    )
    svc.graphiti.search = AsyncMock(return_value=[])
    svc.graphiti.search_nodes = AsyncMock(return_value=[])
    svc.graphiti.add_episode = AsyncMock(return_value=None)
    svc.graphiti.remove_episode = AsyncMock()
    svc.graphiti.remove_edge = AsyncMock()
    svc.graphiti.token_probe = lambda: measure_llm_tokens(None)
    install_identity_mocks(svc.graphiti)

    svc.mem0.search = AsyncMock(return_value={'results': []})
    svc.mem0.add = AsyncMock(return_value={'results': [{'id': 'mem0-1'}]})
    svc.mem0.delete = AsyncMock(return_value={'message': 'deleted'})
    # delete_memory's child gate (task 3197) awaits count_by_metadata on
    # every mem0 delete; the childless default models the live corpus leaf α
    # measured (`metadata.parent_id` has zero footprint).
    svc.mem0.count_by_metadata = AsyncMock(return_value=0)
    svc.mem0.scroll_by_metadata = AsyncMock(return_value=[])
    # delete_memory reads the record before deleting it (task 4859), so the
    # delete case needs an id that exists.
    svc.mem0.get_point_by_id = AsyncMock(return_value={'data': 'exists', 'user_id': 'test'})

    svc.durable_queue = MagicMock()
    svc.durable_queue.enqueue = AsyncMock(return_value=1)
    svc.durable_queue.enqueue_batch = AsyncMock(return_value=[1])
    svc.durable_queue.close = AsyncMock()

    return svc


@pytest.mark.asyncio
async def test_add_memory_logs_write_op_with_causation(service, write_journal):
    """MCP path: add_memory logs Layer 1 with causation_id.

    Mem0 writes are now synchronous direct calls (not deferred via queue),
    so both Layer 1 (write_op) and Layer 2 (backend_op) are logged before
    add_memory returns.
    """
    cid = str(uuid.uuid4())
    await service.add_memory(
        content='Test fact',
        category='preferences_and_norms',
        project_id='test',
        causation_id=cid,
    )
    ops = await write_journal.get_ops_by_causation(cid)
    write_ops = [o for o in ops if o['layer'] == 'write_op']
    assert len(write_ops) == 1
    assert write_ops[0]['operation'] == 'add_memory'
    assert write_ops[0]['success'] == 1

    # Mem0 now calls directly — no queue item enqueued
    service.durable_queue.enqueue.assert_not_called()
    # mem0.add was called synchronously
    service.mem0.add.assert_called_once()


@pytest.mark.asyncio
async def test_add_episode_logs_write_op_with_causation(service, write_journal):
    """MCP path: add_episode logs Layer 1."""
    cid = str(uuid.uuid4())
    await service.add_episode(
        content='User discussed something',
        project_id='test',
        causation_id=cid,
    )
    ops = await write_journal.get_ops_by_causation(cid)
    write_ops = [o for o in ops if o['layer'] == 'write_op']
    assert len(write_ops) == 1
    assert write_ops[0]['operation'] == 'add_episode'


@pytest.mark.asyncio
async def test_add_episode_propagates_causation_to_queue(service, write_journal):
    """Causation_id is carried on the queued value's envelope for later Layer 2 logging."""
    cid = str(uuid.uuid4())
    await service.add_episode(
        content='Test content',
        project_id='test',
        causation_id=cid,
    )
    value = service.durable_queue.enqueue.call_args.args[0]
    assert value.envelope.causation_id == cid
    assert value.envelope.write_op_id is not None


@pytest.mark.asyncio
async def test_graphiti_write_logs_backend_op(service, write_journal):
    """_execute_graphiti_write logs Layer 2 with causation from the value's envelope."""
    cid = str(uuid.uuid4())
    wid = str(uuid.uuid4())
    payload = {
        'name': 'test',
        'content': 'test content',
        'source': 'text',
        'group_id': 'test',
        'source_description': '',
        '_causation_id': cid,
        '_write_op_id': wid,
    }
    await service._execute_graphiti_write(queued('add_episode', payload))
    backend_ops = await write_journal.get_backend_ops_for_write_op(wid)
    assert len(backend_ops) == 1
    assert backend_ops[0]['backend'] == 'graphiti'
    assert backend_ops[0]['causation_id'] == cid


@pytest.mark.asyncio
async def test_dual_write_callback_enqueues_with_causation(service, write_journal):
    """Dual-write callback batch-enqueues facts with causation_id on the envelope."""
    from _fm_helpers import MockAddEpisodeResult, MockEdge

    cid = str(uuid.uuid4())
    result = MockAddEpisodeResult(entity_edges=[
        MockEdge(fact='Always use type hints in Python'),
        MockEdge(fact='Prefer immutable data'),
    ])

    value = episode_write(
        envelope=envelope(agent_id='test-agent', causation_id=cid),
    )
    await service._dual_write_callback(value, result)

    service.durable_queue.enqueue_batch.assert_called_once()
    batch = enqueued(service.durable_queue.enqueue_batch)
    facts = [fact for fact, _callback in batch if isinstance(fact, QueuedMem0Fact)]
    assert len(facts) == len(batch) == 2
    assert all(fact.envelope.causation_id == cid for fact in facts)
    assert [fact.fact_text for fact in facts] == [
        'Always use type hints in Python', 'Prefer immutable data',
    ]
    write_op_ids = [fact.envelope.write_op_id for fact in facts]
    assert all(write_op_ids)
    assert len(set(write_op_ids)) == len(write_op_ids)


@pytest.mark.asyncio
async def test_search_logged_when_causation_present(service, write_journal):
    """Search is only logged when causation_id is non-None."""
    cid = str(uuid.uuid4())

    # Without causation — no log
    await service.search(query='test', project_id='test')
    ops = await write_journal.get_stored_ops_since('2000-01-01T00:00:00')
    assert len(ops) == 0

    # With causation — logged
    await service.search(query='test', project_id='test', causation_id=cid)
    ops = await write_journal.get_ops_by_causation(cid)
    assert len(ops) == 1
    assert ops[0]['operation'] == 'search'


@pytest.mark.asyncio
async def test_delete_memory_logs_both_layers(service, write_journal):
    cid = str(uuid.uuid4())
    await service.delete_memory(
        memory_id='00000000-0000-4000-8000-00000000000b',
        store='mem0',
        project_id='test',
        causation_id=cid,
    )
    ops = await write_journal.get_ops_by_causation(cid)
    write_ops = [o for o in ops if o['layer'] == 'write_op']
    backend_ops = [o for o in ops if o['layer'] == 'backend_op']
    assert len(write_ops) == 1
    assert write_ops[0]['operation'] == 'delete_memory'
    assert len(backend_ops) == 1
    assert backend_ops[0]['backend'] == 'mem0'


@pytest.mark.asyncio
async def test_targeted_recon_source_tag(service, write_journal):
    """Targeted recon path tags source as 'targeted_recon'."""
    cid = str(uuid.uuid4())
    await service.add_memory(
        content='Task completed',
        category='observations_and_summaries',
        project_id='test',
        causation_id=cid,
        _source='targeted_recon',
    )
    ops = await write_journal.get_ops_by_causation(cid)
    write_ops = [o for o in ops if o['layer'] == 'write_op']
    assert len(write_ops) == 1
    assert write_ops[0]['source'] == 'targeted_recon'


# ------------------------------------------------------------------
# Terminal queue outcome write-back (task 3582)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_record_queue_terminal_outcome_stamps_journal(service, write_journal):
    """The queue's on_terminal hook lands on the write_ops row."""
    op_id = str(uuid.uuid4())
    await write_journal.log_write_op(write_op_id=op_id, operation='add_episode')

    await service._record_queue_terminal_outcome(
        op_id, 'dead', 'RuntimeError: boom'
    )

    row = await write_journal.get_write_op(op_id)
    assert row is not None
    assert row['terminal_status'] == 'dead'
    assert 'boom' in row['terminal_error']
    # "Enqueue accepted" is still true and still recorded.
    assert row['success'] == 1


@pytest.mark.asyncio
async def test_execute_mem0_write_journals_on_failure(service, write_journal):
    """A dead-lettering mem0_add must still leave a Layer-1 row behind.

    This used to journal only after a successful await, so a queued mem0_add
    that failed its way to 'dead' produced no write_ops row at all — the
    terminal write-back then had nothing well-formed to land on and the
    failure was invisible to the journal.
    """
    op_id = str(uuid.uuid4())
    service.mem0.add = AsyncMock(side_effect=RuntimeError('mem0 exploded'))

    with pytest.raises(RuntimeError):
        await service._execute_mem0_write(
            queued('mem0_add', {
                'content': 'a fact that never lands',
                'project_id': 'test',
                '_write_op_id': op_id,
                'metadata': {'category': 'preferences_and_norms'},
            })
        )

    row = await write_journal.get_write_op(op_id)
    assert row is not None, 'a failed queued mem0 write must still be journaled'
    assert row['operation'] == 'add_memory'
    assert row['success'] == 0
    assert 'mem0 exploded' in row['error']

    # ...and the queue's terminal write-back now has a real row to complete.
    await service._record_queue_terminal_outcome(
        op_id, 'dead', 'RuntimeError: mem0 exploded'
    )
    row = await write_journal.get_write_op(op_id)
    assert row['terminal_status'] == 'dead'
    assert row['operation'] == 'add_memory'


@pytest.mark.asyncio
async def test_execute_mem0_write_still_journals_on_success(service, write_journal):
    """The success path keeps its Layer-1 row, result summary and all."""
    op_id = str(uuid.uuid4())

    await service._execute_mem0_write(
        queued('mem0_add', {
            'content': 'a fact that lands',
            'project_id': 'test',
            '_write_op_id': op_id,
            'metadata': {'category': 'preferences_and_norms'},
        })
    )

    row = await write_journal.get_write_op(op_id)
    assert row is not None
    assert row['operation'] == 'add_memory'
    assert row['success'] == 1
    assert row['error'] is None
    assert row['result_summary'] is not None


@pytest.mark.asyncio
async def test_execute_mem0_write_journals_cancellation_as_failure(
    service, write_journal
):
    """A CANCELLED queued mem0 write must never journal as a success.

    The durable queue cancels a write in two ordinary ways: the
    ``asyncio.wait_for(..., self._write_timeout_seconds)`` around every
    execute (durable_queue.py), and ``close()`` cancelling its worker tasks.
    Either way the write provably never executed — so the Layer-1 row must
    say so. ``success`` was derived from the ABSENCE of a recorded error, and
    ``asyncio.CancelledError`` is a BaseException that sails past
    ``except Exception``, so the ``finally`` journalled ``success=True`` for a
    write that never reached mem0 at all.

    Task 3582's property is preserved, not traded away: the row must still
    EXIST on the cancellation path. Only its content changes.
    """
    op_id = str(uuid.uuid4())

    # A plain hanging coroutine function, deliberately NOT an AsyncMock
    # side_effect: the await must be a real suspension point so wait_for can
    # actually cancel it mid-flight.
    async def _hang(*_args, **_kwargs):
        await asyncio.sleep(30)

    service.mem0.add = _hang

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            service._execute_mem0_write(
                queued('mem0_add', {
                    'content': 'a fact cancelled mid-flight',
                    'project_id': 'test',
                    '_write_op_id': op_id,
                    'metadata': {'category': 'preferences_and_norms'},
                })
            ),
            0.2,
        )

    row = await write_journal.get_write_op(op_id)
    assert row is not None, 'a cancelled queued mem0 write must still be journaled'
    assert row['operation'] == 'add_memory'
    assert row['success'] == 0, 'a cancelled write never landed — it is not a success'
    assert 'CancelledError' in (row['error'] or '')


@pytest.mark.asyncio
async def test_a_cancelled_backend_call_still_leaves_a_layer_2_row(
    service, write_journal
):
    """A cancelled backend call must leave a Layer-2 row, not vanish.

    Every backend write routes through one shared Layer-2 helper, and its
    handler was ``except Exception``. On a cancellation NEITHER branch ran,
    so no backend_ops row was written at all — the cancelled call simply
    disappeared from Layer 2. That is the row an operator is sent to when
    deciding whether a write landed (DurableWriteQueue.get_dead_items), so a
    missing one leaves the question unanswerable exactly when it is asked.

    Driven through the public ``add_memory``, whose Mem0 leg is a direct
    journaled call, and cancelled once that call is in flight — the way a
    request timeout or a client disconnect cancels it.
    """
    cid = str(uuid.uuid4())
    in_flight = asyncio.Event()

    async def _hang(*_args, **_kwargs):
        in_flight.set()
        await asyncio.sleep(30)

    service.mem0.add = _hang

    call = asyncio.create_task(
        service.add_memory(
            content='a fact cancelled mid-flight',
            category='preferences_and_norms',
            project_id='test',
            causation_id=cid,
        )
    )
    try:
        await asyncio.wait_for(in_flight.wait(), 10)
    finally:
        call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    ops = await write_journal.get_ops_by_causation(cid)
    mem0_adds = [
        o for o in ops
        if o['layer'] == 'backend_op' and o['backend'] == 'mem0' and o['operation'] == 'add'
    ]
    assert len(mem0_adds) == 1, 'a cancelled backend call must still be journaled'
    assert mem0_adds[0]['success'] == 0
    assert 'CancelledError' in (mem0_adds[0]['error'] or '')


@pytest.mark.asyncio
async def test_add_episode_journals_cancellation_as_failure(service, write_journal):
    """A cancelled add_episode enqueue must never journal as a success.

    Per the write_ops schema, a row's ``success`` means "the enqueue was
    ACCEPTED" — it is stamped the instant durable_queue.enqueue() commits.
    An enqueue cancelled mid-commit was therefore never accepted, and is by
    definition not a success.

    This is the same defect as ``_execute_mem0_write``'s (optimistic
    ``success = True`` initialiser + ``except Exception`` + a ``finally``
    that journals it) on the far higher-traffic producer: the ``mem0_add``
    queue operation has no live producer at all, while ``add_episode`` is
    the hot Layer-1 path. The two are a documented pair — each file's
    comment already names the other as its mirror — so they are fixed
    together.
    """
    cid = str(uuid.uuid4())

    async def _hang(*_args, **_kwargs):
        await asyncio.sleep(30)

    service.durable_queue.enqueue = _hang

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            service.add_episode(
                content='never enqueued',
                project_id='test',
                causation_id=cid,
            ),
            0.2,
        )

    # add_episode mints its write_op_id internally and never returns it, so
    # causation_id is the only join key available here.
    ops = await write_journal.get_ops_by_causation(cid)
    write_ops = [o for o in ops if o['layer'] == 'write_op']
    assert len(write_ops) == 1, 'a cancelled add_episode must still be journaled'
    assert write_ops[0]['operation'] == 'add_episode'
    assert write_ops[0]['success'] == 0, 'an enqueue that never committed is not accepted'
    assert 'CancelledError' in (write_ops[0]['error'] or '')


# ── task 3212: the SECOND copy of the search-telemetry shape ──────────
#
# MemoryService.search self-journals whenever causation_id is truthy — the
# whole reconciliation read path.  Widening only the MCP tool would leave
# every recon-path row unusable by leaf eta (3213) while LOOKING done, and
# would leave two copies of one shape free to drift (INV-5).

_LONG_QUERY = (
    'what did reconciliation actually retrieve for this task event, and did the '
    'agent that later wrote a near-duplicate memory ever see the canonical it '
    'duplicated, across a query long enough that the old 200-character cut would '
    'have discarded the half that carries the question ENDMARKER'
)
assert len(_LONG_QUERY) > 200, 'fixture must exceed the old 200-char truncation'


def _mem0_hit(memory_id: str, memory: str, score: float) -> dict:
    return {'id': memory_id, 'memory': memory, 'score': score, 'metadata': {}}


@pytest.mark.asyncio
async def test_write_journal_is_a_public_read_only_accessor(
    mock_config, build_memory_service, write_journal,
):
    """ContextAssembler must reach the journal without touching a private attribute."""
    svc = build_memory_service(mock_config, write_journal=write_journal)

    assert svc.write_journal is write_journal, (
        'The public accessor must return the journal the service was built with — '
        'reaching across a package boundary into _write_journal is what this '
        f'property exists to avoid. got {svc.write_journal!r}.'
    )


@pytest.mark.asyncio
async def test_causation_search_row_carries_the_widened_shape(service, write_journal):
    """The recon read path must journal the SAME shape as the MCP tool."""
    cid = str(uuid.uuid4())
    service.mem0.search = AsyncMock(
        return_value={
            'results': [
                _mem0_hit('mem0-aaa', 'the canonical body', 0.81),
                _mem0_hit('mem0-bbb', 'a shorter body', 0.42),
            ]
        }
    )

    await service.search(query=_LONG_QUERY, project_id='test', causation_id=cid)

    ops = await write_journal.get_ops_by_causation(cid)
    rows = [o for o in ops if o.get('operation') == 'search']
    assert len(rows) == 1, f'Expected one journalled search row, got {ops!r}'
    summary = json.loads(rows[0]['result_summary'])
    params = json.loads(rows[0]['params'])

    entries = summary.get('results') or []
    assert [e['id'] for e in entries] == ['mem0-aaa', 'mem0-bbb'], (
        'The recon read path must record per-result IDs too — leaf eta reads these '
        f'rows, not just the MCP ones. got {summary!r}. '
        "RED: this copy of the shape is still {'count': N}."
    )
    assert [e['content_size'] for e in entries] == [
        len('the canonical body'),
        len('a shorter body'),
    ], f'Per-result content sizes must be recorded, got {summary!r}. RED: not widened.'
    assert all(e['relevance_score'] is not None for e in entries), (
        f'Per-result relevance scores must be recorded, got {summary!r}. RED: not widened.'
    )
    assert summary.get('size_unit') == 'chars', (
        f'The size unit must be NAMED on this row too, got {summary!r}. RED: not widened.'
    )
    assert 'failed_stores' in summary, (
        'failed_stores was already recorded here and must SURVIVE the widening — a '
        f'widening that drops a pre-existing fact is a regression. got {summary!r}.'
    )
    assert summary.get('degraded') is False, (
        'The recon producer stamps degraded by the same rule as the other two, so a '
        f'healthy row says so rather than staying silent. got {summary!r}.'
    )
    assert params.get('query') == _LONG_QUERY, (
        'The full query must be journalled on the recon path as well, '
        f'got {params.get("query")!r}. RED: still truncated at 200.'
    )
    assert params.get('query_truncated') is False, (
        'The query bound is disclosed on this row too — one contract, three '
        f'producers. got {params!r}.'
    )


# ── task 3716: per-call backend telemetry on the persisted Layer-2 row ──
#
# The 10 ms sleep is the floor; 9.0 ms leaves ~1 ms for asyncio firing a timer
# up to one clock resolution early (perf_counter and the loop clock are both
# CLOCK_MONOTONIC on Linux).

_SLEEP_SECONDS = 0.01
_MIN_MEASURED_MS = 9.0


@pytest.mark.asyncio
async def test_successful_backend_call_persists_measured_duration_ms(
    service, write_journal
):
    cid = str(uuid.uuid4())

    async def _slow_add(*_args, **_kwargs):
        await asyncio.sleep(_SLEEP_SECONDS)
        return {'results': [{'id': 'mem0-1'}]}

    service.mem0.add = _slow_add

    await service.add_memory(
        content='a fact that takes a while to land',
        category='preferences_and_norms',
        project_id='test',
        causation_id=cid,
    )

    ops = await write_journal.get_ops_by_causation(cid)
    [mem0_add] = [
        o for o in ops
        if o['layer'] == 'backend_op' and o['backend'] == 'mem0' and o['operation'] == 'add'
    ]
    assert isinstance(mem0_add['duration_ms'], float)
    assert mem0_add['duration_ms'] >= _MIN_MEASURED_MS


@pytest.mark.asyncio
async def test_failed_backend_call_still_persists_measured_duration_ms(
    service, write_journal
):
    cid = str(uuid.uuid4())

    async def _slow_failing_add(*_args, **_kwargs):
        await asyncio.sleep(_SLEEP_SECONDS)
        raise RuntimeError('mem0 exploded after burning time')

    service.mem0.add = _slow_failing_add

    await service.add_memory(
        content='a fact that never lands',
        category='preferences_and_norms',
        project_id='test',
        causation_id=cid,
    )

    ops = await write_journal.get_ops_by_causation(cid)
    [backend_row] = [o for o in ops if o['layer'] == 'backend_op']
    assert backend_row['success'] == 0
    assert isinstance(backend_row['duration_ms'], float)
    assert backend_row['duration_ms'] >= _MIN_MEASURED_MS


_EPISODE_RESULT = 'episode-result-sentinel'


def _graphiti_write_payload(cid: str, wid: str) -> dict:
    return {
        'name': 'test',
        'content': 'test content',
        'source': 'text',
        'group_id': 'test',
        'source_description': '',
        '_causation_id': cid,
        '_write_op_id': wid,
    }


@pytest.fixture
def llm_tracked_client(service) -> SimpleNamespace:
    """The graphiti mock's token probe measures this client's tracker."""
    client = SimpleNamespace(token_tracker=AttributingTokenUsageTracker())
    service.graphiti.token_probe = lambda: measure_llm_tokens(client)
    return client


@pytest.mark.asyncio
async def test_graphiti_write_persists_its_llm_tokens_and_duration(
    service, write_journal, llm_tracked_client
):
    async def _add_episode(**_kwargs):
        llm_tracked_client.token_tracker.record('extract_nodes', 120, 45)
        return _EPISODE_RESULT

    service.graphiti.add_episode = _add_episode
    wid = str(uuid.uuid4())

    await service._execute_graphiti_write(
        queued('add_episode', _graphiti_write_payload(str(uuid.uuid4()), wid))
    )

    [row] = await write_journal.get_backend_ops_for_write_op(wid)
    assert isinstance(row['duration_ms'], float)
    assert row['duration_ms'] > 0
    summary = json.loads(row['result_summary'])
    assert summary['tokens'] == {
        'input_tokens': 120,
        'output_tokens': 45,
        'total_tokens': 165,
        'llm_calls': 1,
    }
    assert summary['result'] == _EPISODE_RESULT


@pytest.mark.asyncio
async def test_failed_graphiti_write_still_persists_the_tokens_it_recorded(
    service, write_journal, llm_tracked_client
):
    async def _add_episode(**_kwargs):
        llm_tracked_client.token_tracker.record('extract_nodes', 10, 2)
        raise RuntimeError('extraction failed after an LLM call')

    service.graphiti.add_episode = _add_episode
    wid = str(uuid.uuid4())

    with pytest.raises(RuntimeError, match='extraction failed'):
        await service._execute_graphiti_write(
            queued('add_episode', _graphiti_write_payload(str(uuid.uuid4()), wid))
        )

    [row] = await write_journal.get_backend_ops_for_write_op(wid)
    assert row['success'] == 0
    assert json.loads(row['result_summary'])['tokens']['total_tokens'] == 12


@pytest.fixture
def model_bound_client(service) -> SimpleNamespace:
    """As llm_tracked_client, with the tracker bound to the model its client calls (task 9943)."""
    client = SimpleNamespace(token_tracker=AttributingTokenUsageTracker(model='gpt-6.1-sol'))
    service.graphiti.token_probe = lambda: measure_llm_tokens(client)
    return client


@pytest.mark.asyncio
async def test_graphiti_write_names_the_model_that_spent_its_tokens(
    service, write_journal, model_bound_client
):
    async def _add_episode(**_kwargs):
        model_bound_client.token_tracker.record('extract_edges.edge', 120, 45)
        return _EPISODE_RESULT

    service.graphiti.add_episode = _add_episode
    wid = str(uuid.uuid4())

    await service._execute_graphiti_write(
        queued('add_episode', _graphiti_write_payload(str(uuid.uuid4()), wid))
    )

    [row] = await write_journal.get_backend_ops_for_write_op(wid)
    assert json.loads(row['result_summary'])['tokens']['by_model'] == {
        'gpt-6.1-sol': {'input_tokens': 120, 'output_tokens': 45, 'total_tokens': 165, 'llm_calls': 1},
    }


@pytest.mark.asyncio
async def test_failed_graphiti_write_names_the_model_that_spent_its_tokens(
    service, write_journal, model_bound_client
):
    async def _add_episode(**_kwargs):
        model_bound_client.token_tracker.record('extract_edges.edge', 10, 2)
        raise RuntimeError('extraction failed after an LLM call')

    service.graphiti.add_episode = _add_episode
    wid = str(uuid.uuid4())

    with pytest.raises(RuntimeError, match='extraction failed'):
        await service._execute_graphiti_write(
            queued('add_episode', _graphiti_write_payload(str(uuid.uuid4()), wid))
        )

    [row] = await write_journal.get_backend_ops_for_write_op(wid)
    assert row['success'] == 0
    assert set(json.loads(row['result_summary'])['tokens']['by_model']) == {'gpt-6.1-sol'}


@pytest.mark.asyncio
async def test_mem0_backend_row_keeps_its_plain_string_result_summary(
    service, write_journal, llm_tracked_client
):
    cid = str(uuid.uuid4())

    await service.add_memory(
        content='a fact with no graphiti LLM spend',
        category='preferences_and_norms',
        project_id='test',
        causation_id=cid,
    )

    ops = await write_journal.get_ops_by_causation(cid)
    [mem0_add] = [
        o for o in ops
        if o['layer'] == 'backend_op' and o['backend'] == 'mem0' and o['operation'] == 'add'
    ]
    assert mem0_add['result_summary'] == str({'results': [{'id': 'mem0-1'}]})
    assert 'tokens' not in mem0_add['result_summary']


@pytest.mark.asyncio
async def test_unmeasured_graphiti_write_keeps_its_plain_result_summary(
    service, write_journal
):
    service.graphiti.add_episode = AsyncMock(return_value=_EPISODE_RESULT)
    wid = str(uuid.uuid4())

    await service._execute_graphiti_write(
        queued('add_episode', _graphiti_write_payload(str(uuid.uuid4()), wid))
    )

    [row] = await write_journal.get_backend_ops_for_write_op(wid)
    assert row['success'] == 1
    assert row['result_summary'] == _EPISODE_RESULT


@pytest.mark.asyncio
async def test_a_token_probe_that_cannot_open_is_journaled_as_the_backend_failure(
    service, write_journal
):
    def _unopenable_probe():
        raise RuntimeError('token probe unavailable')

    service.graphiti.token_probe = _unopenable_probe
    wid = str(uuid.uuid4())

    with pytest.raises(RuntimeError, match='token probe unavailable'):
        await service._execute_graphiti_write(
            queued('add_episode', _graphiti_write_payload(str(uuid.uuid4()), wid))
        )

    [row] = await write_journal.get_backend_ops_for_write_op(wid)
    assert row['success'] == 0
    assert row['error'] == 'RuntimeError: token probe unavailable'
    assert isinstance(row['duration_ms'], float)
    service.graphiti.add_episode.assert_not_awaited()


# ── S26 boundary row 8: every Layer-1 op that ran and failed is journaled ──
#
# One table row per public mutator whose backend call or enqueue can raise.
# A raised or cancelled op must leave exactly one write_ops row, success=0,
# naming the exception's class (INV-11).


_MEMORY_ID = '0b0a8f9e-3c51-4f7e-9d1a-6a2b7c4d5e6f'


@dataclass(frozen=True)
class RaisingSite:
    id: str
    operation: str
    target: tuple[str, str]
    call: Callable[[Any, str], Awaitable[Any]]
    arm: Callable[[Any], None] | None = None


RAISING_SITES = [
    RaisingSite(
        id='update_edge',
        operation='update_edge',
        target=('graphiti', 'update_edge'),
        call=lambda svc, cid: svc.update_edge(
            'edge-1', fact='x', project_id='test', causation_id=cid,
        ),
    ),
    RaisingSite(
        id='delete_episode',
        operation='delete_episode',
        target=('graphiti', 'remove_episode'),
        call=lambda svc, cid: svc.delete_episode(
            'episode-1', project_id='test', causation_id=cid,
        ),
    ),
    RaisingSite(
        id='redact_episode_content',
        operation='redact_episode_content',
        target=('graphiti', 'redact_episode_content'),
        call=lambda svc, cid: svc.redact_episode_content(
            'episode-1', new_content='clean text', project_id='test', causation_id=cid,
        ),
    ),
    RaisingSite(
        id='delete_memory-mem0',
        operation='delete_memory',
        target=('mem0', 'delete'),
        call=lambda svc, cid: svc.delete_memory(
            _MEMORY_ID, store='mem0', project_id='test', causation_id=cid,
        ),
    ),
    RaisingSite(
        id='delete_memory-graphiti',
        operation='delete_memory',
        target=('graphiti', 'remove_edge'),
        call=lambda svc, cid: svc.delete_memory(
            _MEMORY_ID, store='graphiti', project_id='test', causation_id=cid,
        ),
        arm=lambda svc: setattr(
            svc.graphiti, 'get_edge_text', AsyncMock(return_value=('edge', 'a fact')),
        ),
    ),
    RaisingSite(
        id='update_memory-content',
        operation='update_memory',
        target=('mem0', 'update'),
        call=lambda svc, cid: svc.update_memory(
            _MEMORY_ID, project_id='test', content='new text', causation_id=cid,
        ),
    ),
    RaisingSite(
        id='update_memory-metadata',
        operation='update_memory',
        target=('mem0', 'set_payload'),
        call=lambda svc, cid: svc.update_memory(
            _MEMORY_ID, project_id='test', metadata_patch={'k': 'v'}, causation_id=cid,
        ),
    ),
    RaisingSite(
        id='reassign_edge',
        operation='reassign_edge',
        target=('graphiti', 'reassign_edge'),
        call=lambda svc, cid: svc.reassign_edge(
            'edge-1', 'node-2', which_end='target', project_id='test', causation_id=cid,
        ),
    ),
    RaisingSite(
        id='refresh_entity_summary',
        operation='refresh_entity_summary',
        target=('graphiti', 'refresh_entity_summary'),
        call=lambda svc, cid: svc.refresh_entity_summary(
            entity_uuid='entity-1', project_id='test', causation_id=cid,
        ),
    ),
    RaisingSite(
        id='set_entity_summary',
        operation='set_entity_summary',
        target=('graphiti', 'set_entity_summary'),
        call=lambda svc, cid: svc.set_entity_summary(
            entity_uuid='entity-1', summary='s', project_id='test', causation_id=cid,
        ),
    ),
    RaisingSite(
        id='rename_entity',
        operation='rename_entity',
        target=('graphiti', 'rename_entity_node'),
        call=lambda svc, cid: svc.rename_entity(
            new_name='N', entity_uuid='entity-1', project_id='test', causation_id=cid,
        ),
    ),
    RaisingSite(
        id='rebuild_entity_summaries',
        operation='rebuild_entity_summaries',
        target=('graphiti', 'detect_stale_with_edges'),
        call=lambda svc, cid: svc.rebuild_entity_summaries(
            project_id='test', force=False, dry_run=False, causation_id=cid,
        ),
    ),
    RaisingSite(
        id='merge_entities',
        operation='merge_entities',
        target=('graphiti', 'merge_entities'),
        call=lambda svc, cid: svc.merge_entities(
            'entity-deprecated', 'entity-surviving', project_id='test', causation_id=cid,
        ),
    ),
    RaisingSite(
        id='delete_entity',
        operation='delete_entity',
        target=('graphiti', 'delete_entity'),
        call=lambda svc, cid: svc.delete_entity(
            'entity-1', project_id='test', causation_id=cid,
        ),
    ),
    RaisingSite(
        id='ensure_entity_node',
        operation='ensure_entity_node',
        target=('graphiti', '_mint_entity_node'),
        call=lambda svc, cid: svc.ensure_entity_node(
            'Task 1', project_id='test', causation_id=cid,
        ),
        arm=lambda svc: setattr(
            svc.graphiti, 'get_nodes_by_exact_name', AsyncMock(return_value=[]),
        ),
    ),
    RaisingSite(
        id='add_episode',
        operation='add_episode',
        target=('durable_queue', 'enqueue'),
        call=lambda svc, cid: svc.add_episode(
            'an episode', project_id='test', causation_id=cid,
        ),
    ),
]


def _replace_target(service, site: RaisingSite, fake) -> None:
    if site.arm is not None:
        site.arm(service)
    owner, method = site.target
    setattr(getattr(service, owner), method, fake)


async def _write_op_rows(write_journal, cid: str) -> list[dict]:
    return [o for o in await write_journal.get_ops_by_causation(cid) if o['layer'] == 'write_op']


async def _until_in_flight(task: asyncio.Future, in_flight: asyncio.Event) -> None:
    """Return once *in_flight* is set; fail if *task* finished without setting it."""
    reached = asyncio.ensure_future(in_flight.wait())
    await asyncio.wait({task, reached}, return_when=asyncio.FIRST_COMPLETED)
    reached.cancel()
    assert in_flight.is_set(), f'the call finished before reaching its hanging fake: {task!r}'


@pytest.mark.asyncio
@pytest.mark.parametrize('site', RAISING_SITES, ids=lambda site: site.id)
async def test_a_failed_op_leaves_exactly_one_failed_row(service, write_journal, site):
    cid = str(uuid.uuid4())
    _replace_target(service, site, AsyncMock(side_effect=RuntimeError('boom')))

    with pytest.raises(RuntimeError, match='boom'):
        await site.call(service, cid)

    rows = await _write_op_rows(write_journal, cid)
    assert len(rows) == 1
    assert rows[0]['operation'] == site.operation
    assert rows[0]['success'] == 0
    assert (rows[0]['error'] or '').startswith('RuntimeError: ')


@pytest.mark.asyncio
@pytest.mark.parametrize('site', RAISING_SITES, ids=lambda site: site.id)
async def test_a_cancelled_op_leaves_exactly_one_failed_row(service, write_journal, site):
    cid = str(uuid.uuid4())
    in_flight = asyncio.Event()

    async def _hang(*_args, **_kwargs):
        in_flight.set()
        await asyncio.Event().wait()

    _replace_target(service, site, _hang)

    call = asyncio.create_task(site.call(service, cid))
    try:
        await _until_in_flight(call, in_flight)
    finally:
        call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    rows = await _write_op_rows(write_journal, cid)
    assert len(rows) == 1
    assert rows[0]['operation'] == site.operation
    assert rows[0]['success'] == 0
    assert 'CancelledError' in (rows[0]['error'] or '')


@pytest.mark.asyncio
async def test_a_failed_graphiti_enqueue_journals_add_memory_as_failed(
    service, write_journal
):
    cid = str(uuid.uuid4())
    service.durable_queue.enqueue = AsyncMock(side_effect=RuntimeError('boom'))

    await service.add_memory(
        content='a graph fact',
        category='entities_and_relations',
        project_id='test',
        causation_id=cid,
    )

    rows = await _write_op_rows(write_journal, cid)
    assert len(rows) == 1
    assert rows[0]['operation'] == 'add_memory'
    assert rows[0]['success'] == 0
    assert rows[0]['error'] == 'RuntimeError: boom'


_MALFORMED_DECLARATION = [{'kind': 'task', 'id': 2500, 'project_id': 'task'}]
_WELL_FORMED_DECLARATION = [{'kind': 'task', 'id': 2500}]

REFERENT_PRODUCERS: dict[str, Callable[[Any, str, list[dict]], Awaitable[Any]]] = {
    'add_memory': lambda svc, cid, declared: svc.add_memory(
        content='Task 2500 landed',
        category='entities_and_relations',
        project_id='test',
        causation_id=cid,
        declared_referents=declared,
    ),
    'add_episode': lambda svc, cid, declared: svc.add_episode(
        'Task 2500 landed', project_id='test', causation_id=cid, declared_referents=declared,
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', sorted(REFERENT_PRODUCERS))
async def test_a_malformed_referent_declaration_is_a_gate_that_leaves_no_row(
    service, write_journal, operation,
):
    produce = REFERENT_PRODUCERS[operation]
    rejected, accepted = str(uuid.uuid4()), str(uuid.uuid4())

    with pytest.raises(InputValidationError):
        await produce(service, rejected, _MALFORMED_DECLARATION)
    await produce(service, accepted, _WELL_FORMED_DECLARATION)

    assert await _write_op_rows(write_journal, rejected) == []
    rows = await _write_op_rows(write_journal, accepted)
    assert [(row['operation'], row['success']) for row in rows] == [(operation, 1)]


@pytest.mark.asyncio
async def test_a_failed_system_record_journals_the_legs_error(service, write_journal):
    cid = str(uuid.uuid4())
    service.mem0.add_system_record = AsyncMock(side_effect=ValueError('record rejected'))

    await service.add_system_record(
        'a system record',
        project_id='test',
        agent_id='recon',
        category='observations_and_summaries',
        causation_id=cid,
    )

    rows = await _write_op_rows(write_journal, cid)
    assert len(rows) == 1
    assert rows[0]['operation'] == 'add_system_record'
    assert rows[0]['success'] == 0
    assert rows[0]['error'] == 'record rejected'


async def _cancel_once_in_flight(service, owner: str, method: str, call) -> None:
    in_flight = asyncio.Event()

    async def _hang(*_args, **_kwargs):
        in_flight.set()
        await asyncio.Event().wait()

    setattr(getattr(service, owner), method, _hang)
    task = asyncio.create_task(call)
    try:
        await _until_in_flight(task, in_flight)
    finally:
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_add_memory_cancelled_in_its_mem0_leg_journals_one_failed_row(
    service, write_journal
):
    cid = str(uuid.uuid4())

    await _cancel_once_in_flight(service, 'mem0', 'add', service.add_memory(
        content='a fact cancelled mid-flight',
        category='preferences_and_norms',
        project_id='test',
        causation_id=cid,
    ))

    rows = await _write_op_rows(write_journal, cid)
    assert len(rows) == 1
    assert rows[0]['operation'] == 'add_memory'
    assert rows[0]['success'] == 0
    assert 'CancelledError' in (rows[0]['error'] or '')


@pytest.mark.asyncio
async def test_add_system_record_cancelled_in_flight_journals_one_failed_row(
    service, write_journal
):
    cid = str(uuid.uuid4())

    await _cancel_once_in_flight(service, 'mem0', 'add_system_record', service.add_system_record(
        'a system record cancelled mid-flight',
        project_id='test',
        agent_id='recon',
        category='observations_and_summaries',
        causation_id=cid,
    ))

    rows = await _write_op_rows(write_journal, cid)
    assert len(rows) == 1
    assert rows[0]['operation'] == 'add_system_record'
    assert rows[0]['success'] == 0
    assert 'CancelledError' in (rows[0]['error'] or '')


@pytest.mark.asyncio
async def test_a_degraded_search_journals_one_failed_read_row(service, write_journal):
    cid = str(uuid.uuid4())
    service.graphiti.search = AsyncMock(side_effect=RuntimeError('falkor down'))

    results = await service.search(query='test', project_id='test', causation_id=cid)

    assert results.degraded is True
    rows = await _write_op_rows(write_journal, cid)
    assert len(rows) == 1
    row = rows[0]
    assert row['operation'] == 'search'
    assert row['kind'] == 'read'
    assert row['success'] == 0
    assert 'graphiti' in (row['error'] or '')
    summary = json.loads(row['result_summary'])
    assert summary['degraded'] is True
    assert summary['failed_stores'] == ['graphiti']
    assert summary['size_unit'] == 'chars'
    assert 'results' in summary


@pytest.mark.asyncio
async def test_a_cancelled_search_journals_one_failed_read_row(service, write_journal):
    cid = str(uuid.uuid4())

    await _cancel_once_in_flight(service, 'graphiti', 'search', service.search(
        query='test', project_id='test', causation_id=cid,
    ))

    rows = await _write_op_rows(write_journal, cid)
    assert len(rows) == 1
    assert rows[0]['operation'] == 'search'
    assert rows[0]['kind'] == 'read'
    assert rows[0]['success'] == 0
    assert 'CancelledError' in (rows[0]['error'] or '')


@pytest.mark.asyncio
async def test_a_search_without_causation_journals_nothing(service, write_journal):
    service.graphiti.search = AsyncMock(side_effect=RuntimeError('falkor down'))

    results = await service.search(query='test', project_id='test')

    assert results.degraded is True
    assert await write_journal.get_stored_ops_since('2000-01-01T00:00:00') == []


# ── row 8: the queue executors over a real DurableWriteQueue ──────────


class TerminalSignallingJournal(WriteJournal):
    """A real WriteJournal that announces each write_op's terminal write-back once it lands."""

    def __init__(self, path) -> None:
        super().__init__(path)
        self._terminal: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)

    async def record_terminal_outcome(
        self, *, write_op_id: str, terminal_status: str, terminal_error: str | None = None,
    ) -> bool:
        recorded = await super().record_terminal_outcome(
            write_op_id=write_op_id,
            terminal_status=terminal_status,
            terminal_error=terminal_error,
        )
        self._terminal[write_op_id].set()
        return recorded

    async def terminal_row(self, write_op_id: str) -> dict:
        """The write_op row, once the queue has written its terminal outcome back."""
        await self._terminal[write_op_id].wait()
        row = await self.get_write_op(write_op_id)
        assert row is not None, write_op_id
        return row


class DeadLetterAlarms:
    """Records each dead-letter alarm; the service emits them from a worker thread."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.raised: list[dict] = []
        self._loop = loop
        self._first = asyncio.Event()

    def emit(self, *_args, **kwargs) -> None:
        self.raised.append(kwargs)
        self._loop.call_soon_threadsafe(self._first.set)

    async def first(self) -> list[dict]:
        await self._first.wait()
        return self.raised


@pytest_asyncio.fixture
async def terminal_journal(tmp_path):
    journal = TerminalSignallingJournal(tmp_path / 'wj_terminal')
    await journal.initialize()
    yield journal
    await journal.close()


@pytest_asyncio.fixture
async def dead_letter_alarms(monkeypatch) -> DeadLetterAlarms:
    alarms = DeadLetterAlarms(asyncio.get_running_loop())
    monkeypatch.setattr(dead_letter_escalator, 'emit_dead_letter_escalation', alarms.emit)
    return alarms


@pytest_asyncio.fixture
async def started_service(
    build_memory_service, mock_config, terminal_journal, dead_letter_alarms, tmp_path,
):
    """A started MemoryService draining a real DurableWriteQueue into a real WriteJournal.

    Its retries back off by zero seconds, so a retried row is claimable again at once.
    """
    config = mock_config.model_copy(update={
        'queue': mock_config.queue.model_copy(update={'retry_base_seconds': 0.0}),
    })
    svc = build_memory_service(
        config, write_journal=terminal_journal, known_projects={'test': str(tmp_path)},
        **mock_memory_backends(),
    )
    svc.classifier.classify = AsyncMock(return_value=ClassificationResult(
        primary=MemoryCategory.preferences_and_norms, confidence=0.95,
    ))
    try:
        await svc.initialize()
        await svc.start()
        yield svc
    finally:
        await svc.close()


def _extracted_fact(cid: str) -> QueuedMem0Fact:
    return QueuedMem0Fact.extracted(
        envelope(group_id='mem0_test', causation_id=cid),
        fact_text='Always use type hints in Python',
        temporal_context=None,
        unverified_claim=False,
    )


@pytest.mark.asyncio
async def test_a_retried_fact_journals_one_row_under_its_carried_id(
    started_service, terminal_journal,
):
    cid = str(uuid.uuid4())
    started_service.mem0.add = AsyncMock(side_effect=[
        RuntimeError('qdrant down'),
        RuntimeError('qdrant down'),
        {'results': [{'id': 'm1'}]},
    ])
    fact = _extracted_fact(cid)
    write_op_id = fact.envelope.write_op_id
    assert write_op_id

    await started_service.durable_queue.enqueue(fact)

    row = await terminal_journal.terminal_row(write_op_id)
    assert row['terminal_status'] == 'completed'
    rows = await _write_op_rows(terminal_journal, cid)
    assert [row['id'] for row in rows] == [write_op_id]
    assert rows[0]['operation'] == 'add_memory'
    assert rows[0]['provenance'] == 'derived'
    assert rows[0]['success'] == 1
    backend_rows = await terminal_journal.get_backend_ops_for_write_op(write_op_id)
    assert [row['success'] for row in backend_rows] == [0, 0, 1]


@pytest.mark.asyncio
async def test_a_fact_dead_before_its_executor_logged_leaves_an_operation_null_stub(
    started_service, terminal_journal, dead_letter_alarms,
):
    started_service.classifier.classify = AsyncMock(
        side_effect=RuntimeError('classifier down'),
    )
    fact = _extracted_fact(str(uuid.uuid4()))
    write_op_id = fact.envelope.write_op_id
    assert write_op_id

    await started_service.durable_queue.enqueue(fact)

    row = await terminal_journal.terminal_row(write_op_id)
    assert row['terminal_status'] == 'dead'
    assert row['operation'] is None
    assert row['source'] == 'durable_queue'
    alarms = await dead_letter_alarms.first()
    assert [alarm['write_op_id'] for alarm in alarms] == [write_op_id]


@pytest.mark.asyncio
async def test_a_failed_mem0_add_row_lives_under_its_carried_id(
    started_service, terminal_journal,
):
    started_service.mem0.add = AsyncMock(side_effect=RuntimeError('qdrant down'))

    await started_service.durable_queue.enqueue(queued('mem0_add', {
        'content': 'a fact that never lands',
        'project_id': 'test',
        '_write_op_id': 'W-mem0',
        'metadata': {'category': 'preferences_and_norms'},
    }))

    row = await terminal_journal.terminal_row('W-mem0')
    assert row['terminal_status'] == 'dead'
    assert row['operation'] == 'add_memory'
    assert row['success'] == 0
    journaled = await terminal_journal.get_stored_ops_since('2000-01-01T00:00:00')
    assert [op['id'] for op in journaled] == ['W-mem0']
