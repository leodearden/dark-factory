"""Tests for the token-budget context assembler."""

import asyncio
import itertools
import json
import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from _clip_assertions import assert_elided
from _out_of_band_task_writes import write_task_out_of_band

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import ReconciliationConfig, TaskmasterConfig
from fused_memory.models.memory import MemoryCategory, MemoryResult, SourceStore
from fused_memory.models.reconciliation import (
    ContextFetchFailure,
    ContextItem,
    EventSource,
    EventType,
    ReconciliationEvent,
)
from fused_memory.reconciliation.context_assembler import (
    ContextAssembler,
    _format_task,  # Intentional private-API coupling: targeted unit coverage of
    #                the display_id parameter that the integration tests alone
    #                cannot isolate as cleanly.
    estimate_tokens,
    format_event,
)
from fused_memory.reconciliation.stage1_payload_format import format_context_items


def _make_event(
    event_type: EventType = EventType.memory_added,
    project_id: str = 'test-project',
    payload: dict | None = None,
    timestamp: datetime | None = None,
) -> ReconciliationEvent:
    return ReconciliationEvent(
        id=str(uuid.uuid4()),
        type=event_type,
        source=EventSource.agent,
        project_id=project_id,
        timestamp=timestamp or datetime.now(UTC),
        payload=payload or {},
    )


def _make_memory_result(
    content: str = 'test memory',
    source: SourceStore = SourceStore.mem0,
    category: MemoryCategory = MemoryCategory.observations_and_summaries,
) -> MemoryResult:
    return MemoryResult(
        id=str(uuid.uuid4()),
        content=content,
        source_store=source,
        category=category,
        relevance_score=0.8,
    )


def _make_config(**overrides: int) -> ReconciliationConfig:
    return ReconciliationConfig.model_validate(overrides)


@pytest_asyncio.fixture
async def mock_memory():
    svc = AsyncMock()
    svc.search = AsyncMock(return_value=[])
    return svc


@pytest_asyncio.fixture
async def mock_taskmaster():
    tm = AsyncMock()
    tm.get_task = AsyncMock(return_value={})
    return tm


def _make_assembler(
    memory_service=None,
    taskmaster=None,
    config=None,
    project_root='/test',
    known_projects=None,
):
    return ContextAssembler(
        memory_service=memory_service or AsyncMock(search=AsyncMock(return_value=[])),
        taskmaster=taskmaster,
        config=config or _make_config(),
        project_root=project_root,
        known_projects={'test-project': project_root} if known_projects is None else known_projects,
    )


# ── estimate_tokens / format_event ─────────────────────────────────


def test_estimate_tokens():
    assert estimate_tokens('') == 0
    assert estimate_tokens('a' * 100) == 25
    assert estimate_tokens('a' * 4) == 1


def test_format_event():
    event = _make_event(payload={'task_id': '42'})
    formatted = format_event(event)
    assert '[memory_added]' in formatted
    assert '"task_id": "42"' in formatted


# ── ContextItem ─────────────────────────────────────────────────────


def test_context_item_auto_token_estimate():
    item = ContextItem(id='x', source='mem0', formatted='a' * 100)
    assert item.token_estimate == 25


def test_context_item_explicit_token_estimate():
    item = ContextItem(id='x', source='mem0', formatted='a' * 100, token_estimate=50)
    assert item.token_estimate == 50


# ── assemble() — budget control ─────────────────────────────────────


@pytest.mark.asyncio
async def test_budget_stops_accumulation(mock_memory):
    """Assembler stops adding events when budget is reached."""
    config = _make_config(token_budget=1_450)  # overhead (1400) + room for ~1 event (~50 tokens)
    assembler = _make_assembler(memory_service=mock_memory, config=config)

    events = [_make_event(payload={'content_preview': f'content {i}'}) for i in range(10)]

    result = await assembler.assemble(events, 'test-project')

    assert len(result.events) < len(events)
    assert result.events_remaining > 0
    assert result.total_tokens <= 1_600


@pytest.mark.asyncio
@pytest.mark.parametrize('token_budget', [1_450, ReconciliationConfig().token_budget])
async def test_payload_states_the_budget_it_was_assembled_under(mock_memory, token_budget):
    """Both the budget-stopped path and the all-fit path carry the budget value."""
    config = _make_config(token_budget=token_budget)
    assembler = _make_assembler(memory_service=mock_memory, config=config)
    events = [_make_event(payload={'content_preview': f'content {i}'}) for i in range(10)]

    result = await assembler.assemble(events, 'test-project')

    assert result.token_budget == token_budget
    assert (result.events_remaining > 0) == (token_budget == 1_450)


@pytest.mark.asyncio
async def test_all_events_fit_when_under_budget(mock_memory):
    """When total tokens < budget, all events are included."""
    assembler = _make_assembler(memory_service=mock_memory, config=_make_config())

    events = [_make_event() for _ in range(5)]

    result = await assembler.assemble(events, 'test-project')

    assert len(result.events) == 5
    assert result.events_remaining == 0


@pytest.mark.asyncio
async def test_empty_events():
    """Empty event list returns empty payload."""
    assembler = _make_assembler()

    result = await assembler.assemble([], 'test-project')

    assert len(result.events) == 0
    assert len(result.context_items) == 0
    assert result.events_remaining == 0


# ── Context deduplication ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_context_deduplication(mock_memory):
    """Same context item from multiple events is counted once."""
    shared_result = _make_memory_result(content='shared memory')

    # Both events return the same memory result
    mock_memory.search = AsyncMock(return_value=[shared_result])

    assembler = _make_assembler(memory_service=mock_memory)
    events = [
        _make_event(payload={'content_preview': 'event 1'}),
        _make_event(payload={'content_preview': 'event 2'}),
    ]

    result = await assembler.assemble(events, 'test-project')

    assert len(result.events) == 2
    # The shared result should appear only once in context_items
    assert len(result.context_items) == 1
    assert shared_result.id in result.context_items


# ── Per-event-type dispatch ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_memory_added_searches_by_preview(mock_memory):
    """memory_added events trigger search with content_preview."""
    mock_memory.search = AsyncMock(return_value=[_make_memory_result()])

    assembler = _make_assembler(memory_service=mock_memory)
    events = [
        _make_event(
            event_type=EventType.memory_added,
            payload={
                'content_preview': 'decision about auth',
                'category': 'decisions_and_rationale',
            },
        ),
    ]

    await assembler.assemble(events, 'test-project')

    mock_memory.search.assert_called_once()
    call_kwargs = mock_memory.search.call_args
    assert (
        call_kwargs.kwargs.get('query') == 'decision about auth'
        or call_kwargs[1].get('query') == 'decision about auth'
    )


@pytest.mark.asyncio
async def test_task_status_changed_fetches_task(mock_memory, mock_taskmaster):
    """task_status_changed events fetch the task and search memory hints."""
    mock_taskmaster.get_task = AsyncMock(
        return_value={
            'id': '42',
            'title': 'Implement auth',
            'status': 'done',
            'dependencies': [],
            'metadata': {
                'memory_hints': {
                    'queries': ['auth implementation decisions'],
                    'entities': ['AuthService'],
                },
            },
        }
    )
    mock_memory.search = AsyncMock(return_value=[_make_memory_result()])

    assembler = _make_assembler(
        memory_service=mock_memory,
        taskmaster=mock_taskmaster,
    )
    events = [
        _make_event(
            event_type=EventType.task_status_changed,
            payload={'task_id': '42', 'old_status': 'in-progress', 'new_status': 'done'},
        ),
    ]

    result = await assembler.assemble(events, 'test-project')

    mock_taskmaster.get_task.assert_called_once()
    # Should have task context + memory hint search results
    assert 'task:42' in result.context_items
    # Search called for the hint query
    assert mock_memory.search.call_count >= 1


@pytest.mark.asyncio
async def test_memory_deleted_searches_references(mock_memory):
    """memory_deleted events search for references to the deleted memory."""
    mock_memory.search = AsyncMock(return_value=[])

    assembler = _make_assembler(memory_service=mock_memory)
    events = [
        _make_event(
            event_type=EventType.memory_deleted,
            payload={'memory_id': 'mem-123', 'store': 'mem0'},
        ),
    ]

    await assembler.assemble(events, 'test-project')

    mock_memory.search.assert_called_once()
    call_args = mock_memory.search.call_args
    query = call_args.kwargs.get('query') or call_args[1].get('query') or call_args[0][0]
    assert 'mem-123' in query


@pytest.mark.asyncio
async def test_episode_added_searches_by_preview(mock_memory):
    """episode_added events search for related entities."""
    mock_memory.search = AsyncMock(return_value=[])

    assembler = _make_assembler(memory_service=mock_memory)
    events = [
        _make_event(
            event_type=EventType.episode_added,
            payload={'content_preview': 'refactored the auth module'},
        ),
    ]

    await assembler.assemble(events, 'test-project')

    mock_memory.search.assert_called_once()


# ── Context fetch failure ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_context_fetch_failure_includes_event(mock_memory):
    """Failed context fetch still includes the event (degrades to event-only)."""
    mock_memory.search = AsyncMock(side_effect=RuntimeError('search failed'))

    assembler = _make_assembler(memory_service=mock_memory)
    events = [
        _make_event(payload={'content_preview': 'something'}),
    ]

    result = await assembler.assemble(events, 'test-project')

    assert len(result.events) == 1
    assert len(result.context_items) == 0


# ── Batch processing ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_batch_processing(mock_memory):
    """Events are processed in batches of context_fetch_batch_size."""
    call_count = 0

    async def counting_search(**kwargs):
        nonlocal call_count
        call_count += 1
        return []

    mock_memory.search = counting_search

    config = _make_config(context_fetch_batch_size=3)
    assembler = _make_assembler(memory_service=mock_memory, config=config)

    events = [_make_event(payload={'content_preview': f'event {i}'}) for i in range(7)]

    result = await assembler.assemble(events, 'test-project')

    assert len(result.events) == 7
    assert call_count == 7  # one search per event


@pytest.mark.asyncio
async def test_task_event_without_taskmaster(mock_memory):
    """Task events with no taskmaster client return no context."""
    assembler = _make_assembler(memory_service=mock_memory, taskmaster=None)

    events = [
        _make_event(
            event_type=EventType.task_status_changed,
            payload={'task_id': '42', 'old_status': 'pending', 'new_status': 'done'},
        ),
    ]

    result = await assembler.assemble(events, 'test-project')

    assert len(result.events) == 1
    assert len(result.context_items) == 0


@pytest.mark.asyncio
async def test_memory_added_without_preview(mock_memory):
    """memory_added with no content_preview returns no context."""
    assembler = _make_assembler(memory_service=mock_memory)

    events = [
        _make_event(
            event_type=EventType.memory_added,
            payload={'category': 'observations_and_summaries'},
        ),
    ]

    result = await assembler.assemble(events, 'test-project')

    assert len(result.events) == 1
    assert len(result.context_items) == 0
    mock_memory.search.assert_not_called()


@pytest.mark.asyncio
async def test_first_event_always_included_even_if_over_budget(mock_memory):
    """At least one event is included even if it exceeds the budget."""
    # Very small context items so the event itself is what matters
    big_results = [_make_memory_result(content='x' * 2000) for _ in range(5)]
    mock_memory.search = AsyncMock(return_value=big_results)

    # Budget barely above fixed overhead
    config = _make_config(token_budget=1_500)
    assembler = _make_assembler(memory_service=mock_memory, config=config)

    events = [
        _make_event(payload={'content_preview': 'something'}),
        _make_event(payload={'content_preview': 'something else'}),
    ]

    result = await assembler.assemble(events, 'test-project')

    # First event should be included even though it blows the budget
    assert len(result.events) >= 1
    # Second event should not be (budget already exceeded)
    assert result.events_remaining >= 1


# ---------------------------------------------------------------------------
# task-512: CancelledError must propagate out of assemble(), not be swallowed
# ---------------------------------------------------------------------------


class TestContextAssemblerCancellation:
    """CancelledError raised inside gather must propagate, not be silently captured.

    asyncio.gather(return_exceptions=True) captures *all* BaseException subclasses as
    result values — including asyncio.CancelledError, which is a BaseException but NOT
    an Exception in Python 3.8+.  The buggy guard ``isinstance(ctx_result, BaseException)``
    therefore treats cancellation signals as ordinary per-event failures and converts them
    into empty context lists (``ctx_result = []``), silently swallowing the shutdown signal
    and letting assemble() return a normal payload instead of propagating the cancel.

    The fix uses the shared 'two-tier check' via propagate_cancellations
    (fused_memory.utils.async_utils), the same Pass 1 guard used by all
    gather(return_exceptions=True) callsites in this codebase.

    Two passes:
      - Pass 1 (propagate_cancellations): re-raise any value that is a BaseException
        but NOT an Exception (CancelledError, KeyboardInterrupt, SystemExit).
      - Pass 2 (accumulation): the per-event zip loop uses ``isinstance(ctx_result, Exception)``
        so only application-level failures degrade to empty context.
    """

    @pytest.mark.asyncio
    async def test_cancelled_error_propagates_from_context_fetch(self, mock_memory):
        """CancelledError raised by memory.search must propagate out of assemble().

        The production path:
          mock_memory.search raises CancelledError
          → _ctx_memory_added calls self.memory.search → CancelledError propagates
          → _fetch_context does not catch it
          → asyncio.gather(return_exceptions=True) captures it as a value in batch_contexts
          → the buggy ``isinstance(ctx_result, BaseException)`` guard converts it to []
            (current behaviour: assemble() returns normally — test DID NOT RAISE)
          → the fixed propagation pass detects it and re-raises → pytest.raises passes.
        """
        mock_memory.search = AsyncMock(side_effect=asyncio.CancelledError())
        assembler = _make_assembler(memory_service=mock_memory)

        events = [
            _make_event(
                event_type=EventType.memory_added,
                payload={'content_preview': 'some content'},
            ),
        ]

        with pytest.raises(asyncio.CancelledError):
            await assembler.assemble(events, 'test-project')

    @pytest.mark.asyncio
    async def test_cancelled_error_propagates_alongside_exception(self, mock_memory):
        """CancelledError must take precedence over per-event RuntimeErrors in the same batch.

        When gather(return_exceptions=True) returns a mix of Exception subclasses and
        CancelledError, the propagation pass (which runs before per-event accumulation)
        must still re-raise the CancelledError even if a RuntimeError appears first in
        the results list. This guards against a regression where someone reorders the
        guard branches and accidentally promotes RuntimeError accounting before the
        cancellation check.

        Patches assembler._fetch_context via patch.object to emit a RuntimeError for
        event_one and a CancelledError for event_two, forcing the exact mix into
        batch_contexts (in deterministic slot order, since gather preserves input-order
        in its result list regardless of scheduling) that the propagation pass must
        handle correctly.

        Sister test: TestRebuildEntitySummariesCancellation::
            test_cancelled_error_propagates_alongside_other_errors
        """
        call_count = 0

        async def patched_fetch_context(event, project_id):
            nonlocal call_count
            call_count += 1
            if event.payload['content_preview'] == 'event one':
                raise RuntimeError('per-event failure')
            raise asyncio.CancelledError()

        assembler = _make_assembler(memory_service=mock_memory)

        with patch.object(assembler, '_fetch_context', new=patched_fetch_context):
            events = [
                _make_event(
                    event_type=EventType.memory_added,
                    payload={'content_preview': 'event one'},
                ),
                _make_event(
                    event_type=EventType.memory_added,
                    payload={'content_preview': 'event two'},
                ),
            ]

            with pytest.raises(asyncio.CancelledError):
                await assembler.assemble(events, 'test-project')
            assert call_count == 2, (
                'mixed-batch scenario requires both tasks to dispatch — '
                'the RuntimeError/CancelledError ordering premise was not exercised'
            )

    @pytest.mark.asyncio
    async def test_exception_only_batch_does_not_propagate(self, mock_memory):
        """Plain RuntimeErrors must be caught by Pass 2, not re-raised by Pass 1.

        Task 575 — guards the ``and not isinstance(ctx_result, Exception)`` clause
        in the Pass 1 propagation check (context_assembler.py:134).  If that clause
        were dropped (or the check widened to bare ``isinstance(ctx_result,
        BaseException)``), a RuntimeError would be re-raised by Pass 1 instead of
        being swallowed by Pass 2 and degraded to an event-only entry.

        Directly patches assembler._fetch_context so the RuntimeError lands in
        batch_contexts exactly as the Pass 1 guard sees it.  assemble() must return
        normally with all events present in degraded event-only mode and no context
        items.
        """
        call_count = 0

        async def patched_fetch_context(event, project_id):
            nonlocal call_count
            call_count += 1
            raise RuntimeError('per-event failure')

        assembler = _make_assembler(memory_service=mock_memory)

        events = [
            _make_event(
                event_type=EventType.memory_added,
                payload={'content_preview': f'event {i}'},
            )
            for i in range(3)
        ]

        with patch.object(assembler, '_fetch_context', new=patched_fetch_context):
            result = await assembler.assemble(events, 'test-project')

        assert len(result.events) == 3, 'all events must appear in degraded event-only payload'
        assert len(result.context_items) == 0, 'no context items expected when every fetch fails'
        assert call_count == 3, 'patched _fetch_context must be called once per event'

    @pytest.mark.asyncio
    async def test_cancelled_error_propagates_from_second_batch(self, mock_memory):
        """CancelledError raised on the second batch iteration must still propagate.

        Task 575 — guards the while-loop structure in assemble()
        (context_assembler.py:113-166).  The Pass 1 propagation check runs inside
        the loop body on every iteration; this test forces two loop iterations and
        verifies that Pass 1 fires on the second one.  A regression such as an
        early-continue that skips the propagation check on subsequent iterations
        would cause assemble() to return normally instead of raising.

        Uses context_fetch_batch_size=10 with 12 events so that the first batch
        (calls 1-10) succeeds and the CancelledError is raised on call 11 — the
        first call of the second batch.

        Sister test: test_cancelled_error_propagates_from_context_fetch (single-batch
        variant) and test_cancelled_error_propagates_alongside_exception (mixed-batch
        variant in the first batch).
        """
        call_count = 0

        async def patched_fetch_context(event, project_id):
            nonlocal call_count
            call_count += 1
            if call_count >= 11:
                raise asyncio.CancelledError()
            return []

        config = _make_config(context_fetch_batch_size=10)
        assembler = _make_assembler(memory_service=mock_memory, config=config)

        events = [
            _make_event(
                event_type=EventType.memory_added,
                payload={'content_preview': f'event {i}'},
            )
            for i in range(12)
        ]

        with (
            patch.object(assembler, '_fetch_context', new=patched_fetch_context),
            pytest.raises(asyncio.CancelledError),
        ):
            await assembler.assemble(events, 'test-project')

        assert call_count >= 11, (
            'first batch (calls 1-10) must complete before the second batch '
            'dispatches and triggers the CancelledError on call 11'
        )

    @pytest.mark.asyncio
    async def test_pass2_guard_narrowed_to_exception(self, mock_memory):
        """Pass 2 guard must use isinstance(ctx_result, Exception), not BaseException.

        Defense-in-depth test: injects a KeyboardInterrupt() instance directly into
        batch_contexts by patching gather_collect (fused_memory.utils.async_utils) to
        return it as a value directly (avoiding the asyncio task re-raise that would
        occur if a coroutine actually raised it). This bypasses gather_collect's own
        internal Pass 1 (propagate_cancellations) check, so Pass 2 in assemble() sees
        the bare BaseException value directly.

        With the old ``isinstance(ctx_result, BaseException)`` guard,
        KeyboardInterrupt() IS caught and degraded to [] — assemble() returns normally.
        With the narrowed ``isinstance(ctx_result, Exception)`` guard, KeyboardInterrupt()
        is NOT caught and falls through to the list comprehension
        ``[item for item in ctx_result ...]``, causing
        ``TypeError: 'KeyboardInterrupt' object is not iterable``.

        This test would FAIL with the old ``isinstance(ctx_result, BaseException)`` guard
        (assemble() would return normally) and PASSES with the narrowed
        ``isinstance(ctx_result, Exception)`` guard.

        Sister test: test_exception_only_batch_does_not_propagate — verifies that real
        Exception subclasses ARE caught by Pass 2 and degraded gracefully.
        """
        assembler = _make_assembler(memory_service=mock_memory)
        events = [
            _make_event(
                event_type=EventType.memory_added,
                payload={'content_preview': 'some content'},
            ),
        ]

        async def _mock_gather_collect(coros):
            # Return KeyboardInterrupt() as a value — bypasses asyncio task re-raise.
            # Close any coroutines passed in so they don't trigger
            # "coroutine was never awaited" RuntimeWarnings at GC time.
            for coro in coros:
                if hasattr(coro, 'close'):
                    coro.close()
            return [KeyboardInterrupt()]

        with (
            patch(
                'fused_memory.reconciliation.context_assembler.gather_collect',
                new=_mock_gather_collect,
            ),
            pytest.raises(TypeError),
        ):
            await assembler.assemble(events, 'test-project')


# ── _format_task display_id ──────────────────────────────────────────


def test_format_task_display_id_overrides_bare_int_id():
    """When display_id='450.2' is passed, output uses qualified ID not bare int."""
    task = {
        'id': 2,
        'title': 'Fix subtask',
        'status': 'in-progress',
        'dependencies': [],
    }
    result = _format_task(task, display_id='450.2')
    assert '[task:450.2]' in result
    assert '[task:2]' not in result


def test_format_task_no_display_id_uses_task_id_field():
    """Without display_id, output uses task.get('id') — backward-compatible."""
    task = {
        'id': '42',
        'title': 'Top-level task',
        'status': 'done',
        'dependencies': [1, 3],
    }
    result = _format_task(task)
    assert '[task:42]' in result


def _desc_line(rendered: str) -> str:
    return next(line for line in rendered.splitlines() if line.startswith('  desc: '))


def _task_with_description(desc: str) -> dict:
    return {'id': '7', 'title': 'T', 'status': 'done', 'dependencies': [], 'description': desc}


def _memory_body(formatted: str) -> str:
    return formatted.split('): ', 1)[1]


def test_format_task_discloses_a_clipped_description():
    desc = 'd' * 10_000

    line = _desc_line(_format_task(_task_with_description(desc)))

    assert_elided(line.removeprefix('  desc: '), desc)


def test_format_task_leaves_a_short_description_unmarked():
    desc = 'a short description'

    assert _desc_line(_format_task(_task_with_description(desc))) == f'  desc: {desc}'


async def _memory_context(mock_memory, body: str) -> str:
    memory = _make_memory_result(content=body)
    mock_memory.search = AsyncMock(return_value=[memory])
    assembler = _make_assembler(memory_service=mock_memory)
    events = [_make_event(payload={'content_preview': 'anything'})]

    result = await assembler.assemble(events, 'test-project')

    return _memory_body(result.context_items[memory.id].formatted)


@pytest.mark.asyncio
async def test_memory_context_discloses_a_clipped_body(mock_memory):
    body = 'm' * 10_000

    assert_elided(await _memory_context(mock_memory, body), body)


@pytest.mark.asyncio
async def test_memory_context_leaves_a_short_body_unmarked(mock_memory):
    assert await _memory_context(mock_memory, 'a short memory') == 'a short memory'


@pytest.mark.asyncio
async def test_assembled_task_context_carries_the_elision_markers(mock_memory, mock_taskmaster):
    """The formatted strings are what Stages 1/2/3 read verbatim, so the marker must reach them."""
    desc = 'x' * 10_000
    mock_taskmaster.get_task = AsyncMock(return_value={
        **_task_with_description(desc),
        'id': '42',
        'metadata': {'memory_hints': {'queries': ['long hint']}},
    })
    hinted = _make_memory_result(content='y' * 10_000)
    mock_memory.search = AsyncMock(return_value=[hinted])
    assembler = _make_assembler(memory_service=mock_memory, taskmaster=mock_taskmaster)
    events = [_make_event(
        event_type=EventType.task_status_changed,
        payload={'task_id': '42', 'old_status': 'in-progress', 'new_status': 'done'},
    )]

    result = await assembler.assemble(events, 'test-project')

    task_line = _desc_line(result.context_items['task:42'].formatted)
    assert_elided(task_line.removeprefix('  desc: '), desc)
    assert_elided(_memory_body(result.context_items[hinted.id].formatted), hinted.content)


@pytest.mark.asyncio
async def test_assembled_context_renders_typical_long_records_whole(mock_memory, mock_taskmaster):
    """A description just above the measured p90 and a memory body at the dark_factory p90
    reach the payload whole (plans/recon-evidence-caps-measurement-2026-10.md, M1/M2)."""
    desc = 'd' * 3_800
    mock_taskmaster.get_task = AsyncMock(return_value={
        **_task_with_description(desc),
        'id': '42',
        'metadata': {'memory_hints': {'queries': ['q']}},
    })
    hinted = _make_memory_result(content='m' * 1_950)
    mock_memory.search = AsyncMock(return_value=[hinted])
    assembler = _make_assembler(memory_service=mock_memory, taskmaster=mock_taskmaster)
    events = [_make_event(
        event_type=EventType.task_status_changed,
        payload={'task_id': '42', 'old_status': 'in-progress', 'new_status': 'done'},
    )]

    result = await assembler.assemble(events, 'test-project')

    assert _desc_line(result.context_items['task:42'].formatted) == f'  desc: {desc}'
    assert _memory_body(result.context_items[hinted.id].formatted) == hinted.content


# ── token_budget against a measured backlog chunk ───────────────────
# Inputs measured in plans/recon-evidence-caps-measurement-2026-10.md (M1, M2, M3, M7).

_MEASURED_CHUNK_EVENTS = 268
_MEAN_RENDERED_DESCRIPTION_CHARS = 2_052
_MEAN_RENDERED_MEMORY_CHARS = 763
_CONTENT_PREVIEW_CHARS = 200
_TASKS_PER_BLOCK = 3


def _measured_block(block: int) -> list[ReconciliationEvent]:
    task_ids = [str(_TASKS_PER_BLOCK * block + n) for n in range(_TASKS_PER_BLOCK)]
    return [
        *(_make_event(EventType.task_modified, payload={'task_id': task_ids[n % _TASKS_PER_BLOCK]})
          for n in range(11)),
        *(_make_event(EventType.memory_added, payload={'content_preview': 'p' * _CONTENT_PREVIEW_CHARS})
          for _ in range(7)),
        *(_make_event(EventType.memory_deleted, payload={'memory_id': str(uuid.uuid4())})
          for _ in range(2)),
    ]


def _measured_backlog_chunk() -> list[ReconciliationEvent]:
    blocks = itertools.chain.from_iterable(_measured_block(b) for b in itertools.count())
    return list(itertools.islice(blocks, _MEASURED_CHUNK_EVENTS))


async def _measured_search(*, query: str, **_) -> list[MemoryResult]:
    hits = 1 if query.startswith('memory ') else 4
    return [_make_memory_result(content='b' * _MEAN_RENDERED_MEMORY_CHARS) for _ in range(hits)]


async def _measured_task(*, task_id: str, project_root: str) -> dict:
    return {**_task_with_description('d' * _MEAN_RENDERED_DESCRIPTION_CHARS), 'id': task_id}


_BUDGET_HOMES = {
    'shipped_config_yaml': lambda shipped: shipped.reconciliation,
    'schema_default': lambda _shipped: ReconciliationConfig(),
}


@pytest.mark.asyncio
@pytest.mark.parametrize('budget_home', list(_BUDGET_HOMES.values()), ids=list(_BUDGET_HOMES))
async def test_shipped_budget_holds_a_measured_backlog_chunk(
    budget_home, mock_config, mock_memory, mock_taskmaster,
):
    """token_budget holds the median budget-bound chunk at the per-item caps.

    Raising a per-item cap without the budget, or cutting the budget, narrows
    every backlog chunk and fails here.
    """
    mock_memory.search = AsyncMock(side_effect=_measured_search)
    mock_taskmaster.get_task = AsyncMock(side_effect=_measured_task)
    assembler = _make_assembler(
        memory_service=mock_memory, taskmaster=mock_taskmaster, config=budget_home(mock_config),
    )

    result = await assembler.assemble(_measured_backlog_chunk(), 'test-project')

    assert len(result.events) == _MEASURED_CHUNK_EVENTS, (
        f'only {len(result.events)} of {_MEASURED_CHUNK_EVENTS} measured events fit '
        f'token_budget={result.token_budget}'
    )
    assert result.events_remaining == 0


# ── _ctx_task_event subtask qualification ────────────────────────────


@pytest.mark.asyncio
async def test_ctx_task_event_subtask_uses_qualified_id(mock_memory, mock_taskmaster):
    """_ctx_task_event for subtask event uses qualified task_id as display ID.

    When the event payload carries task_id='450.2' and get_task returns a dict
    with bare id=2, the ContextItem's formatted text must contain '[task:450.2]'
    — not '[task:2]' — so Stage 1 can cross-reference with the Active Task Tree.
    """
    mock_taskmaster.get_task = AsyncMock(
        return_value={
            'id': 2,
            'title': 'Subtask fix',
            'status': 'in-progress',
            'dependencies': [],
            'metadata': {},
        }
    )

    assembler = _make_assembler(
        memory_service=mock_memory,
        taskmaster=mock_taskmaster,
    )
    events = [
        _make_event(
            event_type=EventType.task_status_changed,
            payload={'task_id': '450.2', 'old_status': 'pending', 'new_status': 'in-progress'},
        ),
    ]

    result = await assembler.assemble(events, 'test-project')

    # ContextItem key must be the qualified ID
    assert 'task:450.2' in result.context_items
    # Formatted text must show qualified ID, not bare int
    item = result.context_items['task:450.2']
    assert '[task:450.2]' in item.formatted
    assert '[task:2]' not in item.formatted


# ── subtask qualified-id end-to-end ──────────────────────────────────


@pytest.mark.asyncio
async def test_assemble_subtask_event_qualified_id_end_to_end(
    mock_memory, mock_taskmaster
):
    """End-to-end: assemble() with subtask status-change event emits qualified ID.

    Validates the complete pipeline from event ingestion through payload assembly:
    - Event payload has task_id='450.2'
    - get_task returns a dict with bare id=2
    - Assembled context_items must have key 'task:450.2'
    - That item's formatted text must contain '[task:450.2]', not '[task:2]'

    This is the regression test for the Stage 1 cross-reference gap: Stage 1
    sees '[450.2]' in the Active Task Tree but was seeing '[task:2]' in Related
    Context before this fix.
    """
    mock_taskmaster.get_task = AsyncMock(
        return_value={
            'id': 2,
            'title': 'Wire up auth endpoint',
            'status': 'done',
            'dependencies': [],
            'metadata': {
                'memory_hints': {},
            },
        }
    )
    mock_memory.search = AsyncMock(return_value=[])

    assembler = _make_assembler(
        memory_service=mock_memory,
        taskmaster=mock_taskmaster,
    )

    events = [
        _make_event(
            event_type=EventType.task_status_changed,
            payload={
                'task_id': '450.2',
                'old_status': 'in-progress',
                'new_status': 'done',
            },
        ),
    ]

    result = await assembler.assemble(events, 'test-project')

    # The assembled payload must include the event
    assert len(result.events) == 1

    # The context item key must be the qualified ID from the event payload
    assert 'task:450.2' in result.context_items, (
        f"Expected 'task:450.2' key in context_items, got: {list(result.context_items.keys())}"
    )

    # The formatted text must use the qualified ID, not the bare int from task dict
    item = result.context_items['task:450.2']
    assert '[task:450.2]' in item.formatted, (
        f"Expected '[task:450.2]' in formatted text, got: {item.formatted!r}"
    )
    assert '[task:2]' not in item.formatted, (
        f"Must not contain bare '[task:2]', got: {item.formatted!r}"
    )


# ── Task-1341: hint-query memory.search failure logs WARNING ─────────


@pytest.mark.asyncio
async def test_ctx_task_event_logs_warning_when_memory_search_fails_for_hint_query(
    mock_memory, mock_taskmaster, caplog,
):
    """hint-query path: memory.search failure must be logged, loop continues.

    context_assembler.py:312-313 is currently a bare ``except Exception: pass``
    that swallows failures silently.  This test confirms a WARNING is emitted
    with exc_info when search raises, that the assembler does not raise, and
    that the task-context item is still present (non-hint context preserved).
    """
    import logging

    mock_taskmaster.get_task = AsyncMock(
        return_value={
            'id': '99',
            'title': 'Test task',
            'status': 'pending',
            'dependencies': [],
            'metadata': {
                'memory_hints': {
                    'queries': ['some hint query'],
                },
            },
        }
    )
    # Configure search to raise so the swallow site is exercised.
    mock_memory.search = AsyncMock(side_effect=RuntimeError('mem0 down'))

    assembler = _make_assembler(
        memory_service=mock_memory,
        taskmaster=mock_taskmaster,
    )
    events = [
        _make_event(
            event_type=EventType.task_status_changed,
            payload={'task_id': '99', 'old_status': 'pending', 'new_status': 'in-progress'},
        ),
    ]

    with caplog.at_level(
        logging.WARNING,
        logger='fused_memory.reconciliation.context_assembler',
    ):
        result = await assembler.assemble(events, 'test-project')

    # (a) Assembler does not raise; event is still included.
    assert len(result.events) == 1, 'Expected the event to be included even when hint search fails'
    # (b) Task context item is still present (non-hint enrichment not broken).
    assert 'task:99' in result.context_items, (
        f"Expected 'task:99' in context_items, got: {list(result.context_items.keys())}"
    )
    # (c) At least one WARNING from the assembler's logger mentioning memory.search or hint.
    matching = [
        r for r in caplog.records
        if r.levelno == logging.WARNING
        and r.name == 'fused_memory.reconciliation.context_assembler'
        and ('memory.search' in r.getMessage() or 'hint' in r.getMessage())
    ]
    assert len(matching) >= 1, (
        f'Expected at least 1 WARNING mentioning memory.search or hint, '
        f'got {len(matching)}: {[r.getMessage() for r in caplog.records]}'
    )
    # (d) exc_info carries the RuntimeError (proves exc_info=True was used).
    record = matching[0]
    assert record.exc_info is not None, 'Expected exc_info to be set on the WARNING record'
    assert record.exc_info[0] is RuntimeError, (
        f'Expected exc_info[0] == RuntimeError, got {record.exc_info[0]!r}'
    )


# ── Task-3212: memory_hints executions are journalled ───────────────
#
# Before this change the `for query in queries[:3]` loop in `_ctx_task_event`
# executed real searches and journalled NOTHING, so the entire memory_hints
# read path was invisible to leaf eta's write-after-miss metric (task 3213).
# `source` marks these rows as reconciliation-originated so they are
# distinguishable from the MCP boundary's `mcp_tool` rows.

_HINT_JOURNAL_SOURCE = 'reconciliation_hint'

_LONG_HINT_QUERY = 'auth implementation decisions ' + ('x' * 250)


@pytest_asyncio.fixture
async def hint_journal(tmp_path):
    from fused_memory.services.write_journal import WriteJournal

    j = WriteJournal(tmp_path / 'wj_hints')
    await j.initialize()
    yield j
    await j.close()


def _hint_task(*queries: str, task_id: str = '42') -> dict:
    return {
        'id': task_id,
        'title': 'Implement auth',
        'status': 'done',
        'dependencies': [],
        'metadata': {
            'memory_hints': {
                'queries': list(queries),
                'entities': ['AuthService'],
            },
        },
    }


async def _search_rows(journal) -> list[dict]:
    rows = await journal.get_stored_ops_since('1970-01-01T00:00:00+00:00', limit=500, kind='read')
    return [r for r in rows if r['operation'] == 'search']


async def _assemble_task_event(assembler, task_id: str = '42'):
    return await assembler.assemble(
        [
            _make_event(
                event_type=EventType.task_status_changed,
                payload={'task_id': task_id, 'old_status': 'in-progress', 'new_status': 'done'},
            ),
        ],
        'test-project',
    )


@pytest.mark.asyncio
async def test_hint_execution_journals_one_row_per_query(
    mock_memory, mock_taskmaster, hint_journal,
):
    """(a)+(d) One `write_ops` row per EXECUTED hint query, marked as a recon read."""
    mock_taskmaster.get_task = AsyncMock(
        return_value=_hint_task(_LONG_HINT_QUERY, 'second hint query'),
    )
    mock_memory.search = AsyncMock(
        return_value=[_make_memory_result('first'), _make_memory_result('second')],
    )
    mock_memory.write_journal = hint_journal

    await _assemble_task_event(_make_assembler(
        memory_service=mock_memory, taskmaster=mock_taskmaster,
    ))

    rows = await _search_rows(hint_journal)
    assert len(rows) == 2, (
        'RED: hint execution journals NOTHING today — expected one search row per '
        f'executed hint query (2), got {len(rows)}'
    )
    for row in rows:
        assert row['kind'] == 'read', f"Expected kind='read', got {row['kind']!r}"
        assert row['operation'] == 'search', (
            f"Expected operation='search', got {row['operation']!r}"
        )
        assert row['source'] == _HINT_JOURNAL_SOURCE, (
            'RED: a hint row must be distinguishable from an mcp_tool row; expected '
            f'source={_HINT_JOURNAL_SOURCE!r}, got {row["source"]!r}'
        )
        assert row['project_id'] == 'test-project', (
            f"Expected project_id='test-project', got {row['project_id']!r}"
        )


@pytest.mark.asyncio
async def test_hint_execution_journals_widened_result_summary(
    mock_memory, mock_taskmaster, hint_journal,
):
    """(b) The row carries the SAME widened shape the MCP path emits."""
    from fused_memory.services.read_telemetry import (
        SEARCH_TELEMETRY_SCHEMA_VERSION,
        SEARCH_TELEMETRY_SIZE_UNIT,
    )

    results = [_make_memory_result('alpha content'), _make_memory_result('beta')]
    mock_taskmaster.get_task = AsyncMock(return_value=_hint_task('only hint'))
    mock_memory.search = AsyncMock(return_value=results)
    mock_memory.write_journal = hint_journal

    await _assemble_task_event(_make_assembler(
        memory_service=mock_memory, taskmaster=mock_taskmaster,
    ))

    rows = await _search_rows(hint_journal)
    assert len(rows) == 1, f'RED: expected exactly 1 hint search row, got {len(rows)}'
    summary = json.loads(rows[0]['result_summary'])
    assert summary['schema_version'] == SEARCH_TELEMETRY_SCHEMA_VERSION, (
        'RED: hint rows must carry the versioned telemetry shape'
    )
    assert summary['size_unit'] == SEARCH_TELEMETRY_SIZE_UNIT, (
        f"RED: expected size_unit={SEARCH_TELEMETRY_SIZE_UNIT!r}, got {summary.get('size_unit')!r}"
    )
    assert summary['count'] == 2, f"RED: expected count=2, got {summary.get('count')!r}"
    logged_ids = [entry['id'] for entry in summary['results']]
    assert logged_ids == [r.id for r in results], (
        'RED: leaf eta needs per-result IDs to answer "was the agent SHOWN this?"; '
        f'expected {[r.id for r in results]}, got {logged_ids}'
    )
    assert [entry['content_size'] for entry in summary['results']] == [
        len(r.content) for r in results
    ], 'RED: per-result content sizes missing from the hint row'
    assert all(entry['relevance_score'] == 0.8 for entry in summary['results']), (
        'RED: per-result relevance scores missing from the hint row'
    )


@pytest.mark.asyncio
async def test_degraded_hint_search_is_distinguishable_from_a_genuine_miss(
    mock_memory, mock_taskmaster, hint_journal,
):
    """An empty hint search against a DOWNED store must not look like a real miss.

    This site used to record no degradation at all and pass no `success=`, so a
    hint search that ran while mem0 was down journalled a row byte-identical to
    a healthy search that genuinely found nothing — a wrong answer in the field
    leaf eta reads first, rather than a missing one.
    """
    from fused_memory.services.memory_service import SearchResults

    mock_taskmaster.get_task = AsyncMock(return_value=_hint_task('only hint'))
    mock_memory.search = AsyncMock(
        return_value=SearchResults([], degraded=True, failed_stores=['mem0']),
    )
    mock_memory.write_journal = hint_journal

    await _assemble_task_event(_make_assembler(
        memory_service=mock_memory, taskmaster=mock_taskmaster,
    ))

    rows = await _search_rows(hint_journal)
    assert len(rows) == 1, f'RED: expected exactly 1 hint search row, got {len(rows)}'
    summary = json.loads(rows[0]['result_summary'])
    assert summary['degraded'] is True, (
        f'RED: the hint site records no degradation, got {summary!r}'
    )
    assert summary['failed_stores'] == ['mem0'], (
        f'RED: which store failed is the fact that decides miss-vs-outage. {summary!r}'
    )
    assert rows[0]['success'] == 0, (
        'RED: the hint site defaulted success=True, unlike the other two producers; '
        f'a degraded read is not a successful one. got {rows[0]["success"]!r}'
    )


@pytest.mark.asyncio
async def test_healthy_hint_search_states_it_was_not_degraded(
    mock_memory, mock_taskmaster, hint_journal,
):
    """The other half of the pair: absent is not the same as False."""
    mock_taskmaster.get_task = AsyncMock(return_value=_hint_task('only hint'))
    mock_memory.search = AsyncMock(return_value=[_make_memory_result()])
    mock_memory.write_journal = hint_journal

    await _assemble_task_event(_make_assembler(
        memory_service=mock_memory, taskmaster=mock_taskmaster,
    ))

    rows = await _search_rows(hint_journal)
    summary = json.loads(rows[0]['result_summary'])
    assert summary['degraded'] is False, f'RED: got {summary!r}'
    assert summary['failed_stores'] == [], f'RED: got {summary!r}'
    assert rows[0]['success'] == 1, (
        f'A healthy hint read is still a success, got {rows[0]["success"]!r}'
    )


@pytest.mark.asyncio
async def test_hint_execution_journals_full_query_and_caller_task_id(
    mock_memory, mock_taskmaster, hint_journal,
):
    """(c) `params` carries the UNTRUNCATED hint query and the task id that asked."""
    mock_taskmaster.get_task = AsyncMock(
        return_value=_hint_task(_LONG_HINT_QUERY, task_id='3212'),
    )
    mock_memory.search = AsyncMock(return_value=[_make_memory_result()])
    mock_memory.write_journal = hint_journal

    await _assemble_task_event(
        _make_assembler(memory_service=mock_memory, taskmaster=mock_taskmaster),
        task_id='3212',
    )

    rows = await _search_rows(hint_journal)
    assert len(rows) == 1, f'RED: expected exactly 1 hint search row, got {len(rows)}'
    params = json.loads(rows[0]['params'])
    assert len(_LONG_HINT_QUERY) > 200, 'fixture guard: the query must exceed the old 200-char cap'
    assert params['query'] == _LONG_HINT_QUERY, (
        'RED: the hint query must be journalled in full — a truncated query cannot be '
        'matched against a later write'
    )
    assert params['query_truncated'] is False, (
        'The query bound is disclosed here exactly as it is at the MCP boundary, so a '
        f'consumer never has to guess whether it read a whole query. Got {params!r}'
    )
    assert params['caller_task_id'] == '3212', (
        'RED: the event task id is the one identity in scope at this site; without it '
        f'the row is unattributable. Got {params.get("caller_task_id")!r}'
    )


@pytest.mark.asyncio
async def test_no_hints_writes_no_search_rows(mock_memory, mock_taskmaster, hint_journal):
    """(e) A task without memory_hints executes no searches and journals nothing."""
    mock_taskmaster.get_task = AsyncMock(
        return_value={'id': '42', 'title': 'No hints', 'status': 'done', 'dependencies': []},
    )
    mock_memory.write_journal = hint_journal

    await _assemble_task_event(_make_assembler(
        memory_service=mock_memory, taskmaster=mock_taskmaster,
    ))

    rows = await _search_rows(hint_journal)
    assert rows == [], f'Expected no search rows when memory_hints is absent, got {len(rows)}'


@pytest.mark.asyncio
async def test_hint_execution_survives_journal_failure(mock_memory, mock_taskmaster):
    """(f) A journalling fault must never cost the caller its hint results."""
    hit = _make_memory_result('still returned')
    mock_taskmaster.get_task = AsyncMock(return_value=_hint_task('one hint'))
    mock_memory.search = AsyncMock(return_value=[hit])
    broken = MagicMock()
    broken.log_write_op = AsyncMock(side_effect=RuntimeError('journal down'))
    mock_memory.write_journal = broken

    result = await _assemble_task_event(_make_assembler(
        memory_service=mock_memory, taskmaster=mock_taskmaster,
    ))

    assert len(result.events) == 1, 'Expected the event to assemble despite a journal fault'
    assert 'task:42' in result.context_items, 'Expected the task context item to survive'
    assert hit.id in result.context_items, (
        'RED: the hint ContextItems must survive a journalling fault; journalling is '
        f'telemetry, not the caller\'s result. Got {list(result.context_items.keys())}'
    )
    assert broken.log_write_op.await_count == 1, (
        'Expected the journal write to have actually been attempted'
    )


@pytest.mark.asyncio
async def test_hint_journalling_does_not_lift_the_three_query_cap(
    mock_memory, mock_taskmaster, hint_journal,
):
    """(g) The pre-existing `queries[:3]` cap still bounds executions AND rows."""
    mock_taskmaster.get_task = AsyncMock(
        return_value=_hint_task('q1', 'q2', 'q3', 'q4', 'q5'),
    )
    mock_memory.search = AsyncMock(return_value=[_make_memory_result()])
    mock_memory.write_journal = hint_journal

    await _assemble_task_event(_make_assembler(
        memory_service=mock_memory, taskmaster=mock_taskmaster,
    ))

    rows = await _search_rows(hint_journal)
    assert len(rows) == 3, (
        'RED: journalling must not silently lift the existing queries[:3] cap; '
        f'expected 3 rows for 5 hint queries, got {len(rows)}'
    )
    assert [json.loads(r['params'])['query'] for r in rows] == ['q1', 'q2', 'q3'], (
        'Expected the first three hint queries only'
    )


# ---------------------------------------------------------------------------
# task 5370 (S8-24): a failed context fetch is recorded, not just emptied
# ---------------------------------------------------------------------------


class TestAFailedContextFetchIsRecorded:
    """INV-11: an event whose context could not be fetched is not an event with none.

    The payload still carries the event with empty context (degrade, never
    drop), and names it in ``context_fetch_failures`` so the consumer can tell
    "unknown" from "nothing related".
    """

    @staticmethod
    def _task_event():
        return _make_event(event_type=EventType.task_status_changed, payload={'task_id': '42'})

    @pytest.mark.asyncio
    async def test_a_raising_task_fetch_is_recorded_beside_a_healthy_event(
        self, mock_memory, mock_taskmaster,
    ):
        mock_memory.search = AsyncMock(return_value=[_make_memory_result()])
        mock_taskmaster.get_task = AsyncMock(side_effect=RuntimeError('taskmaster down'))
        healthy = _make_event(payload={'content_preview': 'something'})
        failing = self._task_event()
        assembler = _make_assembler(memory_service=mock_memory, taskmaster=mock_taskmaster)

        result = await assembler.assemble([healthy, failing], 'test-project')

        [failure] = result.context_fetch_failures
        assert isinstance(failure, ContextFetchFailure)
        assert (failure.event_id, failure.event_type) == (failing.id, 'task_status_changed')
        assert 'RuntimeError' in failure.error
        assert [e.id for e in result.events] == [healthy.id, failing.id]
        assert len(result.context_items) == 1

    @pytest.mark.asyncio
    async def test_a_huge_error_body_is_clipped_before_it_reaches_the_prompt(
        self, mock_memory, mock_taskmaster,
    ):
        mock_taskmaster.get_task = AsyncMock(
            side_effect=RuntimeError('stderr: ' + 'x' * 50_000),
        )
        assembler = _make_assembler(memory_service=mock_memory, taskmaster=mock_taskmaster)

        result = await assembler.assemble([self._task_event()], 'test-project')

        [failure] = result.context_fetch_failures
        assert failure.error.startswith('RuntimeError: stderr: ')
        assert len(failure.error) < 500

    @pytest.mark.asyncio
    async def test_a_raising_memory_search_is_recorded(self, mock_memory):
        mock_memory.search = AsyncMock(side_effect=RuntimeError('search failed'))
        event = _make_event(payload={'content_preview': 'something'})
        assembler = _make_assembler(memory_service=mock_memory)

        result = await assembler.assemble([event], 'test-project')

        [failure] = result.context_fetch_failures
        assert (failure.event_id, failure.event_type) == (event.id, 'memory_added')

    @pytest.mark.asyncio
    async def test_every_event_of_an_all_failing_batch_is_recorded(self, mock_memory):
        async def raising_fetch_context(event, project_id):
            raise RuntimeError('per-event failure')

        events = [_make_event(payload={'content_preview': f'event {i}'}) for i in range(3)]
        assembler = _make_assembler(memory_service=mock_memory)

        with patch.object(assembler, '_fetch_context', new=raising_fetch_context):
            result = await assembler.assemble(events, 'test-project')

        assert [f.event_id for f in result.context_fetch_failures] == [e.id for e in events]

    @pytest.mark.asyncio
    async def test_a_healthy_assembly_records_nothing(self, mock_memory, mock_taskmaster):
        mock_memory.search = AsyncMock(return_value=[_make_memory_result()])
        events = [_make_event(payload={'content_preview': 'something'}), self._task_event()]
        assembler = _make_assembler(memory_service=mock_memory, taskmaster=mock_taskmaster)

        result = await assembler.assemble(events, 'test-project')

        assert result.context_fetch_failures == ()

    @pytest.mark.asyncio
    async def test_a_deferred_event_is_not_recorded(self, mock_memory, mock_taskmaster):
        """Only an event in the chunk carries its failure; a deferred one is re-fetched later."""
        mock_memory.search = AsyncMock(
            return_value=[_make_memory_result(content='x' * 2000) for _ in range(5)],
        )
        mock_taskmaster.get_task = AsyncMock(side_effect=RuntimeError('taskmaster down'))
        assembler = _make_assembler(
            memory_service=mock_memory, taskmaster=mock_taskmaster,
            config=_make_config(token_budget=1_500),
        )
        events = [_make_event(payload={'content_preview': 'something'}), self._task_event()]

        result = await assembler.assemble(events, 'test-project')

        assert result.events_remaining == 1, 'the failing event must have been deferred'
        assert result.context_fetch_failures == ()

    @pytest.mark.asyncio
    async def test_an_event_type_with_no_handler_is_not_a_failure(self, mock_memory):
        event = _make_event(event_type=EventType.deferral_restamped)
        assembler = _make_assembler(memory_service=mock_memory)

        result = await assembler.assemble([event], 'test-project')

        assert [e.id for e in result.events] == [event.id]
        assert result.context_fetch_failures == ()



# ── Live task facts block (plans/live-task-facts-at-recall-prd.md B11) ──

LIVE_PROJECT = 'test_project'


@pytest_asyncio.fixture
async def task_store(tmp_path):
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=str(tmp_path)))
    await backend.start()
    try:
        yield backend
    finally:
        await backend.close()


async def _add_task(backend: SqliteTaskBackend, root: str, title: str, *, status: str | None = None) -> str:
    task_id = (await backend.add_task(project_root=root, title=title))['id']
    if status is not None:
        write_task_out_of_band(root, task_id, status=status)
    return task_id


def _searching(*results: MemoryResult) -> AsyncMock:
    return AsyncMock(search=AsyncMock(return_value=list(results)))


def _live_assembler(memory, taskmaster, root: str, known_projects: dict[str, str] | None = None) -> ContextAssembler:
    return ContextAssembler(
        memory_service=memory,
        taskmaster=taskmaster,
        config=_make_config(),
        project_root=root,
        known_projects=known_projects if known_projects is not None else {LIVE_PROJECT: root},
    )


def _block(payload, event: ReconciliationEvent) -> str:
    item = payload.context_items[f'task-facts:{event.id}']
    assert item.source == 'task'
    assert item.formatted.startswith('**Live task status**')
    return item.formatted


class TestLiveTaskFactsBlock:
    @pytest.mark.asyncio
    async def test_a_mentioned_task_gets_its_live_status_and_survives_stage1_formatting(
        self, task_store, tmp_path,
    ):
        root = str(tmp_path / 'proj')
        done = await _add_task(task_store, root, 'Ship the fix', status='done')
        event = _make_event(project_id=LIVE_PROJECT, payload={'content_preview': 'the fix'})
        memory = _searching(_make_memory_result(content=f'Task {done} remains pending'))

        payload = await _live_assembler(memory, task_store, root).assemble([event], LIVE_PROJECT)

        [line] = [ln for ln in _block(payload, event).splitlines() if '(done)' in ln]
        assert f'{done} "Ship the fix" (done)' in line
        assert line in format_context_items(payload.context_items)[0]

    @pytest.mark.asyncio
    async def test_results_naming_no_task_add_no_block(self, task_store, tmp_path):
        root = str(tmp_path / 'proj')
        results = [_make_memory_result(content='Leo prefers small commits') for _ in range(2)]
        event = _make_event(project_id=LIVE_PROJECT, payload={'content_preview': 'commits'})

        payload = await _live_assembler(_searching(*results), task_store, root).assemble([event], LIVE_PROJECT)

        assert set(payload.context_items) == {r.id for r in results}

    @pytest.mark.asyncio
    async def test_a_task_event_gets_one_block_over_all_its_hint_searches(self, task_store, tmp_path):
        root = str(tmp_path / 'proj')
        hinted = await _add_task(task_store, root, 'Hinted task')
        write_task_out_of_band(
            root, hinted, metadata=json.dumps({'memory_hints': {'queries': ['first', 'second']}}),
        )
        mentioned = await _add_task(task_store, root, 'Mentioned task', status='in-progress')
        event = _make_event(
            EventType.task_created, project_id=LIVE_PROJECT, payload={'task_id': hinted},
        )
        memory = _searching(_make_memory_result(content=f'Task {mentioned} still needs review'))

        payload = await _live_assembler(memory, task_store, root).assemble([event], LIVE_PROJECT)

        assert [key for key in payload.context_items if key.startswith('task-facts:')] == [
            f'task-facts:{event.id}',
        ]
        assert f'{mentioned} "Mentioned task" (in-progress)' in _block(payload, event)

    @pytest.mark.asyncio
    async def test_the_registry_reaches_the_read_of_a_foreign_project(self, task_store, tmp_path):
        root = str(tmp_path / 'proj')
        reify_root = str(tmp_path / 'reify')
        cancelled = await _add_task(task_store, reify_root, 'Reify cleanup', status='cancelled')
        event = _make_event(project_id=LIVE_PROJECT, payload={'content_preview': 'reify'})
        memory = _searching(_make_memory_result(content=f'Reify task {cancelled} was cancelled'))
        assembler = _live_assembler(
            memory, task_store, root, known_projects={LIVE_PROJECT: root, 'reify': reify_root},
        )

        payload = await assembler.assemble([event], LIVE_PROJECT)

        assert f'reify:{cancelled} "Reify cleanup" (cancelled)' in _block(payload, event)

    @pytest.mark.asyncio
    async def test_no_task_store_says_it_could_not_check(self, tmp_path):
        root = str(tmp_path / 'proj')
        event = _make_event(project_id=LIVE_PROJECT, payload={'content_preview': 'the fix'})
        memory = _searching(_make_memory_result(content='Task 31 remains pending'))

        payload = await _live_assembler(memory, None, root).assemble([event], LIVE_PROJECT)

        [line] = [ln for ln in _block(payload, event).splitlines() if 'could not check' in ln]
        assert '31' in line
        assert 'no task store configured' in line
