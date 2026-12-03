"""Tests for the ``release_workflow`` MCP tool — Step 6 of zombie-escalation
fix.

The tool is a thin wrapper over ``Harness.cancel_workflow`` /
``Harness.is_workflow_active``.  We exercise it by reaching into the
FastMCP server's tool registry and calling the wrapped function directly,
matching the pattern used by other MCP-tool unit tests in this repo.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _tool_calls import call_tool

# TEST-TIME only import: dark-factory-shared is already a declared workspace
# dependency of escalation/pyproject.toml, so this resolves without adding a new
# production dependency.  Used to DERIVE the park-trigger guard's parameter list
# from the canonical status vocabulary rather than hand-copying it.
from shared.task_statuses import TaskStatus

from escalation.queue import EscalationQueue
from escalation.server import create_server

pytestmark = pytest.mark.medium


class _FakeScheduler:
    """Minimal stand-in for ``Harness.scheduler`` (the park-to-blocked path)."""

    def __init__(self, status: str | None = None) -> None:
        # Default None → no park unless a test sets a status.
        self.get_status = AsyncMock(return_value=status)
        self.set_task_status = AsyncMock()
        # Reconcile-grace stamp.  MagicMock, NOT AsyncMock: the real
        # ``Scheduler.note_workflow_cancelled`` is a plain sync ``def`` and
        # callers invoke it without ``await``.  ``_FakeScheduler`` is a
        # hand-written class (no auto-attribute magic), so without this
        # attribute any path that stamps raises AttributeError.
        self.note_workflow_cancelled = MagicMock()


class _FakeHarness:
    """Minimal stand-in for ``orchestrator.harness.Harness``."""

    def __init__(self, status: str | None = None) -> None:
        self.events: dict[str, asyncio.Event] = {}
        self.scheduler = _FakeScheduler(status)
        # How many ``note_workflow_cancelled`` calls THIS double produced.
        # Lets a test subtract our own stamps from the shared mock's total and
        # attribute the remainder to the tool under test.
        self.cancel_workflow_stamps = 0

    def is_workflow_active(self, task_id: str) -> bool:
        return task_id in self.events

    def cancel_workflow(self, task_id: str) -> bool:
        """Mirrors the real ``Harness.cancel_workflow``, stamping included.

        The stamping asymmetry is the whole reason ``release_workflow`` needs a
        ``not released`` guard, so the double has to reproduce it or the
        no-restamp test passes for the wrong reason:

        - ``event is None`` (no slot) → return False WITHOUT stamping.  The
          real method bails on that arm before it reaches
          ``self.scheduler.note_workflow_cancelled``, which is exactly why an
          orphan park would otherwise land with zero grace.
        - slot present → set the event, stamp, return True.  The real method
          stamps here before returning, so the tool must not stamp again.
        """
        ev = self.events.get(task_id)
        if ev is None:
            return False
        ev.set()
        self.scheduler.note_workflow_cancelled(task_id)
        self.cancel_workflow_stamps += 1
        return True


async def _call_release(server, **kwargs: Any) -> dict[str, Any]:
    return await call_tool(server, 'release_workflow', **kwargs)


# DERIVED from the canonical vocabulary, not hand-copied: the whole point of the
# parametrized guard below is that a future TaskStatus member cannot silently
# slip through ``release_workflow``'s park trigger, and a hardcoded literal list
# would fail exactly that promise the day someone adds one.  ``None`` is
# appended as the read-failure sentinel — ``Scheduler.get_status`` returns None
# on ANY MCP failure, so it is a reachable value of ``cur`` that no enum member
# covers.
_NON_IN_PROGRESS_STATUSES: list[str | None] = [
    s.value for s in TaskStatus if s is not TaskStatus.IN_PROGRESS
] + [None]


@pytest.fixture
def queue(tmp_path: Path) -> EscalationQueue:
    return EscalationQueue(tmp_path / 'esc')


@pytest.mark.asyncio
async def test_no_harness_reports_standalone(queue):
    server = create_server(queue, harness=None)
    result = await _call_release(server, task_id='1', timeout_secs=1)
    assert result['was_active'] is False
    assert result['released'] is False
    assert 'error' in result
    # Every return path must satisfy the documented ``{released, was_active,
    # slot_cleared, parked}`` shape.  Both /unblock skills now tell callers to
    # CONFIRM the park by reading ``parked``; against a standalone server that
    # must yield an explicit None, not a KeyError.
    assert result['parked'] is None
    assert result['slot_cleared'] is False


@pytest.mark.asyncio
async def test_idle_task_returns_immediately(queue):
    harness = _FakeHarness()
    server = create_server(queue, harness=harness)
    result = await _call_release(server, task_id='nope', timeout_secs=1)
    assert result['was_active'] is False
    assert result['released'] is False
    assert result['slot_cleared'] is True


@pytest.mark.asyncio
async def test_active_task_clears_after_event_set(queue):
    harness = _FakeHarness()
    ev = asyncio.Event()
    harness.events['42'] = ev

    # Background task: when cancel_workflow sets the event, simulate the
    # workflow exiting by removing the slot from the harness registry.
    async def _watcher():
        await ev.wait()
        await asyncio.sleep(0.05)
        harness.events.pop('42', None)

    server = create_server(queue, harness=harness)
    asyncio.create_task(_watcher())
    result = await _call_release(server, task_id='42', timeout_secs=2)

    assert result['was_active'] is True
    assert result['released'] is True
    assert result['slot_cleared'] is True


@pytest.mark.asyncio
async def test_active_task_times_out_when_slot_does_not_clear(queue):
    """If the workflow doesn't exit within ``timeout_secs``, ``slot_cleared``
    is reported False — the caller should investigate.
    """
    harness = _FakeHarness()
    harness.events['42'] = asyncio.Event()  # never popped

    server = create_server(queue, harness=harness)
    result = await _call_release(server, task_id='42', timeout_secs=1)

    assert result['was_active'] is True
    assert result['released'] is True
    assert result['slot_cleared'] is False
    # Slot never cleared → must NOT park (parking would race a live workflow).
    harness.scheduler.set_task_status.assert_not_awaited()
    assert result['parked'] is None


@pytest.mark.asyncio
async def test_in_progress_task_parked_as_blocked(queue):
    """Slot clears while the task is still 'in-progress' → parked as 'blocked'.

    This is the /unblock shape: an escalated task whose agent was paused.
    Parking to the reaper-immune 'blocked' state protects the worktree from
    the stranded-in-progress sweep while the human finishes the merge.
    """
    harness = _FakeHarness(status='in-progress')
    ev = asyncio.Event()
    harness.events['42'] = ev

    async def _watcher():
        await ev.wait()
        await asyncio.sleep(0.05)
        harness.events.pop('42', None)

    server = create_server(queue, harness=harness)
    asyncio.create_task(_watcher())
    result = await _call_release(server, task_id='42', timeout_secs=2)

    assert result['slot_cleared'] is True
    assert result['parked'] == 'blocked'
    harness.scheduler.set_task_status.assert_awaited_once_with('42', 'blocked')


@pytest.mark.asyncio
async def test_no_slot_in_progress_task_parked_as_blocked(queue):
    """No live slot + task still 'in-progress' → parked as 'blocked'.

    The ORPHANED shape (reify 5858 / 5069): the orchestrator lane was already
    reaped, so no workflow slot is registered, but the task row is still stuck
    at 'in-progress'.  Left unparked, the scheduler re-dispatched it out from
    under a human mid manual-merge.  ``was_active`` being False is precisely
    the case MOST in need of the reaper-immune hold, not a reason to skip it.
    """
    harness = _FakeHarness(status='in-progress')
    # No slot registered — harness.events stays empty.
    server = create_server(queue, harness=harness)
    result = await _call_release(server, task_id='42', timeout_secs=1)

    assert result['released'] is False
    assert result['was_active'] is False
    assert result['slot_cleared'] is True
    assert result['parked'] == 'blocked'
    harness.scheduler.set_task_status.assert_awaited_once_with('42', 'blocked')


@pytest.mark.asyncio
async def test_no_slot_park_stamps_reaper_grace(queue):
    """The orphan park must open the reconcile grace window itself.

    On the no-slot arm ``Harness.cancel_workflow`` bails on its
    ``event is None`` branch and returns False WITHOUT reaching its
    ``scheduler.note_workflow_cancelled`` call — so a park landed here gets
    ZERO grace, and ``Scheduler._phase_redispatch_stranded_blocked`` (guarded
    by ``workflow_cancel_recent``) flips it straight back to 'pending' within
    one idle tick.  The park would be undone before the human noticed.

    Ordering matters as much as the call: the scheduler tick can observe the
    'blocked' row the instant it is persisted, so the stamp must land BEFORE
    the status write, never after.
    """
    harness = _FakeHarness(status='in-progress')
    # No slot registered — the orphaned arm.
    manager = MagicMock()
    manager.attach_mock(harness.scheduler.note_workflow_cancelled, 'stamp')
    manager.attach_mock(harness.scheduler.set_task_status, 'set_status')

    server = create_server(queue, harness=harness)
    result = await _call_release(server, task_id='42', timeout_secs=1)

    assert result['parked'] == 'blocked'
    # Sync call, NOT awaited — the real Scheduler.note_workflow_cancelled is
    # a plain `def`.
    harness.scheduler.note_workflow_cancelled.assert_called_once_with('42')
    # Attribution: the double stamps on its slot arm (mirroring the real
    # Harness.cancel_workflow) but there is no slot here, so the single stamp
    # above can only have come from the tool itself.
    assert harness.cancel_workflow_stamps == 0
    # Stamp strictly precedes the status write.
    ordering = [c[0] for c in manager.mock_calls]
    assert ordering.index('stamp') < ordering.index('set_status'), (
        f'grace stamp must precede the blocked write, got {ordering!r}'
    )


@pytest.mark.asyncio
async def test_active_slot_park_does_not_restamp_grace(queue):
    """The slot-cancel arm must NOT be re-stamped — explicit non-goal.

    When a slot was live, ``Harness.cancel_workflow`` already stamped the
    grace window before returning True.  Re-stamping after the wait loop would
    re-anchor that window to a later moment, silently extending it by however
    long the caller waited — a real behaviour change to the slot-cancel path
    that task 3724 puts out of scope.  Hence the ``not released`` guard.

    This is the test that fails if the stamp is made unconditional.
    """
    harness = _FakeHarness(status='in-progress')
    ev = asyncio.Event()
    harness.events['42'] = ev

    async def _watcher():
        await ev.wait()
        await asyncio.sleep(0.05)
        harness.events.pop('42', None)

    server = create_server(queue, harness=harness)
    asyncio.create_task(_watcher())
    result = await _call_release(server, task_id='42', timeout_secs=2)

    assert result['was_active'] is True
    assert result['released'] is True
    assert result['parked'] == 'blocked'
    # Exactly one stamp on this arm, and it is ATTRIBUTABLE to cancel_workflow
    # rather than to the tool.  _FakeHarness.cancel_workflow mirrors the real
    # Harness.cancel_workflow — it DOES stamp on the slot arm — and counts its
    # own stamps, so total == self-produced proves the tool contributed zero.
    # Asserting a bare `assert_not_called()` against a non-stamping double
    # would pass for the wrong reason: it would stay green even if the real
    # harness stopped stamping, and the guard's correctness rests entirely on
    # that cross-module contract.
    assert harness.cancel_workflow_stamps == 1, (
        'the double must reproduce the real cancel_workflow slot-arm stamp'
    )
    assert harness.scheduler.note_workflow_cancelled.call_count == 1, (
        'the tool must not re-stamp a window cancel_workflow already anchored'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('status', _NON_IN_PROGRESS_STATUSES)
async def test_no_slot_non_in_progress_status_not_parked(queue, status):
    """The park trigger stays narrow: ONLY 'in-progress' is ever parked.

    Regression guard against widening the guard in ``release_workflow`` from a
    positive ``cur == 'in-progress'`` equality test into anything negative
    (``cur not in TERMINAL_STATUSES`` and friends).  Three statuses in this
    list would be actively harmful to park, and the fourth reason is fail-safe:

    - ``merge-deferred``: derails atomic merge trains.  The group-merge status
      pre-check rejects a train whose members are not all merge-deferred (see
      ``TRAIN_INCOMPLETE_REASON_PREFIX`` in ``orchestrator/merge_queue.py``,
      "Train merge rejected: not all members are merge-deferred"), and
      ``Scheduler._deps_satisfied`` keys its intra-train dependency allowance
      on the literal ``'merge-deferred'``.  Worse, both
      ``_RECONCILE_SWEEP_STATUSES`` and
      ``_WARM_LANE_RECLAIM_PROTECTED_STATUSES`` in ``orchestrator/harness.py``
      protect ``merge-deferred`` while deliberately EXCLUDING ``blocked``, so
      the park would strip the intact worktree the merge worker is promised.
    - ``infra-hold``: the hold has no separate metadata flag — as the
      infra-held resume branch in ``orchestrator/harness.py`` puts it, "the
      status IS the hold".  Parking to ``blocked`` erases it, and with it the
      only signal the RESUME side keys on: ``_cascade_unblock_member`` reaches
      its infra branch via ``is_infra_held``, which tests the status alone, so
      a parked row falls through to the ordinary blocked path and the hold is
      silently forgotten.  (Task 3538 corrected the resume side's own
      rationale — it re-pends rather than writing an undispatchable
      ``in-progress`` — but that only sharpens the point here: the status must
      survive for the resume to fire at all.)
    - ``done`` / ``cancelled``: terminal by decision; never drag them back.
    - ``None``: ``Scheduler.get_status`` returns ``None`` on ANY MCP read
      failure (its docstring says "or None on failure").  The positive
      equality test is exactly what makes a failed read fail SAFE — a
      negative test would park on every transient MCP hiccup.

    The parameter list is DERIVED from ``shared.task_statuses.TaskStatus``
    (see ``_NON_IN_PROGRESS_STATUSES``), so the exhaustiveness claim is
    self-enforcing: adding a 10th member to the closed vocabulary extends this
    guard automatically instead of leaving the new status silently uncovered.

    Cross-file anchors above are cited by SYMBOL, not line number: those files
    drift by 60-115 lines between plan and merge.
    """
    harness = _FakeHarness(status=status)
    # No slot registered — the no-slot arm, same as the orphaned-park test.
    server = create_server(queue, harness=harness)
    result = await _call_release(server, task_id='42', timeout_secs=1)

    assert result['parked'] is None
    harness.scheduler.set_task_status.assert_not_awaited()
    harness.scheduler.note_workflow_cancelled.assert_not_called()


@pytest.mark.asyncio
async def test_live_slot_in_progress_not_parked(queue):
    """A still-live slot is never parked, even at 'in-progress'.

    Pins the ``if not harness.is_workflow_active(task_id):`` guard that fences
    the park block: parking a task whose workflow is still running would race
    that workflow's own status writes.

    Strictly stronger than ``test_active_task_times_out_when_slot_does_not_clear``
    above, which builds ``_FakeHarness()`` with the default ``status=None`` and
    so has its ``parked is None`` satisfied by the get_status-returned-None
    path regardless — it would stay green with the guard deleted.  Seeding
    ``status='in-progress'`` here makes this the first test that genuinely
    fails if the guard is removed.
    """
    harness = _FakeHarness(status='in-progress')
    harness.events['42'] = asyncio.Event()  # registered and NEVER popped

    server = create_server(queue, harness=harness)
    result = await _call_release(server, task_id='42', timeout_secs=1)

    assert result['slot_cleared'] is False
    assert result['parked'] is None
    harness.scheduler.set_task_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_slot_dispatched_during_status_read_not_parked(queue):
    """A slot that appears WHILE get_status is awaited must abort the park.

    ``harness.scheduler.get_status`` is an MCP round-trip that yields the event
    loop, and the Harness runs on that same loop, so the scheduler can dispatch
    ``task_id`` in the gap between the liveness guard and the status write —
    ``_run_slot`` registers the cancel event (and calls
    ``scheduler.clear_workflow_cancel``, which would wipe the grace stamp we
    just wrote).  Without a re-check the tool writes 'blocked' out from under a
    now-live agent and still reports ``slot_cleared: True, parked: 'blocked'``,
    which both /unblock skills read as "you now own the task".

    The no-slot arm makes this materially more likely than before: a task with
    no slot is precisely the one the scheduler is free to dispatch on its next
    tick, and before this change that arm returned early and never wrote.
    """
    harness = _FakeHarness(status='in-progress')
    # No slot at call time — the orphaned arm.

    async def _dispatch_mid_read(_task_id: str) -> str:
        # The scheduler wins the race: a slot is registered while the tool is
        # awaiting the status read.
        harness.events['42'] = asyncio.Event()
        return 'in-progress'

    harness.scheduler.get_status = AsyncMock(side_effect=_dispatch_mid_read)

    server = create_server(queue, harness=harness)
    result = await _call_release(server, task_id='42', timeout_secs=1)

    assert result['parked'] is None, 'must not park under a freshly dispatched workflow'
    # A slot IS live at the end of the call, so the caller must be told so
    # rather than being handed a stale True from before the status read.
    assert result['slot_cleared'] is False
    harness.scheduler.set_task_status.assert_not_awaited()
    harness.scheduler.note_workflow_cancelled.assert_not_called()


@pytest.mark.asyncio
async def test_terminal_task_not_parked(queue):
    """Slot clears but the task already went terminal ('done') → no park.

    The normal out-of-band-done path: nothing to protect, and we must not
    drag a done task back to 'blocked'.
    """
    harness = _FakeHarness(status='done')
    ev = asyncio.Event()
    harness.events['42'] = ev

    async def _watcher():
        await ev.wait()
        await asyncio.sleep(0.05)
        harness.events.pop('42', None)

    server = create_server(queue, harness=harness)
    asyncio.create_task(_watcher())
    result = await _call_release(server, task_id='42', timeout_secs=2)

    assert result['slot_cleared'] is True
    assert result['parked'] is None
    harness.scheduler.set_task_status.assert_not_awaited()


# ---------------------------------------------------------------------------
# Real-workflow-exit end-to-end (AC4): release_workflow drives a REAL
# Harness._run_slot exit via WorkflowOutcome.SOFT_CANCELLED.  The slot is
# cleared by the actual _run_slot finally block, not by a hand-flipped
# is_workflow_active flag.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_release_workflow_real_slot_exit_parks_blocked(
    queue: EscalationQueue,
) -> None:
    """AC4: release_workflow clears the slot via real _run_slot plumbing.

    A bypass-__init__ Harness (harness_for_run_slot pattern) drives _run_slot
    with a patched TaskWorkflow whose run() awaits the real harness-created
    cancel_event and returns WorkflowOutcome.SOFT_CANCELLED.

    release_workflow sets the cancel_event, the slot clears through the real
    _run_slot finally block, and the tool then parks the task as 'blocked'.

    Asserts:
    - was_active=True (slot was registered before release_workflow call)
    - slot_cleared=True (REAL _run_slot finally popped _workflow_cancel_events)
    - parked='blocked' (scheduler.get_status='in-progress' → parked to blocked)
    - scheduler.set_task_status called once with (tid, 'blocked')
    """
    from unittest.mock import MagicMock, patch

    from orchestrator.harness import Harness  # type: ignore[reportMissingImports]
    from orchestrator.scheduler import TaskAssignment  # type: ignore[reportMissingImports]
    from orchestrator.slot_lease import SlotLease
    from orchestrator.workflow import (  # type: ignore[reportMissingImports]
        TerminalReport,
        WorkflowOutcome,
        WorkflowState,
    )

    tid = '42'

    # ── Build bypass-__init__ Harness (mirrors harness_for_run_slot fixture) ──
    h: Harness = Harness.__new__(Harness)
    h._init_digest_state()

    # Scheduler: get_status='in-progress' → release_workflow parks as 'blocked'.
    # Must be assigned before ``_workflow_cancel_at`` below — that attribute is
    # now a property (task 2235) whose setter delegates to
    # ``self.scheduler._workflow_cancel_at``, so ``self.scheduler`` must exist
    # first or the setter raises AttributeError.
    h.scheduler = MagicMock()
    h.scheduler.get_status = AsyncMock(return_value='in-progress')
    h.scheduler.set_task_status = AsyncMock()
    h.scheduler.release = MagicMock()
    # Substrate gate: _run_slot now calls substrate_gate.carries_substrate_probe
    # (module-level, not a Scheduler method — task 2121) directly on
    # assignment.task below, which carries no 'metadata' key — the real
    # predicate returns False so _run_slot skips _run_substrate_gate (which
    # needs git_ops.worktree_base — left None since TaskWorkflow is patched).
    # is_deterministic gate: stub False so _run_slot follows the normal TaskWorkflow
    # path instead of misrouting to _run_deterministic_slot on a truthy MagicMock
    # (task 1899 deterministic-runner drift; mirrors the test_crash_recovery 1919 fix).
    h.scheduler.is_deterministic = MagicMock(return_value=False)

    # cancel / slot registries
    h._workflow_cancel_events = {}  # type: ignore[assignment]
    h._workflow_cancel_at = {}  # type: ignore[assignment]
    h._workflow_slot_tasks = {}  # type: ignore[assignment]
    h._terminal_cancel_counts = {}  # type: ignore[assignment]
    h._escalation_events = {}  # type: ignore[assignment]
    h._escalation_queue = None  # type: ignore[assignment]

    # run-slot supporting state
    h._recovered_plans = {}  # type: ignore[assignment]
    h._recovered_sessions = {}  # type: ignore[assignment]
    h._recovered_session_config_dirs = {}  # type: ignore[assignment]
    h._preserved_worktrees = set()  # type: ignore[assignment]
    h.event_store = None  # type: ignore[assignment]

    # TaskWorkflow constructor kwarg sources (all None; TaskWorkflow is patched)
    h.config = None  # type: ignore[assignment]
    h.git_ops = None  # type: ignore[assignment]
    h.briefing = None  # type: ignore[assignment]
    h.mcp = None  # type: ignore[assignment]
    h.usage_gate = None  # type: ignore[assignment]
    h._merge_queue = None  # type: ignore[assignment]
    h._merge_worker = None  # type: ignore[assignment]
    h._merge_inflight_registry = None  # type: ignore[assignment]
    h.cost_store = None  # type: ignore[assignment]
    h._task_verify_dispatcher = MagicMock()
    h._verify_cache = MagicMock()

    # _collect_slot_report / _apply_retry_cap
    h._run_store = None  # type: ignore[assignment]
    h._run_id = None  # type: ignore[assignment]
    h.review_checkpoint = None  # type: ignore[assignment]

    assignment = TaskAssignment(  # type: ignore[reportMissingImports]
        task_id=tid,
        task={'id': tid, 'title': 'real slot exit test'},
        modules=[],
    )
    sem = asyncio.Semaphore(0)

    # ── Patch build_workflow to await the real cancel_event then return SOFT_CANCELLED ──
    cancel_event_holder: list[asyncio.Event] = []

    def _make_mock_workflow(*args, **kwargs):
        ce = kwargs.get('cancel_event')
        if ce is not None:
            cancel_event_holder.append(ce)
        mock_wf = MagicMock()
        mock_wf._steward = None

        async def _run_soft_cancelled():
            # Block until release_workflow triggers the cancel event.
            if cancel_event_holder:
                await cancel_event_holder[-1].wait()
            # _run_slot's TR-1 terminal contract (harness.py) reads
            # terminal_report.outcome — a bare WorkflowOutcome enum has no
            # such attribute and would route to the except-path (requeued=True).
            return TerminalReport(
                outcome=WorkflowOutcome.SOFT_CANCELLED,
                reason='',
                phase=WorkflowState.CANCELLED,
                detail='',
                category=None,
            )

        mock_wf.run = _run_soft_cancelled
        return mock_wf

    with patch('orchestrator.harness.build_workflow', side_effect=_make_mock_workflow):
        # Wire harness into the escalation server so release_workflow can reach it.
        server = create_server(queue, harness=h)

        # Start the slot task — it blocks inside mock run() awaiting cancel_event.
        slot_task = asyncio.create_task(h._run_slot(assignment, SlotLease(assignment.task_id, h.scheduler, sem)))

        # Wait for _run_slot to register the cancel_event in _workflow_cancel_events.
        for _ in range(100):
            if tid in h._workflow_cancel_events:
                break
            await asyncio.sleep(0.01)
        assert tid in h._workflow_cancel_events, (
            '_run_slot did not register cancel_event within 1 s'
        )

        # Call the real release_workflow tool.
        result = await _call_release(server, task_id=tid, timeout_secs=5)

        # Wait for the slot task to finish (real _run_slot finally must have run).
        done, _ = await asyncio.wait({slot_task}, timeout=5.0)
        assert slot_task in done, 'slot_task did not complete within 5 s'

    # ── Assertions ──
    assert result['was_active'] is True, (
        f'Expected was_active=True, got {result!r}'
    )
    assert result['released'] is True, (
        f'Expected released=True, got {result!r}'
    )
    assert result['slot_cleared'] is True, (
        f'Expected slot_cleared=True (real _run_slot finally cleared the slot), '
        f'got {result!r}'
    )
    assert result['parked'] == 'blocked', (
        f'Expected parked="blocked" (scheduler.get_status="in-progress"), '
        f'got {result!r}'
    )
    # The real scheduler.set_task_status must have been called once with 'blocked'.
    h.scheduler.set_task_status.assert_awaited_once_with(tid, 'blocked')
    # No-requeue contract: SOFT_CANCELLED exits the slot with requeued=False.
    # A regression that re-treated SOFT_CANCELLED as requeue-triggering would call
    # scheduler.release(tid, requeued=True) — this assertion catches that.
    h.scheduler.release.assert_called_once_with(tid, requeued=False)
    # And the slot is truly cleared from the harness registry.
    assert not h.is_workflow_active(tid), (
        'Slot must be cleared from _workflow_cancel_events by _run_slot finally'
    )


@pytest.mark.asyncio
async def test_orphan_park_lands_inside_real_scheduler_grace_window(
    queue: EscalationQueue,
) -> None:
    """End-to-end: the orphan park is genuinely inside the reaper grace window.

    The unit tests above assert the tool CALLS ``note_workflow_cancelled``, but
    that is a proxy for the property that actually matters — that
    ``Scheduler._phase_redispatch_stranded_blocked`` will grace-skip the task it
    just parked, via ``if self.workflow_cancel_recent(tid): continue``.  A
    mocked stamp can never observe that; it would stay green if
    ``note_workflow_cancelled`` stopped writing ``_workflow_cancel_at``, or if
    ``workflow_cancel_recent`` stopped reading it.

    So wire the REAL ``Harness.cancel_workflow`` (which must take its
    ``event is None`` bail-out, returning False WITHOUT stamping — the zero-grace
    condition this task fixes) to the REAL ``Scheduler.note_workflow_cancelled``
    / ``workflow_cancel_recent`` pair over the real ``_workflow_cancel_at``
    dict, and assert the reader answers True immediately after the park.

    Only the two MCP round-trips (``get_status`` / ``set_task_status``) are
    stubbed; the grace mechanism under test is entirely real.
    """
    from orchestrator.harness import Harness  # type: ignore[reportMissingImports]
    from orchestrator.scheduler import Scheduler  # type: ignore[reportMissingImports]

    tid = '42'

    # ── Real Scheduler, bypass __init__, with only the grace state wired ──
    sched: Scheduler = Scheduler.__new__(Scheduler)
    sched._workflow_cancel_at = {}  # type: ignore[assignment]
    # Mirrors Scheduler.__init__.  The value is not what this test pins — any
    # positive window makes a just-written stamp "recent"; what it pins is that
    # note_workflow_cancelled writes where workflow_cancel_recent reads.  A
    # rename of either attribute fails this test loudly (AttributeError).
    sched._RECONCILE_CANCEL_GRACE_S = 30.0  # type: ignore[assignment]
    # Mirrors Scheduler.__init__: both grace accessors read the injected clock.
    sched._time_source = time.monotonic
    # The two MCP round-trips are the only stubs.
    sched.get_status = AsyncMock(return_value='in-progress')  # type: ignore[method-assign]
    sched.set_task_status = AsyncMock()  # type: ignore[method-assign]

    # ── Real Harness, bypass __init__, with NO slot registered (orphaned) ──
    h: Harness = Harness.__new__(Harness)
    h.scheduler = sched
    h._workflow_cancel_events = {}  # type: ignore[assignment]

    # Precondition: nothing has stamped yet, so the reaper would re-dispatch.
    assert sched.workflow_cancel_recent(tid) is False
    # Precondition: the real cancel_workflow takes its no-stamp bail-out here.
    assert h.is_workflow_active(tid) is False

    server = create_server(queue, harness=h)
    result = await _call_release(server, task_id=tid, timeout_secs=1)

    assert result['was_active'] is False
    assert result['released'] is False, (
        'real cancel_workflow must return False on its `event is None` arm'
    )
    assert result['parked'] == 'blocked'
    sched.set_task_status.assert_awaited_once_with(tid, 'blocked')
    # THE POINT: the park the tool just wrote is inside the real grace window,
    # so _phase_redispatch_stranded_blocked's `workflow_cancel_recent` guard
    # skips it instead of flipping it back to 'pending' on the next idle tick.
    assert sched.workflow_cancel_recent(tid) is True, (
        'orphan park landed with ZERO grace — the reaper will undo it'
    )
