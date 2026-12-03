"""Tests for TaskWorkflow claimant_run_id/heartbeat_at dispatch stamp + heartbeat loop.

PRD plans/task-status-authority-prd.md contract C4/D4 (task 2188, omega1).

Covers:
  - step-13/14: the pending->in-progress dispatch write (inside
    _setup_worktree_and_artifacts) stamps claimant_run_id (composed from the
    process run_id, workflow session_id, and os.getpid()) and heartbeat_at
    (now, UTC ISO-8601) atomically with the status write.
  - step-15/16: a background heartbeat loop refreshes heartbeat_at on a
    bounded config cadence (claimant_run_id untouched — refresh, not
    restamp), and is stopped cleanly via _stop_claimant_heartbeat (the
    helper run()'s finally calls).
  - task 4667: the loop also ends on its own once the workflow enters DONE.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import os
import time
from collections.abc import Awaitable, Callable, Coroutine
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _orch_helpers import pydantic_spec, wait_responsive
from escalation.pins import PinReport, _norm_id, classify_pins
from shared.task_claimant import compose_claimant_run_id

import orchestrator.workflow as workflow_module
from orchestrator.config import OrchestratorConfig
from orchestrator.git_ops import WorktreeInfo
from orchestrator.scheduler import BlastRadiusResult, SetTaskStatusRejected
from orchestrator.task_ground_truth import ClaimantSource
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome, WorkflowState

pytestmark = pytest.mark.medium


@dataclasses.dataclass(frozen=True)
class _FilingRec:
    """A minimal ``escalation.pins.PinRecord`` double (task 3563).

    Mirrors ``escalation/tests/test_pins.py``'s ``_Rec`` — keeps these tests
    independent of ``Escalation``'s much wider constructor.
    """

    id: str
    level: int
    severity: str
    filing_claimant_run_id: str | None


def _make_workflow(
    *,
    project_root: Path,
    task_id: str = '101',
    run_id: str | None = 'run-abc123',
    claimant_heartbeat_interval_secs: float = 60.0,
) -> TaskWorkflow:
    """Return a minimal TaskWorkflow with scheduler/git_ops mocked."""
    assignment = MagicMock()
    assignment.task_id = task_id
    assignment.task = {'id': task_id, 'title': 'T', 'description': 'd'}
    assignment.modules = ['mod_a']

    _spec = pydantic_spec(OrchestratorConfig)
    config = MagicMock(spec_set=_spec)
    config.fused_memory.project_id = 'dark_factory'
    config.fused_memory.url = 'http://localhost:8002'
    config.lock_depth = 2
    config.project_root = project_root
    config.claimant_heartbeat_interval_secs = claimant_heartbeat_interval_secs

    scheduler = MagicMock()
    scheduler.set_task_status = AsyncMock(return_value=None)
    scheduler.set_task_claimant = AsyncMock(return_value=None)
    scheduler.update_task = AsyncMock(return_value=True)
    # _setup_worktree_and_artifacts reads live status at dispatch before
    # claiming 'in-progress'; None -> non-terminal -> proceed.
    scheduler.get_status = AsyncMock(return_value=None)

    git_ops = MagicMock()
    git_ops.worktree_base = project_root / '.worktrees'

    wf = TaskWorkflow(
        assignment=assignment,
        config=config,
        git_ops=git_ops,
        scheduler=scheduler,
        briefing=MagicMock(),
        mcp=MagicMock(),
        run_id=run_id,
    )
    return wf


async def _setup(wf: TaskWorkflow, base_sha: str = 'a' * 40) -> None:
    """Drive the create_worktree path of _setup_worktree_and_artifacts.

    The worktree sits at ``<worktree_base>/<task id>``, as in production, so
    its ``.task-meta/task-<id>`` root stays inside this test's tmp dir.
    """
    worktree = wf.git_ops.worktree_base / wf.task_id
    worktree.mkdir(parents=True, exist_ok=True)
    wf.git_ops.create_worktree = AsyncMock(
        return_value=WorktreeInfo(path=worktree, base_commit=base_sha)
    )
    wf._sync_worktree_venvs = AsyncMock()
    with patch('orchestrator.workflow._run', new=AsyncMock(return_value=(0, '', ''))):
        await wf._setup_worktree_and_artifacts('task/101')


# ---------------------------------------------------------------------------
# step-13/14: dispatch stamp
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dispatch_stamps_claimant_run_id_and_heartbeat(tmp_path: Path):
    """The pending->in-progress write stamps claimant_run_id + heartbeat_at."""
    wf = _make_workflow(project_root=tmp_path, task_id='101', run_id='run-abc123')

    fixed_now = datetime(2026, 7, 8, 12, 0, 0, tzinfo=UTC)
    with patch('orchestrator.workflow.datetime') as mock_datetime:
        mock_datetime.now.return_value = fixed_now
        await _setup(wf)

    expected_claimant = compose_claimant_run_id('run-abc123', wf.session_id, os.getpid())
    wf.scheduler.set_task_status.assert_awaited_once_with(  # type: ignore[attr-defined]
        '101', 'in-progress',
        claimant_run_id=expected_claimant,
        heartbeat_at=fixed_now.isoformat(),
    )

    # _setup started the background heartbeat loop; stop it so the test does
    # not leak a pending task (run()'s finally owns this in production).
    await wf._stop_claimant_heartbeat()


@pytest.mark.asyncio
async def test_dispatch_stamp_embeds_run_id_session_id_and_pid(tmp_path: Path):
    """claimant_run_id verbatim-embeds run_id, session_id, and os.getpid()."""
    wf = _make_workflow(project_root=tmp_path, task_id='202', run_id='run-xyz789')

    await _setup(wf)

    kwargs = wf.scheduler.set_task_status.call_args.kwargs  # type: ignore[attr-defined]
    claimant_run_id = kwargs['claimant_run_id']
    assert 'run-xyz789' in claimant_run_id
    assert wf.session_id in claimant_run_id
    assert f'pid={os.getpid()}' in claimant_run_id

    # _setup started the background heartbeat loop; stop it so the test does
    # not leak a pending task (run()'s finally owns this in production).
    await wf._stop_claimant_heartbeat()


# ---------------------------------------------------------------------------
# step-15/16: heartbeat loop
# ---------------------------------------------------------------------------

# Loop-responsive seconds; bounds only a real hang. The wall cap that
# _orch_helpers.py::wait_responsive derives from it must stay under
# _orch_helpers.py::VERIFY_CLI_PER_TEST_TIMEOUT, the merge gate's per-test budget.
_HEARTBEAT_REFRESH_BUDGET_SECS = 5


async def _await_heartbeat_refreshes(wf: TaskWorkflow, count: int = 1) -> None:
    """Wait for the loop's *count*-th refresh itself, not for a wall-clock window.

    Give-up is ``wait_responsive``'s labelled ``pytest.fail``, whose message tells a
    starved worker apart from a real hang.
    """
    refreshes = cast(AsyncMock, wf.scheduler.set_task_claimant)

    async def _poll() -> None:
        while refreshes.await_count < count:
            await asyncio.sleep(0.005)

    await wait_responsive(
        _poll(),
        timeout=_HEARTBEAT_REFRESH_BUDGET_SECS,
        label=f'task {wf.task_id} heartbeat loop reaching {count} refresh(es)',
    )


async def _stop_heartbeat_after_first_refresh(wf: TaskWorkflow) -> None:
    await _await_heartbeat_refreshes(wf)
    await wf._stop_claimant_heartbeat()


# A fixed 50 ms wait survives a stall of at most 50 - 10 = 40 ms (35 ms: 1 refresh, 45 ms: 0).
_DISPATCH_STALL_SECS = 0.06


def _stall_loop_at_dispatch(wf: TaskWorkflow, stall_secs: float) -> asyncio.Event:
    """Freeze the loop thread for *stall_secs*, the way a descheduled xdist worker is frozen.

    The dispatch write is the seam: the heartbeat task is created right after it, so the
    stall runs AHEAD of the heartbeat's first step, once the test is already waiting.
    Returns an event set once the stall has run, so a caller can check it landed there.
    """
    dispatch_write = cast(AsyncMock, wf.scheduler.set_task_status)
    stall_ran = asyncio.Event()

    def _stall() -> None:
        time.sleep(stall_secs)
        stall_ran.set()

    def _queue_stall(*_args, **_kwargs) -> None:
        asyncio.get_running_loop().call_soon(_stall)

    dispatch_write.side_effect = _queue_stall
    return stall_ran


@pytest.mark.asyncio
async def test_heartbeat_loop_starts_after_dispatch_stamp(tmp_path: Path):
    """A background heartbeat task is running immediately after dispatch."""
    wf = _make_workflow(project_root=tmp_path, claimant_heartbeat_interval_secs=0.01)

    await _setup(wf)

    assert wf._claimant_heartbeat_task is not None
    assert not wf._claimant_heartbeat_task.done()

    await wf._stop_claimant_heartbeat()


@pytest.mark.asyncio
async def test_heartbeat_loop_refreshes_heartbeat_only(tmp_path: Path):
    """The loop calls scheduler.set_task_claimant(task_id, heartbeat_at=...)
    without claimant_run_id (refresh, not restamp)."""
    wf = _make_workflow(project_root=tmp_path, task_id='303', claimant_heartbeat_interval_secs=0.01)

    await _setup(wf)
    await _stop_heartbeat_after_first_refresh(wf)

    assert wf.scheduler.set_task_claimant.await_count >= 1  # type: ignore[attr-defined]
    args, kwargs = wf.scheduler.set_task_claimant.call_args  # type: ignore[attr-defined]
    assert args == ('303',)
    assert 'claimant_run_id' not in kwargs
    assert 'heartbeat_at' in kwargs


@pytest.mark.asyncio
async def test_heartbeat_loop_still_refreshes_after_a_loop_stall_at_dispatch(tmp_path: Path):
    """Regression guard for this file's heartbeat waits (task 5837): they wait for the
    refresh itself, not a fixed wall-clock window, so a worker stall cannot cancel a
    healthy loop before its first tick."""
    wf = _make_workflow(project_root=tmp_path, task_id='404', claimant_heartbeat_interval_secs=0.01)
    stall_ran = _stall_loop_at_dispatch(wf, _DISPATCH_STALL_SECS)

    await _setup(wf)
    assert not stall_ran.is_set(), (
        'the stall ran inside _setup, so it no longer lands between the test starting '
        "its wait and the heartbeat loop's first step"
    )
    await _stop_heartbeat_after_first_refresh(wf)

    assert stall_ran.is_set(), 'the dispatch write never queued the stall, so none was exercised'
    assert cast(AsyncMock, wf.scheduler.set_task_claimant).await_count >= 1


@pytest.mark.asyncio
async def test_stop_claimant_heartbeat_halts_further_refreshes(tmp_path: Path):
    """After _stop_claimant_heartbeat, no further set_task_claimant calls occur."""
    wf = _make_workflow(project_root=tmp_path, claimant_heartbeat_interval_secs=0.01)

    await _setup(wf)
    await _await_heartbeat_refreshes(wf)
    await wf._stop_claimant_heartbeat()
    count_after_stop = wf.scheduler.set_task_claimant.await_count  # type: ignore[attr-defined]
    assert count_after_stop >= 1

    # Give the (now-cancelled) loop plenty of time to have ticked again if it
    # were still alive.
    await asyncio.sleep(0.05)

    assert wf.scheduler.set_task_claimant.await_count == count_after_stop  # type: ignore[attr-defined]
    assert wf._claimant_heartbeat_task is None or wf._claimant_heartbeat_task.done()


@pytest.mark.asyncio
async def test_stop_claimant_heartbeat_is_idempotent_noop_when_never_started(tmp_path: Path):
    """Calling _stop_claimant_heartbeat before dispatch (no task started) must not raise."""
    wf = _make_workflow(project_root=tmp_path)
    assert wf._claimant_heartbeat_task is None

    await wf._stop_claimant_heartbeat()  # must not raise


@pytest.mark.asyncio
async def test_claimant_heartbeat_loop_exits_cleanly_on_nonnumeric_interval(tmp_path: Path):
    """A non-numeric (MagicMock) interval makes the loop exit cleanly, not crash.

    This is the fully-mocked-config case (task 2780 sub-mode a1): a MagicMock
    ``claimant_heartbeat_interval_secs`` reaches ``asyncio.sleep(<MagicMock>)``,
    whose ``if delay <= 0`` evaluates ``MagicMock() <= 0`` — and ``MagicMock``'s
    comparison dunders (``__le__``) default to ``NotImplemented``, so Python
    raises ``TypeError: '<=' not supported between instances of MagicMock and
    int``. RED before the step-4 guard: that TypeError propagates out of the
    loop, out of ``wait_for``, and fails this test. GREEN after the guard: the
    loop reads the interval once, sees it is not a positive real number, logs a
    WARNING, and returns without ever entering the sleep loop or refreshing the
    claimant.
    """
    wf = _make_workflow(project_root=tmp_path)
    wf.config.claimant_heartbeat_interval_secs = MagicMock()  # non-numeric interval

    # Must return cleanly (no TypeError, no hang) — bounded so a regression that
    # re-enters the sleep loop fails fast on timeout rather than hanging.
    await asyncio.wait_for(wf._claimant_heartbeat_loop(), timeout=1.0)

    # The guard returns before the first refresh, so the claimant is never touched.
    wf.scheduler.set_task_claimant.assert_not_awaited()  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# task 4667: the loop ends after a confirmed DONE, never before it
# ---------------------------------------------------------------------------


def _stage_merged_done_write(wf: TaskWorkflow, sha: str) -> None:
    """Give *wf* what ``_finalise_merged_done`` reads before its done write."""
    wf._merge_sha = sha
    wf.git_ops.get_merge_commit_diff_files = AsyncMock(return_value=(['lib.py'], None))
    wf.scheduler.get_task = AsyncMock(return_value={'id': wf.task_id, 'metadata': {}})


async def _finish_through_merged_done(wf: TaskWorkflow, sha: str = 'b' * 40) -> int:
    """Drive the real confirmed-terminal-write path to DONE.

    Returns the heartbeat refresh count at the instant of the done write.
    """
    _stage_merged_done_write(wf, sha)
    refreshes = cast(AsyncMock, wf.scheduler.set_task_claimant)
    counts_at_done_write: list[int] = []

    def _record_done_write(*_args, **_kwargs) -> None:
        counts_at_done_write.append(refreshes.await_count)

    wf.scheduler.mark_done = AsyncMock(side_effect=_record_done_write)

    outcome = await wf._finalise_merged_done()

    assert outcome is WorkflowOutcome.DONE
    assert wf.state == WorkflowState.DONE
    assert len(counts_at_done_write) == 1
    return counts_at_done_write[0]


@pytest.mark.asyncio
async def test_heartbeat_loop_ends_on_its_own_after_a_confirmed_done_write(tmp_path: Path):
    wf = _make_workflow(project_root=tmp_path, claimant_heartbeat_interval_secs=0.01)
    await _setup(wf)
    await _await_heartbeat_refreshes(wf)
    hb = wf._claimant_heartbeat_task
    assert hb is not None

    count_at_done = await _finish_through_merged_done(wf)
    await wait_responsive(
        hb,
        timeout=_HEARTBEAT_REFRESH_BUDGET_SECS,
        label=f'task {wf.task_id} heartbeat loop returning by itself after DONE',
    )

    assert hb.done() and not hb.cancelled()
    assert cast(AsyncMock, wf.scheduler.set_task_claimant).await_count == count_at_done
    await wf._stop_claimant_heartbeat()
    assert wf._claimant_heartbeat_task is None


@pytest.mark.asyncio
async def test_a_tick_that_absorbs_the_stop_cancel_cannot_wedge_teardown_after_done(
    tmp_path: Path,
):
    """The reify 4289/6151 shape: an in-flight tick swallows the stop's cancel.

    This is the variant where the tick then returns and the loop iterates on. The
    variant where the tick stays stuck forever (test_done_phase_wedge.py) never
    gets back to the loop head, so the 6660 hard cancel still owns it.
    """
    wf = _make_workflow(project_root=tmp_path, claimant_heartbeat_interval_secs=0.01)
    await _setup(wf)
    await _await_heartbeat_refreshes(wf)

    refreshes = cast(AsyncMock, wf.scheduler.set_task_claimant)
    in_flight, absorbed, never = asyncio.Event(), asyncio.Event(), asyncio.Event()
    armed = [True]

    async def _tick_absorbing_cancel(*_args, **_kwargs) -> None:
        if not armed[0]:
            return
        armed[0] = False
        in_flight.set()
        try:
            await never.wait()
        except asyncio.CancelledError:
            absorbed.set()

    refreshes.side_effect = _tick_absorbing_cancel
    await wait_responsive(
        in_flight.wait(),
        timeout=_HEARTBEAT_REFRESH_BUDGET_SECS,
        label=f'task {wf.task_id} heartbeat tick going in flight',
    )
    count_with_stuck_tick = refreshes.await_count

    await _finish_through_merged_done(wf)
    await wait_responsive(
        wf._stop_claimant_heartbeat(),
        timeout=_HEARTBEAT_REFRESH_BUDGET_SECS,
        label=f'task {wf.task_id} teardown after a tick absorbed the stop cancel',
    )

    assert absorbed.is_set()
    assert refreshes.await_count == count_with_stuck_tick
    assert wf._claimant_heartbeat_task is None


def _attempt_done_write(wf: TaskWorkflow, error: Exception) -> Coroutine[Any, Any, WorkflowOutcome]:
    _stage_merged_done_write(wf, 'b' * 40)
    wf.scheduler.mark_done = AsyncMock(side_effect=error)
    return wf._finalise_merged_done()


async def _done_write_fails(wf: TaskWorkflow) -> None:
    with pytest.raises(RuntimeError):
        await _attempt_done_write(wf, RuntimeError('mcp transport down'))


async def _done_write_refused(wf: TaskWorkflow) -> None:
    refusal = SetTaskStatusRejected(wf.task_id, 'rejected', 'row contradicts done')
    assert await _attempt_done_write(wf, refusal) is WorkflowOutcome.BLOCKED


async def _hard_cancel(wf: TaskWorkflow) -> None:
    assert await wf._finalise_cancellation('hard') is WorkflowOutcome.CANCELLED
    assert wf.state is WorkflowState.CANCELLED


@pytest.mark.parametrize(
    'end_without_confirmed_done',
    [
        pytest.param(_done_write_fails, id='done-write-fails'),
        pytest.param(_done_write_refused, id='done-write-refused'),
        pytest.param(_hard_cancel, id='cancelled-with-no-status-write'),
    ],
)
@pytest.mark.asyncio
async def test_heartbeat_loop_keeps_refreshing_until_a_confirmed_done(
    tmp_path: Path, end_without_confirmed_done: Callable[[TaskWorkflow], Awaitable[None]],
):
    """Placement guard: the loop stops after a confirmed terminal write, never before it
    (docs/prds/claimant-invariant-enforcement.md, Contract (B+H)).

    CANCELLED is terminal but carries no status write, so an exit keyed on any
    terminal phase rather than on DONE would stop ahead of the write.
    """
    wf = _make_workflow(project_root=tmp_path, claimant_heartbeat_interval_secs=0.01)
    await _setup(wf)
    await _await_heartbeat_refreshes(wf)

    await end_without_confirmed_done(wf)

    assert wf.state is not WorkflowState.DONE
    refreshes = cast(AsyncMock, wf.scheduler.set_task_claimant).await_count
    await _await_heartbeat_refreshes(wf, count=refreshes + 2)
    await wf._stop_claimant_heartbeat()


# ---------------------------------------------------------------------------
# leaked-heartbeat-loop reaper (task 2780)
#
# Mirrors the established leaked-async-task reaper family:
#   - reap_leaked_ticket_workers  (task 2737, fused-memory _fm_helpers.py)
#   - reap_leaked_aiosqlite_connections (task 2413, _orch_helpers.py)
#   - _reap_leaked_merge_workers  (task 1907, this project's conftest.py)
#
# A co-scheduled TaskWorkflow test that raises before its own inline
# _stop_claimant_heartbeat (or never starts one) orphans the background
# _claimant_heartbeat_loop task onto the shared xdist-worker loop, where it is
# destroyed-while-pending (or, under a fully-mocked config, raises an
# un-retrieved TypeError) and pollutes a later innocent test.
# ---------------------------------------------------------------------------


def _live_claimant_heartbeat_tasks() -> list[asyncio.Task]:
    """Return non-done asyncio Tasks whose coroutine is TaskWorkflow._claimant_heartbeat_loop."""
    return [
        t
        for t in asyncio.all_tasks()
        if not t.done()
        and getattr(t.get_coro(), '__qualname__', '').endswith(
            'TaskWorkflow._claimant_heartbeat_loop'
        )
    ]


@pytest.mark.asyncio
async def test_reap_leaked_claimant_heartbeats_cancels_orphaned_loop(tmp_path: Path):
    """reap_leaked_claimant_heartbeats() cancels + drains an orphaned heartbeat loop.

    Starts a leaked _claimant_heartbeat_loop task directly (the interval
    defaults to a valid 60.0, so the loop starts and blocks on its first
    asyncio.sleep) and deliberately does NOT call _stop_claimant_heartbeat —
    the point is that the reaper alone can halt the orphaned loop, exactly as
    it must for a test that crashed before its own cleanup ran.

    The import is the FIRST statement so an ImportError (RED, until the helper
    exists in step-2) fails the test before any task is created and thus cannot
    itself leak a heartbeat loop.
    """
    from _orch_helpers import reap_leaked_claimant_heartbeats

    wf = _make_workflow(project_root=tmp_path)
    task = asyncio.create_task(wf._claimant_heartbeat_loop())
    await asyncio.sleep(0)  # let the loop start and block on asyncio.sleep(60.0)

    assert _live_claimant_heartbeat_tasks(), (
        'Precondition: expected a live TaskWorkflow._claimant_heartbeat_loop '
        'task after create_task'
    )

    reaped = await reap_leaked_claimant_heartbeats()

    assert reaped >= 1, (
        f'Expected reap_leaked_claimant_heartbeats() to reap >= 1, got {reaped}'
    )
    assert _live_claimant_heartbeat_tasks() == [], (
        'No live TaskWorkflow._claimant_heartbeat_loop task should remain after reaping'
    )
    assert task.done()


@pytest.mark.asyncio
async def test_reap_leaked_claimant_heartbeats_noop_when_nothing_leaked():
    """reap_leaked_claimant_heartbeats() returns 0 when nothing was leaked.

    Pins the cheap no-op path: this test's own runner task (and any other live
    task) does not match the '...TaskWorkflow._claimant_heartbeat_loop' qualname
    filter.
    """
    from _orch_helpers import reap_leaked_claimant_heartbeats

    assert await reap_leaked_claimant_heartbeats() == 0


# ---------------------------------------------------------------------------
# task 3563: the plan.lock identity matches the DB stamp for one incarnation
# ---------------------------------------------------------------------------


def _resolve_plan_lock_claimant(wf: TaskWorkflow):
    """Resolve *wf*'s plan.lock through the REAL TaskGroundTruth resolver.

    Uses the claimant-absent task shape, which is the ONLY shape that reaches
    the plan.lock leg (a present db claimant wins outright).

    NO FIXTURE BRIDGE — this is the production path end to end.
    ``TaskWorkflow._artifact_roots`` gives the dispatch its task root
    ``.task-meta/task-<id>``, where the task-scoped plan.lock lives, and
    ``_resolve_live_claimant`` derives that same root through
    ``TaskArtifacts.for_task`` on the read side (tasks 4028, 3155).  Writer
    and reader meet at one path with nothing manufactured in between.

    That is what gives these tests their reach.  Before 4028 the reader
    constructed a bare ``TaskArtifacts(worktree_path)`` and looked under
    ``<worktree>/.task``, so a ``.task`` -> ``.task-meta`` symlink had to be
    forged HERE for the leg to see anything at all — and they proved only the
    identity ALGEBRA, not that the composition branch was reachable on a real
    orchestrator run.  It was not.  With the read repointed they now prove
    both: that one incarnation's lock-derived and DB-stamped identities are
    the same string, that the result discriminates in the real
    ``classify_pins``, and that a real run can actually get there.  If the
    repoint ever regresses, these go red rather than passing on a shim.
    """
    from orchestrator.task_ground_truth import TaskGroundTruth

    assert wf.artifacts is not None and wf.worktree is not None
    worktree = Path(wf.worktree)

    scheduler = MagicMock()
    # Not held in memory — signal 1 short-circuits to IN_MEMORY otherwise, and
    # a bare MagicMock return is truthy.
    scheduler.is_actively_held = MagicMock(return_value=False)
    resolver = TaskGroundTruth(
        MagicMock(), scheduler, None, lambda _tid: worktree,
    )
    return resolver._resolve_live_claimant(
        '303',
        {'status': 'pending', 'claimant_run_id': None, 'heartbeat_at': None},
        worktree,
    )


async def _acquire_plan_lock_via_workflow(wf: TaskWorkflow) -> None:
    """Drive a real production plan-lock acquisition on *wf*.

    Goes through ``_apply_revalidation_skip`` — the most self-contained of the
    four ``lock_plan`` call sites — rather than calling ``lock_plan`` directly,
    so the test proves the PRODUCTION wiring passes the run id, not merely that
    ``lock_plan`` can accept one.
    """
    from orchestrator.workflow import WorkflowOutcome

    assert wf.artifacts is not None
    wf.artifacts.write_plan({'steps': [{'id': 'step-1', 'type': 'impl'}], 'files': []})
    wf._reconcile_scope_locks = AsyncMock(
        return_value=BlastRadiusResult(applied=True),
    )
    wf._stamp_optimistic_path = AsyncMock()

    outcome = await wf._apply_revalidation_skip({'files': []}, 'b' * 40)

    assert outcome is WorkflowOutcome.PLANNED, (
        'precondition: the revalidation-skip path must have acquired the lock'
    )
    assert wf.artifacts.is_plan_locked()


@pytest.mark.asyncio
async def test_plan_lock_identity_is_byte_identical_to_the_db_stamp(tmp_path: Path):
    """One incarnation's plan.lock and DB claimant identities are the SAME string.

    This is the payoff of task 3563.  Before it, the plan.lock claimant source
    yielded a BARE session_id while the DB source yielded a composed identity,
    so the two could never be compared — ``escalation.pins`` had to reject the
    plan.lock shape outright rather than risk converting a live filer's L0.
    """
    wf = _make_workflow(project_root=tmp_path, task_id='303', run_id='run-abc123')
    await _setup(wf)
    await wf._stop_claimant_heartbeat()

    db_identity = wf.scheduler.set_task_status.call_args.kwargs['claimant_run_id']  # type: ignore[attr-defined]
    await _acquire_plan_lock_via_workflow(wf)

    claimant = _resolve_plan_lock_claimant(wf)

    assert claimant is not None
    assert claimant.source == ClaimantSource.PLAN_LOCK
    # The single string equality that makes discrimination work at all.
    assert claimant.run_id == db_identity
    assert claimant.run_id == compose_claimant_run_id(
        'run-abc123', wf.session_id, os.getpid(),
    )


@pytest.mark.asyncio
async def test_harness_less_workflow_degrades_to_unknown_not_a_partial_identity(
    tmp_path: Path,
):
    """No process run id => run_id is None (UNKNOWN), never '/{sess}/pid={pid}'.

    A partially-composed identity would carry the ``/pid=`` marker, survive
    ``escalation.pins._norm_id``'s shape guard, and then mismatch every
    DB-composed filing identity — read downstream as "a DIFFERENT incarnation
    is live".  The fail-safe unknown is the whole point of omitting the key.
    """
    wf = _make_workflow(project_root=tmp_path, task_id='303', run_id=None)
    await _setup(wf)
    await wf._stop_claimant_heartbeat()

    await _acquire_plan_lock_via_workflow(wf)

    claimant = _resolve_plan_lock_claimant(wf)

    assert claimant is not None
    assert claimant.run_id is None
    assert claimant.session_id == wf.session_id


@pytest.mark.asyncio
async def test_resolved_plan_lock_identity_discriminates_live_from_dead_filers(
    tmp_path: Path,
):
    """The resolved identity drives REAL classify_pins discrimination.

    Previously unreachable from a plan.lock claimant: with a bare session id
    (or None) the shape guard collapsed the comparison to "unknown", so BOTH
    cases fell back to ``queue_handoff`` and a dead incarnation's L0 pinned the
    task forever.
    """
    wf = _make_workflow(project_root=tmp_path, task_id='303', run_id='run-abc123')
    await _setup(wf)
    await wf._stop_claimant_heartbeat()
    await _acquire_plan_lock_via_workflow(wf)

    claimant = _resolve_plan_lock_claimant(wf)
    assert claimant is not None
    live_id = claimant.run_id
    assert live_id is not None
    # A DIFFERENT incarnation of the same session — differing pid only.
    dead_id = compose_claimant_run_id('run-abc123', wf.session_id, os.getpid() + 1)
    assert dead_id != live_id

    def _classify(filing: str) -> PinReport:
        return classify_pins(
            '303',
            [_FilingRec(id='esc-303-1', level=0, severity='blocking',
                        filing_claimant_run_id=filing)],
            live_claimant=True,
            live_claimant_id=live_id,
        )

    # The live filer still pins — its handoff has a consumer.
    assert _classify(live_id).queue_handoff == ('esc-303-1',)
    # A dead incarnation's L0 does not — nobody is left to consume it.
    assert _classify(dead_id).dead_l0 == ('esc-303-1',)


# ---------------------------------------------------------------------------
# task 3550: the FILING incarnation's identity
# ---------------------------------------------------------------------------


class TestFilingClaimantIdentity:
    """``TaskWorkflow._filing_claimant_run_id`` — the identity stamped on
    every ``Escalation`` this workflow files (task 3550).

    Spec ``docs/task-escalation-state-spec.md`` S6 / ``escalation.pins``
    Link 4: an L0 is a live handoff ONLY while the incarnation that FILED it
    lives, judged by an EXACT whole-string comparison of the filed identity
    against the live claimant.  The live claimant is read from the DB column
    the dispatch stamp writes, so the filed identity has to be
    byte-identical to that stamp or a live filer's own L0 classifies
    ``dead_l0`` — the unsafe direction.  These tests pin that equality at the
    source: one property, one expression, no second copy to drift.
    """

    @pytest.mark.asyncio
    async def test_property_is_the_composed_identity(self, tmp_path: Path):
        """The property is exactly compose_claimant_run_id(run_id, session, pid)."""
        wf = _make_workflow(project_root=tmp_path, task_id='101', run_id='run-abc123')

        assert wf._filing_claimant_run_id == compose_claimant_run_id(
            'run-abc123', wf.session_id, os.getpid(),
        )

    @pytest.mark.asyncio
    async def test_property_is_byte_identical_to_the_db_dispatch_stamp(
        self, tmp_path: Path,
    ):
        """The filed identity and the DB claimant stamp are the SAME string.

        Link 4 compares them whole (``shared.task_claimant`` ships a composer
        and deliberately no parser), so anything short of byte-identity —
        a differing ``pid=`` suffix included — reads as a DIFFERENT
        incarnation.
        """
        wf = _make_workflow(project_root=tmp_path, task_id='101', run_id='run-abc123')

        await _setup(wf)
        await wf._stop_claimant_heartbeat()

        db_identity = wf.scheduler.set_task_status.call_args.kwargs['claimant_run_id']  # type: ignore[attr-defined]
        assert wf._filing_claimant_run_id == db_identity

    @pytest.mark.asyncio
    async def test_property_passes_the_pins_shape_guard(self, tmp_path: Path):
        """``escalation.pins._norm_id`` leaves the value untouched.

        A value without the ``/pid=`` marker collapses to UNKNOWN inside
        ``_norm_id`` and Link 4 then fails safe to pinning — the stamp would
        be inert.  ``_norm_id(prop) == prop`` is the guard that the stamp is
        actually COMPARABLE, not merely present.
        """
        wf = _make_workflow(project_root=tmp_path, task_id='101', run_id='run-abc123')

        prop = wf._filing_claimant_run_id
        assert _norm_id(prop) == prop

    @pytest.mark.asyncio
    async def test_a_real_workflow_filing_carries_the_identity_and_drives_link_4(
        self, tmp_path: Path,
    ):
        """A REAL level-0 filing path stamps the identity, and pins acts on it.

        ``_escalate_plan_overwrite`` is one of the six level-0 non-``info``
        sites in ``workflow.py`` — the ones Link 4 actually governs.  Driving
        it end to end and feeding the resulting record straight into
        :func:`classify_pins` is the point of this whole task: the rule fires
        on a PRODUCTION-shaped record, not only on a synthetic double.
        """
        wf = _make_workflow(project_root=tmp_path, task_id='404', run_id='run-abc123')

        submitted: list[object] = []
        queue = MagicMock()
        queue.make_id = MagicMock(return_value='esc-404-1')
        queue.submit = MagicMock(side_effect=submitted.append)
        wf.escalation_queue = queue
        wf.event_store = None
        wf.artifacts = None

        wf._escalate_plan_overwrite()

        assert len(submitted) == 1
        esc = submitted[0]
        assert esc.filing_claimant_run_id == wf._filing_claimant_run_id  # type: ignore[attr-defined]
        assert esc.level == 0 and esc.severity == 'blocking'  # type: ignore[attr-defined]

        live_id = wf._filing_claimant_run_id
        # The filing incarnation is still live — its handoff has a consumer.
        assert classify_pins(
            '404', [esc], live_claimant=True, live_claimant_id=live_id,  # type: ignore[list-item]
        ).queue_handoff == ('esc-404-1',)
        # A DIFFERENT incarnation holds the claim — differing pid only.
        other_id = compose_claimant_run_id('run-abc123', wf.session_id, os.getpid() + 1)
        assert other_id != live_id
        assert classify_pins(
            '404', [esc], live_claimant=True, live_claimant_id=other_id,  # type: ignore[list-item]
        ).dead_l0 == ('esc-404-1',)


def _escalation_call_sites(module_path: Path) -> list[ast.Call]:
    """Every ``Escalation(...)`` construction in *module_path*.

    MUST be ``ast``, never a regex: both ``workflow.py`` and ``harness.py``
    carry docstring/comment prose mentioning ``Escalation(category=...,
    summary=..., detail=...)``, which a regex would report as an unstamped
    filing site.
    """
    tree = ast.parse(module_path.read_text(encoding='utf-8'))
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == 'Escalation'
    ]


class TestEveryWorkflowFilingSiteIsStamped:
    """Structural tripwire: no ``Escalation(...)`` in ``workflow.py`` may omit
    ``filing_claimant_run_id`` (task 3550).

    A TOTAL rule on purpose, with no allowlist.  The field is load-bearing
    only for level-0 non-``info`` records (``pins._classify_record`` Links
    1/2/3/3b short-circuit above Link 4), so a minimal fix would stamp six of
    the seventeen sites — but then a site whose level later flips to 0 would
    silently lose the stamp, which is precisely how this defect arose.
    Stamping everywhere is harmless, is useful provenance, and leaves nothing
    to rot.
    """

    _MODULE = Path(workflow_module.__file__)

    def test_all_escalation_constructions_pass_filing_claimant_run_id(self):
        calls = _escalation_call_sites(self._MODULE)
        # Baseline at the time of writing; a drop means sites moved out of
        # this module and the tripwire's coverage silently shrank.
        assert len(calls) >= 17, f'expected >=17 Escalation(...) sites, found {len(calls)}'

        unstamped = [
            node.lineno for node in calls
            if not any(kw.arg == 'filing_claimant_run_id' for kw in node.keywords)
        ]
        assert not unstamped, (
            f'{self._MODULE.name}: Escalation(...) without filing_claimant_run_id '
            f'at lines {unstamped} — every filing site must stamp the filing '
            f'incarnation (task 3550); use self._filing_claimant_run_id.'
        )
