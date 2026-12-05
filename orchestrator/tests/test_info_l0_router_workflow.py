"""The info-L0 router's workflow call sites (plans/info-l0-disposition-router-prd.md).

D10: the five blanket level-0 dismissals a workflow makes on its way out leave
an info note the router owns pending for it, and dismiss everything else
exactly as before.  The exit finalizer then routes every such note on every
terminal exit, and the post-merge tail starts no steward for one (D7).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from _curator_fake import FakeCurator
from _info_l0_router_fixtures import disposition_rows, reaper_harness, router_reaper_config
from _orch_helpers import wait_responsive
from _workflow_helpers import (
    AgentStub,
    FakeScheduler,
    _build_workflow_with_escalation,
    _make_git_ops,
)
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from test_workflow_escalated_steward_stall import _wire_resolve_callback

from orchestrator.config import GitConfig, OrchestratorConfig, TimeoutsConfig, UnblockAutoConfig
from orchestrator.escalation_router import ROUTER_ID, hold_note, read_hold
from orchestrator.event_store import EventStore
from orchestrator.scheduler import TaskAssignment
from orchestrator.workflow import TaskWorkflow, WorkflowOutcome, WorkflowState
from orchestrator.workflow_types import (
    PublishedStewardOutcome,
    StewardInterrupted,
    StewardOutcome,
    StewardReescalatedL1,
    StewardResolved,
    TerminalReport,
)

pytestmark = pytest.mark.medium

TASK_ID = '42'


def _config(project_root: Path, *, router_enabled: bool) -> OrchestratorConfig:
    """Steward waits short enough to expire inside a test; no dry-run unblock."""
    return OrchestratorConfig(
        project_root=project_root,
        max_concurrent_tasks=1,
        steward_completion_timeout=0.25,
        timeouts=TimeoutsConfig(steward=0.25),
        unblock_auto=UnblockAutoConfig(enabled=False),
        info_l0_router_enabled=router_enabled,
        git=GitConfig(
            main_branch='main', branch_prefix='task/', remote='origin',
            worktree_dir='.worktrees',
        ),
    )


def _assignment() -> TaskAssignment:
    return TaskAssignment(
        task_id=TASK_ID,
        task={
            'id': TASK_ID, 'title': 'X', 'description': 'Y', 'status': 'pending',
            'metadata': {'files': ['lib']}, 'dependencies': [],
        },
        modules=['lib'],
    )


def _workflow(
    tmp_path: Path, *, router_enabled: bool, queue: EscalationQueue | None = None,
    steward_factory: type | None = None,
) -> tuple[TaskWorkflow, EscalationQueue]:
    config = _config(tmp_path, router_enabled=router_enabled)
    workflow, _scheduler, queue = _build_workflow_with_escalation(
        config, _make_git_ops(config.project_root), _assignment(), AgentStub(), tmp_path,
        spawn_merge_worker=False, steward_factory=steward_factory, queue=queue,
    )
    return workflow, queue


def _submit(
    queue: EscalationQueue, *, severity: str, level: int = 0,
    suggested_action: str = 'create_followup_task', worktree: str | None = None,
) -> Escalation:
    esc = Escalation(
        id=queue.make_id(TASK_ID), task_id=TASK_ID, agent_role='implementer',
        severity=severity, category='task_failure' if severity != 'info' else 'design_concern',
        summary=f'{severity} L{level} note', detail=f'{severity} detail',
        suggested_action=suggested_action, level=level, worktree=worktree,
    )
    queue.submit(esc)
    return esc


def _status(queue: EscalationQueue, esc: Escalation) -> str:
    current = queue.get(esc.id)
    assert current is not None
    return current.status


def _publish_for_pending_l0s(
    channel: asyncio.Queue, queue: EscalationQueue, outcome: StewardOutcome,
) -> None:
    """Publish *outcome* once per pending L0, tagged with its id, as a real steward does."""
    for esc in queue.get_by_task(TASK_ID, status='pending', level=0):
        channel.put_nowait(PublishedStewardOutcome(esc.id, outcome))


def _wip_interrupting_steward(queue: EscalationQueue) -> type:
    """A steward that publishes a wip-present interruption as soon as it starts."""

    class _Steward:
        def __init__(self, wt_path, cfg_dir):
            self._channel: asyncio.Queue | None = None

        def set_outcome_channel(self, channel: asyncio.Queue) -> None:
            self._channel = channel

        def set_wip_probe(self, probe) -> None:
            pass

        async def start(self) -> None:
            assert self._channel is not None
            _publish_for_pending_l0s(
                self._channel, queue, StewardInterrupted('attempt_cap', wip_commits_present=True),
            )

        async def stop(self) -> None:
            pass

    return _Steward


async def _blocked_fall_through(workflow: TaskWorkflow, queue: EscalationQueue, tmp_path: Path) -> None:
    assert await workflow._mark_blocked('synthetic failure') == WorkflowOutcome.BLOCKED


async def _skip_escalation_sweep(workflow: TaskWorkflow, queue: EscalationQueue, tmp_path: Path) -> None:
    """``skip_escalation`` presumes the caller filed the covering handoff (task 7096)."""
    _submit(queue, severity='blocking', level=1)
    await workflow._mark_blocked('synthetic failure', skip_escalation=True)


async def _wip_interruption(workflow: TaskWorkflow, queue: EscalationQueue, tmp_path: Path) -> None:
    worktree = tmp_path / 'wt'
    worktree.mkdir()
    workflow.worktree = worktree
    workflow._steward_factory = _wip_interrupting_steward(queue)
    assert await workflow._mark_blocked('synthetic failure') == WorkflowOutcome.REQUEUED


async def _open_l1_override(workflow: TaskWorkflow, queue: EscalationQueue, tmp_path: Path) -> None:
    _submit(queue, severity='blocking', level=1)
    channel: asyncio.Queue = asyncio.Queue()
    channel.put_nowait(PublishedStewardOutcome(
        'esc-earlier-l0', StewardInterrupted('timeout', wip_commits_present=True),
    ))
    workflow._steward_outcome_channel = channel
    outcome = await workflow._await_steward_completion(escalation_id=None)
    assert isinstance(outcome, StewardReescalatedL1)


async def _steward_wait_timeout(workflow: TaskWorkflow, queue: EscalationQueue, tmp_path: Path) -> None:
    await asyncio.wait_for(workflow._wait_for_resolution(), 10)
    assert workflow._steward_wait_expired


async def _steward_wait_reentry(workflow: TaskWorkflow, queue: EscalationQueue, tmp_path: Path) -> None:
    """With no live steward, an info note a give-up left holds no later wait."""
    await _steward_wait_timeout(workflow, queue, tmp_path)
    await asyncio.wait_for(workflow._wait_for_resolution(), 10)
    assert not workflow._steward_wait_expired


DISMISSAL_SITES = {
    'blocked-fall-through': _blocked_fall_through,
    'skip-escalation-sweep': _skip_escalation_sweep,
    'wip-interruption': _wip_interruption,
    'open-l1-override': _open_l1_override,
    'steward-wait-timeout': _steward_wait_timeout,
    'steward-wait-reentry': _steward_wait_reentry,
}


@pytest.mark.asyncio
class TestBlanketDismissalsSpareRouterOwnedNotes:
    """D10 (boundary #14 is the BLOCKED fall-through)."""

    @pytest.mark.parametrize('site', DISMISSAL_SITES.values(), ids=DISMISSAL_SITES.keys())
    async def test_the_info_note_survives_and_the_blocking_l0_is_dismissed(
        self, tmp_path: Path, site,
    ):
        workflow, queue = _workflow(tmp_path, router_enabled=True)
        blocking = _submit(queue, severity='blocking')
        info = _submit(queue, severity='info')

        await site(workflow, queue, tmp_path)

        assert _status(queue, blocking) == 'dismissed'
        assert _status(queue, info) == 'pending'

    @pytest.mark.parametrize('site', DISMISSAL_SITES.values(), ids=DISMISSAL_SITES.keys())
    async def test_with_the_router_disabled_the_info_note_is_dismissed_too(
        self, tmp_path: Path, site,
    ):
        workflow, queue = _workflow(tmp_path, router_enabled=False)
        blocking = _submit(queue, severity='blocking')
        info = _submit(queue, severity='info')

        await site(workflow, queue, tmp_path)

        assert _status(queue, blocking) == 'dismissed'
        assert _status(queue, info) == 'dismissed'


def _info_note_status(queue: EscalationQueue) -> str:
    (note,) = [e for e in queue.get_by_task(TASK_ID) if e.severity == 'info']
    return note.status


def _blocking_first_steward(queue: EscalationQueue, *, settles_info: bool, stops: list[str]) -> type:
    """A live steward that settles the blocking L0 first, then the info note or nothing.

    It has no ``metrics``, so the ESCALATED wait it runs under is a plain deadline.
    ``stop()`` records the info note's status at the moment it is stopped.
    """

    class _Steward:
        def __init__(self, wt_path, cfg_dir):
            self._loop: asyncio.Task | None = None

        def set_outcome_channel(self, channel: asyncio.Queue) -> None:
            pass

        def set_wip_probe(self, probe) -> None:
            pass

        async def start(self) -> None:
            self._loop = asyncio.create_task(self._handle_l0s())

        async def _handle_l0s(self) -> None:
            for esc in queue.get_by_task(TASK_ID, status='pending', level=0):
                if esc.severity == 'blocking':
                    queue.resolve(esc.id, 'steward settled it', resolved_by='steward')
            await asyncio.sleep(0.05)
            if not settles_info:
                await asyncio.Event().wait()
            for esc in queue.get_by_task(TASK_ID, status='pending', level=0):
                queue.resolve(esc.id, 'steward settled the note', resolved_by='steward')

        async def stop(self) -> None:
            stops.append(_info_note_status(queue))
            assert self._loop is not None
            self._loop.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop

    return _Steward


async def _escalated_wait_beside_a_live_steward(
    tmp_path: Path, *, router_enabled: bool, settles_info: bool,
) -> tuple[TaskWorkflow, EscalationQueue, Escalation, Escalation, list[str]]:
    """run()'s ESCALATED sequence: start the steward, then wait for the L0s to clear."""
    workflow, queue = _workflow(tmp_path, router_enabled=router_enabled)
    _wire_resolve_callback(queue, workflow)
    blocking = _submit(queue, severity='blocking')
    info = _submit(queue, severity='info')
    stops: list[str] = []
    worktree = tmp_path / 'wt'
    worktree.mkdir()
    workflow.worktree = worktree
    workflow._steward_factory = _blocking_first_steward(queue, settles_info=settles_info, stops=stops)
    await workflow._ensure_steward_started()
    try:
        await asyncio.wait_for(workflow._wait_for_resolution(), 10)
    finally:
        steward_still_live = workflow._steward
        observed_stops = list(stops)
        if steward_still_live is not None:
            await steward_still_live.stop()
    return workflow, queue, blocking, info, observed_stops


@pytest.mark.asyncio
class TestTheWaitHoldsWhileAStewardIsLive:
    """A live steward takes any pending L0, info included, so it holds the wait (D1, D10)."""

    async def test_the_wait_returns_only_after_the_live_steward_settles_the_info_note(
        self, tmp_path: Path,
    ):
        workflow, queue, blocking, info, stops = await _escalated_wait_beside_a_live_steward(
            tmp_path, router_enabled=True, settles_info=True,
        )

        assert _status(queue, info) == 'resolved'
        assert _status(queue, blocking) == 'resolved'
        assert stops == []
        assert workflow._steward_wait_expired is False

    async def test_a_steward_silent_on_the_info_note_is_stopped_before_the_wait_returns(
        self, tmp_path: Path,
    ):
        workflow, queue, blocking, info, stops = await _escalated_wait_beside_a_live_steward(
            tmp_path, router_enabled=True, settles_info=False,
        )

        assert stops == ['pending']
        assert _status(queue, blocking) == 'resolved'
        assert _status(queue, info) == 'pending'
        assert workflow._steward_wait_expired is False

    async def test_with_the_router_disabled_a_silent_steward_leaves_the_info_note_dismissed(
        self, tmp_path: Path,
    ):
        workflow, queue, blocking, info, stops = await _escalated_wait_beside_a_live_steward(
            tmp_path, router_enabled=False, settles_info=False,
        )

        current_info = queue.get(info.id)
        assert current_info is not None
        assert current_info.status == 'dismissed'
        assert current_info.resolved_by == 'auto-dismissed'
        assert _status(queue, blocking) == 'resolved'
        assert stops == ['pending']
        assert workflow._steward_wait_expired is True


class _StallingQueue(EscalationQueue):
    """An escalation queue that runs a one-shot hook at the start of its next pending-L0 scan."""

    on_next_pending_l0_scan: Callable[[], None] | None = None

    def get_by_task(
        self, task_id: str, status: str | None = None, level: int | None = None,
        agent_role: str | None = None,
    ) -> list[Escalation]:
        hook = self.on_next_pending_l0_scan
        if hook is not None and status == 'pending' and level == 0:
            self.on_next_pending_l0_scan = None
            hook()
        return super().get_by_task(task_id, status=status, level=level, agent_role=agent_role)


def _deadline_straddling_steward(
    queue: _StallingQueue, *, settle_now: asyncio.Event, hook: Callable[[], None], stops: list[str],
) -> type:
    """A live steward that settles the blocking L0, arms *hook*, then settles the rest once *settle_now* is set."""

    class _Steward:
        def __init__(self, wt_path, cfg_dir):
            self._loop: asyncio.Task | None = None

        def set_outcome_channel(self, channel: asyncio.Queue) -> None:
            pass

        def set_wip_probe(self, probe) -> None:
            pass

        async def start(self) -> None:
            self._loop = asyncio.create_task(self._handle_l0s())

        async def _handle_l0s(self) -> None:
            for esc in queue.get_by_task(TASK_ID, status='pending', level=0):
                if esc.severity == 'blocking':
                    queue.resolve(esc.id, 'steward settled it', resolved_by='steward')
            queue.on_next_pending_l0_scan = hook
            await settle_now.wait()
            for esc in queue.get_by_task(TASK_ID, status='pending', level=0):
                queue.resolve(esc.id, 'steward settled the note', resolved_by='steward')

        async def stop(self) -> None:
            stops.append(_info_note_status(queue))
            assert self._loop is not None
            self._loop.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop

    return _Steward


@contextlib.contextmanager
def _jumpable_loop_clock() -> Iterator[Callable[[float], None]]:
    """Let the running loop's ``time()`` jump ahead for the block; yields ``jump(seconds)``.

    A jump makes every timer it passes due on the loop's next turn, as a real
    stall that long would, without spending the wall-clock time.
    """
    loop = asyncio.get_running_loop()
    if 'time' in vars(loop):
        raise RuntimeError(f'{loop!r} already carries an instance-level time() override')
    own_time = loop.time
    jumped = 0.0

    def jumped_time() -> float:
        return own_time() + jumped

    def jump(seconds: float) -> None:
        nonlocal jumped
        jumped += seconds

    loop.time = jumped_time
    try:
        yield jump
    finally:
        del loop.time


StallHookFactory = Callable[
    [asyncio.AbstractEventLoop, asyncio.Event, Callable[[], None]], Callable[[], None],
]


def _release_then_stall(settle_now: asyncio.Event, stall: Callable[[], None]) -> Callable[[], None]:
    def release_then_stall() -> None:
        settle_now.set()
        stall()

    return release_then_stall


def _stall_in_the_turn_after_the_scan(
    loop: asyncio.AbstractEventLoop, settle_now: asyncio.Event, stall: Callable[[], None],
) -> Callable[[], None]:
    """Release the steward and stall the loop one turn later, once the wait has suspended."""
    release_then_stall = _release_then_stall(settle_now, stall)

    def hook() -> None:
        loop.call_soon(release_then_stall)

    return hook


def _stall_inside_the_scan(
    loop: asyncio.AbstractEventLoop, settle_now: asyncio.Event, stall: Callable[[], None],
) -> Callable[[], None]:
    """Release the steward, then stall the loop inside the scan itself, before the wait has yielded."""
    return _release_then_stall(settle_now, stall)


async def _wait_through_a_loop_stall(
    tmp_path: Path, *, hook_for: StallHookFactory,
) -> tuple[TaskWorkflow, EscalationQueue, Escalation, Escalation, list[str]]:
    """run()'s ESCALATED sequence, with *hook_for*'s stall injected into the wait's next L0 scan.

    The stall jumps the loop's clock past the wait's whole window.
    """
    config = _config(tmp_path, router_enabled=True)
    past_the_window = config.timeouts.steward + config.steward_completion_timeout + 0.1
    queue = _StallingQueue(tmp_path / 'escalation_queue')
    settle_now = asyncio.Event()
    stops: list[str] = []
    with _jumpable_loop_clock() as jump_clock:
        hook = hook_for(asyncio.get_running_loop(), settle_now, lambda: jump_clock(past_the_window))
        workflow, _ = _workflow(
            tmp_path, router_enabled=True, queue=queue,
            steward_factory=_deadline_straddling_steward(
                queue, settle_now=settle_now, hook=hook, stops=stops,
            ),
        )
        _wire_resolve_callback(queue, workflow)
        blocking = _submit(queue, severity='blocking')
        info = _submit(queue, severity='info')
        worktree = tmp_path / 'wt'
        worktree.mkdir()
        workflow.worktree = worktree
        await workflow._ensure_steward_started()
        try:
            await workflow._wait_for_resolution()
        finally:
            steward_still_live = workflow._steward
            observed_stops = list(stops)
            if steward_still_live is not None:
                await steward_still_live.stop()
    return workflow, queue, blocking, info, observed_stops


@pytest.mark.asyncio
@pytest.mark.timing(reason='a loop stall past the wait deadline is the behaviour under test')
class TestALoopStallAtTheDeadlineIsNotAGiveUp:
    """A settle already due when the wait's deadline fires counts, however long the loop stalls."""

    async def test_a_settle_due_in_the_turn_the_deadline_fires_is_a_clear_not_a_give_up(
        self, tmp_path: Path,
    ):
        workflow, queue, blocking, info, stops = await _wait_through_a_loop_stall(
            tmp_path, hook_for=_stall_in_the_turn_after_the_scan,
        )

        assert stops == []
        assert _status(queue, info) == 'resolved'
        assert _status(queue, blocking) == 'resolved'
        assert workflow._steward_wait_expired is False

    async def test_a_loop_stall_inside_the_waits_own_scan_still_runs_the_settle_already_due(
        self, tmp_path: Path,
    ):
        workflow, queue, blocking, info, stops = await _wait_through_a_loop_stall(
            tmp_path, hook_for=_stall_inside_the_scan,
        )

        assert stops == []
        assert _status(queue, info) == 'resolved'
        assert _status(queue, blocking) == 'resolved'
        assert workflow._steward_wait_expired is False


def _finalizer_workflow(
    tmp_path: Path, *, router_enabled: bool = True,
) -> tuple[TaskWorkflow, EscalationQueue, FakeCurator, list[str]]:
    """A workflow whose exit the router can observe: a real event store, the
    curator double as ``dispatch_tool``, and every other cleanup a spy."""
    workflow, queue = _workflow(tmp_path, router_enabled=router_enabled)
    workflow.event_store = EventStore(tmp_path / 'runs.db', run_id='run-test')
    curator = FakeCurator()
    workflow.scheduler.dispatch_tool = curator
    return workflow, queue, curator, _spy_cleanups(workflow)


def _spy_cleanups(workflow: TaskWorkflow) -> list[str]:
    calls: list[str] = []

    async def _heartbeat() -> None:
        calls.append('stop_claimant_heartbeat')

    async def _worktree() -> None:
        calls.append('cleanup_done_worktree')

    def _config_dir() -> None:
        calls.append('cleanup_config_dir')

    async def _release_lane(task_id_or_branch: str, *, allow_disk_backstop: bool = False) -> bool:
        calls.append('release_lane')
        return True

    workflow._stop_claimant_heartbeat = _heartbeat
    workflow._maybe_cleanup_done_worktree = _worktree
    workflow._cleanup_config_dir = _config_dir
    workflow.git_ops.release_lane_for_terminal_task = _release_lane
    return calls


def _scheduler(workflow: TaskWorkflow) -> FakeScheduler:
    scheduler = workflow.scheduler
    assert isinstance(scheduler, FakeScheduler)
    return scheduler


async def _exit_with(workflow: TaskWorkflow, outcome: WorkflowOutcome, *, row: str) -> TerminalReport:
    """Run ``run()`` with a ``_drive`` that writes the exit's row and returns *outcome*."""

    async def _drive() -> WorkflowOutcome:
        await _scheduler(workflow).set_task_status(TASK_ID, row)
        return outcome

    workflow._drive = _drive
    return await workflow.run()


def _current(queue: EscalationQueue, esc: Escalation) -> Escalation:
    current = queue.get(esc.id)
    assert current is not None
    return current


def _unrouted_info_notes(queue: EscalationQueue) -> list[Escalation]:
    return [
        e for e in queue.get_by_task(TASK_ID, status='pending', level=0)
        if e.severity == 'info' and read_hold(e) is None
    ]


async def _reaper_l1s_after_aging(config: MagicMock, queue: EscalationQueue) -> list[Escalation]:
    """One orphan-reaper pass over *queue*'s directory with every note past a
    zero-second orphan timeout; returns the verbatim promotions it filed."""
    reaper_queue = EscalationQueue(queue.queue_dir)
    harness = reaper_harness(
        router_reaper_config(config, orphan_timeout_secs=0.0), reaper_queue,
        curator=FakeCurator(), task_row={'status': 'done', 'metadata': {}},
    )
    await harness._reap_orphan_l0_escalations()
    return [
        e for e in reaper_queue.get_pending()
        if e.level == 1 and e.agent_role == 'harness-orphan-reaper'
    ]


TERMINAL_EXITS = [
    pytest.param(WorkflowOutcome.MERGE_DEFERRED, 'merge-deferred', 'merge_deferred', id='merge-deferred'),
    pytest.param(WorkflowOutcome.DONE, 'done', 'done', id='done'),
    pytest.param(WorkflowOutcome.BLOCKED, 'blocked', 'blocked', id='blocked'),
]


@pytest.mark.asyncio
class TestExitFinalizerRoutesInfoNotes:
    """D7: the workflow's own exit is an info note's consumer (boundaries #5, #6, #15)."""

    async def test_the_finalizer_runs_after_the_steward_stops_and_before_the_lane_is_released(
        self, tmp_path: Path,
    ):
        workflow, _queue = _workflow(tmp_path, router_enabled=True)

        names = [name for name, _fn in workflow._on_terminal_cleanups()]

        assert 'disposition_info_l0s' in names
        assert names.index('disposition_info_l0s') == names.index('stop_steward') + 1
        assert names.index('disposition_info_l0s') < names.index('release_lane')

    @pytest.mark.parametrize(('outcome', 'row', 'exit_kind'), TERMINAL_EXITS)
    async def test_a_terminal_exit_leaves_no_info_note_unrouted(
        self, tmp_path: Path, mock_orch_config, outcome, row, exit_kind,
    ):
        workflow, queue, curator, _cleanups = _finalizer_workflow(tmp_path)
        work = _submit(queue, severity='info')
        observation = _submit(queue, severity='info', suggested_action='No action needed')

        await _exit_with(workflow, outcome, row=row)

        assert _unrouted_info_notes(queue) == []
        hold = read_hold(_current(queue, work))
        assert hold is not None and hold.ticket == 'tkt_1'
        assert len(curator.calls_named('submit_task')) == 1
        assert _current(queue, observation).resolution_class == 'observation-consumed'
        rows = disposition_rows(workflow.event_store)
        assert sorted(r['class'] for r in rows) == ['convert-pending', 'observation-consumed']
        assert {(r['by'], r['exit_kind']) for r in rows} == {('workflow-finalizer', exit_kind)}
        assert await _reaper_l1s_after_aging(mock_orch_config, queue) == []

    async def test_a_requeued_exit_defers_the_note_to_the_next_incarnation(self, tmp_path: Path):
        workflow, queue, curator, _cleanups = _finalizer_workflow(tmp_path)
        note = _submit(queue, severity='info')

        await _exit_with(workflow, WorkflowOutcome.REQUEUED, row='pending')

        after = _current(queue, note)
        assert (after.status, after.triaged_by) == ('pending', None)
        (row,) = disposition_rows(workflow.event_store)
        assert (row['class'], row['by'], row['exit_kind']) == ('defer', 'workflow-finalizer', 'requeued')
        assert curator.calls == []

    async def test_a_soft_cancel_on_a_done_row_routes_inside_the_shielded_cleanup(
        self, tmp_path: Path, mock_orch_config,
    ):
        workflow, queue, _curator, _cleanups = _finalizer_workflow(tmp_path)
        note = _submit(queue, severity='info')
        driving = asyncio.Event()

        async def _drive() -> WorkflowOutcome:
            driving.set()
            await asyncio.Event().wait()
            raise AssertionError('the soft cancel never interrupted _drive')

        workflow._drive = _drive
        running = asyncio.create_task(workflow.run())
        await wait_responsive(driving.wait(), label='the workflow is driving')
        await _scheduler(workflow).set_task_status(TASK_ID, 'done')
        workflow._cancel_event.set()
        report = await asyncio.wait_for(running, 10)

        assert report.outcome == WorkflowOutcome.DONE
        assert read_hold(_current(queue, note)) is not None
        (row,) = disposition_rows(workflow.event_store)
        assert (row['class'], row['by'], row['exit_kind']) == (
            'convert-pending', 'workflow-finalizer', 'cancelled',
        )
        assert await _reaper_l1s_after_aging(mock_orch_config, queue) == []


@pytest.mark.asyncio
class TestExitFinalizerNoOps:
    async def test_an_eval_lane_note_is_left_to_the_eval_harness(self, tmp_path: Path):
        workflow, queue, curator, _cleanups = _finalizer_workflow(tmp_path)
        note = _submit(queue, severity='info', worktree=str(tmp_path / '.eval-worktrees' / TASK_ID))

        await _exit_with(workflow, WorkflowOutcome.DONE, row='done')

        assert _current(queue, note).status == 'pending'
        assert curator.calls == []
        assert disposition_rows(workflow.event_store) == []

    async def test_with_the_router_disabled_the_note_is_left_alone(self, tmp_path: Path):
        workflow, queue, curator, _cleanups = _finalizer_workflow(tmp_path, router_enabled=False)
        note = _submit(queue, severity='info')

        await _exit_with(workflow, WorkflowOutcome.DONE, row='done')

        assert _current(queue, note).status == 'pending'
        assert curator.calls == []
        assert disposition_rows(workflow.event_store) == []

    async def test_a_held_note_is_left_for_the_reaper(self, tmp_path: Path):
        workflow, queue, curator, _cleanups = _finalizer_workflow(tmp_path)
        note = _submit(queue, severity='info')
        queue.stamp_triage(note.id, triaged_by=ROUTER_ID, triage_note=hold_note('tkt_9', datetime.now(UTC)))
        held = _current(queue, note)

        await _exit_with(workflow, WorkflowOutcome.DONE, row='done')

        after = _current(queue, note)
        assert (after.status, after.triage_note) == ('pending', held.triage_note)
        assert curator.calls == []

    async def test_an_unreadable_queue_does_not_stop_the_later_cleanups(self, tmp_path: Path):
        workflow, queue, _curator, cleanups = _finalizer_workflow(tmp_path)
        workflow.state = WorkflowState.DONE
        queue.get_by_task = MagicMock(side_effect=OSError('queue dir unreadable'))

        await _exit_with(workflow, WorkflowOutcome.DONE, row='done')

        assert cleanups[-2:] == ['release_lane', 'cleanup_config_dir']


def _recording_steward(started: list[str], queue: EscalationQueue) -> type:
    """A steward that records its start and resolves at once."""

    class _Steward:
        def __init__(self, wt_path, cfg_dir):
            self._channel: asyncio.Queue | None = None

        def set_outcome_channel(self, channel: asyncio.Queue) -> None:
            self._channel = channel

        def set_wip_probe(self, probe) -> None:
            pass

        async def start(self) -> None:
            started.append('started')
            assert self._channel is not None
            _publish_for_pending_l0s(self._channel, queue, StewardResolved(resolution_text='resolved'))

        async def stop(self) -> None:
            pass

    return _Steward


async def _post_merge_tail(workflow: TaskWorkflow, tmp_path: Path) -> list[str]:
    """Drive ``_merge_and_finalise`` past a successful merge; returns steward starts."""
    worktree = tmp_path / 'wt'
    worktree.mkdir()
    workflow.worktree = worktree
    started: list[str] = []
    assert workflow.escalation_queue is not None
    workflow._steward_factory = _recording_steward(started, workflow.escalation_queue)
    workflow._run_merge_phase = AsyncMock(return_value=None)
    workflow._clear_merge_retry_pending = AsyncMock()
    workflow._clear_merge_phase_entered = AsyncMock()
    workflow._write_completion_to_memory = AsyncMock()
    workflow._finalise_merged_done = AsyncMock(return_value=WorkflowOutcome.DONE)
    assert await workflow._merge_and_finalise(f'task/{TASK_ID}') == WorkflowOutcome.DONE
    return started


@pytest.mark.asyncio
class TestPostMergeTailStartsNoStewardForInfoNotes:
    """D7: info leftovers are the finalizer's, never a steward's."""

    async def test_only_an_info_note_pending_starts_no_steward(self, tmp_path: Path):
        workflow, queue = _workflow(tmp_path, router_enabled=True)
        _submit(queue, severity='info')

        assert await _post_merge_tail(workflow, tmp_path) == []

    async def test_a_blocking_l0_pending_still_starts_the_steward(self, tmp_path: Path):
        workflow, queue = _workflow(tmp_path, router_enabled=True)
        _submit(queue, severity='blocking')
        _submit(queue, severity='info')

        assert await _post_merge_tail(workflow, tmp_path) == ['started']

    async def test_an_info_note_left_after_a_cleared_steward_does_not_hold_the_tail(
        self, tmp_path: Path,
    ):
        """An earlier steward cycle left its outcome channel behind and was then
        cleared; the only pending L0 is an info note the finalizer owns.  The
        tail's idle gate must agree with its start gate and not wait out the
        full completion timeout for a publish that cannot come."""
        workflow, queue = _workflow(tmp_path, router_enabled=True)
        workflow.config = workflow.config.model_copy(update={
            'steward_completion_timeout': 900.0, 'timeouts': TimeoutsConfig(steward=900.0),
        })
        workflow._steward_outcome_channel = asyncio.Queue()
        workflow._steward = None
        _submit(queue, severity='info')

        started = await asyncio.wait_for(_post_merge_tail(workflow, tmp_path), timeout=10.0)

        assert started == []
